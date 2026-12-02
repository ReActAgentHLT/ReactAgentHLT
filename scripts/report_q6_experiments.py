"""Verify the completed Q6_K sweep and generate its shareable report and data bundle."""

import argparse
import html
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "perplexity-q6-fast-n500-seed0"
BOOTSTRAP_RESAMPLES = 4000
DATASETS = {"hotpotqa": "HotpotQA", "gsm8k": "GSM8K", "gsm_plus": "GSM-Plus"}
MODEL_NAMES = {"gemma": "Gemma 2 2B-IT", "qwen": "Qwen2.5 3B Instruct", "lfm3": "LFM3 1.7B"}
CONFIG_COLUMNS = ["model", "dataset", "mode", "k", "budget"]
GAIN_LABELS = {
    "mean_final_gain_bits": "Mean final gain, all scored (bits)",
    "mean_final_gain_bits_correct": "Mean final gain, correct only (bits)",
    "scored_questions": "Scored questions",
    "scored_correct_questions": "Scored correct questions",
}


def load_runs(directory: Path, protocol: dict, model_keys: tuple[str, ...]) -> dict[tuple, pd.DataFrame]:
    runs = {}
    for config in protocol["configurations"]:
        model, dataset, mode, k, budget = (config[key] for key in CONFIG_COLUMNS)
        if model not in model_keys or dataset not in protocol["default_datasets"]:
            continue
        path = directory / "per_question" / f"{model}_{dataset}_{mode}_k{k}_b{budget}.csv"
        frame = pd.read_csv(path, dtype={"question_id": "string"})
        expected = {
            "model": protocol["models"][model]["alias"],
            "dataset": dataset, "mode": mode, "k": k, "budget": budget,
        }
        if len(frame) != protocol["sample_size"] or frame["question_id"].tolist() != protocol["sample_ids"][dataset]:
            raise ValueError(f"Incomplete or mismatched question sample in {path.name}")
        if not all(frame[column].eq(value).all() for column, value in expected.items()):
            raise ValueError(f"Configuration values differ from the protocol in {path.name}")
        if frame["termination"].isin({"tool_error", "model_error"}).any():
            raise ValueError(f"Unexpected infrastructure failure in {path.name}")
        runs[(model, dataset, mode, k, budget)] = frame
    return runs


def answer_scores(frame: pd.DataFrame, dataset: str) -> np.ndarray:
    return frame["f1" if dataset == "hotpotqa" else "correct"].to_numpy(dtype=float) * 100


def compare(runs: dict[tuple, pd.DataFrame]) -> pd.DataFrame:
    comparisons = []
    rng = np.random.default_rng(0)
    for (model, dataset, mode, k, budget), baseline in runs.items():
        candidates = []
        if mode == "react":
            candidates.append(("Focused ReAct − ReAct", (model, dataset, "focused_react", k, budget)))
        if dataset == "hotpotqa" and mode in {"react", "focused_react"} and (k, budget) == (3, 7):
            candidates.append(("k=1, b=15 − k=3, b=7", (model, dataset, mode, 1, 15)))
        for contrast, key in candidates:
            values = answer_scores(runs[key], dataset) - answer_scores(baseline, dataset)
            samples = rng.integers(len(values), size=(BOOTSTRAP_RESAMPLES, len(values)))
            lower, upper = np.quantile(values[samples].mean(axis=1), [0.025, 0.975])
            comparisons.append({
                "model": model,
                "dataset": DATASETS[dataset],
                "contrast": contrast,
                "reference_mode": mode,
                "reference_k": k,
                "reference_budget": budget,
                "questions": len(values),
                "metric": "F1" if dataset == "hotpotqa" else "Accuracy",
                "delta_pp": values.mean(),
                "ci95_low_pp": lower,
                "ci95_high_pp": upper,
            })
    return pd.DataFrame(comparisons)


def trajectory_statistics(directory: Path, runs: dict, protocol: dict) -> pd.DataFrame:
    steps = pd.read_csv(directory / "trajectory_steps.csv", dtype={"question_id": "string"})
    keys = CONFIG_COLUMNS
    expected = pd.concat([frame[keys] for frame in runs.values()]).drop_duplicates()
    steps = steps.merge(expected, on=keys, validate="many_to_one")
    if steps.duplicated(keys + ["question_id", "index"]).any():
        raise ValueError("Duplicate trajectory checkpoints in export")
    if not np.isfinite(steps[["gold_ppl", "gain_bits"]]).all().all() or steps["gold_ppl"].le(0).any():
        raise ValueError("Invalid perplexity or information gain in trajectory export")
    available = sum(
        frame["gold_trajectory"].map(lambda value: len(json.loads(value))).sum()
        for frame in runs.values()
    )
    if len(steps) != available:
        raise ValueError("The trajectory export is missing checkpoints")
    steps["correct_gain_bits"] = steps["gain_bits"].where(steps["correct"].eq(True))
    curve = steps.groupby(keys + ["index"], as_index=False).agg(
        available_questions=("question_id", "size"),
        median_gold_ppl=("gold_ppl", "median"),
        mean_gain_bits=("gain_bits", "mean"),
        available_correct_questions=("correct_gain_bits", "count"),
        mean_gain_bits_correct=("correct_gain_bits", "mean"),
    )
    curve["sample_coverage_pct"] = 100 * curve["available_questions"] / protocol["sample_size"]
    return curve


def observations(runs: dict, paired: pd.DataFrame, curve: pd.DataFrame) -> list[str]:
    bullets = []
    candidates = []
    for (model, dataset, mode, k, budget), frame in runs.items():
        candidates.append({
            "model": model, "dataset": dataset, "mode": mode, "k": k, "budget": budget,
            "score": answer_scores(frame, dataset).mean(),
        })
    scores = pd.DataFrame(candidates)
    for dataset, label in DATASETS.items():
        subset = scores.loc[scores["dataset"].eq(dataset)]
        best = subset.loc[subset["score"].eq(subset["score"].max())]
        leaders = ", ".join(
            f"{row.model} {row.mode} (k={row.k}, b={row.budget})" for row in best.itertuples()
        )
        metric = "F1" if dataset == "hotpotqa" else "accuracy"
        bullets.append(f"{label} peaked at {best['score'].iloc[0]:.1f}% {metric} with {leaders}.")
    for contrast, rows in paired.groupby("contrast", sort=False):
        above = rows["ci95_low_pp"].gt(0).sum()
        below = rows["ci95_high_pp"].lt(0).sum()
        bullets.append(
            f"{contrast} had a 95% paired interval above zero in {above}/{len(rows)} comparisons "
            f"and below zero in {below}/{len(rows)}. The remaining intervals included zero."
        )
    for (model, dataset, mode, _, _), frame in runs.items():
        if mode != "direct":
            continue
        failures = frame["failed_action"].sum()
        if failures > len(frame) / 2:
            bullets.append(
                f"{MODEL_NAMES.get(model, model)} Direct failed the required answer format on "
                f"{failures}/{len(frame)} {DATASETS[dataset]} questions. "
                "Its score reflects both answer quality and format compliance."
            )
    observations_at_one = curve.loc[curve["index"].eq(1)]
    if not observations_at_one.empty:
        positive = observations_at_one["mean_gain_bits"].gt(0).sum()
        bullets.append(
            f"The first tool observation was associated with positive mean gold-answer gain in "
            f"{positive}/{len(observations_at_one)} configurations with a scored first observation."
        )
    overflows = sum(frame["trajectory_error"].notna().sum() for frame in runs.values())
    generation_overflows = sum(
        frame["termination"].eq("generation_context_overflow").sum() for frame in runs.values()
    )
    bullets.append(
        f"Context limits affected {generation_overflows:,} generation runs and {overflows:,} "
        "perplexity trajectories. The exported trajectory table includes every completed checkpoint."
    )
    return bullets


def generate(directory: Path, model_keys: tuple[str, ...] | None = None) -> None:
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if model_keys is None:
        model_keys = tuple(protocol["models"])
    if unknown := set(model_keys) - set(protocol["models"]):
        raise ValueError(f"Models absent from the protocol: {', '.join(sorted(unknown))}")
    runs = load_runs(directory, protocol, model_keys)
    if not runs:
        raise ValueError("The protocol has no configurations for the selected models")
    paired = compare(runs)
    curve = trajectory_statistics(directory, runs, protocol)
    summary = pd.read_csv(directory / "summary.csv")
    expected = {(protocol["models"][key]["alias"], *config) for key, *config in runs}
    actual = set(summary[CONFIG_COLUMNS].itertuples(index=False, name=None))
    if actual != expected or len(summary) != len(runs) or not summary["questions"].eq(protocol["sample_size"]).all():
        raise ValueError("The summary CSV must cover the selected model configurations exactly")
    paired.to_csv(directory / "paired_effects.csv", index=False)
    curve.to_csv(directory / "trajectory_summary.csv", index=False)
    findings_list = observations(runs, paired, curve)
    if "mean_final_gain_bits_correct" in summary:
        split = summary["mean_final_gain_bits"].lt(0) & summary["mean_final_gain_bits_correct"].gt(0)
        if split.any():
            findings_list.append(
                f"In {split.sum()} configurations, mean final gain was negative across all scored questions "
                "and positive among correctly answered questions."
            )
    findings = "\n".join(f"<li>{html.escape(item)}</li>" for item in findings_list)
    sections = []
    for dataset, label in DATASETS.items():
        frame = summary.loc[summary["dataset"].eq(dataset)].drop(columns="dataset").dropna(axis=1, how="all")
        table = frame.rename(columns=GAIN_LABELS).to_html(
            index=False, border=0, na_rep="—", float_format=lambda value: f"{value:.2f}",
        )
        sections.append(f"<h3>{label}</h3><div class=\"table\">{table}</div>")
    comparison_table = paired.to_html(index=False, border=0, float_format=lambda value: f"{value:.2f}")
    model_names = " and ".join(MODEL_NAMES.get(key, protocol["models"][key]["alias"]) for key in model_keys)
    scorer = html.escape(protocol.get("scoring", "One cache-free request per gold-answer token"))
    prior = "Question-only scores were reused across configurations." if protocol.get("reuse_question_only_scores") else ""
    prefix = "A matching prefix was reused between tool checkpoints." if protocol.get("reuse_scoring_prefix") else ""
    slots = protocol.get("server_slots", 1)
    regrade_path = directory / "regrade.json"
    regrade_note = ""
    if regrade_path.is_file():
        regrade = json.loads(regrade_path.read_text(encoding="utf-8"))
        regrade_note = (
            f"<p>The offline regrade changed {regrade['changed_grades']} saved grades. "
            f"{html.escape(regrade['grading_rule'])} "
            '<a href="regrade_changes.csv">Grade changes</a> and '
            '<a href="regrade.json">regrade provenance</a>.</p>'
        )
    document = f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Q6_K ReAct evaluation report</title>
<style>
body {{ font: 16px/1.55 system-ui, sans-serif; color: #172436; max-width: 1280px; margin: auto; padding: 2rem; }}
h1, h2, h3 {{ line-height: 1.15; }} h2 {{ margin-top: 2.25rem; }}
a {{ color: #174b8d; }} .table {{ overflow-x: auto; margin: .75rem 0 1.5rem; }}
table {{ border-collapse: collapse; white-space: nowrap; font-size: .86rem; }}
td, th {{ padding: .35rem .7rem; border-bottom: 1px solid #d5dde5; text-align: right; }}
th {{ background: #eaf0f6; }} tbody tr:nth-child(even) {{ background: #f7f9fb; }}
li {{ margin: .34rem 0; }}
</style>
<main>
<h1>Q6_K ReAct evaluation report</h1>
<p>{len(runs)} complete configurations · {protocol['sample_size']} questions each ·
{len(runs) * protocol['sample_size']:,} question-runs</p>
<h2>Observations</h2>
<ul>{findings}</ul>
<h2>Method</h2>
<p>{html.escape(model_names)} used Q6_K GGUF weights
with llama.cpp b12864 on Vulkan. All runs used greedy decoding and at most
{protocol['max_new_tokens']} generated tokens per call. Each dataset used a shared
seed-{protocol['sample_seed']} sample across models, modes and budgets.</p>
<p>The server used {slots} question slot{'s' if slots != 1 else ''} per model.
Scoring method — {scorer}. {prior} {prefix}</p>
<p>HotpotQA used distractor validation, with BM25 indexed over the full validation
corpus. The two ReAct settings were k=3, b=7 and k=1, b=15. GSM8K used the main test split
and GSM-Plus used the test digit-expansion subset. Both math datasets used the default
k=3, b=9. Direct and CoT were single-call baselines.</p>
<p>HotpotQA comparisons use mean answer F1. Math comparisons use numerical exact
match. Each 95% interval uses {BOOTSTRAP_RESAMPLES:,} paired bootstrap samples of the
same questions. Intervals are descriptive and unadjusted for multiple comparisons.
The HotpotQA contrast changes retrieval count and budget together.</p>
{regrade_note}
<p>Perplexity scores the gold-answer tokens under a question-only prior and after each
observed tool result, using the branch's answer-only probe. The post-observation probe
also includes the agent prompt and trace. Later checkpoints contain fewer runs, so
changes across steps can reflect which runs reached each step. Compare PPL within a
model and use the coverage count in the trajectory summary.</p>
<p>Gain is the change in the gold answer's log probability since the prior, in bits.
Overall gains include all scored questions. Correct-only gains include scored questions
whose final answer was graded correct. Runs with only a prior contribute zero gain.
A mean is blank when its group has no questions.</p>
<h2>Results by configuration</h2>
{''.join(sections)}
<h2>Paired effects</h2>
<p>Deltas and intervals are in percentage points.</p>
<div class="table">{comparison_table}</div>
<h2>Full results</h2>
<ul>
<li><a href="summary.csv">Aggregate metrics</a> and <a href="summary.png">summary image</a></li>
<li><a href="paired_effects.csv">Paired effects and confidence intervals</a>,
<a href="paired_react.csv">paired outcomes</a> and <a href="terminations.csv">terminations</a></li>
<li><a href="trajectory_steps.csv">Per-question checkpoints</a> and
<a href="trajectory_summary.csv">trajectory summary by step</a></li>
<li><a href="per_question/">Per-question CSVs</a> and <a href="protocol.json">reproduction protocol</a></li>
</ul>
</main></html>
"""
    report = directory / "report.html"
    report.write_text(document, encoding="utf-8")
    include = [report]
    include.extend(
        directory / "per_question" / f"{model}_{dataset}_{mode}_k{k}_b{budget}.csv"
        for model, dataset, mode, k, budget in runs
    )
    include.extend(directory / name for name in (
        "protocol.json", "summary.csv", "summary.png", "terminations.csv", "paired_react.csv",
        "paired_effects.csv", "trajectory_steps.csv", "trajectory_summary.csv",
    ))
    if regrade_path.is_file():
        include.extend((regrade_path, directory / "regrade_changes.csv"))
    bundle = directory / "full-results.zip"
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path in include:
            archive.write(path, path.relative_to(directory))
    temporary.replace(bundle)
    print(f"Verified {len(runs)} configurations. Wrote {report} and {bundle}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--model", choices=MODEL_NAMES, action="append", help="report on the selected models")
    args = parser.parse_args()
    generate(args.results, tuple(dict.fromkeys(args.model)) if args.model else None)
