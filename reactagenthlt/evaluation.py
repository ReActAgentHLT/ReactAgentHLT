"""Run an agent over a dataset and collect per-question metrics in a DataFrame."""

import argparse
import json
import math
import re
import string
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from itertools import count
from pathlib import Path
from textwrap import wrap

import pandas as pd
from tqdm import tqdm

from reactagenthlt.agents import ReActAgent
from reactagenthlt.agents.prompts import PROMPTS, REITERATE
from reactagenthlt.agents.react import AGENT_MODES, MODES, RunResult
from reactagenthlt.language_model import LanguageModel, ScoringContextOverflow
from reactagenthlt.preprocessing import (
    hotpotqa_supporting_documents,
    load_gsm_plus,
    load_gsm8k,
    load_hotpotqa,
)
from reactagenthlt.tools import SearchEngine


# Replies that end the run because the action is missing or invalid
# (bad syntax, unknown action, invalid tool input or placeholder answer).
FAILED_ACTIONS = {
    "missing_action", "malformed_action", "multiple_actions",
    "unsupported_action", "invalid_tool_input", "invalid_final_answer",
}
CONFIG = ["model", "dataset", "mode", "k", "budget"]
# A HotpotQA answer counts as correct (for `actions_correct`) from this F1 on.
F1_THRESHOLD = 0.5
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
GSM_PLUS_DATASETS = {"gsm_plus", "gsm_plus_base"}
GSM_PLUS_SAMPLE_SIZE = 500
DEFAULT_BUDGETS = {"hotpotqa": 7, "gsm8k": 9, "gsm_plus": 9, "gsm_plus_base": 9}
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
ANSWER_ONLY = "Give only the final answer in plain text."


# Answer scoring


def _normalize_hotpotqa(answer: str) -> str:
    """HotpotQA's official normalization: lowercase, no punctuation or articles."""
    cleaned = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", cleaned).split())


def hotpotqa_scores(prediction: str | None, gold: str) -> dict[str, float]:
    """EM, precision, recall and F1 as in the official HotpotQA evaluation."""
    pred, ref = _normalize_hotpotqa(prediction or ""), _normalize_hotpotqa(gold)
    scores = {"em": float(pred == ref), "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if pred != ref and {pred, ref} & {"yes", "no", "noanswer"}:
        return scores
    common = (Counter(pred.split()) & Counter(ref.split())).total()
    if common:
        precision, recall = common / len(pred.split()), common / len(ref.split())
        scores.update(
            precision=precision, recall=recall,
            f1=2 * precision * recall / (precision + recall),
        )
    return scores


def gsm8k_number(text: str | None) -> Decimal | None:
    """Keep only the last number of the text, after removing thousands commas."""
    numbers = NUMBER.findall(THOUSANDS_COMMA.sub("", text or ""))
    return Decimal(numbers[-1]) if numbers else None


def gsm8k_correct(prediction: str | None, gold: str) -> bool:
    """Numerical match between the model answer and the gold answer."""
    number = gsm8k_number(prediction)
    return number is not None and number == gsm8k_number(gold)


# Per-question record


def score_run(result: RunResult, row: pd.Series, dataset: str) -> dict:
    """Metrics of one run; `row` is the dataset row with the gold answer."""
    tokens = result.token_usage
    record = {
        "question": row["question"],
        "gold": row["answer"],
        "prediction": result.answer,
        "termination": result.termination,
        "actions": len(result.steps),
        "tool_calls": sum(step.tool_called for step in result.steps),
        "repeated_tool_attempts": sum(step.repeated for step in result.steps),
        "failed_action": result.termination in FAILED_ACTIONS,
        "seconds": result.elapsed_seconds,
        "input_tokens": tokens.input_tokens,
        "output_tokens": tokens.output_tokens,
    }
    if "id" in row:
        record["question_id"] = row["id"]
    if result.error is not None:
        record["error"] = result.error
    if dataset == "hotpotqa":
        record.update(hotpotqa_scores(result.answer, row["answer"]))
        record["correct"] = record["f1"] >= F1_THRESHOLD
        support = hotpotqa_supporting_documents(row)
        searches = [
            set(step.documents) for step in result.steps
            if step.action == "Search" and step.tool_called
        ]
        record["searches"] = len(searches)
        record["gold_searches"] = sum(bool(docs & support) for docs in searches)
        retrieved = set().union(*searches)
        record["supporting_document_coverage"] = (
            len(retrieved & support) / len(support) if support else float("nan")
        )
    else:
        record["correct"] = gsm8k_correct(result.answer, row["answer"])
    return record


def _answer_perplexities(model: LanguageModel, result: RunResult, gold: str) -> dict[str, float]:
    final_ppl = gold_ppl = float("nan")
    if result.answer is not None:
        # The last step was a validated Finish. Its payload cannot contain
        # brackets, so the last Finish[ marks the shared answer boundary.
        reply = result.steps[-1].raw_output or ""
        prefix, marker, _ = reply.rpartition("Finish[")
        final_ppl, gold_ppl = model.answer_perplexities(prefix + marker, result.answer, gold.strip())
    return {"final_answer_perplexity": final_ppl, "gold_answer_perplexity": gold_ppl}


def _gold_trajectory(
    model: LanguageModel,
    result: RunResult,
    question: str,
    gold: str,
    system_prompts: list[dict[str, str]],
    *,
    prior_cache: dict[tuple[str, str], tuple[float, int]] | None = None,
    reuse_prefix: bool = False,
) -> dict:
    question = question.strip()
    question_turn = f"Question: {question}\n"

    def probe(
        context: list[dict[str, str]], pending: str, *, reuse: bool = False,
    ) -> tuple[float, int]:
        messages = [*context, {"role": "user", "content": pending + "\n" + ANSWER_ONLY}]
        if reuse:
            return model.answer_log_probability(messages, gold, reuse_prefix=True)
        return model.answer_log_probability(messages, gold)

    trajectory = []
    trajectory_error = None
    prior_score = None
    try:
        prior_key = (question, gold)
        if prior_cache is not None:
            prior_score = prior_cache.get(prior_key)
        if prior_score is None:
            prior_score = probe([], question_turn)
            if prior_cache is not None:
                # The first completed value wins even when two slots encounter
                # an identical question and answer concurrently.
                prior_score = prior_cache.setdefault(prior_key, prior_score)
        prior, n_tokens = prior_score
        trajectory.append({
            "index": 0, "action": None, "gold_ppl": math.exp(-prior / n_tokens), "gain_bits": 0.0,
        })

        context = list(system_prompts)
        pending = question_turn
        for step in result.steps:
            if not step.tool_called or step.observation is None:
                continue
            # Replay the turns in ReActAgent.ask up to this observation. Focused
            # ReAct adds REITERATE when it consumes the preceding user turn.
            if result.mode == "focused_react":
                pending += "\n" + REITERATE.format(question=question)
            context.extend([
                {"role": "user", "content": pending},
                {"role": "assistant", "content": step.raw_output},
            ])
            pending = f"Observation: {step.observation}\n"
            logprob, token_count = probe(context, pending, reuse=reuse_prefix and len(trajectory) > 1)
            trajectory.append({
                "index": len(trajectory),
                "action": step.action,
                "gold_ppl": math.exp(-logprob / token_count),
                "gain_bits": (logprob - prior) / math.log(2),
            })
    except ScoringContextOverflow:
        trajectory_error = f"Scoring context exceeded at checkpoint {len(trajectory)}"

    return {
        "gold_trajectory": json.dumps(trajectory),
        "prior_gold_logprob": prior_score[0] if prior_score else None,
        "prior_gold_tokens": prior_score[1] if prior_score else None,
        "prior_gold_ppl": trajectory[0]["gold_ppl"] if trajectory else float("nan"),
        "final_gold_ppl": trajectory[-1]["gold_ppl"] if trajectory_error is None else float("nan"),
        "final_gain_bits": trajectory[-1]["gain_bits"] if trajectory_error is None else float("nan"),
        "trajectory_error": trajectory_error,
    }


# Evaluation loop


def evaluate(
    model: LanguageModel,
    dataset: str,
    k: int,
    budget: int,
    *,
    mode: str = "react",
    n: int | None = None,
    seed: int = 0,
    verbose: bool = False,
    perplexity: bool = False,
    trajectory: bool = False,
    data: pd.DataFrame | None = None,
    search_engine: SearchEngine | None = None,
    on_record: Callable[[dict], None] | None = None,
    gold_prior_cache: dict[tuple[str, str], tuple[float, int]] | None = None,
    reuse_trajectory_prefix: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """
    Run the agent on `dataset` and return one row per question.

    Parameters:
        model: A loaded language model (shared across evaluations).
        dataset: "hotpotqa", "gsm8k", "gsm_plus" (digit expansion), or
            "gsm_plus_base" (the original questions paired with digit expansion).
        k: Number of paragraphs returned by each Search action.
        budget: Maximum number of ordinary model calls per question.
        mode: "react", "focused_react", "direct" or "cot".
        n: Evaluate a random sample of `n` questions (default: 500 for GSM-Plus
            and its paired baseline, all questions for other datasets).
        seed: Random seed of the sample.
        verbose: Print one status line per question with running metrics.
        perplexity: Score the final and gold answer text (Transformers only).
        trajectory: Score the gold answer at the question-only prior and after each observation.
        data: Optional preloaded rows. With no sample size, use all supplied rows.
        search_engine: Optional shared retrieval index configured for this run's k.
        on_record: Optional callback receiving each finished evaluation record.
        gold_prior_cache: Optional shared question-only scores from the same model and scorer.
        reuse_trajectory_prefix: Reuse the llama.cpp scoring prefix after the first observation.
        progress: Display the per-run progress bar.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}")
    if perplexity and model.config.get("backend") == "llama_cpp":
        raise ValueError("Answer perplexity requires a Transformers model config, not llama_cpp.")
    if dataset not in DEFAULT_BUDGETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {', '.join(DEFAULT_BUDGETS)}.")
    if data is None:
        if dataset == "hotpotqa":
            data = load_hotpotqa(include_context=True)
        elif dataset == "gsm8k":
            data = load_gsm8k()
        else:
            data = load_gsm_plus(original=dataset == "gsm_plus_base")
            if n is None:
                n = GSM_PLUS_SAMPLE_SIZE
    if n is not None:
        data = data.sample(n, random_state=seed)

    if mode in AGENT_MODES and search_engine is None:
        search_engine = SearchEngine(kind="sparse", search_by="document", top_k=k)
    agent = ReActAgent(model, search_engine, max_steps=budget)
    agent.add_system_prompt(PROMPTS[mode])
    config = dict(zip(CONFIG, (model.config["model"], dataset, mode, k, budget)))

    records = []
    total = len(data)
    correct_sum = 0
    f1_sum = 0.0
    em_sum = 0.0
    failed_sum = 0

    bar = tqdm(data.iterrows(), total=total, desc=f"{dataset} {mode}", disable=not progress)
    for done, (_, row) in enumerate(bar, start=1):
        result = agent.ask(row["question"], mode=mode)
        scored = score_run(result, row, dataset)
        if dataset in GSM_PLUS_DATASETS:
            scored["pair_id"] = int(row["pair_id"])
        if perplexity:
            scored.update(_answer_perplexities(model, result, row["answer"]))
        if trajectory:
            scored.update(_gold_trajectory(
                model, result, row["question"], row["answer"], agent.system_prompts,
                prior_cache=gold_prior_cache, reuse_prefix=reuse_trajectory_prefix,
            ))
        record = config | scored
        if on_record is not None:
            on_record(record)
        records.append(record)

        correct_sum += int(scored["correct"])
        failed_sum += int(scored["failed_action"])
        status = "OK" if scored["correct"] else "WRONG"
        invalid_action_run_pct = 100 * failed_sum / done
        invalid_status = f"invalid action runs={invalid_action_run_pct:.1f}%"

        if dataset == "hotpotqa":
            f1_sum += float(scored["f1"])
            em_sum += float(scored["em"])
            avg_f1 = 100 * f1_sum / done
            avg_em = 100 * em_sum / done
            bar.set_postfix_str(
                f"last={status} | F1={avg_f1:.1f}% EM={avg_em:.1f}% | {invalid_status}"
            )
            if verbose:
                tqdm.write(
                    f"[{done}/{total}] {status:<5} | f1={scored['f1']:.2f} em={int(scored['em'])} "
                    f"| term={scored['termination']} act={scored['actions']} "
                    f"| pred={scored['prediction']!r} gold={scored['gold']!r} "
                    f"| running F1={avg_f1:.1f}% EM={avg_em:.1f}%"
                )
        else:
            acc = 100 * correct_sum / done
            bar.set_postfix_str(
                f"last={status} | acc={acc:.1f}% ({correct_sum}/{done}) | {invalid_status}"
            )
            if verbose:
                tqdm.write(
                    f"[{done}/{total}] {status:<5} | term={scored['termination']} act={scored['actions']} "
                    f"| pred={scored['prediction']!r} gold={scored['gold']!r} "
                    f"| running acc={acc:.1f}% ({correct_sum}/{done})"
                )
    return pd.DataFrame(records)


def save_results(df: pd.DataFrame, directory: str | Path = RESULTS_DIR) -> Path:
    """
    Save one `evaluate` run as CSV named by date, time and configuration, e.g.
    `2026-11-21_15-30_Qwen2.5-3B-Instruct-4bit_gsm8k_focused_react_k2_b9.csv`.
    """
    run = df.iloc[0]
    name = "_".join([
        datetime.now().strftime("%Y-%m-%d_%H-%M"), run["model"].split("/")[-1],
        run["dataset"], run["mode"], f"k{run['k']}", f"b{run['budget']}",
    ])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for index in count():
        suffix = f"_{index}" if index else ""
        path = directory / f"{name}{suffix}.csv"
        try:
            output = path.open("x", encoding="utf-8", newline="")
        except FileExistsError:
            continue
        try:
            with output:
                df.to_csv(output, index=False)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the rows of `evaluate` (or several concatenated) per configuration."""
    summaries = []
    for values, runs in df.groupby(CONFIG, sort=False):
        summary = dict(zip(CONFIG, values))
        summary.update(
            questions=len(runs),
            invalid_action_run_pct=100 * runs["failed_action"].sum() / len(runs),
            seconds=runs["seconds"].mean(),
            input_tokens=runs["input_tokens"].mean(),
            output_tokens=runs["output_tokens"].mean(),
            actions_all=runs["actions"].mean(),
            actions_correct=runs.loc[runs["correct"].astype(bool), "actions"].mean(),
        )
        if summary["dataset"] == "hotpotqa":
            summary.update({m: 100 * runs[m].mean() for m in ("em", "precision", "recall", "f1")})
            searches = runs["searches"].sum()
            summary["gold_search_pct"] = (
                100 * runs["gold_searches"].sum() / searches if searches else float("nan")
            )
            coverage = runs.get("supporting_document_coverage", pd.Series(dtype=float)).dropna()
            summary["supporting_document_coverage_pct"] = 100 * coverage.mean()
            summary["all_supporting_documents_pct"] = 100 * coverage.eq(1).mean()
        else:
            summary["accuracy"] = 100 * runs["correct"].mean()
        for column in ("tool_calls", "repeated_tool_attempts"):
            summary[column] = runs[column].mean() if column in runs else float("nan")
        gains = runs.get("final_gain_bits", pd.Series(dtype=float))
        summary["mean_final_gain_bits"] = gains.mean()
        summary["scored_questions"] = gains.count()
        summaries.append(summary)
    return pd.DataFrame(summaries)


def summarize_terminations(df: pd.DataFrame) -> pd.DataFrame:
    """Count observed termination reasons as a percentage of all runs in each config."""
    if df.empty or "termination" not in df:
        return pd.DataFrame()
    counts = df.groupby(CONFIG + ["termination"], sort=False).size().reset_index(name="runs")
    totals = df.groupby(CONFIG, sort=False).size().reset_index(name="total")
    counts = counts.merge(totals, on=CONFIG)
    counts["runs_pct"] = 100 * counts["runs"] / counts.pop("total")
    return counts


def summarize_paired_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Pair ReAct modes by ID first, then by exact text if either ID is missing.

    Text must be unique in each full mode. Unmatched and ambiguous counts
    are counts of runs across both modes, mutually exclusive from each other.
    """
    if df.empty or "correct" not in df:
        return pd.DataFrame()
    config = [column for column in CONFIG if column != "mode"]
    agents = df[df["mode"].isin(AGENT_MODES)].reset_index(drop=True)
    ids = agents.reindex(columns=["question_id", "id"]).replace("", None)
    agents = agents.assign(question_id=ids["question_id"].combine_first(ids["id"]))
    summaries = []
    for values, runs in agents.groupby(config, sort=False):
        if runs["mode"].nunique() != 2:
            continue
        outcomes = {
            (True, False): "focused_only_correct",
            (False, True): "react_only_correct",
            (True, True): "both_correct",
            (False, False): "neither_correct",
        }
        summary = dict(zip(config, values)) | dict.fromkeys(outcomes.values(), 0)
        matched = set()
        ambiguous = set()

        def pair(candidates: pd.DataFrame) -> None:
            correct = candidates.set_index("mode")["correct"]
            if correct.size == 2 and correct.notna().all():
                outcome = (bool(correct["focused_react"]), bool(correct["react"]))
                summary[outcomes[outcome]] += 1
                matched.update(candidates.index)

        for _, candidates in runs.groupby("question_id", sort=False):
            if candidates["mode"].duplicated().any():
                ambiguous.update(candidates.index)
            else:
                pair(candidates)

        if "question" in runs:
            used = matched | ambiguous
            for _, candidates in runs.groupby("question", sort=False):
                if candidates["question_id"].notna().all():
                    continue
                remaining = candidates.drop(index=[idx for idx in candidates.index if idx in used])
                if not remaining["question_id"].isna().any():
                    continue
                if candidates["mode"].duplicated().any():
                    ambiguous.update(remaining.index)
                else:
                    pair(remaining)

        summaries.append(summary | {
            "matched_questions": len(matched) // 2,
            "unmatched_runs": len(runs) - len(matched) - len(ambiguous),
            "ambiguous_runs": len(ambiguous),
        })
    columns = config + [
        "matched_questions", "focused_only_correct", "react_only_correct",
        "both_correct", "neither_correct", "unmatched_runs", "ambiguous_runs",
    ]
    return pd.DataFrame(summaries, columns=columns)


def summary_companions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build the applicable companion tables from per-question results."""
    tables = {
        "Termination breakdown": summarize_terminations(df),
        "Paired ReAct vs Focused ReAct outcomes": summarize_paired_outcomes(df),
    }
    return {title: table for title, table in tables.items() if not table.empty}


PERCENT_COLUMNS = {
    "failed_action_pct",
    "invalid_action_run_pct",
    "accuracy",
    "em",
    "precision",
    "recall",
    "f1",
    "gold_search_pct",
    "supporting_document_coverage_pct",
    "all_supporting_documents_pct",
    "runs_pct",
}
HEADER_LABELS = {
    "actions_all": "Mean agent steps per run",
    "actions_correct": "Mean agent steps per correct run",
    "seconds": "Mean run time (s)",
    "input_tokens": "Mean input tokens per run",
    "output_tokens": "Mean output tokens per run",
    "tool_calls": "Mean tool calls per run",
    "repeated_tool_attempts": "Mean repeated tool attempts per run",
    "failed_action_pct": "failed_action (%)",
    "invalid_action_run_pct": "Runs ending on invalid action (%)",
    "accuracy": "accuracy (%)",
    "em": "Answer exact match (%)",
    "precision": "Answer token precision (%)",
    "recall": "Answer token recall (%)",
    "f1": "Answer token F1 (%)",
    "gold_search_pct": "Search calls hitting any supporting document (%)",
    "supporting_document_coverage_pct": "Mean supporting document coverage (%)",
    "all_supporting_documents_pct": "Questions retrieving all supporting documents (%)",
    "termination": "Termination reason",
    "runs": "Runs",
    "runs_pct": "Runs (%)",
    "matched_questions": "Matched questions",
    "focused_only_correct": "Focused-only correct",
    "react_only_correct": "ReAct-only correct",
    "both_correct": "Both correct",
    "neither_correct": "Neither correct",
    "unmatched_runs": "Unmatched runs",
    "ambiguous_runs": "Ambiguous runs",
}


def _format_cell(column: str, value) -> str:
    """Format one summary table cell cleanly for PNG export."""
    if pd.isna(value):
        return "-"
    if column in {"k", "budget", "questions", "scored_questions"}:
        return str(int(value))
    if isinstance(value, (int, float)):
        formatted = f"{value:.2f}".rstrip("0").rstrip(".")
        return f"{formatted}%" if column in PERCENT_COLUMNS else formatted
    return str(value)


def _load_table_fonts(size: int = 16):
    """Load clean TrueType fonts when available, falling back to Pillow's default."""
    from PIL import ImageFont

    candidates = [
        ("consolab.ttf", "consola.ttf"),
        ("segoeuib.ttf", "segoeui.ttf"),
        ("DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"),
        ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"),
    ]
    for bold_name, regular_name in candidates:
        try:
            title_font = ImageFont.truetype(bold_name, size + 4)
            bold_font = ImageFont.truetype(bold_name, size)
            regular_font = ImageFont.truetype(regular_name, size)
            return title_font, bold_font, regular_font
        except OSError:
            continue
    default = ImageFont.load_default()
    return default, default, default


def save_summary_png(
    summary: pd.DataFrame,
    path: str | Path = RESULTS_DIR / "summary.png",
    *,
    companions: dict[str, pd.DataFrame] | None = None,
) -> Path:
    """Render the summary and any companion tables into a PNG."""
    from PIL import Image, ImageDraw

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mode_rank = {"direct": 0, "cot": 1, "react": 2, "focused_react": 3}
    title_font, bold_font, regular_font = _load_table_fonts(size=15)

    # Each dataset section includes only the applicable metrics.
    sections: list[tuple[str, list[str], list[list[str]], list[str]]] = []
    for dataset, group in summary.groupby("dataset", sort=True):
        ordered = group.assign(
            _mode_rank=group["mode"].map(lambda m: mode_rank.get(m, 99))
        ).sort_values(["model", "k", "budget", "_mode_rank", "mode"])
        ordered = ordered.drop(columns=["_mode_rank"])

        columns = [
            col for col in ordered.columns
            if col != "dataset" and ordered[col].notna().any()
        ]
        rows = [
            [_format_cell(col, row[col]) for col in columns]
            for _, row in ordered.iterrows()
        ]
        models = ordered["model"].tolist()
        sections.append((f"{str(dataset).upper()} Evaluation Summary", columns, rows, models))
    for title, table in (companions or {}).items():
        columns = table.columns.tolist()
        rows = [
            [_format_cell(col, row[col]) for col in columns]
            for _, row in table.iterrows()
        ]
        sections.append((title, columns, rows, table["model"].tolist()))

    pad_x, pad_y = 14, 9
    outer_pad = 24
    section_gap = 28
    title_height = 34
    header_line_height = 18
    row_height = 32

    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def text_width(text: str, font) -> int:
        box = measure.textbbox((0, 0), text, font=font)
        return int(box[2] - box[0])

    # Compute per-section column widths and overall canvas size.
    section_widths: list[list[int]] = []
    section_headers: list[tuple[list[list[str]], int]] = []
    total_width = 0
    total_height = outer_pad
    for title, columns, rows, _ in sections:
        headers = [wrap(HEADER_LABELS.get(col, col), 19, break_long_words=False) for col in columns]
        header_height = 2 * pad_y + header_line_height * max(map(len, headers))
        section_headers.append((headers, header_height))
        widths = []
        for idx, lines in enumerate(headers):
            w = max(text_width(line, bold_font) for line in lines)
            for row in rows:
                w = max(w, text_width(row[idx], regular_font))
            widths.append(w + 2 * pad_x)
        section_widths.append(widths)
        total_width = max(total_width, max(sum(widths), text_width(title, title_font)) + 2 * outer_pad)
        total_height += title_height + header_height + len(rows) * row_height + section_gap
    total_height = total_height - section_gap + outer_pad

    img = Image.new("RGB", (total_width, total_height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    text_cols = {"model", "dataset", "mode", "termination"}
    y = outer_pad
    for (title, columns, rows, models), widths, (headers, header_height) in zip(
        sections, section_widths, section_headers
    ):
        table_w = sum(widths)
        x0 = outer_pad

        # Section title
        draw.text((x0, y + 4), title, fill="#111827", font=title_font)
        y += title_height

        # Header row
        draw.rectangle([x0, y, x0 + table_w, y + header_height], fill="#1F2937")
        x = x0
        for col, w, lines in zip(columns, widths, headers):
            for index, line in enumerate(lines):
                tw = text_width(line, bold_font)
                tx = x + pad_x if col in text_cols else x + w - pad_x - tw
                ty = y + pad_y + index * header_line_height
                draw.text((tx, ty), line, fill="#FFFFFF", font=bold_font)
            x += w
        y += header_height

        # Data rows
        prev_model = None
        for row_idx, (row, model_name) in enumerate(zip(rows, models)):
            bg = "#F9FAFB" if row_idx % 2 else "#FFFFFF"
            draw.rectangle([x0, y, x0 + table_w, y + row_height], fill=bg)
            x = x0
            for col, val, w in zip(columns, row, widths):
                tw = text_width(val, regular_font)
                tx = x + pad_x if col in text_cols else x + w - pad_x - tw
                draw.text((tx, y + pad_y - 1), val, fill="#111827", font=regular_font)
                draw.line([(x, y), (x, y + row_height)], fill="#E5E7EB", width=1)
                x += w
            draw.line([(x0 + table_w, y), (x0 + table_w, y + row_height)], fill="#E5E7EB", width=1)

            # Stronger horizontal divider when switching models
            border_color = "#9CA3AF" if (prev_model is not None and model_name != prev_model) else "#E5E7EB"
            border_width = 2 if (prev_model is not None and model_name != prev_model) else 1
            draw.line([(x0, y), (x0 + table_w, y)], fill=border_color, width=border_width)
            prev_model = model_name
            y += row_height

        # Outer border around table
        top_y = y - len(rows) * row_height - header_height
        draw.rectangle([x0, top_y, x0 + table_w, y], outline="#9CA3AF", width=1)
        y += section_gap

    tmp = path.with_suffix(".tmp.png")
    img.save(tmp, format="PNG")
    tmp.replace(path)
    return path


def save_summary(
    summary: pd.DataFrame,
    directory: str | Path = RESULTS_DIR,
    stem: str = "summary",
    *,
    companions: dict[str, pd.DataFrame] | None = None,
) -> tuple[Path, Path]:
    """Save an aggregated summary DataFrame as both CSV and PNG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{stem}.csv"
    tmp_csv = csv_path.with_suffix(".tmp")
    summary.to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)
    png_path = save_summary_png(summary, directory / f"{stem}.png", companions=companions)
    return csv_path, png_path


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(
    argv: list[str] | None = None,
    *,
    load_model: Callable[[str], LanguageModel] = LanguageModel,
    model_choices: tuple[str, ...] | None = None,
    output_dir: Path = RESULTS_DIR,
) -> None:
    """Run one evaluation from the terminal and save its per-question results."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "model",
        choices=model_choices,
        help="local model to run" if model_choices else "path to a model config JSON",
    )
    parser.add_argument("--dataset", required=True, choices=DEFAULT_BUDGETS)
    parser.add_argument("--mode", choices=sorted(MODES), default="react")
    parser.add_argument("-k", "--k", type=positive_int, default=3, help="paragraphs per search (default: 3)")
    parser.add_argument("--budget", type=positive_int, help="action budget (default: 7 for HotpotQA, 9 for math datasets)")
    parser.add_argument(
        "--n", type=positive_int,
        help="sample size (default: 500 for GSM-Plus and its paired baseline, full split otherwise)",
    )
    parser.add_argument("--seed", type=int, default=0, help="question sampling seed (default: 0)")
    parser.add_argument("--output-dir", type=Path, default=output_dir, help="directory for per-question CSVs")
    parser.add_argument("--verbose", action="store_true", help="print per-question outcome and running metrics")
    parser.add_argument("--perplexity", action="store_true", help="score the final and gold answers (Transformers only)")
    parser.add_argument(
        "--trajectory", action="store_true",
        help="score the gold answer at the question-only prior and after each observation",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if model_choices is None and not Path(args.model).is_file():
        parser.error(f"model config file does not exist: {args.model}")

    budget = args.budget if args.budget is not None else DEFAULT_BUDGETS[args.dataset]
    model = load_model(args.model)
    if args.perplexity and model.config.get("backend") == "llama_cpp":
        parser.error("--perplexity requires a Transformers model config, not llama_cpp")
    frame = evaluate(
        model, args.dataset, args.k, budget,
        mode=args.mode, n=args.n, seed=args.seed, verbose=args.verbose,
        perplexity=args.perplexity, trajectory=args.trajectory,
    )
    path = save_results(frame, args.output_dir)
    summary = summarize(frame)
    companions = summary_companions(frame)
    csv_path, png_path = save_summary(
        summary, args.output_dir, stem=f"{path.stem}_summary", companions=companions
    )
    print(summary.dropna(axis=1, how="all").rename(columns=HEADER_LABELS).round(3).to_string(index=False))
    for title, table in companions.items():
        print(f"\n{title}")
        print(table.rename(columns=HEADER_LABELS).round(3).to_string(index=False))
    print(f"Saved {len(frame)} results to {path}")
    print(f"Saved summary to {csv_path} and {png_path}")


if __name__ == "__main__":
    main()
