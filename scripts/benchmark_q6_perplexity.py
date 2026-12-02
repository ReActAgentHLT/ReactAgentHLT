"""Compare forced-token perplexity scorers on three Vulkan questions per model."""

import argparse
import json
import math
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from reactagenthlt.evaluation import DEFAULT_BUDGETS, evaluate
from reactagenthlt.language_model import LlamaCppLanguageModel, ScoringContextOverflow
from reactagenthlt.preprocessing import hotpotqa_corpus
from reactagenthlt.tools import SearchEngine
from scripts.run_q6_experiments import (
    DEFAULT_DATASETS,
    DEFAULT_K,
    MAX_NEW_TOKENS,
    MODELS,
    ROOT,
    load_samples,
    server_path,
    validate_runtime,
)


PORT = 18081
BASE_URL = f"http://127.0.0.1:{PORT}"


@contextmanager
def vulkan_server(key, model, assets: Path, output: Path):
    log_path = output / f"{key}-server.log"
    with socket.socket() as test_socket:
        test_socket.bind(("127.0.0.1", PORT))
    command = [
        server_path(assets), "--model", assets / "models" / model.weights, "--alias", model.alias,
        "--host", "127.0.0.1", "--port", str(PORT), "--offline",
        "--device", "Vulkan0", "--gpu-layers", "all", "--threads", "8",
        "--ctx-size", str(model.context), "--parallel", "1", "--flash-attn", "auto",
        "--no-context-shift", "--log-verbosity", "4",
    ]
    if key == "lfm3":
        command.extend(["--reasoning", "off", "--chat-template-kwargs", '{"enable_thinking":false}'])
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"{BASE_URL}/health", timeout=2) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"{model.alias} did not become ready. See {log_path}")
            with urlopen(f"{BASE_URL}/v1/models", timeout=2) as response:
                if model.alias not in {item["id"] for item in json.load(response)["data"]}:
                    raise RuntimeError(f"Unexpected model on port {PORT}")
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
            if layers is None or layers[1] != layers[2] or "AMD Radeon RX 6700" not in log_text:
                raise RuntimeError(f"Unable to confirm complete Vulkan offload. See {log_path}")
            print(f"{model.alias}: {layers[1]}/{layers[2]} layers on Radeon RX 6700", flush=True)
            yield int(layers[1])
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


class CompareScorers(LlamaCppLanguageModel):
    def __init__(self, alias: str):
        super().__init__(BASE_URL, alias, max_new_tokens=MAX_NEW_TOKENS)
        self.checkpoints = []

    def score_tokens(self, prompt, answer_ids, *, cache_prompt=False, **constraint):
        completion = self._scoring_completion({
            "prompt": prompt,
            "n_predict": len(answer_ids),
            "temperature": 0,
            "n_probs": 1,
            "post_sampling_probs": False,
            "backend_sampling": False,
            "cache_prompt": cache_prompt,
            **constraint,
        })
        if completion.get("truncated"):
            raise ScoringContextOverflow("Scoring context window exceeded.")
        if completion.get("tokens_evaluated") != len(prompt):
            raise RuntimeError("Scorer did not evaluate the full prompt")
        probabilities = completion.get("completion_probabilities", [])
        if [item.get("id") for item in probabilities] != answer_ids:
            raise RuntimeError("Scorer did not return the exact forced answer IDs")
        logprobs = []
        for item in probabilities:
            logprob = item["logprob"]
            best = item["top_logprobs"][0]["logprob"]
            if not -3.4028234663852886e38 < logprob <= best <= 0:
                raise RuntimeError("Invalid pre-sampling token log probability")
            logprobs.append(logprob)
        return logprobs, completion["timings"]["prompt_n"]

    def replay(self, prefix, answer_ids, *, cached):
        logprobs, processed = [], 0
        for index, token in enumerate(answer_ids):
            scores, computed = self.score_tokens(
                prefix + answer_ids[:index], [token],
                cache_prompt=cached and index > 0, logit_bias=[[token, 1_000_000]],
            )
            logprobs.extend(scores)
            processed += computed
        return logprobs, processed

    def answer_log_probability(self, messages, answer):
        start = time.perf_counter()
        answer_ids = self._tokenize(answer, add_special=False)
        if not answer_ids:
            raise ValueError("Cannot score an empty answer")
        prefix = self._tokenize(self._render(messages), add_special=True)
        prepare_time = time.perf_counter() - start
        grammar = "root ::= " + " ".join(f"<[{token}]>" for token in answer_ids)
        scorers = {
            "replay": lambda: self.replay(prefix, answer_ids, cached=False),
            "combined": lambda: self.score_tokens(prefix, answer_ids, grammar=grammar),
            "cached": lambda: self.replay(prefix, answer_ids, cached=True),
        }
        order = list(scorers)
        if len(self.checkpoints) % 2:
            order[0], order[1] = order[1], order[0]
        data = {
            "prompt_tokens": len(prefix),
            "answer_tokens": len(answer_ids),
            "answer_token_ids": json.dumps(answer_ids),
            "prepare_seconds": prepare_time,
        }
        results = {}
        for name in order:
            start = time.perf_counter()
            scores, processed = scorers[name]()
            data[f"{name}_seconds"] = time.perf_counter() - start + prepare_time
            data[f"{name}_prompt_tokens"] = processed
            data[f"{name}_logprobs"] = json.dumps(scores)
            data[f"{name}_logprob"] = math.fsum(scores)
            data[f"{name}_ppl"] = math.exp(-data[f"{name}_logprob"] / len(answer_ids))
            results[name] = scores
        for candidate in ("combined", "cached"):
            data[f"{candidate}_first_token_difference"] = abs(results[candidate][0] - results["replay"][0])
            data[f"{candidate}_max_token_difference"] = max(
                abs(a - b) for a, b in zip(results[candidate], results["replay"], strict=True)
            )
            data[f"{candidate}_ppl_change_pct"] = 100 * math.expm1(
                (data["replay_logprob"] - data[f"{candidate}_logprob"]) / len(answer_ids)
            )
        self.checkpoints.append(data)
        return data["replay_logprob"], len(answer_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT.parent / "HLT_Project" / ".local-models")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "perplexity-vulkan-pilot")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = validate_runtime(args.assets, MODELS)
    hotpot, samples = load_samples(args.assets)
    search = SearchEngine(top_k=DEFAULT_K, corpus=hotpotqa_corpus(hotpot))
    rows, questions, offload = [], [], {}
    for key, model in MODELS.items():
        with vulkan_server(key, model, args.assets, args.output) as layers:
            offload[key] = layers
            client = CompareScorers(model.alias)
            for dataset in DEFAULT_DATASETS:
                print(f"Comparing {key} {dataset}", flush=True)
                client.reset_cache()
                client.checkpoints.clear()
                frame = evaluate(
                    client, dataset, DEFAULT_K, DEFAULT_BUDGETS[dataset], mode="react",
                    data=samples[dataset].iloc[:1], search_engine=search, trajectory=True,
                )
                question = frame.iloc[0].to_dict()
                if question["trajectory_error"] or question["termination"] in {"model_error", "tool_error"}:
                    raise RuntimeError(f"Incomplete pilot run for {key} {dataset}")
                checkpoints = json.loads(question["gold_trajectory"])
                if len(checkpoints) != len(client.checkpoints):
                    raise RuntimeError(f"Missing scores for {key} {dataset}")
                for checkpoint, metrics in zip(checkpoints, client.checkpoints, strict=True):
                    rows.append({
                        "model": key, "dataset": dataset, "question_id": question["question_id"],
                        "checkpoint": checkpoint["index"], "action": checkpoint["action"], **metrics,
                    })
                questions.append({"model_key": key, **question})
                pd.DataFrame(rows).to_csv(args.output / "checkpoints.csv", index=False)
                pd.DataFrame(questions).to_csv(args.output / "questions.csv", index=False)
    results = pd.DataFrame(rows)
    summaries = []
    for key, group in results.groupby("model", sort=False):
        summary = {
            "model": key,
            "layers_on_gpu": offload[key],
            "questions": group["dataset"].nunique(),
            "checkpoints": len(group),
            "multitoken_checkpoints": group["answer_tokens"].gt(1).sum(),
            "replay_seconds": group["replay_seconds"].sum(),
            "replay_prompt_tokens": group["replay_prompt_tokens"].sum(),
        }
        for candidate in ("combined", "cached"):
            summary[f"{candidate}_seconds"] = group[f"{candidate}_seconds"].sum()
            summary[f"{candidate}_prompt_tokens"] = group[f"{candidate}_prompt_tokens"].sum()
            summary[f"{candidate}_speedup"] = summary["replay_seconds"] / summary[f"{candidate}_seconds"]
            summary[f"{candidate}_ppl_abs_median_pct"] = group[f"{candidate}_ppl_change_pct"].abs().median()
            summary[f"{candidate}_ppl_abs_max_pct"] = group[f"{candidate}_ppl_change_pct"].abs().max()
            summary[f"{candidate}_first_token_max_difference"] = group[f"{candidate}_first_token_difference"].max()
        summaries.append(summary)
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.output / "summary.csv", index=False)
    (args.output / "runtime.txt").write_text(runtime + "\n", encoding="utf-8")
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
