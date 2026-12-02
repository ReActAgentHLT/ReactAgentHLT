"""Time cached and two-slot Q6_K runs on matched small samples."""

import argparse
import hashlib
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

from reactagenthlt.evaluation import DEFAULT_BUDGETS
from reactagenthlt.preprocessing import hotpotqa_corpus
from reactagenthlt.tools import SearchEngine
from scripts.run_q6_experiments import (
    MODELS,
    ROOT,
    Case,
    load_samples,
    model_server,
    run_case,
    saved_records,
    validate_runtime,
)


def measure(key, clients, samples, engine, *, phase, use_cache):
    cases = [
        Case(key, "hotpotqa", "react", 3, 7),
        Case(key, "hotpotqa", "direct", 3, 7),
        Case(key, "gsm_plus", "react", 3, DEFAULT_BUDGETS["gsm_plus"]),
    ]
    events = []
    originals = [client._scoring_completion for client in clients]

    def observe(score, slot):
        def scoring(payload):
            start = time.perf_counter()
            reply = score(payload)
            seconds = time.perf_counter() - start
            prompt = json.dumps([payload["prompt"], payload["grammar"]]).encode()
            probabilities = reply.get("completion_probabilities", [])
            if not reply.get("truncated") and len(probabilities) == payload["n_predict"]:
                events.append({
                    "model": key, "phase": phase, "slot": slot,
                    "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
                    "cache_requested": payload["cache_prompt"], "score_seconds": seconds,
                    "prompt_tokens": len(payload["prompt"]),
                    "processed_prompt_tokens": reply["timings"]["prompt_n"],
                    "cached_tokens": reply["timings"]["cache_n"],
                    "gold_ppl": math.exp(-math.fsum(item["logprob"] for item in probabilities) / len(probabilities)),
                })
            return reply
        return scoring

    for client, score in zip(clients, originals, strict=True):
        client._scoring_completion = observe(score, client.slot_id)
    prior = {} if use_cache else None
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE records (configuration TEXT, position INTEGER, record TEXT, "
            "PRIMARY KEY (configuration, position))"
        )
        try:
            start = time.perf_counter()
            for case in cases:
                run_case(db, case, clients, samples[case.dataset], engine,
                         prior_cache=prior, cache_trajectory=use_cache, progress=False)
            duration = time.perf_counter() - start
        finally:
            for client, score in zip(clients, originals, strict=True):
                client._scoring_completion = score
        records = [
            {"model_key": key, "phase": phase, **row}
            for case in cases for row in saved_records(db, case)
        ]
    for row in records:
        if row["trajectory_error"] is not None:
            raise RuntimeError(f"Incomplete pilot trajectory: {key} {phase} {row['question_id']}")
    expected_priors = len(samples["gsm_plus"]) + len(samples["hotpotqa"])
    if prior is not None and len(prior) != expected_priors:
        raise RuntimeError(f"Expected {expected_priors} unique priors, got {len(prior)}")
    total_checkpoints = sum(len(json.loads(row["gold_trajectory"])) for row in records)
    saved_requests = len(samples["hotpotqa"]) if use_cache else 0
    if total_checkpoints - len(events) != saved_requests:
        raise RuntimeError("Unexpected number of suppressed scoring requests")
    metrics = {
        "model": key, "phase": phase, "slots": len(clients), "question_runs": len(records),
        "wall_seconds": duration, "checkpoints": total_checkpoints,
        "score_requests": len(events), "prior_requests_saved": saved_requests,
        "score_request_seconds": sum(row["score_seconds"] for row in events),
        "processed_prompt_tokens": sum(row["processed_prompt_tokens"] for row in events),
        "cached_tokens": sum(row["cached_tokens"] for row in events),
    }
    return metrics, records, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--assets", type=Path, default=ROOT.parent / "HLT_Project" / ".local-models")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "perplexity-optimization-pilot")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    models = {key: MODELS[key] for key in dict.fromkeys(args.model or MODELS)}
    runtime = validate_runtime(args.assets, models)
    (args.output / "runtime.txt").write_text(runtime + "\n", encoding="utf-8")
    hotpot, samples = load_samples(args.assets, 2)
    engine = SearchEngine(top_k=3, corpus=hotpotqa_corpus(hotpot))
    summary, runs, events = [], [], []
    for key, model in models.items():
        for slots in (1, 2):
            phases = ("serial_uncached", "serial_cached") if slots == 1 else ("batch_cached",)
            server_dir = args.output / f"slots-{slots}"
            server_dir.mkdir(exist_ok=True)
            with model_server(key, model, args.assets, server_dir, slots=slots,
                              port=18082 + slots, log_verbosity=4) as clients:
                log = (server_dir / f"{key}-server.log").read_text(encoding="utf-8", errors="replace")
                layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
                if not layers or layers[1] != layers[2] or "AMD Radeon RX 6700" not in log:
                    raise RuntimeError(f"Vulkan did not offload every layer for {key} with {slots} slot(s)")
                for phase in phases:
                    print(f"{key} {phase}", flush=True)
                    result, records, scores = measure(
                        key, clients, samples, engine, phase=phase, use_cache=phase != "serial_uncached",
                    )
                    summary.append(result)
                    runs.extend(records)
                    events.extend(scores)
                    pd.DataFrame(summary).to_csv(args.output / "timings.csv", index=False)
                    pd.DataFrame(runs).to_csv(args.output / "questions.csv", index=False)
                    pd.DataFrame(events).to_csv(args.output / "scoring_requests.csv", index=False)
                    print(f"  {result['wall_seconds']:.2f}s, {result['score_requests']} scores, "
                          f"{result['cached_tokens']:,} cached tokens", flush=True)


if __name__ == "__main__":
    main()
