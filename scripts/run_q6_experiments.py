"""Prepare or run the paired 500-question Q6_K experiment matrix on Windows."""

import argparse
import hashlib
import json
import math
import platform
import socket
import sqlite3
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from tqdm import tqdm

from reactagenthlt.agents.prompts import PROMPTS
from reactagenthlt.evaluation import (
    CONFIG,
    DEFAULT_BUDGETS,
    evaluate,
    save_summary,
    summarize,
    summary_companions,
)
from reactagenthlt.language_model import LlamaCppLanguageModel
from reactagenthlt.preprocessing import (
    GSM_PLUS_REVISION,
    hotpotqa_corpus,
    load_gsm_plus,
    load_gsm8k,
    load_hotpotqa,
)
from reactagenthlt.tools import SearchEngine


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_BUILD = "12864"
PORT = 18080
N, SEED, DEFAULT_K, MAX_NEW_TOKENS = 500, 0, 3, 1024
BASELINES = ("direct", "cot")
AGENTS = ("react", "focused_react")
DEFAULT_DATASETS = ("hotpotqa", "gsm8k", "gsm_plus")


@dataclass(frozen=True)
class Model:
    weights: str
    alias: str
    context: int
    sha256: str


MODELS = {
    "gemma": Model(
        "gemma-2-2b-it-Q6_K.gguf", "gemma-2-2b-it-q6_k", 8192,
        "f82c5c2230a8b452221706461eb93203443373625d96a05912d4f96c845c2775",
    ),
    "qwen": Model(
        "qwen2.5-3b-instruct-q6_k.gguf", "qwen2.5-3b-instruct-q6_k", 32768,
        "12da1a5d3fa6905111d8798b00ed49e0f6425441598c8c41bb37a2c36d49d0f3",
    ),
    "lfm3": Model(
        "LFM3-1.7B-Q6_K.gguf", "lfm3-1.7b-q6_k", 32768,
        "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6",
    ),
}

DATA_FILES = {
    "hotpotqa": (
        "hotpotqa-validation.parquet", "hotpotqa/hotpot_qa/distractor/validation",
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    ),
    "gsm8k": (
        "gsm8k-test.parquet", "openai/gsm8k/main/test",
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    ),
    "gsm_plus": (
        "gsm-plus-test.jsonl", f"qintongli/GSM-Plus/test@{GSM_PLUS_REVISION}",
        "885c279bfa9cde767ea23f79fd462d566fa0dbf6af9f2dcf30c75aa94f3d4041",
    ),
}


@dataclass(frozen=True)
class Case:
    model: str
    dataset: str
    mode: str
    k: int
    budget: int

    @property
    def name(self) -> str:
        return f"{self.model}_{self.dataset}_{self.mode}_k{self.k}_b{self.budget}"


def matrix(models, datasets) -> list[Case]:
    cases = []
    for model in models:
        for dataset in datasets:
            budget = DEFAULT_BUDGETS[dataset]
            cases.extend(Case(model, dataset, mode, DEFAULT_K, budget) for mode in BASELINES + AGENTS)
            if dataset == "hotpotqa":
                cases.extend(Case(model, dataset, mode, 1, 15) for mode in AGENTS)
    return cases


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def load_samples(assets: Path, n: int = N) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    files = {}
    for dataset, (filename, _, digest) in DATA_FILES.items():
        path = assets / "evaluation" / "datasets" / filename
        verify_sha256(path, digest)
        files[dataset] = path
    hotpot = load_hotpotqa(include_context=True, path=files["hotpotqa"])
    gsm8k = load_gsm8k(path=files["gsm8k"])
    plus = load_gsm_plus(path=files["gsm_plus"])
    originals = load_gsm_plus(original=True, path=files["gsm_plus"])
    frames = {
        "hotpotqa": hotpot,
        "gsm8k": gsm8k.assign(id=gsm8k.index.astype(str)),
        "gsm_plus": plus.assign(id=plus["pair_id"].astype(str)),
        "gsm_plus_base": originals.assign(id=originals["pair_id"].astype(str)),
    }
    samples = {
        dataset: frame.sample(n, random_state=SEED).reset_index(drop=True)
        for dataset, frame in frames.items()
    }
    for dataset, sample in samples.items():
        if sample["id"].isna().any() or not sample["id"].is_unique:
            raise ValueError(f"Invalid sampled question IDs for {dataset}")
    if not samples["gsm_plus"]["pair_id"].equals(samples["gsm_plus_base"]["pair_id"]):
        raise ValueError("GSM-Plus sample IDs do not match the paired originals")
    return hotpot, samples


def server_path(assets: Path) -> Path:
    return assets / f"runtime-b{RUNTIME_BUILD}" / "llama-server.exe"


def validate_runtime(assets: Path, models: dict[str, Model]) -> str:
    binary = server_path(assets)
    runtime = subprocess.check_output(
        [binary, "--version"], stderr=subprocess.STDOUT, text=True, timeout=30
    ).strip()
    if f"build {RUNTIME_BUILD}," not in runtime:
        raise RuntimeError(f"Expected llama-server build {RUNTIME_BUILD}, got {runtime}")
    devices = subprocess.check_output(
        [binary, "--list-devices"], stderr=subprocess.STDOUT, text=True, timeout=30
    )
    if "Vulkan0:" not in devices:
        raise RuntimeError(f"Vulkan0 is unavailable. llama-server returned {devices.strip()}")
    for model in models.values():
        verify_sha256(assets / "models" / model.weights, model.sha256)
    return runtime


def protocol(
    runtime: str, samples: dict[str, pd.DataFrame], *,
    slots: int, cache_priors: bool, cache_trajectory: bool,
) -> dict:
    sources = sorted((ROOT / "reactagenthlt").rglob("*.py")) + [Path(__file__).resolve()]
    return {
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {file.relative_to(ROOT).as_posix(): sha256(file) for file in sources},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "rank-bm25")},
        "runtime": runtime,
        "device": "Vulkan0",
        "quantization": "Q6_K",
        "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "sample_seed": SEED,
        "sample_size": len(samples["hotpotqa"]),
        "retrieval_corpus": "Full HotpotQA distractor validation split, BM25 over titled passages",
        "trajectory": "Gold-answer perplexity at the question-only prior and after each tool observation",
        "scoring": "Single-request forced answer tokens with pre-sampling log probabilities",
        "reuse_scoring_prefix": cache_trajectory,
        "reuse_question_only_scores": cache_priors,
        "server_slots": slots,
        "models": {name: vars(model) for name, model in MODELS.items()},
        "data": {
            dataset: {"file": file, "source": source, "sha256": digest}
            for dataset, (file, source, digest) in DATA_FILES.items()
        },
        "sample_ids": {dataset: frame["id"].tolist() for dataset, frame in samples.items()},
        "default_datasets": list(DEFAULT_DATASETS),
        "configurations": [vars(case) for case in matrix(MODELS, DEFAULT_BUDGETS)],
    }


@contextmanager
def model_server(
    key: str, model: Model, assets: Path, output: Path, *,
    slots: int = 1, port: int = PORT, log_verbosity: int = 2,
):
    log_path = output / f"{key}-server.log"
    base_url = f"http://127.0.0.1:{port}"
    try:
        connection = socket.create_connection(("127.0.0.1", port), timeout=1)
    except (ConnectionRefusedError, TimeoutError):
        pass
    else:
        connection.close()
        raise RuntimeError(f"Port {port} is already in use")
    command = [
        server_path(assets), "--model", assets / "models" / model.weights, "--alias", model.alias,
        "--host", "127.0.0.1", "--port", str(port), "--offline",
        "--device", "Vulkan0", "--gpu-layers", "all", "--threads", "8",
        "--ctx-size", str(model.context * slots), "--parallel", str(slots), "--flash-attn", "auto",
        "--cont-batching", "--no-context-shift", "--log-verbosity", str(log_verbosity),
    ]
    if key == "lfm3":
        command.extend(["--reasoning", "off", "--chat-template-kwargs", '{"enable_thinking":false}'])
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"{base_url}/health", timeout=2) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"{model.alias} did not become ready. See {log_path}")
            with urlopen(f"{base_url}/v1/models", timeout=2) as response:
                names = {item["id"] for item in json.load(response)["data"]}
            if model.alias not in names:
                raise RuntimeError(f"Expected {model.alias} on port {port}, found {names}")
            with urlopen(f"{base_url}/slots", timeout=5) as response:
                context_by_slot = {item["id"]: item["n_ctx"] for item in json.load(response)}
            if context_by_slot != dict.fromkeys(range(slots), model.context):
                raise RuntimeError(f"Unexpected server slot contexts: {context_by_slot}")

            probe = LlamaCppLanguageModel(
                base_url, model.alias, max_new_tokens=8, slot_id=0,
                single_request_scores=True, context_window=model.context,
            )
            question = {"role": "user", "content": "Question: What is two plus two?\n"}
            reply, usage = probe.generate([{"role": "system", "content": PROMPTS["react"]}, question])
            logprob, tokens = probe.answer_log_probability([question], "4")
            if not reply.strip() or not usage.output_tokens or not tokens or not math.isfinite(logprob):
                raise RuntimeError(f"{model.alias} failed its generation and perplexity preflight")
            yield [
                LlamaCppLanguageModel(
                    base_url, model.alias, max_new_tokens=MAX_NEW_TOKENS, slot_id=index,
                    single_request_scores=True, context_window=model.context,
                )
                for index in range(slots)
            ]
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def saved_records(db: sqlite3.Connection, case: Case) -> list[dict]:
    rows = db.execute(
        "SELECT record FROM records WHERE configuration = ? ORDER BY position", (case.name,)
    )
    return [json.loads(row[0]) for row in rows]


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run_case(
    db, case: Case, clients, sample, engine, *,
    prior_cache=None, cache_trajectory=False, progress=True,
) -> None:
    saved = {
        position: json.loads(record)
        for position, record in db.execute(
            "SELECT position, record FROM records WHERE configuration = ?", (case.name,)
        )
    }
    expected_ids = sample["id"].tolist()
    if any(not 0 <= position < len(sample) or row["question_id"] != expected_ids[position]
           for position, row in saved.items()):
        raise ValueError(f"Checkpoint IDs differ from the sample for {case.name}")
    if progress:
        print(f"{case.name}: {len(saved)}/{len(sample)} already saved", flush=True)
    pending = iter(position for position in range(len(sample)) if position not in saved)

    def checkpoint(position: int, record: dict) -> None:
        if record["termination"] in {"model_error", "tool_error"}:
            raise RuntimeError(f"{case.name} question {record['question_id']}: {record['error']}")
        if record["question_id"] != expected_ids[position]:
            raise ValueError(f"Question order changed for {case.name} at row {position}")
        clean = {key: None if pd.isna(value) else value for key, value in record.items()}
        with db:
            db.execute("INSERT INTO records VALUES (?, ?, ?)", (case.name, position, json.dumps(clean)))

    def ask(client, question):
        client.reset_cache()
        return evaluate(
            client, case.dataset, case.k, case.budget, mode=case.mode, trajectory=True,
            data=question, search_engine=engine, progress=False, gold_prior_cache=prior_cache,
            reuse_trajectory_prefix=cache_trajectory,
        ).iloc[0].to_dict()

    with tqdm(total=len(sample), initial=len(saved), desc=case.name, disable=not progress) as bar:
        if len(clients) == 1:
            for position in pending:
                checkpoint(position, ask(clients[0], sample.iloc[position:position + 1]))
                bar.update()
            return

        with ThreadPoolExecutor(max_workers=len(clients)) as executor:
            jobs = {}

            def submit(client):
                position = next(pending, None)
                if position is not None:
                    job = executor.submit(ask, client, sample.iloc[position:position + 1])
                    jobs[job] = (client, position)

            for client in clients:
                submit(client)
            while jobs:
                done, _ = wait(jobs, return_when=FIRST_COMPLETED)
                for job in done:
                    client, position = jobs.pop(job)
                    checkpoint(position, job.result())
                    bar.update()
                    submit(client)


def export_reports(db: sqlite3.Connection, output: Path, n: int | None = None) -> None:
    n = N if n is None else n
    completed = []
    for case in matrix(MODELS, DEFAULT_BUDGETS):
        records = saved_records(db, case)
        if len(records) == n:
            frame = pd.DataFrame(records)
            save_csv(frame, output / "per_question" / f"{case.name}.csv")
            completed.append(frame)
    if not completed:
        return
    runs = pd.concat(completed, ignore_index=True)
    companions = summary_companions(runs)
    save_summary(summarize(runs), output, companions=companions)
    for title, filename in (
        ("Termination breakdown", "terminations.csv"),
        ("Paired ReAct vs Focused ReAct outcomes", "paired_react.csv"),
    ):
        if title in companions:
            save_csv(companions[title], output / filename)
    fields = CONFIG + ["question_id", "pair_id", "correct", "termination"]
    steps = [
        {**{field: row[field] for field in fields}, **checkpoint}
        for row in runs.reindex(columns=fields + ["gold_trajectory"]).to_dict("records")
        for checkpoint in json.loads(row["gold_trajectory"])
    ]
    save_csv(
        pd.DataFrame(steps, columns=fields + ["index", "action", "gold_ppl", "gain_bits"]),
        output / "trajectory_steps.csv",
    )


def run(
    assets: Path, output: Path, cases: list[Case], runtime: str, data, samples, *,
    slots: int, cache_priors: bool, cache_trajectory: bool,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "protocol.json"
    settings = protocol(runtime, samples, slots=slots,
                        cache_priors=cache_priors, cache_trajectory=cache_trajectory)
    n = settings["sample_size"]
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Protocol changed for {output}. Use a new --output directory.")
    else:
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest)

    (output / "per_question").mkdir(exist_ok=True)
    engines: dict[int, SearchEngine] = {}
    corpus = None
    with closing(sqlite3.connect(output / "checkpoints.sqlite3")) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS records (configuration TEXT, position INTEGER, record TEXT, "
            "PRIMARY KEY (configuration, position))"
        )
        try:
            for key, model in MODELS.items():
                pending = [
                    case for case in cases
                    if case.model == key and len(saved_records(db, case)) < n
                ]
                if not pending:
                    continue
                prior_cache = None
                if cache_priors:
                    prior_cache = {
                        (row["question"].strip(), row["gold"]): (row["prior_gold_logprob"], row["prior_gold_tokens"])
                        for case in matrix([key], DEFAULT_BUDGETS)
                        for row in saved_records(db, case)
                        if row["prior_gold_tokens"] is not None
                    }
                with model_server(key, model, assets, output, slots=slots) as clients:
                    for case in pending:
                        engine = None
                        if case.mode in AGENTS:
                            if corpus is None:
                                corpus = hotpotqa_corpus(data)
                            if case.k not in engines:
                                engines[case.k] = SearchEngine(top_k=case.k, corpus=corpus)
                            engine = engines[case.k]
                        run_case(db, case, clients, samples[case.dataset], engine,
                                 prior_cache=prior_cache, cache_trajectory=cache_trajectory)
        finally:
            export_reports(db, output, n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("plan", "check", "run"), default="plan")
    parser.add_argument("--model", choices=MODELS, action="append", help="select one or more local models")
    parser.add_argument("--dataset", choices=DEFAULT_BUDGETS, action="append", help="select one or more datasets")
    parser.add_argument("--assets", type=Path, default=ROOT.parent / "HLT_Project" / ".local-models")
    parser.add_argument("--n", type=int, default=N, help="sample size per dataset")
    parser.add_argument("--slots", type=int, choices=(1, 2), default=1, help="concurrent questions per model")
    parser.add_argument("--prior-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="reuse question-only scores across configurations")
    parser.add_argument("--trajectory-cache", action="store_true",
                        help="reuse matching prompt prefixes between trajectory checkpoints")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    if args.output is None:
        args.output = ROOT / "results" / f"perplexity-q6-fast-n{args.n}-seed{SEED}"
    models = {key: MODELS[key] for key in dict.fromkeys(args.model or MODELS)}
    datasets = tuple(dict.fromkeys(args.dataset or DEFAULT_DATASETS))
    cases = matrix(models, datasets)
    print(f"{len(cases)} configurations, {args.n} questions each, seed {SEED}, Q6_K, {args.slots} slot(s)")
    if args.command == "plan":
        for case in cases:
            print(case.name)
        return
    data, samples = load_samples(args.assets, args.n)
    runtime = validate_runtime(args.assets, models)
    print(f"Verified datasets, samples, selected GGUF weights, and llama-server b{RUNTIME_BUILD} with Vulkan.")
    if args.command == "run":
        import msvcrt

        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".run.lock").open("a+b") as lock:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"A sweep is already running in {args.output}") from error
            run(args.assets, args.output, cases, runtime, data, samples,
                slots=args.slots, cache_priors=args.prior_cache, cache_trajectory=args.trajectory_cache)


if __name__ == "__main__":
    main()
