"""Regrade the saved Q6_K answers and rebuild the published result files."""

import argparse
import ast
import json
import operator
import re
import sqlite3
import tempfile
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import pandas as pd

from reactagenthlt.evaluation import (
    CONFIG,
    THOUSANDS_COMMA,
    gsm8k_correct,
    save_summary_png,
    summarize,
    summary_companions,
)
from scripts import report_q6_experiments as report
from scripts import run_q6_experiments as sweep


DEFAULT_RESULTS = sweep.ROOT / "results" / "perplexity-q6-fast-n250-seed0"
ARITHMETIC = re.compile(r"[0-9+*/.()\s-]+", re.ASCII)
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
GRADE_RULE = (
    "Standalone arithmetic answers use their exact numerical value, with thousands separators "
    "removed and a trailing percent sign treated as a unit. Other saved math replies use "
    "the original last-number extraction rule. The original action-format check still applies."
)


def exact_value(expression: str, node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(ast.get_source_segment(expression, node))
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](exact_value(expression, node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return BINARY[type(node.op)](exact_value(expression, node.left), exact_value(expression, node.right))
    raise ValueError("Unsupported arithmetic")


def regraded_correct(prediction: str | None, gold: str) -> bool:
    text = THOUSANDS_COMMA.sub("", prediction or "").strip().removesuffix("%").rstrip()
    if not ARITHMETIC.fullmatch(text) or not any(symbol in text[1:] for symbol in "+-*/"):
        return gsm8k_correct(prediction, gold)
    try:
        return exact_value(text, ast.parse(text, mode="eval").body) == Fraction(gold)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return False


def revise_records(db: sqlite3.Connection) -> tuple[pd.DataFrame, list[dict]]:
    changes, records = [], []
    saved = db.execute("SELECT configuration, position, record FROM records").fetchall()
    with db:
        for config, position, raw in saved:
            record = json.loads(raw)
            records.append(record)
            if record["dataset"] not in ("gsm8k", "gsm_plus"):
                continue
            correct = regraded_correct(record["prediction"], record["gold"])
            if correct == record["correct"]:
                continue
            changes.append({
                "configuration": config,
                **{field: record[field] for field in ("dataset", "question_id", "prediction", "gold")},
                "original_correct": record["correct"],
                "correct": correct,
            })
            record["correct"] = correct
            db.execute(
                "UPDATE records SET record = ? WHERE configuration = ? AND position = ?",
                (json.dumps(record), config, position),
            )
    return pd.DataFrame(records), changes


def publish(results: Path) -> None:
    protocol = json.loads((results / "protocol.json").read_text(encoding="utf-8"))
    n = protocol["sample_size"]
    models = tuple(protocol["models"])
    expected = {case.name: n for case in sweep.matrix(models, protocol["default_datasets"])}
    source = results / "checkpoints.sqlite3"

    with (tempfile.TemporaryDirectory(dir=results) as temporary,
          closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original,
          closing(sqlite3.connect(":memory:")) as revised):
        if original.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("The original checkpoint database failed validation.")
        if dict(original.execute("SELECT configuration, COUNT(*) FROM records GROUP BY configuration")) != expected:
            raise ValueError("The original results do not contain the complete three-model experiment.")
        original.backup(revised)
        runs, changes = revise_records(revised)

        stage = Path(temporary)
        (stage / "per_question").mkdir()
        copyfile(results / "protocol.json", stage / "protocol.json")
        sweep.export_reports(revised, stage, n)
        correct_gains = runs["final_gain_bits"].where(runs["correct"])
        correct_summary = runs.assign(correct_gain_bits=correct_gains).groupby(CONFIG, sort=False).agg(
            mean_final_gain_bits_correct=("correct_gain_bits", "mean"),
            scored_correct_questions=("correct_gain_bits", "count"),
        ).reset_index()
        summary = summarize(runs).merge(correct_summary, on=CONFIG, validate="one_to_one")
        sweep.save_csv(summary, stage / "summary.csv")
        save_summary_png(
            summary.rename(columns=report.GAIN_LABELS), stage / "summary.png", companions=summary_companions(runs),
        )
        change_columns = ["configuration", "dataset", "question_id", "prediction", "gold", "original_correct", "correct"]
        sweep.save_csv(pd.DataFrame(changes, columns=change_columns), stage / "regrade_changes.csv")
        metadata = {
            "grading_rule": GRADE_RULE,
            "changed_grades": len(changes),
            "source_checkpoints_sha256": sweep.sha256(source),
            "regrade_script_sha256": sweep.sha256(Path(__file__)),
        }
        (stage / "regrade.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        report.generate(stage, models)

        with ZipFile(stage / "full-results.zip") as bundle:
            if bundle.testzip() is not None or not {"regrade.json", "regrade_changes.csv"} <= set(bundle.namelist()):
                raise ValueError("The rebuilt ZIP failed validation.")
        backup = results / "pre-regrade-results.zip"
        if not backup.exists():
            copyfile(results / "full-results.zip", backup)
        for file in sorted(stage.rglob("*")):
            if file.is_file() and file.name not in {"protocol.json", "full-results.zip"}:
                file.replace(results / file.relative_to(stage))
        (stage / "full-results.zip").replace(results / "full-results.zip")
        print(f"Regraded {len(runs):,} saved runs. Changed {len(changes)} grades.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    publish(parser.parse_args().results.resolve())
