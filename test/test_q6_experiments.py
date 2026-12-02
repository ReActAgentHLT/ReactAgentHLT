import math
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

import pandas as pd

from reactagenthlt.language_model import GenerationContextOverflow, TokenUsage
from scripts import run_q6_experiments as sweep


class TestQ6Sweep(unittest.TestCase):
    def test_default_matrix_uses_shared_baselines_and_both_hotpot_settings(self):
        cases = sweep.matrix(sweep.MODELS, sweep.DEFAULT_DATASETS)
        self.assertEqual(len(cases), 42)
        self.assertEqual(len({case.name for case in cases}), len(cases))
        for case in cases:
            if case.dataset != "hotpotqa":
                self.assertEqual((case.k, case.budget), (3, 9))
            elif case.mode in sweep.BASELINES:
                self.assertEqual((case.k, case.budget), (3, 7))
            else:
                self.assertIn((case.k, case.budget), {(3, 7), (1, 15)})

    @patch.object(sweep, "N", 2)
    def test_retries_only_unsaved_questions_and_exports_checkpoints(self):
        case = sweep.Case("gemma", "gsm8k", "react", 3, 9)
        sample = pd.DataFrame([
            {"id": "a", "question": "What is two plus two?", "answer": "4"},
            {"id": "b", "question": "What is three plus three?", "answer": "6"},
        ])
        model = Mock(config={"model": sweep.MODELS["gemma"].alias, "backend": "llama_cpp"})
        model.answer_log_probability.return_value = (-math.log(2), 1)
        model.generate.side_effect = [
            ("Action: Calculate[2+2]", TokenUsage(2, 1)),
            ("Action: Finish[4]", TokenUsage(1, 1)),
            RuntimeError("transport failed"),
        ]
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            output = Path(directory)
            (output / "per_question").mkdir()
            db.execute(
                "CREATE TABLE records (configuration TEXT, position INTEGER, record TEXT, "
                "PRIMARY KEY (configuration, position))"
            )
            with self.assertRaisesRegex(RuntimeError, "transport failed"):
                sweep.run_case(db, case, [model], sample, Mock())
            self.assertEqual([row["question_id"] for row in sweep.saved_records(db, case)], ["a"])

            model.generate.reset_mock()
            model.generate.side_effect = [GenerationContextOverflow("Context exceeded")]
            sweep.run_case(db, case, [model], sample, Mock())
            self.assertEqual(model.generate.call_count, 1)
            self.assertIn(sample.loc[1, "question"], model.generate.call_args.args[0][-1]["content"])
            sweep.export_reports(db, output)

            rows = pd.read_csv(output / "per_question" / f"{case.name}.csv")
            self.assertEqual(rows["question_id"].tolist(), ["a", "b"])
            self.assertEqual(rows["termination"].tolist(), ["finished", "generation_context_overflow"])
            steps = pd.read_csv(output / "trajectory_steps.csv")
            self.assertEqual(steps["index"].tolist(), [0, 1, 0])
            self.assertEqual(steps.loc[1, "action"], "Calculate")
            self.assertTrue((output / "summary.png").is_file())

    def test_two_slots_resume_around_an_out_of_order_checkpoint(self):
        case = sweep.Case("gemma", "gsm8k", "direct", 3, 9)
        sample = pd.DataFrame([
            {"id": key, "question": f"Question {key}", "answer": "4"} for key in ("a", "b", "c")
        ])
        barrier = Barrier(2, timeout=5)

        def generate(messages, **kwargs):
            barrier.wait()
            return "Finish[4]", TokenUsage(2, 1)

        clients = [
            Mock(config={"model": sweep.MODELS["gemma"].alias, "backend": "llama_cpp"})
            for _ in range(2)
        ]
        for client in clients:
            client.generate.side_effect = generate
            client.answer_log_probability.return_value = (-math.log(2), 1)
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(
                "CREATE TABLE records (configuration TEXT, position INTEGER, record TEXT, "
                "PRIMARY KEY (configuration, position))"
            )
            db.execute("INSERT INTO records VALUES (?, 1, ?)", (case.name, '{"question_id":"b"}'))
            sweep.run_case(db, case, clients, sample, None, progress=False)
            self.assertEqual([row["question_id"] for row in sweep.saved_records(db, case)], ["a", "b", "c"])
