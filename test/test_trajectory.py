"""Regression tests for scoring the gold answer along a ReAct run."""

import io
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

import pandas as pd
import torch

from reactagenthlt.evaluation import ANSWER_ONLY, evaluate, summarize, summarize_terminations
from reactagenthlt.language_model import (
    LanguageModel, LlamaCppLanguageModel, ScoringContextOverflow, TokenUsage,
)


def completion_error(status, error_type, message):
    body = json.dumps({"error": {"code": status, "type": error_type, "message": message}})
    return HTTPError("http://localhost:8080/completion", status, message, {}, io.BytesIO(body.encode()))


class TestTrajectory(unittest.TestCase):
    def test_reuses_only_shared_prior_and_consecutive_observation_prefixes(self):
        frame = pd.DataFrame([{"question": "What is four?", "answer": "4"}])
        model = Mock(config={"model": "fake"})
        replies = ["Action: Calculate[1+1]", "Action: Calculate[2+2]", "Action: Finish[4]"]
        model.generate.side_effect = [(reply, TokenUsage(1, 1)) for reply in replies * 2]
        model.answer_log_probability.return_value = (-math.log(2), 1)
        prior_cache = {}
        for _ in range(2):
            result = evaluate(
                model, "gsm8k", 3, 9, data=frame, search_engine=Mock(), trajectory=True,
                gold_prior_cache=prior_cache, reuse_trajectory_prefix=True, progress=False,
            )
            self.assertEqual(len(json.loads(result.iloc[0].gold_trajectory)), 3)
            self.assertEqual(result.iloc[0].prior_gold_tokens, 1)
        self.assertEqual(list(prior_cache), [("What is four?", "4")])
        self.assertEqual(
            [call.kwargs for call in model.answer_log_probability.call_args_list],
            [{}, {}, {"reuse_prefix": True}, {}, {"reuse_prefix": True}],
        )

    @patch("reactagenthlt.evaluation.SearchEngine")
    @patch("reactagenthlt.evaluation.load_gsm8k")
    def test_scoring_overflow_keeps_checkpoints_and_next_question(self, load, search):
        load.return_value = pd.DataFrame([
            {"question": "First question?", "answer": "97"},
            {"question": "Second question?", "answer": "98"},
        ])
        model = LlamaCppLanguageModel("http://localhost:8080", "fake")
        model.generate = Mock(side_effect=[
            (reply, TokenUsage(1, 1)) for reply in (
                "Action: Calculate[1+1]", "Action: Calculate[1+1]", "Action: Finish[97]",
                "Action: Calculate[2+2]", "Action: Finish[0]",
            )
        ])
        model._render = Mock(return_value="context")
        model._tokenize = Mock(side_effect=lambda text, *, add_special: [0, 1] if add_special else [2])

        def completion(logprob):
            return io.StringIO(json.dumps({
                "tokens_evaluated": 2,
                "completion_probabilities": [{
                    "id": 2, "logprob": logprob, "top_logprobs": [{"logprob": -0.1}],
                }],
            }))

        model._post = Mock(side_effect=[
            completion(-4 * math.log(2)), completion(-3 * math.log(2)),
            completion_error(400, "exceed_context_size_error", "request exceeds the available context size"),
            completion(-4 * math.log(2)), completion(-2 * math.log(2)),
        ])
        frame = evaluate(model, "gsm8k", 1, 3, trajectory=True)

        self.assertEqual(len(frame), 2)
        first, second = frame.itertuples(index=False)
        self.assertEqual(first.prediction, "97")
        self.assertTrue(first.correct)
        self.assertFalse(second.correct)
        self.assertEqual(first.termination, "finished")
        self.assertEqual(first.tool_calls, 2)
        self.assertEqual(first.repeated_tool_attempts, 1)
        checkpoints = json.loads(first.gold_trajectory)
        self.assertEqual([entry["index"] for entry in checkpoints], [0, 1])
        self.assertEqual(checkpoints[1]["action"], "Calculate")
        self.assertAlmostEqual(checkpoints[1]["gain_bits"], 1)
        self.assertEqual(first.prior_gold_ppl, checkpoints[0]["gold_ppl"])
        self.assertEqual(first.trajectory_error, "Scoring context exceeded at checkpoint 2")
        self.assertTrue(pd.isna(first.final_gold_ppl))
        self.assertTrue(pd.isna(first.final_gain_bits))
        self.assertTrue(pd.isna(second.trajectory_error))
        self.assertAlmostEqual(second.final_gold_ppl, 4)
        self.assertAlmostEqual(second.final_gain_bits, 2)
        summary = summarize(frame).iloc[0]
        self.assertEqual(summary.accuracy, 50)
        self.assertAlmostEqual(summary.mean_final_gain_bits, 2)
        self.assertEqual(summary.scored_questions, 1)
        self.assertEqual(summarize_terminations(frame).set_index("termination").loc["finished", "runs"], 2)

    @patch("reactagenthlt.evaluation.SearchEngine")
    @patch("reactagenthlt.evaluation.load_gsm8k")
    def test_prior_overflow_and_incompatible_server(self, load, search):
        load.return_value = pd.DataFrame([{"question": "Question?", "answer": "97"}])
        model = LlamaCppLanguageModel("http://localhost:8080", "fake")
        model.generate = Mock(return_value=("Action: Finish[97]", TokenUsage(1, 1)))
        model._render = Mock(return_value="context")
        model._tokenize = Mock(return_value=[1])
        model._post = Mock(return_value=io.StringIO('{"truncated": true}'))

        frame = evaluate(model, "gsm8k", 1, 1, trajectory=True)
        row = frame.iloc[0]
        self.assertTrue(row.correct)
        self.assertEqual(json.loads(row.gold_trajectory), [])
        self.assertEqual(row.trajectory_error, "Scoring context exceeded at checkpoint 0")
        self.assertTrue(pd.isna(row.prior_gold_ppl))
        self.assertTrue(pd.isna(row.final_gold_ppl))
        self.assertTrue(pd.isna(row.final_gain_bits))
        self.assertEqual(summarize(frame).iloc[0].scored_questions, 0)

        model._post.return_value = io.StringIO('{"content": "missing scoring metadata"}')
        with self.assertRaisesRegex(RuntimeError, "did not evaluate the full scoring prompt"):
            evaluate(model, "gsm8k", 1, 1, trajectory=True)

        for error in (
            completion_error(400, "invalid_request_error", "unsupported n_probs"),
            URLError("connection refused"),
            TypeError("unexpected scoring bug"),
        ):
            with self.subTest(error=error):
                model._post.side_effect = error
                with self.assertRaises(type(error)) as raised:
                    evaluate(model, "gsm8k", 1, 1, trajectory=True)
                self.assertIs(raised.exception, error)

    @patch("reactagenthlt.evaluation.SearchEngine")
    @patch("reactagenthlt.evaluation.load_gsm8k")
    def test_checkpoints_replay_observations_and_distinguish_repeats(self, load, search):
        question = "What is the final value?"
        load.return_value = pd.DataFrame([{"question": f" {question} ", "answer": "97"}])
        prior = [{"role": "user", "content": f"Question: {question}\n\n{ANSWER_ONLY}"}]
        for mode, n_observations, termination in (
            ("react", 3, "budget_exhausted"),
            ("focused_react", 2, "forced_finish"),
        ):
            with self.subTest(mode=mode):
                model = Mock(config={"model": "fake"})
                replies = [
                    "Thought: Count.\nAction: Calculate[1+1]",
                    "Action: Calculate[3+4]",
                    "Action: Calculate[1+1]",
                ]
                if mode == "focused_react":
                    replies.append("Action: Finish[prediction]")
                model.generate.side_effect = [(reply, TokenUsage(3, 4)) for reply in replies]

                def score(messages, answer):
                    self.assertEqual(model.generate.call_count, len(replies))
                    self.assertEqual(answer, "97")
                    index = model.answer_log_probability.call_count - 1
                    if index == 0:
                        self.assertEqual(messages, prior)
                    else:
                        generation_messages = model.generate.call_args_list[index - 1].args[0]
                        expected_observation = [2, 7, 2][index - 1]
                        self.assertEqual(messages, generation_messages + [
                            {"role": "assistant", "content": replies[index - 1]},
                            {"role": "user", "content": f"Observation: {expected_observation}\n\n{ANSWER_ONLY}"},
                        ])
                    self.assertNotIn("Finish[prediction]", str(messages))
                    return (index - 4) * math.log(2), 2

                model.answer_log_probability.side_effect = score
                frame = evaluate(model, "gsm8k", 1, 3, mode=mode, trajectory=True)
                row = frame.iloc[0]
                self.assertEqual(row.termination, termination)
                self.assertEqual(row.actions, len(replies))
                self.assertEqual(row.tool_calls, n_observations)
                self.assertEqual(row.repeated_tool_attempts, 1)
                trajectory = json.loads(row.gold_trajectory)
                self.assertEqual(len(trajectory), n_observations + 1)
                for index, entry in enumerate(trajectory):
                    self.assertEqual(entry["index"], index)
                    self.assertEqual(entry["action"], "Calculate" if index else None)
                    self.assertAlmostEqual(entry["gain_bits"], index)
                    self.assertAlmostEqual(entry["gold_ppl"], 2 ** ((4 - index) / 2))
                self.assertEqual(row.prior_gold_ppl, trajectory[0]["gold_ppl"])
                self.assertEqual(row.final_gold_ppl, trajectory[-1]["gold_ppl"])
                self.assertAlmostEqual(row.final_gain_bits, n_observations)
                summary = summarize(frame).iloc[0]
                self.assertAlmostEqual(summary.mean_final_gain_bits, n_observations)
                self.assertEqual(summary.scored_questions, 1)
                self.assertEqual(summary.tool_calls, n_observations)
                self.assertEqual(summary.repeated_tool_attempts, 1)

    @patch("reactagenthlt.evaluation.SearchEngine")
    @patch("reactagenthlt.evaluation.load_gsm8k")
    def test_no_observations_tool_errors_and_opt_in(self, load, search):
        load.return_value = pd.DataFrame([{"question": "Question?", "answer": "97"}])
        search.return_value.search.side_effect = RuntimeError("Search failed")
        for reply, tool_calls in [("Action: Finish[0]", 0), ("Action: Search[things]", 1)]:
            with self.subTest(reply=reply):
                model = Mock(config={"model": "fake"})
                model.generate.return_value = reply, TokenUsage(1, 1)
                model.answer_log_probability.return_value = -math.log(4), 1
                row = evaluate(model, "gsm8k", 1, 1, trajectory=True).iloc[0]
                self.assertEqual(model.answer_log_probability.call_count, 1)
                self.assertEqual(len(json.loads(row.gold_trajectory)), 1)
                self.assertEqual(row.prior_gold_ppl, row.final_gold_ppl)
                self.assertEqual(row.final_gain_bits, 0)
                self.assertEqual(row.tool_calls, tool_calls)

                model.answer_log_probability.reset_mock()
                plain = evaluate(model, "gsm8k", 1, 1)
                model.answer_log_probability.assert_not_called()
                self.assertNotIn("gold_trajectory", plain)
                self.assertEqual(plain.iloc[0].tool_calls, tool_calls)
                legacy = plain.drop(columns=["tool_calls", "repeated_tool_attempts"])
                self.assertEqual(summarize(legacy).iloc[0].scored_questions, 0)


class TestTrajectoryScorers(unittest.TestCase):
    def test_transformers_logprob_includes_first_token(self):
        model = LanguageModel.__new__(LanguageModel)
        model.reset_cache()
        model._render = Mock(return_value="context")
        model.tokenizer = Mock(return_value={"input_ids": torch.tensor([[0, 1]])})
        model.tokenizer.encode.return_value = [2, 3]
        logits = torch.tensor([[[1, 1, 3, 1], [1, 1, 1, 7]]]).float().log()
        model.model = Mock(
            device="cpu", config=SimpleNamespace(max_position_embeddings=3),
            return_value=SimpleNamespace(logits=logits),
        )
        score, length = model.answer_log_probability([], "gold")
        self.assertAlmostEqual(score, math.log(0.5) + math.log(0.7), places=6)
        self.assertEqual(length, 2)
        model.tokenizer.encode.assert_called_once_with("gold", add_special_tokens=False)
        self.assertEqual(model.model.call_args.kwargs["input_ids"].tolist(), [[0, 1, 2]])
        self.assertFalse(model.model.call_args.kwargs["use_cache"])

        model.model.reset_mock()
        model.model.config.max_position_embeddings = 2
        with self.assertRaises(ScoringContextOverflow):
            model.answer_log_probability([], "gold")
        model.model.assert_not_called()

    def test_llama_recognizes_explicit_context_errors(self):
        model = LlamaCppLanguageModel("http://localhost:8080", "fake")
        model._render = Mock(return_value="context")
        model._tokenize = Mock(return_value=[1])
        for status, error_type, message in (
            (400, "invalid_request_error", "the request exceeds the available context size. "
             "try increasing the context size or enable context shift"),
            (500, "server_error", "Context size has been exceeded."),
        ):
            with self.subTest(status=status):
                model._post = Mock(side_effect=completion_error(status, error_type, message))
                with self.assertRaises(ScoringContextOverflow):
                    model.answer_log_probability([], "gold")

    def test_llama_uses_target_logprobs_with_teacher_forced_prefix(self):
        model = LlamaCppLanguageModel("http://localhost:8080", "fake")
        model._render = Mock(return_value="context")
        model._tokenize = Mock(side_effect=[[2, 3], [0, 1]])
        model._sequence = [9]
        probes = []

        def post(route, payload):
            self.assertEqual(route, "/completion")
            self.assertFalse(payload["cache_prompt"])
            self.assertFalse(payload["post_sampling_probs"])
            self.assertEqual(payload["n_predict"], 1)
            probes.append(payload["prompt"].copy())
            target = payload["logit_bias"][0][0]
            return io.StringIO(json.dumps({
                "tokens_evaluated": len(payload["prompt"]),
                "completion_probabilities": [{
                    "id": target,
                    "logprob": -target * 10,
                    "top_logprobs": [{"id": 9, "logprob": -0.1}],
                }],
            }))

        model._post = Mock(side_effect=post)
        self.assertEqual(model.answer_log_probability([], "gold"), (-50, 2))
        self.assertEqual(probes, [[0, 1], [0, 1, 2]])
        self.assertEqual(model._sequence, [9])

    def test_llama_rejects_missing_target_probability(self):
        model = LlamaCppLanguageModel("http://localhost:8080", "fake")
        model._render = Mock(return_value="context")
        model._tokenize = Mock(side_effect=[[2], [0, 1]])
        model._post = Mock(return_value=io.StringIO(json.dumps({
            "tokens_evaluated": 2,
            "completion_probabilities": [{"id": 9, "logprob": -0.1}],
        })))
        with self.assertRaisesRegex(RuntimeError, "forced target"):
            model.answer_log_probability([], "gold")

    def test_llama_scores_the_answer_in_one_request_on_the_assigned_slot(self):
        model = LlamaCppLanguageModel(
            "http://localhost:8080", "fake", slot_id=1,
            single_request_scores=True, context_window=5,
        )
        model._render = Mock(return_value="context")
        model._tokenize = Mock(side_effect=[[2, 3], [0, 1]])
        model._post = Mock(return_value=io.StringIO(json.dumps({
            "tokens_evaluated": 2,
            "completion_probabilities": [
                {"id": target, "logprob": -target, "top_logprobs": [{"logprob": -0.1}]}
                for target in (2, 3)
            ],
        })))
        self.assertEqual(model.answer_log_probability([], "gold", reuse_prefix=True), (-5, 2))
        model._post.assert_called_once_with("/completion", {
            "prompt": [0, 1], "n_predict": 2, "temperature": 0, "n_probs": 1,
            "post_sampling_probs": False, "backend_sampling": False, "cache_prompt": True,
            "grammar": "root ::= <[2]> <[3]>", "id_slot": 1,
        })

        model._tokenize.side_effect = [[2, 3], [0, 1, 0, 1]]
        model._post.reset_mock()
        with self.assertRaises(ScoringContextOverflow):
            model.answer_log_probability([], "gold")
        model._post.assert_not_called()
