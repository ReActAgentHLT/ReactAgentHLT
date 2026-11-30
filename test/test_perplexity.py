import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import torch

from reactagenthlt.evaluation import evaluate
from reactagenthlt.language_model import LanguageModel, TokenUsage


class TestAnswerPerplexity(unittest.TestCase):
    def test_scores_only_answer_tokens_in_separate_cache_free_passes(self):
        lm = LanguageModel.__new__(LanguageModel)
        lm.reset_cache()
        lm._prompt_length = 2
        lm._sequence = torch.tensor([[1, 2, 7, 8, 9]])
        lm._cache = Mock()
        lm._turn = Mock()
        sequence, cache, turn = lm._sequence, lm._cache, lm._turn
        lm.tokenizer = Mock()
        prefix = "Thought: X.\nAction: Finish"
        lm.tokenizer.decode.side_effect = lambda ids, **_: (
            "", prefix, prefix + "[Paris", prefix + "[Paris]",
        )[len(ids)]
        lm.tokenizer.encode.side_effect = lambda text, **_: {"[": [3], "Paris": [4, 5], "Rome": [6]}[text]

        def forward(*, input_ids, use_cache, logits_to_keep):
            self.assertFalse(use_cache)
            if logits_to_keep == 2:
                self.assertEqual(input_ids.tolist(), [[1, 2, 7, 3, 4]])
                weights = torch.ones(1, 2, 8)
                weights[0, 0, 4] = 7  # probability 1/2 for the first answer token
                weights[0, 1, 5] = 1  # probability 1/8 for the second
            else:
                self.assertEqual(input_ids.tolist(), [[1, 2, 7, 3]])
                weights = torch.ones(1, 1, 8)
                weights[0, 0, 6] = 7
            return SimpleNamespace(logits=weights.log())

        lm.model = Mock(side_effect=forward)
        final, gold = lm.answer_perplexities(prefix + "[", "Paris", "Rome")
        self.assertAlmostEqual(final, 4.0, places=5)
        self.assertAlmostEqual(gold, 2.0, places=5)
        self.assertIs(lm._sequence, sequence)
        self.assertIs(lm._cache, cache)
        self.assertIs(lm._turn, turn)

    @patch("reactagenthlt.evaluation.SearchEngine")
    @patch("reactagenthlt.evaluation.load_gsm8k")
    def test_evaluation_adds_only_answer_scores_and_leaves_failed_runs_blank(self, load, search):
        load.return_value = pd.DataFrame([
            {"question": "What is 2+3?", "answer": "5"},
            {"question": "What is 2+4?", "answer": "6"},
        ])
        model = Mock(config={"model": "fake"})
        model.generate.side_effect = [
            ("Thought: Calculate it.\nAction: Calculate[2+3]", TokenUsage(10, 4)),
            ("Thought: I can answer.\nAction: Finish[4]", TokenUsage(3, 4)),
            ("Malformed reply", TokenUsage(10, 2)),
        ]
        model.answer_perplexities.return_value = (1.25, 4.0)
        results = evaluate(model, "gsm8k", 2, 3, perplexity=True)
        model.answer_perplexities.assert_called_once_with("Thought: I can answer.\nAction: Finish[", "4", "5")
        self.assertEqual(model.generate.call_args_list[1].args[0][-1]["content"], "Observation: 5\n")
        for column, expected in (("final_answer_perplexity", 1.25), ("gold_answer_perplexity", 4.0)):
            self.assertEqual(results.loc[0, column], expected)
            self.assertTrue(math.isnan(results.loc[1, column]))

    def test_llama_cpp_is_rejected_before_loading_dataset(self):
        model = Mock(config={"model": "fake", "backend": "llama_cpp"})
        with patch("reactagenthlt.evaluation.load_gsm8k") as load:
            with self.assertRaisesRegex(ValueError, "Transformers"):
                evaluate(model, "gsm8k", 2, 3, perplexity=True)
        load.assert_not_called()
