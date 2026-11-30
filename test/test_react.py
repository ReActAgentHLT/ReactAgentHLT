import unittest
from functools import partial
from unittest.mock import Mock, patch

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, BatchEncoding, Gemma2Config, Qwen2Config
from transformers.generation import GenerateDecoderOnlyOutput

from reactagenthlt.agents.prompts import PROMPTS
from reactagenthlt.agents.react import ReActAgent, StepTrace, parse_action
from reactagenthlt.evaluation import (
    evaluate, gsm8k_correct, hotpotqa_scores, score_run, summarize,
    summarize_paired_outcomes, summarize_terminations,
)
from reactagenthlt.language_model import LanguageModel, TokenUsage
from reactagenthlt.preprocessing import hotpotqa_corpus, hotpotqa_supporting_documents
from reactagenthlt.tools import SearchEngine


def scripted_generator(*outputs):
    return Mock(side_effect=[(text, TokenUsage(5, 2)) for text in outputs])


def ask_with_script(question, generate, *, mode="react", **kwargs):
    agent = ReActAgent(Mock(generate=generate), **kwargs)
    agent.add_system_prompt(PROMPTS[mode])
    return agent.ask(question, mode=mode)


class TestExperimentRules(unittest.TestCase):
    def test_prompts_share_example_questions_and_answers(self):
        questions = answers = None
        for mode, prompt in PROMPTS.items():
            with self.subTest(mode=mode):
                example_questions = [line for line in prompt.splitlines() if line.startswith("Question: ")]
                example_answers = [line.removeprefix("Action: ") for line in prompt.splitlines()
                                   if line.startswith(("Finish[", "Action: Finish["))]
                self.assertEqual(len(example_questions), 4)
                self.assertEqual(len(example_answers), 4)
                if questions is None:
                    questions, answers = example_questions, example_answers
                self.assertEqual(example_questions, questions)
                self.assertEqual(example_answers, answers)

    def test_baselines_are_closed_book(self):
        for mode, text in [("direct", "Finish[Rome]"), ("cot", "It is in Italy.\nFinish[Rome]")]:
            with self.subTest(mode=mode):
                generate = scripted_generator(text)
                search = Mock(spec=SearchEngine)
                result = ask_with_script(
                    "What is the capital of Italy?", generate, mode=mode, search_engine=search,
                )
                messages = generate.call_args.args[0]
                self.assertEqual(messages, [
                    {"role": "system", "content": PROMPTS[mode]},
                    {"role": "user", "content": "Question: What is the capital of Italy?\n"},
                ])
                self.assertNotIn("Search[", messages[0]["content"])
                search.search.assert_not_called()
                self.assertEqual(
                    hotpotqa_scores(result.answer, "the Rome!"),
                    {"em": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
                )

    def test_focused_react_adds_reminder_and_early_stop_to_react(self):
        for mode in ("react", "focused_react"):
            with self.subTest(mode=mode):
                generate = scripted_generator(
                    "Thought: Calculate in parts.\nStart with the sum.\nAction: Calculate[ 2 + 3 ]",
                    "Action: Calculate[1 + 1]",
                    "Action: Calculate[2 + 3]",
                    "Action: Finish[+5.00]",
                )
                result = ask_with_script("What is 2 + 3?", generate, mode=mode)
                history = [call.args[0] for call in generate.call_args_list]
                prompts = [messages[-1]["content"] for messages in history]
                self.assertEqual(
                    [message["role"] for message in history[-1]],
                    ["system"] + ["user", "assistant"] * 3 + ["user"],
                )
                forced = mode == "focused_react"
                self.assertEqual("Original question:" in prompts[0], forced)
                self.assertIn("Observation: 5", prompts[1])
                self.assertEqual(result.steps[0].raw_argument, " 2 + 3 ")
                self.assertTrue(result.steps[2].repeated)
                self.assertEqual(result.steps[-1].forced, forced)
                if forced:
                    self.assertTrue(prompts[-1].endswith("Action: Finish[answer]"))
                    self.assertEqual(
                        sum("Observation: 5" in message["content"] for message in history[-1]),
                        1,
                    )
                self.assertEqual(sum(not s.forced for s in result.steps), 3 if forced else 4)
                self.assertEqual(sum(s.tool_called for s in result.steps), 2 if forced else 3)
                self.assertEqual(result.token_usage.input_tokens, 20)
                self.assertEqual(result.token_usage.output_tokens, 8)
                self.assertTrue(gsm8k_correct(result.answer, "5"))

    def test_default_budget_and_extra_finish_call(self):
        outputs = [f"Action: Calculate[{n}+1]" for n in range(9)]
        generate = scripted_generator(*outputs)
        result = ask_with_script("Question?", generate, mode="focused_react")
        self.assertEqual(result.termination, "budget_exhausted")
        self.assertEqual(generate.call_count, 9)
        self.assertFalse(gsm8k_correct(result.answer, "1"))

        search = Mock(spec=SearchEngine)
        search.search.return_value = pd.DataFrame({"document": ["Evidence"]})
        outputs = [f"Action: Search[item {n}]" for n in range(6)]
        generate = scripted_generator(*outputs, "Action: Search[ITEM, 0!]", "Action: Finish[Rome]")
        result = ask_with_script("Question?", generate, mode="focused_react", search_engine=search)
        self.assertEqual(result.termination, "forced_finish")
        self.assertEqual(generate.call_count, 8)
        self.assertEqual(search.search.call_count, 6)
        self.assertEqual(result.steps[6].argument, "item 0")

    def test_invalid_replies_end_the_run_and_remain_available(self):
        examples = {
            "No command": "missing_action",
            "```\naction: calculate (2 + 3)\n```": "missing_action",
            "Action: Calculate(2 + 3)\nAction: Finish[5]": "multiple_actions",
            "Action: Calculate(2 + 3)": "malformed_action",
            "Thought: I can guess.\nObservation: 5\nAction: Finish[5]": "malformed_action",
            "Action: calculate[2 + 3]": "unsupported_action",
            "Action: Fly[thing]": "unsupported_action",
            "Action: Calculate[1 / 0]": "invalid_tool_input",
            "Action: Finish[answer]": "invalid_final_answer",
        }
        row = pd.Series({"question": "Question?", "answer": "5"})
        for text, reason in examples.items():
            with self.subTest(reason=reason, text=text):
                generate = scripted_generator(text, "Action: Finish[5]")
                result = ask_with_script("Question?", generate, mode="focused_react")
                self.assertEqual(result.termination, reason)
                self.assertEqual(result.steps[0].raw_output, text)
                self.assertEqual(generate.call_count, 1)
                record = score_run(result, row, "gsm8k")
                self.assertTrue(record["failed_action"])
                self.assertFalse(record["correct"])
                if reason != "invalid_tool_input":
                    self.assertFalse(result.steps[0].tool_called)

    def test_calculation_strips_only_grouped_thousands_commas(self):
        generate = scripted_generator(
            "Action: Calculate[1,000,000 / 2,000 + 1,000.5]",
            "Action: Calculate[1000000/2000 + 1000.5]",
            "Action: Finish[1,500.5]",
        )
        result = ask_with_script("Question?", generate, mode="focused_react")
        self.assertEqual(result.steps[0].raw_argument, "1,000,000 / 2,000 + 1,000.5")
        self.assertEqual(result.steps[0].argument, "1000000 / 2000 + 1000.5")
        self.assertEqual(result.steps[0].observation, "1500.5")
        self.assertFalse(result.steps[1].repeated)
        self.assertEqual(result.answer, "1,500.5")
        self.assertTrue(gsm8k_correct(result.answer, "1500.5"))
        for expression in ("1,0000 + 1", "12,34 + 1", "12345,678 + 1", "0.5,000 + 1"):
            with self.subTest(expression=expression):
                generate = scripted_generator(f"Action: Calculate[{expression}]")
                result = ask_with_script("Question?", generate)
                self.assertEqual(result.termination, "invalid_tool_input")

    def test_forced_reply_cannot_request_a_tool_or_recover(self):
        for reply, reason in [
            ("Action: Calculate[2+2]", "unsupported_action"),
            ("Action: Finish[answer]", "invalid_final_answer"),
            ("My answer is 4", "missing_action"),
        ]:
            with self.subTest(reply=reply):
                generate = scripted_generator("Action: Calculate[1+1]", "Action: Calculate[1+1]", reply)
                result = ask_with_script("Question?", generate, mode="focused_react")
                self.assertEqual(result.termination, reason)
                self.assertTrue(result.steps[-1].forced)
                self.assertEqual(sum(s.tool_called for s in result.steps), 1)

    def test_infrastructure_failures_are_not_failed_actions(self):
        row = pd.Series({"question": "Question?", "answer": "1"})
        generate = Mock(side_effect=OSError("model unavailable"))
        result = ask_with_script("Question?", generate)
        self.assertEqual(result.termination, "model_error")
        self.assertFalse(score_run(result, row, "gsm8k")["failed_action"])

        search = Mock(spec=SearchEngine)
        search.search.side_effect = ValueError("index unavailable")
        generate = scripted_generator("Action: Search[  A Test!  ]")
        result = ask_with_script("Question?", generate, search_engine=search)
        search.search.assert_called_once_with("A Test!")
        self.assertEqual(result.steps[0].argument, "a test")
        self.assertEqual(result.termination, "tool_error")

    def test_evaluation_does_not_subtract_cache_hits_from_new_input(self):
        row = pd.Series({"question": "Question?", "answer": "5"})
        generate = Mock(side_effect=[
            ("Action: Calculate[2+3]", TokenUsage(10, 4)),
            ("Action: Finish[5]", TokenUsage(3, 2, 13)),
        ])
        result = ask_with_script(row["question"], generate)
        record = score_run(result, row, "gsm8k")
        self.assertEqual(result.token_usage, TokenUsage(13, 6, 13))
        self.assertEqual((record["input_tokens"], record["output_tokens"]), (13, 6))

    def test_selected_rows_form_one_corpus_and_support_can_be_scored(self):
        rows = pd.DataFrame([
            {"question": "Question?", "answer": "Rome",
             "context": {"title": ["Rome", "Paris"], "sentences": [["Italy"], ["France"]]},
             "supporting_facts": {"title": ["Rome", "Paris"]}},
            {"question": "Question?", "answer": "Lima",
             "context": {"title": ["Rome", "Lima"], "sentences": [["Italy"], ["Peru"]]},
             "supporting_facts": {"title": ["Lima"]}},
        ])
        corpus = hotpotqa_corpus(rows)
        self.assertEqual(corpus["title"].tolist(), ["Rome", "Paris", "Lima"])
        search = SearchEngine(corpus=corpus, top_k=2)
        generate = scripted_generator("Action: Search[Rome]", "Action: Search[Paris]", "Action: Finish[Rome]")
        result = ask_with_script("Question?", generate, search_engine=search)
        self.assertEqual(len(hotpotqa_supporting_documents(rows.iloc[0])), 2)
        record = score_run(result, rows.iloc[0], "hotpotqa")
        self.assertEqual((record["searches"], record["gold_searches"]), (2, 2))
        self.assertTrue(record["correct"])
        self.assertEqual(record["actions"], 3)

    def test_reply_is_cut_after_the_first_action(self):
        model = LanguageModel.__new__(LanguageModel)
        model.config = {"max_new_tokens": 256}
        model.use_kv_cache = False
        model.tokenizer = Mock()
        model.reset_cache()
        model.tokenizer.apply_chat_template.return_value = "prompt"
        model.tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})
        raw = " Action: Finish[5]\nObservation: fabricated\nAction: Finish[9]\n"
        model.tokenizer.decode.return_value = raw
        model.model = Mock(device="cpu")
        model.model.generation_config.eos_token_id = None
        model.model.generate.return_value = GenerateDecoderOnlyOutput(
            sequences=torch.tensor([[1, 2, 3, 4, 5]])
        )

        result = ReActAgent(model).ask("Question?")

        self.assertEqual(len(model.model.generate.call_args.kwargs["stopping_criteria"]), 1)
        self.assertEqual(result.steps[0].raw_output, " Action: Finish[5]")
        self.assertEqual(result.steps[0].token_usage, TokenUsage(3, 2))
        self.assertEqual((result.termination, result.answer), ("finished", "5"))

    def test_invented_observation_is_replaced_by_the_tool_result(self):
        generate = scripted_generator(
            "Thought: Add.\nAction: Calculate[2 + 3]\nObservation: 6\nAction: Finish[6]",
            "Action: Finish[5]",
        )
        result = ask_with_script("What is 2 + 3?", generate)
        messages = generate.call_args.args[0]
        self.assertEqual(messages[-2]["content"], "Thought: Add.\nAction: Calculate[2 + 3]")
        self.assertEqual(messages[-1]["content"], "Observation: 5\n")
        self.assertEqual((result.termination, result.answer), ("finished", "5"))

    def test_baselines_are_not_cut(self):
        generate = scripted_generator("Action: Finish[5]\nFinish[5]")
        result = ask_with_script("Question?", generate, mode="direct")
        self.assertEqual(result.termination, "malformed_action")


class TestKVCache(unittest.TestCase):
    """Cached decoding must agree with a fresh forward pass on identical IDs."""

    @staticmethod
    def render(messages, **_):
        return "".join(f"<{m['role']}>{m['content']}</turn>" for m in messages) + "<assistant>"

    @staticmethod
    def tiny_model(config):
        torch.manual_seed(0)
        model = LanguageModel.__new__(LanguageModel)
        model.config = {"max_new_tokens": 6}
        model.model = AutoModelForCausalLM.from_config(config).eval()
        model.tokenizer = Mock()
        model.tokenizer.decode.side_effect = lambda ids, **_: " ".join(map(str, ids.tolist()))
        model.reset_cache()
        return model

    def check(self, config):
        model = self.tiny_model(config)
        model.model.generation_config.eos_token_id = None
        model.use_kv_cache = True
        model.tokenizer.apply_chat_template.side_effect = self.render
        first = list(range(1, 13))
        extra = [13, 14, 15]
        model.tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([first])})
        model.tokenizer.encode.return_value = extra
        messages = [{"role": "user", "content": "Question"}]
        previous_ids = []
        for i in range(3):
            expected_ids = first if i == 0 else previous_ids + extra
            reply, usage = model.generate(messages)
            expected = model.model.generate(torch.tensor([expected_ids]), max_new_tokens=6)
            self.assertEqual(model._sequence.tolist(), expected.tolist())
            self.assertEqual(usage.input_tokens, len(first) if i == 0 else len(extra))
            self.assertEqual(usage.cached_tokens, 0 if i == 0 else len(previous_ids) - 1)
            previous_ids = expected[0].tolist()
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"Turn {i}"}]
        model.tokenizer.assert_called_once()
        _, usage = model.generate([{"role": "user", "content": "New question"}])
        self.assertEqual(usage.cached_tokens, 0)

    def test_keeps_split_reply_ids_and_does_not_duplicate_eos(self):
        for use_cache in (True, False):
            with self.subTest(use_cache=use_cache):
                self.check_split_reply(use_cache)

    def check_split_reply(self, use_cache):
        model = self.tiny_model(Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, eos_token_id=6,
        ))
        model.use_kv_cache = use_cache
        model.tokenizer.apply_chat_template.side_effect = self.render
        # The model produces [4, 5] for "ab", but encoding the full next
        # prompt would replace that pair with [9].
        model.tokenizer.decode.side_effect = None
        model.tokenizer.decode.return_value = "ab"
        model.tokenizer.side_effect = [
            BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])}),
            BatchEncoding({"input_ids": torch.tensor([[1, 2, 3, 9, 6, 7]])}),
        ]
        model.tokenizer.encode.return_value = [6, 7]
        cache = Mock()
        cache.get_seq_length.return_value = 5
        model.model.generate = Mock(side_effect=[
            GenerateDecoderOnlyOutput(sequences=torch.tensor([[1, 2, 3, 4, 5, 6]]), past_key_values=cache),
            GenerateDecoderOnlyOutput(sequences=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), past_key_values=cache),
        ])
        messages = [{"role": "user", "content": "Question"}]
        reply, usage = model.generate(messages)
        self.assertEqual(usage, TokenUsage(3, 3))
        _, usage = model.generate(messages + [
            {"role": "assistant", "content": reply}, {"role": "user", "content": "Next"},
        ])
        args = model.model.generate.call_args.kwargs
        self.assertEqual(args["input_ids"].tolist(), [[1, 2, 3, 4, 5, 6, 7]])
        self.assertIs(args["past_key_values"], cache if use_cache else None)
        self.assertEqual(usage, TokenUsage(1, 1, 5 if use_cache else 0))
        model.tokenizer.assert_called_once()
        model.tokenizer.encode.assert_called_once_with("</turn><user>Next</turn><assistant>", add_special_tokens=False)

    def test_full_attention(self):
        self.check(Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
        ))

    def test_sliding_window_past_the_window(self):
        self.check(Gemma2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=8,
        ))


class TestActionParser(unittest.TestCase):
    """
    Test the action parser used by the ReAct controller (Omar's tests).

    These tests verify that the parser correctly extracts
    supported actions and rejects invalid model outputs.
    """

    def test_calculate_action(self):
        """Check that a calculator action is parsed correctly."""
        self.assertEqual(parse_action("Action: Calculate[15 + 18]"), ("Calculate", "15 + 18"))

    def test_search_action(self):
        """Check that a search query is extracted correctly."""
        output = "Thought: I need information.\nAction: Search[Apple Remote]"
        self.assertEqual(parse_action(output), ("Search", "Apple Remote"))

    def test_finish_action(self):
        """Check that the final answer is extracted correctly."""
        self.assertEqual(parse_action("Action: Finish[33]"), ("Finish", "33"))

    def test_missing_action(self):
        """Reject model outputs that do not contain an action."""
        with self.assertRaises(ValueError):
            parse_action("I need to calculate the answer.")

    def test_multiple_actions(self):
        """Reject outputs containing more than one action."""
        with self.assertRaises(ValueError):
            parse_action("Action: Search[Apple]\nAction: Finish[Apple]")


class TestFedericoTools(unittest.TestCase):
    """
    The loop calls Federico's Calculator and SearchEngine directly: their
    results become the observation, and their own errors decide what is an
    invalid operation. (These replace Omar's tests of his tool wrappers.)
    """

    def test_calculator_results_reach_the_model(self):
        for expression, observation in [
            ("15 + 18", "33"),
            ("10 * (2 + 3)", "50"),
            ("2 ** 10", "1024"),  # Federico's calculator accepts powers
            ("()", "()"),  # and returns its result unchanged
        ]:
            with self.subTest(expression=expression):
                generate = scripted_generator(f"Action: Calculate[{expression}]", "Action: Finish[1]")
                result = ask_with_script("Question?", generate)
                self.assertEqual(result.steps[0].observation, observation)
                self.assertEqual(
                    generate.call_args.args[0][-1]["content"], f"Observation: {observation}\n"
                )

    def test_calculator_errors_end_the_run(self):
        for expression, error in [
            ("15 + unknown", "ValueError"),  # rejected by Federico's character check
            ("1 / 0", "ZeroDivisionError"),
            ("1 +", "SyntaxError"),
        ]:
            with self.subTest(expression=expression):
                generate = scripted_generator(f"Action: Calculate[{expression}]")
                result = ask_with_script("Question?", generate)
                self.assertEqual(result.termination, "invalid_tool_input")
                self.assertTrue(result.error.startswith(error))
                self.assertTrue(result.steps[0].tool_called)

    def test_search_documents_reach_the_model(self):
        documents = [
            "Apple Remote controls Front Row.",
            "Front Row can also be controlled by a keyboard.",
        ]
        search_engine = Mock()
        search_engine.search.return_value = pd.DataFrame({"document": documents})
        generate = scripted_generator("Action: Search[ Front Row ]", "Action: Finish[Apple]")

        result = ask_with_script("Question?", generate, search_engine=search_engine)

        search_engine.search.assert_called_once_with("Front Row")
        self.assertEqual(result.steps[0].documents, documents)
        self.assertEqual(result.steps[0].observation, "\n\n".join(documents))


class TestReActLoop(unittest.TestCase):
    """
    Test the main ReAct reasoning and action loop (Omar's tests).

    These tests use predefined model responses instead of a real
    language model, so no model download or GPU is needed.
    """

    def test_calculator_loop(self):
        """Execute a calculation, return the observation to the model, and finish."""
        generate = scripted_generator("Action: Calculate[15 + 18]", "Action: Finish[33]")
        result = ask_with_script("What is 15 + 18?", generate)

        self.assertEqual(result.answer, "33")
        self.assertEqual(generate.call_count, 2)
        # The second model call must contain the calculator result.
        self.assertEqual(generate.call_args.args[0][-1]["content"], "Observation: 33\n")

    def test_search_loop(self):
        """Use the search engine and return the final answer."""
        search_engine = Mock()
        search_engine.search.return_value = pd.DataFrame(
            {"document": ["Hideaki Anno was born in Ube, Japan."]}
        )
        generate = scripted_generator("Action: Search[Hideaki Anno]", "Action: Finish[Ube]")

        result = ask_with_script("Where was Hideaki Anno born?", generate, search_engine=search_engine)

        self.assertEqual(result.answer, "Ube")
        search_engine.search.assert_called_once_with("Hideaki Anno")

    def test_search_observation_in_context(self):
        """The retrieved document reaches the model in the next step."""
        search_engine = Mock()
        search_engine.search.return_value = pd.DataFrame(
            {"document": ["The Eiffel Tower is located in Paris."]}
        )
        generate = scripted_generator(
            "Action: Search[Eiffel Tower location]", "Action: Finish[Paris]"
        )

        result = ask_with_script("Where is the Eiffel Tower located?", generate, search_engine=search_engine)

        self.assertEqual(result.answer, "Paris")
        self.assertEqual(generate.call_count, 2)
        self.assertIn(
            "Observation: The Eiffel Tower is located in Paris.",
            generate.call_args.args[0][-1]["content"],
        )

    def test_maximum_steps(self):
        """
        Stop when the model does not finish within the allowed steps.

        Changed: the run is recorded as `budget_exhausted` (scored as wrong)
        instead of raising RuntimeError.
        """
        generate = Mock(return_value=("Action: Calculate[15 + 18]", TokenUsage(5, 2)))
        result = ask_with_script("What is 15 + 18?", generate, max_steps=2)

        self.assertEqual(result.termination, "budget_exhausted")
        self.assertEqual(generate.call_count, 2)
        self.assertIsNone(result.answer)

    def test_invalid_model_output(self):
        """
        Reject a reply that is not a valid ReAct action.

        Changed: the run ends with the reason `missing_action` and keeps the
        reply, instead of raising ValueError.
        """
        generate = scripted_generator("I do not know what to do.")
        result = ask_with_script("What is 15 + 18?", generate)

        self.assertEqual(result.termination, "missing_action")
        self.assertEqual(result.steps[0].raw_output, "I do not know what to do.")

    def test_missing_search_engine(self):
        """
        Report an error when Search is requested without a search engine.

        Changed: recorded as `tool_error` when the model calls Search,
        instead of raising ValueError. Agents without a search engine can
        still solve problems that need no search.
        """
        generate = scripted_generator("Action: Search[Hideaki Anno]")
        result = ask_with_script("Where was Hideaki Anno born?", generate)

        self.assertEqual(result.termination, "tool_error")

    def test_every_agent_can_use_every_tool(self):
        """No dataset restricts the tools: Search and Calculate work in one run."""
        search = Mock(spec=SearchEngine)
        search.search.return_value = pd.DataFrame({"document": ["Evidence"]})
        generate = scripted_generator(
            "Action: Search[thing]", "Action: Calculate[2 + 3]", "Action: Finish[5]"
        )
        result = ask_with_script("Question?", generate, search_engine=search)
        self.assertEqual(result.termination, "finished")
        self.assertEqual(result.answer, "5")
        self.assertEqual(sum(s.tool_called for s in result.steps), 2)

    def test_gsm8k_scoring_matches_numbers_only(self):
        for answer, gold, correct in [
            ("5", "5", True), ("+5.00", "5", True), ("5 apples", "5", True),
            ("3 + 2 = 5", "5", True), ("$1,500.50", "1500.5", True),
            ("1,000,000", "1,000,000", True), ("-3", "3", False),
            ("12,34", "1234", False), ("five", "5", False),
        ]:
            with self.subTest(answer=answer):
                generate = scripted_generator(f"Action: Finish[{answer}]")
                result = ask_with_script("Question?", generate)
                self.assertEqual(gsm8k_correct(result.answer, gold), correct)

    def test_hotpotqa_precision_recall(self):
        scores = hotpotqa_scores("The Eiffel Tower", "Eiffel Tower in Paris")
        self.assertEqual((scores["em"], scores["precision"], scores["recall"]), (0.0, 1.0, 0.5))
        self.assertAlmostEqual(scores["f1"], 2 / 3)
        self.assertEqual(hotpotqa_scores("yes", "yes it is")["f1"], 0.0)
        self.assertEqual(hotpotqa_scores(None, "Rome")["em"], 0.0)

    def test_summary_aggregates_per_configuration(self):
        config = {"model": "m", "dataset": "hotpotqa", "mode": "react", "k": 2, "budget": 9}
        df = pd.DataFrame([
            config | {"actions": 3, "failed_action": False, "correct": True, "seconds": 1.0,
                      "input_tokens": 10, "output_tokens": 4, "em": 1.0, "precision": 1.0,
                      "recall": 1.0, "f1": 1.0, "searches": 2, "gold_searches": 1},
            config | {"actions": 1, "failed_action": True, "correct": False, "seconds": 3.0,
                      "input_tokens": 20, "output_tokens": 6, "em": 0.0, "precision": 0.0,
                      "recall": 0.0, "f1": 0.0, "searches": 0, "gold_searches": 0},
        ])
        summary = summarize(df).iloc[0]
        self.assertEqual(summary["invalid_action_run_pct"], 50.0)
        self.assertNotIn("failed_action_pct", summary.index)
        self.assertTrue(pd.isna(summary["supporting_document_coverage_pct"]))
        self.assertEqual((summary["actions_all"], summary["actions_correct"]), (2.0, 3.0))
        self.assertEqual((summary["em"], summary["gold_search_pct"]), (50.0, 50.0))
        self.assertEqual((summary["seconds"], summary["input_tokens"]), (2.0, 15.0))

    def test_live_invalid_action_rate_counts_runs(self):
        data = pd.DataFrame({"question": ["First?", "Second?"], "answer": ["5", "5"]})
        model = Mock(
            config={"model": "m"},
            generate=scripted_generator(
                "Action: Calculate[2 + 3]", "Action: Finish[4]", "no action",
            ),
        )
        with (
            patch("reactagenthlt.evaluation.load_gsm8k", return_value=data),
            patch("reactagenthlt.evaluation.SearchEngine"),
            patch("reactagenthlt.evaluation.tqdm") as progress,
        ):
            bar = progress.return_value
            bar.__iter__.return_value = data.iterrows()
            results = evaluate(model, "gsm8k", k=2, budget=3)
        self.assertEqual(results["actions"].tolist(), [2, 1])
        self.assertIn("invalid action runs=50.0%", bar.set_postfix_str.call_args.args[0])
        reasons = summarize_terminations(results).set_index("termination")
        self.assertEqual(reasons["runs"].to_dict(), {"finished": 1, "missing_action": 1})
        self.assertEqual(reasons["runs_pct"].to_dict(), {"finished": 50.0, "missing_action": 50.0})
        self.assertFalse(results.iloc[0]["correct"])

    def test_support_coverage_counts_distinct_documents_from_executed_searches(self):
        row = pd.Series({
            "id": "qa-1", "question": "Question?", "answer": "Rome",
            "context": {"title": ["Rome", "Paris"], "sentences": [["Italy"], ["France"]]},
            "supporting_facts": {"title": ["Rome", "Paris"]},
        })
        search = Mock(spec=SearchEngine)
        search.search.return_value = pd.DataFrame({"document": ["Rome\n\nItaly\n"]})
        result = ask_with_script(
            row["question"],
            scripted_generator("Action: Search[Rome]", "Action: Search[Italy]", "Action: Finish[Rome]"),
            search_engine=search,
        )
        result.steps.append(StepTrace(action="Search", documents=["Paris\n\nFrance\n"], repeated=True))
        repeated = score_run(result, row, "hotpotqa")
        self.assertEqual(repeated["question_id"], "qa-1")
        self.assertEqual(repeated["supporting_document_coverage"], 0.5)
        self.assertEqual((repeated["searches"], repeated["gold_searches"]), (2, 2))

        result.steps.append(StepTrace(action="Search", documents=["Paris\n\nFrance\n"], tool_called=True))
        complete = score_run(result, row, "hotpotqa")
        self.assertEqual(complete["supporting_document_coverage"], 1)
        result.steps.clear()
        no_retrieval = score_run(result, row, "hotpotqa")
        self.assertEqual(no_retrieval["supporting_document_coverage"], 0)
        row["supporting_facts"] = {"title": []}
        no_gold = score_run(result, row, "hotpotqa")
        self.assertTrue(pd.isna(no_gold["supporting_document_coverage"]))

        config = {"model": "m", "dataset": "hotpotqa", "mode": "react", "k": 2, "budget": 9}
        summary = summarize(pd.DataFrame([
            config | scored for scored in (repeated, complete, no_retrieval, no_gold)
        ])).iloc[0]
        self.assertEqual(summary["supporting_document_coverage_pct"], 50)
        self.assertAlmostEqual(summary["all_supporting_documents_pct"], 100 / 3)
        self.assertEqual(summary["gold_search_pct"], 100)

    def test_paired_outcomes_use_unique_ids_or_text_in_shuffled_results(self):
        config = {"model": "m", "dataset": "gsm8k", "k": 2, "budget": 9}
        runs = pd.DataFrame([
            config | {"mode": mode, "question_id": question_id, "question": question, "correct": correct}
            for mode, question_id, question, correct in [
                ("react", "1", "Original prompt", False),
                ("focused_react", "1", "Edited prompt", True),
                ("react", "2", "Legacy prompt", True),
                ("focused_react", None, "Legacy prompt", False),
                ("react", None, "Both", True),
                ("focused_react", None, "Both", True),
                ("react", None, "Neither", False),
                ("focused_react", None, "Neither", False),
                ("react", None, "Duplicate", False),
                ("react", None, "Duplicate", True),
                ("focused_react", None, "Duplicate", True),
                ("react", "3", "Conflicting IDs", False),
                ("focused_react", "4", "Conflicting IDs", True),
                ("focused_react", None, "Missing on ReAct", False),
                ("focused_react", None, "Different budget", False),
                ("react", "5", "Duplicate ID A", False),
                ("react", "5", "Duplicate ID B", False),
                ("focused_react", "5", "Duplicate ID C", True),
            ]
        ]).sample(frac=1, random_state=7)
        runs.loc[runs["question"].eq("Different budget"), "budget"] = 8
        result = summarize_paired_outcomes(runs).iloc[0]
        self.assertEqual(result.to_dict(), config | {
            "matched_questions": 4, "focused_only_correct": 1, "react_only_correct": 1,
            "both_correct": 1, "neither_correct": 1, "unmatched_runs": 3, "ambiguous_runs": 6,
        })
        self.assertEqual(len(summarize_paired_outcomes(runs)), 1)
        self.assertTrue(summarize_paired_outcomes(runs[runs["mode"] == "react"]).empty)

    def test_calculation_error_ends_the_run(self):
        """
        An invalid calculation ends the run as a wrong answer.

        Changed: Omar's loop returned the error to the model as an
        observation and continued; the agreed strict rules end the run with
        `invalid_tool_input` instead. Omar used `2 ** 3`, which Federico's
        calculator accepts, so this uses text that it rejects.
        """
        generate = scripted_generator(
            "Action: Calculate[2 + three]",
            "Action: Finish[The calculation could not be completed.]",
        )
        result = ask_with_script("Calculate 2 plus three.", generate)

        self.assertEqual(result.termination, "invalid_tool_input")
        self.assertEqual(
            result.error,
            "ValueError: Only numbers, arithmetic operators, and parentheses are allowed",
        )
        self.assertEqual(generate.call_count, 1)


if __name__ == "__main__":
    unittest.main()
