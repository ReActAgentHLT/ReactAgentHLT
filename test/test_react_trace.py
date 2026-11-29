import io
import unittest
from unittest.mock import Mock

import pandas as pd

from reactagenthlt.agents.react import ReActAgent
from reactagenthlt.agents.trace_output import TraceOutput
from reactagenthlt.language_model import TokenUsage


class TestReActTrace(unittest.TestCase):
    def test_observations_are_emitted_in_order_and_passed_to_model(self):
        model = Mock()
        model.generate.side_effect = [
            ("Thought: Find the values.\nAction: Search[values]", TokenUsage(1, 2)),
            ("Thought: Add them.\nAction: Calculate[2+3]", TokenUsage(3, 4)),
            ("Action: Finish[5]", TokenUsage(5, 6)),
        ]
        engine = Mock()
        engine.search.return_value = pd.DataFrame({"document": ["The first value is 2.", "The second is 3."]})
        trace = Mock()
        result = ReActAgent(model, search_engine=engine).run("What is the total?", on_trace=trace)
        documents = "The first value is 2.\n\nThe second is 3."
        self.assertEqual([call.args for call in trace.call_args_list], [
            ("reply", "Thought: Find the values.\nAction: Search[values]"),
            ("observation", documents),
            ("reply", "Thought: Add them.\nAction: Calculate[2+3]"),
            ("observation", "5"),
            ("reply", "Action: Finish[5]"),
        ])
        prompts = [call.args[0][-1]["content"] for call in model.generate.call_args_list]
        self.assertEqual(prompts[1:], [f"Observation: {documents}\n", "Observation: 5\n"])
        self.assertEqual(result.answer, "5")

    def test_color_highlights_only_labels_even_when_split_across_chunks(self):
        output = io.StringIO()
        trace = TraceOutput(output, color=True)
        for chunk in (" Th", "ought: Example Action: stays plain\nAc", "tion: Calculate[2+3]"):
            trace.write(chunk)
            trace.flush()
        trace.end_line()
        trace.write("Observation: 5\n")
        self.assertEqual(output.getvalue(),
            " \x1b[36mThought:\x1b[0m Example Action: stays plain\n"
            "\x1b[33mAction:\x1b[0m Calculate[2+3]\n"
            "\x1b[32mObservation:\x1b[0m 5\n",
        )

    def test_question_and_answer_labels_respect_color_setting(self):
        colored = TraceOutput(io.StringIO(), color=True)
        plain = TraceOutput(io.StringIO(), color=False)
        for label, ansi in (("Question:", "35"), ("Answer:", "94")):
            with self.subTest(label=label):
                self.assertEqual(colored.format_label(label), f"\x1b[{ansi}m{label}\x1b[0m")
                self.assertEqual(plain.format_label(label), label)

    def test_plain_output_preserves_text_without_ansi(self):
        output = io.StringIO()
        trace = TraceOutput(output, color=False)
        trace.write("Obs")
        self.assertEqual(output.getvalue(), "Obs")
        trace.write("ervation: 5")
        trace.end_line()
        self.assertEqual(output.getvalue(), "Observation: 5\n")
