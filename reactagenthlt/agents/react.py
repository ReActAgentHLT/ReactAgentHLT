"""ReAct agent built on Omar's ReAct controller.

Adapted from Omar's controller, with strict parsing, recorded terminations,
and the Focused ReAct interventions. The caller supplies the system prompt;
the controller does not need to know the dataset.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter

from reactagenthlt.agents.base import BaseAgent, Response
from reactagenthlt.agents.parsing import (
    ACTION_END,
    BASELINE_MODES,
    FINISH_END,
    InvalidOutput,
    normalize_tool_argument,
    parse_action,
    truncate_after_action,
    truncate_after_finish,
    validate_final_answer,
)
from reactagenthlt.agents.prompts import FORCE_FINISH, REITERATE
from reactagenthlt.language_model import GenerationContextOverflow, LanguageModel, TokenUsage
from reactagenthlt.tools import Calculator, SearchEngine

TOOLS = {"Search", "Calculate"}
DEFAULT_MAX_STEPS = 9
AGENT_MODES = {"react", "focused_react"}
MODES = AGENT_MODES | BASELINE_MODES

Generate = Callable[[list[dict[str, str]]], tuple[str, TokenUsage]]
Trace = Callable[[str, str], None]  # event ("reply" or "observation"), text


@dataclass
class StepTrace:
    forced: bool = False
    raw_output: str | None = None
    token_usage: TokenUsage | None = None
    generation_time: float = 0.0
    action: str | None = None
    raw_argument: str | None = None
    argument: str | None = None
    observation: str | None = None
    documents: list[str] = field(default_factory=list)
    repeated: bool = False
    tool_called: bool = False


@dataclass
class RunResult(Response):
    mode: str
    termination: str = "budget_exhausted"
    steps: list[StepTrace] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    error: str | None = None

    @property
    def answer(self) -> str | None:
        return self.output or None


def _read_step(text: str, step: StepTrace, result: RunResult) -> None:
    step.action, step.raw_argument = parse_action(text, result.mode, step.forced)
    if step.action == "Finish":
        step.argument = step.raw_argument.strip()
        result.output = validate_final_answer(step.argument)
    elif step.forced or step.action not in TOOLS:
        raise InvalidOutput("unsupported_action")
    else:
        step.argument = normalize_tool_argument(step.action, step.raw_argument)


# The ReAct loop


def _call_model(
    generate: Generate,
    messages: list[dict[str, str]],
    prompt: str,
    result: RunResult,
    forced: bool = False,
    on_trace: Trace | None = None,
) -> StepTrace | None:
    """Send one user turn, record the call and parse the reply; None ends the run."""
    messages.append({"role": "user", "content": prompt})
    step = StepTrace(forced=forced)
    result.steps.append(step)
    call_start = perf_counter()
    try:
        text, step.token_usage = generate(messages.copy())
        if not isinstance(text, str):
            raise TypeError("Expected model output as text.")
        text = step.raw_output = (
            truncate_after_action(text)
            if result.mode in AGENT_MODES
            else truncate_after_finish(text)
        )
    except GenerationContextOverflow as error:
        result.termination = "generation_context_overflow"
        result.error = str(error)
        return None
    except Exception as error:
        result.termination = "model_error"
        result.error = f"{type(error).__name__}: {error}"
        return None
    finally:
        step.generation_time = perf_counter() - call_start

    if on_trace is not None:
        on_trace("reply", text)

    try:
        _read_step(text, step, result)
    except InvalidOutput as error:
        result.termination = str(error)
        return None
    if step.action == "Finish":
        result.termination = "forced_finish" if forced else "finished"
    return step


class ReActAgent(BaseAgent):
    """Answer independent questions using caller-supplied system prompts."""

    def __init__(
        self,
        language_model: LanguageModel,
        search_engine: SearchEngine | None = None,
        calculator: Calculator | None = None,
        max_steps: int | None = None,
    ) -> None:
        if max_steps is not None and max_steps < 1:
            raise ValueError("Maximum steps must be at least 1.")
        super().__init__(language_model)
        self.search_engine = search_engine
        self.calculator = calculator if calculator is not None else Calculator()
        self.max_steps = max_steps or DEFAULT_MAX_STEPS

    def ask(
        self,
        prompt: str,
        do_sample: bool = False,
        stream: bool = False,
        *,
        mode: str = "react",
        on_trace: Trace | None = None,
    ) -> RunResult:
        """Answer one question and return the full trace.

        Set the instructions first with add_system_prompt(). The mode selects
        the controller and output parser, not the system prompt.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        question = prompt.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        generate = partial(
            self.language_model.generate,
            do_sample=do_sample,
            stream=stream,
            strip_output=False,
            stop_criteria=(ACTION_END,) if mode in AGENT_MODES else (FINISH_END,),
        )
        result = RunResult(output="", token_usage=TokenUsage(0, 0), generation_time=0.0, mode=mode)
        start = perf_counter()
        focused = mode == "focused_react"
        budget = 1 if mode in BASELINE_MODES else self.max_steps
        messages = list(self.system_prompts)
        prompt = f"Question: {question}\n"
        seen_actions = set()

        for _ in range(budget):
            if focused:
                prompt += "\n" + REITERATE.format(question=question)

            step = _call_model(generate, messages, prompt, result, on_trace=on_trace)
            if step is None or step.action == "Finish":
                break

            messages.append({"role": "assistant", "content": step.raw_output})
            action_key = (step.action, step.argument)
            step.repeated = action_key in seen_actions

            # Focused ReAct allows one extra call to finish instead of repeating a tool.
            if focused and step.repeated:
                finish = FORCE_FINISH.format(question=question, answer="answer")
                _call_model(generate, messages, finish, result, forced=True, on_trace=on_trace)
                break

            step.tool_called = True
            try:
                if step.action == "Search":
                    if self.search_engine is None:
                        raise RuntimeError("A shared search engine is required for Search.")
                    results = self.search_engine.search(step.raw_argument.strip())
                    step.documents = results["document"].tolist()
                    step.observation = "\n\n".join(step.documents)
                else:
                    step.observation = str(self.calculator.calculate(step.argument))
            except Exception as error:
                invalid = step.action == "Calculate"
                result.termination = "invalid_tool_input" if invalid else "tool_error"
                result.error = f"{type(error).__name__}: {error}"
                break

            seen_actions.add(action_key)
            prompt = f"Observation: {step.observation}\n"
            if on_trace is not None:
                on_trace("observation", step.observation)

        result.elapsed_seconds = perf_counter() - start
        counts = [step.token_usage for step in result.steps if step.token_usage is not None]
        result.token_usage = TokenUsage(
            input_tokens=sum(count.input_tokens for count in counts),
            output_tokens=sum(count.output_tokens for count in counts),
            cached_tokens=sum(count.cached_tokens for count in counts),
        )
        result.generation_time = sum(step.generation_time for step in result.steps)
        return result


if __name__ == "__main__":
    import argparse
    import os
    import sys
    from contextlib import nullcontext, redirect_stdout

    from reactagenthlt.agents.prompts import PROMPTS
    from reactagenthlt.agents.trace_output import TraceOutput

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="filepath to model config")
    parser.add_argument(
        "--mode", choices=sorted(MODES), default="react",
        help="agent mode (default: react)",
    )
    parser.add_argument("-k", "--k", type=int, default=4, help="paragraphs per Search action (default: 4)")
    parser.add_argument("--sample", action="store_true", help="generate with sampling")
    parser.add_argument("--stream", action="store_true", help="enable chat streaming")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be a positive integer")

    language_model = LanguageModel(args.config)
    search_engine = (
        SearchEngine(kind="sparse", search_by="document", top_k=args.k)
        if args.mode in AGENT_MODES else None
    )
    agent = ReActAgent(language_model, search_engine=search_engine)
    agent.add_system_prompt(PROMPTS[args.mode])
    trace = TraceOutput(
        sys.stdout,
        color=sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.getenv("TERM") != "dumb",
    )

    def show_trace(event: str, text: str) -> None:
        if event == "observation":
            trace.end_line()
            print(f"Observation: {text}", file=trace, flush=True)
        elif not args.stream:
            trace.write(text)
            trace.end_line()
            trace.flush()

    while True:
        try:
            prompt = input(f"{trace.format_label('Question:')} ")
        except EOFError:
            break
        with redirect_stdout(trace) if args.stream else nullcontext():
            result = agent.ask(
                prompt, mode=args.mode, do_sample=args.sample, stream=args.stream,
                on_trace=show_trace,
            )
        trace.end_line()
        if result.answer is not None:
            print(f"{trace.format_label('Answer:')} {result.answer}")
        else:
            print(f"No answer ({result.termination}).")

        print()
        usage = result.token_usage
        print(f"input tokens: {usage.input_tokens}")
        print(f"output tokens: {usage.output_tokens}")
        print(f"generation time: {result.generation_time:.2f} seconds")
        print("=" * 50)
