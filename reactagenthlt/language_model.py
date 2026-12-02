import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import torch
from jinja2 import TemplateError
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    DynamicCache,
    StoppingCriteria,
    StoppingCriteriaList,
    TextStreamer,
    TokenizersBackend,
)

DEFAULT_SAMPLING = {"temperature": 0.6, "top_k": 20, "top_p": 0.95}


class ScoringContextOverflow(RuntimeError):
    """The trajectory scoring input exceeded the backend's context window."""


class GenerationContextOverflow(RuntimeError):
    """The generation prompt exceeded the backend's context window."""


@dataclass
class TokenUsage:
    input_tokens: int  # newly supplied prompt tokens, including template framing
    output_tokens: int  # every token sampled by the model
    cached_tokens: int = (
        0  # tokens reused from the KV cache; separate from input_tokens
    )


@dataclass
class _AssistantTurn:
    prompt: str
    history: list[dict[str, str]]

    @classmethod
    def remember(cls, prompt: str, messages: list[dict[str, str]], reply: str):
        return cls(
            prompt,
            [m.copy() for m in messages] + [{"role": "assistant", "content": reply}],
        )

    def delta(
        self,
        messages: list[dict[str, str]],
        render: Callable[[list[dict[str, str]]], str],
    ) -> tuple[str, bool] | None:
        """New prompt text and whether it can be appended to the saved IDs."""
        length = len(self.history)
        if len(messages) <= length or messages[:length] != self.history:
            return None
        # Find the assistant body without relying on text trimming or on the
        # tokenizer producing the same segmentation as the model did.
        marker = uuid4().hex
        marked = (
            messages[: length - 1]
            + [
                {"role": "assistant", "content": marker},
            ]
            + messages[length:]
        )
        prefix, found, suffix = render(marked).partition(marker)
        if found and marker not in suffix:
            return suffix, prefix == self.prompt
        # A template that hides or transforms the marker cannot be split.
        # Count the new message bodies rather than charging for old replies.
        return "\n".join(m["content"] for m in messages[length:]), False


def _stop_end(text: str, patterns: tuple[str, ...]) -> int | None:
    return min((m.end() for p in patterns if (m := re.search(p, text))), default=None)


class RegexStop(StoppingCriteria):
    """
    Stops the model generation when the pattern is generated. Note that the
    pattern will be present in the generated string as well.
    """

    def __init__(self, tokenizer, pattern, prompt_length):
        self.tokenizer = tokenizer
        self.regex = re.compile(pattern)
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[0, self.prompt_length :]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return bool(self.regex.search(text))


class LanguageModel:
    """
    Wrapper around Hugging Face Transformers for causal text generation.

    Extending the last assistant turn keeps the exact generated token IDs;
    only the new suffix is tokenized. With `"kv_cache": true` (the default),
    the matching KV entries are reused too. A different history or an
    incompatible chat template starts from a fresh prompt and cache.

    Set `"backend": "llama_cpp"` in the JSON config to target a local
    `llama-server` instead of loading Hugging Face weights in Python.
    """

    _llama_client: "LlamaCppLanguageModel | None" = None

    def __init__(self, configpath: str) -> None:
        """Load the model and tokenizer described by a JSON config file.

        Args:
            configpath: Path to the model configuration file.
        """
        with open(configpath, "r") as configfile:
            config = json.load(configfile)

        self.config = config
        self.use_kv_cache = bool(config.get("kv_cache", True))

        backend = config.get("backend", "transformers")
        if backend == "llama_cpp":
            self._llama_client = LlamaCppLanguageModel(
                base_url=config.get("base_url", "http://127.0.0.1:8080"),
                model=config["model"],
                max_new_tokens=config.get("max_new_tokens", 512),
                sampling=config.get("sampling"),
                kv_cache=self.use_kv_cache,
                timeout=config.get("timeout", 180.0),
            )
            return
        if backend != "transformers":
            raise ValueError(
                f"Unknown backend {backend!r}: use 'transformers' or 'llama_cpp'."
            )

        self.tokenizer = cast(
            TokenizersBackend, AutoTokenizer.from_pretrained(config["model"])
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            config["model"], device_map="auto"
        )
        self.model.eval()

        self.reset_cache()

    def reset_cache(self) -> None:
        """Forget the previous turn and its KV cache."""
        if self._llama_client is not None:
            self._llama_client.reset_cache()
            return
        self._turn: _AssistantTurn | None = None
        self._cache: DynamicCache | None = None
        self._sequence: torch.Tensor | None = None
        self._prompt_length = 0
        self._closing_token: int | None = None

    def _render(self, messages: list[dict[str, str]]) -> str:
        def render(chat: list[dict[str, str]]) -> str:
            return str(self.tokenizer.apply_chat_template(
                chat, add_generation_prompt=True, tokenize=False,
                **self.config.get("chat_template_kwargs", {}),
            ))

        try:
            return render(messages)
        except TemplateError as error:
            if "system role not supported" not in str(error).lower():
                raise
            # Gemma's template only accepts user/assistant turns. Preserve the
            # caller's instructions by moving them into the first user turn.
            first_user = 0
            while first_user < len(messages) and messages[first_user]["role"] == "system":
                first_user += 1
            if not 0 < first_user < len(messages) or messages[first_user]["role"] != "user":
                raise
            content = "\n\n".join(message["content"] for message in messages[:first_user + 1])
            return render([{"role": "user", "content": content}, *messages[first_user + 1:]])

    @torch.inference_mode()
    def generate(
        self,
        messages: list[dict[str, str]],
        do_sample: bool = False,
        stream: bool = False,
        stop_criteria: tuple[str, ...] = (),
        *,
        strip_output: bool = True,
    ) -> tuple[str, TokenUsage]:
        """
        Args:
            messages: Chat messages containing role and content fields.
            do_sample: Use the sampling parameters from the model config.
            stream: Print generated tokens to stdout as they are produced.
            stop_criteria: Regex patterns that stop generation when matched.
                The matched text remains in the generated output.
            strip_output: Trim surrounding whitespace from the reply.

        Returns:
            Generated text and token usage for this model call.
        """
        if self._llama_client is not None:
            return self._llama_client.generate(
                messages,
                do_sample=do_sample,
                stream=stream,
                stop_criteria=stop_criteria,
                strip_output=strip_output,
            )

        turn, closing_token = self._turn, self._closing_token
        cache, sequence = self._cache, self._sequence
        self.reset_cache()  # do not retain stale state if generation fails
        prompt = self._render(messages)
        delta = turn.delta(messages, self._render) if turn is not None else None
        extra = (
            self.tokenizer.encode(delta[0], add_special_tokens=False)
            if delta is not None
            else []
        )
        if extra and extra[0] == closing_token:
            extra = extra[1:]  # the model already emitted the template's closing token
        if delta is not None and delta[1] and sequence is not None:
            ids = torch.cat((sequence, sequence.new_tensor([extra])), dim=-1)
            inputs = BatchEncoding(
                {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            )
        else:
            inputs = self.tokenizer(
                prompt, add_special_tokens=False, return_tensors="pt"
            )
            cache = None
        if not self.use_kv_cache:
            cache = None
        elif cache is None:
            cache = DynamicCache(config=self.model.config)
        inputs = inputs.to(self.model.device)

        prompt_length = inputs["input_ids"].shape[-1]
        input_tokens = len(extra) if delta is not None else prompt_length

        # used for live demo in order to generate tokens interactively
        streamer = (
            TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            if stream
            else None
        )

        # generate list of generation stopping criteria if some regex is encountered
        criteria = StoppingCriteriaList(
            [RegexStop(self.tokenizer, regex, prompt_length) for regex in stop_criteria]
        )

        # The last sampled token generally has no KV entry yet. Transformers
        # prefills it along with the new suffix from the complete ID sequence.
        cached_tokens = int(cache.get_seq_length()) if cache is not None else 0

        outputs = self.model.generate(
            **inputs,
            past_key_values=cache,
            use_cache=True,
            return_dict_in_generate=True,
            max_new_tokens=self.config["max_new_tokens"],
            do_sample=do_sample,
            stopping_criteria=criteria,
            streamer=streamer,
            **self.config["sampling"] if do_sample else dict(),  # generation parameters
        )

        generated = outputs.sequences[0][prompt_length:]
        output = str(self.tokenizer.decode(generated, skip_special_tokens=True))
        output = output[: _stop_end(output, stop_criteria)]
        if strip_output:
            output = output.strip()

        eos = self.model.generation_config.eos_token_id
        eos_ids = (eos,) if isinstance(eos, int) else eos or ()
        if len(generated) and generated[-1].item() in eos_ids:
            self._closing_token = generated[-1].item()
        if self.use_kv_cache:
            self._cache = outputs.past_key_values
        self._sequence = outputs.sequences
        self._prompt_length = prompt_length
        self._turn = _AssistantTurn.remember(prompt, messages, output)

        return str(output), TokenUsage(input_tokens, len(generated), cached_tokens)

    @torch.inference_mode()
    def answer_perplexities(self, reply_prefix: str, *answers: str) -> tuple[float, ...]:
        """Score answer text after the last generation's prompt and reply prefix.

        The answers are independent continuations, not additions to chat history.
        Tokenize them separately to exclude any token crossing the answer boundary.
        """
        if self._llama_client is not None:
            raise NotImplementedError("Answer perplexity requires the Transformers backend.")
        if self._sequence is None or not self._prompt_length:
            raise RuntimeError("Generate a reply before scoring its answer.")

        prompt = self._sequence[:, :self._prompt_length]
        generated = self._sequence[0, self._prompt_length:]
        # Preserve the sampled prefix IDs wherever they decode to the requested
        # text. If a token straddles the boundary, encode just the leftover
        # prefix text (for example an opening bracket), not the full history.
        prefix_ids = []
        if reply_prefix:
            for length in range(len(generated), -1, -1):
                decoded = self.tokenizer.decode(generated[:length], skip_special_tokens=True)
                if reply_prefix.startswith(decoded):
                    prefix_ids = generated[:length].tolist() + self.tokenizer.encode(
                        reply_prefix[len(decoded):], add_special_tokens=False,
                    )
                    break
        context = torch.cat((prompt, prompt.new_tensor([prefix_ids])), dim=-1)

        perplexities = []
        for answer in answers:
            answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)
            if not answer_ids:
                perplexities.append(float("nan"))
                continue
            loss = self._answer_loss(context, answer_ids)
            perplexities.append(loss.exp().item())
        return tuple(perplexities)

    def _answer_loss(
        self, context: torch.Tensor, answer_ids: list[int], reduction: str = "mean",
    ) -> torch.Tensor:
        target = context.new_tensor([answer_ids])
        # The final context position predicts the first answer token.
        ids = torch.cat((context, target[:, :-1]), dim=-1)
        logits = self.model(
            input_ids=ids, use_cache=False, logits_to_keep=len(answer_ids),
        ).logits
        return torch.nn.functional.cross_entropy(
            logits[0, -len(answer_ids):].float(), target[0].to(logits.device),
            reduction=reduction,
        )

    @torch.inference_mode()
    def answer_log_probability(
        self, messages: list[dict[str, str]], answer: str, *, reuse_prefix: bool = False,
    ) -> tuple[float, int]:
        """Return the summed natural log probability and the number of answer tokens."""
        if self._llama_client is not None:
            return self._llama_client.answer_log_probability(messages, answer, reuse_prefix=reuse_prefix)

        # Keep the assistant-generation boundary fixed by tokenizing the answer
        # separately from the rendered chat.
        answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)
        if not answer_ids:
            raise ValueError("Cannot score an empty answer.")
        context = self.tokenizer(
            self._render(messages), add_special_tokens=False, return_tensors="pt",
        )["input_ids"].to(self.model.device)
        limit = getattr(self.model.config, "max_position_embeddings", None)
        # The last answer token is predicted from the inputs and never fed in.
        if isinstance(limit, int) and 0 < limit < context.shape[-1] + len(answer_ids) - 1:
            raise ScoringContextOverflow("Scoring context window exceeded.")
        loss = self._answer_loss(context, answer_ids, reduction="sum")
        return -loss.item(), len(answer_ids)


class LlamaCppLanguageModel:
    """
    Wrapper around a local llama.cpp server (`llama-server`) with the same
    interface as `LanguageModel`.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        max_new_tokens: int = 512,
        *,
        sampling: dict[str, Any] | None = None,
        kv_cache: bool = True,
        timeout: float = 180.0,
        slot_id: int | None = None,
        single_request_scores: bool = False,
        context_window: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.config: dict[str, Any] = {
            "backend": "llama_cpp",
            "base_url": self.base_url,
            "model": model,
            "max_new_tokens": max_new_tokens,
            "sampling": dict(sampling)
            if sampling is not None
            else dict(DEFAULT_SAMPLING),
            "kv_cache": kv_cache,
        }
        self.use_kv_cache = bool(kv_cache)
        self.timeout = timeout
        self.slot_id = slot_id
        self.single_request_scores = single_request_scores
        self.context_window = context_window
        self.reset_cache()

    def reset_cache(self) -> None:
        """Forget the previous token sequence so the next call starts fresh."""
        self._turn: _AssistantTurn | None = None
        self._sequence: list[int] = []
        self._closing_token: int | None = None

    def _post(self, route: str, payload: dict[str, Any]):
        request = Request(
            self.base_url + route,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return urlopen(request, timeout=self.timeout)

    def _render(self, messages: list[dict[str, str]]) -> str:
        with self._post("/apply-template", {"messages": messages}) as response:
            return json.load(response)["prompt"]

    def _tokenize(self, text: str, *, add_special: bool) -> list[int]:
        with self._post(
            "/tokenize", {"content": text, "add_special": add_special}
        ) as response:
            return json.load(response)["tokens"]

    @staticmethod
    def _context_error(status: int, detail: Any) -> bool:
        if not isinstance(detail, dict):
            return False
        kind = (status, detail.get("type"))
        message = detail.get("message")
        return (
            kind == (400, "exceed_context_size_error")
            or (kind, message) == (
                (400, "invalid_request_error"),
                "the request exceeds the available context size. "
                "try increasing the context size or enable context shift",
            )
            or (kind, message) == ((500, "server_error"), "Context size has been exceeded.")
        )

    def _completion(self, payload: dict[str, Any], overflow: type[RuntimeError]):
        if self.slot_id is not None:
            payload = {**payload, "id_slot": self.slot_id}
        try:
            return self._post("/completion", payload)
        except HTTPError as error:
            if error.code not in (400, 500):
                raise
            with error:
                try:
                    body = json.load(error)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    body = None
            detail = body.get("error") if isinstance(body, dict) else None
            if self._context_error(error.code, detail):
                raise overflow("llama-server context window exceeded.") from error
            raise

    def _scoring_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._completion(payload, ScoringContextOverflow) as response:
            return json.load(response)

    def _forced_logprobs(
        self, prompt: list[int], targets: list[int], *, cache_prompt: bool,
        **constraint: Any,
    ) -> list[float]:
        completion = self._scoring_completion({
            "prompt": prompt,
            "n_predict": len(targets),
            "temperature": 0,
            "n_probs": 1,
            "post_sampling_probs": False,
            "backend_sampling": False,
            "cache_prompt": cache_prompt,
            **constraint,
        })
        if completion.get("truncated") is True:
            raise ScoringContextOverflow("Scoring context window exceeded.")
        if completion.get("tokens_evaluated") != len(prompt):
            raise RuntimeError("llama-server did not evaluate the full scoring prompt.")
        probabilities = completion.get("completion_probabilities", [])
        if [item.get("id") for item in probabilities] != targets:
            raise RuntimeError("llama-server did not return the forced target token's probability.")
        logprobs = []
        for probability in probabilities:
            logprob = probability.get("logprob")
            top = probability.get("top_logprobs", [])
            best = top[0].get("logprob") if len(top) == 1 else None
            # llama-server serializes softmax underflow as the lowest float32.
            if (
                not isinstance(logprob, (int, float))
                or not -3.4028234663852886e38 < logprob <= 0
                or not isinstance(best, (int, float))
                or not logprob <= best <= 0
            ):
                raise RuntimeError("llama-server did not return a valid pre-sampling target logprob.")
            logprobs.append(logprob)
        return logprobs

    def answer_log_probability(
        self, messages: list[dict[str, str]], answer: str, *, reuse_prefix: bool = False,
    ) -> tuple[float, int]:
        """Score the exact answer token IDs using their pre-sampling probabilities."""
        answer_ids = self._tokenize(answer, add_special=False)
        if not answer_ids:
            raise ValueError("Cannot score an empty answer.")
        prompt = self._tokenize(self._render(messages), add_special=True)
        if self.context_window and len(prompt) + len(answer_ids) - 1 >= self.context_window:
            raise ScoringContextOverflow("Scoring context window exceeded.")
        if self.single_request_scores:
            grammar = "root ::= " + " ".join(f"<[{target}]>" for target in answer_ids)
            logprobs = self._forced_logprobs(
                prompt, answer_ids, cache_prompt=reuse_prefix, grammar=grammar,
            )
        else:
            logprobs = []
            for index, target in enumerate(answer_ids):
                logprobs.extend(self._forced_logprobs(
                    prompt + answer_ids[:index], [target],
                    cache_prompt=False, logit_bias=[[target, 1_000_000]],
                ))
        return math.fsum(logprobs), len(answer_ids)

    def generate(
        self,
        messages: list[dict[str, str]],
        do_sample: bool = False,
        stream: bool = False,
        stop_criteria: tuple[str, ...] = (),
        *,
        strip_output: bool = True,
    ) -> tuple[str, TokenUsage]:
        turn, closing_token = self._turn, self._closing_token
        previous = self._sequence
        self.reset_cache()

        prompt = self._render(messages)
        delta = turn.delta(messages, self._render) if turn is not None else None
        extra = self._tokenize(delta[0], add_special=False) if delta is not None else []
        if extra and extra[0] == closing_token:
            extra = extra[1:]
        append = bool(previous) and delta is not None and delta[1]
        tokens = (
            previous + extra if append else self._tokenize(prompt, add_special=True)
        )
        payload: dict[str, Any] = {
            "prompt": tokens,
            "stream": True,
            "n_predict": self.config["max_new_tokens"],
            "cache_prompt": append and self.use_kv_cache,
            "return_tokens": True,
            "timings_per_token": True,
        }
        if do_sample:
            payload.update(self.config.get("sampling", DEFAULT_SAMPLING))
        else:
            payload["temperature"] = 0.0

        text = ""
        generated: list[int] = []
        usage: TokenUsage | None = None
        finished = ended_with_eos = False
        with self._completion(payload, GenerationContextOverflow) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    detail = event["error"]
                    if isinstance(detail, dict) and self._context_error(detail.get("code"), detail):
                        raise GenerationContextOverflow("llama-server context window exceeded.")
                    raise RuntimeError(detail)
                ids = event.get("tokens") or []
                if not event.get("stop") and not event.get("content") and not ids:
                    continue
                generated.extend(ids)
                usage = TokenUsage(
                    input_tokens=len(extra)
                    if delta is not None
                    else event["tokens_evaluated"],
                    output_tokens=event["tokens_predicted"],
                    cached_tokens=event["timings"]["cache_n"],
                )
                if event.get("stop"):
                    if event.get("truncated"):
                        raise GenerationContextOverflow("llama-server context window exceeded.")
                    ended_with_eos = event.get("stop_type") == "eos"
                    finished = True
                    break
                chunk = event.get("content", "")
                text += chunk
                if stream:
                    print(chunk, end="", flush=True)
                if (end := _stop_end(text, stop_criteria)) is not None:
                    text = text[:end]
                    finished = True
                    break

        if not finished or usage is None:
            raise RuntimeError("llama.cpp disconnected before generation finished")

        if strip_output:
            text = text.strip()
        # Some server versions omit IDs for buffered UTF-8 bytes or special
        # tokens in streaming responses. Never reuse an incomplete sequence.
        if len(generated) == usage.output_tokens:
            self._sequence = tokens + generated
            if ended_with_eos and generated:
                self._closing_token = generated[-1]
        self._turn = _AssistantTurn.remember(prompt, messages, text)

        return text, usage
