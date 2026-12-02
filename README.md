# ReAct Agent HLT

This repository implements and compares **Direct**, **Chain-of-Thought (CoT)**, **ReAct**, and **Focused ReAct** agents on multi-hop question answering (**HotpotQA**) and arithmetic word problems (**GSM8K** and paired **GSM-Plus**), using a retrieval search engine and a calculator.

This document gives a high-level overview of the project and explains why we made the main implementation and evaluation choices. For full module APIs and `llama-server` commands, see [reactagenthlt/README.md](reactagenthlt/README.md).

---

## 1. Research Motivation and Experimental Setup

### Why small local models?
Most agent benchmarks focus on large cloud models, where tool calling already works well. We wanted to look at the opposite case: **small models (1.7B to 3B parameters) that can run locally on a normal laptop or home desktop**. With small models, internal knowledge and multi-step mental math are limited, so external tools (`Search` and `Calculate`) have more potential to improve results. At the same time, it is interesting to see how far we can push these models on standard literature benchmarks, and where they start failing to follow agent rules.

We tested three models:
- **`google/gemma-2-2b-it`** and **`Qwen/Qwen2.5-3B-Instruct`**: our initial two small instruction-tuned models.
- **`LiquidAI/LFM3-1.7B`**: added later because of its strong Chain-of-Thought math performance. Having LFM3 allowed us to test a specific question: when a small model is already very good at CoT math, does adding tools help it even more, or does the tool-loop overhead get in the way? In `configs/lfm3-1.7B.json` (and when running `llama-server`), we pass `{"enable_thinking": false}` so LFM3's built-in thinking mode does not mix with our Direct, CoT, and ReAct comparison.

### Unified, task-agnostic prompting
In [reactagenthlt/agents/prompts.py](reactagenthlt/agents/prompts.py), all four modes (`direct`, `cot`, `react`, `focused_react`) use the same four few-shot examples (`_EXAMPLES`): two factual QA questions and two math problems, in the same order. Also, the controller in [reactagenthlt/agents/react.py](reactagenthlt/agents/react.py) never receives a dataset or task label.

We did this so the prompt never leaks what kind of question the model is solving. In ReAct modes, the model must decide by itself when to call `Search[...]`, when to call `Calculate[...]`, and when to stop with `Finish[...]`.

### Benchmarks and why GSM-Plus
We evaluate on three datasets loaded in [reactagenthlt/preprocessing.py](reactagenthlt/preprocessing.py) (which supports both Hugging Face datasets and local `.parquet`/`.jsonl` files via `path=`):
- **HotpotQA** (`distractor` validation split) for multi-hop retrieval.
- **GSM8K** (`test` split) for arithmetic word problems.
- **GSM-Plus** (`gsm_plus` and `gsm_plus_base`, paired digit-expansion problems matched by `pair_id`).

In our experiments we sample 250 questions per dataset (`--n 250`, `--seed 0`). We added **GSM-Plus** to test whether CoT remains consistent when numbers become larger, compared to a ReAct agent that can offload arithmetic to a calculator. We chose the published `digit expansion` subset of GSM-Plus instead of perturbing GSM8K numbers ourselves, because naive number perturbation easily produces illogical problems (for example, percentages over 100%). Using GSM-Plus keeps the questions logically valid while testing larger numbers.

---

## 2. High-Level Architecture

The codebase is organized into four layers:

```text
evaluation.py  -->  agents/react.py (ReActAgent)  -->  language_model.py (Transformers / llama.cpp)
     |                     |
     |                     +--> agents/parsing.py (strict parser and normalizer)
     |                     +--> agents/prompts.py (matched 4-shot prompts and interventions)
     |                     +--> tools/            (SearchEngine, Calculator)
     |
     +--> preprocessing.py (HotpotQA, GSM8K, GSM-Plus loaders and corpus builder)
```

1. **Inference and Scoring Layer ([reactagenthlt/language_model.py](reactagenthlt/language_model.py))**: wraps Hugging Face `transformers` (`LanguageModel`) and local `llama-server` (`LlamaCppLanguageModel`) behind a common interface (`generate()`, `reset_cache()`, `answer_log_probability()`), handling KV-cache reuse, token-ID continuation, context-overflow detection, and log-probability scoring.
2. **Agent and Control Layer ([reactagenthlt/agents/](reactagenthlt/agents/))**: contains `BaseAgent`, `StandardAgent`, `ReActAgent`, the strict parser (`parsing.py`), the shared prompts (`prompts.py`), and colored terminal trace output (`trace_output.py`).
3. **Tool Layer ([reactagenthlt/tools/](reactagenthlt/tools/))**: implements `SearchEngine` (sparse BM25 and cached dense embeddings) and `Calculator`.
4. **Data and Evaluation Layer ([reactagenthlt/preprocessing.py](reactagenthlt/preprocessing.py), [reactagenthlt/evaluation.py](reactagenthlt/evaluation.py))**: handles dataset loading, HotpotQA corpus construction, the evaluation loop, metrics, optional perplexity/trajectory scoring, and CSV/PNG summary export.

---

## 3. Critical Implementation Design Choices

### Strict fail-fast parsing and controlled stopping
In [reactagenthlt/agents/react.py](reactagenthlt/agents/react.py) and [reactagenthlt/agents/parsing.py](reactagenthlt/agents/parsing.py), we chose a **zero-retry, fail-fast** controller instead of trying to repair bad outputs:

1. **Stopping during generation**: `ReActAgent.ask()` passes `ACTION_END` (`Action\s*:\s*[A-Za-z]\w*\s*\[[^\[\]]*\]`) as a regex stopping criterion in ReAct modes, and `FINISH_END` (`(?:^|\n)\s*Finish\s*\[[^\[\]]*\]`) in `direct` and `cot`. After generation, `truncate_after_action()` or `truncate_after_finish()` cuts any extra text. This prevents the model from inventing its own `Observation:` lines or continuing after `Finish[...]`.
2. **Strict validation**: `parse_action()` requires the action to be the last non-blank line, rejects multiple actions in one turn, rejects control lines (`Action:`, `Observation:`, etc.) inside reasoning, and in ReAct modes allows reasoning lines only if the output starts with `Thought:`. `validate_final_answer()` rejects empty or placeholder answers (`"answer"`, `"final answer"`, `"your answer"`, `"number"`), and `normalize_tool_argument()` rejects empty normalized tool arguments.
3. **Immediate stop on error**: any format or argument violation ends the run immediately and records the exact termination reason (`missing_action`, `malformed_action`, `multiple_actions`, `unsupported_action`, `invalid_tool_input`, or `invalid_final_answer`), which counts as a `failed_action`. Context overflows during generation raise `GenerationContextOverflow` and are recorded separately as `termination = "generation_context_overflow"` instead of `model_error`.

**Why not retry invalid turns?** First, it keeps the comparison fair and avoids unbounded token budgets. Second, rule compliance is something we specifically want to measure: we want to see if small models can follow formal syntax rules, how increasing the conversation history degrades their ability to stay formal, and whether reiteration helps.

### Focused ReAct interventions (`REITERATE` and `FORCE_FINISH`)
As tool observations accumulate, small models often drift away from the original question or repeat the same tool call. `focused_react` adds two targeted interventions to the standard `react` loop ([reactagenthlt/agents/react.py](reactagenthlt/agents/react.py), [reactagenthlt/agents/prompts.py](reactagenthlt/agents/prompts.py)):

- **Question reiteration (`REITERATE`)**: before each ordinary step, the prompt restates `Original question: {question}` and reminds the model to keep `Thought:` and `Action:` in plain text. This tests whether repeating the question helps the model stay coherent and follow the formatting rules as the history grows.
- **Repeated-action check and forced finish (`FORCE_FINISH`)**: tool arguments are normalized by `normalize_tool_argument()` (lowercased word tokens for `Search`, thousands commas removed for `Calculate`) and stored in `seen_actions`. In `focused_react`, if the model tries to repeat an `(action, argument)` pair it already ran, the controller does not run the tool again. Instead, it allows **one extra forced step** (`forced=True`) with `FORCE_FINISH`, asking for `Action: Finish[...]` based on the information gathered so far.

### Dual-backend inference, exact token-ID continuation, and fair token accounting
To compare single-turn baselines (`direct`, `cot`) fairly against multi-turn runs (`react`, `focused_react`), token counts and multi-turn histories need to be accurate across both Hugging Face `transformers` and quantized GGUF models in `llama.cpp`. [reactagenthlt/language_model.py](reactagenthlt/language_model.py) handles this in three ways:

- **Exact token-ID continuation (`_AssistantTurn`)**: re-tokenizing previous assistant text at every turn can produce slightly different token splits than what the model actually generated, leading to approximate token counts and KV-cache mismatches. To avoid this, both `LanguageModel` and `LlamaCppLanguageModel` keep the exact generated token IDs (`self._sequence`). On the next turn, `_AssistantTurn.delta()` places a temporary `uuid4` marker in the previous assistant message via `_render()` to isolate and tokenize only the new user suffix (`extra`), dropping any duplicated closing EOS token (`self._closing_token`). If a chat template changes the prefix or a `llama-server` stream drops token IDs, it falls back to fresh full tokenization.
- **Separating `input_tokens` from `cached_tokens`**: `TokenUsage.input_tokens` counts only newly added prompt tokens (instructions, questions, observations, and template framing), without re-counting old assistant outputs, while `cached_tokens` tracks KV-cache reuse separately.
- **Template compatibility**: Gemma's chat template does not support a `system` role (`TemplateError: system role not supported`). `_render()` catches this and merges leading `system` messages into the first `user` turn so every model receives the same instructions.

### Retrieval corpus, BM25, and Calculator
- **Pooled HotpotQA corpus ([reactagenthlt/preprocessing.py](reactagenthlt/preprocessing.py))**: in HotpotQA's `distractor` setting, each question comes with only 10 paragraphs (2 gold supporting documents and 8 distractors), while `fullwiki` relies on the full Wikipedia API. We chose a **middle way**: `hotpotqa_corpus()` collects and deduplicates all source and distractor passages from the entire `distractor` validation split into one shared corpus. Using only 10 paragraphs per question would be too restricted in practice, while the full Wikipedia API would be too large for our setup.
- **Sparse BM25 ([reactagenthlt/tools/search_engine.py](reactagenthlt/tools/search_engine.py))**: `SearchEngine` implements both sparse retrieval (`BM25Okapi` with a Unicode word-regex `RetrievalTokenizer`) and dense retrieval (`sentence-transformers/all-MiniLM-L6-v2` with SHA-256 cached `.npy` embeddings in `.search_embeddings/`). For the main evaluations we used **sparse BM25** (`kind="sparse", search_by="document"`): it is simple to implement and inspect, and our preliminary checks (see [notebooks/search_eval.ipynb](notebooks/search_eval.ipynb)) showed that BM25 can retrieve the gold documents when using the questions as queries.
- **Sandboxed `Calculator` ([reactagenthlt/tools/calculator.py](reactagenthlt/tools/calculator.py))**: checks expressions against an ASCII regex allowlist (`[0-9+*/.()\s-]+`) before calling `eval(expression, {"__builtins__": {}})`. Invalid expressions raise `ValueError` and end the run as `invalid_tool_input` (counted as a `failed_action`) rather than `tool_error` (used for infrastructure errors such as a missing search engine).

---

## 4. What We Measure and Why

Alongside final correctness (`correct`: `f1 >= 0.5` on HotpotQA using official normalization, and exact numerical match on the last number for GSM8K/GSM-Plus), [reactagenthlt/evaluation.py](reactagenthlt/evaluation.py) records several metrics to show what happens inside each run:

### Format compliance, step counts, and search precision
- **Actions and failures**: `actions` (total model calls), `tool_calls`, `repeated_tool_attempts`, `failed_action`, and `actions_correct` (mean actions on solved questions).
- **HotpotQA search quality**: `searches`, `gold_searches` (how many `Search` calls returned at least one gold supporting passage), and `supporting_document_coverage` (fraction of the question's gold supporting passages retrieved during the run). This lets us compare the precision of the model's queries against the documents it actually needs to find.

### The `k` vs. `budget` trade-off
On HotpotQA, testing different `(k, budget)` pairs (such as `k=3, budget=7` vs. `k=1, budget=13`) explores a direct trade-off:
- Retrieving more paragraphs (`k=3`) increases the chance of finding at least one of the two gold paragraphs in fewer searches.
- However, larger `k` also fills the conversation history much faster, which can hurt attention and increase syntax errors (`failed_action`).

### Answer perplexity and step-by-step trajectory gain (`--perplexity`, `--trajectory`)
Final accuracy only tells us if the answer string was right or wrong. With perplexity and trajectory scoring, we want to understand whether the agent's actions actually **move the model toward the right answer**, and how much the model "learns" about the right answer at each step.

- **`--perplexity` (Transformers only)**: after a valid `Finish[...]` turn, `_answer_perplexities()` computes `final_answer_perplexity` (on the model's answer) and `gold_answer_perplexity` (on the gold answer) conditioned on the exact final-turn context up to `Finish[`, without adding the gold answer to the history.
- **`--trajectory` (Transformers and `llama.cpp`)**: `_gold_trajectory()` scores the gold answer from a shared question-only prior (`index: 0`, conditioned only on the question plus `ANSWER_ONLY`) and then again after each observed tool call, recording:
  - `gold_ppl`: perplexity of the gold answer at that checkpoint.
  - `gain_bits`: cumulative log-probability gain over the prior in bits, `(logprob - prior) / ln(2)`.

  In `llama.cpp`, `LlamaCppLanguageModel.answer_log_probability()` supports both token-by-token `logit_bias` forcing and single-request GBNF grammar scoring (`single_request_scores=True`, forcing the full gold token sequence in one `/completion` call with `post_sampling_probs: false`, verified with `llama-server` b12864). `evaluate()` also supports `gold_prior_cache` (reusing question-only prior scores across modes) and `reuse_trajectory_prefix` (reusing consecutive observation prefixes).

---

## 5. Getting Started

### Installation
Create and activate a Python `>=3.12` virtual environment, then install the package:

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
.venv\Scripts\activate         # Windows
pip install -e .
```

### Project Layout
- `configs/`: JSON model configurations for Transformers (`gemma2-2B.json`, `qwen2.5-3B.json`, `lfm3-1.7B.json`) and `llama-server` Q4 GGUFs (`gemma2-2B-q4.json`, `qwen2.5-3B-q4.json`, `lfm3-1.7B-q4.json`).
- `reactagenthlt/language_model.py`: `LanguageModel`, `LlamaCppLanguageModel`, and `TokenUsage`.
- `reactagenthlt/agents/`: `BaseAgent`, `StandardAgent`, `ReActAgent`, `parsing.py`, `prompts.py`, and `trace_output.py`.
- `reactagenthlt/tools/`: `SearchEngine` (BM25 / dense) and `Calculator`.
- `reactagenthlt/preprocessing.py`: HotpotQA, GSM8K, and GSM-Plus loaders and corpus builder.
- `reactagenthlt/evaluation.py`: benchmark runner, scoring, perplexity/trajectory probes, and CSV/PNG summary export.
- `scripts/`: local Q6_K experiment runner (`run_q6_experiments.py`), reporting/regrading scripts, and optimization benchmarks.
- `notebooks/`: exploratory dataset and retrieval notebooks (`datasets.ipynb`, `search_eval.ipynb`).
- `test/`: unit and integration tests for agents, parsing, preprocessing, retrieval, perplexity, trajectory scoring, and the Q6_K sweep.

### Quick Usage
Run an evaluation from the repository root:

```bash
python -m reactagenthlt.evaluation configs/qwen2.5-3B.json --dataset hotpotqa --mode focused_react --k 3 --budget 7 --n 250 --seed 0
```

For paired large-number evaluations, use `--dataset gsm_plus` for digit expansion and `--dataset gsm_plus_base` for the matching GSM8K originals (both default to 500 pairs if `--n` is omitted, or pass `--n 250 --seed 0` to match our sweep):

```bash
python -m reactagenthlt.evaluation configs/qwen2.5-3B.json --dataset gsm_plus --mode react --n 250 --seed 0
```

Add `--perplexity` (Transformers configs) or `--trajectory` (Transformers or `llama_cpp` configs) to record answer perplexity and per-step information gain (`gain_bits`):

```bash
python -m reactagenthlt.evaluation configs/qwen2.5-3B.json --dataset gsm8k --mode react --n 10 --perplexity --trajectory
```

Run the test suite:

```bash
python -m unittest discover -s test -v
```

See [reactagenthlt/README.md](reactagenthlt/README.md) for detailed module APIs and `llama-server` launch commands.
