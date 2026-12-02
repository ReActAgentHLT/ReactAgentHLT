# ReAct Agent HLT

This repository implements and evaluates **Direct**, **Chain-of-Thought (CoT)**, **ReAct**, and **Focused ReAct** agents on multi-hop question answering (**HotpotQA**) and arithmetic word problems (**GSM8K** and paired **GSM-Plus**), equipped with a retrieval search engine and a calculator.

Rather than serving as an exhaustive API manual (see [reactagenthlt/README.md](reactagenthlt/README.md) for full module signatures), this document explains how the codebase fits together and why the critical implementation and measurement choices were made.

---

## 1. Research Motivation & Experimental Framing

### Why small local models?
Most agent benchmarks focus on frontier cloud models, where tool use is already reliable. We wanted to examine the opposite end of the spectrum: **compact models (1.7B–3B parameters) that can run locally on a standard laptop or home desktop**. At this scale, parametric knowledge and multi-step mental arithmetic are limited, which gives external tools (`Search` and `Calculate`) the highest potential payoff—while also exposing where small models struggle to follow structured agent loops.

Our model lineup reflects that tension:
- **`google/gemma-2-2b-it`** and **`Qwen/Qwen2.5-3B-Instruct`** as representative small instruction-tuned transformers.
- **`LiquidAI/LFM3-1.7B`**, added after our initial two-model scope because of its strong Chain-of-Thought math performance. Including LFM3 let us test a concrete question: when a small model is already strong at CoT arithmetic, does giving it tools push it further, or do tool-formatting and multi-turn overhead actually hold it back? (In `configs/lfm3-1.7B.json` and the `llama-server` setup, we explicitly pass `{"enable_thinking": false}` so LFM3's built-in reasoning blocks do not confound the comparison between Direct, CoT, and ReAct.)

### Unified, task-agnostic prompting
In [reactagenthlt/agents/prompts.py](reactagenthlt/agents/prompts.py), all four modes (`direct`, `cot`, `react`, `focused_react`) share the exact same four few-shot examples—two factual QA problems and two math problems, presented in the same order (`_EXAMPLES`). The controller in [reactagenthlt/agents/react.py](reactagenthlt/agents/react.py) never reads a dataset or task label.

Keeping the prompt task-agnostic avoids leaking whether a question needs retrieval or arithmetic. In ReAct modes, the model itself has to decide when to call `Search[...]`, when to call `Calculate[...]`, and when to stop with `Finish[...]`.

### Benchmarks and why GSM-Plus
We evaluate across three datasets loaded in [reactagenthlt/preprocessing.py](reactagenthlt/preprocessing.py) (which supports both Hugging Face downloads and pinned local `.parquet`/`.jsonl` files via `path=`):
- **HotpotQA** (`distractor` validation split) for multi-hop factual retrieval.
- **GSM8K** (`test` split) for grade-school arithmetic word problems.
- **GSM-Plus** (`gsm_plus` vs. `gsm_plus_base`, 500 paired digit-expansion problems matched by `pair_id`).

We included **GSM-Plus** specifically to test whether CoT remains consistent when numbers grow larger, versus an agent that can offload arithmetic to a calculator. Crucially, we chose the published `digit expansion` subset from GSM-Plus rather than writing a script to randomly perturb numbers in GSM8K: naive numerical perturbation easily produces illogical or impossible word problems (such as percentages exceeding 100% or negative counts). Using GSM-Plus preserves problem validity while isolating numerical scale as the variable.

---

## 2. High-Level Architecture

The codebase is organized into four clean layers:

```text
evaluation.py  ──►  agents/react.py (ReActAgent)  ──►  language_model.py (Transformers / llama.cpp)
     │                     │
     │                     ├──► agents/parsing.py (strict parser & normalizer)
     │                     ├──► agents/prompts.py (matched 4-shot prompts & interventions)
     │                     └──► tools/            (SearchEngine, Calculator)
     │
     └──► preprocessing.py (HotpotQA, GSM8K, GSM-Plus loaders & corpus pooling)
```

1. **Inference & Scoring Layer ([reactagenthlt/language_model.py](reactagenthlt/language_model.py))**: Wraps Hugging Face `transformers` (`LanguageModel`) and local `llama-server` (`LlamaCppLanguageModel`) behind a shared `generate()` / `reset_cache()` / `answer_log_probability()` interface, handling KV-cache reuse, exact token-ID continuation, context-overflow detection, and log-probability scoring.
2. **Agent & Control Layer ([reactagenthlt/agents/](reactagenthlt/agents/))**: Defines `BaseAgent`, `StandardAgent`, `ReActAgent`, the strict action parser (`parsing.py`), the matched prompt presets (`prompts.py`), and color-formatted terminal tracing (`trace_output.py`).
3. **Tool Layer ([reactagenthlt/tools/](reactagenthlt/tools/))**: Provides `SearchEngine` (sparse BM25 and cached dense retrieval) and a sandboxed `Calculator`.
4. **Data & Evaluation Layer ([reactagenthlt/preprocessing.py](reactagenthlt/preprocessing.py), [reactagenthlt/evaluation.py](reactagenthlt/evaluation.py))**: Handles dataset loading, HotpotQA corpus construction, the evaluation loop, per-run metrics, optional perplexity/trajectory diagnostics, and CSV/PNG summary exports.

---

## 3. Critical Implementation Design Choices

### Strict fail-fast parsing & controlled stopping
In [reactagenthlt/agents/react.py](reactagenthlt/agents/react.py) and [reactagenthlt/agents/parsing.py](reactagenthlt/agents/parsing.py), we deliberately chose a **zero-retry, fail-fast** controller over forgiving output repair:

1. **Generation-time stopping**: `ReActAgent.ask()` passes `ACTION_END` (`Action\s*:\s*[A-Za-z]\w*\s*\[[^\[\]]*\]`) as a regex stop criterion in ReAct modes, and `FINISH_END` (`(?:^|\n)\s*Finish\s*\[[^\[\]]*\]`) in `direct` and `cot` baselines. `truncate_after_action()` / `truncate_after_finish()` then trim any trailing text. This stops the model from hallucinating its own `Observation:` lines or rambling past `Finish[...]`.
2. **Strict validation**: `parse_action()` insists that the command be the final non-blank line, forbids multiple commands in one turn, forbids unprompted control lines (`Action:`, `Observation:`, etc.) inside reasoning, and in ReAct modes only allows preceding reasoning lines if the reply opens with `Thought:`. `validate_final_answer()` rejects empty or placeholder answers (`"answer"`, `"final answer"`, `"your answer"`, `"number"`), and `normalize_tool_argument()` rejects empty normalized tool inputs.
3. **Immediate termination on error**: Any syntax or argument violation ends the question immediately and records the exact failure cause (`missing_action`, `malformed_action`, `multiple_actions`, `unsupported_action`, `invalid_tool_input`, or `invalid_final_answer`), flagged as `failed_action` in evaluation. Context overflows during generation raise `GenerationContextOverflow` and are recorded distinctly under `termination = "generation_context_overflow"` rather than being lumped together with `model_error`.

**Why not retry malformed turns?** Beyond keeping the comparison fair and bounding token usage, strict parsing is itself part of what we are testing. We wanted to measure whether small models can respect formal syntax rules—and how quickly that compliance degrades as the conversation history grows longer across multi-step tool calls.

### Focused ReAct interventions (`REITERATE` and `FORCE_FINISH`)
Small models frequently lose track of the original question or fall into repetition loops once several `Observation:` blocks enter the context. `focused_react` modifies the standard `react` loop in two minimal, surgical ways ([reactagenthlt/agents/react.py](reactagenthlt/agents/react.py), [reactagenthlt/agents/prompts.py](reactagenthlt/agents/prompts.py)):

- **Question reiteration (`REITERATE`)**: Before every ordinary model call, the user prompt appends a short reminder restating `Original question: {question}` and reminding the model to keep `Thought:` and `Action:` in plain text. This directly tests whether lightweight reiteration counteracts history-induced drift and reduces formal syntax failures.
- **Deduplication & forced finish (`FORCE_FINISH`)**: Every tool call is normalized (`normalize_tool_argument()` tokenizes `Search` queries into lowercase words and strips thousands commas in `Calculate` expressions) and tracked in `seen_actions`. In `focused_react`, if the model attempts an `(action, argument)` pair it has already executed, the controller skips running the tool again and grants **one extra forced turn** (`forced=True`) with `FORCE_FINISH`, asking for `Action: Finish[...]` using the evidence collected so far.

### Dual-backend inference, exact token-ID continuation & fair token accounting
Comparing single-turn baselines (`direct`, `cot`) against multi-turn agents (`react`, `focused_react`) requires trustworthy token counts and faithful multi-turn state. [reactagenthlt/language_model.py](reactagenthlt/language_model.py) includes several careful engineering safeguards to make that comparison fair across both Hugging Face `transformers` and quantized GGUF models served via `llama.cpp`:

- **Exact token-ID continuation (`_AssistantTurn`)**: Re-tokenizing previously generated assistant text at every turn can produce slightly different BPE token boundaries than the tokens the model actually sampled, leading to approximate token counts and broken KV-cache prefixes. Instead, both `LanguageModel` and `LlamaCppLanguageModel` retain the exact generated token IDs (`self._sequence`) and use `_AssistantTurn.delta()`—injecting a temporary `uuid4` marker into the previous assistant message via `_render()`—to isolate and tokenize *only* the newly added user suffix (`extra`), trimming any duplicated closing EOS token (`self._closing_token`). If a chat template mutates the prefix or a `llama-server` stream omits token IDs, the wrapper safely falls back to a fresh full tokenization.
- **Clean separation of `input_tokens` and `cached_tokens`**: `TokenUsage.input_tokens` counts only newly supplied prompt material (instructions, questions, observations, and chat-template framing), never re-charging for previous assistant output, and `cached_tokens` reports KV-cache reuse separately.
- **Model-specific template handling**: Gemma's chat template does not support a `system` role (`TemplateError: system role not supported`); `_render()` catches this cleanly and folds leading `system` messages into the first `user` turn so all models receive identical instructions without altering agent logic.

### Retrieval & calculator design
- **Pooled HotpotQA corpus & sparse BM25 ([reactagenthlt/tools/search_engine.py](reactagenthlt/tools/search_engine.py))**: `hotpotqa_corpus()` pools and deduplicates all `(title, content, document)` passages across the HotpotQA distractor validation split into a single shared search collection. `SearchEngine` supports both sparse retrieval (`BM25Okapi` with a Unicode word-regex `RetrievalTokenizer`) and dense retrieval (`sentence-transformers/all-MiniLM-L6-v2` with SHA-256 content-addressed `.npy` embedding caches under `.search_embeddings/`).
  - For the evaluation runs, we chose **sparse BM25** (`kind="sparse", search_by="document"`): it is fast, deterministic, easy to inspect, and preliminary checks (see [notebooks/search_eval.ipynb](notebooks/search_eval.ipynb)) confirmed that BM25 is already capable of retrieving the gold supporting documents when queried with the benchmark questions.
- **Sandboxed `Calculator` ([reactagenthlt/tools/calculator.py](reactagenthlt/tools/calculator.py))**: Validates expressions against a strict ASCII allowlist (`[0-9+*/.()\s-]+`) before calling `eval(expression, {"__builtins__": {}})`. Invalid expressions raise `ValueError`, which the controller maps to `invalid_tool_input` (counted as a `failed_action`) rather than `tool_error` (reserved for infrastructure issues like a missing search engine).

---

## 4. What We Measure & Why

Beyond final answer accuracy (`correct`, defined as `f1 >= 0.5` on HotpotQA via official answer normalization and exact numerical match on the last number for GSM8K/GSM-Plus), [reactagenthlt/evaluation.py](reactagenthlt/evaluation.py) records diagnostics designed to explain *how* and *why* runs succeed or fail:

### Format compliance, step efficiency & retrieval precision
- **Action & failure tracking**: `actions` (total model calls), `tool_calls`, `repeated_tool_attempts`, `failed_action`, and `actions_correct` (mean steps on solved questions). Comparing `actions_all` against `actions_correct` reveals whether extra steps help or simply drag out failing trajectories.
- **Search quality on HotpotQA**: `searches`, `gold_searches` (how many `Search` calls returned at least one gold supporting document), and `supporting_document_coverage` (fraction of a question's gold supporting passages retrieved over the run). This lets us compare the **precision of the model's search queries** against what the question actually requires.

### The `k` vs. `budget` trade-off
On HotpotQA, evaluating configurations such as `k=3, budget=7` versus `k=1, budget=13` (or `k=1, budget=15` in the Q6_K sweep) probes a central tension for small models:
- Larger `k` makes it more likely that one of the gold supporting paragraphs lands in the returned results on a single search.
- At the same time, returning more paragraphs per turn **saturates the conversation history much faster**, which can degrade attention and increase formal syntax failures (`failed_action`).

### Answer perplexity & step-by-step trajectory gain (`--perplexity`, `--trajectory`)
Binary accuracy only tells us whether the final string matched the reference answer—it hides whether a model was nearly right or completely lost, and whether tool observations actually helped.

- **`--perplexity` (Transformers only)**: After a valid `Finish[...]` turn, `_answer_perplexities()` computes both `final_answer_perplexity` (on the model's predicted answer) and `gold_answer_perplexity` (on the ground-truth answer) conditioned on the exact final-turn context right up to `Finish[`, without ever adding the gold answer into the conversation history.
- **`--trajectory` (Transformers and `llama.cpp`)**: `_gold_trajectory()` measures how much the model "learns" about the right answer at every step. Starting from a shared question-only prior (`index: 0`, conditioned only on the question plus `ANSWER_ONLY`), it replays the exact recorded conversation up to each observed tool call and logs:
  - `gold_ppl`: perplexity of the gold answer at that checkpoint.
  - `gain_bits`: cumulative log-probability improvement over the prior in bits, `(logprob - prior) / ln(2)`.

  This shows directly whether each `Search` or `Calculate` observation **moves the model closer to the right answer** or introduces distracting noise. To keep `llama.cpp` GGUF evaluations consistent with `transformers`, `LlamaCppLanguageModel.answer_log_probability()` supports both token-by-token `logit_bias` forcing and fast single-request GBNF grammar scoring (`single_request_scores=True`, forcing the complete gold-answer token sequence in one `/completion` call with `post_sampling_probs: false`, tested with `llama-server` b12864). `evaluate()` also supports `gold_prior_cache` (reusing question-only prior scores across modes) and `reuse_trajectory_prefix` (reusing consecutive observation prefixes).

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
- `configs/` — JSON model configurations for Transformers (`gemma2-2B.json`, `qwen2.5-3B.json`, `lfm3-1.7B.json`) and `llama-server` Q4 GGUFs (`gemma2-2B-q4.json`, `qwen2.5-3B-q4.json`, `lfm3-1.7B-q4.json`).
- `reactagenthlt/language_model.py` — `LanguageModel`, `LlamaCppLanguageModel`, and `TokenUsage`.
- `reactagenthlt/agents/` — `BaseAgent`, `StandardAgent`, `ReActAgent`, `parsing.py`, `prompts.py`, and `trace_output.py`.
- `reactagenthlt/tools/` — `SearchEngine` (BM25 / dense) and `Calculator`.
- `reactagenthlt/preprocessing.py` — HotpotQA, GSM8K, and GSM-Plus loaders and corpus builder.
- `reactagenthlt/evaluation.py` — Benchmark runner, scoring, perplexity/trajectory probes, and CSV/PNG summary aggregation.
- `scripts/` — Local Q6_K experiment runner (`run_q6_experiments.py`), reporting/regrading scripts, and optimization benchmarks.
- `notebooks/` — Exploratory dataset and retrieval evaluation notebooks (`datasets.ipynb`, `search_eval.ipynb`).
- `test/` — Unit and integration tests covering agents, parsing, preprocessing, retrieval, perplexity, trajectory scoring, and the Q6_K sweep.

### Quick Usage
Run an evaluation from the repository root:

```bash
python -m reactagenthlt.evaluation configs/qwen2.5-3B.json --dataset hotpotqa --mode focused_react --k 3 --budget 7 --n 100 --seed 0
```

For paired large-number evaluations, use `--dataset gsm_plus` for digit expansion and `--dataset gsm_plus_base` for the matching GSM8K originals (both default to 500 pairs with the same `--seed`):

```bash
python -m reactagenthlt.evaluation configs/qwen2.5-3B.json --dataset gsm_plus --mode react --seed 0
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

---

## 6. Local Q6_K Report Experiments

The Windows sweep uses Gemma 2 2B-IT, Qwen2.5 3B Instruct, and LFM3 1.7B
with Q6_K weights and `llama.cpp` b12864 on Vulkan. It samples 500 questions
per dataset with seed 0. Comparisons within a dataset use the same questions
in the same order.

| Dataset | ReAct and Focused ReAct settings |
| --- | --- |
| HotpotQA distractor validation | `k=3, budget=7` and `k=1, budget=15` |
| GSM8K main test | `k=3, budget=9` |
| GSM-Plus digit expansion test subset | `k=3, budget=9` |

Direct and CoT each run once per model and dataset. The default matrix has
42 configurations. Use `--dataset gsm_plus_base` for the matching GSM-Plus
originals, which use the same 500 pair IDs as the expanded questions.

From a checkout with its Python 3.12 environment:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_q6_experiments plan
.\.venv\Scripts\python.exe -m scripts.run_q6_experiments check
```

`plan` lists the configurations. `check` verifies the pinned dataset files,
sample IDs, weight checksums, and Vulkan runtime without loading a model.
Both use assets in the sibling `HLT_Project/.local-models` by default.
Supply `--assets` to point to a different directory with the same layout.

The explicit launch command is:

```powershell
.\.venv\Scripts\python.exe -u -m scripts.run_q6_experiments run
```

Add `--model gemma` or `--dataset hotpotqa` to select a portion of the
matrix. Add `--n 250` to set the sample size and `--slots 2` to run two
questions concurrently per model. The default uses one slot. Repeating
the command resumes any missing questions.
Each selected model gets a synthetic generation and scoring preflight when
its server starts. Use the same checkout, dependencies, and output directory
for resumed runs.

The scorer forces the complete gold-answer token sequence in one request
and uses pre-sampling log probabilities. It reuses question-only scores
across conditions by default. Add `--trajectory-cache` to reuse the
matching prompt prefix after the first tool observation. Use
`--no-prior-cache` to recompute question-only scores. Cross-step cache
reuse and batching can change floating-point results, so use one
configuration throughout a report comparison.

The default 500-question run writes to `results/perplexity-q6-fast-n500-seed0/`.
Use `--output` to choose a directory. The
protocol JSON records input checksums, source hashes and sample IDs. The
per-question CSVs include answer scores, token usage, tool and termination
diagnostics, and trajectories. The exported summary CSV and PNG include
aggregate metrics, with companion CSVs for termination counts and paired
ReAct outcomes. `trajectory_steps.csv` has one row per available checkpoint
with gold-answer perplexity and cumulative gain in bits.

Trajectory checkpoint 0 scores the gold answer given the question. Each
subsequent checkpoint includes the actual tool observation. Direct and CoT
have only checkpoint 0. Scoring context overflows retain the available
checkpoints and flag the missing remainder in the per-question CSV.
Generation context overflows have their own termination reason.

Run the small matched timing comparison with
`python -m scripts.benchmark_q6_optimizations`. It measures the single-request
scorer in one slot with fresh prompts, one slot with caches, and two slots
with caches. Timing and per-request CSVs go to
`results/perplexity-optimization-pilot/`.
