# Package Documentation

## Language Model (`reactagenthlt.language_model`)

- `language_model.py` (`LanguageModel`, `LlamaCppLanguageModel`, `TokenUsage`):
  provides a uniform `generate()` / `reset_cache()` interface across two backends:
  - **`transformers`** (default): loads a Hugging Face causal LM from a JSON
    config file, manages KV-cache reuse across turns, and forwards optional
    `"chat_template_kwargs"` to `apply_chat_template()` (used e.g. to disable
    native thinking in `configs/lfm3-1.7B.json`).
  - **`llama_cpp`**: connects to a local `llama-server` (`llama.cpp`) via JSON
    config (`"backend": "llama_cpp"`, `"base_url": "http://127.0.0.1:8080"`) or
    directly with `LlamaCppLanguageModel(base_url, model, max_new_tokens)`,
    supporting prefix KV caching and regex stop criteria.

Both backends carry forward sampled token IDs on a normal continuation and
tokenize only the new suffix. With `kv_cache` enabled (the default), they also
reuse matching KV entries. A different history, a chat template that rewrites
the previous prompt, or a `llama-server` stream that omits some sampled IDs
falls back to a freshly tokenized prompt.

`input_tokens` counts newly supplied prompt material (instructions, questions,
observations and chat-template framing), not previous assistant output. This
count does not depend on a cache hit. `output_tokens` counts tokens sampled by
the model, including tokens hidden by stop handling or decoding. `cached_tokens`
reports KV reuse separately and should not be subtracted from `input_tokens`.

### Quantized models (GGUF)

The `configs/*-q4.json` files target `Q4_K_M` weights via `llama-server`.
Start **one** of these servers at a time; all three configs use port `8080`.
The first launch downloads the weights. If you already have the GGUF file,
replace `-hf <repo>:Q4_K_M` with `-m /path/to/model.gguf`.

```bash
# configs/gemma2-2B-q4.json
llama-server -hf bartowski/gemma-2-2b-it-GGUF:Q4_K_M --port 8080 --alias gemma2-2b-q4

# configs/lfm3-1.7B-q4.json (disable native thinking as in the Transformers config)
llama-server -hf LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --port 8080 --alias lfm3-1.7b-q4 \
  --chat-template-kwargs '{"enable_thinking":false}'

# configs/qwen2.5-3B-q4.json
llama-server -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M --port 8080 --alias qwen2.5-3b-q4
```

In a separate terminal, run either agent with the matching config:

```bash
uv run python -m reactagenthlt.agents.standard configs/gemma2-2B-q4.json --stream
uv run python -m reactagenthlt.agents.react configs/gemma2-2B-q4.json --stream
```

## Agents (`reactagenthlt.agents`)

The `agents` package separates action parsing, prompts, and agent loops:

- `base.py` (`BaseAgent`, `Response`): abstract agent interface with shared
  `system_prompts`, `history`, `add_system_prompt()`, and `clear_ctx()`.
- `standard.py` (`StandardAgent`): single-turn chat agent (`python -m
reactagenthlt.agents.standard <config>`).
- `parsing.py` (`parse_action`, `InvalidOutput`, `validate_final_answer`,
  `normalize_tool_argument`, `truncate_after_action`): strict parser for
  `Action: Name[arg]` (ReAct modes) and `Finish[answer]` (Direct / CoT
  baselines).
- `prompts.py`: `PROMPTS` provides presets for all four modes. Each uses the
  same four examples: two factual QA and two math problems. Focused ReAct
  shares the ReAct preset and adds interventions (`REITERATE`, `FORCE_FINISH`).
- `react.py` (`ReActAgent`, `RunResult`, `StepTrace`): `ask()` runs the chosen
  controller and returns the answer, token usage, timing, and full trace.

```python
from reactagenthlt import LanguageModel
from reactagenthlt.agents import ReActAgent, StandardAgent
from reactagenthlt.agents.prompts import PROMPTS
from reactagenthlt.tools import Calculator, SearchEngine

model = LanguageModel("configs/qwen2.5-3B.json")
agent = StandardAgent(model)
response = agent.ask("Hello!", do_sample=False, stream=False)

react_agent = ReActAgent(
    model,
    search_engine=SearchEngine(kind="sparse", search_by="document", top_k=3),
    calculator=Calculator(),
)
react_agent.add_system_prompt(PROMPTS["focused_react"])
result = react_agent.ask("Your question", mode="focused_react")
print(result.answer, result.termination)
```

Run the interactive ReAct chat with `python -m reactagenthlt.agents.react
<config>` (add `--stream` for live model output). The chat shows each model
reply and the actual observations returned by the tools. It colors `Question:`,
`Thought:`, `Action:`, `Observation:`, and `Answer:` in a terminal; set
`NO_COLOR=1` for plain text. Use `--mode` to choose `react` (default),
`focused_react`, `direct`, or `cot`. The CLI and evaluator install the matching
system prompt. In Python, choose a preset or pass your own instructions to
`add_system_prompt()`; `mode` only selects the controller and output parser.
Use `-k N` or `--k N` to set the number of paragraphs returned by each
`Search` action (default: 4).

Supported actions:

- `Search[query]` — retrieves top-`k` passages via `SearchEngine`.
- `Calculate[expression]` — evaluates an arithmetic expression via `Calculator`.
- `Finish[answer]` — terminates the loop and returns the final answer.

## Evaluation (`reactagenthlt.evaluation`)

Run a single evaluation from the repository root:

```bash
python -m reactagenthlt.evaluation configs/qwen2.5-3B.json \
  --dataset hotpotqa --mode focused_react --k 3 \
  --budget 7 --n 100 --seed 0
```

Use `--help` for all options. Results are saved as per-question CSVs in
`results/` by default (ignored by git).

### Paired ReAct vs Focused ReAct report from saved runs

Use the per-question CSVs from one ReAct run and one Focused ReAct run.
Matching requires the same model, dataset, `k`, and budget. Use the same
question sample in both runs to maximize matches. Replace the two input
paths with your saved files and run this from the repository root.

```bash
python - <<'PY'
import pandas as pd

from reactagenthlt.evaluation import save_summary, summarize, summary_companions

runs = pd.concat(
    [pd.read_csv("results/react.csv"), pd.read_csv("results/focused_react.csv")],
    ignore_index=True,
)
summary = summarize(runs)
companions = summary_companions(runs)
paired = companions.get("Paired ReAct vs Focused ReAct outcomes")
if paired is not None:
    print(paired.to_string(index=False))
else:
    print("No paired outcomes. Check the modes and run settings.")
csv_path, png_path = save_summary(
    summary, directory="results", stem="paired_report", companions=companions,
)
print(f"Saved {csv_path} and {png_path}")
PY
```

The CSV contains the aggregate metrics for both modes. The PNG also
includes the termination breakdown and paired outcomes.

### Paired GSM-Plus digit expansion

`gsm_plus` evaluates the expanded questions from the published GSM-Plus
`digit expansion` test subset. `gsm_plus_base` evaluates their original
GSM8K questions. Both default to 500 of the 1,319 pairs. Use the same
`--seed` and sample size in all runs to select the same pairs. The
`pair_id` column is the zero-based row index in the pinned GSM-Plus test
split and can be used to join results across datasets and modes.

```bash
for dataset in gsm_plus_base gsm_plus; do
  for mode in cot react; do
    python -m reactagenthlt.evaluation configs/qwen2.5-3B.json \
      --dataset "$dataset" --mode "$mode" --seed 0
  done
done
```

The loader uses the published questions and numerical answers from
[GSM-Plus](https://huggingface.co/datasets/qintongli/GSM-Plus). Both conditions
use the GSM8K accuracy metric.

### Optional answer diagnostics

Add `--perplexity` with a **Transformers** config to write two extra columns:
`final_answer_perplexity` and `gold_answer_perplexity`. Both score only the
answer text, conditioned on the same actual final-turn context up to the
opening answer bracket. The gold answer is scored in a separate, cache-free
pass and is never added to the agent's history. Both values are blank if the
agent does not return a valid final answer. The current `llama_cpp` backend
is not supported for this option.

```bash
uv run python -m reactagenthlt.evaluation configs/qwen2.5-3B.json \
  --dataset gsm8k --mode react --n 10 --perplexity
```

Add `--trajectory` with a **Transformers** or **llama_cpp** config to score the
gold answer from a shared question-only prior and after each observed tool
call. The evaluation replays the recorded messages after each run and
appends the same answer-only instruction at every checkpoint. The
`gold_trajectory` CSV cell is a JSON array with `index`, `action`,
`gold_ppl`, and cumulative `gain_bits`. Index 0 is the prior. The CSV also
includes `prior_gold_ppl`, `final_gold_ppl`, and `final_gain_bits`. The
evaluation keeps completed checkpoints and records the failed checkpoint in
`trajectory_error` if scoring exceeds the context window. Final PPL and gain
are blank for that question.

The summary reports `mean_final_gain_bits` and `scored_questions`, including
unfinished runs with valid scores.

For GGUF, trajectory scoring uses the native `/completion` API and issues
one cache-disabled request per gold token at each checkpoint. The build must
return the forced token's ID and pre-sampling `logprob` in
`completion_probabilities`. This was verified with stock llama-server
b12864. The scorer raises an error if the server cannot supply a valid
target log probability.

```bash
uv run python -m reactagenthlt.evaluation configs/qwen2.5-3B-q4.json \
  --dataset gsm8k --mode focused_react --n 10 --trajectory
```

Programmatic API:

- `evaluate(model, dataset, k, budget, *, mode="react", n=None, seed=0,
verbose=False, perplexity=False, trajectory=False)` → per-question `DataFrame` (live running metrics on progress
  bar; pass `verbose=True` / `--verbose` for one status row per question).
- `summarize(df)` → aggregated metrics per `(model, dataset, mode, k, budget)`.
- `save_results(df, directory=RESULTS_DIR)` → writes a timestamped CSV.
- `save_summary(summary, directory=RESULTS_DIR, stem="summary")` /
  `save_summary_png(summary, path)` → saves the summary table as CSV and PNG.

Metrics per question:

- Common: `actions`, `tool_calls`, `repeated_tool_attempts`, `failed_action`,
  `seconds`, `input_tokens` (new prompt material only), `output_tokens`, `correct`.
  The summary reports per-question means for both tool counts.
- HotpotQA: `em`, `precision`, `recall`, `f1` (official normalization; `correct`
  when `f1 >= 0.5`), `searches`, `gold_searches`.
- GSM8K and GSM-Plus: numerical match on the last number in the prediction
  (with thousands commas stripped).

## Preprocessing (`reactagenthlt.preprocessing`)

- `load_hotpotqa(setting="distractor", train=False, *, include_context=False)` →
  `DataFrame` with `question`, `answer` (plus `id`, `context`, `supporting_facts`
  when `include_context=True`).
- `load_gsm8k(setting="main", train=False, reasoning=False)` → `DataFrame` with
  `question`, `answer` (parsed after `####` unless `reasoning=True`).
- `load_gsm_plus(original=False)` → `DataFrame` with `pair_id`, `question`,
  and `answer` for the digit expansion subset. Set `original=True` for the
  paired GSM8K questions.
- `hotpotqa_corpus(rows=None)` → deduplicated `DataFrame` of `title`, `content`,
  `document`.
- `hotpotqa_supporting_documents(row)` → set of gold supporting passages for a
  HotpotQA row.

## Tools (`reactagenthlt.tools`)

- `SearchEngine(kind="sparse", search_by="document", top_k=3, *, corpus=None)`:
  retrieves top-`k` passages using BM25 (`"sparse"`) or
  `sentence-transformers/all-MiniLM-L6-v2` (`"dense"`, cached in
  `.search_embeddings/`).
- `Calculator()`: evaluates arithmetic expressions (`+`, `-`, `*`, `/`,
  parentheses) after strict regex validation.

## Testing

```bash
python -m unittest discover -s test -v
```
