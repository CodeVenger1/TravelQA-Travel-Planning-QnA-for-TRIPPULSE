# tripqa-eval: baseline evaluation on the TripCraft QnA sets

Runs an open-source LLM over every question in the 3-, 5- and 7-day QnA TSVs, then scores both the
final answer and the reasoning against the ground truth (GT). It compares facts, not text: "2h10m",
"2 hours 10 minutes" and "130 minutes" count as the same value, while "$24" and "$42" never match,
however similar the sentences around them look.

```
TSVs ──► generate (model under test, vLLM) ──► generations.jsonl
                                                     │
                     ┌───────────────────────────────┤
                     ▼                               ▼
          judge (second model, vLLM)        deterministic checks (CPU)
          answer verdict, GT-step coverage   answer facts vs GT facts
          reasoning verdict, error type      arithmetic in the steps
                     │                       operand grounding in the data
                     └──────────────┬────────────────┘
                                    ▼
                score ──► report.md, by_split_category.csv, items.csv
                          (itinerary-level bootstrap CIs)
```

## 1. Setup on the server

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
python -m pytest -q tests/                              # 20 quick unit tests, CPU only

# Gemma and Llama models are gated: accept the licence on the model page, then
huggingface-cli login
# keep model weights on a large disk (the 9B + 27B models need ~75 GB)
export HF_HOME=/path/to/big/disk/hf_cache
```

Put the data files here (or change the paths in `configs/default.yaml`):

```
data/tripcraft_3day.tsv
data/tripcraft_5day.tsv
data/tripcraft_7day.tsv
```

The loader reads the raw UHRS TSV directly. The output of `extract_tsv.py` (`.json`) also works.
If a split is not ready yet, delete its line under `datasets:`.

## 2. Run order

| Step | Command | GPU | What you check |
|---|---|---|---|
| 1 | `python -m tripqa_eval check --config configs/default.yaml` | no | items per split, prompt lengths, `suggested_max_model_len` |
| 2 | `bash scripts/run_pilot.sh` | yes | `outputs/pilot/report/report.md`, items/s in `outputs/pilot/run_stats.jsonl` |
| 3 | fill `outputs/pilot/human_labels.csv`, then `python -m tripqa_eval agreement --config configs/default.yaml --run-name pilot --labels outputs/pilot/human_labels.csv` | no | judge vs human kappa |
| 4 | `nohup bash scripts/run_full.sh > logs/full.out 2>&1 &` (the 20K set; `SUBSET=` for every question) | yes | `outputs/qwen35_9b_nothink/report/report.md` |
| 5 | after the intern audit: set `gt_overrides:`, rerun `judge` and `score` | yes | numbers on the corrected GT |

Every GPU stage is resumable. If a job dies, run the same command again: finished items are skipped
and failed ones are retried. Each output file records the model settings; a rerun with different
settings into the same run is refused (use a new `--run-name`).

### The two subsets shipped in `subsets/`

| File | What | Used for |
|---|---|---|
| `pilot.txt` | 10 whole itineraries per split (30 itineraries, 2,092 questions), seed 42 | checking the setup; prompts and settings may be adjusted on it |
| `eval_20k.txt` | 20,000 questions, stratified by split × category in proportion to the data, seed 42 | the reported baseline |

The two never share an itinerary (rows with an identical context to a pilot row are also left out),
and the 58 repeated (context, question) pairs in the data are counted once. Both files list item ids,
so they work with the original TSVs. Rebuild them on the server to confirm they match:

```bash
python -m tripqa_eval sample --config configs/default.yaml --per-split 10 --seed 42 --out subsets/pilot.txt
python -m tripqa_eval sample --config configs/default.yaml --items 20000 --seed 42 \
  --exclude subsets/pilot.txt --out subsets/eval_20k.txt
```

The 20K questions are drawn from 966 of the 996 itineraries rather than as ~285 whole itineraries.
For the same number of questions this gives narrower confidence intervals, because questions about
one itinerary are correlated. `export` writes any subset as readable files:
`python -m tripqa_eval export --config configs/default.yaml --subset subsets/eval_20k.txt --out-dir export/eval_20k`.

### The pilot

`run_pilot.sh` samples 10 whole itineraries per split (all ~70 questions each, about 2,100 questions in
total), fixed by seed in `subsets/pilot.txt`. Use it to confirm, before the full run:

- the model follows the output contract (`final_missing_rate` and `truncated_rate` near 0),
- no prompt overflows the context (`generation_errors` in the report is empty),
- the judge agrees with humans (step 3; aim for kappa ≥ 0.6 on the answer verdict),
- the throughput: multiply the items/s in `run_stats.jsonl` by the item count from `check` to plan the full run.

Adjust prompts or settings on the pilot only. The 20K set shares no itinerary with it, so its
numbers stay clean. (When run on every question with `SUBSET=`, `run_full.sh` also writes a report
with the pilot itineraries left out, `report_excluding_pilot/`.)

### Human grading sheet (judge validation)

`human_labels.csv` holds 20 random questions per category, without the judge's verdicts. Fill two columns:

- `human_answer_verdict`: `correct`, `partially_correct` or `incorrect` (same rules as the judge: facts
  must match, the label conventions in the annotation guidelines are accepted)
- `human_reasoning_verdict`: `sound`, `minor_issues` or `flawed`

Two people grading the same sheet independently also gives you a human–human kappa, which is the ceiling
the judge can reach.

## 3. What gets measured

For each item:

| Field | Meaning |
|---|---|
| `answer_strict` / `answer_lenient` | 1, 0.5 or 0. Strict uses the GT label as written. Lenient accepts the dataset's inconsistent label conventions (positive gap: Feasible ≈ Under-determined; zero gap: any label; unstated house rule: Compliant ≈ Under-determined; dependency "reduced by" vs "reduced to"; a delay absorbed by the buffer stated as "no downstream delay" vs "X affected first, buffer reduced to Y"). |
| `answer_source` | `deterministic` (every core GT fact found in the answer), `judge`, or `no_final_answer` |
| `det_verdict_*` | fact check alone: match, partial, mismatch, undetermined (GT answer has no checkable fact) |
| `step_coverage` | share of GT reasoning steps the model's reasoning covers (judge) |
| `reasoning_sound` | judge says "sound" and no arithmetic error was found |
| `arith_errors` | equations in the model's steps that do not compute ("40 + 64 = 114") |
| `grounding` | share of operands that exist in the itinerary, the question, or an earlier result |
| `quadrant` | right/wrong answer × sound/flawed reasoning |
| `intent_pred` | category the model assigned to the question (intent probe) |

The report gives every rate per split, per category and per split × category, with 95% confidence
intervals from a bootstrap that resamples whole itineraries. The ~70 questions about one itinerary are
correlated, so resampling single questions would make the intervals look several times narrower than
they are.

GT facts that already appear in the question (for example "$1500 budget") are ignored when checking
an answer, because restating the question proves nothing.

Files in `outputs/<run>/report/`:

- `report.md`: the tables to share
- `by_split_category.csv`: the same numbers, one row per split × category, for plots
- `items.csv` / `items.jsonl`: one row per question with everything above, for error analysis
- `review_det_vs_judge.csv`: items where the fact check and the judge disagree; read 20 of them to see which side is wrong
- `summary.json`: all aggregates

## 4. Configuration

`configs/default.yaml` is commented. The settings people change most:

| Setting | When |
|---|---|
| `candidate.model` | the model under test (any Hugging Face chat model vLLM supports) |
| `candidate.enable_thinking` | `true` for a thinking run; also raise `max_tokens` and `max_model_len` (see `configs/thinking.yaml`) |
| `candidate.max_model_len` | set from `check`'s `suggested_max_model_len` for the longest split |
| `judge.model`, `judge.tensor_parallel_size` | pick a judge from a different model family than the candidate |
| `judge.include_context` | the judge also sees the itinerary and flags GT answers that look wrong (longer prompts) |
| `gt_overrides` | CSV with `item_id,action,gt_answer,gt_reasoning`; action is `keep`, `fix` or `exclude` |

Any value can be set from the command line: `--set candidate.max_tokens=4096 --set judge.tensor_parallel_size=2`.

Item ids are `<split>:<row>:<category>:<index>`, with the TSV row counted from 1 (header excluded) and
the index from 0 within the cell, the same numbering as the annotation guidelines.

`scoring.answer_rule` decides the answer verdict when the fact check and the judge disagree.
`fact_first` (default) counts a deterministic match as correct whatever the judge says; it guards
against a judge that misses a wrong number, but it cannot see a dropped text-only clause such as
"feasibility is not established". `judge_first` lets the judge decide. The `agreement` command scores
both rules against the human labels (`answer_rule_vs_human`); keep the one with the higher kappa.

When the GT of an item is corrected through `gt_overrides`, its old judgment is marked stale. The next
`judge` run grades only those items again.

### Using several GPUs

A 9B model fits on one GPU, so the fastest setup is one engine per GPU, each working on a different
share of the itineraries:

```bash
GEN_PROCS=4 bash scripts/run_full.sh                                   # 4 GPUs
GEN_PROCS=4 JUDGE_PROCS=2 JUDGE_GPUS_PER_PROC=2 bash scripts/run_full.sh  # judge on 2 GPUs each
```

With `JUDGE_GPUS_PER_PROC=2`, also set `judge.tensor_parallel_size: 2`. Shards split by itinerary, so
all questions about one itinerary stay on one GPU and share its prompt cache.

### A model that is already served

If the model runs behind `vllm serve` (or any OpenAI-compatible server), set `backend: openai`,
`base_url`, and `concurrency`. Set `tokenizer:` to the model's Hugging Face name to get exact
length checks.

## 4b. Judging with an external model (e.g. GPT-5 via API)

The local judge can be replaced or complemented by any chat model behind an OpenAI-compatible
Batch API. Only data files leave the server; no code is needed on the other side.

```bash
python -m tripqa_eval export-judge --config configs/default.yaml --exclude-subset subsets/try21.txt --out-dir judge_export_gpt5
```

This writes `judge_requests_partNN.jsonl` (5,000 requests per file, OpenAI Batch format: the same
system prompt, user message and strict JSON schema the local judge uses), the prompt and schema as
separate files, a `README.md` for whoever runs it, `manifest.json` with checksums, and an optional
standalone `run_judge_simple.py`. Answers without a final line are not exported; they score 0.
Options: `--model` (default `gpt-5`), `--reasoning-effort` (default `medium`), `--url`
(Azure batch uses `/chat/completions`), `--per-file`.

When the batch output comes back:

```bash
python -m tripqa_eval import-judge --config configs/default.yaml --exclude-subset subsets/try21.txt --judge-name gpt-5 --results results/*.jsonl
python -m tripqa_eval score --config configs/default.yaml --exclude-subset subsets/try21.txt --set judge.model=gpt-5 --out-dir outputs/qwen35_9b_nothink/report_gpt5
python -m tripqa_eval compare-judges --config configs/default.yaml --a gemma-3-27b-it-FP8-dynamic --b gpt-5
```

`import-judge` reports how many answers still lack a usable verdict and lists them in
`judge_missing__gpt-5.txt`; `export-judge --subset outputs/<run>/judge_missing__gpt-5.txt` makes a
retry file. Importing again appends; the newest usable verdict per question counts.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `context_overflow` in the report's generation errors | raise `candidate.max_model_len` to the value `check` suggests |
| CUDA out of memory at start-up | lower `gpu_memory_utilization`, or `max_model_len`, or add `llm_kwargs: {max_num_seqs: 64}` |
| high `truncated_rate` | the model loops or thinks too long: raise `max_tokens`, or check the decoding settings |
| high `final_missing_rate` | read a few raw `text` fields in `generations.jsonl`; the model may ignore the "Final answer:" line |
| `judge_parse_error` | already retried once; set `judge.structured_output: true` (default) or try a stronger judge |
| server has no internet | download the models on a machine that has it into `HF_HOME`, copy them over, `export HF_HUB_OFFLINE=1` |
| Qwen3.5 fails to load | it needs `vllm>=0.17.0`; check the model's vLLM recipe page |

## 6. Testing without a GPU

`backend: mock` replaces the model. `mock_mode: echo_gt` answers with the GT (should score ~100%),
`perturb` corrupts about half the answers (scores should drop to ~55%), `blank` gives no answers
(scores 0). `simulate` is a pretend LLM that makes the mistakes real models make (arithmetic slips,
invented values, misread questions, partial answers, label conventions, truncation), with a judge
that is wrong on purpose for ~6% of items. Use it to see a complete report; its numbers say nothing
about any real model. A 500-question demo set is in `subsets/demo_500.txt`:

```bash
SIM="--set candidate.backend=mock --set candidate.mock_mode=simulate --set judge.backend=mock \
     --set judge.mock_mode=simulate --set intent.backend=mock"
for s in generate intent judge score; do
  python -m tripqa_eval $s --config configs/default.yaml --run-name demo500 --subset subsets/demo_500.txt $SIM
done
```

```bash
python -m tripqa_eval generate --config configs/default.yaml --run-name mock \
  --set candidate.backend=mock --set judge.backend=mock --set intent.backend=mock
```

## Code map

```
tripqa_eval/
  config.py     YAML + --set overrides, defaults
  data.py       TSV loading, item ids, GT overrides, subsets, sharding
  prompts.py    context rendering, answer / judge / intent prompts, judge JSON schema
  backends/     vllm_backend.py, openai_backend.py, mock_backend.py
  runner.py     resumable chunked execution, settings guard
  stages.py     generate, judge, intent, check, sample, label-sheet, agreement
  parsing.py    steps / final answer / <think> split, judge JSON, intent label
  facts.py      typed fact extraction and matching (the deterministic answer check)
  reasoning.py  arithmetic validity and operand grounding
  scoring.py    per-item scores, cluster bootstrap, report
```
