# TravelQA: Travel-Planning QnA for TripPulse

Itinerary-grounded question answering for LLM travel-planning agents.

**B.Tech Project (BTP), Department of Computer Science and Engineering, SECS, IIT Bhubaneswar**
Author: Shatadeep De (23CS01072)
Supervisor: Dr. Shreya Ghosh

This repository holds the code, prompts, results and poster for the first phase of the project:
a seven-category question-answering benchmark built on TripCraft itineraries, and a first baseline
of an open-weight LLM graded by an LLM judge.

---

## Contents

1. [Motivation](#1-motivation)
2. [Problem statement](#2-problem-statement)
3. [Repository layout](#3-repository-layout)
4. [Question taxonomy](#4-question-taxonomy)
5. [Dataset](#5-dataset)
6. [QnA generation](#6-qna-generation)
7. [Ground-truth audit](#7-ground-truth-audit)
8. [Evaluation pipeline](#8-evaluation-pipeline)
9. [Phase 1 results](#9-phase-1-results)
10. [Branches and versions](#10-branches-and-versions)
11. [Next phase](#11-next-phase)
12. [References](#12-references)
13. [Acknowledgements](#13-acknowledgements)

---

## 1. Motivation

Travel-planning agents are usually evaluated on one prompt and one plan. TravelPlanner [5] and
TripCraft [1] score the itinerary an agent returns for a single query. Real use does not stop there:
travellers ask about the plan. *Do we reach lunch on time? What if the museum visit runs late? Does
this stay allow visitors?*

An agent that cannot answer such questions about its own itinerary cannot support a planning
dialogue. Multi-agent planners such as TripPulse [2], and multi-turn or assistant settings such as
GroupTravelBench [4] and TraveLLaMA [3], depend on this ability.

The long-term goal of this project is dialogue-based travel-planning QA on TripPulse-generated
itineraries. Phase 1 builds the single-turn benchmark and its first baseline.

## 2. Problem statement

Given a TripCraft itinerary *I = (P, R, C)*, where

- *P* is the day plan (timed stops, transfers, nearest-transit distances),
- *R* is the reference information (flights, accommodations, restaurants, attractions),
- *C* is the set of trip constraints (budget, group size, local constraints, persona),

and a question *q* of category *k* (one of the seven categories in Section 4), produce numbered
reasoning steps *s* and a final answer *a* that can be derived from *I* alone.

We measure how often *(s, a)* agrees with an audited ground truth *(s\*, a\*)*: whether the final
answer is correct, how much of the reference reasoning the model covers, and whether its reasoning
is sound.

## 3. Repository layout

```
.
├── README.md
├── .gitignore
├── QnA generation/            scripts for the QnA generation step
│   ├── main.py
│   ├── master_payload_generator.py
│   ├── methods.py
│   ├── qna_data_extraction.py
│   ├── qna_generator.py
│   └── test.py
├── Evaluation/
│   └── tripqa-eval/           evaluation pipeline (has its own detailed README)
│       ├── configs/           run configurations (default.yaml, thinking.yaml)
│       ├── data/              place the TSV files here (not tracked)
│       ├── scripts/           run_pilot.sh, run_full.sh, slurm_full.sbatch
│       ├── subsets/           fixed question subsets (pilot, 20K evaluation set, demo)
│       ├── tests/             unit tests (CPU only)
│       └── tripqa_eval/       the Python package
├── prompts/
│   ├── qna_generation_prompt_v2.txt   prompt used to generate the QnA pairs
│   └── judge_prompt_v3.txt            few-shot grading prompt for the LLM judge
├── reports/
│   ├── tripqa_baseline_report.tex     Phase 1 results report (LaTeX)
│   └── tripqa_baseline_report.pdf
└── poster/
    ├── btp_poster.tex                 BTP poster, 42 x 21 in (LaTeX, TikZ)
    └── btp_poster.pdf
```

Not tracked (see `.gitignore`): the source TSV files, model outputs (`outputs/`), Hugging Face
caches, and the GPT-5 judge export (`judge_export_gpt5/`, about 1.4 GB).

## 4. Question taxonomy

The questions are grouped into seven reasoning categories, defined with the BTP supervisor. Each
category has a fixed question shape, so categories stay separable.

| Code | Category | The question asks for |
|---|---|---|
| GR | Global reasoning | plan-wide totals, averages or budget share across several items |
| PV | Plan verification | whether the schedule works as written; the buffer between two planned stops |
| DI | Dependency impact | the first later commitment hit by a stated delay, and by how much |
| CC | Constraint compliance | whether a named item meets a stated cuisine, house rule or cost requirement |
| EE | Environmental evidence | how much of a visit or transfer overlaps a stated weather window |
| CF | Counterfactual intervention | the recomputed outcome after a skip, swap or reorder |
| HA | Hidden assumption | an unstated condition the plan relies on (pace, travel mode, capability) |

## 5. Dataset

QnA pairs for the 3-, 5- and 7-day TripCraft itineraries, about 10 pairs per category per itinerary.

| Category | 3-day | 5-day | 7-day | Total |
|---|---:|---:|---:|---:|
| GR | 3,417 | 3,179 | 3,262 | 9,858 |
| PV | 3,417 | 3,186 | 3,282 | 9,885 |
| DI | 3,425 | 3,198 | 3,303 | 9,926 |
| CC | 3,440 | 3,210 | 3,310 | 9,960 |
| EE | 3,437 | 3,210 | 3,310 | 9,957 |
| CF | 3,438 | 3,208 | 3,308 | 9,954 |
| HA | 3,444 | 3,220 | 3,304 | 9,968 |
| **All** | **24,018** | **22,411** | **23,079** | **69,508** |
| Itineraries | 344 | 321 | 331 | 996 |

Each row of a source TSV is one itinerary. The columns used are the trip fields (`org`, `dest`,
`days`, `visiting_city_number`, `date`, `people_number`, `local_constraint`, `budget`, `query`,
`level`, `persona`), the plan (`annotation_plan`), the reference tables (`reference_information`),
and one column per category holding a list of `{question, reasoning_path, ground_truth_answer}`
objects. The 5-day and 7-day files contain 3 and 1 rows without a plan, which the loader skips.

The data files are not part of this repository. To run the evaluation, place them at:

```
Evaluation/tripqa-eval/data/tripcraft_3day.tsv
Evaluation/tripqa-eval/data/tripcraft_5day.tsv
Evaluation/tripqa-eval/data/tripcraft_7day.tsv
```

**Example item** (3-day set, plan verification)

> **Q:** Can travelers leave El Pinto at 10:45 and arrive at Albuquerque airport for flight F0683108
> departing at 11:58?
> **Steps:** Step 1: El Pinto ends at 10:45. Step 2: Flight departs at 11:58. Step 3: Buffer = 1 hour 13 minutes.
> **Answer:** Feasible, with a 1 hour 13 minute buffer.

## 6. QnA generation

The QnA pairs were generated with GPT-5 by the Microsoft Research team, using the prompt in
`prompts/qna_generation_prompt_v2.txt`. One call returns one pair per category for one itinerary.

The prompt is one-shot and schema-bound:

| Element | What it enforces |
|---|---|
| Role | an expert benchmark architect for spatio-temporal travel reasoning |
| Closed-world evidence policy | only facts present in the row; deterministic arithmetic allowed; hypothetical values only when the question states them as a what-if; no outside knowledge (typical speeds, opening hours, weather) |
| Specificity gate | each question names at least two exact anchors from the data, at least one exact value or constraint, and one concrete operation or decision |
| Quality rules | at least three distinct input facts and at least one visible calculation per question; one primary question; a decisive answer (Feasible, Infeasible, Compliant, Non-compliant, Under-determined, or an exact quantity) |
| Category definitions | the purpose and a question shape for each of the seven categories |
| Reasoning path | 3 to 6 numbered steps, each citing a source column, computing a value, comparing it or concluding |
| Worked example | one full itinerary (Savannah to Baltimore) with its seven QnA pairs |
| Output contract | one JSON object with exactly seven keys in a fixed order, each holding `question`, `reasoning_path` and `ground_truth_answer` |

The scripts in `QnA generation/` cover this step: building the per-itinerary request payloads
(`master_payload_generator.py`), generation (`qna_generator.py`), extracting the generated pairs
from the output files (`qna_data_extraction.py`) and shared helpers (`methods.py`), with `main.py`
as the entry point.

## 7. Ground-truth audit

The ground truth was written by an LLM, so it must be audited before it serves as a benchmark.
Every item is labelled with one or more codes from five error classes.

| Error class | Codes | Meaning |
|---|---|---|
| Badly built question | UNANSWERABLE, INVERTED | the question needs data the row lacks, or reverses the requirement |
| Wrong reasoning or answer | ARITH, TIME, LOOKUP, PREMISE, SCOPE, INTENT-SHIFT, LOGIC | wrong sum or ratio, wrong clock or duration arithmetic, a value that differs from the data, a wrong starting fact, wrong items included, an answer to a different question, wrong logic |
| Rounding | ROUND | only the last digit is off |
| Inconsistent labelling | CONV-BUFFER, CONV-ZERO, CONV-AMOUNT, CONV-HOUSERULE | the label breaks the project's labelling conventions |
| Data issue | DATA-ISSUE | the source tables themselves are broken (not an item error) |

Each audited item receives a status (OK, ERROR, RELABEL, BAD-QUESTION or DATA-ISSUE), the evidence
used, and a corrected reasoning path and answer where a correction is possible. An automated
pre-check of the 3-day set flags about 1 item in 9: 4 to 5% real errors and about 7% label-convention
breaks. The evaluation pipeline reads corrections through `gt_overrides` (Section 8.4).

## 8. Evaluation pipeline

`Evaluation/tripqa-eval/` runs an open-weight model over the questions, grades its answers and
reasoning against the ground truth, and writes a report with confidence intervals. Its own
`README.md` documents every command and option; this section is a summary.

```
TSVs --> generate (model under test, vLLM) --> generations.jsonl
                                                     |
                    +--------------------------------+
                    v                                v
         judge (second LLM)                 deterministic checks (CPU)
         answer verdict, step coverage      answer facts vs GT facts
         reasoning verdict, error type      arithmetic in the steps
                    |                       operand grounding in the data
                    +---------------+----------------+
                                    v
                score --> report.md, by_split_category.csv, items.csv
                          (itinerary-level bootstrap CIs)
```

### 8.1 Setup

Python 3.10 or newer and a CUDA GPU. Phase 1 ran on one NVIDIA L40 (46 GB), with the model under test
and the judge loaded one at a time. On that card the FP8 27B judge needs
`--set judge.gpu_memory_utilization=0.95` and `judge.llm_kwargs: {enforce_eager: true}` in the config.

```bash
cd Evaluation/tripqa-eval
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests/
huggingface-cli login
export HF_HOME=/path/to/large/disk/hf_cache
```

Gemma models are gated on Hugging Face: accept the licence on the model page before downloading.

### 8.2 Run order

```bash
python -m tripqa_eval check    --config configs/default.yaml
python -m tripqa_eval generate --config configs/default.yaml --subset subsets/eval_20k.txt
python -m tripqa_eval judge    --config configs/default.yaml --subset subsets/eval_20k.txt
python -m tripqa_eval intent   --config configs/default.yaml --subset subsets/eval_20k.txt
python -m tripqa_eval score    --config configs/default.yaml --subset subsets/eval_20k.txt
```

| Command | GPU | Purpose |
|---|---|---|
| `check` | no | item counts per split and exact prompt lengths |
| `sample` | no | build a subset: whole itineraries (pilot) or N stratified questions |
| `export` | no | write the questions of a subset as JSON and CSV |
| `generate` | yes | the model under test answers every question |
| `judge` | yes | a second model grades answers and reasoning against the ground truth |
| `intent` | yes | optional probe: can the model name the question category |
| `score` | no | deterministic checks plus judge verdicts, tables, CIs and `report.md` |
| `export-judge` / `import-judge` | no | run the judge through an external Batch API (for example GPT-5) |
| `compare-judges` | no | agreement between two judges on the same answers |
| `label-sheet` / `agreement` | no | human grading sheet and Cohen's kappa against the judge |

Every GPU stage is resumable: rerunning the same command skips finished items and retries failed
ones. Each output file records the model settings, and a rerun with different settings into the same
run is refused.

### 8.3 Subsets

| File | Contents | Use |
|---|---|---|
| `subsets/pilot.txt` | 10 whole itineraries per split (30 itineraries, 2,092 questions) | checking the setup and tuning prompts |
| `subsets/eval_20k.txt` | 20,000 questions, stratified by split and category, seed 42 | the reported baseline |
| `subsets/demo_500.txt` | 500 questions | testing without a GPU (mock backends) |

The pilot and the 20K set share no itinerary. The 21 questions inspected while checking the answer
prompt are listed in `subsets/try21.txt` on the evaluation server and are excluded from scoring with
`--exclude-subset subsets/try21.txt`.

### 8.4 Configuration

`configs/default.yaml` holds the Phase 1 settings. Any value can be overridden on the command line,
for example `--set candidate.max_tokens=4096`.

| Setting | Phase 1 value |
|---|---|
| `candidate.model` | `Qwen/Qwen3.5-9B` |
| `candidate.enable_thinking` | `false` |
| `candidate.temperature` | `0.0` (greedy) |
| `candidate.max_tokens` / `max_model_len` | `4096` / `32768` |
| `judge.model` | `RedHatAI/gemma-3-27b-it-FP8-dynamic` |
| `judge.structured_output` | `true` (JSON-schema constrained) |
| `scoring.answer_rule` | `judge_first` for the reported numbers (`fact_first` is the default) |
| `gt_overrides` | `null`; after the audit, a CSV with `item_id,action,gt_answer,gt_reasoning` |

`configs/thinking.yaml` is a second configuration for the same model with thinking enabled.

Item ids have the form `<split>:<row>:<category>:<index>`, for example `3day:30:plan_verification:9`.

### 8.5 External judge (GPT-5)

The judge can also run behind any OpenAI-compatible Batch API. Only data files leave the server.

```bash
python -m tripqa_eval export-judge --config configs/default.yaml \
  --exclude-subset subsets/try21.txt --out-dir judge_export_gpt5
```

This writes `judge_requests_partNN.jsonl` (5,000 requests per file, OpenAI Batch format, with the
system prompt from `prompts/judge_prompt_v3.txt` and a strict JSON schema), the prompt and schema as
separate files, and `manifest.json`. When the batch output returns:

```bash
python -m tripqa_eval import-judge --config configs/default.yaml \
  --exclude-subset subsets/try21.txt --judge-name gpt-5 --results results/*.jsonl
python -m tripqa_eval score --config configs/default.yaml \
  --exclude-subset subsets/try21.txt --set judge.model=gpt-5 \
  --out-dir outputs/qwen35_9b_nothink/report_gpt5
python -m tripqa_eval compare-judges --config configs/default.yaml \
  --a gemma-3-27b-it-FP8-dynamic --b gpt-5
```

The judge prompt (version `judge-v3`) grades in five steps: key facts, label match, answer verdict,
reasoning coverage and soundness, and error type. It includes eight worked examples covering
equivalent units, wrong values in similar sentences, accepted label conventions, a correct answer
reached through cancelling errors, and invented values for under-determined questions.

### 8.6 Metrics

| Metric | Definition |
|---|---|
| Answer accuracy (strict) | share of fully correct answers against the ground truth as written |
| Answer accuracy (lenient) | also accepts label conventions the ground truth applies inconsistently (for example Feasible vs Under-determined for a positive gap with no travel time) |
| Step coverage | share of ground-truth reasoning steps that the model's reasoning covers |
| Sound reasoning | the judge rates the reasoning sound and no equation in it is wrong |
| Intent accuracy / F1 | naming the question category from the question alone |
| Arithmetic errors, grounding | equations that do not compute; share of operands found in the data, the question or an earlier result |

Confidence intervals are 95% intervals from 1,000 bootstrap resamples over itineraries, because the
roughly 70 questions about one itinerary are correlated.

### 8.7 Testing without a GPU

```bash
python -m tripqa_eval generate --config configs/default.yaml --run-name mock \
  --set candidate.backend=mock --set judge.backend=mock --set intent.backend=mock
```

The `mock` backend supports `echo_gt` (scores close to 100%), `perturb`, `blank` and `simulate`
(a pretend model with realistic mistakes, useful to preview a full report).

## 9. Phase 1 results

Qwen3.5-9B (zero-shot, thinking off, greedy decoding), graded by Gemma-3-27B-it (FP8) on 19,979
questions of the 20K set. Answer verdicts come from the judge; code checks add arithmetic validity
and grounding. All values in %; 95% CIs in brackets. Full report: `reports/tripqa_baseline_report.pdf`.

**By category**

| Category | n | Acc. strict | Lenient | Step coverage | Sound reasoning | Intent F1 | Main error type (share of errors) |
|---|---:|---|---:|---:|---:|---:|---|
| GR Global reasoning | 2,835 | 68.6 [66.9, 70.4] | 68.6 | 92.6 | 71.9 | 83.3 | arithmetic (78%) |
| PV Plan verification | 2,842 | 49.2 [47.0, 51.3] | 52.1 | 87.7 | 61.5 | 95.1 | constraint logic (41%) |
| DI Dependency impact | 2,855 | 47.7 [45.6, 49.7] | 49.5 | 91.3 | 50.9 | 100.0 | arithmetic (52%) |
| CC Constraint compliance | 2,863 | 90.8 [89.5, 92.1] | 91.5 | 99.1 | 93.1 | 98.4 | constraint logic (69%) |
| EE Environmental evidence | 2,865 | 63.6 [61.7, 65.5] | 63.6 | 88.9 | 63.5 | 100.0 | time arithmetic, arithmetic (29% each) |
| CF Counterfactual intervention | 2,863 | 66.6 [64.8, 68.4] | 66.8 | 91.4 | 65.0 | 95.6 | arithmetic (55%) |
| HA Hidden assumption | 2,856 | 69.6 [67.4, 72.0] | 70.0 | 90.5 | 75.0 | 74.0 | arithmetic (44%) |
| **All** | **19,979** | **65.2 [64.4, 65.9]** | **66.0** | **91.7** | **68.7** | **92.3** (macro) | |

**By trip length**

| Trip | n | Acc. strict | Lenient | Sound reasoning | Intent accuracy |
|---|---:|---|---:|---:|---:|
| 3-day | 6,911 | 65.3 [63.9, 66.7] | 66.0 | 68.5 | 93.7 |
| 5-day | 6,441 | 65.6 [64.2, 66.9] | 66.4 | 69.0 | 92.8 |
| 7-day | 6,627 | 64.7 [63.4, 65.9] | 65.6 | 68.6 | 91.4 |
| **All** | **19,979** | **65.2 [64.4, 65.9]** | **66.0** | **68.7** | **92.6** |

**Answer outcome (lenient) by reasoning quality**

| | Sound reasoning | Flawed reasoning | Total |
|---|---:|---:|---:|
| Right answer | 61.2 | 4.8 | 66.0 |
| Wrong answer | 7.5 | 26.5 | 34.0 |
| **Total** | **68.7** | **31.3** | **100.0** |

**Key findings**

1. About two-thirds of answers are fully correct, and trip length has no measurable effect.
2. Question type drives difficulty: constraint compliance reaches 90.8%, while plan verification
   (49.2%) and dependency impact (47.7%) stay below 50%.
3. The model follows the right procedure (91.7% of reference steps covered, 92.6% intent accuracy) but
   slips in execution: 26.5% of answers combine flawed reasoning with a wrong result, mostly through
   arithmetic, time arithmetic and constraint logic.
4. Hidden-assumption questions are often read as global-reasoning questions (intent recall 58.7%).

**Judge validation and limits**

- The judge agrees with a code-based fact check on 84.3% of clear matches (n = 11,674) and 79.2% of
  clear mismatches (n = 2,973).
- Scores use the ground truth before the audit; known ground-truth issues lower PV and DI.
- 1.2% of answers have no final answer and 3.0% reach the token limit; both count as wrong.
- GPT-5 is being run as a second judge on all 68,675 answered questions by the Microsoft Research
  team; those results are pending.

## 10. Branches and versions

| Branch or tag | Contents |
|---|---|
| `main` | the latest finished state |
| `phase1-baseline` | frozen snapshot of Phase 1 (taxonomy, dataset statistics, pipeline, baseline, poster) |
| `v1.0-phase1` | tag on the Phase 1 snapshot |

New work starts on its own branch (for example `phase2-finetuning`), is merged into `main` when it is
finished, and is tagged (`v2.0-phase2`). Phase branches are not changed after tagging.

## 11. Next phase

1. **Audit and second judge.** Rescore on the audited ground truth and compare the Gemma-3 and GPT-5
   judges (agreement and kappa per category).
2. **Domain-specific fine-tuning.** Fine-tune an open model on travel-planning QnA with reasoning
   steps and measure the gain over the zero-shot baseline.
3. **Multi-turn QA.** Every current question is independent of the others. The next dataset links
   questions into dialogue sessions on TripPulse-generated itineraries, where later questions depend on
   earlier answers and plan changes.

## 12. References

1. S. Chaudhuri, P. Purkar, R. Raghav, S. Mallick, M. Gupta, A. Jana, S. Ghosh. TripCraft: A benchmark
   for spatio-temporally fine grained travel planning. ACL 2025.
2. P. Karmakar, B. V. Sai, S. Mallick, A. Jana, S. Ghosh, M. Gupta. TripPulse: Multi-agent travel
   planning with review-grounded reasoning. arXiv:2608.30924, 2026.
3. M. Chu, Y. Chen, H. Gui, S. Yu, Y. Wang, J. Jia. TraveLLaMA: A multimodal travel assistant with
   large-scale dataset and structured reasoning. AAAI 2026.
4. X. Cheng, Y. Hu, L. Zheng, Z. Pan, X. Li, Y. Liu. GroupTravelBench: Benchmarking LLM agents on
   multi-person travel planning. arXiv:2605.25200, 2026.
5. J. Xie, K. Zhang, J. Chen, T. Zhu, R. Lou, Y. Tian, Y. Xiao, Y. Su. TravelPlanner: A benchmark for
   real-world planning with language agents. ICML 2024.

## 13. Acknowledgements

This work is supervised by Dr. Shreya Ghosh (IIT Bhubaneswar). The QnA pairs were generated, and the
GPT-5 judge is being run, by the Microsoft Research team. The itineraries come from the TripCraft
benchmark [1].
