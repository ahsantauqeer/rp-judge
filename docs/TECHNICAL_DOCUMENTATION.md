# rp-judge — Technical Documentation

*Version 1.0, December 2026.*

This document explains the whole system end to end: why it exists, how the three projects fit together, how
the dataset was built and audited, how the model was trained and served, how it was evaluated, what the results
are, and every significant decision and problem along the way. The shorter results write-up is
[`TECHNICAL_REPORT.md`](../TECHNICAL_REPORT.md). Every number in both documents comes from a file in `results/`.

## Contents

1. [Problem and goal](#1-problem-and-goal)
2. [System architecture](#2-system-architecture)
3. [The task: one evaluate call](#3-the-task-one-evaluate-call)
4. [Dataset pipeline](#4-dataset-pipeline)
5. [Labels: teacher, span labels, audit and corrections](#5-labels-teacher-span-labels-audit-and-corrections)
6. [The frozen dataset: judge-data-v1](#6-the-frozen-dataset-judge-data-v1)
7. [Training](#7-training)
8. [Serving](#8-serving)
9. [Changes in the connected projects](#9-changes-in-the-connected-projects)
10. [Evaluation methodology](#10-evaluation-methodology)
11. [Results](#11-results)
12. [Error analysis](#12-error-analysis)
13. [Infrastructure and cost](#13-infrastructure-and-cost)
14. [Decisions log](#14-decisions-log)
15. [Problems encountered and fixes](#15-problems-encountered-and-fixes)
16. [Limitations and future work](#16-limitations-and-future-work)
17. [Reproducing everything](#17-reproducing-everything)
18. [File reference](#18-file-reference)

---

## 1. Problem and goal

**ResearchPilot** is my agentic RAG system for research papers. For each question its LangGraph agent loops:
`plan → retrieve → evaluate → (refine → retrieve → evaluate)* → answer`. The **evaluate** step reads the question
and the retrieved passages and decides whether they are enough to answer. If not, the agent refines its queries
and searches again, up to `MAX_ROUNDS`.

On my 8 GB CPU laptop, with qwen3.5:4b doing every step, one traced question took 279 s, and **112 s of that
was the evaluate step**. Evaluate is a narrow classification task with a small structured output, which is a
good fit for distillation:

- **Teacher:** a very large model (gpt-oss-120b) labels thousands of real evaluate inputs.
- **Student:** a small model (Qwen2.5-1.5B) is fine-tuned to reproduce those verdicts.
- **Serving:** the student is served locally, behind the same gateway alias mechanism as every other model.

**Goal:** make the evaluate step much faster without making ResearchPilot's answers worse, and prove both claims
with measurements.

**The costly error.** If the judge says "sufficient" when the evidence is not enough, the agent stops early and
answers from incomplete evidence. This is the *false-sufficient* error, and every result reports it separately.
The opposite error, *false-insufficient*, costs one extra retrieval round.

## 2. System architecture

```
┌───────────────┐   ┌──────────────────────────┐        ┌────────────────────────────────┐
│ Streamlit UI  │──▶│ ResearchPilot API (v0.2) │──────▶ │ LLMOps gateway (v1.1, :8100)    │
│ (port 8501)   │   │ LangGraph agent          │ OpenAI │ aliases, fallback, deadline,    │
└───────────────┘   │ Qdrant + MiniLM + rerank │  API   │ cache, rate limit, records      │
                    └──────────────────────────┘        └──┬──────────┬──────────┬──────┬─┘
                                                           │          │          │      │
                                              judge ───────┘  general ┘  grader ─┘  teacher
                                                │                │          │           │
                                     Ollama rp-judge:q8   Ollama qwen3.5:4b  Groq       OpenRouter
                                     (fallback: 4B)       (plan, answer)     gpt-oss-20b gpt-oss-120b
                                                                                         (DeepInfra bf16)

rp-judge (this repo): builds the dataset from ResearchPilot's agent, labels it through `teacher`,
trains the student on Kaggle, serves it in Ollama, and evaluates every judge through the gateway.
```

| Component | Responsibility |
|---|---|
| **ResearchPilot** | Owns the agent, the prompts (`app.prompts`) and the verdict schema. rp-judge imports these, never copies them. |
| **LLMOps gateway** | The single entry point for every model call. Clients ask for an alias (`judge`, `general`, `teacher`…); the gateway picks the highest-priority healthy model, applies a per-request deadline, retries, falls back, caches and records each request. |
| **Ollama** | Runs the local models: the student GGUF, the 4B, and the 1.5B base. |
| **Hosted models** | gpt-oss-120b on OpenRouter (the teacher); gpt-oss-20b and qwen3.8-27b on Groq (answer grading and question writing). |
| **rp-judge** | Everything specific to the judge: data, labels, training, serving files and evaluation. |

Because every call goes through the gateway, changing the judge is a one-line config change in ResearchPilot
(`EVALUATE_MODEL=judge`), and every judge in the evaluation is reached the same way.

## 3. The task: one evaluate call

**Input.** These are exactly the messages ResearchPilot sends, built by `app.llm.build_messages(...)`:

- **System message:** `EVALUATE_SYSTEM` plus a JSON-schema suffix describing `EvidenceVerdict`.
- **User message:** the question, then up to `MAX_CONTEXT_CHUNKS = 6` passages, each labelled
  `[S1] (file.pdf, page 3)` and cut at 1,200 characters.

**Output.** `EvidenceVerdict`:

```json
{"sufficient": false,
 "missing_information": ["how the agent decides when to stop"],
 "relevant_source_ids": ["S1", "S4"],
 "confidence": "medium"}
```

- `sufficient`: the decision that drives the agent loop.
- `missing_information`: becomes the refine step's search hints.
- `relevant_source_ids`: which passages matter.
- `confidence`: one of `low`, `medium` or `high`.

ResearchPilot parses the verdict with its own parser. If parsing fails, the verdict counts as "insufficient".

**Exactness matters.** `rpjudge/rp.py` imports the prompt builder and the parser from ResearchPilot. The training
data, the served model's inputs and the agent's real calls therefore contain byte-identical messages. A copied
prompt would drift silently and invalidate the evaluation.

## 4. Dataset pipeline

The pipeline is ten resumable scripts (`scripts/s00`–`s10`). Every step writes JSONL with a sidecar file lock, so
interrupted runs resume where they stopped.

### 4.1 Corpus (`s00`–`s02`)

- **Papers:** 40 CC-BY 4.0 arXiv papers, 10 per topic: efficient attention, parameter-efficient fine-tuning,
  retrieval-augmented generation, and quantization. `data/corpus_manifest.csv` lists each paper with its licence.
- **Split by document** before any generation, 24 / 8 / 8. The assignment is sticky: re-running never moves a paper.
- **One vector store per split,** built with ResearchPilot's own ingestion: 800-character chunks with 150 overlap,
  embedded with `all-MiniLM-L6-v2` and stored in Qdrant. The splits hold 2,170 / 720 / 657 chunks.
  - A training state can never contain a test passage, and `s09` re-checks this, refusing to build on leakage.
  - One val paper could not be parsed by pypdf (a broken graphics stream), so it contributes no chunks.

### 4.2 Questions (`s03`, `handwritten_source.py`)

- **Test (67 questions):** LLM-written from the 8 test papers. Each question records its exact supporting
  sentence(s) and its type: factual, multi-part, comparison or unanswerable.
  - Every supporting sentence is checked verbatim against the indexed text. Where a sentence crosses a chunk
    boundary, alternative spans are recorded.
  - The same 67 questions are ResearchPilot's gold evaluation set.
- **Train/val (725 kept, 175 rejected):** written by qwen3.8-27b through the `helper` alias, run in parallel
  workers.
  - Each question must quote its supporting passage, and is kept only if the quote is verbatim in the source
    chunk. The rejected 175 failed that check.
  - The verbatim quote also gives every train/val state a span label, used to audit the teacher (§5.2).

### 4.3 States (`s04`, capture)

A *state* is one evaluate input. The states are captured by running **ResearchPilot's real agent**
(`CapturingAgent`, `CaptureLLM`) on every question:
- Retrieval, reranking, context building and the agent loop are ResearchPilot's own code.
- The planner and the in-loop verdict are served through the gateway. For speed, gpt-oss-120b (`teacher`) drove
  them, so its in-loop verdicts double as labels. The configured alternative is the local qwen3.5:4b
  (`RPJ_CAPTURE_PLAN_ALIAS`, `RPJ_CAPTURE_JUDGE_ALIAS`).
- Round-2 states therefore arise where the agent really decided to search again.
- Each evaluate call's messages are recorded.
- Duplicate states (identical evidence in rounds 1 and 2) are de-duplicated, keeping the first.

The capture ran with parallel worker threads. Retrieval is guarded by a re-entrant lock, because ResearchPilot's
per-document search calls the main search; a plain lock deadlocked here.

### 4.4 Perturbations (`s05`)

Real captures are mostly "sufficient" or near-misses. To teach the boundary, each captured state gets up to two
variants whose answer is **known by construction**:

| Variant | Construction | Label by construction |
|---|---|---|
| `drop_gold` | Remove every passage from the supporting page(s) | insufficient (answerable questions) |
| `keep_one_part` | For multi-part questions, keep evidence for one part only | insufficient |
| `swap_unrelated` | Replace passages with ones from a different topic than the question | insufficient |
| `add_gold` | Add the supporting passage(s), ranked in as retrieval would | sufficient (if spans present) |

Total: 2,922 states (originals plus variants).

## 5. Labels: teacher, span labels, audit and corrections

### 5.1 Teacher labels (`s06`)

- **Model:** gpt-oss-120b through the gateway alias `teacher`, with temperature 0, seed 42, reasoning effort
  medium, and `allow_fallback=false` so a label can never silently come from another model.
- **Cache:** every label is cached with the model ID, the prompt version and the date (`data/labels/teacher_labels.jsonl`).
- **Validation:** invalid outputs are retried once with seed + 1, then dropped. Source IDs outside the shown
  passages are removed.
- **Provider:**
  - The original plan used Groq's free tier. Each model there gets 200K tokens/day and 8K tokens/minute, which
    is about 80–100 labels a day, so roughly four weeks for 2,500 labels.
  - I built a token pacer that settles each reservation at max(estimate, actual). When Groq's paid tier turned
    out to be unavailable, I moved the teacher to OpenRouter.
  - The OpenRouter route is **pinned to DeepInfra bf16, with provider fallback off**, so every label comes from
    the same weights and precision.
- **Total:** 2,692 teacher calls on train/val. The teacher never labels test.

### 5.2 Span labels (`rpjudge/spans.py`, `s08 spans`)

The span label is a deterministic label that is independent of the teacher. A state is *sufficient* exactly when,
for every required supporting sentence, the sentence (or one of its alternatives) appears in the passages **as the
judge sees them**, after the 1,200-character cut, Unicode normalisation, and unification of dashes and quotes.

- **Test gold = span labels.** The test set never depends on the model the student imitates.
- **Audit reference.** Train/val states also carry span labels, from the verbatim quotes, so the teacher can be
  checked on all 2,637 of them rather than a small hand-labelled sample.
- **Blind spot:** an answer stated elsewhere in other words counts as absent. That makes span labels strict.

### 5.3 Audit (`s07`, `s08 report`, `data/audit/gate1_review.md`)

| Check | Result |
|---|---|
| Teacher vs span labels, all train/val (n = 2,637) | 82.2% agreement, Cohen's κ = 0.633 |
| Same, original states only (n = 989) | 85.5%, κ = 0.713 |
| `drop_gold` states the teacher called sufficient | 30.6% |
| `keep_one_part` states the teacher called sufficient | 43.5% |
| Relabel 60 such cases at reasoning effort **high** | Only 7 flipped |

Of the 143 disagreements on originals, 123 are cases where the teacher said "sufficient" and the span label said
"insufficient". I read a random sample of 10 in full. It contained genuine teacher leniency (accepting partial
evidence), some span blind spots, and some ambiguous questions that say "the paper" without naming it.

### 5.4 Corrections

The teacher's leniency would teach the student to stop early, which is the costly error. So I applied a narrow
correction rule: a teacher "sufficient" becomes "insufficient" **only when both** of these hold:
1. The state is a construction where the answer was removed (`drop_gold`, `keep_one_part`, `swap_unrelated`).
2. The span check confirms the required sentence is absent from the evidence.

This flipped **217 labels** (173 train, 27 val, plus states later dropped by balancing), each recorded as
`teacher_corrected` in the dataset. Three perturbations that failed to construct properly were dropped. Nothing
else was relabelled; the teacher's judgement stands everywhere it cannot be proven wrong.

## 6. The frozen dataset: judge-data-v1

Built by `s09_build_splits.py`; documented in `data/splits/judge-data-v1/DATASET_CARD.md`.

| Split | Examples | Sufficient | Label source |
|---|---|---|---|
| train | 2,187 | 40% | teacher 2,014 + teacher_corrected 173 |
| val | 300 | 41% | teacher 273 + teacher_corrected 27 |
| test | 285 | 42% | span labels (100 originals, 84 add_gold, 66 drop_gold, 33 swap_unrelated, 2 keep_one_part) |

- Each example is the exact chat (system, user, assistant = verdict JSON) plus metadata: state, question, type,
  variant, round, label source and gold source IDs.
- Sequence length with the chat template applied: p50 about 1,500, p99 about 2,500, max 3,491 tokens.

## 7. Training

**Notebook:** `notebooks/train_kaggle.ipynb`, run on Kaggle's free T4 and driven entirely from the command line
by `scripts/s10_kaggle_train.py`:
- `push` uploads the splits as a private dataset and starts the kernel with GPU and internet.
- `status` polls the run.
- `fetch` downloads only the predictions, summary and GGUFs.

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen2.5-1.5B-Instruct` (16-bit LoRA, not QLoRA) |
| LoRA | r = 16, α = 16, dropout 0, on q/k/v/o and gate/up/down projections |
| Optimiser | lr 2e-4, linear schedule, warmup 5%, 2 epochs |
| Batch | 4 × grad-accum 2 = effective 8 |
| Loss | assistant tokens only (`train_on_responses_only`) |
| Max sequence length | 3,072 (above the p99) |
| Precision | fp16 on T4 |
| Eval | every 50 steps on val (loss), plus generation-based val accuracy per epoch |
| Export | merged model to GGUF Q4_K_M and Q8_0, plus predictions on val, test and the 50-case parity subset |

The notebook's first cell checks the GPU, internet, package install and the `unsloth` import, and **fails
loudly**. One early run had silently landed on a CPU machine.

### Runs

| Run | Train examples | Time | Val accuracy | Val false-sufficient | Valid JSON |
|---|---|---|---|---|---|
| pilot | 867 (originals) | 35.9 min | 85.2% (n = 122) | 13.5% | 100% |
| **full** | 2,186 | 97.8 min | 83.7% (n = 300) | 11.9% | 100% |

- **Loss curve:** val loss fell from 0.273 to 0.221 and was flat through epoch 2, so the model did not overfit
  (`results/training/full/loss.png`).
- **Why val accuracy dipped slightly:** val labels are mostly the teacher's, so val accuracy measures
  *imitation*. The full model learned the corrected labels, so it disagrees with the lenient teacher more often.
  That is the intended effect, and the test set, which uses span labels, shows it.
- **Like-for-like:** on the same 100 original test states, the full model beats the pilot. Accuracy rises from
  67% to 71%, and false-sufficient falls from 58% to 46%.

## 8. Serving

### 8.1 Ollama models (`serving/`)

- `Modelfile.q8` and `Modelfile.q4` load the GGUFs with an **explicit Qwen2.5 ChatML template**.
  - The template is written out byte for byte to match `tokenizer.apply_chat_template(..., add_generation_prompt=True)`
    from training.
  - Stop tokens: `<|im_end|>`, `<|im_start|>`, `<|endoftext|>`.
  - Settings: temperature 0, `num_ctx` 4096, `num_predict` 384.
- A template mismatch is the most common cause of malformed JSON from fine-tuned GGUFs, so it is pinned and tested.
- Sizes: Q8_0 1.65 GB, Q4_K_M 0.99 GB.
- Q4 is published as `ollama.com/ahsanashlad2011/rp-judge:q4`.

### 8.2 Parity test (`eval/parity_test.py`)

The served GGUF must behave like the trained model. The test sends the 50 val messages, whose unquantised
predictions the notebook saved, through the gateway alias and compares the verdicts.

| Model | Valid JSON | `sufficient` agrees | Verdict |
|---|---|---|---|
| Q8_0, full model | 50/50 | 46/50 (92%) | PASS |
| Q4_K_M, full model | 50/50 | 47/50 (94%) | PASS |
| Q4_K_M, pilot model | 48/48 | 83% | FAIL |

The pilot's Q4 failure happened with an identical template, so it was quantisation noise on a less-trained model.
Both full-model quantisations pass. Q8 is served because it is the closer quantisation of the trained weights;
Level 1 shows Q8 and unquantised differ on only 2 of 285 test states.

### 8.3 Gateway aliases

| Alias | Model | Used by |
|---|---|---|
| `judge` | rp-judge:q8 (priority 10), qwen3.5:4b fallback (priority 1), 90 s timeout | ResearchPilot `EVALUATE_MODEL=judge` |
| `judge-q4` | rp-judge:q4 | evaluation J4 |
| `judge-base` | qwen2.5:1.5b, `num_ctx` 8192 | evaluation J0/J1 |
| `judge-4b` | qwen3.5:4b, thinking off | the previous judge (J5, Level 2 baseline) |
| `general` | qwen3.5:4b via the OpenAI-compatible adapter | ResearchPilot plan and answer |
| `teacher` | gpt-oss-120b on OpenRouter, pinned to DeepInfra bf16 | labels (J6) |
| `grader` | gpt-oss-20b on Groq | ResearchPilot's answer grading (`--judge`) |
| `helper` | qwen3.8-27b on Groq | question writing |

`llmops-platform/scripts/register_judge.py` registers all of these on an existing database through the admin API
(idempotent). `config/models.yaml` holds the same entries for a fresh database.

## 9. Changes in the connected projects

### 9.1 LLMOps gateway v1.1 (branch `v1.1-judge`)

| Change | Why |
|---|---|
| **Per-request deadline** (`LLMOPS_REQUEST_DEADLINE_S` = 300 s by default; clients can lower it with `deadline_s`). It is shared by queue waits, attempts, retry backoff and fallbacks, and each attempt is capped at the time remaining. Exhaustion returns `504 request_deadline_exceeded`. | In v1.0 the per-model timeouts added up: one request once took 771 s through retries and fallbacks. A judge must fail fast so the agent can carry on. |
| A deadline-capped timeout is reported as `deadline`, not `timeout`, so it does not mark the provider unhealthy. | The provider wasn't slow; the request ran out of budget. |
| **`response_format` passthrough** (as-is to OpenAI-compatible providers; as Ollama's `format`) | ResearchPilot sends JSON mode on every call, and v1.0 rejected the field with a 422. |
| **Per-request `reasoning_effort`** (`none` turns Ollama thinking off) | The teacher's effort must be fixed and recorded. |
| Both fields are part of the cache key. | A JSON-mode answer must not be served for a non-JSON request. |
| Judge, teacher, grader and helper aliases; OpenRouter provider. | §8.3 |

Tests: 107 (97 from v1.0 and 10 new).

### 9.2 ResearchPilot v0.2 (branch `v0.2-judge`)

| Change | Why |
|---|---|
| `EVALUATE_MODEL` and `model_for(role)`: the evaluate step can use its own model | Swap the judge without touching the planner or the answer model |
| Every LLM call tagged with its role (plan, evaluate, refine, answer) | The gateway records and the evaluation harness can attribute time to each step |
| `LLMUnavailableError` (a subclass of `LLMOutputError`): a failed call degrades like malformed output, and evaluate counts it as insufficient | A gateway timeout used to crash the whole run |
| `LLM_MAX_RETRIES` (0 behind the gateway) | Retrying in two places multiplied the wait |
| Comparison retrieval ranks documents by relevance | It used to search only the first 5 documents in storage order |
| `app.llm.build_messages()` made public | rp-judge imports the exact prompts |
| Evaluation harness: `--label`, `evaluate_ms`, `evaluate_calls`, `evaluate_malformed`, medians | Level 2 needs the judge's own cost |
| `/health` reports `evaluate_model`; the UI header shows a **Judge** chip | You can see which judge is active |
| 67-question gold set, CI workflow | |

Tests: 51 passed, 1 skipped.

## 10. Evaluation methodology

### 10.1 Level 1: the judge alone (`eval/judge_eval.py`)

All judges are scored on the **same 285 test states** with span labels.

| ID | Judge | How it is reached |
|---|---|---|
| J0 | qwen2.5:1.5b, zero-shot | `judge-base` |
| J1 | qwen2.5:1.5b, 4-shot (the 4 shortest train examples, balanced) | `judge-base` |
| J2 | student, unquantised | notebook predictions |
| J3 | **student Q8, served** | `judge` |
| J4 | student Q4 | `judge-q4` |
| J5 | qwen3.5:4b, the previous judge | `judge-4b` |
| J6 | gpt-oss-120b, the teacher | `teacher` |

- **Calls:** temperature 0, seed 42, JSON mode, `allow_fallback=false`, gateway cache off.
- **Parsing:** outputs are parsed by ResearchPilot's own parser, and an invalid output counts as "insufficient",
  as in the agent.
- **Raw outputs** are saved in `results/raw/`, so the report can be rebuilt without new calls.
- **Metrics:**
  - accuracy with a 95% bootstrap CI (2,000 resamples)
  - macro-F1
  - false-sufficient rate, meaning predicted sufficient among the gold-insufficient states
  - JSON validity
  - source-ID precision and recall
  - p50 latency and output tokens
- **Paired comparisons:** exact McNemar tests on the discordant pairs, because all judges see the same states.

### 10.2 Level 2: inside ResearchPilot (`evaluation.run_evaluation`, `eval/level2_compare.py`)

- **Runs:** system F (agent, hybrid retrieval, cross-encoder reranking, 2 rounds) on the 67 gold questions, run
  twice. Only `EVALUATE_MODEL` changes (`judge-4b` vs `judge`); the answer model is `general` in both.
- **Metrics:**
  - retrieval recall and MRR, citation precision
  - answer correctness, faithfulness and relevance, graded by gpt-oss-20b through `grader`
  - correct abstention on unanswerable questions, false refusal on answerable ones
  - rounds, LLM calls, latency, and the evaluate step's own time
- **Statistics:** paired McNemar on answer correctness, and a bootstrap CI on the per-question latency difference.

### 10.3 Laptop latency (`eval/laptop_latency.py`)

- **What it measures:** direct Ollama calls on the 8 GB laptop's CPU, so there is no gateway queueing.
- **Inputs:** the same messages as the evaluate step, on 30 test states chosen with a fixed seed. Each state brings
  new evidence, so only the system prompt benefits from Ollama's prompt cache, as in real use.
- **Procedure:** each model runs as one block after a warm-up. Ollama's timers split each call into reading the
  prompt and writing the verdict.

### 10.4 End-to-end check

- **Scripted:** `eval/integration_check.py` runs ResearchPilot's harness and reads the gateway's request records,
  to prove which backend served each alias.
- **Manual:** I tested the Streamlit UI on all 8 test papers, and `eval/gateway_records.py` confirmed the
  evaluate calls in that window.

## 11. Results

### 11.1 Level 1 (285 test states)

| ID | Judge | Accuracy [95% CI] | Macro-F1 | False-sufficient | Valid JSON | Source P / R | Output tokens |
|---|---|---|---|---|---|---|---|
| J0 | qwen2.5:1.5b zero-shot | 58.2% [52.6–63.9] | 0.42 | 3.7% | 98.9% | 0.11 / 0.18 | 80 |
| J1 | qwen2.5:1.5b 4-shot | 57.2% [51.2–62.8] | 0.57 | 61.0% | 100% | 0.12 / 0.98 | 50 |
| J2 | student, unquantised | 80.4% [75.8–84.9] | 0.80 | 25.6% | 100% | 0.32 / 0.87 | 40 |
| **J3** | **student Q8 (served)** | **79.6% [75.1–84.2]** | **0.80** | 26.8% | 100% | 0.35 / 0.82 | 40 |
| J4 | student Q4 | 80.7% [76.5–85.3] | 0.80 | 16.5% | 100% | 0.36 / 0.80 | 42 |
| J5 | qwen3.5:4b (previous) | 70.9% [65.6–75.8] | 0.70 | 23.8% | 100% | 0.21 / 0.73 | 68 |
| J6 | gpt-oss-120b (teacher) | 74.0% [68.8–78.9] | 0.74 | 45.1% | 98.6% | 0.33 / 0.95 | 245 |

| Question | Pair | A only right | B only right | p |
|---|---|---|---|---|
| **Does the served student beat the current judge?** | J3 vs J5 | 55 | 30 | **0.009** |
| Is training better than prompting? | J1 vs J3 | 14 | 78 | < 0.0001 |
| Does the student match its teacher? | J3 vs J6 | 40 | 24 | 0.06 |
| What does Q8 cost? | J2 vs J3 | 2 | 0 | 0.50 |
| Q8 vs Q4 | J3 vs J4 | 16 | 19 | 0.74 |
| Does few-shot help the base model? | J0 vs J1 | 96 | 93 | 0.88 |

**Reading:**
- **The base 1.5B is not usable by prompting.** Zero-shot it refuses almost everything, so false-sufficient is
  low but accuracy is 58%. With four examples it accepts most things (61% false-sufficient).
- **Fine-tuning adds 22 points.**
- **The student beats the 4B judge significantly**, and **is at least as good as the 120B teacher.** It is ahead
  overall by 5.6 points, at p = 0.06, and level with the teacher on the 100 real states (71% vs 73%). It is far
  less lenient (26.8% vs 45.1% false-sufficient), and its verdicts are about 6× shorter.
- **Quantisation is essentially free.** Q4 is less lenient than Q8 here, but the two are not significantly
  different in accuracy.

### 11.2 Level 2 (ResearchPilot, system F, 67 gold questions)

| | judge-4b (previous) | **judge (rp-judge)** |
|---|---|---|
| Recall@5 | 0.81 | 0.83 |
| Answer correct (58 answerable) | 84.5% [74.1–93.1] | **87.9% [79.3–94.8]** |
| Faithfulness | 0.97 | 0.99 |
| Answer relevance | 0.95 | 0.98 |
| Citation precision | 48.9% | **51.9%** |
| Correct abstention (9 unanswerable) | 100% | 100% |
| False refusal | 8.6% | **5.2%** |
| Retrieval rounds / question | 1.46 | **1.19** |
| LLM calls / question | 3.90 | **3.39** |
| Tokens / question | 4,722 | **4,048** |
| **Median latency / question** | **29 s** | **6 s** |
| Median evaluate time | 5 s | 0.5 s |
| Malformed verdicts | 1 | 0 |

- **Answer correctness:** paired McNemar, 3 questions right only with the 4B judge vs 5 right only with
  rp-judge, p = 0.73. Quality is unchanged within what 58 answerable questions can show.
- **Latency:** −24 s per question (95% CI −27 to −21 s). The gain comes from two places: each evaluate call is
  faster, and the agent needs fewer rounds, because the judge stops wrongly refusing evidence that is enough.
- **Hardware:** local models ran on an RTX 5090, so absolute times are GPU times. On the laptop, both judges and
  the gap between them are larger (§11.3).

### 11.3 Laptop CPU latency (n = 30, medians per evaluate call)

| Model | Total | Reading the prompt | Writing the verdict | Prompt tokens | Output tokens |
|---|---|---|---|---|---|
| rp-judge Q8 | 28.7 s | 24.4 s | 4.6 s | 1,410 | 43 |
| qwen3.5:4b | 58.2 s | 42.5 s | 15.1 s | 1,446 | 68 |

The trained judge is **2.0× faster** per call on the laptop. On a CPU most of the time goes into reading the
~1,400-token prompt. The student wins both halves: it is a smaller model, and its verdicts are shorter.

### 11.4 End-to-end UI test

- **Path:** Streamlit UI → ResearchPilot API → gateway → `judge` → rp-judge-q8.
- **Questions:** factual, multi-part, comparison, unanswerable and off-topic, on the 8 test papers.
- **Gateway records:** every evaluate call was served by `rp-judge-q8`, with 0 fallbacks and a median of 0.5 s on
  the GPU.

## 12. Error analysis

The served judge (J3) makes 58 errors out of 285: 44 false-sufficient and 14 false-insufficient. Full detail is in
`results/error_analysis.md`, and the raw cases are in `results/J3_test_errors.jsonl`.

| Variant | False-sufficient | False-insufficient |
|---|---|---|
| original | 23 | 6 |
| drop_gold | 13 | 2 |
| add_gold | 8 | 6 |
| swap_unrelated / keep_one_part | 0 | 0 |

1. **Partial evidence accepted as complete.** This is the main failure mode. In 20 of the 23 false-sufficient real
   states, a required sentence is missing.
   - *Example:* "On which benchmarks was ThriftAttention evaluated?" The evidence lists LongBench-v1, HELMET and
     RULER, but the answer also includes PG-19. Verdict: sufficient, high confidence.
2. **Inherited from the teacher.** In 34 of the 44 false-sufficient cases, the teacher made the same call.
3. **Unanswerable questions answered from nearby evidence** (3 cases).
   - *Example:* "How does ThriftAttention perform on AMD MI300 GPUs?" The paper never tests AMD hardware.
4. **Over-caution:** 14 false-insufficient cases, in every one of which the teacher was right. This is the price of
   the corrections, and it is the cheap error for the agent.

Because span labels miss paraphrases, the false-sufficient rate is an upper bound. Several "errors" have most of
the missing sentence's words present elsewhere in the evidence.

## 13. Infrastructure and cost

| Resource | Used for | Cost |
|---|---|---|
| 8 GB Windows laptop, CPU | Gateway, ResearchPilot, capture, CPU latency | — |
| Groq free tier | Question writing, answer grading | free |
| OpenRouter → DeepInfra (gpt-oss-120b) | 2,692 teacher labels and the J6 evaluation | a few dollars |
| Kaggle free T4 | Pilot (36 min) and full (98 min) training | free |
| Runpod RTX 5090, community tier | Level 1 + Level 2 + UI test, about 1.5 h | about $1 |

**How the GPU evaluation was wired.**
- Ollama ran on the rented pod. An SSH tunnel mapped the pod's Ollama to the laptop's `localhost:11434`, so the
  gateway, ResearchPilot and all scripts ran unchanged on the laptop.
- The gateway's Ollama concurrency was raised from 1 to 8 for the run and restored afterwards.
- The Q8 GGUF was uploaded to the pod in 200 MB parts and verified by SHA-256. The digest matched the Ollama blob
  on the laptop.
- The pod was deleted when the run finished.

## 14. Decisions log

| # | Decision | Alternatives rejected | Reason |
|---|---|---|---|
| D1 | Import prompts and parser from ResearchPilot | Copy them | Byte-identical inputs everywhere; no silent drift |
| D2 | Capture states from the real agent | Synthetic states | The judge sees the real input distribution, including round-2 states |
| D3 | Test labels from span matching | Teacher labels on test; hand-labelling 285 states | Independent of the teacher; deterministic; reproducible |
| D4 | Audit the teacher on all train/val via span labels | Small hand-labelled sample | 2,637 comparisons instead of about 100 |
| D5 | Correct only provable teacher errors (217) | Keep raw labels; relabel at high effort | Raw labels teach early stopping; high effort fixed 7 of 60 |
| D6 | Teacher on OpenRouter pinned to one upstream | Groq free tier; renting a GPU for 120B | Groq ≈ 4 weeks; pinning keeps labels consistent |
| D7 | Kaggle free T4, scripted from the CLI | Rented GPU; CPU | Free, about 1.5 h per run, fully reproducible |
| D8 | Pilot run first | Straight to the full run | Caught a CPU-only run and a token-count bug in 36 min |
| D9 | 16-bit LoRA, loss on responses only | QLoRA; full-sequence loss | Small model fits in T4 memory; loss on the verdict only |
| D10 | Serve Q8 | Q4 | Closest to the trained weights; both pass parity, and Q8 differs from unquantised on 2/285 |
| D11 | 4B as the `judge` fallback | No fallback | The agent keeps working if the judge is down |
| D12 | Split by document, one store per split | Random state split | No passage can leak into test |
| D13 | Report false-sufficient and McNemar p everywhere | Accuracy only | Accuracy hides the costly error; small samples need tests |
| D14 | Evaluation on a rented GPU through a tunnel | 25 h on the laptop | Same code path, about 1 h, about $1; CPU latency measured separately |

## 15. Problems encountered and fixes

| Problem | Cause | Fix |
|---|---|---|
| Kaggle kernel had no GPU ("No module named unsloth") | `enable_gpu` alone ran on CPU in the newer API | `machine_shape: NvidiaTeslaT4`, phone-verified account, a fail-loud environment cell |
| Kaggle fetch downloaded GBs and timed out | It pulled the whole working directory | `--file-pattern` for predictions, summary and GGUFs, with retries |
| Wrong sequence-length statistics | `apply_chat_template(tokenize=True)` returns a dict | Render to text, then tokenize |
| Duplicate state IDs | Rounds 1 and 2 retrieved identical evidence | Keep-first de-duplication in capture and in split building |
| Capture deadlock | Retrieval lock taken twice (per-document search calls search) | Re-entrant lock |
| `KeyError: 'score'` in `add_gold` | Pool chunks without a score | Default score; regression test |
| Span false negatives at chunk boundaries | Supporting sentence split across chunks | Alternative spans per required item |
| Rate pacer over-admitted | Reservations released before actual usage was known | Settle at max(estimate, actual) |
| κ = 1.0 when a rater used one class | Undefined κ treated as perfect | Return NaN, shown as "-" |
| Pilot Q4 parity 83% | Quantisation noise on the pilot model (template verified identical) | Q8 served; full-model Q4 later passed at 94% |
| Q8 upload to ollama.com failed repeatedly | Connection resets on long uploads | Q4 published; Q8 delivered to the GPU pod in checksummed parts |
| Laptop could not open new connections | Windows keeps closed connections in TIME_WAIT forever after about 49.7 days of uptime; 21,000 had piled up | Widened the dynamic port range from 16k to 55k ports; a reboot clears it permanently |
| Pod's direct SSH route dropped for several minutes | Network path | Retries with an auto-reconnecting tunnel |

## 16. Limitations and future work

**Limitations**
- **Labels:** one teacher's judgement, corrected only where provably wrong. The test labels are span-verified and
  strict, but not hand-checked.
- **Sample sizes:** 285 test states (100 real captures) and 58 answerable Level-2 questions. Small quality
  differences are reported with their p-values rather than claimed.
- **Hardware:** Level 1 and Level 2 times are GPU times. CPU latency is measured on one 8 GB laptop.
- **Not run:** the planned ablations (500 or 1,000 training examples, no perturbations, a 0.5B base model).

**Future work**
- **Confidence rule (no retraining):** treat a "sufficient" verdict with non-empty `missing_information`, or
  confidence below "high", as insufficient. Tune it on val. This targets failure mode 1.
- **More partial-evidence training data:** only 106 `keep_one_part` states reached train/val.
- **A stricter teacher pass:** require the teacher to quote the supporting sentence for each part of the question
  before it may say "sufficient".
- **A hand check of span labels** (`scripts/spotcheck_spans.py`), to turn the false-sufficient upper bound into an
  exact number.

## 17. Reproducing everything

See the README's *Reproduce* section for the command sequence. In order:
1. Start the gateway and register the aliases (`register_judge.py`).
2. Run `s00`–`s09` to build `judge-data-v1`.
3. Train with `s10 push/fetch`.
4. Create the Ollama models (`serving/create_models.ps1`).
5. Run `parity_test.py`, `judge_eval.py`, the two ResearchPilot runs with `level2_compare.py`, and
   `laptop_latency.py`.

All steps are resumable, every model call is cached or saved, and the test set and seeds are fixed.

## 18. File reference

| Path | Contents |
|---|---|
| `rpjudge/config.py` | Settings (`RPJ_*` environment variables): aliases, paths, pacing |
| `rpjudge/rp.py` | Bridge to ResearchPilot: messages, parser, verdict JSON |
| `rpjudge/gateway.py` | Gateway client with token pacer and daily-limit handling |
| `rpjudge/teacher.py` | Cached, validated teacher labeller |
| `rpjudge/states.py` | State building and the four perturbations |
| `rpjudge/spans.py` | Span normalisation, alternatives and span verdicts |
| `rpjudge/capture.py` | Capture wrapper around ResearchPilot's agent |
| `rpjudge/metrics.py` | Bootstrap CI, McNemar, κ, F1, source P/R |
| `scripts/s00`–`s10` | Pipeline steps (fetch, manifest, index, questions, capture, perturb, label, consistency, audit, splits, Kaggle) |
| `notebooks/train_kaggle.ipynb` | Training, evaluation and GGUF export |
| `serving/` | Modelfiles and model creation script |
| `eval/` | Level 1, parity, Level 2 comparison, laptop latency, integration check, gateway records |
| `data/splits/judge-data-v1/` | Frozen dataset and dataset card |
| `data/audit/` | Teacher audit and review notes |
| `results/` | Every table (markdown + CSV), raw judge outputs, predictions, training summaries, error analysis |
