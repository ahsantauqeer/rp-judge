# rp-judge: a distilled evidence judge for ResearchPilot

I distilled gpt-oss-120b's evidence judgement into a LoRA-tuned **Qwen2.5-1.5B**, served it through my
**LLMOps gateway** as the `judge` alias, and measured what it does inside my RAG agent, **ResearchPilot**.

**Results**
- On 285 test cases the 1.5B judge is right **79.6%** of the time, against **70.9%** for the 4B model it
  replaces (p = 0.009). It also edges out its own 120B teacher (74.0%).
- Inside ResearchPilot, the median time per question drops from **29 s to 6 s**, with answer quality
  unchanged (87.9% vs 84.5% correct, not a significant difference).
- On a CPU-only laptop, the judge is about **2× faster** per call than the 4B.

**Try it:** [ollama.com/ahsanashlad2011/rp-judge](https://ollama.com/ahsanashlad2011/rp-judge)

```
ollama pull ahsanashlad2011/rp-judge:q4    # 1.0 GB, 80.7% test accuracy
```

The Q8 build (the version served in my setup, 79.6%) comes out of the training notebook and is created locally
with `serving/Modelfile.q8`. The two versions are equally accurate on the test set.

| Project | Role |
|---|---|
| [ResearchPilot](https://github.com/ahsantauqeer/researchpilot) (v0.2) | The agentic RAG app. Its real agent loop produces the judge's inputs, and it is where the judge is measured (`EVALUATE_MODEL`). |
| [LLMOps gateway](https://github.com/ahsantauqeer/llmops-platform) (v1.1) | Serves every model call. It routes the teacher (`teacher` → gpt-oss-120b on OpenRouter) and the student (`judge` → `rp-judge:q8`, with the 4B as fallback). |
| rp-judge (this repo) | Questions, captured agent states, perturbations, teacher labels, audit, splits, training, serving and evaluation. |

**Documents**

| Document | Contents |
|---|---|
| [MODEL_CARD.md](MODEL_CARD.md) | The model: intended use, input/output format, training, evaluation, limitations |
| [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) | The results write-up |
| [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md) | Design, pipeline, every decision and problem |
| [DATASET_CARD.md](data/splits/judge-data-v1/DATASET_CARD.md) | The dataset: sources, counts, labels, audit |

## Architecture

```mermaid
flowchart LR
    subgraph RP["ResearchPilot (agentic RAG)"]
        UI["Streamlit UI"] --> API["API + LangGraph agent<br/>plan → retrieve → evaluate → answer"]
        H["Evaluation harness"]
    end
    subgraph GW["LLMOps gateway (aliases, fallback, deadline, cache)"]
        AJ["judge"]
        AG["general"]
        AR["grader"]
        AT["teacher"]
    end
    subgraph BE["Model backends"]
        J["rp-judge Q8 · 1.5B<br/>Ollama"]
        Q["qwen3.5:4b<br/>Ollama"]
        G["gpt-oss-20b<br/>Groq"]
        T["gpt-oss-120b<br/>OpenRouter → DeepInfra bf16"]
    end
    subgraph PJ["rp-judge (this repo)"]
        D["Dataset pipeline<br/>questions · states · variants"]
        K["LoRA training<br/>Kaggle T4"]
        E["Evaluation<br/>Level 1 · Level 2"]
    end

    API -- "evaluate step" --> AJ --> J
    AJ -. "fallback" .-> Q
    API -- "plan / answer" --> AG --> Q
    H -- "grade answers" --> AR --> G
    D -- "labels" --> AT --> T
    D --> K -- "GGUF export" --> J
    E --> AJ

    style J fill:#dbeafe,stroke:#2563eb,stroke-width:2px
```

Every model call goes through a gateway alias, so switching ResearchPilot to the new judge is one setting
(`EVALUATE_MODEL=judge`). The highlighted model is the one this repository trains.

## Why

ResearchPilot's agent decides after every retrieval round whether the evidence is enough to answer. With the 4B
model this one step took 112 s of a 279 s run. The step is narrow and its output is a small JSON verdict, so a
small model trained on exactly this task should do it as well and much faster.

## What the judge does

ResearchPilot's `evaluate` node sends the question plus up to six passages (`[S1] (file.pdf, page 3)` …, each cut
at 1,200 characters). The judge returns:

```json
{"sufficient": false, "missing_information": ["how the agent decides when to stop"], "relevant_source_ids": ["S1", "S4"], "confidence": "medium"}
```

The prompts are imported from ResearchPilot (`app.prompts`, `app.llm.build_messages`), never copied. Training,
serving and the agent therefore use byte-identical messages.

## Results

### The judge alone (285 test states, labels verified against the source sentences)

| Judge | Accuracy | Wrongly says "sufficient" | Output tokens |
|---|---|---|---|
| **rp-judge, Q8 (served)** | **79.6%** | 26.8% | 40 |
| rp-judge, Q4 | 80.7% | 16.5% | 42 |
| rp-judge, unquantised | 80.4% | 25.6% | 40 |
| gpt-oss-120b (teacher) | 74.0% | 45.1% | 245 |
| qwen3.5:4b (previous judge) | 70.9% | 23.8% | 68 |
| qwen2.5:1.5b, 4-shot prompt | 57.2% | 61.0% | 50 |
| qwen2.5:1.5b, zero-shot | 58.2% | 3.7% | 80 |

- Training beats prompting the same base model by 22 points (p < 0.0001).
- Q8 quantisation changes 2 of 285 verdicts.

### Inside ResearchPilot (system F, 67 gold questions)

| | qwen3.5:4b judge | **rp-judge** |
|---|---|---|
| Answer correct | 84.5% | **87.9%** |
| Citation precision | 48.9% | **51.9%** |
| Correct refusal on unanswerable questions | 100% | 100% |
| False refusal | 8.6% | **5.2%** |
| Retrieval rounds per question | 1.46 | **1.19** |
| **Median time per question** | 29 s | **6 s** |

Laptop CPU timings are in [results/laptop_latency.md](results/laptop_latency.md); the error analysis is in
[results/error_analysis.md](results/error_analysis.md).

## How it was built

1. **Corpus.** 40 CC-BY arXiv papers in four topics, split by document (24 / 8 / 8) before anything was generated.
   Each split has its own vector store, so no test passage can reach training.
2. **Questions.** 67 LLM-written test questions and 725 generated train/val questions. Each test question records
   its exact supporting sentences, checked against the indexed text. A generated question is kept only if its quote
   appears verbatim in the paper.
3. **States.** 2,922 inputs captured from ResearchPilot's real agent loop, plus perturbations whose answer is known
   by construction (supporting passage removed, one part kept, unrelated passages, supporting passage added).
4. **Labels.** gpt-oss-120b labels train/val. Test labels come from span matching, which makes them independent of
   the teacher.
   - The audit found the teacher too lenient: it called 31–44% of answer-removed states "sufficient".
   - 217 of those labels were corrected, but only where the span check proves the answer is absent.
5. **Training.** LoRA r=16 on Qwen2.5-1.5B-Instruct with Unsloth, 2 epochs on 2,186 examples (98 minutes on a free
   Kaggle T4).
6. **Serving.** The model is exported to GGUF Q8_0 / Q4_K_M and run in Ollama with an explicit ChatML template.
   - A parity test against the unquantised model passes: Q8 92%, Q4 94%.
   - The gateway alias `judge` falls back to the 4B model if the judge is unavailable.
7. **Evaluation.** Level 1 is every judge on the same test set with paired McNemar tests. Level 2 is ResearchPilot
   run twice, changing only `EVALUATE_MODEL`. Local models ran on a rented RTX 5090; CPU latency was measured
   separately on a laptop.

## Layout

```
rpjudge/            shared code: config, ResearchPilot bridge, gateway client, teacher labeller,
                    perturbations, span labels, capture wrapper, metrics
scripts/s00..s10    the dataset and training pipeline, in run order (each step is resumable)
notebooks/          train_kaggle.ipynb (Unsloth LoRA, per-epoch val accuracy, GGUF export)
serving/            Modelfile.q8 / .q4 (explicit Qwen2.5 ChatML template), create_models.ps1
eval/               judge_eval.py (Level 1), parity_test.py, level2_compare.py (Level 2),
                    laptop_latency.py, integration_check.py, gateway_records.py
data/               manifest, questions, states, labels, audit, splits/judge-data-v1/ (+ dataset card)
results/            every table in the report, as CSV + markdown, and the raw judge outputs
tests/              offline tests (no gateway, Ollama or model downloads)
```

## Reproduce

Requirements: [ResearchPilot](https://github.com/ahsantauqeer/researchpilot) v0.2 and the [LLMOps gateway](https://github.com/ahsantauqeer/llmops-platform) v1.1 checked out (paths set in `.env`), the gateway
running on `:8100` with the aliases from its `scripts/register_judge.py`, and Ollama.

```powershell
copy .env.example .env      # gateway URL and key, alias names
pip install -r requirements.txt

# dataset (each step resumes where it stopped)
python scripts/s00_fetch_papers.py --per-topic 10
python scripts/s01_build_manifest.py
python scripts/s02_index_corpus.py
python scripts/s03_generate_questions.py
python scripts/s04_capture_states.py
python scripts/s05_perturb.py
python scripts/s06_label_with_teacher.py
python scripts/s07_consistency_check.py
python scripts/s08_audit.py spans
python scripts/s08_audit.py report
python scripts/s09_build_splits.py --tokenizer Qwen/Qwen2.5-1.5B-Instruct

# training on a free Kaggle T4 (needs a Kaggle API token on a phone-verified account)
python scripts/s10_kaggle_train.py push --run full
python scripts/s10_kaggle_train.py fetch --run full

# serving and evaluation
powershell -ExecutionPolicy Bypass -File serving/create_models.ps1
python eval/parity_test.py --alias judge
python eval/judge_eval.py                          # Level 1 -> results/level1_test.md
python eval/level2_compare.py --baseline <run> --candidate <run>    # Level 2, see the technical documentation
python eval/laptop_latency.py --n 30

pytest -q                                          # 21 offline tests
```

## Model and data

- **Model:** see the [model card](MODEL_CARD.md).
  - **On Ollama:** [`ahsanashlad2011/rp-judge:q4`](https://ollama.com/ahsanashlad2011/rp-judge) (Q4_K_M). It
    includes the chat template and settings from `serving/Modelfile.q4`, so `ollama run ahsanashlad2011/rp-judge:q4`
    works as is.
  - **To use it as ResearchPilot's judge:** run `ollama cp ahsanashlad2011/rp-judge:q4 rp-judge:q4` and set
    `EVALUATE_MODEL=judge-q4`.
  - **Q8:** built locally from the notebook's GGUF with `serving/Modelfile.q8`; it is the `judge` alias.
- **Dataset:** `judge-data-v1`. Its card, [data/splits/judge-data-v1/DATASET_CARD.md](data/splits/judge-data-v1/DATASET_CARD.md),
  covers sources, counts, label provenance and the audit.
- **Base model and papers:** the base model is Qwen2.5-1.5B-Instruct (Apache-2.0). All papers are CC-BY 4.0;
  `data/corpus_manifest.csv` lists them.

## Limitations

- The labels encode one teacher's judgement. The audit measures its errors, and the corrections fix only the
  provable ones.
- The test set is 285 states (100 real agent captures), so small differences are reported with their p-values.
- The judge's main weakness is accepting partial evidence as complete. Most of these errors are shared with the
  teacher.
- Not run: the planned ablations (training-set size, no perturbations, 0.5B base model).
