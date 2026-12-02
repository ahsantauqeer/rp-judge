---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
language: [en]
pipeline_tag: text-generation
tags: [distillation, lora, rag, evidence-sufficiency, llm-as-judge, gguf, ollama]
datasets: [judge-data-v1]
metrics: [accuracy, f1]
---

# Model Card: rp-judge

**rp-judge** is a 1.5B-parameter evidence judge for retrieval-augmented generation (RAG). It reads a question and
a set of retrieved passages, and decides whether those passages contain enough information to answer. It returns a
structured JSON verdict.

The model was distilled from **gpt-oss-120b** into **Qwen2.5-1.5B-Instruct** with LoRA fine-tuning. It replaces
a 4B general model in the `evaluate` step of the [ResearchPilot](https://github.com/ahsantauqeer/researchpilot)
agent, served through the [LLMOps gateway](https://github.com/ahsantauqeer/llmops-platform).

| | |
|---|---|
| **Developed by** | Mohammed Ahsan Tauqeer ([@ahsantauqeer](https://github.com/ahsantauqeer)) |
| **Model type** | Decoder-only transformer, LoRA fine-tune (merged) |
| **Base model** | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| **Teacher** | gpt-oss-120b (bf16, served by DeepInfra through OpenRouter) |
| **Language** | English |
| **License** | Apache-2.0 (inherited from the base model) |
| **Version** | 1.0 (training run `full`, December 2026) |
| **Code and data** | [github.com/ahsantauqeer/rp-judge](https://github.com/ahsantauqeer/rp-judge) |
| **Weights** | [ollama.com/ahsanashlad2011/rp-judge](https://ollama.com/ahsanashlad2011/rp-judge) |

## Model variants

| Tag | Format | Size | Agreement with the unquantised model* | Test accuracy | Recommended use |
|---|---|---|---|---|---|
| `q8` | GGUF Q8_0 | 1.65 GB | 92% | 79.6% | The version served in my setup; built locally from the notebook GGUF (`serving/Modelfile.q8`) |
| `q4` | GGUF Q4_K_M | 0.99 GB | 94% | 80.7% | **Published on Ollama**; same accuracy as Q8 at 60% of the size |
| (unquantised) | fp16 merged | ~3.1 GB | 100% | 80.4% | Reference only; not distributed |

\* Agreement on the `sufficient` decision for 50 validation examples (`eval/parity_test.py`). Pass threshold: 90%.

## Intended use

**Primary use.** Deciding evidence sufficiency inside an agentic RAG loop: after each retrieval round, should the
agent answer now or search again? Its `missing_information` field gives the agent the hints for the next search.

**Intended users.** Developers building RAG agents over technical documents who want a fast, local, structured
judge in place of a general-purpose model.

**Out of scope**
- Answering the question itself. The model only judges the evidence.
- Fact-checking, or deciding whether a passage is *true*. It judges coverage, not correctness.
- Domains far from research papers, and languages other than English. These are untested.
- Any decision about people, or any high-stakes use without a human in the loop.

## How to use

### With Ollama

```bash
ollama pull ahsanashlad2011/rp-judge:q4
```

The Ollama package includes the chat template (Qwen2.5 ChatML) and the inference settings: temperature 0,
`num_ctx` 4096, and `num_predict` 384. Request JSON mode (`format: "json"`).

### Input format

The model was trained on exactly the messages ResearchPilot's evaluate step sends, which
`app.llm.build_messages()` builds:

- **System:** `EVALUATE_SYSTEM` (ResearchPilot's `app/prompts.py`) plus a JSON-schema suffix.
- **User:** the question, then up to 6 passages, each labelled `[S1] (file.pdf, page 3)` and cut at 1,200 characters.

For best results, use the same prompt. Other prompts will work less reliably.

### Output format

```json
{"sufficient": false,
 "missing_information": ["how the agent decides when to stop"],
 "relevant_source_ids": ["S1", "S4"],
 "confidence": "medium"}
```

| Field | Meaning |
|---|---|
| `sufficient` | `true` if the passages contain enough to answer the whole question |
| `missing_information` | What is still missing; used as search hints |
| `relevant_source_ids` | The passages that bear on the answer |
| `confidence` | `low`, `medium` or `high` |

### In ResearchPilot

```bash
ollama pull ahsanashlad2011/rp-judge:q4
ollama cp ahsanashlad2011/rp-judge:q4 rp-judge:q4      # the name the gateway's `judge-q4` alias expects
# ResearchPilot .env:  EVALUATE_MODEL=judge-q4   (with the LLMOps gateway v1.1 running)
```

## Training data

**Dataset:** `judge-data-v1`. Its card is at
[data/splits/judge-data-v1/DATASET_CARD.md](data/splits/judge-data-v1/DATASET_CARD.md).

| Split | Examples | Sufficient | Labels |
|---|---|---|---|
| train | 2,187 | 40% | gpt-oss-120b (2,014), corrected teacher labels (173) |
| val | 300 | 41% | gpt-oss-120b (273), corrected teacher labels (27) |
| test | 285 | 42% | Span-verified (independent of the teacher) |

How the dataset was built:
- **Source:** 40 CC-BY 4.0 arXiv papers in four ML topics, split **by paper** (24 / 8 / 8) before any data was
  generated, so no test passage appears in training.
- **Inputs:** 2,922 evaluate inputs captured from ResearchPilot's real agent loop, plus edited variants whose
  correct answer is known by construction (answer removed, one part kept, unrelated passages, answer added).
- **Label audit:** the teacher agreed with the span-verified labels on 82.2% of train/val (Cohen's κ = 0.633). It
  was systematically lenient on states where the answer had been removed. 217 such labels were corrected, and only
  where a span check proved the answer absent.

## Training procedure

| Setting | Value |
|---|---|
| Method | LoRA (16-bit, not QLoRA), merged after training |
| LoRA rank / alpha / dropout | 16 / 16 / 0 |
| Target modules | q, k, v, o, gate, up, down projections |
| Learning rate, schedule | 2e-4, linear, 5% warmup |
| Epochs | 2 |
| Effective batch size | 8 (4 × 2 gradient accumulation) |
| Loss | Assistant tokens only |
| Max sequence length | 3,072 tokens |
| Precision | fp16 |
| Hardware | 1× NVIDIA T4 (Kaggle), 97.8 minutes |
| Framework | Unsloth, TRL, Transformers |

Validation loss fell from 0.273 to 0.221 and was flat through the second epoch, with no sign of overfitting.

## Evaluation

### Evidence judging (285 held-out test states, span-verified labels)

| Judge | Accuracy (95% CI) | Macro-F1 | False-sufficient rate | Valid JSON | Output tokens |
|---|---|---|---|---|---|
| **rp-judge Q8** | **79.6% (75.1–84.2)** | **0.80** | 26.8% | 100% | 40 |
| rp-judge Q4 | 80.7% (76.5–85.3) | 0.80 | 16.5% | 100% | 42 |
| gpt-oss-120b (teacher) | 74.0% (68.8–78.9) | 0.74 | 45.1% | 98.6% | 245 |
| qwen3.5:4b (previous judge) | 70.9% (65.6–75.8) | 0.70 | 23.8% | 100% | 68 |
| Qwen2.5-1.5B base, 4-shot | 57.2% (51.2–62.8) | 0.57 | 61.0% | 100% | 50 |
| Qwen2.5-1.5B base, zero-shot | 58.2% (52.6–63.9) | 0.42 | 3.7% | 98.9% | 80 |

How the paired tests (exact McNemar) come out:
- rp-judge Q8 beats the previous 4B judge (p = 0.009).
- Fine-tuning beats prompting the base model (p < 0.0001).
- rp-judge is at least as accurate as its teacher (p = 0.06).

*False-sufficient rate* is the share of insufficient evidence wrongly judged sufficient. It is the costly error,
because the agent stops searching and answers from incomplete evidence.

### Inside the ResearchPilot agent (67 questions, system F)

| | qwen3.5:4b judge | rp-judge |
|---|---|---|
| Answer correct (graded by gpt-oss-20b) | 84.5% | 87.9% (p = 0.73) |
| False refusal | 8.6% | 5.2% |
| Retrieval rounds per question | 1.46 | 1.19 |
| Median latency per question (RTX 5090) | 29 s | 6 s |

### Latency on a CPU-only laptop (8 GB RAM, n = 30)

| Model | Median per call | Reading the prompt | Writing the verdict |
|---|---|---|---|
| rp-judge Q8 | 28.7 s | 24.4 s | 4.6 s |
| qwen3.5:4b | 58.2 s | 42.5 s | 15.1 s |

## Limitations and risks

- **Partial evidence.** The main failure mode is accepting evidence that covers only part of a question; for
  example, three of four benchmarks listed. Most of these errors are shared with the teacher (34 of 44).
- **Teacher bias.** The labels encode one teacher's judgement. Only provably wrong labels were corrected.
- **Strict test labels.** Span-verified labels count a paraphrased answer as missing, so the reported
  false-sufficient rate is an upper bound.
- **Narrow domain.** It was trained and tested on ML research papers in English, with ResearchPilot's prompt
  format. Behaviour on other domains, prompts or longer contexts is untested.
- **Small test set.** 285 states (100 real agent captures) and 67 end-to-end questions. Small differences are
  reported with their p-values, not as wins.
- **Mitigation in use.** In ResearchPilot a malformed or failed verdict counts as "insufficient". The gateway
  falls back to the 4B model if the judge is unavailable.

## Environmental and compute cost

| Item | Detail |
|---|---|
| Training | About 1.5 GPU-hours on a T4, for the pilot and full runs together |
| Evaluation | About 1.5 GPU-hours on an RTX 5090, plus CPU time |
| Teacher labelling | 2,692 hosted calls to gpt-oss-120b |

## Citation

```bibtex
@software{rp_judge_2026,
  author = {Tauqeer, Mohammed Ahsan},
  title  = {rp-judge: a distilled evidence judge for agentic RAG},
  year   = {2026},
  url    = {https://github.com/ahsantauqeer/rp-judge}
}
```
