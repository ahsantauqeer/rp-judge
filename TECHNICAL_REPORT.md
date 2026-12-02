# rp-judge: Distilled Evidence Judge — Technical Report (v1.0)

> Every number below was produced by the script or file named next to it, on 2026-12-01/02.
> Rule carried over from ResearchPilot: report what was measured, including negative and non-significant results.

## 1. Summary

ResearchPilot's agent decides after each retrieval round whether the evidence is enough to answer (the `evaluate`
step). On the 4B model this step took 112 s of a 279 s traced run. This project distils gpt-oss-120b's judgement
on that one task into a LoRA-tuned **Qwen2.5-1.5B**, serves it through the LLMOps gateway as the `judge` alias, and
measures it alone (Level 1) and inside the agent (Level 2).

**Headline results**

- **Level 1, 285 test states:** the served judge (Q8) is right **79.6%** of the time, against 70.9% for the 4B judge
  it replaces (McNemar p = 0.009). It also beats the base 1.5B model prompted with examples by 22 points
  (p < 0.0001), and the 120B teacher by 5.6 points (74.0%, p = 0.06, borderline).
- **Level 2, ResearchPilot on 67 gold questions:** median time per question falls from **29 s to 6 s** (−24 s,
  95% CI [−27, −21] s). Answer correctness is 87.9% vs 84.5%, which is not a significant difference (p = 0.73), so
  quality is unchanged. The agent needs fewer search rounds (1.19 vs 1.46) and wrongly refuses less (5.2% vs 8.6%).
- **On the laptop CPU** the trained judge is **2.0× faster** per evaluate call: 28.7 s vs 58.2 s median (section 7).

## 2. Task

- **Input:** the exact messages ResearchPilot's evaluate node sends: `EVALUATE_SYSTEM` plus a JSON-schema suffix, and
  the question with up to `MAX_CONTEXT_CHUNKS` passages `[S1]…`, each cut at 1,200 characters. They are imported
  from ResearchPilot, not copied, so training, serving and the agent use byte-identical prompts.
- **Output:** `EvidenceVerdict` {sufficient, missing_information, relevant_source_ids, confidence ∈ low|medium|high}.
- **Costly error:** *false-sufficient*. The agent stops searching and answers from incomplete evidence. A
  false-insufficient costs one extra retrieval round.

## 3. Data (`judge-data-v1`)

- **Corpus:** 40 CC-BY 4.0 arXiv papers in 4 topics (efficient attention, parameter-efficient fine-tuning,
  retrieval-augmented generation, quantization). They were split by document before anything was generated
  (24 / 8 / 8), with one vector store per split, so no state mixes splits.
- **Questions:**
  - 67 LLM-written test questions on the 8 test papers, each with its exact supporting sentence(s) checked
    verbatim against the indexed text. They are also ResearchPilot's gold set.
  - 725 train/val questions from qwen3.8-27b; 175 were rejected because their supporting quote was not verbatim in
    the passage.
- **States:** 2,922 captured from ResearchPilot's real agent loop, plus perturbations whose answer is known by
  construction: `drop_gold`, `keep_one_part`, `swap_unrelated`, `add_gold`.
- **Teacher:** gpt-oss-120b, temperature 0, seed 42, reasoning effort medium, through the gateway alias `teacher`.
  - Groq's free tier (~80–100 labels/day) was too slow, and its paid plan was unavailable. The final setup is
    OpenRouter pinned to DeepInfra bf16 with provider fallback off, so every label comes from one provider and one
    precision.
  - 2,692 labels, each cached with the model ID and prompt version.
- **Reference labels:** span-verified. "Sufficient" only if every required supporting sentence is present in the
  passages as the judge sees them. These are the test gold, and the independent reference for auditing the teacher.
- **Teacher audit** (train/val, n = 2,637): 82.2% agreement with span labels, Cohen's kappa 0.633. On the 989
  original states it is 85.5%, kappa 0.713.
- **The teacher is lenient.** It labelled 30.6% of `drop_gold` and 43.5% of `keep_one_part` states sufficient,
  although the answer had been removed. Raising reasoning effort to high fixed only 7 of 60.
- **Corrections:** 217 teacher labels were flipped to insufficient where the answer was removed by construction
  *and* the span check confirms it is absent. 3 failed perturbations were dropped.
- **Splits:** train 2,187 / val 300 / test 285, about 40% sufficient each. Sequence length p99 is about 2,500
  tokens (`data/splits/judge-data-v1/DATASET_CARD.md`).

## 4. Training

LoRA r=16, α=16 on all attention and MLP projections, lr 2e-4, 2 epochs, effective batch 8, loss on assistant tokens
only, max sequence length 3,072, fp16, Unsloth on Kaggle's free T4. Training is driven from the command line
(`scripts/s10_kaggle_train.py`). Loss curve: `results/training/full/loss.png`.

| Run | Train examples | Time (T4) | Val accuracy | Val false-sufficient | Valid JSON |
|---|---|---|---|---|---|
| pilot (originals only) | 867 | 35.9 min | 85.2% (n=122) | 13.5% | 100% |
| **full** | 2,186 | 97.8 min | 83.7% (n=300) | 11.9% | 100% |

- Val loss fell from 0.273 to 0.221 and stayed flat through epoch 2, so the model did not overfit.
- Val labels are the teacher's, so val accuracy measures imitation. The full model's slightly lower val accuracy is
  expected: it learned the corrected labels, so it sometimes disagrees with the lenient teacher.
- On the same 100 original test states, the full model beats the pilot: 71% vs 67% accuracy, false-sufficient 46%
  vs 58%.
- The planned ablations (n500, n1000, no_perturb, Qwen2.5-0.5B) were not run.

## 5. Serving

- **Export:** merged and exported to GGUF Q8_0 (1.65 GB) and Q4_K_M (0.99 GB).
- **Ollama models** `rp-judge:q8` and `rp-judge:q4` use an explicit Qwen2.5 ChatML template, temperature 0 and
  num_ctx 4096. Q4 is also published as `ollama.com/ahsanashlad2011/rp-judge:q4`.
- **Gateway:** alias `judge` → rp-judge:q8, falling back to qwen3.5:4b if the judge is down.
- **Parity** with the unquantised notebook model on 50 val cases (`eval/parity_test.py`): Q8 agrees on 92% of
  verdicts and Q4 on 94%, both with 100% valid JSON.
- **Pilot vs full on quantisation.** The pilot's Q4 failed parity (83%), but the full model's Q4 passes. The chat
  template was verified identical in both cases.

## 6. Level 1: the judge alone (285 test states, span labels)

`eval/judge_eval.py` → `results/level1_test.md`. All judges ran through the gateway with temperature 0, JSON mode
and no fallback; invalid output counts as "insufficient", exactly as the agent treats it. Local models ran on an
RTX 5090 (Runpod), so latencies here are GPU latencies; CPU timings are in section 7.

| ID | Judge | Accuracy [95% CI] | False-sufficient | Valid JSON | Source P / R | Output tokens |
|---|---|---|---|---|---|---|
| J0 | qwen2.5:1.5b, zero-shot | 58.2% [52.6–63.9] | 3.7% | 98.9% | 0.11 / 0.18 | 80 |
| J1 | qwen2.5:1.5b, 4-shot | 57.2% [51.2–62.8] | 61.0% | 100% | 0.12 / 0.98 | 50 |
| J2 | student, unquantised | 80.4% [75.8–84.9] | 25.6% | 100% | 0.32 / 0.87 | 40 |
| **J3** | **student, Q8 (served)** | **79.6% [75.1–84.2]** | 26.8% | 100% | 0.35 / 0.82 | 40 |
| J4 | student, Q4 | 80.7% [76.5–85.3] | 16.5% | 100% | 0.36 / 0.80 | 42 |
| J5 | qwen3.5:4b, current judge | 70.9% [65.6–75.8] | 23.8% | 100% | 0.21 / 0.73 | 68 |
| J6 | gpt-oss-120b, teacher | 74.0% [68.8–78.9] | 45.1% | 98.6% | 0.33 / 0.95 | 245 |

| Comparison | A right only | B right only | p (McNemar) |
|---|---|---|---|
| J3 vs J5, **served student vs current 4B judge** | 55 | 30 | **0.009** |
| J1 vs J3, prompting vs training | 14 | 78 | < 0.0001 |
| J3 vs J6, student vs teacher | 40 | 24 | 0.06 |
| J2 vs J3, cost of Q8 | 2 | 0 | 0.50 |
| J3 vs J4, Q8 vs Q4 | 16 | 19 | 0.74 |

How to read it:
- **Training beats prompting by a wide margin.** The untrained 1.5B either refuses almost everything (zero-shot) or
  accepts most things (4-shot); neither is usable.
- **Quantisation is free at Q8**, which disagrees with the unquantised model on 2 of 285 states. Q4 is not
  measurably worse, and it is less lenient here.
- **The student beats its teacher on this test set** (p = 0.06), because the label corrections removed part of the
  teacher's leniency. On the 100 real agent states alone they are level (71% vs 73%, p = 0.83).
- **Weakness:** the student still wrongly says "sufficient" on 46% of insufficient *real* states (23/50). See
  section 8.

## 7. Level 2: inside ResearchPilot (system F, 67 gold questions)

`evaluation.run_evaluation --systems F --split test --judge`, run twice. Only `EVALUATE_MODEL` changes between the
runs (`judge-4b` vs `judge`); the answer model is `general` (qwen3.5:4b) in both. Comparison: `eval/level2_compare.py`
→ `results/level2_F.md`.

| | 4B judge | **trained judge** |
|---|---|---|
| Answer correct (58 answerable) | 84.5% [74.1–93.1] | **87.9% [79.3–94.8]** |
| Citation precision | 48.9% | **51.9%** |
| Correct abstention (unanswerable) | 100% | 100% |
| False refusal | 8.6% | **5.2%** |
| Retrieval rounds / question | 1.46 | **1.19** |
| LLM calls / question | 3.90 | **3.39** |
| Median latency / question | 29 s | **6 s** |
| Median evaluate time | 5 s | **0.5 s** |
| Malformed verdicts | 1 | 0 |

- **Paired answer correctness:** the baseline alone was right on 3 questions, the trained judge alone on 5
  (p = 0.73). Quality is unchanged within what 58 questions can show.
- **Latency per question:** 24 s lower (95% CI 21–27 s), a large and certain gain.
- **Laptop CPU** (`eval/laptop_latency.py`, n = 30, direct Ollama calls): the trained judge takes 28.7 s per evaluate call (24.4 s reading the ~1,400-token prompt, 4.6 s writing 43 tokens), and the 4B takes 58.2 s (42.5 s + 15.1 s for 68 tokens). That is 2.0× faster.
- **Answer correctness is graded** by ResearchPilot's LLM grader (gpt-oss-20b on Groq), not by people.

## 8. Error analysis (`results/error_analysis.md`)

J3 makes 58 errors out of 285: 44 false-sufficient and 14 false-insufficient.

1. **Partial evidence accepted as complete** (the main mode). In 20 of the 23 false-sufficient real states, at least
   one required sentence is absent from the evidence. Example: *"On which benchmarks was ThriftAttention
   evaluated?"* The evidence names LongBench-v1, HELMET and RULER, but not PG-19. The judge said "sufficient", with
   high confidence.
2. **Inherited from the teacher.** In 34 of the 44 false-sufficient cases the teacher made the same call.
3. **Unanswerable questions treated as answerable** because of nearby evidence (3 cases). Example: performance
   "on AMD MI300 GPUs", which the paper never tests.
4. **Over-caution:** 14 false-insufficient cases, in every one of which the teacher was right. This is the price of
   the corrections, and it is the cheap error for the agent.

Caveat: span labels miss paraphrased answers, so the false-sufficient rate is an upper bound until a hand check.

## 9. Limitations

- **Labels:** they encode one teacher's judgement, and the corrections fix only provable errors. Test labels are
  span-verified and are not hand-checked.
- **Sample size:** 285 test states (100 real captures) and 58 answerable Level-2 questions. Small quality
  differences are not significant, so they are reported as such.
- **Hardware:** Level 1 and Level 2 ran their local models on a rented RTX 5090. CPU latency is measured separately
  on one 8 GB laptop.
- **Ablations:** the planned ablations (training-set size, no perturbations, 0.5B base model) were not run.

## 10. Changes in the connected projects

- **ResearchPilot v0.2:**
  - `EVALUATE_MODEL` to pick the judge per step, with per-step role tags
  - failed calls handled like malformed output
  - relevance-ranked comparison retrieval
  - the evaluation harness records evaluate latency
  - `/health` and the UI show the active judge
  - CI
- **Gateway v1.1:**
  - a per-request deadline, which closes the 771 s incident
  - `response_format` and `reasoning_effort` passthrough
  - judge, teacher, grader and helper aliases
  - an OpenRouter provider pinned to one upstream
- **End to end:** the Streamlit UI → ResearchPilot API → gateway → `judge` → rp-judge-q8 path was tested by hand
  on 2026-12-02. Every evaluate call was served by rp-judge-q8, with 0 fallbacks.
