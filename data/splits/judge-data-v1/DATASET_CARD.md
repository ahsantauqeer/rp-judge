---
license: cc-by-4.0
language: [en]
task_categories: [text-classification]
tags: [rag, evidence-sufficiency, distillation, llm-as-judge]
size_categories: [1K<n<10K]
---

# Dataset Card: judge-data-v1

**judge-data-v1** holds evidence-sufficiency judgements for an agentic RAG system. Each example is one call to
the *evaluate* step of [ResearchPilot](https://github.com/ahsantauqeer/researchpilot): a question plus the
passages the agent retrieved. The target is a JSON verdict on whether those passages are enough to answer. It is
the training and evaluation data for the [rp-judge model](../../../MODEL_CARD.md).

| | |
|---|---|
| **Curated by** | Mohammed Ahsan Tauqeer |
| **Built** | 2026-12-02 by `scripts/s09_build_splits.py` |
| **Language** | English |
| **Size** | 2,772 examples (train 2,187 / val 300 / test 285) |
| **Source documents** | 40 CC-BY 4.0 arXiv papers (`data/corpus_manifest.csv`) |
| **Licence** | CC-BY 4.0. Passages are excerpts of CC-BY papers, attributed in the manifest. |

## Format

Each line of `train.jsonl`, `val.jsonl` and `test.jsonl` is one chat example plus metadata:

```json
{"messages": [
   {"role": "system", "content": "<ResearchPilot EVALUATE_SYSTEM + JSON-schema suffix>"},
   {"role": "user", "content": "Question: ...\n\n<evidence>\n[S1] (paper.pdf, page 3)\n...\n</evidence>"},
   {"role": "assistant", "content": "{\"sufficient\": false, \"missing_information\": [...], \"relevant_source_ids\": [\"S1\"], \"confidence\": \"medium\"}"}],
 "meta": {"state_id": "...", "question_id": "...", "qtype": "factual", "variant": "drop_gold", "round": 1,
          "doc_split": "train", "answerable": true, "gold_sufficient": false, "gold_source_ids": ["S2"],
          "label_source": "teacher", "teacher": "openai/gpt-oss-120b", "prompt_version": "eval-v1"}}
```

The prompts are produced by ResearchPilot's own `build_messages()` (prompt version `eval-v1`), so they are
byte-identical to what the agent sends.

## Construction

1. **Documents.** 40 papers in four topics: efficient attention, parameter-efficient fine-tuning,
   retrieval-augmented generation, and quantization.
   - Papers are split **by document**, 24 / 8 / 8, before any question or state is created.
   - Each split has its own vector store, so no example mixes splits.
2. **Questions.**
   - **Test:** 67 LLM-written questions, each with its exact supporting sentence(s) verified against the indexed
     text.
   - **Train/val:** 725 questions written by qwen3.8-27b. Each was kept only if its supporting quote is verbatim in
     the source passage; 175 were rejected.
   - Types: factual, multi-part, comparison, unanswerable.
3. **States.** These were captured from ResearchPilot's real agent loop.
   - **Retrieval settings:** top_k 5, up to 6 passages of 1,200 characters, up to 2 rounds, hybrid search,
     cross-encoder reranking.
   - **Models:** gpt-oss-120b drove the planner and the in-loop verdict during capture.
4. **Variants.** Each state has up to two edited copies whose answer is known by construction: `drop_gold`,
   `keep_one_part`, `swap_unrelated` and `add_gold`.

## Labels

| Split | Label source | How |
|---|---|---|
| train, val | `teacher` | gpt-oss-120b (bf16, DeepInfra via OpenRouter), temperature 0, seed 42, reasoning effort medium, no provider fallback |
| train, val | `teacher_corrected` | A teacher "sufficient" flipped to "insufficient" where the answer was removed by construction **and** a span check confirms it is absent |
| test | `span` | "Sufficient" exactly when every required supporting sentence appears in the evidence as the judge sees it. The teacher is never used on test. |

**Teacher audit** against span labels (train/val, n = 2,637):
- Agreement 82.2%, Cohen's κ 0.633; on original states only, 85.5% and κ 0.713.
- The teacher labelled 30.6% of `drop_gold` and 43.5% of `keep_one_part` states sufficient. 217 of these were
  corrected.

## Statistics

| Split | Examples | Sufficient | Label source | Variants | Question types |
|---|---|---|---|---|---|
| train | 2,187 | 875 (40%) | teacher 2,014 · corrected 173 | original 830 · drop_gold 437 · add_gold 516 · swap_unrelated 312 · keep_one_part 92 | factual 721 · unanswerable 512 · multi_part 501 · comparison 453 |
| val | 300 | 124 (41%) | teacher 273 · corrected 27 | original 120 · drop_gold 61 · add_gold 64 · swap_unrelated 41 · keep_one_part 14 | factual 105 · unanswerable 84 · multi_part 69 · comparison 42 |
| test | 285 | 121 (42%) | span 285 | original 100 · add_gold 84 · drop_gold 66 · swap_unrelated 33 · keep_one_part 2 | factual 213 · unanswerable 28 · comparison 23 · multi_part 21 |

Three examples were excluded because their perturbation failed to construct.

**Sequence length** (tokens, with the Qwen2.5 chat template applied):

| Split | p50 | p95 | p99 | max |
|---|---|---|---|---|
| train | 1,511 | 2,104 | 2,525 | 3,491 |
| val | 1,478 | 1,947 | 2,214 | 2,522 |
| test | 1,425 | 1,955 | 2,195 | 2,301 |

## Intended use

- Training and evaluating evidence-sufficiency judges for RAG agents.
- Studying teacher-label quality in distillation: the corrected labels and the span labels allow audits.

## Limitations

- **Labels and bias:** train/val labels encode one teacher's judgement. Only provable errors were corrected.
- **Test labels:** these are deterministic but strict. An answer stated in other words counts as absent, and the
  test labels have not been hand-checked.
- **Test composition:** the test set is dominated by factual questions (213 of 285) and has only 2
  `keep_one_part` states.
- **Confidence field:** test targets carry no meaningful `confidence` field, so score confidence on val only.
- **Domain:** a single domain (ML papers) and a single prompt format.
