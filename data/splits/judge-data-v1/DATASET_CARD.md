# judge-data-v1

Built 2026-12-02 by `scripts/s09_build_splits.py`.

Evidence-sufficiency judgements for ResearchPilot's `evaluate` step: input = the exact system + user
messages the agent sends; target = the `EvidenceVerdict` JSON. Train/val labels come from the teacher
(audited); **test labels are span-verified** (the evidence contains every required supporting
sentence; see rpjudge/spans.py), with a hand-checked sample.

## Sources

- Corpus: 40 papers, 4 topics, split by document ({'test': 8, 'train': 24, 'val': 8})
- Teacher: {'openai/gpt-oss-120b': 2487} via the LLMOps gateway alias `teacher`, reasoning effort `medium`, temperature 0, seed 42
- Prompt version: `eval-v1` (ResearchPilot `EVALUATE_SYSTEM` + schema suffix)
- Retrieval when captured: top_k=5, max_context_chunks=6, max_rounds=2, hybrid=True, rerank=True

## Counts

| split | examples | sufficient | label source | by variant | by question type |
|---|---|---|---|---|---|
| train | 2187 | 875 (40%) | {'teacher': 2014, 'teacher_corrected': 173} | {'original': 830, 'keep_one_part': 92, 'drop_gold': 437, 'add_gold': 516, 'swap_unrelated': 312} | {'unanswerable': 512, 'multi_part': 501, 'comparison': 453, 'factual': 721} |
| val | 300 | 124 (41%) | {'teacher': 273, 'teacher_corrected': 27} | {'original': 120, 'drop_gold': 61, 'add_gold': 64, 'keep_one_part': 14, 'swap_unrelated': 41} | {'unanswerable': 84, 'factual': 105, 'multi_part': 69, 'comparison': 42} |
| test | 285 | 121 (42%) | {'span': 285} | {'original': 100, 'add_gold': 84, 'drop_gold': 66, 'swap_unrelated': 33, 'keep_one_part': 2} | {'factual': 213, 'multi_part': 21, 'comparison': 23, 'unanswerable': 28} |

Excluded: {'perturbation_failed': 3}

## Sequence length (tokens, chat template applied)

| split | p50 | p95 | p99 | max |
|---|---|---|---|---|
| train | 1511 | 2104 | 2525 | 3491 |
| val | 1478 | 1947 | 2214 | 2522 |
| test | 1425 | 1955 | 2195 | 2301 |

Set the notebook's MAX_SEQ_LENGTH above the p99 (2463); the Modelfile's num_ctx (4096) must exceed the max (3491).

## Audit (teacher vs blind human labels)

- **span-train-val** (n=2637): agreement 82.2%, Cohen's kappa 0.633; source-ID precision 0.38 / recall 0.94

## Known limitations

- Labels encode one teacher's judgement; the audit measures, but does not remove, its errors.
- Test set targets use `confidence: high` (reference labels carry no confidence); score it only on val.
- Span labels miss answers stated elsewhere in other words (labelled insufficient when they may suffice).
- Licences: see `data/corpus_manifest.csv`. Publish passage text only for CC-BY papers; otherwise
  publish question IDs and passage references.
