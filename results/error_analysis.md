# Error analysis: J3 (served judge, rp-judge Q8) on the test set

58 errors out of 285 test states (79.6% accuracy). Source: `results/J3_test_errors.jsonl`, `results/raw/J6_test.jsonl`.

## Where the errors are

| Variant | Wrongly "sufficient" | Wrongly "insufficient" |
|---|---|---|
| original (real agent captures) | 23 | 6 |
| drop_gold | 13 | 2 |
| add_gold | 8 | 6 |
| swap_unrelated | 0 | 0 |
| keep_one_part | 0 | 0 |
| **Total** | **44** | **14** |

By question type, 45 of the 58 errors are on factual questions (213 of 285 test states are factual).

## Failure modes

1. **Partial evidence accepted as complete** (most wrongly-"sufficient" cases). The passages contain part of the
   answer and the judge stops there. Example: *"On which benchmarks was ThriftAttention evaluated?"* The evidence says
   "three benchmarks: LongBench-v1, HELMET, and RULER"; the paper's answer also includes PG-19. The judge returned
   `sufficient: true, confidence: high`. Of the 23 wrongly-"sufficient" original states, 20 have at least one required
   supporting sentence absent from the evidence, and several have most of its words present in other sentences.
2. **Inherited from the teacher.** In 34 of the 44 wrongly-"sufficient" cases, gpt-oss-120b made the same call. The
   student's leniency is mostly the teacher's; the 217 label corrections removed part of it (the teacher is wrong
   "sufficient" on 74 of 164 insufficient states, the student on 44).
3. **Unanswerable questions answered from nearby evidence** (3 cases). Example: *"How does ThriftAttention perform on
   AMD MI300 GPUs?"*. The paper does not test AMD hardware; the judge treated GPU results in general as sufficient.
4. **Over-caution after training** (14 wrongly-"insufficient"). In all 14 the teacher said "sufficient" and was right.
   This is the price of the label corrections: the student learned to doubt. For ResearchPilot this error is cheap
   (one extra retrieval round), the opposite error is not (an answer from incomplete evidence).

## Caveat on the labels

Test labels are span-verified: "sufficient" only if each required sentence appears verbatim in the passages as the
judge sees them. Several wrongly-"sufficient" cases have 75-100% of the missing sentence's words present elsewhere in
the evidence, so some may be paraphrased answers the span check cannot see. A hand check of these cases
(`scripts/spotcheck_spans.py`) would put a number on it; until then the false-sufficient rate is an upper bound.

## What would fix it

- **Cheapest, no retraining:** in ResearchPilot, treat a "sufficient" verdict as insufficient when its
  `missing_information` is non-empty or confidence is not "high"; tune on val, never on test.
- **Data:** more `keep_one_part` states (only 2 reached the test set and 106 train/val), since partial evidence is the
  dominant failure.
- **Teacher:** a second teacher pass that must quote the supporting sentence for each part of the question before
  saying "sufficient", which targets failure mode 1 directly.
