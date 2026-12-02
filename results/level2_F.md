# Level 2: system F with two judges (67 questions, split test)

Answer model `general`; only `EVALUATE_MODEL` differs (`judge-4b` vs `judge`).

| Variant | Answer correct | Citation precision | Correct abstention | False refusal | Rounds / question | LLM calls | Median latency / question | Median evaluate time | Malformed verdicts |
|---|---|---|---|---|---|---|---|---|---|
| F, judge-4b judge | 49/58 (84.5% [74.1-93.1]) | 48.9% [39.4-58.9] | 100.0% [100.0-100.0] | 8.6% [1.7-17.2] | 1.46 | 3.90 | 29 s | 5 s | 1 |
| F-judge, judge | 51/58 (87.9% [79.3-94.8]) | 51.9% [42.2-61.6] | 100.0% [100.0-100.0] | 5.2% [0.0-10.3] | 1.19 | 3.39 | 6 s | 1 s | 0 |

Paired answer correctness (exact McNemar, n=58): baseline-only correct 3, candidate-only correct 5, p = 0.727.

Latency change per question (candidate - baseline): mean -24 s, 95% CI [-27, -21] s.

Answer correctness comes from ResearchPilot's LLM judge (`--judge`): spot-check ~20 by hand.