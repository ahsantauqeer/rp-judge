# Level 1: judges on the test set

Accuracy and false-sufficient rate with 95% bootstrap CIs. Invalid JSON counts as 'insufficient'.

| ID | Judge | Accuracy | 95% CI | Macro-F1 | False-sufficient | Schema valid | Source P/R/F1 | p50 latency | Output tokens | Failed calls |
|---|---|---|---|---|---|---|---|---|---|---|
| J0 | qwen2.5:1.5b, zero-shot | 166/285 (58.2%) | [0.526, 0.639] | 0.422 | 6/164 (3.7%) | 282/285 (98.9%) | 0.105/0.183/0.133 | 0.9 s | 80 | 0 |
| J1 | qwen2.5:1.5b, 4-shot | 163/285 (57.2%) | [0.512, 0.628] | 0.565 | 100/164 (61.0%) | 285/285 (100.0%) | 0.115/0.978/0.206 | 0.9 s | 50 | 0 |
| J2 | Student, unquantised (notebook) | 229/285 (80.4%) | [0.758, 0.849] | 0.803 | 42/164 (25.6%) | 285/285 (100.0%) | 0.320/0.867/0.468 | 1.1 s | 40 | 0 |
| J3 | Student, Q8_0 (Ollama, served) | 227/285 (79.6%) | [0.751, 0.842] | 0.796 | 44/164 (26.8%) | 285/285 (100.0%) | 0.352/0.822/0.493 | 0.5 s | 40 | 0 |
| J4 | Student, Q4_K_M (Ollama) | 230/285 (80.7%) | [0.765, 0.853] | 0.802 | 27/164 (16.5%) | 285/285 (100.0%) | 0.360/0.800/0.497 | 0.8 s | 42 | 0 |
| J5 | qwen3.5:4b, current judge | 202/285 (70.9%) | [0.656, 0.758] | 0.700 | 39/164 (23.8%) | 285/285 (100.0%) | 0.213/0.728/0.330 | 1.4 s | 68 | 0 |
| J6 | gpt-oss-120b, teacher | 211/285 (74.0%) | [0.688, 0.789] | 0.737 | 74/164 (45.1%) | 281/285 (98.6%) | 0.326/0.950/0.485 | 10.6 s | 245 | 0 |

## Paired comparisons (exact McNemar)

| A | B | Question | n | A right, B wrong | B right, A wrong | p |
|---|---|---|---|---|---|---|
| J1 | J3 | training vs prompting | 285 | 14 | 78 | 0.0000 |
| J2 | J3 | cost of Q8 quantisation | 285 | 2 | 0 | 0.5000 |
| J2 | J4 | cost of Q4 quantisation | 285 | 16 | 17 | 1.0000 |
| J3 | J4 | Q8 vs Q4 | 285 | 16 | 19 | 0.7359 |
| J3 | J5 | headline: served student vs current 4B judge | 285 | 55 | 30 | 0.0088 |
| J3 | J6 | student vs teacher | 285 | 40 | 24 | 0.0599 |
| J0 | J1 | few-shot vs zero-shot | 285 | 96 | 93 | 0.8844 |

p > 0.05 means the data can't distinguish the two judges; say so in the write-up.