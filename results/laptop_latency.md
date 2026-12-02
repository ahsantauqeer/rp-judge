# Judge latency on this laptop (CPU), n = 30 test states

Medians per call. Direct Ollama calls, same messages as ResearchPilot's evaluate step.

| Model | Total | Reading the prompt | Writing the verdict | Prompt tokens | Output tokens |
|---|---|---|---|---|---|
| trained 1.5B judge, Q8 (served as `judge`) | 28.7 s | 24.4 s | 4.6 s | 1410 | 43 |
| qwen3.5:4b, the judge it replaces | 58.2 s | 42.5 s | 15.1 s | 1446 | 68 |

Speed-up of the trained judge: 2.0x per evaluate call (median).
