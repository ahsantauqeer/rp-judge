# Teacher agreement with independent labels

## span-train-val set

- Items: 2637
- Agreement on `sufficient`: 2167/2637 (82.2%)
- Cohen's kappa: 0.633
- Reference 'sufficient' rate 31.7%, teacher 46.2%
- Source IDs (teacher vs reference): precision 0.38, recall 0.94

| | teacher sufficient | teacher insufficient |
|---|---|---|
| reference sufficient | 792 | 43 |
| reference insufficient | 427 | 1375 |

470 disagreements written to span_disagreements.csv: fill `error_category`.
