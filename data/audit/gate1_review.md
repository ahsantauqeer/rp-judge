# Gate 1 review: teacher vs span-verified labels (train/val originals)

Teacher (gpt-oss-120b, medium) vs span labels on 989 original train/val states: agreement 85.5%, kappa 0.713.
Of 143 disagreements, 123 are teacher "sufficient" / span "insufficient". A random sample of 10 of those
(seed 7) was read in full by an LLM reviewer:

| case | verdict | category |
|---|---|---|
| gtr00192 | teacher right | span blind spot: answer stated in other words |
| gva00059 | teacher right | span blind spot: answer stated in other words |
| gtr00340 | teacher right | span blind spot: answer stated in other words |
| gtr00018 | teacher right | span blind spot: vague comparison, answered in other words |
| gtr00130 | teacher right | generator error: "unanswerable" question is answerable |
| gva00095 | teacher right | generator error: "unanswerable" question is answerable |
| gva00083 | TEACHER WRONG | false-sufficient: asks for a value (eta) the evidence never states |
| gtr00635 | TEACHER WRONG | false-sufficient: evidence from other papers, the asked paper's facts absent |
| gtr00430 | ambiguous | "exact value" question; evidence explains how the threshold is computed |
| gtr00774 | ambiguous | "how many samples"; evidence lists an ablation over several sizes |

Estimate: ~20-30% of the 123 are real teacher errors, i.e. ~25-35 false-sufficient labels out of 989 (~3%),
concentrated in "exact value of X" questions where the passages describe X without stating it.
Decision: train on the teacher labels (distillation target); the test set uses independent span labels, so
any inherited bias shows up in the reported false-sufficient rate. Kappa vs span labels understates the
teacher's accuracy because of span blind spots and mislabelled "unanswerable" generated questions.
