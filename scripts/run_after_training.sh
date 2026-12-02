#!/usr/bin/env bash
# After the full Kaggle run's GGUFs are in serving/: serve them, check parity, then run all evaluation.
# Order = importance, so the headline numbers exist even if later steps are interrupted:
#   1. recreate rp-judge:q8 / :q4 in Ollama      2. parity (Q8 must pass, Q4 reported)
#   3. Level 1 headline pair J3 (served) + J5 (4B)  4. Level 2: ResearchPilot F with judge-4b vs judge
#   5. remaining Level 1 judges J4, J0, J1         6. final reports
# Every step resumes from its saved outputs, so rerunning this script after an interruption is safe.
# Usage (from the rp-judge folder): bash scripts/run_after_training.sh   -> log in logs/after_training.log
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1
PY="$PWD/../AIauto/researchpilot/.venv/Scripts/python.exe"
RP="$PWD/../AIauto/researchpilot"
L=logs/after_training.log
say() { echo "== $(date +%H:%M) $*" | tee -a "$L"; }

say "1. recreating rp-judge models from the full-run GGUFs"
ollama rm rp-judge:q8 rp-judge:q4 >> "$L" 2>&1
powershell -ExecutionPolicy Bypass -File serving/create_models.ps1 >> "$L" 2>&1 || { say "FAILED: create_models"; exit 1; }

say "2. parity"
$PY -u eval/parity_test.py --alias judge > logs/parity_full_q8.log 2>&1
q8=$?
cat logs/parity_full_q8.log >> "$L"
$PY -u eval/parity_test.py --alias judge-q4 > logs/parity_full_q4.log 2>&1
cat logs/parity_full_q4.log >> "$L"
[ $q8 -eq 0 ] || { say "STOP: Q8 failed parity, not evaluating a model that differs from the trained one"; exit 1; }

say "3. Level 1 headline: J3 (served judge) and J5 (4B)"
$PY -u eval/judge_eval.py --judges J3,J5 > logs/l1_J3_J5.log 2>&1 || say "WARN: judge_eval J3,J5 exit $?"

run_rp() {  # $1 = EVALUATE_MODEL, $2 = label
  ( cd "$RP" && EVALUATE_MODEL="$1" "$RP/.venv/Scripts/python.exe" -u -m evaluation.run_evaluation \
      --corpus data/papers_gold --systems F --split test --judge --no-cache --label "$2" ) > "logs/l2_$2.log" 2>&1
}
latest() { ls -d "$RP"/evaluation/results/*-"$1" 2>/dev/null | sort | tail -1; }
say "4a. Level 2 baseline: ResearchPilot F, EVALUATE_MODEL=judge-4b"
[ -n "$(latest F-4b-judge)" ] || run_rp judge-4b F-4b-judge || say "WARN: baseline run exit $?"
say "4b. Level 2 candidate: ResearchPilot F, EVALUATE_MODEL=judge"
[ -n "$(latest F-judge)" ] || run_rp judge F-judge || say "WARN: candidate run exit $?"
B=$(latest F-4b-judge); C=$(latest F-judge)
if [ -n "$B" ] && [ -n "$C" ]; then
  $PY -u eval/level2_compare.py --baseline "$B" --candidate "$C" > logs/level2_compare.log 2>&1
  cat logs/level2_compare.log >> "$L"
fi

say "5. Level 1 remaining: J4, J0, J1"
$PY -u eval/judge_eval.py --judges J4,J0,J1 > logs/l1_rest.log 2>&1 || say "WARN: judge_eval rest exit $?"

say "6. Level 1 full report (all judges, from saved outputs)"
$PY -u eval/judge_eval.py > logs/l1_report.log 2>&1
tail -60 logs/l1_report.log >> "$L"
say "ALL DONE"
