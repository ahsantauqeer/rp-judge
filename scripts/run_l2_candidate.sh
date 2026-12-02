#!/usr/bin/env bash
# Waits for the Level 2 baseline (EVALUATE_MODEL=judge-4b) to finish, then runs the candidate (EVALUATE_MODEL=judge)
# and compares the two. Sequential because both runs open ResearchPilot's local vector store.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1
RP=../AIauto/researchpilot
until grep -q "Saved to" logs/l2_F-4b-judge.log || grep -q "Traceback" logs/l2_F-4b-judge.log; do sleep 20; done
grep -q "Traceback" logs/l2_F-4b-judge.log && { echo "baseline failed"; exit 1; }
(cd $RP && EVALUATE_MODEL=judge .venv/Scripts/python.exe -u -m evaluation.run_evaluation --corpus data/papers_gold \
   --systems F --split test --judge --no-cache --label F-judge) > logs/l2_F-judge.log 2>&1
B=$(ls -d $RP/evaluation/results/*-F-4b-judge | sort | tail -1); C=$(ls -d $RP/evaluation/results/*-F-judge | sort | tail -1)
$RP/.venv/Scripts/python.exe -u eval/level2_compare.py --baseline "$B" --candidate "$C" > logs/level2_compare.log 2>&1
echo "LEVEL2 DONE"
