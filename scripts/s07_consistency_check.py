"""Step 7: flag teacher labels that contradict what is known by construction.

A flag is a state whose correct answer is known to be "insufficient" (drop_gold, keep_one_part,
swap_unrelated, or an unanswerable question) but which the teacher called sufficient. Each flag is
either a teacher error or a perturbation that didn't actually remove the answer (e.g. the fact is
repeated on another page). Review them by hand:

  1. Run this script -> data/labels/consistency_flags.csv
  2. Open the CSV, read each case and fill the `decision` column with one of
       teacher_error         -> label is corrected to insufficient
       perturbation_failed   -> the variant is dropped from the dataset
       teacher_correct       -> keep the teacher's label (e.g. an "unanswerable" question that is answerable)
     and, optionally, `error_category` (used in the write-up).
  3. Save it as data/labels/review_decisions.csv (step 9 applies the decisions).

Usage:  python scripts/s07_consistency_check.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import read_csv, read_jsonl, write_csv  # noqa: E402
from rpjudge.teacher import label_key  # noqa: E402

FIELDS = ["state_id", "question_id", "variant", "qtype", "doc_split", "question", "note", "teacher_sufficient",
          "teacher_missing", "teacher_sources", "evidence_preview", "decision", "error_category"]


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    cfg = get_config()
    states = read_jsonl(cfg.data / "states" / "states.jsonl")
    labels = {r["label_key"]: r for r in read_jsonl(cfg.data / "labels" / "teacher_labels.jsonl")}
    reviewed = {r["state_id"]: r for r in read_csv(cfg.data / "labels" / "review_decisions.csv")}
    rows, unlabelled, invalid = [], 0, 0
    stats = Counter()
    for s in states:
        rec = labels.get(label_key(s["messages"], cfg.teacher_alias, cfg.teacher_reasoning_effort,
                                   cfg.prompt_version))
        if rec is None:
            unlabelled += 1
            continue
        if not rec["valid"]:
            invalid += 1
            continue
        if s.get("expected") != "insufficient":
            continue
        stats[s["variant"]] += 1
        v = rec["verdict"]
        if v["sufficient"]:
            stats[s["variant"] + ":flagged"] += 1
            prev = reviewed.get(s["state_id"], {})
            rows.append({
                "state_id": s["state_id"], "question_id": s["question_id"], "variant": s["variant"],
                "qtype": s["qtype"], "doc_split": s["doc_split"], "question": s["question"], "note": s["note"],
                "teacher_sufficient": v["sufficient"], "teacher_missing": "; ".join(v["missing_information"]),
                "teacher_sources": ",".join(v["relevant_source_ids"]),
                "evidence_preview": s["messages"][-1]["content"][:1500],
                "decision": prev.get("decision", ""), "error_category": prev.get("error_category", ""),
            })
    out = cfg.data / "labels" / "consistency_flags.csv"
    write_csv(out, rows, FIELDS)
    print(f"{unlabelled} states unlabelled, {invalid} with invalid teacher output (excluded)")
    print("Known-insufficient states the teacher called sufficient:")
    for var in sorted({k for k in stats if ":" not in k}):
        n, f = stats[var], stats[var + ":flagged"]
        print(f"  {var:15} {f}/{n} flagged ({100 * f / n:.1f}%)" if n else f"  {var}: 0")
    print(f"\n{len(rows)} flags written to {out}")
    print("Review them and save the decisions as data/labels/review_decisions.csv (see the docstring).")


if __name__ == "__main__":
    main()
