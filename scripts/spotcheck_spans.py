"""Hand-check a random sample of span-verified test labels.

  show    print N sampled test states: question, required sentences, evidence, and the span label
  record  save the reviewer's verdict for a state:  record <state_id> agree|disagree "<note>" [--reviewer name]
  report  agreement of the reviewer with the span labels -> data/audit/span_spotcheck.md

Usage:
  python scripts/spotcheck_spans.py show --n 20
  python scripts/spotcheck_spans.py record 3f2a... agree ""
  python scripts/spotcheck_spans.py report
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import append_jsonl, read_jsonl  # noqa: E402
from rpjudge.spans import required_spans  # noqa: E402
from scripts.s04_capture_states import load_questions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "record", "report"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--reviewer", default="llm")
    a = ap.parse_args()
    cfg = get_config()
    path = cfg.data / "audit" / "span_spotcheck.jsonl"
    labels = {r["state_id"]: r for r in read_jsonl(cfg.data / "labels" / "span_labels.jsonl") if r["doc_split"] == "test"}
    if a.cmd == "show":
        states = {s["state_id"]: s for s in read_jsonl(cfg.data / "states" / "states.jsonl")}
        qs = {q["id"]: q for q in load_questions(cfg)}
        done = {r["state_id"] for r in read_jsonl(path)}
        ids = sorted(i for i in labels if i in states and i not in done)
        # stratify: half the sample from each label so both kinds of error are checked
        pos = [i for i in ids if labels[i]["sufficient"]]
        neg = [i for i in ids if not labels[i]["sufficient"]]
        rng = random.Random(f"{cfg.seed}-spotcheck")
        pick = rng.sample(pos, min(len(pos), a.n // 2)) + rng.sample(neg, min(len(neg), a.n - a.n // 2))
        for sid in pick:
            s, lab = states[sid], labels[sid]
            q = qs[s["question_id"]]
            print("=" * 90)
            print(f"{sid}  {s['question_id']}  {s['variant']}  round {s['round']}  "
                  f"SPAN LABEL: {'SUFFICIENT' if lab['sufficient'] else 'insufficient'} {lab['relevant_source_ids']}")
            print("Q:", s["question"])
            print("required:", required_spans(q) or "(unanswerable)")
            for c in s["chunks"]:
                print(f"  [{c['label']}] {c['filename']} p{c['page']}: {' '.join(c['text'][:1200].split())[:420]}")
    elif a.cmd == "record":
        sid, verdict, note = (a.args + ["", "", ""])[:3]
        if sid not in labels or verdict not in ("agree", "disagree"):
            sys.exit("usage: record <test state_id> agree|disagree \"note\"")
        append_jsonl(path, {"state_id": sid, "verdict": verdict, "note": note, "reviewer": a.reviewer,
                            "span_sufficient": labels[sid]["sufficient"],
                            "at": datetime.now(UTC).isoformat(timespec="seconds")})
    else:
        rows = read_jsonl(path)
        c = Counter((r["span_sufficient"], r["verdict"]) for r in rows)
        n = len(rows)
        agree = sum(r["verdict"] == "agree" for r in rows)
        lines = ["# Hand-check of span-verified test labels", "",
                 f"Reviewer(s): {sorted({r['reviewer'] for r in rows})}. Sample stratified by label.", "",
                 f"- Agreement: {agree}/{n}" + (f" ({100 * agree / n:.0f}%)" if n else ""),
                 f"- Span 'sufficient', reviewer disagrees: {c[(True, 'disagree')]} / "
                 f"{c[(True, 'agree')] + c[(True, 'disagree')]}",
                 f"- Span 'insufficient', reviewer disagrees: {c[(False, 'disagree')]} / "
                 f"{c[(False, 'agree')] + c[(False, 'disagree')]}", "", "Disagreements:", ""]
        lines += [f"- `{r['state_id']}`: {r['note']}" for r in rows if r["verdict"] == "disagree"] or ["- none"]
        (cfg.data / "audit" / "span_spotcheck.md").write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
