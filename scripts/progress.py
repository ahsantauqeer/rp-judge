"""Where the dataset stands: questions, states, labels, span labels, and an estimate of the days left.

Appends a dated line to logs/progress.md and prints a summary.
Usage:  python scripts/progress.py
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import ROOT, get_config  # noqa: E402
from rpjudge.io import read_jsonl  # noqa: E402
from rpjudge.teacher import label_key  # noqa: E402
from scripts.s04_capture_states import load_questions  # noqa: E402

TARGET = {"train": 2200, "val": 300, "test": 300}


def main() -> None:
    cfg = get_config()
    qs = load_questions(cfg)
    captured = {r["question_id"] for r in read_jsonl(cfg.data / "states" / "captured_questions.jsonl")}
    states = {s["state_id"]: s for s in read_jsonl(cfg.data / "states" / "states.jsonl")}
    labels = {r["label_key"]: r for r in read_jsonl(cfg.data / "labels" / "teacher_labels.jsonl")}
    spans = {r["state_id"] for r in read_jsonl(cfg.data / "labels" / "span_labels.jsonl")}
    today = datetime.now().strftime("%Y-%m-%d")
    per_day = Counter(r.get("labelled_at", "")[:10] for r in labels.values())
    lines = [f"## {datetime.now():%Y-%m-%d %H:%M}"]
    for sp in ("train", "val", "test"):
        q = [x for x in qs if x["doc_split"] == sp]
        st = [s for s in states.values() if s["doc_split"] == sp]
        lab = sum(1 for s in st if label_key(s["messages"], cfg.teacher_alias, cfg.teacher_reasoning_effort,
                                               cfg.prompt_version) in labels)
        lines.append(f"- {sp:5}: questions {len(q)} (captured {sum(x['id'] in captured for x in q)}), states {len(st)}, "
                     f"teacher labels {lab}, span labels {sum(s in spans for s in (x['state_id'] for x in st))}"
                     f" (target ~{TARGET[sp]} examples)")
    need = sum(TARGET[s] for s in ("train", "val"))
    have = sum(1 for r in labels.values() if r.get("valid"))
    rate = per_day.get(today) or max(per_day.values(), default=0)
    if rate:
        lines.append(f"- teacher labels today: {per_day.get(today, 0)}; at ~{rate}/day about "
                     f"{max(0, need - have) / rate:.0f} more days to {need} train+val labels")
    text = "\n".join(lines)
    print(text)
    log = ROOT / "logs" / "progress.md"
    log.parent.mkdir(exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(text + "\n\n")


if __name__ == "__main__":
    main()
