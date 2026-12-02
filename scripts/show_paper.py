"""Print a paper's indexed chunks (as ResearchPilot stored them) to help write gold questions and spans.

Usage:  python scripts/show_paper.py 2504.01883.pdf [--pages 1-6] [--split test] [--grep phrase]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.spans import contains  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("filename")
    ap.add_argument("--pages", default="1-99")
    ap.add_argument("--split", default="test")
    ap.add_argument("--grep", default="")
    ap.add_argument("--min-alpha", type=float, default=0.55, help="skip table/number-heavy chunks")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.pages.split("-"))
    cfg = get_config()
    chunks = [json.loads(line) for line in open(cfg.data / "chunks" / f"{a.split}.jsonl", encoding="utf-8")]
    chunks = sorted((c for c in chunks if c["filename"] == a.filename and lo <= c["page"] <= hi),
                    key=lambda c: (c["page"], c["chunk_index"]))
    for c in chunks:
        t = c["text"]
        if a.grep and not contains(t, a.grep):
            continue
        if not a.grep and sum(ch.isalpha() for ch in t) / max(1, len(t)) < a.min_alpha:
            continue
        print(f"--- p{c['page']} #{c['chunk_index']}\n{t}")


if __name__ == "__main__":
    main()
