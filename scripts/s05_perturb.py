"""Step 5: add one or two perturbed copies of every captured state (see rpjudge/states.py).

Replacement passages always come from the SAME split, so perturbation cannot leak test text into
training. Idempotent: regenerating gives identical variants (seeded), and existing ones are skipped.

Usage:  python scripts/s05_perturb.py [--per-state 2]
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import append_jsonl, read_csv, read_jsonl  # noqa: E402
from rpjudge.states import perturb  # noqa: E402
from scripts.s04_capture_states import load_questions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-state", type=int, default=2)
    args = ap.parse_args()
    cfg = get_config()
    path = cfg.data / "states" / "states.jsonl"
    states = read_jsonl(path)
    existing = {s["state_id"] for s in states}
    done_parents = {s["parent_state_id"] for s in states if s["variant"] != "original"}
    questions = {q["id"]: q for q in load_questions(cfg)}
    topic_of = {r["document_id"]: r["topic"] for r in read_csv(cfg.data / "corpus_manifest.csv")}
    pools = {sp: read_jsonl(cfg.data / "chunks" / f"{sp}.jsonl") for sp in ("train", "val", "test")}

    added = Counter()
    for s in [s for s in states if s["variant"] == "original" and s["state_id"] not in done_parents]:
        q = questions[s["question_id"]]
        rng = random.Random(f"{cfg.seed}-{s['state_id']}")
        for v in perturb(s, q, pools[s["doc_split"]], topic_of, cfg.max_context_chunks, rng, args.per_state):
            if v["state_id"] in existing:
                continue
            append_jsonl(path, v)
            existing.add(v["state_id"])
            added[v["variant"]] += 1
    print(f"Added {sum(added.values())} perturbed states: {dict(added)}")
    all_states = read_jsonl(path)
    print("States by split and variant:")
    table = Counter((s["doc_split"], s["variant"]) for s in all_states)
    for (sp, var), n in sorted(table.items()):
        print(f"  {sp:5} {var:15} {n}")


if __name__ == "__main__":
    main()
