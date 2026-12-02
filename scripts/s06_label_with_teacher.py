"""Step 6: teacher-label every train/val state that has no label yet.

gpt-oss-120b through the gateway's `analysis` alias: temperature 0, fixed seed, reasoning effort
RPJ_TEACHER_REASONING_EFFORT, allow_fallback=false (a label can never come from the local 4B).
Each output is validated with ResearchPilot's own parser and retried once with another seed.

Groq free tier: ~200K tokens/day for this model, i.e. roughly 70-100 labels a day. The script paces
itself under the per-minute limit, labels states in a fixed random order (so the labelled set grows
evenly across questions, variants and splits), and stops cleanly at the daily cap. Run it once a day
(scripts/run_daily.ps1 does); every label is saved as it arrives.

Test states are not sent to the teacher: their gold labels are span-verified (s08 spans).

Usage:  python scripts/s06_label_with_teacher.py [--max 100] [--splits train,val]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.gateway import DailyLimitReached, Gateway, GatewayError  # noqa: E402
from rpjudge.io import read_jsonl  # noqa: E402
from rpjudge.teacher import Labeller  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=0, help="label at most N states this run (0 = until the daily cap)")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests (Groq free tier: 1; OpenRouter: 6-8)")
    args = ap.parse_args()
    cfg = get_config()
    splits = {s.strip() for s in args.splits.split(",")}
    gw = Gateway()
    labeller = Labeller(gw)
    states = [s for s in read_jsonl(cfg.data / "states" / "states.jsonl") if s["doc_split"] in splits]
    seen, todo = set(), []
    for s in sorted(states, key=lambda s: hashlib.sha256(f"{cfg.seed}{s['state_id']}".encode()).hexdigest()):
        if s["state_id"] not in seen and not labeller.has(s["messages"]):
            seen.add(s["state_id"])
            todo.append(s)
    if args.max:
        todo = todo[: args.max]
    done_before = sum(1 for s in states if labeller.has(s["messages"]))
    print(f"{len(states)} {'/'.join(sorted(splits))} states, {done_before} labelled, {len(todo)} to do this run "
          f"(teacher={cfg.teacher_alias}, effort={cfg.teacher_reasoning_effort}, prompt={cfg.prompt_version})")
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(labeller.label, s["messages"], s["state_id"]): s for s in todo}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                rec = f.result()
            except DailyLimitReached:
                print(f"Daily token limit reached after {ok + bad} labels this run; run again tomorrow.")
                for other in futures:
                    other.cancel()
                break
            except GatewayError as exc:
                print(f"  {futures[f]['state_id']}: {exc} (retried next run)")
                continue
            ok += rec["valid"]
            bad += not rec["valid"]
            if i % 25 == 0:
                print(f"  {i}/{len(todo)} labelled ({bad} invalid)", flush=True)
    gw.close()
    total = sum(1 for s in states if labeller.has(s["messages"]))
    print(f"This run: {ok} valid, {bad} invalid. Labelled so far: {total}/{len(states)}.")


if __name__ == "__main__":
    main()
