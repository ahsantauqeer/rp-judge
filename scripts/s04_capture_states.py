"""Step 4: capture real evaluate inputs by running ResearchPilot's agent on every question.

Each question runs against its own split's store, so evidence never crosses splits. Round 1 is
always captured; round 2 when ResearchPilot's v0.1 judge (local 4B) found round 1 insufficient, exactly
as in production. Runs on the local models through the gateway: no Groq quota, ~1-3 min per question
on CPU, so use --max-minutes to run it in slices (the daily runner does).

Inputs:  data/questions/generated.jsonl (train/val) and data/questions/handwritten.jsonl (test)
Output:  data/states/states.jsonl   (resumable: finished questions are skipped)

Usage:   python scripts/s04_capture_states.py [--split train] [--limit 20] [--max-minutes 120]
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.capture import CaptureLLM, make_capturing_agent  # noqa: E402
from rpjudge.config import get_config  # noqa: E402
from rpjudge.gateway import Gateway  # noqa: E402
from rpjudge.io import append_jsonl, read_jsonl  # noqa: E402
from rpjudge.retrieval import open_split  # noqa: E402
from rpjudge.teacher import Labeller  # noqa: E402


def load_questions(cfg) -> list[dict]:
    qs = read_jsonl(cfg.data / "questions" / "generated.jsonl")
    for q in read_jsonl(cfg.data / "questions" / "handwritten.jsonl"):
        q.setdefault("doc_split", "test")
        q.setdefault("source", "human")
        qs.append(q)
    return qs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this long (0 = no limit)")
    ap.add_argument("--workers", type=int, default=1,
                    help="questions in parallel (local 4B: 1; hosted teacher loop: 6)")
    args = ap.parse_args()
    stop_at = time.time() + args.max_minutes * 60 if args.max_minutes else None
    cfg = get_config()
    out = cfg.data / "states" / "states.jsonl"
    done_path = cfg.data / "states" / "captured_questions.jsonl"
    done = {r["question_id"] for r in read_jsonl(done_path)}
    questions = [q for q in load_questions(cfg) if q["id"] not in done
                 and (args.split == "all" or q["doc_split"] == args.split)]
    if args.limit:
        questions = questions[: args.limit]
    print(f"{len(questions)} questions to capture (max_rounds={cfg.max_rounds}, "
          f"max_context_chunks={cfg.max_context_chunks}, hybrid={cfg.use_hybrid}, rerank={cfg.use_rerank})")

    gw = Gateway()
    labeller = Labeller(gw) if cfg.capture_judge_alias == cfg.teacher_alias else None
    print_lock = threading.Lock()
    for split in ("test", "val", "train"):  # test first: it needs no teacher labels
        todo = [q for q in questions if q["doc_split"] == split]
        if not todo:
            continue
        env = open_split(split)
        # Retrieval (embedding, BM25, reranker, embedded Qdrant) is CPU-bound and shares one store:
        # serialise it; the slow part, model calls, runs in parallel across questions.
        retrieval_lock = threading.RLock()  # re-entrant: search_per_document calls search
        for name in ("search", "search_per_document"):
            fn = getattr(env.retriever, name)

            def locked(*a, _fn=fn, _lock=retrieval_lock, **kw):
                with _lock:
                    return _fn(*a, **kw)

            setattr(env.retriever, name, locked)
        local = threading.local()

        def capture_one(q: dict, i: int, n: int, _local=local, _env=env) -> None:
            if stop_at and time.time() > stop_at:
                return
            if not hasattr(_local, "agent"):
                _local.llm = CaptureLLM(gw, labeller)
                _local.agent = make_capturing_agent(_local.llm, _env)
            llm, agent = _local.llm, _local.agent
            t0 = time.perf_counter()
            llm.begin(q)
            try:
                agent.run(q["question"], max_rounds=cfg.max_rounds)
            except Exception as exc:  # noqa: BLE001  keep going; the question is retried next run
                with print_lock:
                    print(f"  {q['id']}: FAILED {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                return
            # Round 2 can repeat round 1 exactly (refine found nothing new): store each distinct input once.
            seen: set[str] = set()
            for s in llm.states:
                if s["state_id"] not in seen:
                    seen.add(s["state_id"])
                    append_jsonl(out, s)
            append_jsonl(done_path, {"question_id": q["id"], "states": len(llm.states)})
            verdicts = [(s.get("loop_verdict") or {}).get("sufficient") for s in llm.states]
            with print_lock:
                print(f"  [{i}/{n}] {q['id']} {q['type']:12} rounds={len(llm.states)} "
                      f"loop verdicts={verdicts} {time.perf_counter() - t0:.0f}s", flush=True)

        print(f"\n[{split}] {len(todo)} questions, {args.workers} at a time")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            n = len(todo)
            list(pool.map(lambda iq, _n=n: capture_one(iq[1], iq[0], _n), enumerate(todo, 1)))
        env.close()
        if stop_at and time.time() > stop_at:
            print("time budget reached; the remaining questions are captured next run")
            break
    gw.close()
    print(f"\nStates: {len(read_jsonl(out))} in {out}")


if __name__ == "__main__":
    main()
