"""Judge latency on THIS machine (CPU): the trained 1.5B (rp-judge:q8) vs the 4B it replaces (qwen3.5:4b).

Calls Ollama directly (no gateway queueing) with the exact messages ResearchPilot's evaluate step sends, on N test
states chosen with a fixed seed. Each state carries new evidence, so prompt caching helps only with the shared
system prompt, as in real use. Each model runs as one block after a warm-up call, so the timings measure the model,
not reloads between models. Ollama's own timers split each call into reading the prompt and writing the verdict.

  python eval/laptop_latency.py --n 30        -> results/laptop_latency.md + .csv
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import read_jsonl, write_csv  # noqa: E402

MODELS = [("rp-judge:q8", "trained 1.5B judge, Q8 (served as `judge`)"),
          ("qwen3.5:4b", "qwen3.5:4b, the judge it replaces")]


def call(model: str, messages: list[dict]) -> dict:
    body = {"model": model, "messages": messages, "stream": False, "format": "json", "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096}}
    if model.startswith("qwen3"):
        body["think"] = False  # as the gateway sends it
    t0 = time.time()
    r = httpx.post("http://127.0.0.1:11434/api/chat", json=body, timeout=900).json()
    return {"wall_s": time.time() - t0, "total_s": r.get("total_duration", 0) / 1e9,
            "load_s": r.get("load_duration", 0) / 1e9, "prompt_tokens": r.get("prompt_eval_count", 0),
            "prompt_s": r.get("prompt_eval_duration", 0) / 1e9, "output_tokens": r.get("eval_count", 0),
            "gen_s": r.get("eval_duration", 0) / 1e9}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--rerun", default="", help="re-measure only this model and replace its rows in the CSV "
                    "(e.g. after other work on the machine disturbed its block)")
    args = ap.parse_args()
    cfg = get_config()
    items = read_jsonl(cfg.splits_dir / "test.jsonl")
    random.Random(7).shuffle(items)
    items = items[: args.n]
    rows = []
    if args.rerun:
        import csv
        with open(cfg.results / "laptop_latency.csv", encoding="utf-8") as fh:
            rows = [{k: (v if k in ("model", "state_id") else float(v)) for k, v in r.items()}
                    for r in csv.DictReader(fh) if r["model"] != args.rerun]
    for model, _ in MODELS:
        if args.rerun and model != args.rerun:
            continue
        print(f"{model}: warm-up", flush=True)
        call(model, items[-1]["messages"][:2])
        for i, x in enumerate(items, 1):
            m = call(model, x["messages"][:2])
            rows.append({"model": model, "state_id": x["meta"]["state_id"], **{k: round(v, 3) for k, v in m.items()}})
            if i % 5 == 0:
                print(f"  {i}/{len(items)}  last {m['total_s']:.1f} s", flush=True)
    write_csv(cfg.results / "laptop_latency.csv", rows)

    def med(model: str, key: str) -> float:
        return statistics.median(r[key] for r in rows if r["model"] == model)

    lines = [f"# Judge latency on this laptop (CPU), n = {len(items)} test states", "",
             "Medians per call. Direct Ollama calls, same messages as ResearchPilot's evaluate step.", "",
             "| Model | Total | Reading the prompt | Writing the verdict | Prompt tokens | Output tokens |",
             "|---|---|---|---|---|---|"]
    for model, name in MODELS:
        lines.append(f"| {name} | {med(model, 'total_s'):.1f} s | {med(model, 'prompt_s'):.1f} s | "
                     f"{med(model, 'gen_s'):.1f} s | {med(model, 'prompt_tokens'):.0f} | {med(model, 'output_tokens'):.0f} |")
    a, b = med(MODELS[0][0], "total_s"), med(MODELS[1][0], "total_s")
    lines += ["", f"Speed-up of the trained judge: {b / a:.1f}x per evaluate call (median)."]
    (cfg.results / "laptop_latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
