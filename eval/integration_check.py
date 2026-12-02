"""End-to-end integration check: ResearchPilot -> LLMOps gateway -> judge.

Runs ResearchPilot's own evaluation harness (system F: agentic + hybrid + rerank) on a few gold questions
with EVALUATE_MODEL set to the chosen alias, then reads the gateway's request records for that time
window and reports which backend model actually served each alias, with latency and fallbacks.
This is the real production path: nothing is mocked.

Usage (gateway and Ollama running):
  python eval/integration_check.py --evaluate-model judge --limit 3
  python eval/integration_check.py --evaluate-model judge-base --limit 3     # untrained 1.5B, for contrast
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402


def admin_key(gw_dir: Path) -> str:
    for line in (gw_dir / ".env").read_text().splitlines():
        if line.startswith("LLMOPS_ADMIN_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("LLMOPS_ADMIN_API_KEY not found in the gateway's .env")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evaluate-model", default="judge")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--system", default="F")
    args = ap.parse_args()
    cfg = get_config()
    rp = cfg.researchpilot_dir
    gw_dir = rp.parent / "llmops-platform"
    base = cfg.gateway_url.rsplit("/v1", 1)[0]
    h = {"Authorization": f"Bearer {admin_key(gw_dir)}"}
    if httpx.get(f"{base}/health", timeout=5).status_code != 200:
        sys.exit("gateway not running")

    started = datetime.now(UTC)
    env = {**os.environ, "EVALUATE_MODEL": args.evaluate_model, "PYTHONIOENCODING": "utf-8",
           "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    label = f"integration-{args.evaluate_model}"
    cmd = [str(rp / ".venv" / "Scripts" / "python.exe"), "-m", "evaluation.run_evaluation", "--corpus", "data/papers_gold",
           "--systems", args.system, "--split", "test", "--limit", str(args.limit), "--no-cache", "--label", label]
    print("ResearchPilot:", " ".join(cmd[1:]), f"(EVALUATE_MODEL={args.evaluate_model})", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=rp, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("\n".join(line for line in proc.stdout.splitlines() if not line.startswith(("  indexed", "  cached"))))
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
        sys.exit(f"ResearchPilot run failed (exit {proc.returncode})")
    wall = time.time() - t0

    recs = httpx.get(f"{base}/admin/requests", params={"limit": 500}, headers=h, timeout=30).json()
    recs = [r for r in recs if r["created_at"] and datetime.fromisoformat(r["created_at"]) >= started]
    by = defaultdict(list)
    for r in recs:
        by[(r["resolved_alias"], r["model_id"], r["status"])].append(r)
    print(f"\nGateway records for this run ({len(recs)} calls, {wall / 60:.1f} min wall time):")
    print(f"  {'alias':12} {'served by':28} {'status':8} {'calls':>5} {'p50 latency':>12} {'fallbacks':>9}")
    for (alias, model, status), rs in sorted(by.items(), key=lambda kv: str(kv[0])):
        lat = statistics.median(r["latency_ms"] for r in rs if r["latency_ms"] is not None) / 1000
        fallbacks = sum(r["fallback_used"] for r in rs)
        print(f"  {alias or '-':12} {model or '-':28} {status:8} {len(rs):5} {lat:10.1f} s {fallbacks:9}")
    runs = sorted((rp / "evaluation" / "results").glob(f"*-{label}"))
    if runs:
        summary = json.loads((runs[-1] / "summary.json").read_text(encoding="utf-8"))
        print(f"\nResearchPilot results: {runs[-1]}")
        print(f"  evaluate_model recorded by ResearchPilot: {summary.get('evaluate_model')}")
        for k, v in summary["systems"][args.system].items():
            if k in ("latency_ms", "evaluate_ms", "evaluate_calls", "evaluate_malformed", "rounds", "llm_calls",
                     "citation_precision", "correct_abstention", "false_refusal", "recall_at_5"):
                print(f"  {k:20} mean {v['mean']:.2f}  median {v['median']:.2f}  (n={v['n']})")
    judge_calls = [r for r in recs if r["resolved_alias"] == args.evaluate_model]
    ok = bool(judge_calls) and all(r["status"] == "success" for r in judge_calls)
    print(f"\n{'PASS' if ok else 'FAIL'}: {len(judge_calls)} evaluate calls went through alias '{args.evaluate_model}'.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
