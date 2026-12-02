"""Which backend model served each alias in the last N minutes, from the gateway's own request records.

Use it while someone works in ResearchPilot's UI, to confirm the evaluate step really goes through the
`judge` alias to rp-judge (and does not fall back to the 4B):

  python eval/gateway_records.py --minutes 15
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=15)
    args = ap.parse_args()
    cfg = get_config()
    gw_dir = cfg.researchpilot_dir.parent / "llmops-platform"
    key = next(line.split("=", 1)[1].strip() for line in (gw_dir / ".env").read_text().splitlines()
               if line.startswith("LLMOPS_ADMIN_API_KEY="))
    base = cfg.gateway_url.rsplit("/v1", 1)[0]
    since = datetime.now(UTC) - timedelta(minutes=args.minutes)
    recs = httpx.get(f"{base}/admin/requests", params={"limit": 500},
                     headers={"Authorization": f"Bearer {key}"}, timeout=30).json()
    recs = [r for r in recs if r["created_at"] and datetime.fromisoformat(r["created_at"]) >= since]
    by = defaultdict(list)
    for r in recs:
        by[(r["resolved_alias"], r["model_id"], r["status"])].append(r)
    print(f"Gateway calls in the last {args.minutes:g} min: {len(recs)}")
    print(f"  {'alias':12} {'served by':30} {'status':8} {'calls':>5} {'p50 latency':>12} {'fallbacks':>9}")
    for (alias, model, status), rs in sorted(by.items(), key=lambda kv: str(kv[0])):
        lats = [r["latency_ms"] for r in rs if r["latency_ms"] is not None]
        lat = statistics.median(lats) / 1000 if lats else float("nan")
        print(f"  {alias or '-':12} {model or '-':30} {status:8} {len(rs):5} {lat:10.1f} s "
              f"{sum(bool(r['fallback_used']) for r in rs):9}")


if __name__ == "__main__":
    main()
