"""Level 2: the judge inside ResearchPilot. Compares two runs of ResearchPilot's evaluation harness
that differ ONLY in EVALUATE_MODEL (system F, same questions, same answer model).

Produce the two runs in the ResearchPilot repo (gateway running, see README):
  $env:EVALUATE_MODEL="judge-4b"; python -m evaluation.run_evaluation --systems F --split test --judge --label F-4b-judge
  $env:EVALUATE_MODEL="judge";    python -m evaluation.run_evaluation --systems F --split test --judge --label F-judge

Then:
  python eval/level2_compare.py --baseline <RP>/evaluation/results/<stamp>-F-4b-judge \
                                --candidate <RP>/evaluation/results/<stamp>-F-judge
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import read_jsonl  # noqa: E402
from rpjudge.metrics import bootstrap_ci, mcnemar_exact  # noqa: E402


def load(run_dir: Path, system: str) -> tuple[dict, dict]:
    rows = {r["id"]: r for r in read_jsonl(run_dir / "per_question.jsonl") if r["system"] == system}
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if not rows:
        sys.exit(f"No system {system} rows in {run_dir}")
    return rows, summary


def mean_ci(vals: list[float], pct: bool = True) -> str:
    if not vals:
        return "-"
    m, lo, hi = bootstrap_ci(vals)
    return f"{100 * m:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]" if pct else f"{m:.2f} [{lo:.2f}-{hi:.2f}]"


def row(name: str, rows: dict, ids: list[str]) -> list[str]:
    m = [rows[i]["metrics"] for i in ids]
    correct = [float(x["correctness"] >= 1.0) for x in m if "correctness" in x]
    lat = [x["latency_ms"] / 1000 for x in m]
    ev = [x["evaluate_ms"] / 1000 for x in m if "evaluate_ms" in x]
    return [name,
            f"{int(sum(correct))}/{len(correct)} ({mean_ci(correct)})" if correct else "- (run with --judge)",
            mean_ci([x["citation_precision"] for x in m if "citation_precision" in x]),
            mean_ci([x["correct_abstention"] for x in m if "correct_abstention" in x]),
            mean_ci([x["false_refusal"] for x in m if "false_refusal" in x]),
            f"{statistics.fmean(x['rounds'] for x in m):.2f}",
            f"{statistics.fmean(x['llm_calls'] for x in m):.2f}",
            f"{statistics.median(lat):.0f} s",
            f"{statistics.median(ev):.0f} s" if ev else "-",
            str(sum(int(x.get("evaluate_malformed", 0)) for x in m))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--system", default="F")
    args = ap.parse_args()
    base, bsum = load(args.baseline, args.system)
    cand, csum = load(args.candidate, args.system)
    ids = sorted(set(base) & set(cand))
    if len(ids) < len(base) or len(ids) < len(cand):
        print(f"note: comparing the {len(ids)} questions present in both runs")
    for k in ("llm_model", "split", "top_k", "max_rounds"):
        if bsum.get(k) != csum.get(k):
            print(f"WARNING: runs differ in {k}: {bsum.get(k)} vs {csum.get(k)} (only EVALUATE_MODEL should differ)")

    header = ["Variant", "Answer correct", "Citation precision", "Correct abstention", "False refusal",
              "Rounds / question", "LLM calls", "Median latency / question", "Median evaluate time", "Malformed verdicts"]
    lines = [f"# Level 2: system {args.system} with two judges ({len(ids)} questions, split {bsum.get('split')})", "",
             f"Answer model `{bsum.get('llm_model')}`; only `EVALUATE_MODEL` differs "
             f"(`{bsum.get('evaluate_model')}` vs `{csum.get('evaluate_model')}`).", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header),
             "| " + " | ".join(row(f"{args.system}, {bsum.get('evaluate_model')} judge", base, ids)) + " |",
             "| " + " | ".join(row(f"{args.system}-judge, {csum.get('evaluate_model')}", cand, ids)) + " |", ""]
    paired = [i for i in ids if "correctness" in base[i]["metrics"] and "correctness" in cand[i]["metrics"]]
    if paired:
        m = mcnemar_exact([base[i]["metrics"]["correctness"] >= 1 for i in paired],
                          [cand[i]["metrics"]["correctness"] >= 1 for i in paired])
        lines += [f"Paired answer correctness (exact McNemar, n={len(paired)}): baseline-only correct {m['a_only']}, "
                  f"candidate-only correct {m['b_only']}, p = {m['p_value']:.3f}.", ""]
    dl = [cand[i]["metrics"]["latency_ms"] / 1000 - base[i]["metrics"]["latency_ms"] / 1000 for i in ids]
    mean_d, lo, hi = bootstrap_ci(dl)
    lines += [f"Latency change per question (candidate - baseline): mean {mean_d:+.0f} s, 95% CI [{lo:+.0f}, {hi:+.0f}] s.",
              "", "Answer correctness comes from ResearchPilot's LLM judge (`--judge`): spot-check ~20 by hand."]
    out = get_config().results / f"level2_{args.system}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
