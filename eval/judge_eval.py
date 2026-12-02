"""Level 1: every judge on the same human-verified test set, through the gateway.

  J0  qwen2.5:1.5b, zero-shot              alias judge-base
  J1  qwen2.5:1.5b, 4-shot                 alias judge-base (+4 worked examples from train)
  J2  student, unquantised (notebook)      predictions file from the Kaggle notebook
  J3  student, Q8_0 (Ollama)               alias judge         <- the served model (passes parity)
  J4  student, Q4_K_M (Ollama)             alias judge-q4      (4-bit; failed parity)
  J5  qwen3.5:4b, current judge            alias judge-4b
  J6  gpt-oss-120b, teacher                alias analysis

Every call: temperature 0, seed 42, JSON mode (as ResearchPilot sends it), allow_fallback=false,
gateway cache off (so latency is real inference). Outputs are parsed with ResearchPilot's own parser;
an invalid output counts as "insufficient", exactly as the agent treats it. Raw outputs are saved
to results/raw/ and reused on re-runs, so numbers are reproducible and re-runs are free.

Usage:
  python eval/judge_eval.py --judges J0,J1,J4,J5,J6           # J2 needs the notebook's predictions file
  python eval/judge_eval.py --split val --judges J4 --limit 50   # quick look while tuning (never tune on test)
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.gateway import Gateway, GatewayError  # noqa: E402
from rpjudge.io import append_jsonl, read_jsonl, write_csv, write_jsonl  # noqa: E402
from rpjudge.metrics import (  # noqa: E402
    bootstrap_ci,
    false_sufficient_rate,
    fmt_count,
    macro_f1,
    mcnemar_exact,
    percentile,
    source_prf,
)
from rpjudge.rp import LLMOutputError, parse_verdict  # noqa: E402
from rpjudge.teacher import valid_labels  # noqa: E402

JUDGES = {
    "J0": {"name": "qwen2.5:1.5b, zero-shot", "alias": "judge-base"},
    "J1": {"name": "qwen2.5:1.5b, 4-shot", "alias": "judge-base", "shots": 4},
    "J2": {"name": "Student, unquantised (notebook)", "file": "J2_{split}.jsonl"},
    "J3": {"name": "Student, Q8_0 (Ollama, served)", "alias": "judge"},
    "J4": {"name": "Student, Q4_K_M (Ollama)", "alias": "judge-q4"},
    "J5": {"name": "qwen3.5:4b, current judge", "alias": "judge-4b"},
    "J6": {"name": "gpt-oss-120b, teacher", "alias": "TEACHER"},
}
PAIRS = [("J1", "J3", "training vs prompting"), ("J2", "J3", "cost of Q8 quantisation"),
         ("J2", "J4", "cost of Q4 quantisation"), ("J3", "J4", "Q8 vs Q4"),
         ("J3", "J5", "headline: served student vs current 4B judge"), ("J3", "J6", "student vs teacher"),
         ("J0", "J1", "few-shot vs zero-shot")]


def few_shot_examples(cfg, k: int) -> list[dict]:
    """k shortest train examples, half sufficient and half not (deterministic)."""
    train = read_jsonl(cfg.splits_dir / "train.jsonl")
    train.sort(key=lambda x: len(x["messages"][1]["content"]))
    pos = [x for x in train if x["meta"]["gold_sufficient"]][: k // 2]
    neg = [x for x in train if not x["meta"]["gold_sufficient"]][: k - k // 2]
    shots = []
    for x in [v for pair in zip(neg, pos) for v in pair]:
        shots += [x["messages"][1], x["messages"][2]]
    return shots


def run_judge(jid: str, spec: dict, items: list[dict], cfg, gw: Gateway | None, split: str) -> list[dict]:
    raw_dir = cfg.results / "raw"
    if "file" in spec:
        path = cfg.results / "predictions" / spec["file"].format(split=split)
        preds = {r["state_id"]: r for r in read_jsonl(path)}
        if not preds:
            print(f"  {jid}: no predictions at {path} (produced by the Kaggle notebook); skipped")
            return []
        return [preds[x["meta"]["state_id"]] for x in items if x["meta"]["state_id"] in preds]

    alias = cfg.teacher_alias if spec["alias"] == "TEACHER" else spec["alias"]
    effort = cfg.teacher_reasoning_effort if spec["alias"] == "TEACHER" else None
    out = raw_dir / f"{jid}_{split}.jsonl"
    done = {r["state_id"]: r for r in read_jsonl(out)}
    shots = few_shot_examples(cfg, spec["shots"]) if spec.get("shots") else []
    todo = [x for x in items if x["meta"]["state_id"] not in done]
    if todo and gw is not None:
        print(f"  {jid} ({alias}): {len(todo)} calls; warming up the model first")
        try:  # first call can include a model load; keep it out of the latency numbers
            gw.chat(alias, todo[0]["messages"][:2], seed=cfg.seed, max_tokens=512, cache=False,
                    reasoning_effort=effort)
        except GatewayError as exc:
            print(f"  warm-up failed: {exc}")
    for i, x in enumerate(todo, 1):
        msgs = [x["messages"][0], *shots, x["messages"][1]]
        rec = {"state_id": x["meta"]["state_id"], "judge": jid, "alias": alias}
        try:
            c = gw.chat(alias, msgs, temperature=0.0, seed=cfg.seed, max_tokens=512, cache=False,
                        reasoning_effort=effort)
            rec.update(output=c.content, latency_ms=c.latency_ms, prompt_tokens=c.prompt_tokens,
                       completion_tokens=c.completion_tokens, model_id=c.model_id, provider_model=c.provider_model)
        except GatewayError as exc:
            rec.update(output="", error=str(exc)[:300])
        append_jsonl(out, rec)
        done[rec["state_id"]] = rec
        if i % 25 == 0:
            print(f"    {i}/{len(todo)}")
    return [done[x["meta"]["state_id"]] for x in items if x["meta"]["state_id"] in done]


def score(items: list[dict], preds: list[dict]) -> list[dict]:
    by_id = {x["meta"]["state_id"]: x for x in items}
    rows = []
    for p in preds:
        x = by_id[p["state_id"]]
        allowed = valid_labels(x["messages"][:2])
        try:
            v = parse_verdict(p.get("output") or "")
            valid, suff, srcs = True, v.sufficient, [s for s in v.relevant_source_ids if s in allowed]
        except LLMOutputError:
            valid, suff, srcs = False, False, []  # ResearchPilot: invalid verdict == insufficient
        gold = x["meta"]["gold_sufficient"]
        rows.append({"state_id": p["state_id"], "valid": valid, "pred": suff, "gold": gold, "correct": suff == gold,
                     "pred_sources": srcs, "gold_sources": x["meta"]["gold_source_ids"],
                     "latency_ms": p.get("latency_ms"), "completion_tokens": p.get("completion_tokens"),
                     "qtype": x["meta"]["qtype"], "variant": x["meta"]["variant"], "error": p.get("error"),
                     "output": p.get("output", "")})
    return rows


def _f3(x: float) -> str:
    return "-" if x != x else f"{x:.3f}"  # NaN (no predicted or no gold source IDs) -> "-"


def summarise(jid: str, rows: list[dict]) -> dict:
    n = len(rows)
    gold, pred = [r["gold"] for r in rows], [r["pred"] for r in rows]
    acc, alo, ahi = bootstrap_ci([float(r["correct"]) for r in rows])
    negs = [float(r["pred"]) for r in rows if not r["gold"]]
    _, flo, fhi = bootstrap_ci(negs)
    src = source_prf([r["gold_sources"] for r in rows], [r["pred_sources"] for r in rows])
    lats = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    toks = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    return {
        "judge": jid, "name": JUDGES[jid]["name"], "n": n,
        "accuracy": fmt_count(sum(r["correct"] for r in rows), n), "accuracy_ci95": f"[{alo:.3f}, {ahi:.3f}]",
        "accuracy_value": acc,
        "macro_f1": f"{macro_f1(gold, pred):.3f}",
        "false_sufficient": fmt_count(sum(r["pred"] for r in rows if not r["gold"]), len(negs)),
        "false_sufficient_value": false_sufficient_rate(gold, pred), "false_sufficient_ci95": f"[{flo:.3f}, {fhi:.3f}]",
        "schema_valid": fmt_count(sum(r["valid"] for r in rows), n),
        "source_p": _f3(src["precision"]), "source_r": _f3(src["recall"]), "source_f1": _f3(src["f1"]),
        "p50_latency_s": f"{percentile(lats, .5) / 1000:.1f} s" if lats else "n/a",
        "p90_latency_s": f"{percentile(lats, .9) / 1000:.1f} s" if lats else "n/a",
        "mean_output_tokens": f"{statistics.fmean(toks):.0f}" if toks else "n/a",
        "errors": sum(1 for r in rows if r["error"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judges", default="J0,J1,J2,J3,J4,J5,J6")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--focus", default="J3", help="judge whose mistakes are exported for error analysis")
    args = ap.parse_args()
    cfg = get_config()
    items = read_jsonl(cfg.splits_dir / f"{args.split}.jsonl")
    if not items:
        sys.exit(f"No {args.split} split at {cfg.splits_dir}; run scripts/s09_build_splits.py")
    if args.split == "test" and any(x["meta"]["label_source"] not in ("human", "span") for x in items):
        print("WARNING: some test labels are neither span-verified nor human; these results are not reportable")
    if args.limit:
        items = items[: args.limit]
    judges = [j.strip().upper() for j in args.judges.split(",") if j.strip()]
    needs_gw = any("alias" in JUDGES[j] for j in judges)
    gw = Gateway() if needs_gw else None

    scored: dict[str, list[dict]] = {}
    for j in judges:
        print(f"{j}: {JUDGES[j]['name']}")
        preds = run_judge(j, JUDGES[j], items, cfg, gw, args.split)
        if preds:
            scored[j] = score(items, preds)
    if gw:
        gw.close()

    res = cfg.results
    summary = [summarise(j, rows) for j, rows in scored.items()]
    cols = ["judge", "name", "n", "accuracy", "accuracy_ci95", "macro_f1", "false_sufficient", "false_sufficient_ci95",
            "schema_valid", "source_p", "source_r", "source_f1", "p50_latency_s", "p90_latency_s",
            "mean_output_tokens", "errors"]
    write_csv(res / f"level1_{args.split}.csv", summary, cols)

    pair_rows = []
    for a, b, why in PAIRS:
        if a in scored and b in scored:
            ca = {r["state_id"]: r["correct"] for r in scored[a]}
            cb = {r["state_id"]: r["correct"] for r in scored[b]}
            common = sorted(set(ca) & set(cb))
            m = mcnemar_exact([ca[i] for i in common], [cb[i] for i in common])
            pair_rows.append({"a": a, "b": b, "question": why, "n": len(common), "a_right_b_wrong": m["a_only"],
                              "b_right_a_wrong": m["b_only"], "p_value": f"{m['p_value']:.4f}"})
    write_csv(res / f"level1_{args.split}_mcnemar.csv", pair_rows,
              ["a", "b", "question", "n", "a_right_b_wrong", "b_right_a_wrong", "p_value"])

    breakdown = []
    for j, rows in scored.items():
        for field in ("qtype", "variant"):
            groups = defaultdict(list)
            for r in rows:
                groups[r[field]].append(r)
            for g, rs in sorted(groups.items()):
                negs = [r for r in rs if not r["gold"]]
                breakdown.append({"judge": j, "by": field, "group": g, "n": len(rs),
                                  "accuracy": fmt_count(sum(r["correct"] for r in rs), len(rs)),
                                  "false_sufficient": fmt_count(sum(r["pred"] for r in negs), len(negs))})
    write_csv(res / f"level1_{args.split}_breakdown.csv", breakdown,
              ["judge", "by", "group", "n", "accuracy", "false_sufficient"])

    if args.focus in scored:
        by_id = {x["meta"]["state_id"]: x for x in items}
        errs = [{**{k: r[k] for k in ("state_id", "qtype", "variant", "gold", "pred", "valid", "pred_sources",
                                       "gold_sources", "output")},
                 "question": by_id[r["state_id"]]["messages"][1]["content"].split("\n", 1)[0],
                 "evidence": by_id[r["state_id"]]["messages"][1]["content"], "failure_mode": ""}
                for r in scored[args.focus] if not r["correct"]]
        errs.sort(key=lambda e: (e["gold"] is True, e["variant"]))  # false-sufficient first
        write_jsonl(res / f"{args.focus}_{args.split}_errors.jsonl", errs)

    md = [f"# Level 1: judges on the {args.split} set", "",
          "Accuracy and false-sufficient rate with 95% bootstrap CIs. Invalid JSON counts as 'insufficient'.", "",
          "| ID | Judge | Accuracy | 95% CI | Macro-F1 | False-sufficient | Schema valid | Source P/R/F1 | "
          "p50 latency | Output tokens | Failed calls |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        md.append(f"| {s['judge']} | {s['name']} | {s['accuracy']} | {s['accuracy_ci95']} | {s['macro_f1']} | "
                  f"{s['false_sufficient']} | {s['schema_valid']} | {s['source_p']}/{s['source_r']}/{s['source_f1']} | "
                  f"{s['p50_latency_s']} | {s['mean_output_tokens']} | {s['errors']} |")
    if pair_rows:
        md += ["", "## Paired comparisons (exact McNemar)", "", "| A | B | Question | n | A right, B wrong | "
               "B right, A wrong | p |", "|---|---|---|---|---|---|---|"]
        md += [f"| {p['a']} | {p['b']} | {p['question']} | {p['n']} | {p['a_right_b_wrong']} | {p['b_right_a_wrong']} | "
               f"{p['p_value']} |" for p in pair_rows]
        md += ["", "p > 0.05 means the data can't distinguish the two judges; say so in the write-up."]
    failed = [s["judge"] for s in summary if s["errors"]]
    if failed:
        md += ["", f"**WARNING: {', '.join(failed)} had failed calls, scored as 'insufficient'. Fix the cause (model "
               f"missing? timeouts?), delete results/raw/<judge>_{args.split}.jsonl and rerun before reporting.**"]
    (res / f"level1_{args.split}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved tables to {res} (CSV + markdown); {args.focus} mistakes in {args.focus}_{args.split}_errors.jsonl")


if __name__ == "__main__":
    main()
