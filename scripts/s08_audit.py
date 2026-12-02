"""Step 8: audit the teacher against independent labels, and produce the test gold labels.

  spans    span-verified labels for EVERY state (rpjudge/spans.py) -> data/labels/span_labels.jsonl.
           These are the test gold labels, and the reference the teacher is audited against on train/val.
  sample   draw a stratified random sample of 150 TRAIN states (by variant x question type)
  label    label states yourself in the terminal. The teacher's answer is NEVER shown.
             --set audit   the 150-state sample (agreement check, before training)
             --set test    every test state (these human labels are the test gold)
  report   agreement and Cohen's kappa of the teacher against each reference (span labels on train/val,
           blind labels if any), confusion table, source-ID overlap, and disagreement CSVs to categorise
           teacher errors for the write-up

Gate: if kappa < ~0.8 on the audit set, improve the teacher prompt/effort and relabel before training.

Usage:
  python scripts/s08_audit.py spans
  python scripts/s08_audit.py sample --n 150
  python scripts/s08_audit.py label --set audit
  python scripts/s08_audit.py label --set test
  python scripts/s08_audit.py report
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import append_jsonl, read_csv, read_jsonl, write_csv, write_jsonl  # noqa: E402
from rpjudge.metrics import cohens_kappa, source_prf  # noqa: E402
from rpjudge.spans import span_verdict  # noqa: E402
from rpjudge.teacher import label_key  # noqa: E402
from scripts.s04_capture_states import load_questions  # noqa: E402


def _labels(cfg) -> dict:
    return {r["label_key"]: r for r in read_jsonl(cfg.data / "labels" / "teacher_labels.jsonl")}


def _teacher(cfg, labels, s) -> dict | None:
    rec = labels.get(label_key(s["messages"], cfg.teacher_alias, cfg.teacher_reasoning_effort, cfg.prompt_version))
    return rec["verdict"] if rec and rec["valid"] else None


def _dropped(cfg) -> set[str]:
    return {r["state_id"] for r in read_csv(cfg.data / "labels" / "review_decisions.csv")
            if r.get("decision", "").strip() == "perturbation_failed"}


def cmd_spans(cfg, args) -> None:
    questions = {q["id"]: q for q in load_questions(cfg)}
    rows, missing = {}, 0
    for s in read_jsonl(cfg.data / "states" / "states.jsonl"):
        v = span_verdict(s, questions[s["question_id"]])
        if v is None:
            missing += 1
            continue
        rows[s["state_id"]] = {"state_id": s["state_id"], "doc_split": s["doc_split"], "variant": s["variant"], **v}
    write_jsonl(cfg.data / "labels" / "span_labels.jsonl", rows.values())
    by = Counter((r["doc_split"], r["sufficient"]) for r in rows.values())
    print(f"{len(rows)} span labels ({missing} states whose question has no spans)")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5} sufficient {by[(sp, True)]:5}  insufficient {by[(sp, False)]:5}")


def cmd_sample(cfg, args) -> None:
    labels = _labels(cfg)
    pool = [s for s in read_jsonl(cfg.data / "states" / "states.jsonl")
            if s["doc_split"] == "train" and _teacher(cfg, labels, s) is not None]
    strata = defaultdict(list)
    for s in pool:
        strata[(s["variant"], s["qtype"])].append(s)
    rng = random.Random(f"{cfg.seed}-audit")
    picked = []
    for key in sorted(strata):  # proportional allocation, at least one per stratum
        items = strata[key]
        k = max(1, round(args.n * len(items) / len(pool)))
        picked += rng.sample(items, min(k, len(items)))
    rng.shuffle(picked)
    picked = picked[: args.n]
    out = cfg.data / "audit" / "sample.jsonl"
    write_jsonl(out, [{"state_id": s["state_id"], "variant": s["variant"], "qtype": s["qtype"]} for s in picked])
    print(f"{len(picked)} states sampled from {len(pool)} -> {out}")
    print(dict(Counter(s["variant"] for s in picked)))


def _show(s: dict, i: int, n: int) -> None:
    user = s["messages"][-1]["content"]
    print("\n" + "=" * 100)
    print(f"[{i}/{n}]  state {s['state_id']}")
    print("=" * 100)
    print(user)
    print("-" * 100)
    print(f"QUESTION: {s['question']}")


def _ask(prompt: str, valid=None) -> str:
    while True:
        ans = input(prompt).strip()
        if valid is None or ans.lower() in valid:
            return ans


def cmd_label(cfg, args) -> None:
    states = {s["state_id"]: s for s in read_jsonl(cfg.data / "states" / "states.jsonl")}
    out = cfg.data / "audit" / f"human_{args.set}.jsonl"
    done = {r["state_id"] for r in read_jsonl(out)}
    if args.set == "audit":
        ids = [r["state_id"] for r in read_jsonl(cfg.data / "audit" / "sample.jsonl")]
        if not ids:
            sys.exit("Run `s08_audit.py sample` first")
    else:
        dropped = _dropped(cfg)
        ids = sorted(sid for sid, s in states.items() if s["doc_split"] == "test" and sid not in dropped)
    todo = [i for i in ids if i not in done]
    print(f"{len(done)} done, {len(todo)} to go. Judge ONLY from the evidence shown.")
    print("Answer y = sufficient (every part of the question answerable from the evidence), n = not, "
          "s = skip, q = quit.")
    for k, sid in enumerate(todo, 1):
        s = states[sid]
        _show(s, k, len(todo))
        ans = _ask("Sufficient? [y/n/s/q] ", {"y", "n", "s", "q"}).lower()
        if ans == "q":
            break
        if ans == "s":
            continue
        labels_present = set(re.findall(r"^\[(S\d+)\] \(", s["messages"][-1]["content"], flags=re.M))
        while True:
            src = _ask("Relevant source IDs (e.g. S1,S3; blank = none): ").upper().replace(" ", "")
            ids_ = [x for x in src.split(",") if x]
            bad = [x for x in ids_ if x not in labels_present]
            if not bad:
                break
            print(f"  not in the evidence: {bad}")
        missing = "" if ans == "y" else _ask("Missing information (short, optional): ")
        append_jsonl(out, {"state_id": sid, "sufficient": ans == "y", "relevant_source_ids": ids_,
                           "missing_information": [m.strip() for m in missing.split(";") if m.strip()],
                           "labelled_at": datetime.now(UTC).isoformat(timespec="seconds"),
                           "set": args.set})
    print(f"Saved to {out}")


def cmd_report(cfg, args) -> None:
    labels = _labels(cfg)
    states = {s["state_id"]: s for s in read_jsonl(cfg.data / "states" / "states.jsonl")}
    report = {}
    lines = ["# Teacher agreement with independent labels", ""]
    span = [r for r in read_jsonl(cfg.data / "labels" / "span_labels.jsonl") if r["doc_split"] in ("train", "val")]
    for set_name in ("span-train-val", "audit", "test"):
        human = span if set_name == "span-train-val" else read_jsonl(cfg.data / "audit" / f"human_{set_name}.jsonl")
        pairs = [(h, _teacher(cfg, labels, states[h["state_id"]]), states[h["state_id"]]) for h in human
                 if h["state_id"] in states]
        pairs = [p for p in pairs if p[1] is not None]
        if not pairs:
            continue
        hs = [p[0]["sufficient"] for p in pairs]
        ts = [p[1]["sufficient"] for p in pairs]
        agree = sum(a == b for a, b in zip(hs, ts))
        kappa = cohens_kappa(hs, ts)
        conf = Counter((("R:suff" if h else "R:insuff"), ("T:suff" if t else "T:insuff")) for h, t in zip(hs, ts))
        src = source_prf([p[0]["relevant_source_ids"] for p in pairs], [p[1]["relevant_source_ids"] for p in pairs])
        by_var = defaultdict(lambda: [0, 0])
        for (h, t, s) in pairs:
            by_var[s["variant"]][0] += h["sufficient"] == t["sufficient"]
            by_var[s["variant"]][1] += 1
        report[set_name] = {"n": len(pairs), "agreement": agree / len(pairs), "kappa": kappa,
                            "human_sufficient_rate": sum(hs) / len(hs), "teacher_sufficient_rate": sum(ts) / len(ts),
                            "confusion": {f"{a}/{b}": n for (a, b), n in conf.items()},
                            "source_ids_teacher_vs_human": src,
                            "agreement_by_variant": {k: v[0] / v[1] for k, v in by_var.items()}}
        lines += [f"## {set_name} set", "",
                  f"- Items: {len(pairs)}",
                  f"- Agreement on `sufficient`: {agree}/{len(pairs)} ({100 * agree / len(pairs):.1f}%)",
                  ("- Cohen's kappa: undefined (only one class was used; label a sample with both classes)"
                   if kappa != kappa else f"- Cohen's kappa: {kappa:.3f}" + (
                       "" if kappa >= 0.8 or set_name != "audit"
                       else "  **below 0.8: fix the teacher prompt before training**")),
                  f"- Reference 'sufficient' rate {sum(hs) / len(hs):.1%}, teacher {sum(ts) / len(ts):.1%}",
                  f"- Source IDs (teacher vs reference): precision {src['precision']:.2f}, recall {src['recall']:.2f}",
                  "", "| | teacher sufficient | teacher insufficient |", "|---|---|---|",
                  f"| reference sufficient | {conf[('R:suff', 'T:suff')]} | {conf[('R:suff', 'T:insuff')]} |",
                  f"| reference insufficient | {conf[('R:insuff', 'T:suff')]} | {conf[('R:insuff', 'T:insuff')]} |", ""]
        if set_name in ("audit", "span-train-val"):
            csv_path = cfg.data / "audit" / ("disagreements.csv" if set_name == "audit" else "span_disagreements.csv")
            prev = {r["state_id"]: r for r in read_csv(csv_path)}
            rows = [{"state_id": h["state_id"], "variant": s["variant"], "qtype": s["qtype"], "question": s["question"],
                     "reference_sufficient": h["sufficient"], "teacher_sufficient": t["sufficient"],
                     "teacher_missing": "; ".join(t["missing_information"]),
                     "error_category": prev.get(h["state_id"], {}).get("error_category", "")}
                    for h, t, s in pairs if h["sufficient"] != t["sufficient"]]
            write_csv(csv_path, rows,
                      ["state_id", "variant", "qtype", "question", "reference_sufficient", "teacher_sufficient",
                       "teacher_missing", "error_category"])
            cats = Counter(r["error_category"] for r in rows if r["error_category"])
            if cats:
                report[set_name]["error_categories"] = dict(cats)
                lines += ["Teacher error categories (from disagreements.csv):", ""]
                lines += [f"- {c}: {n}" for c, n in cats.most_common()] + [""]
            else:
                lines += [f"{len(rows)} disagreements written to {csv_path.name}: fill `error_category`.", ""]
    if not report:
        sys.exit("No reference labels yet. Run `s08_audit.py spans` (and/or `label --set audit`) first.")
    (cfg.data / "audit" / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (cfg.data / "audit" / "agreement_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=150)
    p = sub.add_parser("label")
    p.add_argument("--set", choices=["audit", "test"], default="audit")
    sub.add_parser("report")
    sub.add_parser("spans")
    args = ap.parse_args()
    cfg = get_config()
    {"sample": cmd_sample, "label": cmd_label, "report": cmd_report, "spans": cmd_spans}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
