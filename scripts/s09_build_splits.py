"""Step 9: freeze judge-data-v1 (train / val / test JSONL in chat format + DATASET_CARD.md).

Label source per split:
  train, val   teacher label, with your review decisions applied (step 7)
  test         span-verified label (step 8 `spans`), or a blind label (`label --set test`) where one exists

Then each split is balanced so "sufficient" is 40-60% (majority class downsampled, seeded) and
capped at the target size. Leakage checks: no document and no question may appear in two splits.

Usage:
  python scripts/s09_build_splits.py [--train 2200 --val 300 --test 300] [--tokenizer Qwen/Qwen2.5-1.5B-Instruct]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import read_csv, read_jsonl, write_jsonl  # noqa: E402
from rpjudge.metrics import percentile  # noqa: E402
from rpjudge.rp import verdict_json  # noqa: E402
from rpjudge.teacher import label_key  # noqa: E402


def balance(items: list[dict], target: int, rng: random.Random, lo: float = 0.4, hi: float = 0.6) -> list[dict]:
    pos = [x for x in items if x["meta"]["gold_sufficient"]]
    neg = [x for x in items if not x["meta"]["gold_sufficient"]]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n = min(target, len(items))
    # Aim for 50/50; if one class is short, fill with the other...
    want_pos = min(len(pos), n // 2)
    want_neg = min(len(neg), n - want_pos)
    want_pos = min(len(pos), n - want_neg)
    # ...but never let the positive share leave [lo, hi]: trim the majority class instead.
    if want_pos + want_neg and want_pos / (want_pos + want_neg) > hi:
        want_pos = int(hi / (1 - hi) * want_neg)
    elif want_pos + want_neg and want_pos / (want_pos + want_neg) < lo:
        want_neg = int((1 - lo) / lo * want_pos)
    out = pos[:want_pos] + neg[:want_neg]
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=2200)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--tokenizer", default="", help="HF tokenizer for sequence-length stats (downloads ~10 MB)")
    ap.add_argument("--allow-unverified-test", action="store_true",
                    help="DEV ONLY: use teacher labels for unlabelled test items (never for reported results)")
    args = ap.parse_args()
    cfg = get_config()
    # one row per distinct judge input (identical round-1/round-2 evidence would otherwise count twice)
    first: dict[str, dict] = {}
    for s in read_jsonl(cfg.data / "states" / "states.jsonl"):
        first.setdefault(s["state_id"], s)
    states = list(first.values())
    labels = {r["label_key"]: r for r in read_jsonl(cfg.data / "labels" / "teacher_labels.jsonl")}
    decisions = {r["state_id"]: r for r in read_csv(cfg.data / "labels" / "review_decisions.csv")}
    human_test = {r["state_id"]: r for r in read_jsonl(cfg.data / "audit" / "human_test.jsonl")}
    span_test = {r["state_id"]: r for r in read_jsonl(cfg.data / "labels" / "span_labels.jsonl")
                 if r["doc_split"] == "test"}

    # ---- leakage checks
    doc_split: dict[str, set] = {}
    q_split: dict[str, set] = {}
    for s in states:
        q_split.setdefault(s["question_id"], set()).add(s["doc_split"])
        for c in s["chunks"]:
            doc_split.setdefault(c["document_id"], set()).add(s["doc_split"])
    leaks = {d: sp for d, sp in doc_split.items() if len(sp) > 1}
    qleaks = {q: sp for q, sp in q_split.items() if len(sp) > 1}
    if leaks or qleaks:
        sys.exit(f"LEAKAGE: documents in several splits {leaks}; questions in several splits {qleaks}")

    excluded = Counter()
    pools: dict[str, list] = {"train": [], "val": [], "test": []}
    for s in states:
        dec = decisions.get(s["state_id"], {}).get("decision", "").strip()
        if dec == "perturbation_failed":
            excluded["perturbation_failed"] += 1
            continue
        rec = labels.get(label_key(s["messages"], cfg.teacher_alias, cfg.teacher_reasoning_effort, cfg.prompt_version))
        teacher = rec["verdict"] if rec and rec["valid"] else None
        source = "teacher"
        if s["doc_split"] == "test":
            h = human_test.get(s["state_id"]) or span_test.get(s["state_id"])
            if h:
                verdict = {"sufficient": h["sufficient"], "missing_information": h["missing_information"],
                           "relevant_source_ids": h["relevant_source_ids"], "confidence": "high"}
                source = "human" if s["state_id"] in human_test else "span"
            elif args.allow_unverified_test and teacher:
                verdict, source = teacher, "teacher_UNVERIFIED"
            else:
                excluded["test_without_reference_label"] += 1
                continue
        else:
            if teacher is None:
                excluded["no_valid_teacher_label"] += 1
                continue
            verdict = dict(teacher)
            if dec == "teacher_error":
                row = decisions[s["state_id"]]
                corrected = [m.strip() for m in (row.get("corrected_missing") or "").split(";") if m.strip()]
                if not corrected and s["variant"] == "keep_one_part":
                    corrected = [s["note"].split(": ", 1)[-1]]
                verdict.update(sufficient=False, missing_information=corrected)
                source = "teacher_corrected"
        pools[s["doc_split"]].append({
            "messages": s["messages"] + [{"role": "assistant", "content": verdict_json(verdict)}],
            "meta": {"state_id": s["state_id"], "question_id": s["question_id"], "qtype": s["qtype"],
                     "variant": s["variant"], "round": s["round"], "doc_split": s["doc_split"],
                     "answerable": s["answerable"], "gold_sufficient": bool(verdict["sufficient"]),
                     "gold_source_ids": verdict["relevant_source_ids"], "label_source": source,
                     "teacher": rec.get("teacher_model") if rec else None, "prompt_version": cfg.prompt_version},
        })

    rng = random.Random(f"{cfg.seed}-splits")
    out_dir = cfg.splits_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    final = {}
    for split, target in (("train", args.train), ("val", args.val), ("test", args.test)):
        final[split] = balance(pools[split], target, rng)
        write_jsonl(out_dir / f"{split}.jsonl", final[split])
        pool_pos = sum(x["meta"]["gold_sufficient"] for x in pools[split])
        if pools[split] and len(final[split]) < min(target, len(pools[split])) // 2:
            print(f"WARNING: {split}: the pool has {pool_pos} sufficient / {len(pools[split]) - pool_pos} insufficient, "
                  f"so keeping 'sufficient' within 40-60% left only {len(final[split])} examples. Add answerable "
                  "questions or add_gold variants (or check the teacher isn't labelling everything one way).")
        if len(final[split]) < target:
            print(f"note: {split} has {len(final[split])} of the {target} targeted examples "
                  f"(pool {len(pools[split])}); add questions or perturbations to reach it")

    # ---- sequence lengths
    lengths = {}
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        for split, items in final.items():
            # tokenize the rendered text: apply_chat_template(tokenize=True) returns a dict in newer transformers
            lengths[split] = [len(tok(tok.apply_chat_template(x["messages"], tokenize=False),
                                      add_special_tokens=False)["input_ids"]) for x in items]

    # ---- dataset card
    manifest = read_csv(cfg.data / "corpus_manifest.csv")
    audit = json.loads((cfg.data / "audit" / "agreement.json").read_text()) \
        if (cfg.data / "audit" / "agreement.json").exists() else {}
    teacher_models = Counter(x["meta"]["teacher"] for items in final.values() for x in items if x["meta"]["teacher"])
    L = ["# judge-data-v1", "", f"Built {date.today().isoformat()} by `scripts/s09_build_splits.py`.", "",
         "Evidence-sufficiency judgements for ResearchPilot's `evaluate` step: input = the exact system + user",
         "messages the agent sends; target = the `EvidenceVerdict` JSON. Train/val labels come from the teacher",
         "(audited); **test labels are span-verified** (the evidence contains every required supporting",
         "sentence; see rpjudge/spans.py), with a hand-checked sample.", "",
         "## Sources", "",
         f"- Corpus: {len(manifest)} papers, {len({r['topic'] for r in manifest})} topics, split by document "
         f"({dict(Counter(r['split'] for r in manifest))})",
         f"- Teacher: {dict(teacher_models)} via the LLMOps gateway alias `{cfg.teacher_alias}`, "
         f"reasoning effort `{cfg.teacher_reasoning_effort}`, temperature 0, seed {cfg.seed}",
         f"- Prompt version: `{cfg.prompt_version}` (ResearchPilot `EVALUATE_SYSTEM` + schema suffix)",
         f"- Retrieval when captured: top_k={cfg.top_k}, max_context_chunks={cfg.max_context_chunks}, "
         f"max_rounds={cfg.max_rounds}, hybrid={cfg.use_hybrid}, rerank={cfg.use_rerank}",
         "", "## Counts", "", "| split | examples | sufficient | label source | by variant | by question type |",
         "|---|---|---|---|---|---|"]
    for split, items in final.items():
        n = len(items)
        suff = sum(x["meta"]["gold_sufficient"] for x in items)
        L.append(f"| {split} | {n} | {suff} ({100 * suff / max(n, 1):.0f}%) | "
                 f"{dict(Counter(x['meta']['label_source'] for x in items))} | "
                 f"{dict(Counter(x['meta']['variant'] for x in items))} | "
                 f"{dict(Counter(x['meta']['qtype'] for x in items))} |")
    L += ["", f"Excluded: {dict(excluded)}", ""]
    if lengths:
        L += ["## Sequence length (tokens, chat template applied)", "", "| split | p50 | p95 | p99 | max |",
              "|---|---|---|---|---|"]
        for split, v in lengths.items():
            if v:
                L.append(f"| {split} | {percentile(v, .5):.0f} | {percentile(v, .95):.0f} | "
                         f"{percentile(v, .99):.0f} | {max(v)} |")
        allv = [x for v in lengths.values() for x in v]
        if allv:
            p99 = percentile(allv, 0.99)
            L += ["", f"Set the notebook's MAX_SEQ_LENGTH above the p99 ({p99:.0f}); "
                      f"the Modelfile's num_ctx (4096) must exceed the max ({max(allv)}).", ""]
    if audit:
        L += ["## Audit (teacher vs blind human labels)", ""]
        for k, v in audit.items():
            L.append(f"- **{k}** (n={v['n']}): agreement {v['agreement']:.1%}, Cohen's kappa {v['kappa']:.3f}; "
                     f"source-ID precision {v['source_ids_teacher_vs_human']['precision']:.2f} / "
                     f"recall {v['source_ids_teacher_vs_human']['recall']:.2f}")
            if v.get("error_categories"):
                L.append(f"  - teacher error categories: {v['error_categories']}")
        L.append("")
    L += ["## Known limitations", "",
          "- Labels encode one teacher's judgement; the audit measures, but does not remove, its errors.",
          "- Test set targets use `confidence: high` (reference labels carry no confidence); score it only on val.",
          "- Span labels miss answers stated elsewhere in other words (labelled insufficient when they may suffice).",
          "- Licences: see `data/corpus_manifest.csv`. Publish passage text only for CC-BY papers; otherwise",
          "  publish question IDs and passage references.", ""]
    (out_dir / "DATASET_CARD.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"Saved splits to {out_dir}")


if __name__ == "__main__":
    main()
