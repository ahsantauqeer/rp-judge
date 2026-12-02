"""Parity test: does the GGUF in Ollama behave like the unquantised student from the notebook?

The notebook writes results/predictions/J2_val_parity.jsonl (50 validation examples). This script
sends the same messages through the gateway to the GGUF alias and compares verdicts.

A handful of `sufficient` disagreements is normal quantisation noise. Many disagreements or ANY
malformed JSON almost always mean a chat-template mismatch in the Modelfile: fix that before
evaluating anything (see serving/README.md).

Usage:  python eval/parity_test.py --alias judge          # Q4_K_M
        python eval/parity_test.py --alias judge-q8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.gateway import Gateway, GatewayError  # noqa: E402
from rpjudge.io import read_jsonl, write_csv  # noqa: E402
from rpjudge.rp import LLMOutputError, parse_verdict  # noqa: E402


def parse(raw: str):
    try:
        return parse_verdict(raw)
    except LLMOutputError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alias", default="judge")
    ap.add_argument("--min-agreement", type=float, default=0.90)
    args = ap.parse_args()
    cfg = get_config()
    ref = {r["state_id"]: r for r in read_jsonl(cfg.results / "predictions" / "J2_val_parity.jsonl")}
    if not ref:
        sys.exit("results/predictions/J2_val_parity.jsonl not found: download it from the Kaggle notebook output")
    val = {x["meta"]["state_id"]: x for x in read_jsonl(cfg.splits_dir / "val.jsonl")}
    gw = Gateway()
    rows = []
    for sid, r in ref.items():
        x = val.get(sid)
        if x is None:
            continue
        try:
            c = gw.chat(args.alias, x["messages"][:2], temperature=0.0, seed=cfg.seed, max_tokens=512, cache=False)
            out = c.content
        except GatewayError as exc:
            out = f"<gateway error: {exc}>"
        a, b = parse(r["output"]), parse(out)
        rows.append({"state_id": sid, "notebook_valid": a is not None, "gguf_valid": b is not None,
                     "suff_agree": bool(a and b and a.sufficient == b.sufficient),
                     "sources_agree": bool(a and b and sorted(a.relevant_source_ids) == sorted(b.relevant_source_ids)),
                     "exact_match": r["output"].strip() == out.strip(),
                     "notebook": r["output"][:300], "gguf": out[:300]})
    gw.close()
    n = len(rows)
    if not n:
        sys.exit("No overlapping examples between the parity file and val.jsonl")
    valid = sum(r["gguf_valid"] for r in rows)
    agree = sum(r["suff_agree"] for r in rows)
    src = sum(r["sources_agree"] for r in rows)
    exact = sum(r["exact_match"] for r in rows)
    out_path = cfg.results / f"parity_{args.alias}.csv"
    write_csv(out_path, rows, list(rows[0]))
    print(f"Parity, notebook vs {args.alias} (n={n}):")
    print(f"  GGUF valid JSON        {valid}/{n}")
    print(f"  `sufficient` agrees    {agree}/{n} ({agree / n:.1%})")
    print(f"  source IDs agree       {src}/{n}")
    print(f"  byte-identical output  {exact}/{n}")
    print(f"  details: {out_path}")
    ok = valid == n and agree / n >= args.min_agreement
    if not ok:
        print("\nFAIL. Check serving/Modelfile: the TEMPLATE must reproduce Qwen2.5's ChatML exactly, "
              "temperature 0, num_ctx 4096. Rebuild with `ollama create` and rerun.")
        sys.exit(1)
    print("\nPASS")


if __name__ == "__main__":
    main()
