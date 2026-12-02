"""Step 1: assign whole documents to train / val / test BEFORE anything is generated.

Put the papers in topic folders:  data/papers/<topic>/<paper>.pdf  (3-4 topics, 30-60 papers).
Splitting by document (not by example) means the student is never tested on passages it saw in
training. Assignments are sticky: re-running keeps every existing document in its split and only
places new ones, so adding papers later can never leak a test document into training.

Fill in the `licence` and `source_url` columns afterwards (needed before publishing the dataset).

Usage:  python scripts/s01_build_manifest.py [--val 0.15 --test 0.2]
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import read_csv, write_csv  # noqa: E402

FIELDS = ["document_id", "filename", "topic", "split", "pages", "licence", "source_url", "path"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.20)
    args = ap.parse_args()
    cfg = get_config()
    papers = cfg.data / "papers"
    manifest_path = cfg.data / "corpus_manifest.csv"
    pdfs = sorted(papers.glob("*/*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found. Put them in topic folders: {papers}/<topic>/<paper>.pdf")
    loose = sorted(papers.glob("*.pdf"))
    if loose:
        print(f"warning: {len(loose)} PDFs directly in {papers} are ignored; move them into a topic folder")

    existing = {r["document_id"]: r for r in read_csv(manifest_path)}
    rows, new_by_topic, names = [], defaultdict(list), Counter(p.name for p in pdfs)
    dupes = [n for n, k in names.items() if k > 1]
    if dupes:
        sys.exit(f"Filenames must be unique (citations use them): {dupes}")
    for pdf in pdfs:
        doc_id = hashlib.sha256(pdf.read_bytes()).hexdigest()[:16]  # same ID ResearchPilot uses
        row = existing.get(doc_id) or {"document_id": doc_id, "licence": "", "source_url": ""}
        row.update(filename=pdf.name, topic=pdf.parent.name, path=str(pdf.relative_to(cfg.data).as_posix()))
        rows.append(row)
        if not row.get("split"):
            new_by_topic[row["topic"]].append(row)

    rng = random.Random(cfg.seed)
    for topic, new in new_by_topic.items():
        rng.shuffle(new)
        have = Counter(r["split"] for r in rows if r["topic"] == topic and r.get("split"))
        total = len([r for r in rows if r["topic"] == topic])
        want = {"test": max(1, round(total * args.test)), "val": max(1, round(total * args.val))}
        for r in new:
            if have["test"] < want["test"]:
                r["split"] = "test"
            elif have["val"] < want["val"]:
                r["split"] = "val"
            else:
                r["split"] = "train"
            have[r["split"]] += 1

    try:
        from pypdf import PdfReader

        for r in rows:
            if not r.get("pages"):
                r["pages"] = len(PdfReader(cfg.data / r["path"]).pages)
    except Exception as exc:  # noqa: BLE001  page counts are informational only
        print(f"(page counts skipped: {exc})")

    rows.sort(key=lambda r: (r["topic"], r["split"], r["filename"]))
    write_csv(manifest_path, rows, FIELDS)
    print(f"Wrote {manifest_path}")
    table = Counter((r["topic"], r["split"]) for r in rows)
    for topic in sorted({r["topic"] for r in rows}):
        print(f"  {topic:30} train={table[(topic, 'train')]:3} val={table[(topic, 'val')]:3} "
              f"test={table[(topic, 'test')]:3}")
    if len({r["topic"] for r in rows}) < 2:
        print("warning: swap_unrelated perturbations need at least 2 topics")


if __name__ == "__main__":
    main()
