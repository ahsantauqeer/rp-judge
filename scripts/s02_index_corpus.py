"""Step 2: index each split into its own ResearchPilot vector store, and dump the chunks.

One store per split (data/qdrant/<split>/) means retrieval for a training question can only ever
return training passages, which is what keeps the document split leak-free all the way through
capture. Ingestion is ResearchPilot's own code (same cleaning, chunking and IDs).

Also writes data/chunks/<split>.jsonl, used by question generation and perturbations.

Usage:  python scripts/s02_index_corpus.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rpjudge.rp  # noqa: E402,F401  (puts ResearchPilot's app/ on sys.path)
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import read_csv, write_jsonl  # noqa: E402
from rpjudge.retrieval import open_split  # noqa: E402


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    cfg = get_config()
    from app.ingestion import IngestionError, ingest_pdf

    manifest = read_csv(cfg.data / "corpus_manifest.csv")
    if not manifest:
        sys.exit("Run scripts/s01_build_manifest.py first")
    for split in ("train", "val", "test"):
        docs = [r for r in manifest if r["split"] == split]
        if not docs:
            continue
        print(f"\n[{split}] {len(docs)} documents")
        env = open_split(split, with_agent=False)
        for r in docs:
            data = (cfg.data / r["path"]).read_bytes()
            try:
                res = ingest_pdf(r["filename"], data, env.settings, env.store, env.embedder)
                print(f"  {'cached ' if res.duplicate else 'indexed'} {r['filename']}: {res.chunks_indexed} chunks")
            except IngestionError as exc:
                print(f"  SKIPPED {r['filename']}: {exc}")
        chunks = [c.model_dump() for c in env.store.iter_chunks()]
        topic = {r["document_id"]: r["topic"] for r in manifest}
        for c in chunks:
            c["topic"] = topic.get(c["document_id"], "")
        n = write_jsonl(cfg.data / "chunks" / f"{split}.jsonl", chunks)
        lens = sorted(len(c["text"]) for c in chunks)
        print(f"  {n} chunks; median {lens[len(lens) // 2] if lens else 0} chars; "
              f"per topic {dict(Counter(c['topic'] for c in chunks))}")
        env.close()


if __name__ == "__main__":
    main()
