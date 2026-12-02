"""Step 0 (optional): collect open-access CC-BY papers from arXiv into data/papers/<topic>/.

For each topic, searches arXiv, keeps only papers whose licence is CC BY 4.0 (checked through arXiv's
OAI-PMH metadata, so the dataset can be published with passage text), skips very long papers, and
downloads the PDF. Writes data/papers/sources.csv (arXiv ID, title, licence, URL) for the manifest.

Polite to arXiv: one request every 3 seconds, a generic User-Agent.

Usage:  python scripts/s00_fetch_papers.py --per-topic 10
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import get_config  # noqa: E402
from rpjudge.io import read_csv, write_csv  # noqa: E402

TOPICS = {
    "efficient-attention": ['abs:"efficient attention" AND abs:"long context"', 'ti:"sparse attention"',
                            'ti:"linear attention"', 'abs:"attention" AND abs:"memory-efficient" AND abs:transformer'],
    "parameter-efficient-finetuning": ['ti:"low-rank adaptation"', 'ti:LoRA AND abs:"fine-tuning"',
                                       'abs:"parameter-efficient fine-tuning"', 'ti:adapter AND abs:"language model"'],
    "retrieval-augmented-generation": ['ti:"retrieval-augmented generation"', 'abs:"retrieval-augmented" AND abs:"question answering"',
                                       'ti:"dense retrieval"', 'abs:"RAG" AND abs:"hallucination"'],
    "quantization-distillation": ['ti:quantization AND abs:"large language models"', 'ti:"knowledge distillation" AND abs:"language model"',
                                  'abs:"post-training quantization" AND abs:LLM', 'ti:distillation AND abs:"small language model"'],
}
ATOM = "{http://www.w3.org/2005/Atom}"
UA = {"User-Agent": "rp-judge-corpus-builder/0.1 (research dataset; polite crawler)"}


class Polite:
    def __init__(self):
        self.c = httpx.Client(headers=UA, timeout=60, follow_redirects=True)
        self.last = 0.0

    def get(self, url, **kw):
        wait = 3.1 - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(4):
            try:
                r = self.c.get(url, **kw)
                self.last = time.time()
                if r.status_code == 200:
                    return r
                if r.status_code in (429, 503):
                    time.sleep(15 * (attempt + 1))
                    continue
                return r
            except httpx.HTTPError:
                time.sleep(10)
        return None


def licence(p: Polite, arxiv_id: str) -> str:
    r = p.get("https://oaipmh.arxiv.org/oai", params={"verb": "GetRecord", "identifier": f"oai:arXiv.org:{arxiv_id}",
                                                      "metadataPrefix": "arXiv"})
    if r is None or r.status_code != 200:
        r = p.get("http://export.arxiv.org/oai2", params={"verb": "GetRecord", "identifier": f"oai:arXiv.org:{arxiv_id}",
                                                          "metadataPrefix": "arXiv"})
    m = re.search(r"<license>([^<]+)</license>", r.text) if r is not None else None
    return m.group(1).strip() if m else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-topic", type=int, default=10)
    ap.add_argument("--max-pages", type=int, default=30)
    args = ap.parse_args()
    cfg = get_config()
    root = cfg.data / "papers"
    src_path = root / "sources.csv"
    sources = {r["arxiv_id"]: r for r in read_csv(src_path)}
    p = Polite()
    seen_titles = {r["title"].lower() for r in sources.values()}
    for topic, queries in TOPICS.items():
        have = [r for r in sources.values() if r["topic"] == topic and r["status"] == "ok"]
        print(f"\n[{topic}] have {len(have)}")
        for q in queries:
            if len(have) >= args.per_topic:
                break
            r = p.get("http://export.arxiv.org/api/query", params={"search_query": q, "start": 0, "max_results": 40,
                                                                   "sortBy": "relevance"})
            if r is None:
                continue
            for e in ET.fromstring(r.text).findall(f"{ATOM}entry"):
                if len(have) >= args.per_topic:
                    break
                aid = e.find(f"{ATOM}id").text.rsplit("/abs/", 1)[-1]
                aid = re.sub(r"v\d+$", "", aid)
                title = " ".join(e.find(f"{ATOM}title").text.split())
                if aid in sources or title.lower() in seen_titles:
                    continue
                comment = (e.find("{http://arxiv.org/schemas/atom}comment").text
                           if e.find("{http://arxiv.org/schemas/atom}comment") is not None else "") or ""
                pages = re.search(r"(\d+)\s*pages", comment)
                row = {"arxiv_id": aid, "topic": topic, "title": title, "licence": "", "status": "",
                       "url": f"https://arxiv.org/abs/{aid}", "filename": f"{aid.replace('/', '_')}.pdf"}
                if pages and int(pages.group(1)) > args.max_pages:
                    row["status"] = f"skipped: {pages.group(1)} pages"
                else:
                    row["licence"] = licence(p, aid)
                    if "creativecommons.org/licenses/by/" not in row["licence"]:
                        row["status"] = "skipped: not CC BY"
                    else:
                        pdf = p.get(f"https://arxiv.org/pdf/{aid}")
                        if pdf is None or pdf.status_code != 200 or not pdf.content.startswith(b"%PDF-") \
                                or len(pdf.content) > 20e6:
                            row["status"] = "skipped: download failed or too large"
                        else:
                            (root / topic).mkdir(parents=True, exist_ok=True)
                            (root / topic / row["filename"]).write_bytes(pdf.content)
                            row["status"] = "ok"
                            have.append(row)
                            seen_titles.add(title.lower())
                            print(f"  + {aid}  {title[:80]}")
                sources[aid] = row
                write_csv(src_path, list(sources.values()),
                          ["arxiv_id", "topic", "title", "licence", "status", "url", "filename"])
    ok = [r for r in sources.values() if r["status"] == "ok"]
    print(f"\n{len(ok)} CC-BY papers in {root}")


if __name__ == "__main__":
    main()
