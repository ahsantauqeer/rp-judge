"""Judge inputs ("states") and the perturbations that create labelled-by-construction variants.

A state is one call to ResearchPilot's evaluate node: a question plus the labelled evidence the
agent had at that moment. Perturbed copies change the evidence in a way whose correct answer is
known in advance, which teaches the student to read the passages instead of guessing from surface
cues (and gives a free consistency check on the teacher):

  drop_gold       remove every passage from a gold page             -> must be insufficient
  keep_one_part   multi-part question, drop the evidence for one part -> insufficient, that part missing
  swap_unrelated  replace all passages with ones from another topic -> insufficient
  add_gold        put missing gold passages in place of the weakest  -> usually sufficient (teacher decides);
                  keeps the positive class from shrinking
"""

from __future__ import annotations

import random
from collections import Counter

from rpjudge.io import stable_hash
from rpjudge.rp import RetrievedChunk, evaluate_messages, label_evidence

CHUNK_FIELDS = ("chunk_id", "document_id", "filename", "page", "chunk_index", "text", "score")


def chunk_dict(c: RetrievedChunk | dict) -> dict:
    d = c.model_dump() if hasattr(c, "model_dump") else dict(c)
    return {k: d.get(k) for k in CHUNK_FIELDS} | {"score": float(d.get("score") or 0.0)}


def gold_pages(question: dict) -> set[tuple[str, int]]:
    return {(e["filename"], int(e["page"])) for e in question.get("evidence", [])}


def is_gold(chunk: dict, pages: set[tuple[str, int]]) -> bool:
    return (chunk["filename"], int(chunk["page"])) in pages


def build_state(question: dict, chunks: list[dict], *, round_: int, variant: str, parent: str | None = None,
                expected: str | None = None, note: str = "") -> dict:
    """Relabel the passages S1..Sn and build the exact evaluate messages for them."""
    labelled = label_evidence([RetrievedChunk(**{**chunk_dict(c), "label": ""}) for c in chunks])
    messages = evaluate_messages(question["question"], labelled)
    pages = gold_pages(question)
    state_id = stable_hash(question["id"], variant, messages[-1]["content"])
    return {
        "state_id": state_id,
        "question_id": question["id"],
        "question": question["question"],
        "qtype": question.get("type", "unknown"),
        "answerable": bool(question.get("answerable", True)),
        "doc_split": question["doc_split"],
        "round": round_,
        "variant": variant,
        "parent_state_id": parent,
        "expected": expected,  # "insufficient" when known by construction, else None
        "note": note,
        "gold_source_ids": [c.label for c in labelled if is_gold(chunk_dict(c), pages)],
        "chunks": [chunk_dict(c) | {"label": c.label} for c in labelled],
        "messages": messages,
    }


# ------------------------------------------------------------------ perturbations
def drop_gold(state: dict, question: dict) -> dict | None:
    pages = gold_pages(question)
    if not question.get("answerable", True) or not pages:
        return None
    kept = [c for c in state["chunks"] if not is_gold(c, pages)]
    if len(kept) == len(state["chunks"]) or not kept:
        return None  # nothing to drop, or nothing left to judge
    return build_state(question, kept, round_=state["round"], variant="drop_gold", parent=state["state_id"],
                       expected="insufficient", note="all passages from gold pages removed")


def keep_one_part(state: dict, question: dict, rng: random.Random) -> dict | None:
    parts = question.get("parts") or []
    part_pages = [{(e["filename"], int(e["page"])) for e in p.get("evidence", [])} for p in parts]
    part_pages = [p for p in part_pages if p]
    if len(part_pages) < 2:
        return None
    present = [i for i, pp in enumerate(part_pages) if any(is_gold(c, pp) for c in state["chunks"])]
    if len(present) < 2:
        return None  # the state doesn't contain evidence for both parts, so dropping one proves nothing
    drop_i = rng.choice(present)
    keep_pages = set().union(*(pp for i, pp in enumerate(part_pages) if i != drop_i))
    drop_only = part_pages[drop_i] - keep_pages
    if not drop_only:
        return None  # both parts are on the same page; can't separate them
    kept = [c for c in state["chunks"] if not is_gold(c, drop_only)]
    if not kept or len(kept) == len(state["chunks"]):
        return None
    missing = parts[drop_i].get("text", f"part {drop_i + 1}")
    return build_state(question, kept, round_=state["round"], variant="keep_one_part", parent=state["state_id"],
                       expected="insufficient", note=f"evidence for one part removed: {missing}")


def question_topics(state: dict, question: dict, topic_of: dict[str, str]) -> set[str]:
    """The question's own topic(s): from its source/gold documents, else the majority topic of its evidence.

    (Not every topic in the evidence: retrieval often drifts into other topics, which would otherwise leave
    no "unrelated" topic to swap in.)
    """
    files = {e["filename"] for e in question.get("evidence", []) + question.get("context_pages", [])}
    docs = set(question.get("document_ids") or []) | {c["document_id"] for c in state["chunks"] if c["filename"] in files}
    topics = {topic_of[d] for d in docs if d in topic_of}
    if not topics:
        counts = Counter(topic_of.get(c["document_id"]) for c in state["chunks"])
        topics = {counts.most_common(1)[0][0]} if counts else set()
    return topics


def swap_unrelated(state: dict, question: dict, pool: list[dict], topic_of: dict[str, str],
                   rng: random.Random) -> dict | None:
    topics = question_topics(state, question, topic_of)
    others = [c for c in pool if topic_of.get(c["document_id"]) not in topics]
    if not others:
        return None
    doc = rng.choice(sorted({c["document_id"] for c in others}))
    doc_chunks = [c for c in others if c["document_id"] == doc]
    n = min(len(state["chunks"]), len(doc_chunks))
    picked = rng.sample(doc_chunks, n)
    return build_state(question, picked, round_=state["round"], variant="swap_unrelated", parent=state["state_id"],
                       expected="insufficient", note=f"passages replaced with {picked[0]['filename']}")


def add_gold(state: dict, question: dict, pool: list[dict], max_chunks: int) -> dict | None:
    pages = gold_pages(question)
    if not question.get("answerable", True) or not pages:
        return None
    have = {c["chunk_id"] for c in state["chunks"]}
    # pool chunks come from the chunk dump and carry no retrieval score: chunk_dict() gives them 0.0
    missing = [chunk_dict(c) for c in pool if is_gold(c, pages) and c["chunk_id"] not in have]
    if not missing:
        return None
    missing = missing[:max(1, max_chunks // 2)]
    keep = [c for c in state["chunks"] if is_gold(c, pages)]
    others = sorted((c for c in state["chunks"] if not is_gold(c, pages)), key=lambda c: -c.get("score", 0.0))
    room = max(0, max_chunks - len(keep) - len(missing))
    chunks = keep + missing + others[:room]
    # keep the original ranking: inserted gold passages (score 0) go after the retrieved ones, not first
    chunks = sorted(chunks, key=lambda c: -c.get("score", 0.0)) if len(chunks) > 1 else chunks
    return build_state(question, chunks, round_=state["round"], variant="add_gold", parent=state["state_id"],
                       expected=None, note="missing gold passages inserted")


def perturb(state: dict, question: dict, pool: list[dict], topic_of: dict[str, str], max_chunks: int,
            rng: random.Random, per_state: int = 2) -> list[dict]:
    """Up to `per_state` applicable variants for one captured state, chosen reproducibly."""
    candidates = [v for v in (
        drop_gold(state, question),
        keep_one_part(state, question, rng),
        swap_unrelated(state, question, pool, topic_of, rng),
        add_gold(state, question, pool, max_chunks),
    ) if v is not None]
    rng.shuffle(candidates)
    # prefer one "known insufficient" and, when available, one add_gold for balance
    candidates.sort(key=lambda v: v["variant"] == "swap_unrelated")  # swap is the easiest; use it last
    return candidates[:per_state]
