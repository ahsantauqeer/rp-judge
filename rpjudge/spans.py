"""Span-verified labels: an independent, deterministic reference for the judge task.

Every answerable question carries the exact supporting sentence(s) ("spans") copied from the paper:
  question["required_spans"]          items that must ALL be visible for the question to be answerable
  question["parts"][i]["spans"]       per-part items (multi_part / comparison), used to name what is missing
An item is a span string, or a list of alternative spans (any one is enough) for facts the paper states
more than once or that a chunk boundary can cut (keep spans to the core fact, not the sentence's subject).

A state (question + evidence) is then labelled
  sufficient            iff every required span appears in some passage AS THE JUDGE SEES IT
                        (ResearchPilot shows each passage cut at 1,200 characters)
  relevant_source_ids   the passages that contain a required span
  missing_information   the parts whose spans are absent
Unanswerable questions are always insufficient.

Used as the test-set gold labels (with a hand-checked sample) and to audit the teacher on train/val.
Known blind spot, reported in the write-up: if the answer also appears elsewhere in different words,
the span label says "insufficient" while the evidence may in fact suffice.
"""

from __future__ import annotations

import re
import unicodedata

DISPLAY_CHARS = 1200  # ResearchPilot's evaluate_user(max_chars=1200)
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    t = re.sub(r"(\w)-\s+(\w)", r"\1\2", t)  # hyphenated line breaks (as ResearchPilot's cleaning does)
    return re.sub(r"\s+", " ", t).strip().lower()


def contains(passage: str, span: str) -> bool:
    return bool(span.strip()) and normalize(span) in normalize(passage)


def required_spans(question: dict) -> list:
    """Required items; each is a span string or a list of alternative spans (any one is enough)."""
    spans = list(question.get("required_spans") or [])
    for part in question.get("parts") or []:
        spans += [s for s in part.get("spans") or [] if s not in spans]
    return spans


def alternatives(item) -> list[str]:
    return list(item) if isinstance(item, (list, tuple)) else [item]


def found_in(passage: str, item) -> bool:
    return any(contains(passage, s) for s in alternatives(item))


def has_spans(question: dict) -> bool:
    return not question.get("answerable", True) or bool(required_spans(question))


def span_verdict(state: dict, question: dict) -> dict | None:
    """EvidenceVerdict-shaped dict, or None when the question has no spans to check against."""
    if not question.get("answerable", True):
        return {"sufficient": False, "missing_information": [question["question"]],
                "relevant_source_ids": [], "confidence": "high"}
    spans = required_spans(question)
    if not spans:
        return None
    shown = {c["label"]: c["text"][:DISPLAY_CHARS] for c in state["chunks"]}
    found = [[lbl for lbl, txt in shown.items() if found_in(txt, s)] for s in spans]
    relevant = sorted({lbl for lbls in found for lbl in lbls}, key=lambda x: int(x[1:]))
    sufficient = all(found)
    missing: list[str] = []
    if not sufficient:
        parts = question.get("parts") or []
        hit = {i for i, lbls in enumerate(found) if lbls}
        missing = [p["text"] for p in parts
                   if any(spans.index(s) not in hit for s in p.get("spans") or [])]
        if not missing:
            missing = [question["question"]]
    return {"sufficient": sufficient, "missing_information": missing, "relevant_source_ids": relevant,
            "confidence": "high"}
