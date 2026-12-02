"""Bridge to the ResearchPilot code base.

Everything that defines the judge's task is imported from ResearchPilot rather than copied,
so the student is trained and evaluated on byte-identical prompts to the ones the agent sends:
  * EVALUATE_SYSTEM and evaluate_user()      -> the input
  * build_messages()                         -> the schema suffix appended to the system prompt
  * EvidenceVerdict and parse_json_as()      -> the output schema and the exact parser the agent uses
"""

from __future__ import annotations

import json
import sys

from rpjudge.config import get_config

_rp_dir = get_config().researchpilot_dir
if not (_rp_dir / "app" / "prompts.py").exists():
    raise RuntimeError(
        f"ResearchPilot not found at {_rp_dir}. Set RPJ_RESEARCHPILOT_DIR in .env to the folder "
        "that contains ResearchPilot's app/ package."
    )
if str(_rp_dir) not in sys.path:
    sys.path.insert(0, str(_rp_dir))

from app.config import Settings  # noqa: E402
from app.llm import LLMOutputError, LLMUsage, build_messages, parse_json_as  # noqa: E402
from app.prompts import (  # noqa: E402
    EVALUATE_SYSTEM,
    PLAN_SYSTEM,
    REFINE_SYSTEM,
    evaluate_user,
)
from app.retrieval import label_evidence  # noqa: E402
from app.schemas import CitedAnswer, EvidenceVerdict, QueryPlan, RetrievedChunk  # noqa: E402

__all__ = [
    "CitedAnswer", "EVALUATE_SYSTEM", "EvidenceVerdict", "LLMOutputError", "LLMUsage", "PLAN_SYSTEM",
    "QueryPlan", "REFINE_SYSTEM", "RetrievedChunk", "Settings", "build_messages", "evaluate_messages",
    "evaluate_user", "label_evidence", "parse_json_as", "parse_verdict", "verdict_json",
]


def evaluate_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """The exact [system, user] messages ResearchPilot's evaluate node sends for this evidence."""
    return build_messages(EVALUATE_SYSTEM, evaluate_user(question, chunks), EvidenceVerdict)


def parse_verdict(raw: str) -> EvidenceVerdict:
    """Parse model output exactly as ResearchPilot does. Raises LLMOutputError if invalid."""
    return parse_json_as(raw, EvidenceVerdict)


def verdict_json(v: EvidenceVerdict | dict) -> str:
    """Canonical training target: the schema's field order, standard JSON separators."""
    if isinstance(v, dict):
        v = EvidenceVerdict.model_validate(v)
    d = v.model_dump()
    ordered = {k: d[k] for k in ("sufficient", "missing_information", "relevant_source_ids", "confidence")}
    return json.dumps(ordered, ensure_ascii=False)
