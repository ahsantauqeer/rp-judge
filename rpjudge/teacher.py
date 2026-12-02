"""Teacher labelling: one cached, validated gpt-oss-120b verdict per judge input.

Each label is stored with the raw output, teacher model ID, reasoning effort, prompt version and
date, so the dataset stays valid even if Groq retires the model. Labels are keyed by a hash of the
exact messages plus those settings: change the prompt or the teacher and everything relabels.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

from rpjudge.config import get_config
from rpjudge.gateway import Gateway
from rpjudge.io import append_jsonl, iter_jsonl, stable_hash
from rpjudge.rp import EvidenceVerdict, LLMOutputError, parse_verdict


def label_key(messages: list[dict], alias: str, effort: str, prompt_version: str) -> str:
    return stable_hash(messages, alias, effort, prompt_version, n=24)


def valid_labels(messages: list[dict]) -> set[str]:
    """Labels S1..Sn present in the evidence block of the user message."""
    import re

    return set(re.findall(r"^\[(S\d+)\] \(", messages[-1]["content"], flags=re.MULTILINE))


def clean_verdict(v: EvidenceVerdict, allowed: set[str]) -> tuple[dict, list[str]]:
    """Drop source IDs that don't exist in the evidence (the agent ignores them too)."""
    d = v.model_dump()
    dropped = [s for s in d["relevant_source_ids"] if s not in allowed]
    seen: list[str] = []
    for s in d["relevant_source_ids"]:
        if s in allowed and s not in seen:
            seen.append(s)
    d["relevant_source_ids"] = seen
    if d["sufficient"]:
        d["missing_information"] = []
    return d, dropped


class Labeller:
    def __init__(self, gateway: Gateway, store: Path | None = None):
        cfg = get_config()
        self.gw = gateway
        self.alias = cfg.teacher_alias
        self.effort = cfg.teacher_reasoning_effort
        self.prompt_version = cfg.prompt_version
        self.seed = cfg.seed
        self.store = store or cfg.data / "labels" / "teacher_labels.jsonl"
        self._lock = threading.Lock()
        self.cache: dict[str, dict] = {r["label_key"]: r for r in iter_jsonl(self.store)}

    def key(self, messages: list[dict]) -> str:
        return label_key(messages, self.alias, self.effort, self.prompt_version)

    def has(self, messages: list[dict]) -> bool:
        return self.key(messages) in self.cache

    def label(self, messages: list[dict], state_id: str | None = None) -> dict:
        key = self.key(messages)
        if key in self.cache:
            return self.cache[key]
        allowed = valid_labels(messages)
        record: dict = {"label_key": key, "state_id": state_id, "teacher_alias": self.alias,
                        "reasoning_effort": self.effort, "prompt_version": self.prompt_version,
                        "labelled_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "attempts": []}
        verdict = None
        for attempt, seed in enumerate((self.seed, self.seed + 1)):
            c = self.gw.chat(self.alias, messages, temperature=0.0, seed=seed, max_tokens=2048,
                             reasoning_effort=self.effort, cache=None if attempt == 0 else False)
            record["attempts"].append({"raw": c.content, "latency_ms": c.latency_ms,
                                       "completion_tokens": c.completion_tokens})
            record["teacher_model"] = c.provider_model
            record["teacher_model_id"] = c.model_id
            try:
                verdict = parse_verdict(c.content)
                break
            except LLMOutputError as exc:
                record["attempts"][-1]["error"] = str(exc)[:300]
        if verdict is None:
            record.update(valid=False, verdict=None)
        else:
            cleaned, dropped = clean_verdict(verdict, allowed)
            record.update(valid=True, verdict=cleaned, dropped_source_ids=dropped,
                          raw=record["attempts"][-1]["raw"])
        with self._lock:
            append_jsonl(self.store, record)
            self.cache[key] = record
        return record
