"""Run ResearchPilot's real agent loop and record every evaluate input it produces.

The agent is ResearchPilot's own LangGraph `ResearchAgent` with its own retrieval, so captured
states have exactly the shape the judge will see in production. The loop is driven by the same
local models ResearchPilot v0.1 runs in production, through the gateway:
  * plan / refine  -> RPJ_CAPTURE_PLAN_ALIAS  (default `general`, qwen3.5:4b)
  * evaluate       -> recorded; the round-1 verdict that decides whether a round 2 happens comes from
                      RPJ_CAPTURE_JUDGE_ALIAS (default `judge-4b`, the v0.1 judge). Round-2 states
                      therefore occur exactly where production would produce them.
  * answer         -> skipped: a stub answer is returned, because only judge inputs are needed
Alternatively (RPJ_CAPTURE_*_ALIAS = the teacher alias, as in the original plan) the teacher drives the
loop: ~10 s per question instead of ~2 min on CPU, and its round verdicts are cached as the states' labels.
"""

from __future__ import annotations

from rpjudge.config import get_config
from rpjudge.gateway import Gateway, GatewayError
from rpjudge.rp import (
    CitedAnswer,
    EvidenceVerdict,
    LLMOutputError,
    LLMUsage,
    build_messages,
    parse_json_as,
)
from rpjudge.states import build_state, chunk_dict
from rpjudge.teacher import Labeller


class CaptureLLM:
    """Implements ResearchPilot's LLM protocol (complete_json)."""

    def __init__(self, gateway: Gateway, labeller: Labeller | None = None):
        self.gw = gateway
        self.cfg = get_config()
        teacher_loop = self.cfg.capture_judge_alias == self.cfg.teacher_alias
        self.labeller = (labeller or Labeller(gateway)) if teacher_loop else None
        self.question: dict | None = None
        self.current_docs: list = []
        self.states: list[dict] = []

    def begin(self, question: dict) -> None:
        self.question, self.states, self.current_docs = question, [], []

    def _call(self, alias: str, messages: list[dict], schema, role: str):
        effort = self.cfg.planner_reasoning_effort if alias == self.cfg.teacher_alias else None
        try:
            c = self.gw.chat(alias, messages, temperature=0.0, seed=self.cfg.seed, max_tokens=1024,
                             reasoning_effort=effort)
        except GatewayError as exc:
            raise LLMOutputError(str(exc)) from exc
        usage = LLMUsage(model=c.provider_model, role=role, prompt_tokens=c.prompt_tokens or 0,
                         completion_tokens=c.completion_tokens or 0, latency_ms=c.latency_ms)
        return parse_json_as(c.content, schema), usage

    def complete_json(self, system, user, schema, *, fast=False, role=None):
        if schema is CitedAnswer:
            return CitedAnswer(answer="(capture run: answer step skipped)"), LLMUsage(model="stub", role=role)
        if schema is EvidenceVerdict:
            return self._evaluate(system, user)
        return self._call(self.cfg.capture_plan_alias, build_messages(system, user, schema), schema, role or "plan")

    def _evaluate(self, system, user):
        q = self.question
        state = build_state(q, [chunk_dict(c) for c in self.current_docs], round_=len(self.states) + 1,
                            variant="original")
        # Guard: the state we rebuilt must be byte-identical to what the agent is sending.
        if build_messages(system, user, EvidenceVerdict) != state["messages"]:
            raise RuntimeError("rebuilt evaluate messages differ from the agent's; ResearchPilot changed?")
        if not q.get("answerable", True):
            state["expected"] = "insufficient"
        self.states.append(state)
        if self.labeller is not None:  # teacher drives the loop; its verdict is the cached label
            try:
                rec = self.labeller.label(state["messages"], state["state_id"])
            except GatewayError as exc:
                raise LLMOutputError(str(exc)) from exc
            ok = rec["valid"]
            state["loop_verdict"] = {"alias": self.cfg.teacher_alias,
                                     "sufficient": rec["verdict"]["sufficient"] if ok else None}
            if not ok:
                raise LLMOutputError("teacher produced no valid verdict")
            return EvidenceVerdict.model_validate(rec["verdict"]), LLMUsage(model="teacher", role="evaluate")
        try:
            verdict, usage = self._call(self.cfg.capture_judge_alias, state["messages"], EvidenceVerdict, "evaluate")
            state["loop_verdict"] = {"alias": self.cfg.capture_judge_alias, "sufficient": verdict.sufficient,
                                     "latency_ms": usage.latency_ms}
            return verdict, usage
        except LLMOutputError:
            state["loop_verdict"] = {"alias": self.cfg.capture_judge_alias, "sufficient": None}
            raise  # the agent treats it as insufficient, as in production


def make_capturing_agent(llm: CaptureLLM, env):
    from app.agent import ResearchAgent

    class CapturingAgent(ResearchAgent):
        def evaluate(self, state):
            llm.current_docs = state.get("documents", [])
            return super().evaluate(state)

    return CapturingAgent(llm, env.retriever, env.store, env.settings)
