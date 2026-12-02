"""Offline tests: no gateway, no Ollama, no model downloads.

They pin the properties the project's credibility rests on: prompts identical to ResearchPilot's,
perturbations whose labels are right by construction, no fallback-sourced labels, correct statistics.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re

import httpx
import pytest

from rpjudge.rp import EVALUATE_SYSTEM, EvidenceVerdict, RetrievedChunk, build_messages, evaluate_user, verdict_json
from rpjudge.states import add_gold, build_state, drop_gold, keep_one_part, perturb, swap_unrelated


# ------------------------------------------------------------------ fixtures
def chunk(i, filename="a.pdf", page=1, doc="docA", text=None, score=1.0):
    return {"chunk_id": f"c{i}", "document_id": doc, "filename": filename, "page": page, "chunk_index": i,
            "text": text or f"passage {i} about topic", "score": score}


QUESTION = {"id": "q1", "question": "What does TileAttn reduce, and how fast is it?", "type": "multi_part",
            "answerable": True, "doc_split": "train",
            "evidence": [{"filename": "a.pdf", "page": 2}, {"filename": "a.pdf", "page": 3}],
            "parts": [{"text": "what TileAttn reduces", "evidence": [{"filename": "a.pdf", "page": 2}]},
                      {"text": "how fast it is", "evidence": [{"filename": "a.pdf", "page": 3}]}]}


def original_state():
    chunks = [chunk(1, page=1, score=0.9), chunk(2, page=2, score=0.8), chunk(3, page=3, score=0.7),
              chunk(4, page=5, score=0.6)]
    return build_state(QUESTION, chunks, round_=1, variant="original")


# ------------------------------------------------------------------ prompts are ResearchPilot's
def test_state_messages_match_researchpilot_exactly():
    s = original_state()
    labelled = [RetrievedChunk(**{**c, "label": c["label"]}) for c in s["chunks"]]
    expected = build_messages(EVALUATE_SYSTEM, evaluate_user(QUESTION["question"], labelled), EvidenceVerdict)
    assert s["messages"] == expected
    assert s["messages"][0]["content"].startswith(EVALUATE_SYSTEM)
    assert '"relevant_source_ids"' in s["messages"][0]["content"]  # schema suffix present
    assert [c["label"] for c in s["chunks"]] == ["S1", "S2", "S3", "S4"]
    assert s["gold_source_ids"] == ["S2", "S3"]


def test_verdict_json_is_canonical_and_round_trips():
    v = {"confidence": "high", "relevant_source_ids": ["S1"], "sufficient": True,
         "missing_information": ['a "quoted": thing']}
    s = verdict_json(v)
    assert list(json.loads(s)) == ["sufficient", "missing_information", "relevant_source_ids", "confidence"]
    assert EvidenceVerdict.model_validate_json(s).missing_information == ['a "quoted": thing']


# ------------------------------------------------------------------ perturbations
def test_drop_gold_removes_every_gold_page_and_relabels():
    v = drop_gold(original_state(), QUESTION)
    assert v["expected"] == "insufficient" and v["variant"] == "drop_gold"
    assert {c["page"] for c in v["chunks"]} == {1, 5}
    assert [c["label"] for c in v["chunks"]] == ["S1", "S2"]
    assert "[S3]" not in v["messages"][1]["content"]
    assert v["gold_source_ids"] == []


def test_drop_gold_not_applied_to_unanswerable_or_without_gold():
    unans = {**QUESTION, "answerable": False, "evidence": []}
    assert drop_gold(original_state(), unans) is None
    no_gold = build_state(QUESTION, [chunk(1, page=9)], round_=1, variant="original")
    assert drop_gold(no_gold, QUESTION) is None


def test_keep_one_part_drops_exactly_one_part():
    v = keep_one_part(original_state(), QUESTION, random.Random(0))
    pages = {c["page"] for c in v["chunks"]}
    assert v["expected"] == "insufficient"
    assert (2 in pages) != (3 in pages)  # exactly one part's page survives
    dropped_part = "what TileAttn reduces" if 2 not in pages else "how fast it is"
    assert dropped_part in v["note"]


def test_swap_unrelated_uses_other_topic_same_split_pool():
    pool = [chunk(10 + i, filename="b.pdf", page=i, doc="docB") for i in range(6)]
    topic_of = {"docA": "attention", "docB": "biology"}
    v = swap_unrelated(original_state(), QUESTION, pool, topic_of, random.Random(1))
    assert v["expected"] == "insufficient"
    assert {c["document_id"] for c in v["chunks"]} == {"docB"}
    assert len(v["chunks"]) == 4


def test_add_gold_inserts_missing_gold_and_respects_budget():
    s = build_state(QUESTION, [chunk(1, page=1), chunk(4, page=5)], round_=1, variant="original")
    pool = [chunk(2, page=2), chunk(3, page=3), chunk(7, page=7)]
    v = add_gold(s, QUESTION, pool, max_chunks=3)
    assert v["expected"] is None
    assert len(v["chunks"]) <= 3
    assert {2, 3} & {c["page"] for c in v["chunks"]}


def test_perturb_is_reproducible_and_bounded():
    pool = [chunk(10 + i, filename="b.pdf", page=i, doc="docB") for i in range(6)] + [chunk(2, page=2)]
    topic_of = {"docA": "attention", "docB": "biology"}
    a = perturb(original_state(), QUESTION, pool, topic_of, 6, random.Random(5), per_state=2)
    b = perturb(original_state(), QUESTION, pool, topic_of, 6, random.Random(5), per_state=2)
    assert [x["state_id"] for x in a] == [x["state_id"] for x in b]
    assert len(a) == 2 and all(x["parent_state_id"] == original_state()["state_id"] for x in a)


# ------------------------------------------------------------------ metrics
def test_metrics_known_values():
    from rpjudge.metrics import cohens_kappa, false_sufficient_rate, macro_f1, mcnemar_exact, source_prf

    gold = [True, True, False, False]
    pred = [True, False, True, False]
    assert macro_f1(gold, pred) == pytest.approx(0.5)
    assert false_sufficient_rate(gold, pred) == pytest.approx(0.5)
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(1.0)
    assert cohens_kappa(gold, pred) == pytest.approx(0.0)
    assert math.isnan(cohens_kappa([False, False], [False, False]))  # undefined, not perfect
    # classic example: 20 vs 5 discordant pairs
    m = mcnemar_exact([True] * 20 + [False] * 5, [False] * 20 + [True] * 5)
    assert (m["a_only"], m["b_only"]) == (20, 5) and m["p_value"] == pytest.approx(0.004077, rel=1e-3)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0
    prf = source_prf([["S1", "S2"]], [["S1", "S3"]])
    assert prf["precision"] == pytest.approx(0.5) and prf["recall"] == pytest.approx(0.5)


def test_balance_keeps_share_within_bounds():
    from scripts.s09_build_splits import balance

    items = [{"meta": {"gold_sufficient": i < 80}} for i in range(100)]  # 80% positive
    out = balance(items, 100, random.Random(0))
    share = sum(x["meta"]["gold_sufficient"] for x in out) / len(out)
    assert 0.4 <= share <= 0.6
    out = balance(items, 30, random.Random(0))
    assert len(out) == 30 and sum(x["meta"]["gold_sufficient"] for x in out) == 15


# ------------------------------------------------------------------ gateway client and teacher
def _gateway(handler):
    from rpjudge.gateway import Gateway

    return Gateway("http://gw/v1", "k", transport=httpx.MockTransport(handler), sleep=lambda s: None)


def _ok(content, fallback=False):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "llmops": {"model_id": "groq-llama-analysis", "provider_model": "openai/gpt-oss-120b", "latency_ms": 12.0,
                   "fallback_used": fallback, "cache_hit": False}})


def test_gateway_sends_json_mode_no_fallback_and_retries_429():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "1"},
                                  json={"error": {"code": "rate_limited", "message": "slow down"}})
        return _ok("{}")

    c = _gateway(handler).chat("analysis", [{"role": "user", "content": "x"}], seed=42, reasoning_effort="medium")
    assert len(seen) == 2 and c.provider_model == "openai/gpt-oss-120b"
    assert seen[0]["allow_fallback"] is False and seen[0]["response_format"] == {"type": "json_object"}
    assert seen[0]["reasoning_effort"] == "medium" and seen[0]["temperature"] == 0.0


def test_gateway_rejects_fallback_answers():
    from rpjudge.gateway import GatewayError

    with pytest.raises(GatewayError):
        _gateway(lambda r: _ok("{}", fallback=True)).chat("judge", [{"role": "user", "content": "x"}])


def test_labeller_validates_retries_once_and_caches(tmp_path):
    from rpjudge.teacher import Labeller

    calls = []
    good = json.dumps({"sufficient": True, "missing_information": ["x"], "relevant_source_ids": ["S2", "S9", "S2"],
                       "confidence": "high"})

    def handler(req):
        calls.append(json.loads(req.content))
        return _ok("not json at all" if len(calls) == 1 else good)

    lab = Labeller(_gateway(handler), store=tmp_path / "labels.jsonl")
    msgs = original_state()["messages"]
    rec = lab.label(msgs, "sid")
    assert rec["valid"] and len(rec["attempts"]) == 2
    assert calls[0]["seed"] != calls[1]["seed"]
    assert rec["verdict"]["relevant_source_ids"] == ["S2"]  # unknown S9 dropped, duplicate removed
    assert rec["dropped_source_ids"] == ["S9"]
    assert rec["verdict"]["missing_information"] == []  # sufficient => nothing missing
    assert rec["teacher_model"] == "openai/gpt-oss-120b"
    lab2 = Labeller(_gateway(handler), store=tmp_path / "labels.jsonl")  # reloads from disk
    assert lab2.label(msgs)["label_key"] == rec["label_key"] and len(calls) == 2


# ------------------------------------------------------------------ capture through the real agent
class HashEmbedder:
    model_name, dimension = "fake-hash", 64

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.dimension
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dimension] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def _run_capture(tmp_path, monkeypatch, plan_alias, judge_alias):
    from app.retrieval import RetrievalConfig, Retriever
    from app.schemas import Chunk
    from app.vector_store import VectorStore

    from rpjudge.capture import CaptureLLM, make_capturing_agent
    from rpjudge.config import get_config
    from rpjudge.retrieval import SplitEnv
    from rpjudge.teacher import Labeller

    cfg = get_config()
    for k, v in {"teacher_alias": "teacher", "capture_plan_alias": plan_alias, "capture_judge_alias": judge_alias,
                 "teacher_reasoning_effort": "medium", "prompt_version": "eval-v1"}.items():
        monkeypatch.setattr(cfg, k, v)
    s = cfg.rp_settings(qdrant_path=":memory:", use_rerank=False, max_rounds=2)
    emb = HashEmbedder()
    store = VectorStore.from_settings(s, emb.dimension, emb.model_name)
    texts = ["TileAttn reduces GPU memory by tiling attention.", "TileAttn is 2x faster on long sequences.",
             "RankAdapt trains low rank matrices."]
    chunks = [Chunk(chunk_id=f"d1-{i}", document_id="d1", filename="a.pdf", page=i + 1, chunk_index=i, text=t)
              for i, t in enumerate(texts)]
    store.upsert_chunks(chunks, emb.embed(texts))
    env = SplitEnv("train", s, store, emb, Retriever(store, emb, RetrievalConfig(top_k=2, hybrid=True)))

    verdicts = iter([False, True])
    aliases = []

    def handler(req):
        body = json.loads(req.content)
        aliases.append(body["model"])
        system = body["messages"][0]["content"]
        if system.startswith(EVALUATE_SYSTEM):
            return _ok(json.dumps({"sufficient": next(verdicts), "missing_information": ["speed"],
                                   "relevant_source_ids": ["S1"], "confidence": "medium"}))
        return _ok(json.dumps({"queries": ["TileAttn memory"], "is_comparison": False}))

    gw = _gateway(handler)
    labeller = Labeller(gw, store=tmp_path / "labels.jsonl")
    llm = CaptureLLM(gw, labeller)
    agent = make_capturing_agent(llm, env)
    q = {"id": "q9", "question": "What does TileAttn reduce and how fast is it?", "type": "multi_part",
         "answerable": True, "doc_split": "train", "evidence": [{"filename": "a.pdf", "page": 1}]}
    llm.begin(q)
    result = agent.run(q["question"], max_rounds=2)
    assert [st["round"] for st in llm.states] == [1, 2]  # insufficient -> refine -> second evaluate
    assert result.retrieval_rounds == 2
    assert "answer step skipped" in result.answer  # no answer-model call during capture
    assert all(st["messages"][0]["content"].startswith(EVALUATE_SYSTEM) for st in llm.states)
    return aliases, llm, labeller


def test_capture_local_loop_uses_production_models(tmp_path, monkeypatch):
    aliases, llm, labeller = _run_capture(tmp_path, monkeypatch, "general", "judge-4b")
    assert set(aliases) == {"general", "judge-4b"}  # never the paid/limited teacher
    assert [st["loop_verdict"]["sufficient"] for st in llm.states] == [False, True]
    assert not any(labeller.has(st["messages"]) for st in llm.states)


def test_capture_teacher_loop_caches_verdicts_as_labels(tmp_path, monkeypatch):
    aliases, llm, labeller = _run_capture(tmp_path, monkeypatch, "teacher", "teacher")
    assert set(aliases) == {"teacher"}
    assert all(labeller.has(st["messages"]) for st in llm.states)  # s06 has nothing left to do for these
    # identical evidence in both rounds -> the cached label is reused, not asked again
    assert sum(1 for m in aliases if m == "teacher") >= 2


def test_swap_unrelated_works_when_retrieval_drifted_across_topics():
    """Evidence already mixing both topics must not block the swap: the question's own topic decides."""
    mixed = build_state(QUESTION, [chunk(1, page=2), chunk(20, filename="b.pdf", page=1, doc="docB")],
                        round_=1, variant="original")
    pool = [chunk(30 + i, filename="c.pdf", page=i, doc="docB") for i in range(3)]
    topic_of = {"docA": "attention", "docB": "biology"}
    v = swap_unrelated(mixed, QUESTION, pool, topic_of, random.Random(0))
    assert v is not None and {c["document_id"] for c in v["chunks"]} == {"docB"}


# ------------------------------------------------------------------ span labels
SPAN_Q = {"id": "q2", "question": "What does TileAttn reduce and how fast is it?", "type": "multi_part",
          "answerable": True, "doc_split": "test", "evidence": [{"filename": "a.pdf", "page": 2}],
          "parts": [{"text": "what it reduces", "spans": ["reduces GPU memory by computing attention in tiles"]},
                    {"text": "how fast it is", "spans": ["2.1x faster than standard attention"]}]}


def test_span_verdict_requires_every_part():
    both = build_state(SPAN_Q, [chunk(1, page=2, text="TileAttn reduces GPU\nmemory by computing attention in tiles."),
                                chunk(2, page=3, text="It is 2.1x faster than standard  attention."),
                                chunk(3, page=9, text="unrelated")], round_=1, variant="original")
    from rpjudge.spans import span_verdict

    v = span_verdict(both, SPAN_Q)
    assert v["sufficient"] and v["relevant_source_ids"] == ["S1", "S2"] and v["missing_information"] == []
    one = build_state(SPAN_Q, [chunk(1, page=2, text="TileAttn reduces GPU memory by computing attention in tiles.")],
                      round_=1, variant="drop_gold")
    v = span_verdict(one, SPAN_Q)
    assert not v["sufficient"] and v["missing_information"] == ["how fast it is"] and v["relevant_source_ids"] == ["S1"]


def test_span_normalisation_and_unanswerable():
    from rpjudge.spans import contains, span_verdict

    assert contains("uses 9× less mem-\nory — overall", "9× less memory - overall")
    assert not contains("abc", "")
    unans = {"id": "u", "question": "What learning rate?", "answerable": False, "evidence": []}
    s = build_state({**unans, "doc_split": "test"}, [chunk(1)], round_=1, variant="original")
    assert span_verdict(s, unans)["sufficient"] is False
    assert span_verdict(s, {**QUESTION}) is None  # answerable but no spans -> cannot label


# ------------------------------------------------------------------ rate limits
def test_pacer_waits_for_the_minute_window():
    from rpjudge.gateway import Pacer

    clock = [0.0]
    slept = []

    def sleep(sec):
        slept.append(sec)
        clock[0] += sec

    p = Pacer(1000, sleep=sleep, clock=lambda: clock[0])
    r = p.acquire(600)
    p.settle(r, 700)
    p.acquire(200)  # 900 <= 1000: no wait
    assert slept == []
    p.acquire(300)  # would be 1200: wait until the first entry leaves the window
    assert slept and clock[0] >= 60


def test_daily_cap_stops_instead_of_retrying():
    from rpjudge.gateway import DailyLimitReached

    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(503, json={"error": {"code": "provider_rate_limited", "message":
                              "provider HTTP 429: Rate limit reached for model openai/gpt-oss-120b on tokens per day "
                              "(TPD): Limit 200000, Used 199500"}})

    with pytest.raises(DailyLimitReached):
        _gateway(handler).chat("analysis", [{"role": "user", "content": "x"}])
    assert len(calls) == 1


def test_perturbations_accept_pool_chunks_without_scores():
    """Regression: chunks from data/chunks/*.jsonl have no 'score' (crashed add_gold in the first full run)."""
    s = build_state(QUESTION, [chunk(1, page=1), chunk(4, page=5)], round_=1, variant="original")
    pool = [{k: v for k, v in chunk(i, page=p).items() if k != "score"} for i, p in ((2, 2), (3, 3))]
    pool += [{k: v for k, v in chunk(30, filename="b.pdf", page=1, doc="docB").items() if k != "score"}]
    v = add_gold(s, QUESTION, pool, max_chunks=3)
    assert v is not None and {2, 3} & {c["page"] for c in v["chunks"]}
    out = perturb(s, QUESTION, pool, {"docA": "attention", "docB": "biology"}, 6, random.Random(0), per_state=4)
    assert out and all("score" in c for v in out for c in v["chunks"])
