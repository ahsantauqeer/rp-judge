"""Client for the LLMOps gateway (OpenAI-compatible /v1/chat/completions plus `llmops` metadata).

All model calls in this project go through the gateway, so teacher labelling, judge evaluation
and ResearchPilot itself are measured the same way. Rules that matter for correctness:
  * allow_fallback=False by default: a teacher label or a judge result must come from the named
    model, never silently from the local 4B fallback. Any fallback raises.
  * Groq free-tier limits are per model: 8K tokens/minute and 200K tokens/day. Calls to the Groq
    aliases are paced client-side under the per-minute limit, and hitting the DAILY limit raises
    DailyLimitReached so a run stops cleanly and resumes the next day instead of burning retries.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import httpx

from rpjudge.config import get_config

RETRY_STATUS = {429, 502, 503}
DAILY = re.compile(r"per day|\(TPD\)|\(RPD\)", re.IGNORECASE)


class GatewayError(RuntimeError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"gateway HTTP {status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class DailyLimitReached(GatewayError):
    """The provider's daily token/request quota is used up. Stop and resume tomorrow."""


@dataclass
class Completion:
    content: str
    model_id: str
    provider_model: str
    latency_ms: float  # measured by the gateway (excludes client HTTP overhead)
    client_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    fallback_used: bool
    cache_hit: bool
    raw_meta: dict = field(default_factory=dict)


class Pacer:
    """Sliding 60-second token window per alias, shared by threads."""

    def __init__(self, tokens_per_minute: int, sleep=time.sleep, clock=time.monotonic):
        self.tpm = tokens_per_minute
        self.window: deque[list] = deque()  # [timestamp, tokens]
        self.lock = threading.Lock()
        self._sleep, self._clock = sleep, clock

    def _used(self, now: float) -> int:
        while self.window and now - self.window[0][0] >= 60:
            self.window.popleft()
        return sum(t for _, t in self.window)

    def acquire(self, estimate: int) -> list:
        """Block until `estimate` tokens fit in the last minute; returns the reservation."""
        estimate = min(estimate, self.tpm)
        while True:
            with self.lock:
                now = self._clock()
                if self._used(now) + estimate <= self.tpm:
                    entry = [now, estimate]
                    self.window.append(entry)
                    return entry
                wait = 60 - (now - self.window[0][0]) + 0.5
            self._sleep(max(0.5, wait))

    def settle(self, entry: list, actual: int) -> None:
        """Replace a reservation with the real token count once known."""
        with self.lock:
            entry[1] = max(entry[1], actual)  # Groq appears to count max_tokens up front: never release early


def estimate_tokens(messages: list[dict], max_tokens: int | None) -> int:
    chars = sum(len(m["content"]) for m in messages)
    return int(chars / 3.2) + min(max_tokens or 512, 900)


class Gateway:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, *, timeout_s: float = 600,
                 max_retries: int = 6, transport: httpx.BaseTransport | None = None, sleep=time.sleep):
        cfg = get_config()
        key = api_key if api_key is not None else cfg.gateway_api_key
        if not key:
            raise RuntimeError("RPJ_GATEWAY_API_KEY is not set (create a key with the gateway's admin API)")
        self.client = httpx.Client(base_url=(base_url or cfg.gateway_url).rstrip("/"), timeout=timeout_s,
                                   headers={"Authorization": f"Bearer {key}"}, transport=transport)
        self.max_retries = max_retries
        self._sleep = sleep
        paced = {a.strip() for a in cfg.paced_aliases.split(",") if a.strip()}
        self.pacers = {a: Pacer(cfg.groq_tokens_per_minute, sleep=sleep) for a in paced}

    def chat(self, alias: str, messages: list[dict], *, temperature: float = 0.0, seed: int | None = None,
             max_tokens: int | None = 1024, json_mode: bool = True, reasoning_effort: str | None = None,
             allow_fallback: bool = False, cache: bool | None = None,
             deadline_s: float | None = None) -> Completion:
        body: dict = {"model": alias, "messages": messages, "temperature": temperature,
                      "allow_fallback": allow_fallback}
        for k, v in (("seed", seed), ("max_tokens", max_tokens), ("reasoning_effort", reasoning_effort),
                     ("cache", cache), ("deadline_s", deadline_s)):
            if v is not None:
                body[k] = v
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        pacer = self.pacers.get(alias)
        est = estimate_tokens(messages, max_tokens)
        reservation = None

        for attempt in range(self.max_retries + 1):
            if pacer:
                reservation = pacer.acquire(est)
            t0 = time.perf_counter()
            try:
                r = self.client.post("/chat/completions", json=body)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise
                print(f"  gateway unreachable ({type(exc).__name__}); retrying")
                self._sleep(min(60, 5 * 2 ** attempt))
                continue
            client_ms = (time.perf_counter() - t0) * 1000
            if r.status_code == 200:
                data = r.json()
                meta = data.get("llmops", {})
                if meta.get("fallback_used") and not allow_fallback:
                    raise GatewayError(200, "unexpected_fallback", f"served by {meta.get('model_id')}")
                usage = data.get("usage") or {}
                if reservation is not None and usage.get("prompt_tokens") is not None:
                    pacer.settle(reservation, int(usage["prompt_tokens"]) + int(usage.get("completion_tokens") or 0))
                return Completion(
                    content=data["choices"][0]["message"]["content"] or "",
                    model_id=meta.get("model_id", ""), provider_model=meta.get("provider_model", ""),
                    latency_ms=float(meta.get("latency_ms", client_ms)), client_ms=client_ms,
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                    fallback_used=bool(meta.get("fallback_used")), cache_hit=bool(meta.get("cache_hit")),
                    raw_meta=meta,
                )
            try:
                err = r.json().get("error", {})
            except ValueError:
                err = {}
            code, msg = err.get("code", "unknown"), err.get("message", r.text[:300])
            if DAILY.search(msg or ""):
                raise DailyLimitReached(r.status_code, code, msg)
            transient = r.status_code in RETRY_STATUS and code not in ("provider_model_not_found", "provider_auth_failed")
            if transient and attempt < self.max_retries:
                wait = float(r.headers.get("Retry-After") or 0) or min(120, 10 * 2 ** attempt)
                print(f"  {code} from gateway; waiting {wait:.0f}s (attempt {attempt + 1}/{self.max_retries})")
                self._sleep(wait)
                continue
            raise GatewayError(r.status_code, code, msg)
        raise AssertionError("unreachable")

    def close(self) -> None:
        self.client.close()
