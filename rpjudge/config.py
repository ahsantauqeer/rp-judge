"""Project settings, read from environment variables prefixed RPJ_ or from `.env`.

The retrieval settings MUST match the ResearchPilot configuration the judge will serve in
(the student only ever sees inputs shaped like these), so they are set here once and used by
capture, perturbation and evaluation alike.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="RPJ_", extra="ignore")

    # --- sibling projects ---
    researchpilot_dir: Path = ROOT.parent / "AIauto" / "researchpilot"
    gateway_url: str = "http://127.0.0.1:8100/v1"
    gateway_api_key: str = ""

    # --- teacher (gpt-oss-120b on Groq, through the gateway's `analysis` alias) ---
    teacher_alias: str = "analysis"
    teacher_reasoning_effort: str = "medium"  # labelling is offline, so spend more than the gateway's "low"
    planner_reasoning_effort: str | None = None  # question writing: the helper alias sets its own default
    prompt_version: str = "eval-v1"  # bump whenever EVALUATE_SYSTEM or the schema changes
    seed: int = 42

    # --- budget split (Groq free tier: 200K tokens/day and 8K tokens/min PER MODEL) ---
    # gpt-oss-120b (teacher) is used ONLY for labels; qwen3.8-27b (helper) writes questions.
    helper_alias: str = "helper"
    # Capture drives ResearchPilot's loop with the local models it runs in production (v0.1):
    # 4B for plan/refine and the 4B judge for the round-1 verdict. No Groq quota is used.
    capture_plan_alias: str = "general"
    capture_judge_alias: str = "judge-4b"
    groq_tokens_per_minute: int = 7000  # client-side pacing, under Groq's 8K TPM
    paced_aliases: str = "analysis,helper"

    # --- ResearchPilot retrieval settings (must match the deployment the judge serves) ---
    top_k: int = 5
    max_rounds: int = 2
    max_queries: int = 3
    max_context_chunks: int = 6
    use_hybrid: bool = True
    use_rerank: bool = True  # system F: agentic + hybrid + rerank
    rerank_candidates: int = 20
    chunk_size: int = 800
    chunk_overlap: int = 150
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- dataset ---
    dataset_name: str = "judge-data-v1"
    data_dir: Path | None = None  # default: <project>/data
    results_dir: Path | None = None  # default: <project>/results

    @property
    def data(self) -> Path:
        return Path(self.data_dir) if self.data_dir else ROOT / "data"

    @property
    def splits_dir(self) -> Path:
        return self.data / "splits" / self.dataset_name

    @property
    def results(self) -> Path:
        return Path(self.results_dir) if self.results_dir else ROOT / "results"

    def rp_settings(self, **overrides):
        """A ResearchPilot Settings object with this project's retrieval configuration."""
        from rpjudge.rp import Settings

        values = dict(
            _env_file=None, llm_api_key="unused-here", top_k=self.top_k, max_rounds=self.max_rounds,
            max_queries=self.max_queries, max_context_chunks=self.max_context_chunks, use_hybrid=self.use_hybrid,
            use_rerank=self.use_rerank, rerank_candidates=self.rerank_candidates, chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap, embedding_model=self.embedding_model,
            reranker_model=self.reranker_model, collection_name="rpjudge", pdf_dir=str(self.data / "pdf_copies"),
        )
        values.update(overrides)
        return Settings(**values)


@lru_cache
def get_config() -> Config:
    return Config()
