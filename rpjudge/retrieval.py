"""Open one split's ResearchPilot retrieval stack (embedder, store, BM25, reranker, agent)."""

from __future__ import annotations

from dataclasses import dataclass

import rpjudge.rp  # noqa: F401  (must come first: puts ResearchPilot's app/ on sys.path)
from rpjudge.config import get_config


@dataclass
class SplitEnv:
    split: str
    settings: object
    store: object
    embedder: object
    retriever: object | None = None

    def close(self) -> None:
        try:
            self.store.client.close()
        except Exception:  # noqa: BLE001
            pass


_MODELS: dict[str, object] = {}


def _embedder(name: str):
    from app.embeddings import SentenceTransformerEmbedder

    if name not in _MODELS:
        _MODELS[name] = SentenceTransformerEmbedder(name)
    return _MODELS[name]


def _reranker(name: str):
    from app.embeddings import CrossEncoderReranker

    key = "rerank:" + name
    if key not in _MODELS:
        _MODELS[key] = CrossEncoderReranker(name)
    return _MODELS[key]


def open_split(split: str, with_agent: bool = True) -> SplitEnv:
    from app.retrieval import BM25Index, RetrievalConfig, Retriever
    from app.vector_store import VectorStore

    cfg = get_config()
    path = cfg.data / "qdrant" / split
    path.mkdir(parents=True, exist_ok=True)
    s = cfg.rp_settings(qdrant_path=str(path))
    emb = _embedder(s.embedding_model)
    store = VectorStore.from_settings(s, emb.dimension, emb.model_name, path=str(path))
    env = SplitEnv(split, s, store, emb)
    if with_agent:
        reranker = _reranker(s.reranker_model) if s.use_rerank else None
        env.retriever = Retriever(store, emb, RetrievalConfig(s.top_k, s.use_hybrid, s.use_rerank,
                                                              s.rerank_candidates), reranker, BM25Index(store))
    return env
