"""Semantic tool retrieval -- the core answer to "too many tools degrade accuracy".

Instead of binding all N tools to the LLM, we index every tool once and, per user
turn, retrieve only the top-k most relevant ones. The LLM then chooses among ~8
tools, not 500. Retrieval cost is O(log N) / sublinear and, crucially, the LLM's
selection accuracy stays flat as the catalog grows.

Two-stage funnel:
  1. (optional) route to the top-k *domains* -> shrinks the candidate pool.
  2. rank individual tools within those domains by semantic similarity.

Backends are pluggable behind `EmbeddingBackend`:
  * TfidfBackend  -- default. Pure scikit-learn, no downloads, works offline and
    behind the corporate TLS proxy on the target machine. Great lexical+semantic
    baseline for short, keyword-rich API descriptions.
  * DenseBackend  -- optional sentence-transformers embeddings for fuzzier
    paraphrase matching, used automatically when RETRIEVER_BACKEND=dense and the
    model is available. Same interface, so nothing else changes.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import settings
from .registry import Tool, ToolRegistry


@dataclass
class Retrieved:
    tool: Tool
    score: float


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #
class EmbeddingBackend:
    def fit(self, corpus: list[str]) -> None: ...
    def query_scores(self, text: str) -> list[float]:
        """Similarity of `text` against every fitted corpus doc (same order)."""
        raise NotImplementedError


class TfidfBackend(EmbeddingBackend):
    """Offline TF-IDF + cosine similarity. Deterministic, no network."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english",
            ngram_range=(1, 2), sublinear_tf=True,
        )
        self._matrix = None

    def fit(self, corpus: list[str]) -> None:
        self._matrix = self._vectorizer.fit_transform(corpus)

    def query_scores(self, text: str) -> list[float]:
        from sklearn.metrics.pairwise import cosine_similarity

        q = self._vectorizer.transform([text])
        return cosine_similarity(q, self._matrix)[0].tolist()


class DenseBackend(EmbeddingBackend):
    """Optional dense embeddings via sentence-transformers (if installed)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)
        self._emb = None

    def fit(self, corpus: list[str]) -> None:
        self._emb = self._model.encode(corpus, normalize_embeddings=True)

    def query_scores(self, text: str) -> list[float]:
        import numpy as np

        q = self._model.encode([text], normalize_embeddings=True)
        return (self._emb @ q[0]).tolist()


def make_backend(name: str) -> EmbeddingBackend:
    if name == "dense":
        try:
            return DenseBackend()
        except Exception:  # pragma: no cover - fall back gracefully
            return TfidfBackend()
    return TfidfBackend()


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #
class ToolRetriever:
    def __init__(self, registry: ToolRegistry, backend: EmbeddingBackend | None = None):
        self.registry = registry
        self.backend = backend or make_backend(settings.retriever_backend)
        self._tools: list[Tool] = []
        self._domain_backend = make_backend(settings.retriever_backend)
        self._domains: list[str] = []
        self._build()

    def _build(self) -> None:
        self._tools = self.registry.all()
        self.backend.fit([t.searchable_text() for t in self._tools])

        # domain-level index: aggregate each domain's tool text into one doc
        self._domains = self.registry.domains()
        domain_docs = []
        for d in self._domains:
            tools = self.registry.by_domain(d)
            domain_docs.append(d.replace("_", " ") + " " + " ".join(t.searchable_text() for t in tools))
        self._domain_backend.fit(domain_docs)

    def reindex(self) -> None:
        """Call after adding tools at runtime (hot-reloading a new collection)."""
        self._build()

    # ---- retrieval ----------------------------------------------------
    def route_domains(self, query: str, k: int | None = None) -> list[str]:
        k = k or settings.top_k_domains
        scores = self._domain_backend.query_scores(query)
        ranked = sorted(zip(self._domains, scores), key=lambda x: x[1], reverse=True)
        return [d for d, s in ranked[:k] if s > 0]

    def retrieve(self, query: str, k: int | None = None,
                 hierarchical: bool = True) -> list[Retrieved]:
        """Return the top-k tools for a query.

        With `hierarchical`, first narrow to the top domains, then rank tools --
        this is what keeps the candidate set tiny as N grows into the thousands.
        """
        k = k or settings.top_k_tools
        scores = self.backend.query_scores(query)
        pairs = list(zip(self._tools, scores))

        if hierarchical:
            top_domains = set(self.route_domains(query))
            if top_domains:
                filtered = [(t, s) for t, s in pairs if t.domain in top_domains]
                # keep the global best too, so a great single hit outside the top
                # domains is never lost (guards against domain-routing mistakes)
                if filtered:
                    pairs = filtered + sorted(pairs, key=lambda x: x[1], reverse=True)[:2]

        ranked = sorted(pairs, key=lambda x: x[1], reverse=True)
        seen, out = set(), []
        for tool, score in ranked:
            if tool.id in seen:
                continue
            seen.add(tool.id)
            out.append(Retrieved(tool=tool, score=round(float(score), 4)))
            if len(out) >= k:
                break
        return out
