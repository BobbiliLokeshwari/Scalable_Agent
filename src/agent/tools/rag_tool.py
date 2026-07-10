"""RAG pipeline tool.

Registered as a normal tool (id `knowledge.rag_search`) so the retriever can
surface it whenever a user asks a question that documentation -- not an API call
-- should answer ("how do refunds on invoices work?"). It reuses the same
TF-IDF backend as tool retrieval, over a chunked knowledge base, then (with a
real LLM) grounds an answer in the retrieved chunks.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..config import KB_DIR
from ..retriever import make_backend
from ..config import settings


def _chunk(text: str, source: str, size: int = 60) -> list[dict]:
    """Chunk by paragraph, keeping each chunk small and citable."""
    chunks = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if para:
            chunks.append({"source": source, "text": para})
    return chunks


class RAGTool:
    id = "knowledge.rag_search"

    def __init__(self, kb_dir: Path = KB_DIR):
        self._chunks: list[dict] = []
        for md in sorted(Path(kb_dir).glob("*.md")):
            self._chunks.extend(_chunk(md.read_text(encoding="utf-8"), md.stem))
        self._backend = make_backend(settings.retriever_backend)
        if self._chunks:
            self._backend.fit([c["text"] for c in self._chunks])

    def search(self, query: str, k: int = 3) -> dict:
        if not self._chunks:
            return {"answer": "Knowledge base is empty.", "sources": []}
        scores = self._backend.query_scores(query)
        ranked = sorted(zip(self._chunks, scores), key=lambda x: x[1], reverse=True)[:k]
        hits = [{"source": c["source"], "text": c["text"], "score": round(float(s), 3)}
                for c, s in ranked if s > 0]
        return {
            "query": query,
            "retrieved": hits,
            "sources": sorted({h["source"] for h in hits}),
        }
