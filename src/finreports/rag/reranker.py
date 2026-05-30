"""
Cross-encoder reranker for RAG pipeline.

Two-stage retrieval:
  Stage 1: FAISS vector search → top-N candidates (fast, approximate)
  Stage 2: CrossEncoder scores each (query, chunk) pair → top-K final (slow, precise)

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - 22MB, fast CPU inference
  - Trained on MS MARCO passage ranking
  - Works well for Russian via multilingual transfer
"""
from __future__ import annotations

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        # mMARCO multilingual reranker — supports Russian
        _reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    return _reranker


def rerank(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    """
    Re-score chunks using cross-encoder and return top_k best.

    Args:
        question: the user query
        chunks: list of chunk dicts from FAISS (must have 'text' key)
        top_k: how many to return after reranking

    Returns:
        top_k chunks sorted by reranker score descending,
        each chunk gets a new 'rerank_score' field.
    """
    if not chunks:
        return []

    model = _get_reranker()

    pairs = [(question, c["text"]) for c in chunks]
    scores = model.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    reranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:top_k]
