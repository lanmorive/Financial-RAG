from datetime import date

from finreports.config import RAG_TOP_K
from finreports.rag.embeddings import embed_query
from finreports.rag.vector_store import search

# How many candidates to fetch from FAISS before reranking.
# More candidates = better recall for reranker, but slower.
FAISS_FETCH_K = 20


def retrieve(
    question: str,
    ticker: str,
    as_of_date: date,
    top_k: int = RAG_TOP_K,
    rerank: bool = True,
) -> list[dict]:
    """
    Two-stage retrieval:
      1. FAISS vector search → FAISS_FETCH_K candidates
      2. CrossEncoder reranker → top_k final results  (if rerank=True)

    All returned chunks satisfy:
      - ticker == requested ticker
      - available_from <= as_of_date  (no future information)

    Each result dict has:
      chunk_id, document_id, ticker, page_start, available_from,
      text, score (FAISS cosine), rerank_score (cross-encoder, if reranked)
    """
    query_vec = embed_query(question)

    # Stage 1: broad FAISS retrieval
    fetch_k = FAISS_FETCH_K if rerank else top_k
    candidates = search(query_vec, ticker=ticker, as_of_date=as_of_date, top_k=fetch_k)

    if not candidates:
        return []

    # Stage 2: rerank
    if rerank and len(candidates) > 1:
        from finreports.rag.reranker import rerank as do_rerank
        candidates = do_rerank(question, candidates, top_k=top_k)

    return candidates[:top_k]
