"""
FAISS-based vector store for RAG chunks.

Layout on disk:
  data/processed/faiss/
    index.faiss   — the FAISS index (Inner Product on L2-normalised vectors ≈ cosine)
    metadata.json — list of {chunk_id, document_id, ticker, page_start,
                              available_from, text} in index order
"""
import json
from datetime import date
from pathlib import Path

import faiss
import numpy as np

from finreports.config import PROCESSED_DIR

_INDEX_DIR = PROCESSED_DIR / "faiss"
_INDEX_PATH = _INDEX_DIR / "index.faiss"
_META_PATH = _INDEX_DIR / "metadata.json"

# Loaded dynamically from embeddings module to stay in sync
def _get_dim() -> int:
    from finreports.rag.embeddings import EMBEDDING_DIM
    return EMBEDDING_DIM


def _ensure_dir() -> None:
    _INDEX_DIR.mkdir(parents=True, exist_ok=True)


# ── Build ──────────────────────────────────────────────────────────────────────

def build_index(
    chunk_ids: list[str],
    embeddings: list[list[float]],
    metadata: list[dict],
) -> None:
    """
    Build a FAISS IndexFlatIP index from embeddings and save to disk.
    Uses Inner Product on L2-normalised vectors = cosine similarity.
    """
    _ensure_dir()

    vectors = np.array(embeddings, dtype=np.float32)
    # L2-normalise so inner product == cosine similarity
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(_get_dim())
    index.add(vectors)

    faiss.write_index(index, str(_INDEX_PATH))

    with open(_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, default=str)

    print(f"FAISS index saved: {index.ntotal} vectors → {_INDEX_PATH}")


# ── Search ─────────────────────────────────────────────────────────────────────

def load_index() -> tuple[faiss.Index, list[dict]]:
    """Load FAISS index and metadata from disk."""
    if not _INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {_INDEX_PATH}. "
            "Run: finreports build-rag-index"
        )
    index = faiss.read_index(str(_INDEX_PATH))
    with open(_META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


def search(
    query_embedding: list[float],
    ticker: str,
    as_of_date: date,
    top_k: int = 5,
) -> list[dict]:
    """
    Find the top-k most relevant chunks for a query.

    Applies two filters AFTER vector search (metadata filtering):
      - ticker must match
      - available_from <= as_of_date  (time-aware, no leakage)

    Returns list of result dicts sorted by score descending.
    """
    index, metadata = load_index()

    # Over-fetch to account for filtered-out entries
    fetch_k = min(top_k * 10, index.ntotal)

    query_vec = np.array([query_embedding], dtype=np.float32)
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, fetch_k)

    results = []
    as_of = as_of_date if isinstance(as_of_date, date) else date.fromisoformat(str(as_of_date))

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        meta = metadata[idx]
        # Time-aware filter
        avail = date.fromisoformat(meta["available_from"][:10])
        if avail > as_of:
            continue
        # Ticker filter
        if meta["ticker"].upper() != ticker.upper():
            continue
        results.append({**meta, "score": float(score)})
        if len(results) >= top_k:
            break

    return results


def index_exists() -> bool:
    return _INDEX_PATH.exists() and _META_PATH.exists()
