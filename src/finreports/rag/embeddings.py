"""
Local embeddings via sentence-transformers (multilingual-e5-small).
No API key needed, works offline, good quality for Russian text.

Model is downloaded once to ~/.cache/huggingface on first use.
"""
from __future__ import annotations

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        # 470MB, supports Russian, 384-dim
        _model = SentenceTransformer("intfloat/multilingual-e5-small")
    return _model


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """
    Embed a list of texts locally.
    multilingual-e5-small expects "passage: " prefix for documents.
    """
    model = _get_model()
    prefixed = [f"passage: {t}" for t in texts]
    vectors = model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 10,
    )
    return [v.tolist() for v in vectors]


def embed_query(text: str) -> list[float]:
    """
    Embed a single query.
    multilingual-e5-small expects "query: " prefix for questions.
    """
    model = _get_model()
    vector = model.encode(
        f"query: {text}",
        normalize_embeddings=True,
    )
    return vector.tolist()


# Dimension for multilingual-e5-small
EMBEDDING_DIM = 384
