import re


def extract_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """
    Parse [N] references from the answer text and return the corresponding
    chunk metadata as a citation list.
    """
    # Support both ASCII [1] and unicode 【1】 citation formats
    cited_indices = set(
        int(m) - 1
        for m in re.findall(r"[\[【](\d+)[\]】]", answer)
    )
    citations = []
    for idx in sorted(cited_indices):
        if 0 <= idx < len(chunks):
            c = chunks[idx]
            citations.append({
                "ref": idx + 1,
                "chunk_id": c["chunk_id"],
                "document_id": c["document_id"],
                "page": c["page_start"],
                "score": round(c.get("score", 0.0), 4),
                "text_preview": c["text"][:150].replace("\n", " "),
            })
    return citations
