from datetime import date


def build_rag_prompt(
    question: str,
    chunks: list[dict],
    ticker: str,
    as_of_date: date,
) -> str:
    """
    Build the prompt sent to the LLM.
    Each chunk is shown with its document_id and page number as citation anchor.
    """
    if not chunks:
        context = "Relevant documents: none found."
    else:
        parts = []
        for i, c in enumerate(chunks, start=1):
            parts.append(
                f"[{i}] Source: {c['document_id']}, page {c['page_start']}\n"
                f"{c['text'].strip()}"
            )
        context = "\n\n".join(parts)

    return f"""You are a financial analyst assistant. Answer the question using ONLY the provided source excerpts.

Company: {ticker}
As of date: {as_of_date}

--- SOURCE EXCERPTS ---
{context}
--- END OF EXCERPTS ---

Rules:
1. Base your answer strictly on the excerpts above.
2. Cite sources as [1], [2], etc. where relevant.
3. If the excerpts do not contain enough information, say: "В доступных документах недостаточно информации для ответа на этот вопрос."
4. Do not invent numbers or facts not present in the excerpts.
5. Answer in the same language as the question.
6. OCR artifact: 4-digit RSBU codes (1100–1700 for balance, 2110–2400 for P&L) may appear before values. Example: "2400 683 582" → value is 683 582 тыс. руб., code is 2400. Strip the code when reporting the value.
7. Values are in thousands of rubles (тыс. руб.) unless stated otherwise.
8. If you find relevant numbers in the excerpts, always report them even if the text is noisy.

Question: {question}

Answer:"""
