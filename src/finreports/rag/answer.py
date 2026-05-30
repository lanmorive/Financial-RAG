import os
from datetime import date

import openai

from finreports.config import OPENAI_CHAT_MODEL
from finreports.database import get_session
from finreports.models import RagAnswer
from finreports.rag.citations import extract_citations
from finreports.rag.prompts import build_rag_prompt
from finreports.rag.retriever import retrieve


def ask(
    question: str,
    ticker: str,
    as_of_date: date,
    top_k: int = 5,
) -> dict:
    """
    Full RAG pipeline:
      1. Retrieve relevant chunks (time-aware)
      2. Build prompt
      3. Call GPT-4o
      4. Extract citations
      5. Log to DB

    Returns dict with: answer, citations, retrieved_chunks, question, ticker, as_of_date
    """
    # 1. Retrieve
    chunks = retrieve(question, ticker=ticker, as_of_date=as_of_date, top_k=top_k)

    # 2. Build prompt
    prompt = build_rag_prompt(question, chunks, ticker=ticker, as_of_date=as_of_date)

    # 3. LLM call
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    from finreports.config import OPENAI_API_BASE_URL
    client = openai.OpenAI(api_key=api_key, base_url=OPENAI_API_BASE_URL)
    response = client.chat.completions.create(
        model=OPENAI_CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    answer_text = response.choices[0].message.content.strip()

    # 4. Citations
    citations = extract_citations(answer_text, chunks)

    # 5. Log to DB
    result = {
        "question": question,
        "ticker": ticker,
        "as_of_date": as_of_date,
        "answer": answer_text,
        "citations": citations,
        "retrieved_chunks": [c["chunk_id"] for c in chunks],
        "model": OPENAI_CHAT_MODEL,
    }

    with get_session() as session:
        session.add(RagAnswer(
            question=question,
            ticker=ticker,
            as_of_date=as_of_date,
            answer=answer_text,
            citations=citations,
            retrieved_chunks=[c["chunk_id"] for c in chunks],
            model=OPENAI_CHAT_MODEL,
            created_at=date.today(),
        ))

    return result
