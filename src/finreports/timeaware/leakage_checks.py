from datetime import date

from finreports.database import get_session
from finreports.models import FinancialFact, DocumentChunk


def check_facts_leakage(as_of_date: date) -> list[str]:
    """
    Verify no financial fact has available_from > as_of_date
    in the current features snapshot.

    Returns list of violation descriptions (empty = no leakage).
    """
    violations = []
    with get_session() as session:
        leaking = (
            session.query(FinancialFact)
            .filter(FinancialFact.available_from > as_of_date)
            .all()
        )
    for f in leaking:
        violations.append(
            f"LEAKAGE: fact '{f.metric}' for {f.ticker} "
            f"available_from={f.available_from} > as_of_date={as_of_date} "
            f"(document: {f.document_id})"
        )
    return violations


def check_chunks_leakage(as_of_date: date) -> list[str]:
    """
    Verify no RAG chunk has available_from > as_of_date.
    Returns list of violation descriptions (empty = no leakage).
    """
    violations = []
    with get_session() as session:
        leaking = (
            session.query(DocumentChunk)
            .filter(DocumentChunk.available_from > as_of_date)
            .all()
        )
    for c in leaking:
        violations.append(
            f"LEAKAGE: chunk {c.chunk_id} for {c.ticker} "
            f"available_from={c.available_from} > as_of_date={as_of_date}"
        )
    return violations


def leakage_demo(ticker: str, as_of_date: date) -> dict:
    """
    Show the difference between naive (period_end) and correct (available_from) filtering.
    Demonstrates why available_from matters.
    """
    with get_session() as session:
        all_facts = (
            session.query(FinancialFact)
            .filter(FinancialFact.ticker == ticker.upper())
            .all()
        )

    naive = [f for f in all_facts if f.period_end <= as_of_date]
    correct = [f for f in all_facts if f.available_from <= as_of_date]
    leaked = [f for f in naive if f not in correct]

    return {
        "as_of_date": as_of_date,
        "ticker": ticker,
        "naive_count": len(naive),
        "correct_count": len(correct),
        "leaked_count": len(leaked),
        "leaked_facts": [
            {
                "metric": f.metric,
                "period_end": f.period_end,
                "available_from": f.available_from,
                "value": f.value,
            }
            for f in leaked
        ],
    }
