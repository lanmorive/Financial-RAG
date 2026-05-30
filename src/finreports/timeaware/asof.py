from datetime import date

from sqlalchemy.orm import Session

from finreports.models import DocumentRegistry, FinancialFact, DocumentChunk


def get_allowed_documents(session: Session, as_of_date: date) -> list[DocumentRegistry]:
    """Return documents available on or before as_of_date."""
    return (
        session.query(DocumentRegistry)
        .filter(DocumentRegistry.available_from <= as_of_date)
        .all()
    )


def get_allowed_documents_for_ticker(
    session: Session, ticker: str, as_of_date: date
) -> list[DocumentRegistry]:
    """Return documents for a specific ticker available on or before as_of_date."""
    return (
        session.query(DocumentRegistry)
        .filter(
            DocumentRegistry.ticker == ticker.upper(),
            DocumentRegistry.available_from <= as_of_date,
        )
        .order_by(DocumentRegistry.available_from.desc())
        .all()
    )


def get_allowed_facts(
    session: Session, ticker: str, as_of_date: date
) -> list[FinancialFact]:
    """
    Return financial facts for a ticker that were available on as_of_date.

    Key rule: available_from <= as_of_date
    This means we only use facts from reports that had been published by that date.
    """
    return (
        session.query(FinancialFact)
        .filter(
            FinancialFact.ticker == ticker.upper(),
            FinancialFact.available_from <= as_of_date,
        )
        .order_by(FinancialFact.available_from.desc(), FinancialFact.period_end.desc())
        .all()
    )


def get_latest_fact(
    session: Session, ticker: str, metric: str, as_of_date: date
) -> FinancialFact | None:
    """
    Return the most recent value of a metric for a ticker as of a given date.
    'Most recent' = latest period_end among available_from <= as_of_date.
    """
    return (
        session.query(FinancialFact)
        .filter(
            FinancialFact.ticker == ticker.upper(),
            FinancialFact.metric == metric,
            FinancialFact.available_from <= as_of_date,
        )
        .order_by(FinancialFact.period_end.desc())
        .first()
    )


def get_allowed_chunks(
    session: Session, ticker: str, as_of_date: date
) -> list[DocumentChunk]:
    """Return RAG chunks for a ticker available on as_of_date."""
    return (
        session.query(DocumentChunk)
        .filter(
            DocumentChunk.ticker == ticker.upper(),
            DocumentChunk.available_from <= as_of_date,
        )
        .all()
    )
