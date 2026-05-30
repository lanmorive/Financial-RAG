from datetime import date

import pandas as pd

from finreports.config import FEATURES_ASOF_PATH
from finreports.database import get_session
from finreports.features.ratios import compute_ratios
from finreports.models import DocumentRegistry
from finreports.timeaware.asof import get_allowed_facts, get_allowed_documents


def build_features_for_ticker(ticker: str, as_of_date: date) -> dict | None:
    """
    Build a single feature row for a ticker as of a given date.

    Only uses facts from documents with available_from <= as_of_date.
    When a ticker has multiple reports available, picks the most recent
    period_end per metric.

    Returns a flat dict or None if no data available.
    """
    with get_session() as session:
        facts = get_allowed_facts(session, ticker, as_of_date)

    if not facts:
        return None

    # Deduplicate: keep the most recent value per metric
    # (facts are ordered by available_from desc, period_end desc)
    seen: set[str] = set()
    latest: dict[str, float | None] = {}
    source_docs: set[str] = set()

    for f in facts:
        if f.metric not in seen:
            seen.add(f.metric)
            latest[f.metric] = f.value
            source_docs.add(f.document_id)

    ratios = compute_ratios(latest)

    row = {
        "ticker": ticker.upper(),
        "as_of_date": as_of_date,
        # Raw metrics
        "revenue": latest.get("revenue"),
        "cost_of_sales": latest.get("cost_of_sales"),
        "gross_profit": latest.get("gross_profit"),
        "operating_income": latest.get("operating_income"),
        "net_income": latest.get("net_income"),
        "ebt": latest.get("ebt"),
        "total_assets": latest.get("total_assets"),
        "current_assets": latest.get("current_assets"),
        "non_current_assets": latest.get("non_current_assets"),
        "equity": latest.get("equity"),
        "current_liabilities": latest.get("current_liabilities"),
        "non_current_liabilities": latest.get("non_current_liabilities"),
        "debt_long_term": latest.get("debt_long_term"),
        "debt_short_term": latest.get("debt_short_term"),
        "cash": latest.get("cash"),
        "retained_earnings": latest.get("retained_earnings"),
        # Ratios
        **ratios,
        # Metadata
        "source_documents": ",".join(sorted(source_docs)),
    }
    return row


def build_features_asof(as_of_date: date) -> pd.DataFrame:
    """
    Build features_asof table for all registered tickers as of a given date.
    Saves result to parquet and returns the DataFrame.
    """
    with get_session() as session:
        docs = get_allowed_documents(session, as_of_date)

    tickers = sorted({d.ticker for d in docs})

    rows = []
    for ticker in tickers:
        row = build_features_for_ticker(ticker, as_of_date)
        if row:
            rows.append(row)
            print(f"  [{ticker}] built features ({len([v for v in row.values() if v is not None])} non-null fields)")
        else:
            print(f"  [{ticker}] no facts available")

    if not rows:
        print("  No features to build.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    FEATURES_ASOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURES_ASOF_PATH, index=False)
    print(f"\nSaved → {FEATURES_ASOF_PATH}")
    return df
