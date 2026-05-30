from finreports.models import FinancialFact


def validate_facts(facts: list[FinancialFact]) -> list[str]:
    """
    Sanity-check a list of extracted facts.
    Returns list of warning strings (empty = all good).
    """
    warnings = []
    seen = {}

    for f in facts:
        # Duplicate metric in same document
        key = (f.document_id, f.metric)
        if key in seen:
            warnings.append(
                f"Duplicate metric '{f.metric}' in '{f.document_id}' "
                f"(pages {seen[key]} and {f.source_page})"
            )
        else:
            seen[key] = f.source_page

        # Value sanity
        if f.value is None:
            warnings.append(f"Null value for '{f.metric}' in '{f.document_id}'")
            continue

        # Revenue should be positive
        if f.metric == "revenue" and f.value <= 0:
            warnings.append(
                f"Revenue is non-positive ({f.value}) in '{f.document_id}'"
            )

        # Total assets should be positive and large
        if f.metric == "total_assets" and f.value <= 0:
            warnings.append(
                f"Total assets is non-positive ({f.value}) in '{f.document_id}'"
            )

        # Balance sheet check: assets ≈ liabilities + equity
        metrics_by_name = {f2.metric: f2.value for f2 in facts}
        if (
            f.metric == "total_assets"
            and "equity" in metrics_by_name
            and "current_liabilities" in metrics_by_name
            and "non_current_liabilities" in metrics_by_name
        ):
            total_liab_equity = (
                metrics_by_name["equity"]
                + metrics_by_name["current_liabilities"]
                + metrics_by_name["non_current_liabilities"]
            )
            diff_pct = abs(f.value - total_liab_equity) / max(abs(f.value), 1) * 100
            if diff_pct > 5:
                warnings.append(
                    f"Balance sheet mismatch in '{f.document_id}': "
                    f"assets={f.value:,.0f} vs liab+equity={total_liab_equity:,.0f} "
                    f"(diff {diff_pct:.1f}%)"
                )

    return warnings
