def _safe_div(numerator: float | None, denominator: float | None) -> float | None:
    """Division that returns None instead of raising on zero or None inputs."""
    if numerator is None or denominator is None:
        return None
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def compute_ratios(facts: dict[str, float | None]) -> dict[str, float | None]:
    """
    Compute standard financial ratios from a flat dict of metric→value.
    Returns a dict of ratio_name→value (None if inputs missing).
    """
    revenue = facts.get("revenue")
    net_income = facts.get("net_income")
    gross_profit = facts.get("gross_profit")
    operating_income = facts.get("operating_income")
    total_assets = facts.get("total_assets")
    equity = facts.get("equity")
    current_assets = facts.get("current_assets")
    current_liabilities = facts.get("current_liabilities")
    non_current_liabilities = facts.get("non_current_liabilities")
    debt_long_term = facts.get("debt_long_term")
    debt_short_term = facts.get("debt_short_term")
    cash = facts.get("cash")
    cost_of_sales = facts.get("cost_of_sales")

    total_debt = None
    if debt_long_term is not None and debt_short_term is not None:
        total_debt = debt_long_term + debt_short_term
    elif debt_long_term is not None:
        total_debt = debt_long_term

    total_liabilities = None
    if non_current_liabilities is not None and current_liabilities is not None:
        total_liabilities = non_current_liabilities + current_liabilities

    return {
        # Profitability
        "net_margin": _safe_div(net_income, revenue),
        "gross_margin": _safe_div(gross_profit, revenue),
        "operating_margin": _safe_div(operating_income, revenue),
        "roa": _safe_div(net_income, total_assets),
        "roe": _safe_div(net_income, equity),

        # Leverage
        "debt_to_assets": _safe_div(total_debt, total_assets),
        "debt_to_equity": _safe_div(total_debt, equity),
        "equity_ratio": _safe_div(equity, total_assets),
        "liabilities_to_assets": _safe_div(total_liabilities, total_assets),

        # Liquidity
        "current_ratio": _safe_div(current_assets, current_liabilities),
        "cash_to_assets": _safe_div(cash, total_assets),
        "cash_to_current_liabilities": _safe_div(cash, current_liabilities),
    }
