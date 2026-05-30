from dataclasses import dataclass, field


@dataclass
class MetricSpec:
    metric: str           # canonical name, e.g. "revenue"
    patterns: list[str]   # regex fragments to search in text
    negative: bool = False  # True = value in report is shown as positive but means expense


# Each pattern is matched case-insensitively against a line of text.
# Numbers are extracted from the same line or the line right after.
METRICS: list[MetricSpec] = [
    # ── Income statement ──────────────────────────────────────────
    MetricSpec(
        metric="revenue",
        patterns=[
            r"выручка",
            r"net\s+sales",
            r"net\s+revenue",
            r"total\s+revenue",
            r"revenues",
        ],
    ),
    MetricSpec(
        metric="cost_of_sales",
        patterns=[
            r"себестоимость\s+продаж",
            r"себестоимость\s+продукции",
            r"cost\s+of\s+(?:sales|goods|revenue)",
        ],
        negative=True,
    ),
    MetricSpec(
        metric="gross_profit",
        patterns=[
            r"валовая\s+прибыль",
            r"gross\s+profit",
            r"gross\s+margin",
        ],
    ),
    MetricSpec(
        metric="operating_income",
        patterns=[
            r"прибыль\s+\(убыток\)\s+от\s+продаж",
            r"операционная\s+прибыль",
            r"operating\s+income",
            r"operating\s+profit",
            r"income\s+from\s+operations",
        ],
    ),
    MetricSpec(
        metric="net_income",
        patterns=[
            r"чистая\s+прибыль",
            r"net\s+income",
            r"net\s+(?:earnings|profit|loss)",
            r"profit\s+for\s+the\s+(?:year|period)",
        ],
    ),
    MetricSpec(
        metric="ebt",
        patterns=[
            r"прибыль\s+\(убыток\).*до\s+налогообложения",
            r"income\s+before\s+(?:income\s+)?tax",
            r"profit\s+before\s+tax",
        ],
    ),

    # ── Balance sheet — assets ────────────────────────────────────
    MetricSpec(
        metric="total_assets",
        patterns=[
            r"баланс\s+1600",
            r"итого\s+актив",
            r"total\s+assets",
        ],
    ),
    MetricSpec(
        metric="current_assets",
        patterns=[
            r"итого\s+по\s+разделу\s+.?ii\b",
            r"итого\s+оборотн",
            r"total\s+current\s+assets",
        ],
    ),
    MetricSpec(
        metric="non_current_assets",
        patterns=[
            r"итого\s+по\s+разделу\s+.?i\b",
            r"итого\s+внеоборотн",
            r"total\s+(?:non.?current|long.?term)\s+assets",
        ],
    ),
    MetricSpec(
        metric="cash",
        patterns=[
            r"денежные\s+средства\s+и\s+денежные\s+эквиваленты",
            r"cash\s+and\s+cash\s+equivalents",
            r"cash\s+and\s+short.?term\s+investments",
        ],
    ),

    # ── Balance sheet — liabilities & equity ─────────────────────
    MetricSpec(
        metric="total_liabilities",
        patterns=[
            r"итого\s+обязательств",
            r"total\s+liabilities",
        ],
    ),
    MetricSpec(
        metric="current_liabilities",
        patterns=[
            r"итого\s+no\s+разделу\s+[УуVv]\b",   # OCR: "no" instead of "по", У instead of V
            r"итого\s+по\s+разделу\s+[УуVv]\b",
            r"итого\s+краткосрочн",
            r"total\s+current\s+liabilities",
        ],
    ),
    MetricSpec(
        metric="non_current_liabilities",
        patterns=[
            r"итого\s+по\s+разделу\s+.?iv\b",
            r"итого\s+долгосрочн",
            r"total\s+(?:non.?current|long.?term)\s+liabilities",
        ],
    ),
    MetricSpec(
        metric="equity",
        patterns=[
            r"итого\s+по\s+разделу\s+.?iii\b",
            r"итого\s+по\s+разделу\s+(?:Ш|ш|III)\b",   # OCR renders III as Ш
            r"итого\s+капитал",
            r"total\s+(?:shareholders|stockholders).?\s*equity",
            r"total\s+equity",
        ],
    ),
    MetricSpec(
        metric="retained_earnings",
        patterns=[
            r"нераспределенная\s+прибыль",
            r"retained\s+earnings",
            r"accumulated\s+(?:deficit|earnings)",
        ],
    ),
    MetricSpec(
        metric="debt_long_term",
        patterns=[
            r"заемные\s+средства\s+1410",
            r"долгосрочные\s+заемные\s+средства",
            r"long.?term\s+(?:debt|borrowings)",
        ],
    ),
    MetricSpec(
        metric="debt_short_term",
        patterns=[
            r"заемные\s+средства\s+1510",
            r"краткосрочные\s+заемные\s+средства",
            r"short.?term\s+(?:debt|borrowings)",
            r"current\s+portion\s+of\s+(?:long.?term\s+)?debt",
        ],
    ),
]

# Quick lookup: canonical metric name → MetricSpec
METRIC_BY_NAME: dict[str, MetricSpec] = {m.metric: m for m in METRICS}
