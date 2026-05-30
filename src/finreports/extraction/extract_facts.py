import re
from datetime import date

from finreports.database import get_session
from finreports.extraction.metric_dictionary import METRICS, MetricSpec
from finreports.models import DocumentRegistry, FinancialFact, ParsedPage

# Matches numbers like: 22 837 333 / 22,837,333 / (16 279 188) / -96,995
_NUMBER_RE = re.compile(
    r"\(?([\d\s]{1,20}[\d])\)?"   # digits with optional spaces inside
    r"|"
    r"\(?([\d,]{1,20})\)?"        # digits with commas
)

# Grabs the first valid number from a string, respects parentheses as negative
_EXTRACT_NUM_RE = re.compile(
    r"(\()([\d\s,]+)(\))"         # (123 456) → negative
    r"|"
    r"(?<!\w)([\d][\d\s,]{0,19}[\d])(?!\w)"  # plain number
)


def _parse_number(text: str) -> float | None:
    """
    Extract the first financial number from a string.
    Handles spaces as thousands separators: '22 837 333' → 22837333
    Handles parentheses as negative: '(16 279 188)' → -16279188

    Skips 4-digit RSBU line codes (1100, 1310, etc.) that appear
    in Russian balance sheets before the actual value.
    """
    text = text.strip()
    # Strip RSBU 4-digit line codes: 1xxx (balance) and 2xxx (P&L)
    text = re.sub(r"(?<!\d)\b[12][0-9]{3}\b\s*", "", text).strip()

    # Negative in parentheses — take the FIRST match (current period comes first)
    matches = list(re.finditer(r"\(([\d][\d\s,]*[\d])\)", text))
    if matches:
        raw = matches[0].group(1).replace(" ", "").replace(",", "")
        try:
            return -float(raw)
        except ValueError:
            pass

    # Find all whitespace-separated digit tokens in the remaining text.
    # A "token" is a run of digits possibly separated by single spaces
    # (thousands separator pattern: groups of 1-3 digits separated by spaces).
    # We collect them left-to-right and return the first one that looks like
    # a real financial figure (>= 4 digits total, not a year like 2026/2025).
    # Split the remaining text into whitespace-separated tokens and
    # reconstruct numbers: consecutive digit-tokens that look like
    # thousands groups (1-3 digits each) are merged into one number.
    # We stop merging as soon as the accumulated number exceeds 12 digits
    # or we hit a non-digit token — this isolates the first (current-period)
    # value from subsequent values on the same line.
    # Tokenize and reconstruct the FIRST financial number in the line.
    # A financial number = leading 1-3 digit group followed by zero or more
    # exactly-3-digit groups (standard thousands separator pattern).
    # We cap at 3 continuation groups (max 12 digits) to avoid merging
    # two adjacent column values that OCR places on the same line.
    # Tokenize and find the first valid financial number.
    # Strategy: scan tokens left-to-right, accumulate consecutive digit-only
    # tokens as long as the result stays <= MAX_DIGITS digits total.
    # This naturally isolates the first (current-period) column value
    # from subsequent columns on the same OCR line.
    MAX_DIGITS = 9  # up to ~999 billion in thousands (covers X5 scale)

    raw_tokens = text.split()
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        if not re.fullmatch(r"\d+", tok):
            i += 1
            continue
        # accumulate continuation tokens while total digits <= MAX_DIGITS
        groups = [tok]
        j = i + 1
        while j < len(raw_tokens):
            nxt = raw_tokens[j]
            if not re.fullmatch(r"\d{3}", nxt):
                break
            if len("".join(groups)) + 3 > MAX_DIGITS:
                break
            groups.append(nxt)
            j += 1
        raw = "".join(groups)
        i = j
        if len(raw) < 4:
            continue
        if re.fullmatch(r"20\d{2}", raw):
            continue
        try:
            return float(raw)
        except ValueError:
            continue

    return None


def _find_metric_in_lines(
    lines: list[str],
    spec: MetricSpec,
) -> tuple[float | None, int | None]:
    """
    Scan lines for the first line matching any pattern of the metric.
    Returns (value, line_index) or (None, None).

    Strategy: match line, then look for a number on the same line
    or on the next non-empty line.
    """
    combined_pattern = re.compile(
        "|".join(spec.patterns), re.IGNORECASE
    )

    for i, line in enumerate(lines):
        if not combined_pattern.search(line):
            continue

        # Try the same line first
        value = _parse_number(line)

        # If not found on same line — try next non-empty line
        if value is None:
            for j in range(i + 1, min(i + 3, len(lines))):
                if lines[j].strip():
                    value = _parse_number(lines[j])
                    if value is not None:
                        break

        if value is not None:
            # Flip sign if the report shows expense as positive
            if spec.negative and value > 0:
                value = -value
            return value, i

    return None, None


def extract_facts_from_document(document: DocumentRegistry) -> list[FinancialFact]:
    """
    Extract financial facts from all parsed pages of a document.
    Each metric is extracted once — from the page where the best match is found.
    Results are saved to financial_facts table.
    """
    with get_session() as session:
        pages: list[ParsedPage] = (
            session.query(ParsedPage)
            .filter(ParsedPage.document_id == document.document_id)
            .order_by(ParsedPage.page_number)
            .all()
        )

    # Build per-page line lists
    page_lines: list[tuple[int, list[str]]] = [
        (p.page_number, p.text.splitlines())
        for p in pages
        if p.text
    ]

    facts: list[FinancialFact] = []
    seen_metrics: set[str] = set()

    for spec in METRICS:
        for page_num, lines in page_lines:
            value, _ = _find_metric_in_lines(lines, spec)
            if value is not None and spec.metric not in seen_metrics:
                seen_metrics.add(spec.metric)
                facts.append(
                    FinancialFact(
                        document_id=document.document_id,
                        ticker=document.ticker,
                        metric=spec.metric,
                        value=value,
                        unit="RUB" if "рсбу" in document.document_id.lower()
                              or document.ticker in ("X5", "SBER", "GAZP")
                              else "USD",
                        scale="thousands",
                        period_start=document.period_start,
                        period_end=document.period_end,
                        available_from=document.available_from,
                        source_page=page_num,
                        confidence=0.8,
                        extraction_method="regex",
                    )
                )
                break  # found for this metric, move to next

    with get_session() as session:
        session.query(FinancialFact).filter(
            FinancialFact.document_id == document.document_id
        ).delete()
        for f in facts:
            session.add(f)

    return facts


def extract_all_facts() -> dict[str, int]:
    """Extract facts from all registered documents."""
    with get_session() as session:
        documents = session.query(DocumentRegistry).all()

    results = {}
    for doc in documents:
        facts = extract_facts_from_document(doc)
        results[doc.document_id] = len(facts)
        print(f"  [{doc.document_id}] extracted {len(facts)} facts")

    return results
