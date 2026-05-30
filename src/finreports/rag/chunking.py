"""
Smart chunking strategy combining two approaches:

Variant 2 — Line-aware split:
  Never cut in the middle of a line. Split only on newline boundaries,
  merging lines into chunks until token limit is reached.

Variant 3 — Structured table chunks:
  For financial statement pages (balance, P&L, cash flow) — parse each
  line into {metric, code, value_current, value_prev} and build a
  structured JSON chunk that the LLM can read without OCR noise.
"""
import hashlib
import json
import re

import tiktoken

from finreports.config import CHUNK_SIZE, CHUNK_OVERLAP
from finreports.database import get_session
from finreports.models import DocumentChunk, DocumentRegistry, ParsedPage

_enc = tiktoken.get_encoding("cl100k_base")

# Pages that contain financial tables (balance, P&L, cash flow)
_FINANCIAL_TABLE_KEYWORDS = [
    "бухгалтерский баланс",
    "отчет о финансовых результатах",
    "отчет о движении денежных",
    "отчет об изменениях капитала",
]

# RSBU line code pattern: 4-digit starting with 1 or 2
_RSBU_CODE_RE = re.compile(r"\b[12]\d{3}\b")

# Detects a line that looks like a financial table row:
# has digits and looks like "Label ... 1234 ... 56789 ..."
_TABLE_ROW_RE = re.compile(r"^.{3,60}\s+\d[\d\s]{3,}$")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _detect_section(text: str) -> str:
    t = text[:300].lower()
    if "бухгалтерский баланс" in t:
        return "Бухгалтерский баланс"
    if "отчет о финансовых результатах" in t or "финансовых результатах" in t:
        return "Отчёт о финансовых результатах"
    if "отчет о движении денежных" in t:
        return "Отчёт о движении денежных средств"
    if "отчет об изменениях капитала" in t:
        return "Отчёт об изменениях капитала"
    if "пояснения" in t or "примечания" in t:
        return "Пояснения"
    return "Общая информация"


def _is_financial_table_page(text: str) -> bool:
    t = text[:400].lower()
    return any(kw in t for kw in _FINANCIAL_TABLE_KEYWORDS)


# ── Variant 3: structured table parsing ───────────────────────────────────────

def _parse_table_line(line: str) -> dict | None:
    """
    Try to parse a line like:
      'Выручка 2110 22 837 333 26 173 764'
      'Себестоимость продаж (16 279 188) (19 533 045)'
      'БАЛАНС 1600 650 392 823 715 446'
    Returns dict with metric/code/values or None if not a table row.
    """
    line = line.strip()
    if not line or len(line) < 5:
        return None

    # Extract RSBU code if present
    code_match = _RSBU_CODE_RE.search(line)
    code = code_match.group(0) if code_match else None

    # Remove code from line to isolate label and values
    clean = _RSBU_CODE_RE.sub("", line).strip() if code else line

    # Extract all numbers (including negative in parens)
    neg_matches = re.findall(r"\(([\d\s]+)\)", clean)
    pos_matches = re.findall(r"(?<!\d)([\d][\d ]{2,}[\d])(?!\d)", clean)

    numbers = []
    # Process in order of appearance
    for m in re.finditer(r"\(([\d\s]+)\)|(?<!\d)([\d][\d ]{2,}[\d])(?!\d)", clean):
        if m.group(1):  # negative
            raw = m.group(1).replace(" ", "")
            if 4 <= len(raw) <= 12 and not re.fullmatch(r"20\d{2}", raw):
                try:
                    numbers.append(-float(raw))
                except ValueError:
                    pass
        elif m.group(2):  # positive
            raw = m.group(2).replace(" ", "")
            if 4 <= len(raw) <= 9 and not re.fullmatch(r"20\d{2}", raw):
                try:
                    numbers.append(float(raw))
                except ValueError:
                    pass

    if not numbers:
        return None

    # Extract label: everything before the first number/code
    label_end = code_match.start() if code_match else len(clean)
    # Remove numbers from label
    label = re.sub(r"[\d\s\(\)]+$", "", clean[:label_end]).strip()
    label = re.sub(r"\s+", " ", label).strip("| \t")

    if not label or len(label) < 3:
        return None

    result = {"metric": label}
    if code:
        result["code"] = code
    if len(numbers) >= 1:
        result["value_current"] = numbers[0]
    if len(numbers) >= 2:
        result["value_prev"] = numbers[1]

    return result


def _build_structured_chunk(rows: list[dict], header: str) -> str:
    """Build a readable structured text from parsed table rows."""
    lines = [header, ""]
    for r in rows:
        metric = r.get("metric", "")
        code = r.get("code", "")
        cur = r.get("value_current")
        prev = r.get("value_prev")

        cur_str = f"{cur:,.0f}" if cur is not None else "—"
        prev_str = f"  |  пред.: {prev:,.0f}" if prev is not None else ""
        code_str = f" [{code}]" if code else ""

        lines.append(f"{metric}{code_str}: {cur_str}{prev_str}")

    return "\n".join(lines)


def _chunk_financial_table_page(
    page: ParsedPage,
    document: DocumentRegistry,
    section: str,
    chunk_size: int,
) -> list[str]:
    """
    Variant 3: parse financial table lines into structured chunks.
    Groups rows into chunks respecting token limit.
    Falls back to line-aware text chunking for non-table lines.
    """
    raw_lines = page.text.splitlines()
    header = (
        f"[Документ: {document.company_name} | "
        f"{document.fiscal_period} {document.fiscal_year} | "
        f"Раздел: {section} | Страница: {page.page_number} | "
        f"Единица: тыс. руб.]"
    )

    table_rows: list[dict] = []
    text_lines: list[str] = []
    chunks: list[str] = []

    # Minimum rows per chunk — avoid tiny single-line chunks
    MIN_ROWS = 5

    def flush_table():
        if not table_rows:
            return
        # Split table rows into token-limited chunks, minimum MIN_ROWS per chunk
        current_rows = []
        current_tokens = _count_tokens(header)
        for row in table_rows:
            row_text = json.dumps(row, ensure_ascii=False)
            row_tokens = _count_tokens(row_text)
            if (current_tokens + row_tokens > chunk_size
                    and len(current_rows) >= MIN_ROWS):
                chunks.append(_build_structured_chunk(current_rows, header))
                current_rows = []
                current_tokens = _count_tokens(header)
            current_rows.append(row)
            current_tokens += row_tokens
        if current_rows:
            # Merge tiny leftover into previous chunk if possible
            if chunks and len(current_rows) < MIN_ROWS:
                last = chunks.pop()
                merged_text = last + "\n" + _build_structured_chunk(current_rows, "")
                chunks.append(merged_text)
            else:
                chunks.append(_build_structured_chunk(current_rows, header))
        table_rows.clear()

    def flush_text():
        if not text_lines:
            return
        block = header + "\n\n" + "\n".join(text_lines).strip()
        if _count_tokens(block) > 20:
            chunks.append(block)
        text_lines.clear()

    for line in raw_lines:
        parsed = _parse_table_line(line)
        if parsed:
            flush_text()
            table_rows.append(parsed)
        else:
            flush_table()
            stripped = line.strip()
            if stripped:
                text_lines.append(stripped)

    flush_table()
    flush_text()

    return chunks if chunks else [header + "\n\n" + page.text]


# ── Variant 2: line-aware text chunking ───────────────────────────────────────

def _chunk_text_page(
    page: ParsedPage,
    document: DocumentRegistry,
    section: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """
    Variant 2: split on line boundaries, never cut mid-line.
    Merge lines into chunks until token limit, then start new chunk
    with last `overlap` lines carried over for context.
    """
    header = (
        f"[Документ: {document.company_name} | "
        f"{document.fiscal_period} {document.fiscal_year} | "
        f"Раздел: {section} | Страница: {page.page_number}]"
    )

    lines = [l for l in page.text.splitlines() if l.strip()]
    if not lines:
        return []

    chunks: list[str] = []
    current_lines: list[str] = []
    current_tokens = _count_tokens(header)

    MIN_LINES = 5

    for line in lines:
        line_tokens = _count_tokens(line + "\n")
        if (current_tokens + line_tokens > chunk_size
                and len(current_lines) >= MIN_LINES):
            chunk_text = header + "\n\n" + "\n".join(current_lines)
            chunks.append(chunk_text)
            overlap_lines = current_lines[-3:] if overlap else []
            current_lines = overlap_lines
            current_tokens = _count_tokens(header) + sum(
                _count_tokens(l + "\n") for l in overlap_lines
            )
        current_lines.append(line)
        current_tokens += line_tokens

    if current_lines:
        chunks.append(header + "\n\n" + "\n".join(current_lines))

    return chunks


# ── Main entry point ───────────────────────────────────────────────────────────

def _make_chunk_id(document_id: str, page: int, idx: int) -> str:
    raw = f"{document_id}_p{page}_c{idx}"
    h = hashlib.md5(raw.encode()).hexdigest()[:8]
    return f"{document_id[:20]}_p{page}_c{idx}_{h}"


def chunk_document(document: DocumentRegistry) -> list[DocumentChunk]:
    with get_session() as session:
        pages: list[ParsedPage] = (
            session.query(ParsedPage)
            .filter(ParsedPage.document_id == document.document_id)
            .order_by(ParsedPage.page_number)
            .all()
        )

    chunks: list[DocumentChunk] = []

    for page in pages:
        if not page.text or not page.text.strip():
            continue

        section = _detect_section(page.text)

        if _is_financial_table_page(page.text):
            # Variant 3: structured table parsing
            texts = _chunk_financial_table_page(page, document, section, CHUNK_SIZE)
        else:
            # Variant 2: line-aware text chunking
            texts = _chunk_text_page(page, document, section, CHUNK_SIZE, CHUNK_OVERLAP)

        for idx, chunk_text in enumerate(texts):
            if not chunk_text.strip():
                continue
            chunk_id = _make_chunk_id(document.document_id, page.page_number, idx)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    ticker=document.ticker,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    chunk_index=idx,
                    text=chunk_text,
                    token_count=_count_tokens(chunk_text),
                    available_from=document.available_from,
                    is_indexed=False,
                )
            )

    with get_session() as session:
        session.query(DocumentChunk).filter(
            DocumentChunk.document_id == document.document_id
        ).delete()
        for c in chunks:
            session.add(c)

    return chunks


def chunk_all_documents() -> dict[str, int]:
    with get_session() as session:
        documents = session.query(DocumentRegistry).all()

    results = {}
    for doc in documents:
        chunks = chunk_document(doc)
        results[doc.document_id] = len(chunks)
        print(f"  [{doc.document_id}] {len(chunks)} chunks")

    return results
