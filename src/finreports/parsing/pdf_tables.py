from pathlib import Path

import pdfplumber

from finreports.database import get_session
from finreports.models import DocumentRegistry, ParsedTable


def _clean_table(raw: list[list]) -> list[list]:
    """Replace None cells with empty string, strip whitespace."""
    return [
        [str(cell).strip() if cell is not None else "" for cell in row]
        for row in raw
    ]


def parse_pdf_tables(document: DocumentRegistry) -> list[ParsedTable]:
    """
    Extract tables from every page of a PDF.
    Returns list of ParsedTable objects (already saved to DB).

    pdfplumber works well for tables with visible borders.
    Borderless tables (common in financial reports) may need manual review.
    """
    pdf_path = Path(document.file_path)
    if not pdf_path.is_absolute():
        from finreports.config import ROOT_DIR
        pdf_path = ROOT_DIR / pdf_path

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    tables = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            raw_tables = page.extract_tables() or []

            for table_idx, raw_table in enumerate(raw_tables):
                if not raw_table:
                    continue

                cleaned = _clean_table(raw_table)

                tables.append(
                    ParsedTable(
                        document_id=document.document_id,
                        page_number=page_num,
                        table_index=table_idx,
                        raw_table=cleaned,
                    )
                )

    with get_session() as session:
        session.query(ParsedTable).filter(
            ParsedTable.document_id == document.document_id
        ).delete()

        for table in tables:
            session.add(table)

    return tables


def parse_all_tables() -> dict[str, int]:
    """
    Extract tables from all registered PDFs.
    Returns {document_id: tables_count}.
    """
    with get_session() as session:
        documents = session.query(DocumentRegistry).all()

    results = {}
    for doc in documents:
        tables = parse_pdf_tables(doc)
        results[doc.document_id] = len(tables)
        print(f"  [{doc.document_id}] extracted {len(tables)} tables")

    return results
