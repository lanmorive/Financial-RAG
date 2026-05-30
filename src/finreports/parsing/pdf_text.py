from pathlib import Path

import pdfplumber
import pytesseract
from pdf2image import convert_from_path

from finreports.database import get_session
from finreports.models import DocumentRegistry, ParsedPage

# Minimum chars to consider a page "successfully parsed" by pdfplumber.
# Pages below this threshold fall back to OCR.
_MIN_CHARS = 50


def _ocr_page(image) -> str:
    """Run Tesseract OCR on a single page image."""
    return pytesseract.image_to_string(image, lang="rus+eng").strip()


def _resolve_path(file_path: str) -> Path:
    path = Path(file_path)
    if not path.is_absolute():
        from finreports.config import ROOT_DIR
        path = ROOT_DIR / path
    return path


def parse_pdf_text(document: DocumentRegistry, dpi: int = 200) -> list[ParsedPage]:
    """
    Extract text from every page of a PDF using a hybrid strategy:
      1. pdfplumber — fast, exact for text-layer PDFs
      2. OCR (Tesseract) — fallback for scanned or image-based pages

    Returns list of ParsedPage objects (already saved to DB).
    """
    pdf_path = _resolve_path(document.file_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Convert all pages to images once (used only for OCR fallback pages)
    page_images: list | None = None

    pages: list[ParsedPage] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            method = "pdfplumber"

            if len(text) < _MIN_CHARS:
                # Lazy-load images only when OCR is actually needed
                if page_images is None:
                    page_images = convert_from_path(str(pdf_path), dpi=dpi)

                text = _ocr_page(page_images[page_num - 1])
                method = "ocr"

            pages.append(
                ParsedPage(
                    document_id=document.document_id,
                    page_number=page_num,
                    text=text,
                    char_count=len(text),
                    extraction_method=method,
                )
            )

    with get_session() as session:
        session.query(ParsedPage).filter(
            ParsedPage.document_id == document.document_id
        ).delete()
        for p in pages:
            session.add(p)

    return pages


def parse_all_pdfs() -> dict[str, int]:
    """
    Parse text from all registered PDFs.
    Returns {document_id: pages_count}.
    """
    with get_session() as session:
        documents = session.query(DocumentRegistry).all()

    results = {}
    for doc in documents:
        pages = parse_pdf_text(doc)
        ocr_pages = sum(1 for p in pages if p.extraction_method == "ocr")
        results[doc.document_id] = len(pages)
        print(f"  [{doc.document_id}] {len(pages)} pages ({ocr_pages} via OCR)")

    return results
