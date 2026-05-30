from datetime import date
from pathlib import Path

import yaml

from finreports.config import DOCUMENTS_YAML
from finreports.database import get_session
from finreports.models import DocumentRegistry
from finreports.registry.validate_registry import validate_document_entry


def _parse_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def load_registry(yaml_path: Path = DOCUMENTS_YAML) -> list[DocumentRegistry]:
    """
    Read documents.yaml, validate every entry, upsert into SQLite.
    Returns the list of DocumentRegistry objects that were loaded.
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    entries = data.get("documents", [])
    if not entries:
        raise ValueError(f"No documents found in {yaml_path}")

    loaded = []

    with get_session() as session:
        for raw in entries:
            errors = validate_document_entry(raw)
            if errors:
                raise ValueError(
                    f"Invalid document entry '{raw.get('document_id')}': {errors}"
                )

            doc = DocumentRegistry(
                document_id=raw["document_id"],
                ticker=raw["ticker"].upper(),
                company_name=raw["company_name"],
                file_path=raw["file_path"],
                document_type=raw["document_type"],
                fiscal_year=raw.get("fiscal_year"),
                fiscal_period=raw.get("fiscal_period"),
                period_start=_parse_date(raw.get("period_start")),
                period_end=_parse_date(raw["period_end"]),
                publication_date=_parse_date(raw.get("publication_date")),
                available_from=_parse_date(raw["available_from"]),
                source=raw.get("source", "manual_upload"),
            )

            # upsert: delete old record if exists, then add fresh one
            existing = session.get(DocumentRegistry, doc.document_id)
            if existing:
                session.delete(existing)
                session.flush()

            session.add(doc)
            loaded.append(doc)

    return loaded
