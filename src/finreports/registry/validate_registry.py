from datetime import date
from pathlib import Path

from finreports.config import ROOT_DIR

REQUIRED_FIELDS = ["document_id", "ticker", "company_name", "file_path",
                   "document_type", "period_end", "available_from"]

VALID_DOCUMENT_TYPES = {
    "annual_report", "quarterly_report", "presentation",
    "audit_report", "earnings_release", "other",
}


def _is_valid_date(value) -> bool:
    if isinstance(value, date):
        return True
    try:
        date.fromisoformat(str(value))
        return True
    except (ValueError, TypeError):
        return False


def validate_document_entry(entry: dict) -> list[str]:
    """
    Validate a single document entry from documents.yaml.
    Returns a list of error strings (empty = valid).
    """
    errors = []

    for field in REQUIRED_FIELDS:
        if not entry.get(field):
            errors.append(f"Missing required field: '{field}'")

    if errors:
        return errors

    if not _is_valid_date(entry["period_end"]):
        errors.append(f"Invalid date for 'period_end': {entry['period_end']}")

    if not _is_valid_date(entry["available_from"]):
        errors.append(f"Invalid date for 'available_from': {entry['available_from']}")

    if entry.get("period_start") and not _is_valid_date(entry["period_start"]):
        errors.append(f"Invalid date for 'period_start': {entry['period_start']}")

    if entry.get("publication_date") and not _is_valid_date(entry["publication_date"]):
        errors.append(f"Invalid date for 'publication_date': {entry['publication_date']}")

    doc_type = entry.get("document_type", "")
    if doc_type not in VALID_DOCUMENT_TYPES:
        errors.append(
            f"Unknown document_type '{doc_type}'. "
            f"Valid options: {sorted(VALID_DOCUMENT_TYPES)}"
        )

    # available_from must not be earlier than period_end
    if not errors:
        period_end = date.fromisoformat(str(entry["period_end"]))
        available_from = date.fromisoformat(str(entry["available_from"]))
        if available_from < period_end:
            errors.append(
                f"available_from ({available_from}) is before period_end ({period_end}). "
                "A report cannot be available before its reporting period ends."
            )

    # Warn if file does not exist (not an error — file may be added later)
    file_path = ROOT_DIR / entry["file_path"]
    if not Path(file_path).exists():
        errors.append(f"File not found: {file_path}")

    return errors
