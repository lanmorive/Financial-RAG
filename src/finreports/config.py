from pathlib import Path

# Root of the project (two levels up from this file: src/finreports/config.py)
ROOT_DIR = Path(__file__).resolve().parents[2]

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_REPORTS_DIR = DATA_DIR / "raw" / "reports"
METADATA_DIR = DATA_DIR / "metadata"
PROCESSED_DIR = DATA_DIR / "processed"

DOCUMENTS_YAML = METADATA_DIR / "documents.yaml"

# SQLite database
DB_PATH = DATA_DIR / "finreports.db"
DB_URL = f"sqlite:///{DB_PATH}"

# Processed artifacts
PARSED_PAGES_PATH = PROCESSED_DIR / "parsed_pages.parquet"
PARSED_TABLES_PATH = PROCESSED_DIR / "parsed_tables.parquet"
FINANCIAL_FACTS_PATH = PROCESSED_DIR / "financial_facts.parquet"
DOCUMENT_CHUNKS_PATH = PROCESSED_DIR / "document_chunks.parquet"
FEATURES_ASOF_PATH = PROCESSED_DIR / "features_asof.parquet"
RAG_ANSWERS_PATH = PROCESSED_DIR / "rag_answers.jsonl"

# RAG settings
CHUNK_SIZE = 600        # tokens per chunk (approximate)
CHUNK_OVERLAP = 100     # overlap between consecutive chunks
RAG_TOP_K = 12          # number of chunks to retrieve

# OpenAI-compatible API (LLM only — embeddings are local)
OPENAI_API_BASE_URL = "https://api.llm7.io/v1"
OPENAI_CHAT_MODEL = "default"

# Qdrant
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION = "finreports_chunks"
