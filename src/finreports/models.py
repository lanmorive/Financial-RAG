from datetime import date
from sqlalchemy import (
    Column, String, Integer, Float, Date, Text, Boolean, ForeignKey, JSON
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class DocumentRegistry(Base):
    """One row per PDF document. Central source of truth for time metadata."""
    __tablename__ = "document_registry"

    document_id = Column(String, primary_key=True)
    ticker = Column(String, nullable=False, index=True)
    company_name = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    document_type = Column(String, nullable=False)  # annual_report, quarterly_report, ...
    fiscal_year = Column(Integer)
    fiscal_period = Column(String)                   # FY, Q1, Q2, Q3, Q4
    period_start = Column(Date)
    period_end = Column(Date, nullable=False)
    publication_date = Column(Date)
    available_from = Column(Date, nullable=False, index=True)  # key time-aware field
    source = Column(String, default="manual_upload")

    pages = relationship("ParsedPage", back_populates="document", cascade="all, delete-orphan")
    tables = relationship("ParsedTable", back_populates="document", cascade="all, delete-orphan")
    facts = relationship("FinancialFact", back_populates="document", cascade="all, delete-orphan")
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class ParsedPage(Base):
    """Raw text of each PDF page."""
    __tablename__ = "parsed_pages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String, ForeignKey("document_registry.document_id"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    text = Column(Text)
    char_count = Column(Integer)
    extraction_method = Column(String, default="pdfplumber")  # pdfplumber | ocr

    document = relationship("DocumentRegistry", back_populates="pages")


class ParsedTable(Base):
    """Tables extracted from PDF pages."""
    __tablename__ = "parsed_tables"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String, ForeignKey("document_registry.document_id"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    table_index = Column(Integer, nullable=False)   # table number on the page
    raw_table = Column(JSON)                         # list of rows, each row is list of cells

    document = relationship("DocumentRegistry", back_populates="tables")


class FinancialFact(Base):
    """Normalized financial metrics extracted from documents."""
    __tablename__ = "financial_facts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String, ForeignKey("document_registry.document_id"), nullable=False, index=True)
    ticker = Column(String, nullable=False, index=True)
    metric = Column(String, nullable=False, index=True)  # revenue, net_income, assets, ...
    value = Column(Float)
    unit = Column(String)                                 # USD, RUB, EUR, ...
    scale = Column(String)                                # millions, billions, thousands
    period_start = Column(Date)
    period_end = Column(Date, nullable=False)
    available_from = Column(Date, nullable=False, index=True)
    source_page = Column(Integer)
    confidence = Column(Float)                            # 0.0 – 1.0
    extraction_method = Column(String)                    # regex, table, llm

    document = relationship("DocumentRegistry", back_populates="facts")


class DocumentChunk(Base):
    """Text fragments for RAG retrieval."""
    __tablename__ = "document_chunks"

    chunk_id = Column(String, primary_key=True)           # f"{document_id}_p{page}_c{idx}"
    document_id = Column(String, ForeignKey("document_registry.document_id"), nullable=False, index=True)
    ticker = Column(String, nullable=False, index=True)
    page_start = Column(Integer, nullable=False)
    page_end = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    token_count = Column(Integer)
    available_from = Column(Date, nullable=False, index=True)
    is_indexed = Column(Boolean, default=False)           # True after embedding stored in Qdrant

    document = relationship("DocumentRegistry", back_populates="chunks")


class RagAnswer(Base):
    """Log of all RAG answers for debugging and evaluation."""
    __tablename__ = "rag_answers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    question = Column(Text, nullable=False)
    ticker = Column(String, nullable=False)
    as_of_date = Column(Date, nullable=False)
    answer = Column(Text)
    citations = Column(JSON)                              # list of {chunk_id, document_id, page, text}
    retrieved_chunks = Column(JSON)                       # raw top-k chunk ids
    model = Column(String)
    created_at = Column(Date)
