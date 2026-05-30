from datetime import date
from pathlib import Path
import math

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="FinReports Intelligence CLI")
console = Console()


@app.command("init-db")
def init_db_cmd():
    """Create all database tables."""
    from finreports.database import init_db
    init_db()
    console.print("[green]Database initialized.[/green]")


@app.command("load-registry")
def load_registry_cmd(
    yaml_path: Path = typer.Option(None, help="Path to documents.yaml"),
):
    """Load documents.yaml into the database."""
    from finreports.registry.load_registry import load_registry
    from finreports.config import DOCUMENTS_YAML

    path = yaml_path or DOCUMENTS_YAML
    console.print(f"Loading registry from [bold]{path}[/bold]...")

    docs = load_registry(path)

    t = Table(title="Loaded documents")
    t.add_column("document_id")
    t.add_column("ticker")
    t.add_column("period_end")
    t.add_column("available_from")

    for d in docs:
        t.add_row(d.document_id, d.ticker, str(d.period_end), str(d.available_from))

    console.print(t)
    console.print(f"[green]Loaded {len(docs)} document(s).[/green]")


@app.command("extract-facts")
def extract_facts_cmd():
    """Extract financial facts from all parsed documents."""
    from finreports.extraction.extract_facts import extract_all_facts
    from finreports.extraction.validate_facts import validate_facts
    from finreports.database import get_session
    from finreports.models import FinancialFact

    console.print("[bold]Extracting financial facts...[/bold]")
    results = extract_all_facts()

    with get_session() as session:
        all_facts = session.query(FinancialFact).all()
        warnings = validate_facts(all_facts)

    t = Table(title="Extracted facts")
    t.add_column("document_id")
    t.add_column("facts", justify="right")

    for doc_id, count in results.items():
        t.add_row(doc_id, str(count))

    console.print(t)

    if warnings:
        console.print("\n[yellow]Validation warnings:[/yellow]")
        for w in warnings:
            console.print(f"  [yellow]⚠[/yellow] {w}")
    else:
        console.print("[green]Validation passed.[/green]")


@app.command("parse-pdfs")
def parse_pdfs_cmd():
    """Parse text and tables from all registered PDFs."""
    from finreports.database import init_db
    from finreports.parsing.pdf_text import parse_all_pdfs
    from finreports.parsing.pdf_tables import parse_all_tables

    init_db()

    console.print("[bold]Parsing text...[/bold]")
    text_results = parse_all_pdfs()

    console.print("[bold]Extracting tables...[/bold]")
    table_results = parse_all_tables()

    t = Table(title="Parse results")
    t.add_column("document_id")
    t.add_column("pages", justify="right")
    t.add_column("tables", justify="right")

    for doc_id, pages in text_results.items():
        t.add_row(doc_id, str(pages), str(table_results.get(doc_id, 0)))

    console.print(t)


@app.command("build-features")
def build_features_cmd(
    as_of_date: str = typer.Option(..., help="Date in YYYY-MM-DD format"),
):
    """Build point-in-time features for all tickers as of a given date."""
    from finreports.features.build_features import build_features_asof

    dt = date.fromisoformat(as_of_date)
    console.print(f"[bold]Building features as of {dt}...[/bold]")
    df = build_features_asof(dt)

    if df.empty:
        return

    t = Table(title=f"features_asof  ({dt})")
    t.add_column("ticker")
    t.add_column("revenue", justify="right")
    t.add_column("net_income", justify="right")
    t.add_column("total_assets", justify="right")
    t.add_column("net_margin", justify="right")
    t.add_column("equity_ratio", justify="right")
    t.add_column("current_ratio", justify="right")

    for _, row in df.iterrows():
        def fmt(v):
            return f"{v:,.0f}" if v is not None and not (isinstance(v, float) and v != v) else "—"
        def fmtr(v):
            return f"{v:.4f}" if v is not None and not (isinstance(v, float) and v != v) else "—"
        t.add_row(
            row["ticker"],
            fmt(row.get("revenue")),
            fmt(row.get("net_income")),
            fmt(row.get("total_assets")),
            fmtr(row.get("net_margin")),
            fmtr(row.get("equity_ratio")),
            fmtr(row.get("current_ratio")),
        )
    console.print(t)


@app.command("check-leakage")
def check_leakage_cmd(
    as_of_date: str = typer.Option(..., help="Date in YYYY-MM-DD format"),
):
    """Check that no facts or chunks leak future data into the as-of snapshot."""
    from finreports.timeaware.leakage_checks import (
        check_facts_leakage, check_chunks_leakage, leakage_demo
    )
    from finreports.database import get_session
    from finreports.models import FinancialFact

    dt = date.fromisoformat(as_of_date)
    console.print(f"[bold]Leakage check for as_of_date={dt}[/bold]\n")

    fact_violations = check_facts_leakage(dt)
    chunk_violations = check_chunks_leakage(dt)

    if not fact_violations and not chunk_violations:
        console.print("[green]No leakage detected.[/green]")
    else:
        for v in fact_violations + chunk_violations:
            console.print(f"[red]  {v}[/red]")

    # Demo: show naive vs correct filtering
    with get_session() as session:
        tickers = [r[0] for r in session.query(FinancialFact.ticker).distinct().all()]

    for ticker in tickers:
        demo = leakage_demo(ticker, dt)
        console.print(f"\n[bold]{ticker}[/bold] — leakage demo:")
        console.print(f"  Naive  (period_end  <= {dt}): {demo['naive_count']} facts")
        console.print(f"  Correct (available_from <= {dt}): {demo['correct_count']} facts")
        if demo["leaked_count"]:
            console.print(f"  [red]Would have leaked {demo['leaked_count']} future facts:[/red]")
            for lf in demo["leaked_facts"]:
                console.print(
                    f"    {lf['metric']:20s}  period_end={lf['period_end']}  "
                    f"available_from={lf['available_from']}  value={lf['value']:,.0f}"
                )
        else:
            console.print("  [green]No leakage for this ticker.[/green]")


@app.command("build-rag-index")
def build_rag_index_cmd():
    """Chunk all documents, embed with OpenAI and build FAISS index."""
    from finreports.rag.chunking import chunk_all_documents
    from finreports.rag.embeddings import embed_texts
    from finreports.rag.vector_store import build_index
    from finreports.database import get_session
    from finreports.models import DocumentChunk

    console.print("[bold]Step 1 — Chunking documents...[/bold]")
    chunk_all_documents()

    console.print("[bold]Step 2 — Embedding chunks...[/bold]")
    with get_session() as session:
        chunks = session.query(DocumentChunk).all()

    if not chunks:
        console.print("[yellow]No chunks found. Run parse-pdfs first.[/yellow]")
        return

    texts = [c.text for c in chunks]
    console.print(f"  Embedding {len(texts)} chunks via OpenAI...")
    embeddings = embed_texts(texts)

    metadata = [
        {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "ticker": c.ticker,
            "page_start": c.page_start,
            "available_from": str(c.available_from),
            "text": c.text,
        }
        for c in chunks
    ]

    console.print("[bold]Step 3 — Building FAISS index...[/bold]")
    build_index(
        chunk_ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        metadata=metadata,
    )
    console.print("[green]RAG index built successfully.[/green]")


@app.command("ask")
def ask_cmd(
    ticker: str = typer.Option(..., help="Company ticker, e.g. X5"),
    as_of_date: str = typer.Option(..., help="Date in YYYY-MM-DD format"),
    question: str = typer.Option(..., help="Question about the company"),
    top_k: int = typer.Option(5, help="Number of chunks to retrieve"),
):
    """Ask a question about a company based on available reports."""
    from finreports.rag.answer import ask

    dt = date.fromisoformat(as_of_date)
    console.print(f"\n[bold]Question:[/bold] {question}")
    console.print(f"[bold]Ticker:[/bold] {ticker}  |  [bold]As of:[/bold] {dt}\n")

    result = ask(question, ticker=ticker, as_of_date=dt, top_k=top_k)

    console.print("[bold green]Answer:[/bold green]")
    console.print(result["answer"])

    if result["citations"]:
        console.print("\n[bold]Citations:[/bold]")
        for c in result["citations"]:
            console.print(
                f"  [{c['ref']}] {c['document_id']}, page {c['page']}  "
                f"(score={c['score']:.4f})"
            )
            console.print(f"       {c['text_preview']}...")
    else:
        console.print("\n[yellow]No citations extracted.[/yellow]")


if __name__ == "__main__":
    app()
