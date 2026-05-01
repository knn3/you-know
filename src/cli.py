"""CLI interface — ingest and chat commands."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

app = typer.Typer(help="Second Brain — chat with YouTube videos and PDFs")
console = Console()


def _load_env():
    from dotenv import load_dotenv
    load_dotenv()


@app.command()
def ingest_youtube(
    url: str = typer.Argument(..., help="YouTube URL or video ID"),
    collection: str = typer.Option(None, "--collection", "-c", help="Collection name (default: video ID)"),
    chunk_duration: int = typer.Option(120, "--chunk-duration", "-d", help="Seconds per transcript chunk"),
):
    """Ingest a YouTube video transcript into ChromaDB."""
    _load_env()
    from src.ingestion.youtube import load_youtube_transcript, extract_video_id
    from src.vectorstore import ingest_documents, get_embeddings

    video_id = extract_video_id(url)
    col_name = collection or f"yt_{video_id}"

    console.print(f"[cyan]Fetching transcript for[/cyan] [bold]{url}[/bold]...")
    try:
        docs = load_youtube_transcript(url, chunk_duration_seconds=chunk_duration)
    except RuntimeError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    console.print(f"[green]Got {len(docs)} transcript segments.[/green] Embedding...")
    embeddings = get_embeddings()
    ingest_documents(docs, col_name, embeddings)
    console.print(f"[bold green]Done![/bold green] Collection: [cyan]{col_name}[/cyan]")
    console.print(f"  Run: [bold]python main.py chat {col_name}[/bold]")


@app.command()
def ingest_pdf(
    path: str = typer.Argument(..., help="Path to PDF file or directory"),
    collection: str = typer.Option(..., "--collection", "-c", help="Collection name"),
):
    """Ingest PDF(s) into ChromaDB."""
    _load_env()
    import os
    from pathlib import Path
    from src.ingestion.pdf import load_pdf, load_pdf_directory
    from src.vectorstore import ingest_documents, get_embeddings

    p = Path(path)
    console.print(f"[cyan]Loading PDFs from[/cyan] [bold]{path}[/bold]...")
    try:
        docs = load_pdf_directory(p) if p.is_dir() else load_pdf(p)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    console.print(f"[green]Loaded {len(docs)} pages.[/green] Embedding...")
    embeddings = get_embeddings()
    ingest_documents(docs, collection, embeddings)
    console.print(f"[bold green]Done![/bold green] Collection: [cyan]{collection}[/cyan]")


@app.command()
def collections():
    """List all ingested collections."""
    _load_env()
    from src.vectorstore import list_collections
    cols = list_collections()
    if not cols:
        console.print("[yellow]No collections found. Ingest something first.[/yellow]")
        return
    table = Table(title="Ingested Collections")
    table.add_column("Name", style="cyan")
    for c in cols:
        table.add_row(c)
    console.print(table)


@app.command()
def delete(
    collection: str = typer.Argument(..., help="Collection name to delete"),
):
    """Delete an ingested collection."""
    _load_env()
    from src.vectorstore import delete_collection
    if not typer.confirm(f"Delete collection '{collection}'?"):
        raise typer.Abort()
    delete_collection(collection)
    console.print(f"[green]Deleted:[/green] {collection}")


@app.command()
def chat(
    collection: str = typer.Argument(..., help="Collection name to chat with"),
    k: int = typer.Option(5, "--k", help="Number of chunks to retrieve per query"),
):
    """Start an interactive chat session with an ingested collection."""
    _load_env()
    from src.vectorstore import get_or_create_store, get_embeddings, list_collections
    from src.rag import ask

    available = list_collections()
    if collection not in available:
        console.print(f"[red]Collection '{collection}' not found.[/red]")
        console.print(f"Available: {available or '(none)'}")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold cyan]Second Brain[/bold cyan] — chatting with [bold]{collection}[/bold]\n"
        "[dim]Type your question. Commands: /sources (toggle), /quit[/dim]",
        border_style="cyan",
    ))

    embeddings = get_embeddings()
    store = get_or_create_store(collection, embeddings)
    show_sources = True

    while True:
        try:
            question = Prompt.ask("\n[bold green]You[/bold green]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not question.strip():
            continue
        if question.strip() == "/quit":
            console.print("[dim]Goodbye.[/dim]")
            break
        if question.strip() == "/sources":
            show_sources = not show_sources
            console.print(f"[dim]Sources display: {'on' if show_sources else 'off'}[/dim]")
            continue

        with console.status("[dim]Thinking...[/dim]"):
            try:
                answer = ask(question, store, k=k)
            except Exception as e:
                console.print(f"[red]Error:[/red] {e}")
                continue

        console.print("\n[bold blue]Assistant[/bold blue]")
        console.print(Markdown(answer.text))

        if show_sources:
            console.print(f"\n[dim]Sources:[/dim]")
            console.print(f"[dim]{answer.format_sources()}[/dim]")
