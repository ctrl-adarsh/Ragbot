"""
CLI interface for the Agentic RAG system.

Usage:
    python cli.py ingest --file docs/report.pdf
    python cli.py ingest --dir docs/
    python cli.py chat
    python cli.py evaluate --file eval_questions.json
"""

import json
import typer
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich import box
from typing import Optional

from app.core.ingestion import ingest_file, ingest_directory
from app.agents.rag_agent import AgenticRAG
from app.evaluation.evaluator import RAGEvaluator, EvalSample

app_cli = typer.Typer(help="Agentic RAG — CLI")
console = Console()


@app_cli.command()
def ingest(
    file: Optional[str] = typer.Option(None, "--file", "-f", help="Path to a single file"),
    dir: Optional[str] = typer.Option(None, "--dir", "-d", help="Path to a directory"),
):
    """Ingest documents into the vector store."""
    if not file and not dir:
        console.print("[red]Provide --file or --dir[/red]")
        raise typer.Exit(1)

    if file:
        console.print(f"[cyan]Ingesting file:[/cyan] {file}")
        result = ingest_file(file)
        console.print(f"[green]✓[/green] {result}")

    if dir:
        console.print(f"[cyan]Ingesting directory:[/cyan] {dir}")
        results = ingest_directory(dir)
        for r in results:
            if "error" in r:
                console.print(f"[red]✗[/red] {r['file']}: {r['error']}")
            else:
                console.print(f"[green]✓[/green] {r['file']} → {r['chunks_created']} chunks")


@app_cli.command()
def chat(show_trace: bool = typer.Option(False, "--trace", help="Show agent reasoning")):
    """Start an interactive chat session."""
    console.print(Panel(
        "[bold cyan]Agentic RAG Chat[/bold cyan]\n"
        "Commands: [yellow]/trace[/yellow] toggle trace | [yellow]/quit[/yellow] exit",
        title="Welcome"
    ))

    agent = AgenticRAG()
    _show_trace = show_trace

    while True:
        try:
            query = console.input("\n[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not query:
            continue
        if query == "/quit":
            break
        if query == "/trace":
            _show_trace = not _show_trace
            console.print(f"[dim]Trace: {'ON' if _show_trace else 'OFF'}[/dim]")
            continue

        with console.status("[dim]Thinking...[/dim]"):
            response = agent.run(query)

        # Print answer
        console.print("\n[bold blue]Assistant:[/bold blue]")
        console.print(Markdown(response.answer))

        # Print metadata
        meta = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
        meta.add_column("Key", style="dim")
        meta.add_column("Value")
        meta.add_row("Intent", str(response.query_intent))
        meta.add_row("Iterations", str(response.iterations))
        meta.add_row("Context score", f"{response.context_score:.3f}")
        meta.add_row("Web used", "Yes" if response.used_web else "No")
        if response.expanded_queries:
            meta.add_row("Query expansions", " → ".join(response.expanded_queries))
        console.print(meta)

        # Print sources
        if response.sources:
            console.print(f"\n[dim]Sources ({len(response.sources)}):[/dim]")
            for s in response.sources:
                console.print(f"  [cyan][{s['id']}][/cyan] score={s['relevance_score']:.3f} | {s['content_preview'][:100]}...")

        # Print trace
        if _show_trace and response.trace:
            console.print("\n[dim]Agent trace:[/dim]")
            for step in response.trace:
                console.print(f"  [yellow]{step.step}[/yellow] → {step.detail}")


@app_cli.command()
def evaluate(
    file: str = typer.Option(..., "--file", "-f", help="JSON file with evaluation questions"),
):
    """Run RAGAS evaluation on a set of questions from a JSON file.

    JSON format:
    [
        {"question": "What is X?", "ground_truth": "X is ..."},
        {"question": "How does Y work?"}
    ]
    """
    with open(file) as f:
        data = json.load(f)

    samples = [EvalSample(question=d["question"], ground_truth=d.get("ground_truth")) for d in data]
    console.print(f"[cyan]Evaluating {len(samples)} questions...[/cyan]")

    agent = AgenticRAG()
    evaluator = RAGEvaluator(agent)
    results = evaluator.evaluate_batch(samples)
    evaluator.print_report(results)


if __name__ == "__main__":
    app_cli()
