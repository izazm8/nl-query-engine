"""Ask the engine a question from the terminal.

Run from the project root (needs Elasticsearch + OPENAI_API_KEY in .env):
    python cli.py "forklifts overdue from maintenance in Karachi"
    python cli.py "red lehenga size M" --account 2
    python cli.py "MacBook Pro 14" --json
    python cli.py                    # interactive: keep asking questions
"""
import argparse
import json
from dataclasses import asdict

from rich.console import Console
from rich.table import Table

from engine.router import answer

COLUMNS = ["id", "name", "group", "state", "location", "due"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="leave out to start interactive mode")
    ap.add_argument("--account", default="1", help="the logged-in user's account (from the session in a real app)")
    ap.add_argument("--size", type=int, default=10)
    ap.add_argument("--json", action="store_true", help="print the raw Answer as JSON")
    args = ap.parse_args()

    if args.question:
        ask(args.question, args)
        return

    # Interactive mode: keep asking until "exit"
    c = Console()
    c.print(f"[bold]Ask about your assets[/bold] (account {args.account}). "
            "Type 'account 2' to switch accounts, 'exit' to quit.")
    total_cost = 0.0
    while True:
        try:
            question = input("\nask> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            break
        if question.lower().startswith("account "):
            args.account = question.split()[1]
            c.print(f"[dim]now asking as account {args.account}[/dim]")
            continue
        try:
            total_cost += ask(question, args)
        except Exception as e:                 # keep the session alive on errors
            c.print(f"[red]error:[/red] {type(e).__name__}: {e}")
    c.print(f"\n[dim]session cost ~${total_cost:.4f}[/dim]")


def ask(question, args) -> float:
    a = answer(question, args.account, size=args.size)
    if args.json:
        print(json.dumps(asdict(a), indent=2, default=str))
        return a.cost_usd

    c = Console()
    c.print(f"[bold]{a.question}[/bold]  [dim](account {args.account}, route: {a.route})[/dim]")
    if a.interpretation:
        c.print("Understood as: " + "  ·  ".join(f"[cyan]{chip}[/cyan]" for chip in a.interpretation))
    for n in a.notes:
        c.print(f"[yellow]note:[/yellow] {n}")

    if a.kind == "clarify":
        c.print(f"\n[bold magenta]?[/bold magenta] {a.message}")
    elif a.kind == "invalid":
        c.print(f"\n[bold red]![/bold red] {a.message}")
    else:
        word = "result" if a.total == 1 else "results"
        c.print(f"\n{a.total} {word}" + (f" (showing {len(a.items)})" if a.total > len(a.items) else ""))
        if a.items:
            t = Table(*COLUMNS)
            for it in a.items:
                due = it.get("maintenance_due_date") or it.get("checkout_due_date") or ""
                t.add_row(str(it.get("id")), it.get("name", ""), it.get("group", ""),
                          it.get("state", ""), it.get("location", ""), due)
            c.print(t)

    ms = "  ".join(f"{k} {v:.0f} ms" for k, v in a.timings_ms.items())
    c.print(f"[dim]{ms}  ·  ~${a.cost_usd:.5f}[/dim]")
    return a.cost_usd


if __name__ == "__main__":
    main()
