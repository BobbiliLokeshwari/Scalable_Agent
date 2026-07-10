"""Interactive chat CLI for the scalable tool-selection agent.

Usage:
    python app.py                     # chat (Groq if GROQ_API_KEY set, else stub)
    python app.py --scale stripe,square,adyen   # simulate a multi-service, ~200-tool catalog
    python app.py --trace             # print the retrieval/choice trace after each turn

Type ':trace' to toggle the trace view, ':tools <query>' to inspect retrieval,
or ':quit' to exit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent.core import Agent  # noqa: E402
from agent.config import settings  # noqa: E402

try:
    from rich.console import Console
    from rich.panel import Panel
    console = Console()
except Exception:  # pragma: no cover
    console = None


def _print(msg, style=None):
    if console:
        console.print(msg, style=style)
    else:
        print(msg)


def show_trace(agent: Agent):
    for r in agent.run_log.records()[-12:]:
        _print(f"  #{r.seq} [{r.kind}] {str(r.detail)[:140]}", style="dim")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="", help="comma-separated synthetic services to add")
    ap.add_argument("--trace", action="store_true", help="show internal trace each turn")
    args = ap.parse_args()

    services = [s.strip() for s in args.scale.split(",") if s.strip()]
    agent = Agent(synthetic_services=services or None)
    trace = args.trace

    header = (f"Scalable Tool-Selection Agent\n"
              f"tools in registry: {agent.tool_count}   |   "
              f"LLM: {type(agent.llm).__name__}   |   "
              f"retriever: {settings.retriever_backend}, top_k={settings.top_k_tools}")
    _print(Panel(header, expand=False) if console else header, style="bold cyan")
    if not settings.has_llm:
        _print("(!) No GROQ_API_KEY set -> using deterministic StubLLM. "
               "Set GROQ_API_KEY in .env for real LLM reasoning.", style="yellow")

    while True:
        try:
            msg = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg in (":quit", ":q", "exit"):
            break
        if msg == ":trace":
            trace = not trace
            _print(f"trace {'on' if trace else 'off'}", style="dim")
            continue
        if msg.startswith(":tools"):
            q = msg[len(":tools"):].strip()
            _print(f"domains -> {agent.retriever.route_domains(q)}", style="magenta")
            for h in agent.retriever.retrieve(q):
                _print(f"  {h.score:.3f}  {h.tool.id}  -- {h.tool.summary}")
            continue

        answer = agent.chat(msg)
        _print(f"bot> {answer}", style="green")
        if trace:
            show_trace(agent)


if __name__ == "__main__":
    main()
