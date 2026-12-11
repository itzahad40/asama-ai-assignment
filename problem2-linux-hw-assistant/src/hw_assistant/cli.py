"""Rich + Typer CLI interface for the Local Linux Hardware Q&A Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from hw_assistant.agent import HardwareQAAgent
from hw_assistant.config import HwSettings
from hw_assistant.privileges import render_sudoers_rule
from hw_assistant.safety import is_running_as_root

app = typer.Typer(
    name="hw-qa",
    help="Safe, local Linux Hardware Q&A Assistant powered by allow-listed tool calling.",
    no_args_is_help=True,
)
console = Console()


def _build_agent(
    provider: str,
    model: Optional[str],
    fixture_dir: Optional[Path],
    simulate_no_root: bool,
) -> HardwareQAAgent:
    base = HwSettings()
    updates: dict[str, object] = {
        "llm_provider": provider,
        "simulate_no_root": simulate_no_root,
    }
    if fixture_dir is not None:
        updates["fixture_dir"] = str(fixture_dir)
    if model:
        if provider == "ollama":
            updates["ollama_model"] = model
        elif provider == "gemini":
            updates["gemini_model"] = model
    settings = base.model_copy(update=updates)
    return HardwareQAAgent(settings)


def _render_result(result, show_tools: bool) -> None:
    if result.blocked_security_violation:
        console.print(
            Panel(
                result.answer,
                title="[bold red]SECURITY BLOCKED[/bold red]",
                border_style="red",
            )
        )
        return

    if show_tools and result.tool_calls:
        table = Table(title="Allow-Listed Tool Trace", show_lines=True)
        table.add_column("Tool", style="cyan", no_wrap=True)
        table.add_column("Command", style="green")
        table.add_column("Status", style="magenta")
        table.add_column("Structured JSON Preview", style="white")
        for tc in result.tool_calls:
            preview = json.dumps(tc.output)[:180]
            if len(json.dumps(tc.output)) > 180:
                preview += "..."
            table.add_row(
                tc.tool_name,
                " ".join(tc.command_executed),
                f"{tc.status}{' (cached)' if tc.from_cache else ''}",
                preview,
            )
        console.print(table)

    console.print(
        Panel(
            Markdown(result.answer),
            title=f"[bold green]Answer[/bold green] ({result.provider_used})",
            border_style="green",
        )
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language hardware question."),
    provider: str = typer.Option("ollama", "--provider", "-p", help="ollama | gemini | deterministic"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override LLM model ID."),
    fixture_dir: Optional[Path] = typer.Option(None, "--fixture-dir", help="Use recorded Linux fixture snapshots."),
    simulate_no_root: bool = typer.Option(False, "--simulate-no-root", help="Simulate unprivileged execution without dmidecode."),
    show_tools: bool = typer.Option(True, "--show-tools/--no-tools", help="Display allow-listed tool trace."),
) -> None:
    """Ask a single hardware question and print the tool-grounded answer."""
    if is_running_as_root():
        console.print("[yellow]Warning: Running the LLM agent as root is discouraged. Use scoped sudoers instead.[/yellow]")
    agent = _build_agent(provider, model, fixture_dir, simulate_no_root)
    result = agent.ask(question)
    _render_result(result, show_tools=show_tools)


@app.command()
def chat(
    provider: str = typer.Option("ollama", "--provider", "-p", help="ollama | gemini | deterministic"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override LLM model ID."),
    fixture_dir: Optional[Path] = typer.Option(None, "--fixture-dir", help="Use recorded Linux fixture snapshots."),
    simulate_no_root: bool = typer.Option(False, "--simulate-no-root", help="Simulate unprivileged execution without dmidecode."),
    show_tools: bool = typer.Option(True, "--show-tools/--no-tools", help="Display allow-listed tool trace."),
) -> None:
    """Start an interactive multi-turn Linux Hardware Q&A chat session."""
    if is_running_as_root():
        console.print("[yellow]Warning: Running the LLM agent as root is discouraged. Use scoped sudoers instead.[/yellow]")

    agent = _build_agent(provider, model, fixture_dir, simulate_no_root)
    console.print(
        Panel(
            f"Provider: [bold]{provider}[/bold] | Mode: [bold]{'Fixture Sandbox' if fixture_dir else 'Live Linux Host'}[/bold]\n"
            f"Registered tools: [cyan]{', '.join(agent.capabilities.registered_tools)}[/cyan]\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to end. Type [bold]/cache[/bold] to inspect session cache.",
            title="[bold blue]Linux Hardware Q&A Assistant[/bold blue]",
            border_style="blue",
        )
    )

    while True:
        try:
            question = console.input("[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "/exit", "/quit"}:
            console.print("Bye!")
            break
        if question.lower() == "/cache":
            console.print_json(data=agent.memory.hardware_cache)
            continue

        result = agent.ask(question)
        _render_result(result, show_tools=show_tools)


@app.command()
def capabilities(
    fixture_dir: Optional[Path] = typer.Option(None, "--fixture-dir", help="Inspect fixture snapshot capabilities."),
    simulate_no_root: bool = typer.Option(False, "--simulate-no-root"),
) -> None:
    """Discover available Linux binaries, /proc & /sys interfaces, and registered tools."""
    agent = _build_agent("deterministic", None, fixture_dir, simulate_no_root)
    caps = agent.capabilities

    table = Table(title="System Capability Discovery")
    table.add_column("Binary / Interface", style="cyan")
    table.add_column("Detected Path / Status", style="green")
    for k, v in caps.available_binaries.items():
        table.add_row(k, v or "[red]MISSING[/red]")
    table.add_row("/proc/meminfo", "READABLE" if caps.proc_meminfo_readable else "UNAVAILABLE")
    table.add_row("/proc/cpuinfo", "READABLE" if caps.proc_cpuinfo_readable else "UNAVAILABLE")
    table.add_row("/sys/class/dmi/id", "AVAILABLE" if caps.sys_dmi_readable else "UNAVAILABLE")
    console.print(table)
    console.print(f"\n[bold]Registered Tools:[/bold] {', '.join(caps.registered_tools)}")
    if caps.missing_or_degraded:
        console.print(f"[yellow]Degraded/Missing:[/yellow] {caps.missing_or_degraded}")


@app.command("print-sudoers")
def print_sudoers(username: str = typer.Option("$USER", "--user", "-u")) -> None:
    """Print minimal scoped /etc/sudoers.d/hw-assistant snippet for dmidecode."""
    console.print(Panel(render_sudoers_rule(username), title="/etc/sudoers.d/hw-assistant"))


if __name__ == "__main__":
    app()
