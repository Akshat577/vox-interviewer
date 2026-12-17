"""Typer CLI for VoxInterviewer server, LiveKit worker, and voice pipeline evaluation."""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from vox_interviewer.config import get_settings
from vox_interviewer.eval.benchmark import run_voice_benchmark_async
from vox_interviewer.livekit_worker import run_livekit_worker

app = typer.Typer(help="VoxInterviewer: Real-Time AI System-Design Mock Interviewer CLI")
console = Console()


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port")] = 8010,
) -> None:
    """Start the FastAPI WebSocket server and Live Voice Studio UI."""
    uvicorn.run("vox_interviewer.api.app:app", host=host, port=port, reload=False)


@app.command()
def evaluate(
    gate: Annotated[bool, typer.Option(help="Exit non-zero if CI quality gate fails")] = False,
) -> None:
    """Run automated VAD, barge-in cancellation, clause-streaming TTFA, and rubric benchmarks."""
    settings = get_settings()
    report = asyncio.run(run_voice_benchmark_async(settings=settings, write_reports=True))

    table = Table(title="VoxInterviewer Voice Pipeline Benchmark")
    table.add_column("Metric")
    table.add_column("Measured", justify="right")
    table.add_row("VAD Onset Detection", f"{report.vad_onset_latency_ms:.1f} ms")
    table.add_row("Barge-In Cancel p50 / p95", f"{report.barge_in_cancel_p50_ms:.2f} / {report.barge_in_cancel_p95_ms:.2f} ms")
    table.add_row("Non-Streaming TTFA", f"{report.non_streaming_ttfa_ms:.1f} ms")
    table.add_row("Clause-Streaming TTFA", f"{report.clause_streaming_ttfa_ms:.1f} ms ({report.ttfa_speedup_factor:.2f}x)")
    table.add_row("Rubric & Arch Tool Accuracy", f"{report.rubric_tool_call_accuracy:.3f}")
    console.print(table)

    for chk in report.gate_checks:
        style = "green" if chk.startswith("PASS") else "red"
        console.print(f"[{style}]{chk}[/{style}]")

    if gate and not report.gate_passed:
        raise typer.Exit(code=1)


@app.command(name="livekit-worker")
def livekit_worker_cmd() -> None:
    """Launch optional LiveKit WebRTC agent worker (requires `.[livekit]`)."""
    run_livekit_worker(get_settings())


if __name__ == "__main__":
    app()
