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
    real_providers: Annotated[
        bool,
        typer.Option(help="Run real STT/TTS benchmark on spoken WAV fixtures (requires local-speech or API keys)"),
    ] = True,
    gate: Annotated[bool, typer.Option(help="Exit non-zero if CI quality gate fails")] = False,
) -> None:
    """Run real-provider latency, adaptive endpointing, barge-in, and rubric validation benchmarks."""
    settings = get_settings()
    report = asyncio.run(
        run_voice_benchmark_async(
            settings=settings,
            real_providers=real_providers,
            write_reports=True,
        )
    )

    table = Table(title=f"VoxInterviewer Benchmark ({report.providers_label})")
    table.add_column("Metric")
    table.add_column("Measured", justify="right")
    if report.real_turns_evaluated > 0:
        table.add_row("Real STT p50 / p95 (WER)", f"{report.real_stt_p50_ms:.1f} / {report.real_stt_p95_ms:.1f} ms (WER {report.real_stt_wer:.3f})")
        table.add_row("LLM TTFT p50 / p95", f"{report.real_llm_ttft_p50_ms:.1f} / {report.real_llm_ttft_p95_ms:.1f} ms")
        table.add_row("Real TTS TTFB p50 / p95", f"{report.real_tts_ttfb_p50_ms:.1f} / {report.real_tts_ttfb_p95_ms:.1f} ms")
        table.add_row("Real E2E TTFA p50 / p95", f"{report.real_e2e_ttfa_p50_ms:.1f} / {report.real_e2e_ttfa_p95_ms:.1f} ms")
        table.add_row("Premature Cut-Offs (Fixed -> Adaptive)", f"{report.fixed_vad_premature_cutoffs} -> {report.adaptive_vad_premature_cutoffs}")
    table.add_row("VAD Onset Detection", f"{report.vad_onset_latency_ms:.1f} ms")
    table.add_row("Barge-In Cancel p50 / p95", f"{report.barge_in_cancel_p50_ms:.2f} / {report.barge_in_cancel_p95_ms:.2f} ms")
    table.add_row("Clause-Streaming TTFA", f"{report.clause_streaming_ttfa_ms:.1f} ms ({report.ttfa_speedup_factor:.2f}x)")
    table.add_row("Rubric vs Human (MAE / ±1pt / r)", f"{report.rubric_human_mae:.3f} / {report.rubric_within_1pt_acc:.3f} / {report.rubric_pearson_r:.3f}")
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
