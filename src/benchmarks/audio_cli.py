"""Typer CLI for audio sample benchmarks (mounted under src.evaluate audio)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import cast

import typer
from rich.console import Console
from rich.table import Table

from .audio_catalog import load_catalog
from .audio_models import SampleFilter, ScenarioId
from .audio_runner import run_compare, run_scenario
from .audio_scenarios import SCENARIO_IDS

audio_app = typer.Typer(help="Audio sample benchmarks (samples/audio)")
console = Console()


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def _default_output(scenario: str) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    os.makedirs("reports", exist_ok=True)
    return f"reports/audio_{scenario}_{ts}.json"


def _default_compare_output() -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    os.makedirs("reports", exist_ok=True)
    return f"reports/audio_compare_{ts}.json"


def _save_report(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    console.print(f"[green]Rapport sparad:[/green] {path}")


@audio_app.command("list")
def audio_list(
    pack: str | None = typer.Option(None, "--pack", help="Filter by pack id"),
    tags: str | None = typer.Option(None, "--tags", help="Comma-separated tags"),
    emotions: str | None = typer.Option(None, "--emotions", help="Comma-separated emotions"),
    actors: str | None = typer.Option(None, "--actors", help="Comma-separated actor ids"),
    limit: int | None = typer.Option(20, "--limit", help="Max rows to display"),
    audio_root: str | None = typer.Option(None, "--audio-root", help="Override samples/audio root"),
) -> None:
    """List catalogued audio samples."""
    catalog = load_catalog(audio_root)
    samples = catalog.discover(
        SampleFilter(
            pack_ids=[pack] if pack else None,
            tags=_split_csv(tags),
            emotions=_split_csv(emotions),
            actors=_split_csv(actors),
            limit=limit,
        )
    )
    table = Table(title=f"Audio samples ({len(samples)} shown)")
    table.add_column("Pack")
    table.add_column("Relative path")
    table.add_column("Emotion")
    table.add_column("Expected sentiment")
    for sample in samples:
        table.add_row(
            sample.pack_id,
            sample.relative_path,
            sample.metadata.emotion or "-",
            sample.expected_sentiment or "-",
        )
    console.print(table)


@audio_app.command("validate")
def audio_validate(
    audio_root: str | None = typer.Option(None, "--audio-root"),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Validate manifest and on-disk sample packs."""
    catalog = load_catalog(audio_root)
    report = catalog.validate()
    if json_out:
        console.print_json(json.dumps(report.model_dump()))
        raise typer.Exit(code=0 if report.ok else 1)

    table = Table(title="Audio catalog validation")
    table.add_column("Pack")
    table.add_column("Active")
    table.add_column("Files")
    table.add_column("Parse failures")
    for pack_id, info in report.packs.items():
        table.add_row(
            pack_id,
            "yes" if info.get("active") else "no",
            str(info.get("file_count", 0)),
            str(info.get("parse_failures", 0)),
        )
    console.print(table)
    if report.errors:
        console.print("[red]Errors:[/red]")
        for err in report.errors:
            console.print(f"  - {err}")
    raise typer.Exit(code=0 if report.ok else 1)


@audio_app.command("smoke")
def audio_smoke(
    pack: str | None = typer.Option(None, "--pack"),
    device: str = typer.Option("cpu", "--device"),
    backend: str = typer.Option("faster", "--backend"),
    language: str | None = typer.Option(None, "--language"),
    model: str = typer.Option("kb-whisper-large", "--model"),
    oom_fallback: bool = typer.Option(True, "--oom-fallback/--no-oom-fallback"),
    limit: int | None = typer.Option(None, "--limit"),
    output: str | None = typer.Option(None, "--output"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    audio_root: str | None = typer.Option(None, "--audio-root"),
) -> None:
    """Quick ASR smoke test on a small curated subset."""
    report = run_scenario(
        "smoke",
        audio_root=audio_root,
        pack_ids=[pack] if pack else None,
        limit=limit,
        device=device,
        backend=backend,
        language=language,
        model_name=model,
        oom_fallback=oom_fallback,
        dry_run=dry_run,
    )
    out = output or _default_output("smoke")
    _save_report(out, report.model_dump())
    if report.dry_run:
        console.print(f"[cyan]Smoke dry-run:[/cyan] {report.n_files} files selected")
    else:
        console.print(
            f"[cyan]Smoke complete:[/cyan] {report.summary.get('n_success', 0)}/{report.n_files} ok"
        )
    if report.errors:
        raise typer.Exit(code=1)


@audio_app.command("run")
def audio_run(
    scenario: str = typer.Option("asr", "--scenario", help=f"Scenario: {', '.join(SCENARIO_IDS)}"),
    pack: str | None = typer.Option(None, "--pack"),
    tags: str | None = typer.Option(None, "--tags"),
    emotions: str | None = typer.Option(None, "--emotions"),
    actors: str | None = typer.Option(None, "--actors"),
    limit: int | None = typer.Option(None, "--limit"),
    subset: str | None = typer.Option(None, "--subset"),
    device: str = typer.Option("cpu", "--device"),
    backend: str = typer.Option("faster", "--backend"),
    language: str | None = typer.Option(None, "--language"),
    model: str = typer.Option("kb-whisper-large", "--model"),
    oom_fallback: bool = typer.Option(True, "--oom-fallback/--no-oom-fallback"),
    output: str | None = typer.Option(None, "--output"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    audio_root: str | None = typer.Option(None, "--audio-root"),
) -> None:
    """Run a named audio benchmark scenario."""
    if scenario not in SCENARIO_IDS:
        console.print(f"[red]Unknown scenario: {scenario}[/red]")
        raise typer.Exit(code=1)

    report = run_scenario(
        cast(ScenarioId, scenario),
        audio_root=audio_root,
        pack_ids=[pack] if pack else None,
        tags=_split_csv(tags),
        emotions=_split_csv(emotions),
        actors=_split_csv(actors),
        limit=limit,
        subset=subset,
        device=device,
        backend=backend,
        language=language,
        model_name=model,
        oom_fallback=oom_fallback,
        dry_run=dry_run,
    )
    out = output or _default_output(scenario)
    _save_report(out, report.model_dump())
    console.print(f"[cyan]Scenario '{scenario}' complete[/cyan] in {report.duration_s}s")
    for key, value in report.summary.items():
        console.print(f"  {key}: {value}")
    if report.errors:
        raise typer.Exit(code=1)


@audio_app.command("compare")
def audio_compare(
    providers: str = typer.Option(
        "local,cloud",
        "--providers",
        help="Comma-separated ASR providers to compare (local, cloud)",
    ),
    pack: str | None = typer.Option(None, "--pack"),
    tags: str | None = typer.Option(None, "--tags"),
    emotions: str | None = typer.Option(None, "--emotions"),
    actors: str | None = typer.Option(None, "--actors"),
    limit: int | None = typer.Option(3, "--limit"),
    subset: str | None = typer.Option(None, "--subset"),
    device: str = typer.Option("cpu", "--device"),
    backend: str = typer.Option("faster", "--backend"),
    language: str | None = typer.Option(None, "--language"),
    output: str | None = typer.Option(None, "--output"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    audio_root: str | None = typer.Option(None, "--audio-root"),
) -> None:
    """Compare local vs cloud ASR on the same audio sample subset."""
    provider_list = _split_csv(providers) or ["local"]
    report = run_compare(
        providers=provider_list,
        audio_root=audio_root,
        pack_ids=[pack] if pack else None,
        tags=_split_csv(tags),
        emotions=_split_csv(emotions),
        actors=_split_csv(actors),
        limit=limit,
        subset=subset,
        device=device,
        backend=backend,
        language=language,
        dry_run=dry_run,
    )
    out = output or _default_compare_output()
    _save_report(out, report.model_dump())
    if report.dry_run:
        console.print(
            f"[cyan]Compare dry-run:[/cyan] {report.n_files} files x "
            f"{len(report.providers)} providers = {report.n_runs} planned runs"
        )
    else:
        console.print(
            f"[cyan]Compare complete:[/cyan] {report.n_runs} runs across "
            f"{', '.join(report.providers)} in {report.duration_s}s"
        )
    for provider, stats in report.summary.get("by_provider", {}).items():
        console.print(f"  {provider}: {stats}")
    if report.dry_run:
        console.print(f"  providers: {', '.join(report.providers)}")
    if report.errors:
        raise typer.Exit(code=1)


@audio_app.command("diarize-eval")
def audio_diarize_eval(
    reference_file: str = typer.Argument(..., help="JSON/YAML file with ReferenceCall items"),
    baseline: str = typer.Option("abstain", "--baseline", help="Baseline diarization backend"),
    candidate: str = typer.Option("pyannote", "--candidate", help="Candidate diarization backend"),
    device: str = typer.Option("cpu", "--device"),
    backend: str = typer.Option("faster", "--backend"),
    model: str = typer.Option("kb-whisper-large", "--model"),
    language: str = typer.Option("sv", "--language"),
    num_speakers: int | None = typer.Option(
        None,
        "--num-speakers",
        help="Optional fixed speaker count (omit for auto)",
    ),
    baseline_num_speakers: int | None = typer.Option(
        None,
        "--baseline-num-speakers",
        help="Override speaker count only for baseline",
    ),
    candidate_num_speakers: int | None = typer.Option(
        None,
        "--candidate-num-speakers",
        help="Override speaker count only for candidate",
    ),
    speed_only: bool = typer.Option(False, "--speed-only"),
    output: str | None = typer.Option(None, "--output"),
) -> None:
    """Compare two diarization presets using fixed-role turn evaluation and cpWER."""
    from .audio_runner import compare_diarization_baselines
    from .diarization_eval import load_reference_calls, save_diarization_comparison_report

    calls = load_reference_calls(reference_file)
    report = compare_diarization_baselines(
        calls,
        baseline_config={
            "name": f"baseline_{baseline}",
            "asr_backend": backend,
            "asr_model": model,
            "diarization_backend": baseline,
            "num_speakers": baseline_num_speakers
            if baseline_num_speakers is not None
            else num_speakers,
        },
        candidate_config={
            "name": f"candidate_{candidate}",
            "asr_backend": backend,
            "asr_model": model,
            "diarization_backend": candidate,
            "num_speakers": candidate_num_speakers
            if candidate_num_speakers is not None
            else num_speakers,
        },
        device=device,
        language=language,
        num_speakers=num_speakers,
        speed_only=speed_only,
    )
    out = output or _default_output("diarize_eval")
    save_diarization_comparison_report(report, out)

    table = Table(title="Diarization Evaluation Summary")
    table.add_column("Run")
    table.add_column("Correct/100")
    table.add_column("Wrong/100")
    table.add_column("Coverage")
    table.add_column("cpWER")
    for label, summary in (
        (report.baseline_name, report.baseline_summary),
        (report.candidate_name, report.candidate_summary),
    ):
        table.add_row(
            label,
            f"{summary.correct_per_100:.2f}",
            f"{summary.wrong_per_100:.2f}",
            f"{summary.coverage:.3f}",
            f"{summary.mean_cpwer:.3f}" if summary.mean_cpwer is not None else "-",
        )
    console.print(table)
    console.print(f"[cyan]Accepted:[/cyan] {report.accepted} | reasons={report.rejection_reasons}")


def _resolve_probe_paths(
    files: list[str] | None,
    pack: str,
    audio_root: str | None,
    *,
    empty_message: str,
) -> list[str]:
    """Resolve explicit --file paths or discover catalogued samples for a pack."""
    resolved_paths: list[str] = list(files or [])
    if not resolved_paths:
        catalog = load_catalog(audio_root)
        samples = catalog.discover(SampleFilter(pack_ids=[pack]))
        resolved_paths = [str(s.path) for s in samples if not getattr(s.metadata, "skip_ml", False)]

    if not resolved_paths:
        console.print(f"[red]{empty_message}[/red]")
        raise typer.Exit(code=1)
    return resolved_paths


@audio_app.command("diarize-probe")
def audio_diarize_probe(
    files: list[str] | None = typer.Option(
        None,
        "--file",
        help="Explicit audio file path (repeatable). Uses --pack when omitted.",
    ),
    pack: str = typer.Option(
        "sv_callcenter", "--pack", help="Catalog pack id when --file is omitted"
    ),
    backends: str = typer.Option(
        "heuristic,sherpa_onnx,pyannote",
        "--backends",
        help="Comma-separated diarization backends to probe",
    ),
    speakers: str = typer.Option(
        "auto,2",
        "--speakers",
        help="Comma-separated speaker count modes (e.g. 'auto,2')",
    ),
    asr_backend: str = typer.Option("faster", "--asr-backend"),
    asr_model: str = typer.Option("kb-whisper-large", "--asr-model"),
    device: str = typer.Option("cuda", "--device"),
    language: str = typer.Option("sv", "--language"),
    profile: str = typer.Option("callcenter", "--profile"),
    preprocess_mode: str = typer.Option("callcenter", "--preprocess-mode"),
    cold_start: bool = typer.Option(True, "--cold-start/--warm-only"),
    output: str | None = typer.Option(None, "--output"),
    audio_root: str | None = typer.Option(None, "--audio-root"),
) -> None:
    """Run privacy-safe mono diarization probe (metrics only, zero transcript text)."""
    from .audio_runner import probe_diarization_audio

    resolved_paths = _resolve_probe_paths(
        files,
        pack,
        audio_root,
        empty_message="Inga ljudfiler hittades för diarize-probe.",
    )

    backend_list = _split_csv(backends) or ["heuristic", "sherpa_onnx", "pyannote"]
    mode_tokens = _split_csv(speakers) or ["auto", "2"]
    speaker_modes: list[int | None] = []
    for tok in mode_tokens:
        if tok.lower() in {"auto", "none"}:
            speaker_modes.append(None)
        else:
            speaker_modes.append(int(tok))

    payload = probe_diarization_audio(
        resolved_paths,
        backends=backend_list,
        num_speakers_modes=speaker_modes,
        asr_backend=asr_backend,
        asr_model=asr_model,
        device=device,
        language=language,
        profile=profile,
        preprocess_mode=preprocess_mode,
        cold_start=cold_start,
    )
    out = output or _default_output("diarize_probe")
    _save_report(out, payload)

    table = Table(title="Mono Diarization Probe (privacy-safe)")
    table.add_column("Preset")
    table.add_column("OK/Files")
    table.add_column("Cold (s)")
    table.add_column("Warm (s)")
    table.add_column("Mean RTF")
    table.add_column("Assigned %")
    table.add_column("QA Eval")
    for key, stats in payload.get("summary", {}).items():
        assigned = stats.get("mean_assigned_ratio")
        table.add_row(
            key,
            f"{stats.get('n_ok', 0)}/{stats.get('n_files', 0)}",
            f"{stats['cold_latency_s']:.3f}" if stats.get("cold_latency_s") is not None else "-",
            f"{stats['warm_mean_latency_s']:.3f}"
            if stats.get("warm_mean_latency_s") is not None
            else "-",
            f"{stats['mean_diar_rtf']:.3f}" if stats.get("mean_diar_rtf") is not None else "-",
            f"{assigned * 100:.1f}%" if assigned is not None else "-",
            str(stats.get("qa_evaluable_calls", 0)),
        )
    console.print(table)


@audio_app.command("diarize-shadow")
def audio_diarize_shadow(
    files: list[str] | None = typer.Option(
        None,
        "--file",
        help="Explicit audio file path (repeatable). Uses --pack when omitted.",
    ),
    pack: str = typer.Option(
        "sv_callcenter", "--pack", help="Catalog pack id when --file is omitted"
    ),
    candidate: str = typer.Option("sherpa_onnx", "--candidate"),
    num_speakers: int | None = typer.Option(2, "--num-speakers"),
    asr_backend: str = typer.Option("faster", "--asr-backend"),
    asr_model: str = typer.Option("kb-whisper-large", "--asr-model"),
    device: str = typer.Option("cuda", "--device"),
    language: str = typer.Option("sv", "--language"),
    profile: str = typer.Option("callcenter", "--profile"),
    preprocess_mode: str = typer.Option("callcenter", "--preprocess-mode"),
    shadow_dir: str | None = typer.Option(None, "--shadow-dir"),
    output: str | None = typer.Option(None, "--output"),
    audio_root: str | None = typer.Option(None, "--audio-root"),
) -> None:
    """Run privacy-safe P6 shadow diarization batch (heuristic primary vs local candidate)."""
    from .audio_runner import run_diarization_shadow_batch

    resolved_paths = _resolve_probe_paths(
        files,
        pack,
        audio_root,
        empty_message="Inga ljudfiler hittades för diarize-shadow.",
    )
    payload = run_diarization_shadow_batch(
        resolved_paths,
        candidate_backend=candidate,
        candidate_num_speakers=num_speakers,
        asr_backend=asr_backend,
        asr_model=asr_model,
        device=device,
        language=language,
        profile=profile,
        preprocess_mode=preprocess_mode,
        shadow_store_dir=shadow_dir,
    )
    out = output or _default_output("diarize_shadow")
    _save_report(out, payload)

    table = Table(title="P6 Shadow Diarization Diff (privacy-safe)")
    table.add_column("File")
    table.add_column("Type")
    table.add_column("OK")
    table.add_column("dWord%")
    table.add_column("dTurns")
    table.add_column("QA Primary->Cand")
    for row in payload.get("rows", []):
        delta = row.get("delta") or {}
        pm = row.get("primary_metrics") or {}
        cm = row.get("candidate_metrics") or {}
        dw = delta.get("assigned_word_ratio")
        dt = delta.get("word_turns")
        table.add_row(
            str(row.get("call_ref") or "-"),
            str(row.get("audio_type") or "-"),
            "OK" if row.get("candidate_ok") else str(row.get("candidate_error") or "FAIL"),
            f"{dw * 100:+.1f}pp" if isinstance(dw, int | float) else "-",
            f"{dt:+d}" if isinstance(dt, int) else "-",
            f"{pm.get('qa_status')}->{cm.get('qa_status') if cm else '-'}",
        )
    console.print(table)


@audio_app.command("diarize-init-ref")
def audio_diarize_init_ref(
    files: list[str] | None = typer.Option(
        None,
        "--file",
        help="Explicit audio file path (repeatable). Uses --pack when omitted.",
    ),
    pack: str = typer.Option(
        "sv_callcenter", "--pack", help="Catalog pack id when --file is omitted"
    ),
    output: str = typer.Option(
        "data/import/r08_reference_draft.yaml",
        "--output",
        help="Gitignored draft ReferenceCall YAML output path",
    ),
    asr_backend: str = typer.Option("faster", "--asr-backend"),
    asr_model: str = typer.Option("kb-whisper-large", "--asr-model"),
    diarization_backend: str = typer.Option("sherpa_onnx", "--diarization-backend"),
    num_speakers: int | None = typer.Option(2, "--num-speakers"),
    device: str = typer.Option("cuda", "--device"),
    language: str = typer.Option("sv", "--language"),
    preprocess_mode: str = typer.Option("callcenter", "--preprocess-mode"),
    split: str = typer.Option("dev", "--split"),
    allow_tracked_path: bool = typer.Option(
        False,
        "--allow-tracked-path",
        help="Allow writing outside data/import/ (not recommended; avoid committing PII/text)",
    ),
    audio_root: str | None = typer.Option(None, "--audio-root"),
) -> None:
    """Create an unreviewed local ReferenceCall YAML draft outside Git for R08 annotation."""
    from .audio_runner import build_reference_call_skeletons

    resolved_paths = _resolve_probe_paths(
        files,
        pack,
        audio_root,
        empty_message="Inga ljudfiler hittades för diarize-init-ref.",
    )
    saved = build_reference_call_skeletons(
        resolved_paths,
        output_path=output,
        asr_backend=asr_backend,
        asr_model=asr_model,
        diarization_backend=diarization_backend,
        num_speakers=num_speakers,
        device=device,
        language=language,
        preprocess_mode=preprocess_mode,
        split=split,
        allow_tracked_path=allow_tracked_path,
    )
    console.print(f"[green]R08-utkast sparat (granska manuellt före eval):[/green] {saved}")
