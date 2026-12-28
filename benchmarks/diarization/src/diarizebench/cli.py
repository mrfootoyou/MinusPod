"""Typer CLI entry point for diarizebench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .align import align_segments, analyze_ad_boundaries
from .config import load_config
from .formatters import (
    build_report_json,
    format_augmented_transcript,
    render_comparison_markdown,
    render_markdown_report,
)
from .minuspod_client import MinusPodClient, MinusPodClientError, parse_episode_url
from .onnx_diarizer import recluster_from_embeddings, run_onnx_diarization
from .onnx_models import DEFAULT_ONNX_MODEL, MODEL_PRESETS
from .sidecar_client import DiarizationResult, SidecarClient, SidecarClientError

app = typer.Typer(
    name="diarizebench",
    help="Benchmark speaker diarization on MinusPod episodes.",
    no_args_is_help=True,
)


def _resolve_target(
    slug: Optional[str],
    episode: Optional[str],
    episode_url: Optional[str],
) -> tuple[str, str]:
    if episode_url:
        parsed_slug, parsed_ep = parse_episode_url(episode_url)
        return parsed_slug, parsed_ep
    if slug and episode:
        return slug, episode
    raise typer.BadParameter("Provide either --episode-url or both --slug and --episode.")


def _write_outputs(
    out_dir: Path,
    *,
    slug: str,
    episode_id: str,
    episode_meta: dict,
    segments: list[dict],
    result: DiarizationResult,
    speaker_order: str,
    changes_only: bool,
    inline_mid_cue: bool,
    min_gap_callout: float,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    aligned, summaries = align_segments(
        segments,
        result,
        speaker_order=speaker_order,
    )
    ad_checks = analyze_ad_boundaries(aligned, episode_meta)

    transcript = format_augmented_transcript(
        aligned,
        summaries=summaries,
        min_gap_callout=min_gap_callout,
        inline_mid_cue=inline_mid_cue,
        repeat_speaker=not changes_only,
    )
    formatting = {
        "speaker_order": speaker_order,
        "repeat_speaker": not changes_only,
        "inline_mid_cue": inline_mid_cue,
        "min_gap_callout": min_gap_callout,
    }
    report = build_report_json(
        slug=slug,
        episode_id=episode_id,
        episode_meta=episode_meta,
        segments=segments,
        result=result,
        aligned_segments=aligned,
        summaries=summaries,
        ad_checks=ad_checks,
        formatting=formatting,
        min_gap_callout=min_gap_callout,
    )
    markdown = render_markdown_report(report)

    (out_dir / "diarization_raw.json").write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8"
    )
    (out_dir / "transcript_augmented.txt").write_text(transcript + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    return report


def _print_summary(report: dict, out_dir: Path) -> None:
    ep = report["episode"]
    perf = report["performance"]
    ads = report["ad_boundaries"]
    typer.echo(
        f"Episode:  {ep['slug']}/{ep['episode_id']} "
        f"({ep['audio_duration_seconds']:.1f}s, {ep['segment_count']} segments)"
    )
    typer.echo(
        f"Backend:  {perf['backend']} ({perf['model']}) on {perf['device']}"
    )
    typer.echo(
        f"Timing:   inference={perf['inference_seconds']}s, total={perf['total_seconds']}s, "
        f"RTF={perf['rtf']} ({perf['speed_x_realtime']}x realtime)"
    )
    typer.echo(
        f"Memory:   peak_vram={perf['peak_vram_mb']} MiB, peak_rss={perf['peak_rss_mb']} MiB"
    )
    typer.echo(f"Speakers: {report['alignment']['speaker_count']} detected")
    if ads["marker_count"] > 0:
        n = ads["marker_count"]
        typer.echo(
            f"Ads ±5s:  start {ads['start_hits']}/{n}, end {ads['end_hits']}/{n}"
        )
    typer.echo(f"Output:   {out_dir}")


@app.command()
def health(
    sidecar_url: Optional[str] = typer.Option(None, help="Override DIARIZE_SIDECAR_URL."),
) -> None:
    """Check diarization sidecar reachability, model, and device."""
    cfg = load_config(sidecar_url=sidecar_url)
    client = SidecarClient(cfg.sidecar_url)
    try:
        data = client.health()
    except SidecarClientError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(data, indent=2))


@app.command()
def fetch(
    slug: Optional[str] = typer.Option(None, help="MinusPod feed slug."),
    episode: Optional[str] = typer.Option(None, help="MinusPod episode ID."),
    episode_url: Optional[str] = typer.Option(None, help="MinusPod UI episode URL."),
    base_url: Optional[str] = typer.Option(None, help="Override MINUSPOD_BASE_URL."),
    token: Optional[str] = typer.Option(None, help="Override MINUSPOD_API_TOKEN."),
    audio: Optional[Path] = typer.Option(None, help="Local audio file fallback if original.mp3 is unavailable."),
    force: bool = typer.Option(False, help="Re-download even if cached."),
) -> None:
    """Download and cache episode metadata, original segments, and audio."""
    target_slug, target_ep = _resolve_target(slug, episode, episode_url)
    cfg = load_config(base_url=base_url, api_token=token)
    client = MinusPodClient(cfg.base_url, cfg.api_token)
    try:
        cached = client.fetch_episode(
            target_slug,
            target_ep,
            cfg.cache_dir,
            audio_override=audio,
            force=force,
        )
    except MinusPodClientError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Cached:   {cached.cache_dir}")
    typer.echo(f"Audio:    {cached.audio_path} ({cached.audio_source})")
    typer.echo(f"Segments: {len(cached.segments)}")


@app.command()
def run(
    slug: Optional[str] = typer.Option(None, help="MinusPod feed slug."),
    episode: Optional[str] = typer.Option(None, help="MinusPod episode ID."),
    episode_url: Optional[str] = typer.Option(None, help="MinusPod UI episode URL."),
    base_url: Optional[str] = typer.Option(None, help="Override MINUSPOD_BASE_URL."),
    token: Optional[str] = typer.Option(None, help="Override MINUSPOD_API_TOKEN."),
    backend: str = typer.Option("sidecar", help="Diarization backend: 'sidecar' or 'onnx'."),
    sidecar_url: Optional[str] = typer.Option(None, help="Override DIARIZE_SIDECAR_URL."),
    onnx_model: str = typer.Option(
        DEFAULT_ONNX_MODEL,
        help=f"ONNX model preset ({', '.join(sorted(MODEL_PRESETS))}) or local .onnx path.",
    ),
    device: str = typer.Option("auto", help="ONNX device: 'auto', 'cpu', or 'cuda'."),
    threads: Optional[int] = typer.Option(None, min=1, help="ONNX intra-op CPU thread limit."),
    cluster_threshold: float = typer.Option(
        0.45, help="ONNX cosine distance threshold for agglomerative clustering."
    ),
    min_embed_seconds: float = typer.Option(
        1.2, help="ONNX minimum clean window duration (seconds) included in clustering."
    ),
    max_window_seconds: float = typer.Option(
        6.0, help="ONNX maximum window duration before splitting long cues."
    ),
    min_cluster_seconds: float = typer.Option(
        2.0, help="ONNX minimum total seconds before trying to merge tiny artifact clusters."
    ),
    audio: Optional[Path] = typer.Option(None, help="Local audio file fallback if original.mp3 is unavailable."),
    min_speakers: Optional[int] = typer.Option(None, min=1, help="Lower bound on speakers (sidecar only; default unconstrained)."),
    max_speakers: Optional[int] = typer.Option(None, min=1, help="Upper bound on speakers (sidecar only; default unconstrained)."),
    num_speakers: Optional[int] = typer.Option(None, min=1, help="Exact speaker count override."),
    speaker_order: str = typer.Option("duration", help="Speaker ID ordering: 'duration' or 'arrival'."),
    changes_only: bool = typer.Option(False, help="Emit speaker tag only when the speaker changes."),
    inline_mid_cue: bool = typer.Option(
        True,
        "--inline-mid-cue/--no-inline-mid-cue",
        help="Emit inline [S?] tags for mid-cue word switches.",
    ),
    min_gap_callout: float = typer.Option(1.5, help="Gap threshold in seconds for [gap X.Xs] callouts."),
    force_fetch: bool = typer.Option(False, help="Re-fetch episode assets from MinusPod API."),
    force_diarize: bool = typer.Option(False, help="Re-run diarization even if diarization_raw.json exists (required when changing ONNX tuning flags)."),
    output_dir: Optional[Path] = typer.Option(None, help="Override output directory."),
) -> None:
    """Fetch an episode, run diarization (sidecar or pure ONNX), align transcript, and write reports."""
    if speaker_order not in ("duration", "arrival"):
        raise typer.BadParameter("--speaker-order must be 'duration' or 'arrival'.")
    backend_key = backend.strip().lower()
    if backend_key not in ("sidecar", "onnx"):
        raise typer.BadParameter("--backend must be 'sidecar' or 'onnx'.")
    target_slug, target_ep = _resolve_target(slug, episode, episode_url)
    cfg = load_config(base_url=base_url, api_token=token, sidecar_url=sidecar_url)

    mp_client = MinusPodClient(cfg.base_url, cfg.api_token)
    try:
        cached = mp_client.fetch_episode(
            target_slug,
            target_ep,
            cfg.cache_dir,
            audio_override=audio,
            force=force_fetch,
        )
    except MinusPodClientError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if backend_key == "sidecar":
        default_backend_name = "pyannote-community-1"
    else:
        spec = MODEL_PRESETS.get(onnx_model)
        default_backend_name = spec.backend_name if spec else f"onnx-{Path(onnx_model).stem}"

    default_backend_dir = cfg.results_dir / f"{target_slug}-{target_ep}" / default_backend_name
    raw_cache_dir = Path(output_dir) if output_dir else default_backend_dir
    raw_path = raw_cache_dir / "diarization_raw.json"

    if not force_diarize and raw_path.is_file():
        result = DiarizationResult.from_dict(json.loads(raw_path.read_text(encoding="utf-8")))
        typer.echo(f"Reusing cached diarization: {raw_path}")
    elif backend_key == "sidecar":
        sc_client = SidecarClient(cfg.sidecar_url)
        typer.echo(f"Sending {cached.audio_path} to {cfg.sidecar_url} ...")
        try:
            result = sc_client.diarize(
                cached.audio_path,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                num_speakers=num_speakers,
            )
        except SidecarClientError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    else:
        typer.echo(f"Running ONNX diarization ({onnx_model}, device={device}) on {cached.audio_path} ...")
        try:
            result = run_onnx_diarization(
                cached.audio_path,
                cached.segments,
                model=onnx_model,
                device=device,
                threads=threads,
                cache_dir=cfg.cache_dir,
                cluster_threshold=cluster_threshold,
                min_embed_seconds=min_embed_seconds,
                max_window_seconds=max_window_seconds,
                min_cluster_seconds=min_cluster_seconds,
                num_speakers=num_speakers,
                save_embeddings_path=raw_cache_dir / "embeddings.npz",
            )
        except (ValueError, RuntimeError, OSError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    out_dir = Path(output_dir) if output_dir else cfg.results_dir / f"{target_slug}-{target_ep}" / result.backend
    report = _write_outputs(
        out_dir,
        slug=target_slug,
        episode_id=target_ep,
        episode_meta=cached.episode_meta,
        segments=cached.segments,
        result=result,
        speaker_order=speaker_order,
        changes_only=changes_only,
        inline_mid_cue=inline_mid_cue,
        min_gap_callout=min_gap_callout,
    )
    _print_summary(report, out_dir)


@app.command()
def render(
    result_dir: Path = typer.Argument(..., help="Directory containing diarization_raw.json."),
    segments_file: Optional[Path] = typer.Option(None, help="Override path to segments.json."),
    episode_file: Optional[Path] = typer.Option(None, help="Override path to episode.json."),
    speaker_order: str = typer.Option("duration", help="Speaker ID ordering: 'duration' or 'arrival'."),
    changes_only: bool = typer.Option(False, help="Emit speaker tag only when the speaker changes."),
    inline_mid_cue: bool = typer.Option(
        True,
        "--inline-mid-cue/--no-inline-mid-cue",
        help="Emit inline [S?] tags for mid-cue word switches.",
    ),
    min_gap_callout: float = typer.Option(1.5, help="Gap threshold in seconds for [gap X.Xs] callouts."),
) -> None:
    """Re-align and re-render transcript and reports without re-running diarization."""
    if speaker_order not in ("duration", "arrival"):
        raise typer.BadParameter("--speaker-order must be 'duration' or 'arrival'.")
    raw_path = result_dir / "diarization_raw.json"
    if not raw_path.is_file():
        typer.echo(f"Error: {raw_path} not found.", err=True)
        raise typer.Exit(code=1)

    result = DiarizationResult.from_dict(json.loads(raw_path.read_text(encoding="utf-8")))
    existing_report_path = result_dir / "report.json"
    slug = ""
    episode_id = ""
    if existing_report_path.is_file():
        existing = json.loads(existing_report_path.read_text(encoding="utf-8"))
        slug = existing.get("episode", {}).get("slug", "")
        episode_id = existing.get("episode", {}).get("episode_id", "")

    cfg = load_config()
    ep_cache_dir = cfg.cache_dir / slug / episode_id if (slug and episode_id) else None
    seg_path = segments_file or (ep_cache_dir / "segments.json" if ep_cache_dir else None)
    meta_path = episode_file or (ep_cache_dir / "episode.json" if ep_cache_dir else None)

    if seg_path is None or not seg_path.is_file():
        typer.echo("Error: segments.json not found; pass --segments-file.", err=True)
        raise typer.Exit(code=1)

    segments = json.loads(seg_path.read_text(encoding="utf-8"))
    episode_meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.is_file()) else {}

    report = _write_outputs(
        result_dir,
        slug=slug or episode_meta.get("podcastSlug", "unknown"),
        episode_id=episode_id or episode_meta.get("id", "unknown"),
        episode_meta=episode_meta,
        segments=segments,
        result=result,
        speaker_order=speaker_order,
        changes_only=changes_only,
        inline_mid_cue=inline_mid_cue,
        min_gap_callout=min_gap_callout,
    )
    _print_summary(report, result_dir)


@app.command()
def compare(
    episode_results_dir: Path = typer.Argument(
        ..., help="Episode results directory containing backend subdirs (e.g. results/<slug>-<ep>)."
    ),
    write: bool = typer.Option(False, help="Also write comparison.md inside episode_results_dir."),
) -> None:
    """Compare all backend report.json outputs for one episode side by side."""
    if not episode_results_dir.is_dir():
        typer.echo(f"Error: {episode_results_dir} is not a directory.", err=True)
        raise typer.Exit(code=1)

    reports: list[dict] = []
    for child in sorted(episode_results_dir.iterdir()):
        if not child.is_dir():
            continue
        report_path = child / "report.json"
        if report_path.is_file():
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))

    if not reports:
        typer.echo(f"Error: No report.json files found under {episode_results_dir}.", err=True)
        raise typer.Exit(code=1)

    table = render_comparison_markdown(reports)
    typer.echo(table)
    if write:
        out_path = episode_results_dir / "comparison.md"
        out_path.write_text(table, encoding="utf-8")
        typer.echo(f"Wrote {out_path}")


@app.command()
def sweep(
    result_dir: Path = typer.Argument(
        ..., help="ONNX result directory containing embeddings.npz and diarization_raw.json."
    ),
    thresholds: str = typer.Option(
        "0.45,0.50,0.55,0.60,0.65,0.70",
        help="Comma-separated cosine distance thresholds.",
    ),
    min_cluster_seconds: str = typer.Option(
        "2.0,6.0,10.0",
        help="Comma-separated min_cluster_seconds values.",
    ),
    min_embed_seconds: float = typer.Option(1.2, help="Clean window floor in seconds."),
    segments_file: Optional[Path] = typer.Option(None, help="Override path to segments.json."),
    episode_file: Optional[Path] = typer.Option(None, help="Override path to episode.json."),
) -> None:
    """Sweep ONNX clustering thresholds using cached embeddings.npz (milliseconds per combo)."""
    emb_path = result_dir / "embeddings.npz"
    raw_path = result_dir / "diarization_raw.json"
    if not emb_path.is_file():
        typer.echo(f"Error: {emb_path} not found; re-run with --backend onnx --force-diarize.", err=True)
        raise typer.Exit(code=1)
    if not raw_path.is_file():
        typer.echo(f"Error: {raw_path} not found.", err=True)
        raise typer.Exit(code=1)

    raw_result = DiarizationResult.from_dict(json.loads(raw_path.read_text(encoding="utf-8")))
    existing_report_path = result_dir / "report.json"
    slug = ""
    episode_id = ""
    if existing_report_path.is_file():
        existing = json.loads(existing_report_path.read_text(encoding="utf-8"))
        slug = existing.get("episode", {}).get("slug", "")
        episode_id = existing.get("episode", {}).get("episode_id", "")

    cfg = load_config()
    ep_cache_dir = cfg.cache_dir / slug / episode_id if (slug and episode_id) else None
    seg_path = segments_file or (ep_cache_dir / "segments.json" if ep_cache_dir else None)
    meta_path = episode_file or (ep_cache_dir / "episode.json" if ep_cache_dir else None)
    if seg_path is None or not seg_path.is_file():
        typer.echo("Error: segments.json not found; pass --segments-file.", err=True)
        raise typer.Exit(code=1)

    segments = json.loads(seg_path.read_text(encoding="utf-8"))
    episode_meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta_path and meta_path.is_file())
        else {}
    )

    thresh_vals = [float(x.strip()) for x in thresholds.split(",") if x.strip()]
    min_cl_vals = [float(x.strip()) for x in min_cluster_seconds.split(",") if x.strip()]

    lines = [
        f"# Clustering Sweep: `{raw_result.backend}` (`{slug}/{episode_id}`)",
        "",
        "| Threshold | Min Cluster (s) | Speakers | Unattrib | Top-3 Share | Ad Starts ±5s | Ad Ends ±5s |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for thr in thresh_vals:
        for mcs in min_cl_vals:
            res = recluster_from_embeddings(
                emb_path,
                raw_result,
                cluster_threshold=thr,
                min_embed_seconds=min_embed_seconds,
                min_cluster_seconds=mcs,
            )
            aligned, summaries = align_segments(segments, res, speaker_order="duration")
            ad_checks = analyze_ad_boundaries(aligned, episode_meta)
            unattrib = sum(1 for a in aligned if a.speaker is None)
            top3 = sum(s.share for s in summaries[:3]) * 100.0
            n_ads = len(ad_checks)
            st_col = f"{sum(1 for c in ad_checks if c.start_transition is not None)}/{n_ads}" if n_ads else "n/a"
            en_col = f"{sum(1 for c in ad_checks if c.end_transition is not None)}/{n_ads}" if n_ads else "n/a"
            lines.append(
                f"| {thr:.2f} | {mcs:.1f} | {len(summaries)} | {unattrib} | {top3:.1f}% | {st_col} | {en_col} |"
            )

    typer.echo("\n".join(lines))
