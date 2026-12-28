"""Transcript formatters (matching single_pass_detector.py) and report renderers."""

from __future__ import annotations

from typing import Any

from .align import AdBoundaryCheck, AlignedSegment, SpeakerSummary
from .sidecar_client import DiarizationResult


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _spk_label(speaker: str | None) -> str:
    return speaker if speaker is not None else "S?"


def _approx_tokens(text: str) -> int:
    return max(0, round(len(text) / 4))


def format_speaker_header(summaries: list[SpeakerSummary]) -> str:
    """Compact speaker summary header showing duration, share, and turns."""
    if not summaries:
        return ""
    lines = ["## Speakers"]
    for s in summaries:
        lines.append(
            f"- [{s.speaker_id}] {_fmt_mmss(s.total_seconds)} "
            f"({s.share * 100:.1f}%, {s.turn_count} turns)"
        )
    return "\n".join(lines)


def render_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    """Render a side-by-side Markdown comparison table across backend reports."""
    if not reports:
        return "_No backend reports found._\n"

    ep = reports[0].get("episode", {})
    lines: list[str] = [
        f"# Diarization Backend Comparison: {ep.get('podcast_name', '')} — "
        f"{ep.get('title') or ep.get('episode_id', '')}",
        "",
        f"- **Feed / Episode:** `{ep.get('slug', '')}` / `{ep.get('episode_id', '')}`",
        f"- **Audio Duration:** {_fmt_mmss(float(ep.get('audio_duration_seconds') or 0.0))} "
        f"({float(ep.get('audio_duration_seconds') or 0.0):.1f}s)",
        "",
        "| Backend | Device | Decode | Inference | Total | RTF | Speed | Peak VRAM | Peak RSS | Speakers | Ad Starts ±5s | Ad Ends ±5s |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for report in reports:
        perf = report.get("performance", {})
        align = report.get("alignment", {})
        ads = report.get("ad_boundaries", {})
        n_ads = int(ads.get("marker_count") or 0)
        start_col = f"{ads.get('start_hits', 0)}/{n_ads}" if n_ads > 0 else "n/a"
        end_col = f"{ads.get('end_hits', 0)}/{n_ads}" if n_ads > 0 else "n/a"
        lines.append(
            f"| `{perf.get('backend', 'unknown')}` "
            f"| `{perf.get('device', 'unknown')}` "
            f"| {_fmt_opt(perf.get('decode_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('inference_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('total_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('rtf'))} "
            f"| {_fmt_opt(perf.get('speed_x_realtime'), 'x')} "
            f"| {_fmt_opt(perf.get('peak_vram_mb'), ' MiB')} "
            f"| {_fmt_opt(perf.get('peak_rss_mb'), ' MiB')} "
            f"| {align.get('speaker_count', 'n/a')} "
            f"| {start_col} "
            f"| {end_col} |"
        )
    lines.append("")
    return "\n".join(lines)


def format_baseline_transcript(
    segments: list[dict[str, Any]],
    *,
    min_gap_callout: float = 1.5,
) -> str:
    """Exact replica of MinusPod single_pass_detector.format_indexed_transcript."""
    lines: list[str] = []
    prev_end: float | None = None
    gap_displayed = False
    for idx, seg in enumerate(segments or []):
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        if prev_end is not None:
            gap = max(0.0, start - prev_end)
            if gap >= min_gap_callout:
                lines.append(
                    f"[gap of {gap:.1f}s (no transcript, likely silence, jingle, or unintelligible speech)]"
                    if not gap_displayed
                    else f"[gap {gap:.1f}s]"
                )
                gap_displayed = True
        lines.append(f"[{idx}] {(seg.get('text') or '').strip()}")
        prev_end = end
    return "\n".join(lines)


def render_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    """Render a side-by-side Markdown comparison table across backend reports."""
    if not reports:
        return "_No backend reports found._\n"

    ep = reports[0].get("episode", {})
    lines: list[str] = [
        f"# Diarization Backend Comparison: {ep.get('podcast_name', '')} — "
        f"{ep.get('title') or ep.get('episode_id', '')}",
        "",
        f"- **Feed / Episode:** `{ep.get('slug', '')}` / `{ep.get('episode_id', '')}`",
        f"- **Audio Duration:** {_fmt_mmss(float(ep.get('audio_duration_seconds') or 0.0))} "
        f"({float(ep.get('audio_duration_seconds') or 0.0):.1f}s)",
        "",
        "| Backend | Device | Decode | Inference | Total | RTF | Speed | Peak VRAM | Peak RSS | Speakers | Ad Starts ±5s | Ad Ends ±5s |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for report in reports:
        perf = report.get("performance", {})
        align = report.get("alignment", {})
        ads = report.get("ad_boundaries", {})
        n_ads = int(ads.get("marker_count") or 0)
        start_col = f"{ads.get('start_hits', 0)}/{n_ads}" if n_ads > 0 else "n/a"
        end_col = f"{ads.get('end_hits', 0)}/{n_ads}" if n_ads > 0 else "n/a"
        lines.append(
            f"| `{perf.get('backend', 'unknown')}` "
            f"| `{perf.get('device', 'unknown')}` "
            f"| {_fmt_opt(perf.get('decode_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('inference_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('total_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('rtf'))} "
            f"| {_fmt_opt(perf.get('speed_x_realtime'), 'x')} "
            f"| {_fmt_opt(perf.get('peak_vram_mb'), ' MiB')} "
            f"| {_fmt_opt(perf.get('peak_rss_mb'), ' MiB')} "
            f"| {align.get('speaker_count', 'n/a')} "
            f"| {start_col} "
            f"| {end_col} |"
        )
    lines.append("")
    return "\n".join(lines)


def format_augmented_transcript(
    aligned_segments: list[AlignedSegment],
    *,
    summaries: list[SpeakerSummary] | None = None,
    min_gap_callout: float = 1.5,
    inline_mid_cue: bool = True,
    repeat_speaker: bool = True,
) -> str:
    """Render an indexed transcript augmented with speaker IDs and gap markers."""
    parts: list[str] = []
    if summaries:
        parts.append(format_speaker_header(summaries))
        parts.append("")

    prev_end: float | None = None
    prev_speaker: str | None = None
    has_prev_speaker = False
    gap_displayed = False

    for seg in aligned_segments or []:
        if prev_end is not None:
            gap = max(0.0, seg.start - prev_end)
            if gap >= min_gap_callout:
                parts.append(
                    f"[gap of {gap:.1f}s (no transcript, likely silence, jingle, or unintelligible speech)]"
                    if not gap_displayed
                    else f"[gap {gap:.1f}s]"
                )
                gap_displayed = True

        if inline_mid_cue and seg.has_mid_cue_switch and seg.word_runs:
            inline_chunks: list[str] = []
            for run_idx, run in enumerate(seg.word_runs):
                tag = f"[{_spk_label(run.speaker)}]"
                if run_idx == 0 and not repeat_speaker and has_prev_speaker and run.speaker == prev_speaker:
                    inline_chunks.append(run.text)
                else:
                    inline_chunks.append(f"{tag} {run.text}")
                prev_speaker = run.speaker
                has_prev_speaker = True
            parts.append(f"[{seg.index}] {' '.join(inline_chunks)}")
        else:
            emit_tag = repeat_speaker or (not has_prev_speaker) or (seg.speaker != prev_speaker)
            if emit_tag:
                parts.append(f"[{seg.index}] [{_spk_label(seg.speaker)}] {seg.text}")
            else:
                parts.append(f"[{seg.index}] {seg.text}")
            prev_speaker = seg.speaker
            has_prev_speaker = True

        prev_end = seg.end

    return "\n".join(parts)


def compute_token_overhead(
    segments: list[dict[str, Any]],
    aligned_segments: list[AlignedSegment],
    summaries: list[SpeakerSummary],
    *,
    min_gap_callout: float = 1.5,
    inline_mid_cue: bool = True,
) -> dict[str, Any]:
    """Compare character and approximate token counts (chars / 4)."""
    baseline = format_baseline_transcript(segments, min_gap_callout=min_gap_callout)
    repeat_text = format_augmented_transcript(
        aligned_segments,
        summaries=summaries,
        min_gap_callout=min_gap_callout,
        inline_mid_cue=inline_mid_cue,
        repeat_speaker=True,
    )
    changes_only_text = format_augmented_transcript(
        aligned_segments,
        summaries=summaries,
        min_gap_callout=min_gap_callout,
        inline_mid_cue=inline_mid_cue,
        repeat_speaker=False,
    )
    base_chars = len(baseline)
    rep_chars = len(repeat_text)
    chg_chars = len(changes_only_text)

    def _pct(new: int, old: int) -> float:
        return round(((new - old) / old) * 100.0, 2) if old > 0 else 0.0

    return {
        "baseline_chars": base_chars,
        "baseline_approx_tokens": _approx_tokens(baseline),
        "repeat_speaker_chars": rep_chars,
        "repeat_speaker_approx_tokens": _approx_tokens(repeat_text),
        "repeat_speaker_overhead_pct": _pct(rep_chars, base_chars),
        "changes_only_chars": chg_chars,
        "changes_only_approx_tokens": _approx_tokens(changes_only_text),
        "changes_only_overhead_pct": _pct(chg_chars, base_chars),
    }


def build_report_json(
    *,
    slug: str,
    episode_id: str,
    episode_meta: dict[str, Any],
    segments: list[dict[str, Any]],
    result: DiarizationResult,
    aligned_segments: list[AlignedSegment],
    summaries: list[SpeakerSummary],
    ad_checks: list[AdBoundaryCheck],
    formatting: dict[str, Any],
    min_gap_callout: float = 1.5,
) -> dict[str, Any]:
    timing = result.timing or {}
    resources = result.resources or {}
    rtf = timing.get("rtf")
    speed_x = round(1.0 / rtf, 2) if isinstance(rtf, (int, float)) and rtf > 0 else None

    token_overhead = compute_token_overhead(
        segments,
        aligned_segments,
        summaries,
        min_gap_callout=min_gap_callout,
        inline_mid_cue=bool(formatting.get("inline_mid_cue", True)),
    )

    unattributed_count = sum(1 for seg in aligned_segments if seg.speaker is None)
    mid_cue_switches = sum(1 for seg in aligned_segments if seg.has_mid_cue_switch)

    start_hits = sum(1 for c in ad_checks if c.start_transition is not None)
    end_hits = sum(1 for c in ad_checks if c.end_transition is not None)

    return {
        "episode": {
            "slug": slug,
            "episode_id": episode_id,
            "title": episode_meta.get("title") or "",
            "podcast_name": episode_meta.get("podcastName") or episode_meta.get("podcast_name") or slug,
            "audio_duration_seconds": result.audio_duration_seconds,
            "segment_count": len(segments),
        },
        "performance": {
            "backend": result.backend,
            "model": result.model,
            "device": result.device,
            "decode_seconds": timing.get("decode_seconds"),
            "fbank_seconds": timing.get("fbank_seconds"),
            "inference_seconds": timing.get("inference_seconds"),
            "clustering_seconds": timing.get("clustering_seconds"),
            "total_seconds": timing.get("total_seconds"),
            "client_wall_seconds": result.client_wall_seconds,
            "rtf": rtf,
            "speed_x_realtime": speed_x,
            "peak_vram_mb": resources.get("peak_vram_mb"),
            "peak_rss_mb": resources.get("peak_rss_mb"),
            "window_count": timing.get("window_count"),
            "clean_window_count": timing.get("clean_window_count"),
        },
        "alignment": {
            "speaker_count": len(summaries),
            "unattributed_segments": unattributed_count,
            "mid_cue_switches": mid_cue_switches,
            "formatting": formatting,
        },
        "token_overhead": token_overhead,
        "speakers": [
            {
                "speaker_id": s.speaker_id,
                "raw_label": s.raw_label,
                "total_seconds": s.total_seconds,
                "share": round(s.share, 4),
                "turn_count": s.turn_count,
                "first_seen": s.first_seen,
                "last_seen": s.last_seen,
                "sample_text": s.sample_text,
            }
            for s in summaries
        ],
        "ad_boundaries": {
            "marker_count": len(ad_checks),
            "start_hits": start_hits,
            "end_hits": end_hits,
            "checks": [
                {
                    "ad_index": c.ad_index,
                    "category": c.category,
                    "sponsor": c.sponsor,
                    "start": c.start,
                    "end": c.end,
                    "start_transition": c.start_transition,
                    "start_delta_s": c.start_delta_s,
                    "end_transition": c.end_transition,
                    "end_delta_s": c.end_delta_s,
                }
                for c in ad_checks
            ],
        },
    }


def _fmt_opt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value}{suffix}"


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render report.json dict into a readable Markdown benchmark report."""
    ep = report["episode"]
    perf = report["performance"]
    align = report["alignment"]
    tok = report["token_overhead"]
    speakers = report["speakers"]
    ads = report["ad_boundaries"]

    lines: list[str] = [
        f"# Diarization Benchmark Report: {ep['podcast_name']} — {ep['title'] or ep['episode_id']}",
        "",
        f"- **Feed / Episode:** `{ep['slug']}` / `{ep['episode_id']}`",
        f"- **Audio Duration:** {_fmt_mmss(ep['audio_duration_seconds'])} ({ep['audio_duration_seconds']:.1f}s)",
        f"- **Transcript Segments:** {ep['segment_count']} "
        f"(unattributed: {align['unattributed_segments']}, mid-cue switches: {align['mid_cue_switches']})",
        "",
        "## Performance & Resources",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Backend | `{perf['backend']}` |",
        f"| Model | `{perf['model']}` |",
        f"| Device | `{perf['device']}` |",
        f"| Decode time | {_fmt_opt(perf['decode_seconds'], 's')} |",
        *(
            [f"| FBank extraction | {_fmt_opt(perf['fbank_seconds'], 's')} |"]
            if perf.get("fbank_seconds") is not None
            else []
        ),
        f"| Inference time | {_fmt_opt(perf['inference_seconds'], 's')} |",
        *(
            [f"| Clustering & merge | {_fmt_opt(perf['clustering_seconds'], 's')} |"]
            if perf.get("clustering_seconds") is not None
            else []
        ),
        f"| Total | {_fmt_opt(perf['total_seconds'], 's')} |",
        f"| Client wall time | {_fmt_opt(perf['client_wall_seconds'], 's')} |",
        f"| Real-Time Factor (RTF) | {_fmt_opt(perf['rtf'])} |",
        f"| Speed | {_fmt_opt(perf['speed_x_realtime'], 'x realtime')} |",
        f"| Peak VRAM | {_fmt_opt(perf['peak_vram_mb'], ' MiB')} |",
        f"| Peak RSS | {_fmt_opt(perf['peak_rss_mb'], ' MiB')} |",
        "",
        "## Token Overhead Estimate (chars / 4)",
        "",
        "| Variant | Chars | Approx Tokens | Overhead vs Baseline |",
        "| :--- | ---: | ---: | ---: |",
        f"| Baseline (`[idx] text`) | {tok['baseline_chars']:,} | {tok['baseline_approx_tokens']:,} | — |",
        f"| Repeat speaker (`[idx] [S0] text`) | {tok['repeat_speaker_chars']:,} | "
        f"{tok['repeat_speaker_approx_tokens']:,} | +{tok['repeat_speaker_overhead_pct']:.1f}% |",
        f"| Changes only | {tok['changes_only_chars']:,} | "
        f"{tok['changes_only_approx_tokens']:,} | +{tok['changes_only_overhead_pct']:.1f}% |",
        "",
        f"## Speakers ({len(speakers)} detected)",
        "",
        "| ID | Raw Label | Duration | Share | Turns | Span | Sample |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]

    for s in speakers:
        span = f"{_fmt_mmss(s['first_seen'])}–{_fmt_mmss(s['last_seen'])}"
        sample = _escape_md_cell(s["sample_text"])
        lines.append(
            f"| `{s['speaker_id']}` | `{s['raw_label']}` | {_fmt_mmss(s['total_seconds'])} | "
            f"{s['share'] * 100:.1f}% | {s['turn_count']} | {span} | {sample} |"
        )

    lines.append("")
    if ads["marker_count"] > 0:
        n = ads["marker_count"]
        lines.extend(
            [
                f"## Ad-Marker Boundary Alignment (±5.0s)",
                "",
                f"- **Start transitions matched:** {ads['start_hits']}/{n} "
                f"({ads['start_hits'] / n * 100:.0f}%)",
                f"- **End transitions matched:** {ads['end_hits']}/{n} "
                f"({ads['end_hits'] / n * 100:.0f}%)",
                "",
                "| # | Category | Sponsor | Window | Start Transition | End Transition |",
                "| ---: | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for c in ads["checks"]:
            win = f"{_fmt_mmss(c['start'])}–{_fmt_mmss(c['end'])}"
            sponsor = _escape_md_cell(c["sponsor"] or "—")
            st = (
                f"`{c['start_transition']}` ({c['start_delta_s']:+.2f}s)"
                if c["start_transition"]
                else "none"
            )
            et = (
                f"`{c['end_transition']}` ({c['end_delta_s']:+.2f}s)"
                if c["end_transition"]
                else "none"
            )
            lines.append(f"| {c['ad_index']} | `{c['category']}` | {sponsor} | {win} | {st} | {et} |")
        lines.append("")
    else:
        lines.extend(
            [
                "## Ad-Marker Boundary Alignment",
                "",
                "_No `adMarkers` present in cached episode metadata._",
                "",
            ]
        )

    return "\n".join(lines)


def render_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    """Render a side-by-side Markdown comparison table across backend reports."""
    if not reports:
        return "_No backend reports found._\n"

    ep = reports[0].get("episode", {})
    lines: list[str] = [
        f"# Diarization Backend Comparison: {ep.get('podcast_name', '')} — "
        f"{ep.get('title') or ep.get('episode_id', '')}",
        "",
        f"- **Feed / Episode:** `{ep.get('slug', '')}` / `{ep.get('episode_id', '')}`",
        f"- **Audio Duration:** {_fmt_mmss(float(ep.get('audio_duration_seconds') or 0.0))} "
        f"({float(ep.get('audio_duration_seconds') or 0.0):.1f}s)",
        "",
        "| Backend | Device | Decode | Inference | Total | RTF | Speed | Peak VRAM | Peak RSS | Speakers | Ad Starts ±5s | Ad Ends ±5s |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for report in reports:
        perf = report.get("performance", {})
        align = report.get("alignment", {})
        ads = report.get("ad_boundaries", {})
        n_ads = int(ads.get("marker_count") or 0)
        start_col = f"{ads.get('start_hits', 0)}/{n_ads}" if n_ads > 0 else "n/a"
        end_col = f"{ads.get('end_hits', 0)}/{n_ads}" if n_ads > 0 else "n/a"
        lines.append(
            f"| `{perf.get('backend', 'unknown')}` "
            f"| `{perf.get('device', 'unknown')}` "
            f"| {_fmt_opt(perf.get('decode_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('inference_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('total_seconds'), 's')} "
            f"| {_fmt_opt(perf.get('rtf'))} "
            f"| {_fmt_opt(perf.get('speed_x_realtime'), 'x')} "
            f"| {_fmt_opt(perf.get('peak_vram_mb'), ' MiB')} "
            f"| {_fmt_opt(perf.get('peak_rss_mb'), ' MiB')} "
            f"| {align.get('speaker_count', 'n/a')} "
            f"| {start_col} "
            f"| {end_col} |"
        )
    lines.append("")
    return "\n".join(lines)
