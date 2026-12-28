"""Tests for transcript formatters and Markdown/JSON report rendering."""

from __future__ import annotations

from diarizebench.align import align_segments, analyze_ad_boundaries
from diarizebench.formatters import (
    build_report_json,
    format_augmented_transcript,
    format_baseline_transcript,
    render_markdown_report,
)
from diarizebench.sidecar_client import DiarizationResult, DiarizationTurn


def test_gap_formatting_parity_and_speaker_modes() -> None:
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Welcome back."},
        {"start": 2.2, "end": 4.0, "text": "Today we talk tech."},
        {"start": 6.5, "end": 9.0, "text": "Sponsored by Acme."},
        {"start": 11.0, "end": 13.0, "text": "Back to the show."},
        {"start": 20.0, "end": 22.0, "text": "Unattributed line."},
    ]
    baseline = format_baseline_transcript(segments, min_gap_callout=1.5)
    assert baseline.splitlines() == [
        "[0] Welcome back.",
        "[1] Today we talk tech.",
        "[gap of 2.5s (no transcript, likely silence, jingle, or unintelligible speech)]",
        "[2] Sponsored by Acme.",
        "[gap 2.0s]",
        "[3] Back to the show.",
        "[gap 7.0s]",
        "[4] Unattributed line.",
    ]

    result = DiarizationResult(
        backend="pyannote-community-1",
        model="pyannote/speaker-diarization-community-1",
        device="cuda",
        audio_duration_seconds=22.0,
        speaker_count=2,
        exclusive_turns=[
            DiarizationTurn(start=0.0, end=4.0, speaker="H"),
            DiarizationTurn(start=6.5, end=9.0, speaker="A"),
            DiarizationTurn(start=11.0, end=13.0, speaker="H"),
        ],
        turns=[],
        timing={"decode_seconds": 0.5, "inference_seconds": 1.1, "total_seconds": 1.6, "rtf": 0.05},
        resources={"peak_vram_mb": 1024.0, "peak_rss_mb": 1500.0},
        client_wall_seconds=1.8,
    )
    aligned, summaries = align_segments(segments, result, speaker_order="duration")

    repeat_txt = format_augmented_transcript(aligned, summaries=summaries, repeat_speaker=True)
    assert "## Speakers" in repeat_txt
    assert "[0] [S0] Welcome back." in repeat_txt
    assert "[1] [S0] Today we talk tech." in repeat_txt
    assert "[2] [S1] Sponsored by Acme." in repeat_txt
    assert "[3] [S0] Back to the show." in repeat_txt
    assert "[4] [S?] Unattributed line." in repeat_txt

    changes_txt = format_augmented_transcript(aligned, summaries=summaries, repeat_speaker=False)
    assert "[0] [S0] Welcome back." in changes_txt
    assert "[1] Today we talk tech." in changes_txt
    assert "[2] [S1] Sponsored by Acme." in changes_txt
    assert "[3] [S0] Back to the show." in changes_txt
    assert "[4] [S?] Unattributed line." in changes_txt

    ad_checks = analyze_ad_boundaries(
        aligned, {"adMarkers": [{"start": 6.5, "end": 9.0, "category": "sponsor", "sponsor": "Acme"}]}
    )
    report = build_report_json(
        slug="demo-feed",
        episode_id="ep1",
        episode_meta={"title": "Episode 1", "podcastName": "Demo Pod"},
        segments=segments,
        result=result,
        aligned_segments=aligned,
        summaries=summaries,
        ad_checks=ad_checks,
        formatting={"speaker_order": "duration", "repeat_speaker": True, "inline_mid_cue": True},
    )
    assert report["performance"]["speed_x_realtime"] == 20.0
    assert report["alignment"]["unattributed_segments"] == 1
    assert report["token_overhead"]["repeat_speaker_chars"] > report["token_overhead"]["changes_only_chars"]
    assert report["ad_boundaries"]["start_hits"] == 1

    md = render_markdown_report(report)
    assert "# Diarization Benchmark Report: Demo Pod — Episode 1" in md
    assert "`pyannote-community-1`" in md
    assert "20.0x realtime" in md
    assert "Acme" in md
    assert "S0->S1" in md


def test_inline_mid_cue_formatting() -> None:
    segments = [
        {
            "start": 0.0,
            "end": 4.0,
            "text": "See you later. Brought to you by Acme.",
            "words": [
                {"start": 0.0, "end": 0.6, "word": "See "},
                {"start": 0.6, "end": 1.2, "word": "you "},
                {"start": 1.2, "end": 1.9, "word": "later. "},
                {"start": 2.0, "end": 2.6, "word": "Brought "},
                {"start": 2.6, "end": 3.0, "word": "to "},
                {"start": 3.0, "end": 3.4, "word": "you "},
                {"start": 3.4, "end": 3.7, "word": "by "},
                {"start": 3.7, "end": 4.0, "word": "Acme."},
            ],
        }
    ]
    result = DiarizationResult(
        backend="test",
        model="test",
        device="cpu",
        audio_duration_seconds=4.0,
        speaker_count=2,
        exclusive_turns=[
            DiarizationTurn(start=0.0, end=2.0, speaker="H"),
            DiarizationTurn(start=2.0, end=4.0, speaker="A"),
        ],
        turns=[],
    )
    aligned, _ = align_segments(segments, result, speaker_order="arrival")
    rendered = format_augmented_transcript(aligned, inline_mid_cue=True)
    assert rendered == "[0] [S0] See you later. [S1] Brought to you by Acme."
