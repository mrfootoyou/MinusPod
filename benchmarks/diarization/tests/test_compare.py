"""Tests for side-by-side backend comparison Markdown rendering."""

from __future__ import annotations

from diarizebench.formatters import render_comparison_markdown


def test_render_comparison_markdown() -> None:
    reports = [
        {
            "episode": {
                "slug": "show",
                "episode_id": "ep1",
                "title": "Ep 1",
                "podcast_name": "Show",
                "audio_duration_seconds": 2500.0,
            },
            "performance": {
                "backend": "pyannote-community-1",
                "device": "cuda",
                "decode_seconds": 4.1,
                "inference_seconds": 30.9,
                "total_seconds": 35.0,
                "rtf": 0.0124,
                "speed_x_realtime": 80.6,
                "peak_vram_mb": 2724.0,
                "peak_rss_mb": 2418.0,
            },
            "alignment": {"speaker_count": 13},
            "ad_boundaries": {"marker_count": 11, "start_hits": 9, "end_hits": 9},
        },
        {
            "episode": {
                "slug": "show",
                "episode_id": "ep1",
                "title": "Ep 1",
                "podcast_name": "Show",
                "audio_duration_seconds": 2500.0,
            },
            "performance": {
                "backend": "onnx-wespeaker-resnet34-lm",
                "device": "cpu",
                "decode_seconds": 2.0,
                "inference_seconds": 8.5,
                "total_seconds": 11.2,
                "rtf": 0.0037,
                "speed_x_realtime": 270.3,
                "peak_vram_mb": None,
                "peak_rss_mb": 420.0,
            },
            "alignment": {"speaker_count": 12},
            "ad_boundaries": {"marker_count": 11, "start_hits": 9, "end_hits": 8},
        },
    ]
    md = render_comparison_markdown(reports)
    assert "# Diarization Backend Comparison: Show — Ep 1" in md
    assert "`pyannote-community-1`" in md
    assert "`onnx-wespeaker-resnet34-lm`" in md
    assert "9/11" in md
    assert "8/11" in md
    assert "270.3x" in md
