"""Unit tests for sidecar/diarizer.py without requiring PyTorch, FastAPI, or GPU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from diarizer import (
    DEFAULT_MODEL,
    DiarizerService,
    extract_pipeline_outputs,
    extract_turns,
)


@dataclass
class _FakeTurn:
    start: float
    end: float


class _FakeAnnotation:
    def __init__(self, items: list[tuple[_FakeTurn, str, str]]) -> None:
        self._items = items

    def itertracks(self, yield_label: bool = True):
        assert yield_label is True
        return iter(self._items)


class _FakeDiarizeOutput:
    def __init__(self, raw: Any, exclusive: Any = None) -> None:
        self.speaker_diarization = raw
        self.exclusive_speaker_diarization = exclusive


def test_extract_turns_itertracks_and_tuples() -> None:
    ann = _FakeAnnotation(
        [
            (_FakeTurn(5.0, 8.0), "t1", "SPEAKER_01"),
            (_FakeTurn(1.0, 4.0), "t0", "SPEAKER_00"),
        ]
    )
    turns = extract_turns(ann)
    assert turns == [
        {"start": 1.0, "end": 4.0, "speaker": "SPEAKER_00"},
        {"start": 5.0, "end": 8.0, "speaker": "SPEAKER_01"},
    ]

    tuple_turns = extract_turns([(_FakeTurn(2.0, 3.0), "SPEAKER_02")])
    assert tuple_turns == [{"start": 2.0, "end": 3.0, "speaker": "SPEAKER_02"}]


def test_extract_pipeline_outputs_v4_and_legacy() -> None:
    raw = _FakeAnnotation([(_FakeTurn(0.0, 5.0), "0", "S0"), (_FakeTurn(3.0, 6.0), "1", "S1")])
    excl = _FakeAnnotation([(_FakeTurn(0.0, 3.5), "0", "S0"), (_FakeTurn(3.5, 6.0), "1", "S1")])
    out_v4 = _FakeDiarizeOutput(raw=raw, exclusive=excl)
    exclusive_turns, raw_turns = extract_pipeline_outputs(out_v4)
    assert len(raw_turns) == 2
    assert exclusive_turns[0]["end"] == 3.5

    # Missing exclusive falls back to raw turns.
    exclusive_fb, raw_fb = extract_pipeline_outputs(_FakeDiarizeOutput(raw=raw, exclusive=None))
    assert exclusive_fb == raw_fb

    # Legacy Annotation directly.
    leg_excl, leg_raw = extract_pipeline_outputs(raw)
    assert leg_excl == leg_raw == raw_turns


def test_service_unconstrained_12_speakers_and_temp_cleanup(tmp_path: Path) -> None:
    captured_kwargs: dict[str, Any] = {}
    decoded_paths: list[Path] = []

    def fake_decode(_in_path: Path, out_wav: Path) -> None:
        decoded_paths.append(out_wav)
        out_wav.write_bytes(b"RIFFfake")

    def fake_waveform_loader(_wav_path: Path) -> tuple[dict[str, Any], float]:
        return {"waveform": object(), "sample_rate": 16000}, 120.0

    def fake_pipeline(_audio_input: Any, **kwargs: Any) -> Any:
        captured_kwargs.clear()
        captured_kwargs.update(kwargs)
        items = [(_FakeTurn(float(i * 10), float(i * 10 + 9)), f"t{i}", f"SPEAKER_{i:02d}") for i in range(12)]
        ann = _FakeAnnotation(items)
        return _FakeDiarizeOutput(raw=ann, exclusive=ann)

    svc = DiarizerService(
        model_id=DEFAULT_MODEL,
        device="cpu",
        hf_token="hf_test",
        pipeline_loader=lambda _m, _t, _d: fake_pipeline,
        decode_fn=fake_decode,
        waveform_loader=fake_waveform_loader,
    )
    assert svc.health()["loaded"] is False

    audio_file = tmp_path / "ep.mp3"
    audio_file.write_bytes(b"mp3")
    result = svc.diarize_file(audio_file)

    assert svc.health()["loaded"] is True
    assert captured_kwargs == {}  # Unconstrained for 10+ speakers.
    assert result["backend"] == "pyannote-community-1"
    assert result["device"] == "cpu"
    assert result["speaker_count"] == 12
    assert len(result["exclusive_turns"]) == 12
    assert result["audio_duration_seconds"] == 120.0
    assert result["timing"]["rtf"] is not None
    assert result["resources"]["peak_vram_mb"] is None
    assert result["resources"]["peak_rss_mb"] > 0
    assert decoded_paths and not decoded_paths[0].exists()

    # Speaker bound forwarding checks.
    svc.diarize_file(audio_file, min_speakers=2, max_speakers=15)
    assert captured_kwargs == {"min_speakers": 2, "max_speakers": 15}
    svc.diarize_file(audio_file, num_speakers=4)
    assert captured_kwargs == {"num_speakers": 4}


def test_service_cleans_temp_wav_on_error_and_validates_bounds(tmp_path: Path) -> None:
    decoded_paths: list[Path] = []

    def fake_decode(_in_path: Path, out_wav: Path) -> None:
        decoded_paths.append(out_wav)
        out_wav.write_bytes(b"RIFFfake")

    def boom_pipeline(_audio_input: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("inference exploded")

    svc = DiarizerService(
        device="cpu",
        pipeline_loader=lambda _m, _t, _d: boom_pipeline,
        decode_fn=fake_decode,
        waveform_loader=lambda _p: ({"waveform": None, "sample_rate": 16000}, 10.0),
    )

    audio_file = tmp_path / "ep.mp3"
    audio_file.write_bytes(b"mp3")

    with pytest.raises(ValueError, match="min_speakers cannot be greater"):
        svc.diarize_file(audio_file, min_speakers=5, max_speakers=2)

    with pytest.raises(RuntimeError, match="inference exploded"):
        svc.diarize_file(audio_file)

    assert decoded_paths and not decoded_paths[0].exists()
