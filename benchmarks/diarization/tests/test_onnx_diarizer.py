"""Tests for Method A ASR-guided ONNX diarizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from diarizebench.align import align_segments
from diarizebench.fbank import SAMPLE_RATE
from diarizebench.onnx_diarizer import (
    AudioWindow,
    cluster_windows,
    merge_window_turns,
    plan_windows,
    recluster_from_embeddings,
    run_onnx_diarization,
)


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_cluster_windows_recovers_twelve_speakers() -> None:
    rng = np.random.default_rng(42)
    dim = 32
    basis = np.eye(dim, dtype=np.float32)[:12]
    windows: list[AudioWindow] = []
    embs: list[np.ndarray] = []

    t = 0.0
    for spk in range(12):
        for _ in range(3):
            windows.append(AudioWindow(seg_index=len(windows), start=t, end=t + 2.5))
            noisy = basis[spk] + 0.05 * rng.standard_normal(dim).astype(np.float32)
            embs.append(_unit(noisy))
            t += 3.0

    labels = cluster_windows(windows, np.stack(embs), cluster_threshold=0.45, min_embed_seconds=1.2)
    assert all(lbl is not None for lbl in labels)
    assert len(set(labels)) == 12
    # Each speaker's 3 windows share the exact same label.
    for spk in range(12):
        grp = labels[spk * 3 : (spk + 1) * 3]
        assert len(set(grp)) == 1


def test_short_cue_assignment_and_tiny_neighbor_inheritance() -> None:
    dim = 16
    spk_a = np.eye(dim, dtype=np.float32)[0]
    spk_b = np.eye(dim, dtype=np.float32)[1]

    windows = [
        AudioWindow(0, 0.0, 3.0),   # clean A
        AudioWindow(1, 3.1, 6.1),   # clean A
        AudioWindow(2, 6.5, 9.5),   # clean B
        AudioWindow(3, 9.6, 12.6),  # clean B
        AudioWindow(4, 13.0, 13.7), # short (0.7s) matching B
        AudioWindow(5, 13.8, 14.0), # tiny (0.2s) -> inherits nearest (B)
    ]
    embs = np.stack([
        spk_a,
        spk_a,
        spk_b,
        spk_b,
        _unit(spk_b + 0.05 * spk_a),
        _unit(np.eye(dim, dtype=np.float32)[15]),  # garbage tiny embedding
    ])

    labels = cluster_windows(windows, embs, min_embed_seconds=1.2, cluster_threshold=0.45)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
    assert labels[4] == labels[2]  # short assigned to B centroid
    assert labels[5] == labels[2]  # tiny inherited from adjacent B


def test_tiny_cluster_cleanup_preserves_real_ad_speaker() -> None:
    dim = 16
    e_host = np.eye(dim, dtype=np.float32)[0]
    # Close noisy variant of host (cosine distance ~ 0.25 <= merge_threshold 0.65).
    e_noise = _unit(0.75 * e_host + 0.66 * np.eye(dim, dtype=np.float32)[2])
    # Distinct ad speaker (orthogonal, duration 9s >= min_cluster_seconds 2.0).
    e_ad = np.eye(dim, dtype=np.float32)[1]

    windows = [
        AudioWindow(0, 0.0, 4.0),   # host
        AudioWindow(1, 4.0, 8.0),   # host
        AudioWindow(2, 8.0, 9.5),   # 1.5s outlier host variant -> tiny cluster -> merges
        AudioWindow(3, 10.0, 14.5), # ad speaker
        AudioWindow(4, 14.5, 19.0), # ad speaker
    ]
    embs = np.stack([e_host, e_host, e_noise, e_ad, e_ad])
    labels = cluster_windows(
        windows,
        embs,
        min_embed_seconds=1.2,
        cluster_threshold=0.15,
        min_cluster_seconds=2.0,
        merge_threshold=0.65,
    )
    assert len(set(labels)) == 2
    assert labels[2] == labels[0]
    assert labels[3] == labels[4] != labels[0]


def test_plan_windows_word_boundary_splitting() -> None:
    segments = [
        {"start": 0.0, "end": 2.5, "text": "Short cue"},
        {
            "start": 3.0,
            "end": 12.0,
            "text": "Long cue split at words",
            "words": [
                {"start": 3.0, "end": 5.8, "word": "one "},
                {"start": 5.8, "end": 6.2, "word": "two "},
                {"start": 6.2, "end": 8.9, "word": "three "},
                {"start": 8.9, "end": 12.0, "word": "four."},
            ],
        },
        {"start": 13.0, "end": 22.0, "text": "Long cue without words"},
    ]
    wins = plan_windows(segments, max_window_seconds=4.0, target_chunk_seconds=3.0)
    assert wins[0] == AudioWindow(0, 0.0, 2.5)
    seg1_wins = [w for w in wins if w.seg_index == 1]
    assert len(seg1_wins) == 3
    assert seg1_wins[0].end == 6.2 or seg1_wins[0].end == 5.8
    assert seg1_wins[-1].end == 12.0
    seg2_wins = [w for w in wins if w.seg_index == 2]
    assert len(seg2_wins) == 3
    assert abs(seg2_wins[0].duration - 3.0) < 1e-6


def test_run_onnx_diarization_end_to_end_and_align_compat(tmp_path: Path) -> None:
    audio_path = tmp_path / "ep.mp3"
    audio_path.write_bytes(b"fake")
    total_s = 12.0
    samples = np.sin(
        2.0 * np.pi * 220.0 * np.arange(int(total_s * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    ).astype(np.float32)

    class _FakeEmbedder:
        device = "cpu"

        def __init__(self) -> None:
            self.calls = 0

        def embed_fbank(self, fbank: np.ndarray) -> np.ndarray:
            assert fbank.ndim == 2 and fbank.shape[1] == 80
            idx = self.calls
            self.calls += 1
            vec = np.zeros(8, dtype=np.float32)
            # First 2 cues speaker A, next 2 cues speaker B.
            vec[0 if idx < 2 else 1] = 1.0
            return vec

    segments = [
        {"start": 0.0, "end": 3.0, "text": "Host intro one."},
        {"start": 3.0, "end": 6.0, "text": "Host intro two."},
        {"start": 6.5, "end": 9.5, "text": "Sponsor read one."},
        {"start": 9.5, "end": 12.0, "text": "Sponsor read two."},
    ]
    result = run_onnx_diarization(
        audio_path,
        segments,
        cache_dir=tmp_path,
        embedder=_FakeEmbedder(),
        decode_fn=lambda _p: samples,
        backend_name_override="onnx-fake",
        display_model_override="fake.onnx",
    )
    assert result.backend == "onnx-fake"
    assert result.audio_duration_seconds == total_s
    assert result.speaker_count == 2
    assert len(result.exclusive_turns) == 2
    for key in (
        "decode_seconds",
        "fbank_seconds",
        "inference_seconds",
        "clustering_seconds",
        "total_seconds",
        "rtf",
        "window_count",
        "clean_window_count",
    ):
        assert key in result.timing

    aligned, summaries = align_segments(segments, result, speaker_order="arrival")
    assert [a.speaker for a in aligned] == ["S0", "S0", "S1", "S1"]
    assert len(summaries) == 2

    # Check merge_window_turns merges contiguous same-speaker spans.
    merged = merge_window_turns(
        [AudioWindow(0, 0.0, 2.0), AudioWindow(1, 2.3, 4.0)],
        ["SPEAKER_00", "SPEAKER_00"],
        max_merge_gap_s=0.5,
    )
    assert len(merged) == 1 and merged[0].end == 4.0


def test_save_embeddings_and_recluster_thresholds(tmp_path: Path) -> None:
    audio_path = tmp_path / "ep.mp3"
    audio_path.write_bytes(b"fake")
    emb_path = tmp_path / "embeddings.npz"
    total_s = 12.0
    samples = np.sin(
        2.0 * np.pi * 220.0 * np.arange(int(total_s * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    ).astype(np.float32)

    # First two windows identical (speaker A), next two moderately different (cosine dist ~ 0.35).
    v_a = _unit(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    v_b = _unit(np.array([0.65, 0.76, 0.0, 0.0], dtype=np.float32))

    class _SeqEmbedder:
        device = "cpu"

        def __init__(self) -> None:
            self.idx = 0

        def embed_fbank(self, _fbank: np.ndarray) -> np.ndarray:
            vec = v_a if self.idx < 2 else v_b
            self.idx += 1
            return vec

    segments = [
        {"start": 0.0, "end": 3.0, "text": "a1"},
        {"start": 3.0, "end": 6.0, "text": "a2"},
        {"start": 6.5, "end": 9.5, "text": "b1"},
        {"start": 9.5, "end": 12.0, "text": "b2"},
    ]
    raw = run_onnx_diarization(
        audio_path,
        segments,
        cache_dir=tmp_path,
        cluster_threshold=0.2,
        save_embeddings_path=emb_path,
        embedder=_SeqEmbedder(),
        decode_fn=lambda _p: samples,
        backend_name_override="onnx-test",
    )
    assert emb_path.is_file()
    assert raw.speaker_count == 2

    # Looser threshold (0.5 > cosine dist ~0.35) merges A and B into 1 speaker.
    merged_res = recluster_from_embeddings(
        emb_path, raw, cluster_threshold=0.5, min_cluster_seconds=0.0
    )
    assert merged_res.speaker_count == 1
    assert merged_res.backend == "onnx-test"

    # Tighter threshold (0.2) preserves 2 speakers.
    split_res = recluster_from_embeddings(
        emb_path, raw, cluster_threshold=0.2, min_cluster_seconds=0.0
    )
    assert split_res.speaker_count == 2
