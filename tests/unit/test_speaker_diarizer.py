"""Unit tests for src/speaker_diarizer.py (Method A ONNX diarization)."""
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault('MINUSPOD_DATA_DIR', tempfile.mkdtemp(prefix='diarizer_test_'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import speaker_diarizer  # noqa: E402
from cancel import ProcessingCancelled  # noqa: E402


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_fbank_shape_cmn_padding_and_scale_invariance():
    t = np.arange(speaker_diarizer.SAMPLE_RATE, dtype=np.float32) / speaker_diarizer.SAMPLE_RATE
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    feats = speaker_diarizer.extract_kaldi_fbank(sig, cmn=True)
    assert feats.shape == (98, speaker_diarizer.NUM_MEL_BINS)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))
    assert np.max(np.abs(feats.mean(axis=0))) < 1e-4

    # Scale invariance after CMN.
    feats_scaled = speaker_diarizer.extract_kaldi_fbank(sig * 4.0, cmn=True)
    assert np.allclose(feats, feats_scaled, atol=1e-4)

    # Short clips (< 400 samples) pad cleanly to 1 frame.
    short = np.full(100, 0.1, dtype=np.float32)
    f_short = speaker_diarizer.extract_kaldi_fbank(short, cmn=True)
    assert f_short.shape == (1, speaker_diarizer.NUM_MEL_BINS)
    assert np.all(np.isfinite(f_short))


def test_plan_windows_short_word_split_and_uniform_fallback():
    segments = [
        {'start': 0.0, 'end': 3.5, 'text': 'Short cue.'},
        {
            'start': 4.0,
            'end': 16.0,
            'text': 'Long cue with words.',
            'words': [
                {'start': 4.0, 'end': 7.8, 'word': 'a'},
                {'start': 7.8, 'end': 8.2, 'word': 'b'},
                {'start': 8.2, 'end': 11.9, 'word': 'c'},
                {'start': 11.9, 'end': 16.0, 'word': 'd'},
            ],
        },
        {'start': 17.0, 'end': 29.0, 'text': 'Long cue without words.'},
    ]
    wins = speaker_diarizer.plan_windows(segments, max_window_seconds=6.0, target_chunk_seconds=4.0)
    assert wins[0] == speaker_diarizer.AudioWindow(0, 0.0, 3.5)
    seg1 = [w for w in wins if w.seg_index == 1]
    assert len(seg1) == 3
    assert seg1[0].end in (7.8, 8.2)
    assert seg1[-1].end == 16.0
    seg2 = [w for w in wins if w.seg_index == 2]
    assert len(seg2) == 3
    assert abs(seg2[0].duration - 4.0) < 1e-6


def test_cluster_windows_recovers_twelve_speakers_and_cleans_artifacts():
    rng = np.random.default_rng(7)
    dim = 32
    basis = np.eye(dim, dtype=np.float32)[:12]
    windows = []
    embs = []
    t = 0.0
    for spk in range(12):
        for _ in range(3):
            windows.append(speaker_diarizer.AudioWindow(len(windows), t, t + 2.5))
            embs.append(_unit(basis[spk] + 0.05 * rng.standard_normal(dim).astype(np.float32)))
            t += 3.0

    labels = speaker_diarizer.cluster_windows(windows, np.stack(embs), cluster_threshold=0.60)
    assert len(set(labels)) == 12
    assert all(lbl is not None and lbl.startswith('S') for lbl in labels)
    for spk in range(12):
        assert len(set(labels[spk * 3:(spk + 1) * 3])) == 1

    # Short cue assignment + tiny neighbor inheritance + minor cluster merge.
    e_host = np.eye(dim, dtype=np.float32)[0]
    e_noise = _unit(0.75 * e_host + 0.66 * np.eye(dim, dtype=np.float32)[20])
    e_ad = np.eye(dim, dtype=np.float32)[1]
    w2 = [
        speaker_diarizer.AudioWindow(0, 0.0, 4.0),    # host
        speaker_diarizer.AudioWindow(1, 4.0, 8.0),    # host
        speaker_diarizer.AudioWindow(2, 8.0, 10.0),   # 2s host artifact (< 6s -> merges)
        speaker_diarizer.AudioWindow(3, 10.5, 14.5),  # ad
        speaker_diarizer.AudioWindow(4, 14.5, 18.5),  # ad
        speaker_diarizer.AudioWindow(5, 18.6, 19.3),  # short (0.7s) matching ad
        speaker_diarizer.AudioWindow(6, 19.4, 19.6),  # tiny (0.2s) -> inherits ad
    ]
    e2 = np.stack([
        e_host, e_host, e_noise, e_ad, e_ad,
        _unit(e_ad + 0.05 * e_host),
        np.eye(dim, dtype=np.float32)[30],
    ])
    l2 = speaker_diarizer.cluster_windows(w2, e2, cluster_threshold=0.15, min_cluster_seconds=6.0)
    assert l2[0] == l2[1] == l2[2] == 'S0'
    assert l2[3] == l2[4] == l2[5] == l2[6] == 'S1'


def test_diarize_segments_end_to_end_duration_ordered(tmp_path: Path):
    audio = tmp_path / 'ep.mp3'
    audio.write_bytes(b'fake')
    total_s = 15.0
    samples = np.sin(
        2.0 * np.pi * 220.0 * np.arange(int(total_s * 16000), dtype=np.float32) / 16000
    ).astype(np.float32)

    class _FakeEmbedder:
        device = 'cpu'

        def __init__(self):
            self.calls = 0

        def embed_fbank(self, fbank):
            assert fbank.ndim == 2 and fbank.shape[1] == 80
            vec = np.zeros(8, dtype=np.float32)
            # First 1 cue is short speaker (ad), last 3 cues are host (longest -> S0).
            vec[1 if self.calls == 0 else 0] = 1.0
            self.calls += 1
            return vec

    segments = [
        {'start': 0.0, 'end': 3.0, 'text': 'Ad read.'},
        {'start': 3.5, 'end': 7.5, 'text': 'Host one.'},
        {'start': 7.5, 'end': 11.5, 'text': 'Host two.'},
        {'start': 11.5, 'end': 15.0, 'text': 'Host three.'},
    ]
    summary = speaker_diarizer.diarize_segments(
        audio,
        segments,
        slug='show',
        episode_id='ep1',
        embedder=_FakeEmbedder(),
        decode_fn=lambda _p: samples,
    )
    assert summary is not None
    assert summary.segment_speakers == ['S1', 'S0', 'S0', 'S0']
    assert [s.speaker_id for s in summary.speakers] == ['S0', 'S1']
    assert summary.speakers[0].turn_count == 1
    assert summary.speakers[1].turn_count == 1
    assert summary.stats['speaker_count'] == 2
    assert summary.stats['device'] == 'cpu'


def test_diarize_segments_graceful_degradation_and_cancel_passthrough(tmp_path: Path):
    segments = [{'start': 0.0, 'end': 3.0, 'text': 'Hi.'}]

    # Missing audio file returns None.
    assert speaker_diarizer.diarize_segments(tmp_path / 'missing.mp3', segments) is None

    # Arbitrary decode failure degrades gracefully to None.
    audio = tmp_path / 'ep.mp3'
    audio.write_bytes(b'fake')

    def _boom(_path):
        raise RuntimeError('ffmpeg blew up')

    class _NoopEmbedder:
        device = 'cpu'

        def embed_fbank(self, _fbank):
            return np.ones(4, dtype=np.float32)

    assert speaker_diarizer.diarize_segments(
        audio, segments, embedder=_NoopEmbedder(), decode_fn=_boom
    ) is None

    # Cooperative cancel is never swallowed.
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ProcessingCancelled):
        speaker_diarizer.diarize_segments(
            audio, segments, cancel_event=cancel, embedder=_NoopEmbedder()
        )


def test_segments_fingerprint_and_summary_roundtrip():
    segs = [
        {'start': 0.0, 'end': 3.0, 'text': 'One.'},
        {'start': 3.2, 'end': 6.5, 'text': 'Two.'},
    ]
    h1 = speaker_diarizer.segments_fingerprint(segs)
    h2 = speaker_diarizer.segments_fingerprint(list(segs))
    assert h1 == h2 and len(h1) == 16

    # Adding a repaired segment or shifting timing changes the fingerprint.
    assert speaker_diarizer.segments_fingerprint([*segs, {'start': 7.0, 'end': 9.0}]) != h1
    assert speaker_diarizer.segments_fingerprint(
        [{'start': 0.0, 'end': 3.5}, {'start': 3.2, 'end': 6.5}]
    ) != h1

    summary = speaker_diarizer.DiarizationSummary(
        segment_speakers=['S0', 'S1'],
        speakers=[
            speaker_diarizer.SpeakerStat('S0', 3.0, 0.4762, 1),
            speaker_diarizer.SpeakerStat('S1', 3.3, 0.5238, 1),
        ],
        stats={'speaker_count': 2, 'device': 'cpu', 'total_seconds': 0.5},
    )
    payload = summary.to_dict(segments_hash=h1)

    loaded = speaker_diarizer.DiarizationSummary.from_dict(
        payload, expected_segments_hash=h1, expected_segment_count=2
    )
    assert loaded == summary

    # Rejects version mismatch, hash mismatch, length mismatch, and non-dict.
    assert speaker_diarizer.DiarizationSummary.from_dict(
        {**payload, 'v': 999}, expected_segments_hash=h1, expected_segment_count=2
    ) is None
    assert speaker_diarizer.DiarizationSummary.from_dict(
        payload, expected_segments_hash='0' * 16, expected_segment_count=2
    ) is None
    assert speaker_diarizer.DiarizationSummary.from_dict(
        payload, expected_segments_hash=h1, expected_segment_count=3
    ) is None
    assert speaker_diarizer.DiarizationSummary.from_dict(
        object(), expected_segments_hash=h1, expected_segment_count=2
    ) is None


def test_diarization_db_lifecycle_and_migration(tmp_path: Path):
    from database import Database

    db_path = tmp_path / 'test.db'
    db = Database(str(db_path))
    cols = {r['name'] for r in db.get_connection().execute('PRAGMA table_info(episode_details)')}
    assert 'diarization_json' in cols

    db.create_podcast(slug='show', source_url='https://example.com/rss', title='Show')
    db.upsert_episode('show', 'ep1', title='Ep 1')

    segs = [{'start': 0.0, 'end': 3.0, 'text': 'Hi.'}]
    db.save_original_segments('show', 'ep1', segs)
    payload = {
        'v': 1,
        'segments_hash': speaker_diarizer.segments_fingerprint(segs),
        'segment_speakers': ['S0'],
        'speakers': [{'speaker_id': 'S0', 'total_seconds': 3.0, 'share': 1.0, 'turn_count': 1}],
        'stats': {'speaker_count': 1},
    }
    db.save_diarization('show', 'ep1', payload)
    assert db.get_diarization('show', 'ep1') == payload

    # LLM-only clear preserves diarization_json alongside original_segments_json.
    db.clear_episode_ad_data('show', 'ep1')
    assert db.get_original_segments('show', 'ep1') == segs
    assert db.get_diarization('show', 'ep1') == payload

    # Full details clear deletes diarization_json alongside original_segments_json.
    db.clear_episode_details('show', 'ep1')
    assert db.get_original_segments('show', 'ep1') is None
    assert db.get_diarization('show', 'ep1') is None

    # Migration re-adds diarization_json if missing from an older database.
    conn = db.get_connection()
    conn.execute('ALTER TABLE episode_details DROP COLUMN diarization_json')
    conn.commit()
    db._run_schema_migrations()
    cols_after = {r['name'] for r in conn.execute('PRAGMA table_info(episode_details)')}
    assert 'diarization_json' in cols_after
