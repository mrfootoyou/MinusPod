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
    assert wins[0] == speaker_diarizer.AudioWindow(0, 0.0, 3.5, word_count=2)
    seg1 = [w for w in wins if w.seg_index == 1]
    assert len(seg1) == 3
    assert seg1[0].end in (7.8, 8.2)
    assert seg1[-1].end == 16.0
    assert sum(w.word_count for w in seg1) == 4
    seg2 = [w for w in wins if w.seg_index == 2]
    assert len(seg2) == 3
    assert abs(seg2[0].duration - 4.0) < 1e-6
    assert all(w.word_count >= 1 for w in seg2)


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
    total_s = 19.5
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
            # First 2 cues are shorter speaker (ad), last 3 cues are host (longest -> S0).
            vec[1 if self.calls < 2 else 0] = 1.0
            self.calls += 1
            return vec

    segments = [
        {'start': 0.0, 'end': 3.5, 'text': 'This message is brought to you today.'},
        {'start': 3.5, 'end': 7.0, 'text': 'Visit example dot com to learn more.'},
        {'start': 7.5, 'end': 11.5, 'text': 'Welcome back to the main podcast episode.'},
        {'start': 11.5, 'end': 15.5, 'text': 'We are talking about interesting science topics.'},
        {'start': 15.5, 'end': 19.5, 'text': 'Thanks everyone for listening with us today.'},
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
    assert summary.segment_speakers == ['S1', 'S1', 'S0', 'S0', 'S0']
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
        'v': speaker_diarizer.DIARIZATION_SCHEMA_VERSION,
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


def test_short_word_cues_cannot_seed_new_speaker_but_match_major_speakers():
    dim = 16
    e_s0 = np.eye(dim, dtype=np.float32)[0]
    e_s1 = np.eye(dim, dtype=np.float32)[1]
    e_noise = np.eye(dim, dtype=np.float32)[10]

    windows = [
        # Major host S0 (12s, 24 words)
        speaker_diarizer.AudioWindow(0, 0.0, 4.0, word_count=8),
        speaker_diarizer.AudioWindow(1, 4.0, 8.0, word_count=8),
        speaker_diarizer.AudioWindow(2, 8.0, 12.0, word_count=8),
        # Whisper-padded 1.5s 1-word "Yeah." with noisy embedding (0.1s from S0, 0.4s from [4] -> inherits S0)
        speaker_diarizer.AudioWindow(3, 12.1, 13.6, word_count=1),
        # Short 0.8s 1-word "Yeah." matching S1 via embedding
        speaker_diarizer.AudioWindow(4, 14.0, 14.8, word_count=1),
        # Major co-host S1 (8s, 16 words)
        speaker_diarizer.AudioWindow(5, 15.0, 19.0, word_count=8),
        speaker_diarizer.AudioWindow(6, 19.0, 23.0, word_count=8),
    ]
    embs = np.stack([
        e_s0,
        e_s0,
        e_s0,
        e_noise,
        _unit(0.60 * e_s1 + 0.80 * e_noise),
        e_s1,
        e_s1,
    ])

    labels = speaker_diarizer.cluster_windows(windows, embs)
    assert set(labels) == {'S0', 'S1'}
    assert labels[0] == labels[1] == labels[2] == 'S0'
    assert labels[3] == 'S0'  # noisy "Yeah." cannot seed S2; inherits nearby S0
    assert labels[4] == 'S1'  # matching "Yeah." still matches S1 via embedding
    assert labels[5] == labels[6] == 'S1'


def test_unmerged_minor_and_scattered_clusters_are_dropped_not_promoted():
    dim = 16
    e_s0 = np.eye(dim, dtype=np.float32)[0]
    e_scattered = np.eye(dim, dtype=np.float32)[2]
    e_outlier = np.eye(dim, dtype=np.float32)[3]

    windows = [
        # Major host S0 (12s, 24 words)
        speaker_diarizer.AudioWindow(0, 0.0, 4.0, word_count=8),
        speaker_diarizer.AudioWindow(1, 4.0, 8.0, word_count=8),
        speaker_diarizer.AudioWindow(2, 8.0, 12.0, word_count=8),
        # Scattered 3-cue cluster: 7.5s total, 15 words, max contiguous run = 2.5s < 4.5s
        speaker_diarizer.AudioWindow(3, 40.0, 42.5, word_count=5),
        speaker_diarizer.AudioWindow(4, 70.0, 72.5, word_count=5),
        speaker_diarizer.AudioWindow(5, 100.0, 102.5, word_count=5),
        # Isolated 2.0s, 5-word unmergable outlier between large gaps
        speaker_diarizer.AudioWindow(6, 150.0, 152.0, word_count=5),
    ]
    embs = np.stack([
        e_s0,
        e_s0,
        e_s0,
        e_scattered,
        e_scattered,
        e_scattered,
        e_outlier,
    ])

    labels = speaker_diarizer.cluster_windows(windows, embs)
    assert labels[0] == labels[1] == labels[2] == 'S0'
    assert labels[3] is None
    assert labels[4] is None
    assert labels[5] is None
    assert labels[6] is None


def test_short_cue_prefers_local_speaker_over_weak_nonlocal_match():
    dim = 16
    e_s0 = np.eye(dim, dtype=np.float32)[0]
    e_s1 = np.eye(dim, dtype=np.float32)[1]
    e_s2 = np.eye(dim, dtype=np.float32)[2]
    e_orth = np.eye(dim, dtype=np.float32)[15]

    # Weak match: 0.45 to distant S2 (< 0.55), 0.40 to local S1 (>= 0.35).
    c_weak = float(np.sqrt(max(0.0, 1.0 - 0.45**2 - 0.40**2)))
    e_weak = _unit(0.45 * e_s2 + 0.40 * e_s1 + c_weak * e_orth)

    # Strong non-local match: 0.62 to distant S2 (>= 0.55), 0.10 to S0/S1.
    c_strong = float(np.sqrt(max(0.0, 1.0 - 0.62**2 - 0.10**2 - 0.10**2)))
    e_strong = _unit(0.62 * e_s2 + 0.10 * e_s0 + 0.10 * e_s1 + c_strong * e_orth)

    windows = [
        # Local host S0 (12s, 24 words)
        speaker_diarizer.AudioWindow(0, 0.0, 6.0, word_count=12),
        speaker_diarizer.AudioWindow(1, 6.0, 12.0, word_count=12),
        # Local co-host S1 (10s, 20 words)
        speaker_diarizer.AudioWindow(2, 12.0, 17.0, word_count=10),
        speaker_diarizer.AudioWindow(3, 17.0, 22.0, word_count=10),
        # Short cue at 10.5s: weak nonlocal S2 (0.45) vs local S1 (0.40) -> S1
        speaker_diarizer.AudioWindow(4, 10.5, 11.2, word_count=1),
        # Short cue at 11.5s: strong nonlocal S2 (0.62) -> S2
        speaker_diarizer.AudioWindow(5, 11.5, 12.2, word_count=1),
        # Distant ad speaker S2 (8s, 16 words) active only at 600..608s
        speaker_diarizer.AudioWindow(6, 600.0, 604.0, word_count=8),
        speaker_diarizer.AudioWindow(7, 604.0, 608.0, word_count=8),
    ]
    embs = np.stack([
        e_s0,
        e_s0,
        e_s1,
        e_s1,
        e_weak,
        e_strong,
        e_s2,
        e_s2,
    ])

    labels = speaker_diarizer.cluster_windows(windows, embs)
    assert labels[0] == labels[1] == 'S0'
    assert labels[2] == labels[3] == 'S1'
    assert labels[6] == labels[7] == 'S2'
    assert labels[4] == 'S1'
    assert labels[5] == 'S2'


def test_attach_diarization_to_segments_valid_missing_and_stale():
    from api.episodes.media import attach_diarization_to_segments

    segs = [
        {'start': 0.0, 'end': 10.0, 'text': 'Host intro.'},
        {'start': 10.0, 'end': 25.0, 'text': 'Guest answer.'},
    ]

    # Missing stored diarization leaves segments untouched and speakers None.
    out_none, spks_none = attach_diarization_to_segments(segs, None)
    assert out_none is segs
    assert spks_none is None

    summary = speaker_diarizer.DiarizationSummary(
        segment_speakers=['S0', 'S1'],
        speakers=[
            speaker_diarizer.SpeakerStat('S0', 10.0, 0.4, 1),
            speaker_diarizer.SpeakerStat('S1', 15.0, 0.6, 1),
        ],
        stats={'speaker_count': 2},
    )
    stored = summary.to_dict(segments_hash=speaker_diarizer.segments_fingerprint(segs))

    out_ok, spks_ok = attach_diarization_to_segments(segs, stored)
    assert out_ok == [
        {'start': 0.0, 'end': 10.0, 'text': 'Host intro.', 'speaker': 'S0'},
        {'start': 10.0, 'end': 25.0, 'text': 'Guest answer.', 'speaker': 'S1'},
    ]
    assert 'speaker' not in segs[0] and 'speaker' not in segs[1]
    assert spks_ok == [
        {'speakerId': 'S0', 'totalSeconds': 10.0, 'share': 0.4, 'turnCount': 1},
        {'speakerId': 'S1', 'totalSeconds': 15.0, 'share': 0.6, 'turnCount': 1},
    ]

    # Stale hash or mismatched segment count degrades cleanly to untouched segments.
    stale_hash = {**stored, 'segments_hash': '0' * 16}
    assert attach_diarization_to_segments(segs, stale_hash) == (segs, None)
    assert attach_diarization_to_segments(segs[:1], stored) == (segs[:1], None)
