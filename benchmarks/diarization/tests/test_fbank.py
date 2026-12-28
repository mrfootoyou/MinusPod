"""Tests for pure-NumPy Kaldi 80-dim log-Mel filterbank extraction."""

from __future__ import annotations

import numpy as np

from diarizebench.fbank import NUM_MEL_BINS, SAMPLE_RATE, extract_kaldi_fbank


def test_fbank_shape_dtype_and_cmn() -> None:
    t_1s = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sig_1s = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_1s).astype(np.float32)
    f1 = extract_kaldi_fbank(sig_1s, sample_rate=SAMPLE_RATE, cmn=True)
    # 1 + (16000 - 400) // 160 = 98 frames.
    assert f1.shape == (98, NUM_MEL_BINS)
    assert f1.dtype == np.float32
    assert np.all(np.isfinite(f1))
    assert np.max(np.abs(f1.mean(axis=0))) < 1e-4

    t_3s = np.arange(3 * SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sig_3s = 0.25 * np.sin(2.0 * np.pi * 300.0 * t_3s).astype(np.float32)
    f3 = extract_kaldi_fbank(sig_3s, sample_rate=SAMPLE_RATE, cmn=True)
    assert f3.shape == (298, NUM_MEL_BINS)
    assert np.max(np.abs(f3.mean(axis=0))) < 1e-4


def test_fbank_short_clip_padding_and_scale_invariance() -> None:
    short = np.full(120, 0.1, dtype=np.float32)
    fs = extract_kaldi_fbank(short, sample_rate=SAMPLE_RATE, cmn=True)
    assert fs.shape == (1, NUM_MEL_BINS)
    assert np.all(np.isfinite(fs))

    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sig = 0.1 * np.sin(2.0 * np.pi * 660.0 * t).astype(np.float32)
    fa = extract_kaldi_fbank(sig, cmn=True)
    fb = extract_kaldi_fbank(sig * 4.0, cmn=True)
    # After CMN, global amplitude scaling cancels out in log space.
    assert np.allclose(fa, fb, atol=1e-4)
