"""Pure-NumPy Kaldi-compatible 80-dim log-Mel filterbank extraction.

Matches WeSpeaker / 3D-Speaker CAM++ ONNX preprocessing (16 kHz, 25 ms frame,
10 ms shift, Hamming window, pre-emphasis 0.97, 80 mel bins, per-utterance CMN)
with zero compiled audio dependencies beyond NumPy.
"""

from __future__ import annotations

import functools

import numpy as np
from scipy.fft import rfft as _sp_rfft

SAMPLE_RATE = 16000
NUM_MEL_BINS = 80
FRAME_LENGTH_SAMPLES = 400  # 25 ms @ 16 kHz
FRAME_SHIFT_SAMPLES = 160   # 10 ms @ 16 kHz
N_FFT = 512
PREEMPHASIS = 0.97
LOW_FREQ = 20.0
HIGH_FREQ = 8000.0
LOG_EPS = np.float32(1.1920929e-7)


def _mel_scale(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _inv_mel_scale(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (np.exp(np.asarray(mel, dtype=np.float64) / 1127.0) - 1.0)


@functools.lru_cache(maxsize=4)
def _build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    num_mel_bins: int = NUM_MEL_BINS,
    low_freq: float = LOW_FREQ,
    high_freq: float = HIGH_FREQ,
) -> np.ndarray:
    """Build Kaldi-style triangular mel filterbank of shape (n_fft // 2 + 1, num_mel_bins)."""
    num_fft_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, num_fft_bins, dtype=np.float64)

    mel_low = float(_mel_scale(low_freq))
    mel_high = float(_mel_scale(high_freq))
    mel_points = np.linspace(mel_low, mel_high, num_mel_bins + 2, dtype=np.float64)
    hz_points = _inv_mel_scale(mel_points)

    fb = np.zeros((num_fft_bins, num_mel_bins), dtype=np.float32)
    for m in range(num_mel_bins):
        left_hz = hz_points[m]
        center_hz = hz_points[m + 1]
        right_hz = hz_points[m + 2]
        if center_hz <= left_hz or right_hz <= center_hz:
            continue
        up_slope = (fft_freqs - left_hz) / (center_hz - left_hz)
        down_slope = (right_hz - fft_freqs) / (right_hz - center_hz)
        fb[:, m] = np.maximum(0.0, np.minimum(up_slope, down_slope)).astype(np.float32)
    return fb


@functools.lru_cache(maxsize=2)
def _hamming_window(frame_length: int = FRAME_LENGTH_SAMPLES) -> np.ndarray:
    n = np.arange(frame_length, dtype=np.float64)
    return (0.54 - 0.46 * np.cos(2.0 * np.pi * n / (frame_length - 1))).astype(np.float32)


def extract_kaldi_fbank(
    samples: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    cmn: bool = True,
) -> np.ndarray:
    """Extract (T, 80) float32 Kaldi-style log-Mel filterbank features."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    if x.size < FRAME_LENGTH_SAMPLES:
        padded = np.zeros(FRAME_LENGTH_SAMPLES, dtype=np.float32)
        if x.size > 0:
            padded[: x.size] = x
        x = padded

    # Match Kaldi / WeSpeaker int16 PCM dynamic range.
    x = x * np.float32(32768.0)

    # snip_edges=True framing: shape (T, 400).
    windows = np.lib.stride_tricks.sliding_window_view(x, FRAME_LENGTH_SAMPLES)
    frames = np.array(windows[::FRAME_SHIFT_SAMPLES], dtype=np.float32, copy=True)

    # Per-frame DC offset removal.
    frames -= frames.mean(axis=1, keepdims=True)

    # Pre-emphasis (0.97).
    frames[:, 1:] -= np.float32(PREEMPHASIS) * frames[:, :-1]
    frames[:, 0] *= np.float32(1.0 - PREEMPHASIS)

    # Hamming window.
    frames *= _hamming_window(FRAME_LENGTH_SAMPLES)

    # 512-point real FFT power spectrum (scipy pocketfft preserves float32).
    spec = _sp_rfft(frames, n=N_FFT, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag

    # Log-Mel filterbank energies.
    high_freq = min(HIGH_FREQ, sample_rate / 2.0)
    fb = _build_mel_filterbank(sample_rate, N_FFT, NUM_MEL_BINS, LOW_FREQ, high_freq)
    mel = np.maximum(power @ fb, LOG_EPS)
    feats = np.log(mel).astype(np.float32)

    if cmn:
        feats -= feats.mean(axis=0, keepdims=True)

    return feats
