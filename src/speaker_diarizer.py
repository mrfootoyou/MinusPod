"""ASR-guided pure-ONNX speaker diarization for single-pass ad detection.

Extracts unpadded batch=1 WeSpeaker ResNet34-LM embeddings over transcript cue
windows using libraries already shipped with MinusPod (onnxruntime, numpy,
scipy, scikit-learn, huggingface_hub, ffmpeg). Zero PyTorch or VRAM required by
default; gracefully degrades to ``None`` if unavailable or failing.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.fft import rfft as _sp_rfft

from cancel import STOP_EXCEPTIONS, _check_cancel
from config import (
    DIARIZATION_ASSIGN_THRESHOLD,
    DIARIZATION_CLUSTER_THRESHOLD,
    DIARIZATION_CONTIGUOUS_GAP_SECONDS,
    DIARIZATION_LOCAL_WINDOW_SECONDS,
    DIARIZATION_MAX_WINDOW_SECONDS,
    DIARIZATION_MERGE_THRESHOLD,
    DIARIZATION_MIN_CLUSTER_SECONDS,
    DIARIZATION_MIN_CLUSTER_WORDS,
    DIARIZATION_MIN_EMBED_SECONDS,
    DIARIZATION_MIN_MAX_TURN_SECONDS,
    DIARIZATION_MIN_SPEAKER_WORDS,
    DIARIZATION_MODEL_FILENAME,
    DIARIZATION_MODEL_REPO,
    DIARIZATION_MODEL_REVISION,
    DIARIZATION_NEIGHBOR_TOLERANCE_SECONDS,
    DIARIZATION_NONLOCAL_ASSIGN_THRESHOLD,
    DIARIZATION_TARGET_CHUNK_SECONDS,
)
from utils import subprocess_registry
from utils.ffmpeg_run import SAFE_MEDIA_INPUT_ARGS, decode_stderr, ffmpeg_timeout
from utils.paths import resolve_cache_dir

logger = logging.getLogger('podcast.diarization')

SAMPLE_RATE = 16000
NUM_MEL_BINS = 80
FRAME_LENGTH_SAMPLES = 400  # 25 ms @ 16 kHz
FRAME_SHIFT_SAMPLES = 160   # 10 ms @ 16 kHz
N_FFT = 512
PREEMPHASIS = 0.97
LOW_FREQ = 20.0
HIGH_FREQ = 8000.0
LOG_EPS = np.float32(1.1920929e-7)
_TINY_WINDOW_SECONDS = 0.4
_CANCEL_CHECK_EVERY = 50
DIARIZATION_SCHEMA_VERSION = 2


def segments_fingerprint(segments: list[dict[str, Any]]) -> str:
    """Deterministic 16-hex SHA-256 over segment (start, end) timings."""
    pairs = [
        (round(float(s.get('start') or 0.0), 3), round(float(s.get('end') or 0.0), 3))
        for s in (segments or [])
    ]
    blob = json.dumps(pairs, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass(frozen=True)
class SpeakerStat:
    speaker_id: str
    total_seconds: float
    share: float
    turn_count: int


@dataclass(frozen=True)
class DiarizationSummary:
    segment_speakers: list[str | None]
    speakers: list[SpeakerStat]
    stats: dict[str, Any]

    def to_dict(self, *, segments_hash: str) -> dict[str, Any]:
        return {
            'v': DIARIZATION_SCHEMA_VERSION,
            'segments_hash': segments_hash,
            'segment_speakers': list(self.segment_speakers),
            'speakers': [
                {
                    'speaker_id': s.speaker_id,
                    'total_seconds': s.total_seconds,
                    'share': round(s.share, 4),
                    'turn_count': s.turn_count,
                }
                for s in self.speakers
            ],
            'stats': dict(self.stats),
        }

    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        expected_segments_hash: str,
        expected_segment_count: int,
    ) -> DiarizationSummary | None:
        if not isinstance(data, dict):
            return None
        if data.get('v') != DIARIZATION_SCHEMA_VERSION:
            return None
        if data.get('segments_hash') != expected_segments_hash:
            return None
        seg_spks = data.get('segment_speakers')
        if not isinstance(seg_spks, list) or len(seg_spks) != expected_segment_count:
            return None
        if any(s is not None and not isinstance(s, str) for s in seg_spks):
            return None
        raw_speakers = data.get('speakers')
        if not isinstance(raw_speakers, list):
            return None
        speakers: list[SpeakerStat] = []
        for item in raw_speakers:
            if not isinstance(item, dict):
                return None
            try:
                speakers.append(
                    SpeakerStat(
                        speaker_id=str(item['speaker_id']),
                        total_seconds=float(item['total_seconds']),
                        share=float(item['share']),
                        turn_count=int(item['turn_count']),
                    )
                )
            except (KeyError, TypeError, ValueError):
                return None
        raw_stats = data.get('stats')
        stats = dict(raw_stats) if isinstance(raw_stats, dict) else {}
        return cls(segment_speakers=list(seg_spks), speakers=speakers, stats=stats)


@dataclass(frozen=True)
class AudioWindow:
    seg_index: int
    start: float
    end: float
    word_count: int = 0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class SpeakerEmbedder(Protocol):
    device: str

    def embed_fbank(self, fbank: np.ndarray) -> np.ndarray:
        """Return a 1D float32 L2-normalized embedding for (T, 80) features."""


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

    windows = np.lib.stride_tricks.sliding_window_view(x, FRAME_LENGTH_SAMPLES)
    frames = np.array(windows[::FRAME_SHIFT_SAMPLES], dtype=np.float32, copy=True)

    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= np.float32(PREEMPHASIS) * frames[:, :-1]
    frames[:, 0] *= np.float32(1.0 - PREEMPHASIS)
    frames *= _hamming_window(FRAME_LENGTH_SAMPLES)

    spec = _sp_rfft(frames, n=N_FFT, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag

    high_freq = min(HIGH_FREQ, sample_rate / 2.0)
    fb = _build_mel_filterbank(sample_rate, N_FFT, NUM_MEL_BINS, LOW_FREQ, high_freq)
    mel = np.maximum(power @ fb, LOG_EPS)
    feats = np.log(mel).astype(np.float32)

    if cmn:
        feats -= feats.mean(axis=0, keepdims=True)

    return feats


def decode_audio_f32_16k(
    audio_path: str | Path,
    *,
    duration_hint: float = 0.0,
) -> np.ndarray:
    """Decode audio to 16 kHz mono float32 PCM samples via tracked ffmpeg s16le pipe."""
    path = Path(audio_path)
    cmd = [
        'ffmpeg',
        *SAFE_MEDIA_INPUT_ARGS,
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        str(path),
        '-ac',
        '1',
        '-ar',
        str(SAMPLE_RATE),
        '-f',
        's16le',
        'pipe:1',
    ]
    proc = subprocess_registry.tracked_run(
        cmd,
        capture_output=True,
        timeout=ffmpeg_timeout(duration_hint),
        check=False,
    )
    if proc.returncode != 0:
        err = decode_stderr(proc).strip()[:400]
        raise RuntimeError(
            f"ffmpeg failed to decode {path.name} (exit {proc.returncode}): {err}"
        )
    if not proc.stdout:
        raise RuntimeError(f"ffmpeg returned empty PCM stream for {path.name}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) * np.float32(1.0 / 32768.0)


def _valid_word_boundaries(segment: dict[str, Any]) -> list[float]:
    words = segment.get('words')
    if not isinstance(words, list) or len(words) < 2:
        return []
    bounds: list[float] = []
    for w in words[:-1]:
        if not isinstance(w, dict):
            return []
        end = w.get('end')
        if not isinstance(end, (int, float)):
            return []
        bounds.append(float(end))
    return bounds


def _segment_word_count(segment: dict[str, Any]) -> int:
    return len((segment.get('text') or '').split())


def _window_word_count(
    segment: dict[str, Any],
    start: float,
    end: float,
    seg_dur: float,
) -> int:
    """Count words assigned to a window using word timestamps when valid."""
    words = segment.get('words')
    if isinstance(words, list) and words:
        count = 0
        valid = True
        for wd in words:
            if not isinstance(wd, dict):
                valid = False
                break
            ws = wd.get('start')
            we = wd.get('end')
            if not isinstance(ws, (int, float)) or not isinstance(we, (int, float)):
                valid = False
                break
            mid = 0.5 * (float(ws) + float(we))
            if start - 1e-4 <= mid <= end + 1e-4:
                count += 1
        if valid and count > 0:
            return count

    wc = _segment_word_count(segment)
    if wc == 0:
        return 0
    win_dur = max(0.0, end - start)
    if win_dur >= seg_dur - 1e-4:
        return wc
    return max(1, int(round(wc * (win_dur / max(seg_dur, 0.01)))))


def _max_contiguous_run_seconds(
    win_indices: list[int],
    windows: list[AudioWindow],
    gap_tol: float,
) -> float:
    """Return the longest contiguous speech run duration for a cluster."""
    if not win_indices:
        return 0.0
    ordered = sorted(win_indices, key=lambda i: windows[i].start)
    best = cur = windows[ordered[0]].duration
    prev_end = windows[ordered[0]].end
    for i in ordered[1:]:
        w = windows[i]
        if w.start - prev_end <= gap_tol:
            cur += w.duration
        else:
            cur = w.duration
        prev_end = max(prev_end, w.end)
        if cur > best:
            best = cur
    return best


def plan_windows(
    segments: list[dict[str, Any]],
    *,
    max_window_seconds: float = DIARIZATION_MAX_WINDOW_SECONDS,
    target_chunk_seconds: float = DIARIZATION_TARGET_CHUNK_SECONDS,
) -> list[AudioWindow]:
    """Plan ASR-guided speech windows, splitting long cues at word boundaries."""
    windows: list[AudioWindow] = []
    for idx, seg in enumerate(segments or []):
        start = float(seg.get('start') or 0.0)
        end = float(seg.get('end') or start)
        dur = end - start
        if dur <= 0.0:
            continue
        if dur <= max_window_seconds:
            windows.append(
                AudioWindow(
                    seg_index=idx,
                    start=start,
                    end=end,
                    word_count=_window_word_count(seg, start, end, dur),
                )
            )
            continue

        k = max(2, int(round(dur / max(target_chunk_seconds, 0.5))))
        targets = [start + (dur * i / k) for i in range(1, k)]
        word_ends = _valid_word_boundaries(seg)

        splits: list[float] = []
        prev = start
        for tgt in targets:
            if word_ends:
                candidates = [b for b in word_ends if prev + 0.25 < b < end - 0.25]
                pt = min(candidates, key=lambda b: abs(b - tgt)) if candidates else tgt
            else:
                pt = tgt
            if prev < pt < end:
                splits.append(pt)
                prev = pt

        edges = [start, *splits, end]
        for a, b in zip(edges, edges[1:], strict=False):
            if b > a:
                windows.append(
                    AudioWindow(
                        seg_index=idx,
                        start=a,
                        end=b,
                        word_count=_window_word_count(seg, a, b, dur),
                    )
                )
    return windows


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def _resolve_model_path() -> Path:
    """Resolve the pinned ungated WeSpeaker ONNX model, preferring the local cache."""
    cache_dir = str(resolve_cache_dir())
    os.environ.setdefault('HF_HOME', cache_dir)
    os.environ.setdefault('HUGGINGFACE_HUB_CACHE', os.path.join(cache_dir, 'hub'))

    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                repo_id=DIARIZATION_MODEL_REPO,
                filename=DIARIZATION_MODEL_FILENAME,
                revision=DIARIZATION_MODEL_REVISION,
                local_files_only=True,
            )
        )
    except Exception:
        return Path(
            hf_hub_download(
                repo_id=DIARIZATION_MODEL_REPO,
                filename=DIARIZATION_MODEL_FILENAME,
                revision=DIARIZATION_MODEL_REVISION,
                local_files_only=False,
            )
        )


class _OnnxSpeakerEmbedder:
    """Unpadded batch=1 ONNX Runtime speaker embedding extractor."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        available = ort.get_available_providers()
        req = (os.environ.get('DIARIZATION_DEVICE') or 'cpu').strip().lower()
        if req == 'cuda' or (req == 'auto' and 'CUDAExecutionProvider' in available):
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']

        opts = ort.SessionOptions()
        env_threads = os.environ.get('DIARIZATION_CPU_THREADS')
        if env_threads and env_threads.isdigit() and int(env_threads) > 0:
            opts.intra_op_num_threads = int(env_threads)
        else:
            opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.log_severity_level = 3

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=providers,
        )
        active = self._session.get_providers()
        self.device = 'cuda' if 'CUDAExecutionProvider' in active else 'cpu'
        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name

        if len(inp.shape) != 3 or (isinstance(inp.shape[2], int) and inp.shape[2] != NUM_MEL_BINS):
            raise RuntimeError(
                f"Unexpected ONNX input shape {inp.shape} for {self.model_path.name}; "
                f"expected [batch, frames, {NUM_MEL_BINS}]."
            )

    def embed_fbank(self, fbank: np.ndarray) -> np.ndarray:
        batch = np.asarray(fbank, dtype=np.float32)[None, :, :]
        outputs = self._session.run([self._output_name], {self._input_name: batch})
        raw = np.asarray(outputs[0], dtype=np.float32)
        if raw.ndim == 2:
            raw = raw[0]
        return _l2_normalize(raw)


_embedder_lock = threading.Lock()
_cached_embedder: _OnnxSpeakerEmbedder | None = None


def _reset_embedder_after_fork() -> None:
    global _cached_embedder
    _cached_embedder = None


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reset_embedder_after_fork)


def _get_embedder() -> _OnnxSpeakerEmbedder:
    global _cached_embedder
    if _cached_embedder is not None:
        return _cached_embedder
    with _embedder_lock:
        if _cached_embedder is None:
            model_path = _resolve_model_path()
            _cached_embedder = _OnnxSpeakerEmbedder(model_path)
            logger.info(
                "Loaded diarization ONNX model %s on %s",
                model_path.name,
                _cached_embedder.device,
            )
    return _cached_embedder


def _compute_centroids(
    indices: list[int],
    cluster_ids: dict[int, int],
    windows: list[AudioWindow],
    embeddings: np.ndarray,
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    weighted: dict[int, np.ndarray] = {}
    durations: dict[int, float] = {}
    for idx in indices:
        cid = cluster_ids[idx]
        dur = max(0.01, windows[idx].duration)
        durations[cid] = durations.get(cid, 0.0) + dur
        if cid not in weighted:
            weighted[cid] = embeddings[idx] * dur
        else:
            weighted[cid] = weighted[cid] + embeddings[idx] * dur
    centroids = {cid: _l2_normalize(vec) for cid, vec in weighted.items()}
    return centroids, durations


def cluster_windows(
    windows: list[AudioWindow],
    embeddings: np.ndarray,
    *,
    min_embed_seconds: float = DIARIZATION_MIN_EMBED_SECONDS,
    min_cluster_words: int = DIARIZATION_MIN_CLUSTER_WORDS,
    cluster_threshold: float = DIARIZATION_CLUSTER_THRESHOLD,
    min_cluster_seconds: float = DIARIZATION_MIN_CLUSTER_SECONDS,
    min_speaker_words: int = DIARIZATION_MIN_SPEAKER_WORDS,
    min_max_turn_seconds: float = DIARIZATION_MIN_MAX_TURN_SECONDS,
    contiguous_gap_seconds: float = DIARIZATION_CONTIGUOUS_GAP_SECONDS,
    merge_threshold: float = DIARIZATION_MERGE_THRESHOLD,
    assign_threshold: float = DIARIZATION_ASSIGN_THRESHOLD,
    nonlocal_assign_threshold: float = DIARIZATION_NONLOCAL_ASSIGN_THRESHOLD,
    local_window_seconds: float = DIARIZATION_LOCAL_WINDOW_SECONDS,
    neighbor_tolerance_s: float = DIARIZATION_NEIGHBOR_TOLERANCE_SECONDS,
) -> list[str | None]:
    """Cluster clean window embeddings and assign short/tiny windows."""
    n = len(windows)
    if n == 0:
        return []

    has_word_counts = any(w.word_count > 0 for w in windows)
    norms = np.linalg.norm(embeddings, axis=1)
    clean_idx = [
        i
        for i, w in enumerate(windows)
        if w.duration >= min_embed_seconds
        and norms[i] > 1e-6
        and (not has_word_counts or w.word_count >= min_cluster_words)
    ]
    clean_set = set(clean_idx)
    short_idx = [
        i
        for i, w in enumerate(windows)
        if i not in clean_set and w.duration >= _TINY_WINDOW_SECONDS and norms[i] > 1e-6
    ]
    if not clean_idx:
        clean_idx = [i for i in range(n) if norms[i] > 1e-6]
        short_idx = []
    if not clean_idx:
        return [None] * n

    cluster_ids: dict[int, int] = {}
    if len(clean_idx) == 1:
        cluster_ids[clean_idx[0]] = 0
    else:
        from sklearn.cluster import AgglomerativeClustering

        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=float(cluster_threshold),
            metric='cosine',
            linkage='average',
        )
        raw_labels = model.fit_predict(embeddings[clean_idx])
        for idx, cid in zip(clean_idx, raw_labels, strict=True):
            cluster_ids[idx] = int(cid)

    centroids, durations = _compute_centroids(clean_idx, cluster_ids, windows, embeddings)

    cluster_wins: dict[int, list[int]] = {}
    cluster_words: dict[int, int] = {}
    for idx in clean_idx:
        cid = cluster_ids[idx]
        cluster_wins.setdefault(cid, []).append(idx)
        cluster_words[cid] = cluster_words.get(cid, 0) + windows[idx].word_count

    # Merge or drop minor/scattered clusters so they cannot survive as phantom speakers.
    if (
        min_cluster_seconds > 0.0
        or min_speaker_words > 0
        or min_max_turn_seconds > 0.0
    ) and len(centroids) > 1:
        major_ids = [
            cid
            for cid, dur in durations.items()
            if dur >= min_cluster_seconds
            and (not has_word_counts or cluster_words.get(cid, 0) >= min_speaker_words)
            and (
                min_max_turn_seconds <= 0.0
                or _max_contiguous_run_seconds(
                    cluster_wins[cid], windows, contiguous_gap_seconds
                )
                >= min_max_turn_seconds
            )
        ]
        if not major_ids:
            major_ids = [max(durations.keys(), key=lambda c: durations[c])]
        major_set = set(major_ids)
        minor_ids = [cid for cid in durations if cid not in major_set]
        if minor_ids:
            merge_map: dict[int, int] = {}
            drop_set: set[int] = set()
            for mcid in minor_ids:
                c_minor = centroids[mcid]
                best_major = min(
                    major_ids,
                    key=lambda maj: 1.0 - float(np.dot(c_minor, centroids[maj])),
                )
                dist = 1.0 - float(np.dot(c_minor, centroids[best_major]))
                if dist <= merge_threshold:
                    merge_map[mcid] = best_major
                else:
                    drop_set.add(mcid)
            for idx in list(clean_idx):
                cid = cluster_ids[idx]
                if cid in merge_map:
                    cluster_ids[idx] = merge_map[cid]
                elif cid in drop_set:
                    del cluster_ids[idx]
            surviving_clean = [idx for idx in clean_idx if idx in cluster_ids]
            centroids, _durations = _compute_centroids(
                surviving_clean, cluster_ids, windows, embeddings
            )

    # Track surviving cluster intervals for locality-aware short-cue assignment.
    cluster_times: dict[int, list[tuple[float, float]]] = {}
    for idx, cid in cluster_ids.items():
        w = windows[idx]
        cluster_times.setdefault(cid, []).append((w.start, w.end))

    def _is_local(cid: int, t_start: float, t_end: float) -> bool:
        for s, e in cluster_times.get(cid, ()):
            if s <= t_end + local_window_seconds and e >= t_start - local_window_seconds:
                return True
        return False

    # Assign short cues by cosine similarity to surviving centroids, requiring
    # a higher threshold to match speakers not active nearby.
    if short_idx and centroids:
        cids = list(centroids.keys())
        centroid_mat = np.stack([centroids[cid] for cid in cids], axis=0)
        for idx in short_idx:
            sims = centroid_mat @ embeddings[idx]
            w = windows[idx]
            best_cid: int | None = None
            best_sim = -2.0
            for pos, cid in enumerate(cids):
                sim = float(sims[pos])
                thr = (
                    assign_threshold
                    if _is_local(cid, w.start, w.end)
                    else nonlocal_assign_threshold
                )
                if sim >= thr and sim > best_sim:
                    best_sim = sim
                    best_cid = cid
            if best_cid is not None:
                cluster_ids[idx] = best_cid

    # Canonicalize surviving clusters to S0, S1, ... by total duration descending.
    final_durations: dict[int, float] = {}
    first_seen: dict[int, float] = {}
    for idx, cid in cluster_ids.items():
        w = windows[idx]
        final_durations[cid] = final_durations.get(cid, 0.0) + w.duration
        if cid not in first_seen or w.start < first_seen[cid]:
            first_seen[cid] = w.start

    ordered_cids = sorted(
        final_durations.keys(),
        key=lambda cid: (-final_durations[cid], first_seen[cid], cid),
    )
    label_map = {cid: f'S{rank}' for rank, cid in enumerate(ordered_cids)}
    labels: list[str | None] = [
        label_map[cluster_ids[i]] if i in cluster_ids else None for i in range(n)
    ]

    # Neighbor inheritance for remaining unassigned tiny/low-confidence windows.
    assigned_idx = [i for i, lbl in enumerate(labels) if lbl is not None]
    if assigned_idx:
        for i in range(n):
            if labels[i] is not None:
                continue
            w = windows[i]
            best_j: int | None = None
            best_dist = neighbor_tolerance_s + 1e-9
            for j in assigned_idx:
                wj = windows[j]
                if wj.end < w.start:
                    dist = w.start - wj.end
                elif wj.start > w.end:
                    dist = wj.start - w.end
                else:
                    dist = 0.0
                if dist <= neighbor_tolerance_s and dist < best_dist:
                    best_dist = dist
                    best_j = j
            if best_j is not None:
                labels[i] = labels[best_j]

    return labels


def _summarize_segments(
    segments: list[dict[str, Any]],
    windows: list[AudioWindow],
    labels: list[str | None],
) -> tuple[list[str | None], list[SpeakerStat]]:
    """Attribute each segment to its dominant window speaker and build speaker stats."""
    per_seg: dict[int, dict[str, float]] = {}
    for w, lbl in zip(windows, labels, strict=True):
        if lbl is None:
            continue
        bucket = per_seg.setdefault(w.seg_index, {})
        bucket[lbl] = bucket.get(lbl, 0.0) + w.duration

    segment_speakers: list[str | None] = []
    totals: dict[str, float] = {}
    turn_counts: dict[str, int] = {}
    prev_spk: str | None = None

    for idx, seg in enumerate(segments):
        bucket = per_seg.get(idx)
        if not bucket:
            segment_speakers.append(None)
            continue
        spk = max(bucket.items(), key=lambda kv: (kv[1], -int(kv[0][1:])))[0]
        segment_speakers.append(spk)
        dur = max(0.0, float(seg.get('end') or 0.0) - float(seg.get('start') or 0.0))
        totals[spk] = totals.get(spk, 0.0) + dur
        if spk != prev_spk:
            turn_counts[spk] = turn_counts.get(spk, 0) + 1
            prev_spk = spk

    total_speech = sum(totals.values())
    ordered_ids = sorted(totals.keys(), key=lambda sid: int(sid[1:]))
    speakers = [
        SpeakerStat(
            speaker_id=sid,
            total_seconds=round(totals[sid], 2),
            share=(totals[sid] / total_speech) if total_speech > 0 else 0.0,
            turn_count=turn_counts.get(sid, 0),
        )
        for sid in ordered_ids
    ]
    return segment_speakers, speakers


def diarize_segments(
    audio_path: str | Path | None,
    segments: list[dict[str, Any]],
    *,
    cancel_event=None,
    slug: str = '',
    episode_id: str = '',
    duration_hint: float = 0.0,
    embedder: SpeakerEmbedder | None = None,
    decode_fn: Callable[[str | Path], np.ndarray] | None = None,
) -> DiarizationSummary | None:
    """Run ASR-guided ONNX diarization for single-pass detection.

    Re-raises cooperative cancel/timeout exceptions (``STOP_EXCEPTIONS``) and
    returns ``None`` on any other error so ad detection degrades gracefully to
    an unattributed indexed transcript.
    """
    if not audio_path or not segments:
        return None
    path = Path(audio_path)
    if decode_fn is None and not path.is_file():
        logger.warning(f"[{slug}:{episode_id}] Single-pass speaker diarization skipped: audio file missing")
        return None

    t_total = time.monotonic()
    try:
        _check_cancel(cancel_event, slug, episode_id)
        if embedder is None:
            embedder = _get_embedder()

        t0 = time.monotonic()
        if decode_fn is not None:
            samples = decode_fn(path)
        else:
            samples = decode_audio_f32_16k(path, duration_hint=duration_hint)
        decode_seconds = time.monotonic() - t0
        audio_duration_s = float(samples.size) / float(SAMPLE_RATE)

        windows = plan_windows(segments)
        if not windows:
            return None

        _check_cancel(cancel_event, slug, episode_id)

        # Phase 1: extract all FBank features in a tight loop before any ONNX calls
        # to avoid OpenBLAS <-> ORT thread-pool contention.
        tf = time.monotonic()
        fbanks: list[np.ndarray] = []
        for w in windows:
            s_idx = max(0, min(samples.size, int(round(w.start * SAMPLE_RATE))))
            e_idx = max(s_idx, min(samples.size, int(round(w.end * SAMPLE_RATE))))
            fbanks.append(extract_kaldi_fbank(samples[s_idx:e_idx], sample_rate=SAMPLE_RATE, cmn=True))
        fbank_seconds = time.monotonic() - tf

        # Phase 2: unpadded batch=1 ONNX embedding inference.
        ti = time.monotonic()
        embeddings_list: list[np.ndarray] = []
        for idx, feats in enumerate(fbanks):
            if idx > 0 and idx % _CANCEL_CHECK_EVERY == 0:
                _check_cancel(cancel_event, slug, episode_id)
            embeddings_list.append(embedder.embed_fbank(feats))
        inference_seconds = time.monotonic() - ti

        embeddings = np.stack(embeddings_list, axis=0).astype(np.float32)

        tc = time.monotonic()
        labels = cluster_windows(windows, embeddings)
        segment_speakers, speakers = _summarize_segments(segments, windows, labels)
        clustering_seconds = time.monotonic() - tc

        total_seconds = time.monotonic() - t_total
        compute_seconds = fbank_seconds + inference_seconds + clustering_seconds
        rtf = (compute_seconds / audio_duration_s) if audio_duration_s > 0.0 else None

        return DiarizationSummary(
            segment_speakers=segment_speakers,
            speakers=speakers,
            stats={
                'model': DIARIZATION_MODEL_FILENAME,
                'device': embedder.device,
                'speaker_count': len(speakers),
                'window_count': len(windows),
                'decode_seconds': round(decode_seconds, 3),
                'fbank_seconds': round(fbank_seconds, 3),
                'inference_seconds': round(inference_seconds, 3),
                'clustering_seconds': round(clustering_seconds, 3),
                'total_seconds': round(total_seconds, 3),
                'rtf': round(rtf, 5) if rtf is not None else None,
            },
        )
    except STOP_EXCEPTIONS:
        raise
    except Exception as exc:
        logger.warning(f"[{slug}:{episode_id}] Single-pass speaker diarization skipped: {exc}")
        return None
