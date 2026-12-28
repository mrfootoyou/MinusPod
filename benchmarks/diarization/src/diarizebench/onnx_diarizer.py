"""Method A: ASR-guided pure ONNX speaker embedding + cosine clustering diarizer.

Extracts unpadded batch=1 speaker embeddings per ASR cue window using
WeSpeaker / 3D-Speaker CAM++ ONNX models, clusters clean (>= min_embed_seconds)
windows with AgglomerativeClustering (unconstrained speaker count, 10+ speakers),
cleans up tiny artifact clusters, and assigns short cues to centroids/neighbors.
"""

from __future__ import annotations

import logging
import os
import resource
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .fbank import SAMPLE_RATE, extract_kaldi_fbank
from .onnx_models import DEFAULT_ONNX_MODEL, resolve_onnx_model
from .sidecar_client import DiarizationResult, DiarizationTurn

logger = logging.getLogger(__name__)

_TINY_WINDOW_SECONDS = 0.4


@dataclass(frozen=True)
class AudioWindow:
    seg_index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class SpeakerEmbedder(Protocol):
    device: str

    def embed_fbank(self, fbank: np.ndarray) -> np.ndarray:
        """Return a 1D float32 L2-normalized embedding for (T, 80) features."""


def _peak_rss_mb() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def decode_audio_f32_16k(audio_path: Path) -> np.ndarray:
    """Decode audio to 16 kHz mono float32 PCM samples via ffmpeg s16le stdout."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr_snippet = proc.stderr.decode("utf-8", errors="replace").strip()[:400]
        raise RuntimeError(
            f"ffmpeg failed to decode {audio_path.name} (exit {proc.returncode}): {stderr_snippet}"
        )
    if not proc.stdout:
        raise RuntimeError(f"ffmpeg returned empty PCM stream for {audio_path.name}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) * np.float32(1.0 / 32768.0)


def _valid_word_boundaries(segment: dict[str, Any]) -> list[float]:
    words = segment.get("words")
    if not isinstance(words, list) or len(words) < 2:
        return []
    bounds: list[float] = []
    for w in words[:-1]:
        if not isinstance(w, dict):
            return []
        end = w.get("end")
        if not isinstance(end, (int, float)):
            return []
        bounds.append(float(end))
    return bounds


def plan_windows(
    segments: list[dict[str, Any]],
    *,
    max_window_seconds: float = 6.0,
    target_chunk_seconds: float = 4.0,
) -> list[AudioWindow]:
    """Plan ASR-guided speech windows, splitting long cues at word boundaries."""
    windows: list[AudioWindow] = []
    for idx, seg in enumerate(segments or []):
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        dur = end - start
        if dur <= 0.0:
            continue
        if dur <= max_window_seconds:
            windows.append(AudioWindow(seg_index=idx, start=start, end=end))
            continue

        k = max(2, int(round(dur / max(target_chunk_seconds, 0.5))))
        targets = [start + (dur * i / k) for i in range(1, k)]
        word_ends = _valid_word_boundaries(seg)

        splits: list[float] = []
        prev = start
        for tgt in targets:
            if word_ends:
                # Choose nearest word boundary strictly between prev and end.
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
                windows.append(AudioWindow(seg_index=idx, start=a, end=b))
    return windows


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


class OnnxSpeakerEmbedder:
    """Unpadded batch=1 ONNX Runtime speaker embedding extractor."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "auto",
        threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        available = ort.get_available_providers()
        req = (device or "auto").strip().lower()
        if req == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif req == "auto" and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads) if (threads is not None and threads > 0) else min(8, os.cpu_count() or 4)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.log_severity_level = 3

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=providers,
        )
        active = self._session.get_providers()
        self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        self.input_shape = inp.shape
        self.output_shape = out.shape

        if len(inp.shape) != 3 or (isinstance(inp.shape[2], int) and inp.shape[2] != 80):
            raise RuntimeError(
                f"Unexpected ONNX input shape {inp.shape} for {self.model_path.name}; "
                "expected [batch, frames, 80]."
            )

    def embed_fbank(self, fbank: np.ndarray) -> np.ndarray:
        batch = np.asarray(fbank, dtype=np.float32)[None, :, :]
        outputs = self._session.run([self.output_name], {self.input_name: batch})
        raw = np.asarray(outputs[0], dtype=np.float32)
        if raw.ndim == 2:
            raw = raw[0]
        return _l2_normalize(raw)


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
    min_embed_seconds: float = 1.2,
    cluster_threshold: float = 0.45,
    num_speakers: int | None = None,
    min_cluster_seconds: float = 2.0,
    merge_threshold: float = 0.65,
    assign_threshold: float = 0.35,
    neighbor_tolerance_s: float = 1.5,
) -> list[str | None]:
    """Cluster clean window embeddings and assign short/tiny windows."""
    n = len(windows)
    if n == 0:
        return []

    norms = np.linalg.norm(embeddings, axis=1)
    clean_idx = [i for i, w in enumerate(windows) if w.duration >= min_embed_seconds and norms[i] > 1e-6]
    short_idx = [
        i
        for i, w in enumerate(windows)
        if _TINY_WINDOW_SECONDS <= w.duration < min_embed_seconds and norms[i] > 1e-6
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
        clean_embs = embeddings[clean_idx]
        if num_speakers is not None:
            model = AgglomerativeClustering(
                n_clusters=max(1, min(int(num_speakers), len(clean_idx))),
                metric="cosine",
                linkage="average",
            )
        else:
            model = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=float(cluster_threshold),
                metric="cosine",
                linkage="average",
            )
        raw_labels = model.fit_predict(clean_embs)
        for idx, cid in zip(clean_idx, raw_labels, strict=True):
            cluster_ids[idx] = int(cid)

    centroids, durations = _compute_centroids(clean_idx, cluster_ids, windows, embeddings)

    # Merge tiny artifact clusters into nearest major cluster when close enough.
    if num_speakers is None and min_cluster_seconds > 0.0 and len(centroids) > 1:
        major_ids = [cid for cid, dur in durations.items() if dur >= min_cluster_seconds]
        minor_ids = [cid for cid, dur in durations.items() if dur < min_cluster_seconds]
        if major_ids and minor_ids:
            remapped_any = False
            merge_map: dict[int, int] = {}
            for mcid in minor_ids:
                c_minor = centroids[mcid]
                best_major = min(
                    major_ids,
                    key=lambda maj: 1.0 - float(np.dot(c_minor, centroids[maj])),
                )
                dist = 1.0 - float(np.dot(c_minor, centroids[best_major]))
                if dist <= merge_threshold:
                    merge_map[mcid] = best_major
                    remapped_any = True
            if remapped_any:
                for idx in clean_idx:
                    cid = cluster_ids[idx]
                    if cid in merge_map:
                        cluster_ids[idx] = merge_map[cid]
                centroids, durations = _compute_centroids(clean_idx, cluster_ids, windows, embeddings)

    # Assign short cues by cosine similarity to surviving centroids.
    if short_idx and centroids:
        cids = list(centroids.keys())
        centroid_mat = np.stack([centroids[cid] for cid in cids], axis=0)
        for idx in short_idx:
            sims = centroid_mat @ embeddings[idx]
            best_pos = int(np.argmax(sims))
            if float(sims[best_pos]) >= assign_threshold:
                cluster_ids[idx] = cids[best_pos]

    # Renumber surviving clusters deterministically as SPEAKER_00, SPEAKER_01, ...
    unique_cids = sorted(set(cluster_ids.values()))
    label_map = {cid: f"SPEAKER_{rank:02d}" for rank, cid in enumerate(unique_cids)}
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


def merge_window_turns(
    windows: list[AudioWindow],
    labels: list[str | None],
    *,
    max_merge_gap_s: float = 0.5,
) -> list[DiarizationTurn]:
    """Convert labeled windows to sorted turns, merging adjacent same-speaker spans."""
    pairs = [
        (w.start, w.end, lbl)
        for w, lbl in zip(windows, labels, strict=True)
        if lbl is not None and w.end > w.start
    ]
    pairs.sort(key=lambda p: (p[0], p[1], p[2]))

    merged: list[DiarizationTurn] = []
    for start, end, spk in pairs:
        if (
            merged
            and merged[-1].speaker == spk
            and start - merged[-1].end <= max_merge_gap_s
        ):
            prev = merged[-1]
            merged[-1] = DiarizationTurn(
                start=prev.start,
                end=round(max(prev.end, end), 3),
                speaker=spk,
            )
        else:
            merged.append(
                DiarizationTurn(
                    start=round(start, 3),
                    end=round(end, 3),
                    speaker=spk,
                )
            )
    return merged


def run_onnx_diarization(
    audio_path: Path,
    segments: list[dict[str, Any]],
    *,
    model: str = DEFAULT_ONNX_MODEL,
    device: str = "auto",
    threads: int | None = None,
    cache_dir: Path,
    cluster_threshold: float = 0.45,
    min_embed_seconds: float = 1.2,
    max_window_seconds: float = 6.0,
    min_cluster_seconds: float = 2.0,
    num_speakers: int | None = None,
    save_embeddings_path: Path | None = None,
    embedder: SpeakerEmbedder | None = None,
    decode_fn: Callable[[Path], np.ndarray] | None = None,
    backend_name_override: str | None = None,
    display_model_override: str | None = None,
) -> DiarizationResult:
    """Run Method A ASR-guided ONNX diarization and return a DiarizationResult."""
    t_total = time.monotonic()

    if embedder is None:
        model_path, backend_name, display_model = resolve_onnx_model(model, cache_dir)
        embedder = OnnxSpeakerEmbedder(model_path, device=device, threads=threads)
    else:
        backend_name = backend_name_override or "onnx-custom"
        display_model = display_model_override or model

    decoder = decode_fn or decode_audio_f32_16k
    t0 = time.monotonic()
    samples = decoder(Path(audio_path))
    decode_seconds = time.monotonic() - t0
    audio_duration_s = float(samples.size) / float(SAMPLE_RATE)

    windows = plan_windows(segments, max_window_seconds=max_window_seconds)
    clean_window_count = sum(1 for w in windows if w.duration >= min_embed_seconds)

    # Phase 1: extract all FBank features in a tight loop before any ONNX calls
    # to avoid OpenBLAS <-> ORT thread-pool thrashing.
    tf = time.monotonic()
    fbanks: list[np.ndarray] = []
    for w in windows:
        s_idx = max(0, min(samples.size, int(round(w.start * SAMPLE_RATE))))
        e_idx = max(s_idx, min(samples.size, int(round(w.end * SAMPLE_RATE))))
        fbanks.append(extract_kaldi_fbank(samples[s_idx:e_idx], sample_rate=SAMPLE_RATE, cmn=True))
    fbank_seconds = time.monotonic() - tf

    # Phase 2: run ONNX embedding inference.
    ti = time.monotonic()
    embeddings_list = [embedder.embed_fbank(feats) for feats in fbanks]
    inference_seconds = time.monotonic() - ti

    if embeddings_list:
        embeddings = np.stack(embeddings_list, axis=0).astype(np.float32)
    else:
        embeddings = np.zeros((0, 0), dtype=np.float32)

    if save_embeddings_path is not None:
        save_embeddings_path = Path(save_embeddings_path)
        save_embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_embeddings_path,
            embeddings=embeddings,
            starts=np.array([w.start for w in windows], dtype=np.float64),
            ends=np.array([w.end for w in windows], dtype=np.float64),
            seg_indices=np.array([w.seg_index for w in windows], dtype=np.int32),
            audio_duration_seconds=np.array([audio_duration_s], dtype=np.float64),
        )

    tc = time.monotonic()
    labels = cluster_windows(
        windows,
        embeddings,
        min_embed_seconds=min_embed_seconds,
        cluster_threshold=cluster_threshold,
        num_speakers=num_speakers,
        min_cluster_seconds=min_cluster_seconds,
    )
    turns = merge_window_turns(windows, labels)
    clustering_seconds = time.monotonic() - tc

    total_seconds = time.monotonic() - t_total
    compute_seconds = fbank_seconds + inference_seconds + clustering_seconds
    rtf = (compute_seconds / audio_duration_s) if audio_duration_s > 0.0 else None
    speaker_count = len({t.speaker for t in turns})

    return DiarizationResult(
        backend=backend_name,
        model=display_model,
        device=embedder.device,
        audio_duration_seconds=round(audio_duration_s, 3),
        speaker_count=speaker_count,
        exclusive_turns=turns,
        turns=turns,
        timing={
            "decode_seconds": round(decode_seconds, 3),
            "fbank_seconds": round(fbank_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "clustering_seconds": round(clustering_seconds, 3),
            "total_seconds": round(total_seconds, 3),
            "rtf": round(rtf, 5) if rtf is not None else None,
            "window_count": len(windows),
            "clean_window_count": clean_window_count,
        },
        resources={
            "peak_vram_mb": None,
            "peak_rss_mb": _peak_rss_mb(),
        },
        client_wall_seconds=round(total_seconds, 3),
    )


def recluster_from_embeddings(
    embeddings_npz_path: Path,
    raw_result: DiarizationResult,
    *,
    cluster_threshold: float,
    min_embed_seconds: float = 1.2,
    min_cluster_seconds: float = 2.0,
    merge_threshold: float = 0.65,
    num_speakers: int | None = None,
) -> DiarizationResult:
    """Re-cluster saved embeddings.npz with new thresholds in milliseconds."""
    data = np.load(embeddings_npz_path)
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    starts = np.asarray(data["starts"], dtype=np.float64)
    ends = np.asarray(data["ends"], dtype=np.float64)
    seg_indices = np.asarray(data["seg_indices"], dtype=np.int32)
    windows = [
        AudioWindow(seg_index=int(si), start=float(s), end=float(e))
        for si, s, e in zip(seg_indices, starts, ends, strict=True)
    ]

    tc = time.monotonic()
    labels = cluster_windows(
        windows,
        embeddings,
        min_embed_seconds=min_embed_seconds,
        cluster_threshold=cluster_threshold,
        num_speakers=num_speakers,
        min_cluster_seconds=min_cluster_seconds,
        merge_threshold=merge_threshold,
    )
    turns = merge_window_turns(windows, labels)
    clustering_seconds = time.monotonic() - tc

    timing = dict(raw_result.timing)
    timing["clustering_seconds"] = round(clustering_seconds, 3)
    speaker_count = len({t.speaker for t in turns})

    return DiarizationResult(
        backend=raw_result.backend,
        model=raw_result.model,
        device=raw_result.device,
        audio_duration_seconds=raw_result.audio_duration_seconds,
        speaker_count=speaker_count,
        exclusive_turns=turns,
        turns=turns,
        timing=timing,
        resources=dict(raw_result.resources),
        client_wall_seconds=raw_result.client_wall_seconds,
    )
