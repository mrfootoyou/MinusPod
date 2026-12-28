"""Core diarization service wrapping pyannote/speaker-diarization-community-1.

Kept free of top-level torch/fastapi imports so it can be unit-tested in the
lightweight benchmark client environment.
"""

from __future__ import annotations

import logging
import os
import resource
import subprocess
import tempfile
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

BACKEND_NAME = "pyannote-community-1"
DEFAULT_MODEL = "pyannote/speaker-diarization-community-1"
TARGET_SAMPLE_RATE = 16000


def decode_audio_to_wav16k(input_path: Path, output_wav: Path) -> None:
    """Decode any ffmpeg-supported audio file to 16 kHz mono float32 WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-f",
        "wav",
        "-acodec",
        "pcm_f32le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr_snippet = (proc.stderr or "").strip()[:400]
        raise RuntimeError(
            f"ffmpeg failed to decode {input_path.name} (exit {proc.returncode}): {stderr_snippet}"
        )


def load_waveform_dict(wav_path: Path) -> tuple[dict[str, Any], float]:
    """Load a mono/multi-channel WAV into pyannote's in-memory dict format.

    Avoids torchcodec / FFmpeg shared-library ABI issues in pyannote.audio 4.x.
    """
    import soundfile as sf
    import torch

    data, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if sample_rate <= 0:
        raise RuntimeError(f"Invalid sample rate {sample_rate} in {wav_path}")
    waveform = torch.from_numpy(data.T.copy()).float()
    duration_s = float(data.shape[0]) / float(sample_rate)
    return {"waveform": waveform, "sample_rate": int(sample_rate)}, duration_s


def extract_turns(annotation: Any) -> list[dict[str, Any]]:
    """Extract sorted turn dicts from a pyannote Annotation or tuple iterable."""
    if annotation is None:
        return []

    turns: list[dict[str, Any]] = []
    if hasattr(annotation, "itertracks"):
        for item in annotation.itertracks(yield_label=True):
            if len(item) == 3:
                turn, _track, speaker = item
            else:
                turn, speaker = item
            turns.append(
                {
                    "start": round(float(turn.start), 3),
                    "end": round(float(turn.end), 3),
                    "speaker": str(speaker),
                }
            )
    else:
        for item in annotation:
            if len(item) == 3:
                turn, _track, speaker = item
            else:
                turn, speaker = item
            turns.append(
                {
                    "start": round(float(turn.start), 3),
                    "end": round(float(turn.end), 3),
                    "speaker": str(speaker),
                }
            )

    turns.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))
    return turns


def extract_pipeline_outputs(output: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (exclusive_turns, turns) for pyannote.audio 4.x or legacy Annotation outputs."""
    if hasattr(output, "speaker_diarization") or hasattr(output, "exclusive_speaker_diarization"):
        raw_annotation = getattr(output, "speaker_diarization", None)
        exclusive_annotation = getattr(output, "exclusive_speaker_diarization", None)
        turns = extract_turns(raw_annotation)
        exclusive_turns = (
            extract_turns(exclusive_annotation) if exclusive_annotation is not None else list(turns)
        )
        return exclusive_turns, turns

    turns = extract_turns(output)
    return list(turns), list(turns)


def _peak_rss_mb() -> float:
    """Return process peak resident set size in MiB."""
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB.
    return round(float(ru_maxrss) / 1024.0, 2)


def _default_pipeline_loader(model_id: str, token: str | None, device: str) -> Any:
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required to load pyannote models. Accept the terms at "
            f"https://huggingface.co/{model_id} and set HF_TOKEN."
        )
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(model_id, token=token)
    if pipeline is None:
        raise RuntimeError(
            f"Pipeline.from_pretrained({model_id!r}) returned None; verify HF_TOKEN and model access."
        )
    pipeline.to(torch.device(device))
    return pipeline


def _try_import_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None


class DiarizerService:
    """Thread-safe wrapper around a loaded pyannote diarization pipeline."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "auto",
        hf_token: str | None = None,
        *,
        pipeline_loader: Callable[[str, str | None, str], Any] | None = None,
        decode_fn: Callable[[Path, Path], None] | None = None,
        waveform_loader: Callable[[Path], tuple[dict[str, Any], float]] | None = None,
        backend_name: str = BACKEND_NAME,
    ) -> None:
        self.model_id = model_id
        self.requested_device = (device or "auto").strip().lower()
        self.hf_token = hf_token if hf_token is not None else os.environ.get("HF_TOKEN")
        self.backend_name = backend_name
        self._pipeline_loader = pipeline_loader or _default_pipeline_loader
        self._decode_fn = decode_fn or decode_audio_to_wav16k
        self._waveform_loader = waveform_loader or load_waveform_dict
        self._lock = threading.Lock()
        self._pipeline: Any | None = None
        self._device_name: str = self.requested_device

    def resolve_device(self) -> str:
        if self.requested_device != "auto":
            return self.requested_device
        torch = _try_import_torch()
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def load(self) -> None:
        with self._lock:
            self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> Any:
        if self._pipeline is None:
            resolved = self.resolve_device()
            logger.info("Loading diarization model %s on %s", self.model_id, resolved)
            t0 = time.monotonic()
            self._pipeline = self._pipeline_loader(self.model_id, self.hf_token, resolved)
            self._device_name = resolved
            logger.info(
                "Loaded diarization model %s on %s in %.2fs",
                self.model_id,
                resolved,
                time.monotonic() - t0,
            )
        return self._pipeline

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.backend_name,
            "model": self.model_id,
            "device": self._device_name,
            "loaded": self._pipeline is not None,
        }

    def diarize_file(
        self,
        audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        num_speakers: int | None = None,
    ) -> dict[str, Any]:
        if min_speakers is not None and min_speakers < 1:
            raise ValueError("min_speakers must be >= 1")
        if max_speakers is not None and max_speakers < 1:
            raise ValueError("max_speakers must be >= 1")
        if num_speakers is not None and num_speakers < 1:
            raise ValueError("num_speakers must be >= 1")
        if (
            min_speakers is not None
            and max_speakers is not None
            and min_speakers > max_speakers
        ):
            raise ValueError("min_speakers cannot be greater than max_speakers")

        total_start = time.monotonic()
        tmp_wav: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)

            decode_start = time.monotonic()
            self._decode_fn(audio_path, tmp_wav)
            audio_input, audio_duration_s = self._waveform_loader(tmp_wav)
            decode_seconds = time.monotonic() - decode_start

            pipeline_kwargs: dict[str, int] = {}
            if num_speakers is not None:
                pipeline_kwargs["num_speakers"] = num_speakers
            else:
                if min_speakers is not None:
                    pipeline_kwargs["min_speakers"] = min_speakers
                if max_speakers is not None:
                    pipeline_kwargs["max_speakers"] = max_speakers

            with self._lock:
                pipeline = self._ensure_loaded_locked()
                is_cuda = self._device_name.startswith("cuda")
                torch = _try_import_torch() if is_cuda or self._pipeline_loader is _default_pipeline_loader else None
                use_cuda_metrics = bool(
                    is_cuda and torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available()
                )
                if use_cuda_metrics:
                    torch.cuda.reset_peak_memory_stats()

                ctx = (
                    torch.inference_mode()
                    if torch is not None and hasattr(torch, "inference_mode")
                    else nullcontext()
                )
                inf_start = time.monotonic()
                with ctx:
                    raw_output = pipeline(audio_input, **pipeline_kwargs)
                if use_cuda_metrics:
                    torch.cuda.synchronize()
                inference_seconds = time.monotonic() - inf_start

                peak_vram_mb: float | None = None
                if use_cuda_metrics:
                    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

            exclusive_turns, turns = extract_pipeline_outputs(raw_output)
            speakers = {t["speaker"] for t in (exclusive_turns or turns)}
            total_seconds = time.monotonic() - total_start
            rtf = (inference_seconds / audio_duration_s) if audio_duration_s > 0 else None

            return {
                "backend": self.backend_name,
                "model": self.model_id,
                "device": self._device_name,
                "audio_duration_seconds": round(float(audio_duration_s), 3),
                "speaker_count": len(speakers),
                "exclusive_turns": exclusive_turns,
                "turns": turns,
                "timing": {
                    "decode_seconds": round(decode_seconds, 3),
                    "inference_seconds": round(inference_seconds, 3),
                    "total_seconds": round(total_seconds, 3),
                    "rtf": round(rtf, 5) if rtf is not None else None,
                },
                "resources": {
                    "peak_vram_mb": peak_vram_mb,
                    "peak_rss_mb": _peak_rss_mb(),
                },
            }
        finally:
            if tmp_wav is not None:
                try:
                    tmp_wav.unlink(missing_ok=True)
                except OSError:
                    logger.debug("Failed to delete temp wav %s", tmp_wav)
