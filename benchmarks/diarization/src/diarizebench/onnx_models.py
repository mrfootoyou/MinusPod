"""Registry and cache-aware downloader for ungated ONNX speaker embedding models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import httpx

_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class OnnxModelSpec:
    preset: str
    backend_name: str
    display_model: str
    filename: str
    hf_repo: str | None = None
    direct_url: str | None = None


DEFAULT_ONNX_MODEL = "wespeaker-resnet34-lm"

MODEL_PRESETS: dict[str, OnnxModelSpec] = {
    "wespeaker-resnet34-lm": OnnxModelSpec(
        preset="wespeaker-resnet34-lm",
        backend_name="onnx-wespeaker-resnet34-lm",
        display_model="Wespeaker/wespeaker-voxceleb-resnet34-LM/voxceleb_resnet34_LM.onnx",
        filename="voxceleb_resnet34_LM.onnx",
        hf_repo="Wespeaker/wespeaker-voxceleb-resnet34-LM",
    ),
    "campplus-en": OnnxModelSpec(
        preset="campplus-en",
        backend_name="onnx-campplus-en",
        display_model="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        filename="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        direct_url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
        ),
    ),
}


def _download_direct(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    try:
        with httpx.Client(timeout=300.0, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"Failed to download ONNX model from {url}: HTTP {resp.status_code}"
                    )
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=_CHUNK_BYTES):
                        if chunk:
                            fh.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def resolve_onnx_model(model_arg: str, cache_dir: Path) -> tuple[Path, str, str]:
    """Resolve a preset name or local .onnx file path.

    Returns (local_path, backend_name, display_model).
    """
    candidate = Path(model_arg)
    if candidate.is_file():
        return candidate, f"onnx-{candidate.stem}", candidate.name

    spec = MODEL_PRESETS.get(model_arg)
    if spec is None:
        valid = ", ".join(sorted(MODEL_PRESETS.keys()))
        raise ValueError(
            f"Unknown ONNX model {model_arg!r}. Provide a local .onnx path or one of: {valid}"
        )

    if spec.hf_repo:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=spec.hf_repo, filename=spec.filename))
        return path, spec.backend_name, spec.display_model

    if spec.direct_url:
        dest = Path(cache_dir) / "models" / spec.filename
        path = _download_direct(spec.direct_url, dest)
        return path, spec.backend_name, spec.display_model

    raise ValueError(f"Model preset {model_arg!r} has no download source configured.")
