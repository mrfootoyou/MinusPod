"""Configuration loading with CLI > environment > .env > defaults precedence."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PACKAGE_ROOT / ".env"
DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_SIDECAR_URL = "http://127.0.0.1:8770"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "minuspod-diarizebench"
DEFAULT_RESULTS_DIR = PACKAGE_ROOT / "results"


@dataclass(frozen=True)
class BenchmarkConfig:
    base_url: str
    api_token: str
    sidecar_url: str
    cache_dir: Path
    results_dir: Path


def load_env_file(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Load .env relative to benchmarks/diarization without overriding shell exports."""
    if env_path.is_file():
        load_dotenv(env_path, override=False)


def load_config(
    *,
    base_url: str | None = None,
    api_token: str | None = None,
    sidecar_url: str | None = None,
    cache_dir: Path | None = None,
    results_dir: Path | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
) -> BenchmarkConfig:
    load_env_file(env_path)
    resolved_base = (base_url or os.environ.get("MINUSPOD_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    resolved_token = api_token if api_token is not None else os.environ.get("MINUSPOD_API_TOKEN", "")
    resolved_sidecar = (
        sidecar_url or os.environ.get("DIARIZE_SIDECAR_URL") or DEFAULT_SIDECAR_URL
    ).rstrip("/")
    env_cache = os.environ.get("DIARIZE_CACHE_DIR")
    resolved_cache = (
        Path(cache_dir) if cache_dir is not None else (Path(env_cache) if env_cache else DEFAULT_CACHE_DIR)
    )
    env_results = os.environ.get("DIARIZE_RESULTS_DIR")
    resolved_results = (
        Path(results_dir)
        if results_dir is not None
        else (Path(env_results) if env_results else DEFAULT_RESULTS_DIR)
    )
    return BenchmarkConfig(
        base_url=resolved_base,
        api_token=resolved_token,
        sidecar_url=resolved_sidecar,
        cache_dir=resolved_cache,
        results_dir=resolved_results,
    )
