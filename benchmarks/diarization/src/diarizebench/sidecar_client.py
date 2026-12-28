"""Backend-agnostic diarization types and HTTP client for the sidecar."""

from __future__ import annotations

import mimetypes
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


class SidecarClientError(RuntimeError):
    """Raised when communicating with the diarization sidecar fails."""


@dataclass(frozen=True)
class DiarizationTurn:
    start: float
    end: float
    speaker: str

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "speaker": self.speaker}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiarizationTurn:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            speaker=str(data["speaker"]),
        )


@dataclass(frozen=True)
class DiarizationResult:
    """Backend-agnostic diarization output shared by Method C and future Method A."""

    backend: str
    model: str
    device: str
    audio_duration_seconds: float
    speaker_count: int
    exclusive_turns: list[DiarizationTurn]
    turns: list[DiarizationTurn]
    timing: dict[str, Any] = field(default_factory=dict)
    resources: dict[str, Any] = field(default_factory=dict)
    client_wall_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "device": self.device,
            "audio_duration_seconds": self.audio_duration_seconds,
            "speaker_count": self.speaker_count,
            "exclusive_turns": [t.to_dict() for t in self.exclusive_turns],
            "turns": [t.to_dict() for t in self.turns],
            "timing": dict(self.timing),
            "resources": dict(self.resources),
            "client_wall_seconds": self.client_wall_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiarizationResult:
        exclusive = [DiarizationTurn.from_dict(t) for t in data.get("exclusive_turns") or []]
        turns = [DiarizationTurn.from_dict(t) for t in data.get("turns") or []]
        speakers = {t.speaker for t in (exclusive or turns)}
        speaker_count = int(data.get("speaker_count", len(speakers)))
        wall = data.get("client_wall_seconds")
        return cls(
            backend=str(data.get("backend") or "unknown"),
            model=str(data.get("model") or "unknown"),
            device=str(data.get("device") or "unknown"),
            audio_duration_seconds=float(data.get("audio_duration_seconds") or 0.0),
            speaker_count=speaker_count,
            exclusive_turns=exclusive,
            turns=turns,
            timing=dict(data.get("timing") or {}),
            resources=dict(data.get("resources") or {}),
            client_wall_seconds=float(wall) if wall is not None else None,
        )


class SidecarClient:
    """HTTP client talking to benchmarks/diarization/sidecar/server.py."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 1800.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _client(self, timeout: float | None = None) -> httpx.Client:
        return httpx.Client(
            timeout=self.timeout if timeout is None else timeout,
            transport=self._transport,
        )

    def health(self) -> dict[str, Any]:
        url = f"{self.base_url}/health"
        try:
            with self._client(timeout=15.0) as client:
                resp = client.get(url)
        except httpx.HTTPError as exc:
            raise SidecarClientError(f"Could not reach diarization sidecar at {url}: {exc}") from exc
        if resp.status_code != 200:
            raise SidecarClientError(
                f"Sidecar health check failed at {url}: HTTP {resp.status_code} {resp.text[:200]}"
            )
        return resp.json()

    def diarize(
        self,
        audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        num_speakers: int | None = None,
    ) -> DiarizationResult:
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise SidecarClientError(f"Audio file not found: {audio_path}")

        url = f"{self.base_url}/v1/diarize"
        form_data: dict[str, str] = {}
        if num_speakers is not None:
            form_data["num_speakers"] = str(num_speakers)
        else:
            if min_speakers is not None:
                form_data["min_speakers"] = str(min_speakers)
            if max_speakers is not None:
                form_data["max_speakers"] = str(max_speakers)

        mime, _ = mimetypes.guess_type(audio_path.name)
        content_type = mime or "audio/mpeg"

        t0 = time.monotonic()
        try:
            with audio_path.open("rb") as fh, self._client() as client:
                resp = client.post(
                    url,
                    files={"file": (audio_path.name, fh, content_type)},
                    data=form_data,
                )
        except httpx.HTTPError as exc:
            raise SidecarClientError(f"Sidecar diarization request failed at {url}: {exc}") from exc
        wall_seconds = round(time.monotonic() - t0, 3)

        if resp.status_code != 200:
            raise SidecarClientError(
                f"Sidecar diarization failed at {url}: HTTP {resp.status_code} {resp.text[:400]}"
            )

        payload = resp.json()
        payload["client_wall_seconds"] = wall_seconds
        return DiarizationResult.from_dict(payload)
