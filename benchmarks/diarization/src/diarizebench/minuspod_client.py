"""MinusPod v1 API client with Bearer token auth and local episode caching."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

UI_URL_RE = re.compile(r"/ui/feeds/(?P<slug>[^/]+)/episodes/(?P<episode_id>[^/?#]+)")
_STREAM_CHUNK_BYTES = 1024 * 1024


class MinusPodClientError(RuntimeError):
    """Actionable error raised when fetching episode data from MinusPod fails."""


@dataclass(frozen=True)
class CachedEpisode:
    slug: str
    episode_id: str
    episode_meta: dict[str, Any]
    segments: list[dict[str, Any]]
    audio_path: Path
    cache_dir: Path
    audio_source: str  # "api" | "cache" | "override"


def parse_episode_url(url: str) -> tuple[str, str]:
    """Extract (slug, episode_id) from a MinusPod UI episode URL."""
    match = UI_URL_RE.search(url)
    if not match:
        raise MinusPodClientError(
            f"Could not parse feed slug and episode id from URL: {url!r}. "
            "Expected /ui/feeds/<slug>/episodes/<episode_id>."
        )
    return match.group("slug"), match.group("episode_id")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class MinusPodClient:
    """Fetches episode metadata, original segments, and pre-cut audio via Bearer token."""

    def __init__(
        self,
        base_url: str,
        api_token: str = "",
        *,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token
        self.timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        if self.api_token:
            return {"Authorization": f"Bearer {self.api_token}"}
        return {}

    def _client(self) -> httpx.Client:
        return httpx.Client(
            headers=self._headers(),
            timeout=self.timeout,
            follow_redirects=True,
            transport=self._transport,
        )

    def _check_auth_error(self, resp: httpx.Response, url: str) -> None:
        if resp.status_code in (401, 403):
            raise MinusPodClientError(
                f"HTTP {resp.status_code} accessing {url}. "
                "Verify MINUSPOD_API_TOKEN is set to a valid Bearer API token."
            )

    def fetch_episode(
        self,
        slug: str,
        episode_id: str,
        cache_root: Path,
        *,
        audio_override: Path | None = None,
        force: bool = False,
    ) -> CachedEpisode:
        cache_dir = Path(cache_root) / slug / episode_id
        cache_dir.mkdir(parents=True, exist_ok=True)
        meta_path = cache_dir / "episode.json"
        segments_path = cache_dir / "segments.json"
        cached_audio_path = cache_dir / "original.mp3"

        override_path: Path | None = None
        if audio_override is not None:
            override_path = Path(audio_override)
            if not override_path.is_file():
                raise MinusPodClientError(f"Audio override file does not exist: {override_path}")

        need_meta = force or not meta_path.is_file()
        need_segments = force or not segments_path.is_file()
        need_audio = override_path is None and (force or not cached_audio_path.is_file())

        episode_meta: dict[str, Any]
        segments: list[dict[str, Any]]
        audio_path: Path
        audio_source: str

        ep_base = f"{self.base_url}/api/v1/feeds/{slug}/episodes/{episode_id}"

        if need_meta or need_segments or need_audio:
            with self._client() as client:
                if need_meta:
                    resp = client.get(ep_base)
                    self._check_auth_error(resp, ep_base)
                    if resp.status_code != 200:
                        raise MinusPodClientError(
                            f"Failed to fetch episode metadata from {ep_base}: "
                            f"HTTP {resp.status_code} {resp.text[:200]}"
                        )
                    episode_meta = resp.json()
                    _atomic_write_text(meta_path, json.dumps(episode_meta, indent=2))
                else:
                    episode_meta = json.loads(meta_path.read_text(encoding="utf-8"))

                if need_segments:
                    seg_url = f"{ep_base}/original-segments"
                    resp = client.get(seg_url)
                    self._check_auth_error(resp, seg_url)
                    if resp.status_code == 404:
                        raise MinusPodClientError(
                            f"Original segments not found (404) at {seg_url}. "
                            "This episode may need reprocessing to persist original-segments."
                        )
                    if resp.status_code != 200:
                        raise MinusPodClientError(
                            f"Failed to fetch original-segments from {seg_url}: "
                            f"HTTP {resp.status_code} {resp.text[:200]}"
                        )
                    payload = resp.json()
                    raw_segments = payload.get("segments") if isinstance(payload, dict) else None
                    if not isinstance(raw_segments, list) or not raw_segments:
                        raise MinusPodClientError(
                            f"original-segments returned empty list for {slug}/{episode_id}; "
                            "episode may need reprocessing."
                        )
                    segments = raw_segments
                    _atomic_write_text(segments_path, json.dumps(segments, indent=2))
                else:
                    segments = json.loads(segments_path.read_text(encoding="utf-8"))

                if override_path is not None:
                    audio_path = override_path
                    audio_source = "override"
                elif need_audio:
                    audio_url = f"{ep_base}/original.mp3"
                    tmp_audio = cached_audio_path.with_name(f".{cached_audio_path.name}.tmp")
                    try:
                        with client.stream("GET", audio_url) as resp:
                            self._check_auth_error(resp, audio_url)
                            if resp.status_code == 404:
                                raise MinusPodClientError(
                                    f"Original audio not found (404) at {audio_url}. "
                                    "Original audio retention may be disabled or expired for this episode. "
                                    "Re-run with --audio /path/to/episode.mp3 to supply audio locally."
                                )
                            if resp.status_code != 200:
                                body = resp.read().decode("utf-8", errors="replace")[:200]
                                raise MinusPodClientError(
                                    f"Failed to download original.mp3 from {audio_url}: "
                                    f"HTTP {resp.status_code} {body}"
                                )
                            with tmp_audio.open("wb") as fh:
                                for chunk in resp.iter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
                                    if chunk:
                                        fh.write(chunk)
                        os.replace(tmp_audio, cached_audio_path)
                    except BaseException:
                        tmp_audio.unlink(missing_ok=True)
                        raise
                    audio_path = cached_audio_path
                    audio_source = "api"
                else:
                    audio_path = cached_audio_path
                    audio_source = "cache"
        else:
            episode_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            segments = json.loads(segments_path.read_text(encoding="utf-8"))
            if override_path is not None:
                audio_path = override_path
                audio_source = "override"
            else:
                audio_path = cached_audio_path
                audio_source = "cache"

        return CachedEpisode(
            slug=slug,
            episode_id=episode_id,
            episode_meta=episode_meta,
            segments=segments,
            audio_path=audio_path,
            cache_dir=cache_dir,
            audio_source=audio_source,
        )
