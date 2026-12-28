"""Tests for MinusPodClient using httpx.MockTransport."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from diarizebench.minuspod_client import (
    MinusPodClient,
    MinusPodClientError,
    parse_episode_url,
)


def test_parse_episode_url_valid() -> None:
    slug, ep = parse_episode_url("https://pod.example.com/ui/feeds/my-show/episodes/ep-123?tab=ads")
    assert slug == "my-show"
    assert ep == "ep-123"


def test_parse_episode_url_invalid() -> None:
    with pytest.raises(MinusPodClientError, match="Could not parse"):
        parse_episode_url("https://pod.example.com/feeds/my-show")


def test_fetch_episode_bearer_auth_and_caching(tmp_path: Path) -> None:
    calls: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, request.headers.get("Authorization")))
        if request.url.path == "/api/v1/feeds/demo/episodes/ep1":
            return httpx.Response(200, json={"id": "ep1", "title": "Pilot", "adMarkers": []})
        if request.url.path == "/api/v1/feeds/demo/episodes/ep1/original-segments":
            return httpx.Response(
                200,
                json={"episodeId": "ep1", "segments": [{"start": 0.0, "end": 2.0, "text": "Hello"}]},
            )
        if request.url.path == "/api/v1/feeds/demo/episodes/ep1/original.mp3":
            return httpx.Response(200, content=b"ID3fake-mp3-bytes")
        return httpx.Response(404)

    client = MinusPodClient(
        "https://minuspod.test",
        "mp_secret_token",
        transport=httpx.MockTransport(handler),
    )

    first = client.fetch_episode("demo", "ep1", tmp_path)
    assert first.audio_source == "api"
    assert first.audio_path.read_bytes() == b"ID3fake-mp3-bytes"
    assert len(first.segments) == 1
    assert first.episode_meta["title"] == "Pilot"
    assert len(calls) == 3
    assert all(auth == "Bearer mp_secret_token" for _path, auth in calls)

    # Second call hits local cache with zero HTTP requests.
    calls.clear()
    second = client.fetch_episode("demo", "ep1", tmp_path)
    assert second.audio_source == "cache"
    assert calls == []


def test_fetch_episode_auth_error_message(tmp_path: Path) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    client = MinusPodClient(
        "https://minuspod.test",
        "bad-token",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(MinusPodClientError, match="MINUSPOD_API_TOKEN"):
        client.fetch_episode("demo", "ep1", tmp_path)


def test_fetch_episode_missing_audio_hints_override(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/original.mp3"):
            return httpx.Response(404, json={"error": "not retained"})
        if request.url.path.endswith("/original-segments"):
            return httpx.Response(
                200,
                json={"segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}]},
            )
        return httpx.Response(200, json={"id": "ep1"})

    client = MinusPodClient("https://minuspod.test", "tok", transport=httpx.MockTransport(handler))
    with pytest.raises(MinusPodClientError, match="--audio"):
        client.fetch_episode("demo", "ep1", tmp_path)

    # With --audio override, succeeds without downloading original.mp3.
    local_audio = tmp_path / "local.mp3"
    local_audio.write_bytes(b"local-audio")
    cached = client.fetch_episode("demo", "ep1", tmp_path, audio_override=local_audio)
    assert cached.audio_source == "override"
    assert cached.audio_path == local_audio
    assert not (tmp_path / "demo" / "ep1" / ".original.mp3.tmp").exists()


def test_fetch_episode_missing_segments_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/original-segments"):
            return httpx.Response(404, json={"error": "missing"})
        return httpx.Response(200, json={"id": "ep1"})

    client = MinusPodClient("https://minuspod.test", "tok", transport=httpx.MockTransport(handler))
    with pytest.raises(MinusPodClientError, match="Original segments not found"):
        client.fetch_episode("demo", "ep1", tmp_path)


def test_fetch_episode_empty_segments_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/original-segments"):
            return httpx.Response(200, json={"segments": []})
        return httpx.Response(200, json={"id": "ep1"})

    client = MinusPodClient("https://minuspod.test", "tok", transport=httpx.MockTransport(handler))
    with pytest.raises(MinusPodClientError, match="empty list"):
        client.fetch_episode("demo", "ep1", tmp_path)
    assert json.loads((tmp_path / "demo" / "ep1" / "episode.json").read_text())["id"] == "ep1"
