"""FastAPI HTTP server exposing pyannote/speaker-diarization-community-1."""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from diarizer import DEFAULT_MODEL, DiarizerService

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("diarize_sidecar")

_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


service = DiarizerService(
    model_id=os.environ.get("DIARIZE_MODEL", DEFAULT_MODEL),
    device=os.environ.get("DIARIZE_DEVICE", "auto"),
    hf_token=os.environ.get("HF_TOKEN"),
)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    if _env_bool("PRELOAD_MODEL", default=True):
        try:
            service.load()
        except Exception:
            logger.exception("Model preload failed; will retry on first /v1/diarize request")
    yield


app = FastAPI(title="MinusPod Diarization Sidecar", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return service.health()


@app.post("/v1/diarize")
def diarize(
    file: UploadFile = File(...),
    min_speakers: int | None = Form(default=None),
    max_speakers: int | None = Form(default=None),
    num_speakers: int | None = Form(default=None),
    min_speakers_q: int | None = Query(default=None, alias="min_speakers"),
    max_speakers_q: int | None = Query(default=None, alias="max_speakers"),
    num_speakers_q: int | None = Query(default=None, alias="num_speakers"),
) -> JSONResponse:
    eff_min = min_speakers if min_speakers is not None else min_speakers_q
    eff_max = max_speakers if max_speakers is not None else max_speakers_q
    eff_num = num_speakers if num_speakers is not None else num_speakers_q

    suffix = Path(file.filename or "audio.mp3").suffix or ".mp3"
    tmp_audio: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tmp_audio = Path(tf.name)
            while True:
                chunk = file.file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                tf.write(chunk)

        result = service.diarize_file(
            tmp_audio,
            min_speakers=eff_min,
            max_speakers=eff_max,
            num_speakers=eff_num,
        )
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Diarization failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        file.file.close()
        if tmp_audio is not None:
            try:
                tmp_audio.unlink(missing_ok=True)
            except OSError:
                logger.debug("Failed to delete temp upload %s", tmp_audio)
