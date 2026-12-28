# MinusPod Diarization Benchmark (`diarizebench`)

Standalone benchmark harness for evaluating speaker diarization on real MinusPod episodes—starting with **`pyannote/speaker-diarization-community-1` via HTTP sidecar** (Method C), with a backend-agnostic schema so a future pure-ONNX backend (Method A) can plug into the same alignment and reporting pipeline.

Nothing here modifies MinusPod's main `src/`, `requirements.txt`, or production Docker images.

## Prerequisites

- **Hugging Face access:** Accept the user terms for [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) and create a read token (`HF_TOKEN`).
- **MinusPod API token:** Generate a Bearer API token in MinusPod (`Settings` → API Tokens).
- **ffmpeg** (needed by the sidecar; bundled in the Docker image).
- **uv** for running the CLI (and optionally the host-mode sidecar).

## 1. Configure `.env`

```sh
cd benchmarks/diarization
cp .env.example .env
# Fill in MINUSPOD_BASE_URL, MINUSPOD_API_TOKEN, and HF_TOKEN
```

Shell environment variables take precedence over `.env`.

## 2. Start the Pyannote Sidecar

Speaker counts are **unconstrained by default** so episodes with 10+ speakers (hosts + guests + dynamic ad voice actors) work cleanly.

### Option A: Docker Compose (GPU, Blackwell `cu128` default)

```sh
cd benchmarks/diarization/sidecar
HF_TOKEN=hf_... docker compose up -d --build
```

For CPU-only benchmarking, override `TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`, set `DIARIZE_DEVICE=cpu`, and remove the `deploy.resources.reservations.devices` block in `sidecar/docker-compose.yml`.

### Option B: Direct on Host with `uv` (e.g. RTX 5070 Ti / WSL2)

```sh
cd benchmarks/diarization/sidecar
uv sync
HF_TOKEN=hf_... uv run uvicorn server:app --host 127.0.0.1 --port 8770
```

## 3. Run the Benchmark CLI

```sh
cd benchmarks/diarization
uv sync

# Verify sidecar health
uv run diarizebench health

# Fetch and cache episode assets only
uv run diarizebench fetch --slug <feed-slug> --episode <episode-id>

# Full run with Method C (pyannote sidecar, default)
uv run diarizebench run --slug <feed-slug> --episode <episode-id>

# Full run with Method A (ASR-guided pure ONNX embeddings + clustering, no sidecar/HF token needed)
uv run diarizebench run --backend onnx --slug <feed-slug> --episode <episode-id>

# Try alternate ONNX model preset (CAM++) or tune clustering threshold
uv run diarizebench run --backend onnx --onnx-model campplus-en --cluster-threshold 0.45 --force-diarize --slug <feed-slug> --episode <episode-id>

# Compare all backends side by side for one episode
uv run diarizebench compare results/<feed-slug>-<episode-id> --write

# Sweep clustering thresholds instantaneously using cached embeddings.npz
uv run diarizebench sweep results/<feed-slug>-<episode-id>/onnx-wespeaker-resnet34-lm

# Or pass a MinusPod UI URL directly
uv run diarizebench run --episode-url "https://minuspod.example.com/ui/feeds/<slug>/episodes/<id>"
```

Method A (`--backend onnx`) requires **no PyTorch, no sidecar, and no Hugging Face token**:
- `wespeaker-resnet34-lm` (default): ungated `Wespeaker/wespeaker-voxceleb-resnet34-LM` (~26.5 MB ONNX)
- `campplus-en`: ungated `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`
- Or pass any local `.onnx` file expecting `[batch, frames, 80]` Kaldi log-Mel features.
- Install with `uv sync --extra gpu` if you want `onnxruntime-gpu` instead of CPU `onnxruntime`.

If `original.mp3` returns `404` (original audio retention disabled or expired), pass `--audio /path/to/episode.mp3`.

### Useful Flags

- `--backend sidecar|onnx`: Choose Pyannote HTTP sidecar (Method C) or pure ONNX (Method A).
- `--onnx-model <preset|path>`: `wespeaker-resnet34-lm` (default), `campplus-en`, or local `.onnx` file.
- `--device auto|cpu|cuda` & `--threads <N>`: ONNX execution provider and CPU thread cap.
- `--cluster-threshold <float>`: Cosine distance threshold for ONNX agglomerative clustering (default `0.45`; lower = more speakers, higher = fewer). Pass `--force-diarize` when changing ONNX tuning flags.
- `--min-embed-seconds` / `--max-window-seconds` / `--min-cluster-seconds`: ONNX windowing and tiny-cluster cleanup controls.
- `--min-speakers` / `--max-speakers` / `--num-speakers`: Optional bounds (omitted by default).
- `--speaker-order duration|arrival`: Default `duration` puts hosts at `S0`/`S1` and shorter ad voices at higher IDs.
- `--changes-only`: Emit speaker tags only when the speaker changes (compare token overhead).
- `--inline-mid-cue` / `--no-inline-mid-cue`: Toggle inline `[S?]` markers for detected mid-cue word switches.
- `--force-fetch` / `--force-diarize`: Bypass local caches.

### Re-render Without Re-running Diarization

```sh
uv run diarizebench render results/<slug>-<episode-id>/pyannote-community-1 --changes-only
```

## Output Artifacts

Each run writes to `benchmarks/diarization/results/<slug>-<episode-id>/<backend>/`:

| File | Contents |
| :--- | :--- |
| `diarization_raw.json` | Raw `exclusive_turns`, `turns`, timing breakdown, RTF, VRAM/RSS |
| `transcript_augmented.txt` | Single-pass indexed transcript with `[S0]`..`[Sn]`, mid-cue tags, and `[gap X.Xs]` callouts |
| `report.json` | Structured metrics for cross-backend comparison |
| `report.md` | Human-readable summary: speed/RTF, memory, token overhead, speaker table, ad-boundary ±5s match rate |

Episode assets are cached under `~/.cache/minuspod-diarizebench/<slug>/<episode-id>/`.

## Tests

```sh
cd benchmarks/diarization
uv run pytest -v
```
