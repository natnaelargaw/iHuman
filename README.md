<p align="center">
  <img src="frontend/src/assets/hero.png" alt="iHuman" width="180" />
</p>

<h1 align="center">iHuman — Local Human Presence Detection</h1>

<p align="center">
  A fully local AI service that detects human presence and matches visual prompts in images.<br/>
  All inference runs on-device via <strong>ONNX Runtime</strong> — no cloud calls, no data leaves your machine.
</p>

---

## What is this?

**iHuman** is a two-part application:

- **Backend** — a FastAPI HTTP service that runs [YOLOv8n](https://docs.ultralytics.com/) for fast person detection and [SigLIP SO400M](https://huggingface.co/google/siglip-so400m-patch14-384) (or CLIP ViT-B/32) for open-vocabulary prompt matching, all via ONNX Runtime with no GPU required.
- **Frontend** — a chat-style web UI (React + Vite + Tailwind) where you upload an image, ask "is there a person?" or type any visual prompt, and get an instant confidence-scored answer.

**Use cases:** smart home presence sensing, security camera analysis, accessibility tooling, or any scenario where you need local, private vision inference.

---

## Quick Start (Docker Compose)

This is the recommended way to run both services together.

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (with Compose v2)
- Model weights in `backend/models/` (see step 1 below)

### 1. Download model weights

Run this once to export the ONNX models into `backend/models/`:

```bash
cd backend
pip install ultralytics transformers torch torchvision sentencepiece
python models/download_models.py
```

| File | Size | Used for |
|---|---|---|
| `yolov8n.onnx` | ~6 MB | Person detection |
| `siglip_vision.onnx` | ~350 MB | Prompt detection (default) |
| `siglip_text.onnx` | ~300 MB | Prompt detection (default) |
| `siglip_tokenizer.model` | ~1 MB | Prompt detection |

> CLIP models (`clip_vision.onnx`, `clip_text.onnx`, `clip_tokenizer.json`) are the legacy fallback. Skip them unless you set `PROMPT_MODEL=clip`.

### 2. Configure environment

```bash
cp backend/.env.example backend/.env
# The defaults work out of the box — edit only if needed
```

### 3. Build and run

```bash
docker compose up --build
```

Both services start in the background on the first run. Subsequent starts skip the rebuild:

```bash
docker compose up -d
```

To stop everything:

```bash
docker compose down
```

---

## Accessing the Services

Once running, open these in your browser or terminal:

| Service | URL | Description |
|---|---|---|
| **Frontend UI** | [http://localhost:5173](http://localhost:5173) | Chat-style image detection interface |
| **Backend API** | [http://localhost:8000](http://localhost:8000) | FastAPI HTTP service |
| **API Docs (Swagger)** | [http://localhost:8000/docs](http://localhost:8000/docs) | Interactive API reference |
| **Health check** | [http://localhost:8000/health](http://localhost:8000/health) | Service status and model availability |

---

## Using the Frontend

1. Open [http://localhost:5173](http://localhost:5173)
2. Click the image icon in the input bar to upload an image (or paste a URL)
3. Either:
   - Click **Detect Human** to run YOLOv8n person detection
   - Type a prompt like `"a dog"` or `"fire in the background"` and hit send — SigLIP handles it
4. The result shows a confidence bar and whether the subject was detected

---

## API Reference

### `POST /v1/detect/person`

Detect whether a person is present in an uploaded image.

```bash
curl -X POST http://localhost:8000/v1/detect/person \
     -F "file=@photo.jpg"
```

```json
{
  "contains_person": true,
  "confidence": 0.87,
  "model": "yolov8n",
  "latency_ms": 42.1
}
```

---

### `POST /v1/detect/person/url`

Same as above but fetches the image from a URL.

```bash
curl -X POST http://localhost:8000/v1/detect/person/url \
     -H "Content-Type: application/json" \
     -d '{"image_url": "https://example.com/photo.jpg"}'
```

---

### `POST /v1/detect/prompt`

Match an image against any free-text visual prompt using SigLIP.

```bash
curl -X POST http://localhost:8000/v1/detect/prompt \
     -F "file=@photo.jpg" \
     -F "prompt=a person wearing a red jacket"
```

```json
{
  "matched": true,
  "confidence": 0.73,
  "prompt": "a person wearing a red jacket",
  "model": "siglip-so400m",
  "latency_ms": 95.3
}
```

> When model files are absent the endpoint returns `matched: false` with `confidence: 0.0` and `model: "none"` rather than failing hard.

---

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "uptime_seconds": 120.4,
  "version": "0.1.0",
  "models": [
    { "name": "yolov8n", "file_exists": true, "loaded": true },
    { "name": "siglip_vision", "file_exists": true, "loaded": true }
  ],
  "memory_mb": 210.3,
  "cpu_percent": 4.2
}
```

| `status` | Meaning |
|---|---|
| `healthy` | All configured models loaded |
| `degraded` | Service running but some optional models are missing |

---

## Running Without Docker

### Backend

```bash
cd backend
pip install -r requirements-dev.txt
cp .env.example .env
PYTHONPATH=. uvicorn main:app --reload
# → http://localhost:8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

The frontend's Vite dev server automatically proxies `/v1` and `/health` to `http://localhost:8000`.

---

## Configuration

All backend settings are read from environment variables or `backend/.env`.

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development` / `staging` / `production` |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `PROMPT_MODEL` | `siglip` | `siglip` (recommended) or `clip` (legacy) |
| `YOLO_MODEL_PATH` | `models/yolov8n.onnx` | Path to YOLO ONNX file |
| `SIGLIP_VISION_MODEL_PATH` | `models/siglip_vision.onnx` | SigLIP vision encoder |
| `SIGLIP_TEXT_MODEL_PATH` | `models/siglip_text.onnx` | SigLIP text encoder |
| `PERSON_CONFIDENCE_THRESHOLD` | `0.45` | Min YOLO score to declare a person present |
| `PROMPT_CONFIDENCE_THRESHOLD` | `0.025` | Min SigLIP score to declare a prompt match |
| `MAX_IMAGE_BYTES` | `10485760` | Upload size cap (10 MB) |
| `ONNX_INTRA_OP_THREADS` | `1` | CPU threads per ONNX op |

See `backend/.env.example` for the full list.

---

## Architecture

```
iHuman/
├── backend/                        # FastAPI + ONNX inference service
│   ├── main.py                     # App entry point
│   ├── src/
│   │   ├── domain/                 # Entities, port interfaces, exceptions
│   │   ├── application/            # Use cases (pure logic, no I/O)
│   │   ├── adapters/
│   │   │   ├── inbound/http/       # Routes, request/response schemas
│   │   │   └── outbound/           # YOLO, SigLIP, CLIP, image validator, URL fetcher
│   │   └── infrastructure/         # Config, DI container, health, logging
│   ├── models/                     # ONNX weights (not committed to git)
│   ├── Dockerfile
│   └── tests/
│       ├── unit/
│       └── integration/
├── frontend/                       # React + Vite + Tailwind chat UI
│   ├── src/
│   │   ├── App.tsx
│   │   ├── api.ts                  # HTTP client for the backend
│   │   └── components/
│   └── Dockerfile
└── docker-compose.yml
```

The backend follows a **hexagonal (ports & adapters)** architecture — every ML backend (YOLO, SigLIP, CLIP) is behind a port interface and can be swapped without touching the application layer.

---

## Development

### Run tests (backend)

```bash
cd backend
PYTHONPATH=. pytest
PYTHONPATH=. pytest --cov=src --cov-report=term-missing
```

### Lint and format (backend)

```bash
ruff check .
ruff format .
```

---

## CI

GitHub Actions runs on every push and pull request to `main`:

1. **Lint** — `ruff format --check` + `ruff check`
2. **Test** — `pytest --cov=src` on Python 3.11 and 3.12
3. **Docker build** — verifies the multi-stage image builds cleanly

---

## License

MIT
