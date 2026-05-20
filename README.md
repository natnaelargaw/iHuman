# Local Human Presence Detection Service

A local-first AI HTTP service that detects human presence in images using **YOLOv8n** (person detection) and **CLIP** (open-vocabulary prompt matching). All inference runs on-device via **ONNX Runtime** — no cloud API calls, no data leaves the machine.

---

## Features

| Endpoint | Description |
|---|---|
| `POST /v1/detect/person` | Detect a person in a multipart-uploaded image |
| `POST /v1/detect/person/url` | Detect a person in an image fetched from a URL |
| `POST /v1/detect/prompt` | Match an image against a free-text prompt (CLIP) |
| `GET /health` | Service health, model availability, memory and CPU stats |

- **YOLOv8n / YOLOv9-tiny** — fast, lightweight person detector
- **CLIP ViT-B/32** — open-vocabulary prompt matching (optional; degrades gracefully)
- Hexagonal (ports & adapters) architecture — all ML backends are swappable
- Structured JSON logging via `structlog`
- Docker + docker-compose with volume-mounted models (weights never baked into the image)

---

## Architecture

```
main.py
└── FastAPI app
    ├── src/adapters/inbound/http/     # HTTP boundary (routes, schemas, error handlers)
    ├── src/application/               # Use cases (pure domain logic, no I/O)
    ├── src/domain/                    # Entities, port protocols, exceptions
    ├── src/adapters/outbound/         # YOLO, CLIP, OpenCV validator, httpx fetcher
    └── src/infrastructure/            # Config, DI container, health, logging
```

---

## Quickstart

### 1. Get the model weights

Install the export dependencies once (not needed at inference time):

```bash
pip install ultralytics transformers torch torchvision
python models/download_models.py          # exports YOLO + CLIP
python models/download_models.py --skip-clip  # YOLO only (prompt endpoint degrades)
```

This places the following files into `models/`:

| File | Size | Required for |
|---|---|---|
| `yolov8n.onnx` | ~6 MB | Person detection |
| `clip_vision.onnx` | ~340 MB | Prompt detection |
| `clip_text.onnx` | ~250 MB | Prompt detection |
| `clip_tokenizer.json` | ~1 MB | Prompt detection |

### 2. Configure the environment

```bash
cp .env.example .env
# Edit .env if you need to change paths or thresholds
```

### 3a. Run locally (Python 3.11+)

```bash
pip install -r requirements-dev.txt
PYTHONPATH=. uvicorn main:app --reload
```

Service is available at <http://localhost:8000>.  
API docs: <http://localhost:8000/docs>

### 3b. Run with Docker Compose

```bash
docker compose up --build
```

The `models/` directory is bind-mounted read-only into the container — weights are never baked into the image.

---

## API Reference

### `POST /v1/detect/person`

Detect whether a person is present in a multipart-uploaded image.

**Request** — `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | file | JPEG, PNG, or WebP image (max 10 MB) |

**Response** — `application/json`

```json
{
  "contains_person": true,
  "confidence": 0.87,
  "model": "yolov8n",
  "latency_ms": 42.1
}
```

**Example**

```bash
curl -X POST http://localhost:8000/v1/detect/person \
     -F "file=@photo.jpg"
```

---

### `POST /v1/detect/person/url`

Detect a person in an image fetched from a URL.

**Request** — `application/json`

```json
{ "image_url": "https://example.com/photo.jpg" }
```

**Response** — same as `/v1/detect/person`

**Example**

```bash
curl -X POST http://localhost:8000/v1/detect/person/url \
     -H "Content-Type: application/json" \
     -d '{"image_url": "https://example.com/photo.jpg"}'
```

---

### `POST /v1/detect/prompt`

Match an image against an open-vocabulary text prompt using CLIP.

**Request** — `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | file | JPEG, PNG, or WebP image (max 10 MB) |
| `prompt` | string | Natural-language query, e.g. `"contains a dog"` (max 256 chars) |

**Response** — `application/json`

```json
{
  "matched": true,
  "confidence": 0.73,
  "prompt": "contains a dog",
  "model": "clip-vit-b32",
  "latency_ms": 95.3
}
```

> **Note:** When CLIP model files are absent, this endpoint returns `matched: false` with `confidence: 0.0` and `model: "none"` instead of failing. Run `download_models.py` to enable full prompt detection.

**Example**

```bash
curl -X POST http://localhost:8000/v1/detect/prompt \
     -F "file=@photo.jpg" \
     -F "prompt=contains a dog"
```

---

### `GET /health`

Returns service readiness, model availability, and runtime stats.

```json
{
  "status": "healthy",
  "uptime_seconds": 120.4,
  "version": "0.1.0",
  "environment": "development",
  "models": [
    { "name": "yolov8n", "file_exists": true, "loaded": true },
    { "name": "clip_vision", "file_exists": false, "loaded": false }
  ],
  "memory_mb": 210.3,
  "cpu_percent": 4.2,
  "python_version": "3.11.9",
  "platform": "Linux-6.8.0"
}
```

| `status` | Meaning |
|---|---|
| `healthy` | All configured models available |
| `degraded` | Service running but some optional models missing |

---

## Configuration

All settings are read from environment variables (or `.env`). See `.env.example` for the full list.

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development` / `staging` / `production` |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `LOG_FORMAT` | `json` | `json` (structured) or `text` (human-readable) |
| `YOLO_MODEL_PATH` | `models/yolov8n.onnx` | Path to YOLO ONNX file |
| `CLIP_VISION_MODEL_PATH` | `models/clip_vision.onnx` | Path to CLIP vision encoder |
| `CLIP_TEXT_MODEL_PATH` | `models/clip_text.onnx` | Path to CLIP text encoder |
| `CLIP_TOKENIZER_PATH` | `models/clip_tokenizer.json` | Path to HuggingFace tokenizer JSON |
| `PERSON_CONFIDENCE_THRESHOLD` | `0.45` | Min YOLO score to declare a person present |
| `PROMPT_CONFIDENCE_THRESHOLD` | `0.25` | Min CLIP similarity to declare a match |
| `YOLO_INPUT_SIZE` | `640` | YOLO input resolution in pixels |
| `MAX_IMAGE_BYTES` | `10485760` | Upload size cap (10 MB) |
| `URL_FETCH_TIMEOUT_SECONDS` | `10.0` | HTTP timeout for URL image fetches |
| `URL_MAX_REDIRECTS` | `3` | Max HTTP redirects for URL fetches |
| `ONNX_INTRA_OP_THREADS` | `1` | ONNX intra-op thread count |
| `ONNX_INTER_OP_THREADS` | `1` | ONNX inter-op thread count |

---

## Development

### Install dev dependencies

```bash
pip install -r requirements-dev.txt
```

### Run tests

```bash
PYTHONPATH=. pytest
```

With coverage:

```bash
PYTHONPATH=. pytest --cov=src --cov-report=term-missing
```

### Lint and format

```bash
ruff check .
ruff format .
```

### Project layout

```
.
├── main.py                         # App entry point
├── pyproject.toml                  # Project metadata and tool config
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Dev + test dependencies
├── .env.example                    # Environment variable reference
├── Dockerfile                      # Multi-stage production image
├── docker-compose.yml              # Local dev / integration stack
├── models/                         # ONNX weights (not committed)
│   ├── .gitkeep
│   ├── download_models.py          # Export script
│   ├── yolov8n.onnx                # (after running download_models.py)
│   ├── clip_vision.onnx
│   ├── clip_text.onnx
│   └── clip_tokenizer.json
├── src/
│   ├── domain/                     # Entities, port protocols, exceptions
│   ├── application/                # Use cases
│   ├── adapters/
│   │   ├── inbound/http/           # FastAPI routes, schemas, error handlers
│   │   └── outbound/               # YOLO, CLIP, validator, URL fetcher
│   └── infrastructure/             # Config, DI container, health, logging
└── tests/
    ├── conftest.py
    ├── unit/
    │   ├── domain/
    │   ├── application/
    │   └── adapters/
    └── integration/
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
