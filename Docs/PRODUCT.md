# iHuman — Product Document

**Version:** 0.1.0  
**Last updated:** May 2026  
**Status:** Active development

---

## Table of Contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Goals and Non-Goals](#3-goals-and-non-goals)
4. [Users](#4-users)
5. [Features](#5-features)
6. [System Components](#6-system-components)
7. [API Contract](#7-api-contract)
8. [Data Flow](#8-data-flow)
9. [Configuration](#9-configuration)
10. [Security Model](#10-security-model)
11. [Performance Characteristics](#11-performance-characteristics)
12. [Architecture Decisions](#12-architecture-decisions)
13. [Extensibility](#13-extensibility)
14. [Known Limitations](#14-known-limitations)

---

## 1. Overview

**iHuman** is a local-first AI vision service that answers one fundamental question about any image: *what is in it?*

It ships two specialized detection modes:

| Mode | Question answered | Model |
|---|---|---|
| **Person detection** | "Is a human present in this image?" | YOLOv8n (ONNX) |
| **Prompt detection** | "Does this image match _[any text description]_?" | SigLIP SO400M (ONNX) |

Every inference step runs entirely on the local machine via ONNX Runtime. No image ever leaves the device. No internet connection is required after the initial model download.

The product ships with two surfaces:

- A **REST API backend** built with FastAPI — suitable for integration into any system
- A **chat-style web UI frontend** built with React + Vite — for direct human use

---

## 2. Problem Statement

Most vision AI services today send your images to a third-party cloud. This creates three problems:

1. **Privacy risk** — Images of people, places, or sensitive environments leave the network perimeter
2. **Operational dependency** — The service goes down if the cloud API is unavailable or rate-limited
3. **Latency** — Round-trip to a remote server adds hundreds of milliseconds even for simple queries

Existing open-source alternatives require heavy ML frameworks (PyTorch, TensorFlow) that are impractical on edge devices and development machines with limited RAM.

**iHuman solves this** by running lightweight ONNX models on CPU, with no external dependencies at inference time, while still delivering production-quality results.

---

## 3. Goals and Non-Goals

### Goals

- Run fully offline on any machine with a modern CPU (no GPU required)
- Detect human presence with high reliability using a sub-10 MB model
- Support open-vocabulary prompt matching for arbitrary visual queries
- Expose a clean, versioned HTTP API usable from any language or platform
- Keep memory footprint low enough to run alongside other processes
- Be easy to deploy in one command (`docker compose up`)
- Support future model upgrades without changing the application layer

### Non-Goals

- **Training or fine-tuning models** — models are pre-exported ONNX files
- **Video stream processing** — this is a per-image request/response service
- **Authentication or multi-tenancy** — the service is designed for local or trusted-network use
- **Real-time push / webhooks** — clients poll or integrate directly
- **Batch processing APIs** — each request processes one image

---

## 4. Users

| User | How they use iHuman |
|---|---|
| **Developer / integrator** | Calls the REST API from their own backend to add vision capabilities |
| **Privacy-conscious end user** | Uses the web UI to analyze images without uploading them to a cloud service |
| **Edge/IoT engineer** | Deploys the backend on a local device (Raspberry Pi, NUC, home server) to process camera frames |
| **Security researcher** | Uses prompt detection to flag sensitive visual content on-device |
| **ML engineer** | Swaps in a new ONNX model behind the port interface to evaluate it in production conditions |

---

## 5. Features

### 5.1 Person Detection

Determines whether at least one person is present in an image.

- **Input:** JPEG, PNG, or WebP image (upload or URL)
- **Output:** boolean presence flag, confidence score `[0.0–1.0]`, model name, inference latency
- **Model:** YOLOv8n exported to ONNX (~6 MB), runs on CPU in ~30–80 ms
- **Threshold:** configurable via `PERSON_CONFIDENCE_THRESHOLD` (default `0.45`)
- **Behavior:** returns `contains_person: false` with `confidence: 0.0` if the model file is missing, rather than crashing

**When to use it:** any time the binary question "is a human in frame?" is sufficient — presence sensing, occupancy detection, content moderation pre-filter.

---

### 5.2 Open-Vocabulary Prompt Detection

Answers any natural-language visual question about an image using a vision-language model.

- **Input:** JPEG, PNG, or WebP image + a text prompt (max 256 characters)
- **Output:** boolean match flag, confidence score, the original prompt, model name, inference latency
- **Model:** SigLIP SO400M-patch14-384 exported to ONNX (default); CLIP ViT-B/32 available as legacy fallback
- **Threshold:** configurable via `PROMPT_CONFIDENCE_THRESHOLD` (default `0.025` for SigLIP, `0.25` for CLIP)
- **Behavior:** degrades gracefully — if model files are absent, returns `matched: false`, `confidence: 0.0`, `model: "none"`

**Example prompts:**

| Prompt | Use case |
|---|---|
| `"a person"` | Human presence (same as person detection, but semantic) |
| `"a dog"` | Pet detection |
| `"fire or smoke"` | Safety monitoring |
| `"a car or vehicle"` | Parking or traffic sensing |
| `"exposed skin"` | Content moderation |
| `"a weapon"` | Security screening |
| `"food on a plate"` | Inventory or meal logging |
| `"a person wearing a hard hat"` | Workplace safety compliance |

**When to use it:** any time the question goes beyond "is a person present?" — content classification, safety checks, scene understanding.

---

### 5.3 URL-Based Image Input

Both detection modes accept a remote image URL instead of a file upload.

- **Input:** JSON body with `image_url` (and optionally `prompt` for prompt detection)
- The service fetches the image server-side within a configurable timeout
- Redirect following is limited (default: max 3 redirects)
- Response size is capped at `MAX_IMAGE_BYTES` (default: 10 MB)

**When to use it:** when images are already hosted (CDN, S3, camera feeds with HTTP endpoints) and re-uploading is wasteful.

---

### 5.4 Health and Observability

A dedicated health endpoint returns real-time service state.

- **Model availability:** each configured model reports whether the file exists on disk and whether it was loaded into the ONNX session
- **Status levels:** `healthy` (all models loaded) or `degraded` (service running, some optional models missing)
- **Runtime stats:** current memory usage (MB), CPU percent, uptime, Python version, platform
- **Version:** the deployed service version

**When to use it:** liveness/readiness probes in Docker, Kubernetes, or any process supervisor.

---

### 5.5 Web UI — Vision Detector

A browser-based interface that wraps the API in a conversational experience.

- **Welcome screen** with quick-action chips (`"Is there a person?"`, `"Is there a dog?"`, etc.)
- **Image input:** click to upload a local file, or paste a remote URL
- **Detect Human button:** runs person detection in one click
- **Text prompt input:** type any visual question and submit — runs prompt detection
- **Conversation history:** previous queries and results scroll in a chat-style thread
- **Confidence bar:** visual representation of the model's confidence score for each result
- **Model indicator:** shows the active models (`SigLIP SO400M · YOLOv8n`) in the header
- **New Chat:** clears the conversation history

---

### 5.6 Docker Compose Deployment

The entire stack (backend + frontend) starts with one command.

```bash
docker compose up --build
```

- Backend image is multi-stage: a builder stage installs dependencies, the runtime stage is minimal
- Model weights are bind-mounted read-only from `backend/models/` — never baked into the image
- Frontend container runs Vite dev server with a proxy that routes `/v1` and `/health` to the backend
- Both containers share a Docker network; the frontend reaches the backend at `http://api:8000`

---

## 6. System Components

```
┌──────────────────────────────────────────────┐
│                  Browser                      │
│           http://localhost:5173               │
└──────────────────┬───────────────────────────┘
                   │ HTTP (proxied /v1, /health)
┌──────────────────▼───────────────────────────┐
│           Frontend (React + Vite)             │
│  App.tsx · ChatMessage · InputBar · Sidebar   │
└──────────────────┬───────────────────────────┘
                   │ HTTP to http://api:8000
┌──────────────────▼───────────────────────────┐
│          Backend (FastAPI)                    │
│                                               │
│  ┌─────────────────────────────────────────┐ │
│  │  Inbound HTTP Adapter                   │ │
│  │  router.py · schemas.py · error_handlers│ │
│  └──────────────────┬──────────────────────┘ │
│                     │                         │
│  ┌──────────────────▼──────────────────────┐ │
│  │  Application Layer (Use Cases)          │ │
│  │  detect_person.py · detect_prompt.py    │ │
│  └──────────────────┬──────────────────────┘ │
│                     │                         │
│  ┌──────────────────▼──────────────────────┐ │
│  │  Domain Layer                           │ │
│  │  entities.py · ports.py · exceptions.py │ │
│  └──────────────────┬──────────────────────┘ │
│                     │                         │
│  ┌──────────────────▼──────────────────────┐ │
│  │  Outbound Adapters                      │ │
│  │  yolo_detector · siglip_detector        │ │
│  │  clip_detector · image_validator        │ │
│  │  url_image_fetcher                      │ │
│  └──────────────────┬──────────────────────┘ │
│                     │                         │
│  ┌──────────────────▼──────────────────────┐ │
│  │  Infrastructure                         │ │
│  │  config.py · container.py · health.py   │ │
│  │  logging_config.py                      │ │
│  └─────────────────────────────────────────┘ │
└──────────────────────────────────────────────┘
         │ bind-mount (read-only)
┌────────▼─────────┐
│  backend/models/ │
│  yolov8n.onnx    │
│  siglip_*.onnx   │
└──────────────────┘
```

---

## 7. API Contract

### Base URL

```
http://localhost:8000
```

### Endpoints

#### `POST /v1/detect/person`

Detect human presence in an uploaded image.

**Request:** `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | file | Yes | JPEG, PNG, or WebP image ≤ 10 MB |

**Response:** `200 OK`

```json
{
  "contains_person": true,
  "confidence": 0.87,
  "model": "yolov8n",
  "latency_ms": 42.1
}
```

---

#### `POST /v1/detect/person/url`

Detect human presence in an image fetched from a URL.

**Request:** `application/json`

```json
{ "image_url": "https://example.com/photo.jpg" }
```

**Response:** same shape as `/v1/detect/person`

---

#### `POST /v1/detect/prompt`

Match an image against a free-text visual prompt.

**Request:** `multipart/form-data`

| Field | Type | Required | Constraints |
|---|---|---|---|
| `file` | file | Yes | JPEG, PNG, or WebP ≤ 10 MB |
| `prompt` | string | Yes | 1–256 characters |

**Response:** `200 OK`

```json
{
  "matched": true,
  "confidence": 0.73,
  "prompt": "a person wearing a hard hat",
  "model": "siglip-so400m",
  "latency_ms": 95.3
}
```

---

#### `GET /health`

**Response:** `200 OK` (healthy) or `200 OK` with `status: "degraded"`

```json
{
  "status": "healthy",
  "uptime_seconds": 341.2,
  "version": "0.1.0",
  "environment": "development",
  "models": [
    { "name": "yolov8n", "path": "/app/models/yolov8n.onnx", "loaded": true, "file_exists": true, "size_mb": 6.2 },
    { "name": "siglip_vision", "path": "/app/models/siglip_vision.onnx", "loaded": true, "file_exists": true, "size_mb": 348.1 }
  ],
  "memory_mb": 210.3,
  "cpu_percent": 4.2,
  "python_version": "3.11.9",
  "platform": "Linux-6.8.0"
}
```

### Error Responses

All errors follow a consistent envelope:

```json
{
  "error": "Unsupported media type",
  "detail": "image/gif is not supported. Accepted: image/jpeg, image/png, image/webp",
  "code": "UNSUPPORTED_MEDIA_TYPE"
}
```

| HTTP Status | Condition |
|---|---|
| `400` | Malformed request, invalid prompt, unsupported image format |
| `413` | Image exceeds `MAX_IMAGE_BYTES` |
| `422` | Request schema validation failure (Pydantic) |
| `502` | URL fetch failed (network error, non-image content) |
| `503` | Required model not loaded (`ModelNotReadyError`) |

---

## 8. Data Flow

### Person detection (file upload)

```
Client
  │ POST /v1/detect/person  (multipart)
  ▼
HTTP Adapter
  │ reads UploadFile bytes + content-type
  ▼
ImageValidatorPort.validate()
  │ checks MIME type, size, decodability
  │ → raises 400/413 on failure
  ▼
DetectPersonUseCase.execute(image)
  │ pure orchestration, no I/O
  ▼
PersonDetectorPort.detect(image)
  │ YoloDetector: resize → normalize → ONNX session → NMS → threshold
  ▼
PersonDetectionResult
  │ frozen dataclass, validated confidence range
  ▼
HTTP Adapter
  │ maps to PersonDetectionResponse (Pydantic)
  ▼
Client  ← JSON response
```

### Prompt detection (URL input)

```
Client
  │ POST /v1/detect/prompt  (multipart: file + prompt)
  ▼
HTTP Adapter
  ▼
ImageFetcherPort.fetch(url)          ← if URL variant
  │ httpx GET with timeout + size cap
  ▼
ImageValidatorPort.validate()
  ▼
DetectPromptUseCase.execute(image, prompt)
  ▼
PromptableDetectorPort.detect(image, prompt)
  │ SigLIPDetector:
  │   vision branch: resize → normalize → ONNX vision session → embedding
  │   text branch:   tokenize → ONNX text session → embedding
  │   score: sigmoid(vision_emb · text_emb + bias)
  ▼
PromptDetectionResult
  ▼
Client  ← JSON response
```

---

## 9. Configuration

All values are read from environment variables or `backend/.env` at startup. No hot-reload — restart required for changes.

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development` / `staging` / `production` |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `LOG_FORMAT` | `json` | `json` (structured) or `text` (human-readable) |
| `PROMPT_MODEL` | `siglip` | Active prompt model: `siglip` or `clip` |
| `YOLO_MODEL_PATH` | `models/yolov8n.onnx` | Path to YOLOv8n ONNX file |
| `SIGLIP_VISION_MODEL_PATH` | `models/siglip_vision.onnx` | SigLIP vision encoder |
| `SIGLIP_TEXT_MODEL_PATH` | `models/siglip_text.onnx` | SigLIP text encoder |
| `SIGLIP_TOKENIZER_PATH` | `models/siglip_tokenizer.model` | SentencePiece tokenizer |
| `CLIP_VISION_MODEL_PATH` | `models/clip_vision.onnx` | CLIP vision encoder (legacy) |
| `CLIP_TEXT_MODEL_PATH` | `models/clip_text.onnx` | CLIP text encoder (legacy) |
| `CLIP_TOKENIZER_PATH` | `models/clip_tokenizer.json` | HuggingFace tokenizer JSON (legacy) |
| `PERSON_CONFIDENCE_THRESHOLD` | `0.45` | Min YOLO score to declare a person present |
| `PROMPT_CONFIDENCE_THRESHOLD` | `0.025` | Min score to declare a prompt match |
| `YOLO_INPUT_SIZE` | `640` | YOLO input resolution in pixels (640 or 320) |
| `MAX_IMAGE_BYTES` | `10485760` | Upload/fetch size cap (10 MB) |
| `URL_FETCH_TIMEOUT_SECONDS` | `10.0` | HTTP timeout for URL fetches |
| `URL_MAX_REDIRECTS` | `3` | Max HTTP redirects |
| `ONNX_INTRA_OP_THREADS` | `1` | CPU threads per ONNX op |
| `ONNX_INTER_OP_THREADS` | `1` | Parallelism between ONNX ops |
| `PROMPT_MAX_LENGTH` | `256` | Maximum prompt length in characters |

---

## 10. Security Model

iHuman is designed for **local and trusted-network use**. It has no authentication layer. Operators are responsible for network-level access control.

### Input validation

Every request passes through a layered validation pipeline before any ML inference runs:

| Check | What it catches |
|---|---|
| MIME type allowlist | Rejects non-image content types (only `image/jpeg`, `image/png`, `image/webp` accepted) |
| Size cap | Rejects uploads and URL fetches exceeding `MAX_IMAGE_BYTES` before decoding |
| Image decodability | OpenCV decode check catches corrupt, truncated, or disguised files |
| Prompt length limit | Prevents excessively long prompts from being tokenized |
| URL redirect limit | Prevents redirect chains used in SSRF-style attacks |
| URL fetch timeout | Prevents slow-loris or stalling remote servers from holding connections |

### What iHuman does NOT do

- No authentication or API keys
- No rate limiting (add a reverse proxy like Nginx or Traefik if needed)
- No TLS (terminate at the proxy layer in production)

---

## 11. Performance Characteristics

### Inference latency (CPU, Apple M-series or comparable)

| Operation | Typical latency |
|---|---|
| Person detection (YOLOv8n, 640px input) | 30–80 ms |
| Prompt detection (SigLIP SO400M) | 80–200 ms |
| Image validation + decode | 2–10 ms |
| URL fetch (network excluded) | 1–5 ms |

### Memory footprint

| Component | Approximate RSS |
|---|---|
| Service idle (no models loaded) | ~80 MB |
| + YOLOv8n loaded | ~120 MB |
| + SigLIP SO400M loaded | ~550 MB |
| Full stack (both models) | ~650 MB |

### Optimization levers

- **`YOLO_INPUT_SIZE=320`** — halves YOLO compute at some accuracy cost; useful on low-power devices
- **`ONNX_INTRA_OP_THREADS=1`** — keeps inference single-threaded, which is better for mobile/edge CPUs under load
- **Quantized models** — int8-quantized ONNX files can be dropped in as replacements to reduce memory by ~4×
- **CLIP instead of SigLIP** — CLIP ViT-B/32 uses ~590 MB combined but has lower zero-shot accuracy (~63% vs ~87%)

---

## 12. Architecture Decisions

### Hexagonal architecture (Ports & Adapters)

The codebase is organized in four strict layers with inward-only dependencies:

```
domain ← application ← adapters ← infrastructure
```

The **domain layer** (`entities.py`, `ports.py`, `exceptions.py`) has zero imports from FastAPI, ONNX Runtime, OpenCV, or any infrastructure. This makes use cases unit-testable with fake adapters and ensures the core logic is never contaminated by framework concerns.

**Port interfaces** are defined as `typing.Protocol` (structural subtyping). Adapters satisfy the contract without importing from the domain — making it trivial to add new model backends.

### Why ONNX Runtime

- Single inference engine for all models regardless of original framework (PyTorch, TensorFlow, JAX)
- Ships as a pip package with no heavy ML framework dependencies at runtime
- Supports CPU, CUDA, CoreML, and DirectML execution providers — one codebase, many targets
- Models are static files; the service never downloads weights at runtime

### Why SigLIP over CLIP

SigLIP SO400M achieves ~87% zero-shot accuracy on common vision benchmarks vs CLIP ViT-B/32's ~63%, while using a sigmoid loss formulation that produces better-calibrated confidence scores for single-image queries (no contrastive batch needed). CLIP remains available as a `PROMPT_MODEL=clip` fallback.

### Why FastAPI

- Async-first, Pydantic v2 for zero-boilerplate validation
- Automatic OpenAPI/Swagger documentation at `/docs`
- Lifespan context manager for clean startup/shutdown of ONNX sessions
- Exception handlers map domain exceptions to HTTP error codes without leaking internals

---

## 13. Extensibility

The port interface design makes adding new capabilities low-risk:

### Swap in a new person detector

1. Create a new file in `src/adapters/outbound/` implementing `PersonDetectorPort`
2. Register it in `src/infrastructure/container.py`
3. No other files need to change

Candidates: YOLOv9-tiny, RT-DETR nano, MobileNet SSD, NanoOWL.

### Swap in a new prompt model

1. Create a new adapter implementing `PromptableDetectorPort`
2. Add a new `PROMPT_MODEL` value and wire it in the container

Candidates: MobileCLIP, Florence-tiny, YOLO-World, NanoOWL, LLaVA-tiny.

### Add a new API endpoint

1. Add a route in `src/adapters/inbound/http/router.py`
2. Add request/response schemas to `schemas.py`
3. Add a new use case in `src/application/` if business logic is non-trivial

### Add a new input source

Implement `ImageFetcherPort` for S3 keys, base64 payloads, gRPC streams, etc.

---

## 14. Known Limitations

| Limitation | Detail |
|---|---|
| **Single image per request** | No batch endpoint; each request processes exactly one image |
| **No streaming** | Responses are returned once inference completes, not streamed |
| **Model cold start** | First request after startup includes ONNX session initialization (~0.5–2 s); subsequent requests are fast |
| **SigLIP accuracy on edge cases** | Confidence scores are well-calibrated for common prompts; unusual or ambiguous prompts may need threshold tuning |
| **No GPU acceleration by default** | ONNX CPU provider is used; CoreML / CUDA providers require additional configuration |
| **No authentication** | The service trusts all callers on the network; place behind a firewall or reverse proxy in non-local deployments |
| **Frontend is a dev server** | The `frontend` Docker container runs `vite dev`, not a production build; suitable for local use, not public deployment |
