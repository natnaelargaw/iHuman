# iHuman — Design Specification

**Document type:** Technical Design Specification  
**Version:** 0.1.0  
**Last updated:** May 2026  
**Status:** Current

---

## Table of Contents

1. [Purpose and Scope](#1-purpose-and-scope)
2. [System Overview](#2-system-overview)
3. [Architecture](#3-architecture)
4. [Backend Design](#4-backend-design)
   - 4.1 [Domain Layer](#41-domain-layer)
   - 4.2 [Application Layer](#42-application-layer)
   - 4.3 [Inbound Adapter — HTTP](#43-inbound-adapter--http)
   - 4.4 [Outbound Adapters — Inference](#44-outbound-adapters--inference)
   - 4.5 [Outbound Adapters — Image I/O](#45-outbound-adapters--image-io)
   - 4.6 [Infrastructure](#46-infrastructure)
5. [Frontend Design](#5-frontend-design)
6. [Inference Pipeline Design](#6-inference-pipeline-design)
   - 6.1 [YOLOv8n Person Detector](#61-yolov8n-person-detector)
   - 6.2 [SigLIP Prompt Detector](#62-siglip-prompt-detector)
   - 6.3 [CLIP Prompt Detector (legacy)](#63-clip-prompt-detector-legacy)
7. [Data Model](#7-data-model)
8. [API Specification](#8-api-specification)
9. [Error Handling Design](#9-error-handling-design)
10. [Concurrency Model](#10-concurrency-model)
11. [Dependency Injection](#11-dependency-injection)
12. [Security Design](#12-security-design)
13. [Deployment Design](#13-deployment-design)
14. [Testing Strategy](#14-testing-strategy)

---

## 1. Purpose and Scope

This document specifies the technical design of the iHuman Local Human Presence Detection Service. It describes how the system is structured, why each design decision was made, how components interact, and what contracts exist between layers.

**Audience:** engineers building on, maintaining, or extending this service.

**In scope:**
- Backend architecture and all component designs
- Frontend architecture and component interactions
- Inference pipeline internals (preprocessing, model invocation, postprocessing)
- API contract and error handling
- Deployment topology (Docker Compose)

**Out of scope:**
- Model training and fine-tuning
- Video/stream processing
- Authentication and multi-tenancy

---

## 2. System Overview

iHuman is a two-service application:

| Service | Technology | Port | Purpose |
|---|---|---|---|
| **Backend** | Python 3.11 + FastAPI + ONNX Runtime | `8000` | HTTP inference API |
| **Frontend** | React 19 + TypeScript + Vite + Tailwind CSS | `5173` | Browser-based chat UI |

The backend performs all image analysis locally using ONNX Runtime on CPU. The frontend communicates with the backend exclusively through the HTTP API. In Docker, the frontend proxy routes `/v1` and `/health` through to `http://api:8000`.

```
User's browser
    │ http://localhost:5173
    ▼
Frontend (Vite dev server, port 5173)
    │ proxy /v1/* and /health → http://api:8000
    ▼
Backend (uvicorn + FastAPI, port 8000)
    │ ONNX Runtime CPU inference
    ▼
Model files (bind-mounted from host at /app/models/)
```

---

## 3. Architecture

The backend follows **Hexagonal Architecture** (also called Ports & Adapters). Dependencies always point inward:

```
┌──────────────────────────────────────────────────────┐
│  Infrastructure (config, DI container, logging)       │
│  ┌────────────────────────────────────────────────┐  │
│  │  Adapters (inbound HTTP, outbound ONNX/fetch)  │  │
│  │  ┌──────────────────────────────────────────┐  │  │
│  │  │  Application (use cases, orchestration)  │  │  │
│  │  │  ┌────────────────────────────────────┐  │  │  │
│  │  │  │  Domain (entities, ports, errors)  │  │  │  │
│  │  │  └────────────────────────────────────┘  │  │  │
│  │  └──────────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────┘
```

**Dependency rule:** inner layers have zero imports from outer layers. The domain layer is pure Python with no framework dependencies. This makes use cases unit-testable with in-memory fakes.

### Why hexagonal architecture?

- ML backends (YOLO, SigLIP, CLIP) are behind port interfaces — swapping models requires no changes to the domain or application layers
- Use cases are testable without spinning up ONNX sessions or an HTTP server
- FastAPI is treated as a delivery mechanism, not a core dependency

---

## 4. Backend Design

### File structure

```
backend/
├── main.py                              # App factory and lifespan
├── src/
│   ├── domain/
│   │   ├── entities.py                  # Core value objects
│   │   ├── ports.py                     # Outbound port protocols
│   │   └── exceptions.py               # Domain exception hierarchy
│   ├── application/
│   │   ├── detect_person.py             # DetectPersonUseCase
│   │   └── detect_prompt.py             # DetectByPromptUseCase
│   ├── adapters/
│   │   ├── inbound/http/
│   │   │   ├── router.py                # FastAPI routes
│   │   │   ├── schemas.py               # Pydantic request/response models
│   │   │   └── error_handlers.py        # Domain exception → HTTP mapping
│   │   └── outbound/
│   │       ├── yolo_detector.py         # YOLOv8n person detector
│   │       ├── siglip_detector.py       # SigLIP SO400M prompt detector
│   │       ├── clip_detector.py         # CLIP ViT-B/32 prompt detector (legacy)
│   │       ├── image_validator.py       # OpenCV-based image validator
│   │       └── url_image_fetcher.py     # httpx URL fetcher
│   └── infrastructure/
│       ├── config.py                    # Pydantic-settings config
│       ├── container.py                 # DI container (lru_cache singletons)
│       ├── health.py                    # Health report builder
│       └── logging_config.py           # structlog setup
└── models/                              # ONNX weight files (bind-mounted)
```

---

### 4.1 Domain Layer

**Location:** `src/domain/`

The domain layer contains only pure Python — no framework, no ML library, no I/O.

#### Entities (`entities.py`)

Immutable frozen dataclasses representing core value objects.

| Entity | Fields | Purpose |
|---|---|---|
| `ImageData` | `content: bytes`, `media_type: str`, `size_bytes: int` | Validated, type-checked image payload passed between layers |
| `PersonDetectionResult` | `contains_person: bool`, `confidence: float`, `model: str`, `latency_ms: float` | Result of a YOLO inference pass |
| `PromptDetectionResult` | `matched: bool`, `confidence: float`, `prompt: str`, `model: str`, `latency_ms: float` | Result of a vision-language inference pass |

All numeric fields are validated in `__post_init__`. `confidence` must be `[0.0, 1.0]`. `latency_ms` must be non-negative.

#### Ports (`ports.py`)

Outbound contracts defined as `typing.Protocol` (structural subtyping — adapters do not need to import from the domain to satisfy the contract).

| Protocol | Method | Purpose |
|---|---|---|
| `PersonDetectorPort` | `detect(image: ImageData) → PersonDetectionResult` | Run person presence inference |
| `PromptableDetectorPort` | `detect(image: ImageData, prompt: str) → PromptDetectionResult` | Run open-vocabulary inference |
| `ImageFetcherPort` | `fetch(url: str) → ImageData` | Download image from remote URL |
| `ImageValidatorPort` | `validate(content: bytes, media_type: str) → ImageData` | Validate and wrap raw bytes |

Each protocol also declares a `model_name: str` property for observability.

#### Exceptions (`exceptions.py`)

All exceptions inherit from `DomainError`. They propagate outward and are caught by HTTP error handlers.

```
DomainError
├── ImageValidationError
│   ├── UnsupportedMediaTypeError   → HTTP 415
│   ├── ImageTooLargeError          → HTTP 413
│   └── ImageDecodeError            → HTTP 422
├── ImageFetchError                 → HTTP 502
├── ModelNotReadyError              → HTTP 503
└── InferenceError                  → HTTP 500
```

---

### 4.2 Application Layer

**Location:** `src/application/`

Use cases are pure orchestration. They know about domain types and ports but nothing about HTTP or ONNX. They are implemented as frozen dataclasses to make their collaborators explicit and their state immutable.

#### `DetectPersonUseCase`

```
Collaborators (injected):
  - PersonDetectorPort
  - ImageValidatorPort
  - ImageFetcherPort

Methods:
  - from_upload(content: bytes, media_type: str) → PersonDetectionResult
  - from_url(url: str) → PersonDetectionResult
```

**Flow for `from_upload`:**
1. `image_validator.validate(content, media_type)` → `ImageData` (or raise domain error)
2. `detector.detect(image)` → `PersonDetectionResult`
3. Return result

**Flow for `from_url`:**
1. `image_fetcher.fetch(url)` → `ImageData`
2. `detector.detect(image)` → `PersonDetectionResult`
3. Return result

Both methods run CPU-bound operations via `asyncio.get_running_loop().run_in_executor(None, ...)` so they never block the event loop.

#### `DetectByPromptUseCase`

```
Collaborators (injected):
  - PromptableDetectorPort
  - ImageValidatorPort
  - ImageFetcherPort (optional)

Config:
  - max_prompt_length: int = 256

Methods:
  - execute(content: bytes, media_type: str, prompt: str) → PromptDetectionResult
  - from_url(url: str, prompt: str) → PromptDetectionResult
```

**Prompt validation** is the responsibility of this use case, not the adapter or the HTTP layer:
- Strip whitespace
- Reject empty strings
- Reject strings longer than `max_prompt_length`

---

### 4.3 Inbound Adapter — HTTP

**Location:** `src/adapters/inbound/http/`

The HTTP adapter is the thinnest possible layer: parse, delegate, translate.

#### Router (`router.py`)

| Method | Path | Handler | Use case |
|---|---|---|---|
| `POST` | `/v1/detect/person` | `detect_person_upload` | `DetectPersonUseCase.from_upload` |
| `POST` | `/v1/detect/person/url` | `detect_person_url` | `DetectPersonUseCase.from_url` |
| `POST` | `/v1/detect/prompt` | `detect_by_prompt` | `DetectByPromptUseCase.execute` |
| `POST` | `/v1/detect/prompt/url` | `detect_by_prompt_url` | `DetectByPromptUseCase.from_url` |
| `GET` | `/health` | `health_check` | `build_health_report` |

All handlers are `async def` and use FastAPI's `Depends()` for use case injection. CPU-bound work is always pushed to a thread pool by the use case layer — the router itself never blocks.

#### Schemas (`schemas.py`)

Pydantic v2 models for all request and response boundaries. These are the only Pydantic models in the entire codebase — domain entities are plain dataclasses.

**Request:**
- `ImageURLRequest` — `image_url: HttpUrl`
- `ImageURLPromptRequest` — `image_url: HttpUrl`, `prompt: str`
- `PromptDetectRequest` — `prompt: str` (with strip validator)

**Response:**
- `PersonDetectionResponse` — `contains_person`, `confidence`, `model`, `latency_ms`
- `PromptDetectionResponse` — `matched`, `confidence`, `prompt`, `model`, `latency_ms`
- `HealthResponse` — full service status including per-model availability
- `ErrorResponse` — `error: str`, `detail: str | None`, `code: str | None`

#### Error handlers (`error_handlers.py`)

A registry maps each domain exception type to a FastAPI exception handler function. Registered at app startup via `EXCEPTION_HANDLERS` dict. Each handler returns a consistent `ErrorResponse` JSON body.

```python
EXCEPTION_HANDLERS = {
    UnsupportedMediaTypeError: handle_unsupported_media_type,  # → 415
    ImageTooLargeError:        handle_image_too_large,         # → 413
    ImageDecodeError:          handle_image_decode_error,      # → 422
    ImageValidationError:      handle_image_validation_error,  # → 422
    ImageFetchError:           handle_image_fetch_error,       # → 502
    ModelNotReadyError:        handle_model_not_ready,         # → 503
    InferenceError:            handle_inference_error,         # → 500
    ValueError:                handle_value_error,             # → 422
    Exception:                 handle_unhandled_exception,     # → 500
}
```

---

### 4.4 Outbound Adapters — Inference

#### `YOLOPersonDetector` (yolo_detector.py)

Implements `PersonDetectorPort`. See [Section 6.1](#61-yolov8n-person-detector) for full inference pipeline detail.

**Key design choices:**
- Single `ort.InferenceSession` shared across all requests (ONNX Runtime sessions are thread-safe)
- Double-checked locking (`threading.Lock`) for lazy initialisation
- `ModelNotReadyError` raised at first detect call if model file is missing, not at startup — this prevents the service from refusing to boot when optional models are absent

#### `SigLIPONNXDetector` (siglip_detector.py)

Implements `PromptableDetectorPort`. See [Section 6.2](#62-siglip-prompt-detector) for full pipeline detail.

**Key design choices:**
- Maintains two separate ONNX sessions (vision encoder, text encoder)
- Text head projection weights stored as `.npy` sidecar files next to the model, loaded once at session init
- SentencePiece tokenizer (`sentencepiece` package) loaded lazily alongside sessions
- Uses SigLIP's sigmoid scoring formula: `sigmoid(cos_sim × scale + bias)` for well-calibrated binary probabilities

#### `CLIPONNXDetector` (clip_detector.py)

Legacy fallback implementing `PromptableDetectorPort`. Activated via `PROMPT_MODEL=clip`.

**Differences from SigLIP:**
- 224×224 input (vs 384×384), ImageNet normalization (vs mean/std=0.5)
- HuggingFace tokenizers JSON (BPE) vs SentencePiece
- Cosine similarity normalized to `[0, 1]` via `(cos + 1) / 2` (no sigmoid scoring)
- 512-dim embeddings (vs 1152-dim for SigLIP)

#### `FallbackPromptableDetector`

Returned by the container when model files are absent. Always returns `matched: false`, `confidence: 0.0`, `model: "none"`. Allows the service to start and serve person detection requests even when the larger prompt model files have not been downloaded.

---

### 4.5 Outbound Adapters — Image I/O

#### `OpenCVImageValidator` (image_validator.py)

Implements `ImageValidatorPort`.

**Validation pipeline (in order):**
1. Check `media_type` against allowlist: `{"image/jpeg", "image/png", "image/webp"}`  
   → `UnsupportedMediaTypeError` on failure
2. Check `len(content) <= max_bytes`  
   → `ImageTooLargeError` on failure
3. `np.frombuffer` + `cv2.imdecode` — attempt actual decode  
   → `ImageDecodeError` if OpenCV returns `None`

Returns an `ImageData` value object on success.

#### `HTTPImageFetcher` (url_image_fetcher.py)

Implements `ImageFetcherPort`. Uses `httpx` (synchronous client, run off event loop by use case).

**Fetch pipeline:**
1. `GET url` with `timeout=timeout_seconds`, `max_redirects=max_redirects`
2. Check response `Content-Type` header starts with `image/`
3. Check `Content-Length` header (if present) against `max_bytes`
4. Read body, check `len(body) <= max_bytes`
5. Derive `media_type` from content-type header
6. Return `ImageData`

Raises `ImageFetchError` on network failure, non-image content-type, or size violations.

---

### 4.6 Infrastructure

#### `config.py` — Settings

`pydantic_settings.BaseSettings` reads all settings from environment variables or `.env` file at startup. All values are type-validated before the service binds to any port. Exposed as a cached singleton via `@lru_cache get_settings()`.

Field validators enforce:
- `prompt_model` must be `"siglip"` or `"clip"`
- `log_level` must be one of `{DEBUG, INFO, WARNING, ERROR, CRITICAL}`
- `log_format` must be `"json"` or `"text"`

#### `container.py` — DI Container

Provides `@lru_cache` singleton factory functions for every port implementation. These are lazy — sessions are not created until the first request.

```
get_person_detector()       → YOLOPersonDetector (singleton)
get_promptable_detector()   → SigLIPONNXDetector | CLIPONNXDetector | Fallback (singleton)
get_image_validator()       → OpenCVImageValidator (singleton)
get_image_fetcher()         → HTTPImageFetcher (singleton)
get_detect_person_use_case()   → DetectPersonUseCase (new per request)
get_detect_prompt_use_case()   → DetectByPromptUseCase (new per request)
```

Use case factories are not cached (per-request instances) but their collaborator singletons are. FastAPI's `Depends()` calls these factories per request.

Tests override port implementations via `app.dependency_overrides`.

#### `health.py` — Health Report

Builds a `HealthReport` by inspecting:
- Each configured model path: `path.exists()` + `path.stat().st_size`
- Whether the model's ONNX session has been initialised (`loaded` flag)
- `psutil.Process().memory_info().rss` for memory usage
- `psutil.cpu_percent()` for CPU
- `time.monotonic()` minus startup time for uptime

Status is `"healthy"` if all required model files exist and are loaded, `"degraded"` if some optional models are missing.

#### `logging_config.py` — Structured Logging

Configures `structlog` with two output modes:
- `LOG_FORMAT=json` (default): JSON lines, suitable for log aggregators (Loki, CloudWatch, Datadog)
- `LOG_FORMAT=text`: Human-readable key=value output for local development

All log calls in the service use `logger.info("event name", extra={"key": "value"})` — never f-strings in log messages. This ensures consistent structured fields across all events.

---

## 5. Frontend Design

### Technology

| Concern | Choice |
|---|---|
| UI library | React 19 |
| Language | TypeScript |
| Build tool | Vite 8 |
| Styling | Tailwind CSS v4 |
| API proxy | Vite dev server (`/v1`, `/health` → `API_TARGET`) |

### Component tree

```
App
├── Sidebar                    # New chat button, branding
├── WelcomeScreen              # Shown when messages[] is empty
│   └── Suggestion chips       # Quick-action example prompts
├── main (message list)
│   └── ChatMessage[]          # One per message
│       ├── user-image kind    # Shows image thumbnail + optional prompt text
│       ├── loading kind       # Animated spinner
│       ├── result-human kind  # Person detection result card + ConfidenceBar
│       ├── result-prompt kind # Prompt detection result card + ConfidenceBar
│       └── error kind         # Error message bubble
└── InputBar
    ├── Image attachment (file upload or URL input)
    ├── Text prompt input
    ├── Detect Human button
    └── Send button (prompt mode)
```

### State model (`App.tsx`)

```typescript
messages: ChatMessage[]   // append-only conversation thread
```

Each `ChatMessage` has a discriminated `kind` field:

| kind | Meaning |
|---|---|
| `user-image` | User submitted an image (+ optional prompt) |
| `loading` | Inference is in progress |
| `result-human` | Person detection result received |
| `result-prompt` | Prompt detection result received |
| `error` | API call failed |

The two-phase pattern (push `loading` → replace with result) gives instant feedback without extra state:

```
push({ kind: 'user-image', ... })
const loadId = push({ kind: 'loading' })
try {
  const result = await api.detectPerson(...)
  replace(loadId, { kind: 'result-human', humanResult: result })
} catch {
  replace(loadId, { kind: 'error', errorText: ... })
}
```

### API client (`api.ts`)

Thin fetch wrappers for each backend endpoint. Automatically selects the right endpoint variant (file upload vs URL):

- `detectPerson(file?, url?)` → `POST /v1/detect/person` or `/v1/detect/person/url`
- `detectPrompt(prompt, file?, url?)` → `POST /v1/detect/prompt` or `/v1/detect/prompt/url`

Errors are extracted from the backend's `ErrorResponse` envelope (`detail ?? error ?? "HTTP {status}"`).

### Proxy configuration (`vite.config.ts`)

The Vite dev server proxies two path prefixes to the backend:

```typescript
const apiTarget = process.env.API_TARGET ?? 'http://localhost:8000'

proxy: {
  '/v1':    { target: apiTarget, changeOrigin: true },
  '/health': { target: apiTarget, changeOrigin: true },
}
```

`API_TARGET` is injected by Docker Compose as `http://api:8000`, allowing the same frontend image to work both in Docker (service-name routing) and in local development (`localhost:8000`).

---

## 6. Inference Pipeline Design

### 6.1 YOLOv8n Person Detector

**Model:** YOLOv8n exported to ONNX via Ultralytics  
**Input tensor:** `float32[1, 3, H, W]` — RGB, normalized to `[0, 1]`  
**Output tensor:** `float32[1, 84, N]` — 4 bbox params + 80 COCO class scores per anchor  
**Person class:** COCO class index 0

#### Preprocessing pipeline

```
bytes
  → np.frombuffer(dtype=uint8)
  → cv2.imdecode(IMREAD_COLOR)           # BGR uint8 HxWx3
  → letterbox(target=input_size)         # aspect-ratio preserving resize + grey pad
  → cv2.cvtColor(BGR→RGB)
  → .transpose(2,0,1)                    # HWC → CHW
  → .astype(float32) / 255.0            # normalize to [0, 1]
  → [np.newaxis]                         # add batch dim → (1, 3, H, W)
```

**Letterbox** — pads with grey (114) rather than stretching — is critical for preserving detection accuracy on non-square images. It is implemented as a single allocation (`np.full` canvas).

#### Postprocessing pipeline

```
output[0]: (1, 84, N)  (or (1, N, 84) for YOLOv9)
  → strip batch dim → (84, N)
  → transpose to (N, 84) if needed (format normalisation)
  → person_scores = preds[:, 4 + 0]     # class 0 = person
  → max_confidence = np.max(person_scores)
  → contains_person = max_confidence >= threshold
```

Note: no NMS (non-maximum suppression) is needed because we only care about the maximum confidence score across all detections, not bounding box locations.

#### Session options

```python
opts.execution_mode = ORT_SEQUENTIAL
opts.graph_optimization_level = ORT_ENABLE_ALL
opts.enable_mem_pattern = True
opts.intra_op_num_threads = config (default 1)
opts.inter_op_num_threads = config (default 1)
providers = ["CPUExecutionProvider"]
```

Single-threaded by default to match mobile/edge CPU constraints. `ORT_ENABLE_ALL` triggers operator fusion and constant folding at session load time.

---

### 6.2 SigLIP Prompt Detector

**Model:** Google SigLIP SO400M-patch14-384 exported to ONNX  
**Vision input:** `float32[1, 3, 384, 384]`  
**Text input:** `int64[1, 64]` (input_ids) + `int64[1, 64]` (attention_mask)  
**Embedding dimension:** 1152  
**Context length:** 64 tokens  
**Tokenizer:** SentencePiece unigram

#### Why SigLIP over CLIP

| Property | SigLIP SO400M | CLIP ViT-B/32 |
|---|---|---|
| Loss function | Sigmoid (per-pair binary) | Softmax (contrastive batch) |
| Zero-shot ImageNet accuracy | ~87% | ~63% |
| Input resolution | 384×384 | 224×224 |
| Embedding dim | 1152 | 512 |
| Confidence calibration | True binary probability via sigmoid | Cosine similarity mapped to [0,1] |
| Context length | 64 tokens | 77 tokens |
| Prompt template required | No | Recommended ("a photo of a …") |

SigLIP's sigmoid loss means each `(image, text)` pair is scored independently — the confidence value is a genuine binary matching probability, not a softmax-normalized contrastive score. This makes threshold selection more intuitive.

#### Vision preprocessing pipeline

```
bytes
  → cv2.imdecode(IMREAD_COLOR)           # BGR uint8
  → cv2.resize((384, 384), INTER_CUBIC)  # direct resize, no aspect-ratio preservation
                                          # (matches SiglipImageProcessor behaviour)
  → cvtColor(BGR→RGB).astype(float32)/255.0
  → normalize: (pixel - 0.5) / 0.5
  → .transpose(2,0,1)[np.newaxis]        # → (1, 3, 384, 384)
```

Note: SigLIP uses direct resize to 384×384, not letterbox. This is intentional — the model was trained this way.

#### Text pipeline

```
prompt: str
  → SentencePiece.EncodeAsIds(prompt)    # unigram subword tokenization
  → truncate to ctx_len=64
  → pad remaining slots with EOS (id=1)  # NOT a [PAD] token — SigLIP uses EOS as padding
  → attention_mask = all-ones (1×64)    # no masking — model attends to all positions
  → input_ids: int64[1, 64]
```

**Important:** SigLIP pools at the **last sequence position** (index `-1`), not at the first EOS token. This is the `SiglipTextModel`'s intended pooling strategy.

#### Text head projection

The ONNX text model outputs the last hidden state. A linear projection head (`W: [1152, 1152]`, `b: [1152]`) is applied after pooling:

```
last_hidden[:, -1, :]     # extract last-position hidden state → (1, 1152)
@ W.T + b                 # linear projection (loaded from .npy sidecar files)
→ text_embedding (1, 1152)
```

The head weights are stored as `siglip_text_head_weight.npy` and `siglip_text_head_bias.npy` next to the text ONNX file.

#### Confidence scoring

```
cos_sim = dot(img_emb, txt_emb) / (||img_emb|| × ||txt_emb||)

logit = cos_sim × exp(4.7215) + (−16.547)
      = cos_sim × 112.33 − 16.547

confidence = sigmoid(logit) = 1 / (1 + exp(−logit))
```

Scale (`112.33`) and bias (`-16.547`) are the `logit_scale` and `logit_bias` parameters from the `google/siglip-so400m-patch14-384` checkpoint. Using these parameters produces sigmoid outputs that match the model's training distribution: correct matches typically score `0.03–0.10`, non-matches `0.000–0.005`.

---

### 6.3 CLIP Prompt Detector (legacy)

**Model:** CLIP ViT-B/32 exported to ONNX  
**Vision input:** `float32[1, 3, 224, 224]`, ImageNet normalization  
**Embedding dim:** 512  
**Tokenizer:** HuggingFace tokenizers JSON (BPE)

**Confidence scoring:**

```
cos_sim = dot(img_emb, txt_emb) / (||img_emb|| × ||txt_emb||)
confidence = (cos_sim + 1) / 2    # map [-1, 1] → [0, 1]
```

Threshold for CLIP: `0.25` (vs `0.025` for SigLIP) because CLIP's confidence is cosine-based, not sigmoid-calibrated.

---

## 7. Data Model

### Domain entities

```python
@dataclass(frozen=True)
class ImageData:
    content: bytes       # raw validated image bytes
    media_type: str      # MIME type, e.g. "image/jpeg"
    size_bytes: int      # computed from len(content)

@dataclass(frozen=True)
class PersonDetectionResult:
    contains_person: bool
    confidence: float    # [0.0, 1.0], YOLO class score
    model: str           # e.g. "yolo-onnx-person-detector"
    latency_ms: float    # end-to-end inference time

@dataclass(frozen=True)
class PromptDetectionResult:
    matched: bool
    confidence: float    # [0.0, 1.0], sigmoid or cosine-mapped
    prompt: str          # original prompt text
    model: str           # e.g. "siglip-so400m-patch14-384"
    latency_ms: float
```

### Frontend types

```typescript
interface PersonDetectionResult {
  contains_person: boolean
  confidence: number
  model: string
  latency_ms: number
}

interface PromptDetectionResult {
  matched: boolean
  confidence: number
  prompt: string
  model: string
  latency_ms: number
}

type MessageKind = 'user-image' | 'result-human' | 'result-prompt' | 'loading' | 'error'

interface ChatMessage {
  id: string
  kind: MessageKind
  imagePreview?: string        // object URL for thumbnail display
  imageFile?: File
  imageUrl?: string
  prompt?: string
  humanResult?: PersonDetectionResult
  promptResult?: PromptDetectionResult
  errorText?: string
  timestamp: Date
}
```

---

## 8. API Specification

### Base URL: `http://localhost:8000`

---

#### `POST /v1/detect/person`

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Constraints |
|---|---|---|---|
| `file` | file | Yes | JPEG/PNG/WebP, ≤ `MAX_IMAGE_BYTES` |

**Response 200:**
```json
{
  "contains_person": true,
  "confidence": 0.8712,
  "model": "yolo-onnx-person-detector",
  "latency_ms": 42.1
}
```

---

#### `POST /v1/detect/person/url`

**Content-Type:** `application/json`

```json
{ "image_url": "https://example.com/photo.jpg" }
```

**Response 200:** same shape as above.

---

#### `POST /v1/detect/prompt`

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Constraints |
|---|---|---|---|
| `file` | file | Yes | JPEG/PNG/WebP, ≤ `MAX_IMAGE_BYTES` |
| `prompt` | string | Yes | 1–256 chars, stripped |

**Response 200:**
```json
{
  "matched": true,
  "confidence": 0.0731,
  "prompt": "a person wearing a hard hat",
  "model": "siglip-so400m-patch14-384",
  "latency_ms": 118.4
}
```

---

#### `POST /v1/detect/prompt/url`

**Content-Type:** `application/json`

```json
{ "image_url": "https://example.com/photo.jpg", "prompt": "a dog" }
```

**Response 200:** same shape as prompt response above.

---

#### `GET /health`

**Response 200:**
```json
{
  "status": "healthy",
  "uptime_seconds": 341.2,
  "version": "0.1.0",
  "environment": "development",
  "models": [
    {
      "name": "yolov8n",
      "path": "/app/models/yolov8n.onnx",
      "loaded": true,
      "file_exists": true,
      "size_mb": 6.2
    },
    {
      "name": "siglip_vision",
      "path": "/app/models/siglip_vision.onnx",
      "loaded": true,
      "file_exists": true,
      "size_mb": 348.1
    }
  ],
  "memory_mb": 210.3,
  "cpu_percent": 4.2,
  "python_version": "3.11.9",
  "platform": "Linux-6.8.0"
}
```

---

### Error envelope (all errors)

```json
{
  "error": "Human-readable error category",
  "detail": "Specific message with context",
  "code": "MACHINE_READABLE_CODE"
}
```

| HTTP | Code | Trigger |
|---|---|---|
| 413 | `IMAGE_TOO_LARGE` | `len(body) > MAX_IMAGE_BYTES` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | MIME type not in allowlist |
| 422 | `IMAGE_DECODE_ERROR` | OpenCV cannot decode the bytes |
| 422 | `VALIDATION_ERROR` | Other image or prompt validation failure |
| 422 | `INVALID_INPUT` | Pydantic or ValueError from use case |
| 502 | `IMAGE_FETCH_ERROR` | Network error or non-image URL response |
| 503 | `MODEL_NOT_READY` | ONNX model file missing or failed to load |
| 500 | `INFERENCE_ERROR` | Unexpected failure during model execution |
| 500 | `INTERNAL_ERROR` | Unhandled exception |

---

## 9. Error Handling Design

Errors originate in two places: the domain (via domain exceptions) and FastAPI (via Pydantic validation). Both are centralized in `error_handlers.py`.

### Principle: exceptions carry no HTTP knowledge

Domain exceptions (`ModelNotReadyError`, `ImageTooLargeError`, etc.) know nothing about HTTP status codes. The mapping from domain exception to HTTP status lives entirely in the error handler layer. This keeps the domain clean and makes it easy to add gRPC or WebSocket transports later.

### Propagation path

```
Adapter (outbound) raises DomainError
    ↓
Use case re-raises (no try/except for domain errors)
    ↓
Router's async handler propagates
    ↓
FastAPI catches via registered exception handlers
    ↓
error_handlers.py maps → ErrorResponse JSON + status code
```

### Logging

- `ModelNotReadyError` is logged at `ERROR` level (operator action required)
- `InferenceError` is logged with full traceback at `ERROR` level
- All other domain errors are not logged — they are expected validation failures, visible in the response

---

## 10. Concurrency Model

The backend runs on a single-process `uvicorn` server. The concurrency model has three tiers:

| Tier | Mechanism | What runs here |
|---|---|---|
| Event loop | `asyncio` | HTTP parsing, request routing, response serialisation |
| Thread pool | `loop.run_in_executor(None, fn)` | Image validation, URL fetching, ONNX inference |
| ONNX session | Shared singleton | Thread-safe per ORT documentation |

All CPU-bound operations (image decode, preprocessing, ONNX run) are explicitly pushed to the default thread pool executor via `run_in_executor`. This ensures the event loop never stalls on a slow inference call.

The ONNX sessions themselves are singletons behind double-checked locks. Multiple concurrent requests share the same session object safely — ONNX Runtime handles internal concurrency.

**Thread count defaults:** `ONNX_INTRA_OP_THREADS=1` and `ONNX_INTER_OP_THREADS=1`. This matches mobile/edge CPU profiles and prevents contention between concurrent requests on machines with limited cores.

---

## 11. Dependency Injection

FastAPI's `Depends()` mechanism is used for all use case injection. The DI chain:

```
HTTP request arrives
  ↓
FastAPI calls Depends(get_detect_person_use_case)
  ↓
get_detect_person_use_case() creates DetectPersonUseCase with:
  - get_person_detector()    → cached singleton
  - get_image_validator()    → cached singleton
  - get_image_fetcher()      → cached singleton
  ↓
Use case passed to handler function
```

**Why not a DI framework?**  
`functools.lru_cache` on factory functions provides singleton semantics with no additional dependency. The container (`container.py`) is a plain module — easy to read, easy to test, no magic.

**Test overrides:**

```python
# In tests:
app.dependency_overrides[get_person_detector] = lambda: FakePersonDetector()
```

`FastAPI.dependency_overrides` replaces any `Depends()` callable during tests without touching production code.

---

## 12. Security Design

### Input validation (layered)

Every request passes three independent validation checks:

```
1. Pydantic schema validation (HTTP layer)
   - URL format, field presence, string length

2. ImageValidatorPort.validate() (adapter)
   - MIME type allowlist
   - Byte size cap
   - Structural decode check (OpenCV)

3. Use case prompt validation (application layer)
   - Non-empty prompt
   - Max length enforcement
```

Each layer is independent. A prompt that passes Pydantic length validation can still be rejected by the use case if its stripped length is 0.

### URL fetch protections

| Protection | Configuration |
|---|---|
| Timeout | `URL_FETCH_TIMEOUT_SECONDS` (default 10 s) |
| Max redirects | `URL_MAX_REDIRECTS` (default 3) |
| Size cap | Same `MAX_IMAGE_BYTES` as uploads |
| Content-type check | Must start with `image/` |

### What is NOT provided

- No authentication or API keys
- No rate limiting (add nginx/traefik upstream)
- No TLS (terminate at reverse proxy in production)
- The service binds to `0.0.0.0` — restrict at the network layer for non-local deployments

---

## 13. Deployment Design

### Docker images

**Backend** — multi-stage build:

| Stage | Base | Contents |
|---|---|---|
| `builder` | `python:3.11-slim` | venv + all pip packages |
| `runtime` | `python:3.11-slim` | copied venv + `src/` + `main.py` |

Model weights are bind-mounted into the runtime stage at `/app/models/` — they are never `COPY`'d into the image. This keeps the image small (~250 MB) regardless of model size.

The container runs as a non-root user (`appuser`, uid 1001).

**Frontend** — single stage:

| Stage | Base | Contents |
|---|---|---|
| runtime | `node:20-alpine` | `npm install` + all source files |

Runs `vite dev --host 0.0.0.0` (dev server, not a production build).

### Docker Compose topology

```yaml
services:
  api:
    image: human-presence-service:local
    ports: ["8000:8000"]
    volumes: ["./backend/models:/app/models:ro"]
    env_file: ./backend/.env

  frontend:
    image: human-presence-frontend:local
    ports: ["5173:5173"]
    environment: ["API_TARGET=http://api:8000"]
    depends_on: [api]
```

Both services share the default Compose network. The frontend reaches the backend at `http://api:8000` (service name DNS). The host accesses:
- Frontend: `http://localhost:5173`
- Backend: `http://localhost:8000`

### Health check

The backend container includes a Docker health check:

```
GET http://localhost:8000/health
Interval: 30 s  |  Timeout: 10 s  |  Retries: 3  |  Start: 15 s
```

---

## 14. Testing Strategy

### Backend

Tests are organized in three layers matching the architecture:

```
tests/
├── unit/
│   ├── domain/           # Entity validation, exception messages
│   ├── application/      # Use cases with fake ports
│   │   └── fakes.py      # FakePersonDetector, FakeImageValidator, etc.
│   └── adapters/         # Image validator, URL fetcher with mocked httpx
└── integration/
    └── test_api.py       # Full HTTP stack with TestClient, overridden DI
```

### Testing principles

**Use fakes, not mocks** — `tests/unit/application/fakes.py` contains simple in-memory implementations of every port protocol. This avoids mock-heavy tests that couple to implementation details.

**Use case tests are pure** — `DetectPersonUseCase` and `DetectByPromptUseCase` tests never touch ONNX, OpenCV, or HTTP. All dependencies are fakes injected at construction time.

**Integration tests use `fastapi.testclient.TestClient`** — full request/response cycle, real validation pipeline, faked ML adapters via `dependency_overrides`.

### Running

```bash
# Unit + integration tests
PYTHONPATH=. pytest

# With coverage
PYTHONPATH=. pytest --cov=src --cov-report=term-missing

# Single layer
PYTHONPATH=. pytest tests/unit/
PYTHONPATH=. pytest tests/integration/
```

### CI

GitHub Actions runs on every push to `main`:
1. `ruff format --check` + `ruff check` — linting and formatting
2. `pytest --cov=src` on Python 3.11 and 3.12
3. `docker build` — verifies the multi-stage image builds cleanly
