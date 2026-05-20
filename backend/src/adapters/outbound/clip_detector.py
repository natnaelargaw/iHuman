"""CLIP ONNX promptable detector.

Implements PromptableDetectorPort using separate vision and text ONNX encoders.
Compatible with:
  - openai/clip-vit-base-patch32 exported to ONNX (full or INT8-quantized)
  - Xenova/clip-vit-base-patch32 pre-exported quantized ONNX (recommended)
  - Apple MobileCLIP-S0 / S1 exported to ONNX
  - Any encoder pair that outputs L2-normalised embeddings

Model files expected (configure via settings):
  clip_vision.onnx   — vision encoder: float32[1,3,224,224] → float32[1,D]
  clip_text.onnx     — text encoder:   int64[1,77] + int64[1,77] → float32[1,D]
  clip_tokenizer.json — HuggingFace tokenizers format

Confidence is the cosine similarity mapped to [0, 1]:
  confidence = (cosine_similarity + 1) / 2

For a matched/not-matched decision, a threshold of 0.25 works well for
zero-shot tasks; tune per use-case in production.

Image preprocessing uses CLIP's original centre-crop pipeline:
  1. Resize so the shortest side = 224 (preserves aspect ratio)
  2. Centre-crop to 224×224
  3. Normalise with CLIP's training mean/std
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort

from src.domain.entities import ImageData, PromptDetectionResult
from src.domain.exceptions import ImageDecodeError, InferenceError, ModelNotReadyError

logger = logging.getLogger(__name__)

_CLIP_INPUT_SIZE = 224
_CLIP_CONTEXT_LENGTH = 77
# Template proven to improve zero-shot accuracy vs bare labels
_PROMPT_TEMPLATE = "a photo of {}"


class CLIPONNXDetector:
    """Open-vocabulary detector built on a CLIP-style ONNX model pair.

    Lazy-initialises both sessions and the tokenizer on first use so the
    service cold-start is unaffected when CLIP models are not mounted.
    """

    _MODEL_NAME = "clip-onnx"

    def __init__(
        self,
        vision_model_path: str | Path,
        text_model_path: str | Path,
        tokenizer_path: str | Path,
        confidence_threshold: float = 0.25,
        intra_op_threads: int = 1,
        inter_op_threads: int = 1,
    ) -> None:
        self._vision_path = Path(vision_model_path)
        self._text_path = Path(text_model_path)
        self._tokenizer_path = Path(tokenizer_path)
        self._confidence_threshold = confidence_threshold
        self._intra_op_threads = intra_op_threads
        self._inter_op_threads = inter_op_threads

        self._vision_session: ort.InferenceSession | None = None
        self._text_session: ort.InferenceSession | None = None
        self._tokenizer = None
        self._init_lock = Lock()

    # ── Port contract ─────────────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        return self._MODEL_NAME

    def detect(self, image: ImageData, prompt: str) -> PromptDetectionResult:
        vision_sess, text_sess, tokenizer = self._get_sessions()
        t0 = time.perf_counter()

        try:
            img_tensor = self._preprocess_image(image.content)
            # Apply CLIP prompt template so embeddings match training distribution
            templated = _PROMPT_TEMPLATE.format(prompt)
            input_ids, attention_mask = self._tokenize(tokenizer, templated)

            vision_input_name = vision_sess.get_inputs()[0].name
            img_embedding = vision_sess.run(None, {vision_input_name: img_tensor})[0]

            txt_embedding = self._run_text_encoder(text_sess, input_ids, attention_mask)

            similarity = self._cosine_similarity(img_embedding[0], txt_embedding[0])
            # Map cosine similarity [-1, 1] → confidence [0, 1]
            confidence = float(np.clip((similarity + 1.0) / 2.0, 0.0, 1.0))

        except (ImageDecodeError, ModelNotReadyError):
            raise
        except Exception as exc:
            raise InferenceError(f"CLIP inference failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000
        return PromptDetectionResult(
            matched=confidence >= self._confidence_threshold,
            confidence=round(confidence, 4),
            prompt=prompt,
            model=self._MODEL_NAME,
            latency_ms=round(latency_ms, 2),
        )

    # ── Session management ────────────────────────────────────────────────

    def _get_sessions(
        self,
    ) -> tuple[ort.InferenceSession, ort.InferenceSession, object]:
        if self._vision_session is not None:
            return self._vision_session, self._text_session, self._tokenizer  # type: ignore[return-value]
        with self._init_lock:
            if self._vision_session is None:
                self._vision_session, self._text_session, self._tokenizer = (
                    self._load_sessions()
                )
        return self._vision_session, self._text_session, self._tokenizer  # type: ignore[return-value]

    def _load_sessions(
        self,
    ) -> tuple[ort.InferenceSession, ort.InferenceSession, object]:
        for path, label in [
            (self._vision_path, "vision"),
            (self._text_path, "text"),
            (self._tokenizer_path, "tokenizer"),
        ]:
            if not path.exists():
                raise ModelNotReadyError(
                    self._MODEL_NAME,
                    f"{label} file not found at '{path}'",
                )

        try:
            from tokenizers import Tokenizer  # noqa: PLC0415
        except ImportError as exc:
            raise ModelNotReadyError(
                self._MODEL_NAME,
                "tokenizers package is required: pip install tokenizers",
            ) from exc

        vision_session = ort.InferenceSession(
            str(self._vision_path),
            sess_options=self._make_session_options(),
            providers=["CPUExecutionProvider"],
        )
        text_session = ort.InferenceSession(
            str(self._text_path),
            sess_options=self._make_session_options(),
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        tokenizer.enable_padding(length=_CLIP_CONTEXT_LENGTH)
        tokenizer.enable_truncation(max_length=_CLIP_CONTEXT_LENGTH)

        logger.info(
            "CLIP ONNX sessions loaded",
            extra={
                "vision": str(self._vision_path),
                "text": str(self._text_path),
                "text_inputs": [i.name for i in text_session.get_inputs()],
            },
        )
        return vision_session, text_session, tokenizer

    def _make_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._intra_op_threads
        opts.inter_op_num_threads = self._inter_op_threads
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = True
        return opts

    # ── Preprocessing ─────────────────────────────────────────────────────

    @staticmethod
    def _preprocess_image(content: bytes) -> np.ndarray:
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageDecodeError("OpenCV could not decode image bytes")

        # Resize so shortest side = 224 (preserves aspect ratio)
        h, w = img.shape[:2]
        scale = _CLIP_INPUT_SIZE / min(h, w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Centre-crop to 224×224 (matches CLIP training preprocessing)
        y0 = (new_h - _CLIP_INPUT_SIZE) // 2
        x0 = (new_w - _CLIP_INPUT_SIZE) // 2
        img = img[y0 : y0 + _CLIP_INPUT_SIZE, x0 : x0 + _CLIP_INPUT_SIZE]

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        img_norm = (img_rgb - mean) / std

        return img_norm.transpose(2, 0, 1)[np.newaxis]  # (1, 3, 224, 224)

    @staticmethod
    def _tokenize(tokenizer: object, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """Encode prompt → (input_ids, attention_mask), both shaped (1, 77)."""
        encoding = tokenizer.encode(prompt)  # type: ignore[attr-defined]
        # Use int64 — required by most exported CLIP ONNX models
        ids = np.array(encoding.ids, dtype=np.int64)[np.newaxis]           # (1, 77)
        mask = np.array(encoding.attention_mask, dtype=np.int64)[np.newaxis]  # (1, 77)
        return ids, mask

    @staticmethod
    def _run_text_encoder(
        text_sess: ort.InferenceSession,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
    ) -> np.ndarray:
        """Feed all required inputs to the text encoder, regardless of order."""
        input_names = {inp.name for inp in text_sess.get_inputs()}
        feed: dict[str, np.ndarray] = {}

        for inp in text_sess.get_inputs():
            name = inp.name.lower()
            if "attention" in name or "mask" in name:
                feed[inp.name] = attention_mask
            else:
                feed[inp.name] = input_ids

        if not feed:
            # Fallback: positional — first input gets ids
            first = text_sess.get_inputs()[0].name
            feed[first] = input_ids
            if len(input_names) > 1:
                second = text_sess.get_inputs()[1].name
                feed[second] = attention_mask

        return text_sess.run(None, feed)[0]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-9 or norm_b < 1e-9:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


# ── Fallback for when CLIP models are not mounted ─────────────────────────────


class FallbackPromptableDetector:
    """No-op raised when CLIP model files are absent.

    Raises ModelNotReadyError so callers receive a proper 503 response
    rather than a silent matched=False with no indication of degradation.
    """

    _MODEL_NAME = "none"

    @property
    def model_name(self) -> str:
        return self._MODEL_NAME

    def detect(self, image: ImageData, prompt: str) -> PromptDetectionResult:
        raise ModelNotReadyError(
            self._MODEL_NAME,
            "CLIP model files not mounted. Run models/download_models.py and restart "
            "the service. Set CLIP_VISION_MODEL_PATH, CLIP_TEXT_MODEL_PATH, and "
            "CLIP_TOKENIZER_PATH in the environment.",
        )
