"""SigLIP ONNX promptable detector.

Implements PromptableDetectorPort using Google's SigLIP SO400M-patch14-384
model exported to ONNX (INT8-quantized recommended).

SigLIP vs CLIP key differences
---------------------------------
- Loss: sigmoid (independent per pair) instead of softmax → better at binary
  "does this image match this prompt?" questions.
- Input size: 384×384 (vs CLIP's 224×224) → finer spatial detail.
- Normalisation: mean=std=0.5 (vs CLIP's specific ImageNet-derived values).
- Tokeniser: SentencePiece unigram (vs CLIP's BPE). Requires sentencepiece.
- Context length: 64 tokens (vs CLIP's 77).
- No prompt template needed — SigLIP embeddings are calibrated without one.
- Embedding dimension: 1152 (vs CLIP ViT-B/32's 512).
- Zero-shot ImageNet accuracy: ~87% (vs ~63% for CLIP ViT-B/32).

Model files expected (configure via settings):
  siglip_vision.onnx       — vision encoder: float32[1,3,384,384] → float32[1,1152]
  siglip_text.onnx         — text encoder:   int64[1,64] + int64[1,64] → float32[1,1152]
  siglip_tokenizer.model   — SentencePiece unigram model file

Confidence formula (same as CLIP adapter):
  confidence = (cosine_similarity + 1) / 2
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

_SIGLIP_INPUT_SIZE = 384
_SIGLIP_CONTEXT_LENGTH = 64
_SIGLIP_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_SIGLIP_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)
# SigLIP SentencePiece token IDs (from google/siglip-so400m-patch14-384)
_SIGLIP_EOS_ID = 1   # </s> token — used both as sequence terminator and padding fill
# SigLIP sigmoid scoring parameters (from google/siglip-so400m-patch14-384 checkpoint)
# logit = cosine_similarity * exp(logit_scale) + logit_bias
# confidence = sigmoid(logit)  ← SigLIP's actual binary matching probability
_SIGLIP_LOGIT_SCALE = 112.33   # exp(4.7215)
_SIGLIP_LOGIT_BIAS = -16.547


class SigLIPONNXDetector:
    """Open-vocabulary detector powered by SigLIP SO400M-patch14-384.

    Lazy-initialises ONNX sessions and the SentencePiece tokenizer on first
    use so service cold-start is fast and unaffected when models are absent.

    Text pipeline: input_ids → ONNX (last_hidden_state) → EOS extraction →
                   Linear head (W, b stored as .npy) → text embedding.
    """

    _MODEL_NAME = "siglip-so400m-patch14-384"

    def __init__(
        self,
        vision_model_path: str | Path,
        text_model_path: str | Path,
        tokenizer_path: str | Path,
        confidence_threshold: float = 0.025,
        intra_op_threads: int = 1,
        inter_op_threads: int = 1,
    ) -> None:
        self._vision_path = Path(vision_model_path)
        self._text_path = Path(text_model_path)
        self._tokenizer_path = Path(tokenizer_path)
        # Head weight files live next to the text ONNX (same directory)
        self._text_head_w_path = self._text_path.parent / "siglip_text_head_weight.npy"
        self._text_head_b_path = self._text_path.parent / "siglip_text_head_bias.npy"
        self._confidence_threshold = confidence_threshold
        self._intra_op_threads = intra_op_threads
        self._inter_op_threads = inter_op_threads

        self._vision_session: ort.InferenceSession | None = None
        self._text_session: ort.InferenceSession | None = None
        self._sp_model = None  # sentencepiece.SentencePieceProcessor
        self._text_head_w: np.ndarray | None = None  # (1152, 1152)
        self._text_head_b: np.ndarray | None = None  # (1152,)
        self._init_lock = Lock()

    # ── Port contract ─────────────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        return self._MODEL_NAME

    def detect(self, image: ImageData, prompt: str) -> PromptDetectionResult:
        vision_sess, text_sess, sp = self._get_sessions()
        t0 = time.perf_counter()

        try:
            img_tensor = self._preprocess_image(image.content)
            input_ids, attention_mask = self._tokenize(sp, prompt)

            vision_input_name = vision_sess.get_inputs()[0].name
            img_embedding = vision_sess.run(None, {vision_input_name: img_tensor})[0]
            # ONNX exports pooler_output directly → shape (batch, dim).
            # Guard against older exports that may output all hidden states (batch, seq, dim).
            if img_embedding.ndim == 3:
                img_embedding = img_embedding.mean(axis=1)  # global average pool

            txt_embedding = self._run_text_encoder(text_sess, input_ids, attention_mask)
            if txt_embedding.ndim == 3:
                # SigLIP text model pools at the LAST position (index -1), not at the
                # EOS token argmax. The sequence is padded to ctx_len with EOS (id=1)
                # and the final position's hidden state is the sequence summary.
                txt_embedding = txt_embedding[:, -1, :]  # (1, 1152)
                # Apply text_model.head (Linear 1152→1152) saved as .npy sidecar.
                if self._text_head_w is not None:
                    txt_embedding = txt_embedding @ self._text_head_w.T + self._text_head_b

            similarity = self._cosine_similarity(img_embedding[0], txt_embedding[0])
            # Use SigLIP's sigmoid scoring: sigmoid(cos * scale + bias)
            logit = similarity * _SIGLIP_LOGIT_SCALE + _SIGLIP_LOGIT_BIAS
            confidence = float(1.0 / (1.0 + np.exp(-logit)))

        except (ImageDecodeError, ModelNotReadyError):
            raise
        except Exception as exc:
            raise InferenceError(f"SigLIP inference failed: {exc}") from exc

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
            return self._vision_session, self._text_session, self._sp_model  # type: ignore[return-value]
        with self._init_lock:
            if self._vision_session is None:
                self._vision_session, self._text_session, self._sp_model = (
                    self._load_sessions()
                )
                # Load text head weights if available
                if self._text_head_w_path.exists() and self._text_head_b_path.exists():
                    self._text_head_w = np.load(str(self._text_head_w_path)).astype(np.float32)
                    self._text_head_b = np.load(str(self._text_head_b_path)).astype(np.float32)
                    logger.info("SigLIP text head weights loaded", extra={"shape": self._text_head_w.shape})
        return self._vision_session, self._text_session, self._sp_model  # type: ignore[return-value]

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
            import sentencepiece as spm  # noqa: PLC0415
        except ImportError as exc:
            raise ModelNotReadyError(
                self._MODEL_NAME,
                "sentencepiece package is required: pip install sentencepiece",
            ) from exc

        sp = spm.SentencePieceProcessor()
        sp.Load(str(self._tokenizer_path))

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

        logger.info(
            "SigLIP ONNX sessions loaded",
            extra={
                "vision": str(self._vision_path),
                "text": str(self._text_path),
                "vocab_size": sp.GetPieceSize(),
                "text_inputs": [i.name for i in text_session.get_inputs()],
            },
        )
        return vision_session, text_session, sp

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

        # SiglipImageProcessor resizes directly to (384, 384) — no center crop,
        # no aspect-ratio preservation. Replicating that here exactly.
        img = cv2.resize(img, (_SIGLIP_INPUT_SIZE, _SIGLIP_INPUT_SIZE), interpolation=cv2.INTER_CUBIC)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_norm = (img_rgb - _SIGLIP_MEAN) / _SIGLIP_STD

        return img_norm.transpose(2, 0, 1)[np.newaxis]  # (1, 3, 384, 384)

    @staticmethod
    def _tokenize(sp: object, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """SentencePiece encode → (input_ids, attention_mask), shaped (1, 64).

        SigLIP tokenisation (mirrors SiglipProcessor):
          • Encode prompt to sub-word ids via SentencePiece.
          • Fill the remaining slots (up to ctx_len=64) with EOS (id=1).
          • No explicit [BOS]; no [PAD] — the model is trained on all-EOS-padded seqs.
          • attention_mask is all-ones (the text model always attends to all positions).
          • Pooling: the model reads the hidden state at the LAST position (index -1),
            not at the first EOS, giving a full-sequence summary like a CLM summary token.
        """
        raw_ids: list[int] = sp.EncodeAsIds(prompt)  # type: ignore[attr-defined]

        # Truncate and pad entirely with EOS (1) to reach ctx_len
        ids = raw_ids[: _SIGLIP_CONTEXT_LENGTH]
        ids = ids + [_SIGLIP_EOS_ID] * (_SIGLIP_CONTEXT_LENGTH - len(ids))

        # All-ones attention mask — no padding masking (matches SiglipProcessor behaviour)
        mask = [1] * _SIGLIP_CONTEXT_LENGTH

        return (
            np.array(ids, dtype=np.int64)[np.newaxis],   # (1, 64)
            np.array(mask, dtype=np.int64)[np.newaxis],  # (1, 64)
        )

    @staticmethod
    def _run_text_encoder(
        text_sess: ort.InferenceSession,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
    ) -> np.ndarray:
        """Feed all required inputs by name, regardless of input ordering."""
        feed: dict[str, np.ndarray] = {}
        for inp in text_sess.get_inputs():
            name = inp.name.lower()
            if "attention" in name or "mask" in name:
                feed[inp.name] = attention_mask
            else:
                feed[inp.name] = input_ids
        if not feed:
            feed[text_sess.get_inputs()[0].name] = input_ids
            if len(text_sess.get_inputs()) > 1:
                feed[text_sess.get_inputs()[1].name] = attention_mask
        return text_sess.run(None, feed)[0]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-9 or norm_b < 1e-9:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
