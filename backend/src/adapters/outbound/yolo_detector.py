"""YOLOv8n / YOLOv9-tiny ONNX person detector.

Implements PersonDetectorPort using ONNX Runtime on CPU.

Optimised for mobile/edge constraints:
  - Single-thread inference (configurable)
  - In-place letterbox resize — one allocation, no intermediate copies
  - Lazy session initialisation (cold-start safe)
  - Accepts 640×640 or 320×320 input depending on model variant

Model output format (YOLOv8 export convention):
  output0: float32[1, 84, N]
    N     = sum of anchor counts across 3 feature-map scales
    84    = 4 bbox params (cx,cy,w,h) + 80 COCO class scores
    class 0 = "person"
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort

from src.domain.entities import ImageData, PersonDetectionResult
from src.domain.exceptions import ImageDecodeError, InferenceError, ModelNotReadyError

logger = logging.getLogger(__name__)

_PERSON_CLASS_ID = 0  # COCO class index for "person"


class YOLOPersonDetector:
    """ONNX-backed person detector built on YOLOv8n or YOLOv9-tiny.

    Thread-safe: a single ONNX session is shared across concurrent requests.
    The session itself is thread-safe per the ONNX Runtime documentation.
    """

    _MODEL_NAME = "yolo-onnx-person-detector"

    def __init__(
        self,
        model_path: str | Path,
        confidence_threshold: float = 0.45,
        input_size: int = 640,
        intra_op_threads: int = 1,
        inter_op_threads: int = 1,
    ) -> None:
        self._model_path = Path(model_path)
        self._confidence_threshold = confidence_threshold
        self._input_size = input_size
        self._intra_op_threads = intra_op_threads
        self._inter_op_threads = inter_op_threads

        self._session: ort.InferenceSession | None = None
        self._input_name: str = "images"
        self._init_lock = Lock()

    # ── Port contract ─────────────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        return self._MODEL_NAME

    def detect(self, image: ImageData) -> PersonDetectionResult:
        session = self._get_session()
        t0 = time.perf_counter()

        try:
            tensor, original_hw = self._preprocess(image.content)
            raw_output = session.run(None, {self._input_name: tensor})
            confidence = self._postprocess(raw_output[0])
        except (ImageDecodeError, ModelNotReadyError):
            raise
        except Exception as exc:
            raise InferenceError(f"YOLO inference failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000
        contains_person = confidence >= self._confidence_threshold

        return PersonDetectionResult(
            contains_person=contains_person,
            confidence=round(confidence, 4),
            model=self._MODEL_NAME,
            latency_ms=round(latency_ms, 2),
        )

    # ── Session management ────────────────────────────────────────────────

    def _get_session(self) -> ort.InferenceSession:
        if self._session is not None:
            return self._session
        with self._init_lock:
            if self._session is None:
                self._session = self._load_session()
        return self._session

    def _load_session(self) -> ort.InferenceSession:
        if not self._model_path.exists():
            raise ModelNotReadyError(
                self._MODEL_NAME,
                f"model file not found at '{self._model_path}'",
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._intra_op_threads
        opts.inter_op_num_threads = self._inter_op_threads
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Disable telemetry / file-system activity between requests
        opts.enable_profiling = False
        opts.enable_mem_pattern = True

        session = ort.InferenceSession(
            str(self._model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        # Cache the actual input name from the model graph
        self._input_name = session.get_inputs()[0].name
        logger.info(
            "YOLO ONNX session loaded",
            extra={
                "model": str(self._model_path),
                "input_name": self._input_name,
                "input_size": self._input_size,
            },
        )
        return session

    # ── Preprocessing ─────────────────────────────────────────────────────

    def _preprocess(
        self, content: bytes
    ) -> tuple[np.ndarray, tuple[int, int]]:
        """Decode JPEG/PNG bytes → normalised float32 CHW tensor."""
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageDecodeError("OpenCV could not decode image bytes")

        original_hw: tuple[int, int] = img.shape[:2]  # (h, w)
        img_lb = self._letterbox(img, self._input_size)

        # BGR → RGB, HWC → CHW, uint8 → float32 in [0, 1]
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        tensor = (
            img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        )[np.newaxis]  # shape: (1, 3, H, W)

        return tensor, original_hw

    @staticmethod
    def _letterbox(image: np.ndarray, target: int) -> np.ndarray:
        """Resize with grey padding to maintain aspect ratio."""
        h, w = image.shape[:2]
        scale = min(target / w, target / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((target, target, 3), 114, dtype=np.uint8)
        pad_x = (target - new_w) // 2
        pad_y = (target - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas

    # ── Postprocessing ────────────────────────────────────────────────────

    @staticmethod
    def _postprocess(output: np.ndarray) -> float:
        """Return the maximum person-class confidence score.

        Supports both YOLOv8 output (1, 84, N) and YOLOv9 (1, N, 84).
        """
        preds = output[0]  # strip batch dim → (84, N) or (N, 84)

        # Normalise to (N, 84)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] < 5:
            logger.warning("Unexpected YOLO output shape: %s", output.shape)
            return 0.0

        person_scores = preds[:, 4 + _PERSON_CLASS_ID]
        return float(np.max(person_scores))
