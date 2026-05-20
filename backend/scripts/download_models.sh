#!/usr/bin/env bash
# Download and export model files to the ./models/ directory.
# Run this once before starting the service.
#
# Requirements:
#   pip install ultralytics onnx onnxruntime transformers torch torchvision
#
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-./models}"
mkdir -p "$MODELS_DIR"

echo "==> Model output directory: $MODELS_DIR"

# ──────────────────────────────────────────────────────────────────────────────
# 1. YOLOv8n — person detector
# ──────────────────────────────────────────────────────────────────────────────
if [ ! -f "$MODELS_DIR/yolov8n.onnx" ]; then
    echo ""
    echo "==> Exporting YOLOv8n to ONNX..."
    python3 - <<'PYEOF'
from ultralytics import YOLO
import shutil, pathlib

model = YOLO("yolov8n.pt")          # downloads ~6 MB weight file
model.export(
    format="onnx",
    opset=12,
    simplify=True,
    dynamic=False,
    imgsz=640,
)
# ultralytics saves alongside the .pt file; move it to models/
src = pathlib.Path("yolov8n.onnx")
dst = pathlib.Path("models/yolov8n.onnx")
if src.exists():
    shutil.move(str(src), str(dst))
    print(f"Saved: {dst}  ({dst.stat().st_size / 1e6:.1f} MB)")
else:
    print("ERROR: export did not produce yolov8n.onnx in current directory")
PYEOF
else
    echo "==> YOLOv8n ONNX already exists, skipping."
fi

# ──────────────────────────────────────────────────────────────────────────────
# 2. YOLOv9-tiny (alternative to YOLOv8n — same interface)
# ──────────────────────────────────────────────────────────────────────────────
# Uncomment to export YOLOv9-tiny instead:
#
# python3 -c "
# from ultralytics import YOLO
# model = YOLO('yolov9t.pt')
# model.export(format='onnx', opset=12, simplify=True, imgsz=640)
# import shutil; shutil.move('yolov9t.onnx', 'models/yolov9t.onnx')
# "
# Then set YOLO_MODEL_PATH=models/yolov9t.onnx in your .env

# ──────────────────────────────────────────────────────────────────────────────
# 3. CLIP — promptable detector (openai/clip-vit-base-patch32)
# ──────────────────────────────────────────────────────────────────────────────
if [ ! -f "$MODELS_DIR/clip_vision.onnx" ] || [ ! -f "$MODELS_DIR/clip_text.onnx" ]; then
    echo ""
    echo "==> Exporting CLIP vision + text encoders to ONNX..."
    python3 - <<'PYEOF'
import torch
import numpy as np
from pathlib import Path
from transformers import CLIPModel, CLIPProcessor

MODELS_DIR = Path("models")
MODEL_ID = "openai/clip-vit-base-patch32"

print(f"  Downloading {MODEL_ID} ...")
model = CLIPModel.from_pretrained(MODEL_ID)
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model.eval()

# ── Vision encoder ────────────────────────────────────────────────────────────
class VisionWrapper(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, pixel_values): return self.m.get_image_features(pixel_values=pixel_values)

dummy_image = torch.zeros(1, 3, 224, 224)
torch.onnx.export(
    VisionWrapper(model),
    (dummy_image,),
    str(MODELS_DIR / "clip_vision.onnx"),
    input_names=["pixel_values"],
    output_names=["image_embeds"],
    dynamic_axes={"pixel_values": {0: "batch"}},
    opset_version=14,
    do_constant_folding=True,
)
print(f"  Saved: {MODELS_DIR}/clip_vision.onnx")

# ── Text encoder ──────────────────────────────────────────────────────────────
class TextWrapper(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, input_ids): return self.m.get_text_features(input_ids=input_ids)

dummy_tokens = torch.zeros(1, 77, dtype=torch.long)
torch.onnx.export(
    TextWrapper(model),
    (dummy_tokens,),
    str(MODELS_DIR / "clip_text.onnx"),
    input_names=["input_ids"],
    output_names=["text_embeds"],
    dynamic_axes={"input_ids": {0: "batch"}},
    opset_version=14,
    do_constant_folding=True,
)
print(f"  Saved: {MODELS_DIR}/clip_text.onnx")

# ── Tokenizer ─────────────────────────────────────────────────────────────────
# Export the fast tokenizer so the service can load it without transformers
from tokenizers import Tokenizer
tok = Tokenizer.from_pretrained(MODEL_ID)
tok.save(str(MODELS_DIR / "clip_tokenizer.json"))
print(f"  Saved: {MODELS_DIR}/clip_tokenizer.json")
PYEOF
else
    echo "==> CLIP ONNX files already exist, skipping."
fi

# ──────────────────────────────────────────────────────────────────────────────
# 4. MobileCLIP-S0 (lighter alternative for edge/mobile deployment)
# ──────────────────────────────────────────────────────────────────────────────
# Apple MobileCLIP is significantly smaller (~20 MB vs ~600 MB for ViT-B/32).
# Export instructions: https://github.com/apple/ml-mobileclip
#
# Once exported, set:
#   CLIP_VISION_MODEL_PATH=models/mobileclip_vision.onnx
#   CLIP_TEXT_MODEL_PATH=models/mobileclip_text.onnx
#   CLIP_TOKENIZER_PATH=models/mobileclip_tokenizer.json

echo ""
echo "==> Model setup complete."
echo ""
echo "Files in $MODELS_DIR:"
ls -lh "$MODELS_DIR" 2>/dev/null || echo "(none)"
echo ""
echo "Next steps:"
echo "  cp .env.example .env"
echo "  # edit .env if needed"
echo "  docker compose up"
