#!/usr/bin/env python3
"""Download ONNX model weights required by the service.

Models
------
YOLO    — exported locally via ultralytics (~6 MB .pt → 12 MB .onnx).

SigLIP  — downloaded as pre-exported INT8-quantized ONNX from
          onnx-community/siglip-so400m-patch14-384 on Hugging Face.
          This avoids downloading the full ~3.5 GB PyTorch weights.
          Files: vision ~230 MB + text ~80 MB + tokenizer ~1 MB ≈ 311 MB total.
          Falls back to PyTorch export if the pre-exported repo is unavailable.

CLIP    — downloaded as pre-exported INT8-quantized ONNX from
          Xenova/clip-vit-base-patch32 (~111 MB total). Legacy fallback.

Requirements
------------
    pip install huggingface_hub ultralytics          # for YOLO + SigLIP/CLIP
    pip install transformers torch sentencepiece onnx # for PyTorch fallback only

Tip: set HF_TOKEN env var (free at huggingface.co/settings/tokens) for
     higher rate limits and much faster downloads.

Usage
-----
    python models/download_models.py                 # SigLIP + YOLO (default)
    python models/download_models.py --skip-siglip   # YOLO only
    python models/download_models.py --skip-yolo     # SigLIP only
    python models/download_models.py --with-clip     # also download CLIP (legacy)
    python models/download_models.py --pytorch-export  # force PyTorch export for SigLIP
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).parent.resolve()

# Pre-exported quantized SigLIP SO400M ONNX (avoids 3.5 GB PyTorch download)
_SIGLIP_ONNX_REPO = "onnx-community/siglip-so400m-patch14-384"
_SIGLIP_ONNX_FILES = {
    "siglip_vision.onnx": "onnx/vision_model_quantized.onnx",
    "siglip_text.onnx": "onnx/text_model_quantized.onnx",
    "siglip_tokenizer.model": "spiece.model",
}

# Xenova pre-exported CLIP ViT-B/32 (legacy)
_CLIP_REPO = "Xenova/clip-vit-base-patch32"
_CLIP_FILES = {
    "clip_vision.onnx": "onnx/vision_model_quantized.onnx",
    "clip_text.onnx": "onnx/text_model_quantized.onnx",
    "clip_tokenizer.json": "tokenizer.json",
}


# ── Utilities ─────────────────────────────────────────────────────────────────

def _size_mb(path: Path) -> str:
    return f"{path.stat().st_size / 1024 / 1024:.1f} MB"


def _quantize_onnx(fp32_path: Path, out_path: Path) -> None:
    """INT8 dynamic quantization using ONNX Runtime (weights only)."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import]
    except ImportError:
        print("  [warn] onnxruntime.quantization not found — skipping quantization")
        shutil.copy(fp32_path, out_path)
        return

    print(f"  Quantizing {fp32_path.name} → INT8 …")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        weight_type=QuantType.QInt8,
    )
    orig_mb = fp32_path.stat().st_size / 1024 / 1024
    quant_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  {fp32_path.name}: {orig_mb:.0f} MB → {quant_mb:.0f} MB (INT8)")


# ── YOLO ─────────────────────────────────────────────────────────────────────

def export_yolo() -> None:
    dst = MODELS_DIR / "yolov8n.onnx"
    if dst.exists():
        print(f"  yolov8n.onnx already present ({_size_mb(dst)}), skipping.")
        return

    print("── Exporting YOLOv8n to ONNX ──")
    try:
        from ultralytics import YOLO  # type: ignore[import]
    except ImportError:
        sys.exit("ultralytics not installed. Run: pip install ultralytics")

    model = YOLO("yolov8n.pt")
    model.export(format="onnx", imgsz=640, simplify=True, opset=17, dynamic=False)

    src = Path("yolov8n.onnx")
    if src.resolve() != dst.resolve():
        shutil.move(str(src), dst)
    print(f"  → {dst}  ({_size_mb(dst)})")


# ── SigLIP SO400M-patch14-384 ─────────────────────────────────────────────────

def download_siglip_prebuilt() -> bool:
    """Try to download pre-exported quantized ONNX from onnx-community.

    Returns True if all files were obtained, False if the repo is unavailable.
    This is ~311 MB vs ~3.5 GB for the full PyTorch route.
    """
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import]
    except ImportError:
        return False

    print(f"── Downloading quantized SigLIP ONNX from {_SIGLIP_ONNX_REPO} ──")
    print("   vision ~230 MB + text ~80 MB + tokenizer ~1 MB ≈ 311 MB total\n")

    try:
        for local_name, repo_filename in _SIGLIP_ONNX_FILES.items():
            dst = MODELS_DIR / local_name
            if dst.exists():
                print(f"  {local_name} already present ({_size_mb(dst)}), skipping.")
                continue
            print(f"  Downloading {repo_filename} …")
            cached = hf_hub_download(repo_id=_SIGLIP_ONNX_REPO, filename=repo_filename)
            shutil.copy(cached, dst)
            print(f"  → {dst}  ({_size_mb(dst)})")
        print()
        return True
    except Exception as exc:
        print(f"  [warn] Pre-built download failed: {exc}")
        print("  Falling back to PyTorch export …\n")
        return False


def export_siglip(quantize: bool = True) -> None:
    """Export SigLIP from cached PyTorch weights to ONNX + optional INT8 quantize.

    Tries optimum (recommended) first, falls back to torch.onnx.export.
    The ~3.5 GB model weights are cached in ~/.cache/huggingface/ after first run.
    """
    vision_out = MODELS_DIR / "siglip_vision.onnx"
    text_out = MODELS_DIR / "siglip_text.onnx"
    tok_out = MODELS_DIR / "siglip_tokenizer.model"

    if vision_out.exists() and text_out.exists() and tok_out.exists():
        print(
            f"  SigLIP files already present "
            f"(vision {_size_mb(vision_out)}, text {_size_mb(text_out)}), skipping."
        )
        return

    print("── Exporting SigLIP SO400M-patch14-384 from cached PyTorch weights ──")
    model_id = "google/siglip-so400m-patch14-384"

    # ── Try optimum first (officially supported HF→ONNX path) ────────────
    try:
        from optimum.exporters.onnx import main_export  # type: ignore[import]
        _export_siglip_optimum(model_id, vision_out, text_out, tok_out, quantize, main_export)
        return
    except ImportError:
        print("  optimum not found, falling back to torch.onnx.export …")
    except Exception as exc:
        print(f"  optimum export failed ({exc}), falling back to torch.onnx.export …")

    # ── Fallback: manual torch.onnx.export ───────────────────────────────
    _export_siglip_torch(model_id, vision_out, text_out, tok_out, quantize)


def _export_siglip_optimum(
    model_id: str,
    vision_out: Path,
    text_out: Path,
    tok_out: Path,
    quantize: bool,
    main_export: object,
) -> None:
    from optimum.exporters.onnx import main_export as _main_export  # type: ignore[import]

    print(f"  Using optimum to export {model_id} …")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _main_export(
            model_name_or_path=model_id,
            output=tmp_path,
            task="zero-shot-image-classification",
            opset=17,
            no_post_process=True,
        )

        # optimum names files: vision_model.onnx / text_model.onnx
        for src_name, dst, label in [
            ("vision_model.onnx", vision_out, "vision"),
            ("text_model.onnx", text_out, "text"),
        ]:
            src = tmp_path / src_name
            if not src.exists():
                raise FileNotFoundError(f"optimum did not produce {src_name}")
            if quantize:
                _quantize_onnx(src, dst)
            else:
                shutil.copy(src, dst)
            print(f"  → {dst}  ({_size_mb(dst)})")

        _save_siglip_tokenizer(model_id, tok_out)


def _export_siglip_torch(
    model_id: str,
    vision_out: Path,
    text_out: Path,
    tok_out: Path,
    quantize: bool,
) -> None:
    try:
        import torch
        from transformers import SiglipModel, SiglipProcessor  # type: ignore[import]
    except ImportError:
        sys.exit("torch/transformers not installed. Run: pip install torch transformers")

    print(f"  Loading {model_id} from cache …")
    model = SiglipModel.from_pretrained(model_id)
    processor = SiglipProcessor.from_pretrained(model_id)
    model.eval()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # ── Vision encoder ────────────────────────────────────────────────
        # SigLIP has no projection layer. pooler_output IS the image embedding
        # (global average pool of all patch hidden states).
        # We export only pooler_output to guarantee a single (batch, dim) output.
        vision_fp32 = tmp_path / "siglip_vision_fp32.onnx"
        dummy_pixel = torch.zeros(1, 3, 384, 384)

        class _VisionWrap(torch.nn.Module):
            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                out = model.vision_model(pixel_values=pixel_values)
                return out.pooler_output  # (batch, 1152) mean-pooled patches

        print("  Exporting vision encoder (pooler_output only) …")
        with torch.no_grad():
            torch.onnx.export(
                _VisionWrap(), (dummy_pixel,), str(vision_fp32),
                input_names=["pixel_values"], output_names=["image_embeds"],
                dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
                opset_version=17,
            )
        _quantize_onnx(vision_fp32, vision_out) if quantize else shutil.copy(vision_fp32, vision_out)
        print(f"  → {vision_out}  ({_size_mb(vision_out)})")

        # ── Text encoder ──────────────────────────────────────────────────
        # SigLIP pools at the EOS token position via data-dependent argmax, which
        # dynamo (torch.onnx.export new API) freezes at trace time.
        # Fix: export last_hidden_state instead; the detector handles EOS extraction.
        text_fp32 = tmp_path / "siglip_text_fp32.onnx"
        # Use realistic dummy matching SiglipProcessor: real tokens + EOS fill, all-ones mask
        _dummy_tok = [262, 266, 1571] + [1] * 61  # "a dog" + EOS fill (1) to ctx_len=64
        dummy_ids = torch.tensor([_dummy_tok], dtype=torch.long)
        dummy_mask = torch.ones(1, 64, dtype=torch.long)  # all-ones, no padding mask

        class _TextWrap(torch.nn.Module):
            def forward(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor
            ) -> torch.Tensor:
                out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
                # Export last_hidden_state (batch, seq, dim); EOS pooling done by detector.
                return out.last_hidden_state  # (batch, 64, 1152)

        print("  Exporting text encoder (last_hidden_state — EOS pooled by detector) …")
        with torch.no_grad():
            torch.onnx.export(
                _TextWrap(), (dummy_ids, dummy_mask), str(text_fp32),
                input_names=["input_ids", "attention_mask"], output_names=["text_hidden"],
                dynamic_axes={
                    "input_ids": {0: "batch"}, "attention_mask": {0: "batch"},
                    "text_hidden": {0: "batch"},
                },
                opset_version=17,
            )
        _quantize_onnx(text_fp32, text_out) if quantize else shutil.copy(text_fp32, text_out)
        print(f"  → {text_out}  ({_size_mb(text_out)})")

    # ── Text head weights (Linear applied after EOS extraction) ──────────
    # The text transformer's `head` (Linear 1152→1152) maps the EOS hidden
    # state into the shared embedding space. We can't include it inside the
    # ONNX because the EOS-position indexing is data-dependent (argmax would
    # be frozen by dynamo). Instead, export weights as numpy arrays so the
    # detector can apply them in pure numpy after extracting the EOS vector.
    print("  Saving text head weights (for EOS-pool + linear projection) …")
    head_w = model.text_model.head.weight.detach().numpy()  # (1152, 1152)
    head_b = model.text_model.head.bias.detach().numpy()    # (1152,)
    np.save(str(MODELS_DIR / "siglip_text_head_weight.npy"), head_w)
    np.save(str(MODELS_DIR / "siglip_text_head_bias.npy"), head_b)
    print(f"  → siglip_text_head_weight.npy  ({head_w.nbytes/1e6:.1f} MB)")

    _save_siglip_tokenizer(model_id, tok_out, processor=processor)


def _save_siglip_tokenizer(
    model_id: str,
    tok_out: Path,
    processor: object = None,
) -> None:
    print("  Saving SentencePiece tokenizer …")
    if processor is None:
        from transformers import SiglipProcessor  # type: ignore[import]
        processor = SiglipProcessor.from_pretrained(model_id)
    sp_vocab = processor.tokenizer.vocab_file  # type: ignore[attr-defined]
    shutil.copy(sp_vocab, tok_out)
    print(f"  → {tok_out}  ({_size_mb(tok_out)})")
    print()


# ── CLIP ViT-B/32 (legacy) ────────────────────────────────────────────────────

def download_clip() -> None:
    print("── Downloading quantized CLIP ONNX from Hugging Face (legacy) ──")
    print(f"   repo : {_CLIP_REPO}  (~111 MB total)\n")

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import]
    except ImportError:
        sys.exit("huggingface_hub not installed. Run: pip install huggingface_hub")

    for local_name, repo_filename in _CLIP_FILES.items():
        dst = MODELS_DIR / local_name
        if dst.exists():
            print(f"  {local_name} already present ({_size_mb(dst)}), skipping.")
            continue
        print(f"  Downloading {repo_filename} …")
        cached = hf_hub_download(repo_id=_CLIP_REPO, filename=repo_filename)
        shutil.copy(cached, dst)
        print(f"  → {dst}  ({_size_mb(dst)})")
    print()


# ── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Download/export ONNX model weights")
    parser.add_argument("--skip-yolo", action="store_true", help="Skip YOLO export")
    parser.add_argument("--skip-siglip", action="store_true", help="Skip SigLIP")
    parser.add_argument("--with-clip", action="store_true", help="Also download legacy CLIP")
    parser.add_argument("--no-quantize", action="store_true", help="Keep float32 (PyTorch path only)")
    parser.add_argument(
        "--pytorch-export",
        action="store_true",
        help="Force PyTorch export instead of trying pre-built ONNX first",
    )
    args = parser.parse_args()

    if not args.skip_yolo:
        export_yolo()

    if not args.skip_siglip:
        vision_out = MODELS_DIR / "siglip_vision.onnx"
        text_out = MODELS_DIR / "siglip_text.onnx"
        tok_out = MODELS_DIR / "siglip_tokenizer.model"

        if vision_out.exists() and text_out.exists() and tok_out.exists():
            print(f"  SigLIP files already present, skipping.")
        elif args.pytorch_export or not download_siglip_prebuilt():
            # Pre-built download failed or user forced PyTorch path
            export_siglip(quantize=not args.no_quantize)

    if args.with_clip:
        download_clip()

    print("\nModel files in models/:")
    for f in sorted(MODELS_DIR.glob("*.onnx")):
        print(f"  {f.name:<35} {_size_mb(f)}")
    for ext in ("*.model", "*.json"):
        for f in sorted(MODELS_DIR.glob(ext)):
            print(f"  {f.name:<35} {_size_mb(f)}")


if __name__ == "__main__":
    main()
