import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

from poker_paths import DATA_ROOT

MODEL_URL = (
    "https://huggingface.co/shrimantasatpati/yolov11_playing_cards_detection/"
    "resolve/main/detect/yolo11n_playing_cards/weights/best.pt"
)
WORK_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = WORK_DIR / "model"
TEMP_DIR = DATA_ROOT / "poker-model-export"
PT_PATH = TEMP_DIR / "yolo11n_playing_cards.pt"


def download_weights() -> Path:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    if PT_PATH.exists() and PT_PATH.stat().st_size > 1_000_000:
        print(f"[export] Using cached weights: {PT_PATH} ({PT_PATH.stat().st_size:,} bytes)")
        return PT_PATH
    print(f"[export] Downloading weights from {MODEL_URL} ...")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "poker-ai-analyzer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(PT_PATH, "wb") as f:
        shutil.copyfileobj(resp, f)
    print(f"[export] Downloaded {PT_PATH.stat().st_size:,} bytes -> {PT_PATH}")
    return PT_PATH


def inspect_ops(onnx_path: Path) -> list[str]:
    import onnx

    m = onnx.load(str(onnx_path))
    ops = sorted({n.op_type for n in m.graph.node})
    opsets = [(o.domain or "ai.onnx", o.version) for o in m.opset_import]
    print(f"[onnx] {onnx_path.name}: {onnx_path.stat().st_size / (1024 * 1024):.2f} MB | opsets={opsets}")
    print(f"[onnx] ops ({len(ops)}): {', '.join(ops)}")
    return ops


def export_variant(model, imgsz: int, out_name: str) -> Path:
    print(f"\n[export] Exporting imgsz={imgsz}, opset=17, simplify=True ...")
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        dynamic=False,
        half=False,
    )
    src = Path(exported)
    dst = TEMP_DIR / out_name
    shutil.copy2(src, dst)
    print(f"[export] Saved {dst} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
    return dst


def try_quantize_int8(fp32_path: Path, out_path: Path) -> Path | None:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        print(f"[quant] Dynamic QUInt8 (default Conv+MatMul) -> {out_path.name}")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(out_path),
            weight_type=QuantType.QUInt8,
        )
        return out_path
    except Exception as exc:
        print(f"[quant] Dynamic INT8 failed: {exc}")
        return None


def try_quantize_fp16(fp32_path: Path, out_path: Path) -> Path | None:
    try:
        import onnx
        from onnxconverter_common import float16

        print(f"[quant] FP16 conversion -> {out_path.name}")
        model_fp32 = onnx.load(str(fp32_path))
        model_fp16 = float16.convert_float_to_float16(model_fp32, keep_io_types=True)
        onnx.save(model_fp16, str(out_path))
        return out_path
    except Exception as exc:
        print(f"[quant] FP16 failed: {exc}")
        return None


def main() -> None:
    from ultralytics import YOLO

    pt_path = download_weights()
    model = YOLO(str(pt_path))

    # Print exact class order
    names = model.names
    if isinstance(names, dict):
        classes = [names[i] for i in sorted(names.keys())]
    else:
        classes = list(names)
    print(f"[export] num_classes={len(classes)}")
    print(f"[export] classes={classes}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta_preview = {
        "classes": classes,
        "source": "shrimantasatpati/yolov11_playing_cards_detection (YOLO11n, MIT)",
    }
    (TEMP_DIR / "classes_raw.json").write_text(json.dumps(meta_preview, indent=2), encoding="utf-8")

    # Export both 416 and 640 FP32 variants
    fp32_416 = export_variant(model, 416, "yolo11n_416_fp32.onnx")
    fp32_640 = export_variant(model, 640, "yolo11n_640_fp32.onnx")

    # Quantized variants of 416
    int8_416 = try_quantize_int8(fp32_416, TEMP_DIR / "yolo11n_416_int8.onnx")
    fp16_416 = try_quantize_fp16(fp32_416, TEMP_DIR / "yolo11n_416_fp16.onnx")

    for p in [fp32_416, fp32_640, fp16_416, int8_416]:
        if p and p.exists():
            inspect_ops(p)

    # Save PyTorch metadata summary
    print("\n[export] Done exporting candidates to:", TEMP_DIR)


if __name__ == "__main__":
    main()
