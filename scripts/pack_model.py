"""
Evaluate Base vs Locally-Trained YOLO11n, export FP32/FP16/INT8 ONNX,
verify FP16 compatibility & latency, pack the model,
and write data/training-metrics.json + updated model/classes.json.
"""

import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from poker_paths import DATA_ROOT

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

WORK_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = WORK_DIR / "model"
DATA_DIR = WORK_DIR / "data"
SAMPLES_DIR = WORK_DIR / "samples"
# Rename on every retrain: browsers cache the old file for a week
MODEL_FILE = "cards-yolo11n-v3.ort"
ORT_CONFIG_FILE = WORK_DIR / "scripts" / "yolo11n-ort.config"
TEMP_ROOT = DATA_ROOT / "poker-training"
BASE_PT = TEMP_ROOT / "base_yolo11n.pt"
TRAINED_PT = TEMP_ROOT / "runs" / os.environ.get("POKER_RUN", "large_cards") / "weights" / "best.pt"
TEST_DIR = TEMP_ROOT / "yolo_dataset" / "images" / "test"
WEB_EVAL_DIR = TEMP_ROOT / "web_eval"

UNSAFE_WASM_OPS = {"ConvInteger", "DynamicQuantizeLinear", "MatMulInteger", "QLinearConv"}


def letterbox(img: Image.Image, target: int = 416):
    w, h = img.size
    scale = min(target / w, target / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = Image.new("RGB", (target, target), (114, 114, 114))
    pad_x, pad_y = (target - nw) // 2, (target - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor)


def eval_pt_on_gt_set(model, classes: list[str], gt_items: list[dict], img_dir: Path, conf: float = 0.25):
    tp = 0
    fp = 0
    fn = 0
    exact_photos = 0
    for item in gt_items:
        p = img_dir / item["file"]
        if not p.exists():
            continue
        gt = set(item["gtCards"])
        r = model.predict(Image.open(p).convert("RGB"), imgsz=416, conf=conf, verbose=False)[0]
        pred = {classes[int(b.cls[0])] for b in r.boxes}
        tp += len(gt & pred)
        fp += len(pred - gt)
        fn += len(gt - pred)
        if gt.issubset(pred):
            exact_photos += 1
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {
        "photos": len(gt_items),
        "cardRecall": round(recall, 4),
        "cardPrecision": round(precision, 4),
        "cardF1": round(f1, 4),
        "allCardsFoundRate": round(exact_photos / max(1, len(gt_items)), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def eval_pt_on_manifest(model, classes: list[str], items: list[dict], root_is_work: bool = True):
    hits = 0
    total = 0
    details = []
    for item in items:
        expected = item.get("expectedCard", "")
        if not expected:
            continue
        p = (WORK_DIR / item["src"].lstrip("./")) if root_is_work else (WEB_EVAL_DIR / item["file"])
        if not p.exists():
            continue
        total += 1
        r = model.predict(Image.open(p).convert("RGB"), imgsz=416, conf=0.10, verbose=False)[0]
        preds = sorted([(classes[int(b.cls[0])], float(b.conf[0])) for b in r.boxes], key=lambda x: -x[1])
        pred_names = {c for c, _ in preds}
        top_card = preds[0][0] if preds else ""
        top_conf = round(preds[0][1], 4) if preds else 0.0
        matched = (expected in pred_names) if item.get("category") == "real-web" else (top_card == expected)
        if matched:
            hits += 1
        details.append(
            {
                "label": item.get("label") or item.get("file"),
                "expected": expected,
                "predicted": top_card,
                "confidence": top_conf,
                "hit": matched,
            }
        )
    return {"hits": hits, "total": total, "accuracy": round(hits / max(1, total), 4), "details": details}


def decode_top3_from_onnx(out: np.ndarray, classes: list[str]):
    pred = out[0]
    if pred.shape[0] != 4 + len(classes):
        pred = pred.T
    scores = pred[4:, :]
    max_per_cls = scores.max(axis=1)
    top_idx = np.argsort(-max_per_cls)[:3]
    return [(classes[int(i)], round(float(max_per_cls[int(i)]), 4)) for i in top_idx]


def benchmark_onnx_variant(path: Path, label: str, classes: list[str], sample_imgs: list[tuple[str, Image.Image]]):
    m = onnx.load(str(path))
    ops = {n.op_type for n in m.graph.node}
    unsafe = sorted(ops & UNSAFE_WASM_OPS)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    latencies = []
    hits = 0
    for expected, im in sample_imgs:
        inp = letterbox(im, 416)
        t0 = time.perf_counter()
        out = sess.run([out_name], {in_name: inp})[0]
        latencies.append((time.perf_counter() - t0) * 1000)
        top3 = decode_top3_from_onnx(out, classes)
        if top3[0][0] == expected:
            hits += 1
    size_bytes = path.stat().st_size
    return {
        "variant": label,
        "precision": label.split()[0],
        "sizeBytes": size_bytes,
        "sizeMB": round(size_bytes / (1024 * 1024), 2),
        "avgCpuMs": round(sum(latencies) / max(1, len(latencies)), 1),
        "sampleMatch": f"{hits}/{len(sample_imgs)}",
        "unsafeWasmOps": unsafe,
        "wasmReady": len(unsafe) == 0,
        "selected": False,
    }


def _parse_ops_config(path: Path) -> set[tuple[str, int, str]]:
    ops = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        domain, opset, ops_str = line.split(";", 2)
        opset_i = int(opset)
        buf, depth = [], 0
        items = []
        for ch in ops_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            if ch == "," and depth == 0:
                items.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if buf:
            items.append("".join(buf).strip())
        for item in items:
            if item:
                op_name = item.split("{", 1)[0].strip()
                ops.add((domain, opset_i, op_name))
    return ops


def main():
    import torch
    if os.name == "nt" and getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False

    from onnxconverter_common import float16
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from ultralytics import YOLO

    if not TRAINED_PT.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {TRAINED_PT}")

    base_model = YOLO(str(BASE_PT))
    trained_model = YOLO(str(TRAINED_PT))
    names = trained_model.names
    classes = [names[i] for i in sorted(names.keys())] if isinstance(names, dict) else list(names)

    test_gt = json.loads((TEMP_ROOT / "test_gt_manifest.json").read_text(encoding="utf-8"))
    samples_manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    web_eval_path = WEB_EVAL_DIR / "eval_manifest.json"
    web_eval_items = json.loads(web_eval_path.read_text(encoding="utf-8")) if web_eval_path.exists() else []

    print("[pack] Evaluating Base vs Locally-Trained on held-out Francesco real photos...")
    base_fr = eval_pt_on_gt_set(base_model, classes, test_gt, TEST_DIR, conf=0.25)
    trained_fr = eval_pt_on_gt_set(trained_model, classes, test_gt, TEST_DIR, conf=0.25)
    print(f"  Base    : {base_fr}")
    print(f"  Trained : {trained_fr}")

    print("[pack] Evaluating Base vs Locally-Trained on curated gallery samples...")
    base_gal = eval_pt_on_manifest(base_model, classes, samples_manifest, root_is_work=True)
    trained_gal = eval_pt_on_manifest(trained_model, classes, samples_manifest, root_is_work=True)
    print(f"  Base gallery    : {base_gal['hits']}/{base_gal['total']}")
    print(f"  Trained gallery : {trained_gal['hits']}/{trained_gal['total']}")

    base_web = eval_pt_on_manifest(base_model, classes, web_eval_items, root_is_work=False) if web_eval_items else None
    trained_web = eval_pt_on_manifest(trained_model, classes, web_eval_items, root_is_work=False) if web_eval_items else None
    if trained_web:
        print(f"  Base web_eval   : {base_web['hits']}/{base_web['total']}")
        print(f"  Trained web_eval: {trained_web['hits']}/{trained_web['total']}")

    # Export ONNX variants from locally-trained best.pt
    export_dir = TEMP_ROOT / "packed_onnx"
    export_dir.mkdir(parents=True, exist_ok=True)
    print("\n[pack] Exporting locally-trained best.pt -> FP32 ONNX (opset=17, imgsz=416, simplify=True)...")
    exported = Path(trained_model.export(format="onnx", imgsz=416, opset=17, simplify=True, dynamic=False))
    fp32_path = export_dir / "local_416_fp32.onnx"
    shutil.copy2(exported, fp32_path)

    print("[pack] Converting -> FP16 ONNX (keep_io_types=True)...")
    fp16_path = export_dir / "local_416_fp16.onnx"
    m_fp32 = onnx.load(str(fp32_path))
    m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True)
    onnx.save(m_fp16, str(fp16_path))

    print("[pack] Converting -> Dynamic INT8 ONNX...")
    int8_path = export_dir / "local_416_int8.onnx"
    quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QUInt8)

    # Benchmark all 3 formats
    sample_imgs = []
    for item in samples_manifest[:6]:
        p = WORK_DIR / item["src"].lstrip("./")
        if p.exists() and item.get("expectedCard"):
            sample_imgs.append((item["expectedCard"], Image.open(p).convert("RGB")))

    b_fp32 = benchmark_onnx_variant(fp32_path, "FP32 (416×416)", classes, sample_imgs)
    b_fp16 = benchmark_onnx_variant(fp16_path, "FP16 (416×416)", classes, sample_imgs)
    b_fp16["selected"] = True
    b_int8 = benchmark_onnx_variant(int8_path, "INT8 Dynamic (416×416)", classes, sample_imgs)

    # Convert FP16 ONNX -> Runtime-optimized .ort (keeps FP16 weights intact for minimal ORT WASM)
    ort_export_dir = export_dir / "ort_runtime"
    if ort_export_dir.exists():
        shutil.rmtree(ort_export_dir)
    ort_export_dir.mkdir(parents=True, exist_ok=True)
    print("[pack] Converting FP16 ONNX -> Runtime-optimized ORT format (type reduction enabled)...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "onnxruntime.tools.convert_onnx_models_to_ort",
            str(fp16_path),
            "--output_dir",
            str(ort_export_dir),
            "--optimization_style",
            "Runtime",
            "--enable_type_reduction",
        ],
        check=True,
    )
    ort_path = ort_export_dir / "local_416_fp16.with_runtime_opt.ort"
    gen_configs = list(ort_export_dir.glob("*.config"))
    if ORT_CONFIG_FILE.exists() and gen_configs:
        allowed_ops = _parse_ops_config(ORT_CONFIG_FILE)
        needed_ops = _parse_ops_config(gen_configs[0])
        missing_ops = sorted(needed_ops - allowed_ops)
        if missing_ops:
            raise RuntimeError(
                f"Model requires operators not compiled into vendor/ort/min-v1: {missing_ops}. "
                "Update scripts/yolo11n-ort.config and rebuild with scripts/build_minimal_ort.ps1."
            )

    # Pack FP16 .ort into workspace model/
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dst_model = MODEL_DIR / MODEL_FILE
    shutil.copy2(ort_path, dst_model)

    train_summary = json.loads((TEMP_ROOT / "train_summary.json").read_text(encoding="utf-8"))
    dataset_stats = json.loads((TEMP_ROOT / "dataset_stats.json").read_text(encoding="utf-8"))
    best_epoch = max(train_summary["epochHistory"], key=lambda r: r["mAP50"]) if train_summary["epochHistory"] else {}

    meta_out = {
        "classes": classes,
        "inputSize": 416,
        "modelFile": f"./model/{MODEL_FILE}",
        "format": "ort",
        "precision": "fp16",
        "fileSizeBytes": dst_model.stat().st_size,
        "trainedLocally": True,
        "epochs": train_summary["hyperparams"]["epochs"],
        "mAP50": best_epoch.get("mAP50"),
        "hardware": train_summary["hardware"].get("accelLabel") or train_summary["hardware"]["processor"],
        "gpuName": train_summary["hardware"].get("gpuName"),
        "hipVersion": train_summary["hardware"].get("hipVersion"),
        "baseSource": "shrimantasatpati/yolov11_playing_cards_detection (YOLO11n, MIT)",
        "fineTuneDataset": "Generated multi-deck scenes + Francesco/poker-cards-cxcvz + andy8744 and jaypradipshah playing card sets",
        "packedAtUtc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (MODEL_DIR / "classes.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    existing_metrics = (
        json.loads((DATA_DIR / "training-metrics.json").read_text(encoding="utf-8"))
        if (DATA_DIR / "training-metrics.json").exists()
        else {}
    )
    metrics_out = {
        "generatedAtUtc": meta_out["packedAtUtc"],
        "hardware": train_summary["hardware"],
        "hyperparams": train_summary["hyperparams"],
        "totalTrainTimeSec": train_summary["totalTimeSec"],
        "dataset": dataset_stats,
        "epochHistory": train_summary["epochHistory"],
        "comparison": {
            "francescoTest": {"base": base_fr, "localTrained": trained_fr},
            "gallerySamples": {"base": base_gal, "localTrained": trained_gal},
            "webEvalSamples": {"base": base_web, "localTrained": trained_web} if trained_web else None,
        },
        "onnxFormats": [b_fp32, b_fp16, b_int8],
    }
    if "wasmRuntime" in existing_metrics:
        metrics_out["wasmRuntime"] = existing_metrics["wasmRuntime"]
    metrics_out["deployedModel"] = {
        "path": f"./model/{MODEL_FILE}",
        "format": "ort",
        "precision": "FP16",
        "inputSize": 416,
        "sizeBytes": dst_model.stat().st_size,
        "sizeMB": round(dst_model.stat().st_size / (1024 * 1024), 2),
    }
    (DATA_DIR / "training-metrics.json").write_text(json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[pack] Packed locally-trained FP16 ORT model -> {dst_model} ({meta_out['fileSizeBytes'] / (1024*1024):.2f} MB)")
    print(f"[pack] Updated -> {MODEL_DIR / 'classes.json'}")
    print(f"[pack] Wrote   -> {DATA_DIR / 'training-metrics.json'}")
    for row in [b_fp32, b_fp16, b_int8]:
        print(f"  {row['variant']:24s} | {row['sizeMB']:5.2f} MB | {row['avgCpuMs']:5.1f} ms | match={row['sampleMatch']} | wasmReady={row['wasmReady']} | unsafe={row['unsafeWasmOps']}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
