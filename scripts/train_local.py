"""
Train/fine-tune our lightweight YOLO11n playing card detector on localhost GPU (AMD ROCm / CUDA) or CPU.
All runs & checkpoints stay in %LOCALAPPDATA%/poker-ai-guide/poker-training/runs/ so git stays clean.

Windows AMD ROCm 7.2.1 note:
  MIOpen's Windows JIT compiler lacks <type_traits> for BatchNorm2d (miopenStatusUnknownError).
  Setting torch.backends.cudnn.enabled = False routes Conv/BatchNorm through native HIP ATen
  kernels with AMP FP16 — benchmarked at ~194 img/s (batch=64, 3.42 GB VRAM) on RX 7800 XT!
"""

import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

from poker_paths import DATA_ROOT

TEMP_ROOT = DATA_ROOT / "poker-training"
BASE_PT = Path(os.environ.get("POKER_WEIGHTS") or TEMP_ROOT / "base_yolo11n.pt")
DATASET_YAML = Path(os.environ.get("POKER_DATA") or TEMP_ROOT / "yolo_dataset" / "dataset.yaml")
RUNS_DIR = TEMP_ROOT / "runs"
RUN_NAME = os.environ.get("POKER_RUN", "local_cards")


def disable_miopen_if_win_rocm(torch_mod):
    if os.name == "nt" and getattr(torch_mod.version, "hip", None):
        torch_mod.backends.cudnn.enabled = False
        torch_mod.backends.cudnn.benchmark = False
        return True
    return False


def main():
    import torch
    from ultralytics import YOLO

    if not BASE_PT.exists() or not DATASET_YAML.exists():
        raise FileNotFoundError("Run scripts/prepare_dataset.py first to create dataset.yaml and base_yolo11n.pt")

    use_gpu = torch.cuda.is_available()
    require_gpu = os.environ.get("POKER_REQUIRE_GPU", "0") == "1"
    if require_gpu and not use_gpu:
        raise RuntimeError("POKER_REQUIRE_GPU=1 but no GPU (CUDA/ROCm) is available to PyTorch!")

    is_win_rocm = disable_miopen_if_win_rocm(torch)
    device = 0 if use_gpu else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_gpu else None
    hip_version = getattr(torch.version, "hip", None)
    cuda_version = getattr(torch.version, "cuda", None)

    epochs = int(os.environ.get("POKER_EPOCHS", "30" if use_gpu else "10"))
    imgsz = int(os.environ.get("POKER_IMGSZ", "416"))
    batch = int(os.environ.get("POKER_BATCH", "64" if use_gpu else "16"))
    amp_enabled = os.environ.get("POKER_AMP", "1") == "1"
    cache_mode = os.environ.get("POKER_CACHE", "ram" if use_gpu else "False")
    cache_arg = False if cache_mode.lower() in ("false", "0", "none", "") else cache_mode
    workers = int(os.environ.get("POKER_WORKERS", "4"))

    if use_gpu:
        torch.cuda.reset_peak_memory_stats()

    backend_desc = (
        f"ROCm {hip_version} Native HIP (cudnn=False, AMP FP16)"
        if (is_win_rocm and amp_enabled)
        else (f"ROCm {hip_version} Native HIP (cudnn=False, FP32)" if is_win_rocm else ("CUDA" if use_gpu else "CPU"))
    )

    print("[train] Starting localhost YOLO11n fine-tune", flush=True)
    print(f"  device={device} | gpu={gpu_name} | backend={backend_desc} | torch={torch.__version__}", flush=True)
    print(f"  epochs={epochs} | imgsz={imgsz} | batch={batch} | amp={amp_enabled} | cache={cache_arg} | workers={workers}", flush=True)
    print(f"  data={DATASET_YAML}", flush=True)

    def _keep_hip_native(_trainer):
        disable_miopen_if_win_rocm(torch)

    def run_train(use_amp: bool):
        disable_miopen_if_win_rocm(torch)
        model = YOLO(str(BASE_PT))
        if is_win_rocm:
            model.add_callback("on_pretrain_routine_start", _keep_hip_native)
            model.add_callback("on_train_start", _keep_hip_native)
            model.add_callback("on_val_start", _keep_hip_native)
        return model.train(
            data=str(DATASET_YAML),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            amp=use_amp,
            cache=cache_arg,
            workers=workers,
            deterministic=False,
            project=str(RUNS_DIR),
            name=RUN_NAME,
            exist_ok=True,
            pretrained=True,
            optimizer="AdamW",
            lr0=float(os.environ.get("POKER_LR0", "0.0008")),
            lrf=0.05,
            cos_lr=True,
            warmup_epochs=1.5,
            weight_decay=0.0005,
            degrees=float(os.environ.get("POKER_DEGREES", "15")),
            fliplr=0.0,  # a mirrored rank or suit is not a real card
            scale=0.45,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.4,
            erasing=0.25,
            mosaic=0.8,
            patience=int(os.environ.get("POKER_PATIENCE", "15")),  # stop before it over-fits
            save_period=int(os.environ.get("POKER_SAVE_PERIOD", "-1")),
            plots=False,
            verbose=True,
            seed=42,
        )

    t0 = time.perf_counter()
    used_amp = amp_enabled
    try:
        run_train(used_amp)
    except Exception as exc:
        if use_gpu and used_amp:
            print(f"[train] AMP failed on GPU ({exc}); retrying on GPU with amp=False ...", flush=True)
            used_amp = False
            run_train(False)
        else:
            raise
    elapsed_sec = round(time.perf_counter() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_gpu else 0.0

    results_csv = RUNS_DIR / RUN_NAME / "results.csv"
    epoch_rows = []
    if results_csv.exists():
        with open(results_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clean = {k.strip(): v.strip() for k, v in row.items()}
                epoch_rows.append(
                    {
                        "epoch": int(float(clean.get("epoch", 0))),
                        "timeSec": round(float(clean.get("time", 0)), 1),
                        "boxLoss": round(float(clean.get("train/box_loss", 0)), 4),
                        "clsLoss": round(float(clean.get("train/cls_loss", 0)), 4),
                        "dflLoss": round(float(clean.get("train/dfl_loss", 0)), 4),
                        "precision": round(float(clean.get("metrics/precision(B)", 0)), 4),
                        "recall": round(float(clean.get("metrics/recall(B)", 0)), 4),
                        "mAP50": round(float(clean.get("metrics/mAP50(B)", 0)), 4),
                        "mAP50_95": round(float(clean.get("metrics/mAP50-95(B)", 0)), 4),
                    }
                )

    accel_label = (
        f"{gpu_name} (ROCm {hip_version.split('-')[0]})"
        if (gpu_name and hip_version)
        else (gpu_name or platform.processor() or "CPU")
    )

    run_summary = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "CPU",
            "gpuName": gpu_name,
            "hipVersion": hip_version,
            "accelLabel": accel_label,
            "backend": backend_desc,
            "peakVramGb": peak_vram_gb,
            "cpuCount": os.cpu_count(),
            "device": str(device),
            "amp": used_amp,
            "torchVersion": torch.__version__,
        },
        "hyperparams": {
            "baseModel": "YOLO11n (MIT, 2.59M params)",
            "epochs": len(epoch_rows) or epochs,
            "imgsz": imgsz,
            "batch": batch,
            "cache": str(cache_arg),
            "optimizer": "AdamW",
            "lr0": float(os.environ.get("POKER_LR0", "0.0008")),
            "cosLr": True,
        },
        "totalTimeSec": elapsed_sec,
        "bestWeights": str(RUNS_DIR / RUN_NAME / "weights" / "best.pt"),
        "epochHistory": epoch_rows,
    }
    (TEMP_ROOT / "train_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"\n[train] COMPLETE in {elapsed_sec}s on {accel_label} (peak VRAM={peak_vram_gb} GB)!", flush=True)
    if epoch_rows:
        last = epoch_rows[-1]
        best = max(epoch_rows, key=lambda r: r["mAP50"])
        print(f"  Best epoch: {best['epoch']} | mAP50={best['mAP50']} | mAP50-95={best['mAP50_95']} | P={best['precision']} | R={best['recall']}", flush=True)
        print(f"  Last epoch: {last['epoch']} | boxLoss={last['boxLoss']} | clsLoss={last['clsLoss']}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
