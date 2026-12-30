# Project Outline — 賭俠 AI 牌面分析儀 (`poker.alanchiu.net`)

An educational, open-source, zero-cost-to-host project that turns the iconic ***God of Gamblers II* (*賭俠*)** probability screen into a **real, locally trained, on-device playing card AI analyzer** hosted globally on Cloudflare Workers Static Assets.

## Vision & Goals

1. **Teach by building**: Show step by step how modern vision AI works — from collecting real photos and training a detector on **localhost**, to packing it for mobile browsers, to hosting it on a custom domain at **$0/month**.
2. **Exact movie nostalgia**: Recreate the 1990 Hong Kong CRT cyan screen (`#6fd3dd`), ornate vintage cards, `"The percentage / precentage of this card"` typography, blue/red pie charts, chunky 8-bit yellow pixel digits, and Cantonese subtitles.
3. **Ultra-lightweight & private**: Run **YOLO11n ONNX (FP16, ~5 MB)** directly on the user's phone via `onnxruntime-web` WASM. Photos never leave the device.
4. **$0 ongoing cost**: Zero GPU servers, zero per-scan API bills, free global HTTPS hosting under Cloudflare's 25 MiB per-file static asset limit.

## 6-Module Curriculum Roadmap

| Module | Topic | Deliverable | Cost |
| :--- | :--- | :--- | :--- |
| **1. Concept** | How AI reads poker cards (probabilities vs certainty) | Movie analogy + 52-class logits explanation | $0 |
| **2. Data** | Curating real poker card photos + peeking-corner augmentation | `scripts/download_web_samples.py` + `scripts/prepare_dataset.py` | $0 |
| **3. Local Training** | Fine-tuning YOLO11n on RX 7800 XT GPU (ROCm 7.2.1, 30 epochs, 4.5 min) | `scripts/train_local.py` + `data/training-metrics.json` | $0 |
| **4. Mobile Packing** | Exporting & comparing FP32 vs FP16 vs INT8 ONNX for WASM | `scripts/pack_model.py` + `model/cards-yolo11n.onnx` | $0 |
| **5. Zero-Build PWA** | Mobile camera/upload UI, CRT outcome screen, offline caching | `index.html`, `js/*`, `css/*`, `sw.js` | $0 |
| **6. Cloudflare Host** | Deploying Static Assets + custom domain `poker.alanchiu.net` | `scripts/build_dist.mjs`, `wrangler.jsonc`, live QA | $0/mo |

## Architecture Diagram

```text
+-----------------------------------------------------------------------+
|                         LOCALHOST TRAINING                            |
|  Francesco Real Photos (HF) + Web Card Photos + Synthetic Peeks       |
|         -> scripts/prepare_dataset.py  (teacher-verified corners)     |
|         -> scripts/train_local.py      (RX 7800 XT ROCm 7.2.1 GPU)    |
|         -> scripts/pack_model.py       (ONNX FP16 + WASM verify)      |
+---------------------------------+-------------------------------------+
                                  |  model/cards-yolo11n.onnx (~5 MB)
                                  |  model/classes.json + metrics JSON
                                  v
+-----------------------------------------------------------------------+
|              CLOUDFLARE WORKERS STATIC ASSETS ($0/mo)                 |
|  Custom Domain: https://poker.alanchiu.net  (Auto DNS + TLS HTTPS)    |
|  Serves: HTML/CSS/JS + vendor/ort/ WASM + model/ ONNX + samples/      |
+---------------------------------+-------------------------------------+
                                  |  Downloaded once, cached by sw.js
                                  v
+-----------------------------------------------------------------------+
|                    USER'S PHONE / DESKTOP BROWSER                     |
|  #/scan   (Camera / Upload / Real Demo Gallery)                       |
|     -> Letterbox 416x416 -> onnxruntime-web WASM (100% On-Device)     |
|     -> 52-class NMS Clustering -> Dual-Corner Card Merge              |
|  #/result (Exact God of Gamblers II CRT Screen + Inspector)           |
|  #/guide  (Interactive 6-Chapter Tutorial + Live Training Charts)     |
+-----------------------------------------------------------------------+
```

## File-Size Budget (Cloudflare 25 MiB / File Limit)

| Asset | Role | Approx. Size | Limit Margin |
| :--- | :--- | ---: | :--- |
| `vendor/ort/ort-wasm-simd-threaded.wasm` | Local WASM inference engine | 12.1 MiB | 48% of 25 MiB |
| `model/cards-yolo11n.onnx` | Trained 52-class FP16 model | 5.05 MiB | 20% of 25 MiB |
| `samples/` (Studio + Real web photos) | Demo gallery images | ~0.8 MiB | 3% of 25 MiB |
| `js/`, `css/`, `data/`, `index.html` | App, CRT renderers & guide | ~0.12 MiB | <1% of 25 MiB |

## Cost Comparison (10,000 Scans / Month)

| Stack | Training | Monthly Hosting | Per-Scan AI | Total / Month |
| :--- | ---: | ---: | ---: | ---: |
| **This Project (Local + Cloudflare)** | **$0** | **$0** | **$0** | **$0** |
| Paid GPU Training + Cloudflare | $1–$5 one-time | $0 | $0 | $0 |
| Cloud Vision LLM API (no local model) | $0 | $0 | ~$1–$15 | ~$1–$15 |
| Dedicated Cloud GPU Server | $0–$5 | $35–$200+ | $0 | $35–$200+ |
