# 賭俠 AI 牌面分析儀 — Educational Poker Card AI (`https://poker.alanchiu.net`)

A lightweight, mobile-first web app (PWA) **and step-by-step educational build guide** inspired by *God of Gamblers II* (*賭俠*). It shows how to collect real playing card photos, train a compact **YOLO11n** model **locally on localhost**, pack it into **~5 MB FP16 ONNX**, and host it globally on **Cloudflare Workers Static Assets** at **$0/month**.

## Live Pages

- **`#/scan`** — Mobile camera / upload scanner + curated real web card gallery (`samples/manifest.json`)
- **`#/result`** — Exact 1:1 recreation of the *God of Gamblers II* cyan CRT probability screen (52 vintage SVG cards, blue/red pie charts with 8-bit yellow pixel digits, Cantonese subtitles, multi-card switcher, and bounding-box `INSPECT` overlay)
- **`#/guide`** — Interactive 6-chapter tutorial with live training charts (`data/training-metrics.json`), FP32/FP16/INT8 comparison table, copyable commands, and one-tap `"TEST IN SCANNER →"` sample cards

## Documentation

- [Project Outline & Cost Budget](docs/OUTLINE.md)
- [Step-by-Step Training & Hosting Guide](docs/GUIDE.md)

## Quick Commands (also saved as T3 Code Project Scripts)

```powershell
# 1. Serve locally on http://localhost:4173
.\serve.ps1

# 2. Download diverse real web card photos (Wikimedia Commons / Openverse)
python scripts\download_web_samples.py

# 3. Full localhost training pipeline (prepare dataset -> train YOLO11n -> pack ONNX)
powershell -ExecutionPolicy Bypass -File scripts\run_train.ps1

# 4. Run automated verification suite (52 SVGs, pie charts, YOLO decoding, manifest)
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1

# 5. Build ./dist and deploy live to https://poker.alanchiu.net
powershell -ExecutionPolicy Bypass -File scripts\deploy_cf.ps1
```

## Architecture & $0 Cost

- **Inference:** 100% on-device via `onnxruntime-web@1.21.0` single-threaded SIMD WASM (`vendor/ort/`). No COOP/COEP headers required.
- **Model:** Locally fine-tuned YOLO11n FP16 ONNX (`model/cards-yolo11n.onnx`, 52 classes, `imgsz=416`).
- **Hosting:** Cloudflare Workers Static Assets (`wrangler.jsonc`), custom domain `poker.alanchiu.net` (auto DNS + TLS HTTPS). Every file sits comfortably under Cloudflare's **25 MiB per-file limit**.
- **Optional fallback:** Bring-your-own-key **Gemini 2.5 Flash-Lite** inside `⚙ Settings` (OFF by default; stored only in `localStorage`).
