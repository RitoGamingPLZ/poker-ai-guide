# 賭俠 AI 牌面分析儀 — God of Gamblers II Playing Card AI (`https://poker.alanchiu.net`)

A lightweight, mobile-first playing card analyzer (PWA) that recreates the iconic ***God of Gamblers II* (*賭俠*)** cyan CRT probability screen — powered by a **YOLO11n ONNX (FP16, 5.05 MB)** model fine-tuned on **localhost GPU** and hosted globally on **Cloudflare Workers Static Assets** at **$0/month**.

- **Live App:** [`https://poker.alanchiu.net`](https://poker.alanchiu.net)
- **Hosted Website:** Pure 2-page app (`#/scan` -> `#/result`) using the native Mobile Media Capture API (`<input type="file" capture="environment">` — zero camera permission popups!).
- **This `README.md`:** Complete step-by-step educational build guide showing how the dataset was built, how the model was trained on a local **AMD Radeon RX 7800 XT** via ROCm 7.2.1, how it was packed for mobile browsers, and how it is hosted for free.

---

## Architecture & Cost Overview

```text
+-----------------------------------------------------------------------+
|                         LOCALHOST TRAINING ($0)                       |
|  Francesco Real Photos (HF) + Wikimedia Web Photos + Synthetic Peeks  |
|    -> scripts/prepare_dataset.py   (teacher-verified corner labels)   |
|    -> scripts/train_local.py       (RX 7800 XT ROCm 7.2.1, 30 epochs) |
|    -> scripts/pack_model.py        (FP16 ONNX 5.05 MB + benchmark)    |
+---------------------------------+-------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
|              CLOUDFLARE WORKERS STATIC ASSETS ($0/mo)                 |
|  Custom Domain: https://poker.alanchiu.net  (Auto DNS + HTTPS TLS)    |
|  Serves: index.html + css/js + vendor/ort/ WASM + model/ ONNX + demos |
+---------------------------------+-------------------------------------+
                                  |  Cached once via sw.js (offline PWA)
                                  v
+-----------------------------------------------------------------------+
|                    PHONE / DESKTOP BROWSER ($0/scan)                  |
|  #/scan   (Native Take Photo / Upload Photo / 3x3 Demo & Real Grid)   |
|    -> Letterbox 416x416 -> onnxruntime-web SIMD WASM (100% On-Device) |
|    -> 52-class NMS Clustering -> Dual-Corner Merge -> 2x Zoom Retry   |
|  #/result (Exact God of Gamblers II CRT Screen + Box Inspector)       |
+-----------------------------------------------------------------------+
```

| Stack | Training | Monthly Hosting | Per-Scan AI | Total / Month |
| :--- | ---: | ---: | ---: | ---: |
| **This Project (Local GPU + Cloudflare)** | **$0** | **$0** | **$0** | **$0** |
| Cloud Vision LLM API (no local model) | $0 | $0 | ~$1–$15 | ~$1–$15 |
| Dedicated Cloud GPU Server | $0–$5 | $35–$200+ | $0 | $35–$200+ |

### Cloudflare 25 MiB / File Budget

| Asset | Role | Size | Limit Margin |
| :--- | :--- | ---: | :--- |
| `vendor/ort/ort-wasm-simd-threaded.wasm` | Local WASM inference engine | 12.08 MiB | 48% of 25 MiB |
| `model/cards-yolo11n.onnx` | Local-trained 52-class FP16 model | 5.05 MiB | 20% of 25 MiB |
| `samples/` (3 studio/peek + 6 real web photos) | 3×3 demo gallery | ~0.78 MiB | 3% of 25 MiB |
| `js/`, `css/`, `index.html`, `sw.js` | Pure app & CRT SVG renderers | ~0.08 MiB | <1% of 25 MiB |

---

## Quick Start (Also Saved as T3 Code Project Scripts)

```powershell
# 1. Serve locally on http://localhost:4173
.\serve.ps1

# 2. Download diverse open-license real web card photos
python scripts\download_web_samples.py

# 3. Full localhost training pipeline (prepare dataset -> train GPU -> pack ONNX)
powershell -ExecutionPolicy Bypass -File scripts\run_train.ps1

# 4. Run automated verification suite (52 SVGs, pie charts, YOLO decoding, manifest)
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1

# 5. Build ./dist and deploy live to https://poker.alanchiu.net
powershell -ExecutionPolicy Bypass -File scripts\deploy_cf.ps1
```

---

## Module 1 — How AI Predicts Poker Cards (The Movie Analogy)

In *God of Gamblers II* (*賭俠*), a hidden camera peeks at the corner of a card and displays percentages (`78% A♠`, `20% 4♠`, `5% 10♠`). Our model works the same way:

1. **Preprocess:** Resize the photo with aspect-preserving gray padding (*letterboxing*) to `416 × 416 × 3`.
2. **Forward Pass (YOLO11n):** One nano neural network (`2.59M` parameters) outputs tensor shape `[1, 56, 3549]` — **`3,549` candidate boxes**, each with 4 box coordinates and **52 class scores** (`10C` through `QS`).
3. **Peeking-Corner NMS Clustering:** Keep anchors with `score >= 0.08`. Within each overlapping cluster (`IoU >= 0.45`), retain the **element-wise maximum score across all 52 classes** so runner-up confusion signals feed the 2nd and 3rd pie charts instead of being discarded.
4. **Dual-Corner Merge + Zoom Retry:** Opposite diagonal corner indices of the same card merge into one detection. If no card meets `0.08`, a second pass automatically runs on a 2× center-zoomed crop.

---

## Module 2 — Collecting Real Datasets & Diverse Web Samples

We combined **three complementary data sources** (all temp datasets stay in `%TEMP%\poker-training` so git stays clean):

1. **Real photographed poker cards (`Francesco/poker-cards-cxcvz` on HuggingFace):** 1,285 photos across all 52 cards (964 train / 193 val / 128 held-out test).
2. **Open-license real web photos (`scripts/download_web_samples.py`):** Fetched via Wikimedia Commons & Openverse public APIs (zero CAPTCHAs, clean attribution) for realistic multi-card hands and varied angles.
3. **Synthetic peeking-corner augmentation:** Tilted cards (`-22°..+22°`) on varied felt/wood/slate surfaces with noise, blur, and dark sleeve/hand occlusions leaving only a corner exposed.

### Why Teacher-Verified Corner Labels Matter

- `Francesco/poker-cards-cxcvz` labels the *entire card rectangle*, whereas the MIT YOLO11n base weights detect the *small corner index* (`rank + suit`).
- Mixing full-card boxes with corner-index boxes confuses the localization head.
- `scripts/prepare_dataset.py` runs the base teacher checkpoint on each real photo and **accepts only corner detections whose predicted class strictly matches a human ground-truth card label AND whose center lies inside that exact card's bounding box**.

**Resulting Dataset (`52/52` class coverage):**
- Real train: **881 photos** (`5,242` corner boxes)
- Real val: **167 photos** (`974` corner boxes)
- Real held-out test: **128 photos** (human ground-truth card labels for unbiased Base vs Trained evaluation)
- Synthetic peeking-corner train: **364 images** (`524` boxes)
- Synthetic peeking-corner val: **52 images** (`73` boxes)

---

## Module 3 — Training Locally on Windows 11 GPU (AMD Radeon RX 7800 XT)

We trained locally on an **AMD Radeon RX 7800 XT (16 GB VRAM)** using AMD's official **ROCm 7.2.1** Windows wheels (isolated in `%TEMP%\poker-rocm-venv`).

### Windows ROCm 7.2.1 Setup (RDNA 3 / `gfx1101`)

```powershell
# 1. Create Python 3.12 venv and install base dependencies + ultralytics (--no-deps)
uv venv $env:TEMP\poker-rocm-venv --python 3.12
uv pip install --python $env:TEMP\poker-rocm-venv\Scripts\python.exe pip numpy pillow opencv-python pyyaml scipy matplotlib psutil requests tqdm polars onnx onnxslim onnxruntime onnxconverter-common
uv pip install --python $env:TEMP\poker-rocm-venv\Scripts\python.exe --no-deps ultralytics ultralytics-thop

# 2. Install AMD's official Windows ROCm 7.2.1 wheels via pip (--no-deps)
$base = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
& $env:TEMP\poker-rocm-venv\Scripts\python.exe -m pip install --no-deps `
  "$base/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" `
  "$base/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" `
  "$base/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" `
  "$base/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" `
  "$base/rocm-7.2.1.tar.gz"
```

> **Tip (`uv` + `amdclang++`):** `uv` rejects AMD's console script name `amdclang++` inside `rocm_sdk_core`; standard `pip install --no-deps` installs it cleanly.

> **Windows ROCm MIOpen Fix (Why GPU Looked Idle at First):**
> On Windows, MIOpen's JIT compiler throws `miopenStatusUnknownError` (`'type_traits' file not found`) inside `BatchNorm2d`. Setting **`torch.backends.cudnn.enabled = False`** (and re-asserting it via Ultralytics callbacks) routes `Conv`/`BatchNorm` through native HIP ATen kernels with **AMP FP16** — hitting **194.3 img/s** (`batch=64`, `cache="ram"`)!

### Run Training

```powershell
$env:POKER_REQUIRE_GPU = "1"
$env:POKER_EPOCHS = "30"
$env:POKER_BATCH = "64"
$env:POKER_CACHE = "ram"
& $env:TEMP\poker-rocm-venv\Scripts\python.exe scripts\train_local.py
```

### Real Observed Training Results (`data/training-metrics.json`)

- **Hardware:** `AMD Radeon RX 7800 XT (ROCm 7.2.53211)` — native HIP (`cudnn=False`, AMP FP16)
- **Duration:** **269.0 s (~4.5 min)** for **30 epochs** (`imgsz=416`, `batch=64`, `cache="ram"`)
- **Peak VRAM:** **3.94 GB** / 16 GB (GPU validation inference: **1.5 ms/image**)
- **Best Validation Epoch (Epoch 29):** **`mAP@50 = 94.3%`**, **`mAP@50-95 = 84.2%`**, Precision `80.2%`, Recall `93.4%`

| Benchmark | Base YOLO11n (MIT) | Local RX 7800 XT Model | Change |
| :--- | ---: | ---: | ---: |
| **128 Held-Out Real Photos — Recall** | 34.0% | **54.8%** | **+20.8 pts** |
| **128 Held-Out Real Photos — Precision** | 47.6% | **100.0%** (0 FP vs 204) | **+52.4 pts** |
| **128 Held-Out Real Photos — F1** | 39.7% | **70.8%** | **+31.1 pts** |
| **Peeking Corner Homage (`A♠`)** | 60.1% | **91.8%** | **+31.7 pts** |
| **Independent Web Eval Photo (`eval-01-as`)** | 0/1 | **1/1** | **+100%** |

> **Real-World Class-Imbalance Lesson:** Francesco's real dataset has fewer `2–5` cards than `6–A`, so recall on rare low-rank cards (such as `4S` on a hand-held web photo) can dip even as overall real-photo F1 jumps +31.1 pts. Adding more real `2–5` photos or oversampling rare classes is the natural next upgrade.

### Typical Training Time Comparison (`YOLO11n`, `416×416`)

| Scenario | Dataset Size | RX 7800 XT GPU | Ryzen 7 7700X CPU |
| :--- | :--- | :--- | :--- |
| **Fine-tuning (30 epochs)** | ~1,250 images | **~4.5 min** | ~30–45 min |
| **Medium run (50–100 epochs)** | 5,000–10,000 images | ~20–50 min | 4–10 hrs |
| **Large multi-deck (100 epochs, `640`)** | 20,000+ images | ~1.5–3 hrs | 12–24+ hrs |

---

## Module 4 — Packing & Optimizing for Mobile Browsers (ONNX + WASM)

Mobile browsers run **ONNX** via **`onnxruntime-web@1.21.0`** (`vendor/ort/`).

```powershell
& $env:TEMP\poker-rocm-venv\Scripts\python.exe scripts\pack_model.py
```

### Real Export Benchmark: FP32 vs FP16 vs INT8

| Format | Size | Avg CPU | Sample Match | WASM Ops | Recommendation |
| :--- | ---: | ---: | :---: | :--- | :--- |
| **FP32 (`416×416`)** | 10.01 MB | 8.2 ms | 5/6 | Safe ops | Fast, but 2× larger download |
| **FP16 (`416×416`, `keep_io_types=True`)** | **5.05 MB** | **7.7 ms** | **5/6** | **Safe ops** | **DEPLOYED** — half the bytes, fastest, identical accuracy |
| **Dynamic INT8 (`416×416`)** | 2.74 MB | 18.3 ms | 4/6 | `ConvInteger`, `DynamicQuantizeLinear` | Slower, lower accuracy, unsafe WASM ops |

### Two Crucial `onnxruntime-web` Browser Gotchas

1. **No COOP/COEP headers needed:** Using `ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true;` avoids `SharedArrayBuffer` restrictions on static hosts and mobile Safari.
2. **Use an absolute `wasmPaths` URL:** Passing relative `'./vendor/ort/'` causes ONNX Runtime 1.21 to resolve it against `import.meta.url` (`/vendor/ort/vendor/ort/`). Always use:
   ```js
   ort.env.wasm.wasmPaths = new URL('./vendor/ort/', window.location.href).href;
   ```

---

## Module 5 — Mobile-First PWA & Exact Movie CRT UI

- **Mobile Media Capture API (No Camera Permission Popup!):** Instead of calling `getUserMedia()` (which asks for live stream permissions and fails on plain LAN HTTP), `#/scan` uses native HTML5 inputs:
  - **TAKE PHOTO:** `<input type="file" accept="image/*" capture="environment">` — launches the phone's real camera app with autofocus/macro and immediately analyzes the shot.
  - **UPLOAD PHOTO:** `<input type="file" accept="image/*">` — opens the photo library or desktop file picker (plus drag-and-drop).
- **Exact *God of Gamblers II* Outcome (`#/result`):**
  - Bright aqua/cyan CRT screen (`#6fd3dd`) with subtle scanlines & monitor bezel
  - All 52 hand-crafted vintage SVG cards (`js/cardRenderer.js`, including the ornate filigree `A♠`, `4♠`, condensed-10 `10♠`, and court cards)
  - Blue (`#1f4cc9`) / Red (`#ba332b`) SVG pie charts with chunky 8-bit yellow pixel digits (`#ddd068`, `js/pieRenderer.js`)
  - Toggleable HK Cantonese/Traditional Chinese subtitles (`js/subtitle.js`), authentic `"precentage"` prop typo (`FILM TYPO`), optional Web Audio CRT beeps (`SOUND`), multi-card switcher pills, and bounding-box `INSPECT` overlay
- **Offline PWA (`sw.js`):** Caches the ONNX weights, WASM runtime, and 3×3 sample grid locally after first visit.
- **Optional BYOK Cloud Fallback (`js/cloudFallback.js`):** Toggle Gemini 2.5 Flash-Lite inside `⚙ Settings` using your own API key (stored only in `localStorage`, OFF by default; images resized to 512px JPEG).

---

## Module 6 — Hosting on Cloudflare (`https://poker.alanchiu.net`)

**Cloudflare Workers Static Assets** serves the app globally over HTTPS at **$0/month** with a **25 MiB per-file limit**.

### `wrangler.jsonc`

```jsonc
{
  "name": "poker-ai-guide",
  "compatibility_date": "2025-12-01",
  "routes": [{ "pattern": "poker.alanchiu.net", "custom_domain": true }],
  "workers_dev": true,
  "assets": {
    "directory": "./dist",
    "not_found_handling": "single-page-application"
  }
}
```

### Build & Deploy

```powershell
# Build clean ./dist (app runtime only, verifies every file < 25 MiB)
node scripts\build_dist.mjs

# Deploy and auto-provision DNS + SSL certificate for poker.alanchiu.net
npx --yes wrangler@4 deploy
```

### Repository Structure

```text
index.html                  # App shell (2 pages: #/scan, #/result)
manifest.webmanifest, sw.js # PWA install + offline caching (gogi-card-ai-v4)
_headers, wrangler.jsonc    # Cloudflare Workers Static Assets & custom domain
css/                        # base.css, scan.css, result.css
js/                         # app.js, scanView.js, resultView.js, detector.js,
                            # cardRenderer.js, pieRenderer.js, subtitle.js, audio.js,
                            # cloudFallback.js
model/                      # cards-yolo11n.onnx (5.05 MB FP16), classes.json
vendor/ort/                 # Local onnxruntime-web@1.21.0 SIMD WASM runtime
samples/                    # 3 studio/peek + 6 real Wikimedia Commons photos + manifest
data/training-metrics.json  # Saved localhost RX 7800 XT 30-epoch training & ONNX logs
scripts/                    # download_web_samples.py, prepare_dataset.py, train_local.py,
                            # pack_model.py, build_dist.mjs, run_*.ps1, deploy_cf.ps1
tests/verify_logic.mjs      # Automated unit checks (52 cards, 24 pies, YOLO, manifest)
```
