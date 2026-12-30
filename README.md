# 賭俠 AI 牌面分析儀 — God of Gamblers II Playing Card AI (`https://poker.alanchiu.net`)

A lightweight, mobile-first playing card analyzer (PWA) that recreates the iconic ***God of Gamblers II* (*賭俠*)** cyan CRT probability screen — powered by a **YOLO11n ONNX (FP16, 5.05 MB)** model fine-tuned on **localhost GPU** and hosted globally on **Cloudflare Workers Static Assets** at **$0/month**.

- **Live App:** [`https://poker.alanchiu.net`](https://poker.alanchiu.net)
- **Hosted Website:** Pure 2-page app (`#/scan` -> `#/result`) using the native Mobile Media Capture API (`<input type="file">` — zero camera permission popups!).
- **This `README.md`:** Complete step-by-step educational build guide showing how the dataset was built, how the model was trained on a local **AMD Radeon RX 7800 XT** via ROCm 7.2.1, how it was packed for mobile browsers, and how it is hosted for free.

---

## Architecture & Cost Overview

```text
+-----------------------------------------------------------------------+
|                         LOCALHOST TRAINING ($0)                       |
|  Francesco Real Photos (HF) + Wikimedia Web Photos + Synthetic Peeks  |
|    -> scripts/prepare_dataset.py   (teacher-verified corner labels)   |
|    -> scripts/train_local.py       (RX 7800 XT ROCm 7.2.1, 60 epochs) |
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
| `model/cards-yolo11n-v2.onnx` | Local-trained 52-class FP16 model | 5.05 MiB | 20% of 25 MiB |
| `samples/` (3 studio/peek + 6 real web photos) | 3×3 demo gallery | ~0.78 MiB | 3% of 25 MiB |
| `js/`, `css/`, `index.html`, `sw.js` | Pure app & CRT SVG renderers | ~0.08 MiB | <1% of 25 MiB |

---

## Quick Start (Also Saved as T3 Code Project Scripts)

```powershell
# 1. Serve locally on http://localhost:4173 with hot reload
#    ($env:HOT = "0" turns it off, to test the service worker and offline mode)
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

We combined **three complementary data sources** (all temp datasets stay in `%LOCALAPPDATA%\poker-ai-guide\poker-training` so git stays clean):

1. **Real photographed poker cards (`Francesco/poker-cards-cxcvz` on HuggingFace):** 1,285 photos across all 52 cards (964 train / 193 val / 128 held-out test).
2. **Open-license real web photos (`scripts/download_web_samples.py`):** Fetched via Wikimedia Commons & Openverse public APIs (zero CAPTCHAs, clean attribution) for realistic multi-card hands and varied angles.
3. **Synthetic peeking-corner augmentation:** Tilted cards (`-22°..+22°`) on varied felt/wood/slate surfaces with noise, blur, and dark sleeve/hand occlusions leaving only a corner exposed.

### Why Teacher-Verified Corner Labels Matter

- `Francesco/poker-cards-cxcvz` labels the *entire card rectangle*, whereas the MIT YOLO11n base weights detect the *small corner index* (`rank + suit`).
- **The dataset ships with wrong names.** Its labels for ranks 10, 2, 3, 4 and 5 are shifted by two classes (a box named `2 Trefoils` holds a 3♥). `prepare_dataset.py` corrects them (`LABEL_FIX`). Without that, the teacher check silently throws those cards away and the model learns to ignore them, so the script now stops if any card has too few real boxes.
- Mixing full-card boxes with corner-index boxes confuses the localization head.
- `scripts/prepare_dataset.py` runs the base teacher checkpoint on each real photo and **accepts only corner detections whose predicted class strictly matches a human ground-truth card label AND whose center lies inside that exact card's bounding box**.

**Resulting Dataset (`52/52` class coverage):**
- Real train: **938 photos** (`8,937` corner boxes)
- Real val: **188 photos** (`1,691` corner boxes)
- Real held-out test: **128 photos** (human ground-truth card labels for unbiased Base vs Trained evaluation)
- Synthetic peeking-corner train: **364 images** (`524` boxes)
- Synthetic peeking-corner val: **52 images** (`73` boxes)

---

## Module 3 — Training Locally on Windows 11 GPU (AMD Radeon RX 7800 XT)

We trained locally on an **AMD Radeon RX 7800 XT (16 GB VRAM)** using AMD's official **ROCm 7.2.1** Windows wheels (isolated in `%LOCALAPPDATA%\poker-ai-guide\poker-rocm-venv`).

### Windows ROCm 7.2.1 Setup (RDNA 3 / `gfx1101`)

```powershell
# 1. Create Python 3.12 venv and install base dependencies + ultralytics (--no-deps)
uv venv $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv --python 3.12
uv pip install --python $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe pip numpy pillow opencv-python pyyaml scipy matplotlib psutil requests tqdm polars onnx onnxslim onnxruntime onnxconverter-common
uv pip install --python $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe --no-deps ultralytics ultralytics-thop

# 2. Install AMD's official Windows ROCm 7.2.1 wheels via pip (--no-deps)
$base = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
& $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe -m pip install --no-deps `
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
$env:POKER_EPOCHS = "60"
$env:POKER_BATCH = "64"
$env:POKER_CACHE = "ram"
& $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe scripts\train_local.py
```

### Real Observed Training Results (`data/training-metrics.json`)

- **Hardware:** `AMD Radeon RX 7800 XT (ROCm 7.2.53211)` — native HIP (`cudnn=False`, AMP FP16)
- **Duration:** 435 s for 60 epochs, peak VRAM 3.96 GB
- **Best validation epoch (60):** mAP@50 90.9%, mAP@50-95 79.4%. Validation labels come from the base model, so treat this as a training signal, not as accuracy.

**Accuracy**, from `scripts/benchmark_model.py`: the shipped ONNX file on 128 held-out photos (555 cards, human labels with the naming bug corrected), at 25% confidence:

| | Base YOLO11n | First training run (wrong labels) | Shipped |
| :--- | ---: | ---: | ---: |
| Cards found (recall) | 53.3% | 52.4% | **83.8%** |
| Reads that are right (precision) | 76.1% | 100% | **100.0%** |
| Photos with every card found | 14.1% | 0% | **56.2%** |
| Ranks 2, 3, 4, 5 and 10 | works | **about 0%** | works |

The test photos come from the same source as the training photos (same decks, similar tables), so expect lower numbers on unfamiliar decks. Weakest ranks: 5 (71.4%), 4 (79.1%) and K (81.4%), measured at the app's 8% floor.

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
& $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe scripts\pack_model.py
```

### Real Export Benchmark: FP32 vs FP16 vs INT8

| Format | Size | Avg CPU | Sample Match | WASM Ops | Recommendation |
| :--- | ---: | ---: | :---: | :--- | :--- |
| **FP32 (`416×416`)** | 10.01 MB | 8.8 ms | 4/6 | Safe ops | Fast, but 2× larger download |
| **FP16 (`416×416`, `keep_io_types=True`)** | **5.05 MB** | **8.2 ms** | **4/6** | **Safe ops** | **DEPLOYED** — half the bytes, same accuracy |
| **Dynamic INT8 (`416×416`)** | 2.74 MB | 17.0 ms | 4/6 | `ConvInteger`, `DynamicQuantizeLinear` | Slower, unsafe WASM ops |

### Two Crucial `onnxruntime-web` Browser Gotchas

1. **No COOP/COEP headers needed:** Using `ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true;` avoids `SharedArrayBuffer` restrictions on static hosts and mobile Safari.
2. **Use an absolute `wasmPaths` URL:** Passing relative `'./vendor/ort/'` causes ONNX Runtime 1.21 to resolve it against `import.meta.url` (`/vendor/ort/vendor/ort/`). Always use:
   ```js
   ort.env.wasm.wasmPaths = new URL('./vendor/ort/', window.location.href).href;
   ```

---

## Module 5 — Mobile-First PWA & Exact Movie CRT UI

- **Mobile Media Capture API (No Camera Permission Popup!):** Instead of calling `getUserMedia()` (which asks for live stream permissions and fails on plain LAN HTTP), `#/scan` uses a native file input:
  - One button, `<input type="file" accept="image/*">`: the phone itself offers camera or photo library. Drag and drop works on desktop.
- **The film's screen (`#/result`):** full-screen blue, three rows of card, caption and pie, 71×96 pixel-art card images (`cards/`), bitmap digits (`js/pixelFont.js`) and subtitles that wrap between phrases. With several cards in a photo, it shows the one the model is surest of.
- **Old television (`js/crt.js`, `css/base.css`):** static, scanlines, a slow rolling band, and a coloured dent that follows the mouse (on a touchscreen, the pressing finger), drags and heals. The noise is one 128px tile moved by CSS, and it holds still for people who ask for reduced motion.
- **Language and lettering:** Traditional Chinese by default, English only when the browser lists English and no Chinese (`js/i18n.js`). After changing Chinese text, run `scripts/build_fonts.py` to rebuild the small web fonts.
- **Voice (`js/voice.js`):** the subtitle is read in Cantonese by the device's own speech engine. It plays once with each result. The speaker button at the top right turns it off or on, and the choice is remembered. Silent where the device has no Hong Kong voice.
- **Offline PWA (`sw.js`):** Caches the ONNX weights, WASM runtime, and 3×3 sample grid locally after first visit.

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
manifest.webmanifest, sw.js # PWA install + offline caching (gogi-card-ai-v6)
_headers, wrangler.jsonc    # Cloudflare Workers Static Assets & custom domain
css/                        # base.css, scan.css, result.css
js/                         # app.js, scanView.js, resultView.js, detector.js, crt.js, voice.js,
                            # cardRenderer.js, pieRenderer.js, pixelFont.js,
                            # subtitle.js, i18n.js
cards/                      # 52 card images, 71x96 PNG (sources in cards/README.md)
icons/                      # App icons, cut from the film's peeking shot
fonts/                      # Subset web fonts (OFL)
model/                      # cards-yolo11n-v2.onnx (5.05 MB FP16), classes.json
vendor/ort/                 # Local onnxruntime-web@1.21.0 SIMD WASM runtime
samples/                    # 4 film stills (copyright of the film's owners), 3 studio/peek + 6 real Wikimedia Commons photos + manifest
data/benchmark.json         # Shipped model on held-out photos (scripts/benchmark_model.py)
data/training-metrics.json  # Saved localhost RX 7800 XT 60-epoch training & ONNX logs
scripts/                    # download_web_samples.py, prepare_dataset.py, train_local.py,
                            # pack_model.py, benchmark_model.py, poker_paths.py, build_fonts.py,
                            # build_dist.mjs, node.ps1, run_*.ps1, deploy_cf.ps1
tests/verify_logic.mjs      # Automated unit checks (52 cards, 24 pies, YOLO, manifest)
```
