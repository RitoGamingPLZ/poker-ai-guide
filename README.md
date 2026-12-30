# 賭俠 AI 牌面分析儀 — God of Gamblers II Playing Card AI (`https://poker.alanchiu.net`)

A lightweight, mobile-first playing card analyzer (PWA) that recreates the iconic ***God of Gamblers II* (*賭俠*)** cyan CRT probability screen — powered by a **YOLO11n FP16 model (`cards-yolo11n-v2.ort`, `5.40 MiB`)** fine-tuned on **localhost GPU** and executed entirely on-device by a **custom minimal ONNX Runtime Web WASM (`0.92 MiB` raw / `0.27 MiB` Brotli)**, hosted on **Cloudflare Workers Static Assets** at **$0/month**.

- **Live App:** [`https://poker.alanchiu.net`](https://poker.alanchiu.net)
- **Hosted Website:** Pure 2-screen app (`#/scan` -> `#/result`) using a single native `<input type="file" accept="image/*">` button (zero camera permission popups!).
- **This `README.md`:** Complete step-by-step educational build guide covering dataset construction, the upstream dataset label bug fix, local **AMD Radeon RX 7800 XT (ROCm 7.2.1)** training, compiling the **`0.92 MiB` minimal ORT WASM runtime**, the movie CRT UI, and free Cloudflare hosting.

---

## Architecture & Cost Overview

```text
+-----------------------------------------------------------------------+
|                         LOCALHOST TRAINING ($0)                       |
|  Francesco Real Photos (HF) + Wikimedia Web Photos + Synthetic Peeks  |
|    -> scripts/prepare_dataset.py    (label fix + teacher corners)     |
|    -> scripts/train_local.py        (RX 7800 XT ROCm 7.2.1, 60 ep)    |
|    -> scripts/pack_model.py         (FP16 ONNX -> Runtime .ort 5.4MB) |
|    -> scripts/benchmark_model.py    (128 held-out human-GT photos)    |
|                                                                       |
|  One-time engine build (only rebuild if architecture/opset changes):  |
|    -> scripts/build_minimal_ort.ps1 (18-op ORT v1.21.0 -> 0.92 MiB)   |
+---------------------------------+-------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
|              CLOUDFLARE WORKERS STATIC ASSETS ($0/mo)                 |
|  Custom Domain: https://poker.alanchiu.net  (Auto DNS + HTTPS TLS)    |
|  Serves: index.html + css/js + cards/ (52 PNG) + fonts/ (OFL subset)  |
|          + vendor/ort/min-v1/ (0.92 MiB) + model/*.ort (5.40 MiB)     |
|          + samples/ (3 featured + 6 extra real photos)                |
+---------------------------------+-------------------------------------+
                                  |  Cached once via sw.js (offline PWA)
                                  v
+-----------------------------------------------------------------------+
|                    PHONE / DESKTOP BROWSER ($0/scan)                  |
|  #/scan   (Single Native Photo Button / Drop / 3 Featured Samples)    |
|    -> Letterbox 416x416 -> Custom Minimal ORT WASM (100% On-Device)   |
|    -> 52-class NMS Clustering -> Dual-Corner Merge -> 2x Zoom Retry   |
|  #/result (Movie CRT Screen: 3 Rows + Pixel Cards + Cantonese Voice)  |
+-----------------------------------------------------------------------+
```

| Stack | Training | Monthly Hosting | Per-Scan AI | Total / Month |
| :--- | ---: | ---: | ---: | ---: |
| **This Project (Local GPU + Cloudflare)** | **$0** | **$0** | **$0** | **$0** |
| Cloud Vision LLM API (no local model) | $0 | $0 | ~$1–$15 | ~$1–$15 |
| Dedicated Cloud GPU Server | $0–$5 | $35–$200+ | $0 | $35–$200+ |

### Cloudflare 25 MiB / File Budget

| Asset | Role | Raw Size | Brotli q11 | % of 25 MiB Limit |
| :--- | :--- | ---: | ---: | ---: |
| `model/cards-yolo11n-v2.ort` | Local-trained 52-class FP16 Runtime `.ort` model | 5.40 MiB | 4.44 MiB | 21.6% |
| `vendor/ort/min-v1/ort-wasm-simd-threaded.wasm` | Custom minimal WASM engine (18 ops; was `12.08 MiB`) | **0.92 MiB** | **0.27 MiB** | **3.7%** |
| `samples/` (3 studio/peek + 6 Wikimedia real photos) | Demo gallery (3 featured on `#/scan`) | 0.79 MiB | — | 3.2% |
| `fonts/` (3 subset OFL `.woff` + licenses) | English & Traditional Chinese movie fonts | 0.07 MiB | — | <1% |
| `vendor/ort/*.mjs` (`ort.wasm.min.mjs` + `min-v1/*.mjs`) | JS loader & Emscripten glue | 0.06 MiB | 0.02 MiB | <1% |
| `cards/` (52 PNGs, 71×96 px) | Movie-style pixel card faces & CC0 courts | 0.04 MiB | — | <1% |
| `js/`, `css/`, `index.html`, `sw.js`, `manifest`, `icon` | Pure app shell & CRT effects | 0.04 MiB | — | <1% |

---

## Quick Start (Also Saved as T3 Code Project Scripts)

```powershell
# 1. Serve locally on http://localhost:4173 with hot reload
#    ($env:HOT = "0" turns it off, to test the service worker and offline mode)
.\serve.ps1

# 2. Download diverse open-license real web card photos
python scripts\download_web_samples.py

# 3. Full localhost training pipeline (prepare -> train GPU -> pack .ort -> benchmark)
powershell -ExecutionPolicy Bypass -File scripts\run_train.ps1

# 4. Run automated verification suite (52 PNGs, pies, YOLO, i18n/fonts, WASM size, benchmark)
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1

# 5. Build ./dist and deploy live to https://poker.alanchiu.net
powershell -ExecutionPolicy Bypass -File scripts\deploy_cf.ps1

# Optional (only if changing model architecture, opset, or quantization):
# Rebuild custom minimal ORT v1.21.0 WASM into vendor/ort/min-v1/ using Docker
powershell -ExecutionPolicy Bypass -File scripts\build_minimal_ort.ps1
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

We combined **three complementary data sources** (all training data stays in `%LOCALAPPDATA%\poker-ai-guide\poker-training`, configurable via `POKER_HOME` in `scripts/poker_paths.py`, so git stays clean):

1. **Real photographed poker cards (`Francesco/poker-cards-cxcvz` on HuggingFace):** 1,285 photos across all 52 cards (964 train / 193 val / 128 held-out test).
2. **Open-license real web photos (`scripts/download_web_samples.py`):** Fetched via Wikimedia Commons & Openverse public APIs (zero CAPTCHAs, clean attribution) for realistic multi-card hands and varied angles.
3. **Synthetic peeking-corner augmentation:** Tilted cards (`-22°..+22°`) on varied felt/wood/slate surfaces with noise, blur, and dark sleeve/hand occlusions leaving only a corner exposed.

### Why Teacher-Verified Corner Labels Matter (and the Upstream Label Bug)

- `Francesco/poker-cards-cxcvz` labels the *entire card rectangle*, whereas the MIT YOLO11n base weights detect the *small corner index* (`rank + suit`).
- **The dataset ships with shifted names:** Its labels for ranks `10, 2, 3, 4, 5` are shifted by two classes starting at a bogus `"59"` category (e.g., a box named `2 Trefoils` actually holds a `3♥`). `scripts/prepare_dataset.py` corrects them (`LABEL_FIX`). Without that fix, the teacher verification silently drops those 5 ranks and the model learns to ignore them — `prepare_dataset.py` now stops with an error if any card has too few real boxes.
- Mixing full-card boxes with corner-index boxes confuses the localization head.
- `scripts/prepare_dataset.py` runs the base teacher checkpoint on each real photo and **accepts only corner detections whose predicted class strictly matches a corrected human ground-truth card label AND whose center lies inside that exact card's bounding box**.

**Resulting Dataset (`52/52` class coverage):**
- Real train: **938 photos** (`8,937` corner boxes)
- Real val: **188 photos** (`1,691` corner boxes)
- Real held-out test: **128 photos** (`555` cards, corrected human ground-truth labels)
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
> On Windows, MIOpen's JIT compiler throws `miopenStatusUnknownError` (`'type_traits' file not found`) inside `BatchNorm2d`. Setting **`torch.backends.cudnn.enabled = False`** (and re-asserting it via Ultralytics callbacks) routes `Conv`/`BatchNorm` through native HIP ATen kernels with **AMP FP16** — hitting **~194 img/s** (`batch=64`, `cache="ram"`)!

### Run Training

```powershell
$env:POKER_REQUIRE_GPU = "1"
$env:POKER_EPOCHS = "60"
$env:POKER_BATCH = "64"
$env:POKER_CACHE = "ram"
& $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe scripts\train_local.py
```

### Real Observed Training Results (`data/training-metrics.json` & `data/benchmark.json`)

- **Hardware:** `AMD Radeon RX 7800 XT (ROCm 7.2.53211)` — native HIP (`cudnn=False`, AMP FP16)
- **Duration:** `434.8 s` (~7.2 min) for **60 epochs** (`imgsz=416`, `batch=64`, `cache="ram"`), peak VRAM `3.96 GB`
- **Best validation epoch (60):** `mAP@50 = 90.9%`, `mAP@50-95 = 79.4%`. (Validation labels come from the base teacher model, so treat this as a training signal rather than final accuracy.)

**Held-out accuracy** from `scripts/benchmark_model.py` — the shipped **`cards-yolo11n-v2.ort`** on **128 held-out photos** (`555` cards, human labels with the naming bug corrected):

| Metric | Base YOLO11n (`@25%`) | v1 Run (wrong labels) | Shipped `v2.ort` (`@25%`) | Shipped `v2.ort` (`@8%` app floor) |
| :--- | ---: | ---: | ---: | ---: |
| Cards found (recall) | 53.3% | 52.4% | **83.8%** | **89.4%** |
| Reads that are right (precision) | 76.1% | 100.0% | **100.0%** | **99.8%** (1 FP) |
| F1 score | 62.7% | — | **91.2%** | **94.3%** |
| Photos with every card found | 14.1% | 0% | **56.2%** | **66.4%** |
| Top card correct | 84.4% | — | **99.2%** | **99.2%** |
| Ranks `2, 3, 4, 5, 10` | works | ~0% | **works** | **works** |

*The test photos come from the same source as the training photos (same decks, similar tables), so expect lower recall on unfamiliar decks. Weakest ranks at the app's 8% floor: `5` (71.4%), `4` (79.1%), and `K` (81.4%).*

### Typical Training Time Comparison (`YOLO11n`, `416×416`)

| Scenario | Dataset Size | RX 7800 XT GPU | Ryzen 7 7700X CPU |
| :--- | :--- | :--- | :--- |
| **Fine-tuning (30 epochs)** | ~1,250 images | ~4.5 min | ~30–45 min |
| **Fine-tuning (60 epochs, `v2`)** | 1,302 train imgs (`938` real + `364` synth) | **~7.2 min** | ~60–90 min |
| **Medium run (50–100 epochs)** | 5,000–10,000 images | ~20–50 min | 4–10 hrs |
| **Large multi-deck (100 epochs, `640`)** | 20,000+ images | ~1.5–3 hrs | 12–24+ hrs |

---

## Module 4 — Packing the Model & Custom Minimal ORT WASM (`12.08 MiB → 0.92 MiB`)

### Step 4A — Export FP32 / FP16 / INT8 ONNX & Convert to Runtime `.ort`

`scripts/pack_model.py` exports three ONNX precision variants from `best.pt`, benchmarks them, converts **FP16** to **Runtime-optimized ORT format (`.ort`)**, and verifies all required operators are compiled into `vendor/ort/min-v1/`:

```powershell
& $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe scripts\pack_model.py
```

| ONNX Export Variant | Size | Avg CPU | Sample Match | WASM Ops | Status |
| :--- | ---: | ---: | :---: | :--- | :--- |
| **FP32 (`416×416`)** | 10.01 MB | 8.8 ms | 4/6 | Safe ops | Fast, but 2× larger download |
| **FP16 (`416×416`, `keep_io_types=True`)** | **5.05 MB** | **8.2 ms** | **4/6** | **Safe ops** | **Selected** → converted to `5.40 MiB` `.ort` |
| **Dynamic INT8 (`416×416`)** | 2.74 MB | 17.0 ms | 4/6 | `ConvInteger`, `DynamicQuantizeLinear` | Slower, unsafe WASM ops |

> **Why `--optimization_style Runtime --enable_type_reduction` instead of `Fixed`?**
> Using `Fixed` constant-folds FP16 initializers back into FP32, doubling `.ort` from `5.40 MiB` to **`10.32 MiB`**. Using **`Runtime`** keeps FP16 weights compact at **`5.40 MiB`** (`4.44 MiB` Brotli) and requires **zero `com.microsoft` contrib ops**.

### Step 4B — Custom Minimal ORT `v1.21.0` WASM Build

Stock `onnxruntime-web@1.21.0` ships hundreds of unused operator kernels (`12.08 MiB` raw). Our model only uses **16 standard ONNX ops** (`opset=17`), which map to **18 ORT kernel entries** across opsets 11–14 (after `Softmax` decomposes into `Exp + ReduceMax + ReduceSum`) in `scripts/yolo11n-ort.config`:

- **opset 11:** `Conv` (`float`)
- **opset 12:** `MaxPool` (`float`)
- **opset 13:** `Cast`, `Concat`, `Exp`, `MatMul`, `ReduceMax`, `ReduceSum`, `Resize`, `Sigmoid`, `Slice` (`MLFloat16`, `int64_t`), `Split`, `Transpose`
- **opset 14:** `Add`, `Div`, `Mul`, `Reshape`, `Sub`

`scripts/build_minimal_ort.ps1` runs `scripts/build_minimal_ort.sh` inside Docker (`ubuntu:24.04`, Linux ext4 named volume `ort-wasm-v121-work`) using **`onnxruntime v1.21.0`**, **`emsdk 4.0.3`**, `--config MinSizeRel`, `--minimal_build`, `--include_ops_by_config`, `--enable_reduced_operator_type_support`, `--disable_contrib_ops`, `--disable_ml_ops`, `--disable_rtti`, `--disable_wasm_exception_catching`, and `--disable_types float8 optional sparsetensor`.

*(Note: GitLab regenerated zip archive headers for Eigen `1d8b82b0740839c0de7f1242a3585e3390ff5f33`, causing CMake's zip SHA1 check to fail on `v1.21.0`. The script fetches that exact commit via `git` and passes `FETCHCONTENT_SOURCE_DIR_EIGEN=/work/eigen` instead.)*

#### Observed Before vs After (Stock vs Custom Minimal WASM)

| Metric | Stock ORT `1.21.0` + `.onnx` | Custom Minimal `min-v1` + `.ort` | Change |
| :--- | ---: | ---: | ---: |
| `ort-wasm-simd-threaded.wasm` (raw) | `12.08 MiB` (`12,666,427` B) | **`0.92 MiB` (`966,381` B)** | **-92.4% (13.1× smaller)** |
| `ort-wasm-simd-threaded.wasm` (Brotli q11) | `1.96 MiB` (`2,058,896` B) | **`0.27 MiB` (`283,924` B)** | **-86.2%** |
| Model file (raw / Brotli q11) | `5.05 MiB` / `4.38 MiB` (`.onnx`) | **`5.40 MiB` / `4.44 MiB` (`.ort`)** | FP16 preserved |
| **Combined engine + model** | `17.16 MiB` raw (`6.36 MiB` br) | **`6.34 MiB` raw (`4.72 MiB` br)** | **-63% raw / -26% br** |
| Node session load time | `323 ms` | **`58 ms` (ORT 1.21) / `65 ms` (ORT 1.32)** | **~5× faster** |
| Node avg inference (4 photos, 1 thread) | `93.3 ms` | `97.9–103.0 ms` | Equivalent |
| Max float diff (`794,976` outputs, `v1` & `v2`) | baseline | **`0.0000e+0`** | **Bit-exact** |

### Does It Work When We Retrain?

**Yes — with zero WASM rebuild**, as long as you keep the **same architecture (`YOLO11n`), precision (`FP16`), and `opset=17`**:

- Retraining only changes weights (and even class count if you add Jokers) — the operator graph stays identical.
- `scripts/pack_model.py` automatically converts your new FP16 `.onnx` into `.ort` and checks every required operator against `scripts/yolo11n-ort.config` (tested bit-exact across both `v1` and retrained `v2` models generated by Python ORT `1.32.0` running on the `v1.21.0` WASM binary).
- Raw `.onnx` files are rejected by `--minimal_build` (`ONNX format model is not supported in this build`).
- You only need to re-run `scripts/build_minimal_ort.ps1` if you switch model architecture, enable INT8 quantization, or change the ONNX `opset`.

### Three Crucial `onnxruntime-web` Browser Gotchas

1. **No COOP/COEP headers needed:** Using `ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true;` avoids `SharedArrayBuffer` restrictions on static hosts and mobile Safari (we keep `--enable_wasm_threads` at compile time only so the output matches `ort.wasm.min.mjs`'s expected `ort-wasm-simd-threaded.{mjs,wasm}` export name).
2. **Use an absolute `wasmPaths` URL:** Passing relative `'./vendor/ort/min-v1/'` causes ONNX Runtime 1.21 to resolve it against `import.meta.url` (`/vendor/ort/vendor/ort/min-v1/`). Always use:
   ```js
   ort.env.wasm.wasmPaths = new URL('./vendor/ort/min-v1/', window.location.href).href;
   ```
3. **Version your `wasmPaths` folder:** `_headers` marks `/vendor/ort/*` as `immutable`. Placing the custom binary in `vendor/ort/min-v1/` guarantees returning visitors never mix a cached stock `.wasm` with the new JS glue.

---

## Module 5 — Mobile-First PWA & Exact Movie CRT UI

- **Mobile Media Capture API (No Camera Permission Popup!):** Instead of calling `getUserMedia()` (which prompts for live stream permissions and fails on plain LAN HTTP), `#/scan` uses one rectangle button backed by `<input id="photo" type="file" accept="image/*">` — mobile OSes offer camera or photo library natively, and drag-and-drop works on desktop. Below it sit **3 featured film stills** (from the 12 images in `samples/manifest.json`).
- **The Film's Screen (`#/result`):** Full-screen cyan CRT (`#62bfce`), three rows of card, caption (`The percentage of this card`), and pie chart, **71×96 pixel-art PNG cards** (`cards/`, court cards derived from Dmitry Fomin's CC0 "English pattern" deck), bitmap digits (`js/pixelFont.js`), wrapping Cantonese subtitles, and a single `◀ Another card` link. With multiple cards in a photo, it displays the highest-confidence card.
- **The Film's Animation (`css/base.css`, `css/result.css`, `js/resultView.js`):** Timed frame by frame from the film. The page opens on a pixel card back on green (`0.4 s`) that box-wipes away (`0.7 s`). On the result screen each row is painted in turn, `2.29 s` apart (card in blocks, caption typed, pie in four blocks), then the subtitle and voice follow. Tapping skips to the end and `prefers-reduced-motion` turns it all off.
- **Old Television Effects (`js/crt.js`, `css/base.css`):** Subtle static (one 128×128 tile animated via CSS), scanlines, a slow rolling band, and a coloured dent that follows the mouse (on a touchscreen, the pressing finger), drags and heals (still under `prefers-reduced-motion`).
- **Language & Subset Web Fonts (`js/i18n.js`, `scripts/build_fonts.py`):** Traditional Chinese by default, English only when the browser requests English without Chinese. Run `scripts/build_fonts.py` after changing Chinese UI text to rebuild the tiny OFL `.woff` subsets (`fonts/`).
- **Voice (`js/voice.js`):** Speaks the Cantonese subtitle once per result using the device's `speechSynthesis` Hong Kong voice. The top-right pixel speaker button (`#sound`) toggles audio on/off with state persisted in `localStorage` — muting stops speech immediately, and unmuting reads the current result aloud. The subtitle disappears `1 s` after it has been read out, and stays when there is no sound (silent if no HK voice is installed).
- **Offline PWA (`sw.js`, `gogi-card-ai-v17`):** Caches the `0.92 MiB` minimal WASM runtime, `5.40 MiB` `.ort` model, 52 card PNGs, subset fonts, and featured samples after the first visit.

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

### GitHub Pages

Every push to `main` also publishes to <https://ritogamingplz.github.io/poker-ai-guide/> (`.github/workflows/deploy.yml`): it runs the unit checks, builds `dist` and deploys only if both pass. Pull requests are checked too, but not deployed. The Cloudflare site is still deployed by hand, below. Pages ignores `_headers`, which only sets caching here.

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
manifest.webmanifest, sw.js # PWA install + offline caching (gogi-card-ai-v17)
server.mjs, serve.ps1       # Local dev server on :4173 with hot reload ($env:HOT = "0" disables)
_headers, wrangler.jsonc    # Cloudflare Workers Static Assets & custom domain
css/                        # base.css, scan.css, result.css
js/                         # app.js, scanView.js, resultView.js, detector.js, crt.js,
                            # voice.js, cardRenderer.js, pieRenderer.js, pixelFont.js,
                            # subtitle.js, i18n.js
cards/                      # 52 card images, 71x96 PNG (sources in cards/README.md)
icons/                      # App icons: a pixel 2 of spades (scripts/build_icons.py)
fonts/                      # Subset OFL web fonts (Crimson Text, Chiron Sung HK,
                            # Chocolate Classical Sans)
model/                      # cards-yolo11n-v2.ort (5.40 MiB FP16), classes.json
vendor/ort/                 # ort.wasm.min.mjs (v1.21.0) + min-v1/ (0.92 MiB minimal WASM)
samples/                    # 4 film stills (copyright of the film's owners), 3 studio/peek
                            # + 6 real Wikimedia Commons photos + manifest
data/benchmark.json         # Shipped .ort model on 128 held-out human-GT photos
data/training-metrics.json  # RX 7800 XT 60-epoch logs, ONNX table & WASM size metrics
scripts/                    # download_web_samples.py, prepare_dataset.py, train_local.py,
                            # pack_model.py, benchmark_model.py, poker_paths.py,
                            # build_minimal_ort.{sh,ps1}, yolo11n-ort.config,
                            # build_fonts.py, build_dist.mjs, node.ps1, run_*.ps1,
                            # deploy_cf.ps1
tests/verify_logic.mjs      # Unit checks (52 PNGs, 24 pies, YOLO, i18n/fonts, WASM size)
```
