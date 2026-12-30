# Complete Step-by-Step Guide: Train, Pack & Host a Mobile Poker Card AI

This tutorial walks through every layer of **`poker.alanchiu.net`** so you can reproduce the entire pipeline on your own computer and host it globally for **$0/month**.

---

## Module 1 — How AI Predicts Poker Cards (The *God of Gamblers II* Analogy)

In *God of Gamblers II* (*賭俠*), a hidden casino camera peeks at a sliver of a card and prints a computer screen showing percentage guesses (`78% A♠`, `20% 4♠`, `5% 10♠`).

A modern neural network works remarkably similarly:

1. **Input**: A camera frame is resized with aspect-preserving gray padding (*letterboxing*) to **`416 × 416 × 3`**.
2. **Forward Pass (YOLO11n)**: One lightweight convolutional neural network predicts **`3,549` candidate anchor boxes**, each with **52 class scores** (one probability score for every standard French playing card from `10C` to `QS`).
3. **Output Tensor**: Shape `[1, 56, 3549]` (`4` box coordinates + `52` card scores per anchor).
4. **Post-Processing**:
   - Keep anchors with `maxClassScore >= 0.08` (a low floor catches peeking corners).
   - Run class-agnostic **NMS clustering** (`IoU >= 0.45`), keeping the **element-wise maximum score across all 52 classes** inside each cluster so runner-up confusion signals aren't thrown away.
   - Merge opposite diagonal corners of the same card (`top-left` + `bottom-right`).
   - Normalize the Top-3 real card scores into movie-style percentages for the blue/red pie charts.

---

## Module 2 — Collecting Diverse Real Playing Card Photos

Real poker cards vary wildly in lighting, print fonts, table felt/wood backgrounds, tilt angle, and hand occlusion. We combine **three complementary data sources**:

1. **Labeled Real Photos (`Francesco/poker-cards-cxcvz`)**: 1,285 real photographed playing cards (964 train / 128 val / 193 test) across all 52 classes.
2. **Diverse Real Web Photos (`scripts/download_web_samples.py`)**: Publicly licensed playing card photographs fetched from open, zero-CAPTCHA image APIs (Wikimedia Commons & Openverse) representing real-world angles, hands, and wood/felt tables. *(Tip: Avoid scraping Google Images directly in automated scripts — open APIs give clean attribution and never trip anti-bot gates.)*
3. **Synthetic Peeking-Corner Augmentation**: Programmatic card renders rotated `-22°..+22°` with simulated dark sleeves/hands covering most of the card face so only a peeking corner remains visible.

### Run the Web Sample Downloader

```powershell
python scripts\download_web_samples.py
```

Outputs:
- Curated web demo images in `samples/real/` + metadata in `samples/manifest.json`
- Independent held-out evaluation photos in `%TEMP%\poker-training\web_eval\`

---

## Module 3 — Training Locally on Localhost GPU (AMD Radeon RX 7800 XT)

You do **not** need an expensive cloud GPU to fine-tune a nano detector. We trained directly on a local **AMD Radeon RX 7800 XT (16 GB VRAM)** on Windows 11 using AMD's official **ROCm 7.2.1** Python 3.12 wheels (kept isolated inside `%TEMP%\poker-rocm-venv` so the git repo stays clean).

### Step 3.0: Windows AMD ROCm 7.2.1 Setup (RDNA 3 / RX 7800 XT)

```powershell
# 1. Create a Python 3.12 venv and install base dependencies + ultralytics (--no-deps)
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

> **Windows ROCm MIOpen Gotcha (Real Fix We Discovered):**
> On Windows, MIOpen's JIT compiler throws `miopenStatusUnknownError` (`'type_traits' file not found`) inside `BatchNorm2d`. Setting **`torch.backends.cudnn.enabled = False`** (and re-asserting it via Ultralytics callbacks) routes `Conv`/`BatchNorm` through native HIP ATen kernels with **AMP FP16** — jumping to **194.3 img/s** (`batch=64`, `cache="ram"`) on the RX 7800 XT!

### Step 3.1: Prepare the Corner-Index Dataset

Why **teacher-verified corner labels** matter:
- Datasets like `Francesco/poker-cards-cxcvz` label the *whole card rectangle*, while the Roboflow-trained YOLO11n base weights detect the *small corner index* (`rank + suit`).
- Mixing full-card boxes with corner-index boxes confuses the localization head.
- Instead, `scripts/prepare_dataset.py` runs the base teacher model on each real photo and **keeps only corner detections whose class strictly matches the human ground-truth label inside that exact card's bounding box**.
- Result: **881 real train photos (5,242 boxes)** + **167 real val photos (974 boxes)** + **128 held-out real test photos** + **364 synthetic peeking-corner train (524 boxes)** + **52 synthetic val (73 boxes)** — **52/52 class coverage**.

```powershell
python scripts\prepare_dataset.py
```

### Step 3.2: Fine-Tune YOLO11n on Localhost GPU

```powershell
$env:POKER_REQUIRE_GPU = "1"
$env:POKER_EPOCHS = "30"
$env:POKER_BATCH = "64"
python scripts\train_local.py
```

### Real Observed Training Results (`AMD Radeon RX 7800 XT`, ROCm 7.2.1)

- **Total time:** **269.0 s (~4.5 min)** for **30 epochs** (`batch=64`, `imgsz=416`, `cache="ram"`, AMP FP16)
- **Peak VRAM:** **3.94 GB** / 16 GB (Ultralytics inference speed: **1.5 ms/image**)
- **Best validation epoch (Epoch 29):** **`mAP@50 = 94.3%`**, **`mAP@50-95 = 84.2%`**, Precision `80.2%`, Recall `93.4%`
- **128 Held-Out Real Photos (Base → RX 7800 XT Trained):**
  - Recall: `34.0%` → **`54.8%`** (+20.8 pts)
  - Precision: `47.6%` → **`100.0%`** (+52.4 pts, **0 false positives** vs 204!)
  - F1 Score: `39.7%` → **`70.8%`** (+31.1 pts)
- **Peeking-Corner Sample (`A♠`):** `60.1%` → **`91.8%`** confidence
- **Class-Imbalance Lesson:** Francesco's real dataset contains fewer `2–5` cards than `6–A`, so recall on the rare `4S` web photo dipped even as overall real-photo F1 jumped +31.1 pts. Adding more real `2–5` photos (or freezing lower layers / oversampling rare classes) is the natural next upgrade!

---

## Module 4 — Packing & Optimizing for Mobile Browsers (ONNX + WASM)

Mobile browsers cannot run PyTorch `.pt` files natively. We export to **ONNX (opset 17, simplified)** and run it with **`onnxruntime-web@1.21.0`**.

```powershell
python scripts\pack_model.py
```

### Real Benchmark: FP32 vs FP16 vs INT8

| Format | Size | Avg CPU | Sample Match | WASM Ops | Recommendation |
| :--- | ---: | ---: | :---: | :--- | :--- |
| **FP32 (`416×416`)** | 10.01 MB | 8.2 ms | 5/6 | Safe ops | Fast, but 2× larger download |
| **FP16 (`416×416`, `keep_io_types=True`)** | **5.05 MB** | **7.7 ms** | **5/6** | **Safe ops** | **DEPLOYED** — half the size, fastest, identical accuracy |
| **Dynamic INT8 (`416×416`)** | 2.74 MB | 18.3 ms | 4/6 | `ConvInteger`, `DynamicQuantizeLinear` | Slower, lower accuracy, unsafe WASM ops |

### Avoiding COOP/COEP Headaches

Multi-threaded WASM requires `SharedArrayBuffer` (strict `Cross-Origin-Opener-Policy` + `Cross-Origin-Embedder-Policy` headers). We deliberately run single-threaded SIMD WASM (`ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true;`) so the app runs cleanly on **any** static host and mobile Safari without special header restrictions.

---

## Module 5 — Zero-Build Mobile PWA & Exact Movie CRT UI

No webpack, Vite, or React build step is needed to ship the app itself:
- **`#/scan`**: Live `getUserMedia` rear camera with surveillance HUD, native mobile `capture="environment"` fallback, upload dropzone, and real sample gallery (`samples/manifest.json`).
- **`#/result`**: Exact 1:1 *God of Gamblers II* cyan CRT monitor (`#6fd3dd`), 52 hand-crafted SVG cards (`js/cardRenderer.js`), blue/red pie charts with 8-bit yellow pixel bitmap digits (`js/pieRenderer.js`), Cantonese subtitles (`js/subtitle.js`), and the external hardware control dock (`INSPECT`, `SUBTITLES`, `FILM TYPO`, `SOUND`).
- **`#/guide`**: This interactive guide with live SVG training charts and one-tap `"Test in Scanner →"` buttons.
- **`sw.js`**: Caches the heavy `vendor/ort/*.wasm` + `model/cards-yolo11n.onnx` files locally after the first visit so repeat scans work instantly even offline.

Run locally with:

```powershell
.\serve.ps1
```

---

## Module 6 — Hosting on Cloudflare Workers Static Assets (`poker.alanchiu.net`)

Cloudflare **Workers Static Assets** serves the entire app globally over HTTPS for **$0/month** with generous limits (**25 MiB max per file** — our `12.1 MiB` WASM runtime and `5.05 MiB` ONNX model fit comfortably).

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

### Build & Deploy Commands

```powershell
# 1. Pack clean ./dist folder and check every file is < 25 MiB
node scripts\build_dist.mjs

# 2. Deploy and auto-provision DNS + SSL for poker.alanchiu.net
npx --yes wrangler@4 deploy
```

### Live QA Checklist
- [ ] `https://poker.alanchiu.net/` loads over HTTPS with zero console or 404 errors
- [ ] Model status pill transitions to `LOCAL-TRAINED READY • $0/SCAN`
- [ ] Peeking-corner sample & real downloaded photos run real WASM inference and render cleanly on `#/result`
- [ ] `INSPECT` overlay draws accurate cyan bounding boxes + latency + Top-5 table
- [ ] `#/guide` charts, comparison tables, and Copy buttons work cleanly on both Desktop (`1280×800`) and Mobile (`430×932`) with zero horizontal overflow
- [ ] Optional: Add a Cloudflare **Pages/Worker Function** calling **Workers AI** (10,000 free Neurons/day) if you ever want a keyless cloud fallback for heavily obscured cards.
