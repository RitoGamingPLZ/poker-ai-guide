# Training and model build notes

How the card model was trained and packed, and the problems met on the way.
To just run or deploy the app, see the [README](../README.md).

## 1. Dataset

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

## 2. Training on an AMD GPU (Windows, ROCm)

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

## 3. Packing the model and the small WASM runtime

### Export FP32 / FP16 / INT8 ONNX & Convert to Runtime `.ort`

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

### Custom Minimal ORT `v1.21.0` WASM Build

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


## 4. The multi-deck model (`v3`)

`v2` found most cards from its own training deck but under half of those in random web photos.
The sections above describe `v2`; `v3` fine-tunes it on a much larger, varied set.

| Training images | Count |
| :--- | ---: |
| Generated scenes, a different deck design in each (`scripts/synth_decks.py`) | 20,000 |
| [andy8744/playing-cards-object-detection-dataset](https://www.kaggle.com/datasets/andy8744/playing-cards-object-detection-dataset) (CC0) | 5,000 |
| Francesco photos and earlier synthetic images, listed twice | 2,604 |
| [jaypradipshah/the-complete-playing-card-dataset](https://www.kaggle.com/datasets/jaypradipshah/the-complete-playing-card-dataset) (no license stated) | 2,436 |
| **Total** (plus 1,710 for validation) | **30,040** |

The court-card art in the generated scenes is cut from
[gpiosenka/cards-image-datasetclassification](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) (CC0, `train` folder).
Unzip the three Kaggle sets into `%LOCALAPPDATA%\poker-ai-guide\datasets\<name>\data`, then run
`scripts\run_train.ps1`. It continues from `v2`'s checkpoint in `runs/local_cards` if that exists; without it,
training starts from the base YOLO11n weights.

Settings: 40 epochs at `imgsz=416`, `batch=64`, rotation up to 45°, patience 8. It took 91 minutes
on the RX 7800 XT. Validation mAP@50 levelled off at 97.7%.

### Results (`data/web-benchmark.json`, confidence 25%)

| Cards found | `v2` | `v3` |
| :--- | ---: | ---: |
| 128 photos of the Francesco deck | 83.8% | 86.3% |
| 32 web photos used to check progress | 41.8% | 80.2% |
| 31 web photos kept for the final check | 37.0% | 79.3% |
| 260 single-card web images | 28.5% | 64.6% |

The web photos are listed with their sources, hand labels and split in `data/web-test.json`; the
images themselves are not committed. To score a model on every set:

```powershell
& $env:LOCALAPPDATA\poker-ai-guide\poker-rocm-venv\Scripts\python.exe scripts\evaluate_sets.py
```
