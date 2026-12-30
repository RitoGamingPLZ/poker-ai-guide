# 賭俠 AI 牌面分析儀 — Poker Card AI

Take a photo of a playing card, or just its corner, and see the three most likely cards on the
cyan computer screen from *God of Gamblers II* (賭俠, 1990).

**Try it: [poker.alanchiu.net](https://poker.alanchiu.net)** ([mirror on GitHub Pages](https://ritogamingplz.github.io/poker-ai-guide/))

- **Private:** the model runs in your browser. Photos never leave your device.
- **Small:** 5.4 MiB model and 0.9 MiB runtime. It works offline after the first visit.
- **Free to run:** static files only, with no server or API.

## How it works

1. The photo is resized to 416 × 416 and read by a YOLO11n model trained on all 52 cards.
2. Overlapping detections are merged. If no card is found, the app zooms in and tries again.
3. The most confident card is shown with its top three guesses as pie charts, and a Cantonese voice reads the result.

It is plain HTML, CSS and JavaScript with no build framework. The model runs on a cut-down
[ONNX Runtime Web](https://onnxruntime.ai/).

## How we kept it small

| Download size | Before | After | Change |
| :--- | ---: | ---: | ---: |
| Model | 10.0 MiB (FP32 `.onnx`) | **5.4 MiB** (FP16 `.ort`) | -46% |
| Runtime | 12.1 MiB (stock ONNX Runtime Web) | **0.9 MiB** (custom build) | -92% |
| **Total** | **22.1 MiB** | **6.3 MiB** | **-71%** |

Sizes are before compression. With Brotli, the new total is about 4.7 MiB.

- **Smallest YOLO11 model:** YOLO11n has only 2.6 million parameters.
- **Half-precision weights:** we store them as FP16 instead of FP32, with the same score in our sample photo check.
- **Weights kept in FP16 when packed:** ONNX Runtime's `Fixed` conversion turns them back into FP32, giving a 10.3 MiB file, so we use the `Runtime` option.
- **Custom runtime:** we rebuilt ONNX Runtime Web with only the 18 operator kernels this model needs.

We also tried INT8. It was smaller still (2.7 MiB), but ran about twice as slowly and needed
operators that are not in our small runtime. Details are in [docs/training.md](docs/training.md).

## Accuracy

Tested on 128 photos (555 cards) not used in training:

| Measure | Result |
| :--- | ---: |
| Cards found | 89.4% |
| Detections that were correct | 99.8% |
| Photos with the top card correct | 99.2% |

The test photos come from the same source as the training photos, so expect lower numbers on
unfamiliar decks. Full results are in [data/benchmark.json](data/benchmark.json).

## Run it locally

You need [Node.js](https://nodejs.org). There is nothing to install.

```powershell
node server.mjs              # http://localhost:4173, with hot reload
node tests/verify_logic.mjs  # tests
```

Set the environment variable `HOT=0` to turn off hot reload when testing offline mode.

## Deploy

Every push to `main` runs the tests and publishes to GitHub Pages. For Cloudflare:

```powershell
node scripts/build_dist.mjs
npx wrangler@4 deploy
```

To use your own Cloudflare account, change the domain in [wrangler.jsonc](wrangler.jsonc) first.

## Train the model

After the one-time setup in [docs/training.md](docs/training.md), one script prepares the data,
trains, packs and benchmarks the model:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_train.ps1
```

Training took about 7 minutes on an AMD RX 7800 XT.

## Project layout

| Path | Contents |
| :--- | :--- |
| `index.html`, `css/`, `js/`, `sw.js` | The app |
| `model/`, `vendor/ort/` | Card model and WASM runtime |
| `cards/`, `fonts/`, `icons/`, `samples/` | Images, fonts and sample photos |
| `scripts/`, `tests/` | Training, build and deploy scripts, and tests |
| `data/` | Training and benchmark results |
| `docs/` | Training and model build notes |

## Credits

- Training photos: [Francesco/poker-cards-cxcvz](https://huggingface.co/datasets/Francesco/poker-cards-cxcvz)
- Base model: [yolov11_playing_cards_detection](https://huggingface.co/shrimantasatpati/yolov11_playing_cards_detection)
- Court cards: Dmitry Fomin's CC0 deck ([details](cards/README.md))
- Fonts: SIL Open Font License, with license files in [fonts/](fonts/)
- Film screenshots: the images in `samples/film/`, including the three on the start screen, are from *God of Gamblers II* (賭俠, 1990). They belong to the film's copyright owners and are not openly licensed.
- Other sample photos: sources and licenses in [samples/manifest.json](samples/manifest.json)
