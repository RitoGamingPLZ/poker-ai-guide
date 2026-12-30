import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

from poker_paths import DATA_ROOT

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORK_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = WORK_DIR / "model"
SAMPLES_DIR = WORK_DIR / "samples"
TEMP_DIR = DATA_ROOT / "poker-model-export"
PT_PATH = TEMP_DIR / "yolo11n_playing_cards.pt"

# Operators safe and widely supported in onnxruntime-web 1.21.0 WASM
UNSAFE_WASM_OPS = {"ConvInteger", "DynamicQuantizeLinear", "MatMulInteger", "QLinearConv"}


def letterbox(img: Image.Image, target: int = 416):
    w, h = img.size
    scale = min(target / w, target / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target, target), (114, 114, 114))
    pad_x = (target - nw) // 2
    pad_y = (target - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor), scale, pad_x, pad_y


def decode_top(output: np.ndarray, classes: list[str], conf_floor: float = 0.08):
    # output: [1, 4+C, N]
    pred = output[0]
    if pred.shape[0] != 4 + len(classes):
        pred = pred.T
    boxes = pred[:4, :]
    scores = pred[4:, :]
    max_scores = scores.max(axis=0)
    keep = np.where(max_scores >= conf_floor)[0]
    if keep.size == 0:
        best_idx = int(max_scores.argmax())
        best_cls = int(scores[:, best_idx].argmax())
        return [], (classes[best_cls], float(max_scores[best_idx]))

    # Simple greedy NMS by max score
    order = keep[np.argsort(-max_scores[keep])]
    selected = []
    for idx in order:
        cx, cy, bw, bh = boxes[:, idx]
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        dup = False
        for s in selected:
            ix1 = max(x1, s["box"][0])
            iy1 = max(y1, s["box"][1])
            ix2 = min(x2, s["box"][2])
            iy2 = min(y2, s["box"][3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            a1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            a2 = max(0.0, s["box"][2] - s["box"][0]) * max(0.0, s["box"][3] - s["box"][1])
            iou = inter / (a1 + a2 - inter + 1e-6)
            if iou >= 0.45:
                s["cls_scores"] = np.maximum(s["cls_scores"], scores[:, idx])
                dup = True
                break
        if not dup:
            selected.append({"box": (float(x1), float(y1), float(x2), float(y2)), "cls_scores": scores[:, idx].copy()})
        if len(selected) >= 8:
            break

    results = []
    for s in selected:
        cs = s["cls_scores"]
        top_ids = np.argsort(-cs)[:5]
        results.append(
            {
                "top5": [(classes[int(i)], float(cs[int(i)])) for i in top_ids],
                "box": [round(v, 1) for v in s["box"]],
            }
        )
    best_idx = int(max_scores.argmax())
    best_cls = int(scores[:, best_idx].argmax())
    return results, (classes[best_cls], float(max_scores[best_idx]))


def download_or_find_test_images():
    img_dir = TEMP_DIR / "test_cards"
    img_dir.mkdir(parents=True, exist_ok=True)
    # Try downloading sample preview images from the HF repos (real YOLO dataset examples)
    hf_imgs = {
        "hf_sample1.png": "https://huggingface.co/mustafakemal0146/playing-cards-yolov8/resolve/main/1.png",
        "hf_val0.jpg": "https://huggingface.co/shrimantasatpati/yolov11_playing_cards_detection/resolve/main/detect/yolo11n_playing_cards/val_batch0_labels.jpg",
    }
    found = []
    for name, url in hf_imgs.items():
        p = img_dir / name
        if not p.exists():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "poker-ai-analyzer/1.0"})
                with urllib.request.urlopen(req, timeout=20) as r, open(p, "wb") as f:
                    shutil.copyfileobj(r, f)
            except Exception as exc:
                print(f"[test] skip {name}: {exc}")
                continue
        if p.exists() and p.stat().st_size > 1000:
            found.append(p)
    return found


def load_font(size: int, bold: bool = True):
    candidates = [
        r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\georgiab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\DejaVuSerif-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_spade(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, color):
    import math
    pts = []
    for deg in range(0, 360, 4):
        t = math.radians(deg)
        # Upside-down heart approximation for spade lobe
        x = 16 * (math.sin(t) ** 3)
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((cx + x / 17.0 * size * 0.55, cy - y / 17.0 * size * 0.55 - size * 0.08))
    draw.polygon(pts, fill=color)
    draw.polygon(
        [
            (cx, cy + size * 0.12),
            (cx - size * 0.18, cy + size * 0.52),
            (cx + size * 0.18, cy + size * 0.52),
        ],
        fill=color,
    )


def draw_heart(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, color):
    import math
    pts = []
    for deg in range(0, 360, 4):
        t = math.radians(deg)
        x = 16 * (math.sin(t) ** 3)
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((cx + x / 17.0 * size * 0.55, cy - y / 17.0 * size * 0.55))
    draw.polygon(pts, fill=color)


def draw_diamond(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, color):
    draw.polygon(
        [(cx, cy - size * 0.55), (cx + size * 0.42, cy), (cx, cy + size * 0.55), (cx - size * 0.42, cy)],
        fill=color,
    )


def draw_club(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, color):
    r = size * 0.23
    draw.ellipse((cx - r, cy - r * 1.65, cx + r, cy + r * 0.35), fill=color)
    draw.ellipse((cx - r * 1.75, cy - r * 0.35, cx + r * 0.25, cy + r * 1.65), fill=color)
    draw.ellipse((cx - r * 0.25, cy - r * 0.35, cx + r * 1.75, cy + r * 1.65), fill=color)
    draw.polygon(
        [(cx, cy + size * 0.05), (cx - size * 0.18, cy + size * 0.52), (cx + size * 0.18, cy + size * 0.52)],
        fill=color,
    )


def draw_suit(draw, suit: str, cx: float, cy: float, size: float, color):
    if suit == "S":
        draw_spade(draw, cx, cy, size, color)
    elif suit == "H":
        draw_heart(draw, cx, cy, size, color)
    elif suit == "D":
        draw_diamond(draw, cx, cy, size, color)
    elif suit == "C":
        draw_club(draw, cx, cy, size, color)


def render_felt_background(w: int, h: int, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(((xx - w / 2) / (w * 0.65)) ** 2 + ((yy - h / 2) / (h * 0.65)) ** 2)
    vig = np.clip(1.0 - dist * 0.52, 0.35, 1.0)
    base[..., 0] = 20 * vig
    base[..., 1] = 88 * vig
    base[..., 2] = 56 * vig
    noise = rng.normal(0, 4.5, (h, w, 3))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def render_card_image(rank: str, suit: str, angle: float = -6.0, cover_corner: bool = False, seed: int = 11) -> Image.Image:
    bg = render_felt_background(640, 640, seed=seed)
    cw, ch = 300, 420
    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle((2, 2, cw - 3, ch - 3), radius=22, fill=(244, 244, 240, 255), outline=(60, 60, 60, 255), width=3)

    is_red = suit in ("H", "D")
    col = (196, 30, 30, 255) if is_red else (20, 24, 32, 255)
    f_corner = load_font(62 if rank != "10" else 50, bold=True)
    f_center = load_font(120, bold=True)

    # Top-left index
    bbox = d.textbbox((0, 0), rank, font=f_corner)
    tw = bbox[2] - bbox[0]
    tx = 38 - tw / 2 if rank != "10" else 42 - tw / 2
    d.text((tx, 14), rank, fill=col, font=f_corner)
    draw_suit(d, suit, 40, 108, 44, col)

    # Bottom-right rotated 180
    br = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    db = ImageDraw.Draw(br)
    db.text((tx, 14), rank, fill=col, font=f_corner)
    draw_suit(db, suit, 40, 108, 44, col)
    card = Image.alpha_composite(card, br.rotate(180))
    d = ImageDraw.Draw(card)

    # Center graphic
    if rank == "A":
        draw_suit(d, suit, cw / 2, ch / 2, 160, col)
    elif rank in ("J", "Q", "K"):
        d.rectangle((70, 82, cw - 70, ch - 82), outline=(36, 62, 130, 255), width=4, fill=(238, 240, 245, 255))
        draw_suit(d, suit, cw / 2, ch / 2 - 48, 70, col)
        cb = d.textbbox((0, 0), rank, font=f_center)
        d.text((cw / 2 - (cb[2] - cb[0]) / 2, ch / 2 - 12), rank, fill=col, font=f_center)
    else:
        n = int(rank)
        layouts = {
            2: [(0.5, 0.25), (0.5, 0.75)],
            3: [(0.5, 0.22), (0.5, 0.5), (0.5, 0.78)],
            4: [(0.3, 0.24), (0.7, 0.24), (0.3, 0.76), (0.7, 0.76)],
            5: [(0.3, 0.24), (0.7, 0.24), (0.5, 0.5), (0.3, 0.76), (0.7, 0.76)],
            6: [(0.3, 0.24), (0.7, 0.24), (0.3, 0.5), (0.7, 0.5), (0.3, 0.76), (0.7, 0.76)],
            7: [(0.3, 0.22), (0.7, 0.22), (0.5, 0.36), (0.3, 0.5), (0.7, 0.5), (0.3, 0.78), (0.7, 0.78)],
            8: [(0.3, 0.22), (0.7, 0.22), (0.5, 0.36), (0.3, 0.5), (0.7, 0.5), (0.5, 0.64), (0.3, 0.78), (0.7, 0.78)],
            9: [(0.3, 0.2), (0.7, 0.2), (0.3, 0.4), (0.7, 0.4), (0.5, 0.5), (0.3, 0.6), (0.7, 0.6), (0.3, 0.8), (0.7, 0.8)],
            10: [(0.3, 0.2), (0.7, 0.2), (0.5, 0.32), (0.3, 0.4), (0.7, 0.4), (0.3, 0.6), (0.7, 0.6), (0.5, 0.68), (0.3, 0.8), (0.7, 0.8)],
        }
        for px, py in layouts[n]:
            draw_suit(d, suit, cw * px, ch * py, 52, col)

    # Rotate & drop shadow onto felt
    shadow = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((22, 26, cw + 20, ch + 24), radius=22, fill=(0, 0, 0, 125))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    rot_shadow = shadow.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    rot_card = card.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)

    px = (bg.width - rot_card.width) // 2
    py = (bg.height - rot_card.height) // 2
    bg_rgba = bg.convert("RGBA")
    bg_rgba.alpha_composite(rot_shadow, (px - 12, py - 10))
    bg_rgba.alpha_composite(rot_card, (px, py))

    if cover_corner:
        # Dramatic dark casino sleeve/hand occluding the bottom-right & center, peeking top-left corner
        occ = Image.new("RGBA", bg_rgba.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(occ)
        od.polygon([(275, 0), (640, 0), (640, 640), (0, 640), (0, 315), (210, 290)], fill=(18, 22, 28, 250))
        od.line([(275, 0), (210, 290), (0, 315)], fill=(45, 52, 62, 255), width=6)
        bg_rgba = Image.alpha_composite(bg_rgba, occ)

    # Subtle realistic warm ambient lighting & gentle blur
    out = bg_rgba.convert("RGB").filter(ImageFilter.GaussianBlur(0.35))
    return out


def fetch_wikimedia_cards():
    """Fetch crisp public-domain SVG->PNG playing card images if reachable, else render our own."""
    out = {}
    urls = {
        "AS": "https://deckofcardsapi.com/static/img/AS.png",
        "KH": "https://deckofcardsapi.com/static/img/KH.png",
        "4S": "https://deckofcardsapi.com/static/img/4S.png",
        "10S": "https://deckofcardsapi.com/static/img/0S.png",
    }
    img_dir = TEMP_DIR / "deck_pngs"
    img_dir.mkdir(parents=True, exist_ok=True)
    for code, url in urls.items():
        p = img_dir / f"{code}.png"
        if not p.exists():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r, open(p, "wb") as f:
                    shutil.copyfileobj(r, f)
            except Exception as exc:
                print(f"[deck] skip {code}: {exc}")
                continue
        if p.exists() and p.stat().st_size > 1000:
            out[code] = p
    return out


def compose_card_on_felt(card_png_path: Path, angle: float = -7.0, peek_cover: bool = False, seed: int = 3) -> Image.Image:
    bg = render_felt_background(640, 640, seed=seed).convert("RGBA")
    card = Image.open(card_png_path).convert("RGBA")
    # Scale card height to ~420px
    ratio = 420 / card.height
    cw, ch = int(round(card.width * ratio)), int(round(card.height * ratio))
    card = card.resize((cw, ch), Image.Resampling.LANCZOS)

    shadow = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((22, 26, cw + 20, ch + 24), radius=18, fill=(0, 0, 0, 140))
    shadow = shadow.filter(ImageFilter.GaussianBlur(9))

    rot_shadow = shadow.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    rot_card = card.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    px = (bg.width - rot_card.width) // 2
    py = (bg.height - rot_card.height) // 2
    bg.alpha_composite(rot_shadow, (px - 12, py - 10))
    bg.alpha_composite(rot_card, (px, py))

    if peek_cover:
        # Dark velvet/sleeve mask leaving only the top-left corner peeking out
        occ = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(occ)
        od.polygon([(295, 0), (640, 0), (640, 640), (0, 640), (0, 325), (252, 295)], fill=(14, 17, 22, 248))
        od.line([(295, 0), (252, 295), (0, 325)], fill=(52, 62, 74, 255), width=5)
        bg = Image.alpha_composite(bg, occ)

    return bg.convert("RGB")


def main():
    import onnx
    from ultralytics import YOLO

    meta_raw = json.loads((TEMP_DIR / "classes_raw.json").read_text(encoding="utf-8"))
    classes = meta_raw["classes"]

    # Build real + synthetic test images
    deck_pngs = fetch_wikimedia_cards()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    test_images: dict[str, Image.Image] = {}

    if "AS" in deck_pngs and "KH" in deck_pngs:
        print(f"[test] Using real deckofcardsapi.com card sprites composed on felt: {list(deck_pngs.keys())}")
        test_images["sample-ace-spades.jpg"] = compose_card_on_felt(deck_pngs["AS"], angle=-7.0, peek_cover=False, seed=1)
        test_images["sample-king-hearts.jpg"] = compose_card_on_felt(deck_pngs["KH"], angle=5.5, peek_cover=False, seed=2)
        test_images["sample-peek-corner.jpg"] = compose_card_on_felt(deck_pngs["AS"], angle=-11.0, peek_cover=True, seed=3)
    else:
        print("[test] Using Pillow-rendered cards on felt")
        test_images["sample-ace-spades.jpg"] = render_card_image("A", "S", angle=-7.0, cover_corner=False, seed=1)
        test_images["sample-king-hearts.jpg"] = render_card_image("K", "H", angle=5.5, cover_corner=False, seed=2)
        test_images["sample-peek-corner.jpg"] = render_card_image("A", "S", angle=-11.0, cover_corner=True, seed=3)

    # Extra sanity check images in TEMP only
    extra_imgs: dict[str, Image.Image] = {}
    if "4S" in deck_pngs:
        extra_imgs["4S"] = compose_card_on_felt(deck_pngs["4S"], angle=3.0, seed=4)
    if "10S" in deck_pngs:
        extra_imgs["10S"] = compose_card_on_felt(deck_pngs["10S"], angle=-3.0, seed=5)

    for fname, im in test_images.items():
        im.save(SAMPLES_DIR / fname, quality=92)
    print(f"[test] Saved {len(test_images)} sample images to {SAMPLES_DIR}")

    # Baseline PyTorch predictions
    pt_model = YOLO(str(PT_PATH))
    print("\n=== PyTorch Baseline (.pt) ===")
    pt_preds = {}
    for fname, im in list(test_images.items()) + list(extra_imgs.items()):
        r = pt_model.predict(im, imgsz=640, conf=0.08, verbose=False)[0]
        top = []
        for b in r.boxes:
            top.append((classes[int(b.cls[0])], round(float(b.conf[0]), 4)))
        top.sort(key=lambda x: -x[1])
        pt_preds[fname] = top[:3]
        print(f"  {fname:24s} -> {top[:4]}")

    # Benchmark ONNX candidates
    candidates = [
        ("fp32_416", TEMP_DIR / "yolo11n_416_fp32.onnx", 416, "fp32"),
        ("fp16_416", TEMP_DIR / "yolo11n_416_fp16.onnx", 416, "fp16"),
        ("int8_416", TEMP_DIR / "yolo11n_416_int8.onnx", 416, "int8"),
        ("fp32_640", TEMP_DIR / "yolo11n_640_fp32.onnx", 640, "fp32"),
    ]

    summary = []
    for label, path, imgsz, prec in candidates:
        if not path.exists():
            continue
        m = onnx.load(str(path))
        ops = {n.op_type for n in m.graph.node}
        unsafe = sorted(ops & UNSAFE_WASM_OPS)
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"\n=== ONNX: {label} ({size_mb:.2f} MB, imgsz={imgsz}, unsafe_wasm_ops={unsafe}) ===")
        try:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            print(f"  FAILED TO LOAD: {exc}")
            continue
        in_name = sess.get_inputs()[0].name
        in_type = sess.get_inputs()[0].type
        out_name = sess.get_outputs()[0].name
        out_shape = sess.get_outputs()[0].shape
        print(f"  input={in_name} {in_type} {sess.get_inputs()[0].shape} | output={out_name} {out_shape}")

        latencies = []
        hits = {}
        fixture = None
        for fname, im in list(test_images.items()) + list(extra_imgs.items()):
            inp, scale, pad_x, pad_y = letterbox(im, imgsz)
            t0 = time.perf_counter()
            out = sess.run([out_name], {in_name: inp})[0]
            ms = (time.perf_counter() - t0) * 1000
            latencies.append(ms)
            dets, raw_best = decode_top(out, classes, conf_floor=0.08)
            hits[fname] = (dets, raw_best)
            top_str = dets[0]["top5"][:3] if dets else f"NONE (raw best={raw_best[0]}:{raw_best[1]:.3f})"
            print(f"  {fname:24s} ({ms:5.1f} ms) -> {top_str}")
            if fixture is None and fname == "sample-ace-spades.jpg":
                fixture = {
                    "file": fname,
                    "imgsz": imgsz,
                    "origW": im.width,
                    "origH": im.height,
                    "scale": scale,
                    "padX": pad_x,
                    "padY": pad_y,
                    "outputShape": list(out.shape),
                    "decodedTop5": dets[0]["top5"] if dets else [],
                    "rawBest": [raw_best[0], round(raw_best[1], 5)],
                }

        avg_ms = sum(latencies) / max(1, len(latencies))
        expected = {
            "sample-ace-spades.jpg": "AS",
            "sample-king-hearts.jpg": "KH",
            "4S": "4S",
            "10S": "10S",
        }
        correct = 0
        total = 0
        for k, exp in expected.items():
            if k in hits:
                total += 1
                dets, _ = hits[k]
                if dets and dets[0]["top5"][0][0] == exp:
                    correct += 1
        print(f"  Score: {correct}/{total} exact full-card matches | avg={avg_ms:.1f} ms")
        summary.append(
            {
                "label": label,
                "path": str(path),
                "imgsz": imgsz,
                "precision": prec,
                "sizeBytes": path.stat().st_size,
                "sizeMB": round(size_mb, 2),
                "unsafeOps": unsafe,
                "correct": correct,
                "total": total,
                "avgMs": round(avg_ms, 1),
                "fixture": fixture,
                "peek": hits["sample-peek-corner.jpg"][0][0]["top5"][:3] if hits["sample-peek-corner.jpg"][0] else [],
            }
        )

    print("\n=== SUMMARY ===")
    for s in summary:
        print(
            f"  {s['label']:10s} | {s['sizeMB']:5.2f} MB | {s['correct']}/{s['total']} | "
            f"{s['avgMs']:5.1f} ms | unsafe={s['unsafeOps']} | peek={s['peek']}"
        )

    # Pick smallest safe model with highest accuracy (preferring 416 over 640 if tied)
    safe = [s for s in summary if not s["unsafeOps"] and s["sizeMB"] <= 15.0]
    if not safe:
        safe = [s for s in summary if s["sizeMB"] <= 15.0]
    safe.sort(key=lambda s: (-s["correct"], s["imgsz"], s["sizeBytes"]))
    chosen = safe[0]
    print(f"\n[select] CHOSEN MODEL: {chosen['label']} ({chosen['sizeMB']} MB, imgsz={chosen['imgsz']}, {chosen['precision']})")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dst_onnx = MODEL_DIR / "cards-yolo11n-base.onnx"
    shutil.copy2(chosen["path"], dst_onnx)

    meta_out = {
        "classes": classes,
        "inputSize": chosen["imgsz"],
        "modelFile": "./model/cards-yolo11n-base.onnx",
        "precision": chosen["precision"],
        "fileSizeBytes": chosen["sizeBytes"],
        "source": "shrimantasatpati/yolov11_playing_cards_detection (YOLO11n, MIT)",
        "benchmark": {
            "correct": f"{chosen['correct']}/{chosen['total']}",
            "avgCpuMs": chosen["avgMs"],
            "peekSampleTop3": chosen["peek"],
        },
    }
    (MODEL_DIR / "classes.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    (TEMP_DIR / "test_fixture.json").write_text(json.dumps(chosen["fixture"], indent=2), encoding="utf-8")
    print(f"[select] Copied -> {dst_onnx}")
    print(f"[select] Wrote  -> {MODEL_DIR / 'classes.json'}")
    print(f"[select] Wrote  -> {TEMP_DIR / 'test_fixture.json'}")


if __name__ == "__main__":
    main()
