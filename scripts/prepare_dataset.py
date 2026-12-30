"""
Prepare a clean, ground-truth-verified YOLO11n corner-index dataset in %LOCALAPPDATA%/poker-ai-guide/poker-training/yolo_dataset.

Data sources combined:
  1. Real photographed poker cards from HuggingFace: Francesco/poker-cards-cxcvz
     (964 train / 128 val / 193 test real photos across all 52 cards).
     Each photo's full-card COCO labels are converted to clean CORNER-INDEX labels
     using teacher-verification: we keep ONLY teacher corner detections whose class
     strictly matches a human ground-truth card label AND whose center lies inside
     that exact ground-truth card bounding box.
  2. Synthetic peeking-corner & varied-surface augmentation across all 52 cards
     (rotated -22..+22 deg, varied felt/wood/dark backgrounds, Gaussian blur/noise,
     and occluding dark sleeves/hands leaving a peeking corner) with exact analytical
     corner-index bounding boxes.
"""

import io
import json
import math
import os
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

from poker_paths import DATA_ROOT

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORK_DIR = Path(__file__).resolve().parent.parent
TEMP_ROOT = DATA_ROOT / "poker-training"
TAR_URL = "https://huggingface.co/datasets/Francesco/poker-cards-cxcvz/resolve/main/dataset.tar.gz"
TAR_PATH = TEMP_ROOT / "francesco_poker_cards.tar.gz"
RAW_DIR = TEMP_ROOT / "francesco_raw"
DS_DIR = TEMP_ROOT / "yolo_dataset"
TEACHER_PT_SRC = DATA_ROOT / "poker-model-export" / "yolo11n_playing_cards.pt"
TEACHER_PT_DST = TEMP_ROOT / "base_yolo11n.pt"
TEACHER_URL = (
    "https://huggingface.co/shrimantasatpati/yolov11_playing_cards_detection/"
    "resolve/main/detect/yolo11n_playing_cards/weights/best.pt"
)

CANONICAL_CLASSES = [
    "10C", "10D", "10H", "10S",
    "2C", "2D", "2H", "2S",
    "3C", "3D", "3H", "3S",
    "4C", "4D", "4H", "4S",
    "5C", "5D", "5H", "5S",
    "6C", "6D", "6H", "6S",
    "7C", "7D", "7H", "7S",
    "8C", "8D", "8H", "8S",
    "9C", "9D", "9H", "9S",
    "AC", "AD", "AH", "AS",
    "JC", "JD", "JH", "JS",
    "KC", "KD", "KH", "KS",
    "QC", "QD", "QH", "QS",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CANONICAL_CLASSES)}

SUIT_MAP = {
    "trefoils": "C",
    "clubs": "C",
    "club": "C",
    "spades": "S",
    "spade": "S",
    "hearts": "H",
    "heart": "H",
    "diamonds": "D",
    "diamond": "D",
}


def _build_label_fix() -> dict[str, str | None]:
    """Undo a labelling bug in Francesco/poker-cards-cxcvz.

    Its category names for ranks 10, 2, 3, 4 and 5 are shifted by two positions (a box
    named "2 Trefoils" really holds a 3 of hearts), starting at a bogus class named "59".
    Ranks 6 to A are correct. Checked by eye and against the teacher's own predictions.
    """
    order = [f"{r} {s}" for r in ("10", "2", "3", "4", "5") for s in ("Diamonds", "Hearts", "Spades", "Trefoils")]
    shown = ["59", *order]
    fix: dict[str, str | None] = {name: order[i + 1] for i, name in enumerate(shown[:19])}
    fix["5 Spades"] = None  # never used in the dataset
    fix["5 Trefoils"] = "10 Diamonds"
    return {k.lower(): v for k, v in fix.items()}


LABEL_FIX = _build_label_fix()


def map_category_name(name: str) -> str | None:
    name = LABEL_FIX.get(name.strip().lower(), name)
    if name is None:
        return None
    parts = name.strip().lower().split()
    if len(parts) != 2:
        return None
    rank, suit_word = parts
    suit = SUIT_MAP.get(suit_word)
    rank = rank.upper()
    if not suit or rank not in {"A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"}:
        return None
    code = f"{rank}{suit}"
    return code if code in CLASS_TO_ID else None


def ensure_teacher_weights() -> Path:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    if TEACHER_PT_SRC.exists() and TEACHER_PT_SRC.stat().st_size > 1_000_000:
        shutil.copy2(TEACHER_PT_SRC, TEACHER_PT_DST)
    if TEACHER_PT_DST.exists() and TEACHER_PT_DST.stat().st_size > 1_000_000:
        print(f"[prep] Using teacher/base weights: {TEACHER_PT_DST} ({TEACHER_PT_DST.stat().st_size:,} bytes)")
        return TEACHER_PT_DST
    print(f"[prep] Downloading MIT YOLO11n base weights...")
    req = urllib.request.Request(TEACHER_URL, headers={"User-Agent": "poker-ai-guide/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(TEACHER_PT_DST, "wb") as f:
        shutil.copyfileobj(r, f)
    return TEACHER_PT_DST


def ensure_francesco_dataset() -> Path:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    if not TAR_PATH.exists() or TAR_PATH.stat().st_size < 10_000_000:
        print(f"[prep] Downloading Francesco/poker-cards-cxcvz (59.8 MB)...")
        req = urllib.request.Request(TAR_URL, headers={"User-Agent": "poker-ai-guide/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(TAR_PATH, "wb") as f:
            shutil.copyfileobj(r, f)
    print(f"[prep] Archive size: {TAR_PATH.stat().st_size / (1024 * 1024):.1f} MB")
    if not (RAW_DIR.exists() and any(RAW_DIR.rglob("*.json"))):
        if RAW_DIR.exists():
            shutil.rmtree(RAW_DIR)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[prep] Extracting archive -> {RAW_DIR} ...")
        with tarfile.open(TAR_PATH, "r:gz") as tf:
            tf.extractall(RAW_DIR)
    return RAW_DIR


def load_font(size: int):
    for p in (
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\georgiab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\DejaVuSerif-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_suit(draw: ImageDraw.ImageDraw, suit: str, cx: float, cy: float, size: float, color):
    if suit == "S":
        pts = []
        for deg in range(0, 360, 6):
            t = math.radians(deg)
            x = 16 * (math.sin(t) ** 3)
            y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((cx + x / 17.0 * size * 0.55, cy - y / 17.0 * size * 0.55 - size * 0.08))
        draw.polygon(pts, fill=color)
        draw.polygon([(cx, cy + size * 0.12), (cx - size * 0.18, cy + size * 0.52), (cx + size * 0.18, cy + size * 0.52)], fill=color)
    elif suit == "H":
        pts = []
        for deg in range(0, 360, 6):
            t = math.radians(deg)
            x = 16 * (math.sin(t) ** 3)
            y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
            pts.append((cx + x / 17.0 * size * 0.55, cy - y / 17.0 * size * 0.55))
        draw.polygon(pts, fill=color)
    elif suit == "D":
        draw.polygon([(cx, cy - size * 0.55), (cx + size * 0.42, cy), (cx, cy + size * 0.55), (cx - size * 0.42, cy)], fill=color)
    else:
        r = size * 0.23
        draw.ellipse((cx - r, cy - r * 1.65, cx + r, cy + r * 0.35), fill=color)
        draw.ellipse((cx - r * 1.75, cy - r * 0.35, cx + r * 0.25, cy + r * 1.65), fill=color)
        draw.ellipse((cx - r * 0.25, cy - r * 0.35, cx + r * 1.75, cy + r * 1.65), fill=color)
        draw.polygon([(cx, cy + size * 0.05), (cx - size * 0.18, cy + size * 0.52), (cx + size * 0.18, cy + size * 0.52)], fill=color)


def make_varied_bg(size: int, rng: random.Random) -> Image.Image:
    palettes = [
        (18, 86, 54),   # green felt
        (24, 58, 96),   # casino blue felt
        (96, 30, 32),   # burgundy felt
        (96, 68, 42),   # warm wood
        (56, 46, 38),   # walnut desk
        (28, 32, 38),   # dark slate
        (110, 108, 102),# concrete/gray
    ]
    r0, g0, b0 = rng.choice(palettes)
    np_rng = np.random.default_rng(rng.randint(0, 1_000_000))
    yy, xx = np.mgrid[0:size, 0:size]
    vig = np.clip(1.0 - 0.4 * np.sqrt(((xx - size / 2) / size) ** 2 + ((yy - size / 2) / size) ** 2), 0.45, 1.1)
    arr = np.zeros((size, size, 3), dtype=np.float32)
    arr[..., 0] = r0 * vig
    arr[..., 1] = g0 * vig
    arr[..., 2] = b0 * vig
    arr += np_rng.normal(0, rng.uniform(3.0, 9.0), (size, size, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def generate_synthetic_corner_sample(code: str, rng: random.Random, img_size: int = 416):
    """Render a tilted playing card with an analytical top-left corner index box and optional peeking occlusion."""
    suit = code[-1]
    rank = code[:-1]
    is_red = suit in ("H", "D")
    col = (rng.randint(172, 215), rng.randint(18, 42), rng.randint(18, 42), 255) if is_red else (
        rng.randint(12, 32), rng.randint(14, 34), rng.randint(18, 42), 255
    )

    bg = make_varied_bg(img_size, rng).convert("RGBA")
    cw = rng.randint(190, 250)
    ch = int(round(cw * 1.4))
    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(card)
    paper = rng.randint(230, 248)
    d.rounded_rectangle((2, 2, cw - 3, ch - 3), radius=int(cw * 0.06), fill=(paper, paper, paper - 4, 255), outline=(65, 65, 65, 255), width=2)

    # Top-left corner index region (local card coords)
    f_size = int(cw * (0.175 if rank == "10" else 0.215))
    f_corner = load_font(f_size)
    tb = d.textbbox((0, 0), rank, font=f_corner)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    cx_idx = cw * 0.145
    d.text((cx_idx - tw / 2, ch * 0.045), rank, fill=col, font=f_corner)
    suit_sz = cw * 0.145
    suit_cy = ch * 0.045 + th + suit_sz * 0.68
    draw_suit(d, suit, cx_idx, suit_cy, suit_sz, col)

    # Local bbox of top-left corner index
    pad = cw * 0.03
    tl_x1 = max(2, cx_idx - max(tw, suit_sz) * 0.62 - pad)
    tl_y1 = max(2, ch * 0.03)
    tl_x2 = min(cw - 2, cx_idx + max(tw, suit_sz) * 0.62 + pad)
    tl_y2 = min(ch - 2, suit_cy + suit_sz * 0.62 + pad)

    # Bottom-right rotated copy
    br = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    db = ImageDraw.Draw(br)
    db.text((cx_idx - tw / 2, ch * 0.045), rank, fill=col, font=f_corner)
    draw_suit(db, suit, cx_idx, suit_cy, suit_sz, col)
    card = Image.alpha_composite(card, br.rotate(180))
    d = ImageDraw.Draw(card)

    # Center graphic so the model sees realistic card context
    if rank == "A":
        draw_suit(d, suit, cw / 2, ch / 2, cw * 0.48, col)
    elif rank in ("J", "Q", "K"):
        d.rectangle((cw * 0.24, ch * 0.21, cw * 0.76, ch * 0.79), outline=(45, 72, 130, 255), width=2, fill=(235, 238, 244, 255))
        draw_suit(d, suit, cw / 2, ch * 0.39, cw * 0.24, col)
        fc = load_font(int(cw * 0.30))
        cb = d.textbbox((0, 0), rank, font=fc)
        d.text((cw / 2 - (cb[2] - cb[0]) / 2, ch * 0.49), rank, fill=col, font=fc)
    else:
        n = int(rank)
        layouts = {
            2: [(0.5, 0.28), (0.5, 0.72)],
            3: [(0.5, 0.25), (0.5, 0.5), (0.5, 0.75)],
            4: [(0.34, 0.26), (0.66, 0.26), (0.34, 0.74), (0.66, 0.74)],
            5: [(0.34, 0.26), (0.66, 0.26), (0.5, 0.5), (0.34, 0.74), (0.66, 0.74)],
            6: [(0.34, 0.26), (0.66, 0.26), (0.34, 0.5), (0.66, 0.5), (0.34, 0.74), (0.66, 0.74)],
            7: [(0.34, 0.24), (0.66, 0.24), (0.5, 0.37), (0.34, 0.5), (0.66, 0.5), (0.34, 0.76), (0.66, 0.76)],
            8: [(0.34, 0.22), (0.66, 0.22), (0.5, 0.36), (0.34, 0.5), (0.66, 0.5), (0.5, 0.64), (0.34, 0.78), (0.66, 0.78)],
            9: [(0.34, 0.22), (0.66, 0.22), (0.34, 0.4), (0.66, 0.4), (0.5, 0.5), (0.34, 0.6), (0.66, 0.6), (0.34, 0.78), (0.66, 0.78)],
            10: [(0.34, 0.22), (0.66, 0.22), (0.5, 0.31), (0.34, 0.41), (0.66, 0.41), (0.34, 0.59), (0.66, 0.59), (0.5, 0.69), (0.34, 0.78), (0.66, 0.78)],
        }
        for px, py in layouts[n]:
            draw_suit(d, suit, cw * px, ch * py, cw * 0.16, col)

    angle = rng.uniform(-22, 22)
    rot_card = card.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    rw, rh = rot_card.size
    ox = rng.randint(max(-20, (img_size - rw) // 2 - 40), min(img_size - rw + 20, (img_size - rw) // 2 + 40))
    oy = rng.randint(max(-20, (img_size - rh) // 2 - 30), min(img_size - rh + 20, (img_size - rh) // 2 + 30))

    bg.alpha_composite(rot_card, (ox, oy))

    def map_corners(lx1, ly1, lx2, ly2):
        rad = -math.radians(angle)  # PIL rotates CCW
        cx0, cy0 = cw / 2, ch / 2
        rcx, rcy = rw / 2, rh / 2
        pts = [(lx1, ly1), (lx2, ly1), (lx2, ly2), (lx1, ly2)]
        xs, ys = [], []
        for px, py in pts:
            dx, dy = px - cx0, py - cy0
            rx = dx * math.cos(rad) - dy * math.sin(rad) + rcx + ox
            ry = dx * math.sin(rad) + dy * math.cos(rad) + rcy + oy
            xs.append(rx)
            ys.append(ry)
        bx1, by1 = max(0, min(xs)), max(0, min(ys))
        bx2, by2 = min(img_size, max(xs)), min(img_size, max(ys))
        return bx1, by1, bx2, by2

    boxes = [map_corners(tl_x1, tl_y1, tl_x2, tl_y2)]
    br_box = map_corners(cw - tl_x2, ch - tl_y2, cw - tl_x1, ch - tl_y1)

    # 60% of synthetic samples emulate God of Gamblers II peeking corner occlusion
    if rng.random() < 0.60:
        occ = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(occ)
        _, _, tx2, ty2 = boxes[0]
        cut_x = min(img_size, tx2 + rng.uniform(8, 36))
        cut_y = min(img_size, ty2 + rng.uniform(10, 42))
        sleeve_col = rng.choice([(14, 17, 22, 250), (30, 26, 24, 248), (112, 82, 64, 245)])
        od.polygon([(cut_x, 0), (img_size, 0), (img_size, img_size), (0, img_size), (0, cut_y), (cut_x - 10, cut_y - 6)], fill=sleeve_col)
        bg = Image.alpha_composite(bg, occ)
    else:
        boxes.append(br_box)

    out = bg.convert("RGB")
    if rng.random() < 0.45:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))

    cls_id = CLASS_TO_ID[code]
    yolo_lines = []
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue
        cx_n = ((x1 + x2) / 2) / img_size
        cy_n = ((y1 + y2) / 2) / img_size
        yolo_lines.append(f"{cls_id} {cx_n:.6f} {cy_n:.6f} {bw / img_size:.6f} {bh / img_size:.6f}")
    return out, yolo_lines


def find_coco_splits(raw_dir: Path) -> list[tuple[str, Path, Path]]:
    splits = []
    for json_path in sorted(raw_dir.rglob("*.json")):
        if json_path.name == "dataset_info.json":
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not (isinstance(data, dict) and "images" in data and "annotations" in data and "categories" in data):
            continue
        stem = (json_path.parent.name + " " + json_path.name).lower()
        if "val" in stem:
            split = "val"
        elif "test" in stem:
            split = "test"
        elif "train" in stem:
            split = "train"
        else:
            continue
        # Image directory is typically json_path.parent
        img_dir = json_path.parent
        if not any(img_dir.glob("*.jpg")) and not any(img_dir.glob("*.png")):
            alt = json_path.parent.parent / split
            if alt.exists():
                img_dir = alt
        splits.append((split, json_path, img_dir))
    return splits


def main():
    from ultralytics import YOLO

    rng = random.Random(42)
    teacher_pt = ensure_teacher_weights()
    raw_dir = ensure_francesco_dataset()

    print("[prep] Inspecting extracted archive layout...")
    splits = find_coco_splits(raw_dir)
    if not splits:
        sample_files = [str(p.relative_to(raw_dir)) for p in list(raw_dir.rglob("*"))[:25]]
        raise RuntimeError(f"Could not find COCO split JSON files in {raw_dir}. Sample: {sample_files}")
    for sp, jp, idir in splits:
        print(f"  found split={sp:5s} | json={jp.relative_to(raw_dir)} | imgs={idir.relative_to(raw_dir)}")

    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for sp in ("train", "val", "test"):
        (DS_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (DS_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    teacher = YOLO(str(teacher_pt))
    t_names = teacher.names
    t_classes = [t_names[i] for i in sorted(t_names.keys())] if isinstance(t_names, dict) else list(t_names)
    assert t_classes == CANONICAL_CLASSES, "Teacher class order mismatch!"

    stats = {
        "realImages": {"train": 0, "val": 0, "test": 0},
        "realBoxes": {"train": 0, "val": 0, "test": 0},
        "synthImages": {"train": 0, "val": 0},
        "synthBoxes": {"train": 0, "val": 0},
        "classCoverage": set(),
        "realTrainBoxesByCard": dict.fromkeys(CANONICAL_CLASSES, 0),
    }

    test_gt_manifest = []

    for split, json_path, img_dir in splits:
        coco = json.loads(json_path.read_text(encoding="utf-8"))
        cat_id_to_code = {}
        for c in coco["categories"]:
            mapped = map_category_name(c["name"])
            if mapped:
                cat_id_to_code[c["id"]] = mapped

        imgs_by_id = {im["id"]: im for im in coco["images"]}
        anns_by_img: dict[int, list] = {}
        for a in coco["annotations"]:
            code = cat_id_to_code.get(a["category_id"])
            if code:
                anns_by_img.setdefault(a["image_id"], []).append((code, a["bbox"]))

        print(f"[prep] Processing real split '{split}' ({len(imgs_by_id)} photos)...")
        kept_imgs = 0
        for img_id, im_meta in imgs_by_id.items():
            fn = im_meta["file_name"]
            src_img = img_dir / fn
            if not src_img.exists():
                matches = list(raw_dir.rglob(Path(fn).name))
                if not matches:
                    continue
                src_img = matches[0]
            gt_list = anns_by_img.get(img_id, [])
            if not gt_list:
                continue

            img = Image.open(src_img).convert("RGB")
            w, h = img.size

            if split == "test":
                # Keep full test set with human GT card labels for unbiased Base vs Trained evaluation
                out_name = f"real_test_{img_id}.jpg"
                img.save(DS_DIR / "images" / "test" / out_name, quality=92)
                test_gt_manifest.append(
                    {
                        "file": out_name,
                        "gtCards": sorted({c for c, _ in gt_list}),
                    }
                )
                stats["realImages"]["test"] += 1
                kept_imgs += 1
                continue

            # Teacher-verified corner-index labeling on train/val
            pred = teacher.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
            yolo_lines = []
            for box in pred.boxes:
                p_cls = t_classes[int(box.cls[0])]
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                bcx, bcy = (x1 + x2) / 2, (y1 + y2) / 2
                # Accept ONLY if class strictly matches a GT card AND center lies inside its GT box
                matched = False
                for gt_code, (gx, gy, gw, gh) in gt_list:
                    if p_cls == gt_code and (gx - 6 <= bcx <= gx + gw + 6) and (gy - 6 <= bcy <= gy + gh + 6):
                        matched = True
                        break
                if not matched:
                    continue
                bw, bh = x2 - x1, y2 - y1
                if bw < 6 or bh < 6:
                    continue
                cls_id = CLASS_TO_ID[p_cls]
                yolo_lines.append(f"{cls_id} {bcx / w:.6f} {bcy / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                stats["classCoverage"].add(p_cls)
                if split == "train":
                    stats["realTrainBoxesByCard"][p_cls] += 1

            if not yolo_lines:
                continue

            out_name = f"real_{split}_{img_id}.jpg"
            img.save(DS_DIR / "images" / split / out_name, quality=92)
            (DS_DIR / "labels" / split / f"real_{split}_{img_id}.txt").write_text(
                "\n".join(yolo_lines) + "\n", encoding="utf-8"
            )
            stats["realImages"][split] += 1
            stats["realBoxes"][split] += len(yolo_lines)
            kept_imgs += 1

        print(f"  -> kept {kept_imgs} images (realBoxes={stats['realBoxes'][split]})")

    # A card with no real boxes is trained as background, so refuse to continue.
    missing = [c for c, n in stats["realTrainBoxesByCard"].items() if n < 20]
    if missing:
        raise RuntimeError(f"Too few real training boxes for {missing}: check the dataset's category names")

    # Add synthetic peeking-corner samples covering all 52 classes (train=364, val=52)
    print("[prep] Generating synthetic peeking-corner & varied-surface samples...")
    for split, repeats in (("train", 7), ("val", 1)):
        idx = 0
        for code in CANONICAL_CLASSES:
            for _ in range(repeats):
                img, lines = generate_synthetic_corner_sample(code, rng, img_size=416)
                if not lines:
                    continue
                name = f"synth_{split}_{idx:04d}_{code}"
                img.save(DS_DIR / "images" / split / f"{name}.jpg", quality=90)
                (DS_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                stats["synthImages"][split] += 1
                stats["synthBoxes"][split] += len(lines)
                stats["classCoverage"].add(code)
                idx += 1

    # Write dataset.yaml
    yaml_lines = [
        f"path: {DS_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(CANONICAL_CLASSES)}",
        "names:",
    ]
    for i, c in enumerate(CANONICAL_CLASSES):
        yaml_lines.append(f"  {i}: {c}")
    (DS_DIR / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    (TEMP_ROOT / "test_gt_manifest.json").write_text(json.dumps(test_gt_manifest, indent=2), encoding="utf-8")

    summary = {
        "realImages": stats["realImages"],
        "realBoxes": stats["realBoxes"],
        "synthImages": stats["synthImages"],
        "synthBoxes": stats["synthBoxes"],
        "classCoverageCount": len(stats["classCoverage"]),
        "totalClasses": len(CANONICAL_CLASSES),
        "realTrainBoxesByCard": stats["realTrainBoxesByCard"],
        "testGtPhotos": len(test_gt_manifest),
    }
    (TEMP_ROOT / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[prep] DATASET READY:", json.dumps(summary, indent=2), flush=True)
    os._exit(0)  # Windows ROCm can hang during interpreter shutdown


if __name__ == "__main__":
    main()
