"""
Build the large multi-deck training set on top of prepare_dataset.py's output.

  synth_decks.py   generated scenes, a different deck design in every image
  Francesco        the real photos already in yolo_dataset
  andy8744         playing-cards-object-detection-dataset (CC0, Kaggle)
  jaypradipshah    the-complete-playing-card-dataset (real photos, Kaggle)

Download the two Kaggle sets into %LOCALAPPDATA%/poker-ai-guide/datasets/<name>/data first
(docs/training.md). The web test sets in data/web-test.json are never used here.

    python scripts/prepare_large.py
"""

import json
import os
import random
import re
import shutil

import synth_decks
from poker_paths import DATA_ROOT
from prepare_dataset import CANONICAL_CLASSES, CLASS_TO_ID

TRAIN_DIR = DATA_ROOT / "poker-training"
BASE_SET = TRAIN_DIR / "yolo_dataset"
OUT = TRAIN_DIR / "yolo_large"
SETS = DATA_ROOT / "datasets"
ANDY = SETS / "playing-cards-object-detection-dataset" / "data"
JAY = SETS / "the-complete-playing-card-dataset" / "data"
TEACHER = TRAIN_DIR / "runs" / "local_cards" / "weights" / "best.pt"
if not TEACHER.exists():
    TEACHER = TRAIN_DIR / "base_yolo11n.pt"


def images_in(folder):
    return sorted(folder.glob("*.jpg"))


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def prepare_jay():
    """These photos label one corner per card; add the other where the previous model agrees on the card."""
    from ultralytics import YOLO

    teacher = YOLO(str(TEACHER))
    images, labels = OUT / "jay" / "images", OUT / "jay" / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    out, added = [], 0
    for src in images_in(JAY / "Images" / "Images"):
        match = re.match(r"(10|[2-9AJQK])([CDHS])", src.stem.upper())
        original = JAY / "YOLO_Annotations" / "YOLO_Annotations" / f"{src.stem}.txt"
        if not match or not original.exists():
            continue
        cls = CLASS_TO_ID[match[0]]
        boxes = []
        for line in original.read_text("utf-8").split("\n"):
            parts = line.split()
            if len(parts) == 5:
                x, y, w, h = map(float, parts[1:])
                boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        if not boxes:
            continue
        result = teacher.predict(str(src), imgsz=640, conf=0.3, verbose=False)[0]
        for box, found in zip(result.boxes.xyxyn.tolist(), result.boxes.cls.tolist()):
            if int(found) == cls and all(iou(box, b) < 0.2 for b in boxes):
                boxes.append(box)
                added += 1
        dst = images / src.name
        shutil.copy2(src, dst)
        (labels / f"{src.stem}.txt").write_text("".join(
            f"{cls} {(a + c) / 2:.6f} {(b + d) / 2:.6f} {c - a:.6f} {d - b:.6f}\n" for a, b, c, d in boxes), "utf-8")
        out.append(dst)
    print(f"[large] jay: {len(out)} photos, {added} second corners added", flush=True)
    return out


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rng = random.Random(42)

    for split, count, seed in (("train", 20000, 1), ("val", 800, 2)):
        synth_decks.generate(OUT / f"decks_{split}" / "images", OUT / f"decks_{split}" / "labels", count, seed)
        print(f"[large] generated {count} {split} scenes", flush=True)

    jay = prepare_jay()
    rng.shuffle(jay)
    jay_val = jay[: len(jay) // 10]
    jay_train = jay[len(jay) // 10:]

    andy = images_in(ANDY / "train" / "images")
    andy_val = images_in(ANDY / "valid" / "images")
    splits = {
        # The Francesco photos appear twice: they are the only casino-style real multi-card photos
        "train": images_in(OUT / "decks_train" / "images") + images_in(BASE_SET / "images" / "train") * 2
        + jay_train + rng.sample(andy, min(5000, len(andy))),
        "val": images_in(OUT / "decks_val" / "images") + images_in(BASE_SET / "images" / "val")
        + jay_val + rng.sample(andy_val, min(400, len(andy_val))),
    }
    for split, files in splits.items():
        (OUT / f"{split}.txt").write_text("".join(f"{p.as_posix()}\n" for p in files), "utf-8")
        print(f"[large] {split}: {len(files)} images", flush=True)

    stats = {"trainImages": len(splits["train"]), "valImages": len(splits["val"]), "generatedScenes": 20000,
             "jayTrainPhotos": len(jay_train), "andyTrainImages": min(5000, len(andy))}
    (TRAIN_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2), "utf-8")

    yaml = [f"path: {OUT.as_posix()}", "train: train.txt", "val: val.txt", f"nc: {len(CANONICAL_CLASSES)}", "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(CANONICAL_CLASSES)]
    (OUT / "dataset.yaml").write_text("\n".join(yaml) + "\n", "utf-8")
    os._exit(0)  # Windows ROCm can hang during interpreter shutdown


if __name__ == "__main__":
    main()
