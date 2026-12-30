"""
Independent benchmark of the SHIPPED browser model (model/*.onnx) on the
held-out real photos, using the same confidence floor and clustering as js/detector.js.

Labels are the human card labels of the test split, never teacher-generated ones.
Writes data/benchmark.json. CPU only, runs in well under a minute.

    python scripts/benchmark_model.py [--base]     # --base also scores the un-tuned .pt
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from poker_paths import DATA_ROOT

ROOT = Path(__file__).resolve().parent.parent
DATASET = DATA_ROOT / "poker-training" / "yolo_dataset" / "images"
MANIFEST = DATA_ROOT / "poker-training" / "test_gt_manifest.json"
BASE_PT = DATA_ROOT / "poker-training" / "base_yolo11n.pt"
APP_FLOOR = 0.08  # CONF_FLOOR in js/detector.js
THRESHOLDS = (APP_FLOOR, 0.15, 0.25, 0.40, 0.50)
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]


def letterbox(img, size=416):
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = round(w * s), round(h * s)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), ((size - nw) // 2, (size - nh) // 2))
    return (np.asarray(canvas, np.float32) / 255).transpose(2, 0, 1)[None]


def cluster(out, floor=APP_FLOOR, iou_t=0.45, max_clusters=40):
    """Class-agnostic NMS, as decodeYoloOutput does. Returns [(class_id, score)], best first."""
    boxes, scores = out[0, :4].T, out[0, 4:].T
    best, cls = scores.max(1), scores.argmax(1)
    kept = []
    for i in np.argsort(-best):
        if best[i] < floor or len(kept) >= max_clusters:
            break
        cx, cy, w, h = boxes[i]
        b = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        for k, _, _ in kept:
            iw = max(0, min(b[2], k[2]) - max(b[0], k[0]))
            ih = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            inter = iw * ih
            if inter / (w * h + (k[2] - k[0]) * (k[3] - k[1]) - inter + 1e-6) >= iou_t:
                break
        else:
            kept.append((b, int(cls[i]), float(best[i])))
    return [(c, s) for _, c, s in kept]


def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((17, 16)), np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def score(preds, items, threshold):
    tp = fp = fn = complete = top1 = nothing = 0
    for item, dets in zip(items, preds):
        gt = set(item["gtCards"])
        got = {c: s for c, s in reversed(dets) if s >= threshold}
        tp += len(gt & got.keys())
        fp += len(got.keys() - gt)
        fn += len(gt - got.keys())
        complete += gt <= got.keys()
        nothing += not got
        top1 += bool(got) and dets[0][0] in gt
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    n = len(items)
    return {
        "threshold": threshold, "precision": round(p, 4), "recall": round(r, 4),
        "f1": round(2 * p * r / max(1e-9, p + r), 4), "tp": tp, "fp": fp, "fn": fn,
        "photosWithEveryCardFound": round(complete / n, 4),
        "photosTopCardCorrect": round(top1 / n, 4), "photosNothingFound": round(nothing / n, 4),
    }


def main():
    meta = json.loads((ROOT / "model/classes.json").read_text("utf-8"))
    default_model = ROOT / meta.get("modelFile", "model/cards-yolo11n-v2.ort").lstrip("./")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--model", type=Path, default=default_model)
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmark.json")
    args = ap.parse_args()

    classes = meta["classes"]
    items = json.loads(MANIFEST.read_text("utf-8"))
    paths = [DATASET / "test" / i["file"] for i in items]
    images = [Image.open(p).convert("RGB") for p in paths]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
    sess = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    preds = [[(classes[c], s) for c, s in cluster(sess.run(None, {name: letterbox(im)})[0])] for im in images]

    found, total = Counter(), Counter()
    for item, dets in zip(items, preds):
        got = {c for c, _ in dets}
        for card in item["gtCards"]:
            total[card[:-1]] += 1
            found[card[:-1]] += card in got

    # Near-duplicate check: smallest perceptual-hash distance from each test photo to any training photo
    train = np.stack([dhash(p) for p in sorted((DATASET / "train").glob("real_*.jpg"))])
    nearest = np.array([(train != dhash(p)).sum(1).min() for p in paths])

    report = {
        "model": args.model.name,
        "testPhotos": len(items),
        "testCards": sum(total.values()),
        "appConfidenceFloor": APP_FLOOR,
        "shipped": [score(preds, items, t) for t in THRESHOLDS],
        "recallByRank": {r: {"found": found[r], "total": total[r], "recall": round(found[r] / max(1, total[r]), 4)} for r in RANKS},
        "nearDuplicatesOfTraining": {"hashBits": 256, "within10": int((nearest <= 10).sum()), "within25": int((nearest <= 25).sum()), "medianDistance": float(np.median(nearest))},
    }

    if args.base:
        from ultralytics import YOLO

        model = YOLO(str(BASE_PT))
        report["base"] = {}
        for size in (416, 640):
            base_preds = []
            for im in images:
                r = model.predict(im, imgsz=size, conf=APP_FLOOR, device="cpu", verbose=False)[0]
                base_preds.append(sorted(((classes[int(b.cls[0])], float(b.conf[0])) for b in r.boxes), key=lambda x: -x[1]))
            report["base"][str(size)] = [score(base_preds, items, t) for t in THRESHOLDS]

    args.out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
