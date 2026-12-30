"""
Score a model on every test set it has not trained on, the same way the app decodes it.

    python scripts/evaluate_sets.py [--model FILE.ort|FILE.onnx] [--sets photos web-dev web-test crops]

  photos    128 held-out photos of the training deck (human labels)
  web-dev   random web photos, hand labelled (data/web-test.json); used to choose between models
  web-test  the other half of those web photos; only for the final comparison
  crops     single-card web images from Kaggle gpiosenka/cards-image-datasetclassification (test folder)
"""

import argparse
import json
from pathlib import Path

import onnxruntime as ort
from PIL import Image

from benchmark_model import DATASET, MANIFEST, ROOT, cluster, letterbox, score
from poker_paths import DATA_ROOT

WEB_DIR = DATA_ROOT / "webtest" / "img"
CROPS = DATA_ROOT / "datasets" / "cards-image-datasetclassification" / "data" / "test"
RANK_WORDS = {"ace": "A", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
              "eight": "8", "nine": "9", "ten": "10", "jack": "J", "queen": "Q", "king": "K"}


def card_from_words(name):
    """'ace of clubs' -> 'AC'; None for jokers."""
    words = name.lower().split()
    if len(words) != 3 or words[0] not in RANK_WORDS:
        return None
    return RANK_WORDS[words[0]] + words[2][0].upper()


def load_set(name):
    if name == "photos":
        return [(DATASET / "test" / i["file"], i["gtCards"]) for i in json.loads(MANIFEST.read_text("utf-8"))]
    if name == "crops":
        return [(p, [card_from_words(d.name)]) for d in sorted(CROPS.iterdir()) if card_from_words(d.name)
                for p in sorted(d.glob("*.jpg"))]
    split = name.removeprefix("web-")
    web = json.loads((ROOT / "data" / "web-test.json").read_text("utf-8"))
    return [(WEB_DIR / i["file"], i["cards"]) for i in web if i["split"] == split]


def main():
    meta = json.loads((ROOT / "model/classes.json").read_text("utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / meta["modelFile"].removeprefix("./"))
    ap.add_argument("--sets", nargs="+", default=["photos", "web-dev", "web-test", "crops"])
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    classes = meta["classes"]
    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    report = {}
    for set_name in args.sets:
        items, preds = [], []
        for path, cards in load_set(set_name):
            image = Image.open(path).convert("RGB")
            preds.append([(classes[c], s) for c, s in cluster(sess.run(None, {name: letterbox(image)})[0])])
            items.append({"gtCards": cards})
        r = score(preds, items, args.threshold)
        report[set_name] = {"photos": len(items), "cards": sum(len(i["gtCards"]) for i in items), **r}
        print(f"{set_name:9s} photos={len(items):4d} recall={r['recall']:.3f} precision={r['precision']:.3f} "
              f"f1={r['f1']:.3f} topCorrect={r['photosTopCardCorrect']:.3f} nothing={r['photosNothingFound']:.3f}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
