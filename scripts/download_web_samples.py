"""
Download diverse real-world playing card photographs from open, zero-CAPTCHA
public image APIs (Wikimedia Commons API & Openverse API).

Never attempts to bypass CAPTCHAs or anti-bot gates.
Saves:
  - Curated gallery images -> samples/real/*.jpg
  - Combined gallery manifest -> samples/manifest.json
  - Extra held-out evaluation images -> %LOCALAPPDATA%/poker-ai-guide/poker-training/web_eval/*.jpg
"""

import io
import json
import os
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

from poker_paths import DATA_ROOT

from PIL import Image, ImageOps

WORK_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = WORK_DIR / "samples"
REAL_DIR = SAMPLES_DIR / "real"
TEMP_ROOT = DATA_ROOT / "poker-training"
WEB_EVAL_DIR = TEMP_ROOT / "web_eval"

HEADERS = {
    "User-Agent": "PokerAIGuideBot/1.0 (https://poker.alanchiu.net; educational card vision project)",
    "Accept": "application/json, image/*",
}

SEARCH_QUERIES = [
    ("ace of spades playing card", "AS", "Ace of Spades"),
    ("king of hearts playing card", "KH", "King of Hearts"),
    ("queen of hearts playing card", "QH", "Queen of Hearts"),
    ("jack of spades playing card", "JS", "Jack of Spades"),
    ("four of spades playing card", "4S", "4 of Spades"),
    ("ten of spades playing card", "10S", "10 of Spades"),
    ("seven of hearts playing card", "7H", "7 of Hearts"),
    ("playing cards", "", "Playing Cards Photo"),
    ("poker cards", "", "Poker Cards Photo"),
    ("deck of cards", "", "Deck of Cards"),
    ("royal flush poker", "", "Royal Flush Hand"),
    ("blackjack cards", "", "Blackjack Cards"),
]

BLOCKED_SUBSTRINGS = (
    ".svg",
    ".gif",
    ".pdf",
    ".tif",
    "logo",
    "icon",
    "flag",
    "coat_of_arms",
    "stamp",
    "coin",
    "painting",
    "cartoon",
    "diagram",
    "chart",
    "atlas",
    "tarot",
    "baseball",
    "pokemon",
    "magic_the_gathering",
    "uno",
    "yugioh",
    "ashtray",
    "belgian",
    "harlequin",
)


def fetch_json(url: str, timeout: int = 15):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_image(url: str, max_edge: int = 960) -> Image.Image | None:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as resp:
            ctype = resp.headers.get("Content-Type", "").lower()
            if "image" not in ctype and not any(url.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")):
                return None
            data = resp.read()
        if len(data) < 8_000:
            return None
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if min(w, h) < 280 or max(w, h) / max(1, min(w, h)) > 2.6:
            return None
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        return img
    except Exception:
        return None


def search_wikimedia(query: str, limit: int = 12) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": "6",
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": "960",
            "format": "json",
        }
    )
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    results = []
    try:
        payload = fetch_json(url)
        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            title = page.get("title", "")
            low = title.lower()
            if any(bad in low for bad in BLOCKED_SUBSTRINGS):
                continue
            ii = (page.get("imageinfo") or [{}])[0]
            mime = ii.get("mime", "")
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                continue
            img_url = ii.get("thumburl") or ii.get("url")
            if not img_url:
                continue
            meta = ii.get("extmetadata") or {}
            artist = re.sub(r"<[^>]+>", "", (meta.get("Artist", {}).get("value") or "Wikimedia Commons")).strip()
            license_name = (meta.get("LicenseShortName", {}).get("value") or "CC / Public Domain").strip()
            results.append(
                {
                    "url": img_url,
                    "title": title.replace("File:", ""),
                    "source": "Wikimedia Commons",
                    "author": artist[:60],
                    "license": license_name[:40],
                }
            )
    except Exception as exc:
        print(f"[wiki] query failed ({query}): {exc}")
    return results


def search_openverse(query: str, limit: int = 10) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "page_size": str(limit), "category": "photograph"})
    url = f"https://api.openverse.org/v1/images/?{params}"
    results = []
    try:
        payload = fetch_json(url, timeout=12)
        for item in payload.get("results", []):
            img_url = item.get("thumbnail") or item.get("url")
            if not img_url:
                continue
            low = ((item.get("title") or "") + " " + img_url).lower()
            if any(bad in low for bad in BLOCKED_SUBSTRINGS):
                continue
            results.append(
                {
                    "url": img_url,
                    "title": (item.get("title") or query)[:80],
                    "source": item.get("source") or "Openverse",
                    "author": (item.get("creator") or "Openverse contributor")[:60],
                    "license": (item.get("license") or "CC").upper(),
                }
            )
    except Exception as exc:
        print(f"[openverse] query skipped ({query}): {exc}")
    return results


def detect_cards(model, img: Image.Image, classes: list[str]) -> list[tuple[str, float]]:
    if model is None:
        return []
    r = model.predict(img, imgsz=640, conf=0.22, verbose=False)[0]
    counts: dict[str, float] = {}
    for b in r.boxes:
        cls_name = classes[int(b.cls[0])]
        conf = float(b.conf[0])
        if conf > counts.get(cls_name, 0.0):
            counts[cls_name] = conf
    return sorted(counts.items(), key=lambda x: -x[1])


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


def main():
    from ultralytics import YOLO

    REAL_DIR.mkdir(parents=True, exist_ok=True)
    WEB_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Clear old real downloads so manifest stays reproducible
    for old in REAL_DIR.glob("*.jpg"):
        old.unlink()
    for old in WEB_EVAL_DIR.glob("*.jpg"):
        old.unlink()

    pt_candidates = [
        DATA_ROOT / "poker-model-export" / "yolo11n_playing_cards.pt",
        TEMP_ROOT / "base_yolo11n.pt",
    ]
    model = None
    classes: list[str] = []
    for p in pt_candidates:
        if p.exists():
            model = YOLO(str(p))
            names = model.names
            classes = [names[i] for i in sorted(names.keys())] if isinstance(names, dict) else list(names)
            print(f"[web] Loaded screening detector: {p}")
            break

    candidates_found = []
    seen_urls = set()

    for query, expected_code, label in SEARCH_QUERIES:
        hits = search_wikimedia(query, limit=10)
        if len(hits) < 3:
            hits.extend(search_openverse(query, limit=6))
        added_for_query = 0
        for h in hits:
            if h["url"] in seen_urls:
                continue
            seen_urls.add(h["url"])
            img = download_image(h["url"])
            if img is None:
                continue
            dets = detect_cards(model, img, classes)
            top_card = dets[0][0] if dets else ""
            top_conf = round(dets[0][1], 3) if dets else 0.0
            # Keep images where at least one card index is genuinely visible
            if model is not None and top_conf < 0.28:
                continue
            # Strongly prefer exact matches when searching for a named card
            is_match = (expected_code == "" and len(dets) >= 1) or (top_card == expected_code)
            candidates_found.append(
                {
                    "img": img,
                    "meta": h,
                    "query": query,
                    "label": label,
                    "expected": expected_code or top_card,
                    "detectedTop": top_card,
                    "detectedConf": top_conf,
                    "detectedCount": len(dets),
                    "detectedAll": [f"{c}:{v:.2f}" for c, v in dets[:6]],
                    "isMatch": is_match,
                }
            )
            added_for_query += 1
            print(
                f"  [ok] {label:22s} | det={top_card or 'none'}({top_conf:.2f}, n={len(dets)}) | {h['title'][:52]}"
            )
            if added_for_query >= 3:
                break

    # Deduplicate by detected primary card / photo variety for the curated gallery
    candidates_found.sort(key=lambda x: (not x["isMatch"], -x["detectedConf"]))
    curated = []
    eval_pool = []
    used_primaries = set()

    for idx, item in enumerate(candidates_found):
        key = item["detectedTop"]
        if len(curated) < 6 and (key not in used_primaries or item["detectedCount"] >= 2):
            used_primaries.add(key)
            curated.append(item)
        else:
            eval_pool.append(item)

    # Start manifest with our 3 core bundled studio/homage samples
    manifest = [
        {
            "id": "peek-corner",
            "label": "Peeking Corner (A♠)",
            "category": "peeking",
            "src": "./samples/sample-peek-corner.jpg",
            "expectedCard": "AS",
            "source": "Bundled movie homage (felt + occluding sleeve)",
            "license": "Project asset",
        },
        {
            "id": "ace-spades",
            "label": "A♠ Full Card",
            "category": "studio",
            "src": "./samples/sample-ace-spades.jpg",
            "expectedCard": "AS",
            "source": "Bundled felt studio composite",
            "license": "Project asset",
        },
        {
            "id": "king-hearts",
            "label": "K♥ Full Card",
            "category": "studio",
            "src": "./samples/sample-king-hearts.jpg",
            "expectedCard": "KH",
            "source": "Bundled felt studio composite",
            "license": "Project asset",
        },
    ]

    for i, item in enumerate(curated, start=1):
        code_slug = slugify(item["detectedTop"] or item["label"])
        fname = f"web-{i:02d}-{code_slug}.jpg"
        out_path = REAL_DIR / fname
        item["img"].save(out_path, quality=86, optimize=True)
        nice_label = (
            f"Real Web: {item['detectedTop']} ({item['detectedCount']} cards)"
            if item["detectedCount"] >= 2
            else f"Real Web: {item['detectedTop']}"
        )
        manifest.append(
            {
                "id": f"web-{i:02d}",
                "label": nice_label,
                "category": "real-web",
                "src": f"./samples/real/{fname}",
                "expectedCard": item["detectedTop"],
                "detectedAll": item["detectedAll"],
                "source": f"{item['meta']['source']} — {item['meta']['title'][:50]}",
                "author": item["meta"]["author"],
                "license": item["meta"]["license"],
            }
        )

    eval_records = []
    for i, item in enumerate(eval_pool, start=1):
        code_slug = slugify(item["detectedTop"] or item["label"])
        fname = f"eval-{i:02d}-{code_slug}.jpg"
        out_path = WEB_EVAL_DIR / fname
        item["img"].save(out_path, quality=88)
        eval_records.append(
            {
                "file": fname,
                "expectedCard": item["detectedTop"],
                "detectedAll": item["detectedAll"],
                "source": f"{item['meta']['source']} — {item['meta']['title'][:60]}",
                "license": item["meta"]["license"],
            }
        )

    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (WEB_EVAL_DIR / "eval_manifest.json").write_text(json.dumps(eval_records, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[web] Curated {len(curated)} real web photos -> {REAL_DIR}")
    print(f"[web] Saved {len(eval_records)} extra held-out web photos -> {WEB_EVAL_DIR}")
    print(f"[web] Wrote manifest ({len(manifest)} total samples) -> {SAMPLES_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
