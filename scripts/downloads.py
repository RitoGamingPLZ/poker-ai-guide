"""Downloads pinned to one exact file.

A .pt checkpoint is a pickle: loading it runs whatever code is inside. So a file is only used when its
SHA-256 matches the one reviewed here, whether it was just downloaded or was already on disk.
"""

import hashlib
import shutil
import urllib.request
from pathlib import Path

BASE_WEIGHTS_URL = (
    "https://huggingface.co/shrimantasatpati/yolov11_playing_cards_detection/"
    "resolve/7b8e6a71f0392544624dfc0b67730e679ece19ee/detect/yolo11n_playing_cards/weights/best.pt"
)
BASE_WEIGHTS_SHA256 = "2617719f994cbb91e974c9f3c3a7f63e83a5cd0d9004342636099c79260260b6"

POKER_CARDS_URL = (
    "https://huggingface.co/datasets/Francesco/poker-cards-cxcvz/"
    "resolve/678ef951ad5a7d96fc7a057344e879a97a9f90cd/dataset.tar.gz"
)
POKER_CARDS_SHA256 = "5d9e043d7addc18d8ebc9d75eae0b2f7aa6ed65fc3c0aeb5eea4f5fa8524d6fa"


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_pinned(url: str, expected: str, dest: Path) -> Path:
    """Return `dest`, downloading it first unless the right file is already there."""
    if dest.exists() and sha256(dest) == expected:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "poker-ai-guide/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(part, "wb") as f:
        shutil.copyfileobj(resp, f)
    actual = sha256(part)
    if actual != expected:
        part.unlink()
        raise RuntimeError(f"{url} is not the expected file: SHA-256 {actual}, expected {expected}")
    part.replace(dest)
    return dest
