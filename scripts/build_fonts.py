"""
Cut the web fonts down to the characters the app shows. Run after changing any Chinese text:

    python scripts/build_fonts.py <folder with the .ttf files from github.com/google/fonts>
"""

import re
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "fonts"
SOURCES = [
    # file, weight, output, Chinese?
    ("CrimsonText-SemiBold.ttf", None, "crimson-text-semibold.woff", False),
    ("ChironSungHK[wght].ttf", 600, "chiron-sung-hk.woff", True),
    ("ChocolateClassicalSans-Regular.ttf", None, "chocolate-classical-sans.woff", True),
]


def main():
    text = "".join((ROOT / "js" / f).read_text("utf-8") for f in ("i18n.js", "subtitle.js"))
    chinese = set(re.findall(r"[\u3000-\u9fff\uff00-\uffef◀]", text))
    latin = {chr(c) for c in range(0x20, 0x7F)}
    for name, weight, out, is_chinese in SOURCES:
        path = next(p for p in Path(sys.argv[1]).rglob("*.ttf") if p.name.replace("%5B", "[").replace("%5D", "]") == name)
        opts = subset.Options(flavor="woff", layout_features=["kern"])
        font = TTFont(path)
        sub = subset.Subsetter(opts)
        sub.populate(text="".join(chinese if is_chinese else latin))
        sub.subset(font)
        if weight:
            font = instantiateVariableFont(font, {"wght": weight})
        font.flavor = "woff"
        font.save(OUT / out)
        print(out, (OUT / out).stat().st_size, "bytes")
    (OUT / "charset.txt").write_text("".join(sorted(chinese)) + "\n", "utf-8")


if __name__ == "__main__":
    main()
