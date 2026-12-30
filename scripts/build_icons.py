"""Draw the app icons: a two of spades on a 16x16 grid, so it stays sharp in a browser tab."""
from pathlib import Path

from PIL import Image

ART = """
..############..
.#oooooooooooo#.
.#o####ooooooo#.
.#oooo#ooooooo#.
.#o####ooooooo#.
.#o#ooooo#oooo#.
.#o####o###ooo#.
.#ooooo#####oo#.
.#oooo#######o#.
.#oooo#######o#.
.#oooo#######o#.
.#oooo##o#o##o#.
.#ooooooo#oooo#.
.#oooooo###ooo#.
.#oooooooooooo#.
..############..
""".split()
COLORS = {".": (0, 0, 0, 0), "#": (0x14, 0x1C, 0x2B, 255), "o": (0xF4, 0xF7, 0xF8, 255)}
SCREEN = (0x62, 0xBF, 0xCE, 255)
OUT = Path(__file__).resolve().parent.parent / "icons"


def save(name, size, scale, background=COLORS["."]):
    card = Image.new("RGBA", (16, 16))
    card.putdata([COLORS[c] for row in ART for c in row])
    card = card.resize((16 * scale, 16 * scale), Image.NEAREST)
    icon = Image.new("RGBA", (size, size), background)
    icon.alpha_composite(card, ((size - card.width) // 2,) * 2)
    icon.save(OUT / f"{name}.png", optimize=True)


assert len(ART) == 16 and all(len(row) == 16 for row in ART)
save("icon-48", 48, 3)
save("icon-192", 192, 12)
save("icon-512", 512, 32)
save("icon-180", 180, 9, SCREEN)  # iOS fills transparency with black
save("icon-maskable-512", 512, 18, SCREEN)  # Android may crop to a circle
