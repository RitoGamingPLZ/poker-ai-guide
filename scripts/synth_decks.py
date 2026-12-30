"""
Render training scenes with many different deck designs.

A model trained on photos of one deck fails on others, so every card here gets a random
index font, suit shape, colour scheme and face design, then the cards are fanned, stacked
or scattered with perspective, lighting and camera noise. Labels are the corner indices
that are still visible.

    python scripts/synth_decks.py OUT_DIR --count 16000 [--seed 1]
"""

import argparse
import math
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from prepare_dataset import CANONICAL_CLASSES, CLASS_TO_ID
from poker_paths import DATA_ROOT

SIZE = 512
CW, CH = 300, 420
FONT_NAMES = """arial arialbd ariali times timesbd timesi georgia georgiab verdana verdanab tahoma tahomabd trebuc trebucbd
calibri calibrib cambriab consola consolab cour courbd constan constanb corbel corbelb candara candarab segoeui segoeuib
seguisb impact ariblk bahnschrift framd gara garabd bookos bookosb pala palab GOTHIC GOTHICB BOD_R BOD_B ROCK ROCKB CENTURY
SCHLBKB LFAX LFAXD ELEPHNT PERB TCM_____ TCB_____ COPRGTB FRAHV OLDENGL BAUHS93 BRITANIC CALIST CALISTB COOPBL ENGR""".split()
SYMBOL_FONTS = ["seguisym", "arial", "arialbd", "times", "timesbd", "verdana", "tahoma", "cambria", "segoeui", "consola"]
SUIT_CHARS = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}
FONT_DIR = Path(r"C:\Windows\Fonts")
COURT_DIR = DATA_ROOT / "datasets" / "cards-image-datasetclassification" / "data" / "train"
PIPS = {
    2: [(.5, .24), (.5, .76)], 3: [(.5, .22), (.5, .5), (.5, .78)],
    4: [(.33, .24), (.67, .24), (.33, .76), (.67, .76)],
    5: [(.33, .24), (.67, .24), (.5, .5), (.33, .76), (.67, .76)],
    6: [(.33, .24), (.67, .24), (.33, .5), (.67, .5), (.33, .76), (.67, .76)],
    7: [(.33, .23), (.67, .23), (.5, .37), (.33, .5), (.67, .5), (.33, .77), (.67, .77)],
    8: [(.33, .23), (.67, .23), (.5, .37), (.33, .5), (.67, .5), (.5, .63), (.33, .77), (.67, .77)],
    9: [(.33, .2), (.67, .2), (.33, .4), (.67, .4), (.5, .5), (.33, .6), (.67, .6), (.33, .8), (.67, .8)],
    10: [(.33, .2), (.67, .2), (.5, .3), (.33, .4), (.67, .4), (.33, .6), (.67, .6), (.5, .7), (.33, .8), (.67, .8)],
}


@lru_cache(maxsize=None)
def font(name, size):
    for ext in (".ttf", ".TTF", ".otf"):
        path = FONT_DIR / (name + ext)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.truetype(str(FONT_DIR / "arialbd.ttf"), size)


@lru_cache(maxsize=None)
def suit_mask(suit, font_name, stretch):
    """A suit symbol as a tight greyscale mask, in the shape that font draws it."""
    f = font(font_name, 200)
    im = Image.new("L", (400, 400))
    ImageDraw.Draw(im).text((100, 60), SUIT_CHARS[suit], font=f, fill=255)
    box = im.getbbox()
    if not box or box[2] - box[0] < 40:
        return suit_mask(suit, "seguisym", stretch)
    im = im.crop(box)
    return im.resize((max(1, int(im.width * stretch)), im.height), Image.Resampling.LANCZOS)


def glyph_mask(text, font_name, height, squeeze):
    f = font(font_name, 200)
    im = Image.new("L", (600, 400))
    ImageDraw.Draw(im).text((60, 40), text, font=f, fill=255)
    im = im.crop(im.getbbox())
    return im.resize((max(1, int(im.width * height / im.height * squeeze)), max(1, int(height))), Image.Resampling.LANCZOS)


@lru_cache(maxsize=1)
def court_files():
    return {r: sorted(COURT_DIR.glob(f"{w} of */*.jpg")) for r, w in (("J", "jack"), ("Q", "queen"), ("K", "king"))}


@lru_cache(maxsize=600)
def court_art(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return im.crop((int(w * .22), int(h * .14), int(w * .78), int(h * .86)))


def make_deck_style(rng):
    paper = rng.choice([(250, 250, 248), (245, 240, 224), (232, 222, 196), (255, 255, 255), (222, 224, 228)])
    red = (rng.randint(165, 235), rng.randint(0, 45), rng.randint(10, 80))
    black = (rng.randint(0, 40),) * 2 + (rng.randint(0, 60),)
    colours = {"S": black, "C": black, "H": red, "D": red}
    roll = rng.random()
    if roll < .06:  # four colour deck
        colours = {"S": black, "H": red, "D": (20, 70, 200), "C": (20, 130, 50)}
    elif roll < .11:  # dark deck
        paper = (rng.randint(8, 30),) * 3
        light = (rng.randint(200, 245),) * 3
        accent = rng.choice([(235, 40, 45), (70, 225, 200), (225, 185, 90)])
        colours = {"S": light, "C": light, "H": accent, "D": accent}
    return {
        "paper": paper, "colours": colours,
        "font": rng.choice(FONT_NAMES), "symbol": rng.choice(SYMBOL_FONTS),
        "rank_h": rng.uniform(.095, .17) * (1.25 if rng.random() < .12 else 1),  # some jumbo index decks
        "squeeze": rng.uniform(.7, 1.1), "suit_w": rng.uniform(.085, .14), "stretch": rng.uniform(.85, 1.15),
        "margin_x": rng.uniform(.035, .09), "margin_y": rng.uniform(.03, .075), "gap": rng.uniform(.008, .03),
        "four_index": rng.random() < .08, "radius": rng.uniform(.03, .09),
    }


def render_card(code, style, rng):
    """Returns the card as RGBA and its corner index boxes in card pixels."""
    rank, suit = code[:-1], code[-1]
    colour = style["colours"][suit]
    card = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle(
        (0, 0, CW - 1, CH - 1), radius=int(CW * style["radius"]), fill=style["paper"] + (255,), outline=(120, 120, 120, 255), width=2)

    rank_mask = glyph_mask(rank, style["font"], CH * style["rank_h"], style["squeeze"] * (.8 if rank == "10" else 1))
    small = suit_mask(suit, style["symbol"], round(style["stretch"], 1))
    sw = int(CW * style["suit_w"])
    small = small.resize((sw, max(1, int(sw * small.height / small.width))), Image.Resampling.LANCZOS)
    width = max(rank_mask.width, small.width)
    cx = max(int(CW * style["margin_x"] + width / 2), width // 2 + 4)
    top = int(CH * style["margin_y"])
    suit_y = top + rank_mask.height + int(CH * style["gap"])

    index = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    for mask, y in ((rank_mask, top), (small, suit_y)):
        index.paste(colour + (255,), (cx - mask.width // 2, y), mask)
    pad = 5
    box = (cx - width // 2 - pad, top - pad, cx + width // 2 + pad, suit_y + small.height + pad)
    boxes = [box, (CW - box[2], CH - box[3], CW - box[0], CH - box[1])]

    inner = (box[2] + 2, int(CH * .12), CW - box[2] - 2, int(CH * .88))
    big = suit_mask(suit, style["symbol"], round(style["stretch"], 1))

    def pip(x, y, w, flip=False):
        m = big.resize((w, max(1, int(w * big.height / big.width))), Image.Resampling.LANCZOS)
        if flip:
            m = m.rotate(180)
        card.paste(colour + (255,), (int(x - m.width / 2), int(y - m.height / 2)), m)

    courts = court_files().get(rank) if rank in "JQK" else None
    if rank == "A":
        size = int(CW * rng.uniform(.2, .55))
        pip(CW / 2, CH / 2, size)
        if rng.random() < .35:  # ornate or branded aces
            d = ImageDraw.Draw(card)
            d.ellipse((CW / 2 - size * .75, CH / 2 - size * .85, CW / 2 + size * .75, CH / 2 + size * .85), outline=colour + (255,), width=rng.randint(2, 7))
            d.text((CW * .3, CH * rng.uniform(.74, .82)), rng.choice(["PLAYING CARDS", "BICYCLE", "MADE IN U.S.A.", "POKER"]), font=font(style["font"], 20), fill=colour + (255,))
    elif rank in "JQK":
        w, h = inner[2] - inner[0], inner[3] - inner[1]
        if courts and rng.random() < .92:
            art = court_art(rng.choice(courts)).resize((w, h), Image.Resampling.BILINEAR)
            card.paste(art, inner[:2])
        else:
            card.paste(glyph_mask(rank, style["font"], h * .4, 1).convert("RGB"), (inner[0], inner[1] + h // 4))
        ImageDraw.Draw(card).rectangle(inner, outline=(40, 60, 140, 255), width=rng.randint(1, 4))
    else:
        size = int(CW * rng.uniform(.13, .19))
        for px, py in PIPS[int(rank)]:
            x = inner[0] + (inner[2] - inner[0]) * (px - .2) / .6
            pip(x, CH * py, size, py > .5)

    card = Image.alpha_composite(card, index)
    card = Image.alpha_composite(card, index.rotate(180))
    if style["four_index"]:
        mirrored = index.transform(index.size, Image.Transform.AFFINE, (1, 0, -(CW - 2 * cx), 0, 1, 0))
        card = Image.alpha_composite(Image.alpha_composite(card, mirrored), mirrored.rotate(180))
        x1, y1, x2, y2 = box
        other = (x1 + CW - 2 * cx, y1, x2 + CW - 2 * cx, y2)
        boxes += [other, (CW - other[2], CH - other[3], CW - other[0], CH - other[1])]
    return card, boxes


def background(rng, nrng):
    base = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
    if rng.random() < .5:
        base = np.array(rng.choice([(20, 100, 60), (130, 20, 30), (30, 60, 110), (110, 75, 45), (20, 20, 22), (225, 222, 215)]), np.float32)
    img = np.ones((SIZE, SIZE, 3), np.float32) * base
    for scale in (4, 24, 128):
        noise = nrng.normal(0, rng.uniform(2, 28), (scale, scale if rng.random() < .7 else 4, 1)).astype(np.float32)
        img += cv2.resize(noise, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)[..., None]
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out, "RGBA")
    for _ in range(rng.choice([0, 0, 3, 8, 20])):  # chips, cups, lines and lettering as distractors
        x, y, r = rng.randint(0, SIZE), rng.randint(0, SIZE), rng.randint(5, 60)
        fill = tuple(rng.randint(0, 255) for _ in range(3)) + (rng.randint(120, 255),)
        kind = rng.random()
        if kind < .35:
            d.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=(240, 240, 240, 200), width=3)
        elif kind < .55:
            d.rectangle((x, y, x + r * 2, y + r), outline=fill, width=3)
        elif kind < .7:
            d.line((x, y, x + rng.randint(-200, 200), y + rng.randint(-200, 200)), fill=fill, width=rng.randint(1, 6))
        else:
            text = "".join(rng.choice("ABCDEFGHIJKLMNOPRSTW0123456789 ♠♥♦♣") for _ in range(rng.randint(2, 10)))
            d.text((x, y), text, font=font(rng.choice(FONT_NAMES[:30]), rng.randint(14, 54)), fill=fill)
    return out


def layout(rng):
    """Card placements (centre x, centre y, angle in degrees, height) in scene pixels, back to front."""
    kind = rng.choices(["single", "fan", "row", "scatter", "close"], [2, 4, 2, 3, 1.5])[0]
    turn = rng.uniform(-180, 180) if rng.random() < .2 else rng.gauss(0, 20)
    if kind == "single":
        return [(SIZE / 2 + rng.uniform(-90, 90), SIZE / 2 + rng.uniform(-90, 90), turn, rng.uniform(150, 470))]
    if kind == "close":  # one or two cards filling the frame, partly outside it
        h = rng.uniform(520, 900)
        return [(rng.uniform(.3, .9) * SIZE + i * h * .25, rng.uniform(.4, .9) * SIZE, turn + i * 8, h) for i in range(rng.randint(1, 2))]
    n = rng.randint(2, 6)
    if kind == "fan":
        h, step = rng.uniform(190, 340), rng.uniform(5, 17)
        pivot_x, pivot_y, radius = SIZE / 2 + rng.uniform(-50, 50), SIZE / 2 + rng.uniform(-40, 40) + h * .9, h * .9
        out = []
        for i in range(n):
            a = (i - (n - 1) / 2) * step + turn
            out.append((pivot_x + radius * math.sin(math.radians(a)), pivot_y - radius * math.cos(math.radians(a)), a, h))
        return out
    if kind == "row":
        h = rng.uniform(140, 280)
        dx = h * rng.uniform(.17, .8)
        dx = min(dx, (SIZE - h * .5) / max(1, n - 1))
        y, slope = SIZE / 2 + rng.uniform(-80, 80), rng.uniform(-.2, .2)
        return [(SIZE / 2 + (i - (n - 1) / 2) * dx, y + (i - (n - 1) / 2) * dx * slope, turn * .5 + rng.gauss(0, 3), h) for i in range(n)]
    h = rng.uniform(100, 230)
    return [(rng.uniform(60, SIZE - 60), rng.uniform(60, SIZE - 60), rng.uniform(-180, 180), h) for _ in range(n)]


def make_scene(seed):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    scene = np.array(background(rng, nrng))
    owner = np.full((SIZE, SIZE), -1, np.int16)  # which card is on top at each pixel
    style = make_deck_style(rng)
    places = [] if rng.random() < .03 else layout(rng)
    codes = rng.sample(CANONICAL_CLASSES, len(places))
    cards = []
    jitter = rng.uniform(0, .11) if rng.random() < .7 else 0  # perspective
    for i, ((x, y, angle, h), code) in enumerate(zip(places, codes)):
        card, boxes = render_card(code, style, rng)
        w = h * CW / CH
        rad = math.radians(angle)
        rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
        quad = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) @ rot.T + (x, y)
        quad += nrng.uniform(-jitter, jitter, (4, 2)) * w
        m = cv2.getPerspectiveTransform(np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]]), np.float32(quad))
        # Shrink before warping so small cards are not aliased
        warped = cv2.warpPerspective(np.array(card), m, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        alpha = warped[..., 3:].astype(np.float32) / 255
        shadow = cv2.GaussianBlur(np.roll(alpha[..., 0], (5, 4), (0, 1)), (0, 0), 6)[..., None] * rng.uniform(0, .55)
        scene = (scene * (1 - shadow * (1 - alpha))).astype(np.float32)
        scene = (scene * (1 - alpha) + warped[..., :3] * alpha).astype(np.uint8)
        owner[alpha[..., 0] > .5] = i
        cards.append((code, boxes, m))

    if cards and rng.random() < .25:  # fingers or a sleeve covering part of the hand
        cover = Image.new("L", (SIZE, SIZE))
        d = ImageDraw.Draw(cover)
        skin = rng.choice([(224, 172, 135), (198, 134, 96), (141, 85, 56), (245, 205, 180), (30, 30, 34)])
        for _ in range(rng.randint(1, 3)):
            x, y = rng.randint(60, SIZE - 60), rng.randint(SIZE // 2, SIZE)
            d.line((x, y, x + rng.randint(-60, 60), SIZE + 40), fill=255, width=rng.randint(30, 70))
            d.ellipse((x - 28, y - 28, x + 28, y + 28), fill=255)
        mask = np.array(cover) > 0
        scene[mask] = skin
        owner[mask] = -2

    lines = []
    for i, (code, boxes, m) in enumerate(cards):
        for x1, y1, x2, y2 in boxes:
            pts = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), m)[0]
            full = np.zeros((SIZE, SIZE), np.uint8)
            cv2.fillConvexPoly(full, np.int32(pts), 1)
            area = cv2.contourArea(pts)
            visible = int(((full == 1) & (owner == i)).sum())
            left, top = np.maximum(pts.min(0), 0)
            right, bottom = np.minimum(pts.max(0), SIZE)
            # Hidden, cut off or too small to read: not a label
            if area < 1 or visible < .82 * area or min(right - left, bottom - top) < 9:
                continue
            lines.append(f"{CLASS_TO_ID[code]} {(left + right) / 2 / SIZE:.6f} {(top + bottom) / 2 / SIZE:.6f} "
                         f"{(right - left) / SIZE:.6f} {(bottom - top) / SIZE:.6f}")

    img = scene.astype(np.float32)
    img *= np.array([rng.uniform(.8, 1.15) for _ in range(3)], np.float32) * rng.uniform(.45, 1.2)
    if rng.random() < .5:  # uneven lighting
        gx, gy = np.meshgrid(np.linspace(-1, 1, SIZE), np.linspace(-1, 1, SIZE))
        a = rng.uniform(0, 2 * math.pi)
        img *= (1 + rng.uniform(.1, .5) * (gx * math.cos(a) + gy * math.sin(a)))[..., None].astype(np.float32)
    if rng.random() < .1:
        img = np.repeat(img.mean(2, keepdims=True), 3, 2)
    img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    if rng.random() < .4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.6)))
    if rng.random() < .4:
        noisy = np.array(img, np.float32) + nrng.normal(0, rng.uniform(2, 12), (SIZE, SIZE, 3))
        img = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    return img, lines, rng.randint(55, 95)


def write_scene(job):
    seed, images, labels = job
    img, lines, quality = make_scene(seed)
    img.save(images / f"deck_{seed:08d}.jpg", quality=quality)
    (labels / f"deck_{seed:08d}.txt").write_text("".join(line + "\n" for line in lines), "utf-8")


def generate(out_images, out_labels, count, seed):
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    jobs = [(seed * 1_000_000 + i, out_images, out_labels) for i in range(count)]
    with ProcessPoolExecutor() as pool:
        list(pool.map(write_scene, jobs, chunksize=32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    generate(args.out / "images", args.out / "labels", args.count, args.seed)


if __name__ == "__main__":
    main()
