"""Draws docs/examples.jpg. Every score in it is measured here, not typed in.

    pip install samepic imagehash pillow scikit-image pooch
    python docs/make_examples.py
"""
import io
from pathlib import Path

import imagehash
import samepic
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
from skimage import data

PHOTOS = [Image.fromarray(f()).convert("RGB") for f in (data.chelsea, data.coffee, data.rocket)]
CUTOFF = 8  # ImageHash pHash distance that counts as a match, as in the README table


def smaller(im):
    im = im.resize((im.width // 4, im.height // 4), Image.LANCZOS)
    im.save(b := io.BytesIO(), "JPEG", quality=40)
    return Image.open(b).convert("RGB")


def cropped(im):
    w, h = im.size
    return im.crop((int(w * 0.22), int(h * 0.12), int(w * 0.87), int(h * 0.82)))


def screenshot(im):
    w = 540
    im = im.resize((w, im.height * w // im.width), Image.LANCZOS)
    out = Image.new("RGB", (w, im.height + 330), (18, 18, 20))
    d = ImageDraw.Draw(out)
    d.text((24, 14), "9:41", "white", ImageFont.load_default(24))
    d.ellipse((24, 70, 74, 120), (90, 120, 200))
    d.text((90, 80), "photos_daily", "white", ImageFont.load_default(24))
    out.paste(im, (0, 140))
    y = 140 + im.height
    d.text((24, y + 24), "1,204 likes", "white", ImageFont.load_default(24))
    d.text((24, y + 64), "look at this one", (190, 190, 190), ImageFont.load_default(24))
    d.rounded_rectangle((190, y + 160, 350, y + 166), 3, (200, 200, 200))
    return out


def filtered(im):
    g = ImageOps.colorize(ImageOps.grayscale(im), (40, 10, 60), (255, 225, 170), (200, 90, 90))
    return ImageEnhance.Contrast(Image.blend(im, g, 0.75)).enhance(1.5)


def tilted(im):
    return im.rotate(14, Image.BICUBIC, expand=True, fillcolor=(245, 245, 245))


def drawn_on(im):
    im = im.copy()
    d, (w, h) = ImageDraw.Draw(im), im.size
    d.rectangle((0, int(h * 0.76), w, h), (255, 214, 0))
    d.text((w / 2, h * 0.88), "SALE TODAY", "black", ImageFont.load_default(int(h * 0.17)), anchor="mm")
    d.ellipse((w * 0.04, h * 0.05, w * 0.30, h * 0.05 + w * 0.26), (225, 30, 60))
    d.text((w * 0.17, h * 0.05 + w * 0.13), "-50%", "white", ImageFont.load_default(int(w * 0.09)), anchor="mm")
    return im


EDITS = [("Shrunk", smaller), ("Cropped", cropped), ("Screenshot", screenshot), ("Filtered", filtered), ("Tilted", tilted), ("Drawn on", drawn_on)]

COL, PIC, GAP, TOP, ROW = 236, 220, 16, 70, 300
GOOD, BAD, INK = (22, 130, 70), (196, 40, 50), (30, 32, 36)


def mark(d, x, y, ok):
    if ok:
        d.line([(x, y + 9), (x + 7, y + 16), (x + 19, y + 1)], GOOD, 4, "curve")
    else:
        d.line([(x, y), (x + 16, y + 16)], BAD, 4)
        d.line([(x + 16, y), (x, y + 16)], BAD, 4)


sheet = Image.new("RGB", (COL * 7 + GAP, TOP + ROW * len(PHOTOS)), "white")
d = ImageDraw.Draw(sheet)
head, small = ImageFont.load_default(28), ImageFont.load_default(23)
wins = [0, 0]
for c, name in enumerate(["Original"] + [n for n, _ in EDITS]):
    d.text((GAP + c * COL + PIC / 2, 38), name, INK, head, anchor="mm")
for r, photo in enumerate(PHOTOS):
    for c, (name, edit) in enumerate([("Original", None)] + EDITS):
        im = edit(photo) if edit else photo
        x, y = GAP + c * COL, TOP + r * ROW
        t = ImageOps.contain(im, (PIC, PIC - 10), Image.LANCZOS)
        px, py = x + (PIC - t.width) // 2, y + (PIC - 10 - t.height) // 2
        sheet.paste(t, (px, py))
        d.rectangle((px - 1, py - 1, px + t.width, py + t.height), outline=(205, 208, 212))
        if edit:
            ours = samepic.compare(photo, im)
            dist = imagehash.phash(photo) - imagehash.phash(im)
            wins[0] += ours >= 50
            wins[1] += dist <= CUTOFF
            print(f"row {r + 1} {name:10} samepic {ours:5.1f}   ImageHash distance {dist}")
            for k, (label, ok) in enumerate((("samepic", ours >= 50), ("ImageHash", dist <= CUTOFF))):
                d.text((x + 24, y + 216 + 30 * k), label, INK, small)
                mark(d, x + 168, y + 221 + 30 * k, ok)
print(f"matched: samepic {wins[0]}, ImageHash {wins[1]}, of {len(PHOTOS) * len(EDITS)}")
sheet.save(Path(__file__).with_name("examples.jpg"), quality=88, optimize=True)
