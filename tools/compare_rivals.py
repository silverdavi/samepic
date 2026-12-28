# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "samepic>=0.4",
#   "ImageHash==5.0.3",
#   "pdqhash==0.2.11",
#   "imagededup==0.3.3.post2",
#   "torch==2.8.*",          # newer versions cannot open Meta's SSCD file
#   "torchvision==0.23.*",
#   "numpy==2.5.5",
#   "opencv-python-headless==5.1.0.95",
#   "pillow==13.0.0",        # draws the text in some edits, so its version matters
# ]
# [[tool.uv.index]]
# name = "torch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "torch-cpu", marker = "sys_platform == 'linux'" }
# torchvision = { index = "torch-cpu", marker = "sys_platform == 'linux'" }
# ///
"""The test behind "Against stronger tools" in the README.

    uv run tools/compare_rivals.py some-empty-folder/

It downloads 1.2 GB (photos from COCO and Copydays, and Meta's SSCD), needs about 3 GB of disk, and prints the table. That
took 8 minutes on a server with 64 cores. compare_rivals_results.json holds what it found there, for every edit.

The library is 157 Copydays originals and the 5,000 photos of COCO val2017. The copies to find are 500 of those COCO
photos, each edited in 22 ways by the code below, and the 229 Copydays pictures that people edited by hand.

Tools give scores on very different scales, and each could be made to look bad with a badly chosen cutoff. So each gets
its own best one here: the lowest that lets through at most 1 wrong match per million wrong pairs. It is found on these
same pictures, for every tool alike. "Built-in" is what samepic finds with the cutoff it comes with.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

COPYDAYS = "https://dl.fbaipublicfiles.com/vissl/datasets/copydays_"
DOWNLOADS = {
    "val2017.zip": ("http://images.cocodataset.org/zips/val2017.zip", "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"),
    "original.tar.gz": (COPYDAYS + "original.tar.gz", "8b85b7914fd0145bc258bde3440f6a622243ca91ee085fe2025ce7bdeb0bfb8e"),
    "strong.tar.gz": (COPYDAYS + "strong.tar.gz", "7852c64aa4a37e8329ce08159fc947c16f09c66737db0a2479a90fc9ae40760c"),
    "sscd.pt": (
        "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt",
        "9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56",
    ),
}
GROUPS = {
    "Light": ["resize", "jpeg", "screenshot", "crop10", "crop20", "colour", "text"],
    "Hard": ["rotate", "perspective", "crop60", "blur", "printscan", "paint", "combo", "embed"],
    "Nastiest": ["crop85", "lowres", "dark", "badprint", "paintover", "pileup"],
    "Real": ["real"],
}
EDITED = slice(3500, 4000)  # the COCO photos that get edited; none was used to choose anything in samepic
BACKGROUNDS = slice(4000, 4200)  # and those that "embed" pastes them on


# ---- The edits. r decides everything, so the pictures come out the same every time. ----


def crop(im, r, area):
    """Without `area` of the picture (0 to 1)."""
    w, h = im.size
    k = (1 - area) ** 0.5
    cw, ch = int(w * k), int(h * k)
    x, y = r.randint(0, w - cw), r.randint(0, h - ch)
    return im.crop((x, y, x + cw, y + ch))


def warp(a, r, k):
    """Seen at an angle: every corner moves inwards by up to k."""
    h, w = a.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    moved = corners + np.float32([[r.uniform(0, k) * w * (1 if x == 0 else -1), r.uniform(0, k) * h * (1 if y == 0 else -1)] for x, y in corners])
    return cv2.warpPerspective(a, cv2.getPerspectiveTransform(corners, moved), (w, h), borderValue=(r.randint(0, 255),) * 3)


def scribble(a, r, n, width):
    h, w = a.shape[:2]
    for _ in range(n):
        points = np.array([[r.randint(0, w), r.randint(0, h)] for _ in range(4)], np.int32)
        cv2.polylines(a, [points], False, [r.randint(0, 255) for _ in range(3)], width(), cv2.LINE_AA)
    return a


def light(im, kind, r):
    w, h = im.size
    quality = 85
    if kind == "resize":
        k = r.uniform(0.3, 0.6)
        im = im.resize((int(w * k), int(h * k)), Image.LANCZOS)
    elif kind == "jpeg":
        quality = r.randint(10, 25)
    elif kind.startswith("crop"):
        im = crop(im, r, int(kind[4:]) / 100)
    elif kind == "colour":
        for change in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            im = change(im).enhance(r.choice([r.uniform(0.55, 0.8), r.uniform(1.25, 1.5)]))
    elif kind == "text":
        d, font = ImageDraw.Draw(im), ImageFont.load_default(size=max(14, h // 9))
        d.text((w * 0.05, h * r.choice([0.05, 0.8])), "BIG SALE TODAY", fill="white", stroke_width=3, stroke_fill="black", font=font)
        s = h // 5
        x = r.randint(0, w - s)
        y = r.randint(int(h * 0.3), int(h * 0.6))
        d.ellipse((x, y, x + s, y + s), fill=(220, 30, 40))
    elif kind == "screenshot":  # of a phone: title bar, margins, room for a caption
        k = r.uniform(0.6, 0.95)
        im = im.resize((int(w * k), int(h * k)), Image.LANCZOS)
        a, b = im.size
        paper, ink = ((20,) * 3, (230,) * 3) if r.random() < 0.5 else ((250,) * 3, (30,) * 3)
        top, side, bottom = int(b * r.uniform(0.08, 0.18)), int(a * r.uniform(0, 0.06)), int(b * r.uniform(0.1, 0.25))
        out = Image.new("RGB", (a + 2 * side, b + top + bottom), paper)
        out.paste(im, (side, top))
        d, font = ImageDraw.Draw(out), ImageFont.load_default(size=max(10, top // 3))
        d.text((10, top // 4), "9:41   Photos", fill=ink, font=font)
        d.text((10, top + b + bottom // 5), "Liked by 1,204 others", fill=ink, font=font)
        im = out
    return im, quality


def hard(im, kind, r, backgrounds):
    a = np.array(im)
    h, w = a.shape[:2]
    quality = 80
    if kind == "rotate":
        angle = r.choice([-1, 1]) * r.uniform(5, 35)
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, r.uniform(0.8, 1.1))
        a = cv2.warpAffine(a, turn, (w, h), borderValue=(r.choice([0, 255]),) * 3)
    elif kind == "perspective":
        a = warp(a, r, 0.22)
    elif kind == "crop60":
        a = np.array(crop(im, r, 0.6))
    elif kind == "blur":
        a = cv2.GaussianBlur(a, (0, 0), max(w, h) * r.uniform(0.005, 0.011))
    elif kind == "printscan":
        a = warp(a, r, 0.08)
        a = cv2.GaussianBlur(a, (0, 0), max(w, h) * r.uniform(0.002, 0.005)).astype(np.float32) / 255
        a = a ** r.uniform(0.6, 1.6) * np.float32([r.uniform(0.75, 1) for _ in range(3)]) * r.uniform(0.6, 0.95) + r.uniform(0, 0.2)
        shade = np.linspace(r.uniform(0.6, 1), r.uniform(0.6, 1), w, dtype=np.float32)[None, :, None]
        a = a * shade + np.random.default_rng(r.randint(0, 9**9)).normal(0, r.uniform(0.02, 0.07), a.shape)
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        quality = 60
    elif kind == "paint":
        a = scribble(a, r, r.randint(3, 6), lambda: max(w, h) // r.randint(12, 22))
    elif kind == "combo":
        for x in ("crop20", "colour", "text", "screenshot"):
            im, _ = light(im, x, r)
        a = np.array(im)
        quality = 35
    elif kind == "embed":  # placed inside another picture
        page = np.array(Image.open(r.choice(backgrounds)).convert("RGB").resize((640, 480)))
        s = r.uniform(0.4, 0.55)
        k = min(640 * s / w, 480 * s / h) * 1.15
        small = cv2.resize(a, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)[:480, :640]
        x, y = r.randint(0, 640 - small.shape[1]), r.randint(0, 480 - small.shape[0])
        page[y : y + small.shape[0], x : x + small.shape[1]] = small
        a = page
    return Image.fromarray(a), quality


def nasty(im, kind, r):
    a = np.array(im)
    h, w = a.shape[:2]
    longest, quality = max(w, h), 70
    noise = np.random.default_rng(r.randint(0, 9**9))

    def dim(a, low, high, grain):
        f = a.astype(np.float32) / 255
        f = f ** r.uniform(low, high) * r.uniform(0.25, 0.5) + noise.normal(0, grain, a.shape)
        return (np.clip(f, 0, 1) * 255).astype(np.uint8)

    if kind == "crop85":
        a = np.array(crop(im, r, 0.85))
    elif kind == "lowres":
        s = r.uniform(80, 130) / longest
        a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        quality = 30
    elif kind == "dark":
        a = dim(a, 1.5, 2.6, 0.04)
    elif kind == "badprint":
        a = warp(a, r, 0.18)
        a = dim(cv2.GaussianBlur(a, (0, 0), longest * r.uniform(0.005, 0.01)), 0.7, 1.8, 0.05)
        quality = 40
    elif kind == "paintover":
        a = scribble(a, r, r.randint(7, 11), lambda: longest // 12)
    elif kind == "pileup":
        a = warp(np.array(crop(im, r, 0.55)), r, 0.15)
        a = cv2.GaussianBlur(a, (0, 0), max(a.shape) * 0.006)
        a = dim(scribble(a, r, 3, lambda: max(a.shape) // 18), 0.6, 1.8, 0.04)
        quality = 35
    return Image.fromarray(a), quality


def edit_photo(job):
    path, folder, backgrounds = job
    name, out = os.path.basename(path)[:-4], []
    for kind in [*GROUPS["Light"], "crop40", *GROUPS["Hard"], *GROUPS["Nastiest"]]:  # crop40 is made but not in a group
        im = Image.open(path).convert("RGB")
        if kind in GROUPS["Nastiest"]:
            im, quality = nasty(im, kind, random.Random(f"r2bfinal{name}{kind}"))
        else:
            r = random.Random(f"r2final{name}{kind}")
            im, quality = hard(im, kind, r, backgrounds) if kind in GROUPS["Hard"] else light(im, kind, r)
        file = f"{folder}/{kind}_{name}.jpg"
        im.save(file, quality=quality)
        out.append((file, kind, path))
    return out


# ---- Photos ----


def fetch(folder):
    os.makedirs(folder, exist_ok=True)
    for name, (url, digest) in DOWNLOADS.items():
        file = f"{folder}/{name}"
        if not os.path.exists(file):
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, file + ".part")
            os.replace(file + ".part", file)
        with open(file, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise SystemExit(f"{file} is not the file this test was made with. Delete it to download it again.")
    if not os.path.isdir(f"{folder}/val2017"):
        with zipfile.ZipFile(f"{folder}/val2017.zip") as z:
            z.extractall(folder)
    for name in ("original", "strong"):
        with tarfile.open(f"{folder}/{name}.tar.gz") as t:
            t.extractall(f"{folder}/{name}", filter="data")


class Test:
    """The library, the copies to find, and which library photo each one comes from."""

    def __init__(self, folder):
        coco = sorted(glob.glob(f"{folder}/val2017/*.jpg"))
        self.library = sorted(glob.glob(f"{folder}/original/*.jpg")) + coco
        made = f"{folder}/edited"
        os.makedirs(made, exist_ok=True)
        with get_context("spawn").Pool() as pool:
            rows = sum(pool.map(edit_photo, [(p, made, coco[BACKGROUNDS]) for p in coco[EDITED]]), [])
        rows += [(p, "real", f"{folder}/original/{os.path.basename(p)[:4]}00.jpg") for p in sorted(glob.glob(f"{folder}/strong/*.jpg"))]
        where = {p: i for i, p in enumerate(self.library)}
        self.copies = [p for p, _, _ in rows]
        self.kind = np.array([k for _, k, _ in rows])
        self.source = np.array([where[s] for _, _, s in rows])
        self.pasted_on = [where[p] for p in coco[BACKGROUNDS]]
        print(f"{len(self.library)} library photos, {len(self.copies)} copies to find", flush=True)


# ---- The tools. Each gives copies x library scores; higher means more alike. ----


def fingerprint(job):
    tool, path = job
    if tool == "PDQ":
        import pdqhash

        return np.packbits(pdqhash.compute(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))[0])
    import imagehash

    return np.packbits(imagehash.phash(Image.open(path), 16 if "256" in tool else 8).hash)


def hashes(test, tool):
    with get_context("spawn").Pool() as pool:
        h = np.stack(pool.map(fingerprint, [(tool, p) for p in test.library + test.copies], chunksize=50))
    h = np.ascontiguousarray(h).view(np.uint64).reshape(len(h), -1)
    n = len(test.library)
    return -np.stack([np.bitwise_count(h[:n] ^ x).sum(1, dtype=np.int32) for x in h[n:]]).astype(np.float32)


_net = {}


def embed(job):
    import torch
    from torchvision import transforms as T

    tool, weights, paths = job
    if tool not in _net:
        torch.set_num_threads(4)
        if tool == "Meta SSCD":  # one of the two ways of preparing pictures that its authors suggest
            net = torch.jit.load(weights, map_location="cpu")
            prepare = T.Compose([T.Resize([320, 320]), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        else:
            from imagededup.methods import CNN

            cnn = CNN(verbose=False)
            net, prepare = cnn.model.to("cpu"), cnn.transform
        _net[tool] = net.eval(), prepare
    net, prepare = _net[tool]
    with torch.no_grad():
        x = net(torch.stack([prepare(Image.open(p).convert("RGB")) for p in paths]))
    return x.reshape(len(paths), -1).float().numpy()


def network(test, tool, weights):
    paths = test.library + test.copies
    if tool != "Meta SSCD":
        embed((tool, weights, paths[:1]))  # downloads its network once, before many processes want it
    with get_context("spawn").Pool(max(1, (os.cpu_count() or 4) // 4)) as pool:
        x = np.concatenate(pool.map(embed, [(tool, weights, paths[i : i + 32]) for i in range(0, len(paths), 32)], chunksize=1))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    n = len(test.library)
    return x[n:] @ x[:n].T


def ours(test, mode):
    import samepic

    samepic._api.round = lambda x, digits=0: x  # scores are normally rounded to 0.1; here ties would matter
    library = samepic.Library(test.library, mode)
    where = {p: i for i, p in enumerate(test.library)}
    out = np.zeros((len(test.copies), len(where)), np.float32)

    def find(k):
        for m in library.find(test.copies[k], limit=len(where), min_score=1e-6):
            out[k, where[m.image]] = m.score

    find(0)  # prepares the library, before the threads start
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(find, range(len(test.copies))))
    return out


# ---- Scores ----


def measure(test, s, built_in=None):
    every = np.arange(len(s))
    right = s[every, test.source]
    wrong = s.copy()
    wrong[every, test.source] = -np.inf
    wrong[np.ix_(test.kind == "embed", test.pasted_on)] = -np.inf  # the background really is in the picture: neither right nor wrong
    allowed = int(np.isfinite(wrong).sum() * 1e-6)
    cutoff = np.partition(wrong.ravel(), -allowed - 1)[-allowed - 1]

    def shares(found):
        by_kind = {k: 100 * float(found[test.kind == k].mean()) for k in dict.fromkeys(test.kind.tolist())}
        return {**{g: round(float(np.mean([by_kind[k] for k in kinds])), 2) for g, kinds in GROUPS.items()}, "each": {k: round(v, 1) for k, v in by_kind.items()}}

    r = {**shares(right > cutoff), "cutoff": float(cutoff), "wrong": int((wrong > cutoff).sum())}
    if built_in is not None:
        r["built_in"] = {**shares(right >= built_in), "cutoff": built_in, "wrong": int((wrong >= built_in).sum())}
    return r


def main():
    p = argparse.ArgumentParser(description="Compares samepic with other tools that find copies of pictures.")
    p.add_argument("folder", help="where the photos go; use an empty one")
    folder = os.path.abspath(p.parse_args().folder)
    fetch(folder)
    test, results = Test(folder), {}

    def row(name, r):
        print(f"| {name} | " + " | ".join(f"{r[g]:.1f}%" for g in GROUPS) + f" | {r['wrong']} |", flush=True)

    print("\n| | " + " | ".join(GROUPS) + " | Wrong matches |\n|" + "---|" * (len(GROUPS) + 2), flush=True)
    tools = [(t, lambda t=t: hashes(test, t)) for t in ("ImageHash pHash, 64-bit", "ImageHash pHash, 256-bit", "PDQ")]
    tools += [(t, lambda t=t: network(test, t, f"{folder}/sscd.pt")) for t in ("imagededup network", "Meta SSCD")]
    tools += [(f"samepic {m}", lambda m=m: ours(test, m)) for m in ("flash", "fast", "auto")]
    for name, scores in tools:
        start = time.time()
        r = results[name] = measure(test, scores(), 50 if name.startswith("samepic") else None)
        r["seconds"] = round(time.time() - start)
        row(name, r)
        if "built_in" in r:
            row(f"{name}, built-in cutoff", r["built_in"])
    import samepic

    results["samepic version"] = samepic.__version__
    with open(f"{folder}/results.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nEvery edit by itself: {folder}/results.json")


if __name__ == "__main__":
    main()
