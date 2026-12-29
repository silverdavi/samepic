# samepic

Find copies of a picture, even after it was cropped, screenshotted, filtered, rotated, written on or saved again. samepic is a Python package and command-line tool for finding duplicate and near-duplicate images.

**[Try it in your browser](https://silverdavi.github.io/samepic/)**: change a photo until samepic stops recognising it, or compare two of your own. Nothing is uploaded.

![Three photos, each edited six ways. samepic matches all 18 edits to their originals; ImageHash matches the 6 that were only shrunk or filtered.](https://raw.githubusercontent.com/silverdavi/samepic/main/docs/examples.jpg)

*Real results from [this script](https://github.com/silverdavi/samepic/blob/main/docs/make_examples.py), with samepic's default settings and ImageHash's pHash at distance 8 or less. These are clear examples; harder edits do get missed, see [How good is it?](#how-good-is-it) Photos: Stefan van der Walt (CC0), Rachel Michetti (CC0), SpaceX (public domain).*

```python
import samepic

samepic.compare("a.jpg", "b.jpg")         # 0 to 100; 50 or more means a copy
samepic.find("photo.jpg", "my_photos/")   # the closest copies in a folder
samepic.dedupe("my_photos/")              # groups of copies
```

It needs only NumPy and OpenCV. There is no graphics card to set up, nothing extra to download, and no server. It never deletes or changes your files.

## When to use it

- To find or group duplicate photos in a folder, or near-duplicates in an image data set.
- To check whether one picture is an edited copy of another, or find which photo a crop or screenshot came from.

**Use something else** for pictures that only show a similar thing (an image embedding model such as CLIP), for exact copies of files (a file hash such as SHA-256), or when you need a fingerprint to keep in a database ([ImageHash](https://github.com/JohannesBuchner/imagehash) or PDQ).

For AI coding agents there is a short guide in plain text: [llms.txt](https://silverdavi.github.io/samepic/llms.txt).

## Install

```bash
pip install samepic
```

Python 3.10 or newer, on Mac, Windows or Linux. There are no ready-made packages for Alpine Linux.

**iPhone photos (HEIC)** need one more small package:

```bash
pip install "samepic[heic]"
```

Without it, HEIC photos are listed as skipped. They open much more slowly than JPEGs, about 0.2 s for a 12 to 24 megapixel photo on a busy Apple M5 Ultra, so a big folder of them takes a while.

## Use

Pictures can be paths, bytes, NumPy arrays (RGB order) or PIL images. A folder is searched all the way down.

```python
for group in samepic.dedupe("my_photos/"):
    print(group)

library = samepic.Library("my_photos/")   # read once, search many times
library.find("photo.jpg")                 # [Match(image=..., score=97.3), ...]
library.groups()
```

From the terminal (add `--json` for scripts):

```bash
samepic compare a.jpg b.jpg
samepic find photo.jpg my_photos/
samepic dedupe my_photos/
```

Files that can't be opened are listed in `.skipped`, and the rest carry on.

## Modes

| Mode | What it does | Use it for |
|---|---|---|
| `auto` (default) | A quick look first, then a close look at whatever that didn't settle | Almost everything |
| `accurate` | A close look at every picture | Checking `auto`; it found the same copies in our test |
| `fast` | Only the quick look, with a 0.45 MB neural network | Resized, re-saved or lightly edited copies |
| `flash` | One glance: reads JPEGs at an eighth of their size, then uses an even smaller network (0.14 MB) | The same light edits, in big folders of JPEGs |

The close look matches small details between two pictures, works out how one was moved to make the other, then lays them on top of each other to see whether the pixels agree.

## How good is it?

We hid copies of known photos among 100,000 others and used the cutoffs that ship with the package. The numbers are the share of copies found.

| | Light edits | Hard edits | Nastiest edits | Real edits | Library photos also matched |
|---|---|---|---|---|---|
| **samepic `auto`** | **100%** | **87%** | **54%** | **58%** | 1,136 |
| samepic `fast` | 82% | 20% | 27% | 7% | 229 |
| samepic `flash` | 84% | 20% | 34% | 6% | 246 |
| ImageHash pHash, 64-bit, distance ≤ 8 | 63% | 14% | 31% | 4% | 429 |
| ImageHash pHash, 256-bit, distance ≤ 70 | 69% | 18% | 33% | 6% | 262 |

- **Light:** resize, re-save, screenshot, small crop, colours, text. **Hard:** rotation, perspective, 60% crop, blur, print and scan, painting over, several at once, placed inside another picture. **Nastiest:** 85% crop, tiny size, very dark, bad print, mostly painted over, many edits piled up.
- **Real edits** are 229 pictures from the public Copydays set, edited by people. That is a small set, so read 58% as roughly 52 to 64%. We made the other edits ourselves, and the network was trained on similar ones (on different photos).
- **Library photos also matched** counts extra photos (for ImageHash, pairs) matched among the 100,000 themselves. Most of them really do belong together; see below.

### Against stronger tools

A second test compares samepic 0.5.0 with tools made for harder edits. To be fair to all of them, each tool gets its own best cutoff: the one that lets through 1 wrong match per million wrong pairs. The edited pictures are the same as above, hidden among 5,157 photos.

| | Light edits | Hard edits | Nastiest edits | Real edits |
|---|---|---|---|---|
| **samepic `auto`** | **100%** | **96%** | **64%** | **71%** |
| [Meta's SSCD](https://github.com/facebookresearch/sscd-copy-detection), a 99 MB network made for finding copies | 100% | 86% | 38% | 49% |
| samepic `fast` | 99.7% | 61% | 48% | 29% |
| samepic `flash` | 99% | 52% | 46% | 27% |
| [imagededup](https://github.com/idealo/imagededup)'s neural network | 95% | 22% | 5% | 15% |
| ImageHash pHash, 256-bit | 75% | 26% | 34% | 10% |
| [PDQ](https://github.com/facebook/ThreatExchange/tree/main/pdq) | 72% | 24% | 34% | 8% |
| ImageHash pHash, 64-bit | 69% | 16% | 33% | 4% |

- **You won't get exactly these numbers from samepic.** Its built-in cutoff is stricter than the one used here. With it, `auto` found 100%, 87%, 54% and 62%, with half as many wrong matches.
- **Real edits:** `auto` found 22 points more than SSCD (95% range: 16 to 28).
- **Hard edits:** most of the gap to SSCD comes from pictures placed inside another picture (94% against 22%). Without those it is 97% against 95%.
- **SSCD** was used by itself, on pictures resized to 320 × 320. Its authors describe extra steps that can improve it, which we did not try.
- We made the light, hard and nastiest edits ourselves, so they may suit samepic better than your pictures would. The real edits are the fairest test, but there are only 229.

To run this comparison yourself, with [uv](https://docs.astral.sh/uv/) installed (it downloads 1.2 GB of photos and models, plus the other tools):

```bash
uv run https://raw.githubusercontent.com/silverdavi/samepic/main/tools/compare_rivals.py data/
```

[The script](https://github.com/silverdavi/samepic/blob/main/tools/compare_rivals.py) also shows exactly how each edit is made, and [its results](https://github.com/silverdavi/samepic/blob/main/tools/compare_rivals_results.json) list every edit separately.

## What a match means

**A match is not always a strict copy.** In the 100,000-photo test, `auto` made 1,019 groups. We looked at a random 96. About 5 joined unrelated pictures. Some of the rest were true copies, but most showed the same scene photographed moments apart. **Look before you delete anything.**

Known mix-ups:

- The same printed thing in different places: stop signs, logos, posters. The largest group in the test was 16 different stop signs.
- A lone aeroplane or bird on an empty sky.
- Mirrored pictures are not matched.

The cutoffs were chosen on this same photo library, so expect somewhat different results on yours. `flash` was scored on the hidden copies twice: its first version did worse on the nastiest edits, so we added a check of small details, tuned on separate practice copies.

## Speed and memory

On an Apple M5 Ultra (36 cores) that was also busy with other work:

| 100,000 photos of about 640 × 480 | Time | Peak memory |
|---|---|---|
| `flash` | about 10 s | 1.5 GB |
| `fast` | about 40 s with version 0.2.0 | 3.3 GB |
| `auto` | about 2.5 min with version 0.2.0 | 12 GB |

`fast`, `auto` and `accurate` have become faster since, and find the same groups. Time for 5,000 photos:

| | `auto` | `accurate` | What changed |
|---|---|---|---|
| 0.2.0 → 0.3.0 | 5.7 → 3.8 s | 5.7 → 3.4 s | Features are found in our own C code instead of OpenCV's |
| 0.3.0 → 0.4.0 | 5.0 → 3.1 s | 4.6 → 3.2 s | Photos are opened several at a time, with less waiting between threads |

The computer was busier for the second row, so compare within a row, not between them. We have not repeated the 100,000-photo run.

Everything is kept in memory, and nothing is saved between runs yet.

`flash` is faster than ImageHash. Time to read and fingerprint one JPEG on one core:

| | about 640 × 480 | several megapixels |
|---|---|---|
| **samepic `flash`** | **0.47 ms** | **3.4 ms** |
| ImageHash pHash | 1.4 ms | 14 ms |
| ImageHash pHash, with Pillow told to read JPEGs small (`draft`) | 1.0 ms | 8.5 ms |

With 24 workers each, `flash` read about 40,000 of the small photos a second and pHash about 12,500. The gain is for JPEGs: other formats have to be opened in full. The other modes do more work and are slower than ImageHash.

## Where it has been tested

All tests pass, and the same photos give the same copies and groups, on:

| System | Python |
|---|---|
| macOS, Apple chip | 3.10, 3.12, 3.14 |
| Ubuntu 24.04, Intel | 3.10, 3.14 |
| Amazon Linux 2023, ARM | 3.10, 3.14 |
| Windows Server 2025, Intel | 3.10, 3.14 |

The automatic tests also run on Intel Macs and on every change.

The network was trained on photos from the COCO data set. MIT licence, except for one table taken from OpenCV ([BSD licence](https://github.com/silverdavi/samepic/blob/main/LICENSE-ORB.txt)).
