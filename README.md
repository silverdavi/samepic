# samepic

Find copies of a picture, even after it was cropped, screenshotted, filtered, rotated, written on or saved again.

```python
import samepic

samepic.compare("a.jpg", "b.jpg")         # 0 to 100; 50 or more means a copy
samepic.find("photo.jpg", "my_photos/")   # the closest copies in a folder
samepic.dedupe("my_photos/")              # groups of copies
```

It needs only NumPy and OpenCV. There is no graphics card to set up, nothing extra to download, and no server. It never deletes or changes your files.

## Install

Python 3.10 or newer. Not on PyPI yet, so pick the line for your system:

**Mac, Apple chip**

```bash
pip install https://github.com/silverdavi/samepic/releases/download/v0.1.0/samepic-0.1.0-cp310-abi3-macosx_11_0_arm64.whl
```

**Mac, Intel**

```bash
pip install https://github.com/silverdavi/samepic/releases/download/v0.1.0/samepic-0.1.0-cp310-abi3-macosx_10_9_x86_64.whl
```

**Linux, Intel or AMD**

```bash
pip install https://github.com/silverdavi/samepic/releases/download/v0.1.0/samepic-0.1.0-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl
```

**Linux, ARM**

```bash
pip install https://github.com/silverdavi/samepic/releases/download/v0.1.0/samepic-0.1.0-cp310-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl
```

**Windows**

```bash
pip install https://github.com/silverdavi/samepic/releases/download/v0.1.0/samepic-0.1.0-cp310-abi3-win_amd64.whl
```

On anything else, this builds it for you and needs a C compiler:

```bash
pip install git+https://github.com/silverdavi/samepic
```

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

The close look matches small details between two pictures, works out how one was moved to make the other, then lays them on top of each other to see whether the pixels agree.

## How good is it?

We hid copies of known photos among 100,000 others and used the cutoffs that ship with the package. The numbers are the share of copies found.

| | Light edits | Hard edits | Nastiest edits | Real edits | Library photos also matched |
|---|---|---|---|---|---|
| **samepic `auto`** | **100%** | **87%** | **54%** | **58%** | 1,136 |
| samepic `fast` | 82% | 20% | 27% | 7% | 229 |
| ImageHash pHash, 64-bit, distance ≤ 8 | 63% | 14% | 31% | 4% | 429 |
| ImageHash pHash, 256-bit, distance ≤ 70 | 69% | 18% | 33% | 6% | 262 |

- **Light:** resize, re-save, screenshot, small crop, colours, text. **Hard:** rotation, perspective, 60% crop, blur, print and scan, painting over, several at once, placed inside another picture. **Nastiest:** 85% crop, tiny size, very dark, bad print, mostly painted over, many edits piled up.
- **Real edits** are 229 pictures from the public Copydays set, edited by people. That is a small set, so read 58% as roughly 52 to 64%. We made the other edits ourselves, and the network was trained on similar ones (on different photos).
- **Library photos also matched** counts extra photos (for ImageHash, pairs) matched among the 100,000 themselves. Most of them really do belong together; see below.

## What a match means

**A match is not always a strict copy.** In the 100,000-photo test, `auto` made 1,019 groups. We looked at a random 96. About 5 joined unrelated pictures. Some of the rest were true copies, but most showed the same scene photographed moments apart. **Look before you delete anything.**

Known mix-ups:

- The same printed thing in different places: stop signs, logos, posters. The largest group in the test was 16 different stop signs.
- A lone aeroplane or bird on an empty sky.
- Mirrored pictures are not matched.

The cutoffs were chosen on this same photo library, so expect somewhat different results on yours.

## Speed and memory

On an Apple M5 Ultra (36 cores) that was also busy with other work:

| 100,000 photos of about 640 × 480 | Time | Peak memory |
|---|---|---|
| `fast` | about 40 s | 3.3 GB |
| `auto` | about 2.5 min | 12 GB |

For comparison, ImageHash fingerprinted the same photos in 14 s using 24 processes. samepic does more work and is slower. Everything is kept in memory, and nothing is saved between runs yet.

## Where it has been tested

All tests pass, and the same photos give the same copies and groups, on:

| System | Python |
|---|---|
| macOS, Apple chip | 3.10, 3.12, 3.14 |
| Ubuntu 24.04, Intel | 3.10, 3.14 |
| Amazon Linux 2023, ARM | 3.10, 3.14 |
| Windows Server 2025, Intel | 3.10, 3.14 |

The automatic tests also run on Intel Macs and on every change. Alpine Linux is not supported by the ready-made packages.

The network was trained on photos from the COCO data set. MIT licence.
