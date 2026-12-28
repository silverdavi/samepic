import io
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import samepic
from samepic import _api, _native, _print
from samepic.__main__ import main


def scene(seed, w=640, h=480):
    """A made-up picture with plenty of shapes, different for every seed."""
    r = np.random.default_rng(seed)
    im = cv2.resize(r.integers(0, 255, (6, 8, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(60):
        c = tuple(int(x) for x in r.integers(0, 255, 3))
        x, y, s = int(r.integers(0, w)), int(r.integers(0, h)), int(r.integers(8, 70))
        kind = r.integers(0, 3)
        if kind == 0:
            cv2.circle(im, (x, y), s // 2, c, -1)
        elif kind == 1:
            cv2.rectangle(im, (x, y), (x + s, y + int(r.integers(8, 70))), c, -1)
        else:
            cv2.line(im, (x, y), (x + int(r.integers(-90, 90)), y + int(r.integers(-90, 90))), c, int(r.integers(2, 9)))
    return im


def jpeg(im, q=85):
    return cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def screenshot(im):
    out = np.full((im.shape[0] + 200, im.shape[1] + 40, 3), 250, np.uint8)
    out[80:-120, 20:-20] = im
    return out


EDITS = {
    "same": lambda im: im,
    "resize": lambda im: cv2.resize(im, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA),
    "crop": lambda im: im[40:420, 60:560],
    "screenshot": screenshot,
    "dark": lambda im: (im * 0.5).astype(np.uint8),
    "rotate": lambda im: cv2.warpAffine(im, cv2.getRotationMatrix2D((320, 240), 20, 1), (640, 480)),
}


@pytest.fixture
def folder(tmp_path):
    for i in range(8):
        (tmp_path / f"photo{i}.jpg").write_bytes(jpeg(scene(i)))
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "photo3 crop.jpg").write_bytes(jpeg(EDITS["crop"](scene(3))))
    (tmp_path / "sub" / "photo5 shot.png").write_bytes(cv2.imencode(".png", screenshot(scene(5))[:, :, ::-1])[1].tobytes())
    return tmp_path


@pytest.mark.parametrize("mode", ["auto", "accurate"])
@pytest.mark.parametrize("edit", EDITS)
def test_edits_are_copies(mode, edit):
    assert samepic.compare(scene(1), EDITS[edit](scene(1)), mode=mode) >= 50


@pytest.mark.parametrize("mode", samepic._api.MODES)
def test_different_pictures_are_not_copies(mode):
    assert all(samepic.compare(scene(i), scene(i + 1), mode=mode) < 50 for i in range(6))


@pytest.mark.parametrize("mode", samepic._api.MODES)
def test_order_does_not_matter(mode):
    a, b = scene(1), EDITS["crop"](scene(1))
    assert samepic.compare(a, b, mode=mode) == samepic.compare(b, a, mode=mode)


def test_dedupe_groups_a_folder(folder):
    r = samepic.dedupe(folder)
    assert sorted(sorted(p.name for p in g) for g in r) == [["photo3 crop.jpg", "photo3.jpg"], ["photo5 shot.png", "photo5.jpg"]]
    assert (len(r), r.extras, r.checked, r.skipped) == (2, 2, 10, {})


def test_accurate_and_auto_agree_and_threads_do_not_matter(folder):
    want = samepic.dedupe(folder, threads=1).groups
    assert samepic.dedupe(folder, threads=4).groups == want
    assert samepic.dedupe(folder, mode="accurate").groups == want


def test_find(folder):
    hits = samepic.find(EDITS["screenshot"](scene(3)), folder)
    assert {h.image.name for h in hits} == {"photo3.jpg", "photo3 crop.jpg"}
    assert hits[0].score >= hits[-1].score >= 50
    assert samepic.find(scene(99), folder) == []


def test_library_can_be_searched_and_grouped(folder):
    lib = samepic.Library(folder)
    for i in range(3):
        assert lib.find(scene(i))[0].image.name == f"photo{i}.jpg"
    assert len(lib.groups()) == 2 and len(lib) == 10


def test_every_kind_of_input_gives_the_same_answer(tmp_path):
    from PIL import Image

    im = scene(2)
    png = cv2.imencode(".png", im[:, :, ::-1])[1].tobytes()
    (tmp_path / "a.png").write_bytes(png)
    kinds = [im, png, tmp_path / "a.png", str(tmp_path / "a.png"), Image.open(io.BytesIO(png)), im.astype(np.float32) / 255, np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])]
    assert all(samepic.compare(im, k) == 100 for k in kinds)


def test_sideways_phone_photos_are_turned_upright():
    from PIL import Image

    im, buf = Image.fromarray(scene(4)), io.BytesIO()
    exif = im.getexif()
    exif[274] = 6
    im.save(buf, "JPEG", exif=exif, quality=90)
    g = _print.load(buf.getvalue())
    assert g.shape[0] > g.shape[1]


def test_blank_pictures_only_match_themselves():
    white, black = np.full((200, 300, 3), 255, np.uint8), np.zeros((200, 300, 3), np.uint8)
    assert samepic.compare(white, white) == 100
    assert samepic.compare(white, black) == 0
    assert samepic.compare(white, scene(1)) == 0
    assert [len(g) for g in samepic.dedupe([white, black, white, scene(1), scene(2)])] == [2]


@pytest.mark.parametrize("bad", [b"", b"not a picture", b"\xff\xd8\xff\xe0", b"\xff\xd8" + b"\xff" * 50, np.zeros((0, 3)), np.zeros(5)])
def test_bad_input_says_so(bad):
    with pytest.raises(samepic.Unreadable):
        samepic.compare(bad, scene(1))


def test_damaged_files_are_skipped_not_fatal(folder):
    (folder / "broken.jpg").write_bytes(b"nope")
    r = samepic.dedupe(folder)
    assert len(r) == 2 and [p.name for p in r.skipped] == ["broken.jpg"] and r.checked == 11


@pytest.mark.parametrize("mode", samepic._api.MODES)
@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_tiny_libraries(n, mode):
    assert len(samepic.dedupe([scene(i) for i in range(n)], mode=mode)) == 0
    assert len(samepic.dedupe([scene(7)] * n, mode=mode)) == (n > 1)
    assert samepic.find(scene(50), [scene(i) for i in range(n)], mode=mode) == []


@pytest.mark.parametrize("shape", [(1, 1), (1, 500), (500, 1), (5, 5), (3, 2000)])
def test_odd_shapes_do_not_crash(shape):
    im = np.random.default_rng(0).integers(0, 255, shape, np.uint8)
    assert 0 <= samepic.compare(im, scene(1), mode="accurate") <= 100
    samepic.dedupe([im, scene(1), scene(2)], mode="accurate")


def test_clear_errors(folder):
    with pytest.raises(ValueError, match="mode"):
        samepic.compare(scene(1), scene(1), mode="turbo")
    with pytest.raises(FileNotFoundError):
        samepic.dedupe(folder / "missing")
    with pytest.raises(TypeError):
        samepic.dedupe(scene(1))


def test_large_blocks_give_the_same_pairs(monkeypatch):
    """The nearest-neighbour step works in blocks; check it against the plain answer."""
    r = np.random.default_rng(0)
    z = r.normal(size=(5000, 64)).astype(np.float32)
    z[4000:4050] = z[:50] + r.normal(size=(50, 64)) * 0.02
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    lib = samepic.Library([])
    lib._whole = z
    pairs, near = lib._alike(np.arange(5000), 0.9, 4)
    assert set(pairs) == {(i, i + 4000) for i in range(50)}
    assert near.shape == (5000, 4) and all(i + 4000 in near[i] for i in range(50))


def test_command_line(folder, capsys):
    a, b = str(folder / "photo3.jpg"), str(folder / "sub" / "photo3 crop.jpg")
    assert main(["compare", a, b, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["copy"] is True
    assert main(["dedupe", str(folder), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["groups"]) == 2
    assert main(["find", a, str(folder)]) == 0
    assert "photo3 crop.jpg" in capsys.readouterr().out
    assert main(["compare", a, "missing.jpg"]) == 2
    assert "missing.jpg" in capsys.readouterr().err


def test_scan_matches_plain_numpy():
    r = np.random.default_rng(1)
    for n in (1, 2, 5, 3000):
        row = r.normal(size=n).astype(np.float32)
        near, hits = samepic._native.scan(row, 0, 0.1, min(4, n - 1))
        rest = np.r_[-np.inf, row[1:]]
        assert near.tolist() == np.argsort(-rest)[: len(near)].tolist() and hits.tolist() == np.flatnonzero(rest >= 0.1).tolist()


def plane(seed, sky):
    """A lone dark shape on an empty sky: the pictures that are easiest to mix up."""
    im = np.linspace(sky - 25, sky + 25, 480)[:, None, None] * np.ones((1, 640, 3))
    im = im.astype(np.uint8)
    r = np.random.default_rng(seed)
    x, y = int(r.integers(200, 440)), int(r.integers(150, 330))
    cv2.fillPoly(im, [(np.array([x, y]) + r.integers(-70, 70, (6, 2))).astype(np.int32)], (30, 30, 30))
    return im


def test_empty_skies_are_not_copies_of_each_other():
    ims = [plane(i, 150 + 8 * i) for i in range(8)]
    assert len(samepic.dedupe(ims)) == 0
    assert len(samepic.dedupe(ims + [cv2.resize(ims[3], (320, 240))])) == 1


def test_a_shared_sign_is_not_a_copy():
    """Two different scenes with the same small logo in them."""
    a, b, logo = scene(20), scene(21), scene(22, 90, 90)
    a[30:120, 40:130] = logo
    b[330:420, 500:590] = logo
    assert samepic.compare(a, b, mode="accurate") < 50


def test_any_file_name_can_be_printed_into_a_pipe(tmp_path):
    for name in ("b\u00fccher \u5199\u771f.jpg", "b.jpg"):
        (tmp_path / name).write_bytes(jpeg(scene(1)))
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    r = subprocess.run([sys.executable, "-m", "samepic", "dedupe", str(tmp_path)], capture_output=True, env=env)
    assert r.returncode == 0 and "\u5199\u771f.jpg" in r.stdout.decode("utf-8")


def test_quick_jpeg_reader_matches_opencv():
    im = scene(3, 517, 333)
    for quality in (5, 60, 100):
        for progressive in (0, 1):
            for restart in (0, 3):
                for sampling in (0x111111, 0x211111, 0x221111):
                    opts = [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_PROGRESSIVE, progressive, cv2.IMWRITE_JPEG_RST_INTERVAL, restart, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling]
                    b = cv2.imencode(".jpg", im, opts)[1].tobytes()
                    want = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8).astype(int)
                    got, _ = samepic._native.jpeg8(b)
                    assert got.shape == want.shape
                    if not progressive:  # progressive files store the averages in two passes; we read the first
                        assert np.abs(got - want).max() <= 1


def test_quick_jpeg_reader_survives_damage():
    good = jpeg(scene(3))
    r = np.random.default_rng(0)
    for n in range(0, len(good), 997):
        samepic._native.jpeg8(good[:n])
    for i in range(3000):
        b = bytearray(good)
        for at in r.integers(2, len(b) if i % 2 else 700, int(r.integers(1, 6))):
            b[at] = int(r.integers(0, 256))
        samepic._native.jpeg8(bytes(b))


def test_flash_turns_sideways_photos_upright():
    from PIL import Image

    for turn in range(1, 9):
        im, buf = Image.fromarray(scene(4)), io.BytesIO()
        exif = im.getexif()
        exif[274] = turn
        im.save(buf, "JPEG", exif=exif, quality=95)
        upright = _print.load(buf.getvalue())
        assert samepic.compare(buf.getvalue(), cv2.cvtColor(upright, cv2.COLOR_GRAY2RGB), mode="flash") > 90, turn


def test_flash_reads_a_folder_like_single_files(tmp_path):
    files = []
    for i in range(3):
        for name in (f"{i}.jpg", f"é漢{i}.jpg", f"{i}.png"):
            files.append(tmp_path / name)
            files[-1].write_bytes(cv2.imencode(files[-1].suffix, scene(i))[1].tobytes())
    (tmp_path / "broken.jpg").write_bytes(b"\xff\xd8 not really")
    together = _print.flash_files([*files, tmp_path / "broken.jpg", tmp_path / "missing.jpg"])
    assert all(isinstance(p, str) for p in together[-2:])
    for p, f in zip(together, files):
        one = _print.flash(f)
        assert np.array_equal(p.whole, one.whole) and np.array_equal(p.thumb, one.thumb)
    library = samepic.Library(tmp_path, mode="flash")
    assert len(library.skipped) == 1
    assert sorted(map(len, library.groups())) == [3, 3, 3]


@pytest.mark.parametrize("size", [(320, 240), (240, 320), (320, 33), (61, 57), (32, 32)])
def test_features_match_opencv(size):
    grey = cv2.cvtColor(cv2.resize(scene(1), size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    bits, spots = _native.features(grey, 500)
    # every corner OpenCV keeps, described at our points
    theirs = cv2.ORB_create(1500, 1.2, 8, 15, 0, 2, cv2.ORB_HARRIS_SCORE, 31, 7).detectAndCompute(grey, None)
    if theirs[1] is None:
        assert len(bits) == 0
        return
    at = np.array([(*p.pt, p.size) for p in theirs[0]])
    gap = np.abs(at[None] - spots[:, None, :3]).max(2)
    assert (gap.min(1) < 0.1).mean() > 0.98
    apart = np.unpackbits((bits.view(np.uint8)[:, None] ^ theirs[1][None]), axis=2).sum(2)
    assert (np.where(gap < 0.1, apart, 256).min(1) <= 20).mean() > 0.98


def test_features_of_awkward_pictures():
    r = np.random.default_rng(0)
    for shape in ((320, 1), (1, 320), (31, 320), (32, 320), (320, 32), (45, 38)):
        for grey in (r.integers(0, 256, shape, np.uint8), np.zeros(shape, np.uint8), np.full(shape, 255, np.uint8)):
            bits, spots = _native.features(grey, 500)
            assert len(bits) == len(spots) <= 500 and np.isfinite(spots).all()
            assert (spots[:, 0] < shape[1]).all() and (spots[:, 1] < shape[0]).all()


def test_shrinking_matches_opencv():
    r = np.random.default_rng(0)
    for i in range(400):
        w, h, k = int(r.integers(1, 90)), int(r.integers(1, 90)), int(r.integers(1, 5))
        size = (w * k, h * k) if i % 3 == 0 else (int(r.integers(w, 400)), int(r.integers(h, 400)))
        g = r.integers(0, 256, size[::-1], np.uint8)
        want = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(int)
        assert np.abs(_native.shrink(g, w, h) - want).max() <= 1  # exact halves may round the other way
    assert _native.shrink(g, g.shape[1] + 1, 1) is None and _native.shrink(g, 1, g.shape[0] + 1) is None


def test_many_pictures_at_once_are_read_like_single_ones(tmp_path, monkeypatch):
    files = []
    for i, name in enumerate(("a.jpg", "é漢.jpg", "b.png", "wide.jpg", "tiny.png", "plain.png", "large.jpg")):
        im = {"wide.jpg": scene(i, 640, 60), "tiny.png": scene(i, 20, 14), "plain.png": np.full((300, 400, 3), 9, np.uint8), "large.jpg": scene(i, 1500, 1100)}.get(name, scene(i))
        files.append(tmp_path / name)
        files[-1].write_bytes(cv2.imencode(files[-1].suffix, im)[1].tobytes())
    broken = [tmp_path / "missing.jpg", tmp_path / "empty.jpg", tmp_path / "text.jpg", tmp_path / "folder.jpg"]
    broken[1].write_bytes(b"")
    broken[2].write_text("hello")
    broken[3].mkdir()
    mixed = [broken[0], *files[:3], *broken[1:3], *files[3:], broken[3]]
    for room in (_native.FILES, 60_000, 10):  # all files fit, a few at a time, none
        monkeypatch.setattr(_native, "FILES", room)
        monkeypatch.setattr(_native, "_desk", _native._Desk())
        together = dict(zip(mixed, _print.open_all(mixed)))
        assert all(isinstance(together[f], str) for f in broken)
        assert "cannot read" in together[broken[0]] and "cannot read" in together[broken[3]]
        for f in files:
            (p, g), one = together[f], _print.fingerprint(f)
            assert np.array_equal(g, _print.load(f)) and p.shape == one.shape and p.flat == one.flat
            assert np.array_equal(p.thumb, one.thumb) and np.allclose(p.whole, one.whole, atol=1e-5)
        assert together[files[5]][0].flat
    arrays = _print.open_all([scene(1), np.zeros((4, 4, 7)), files[0]])
    assert isinstance(arrays[1], str) and np.array_equal(arrays[2][1], _print.load(files[0]))


HEIC = Path(__file__).with_name("sideways.heic")  # scene(11), stored lying on its side with a note to turn it, like phones do


def test_heic_photos_are_read_and_turned_upright(tmp_path):
    pytest.importorskip("pi_heif")
    assert _print.load(HEIC).shape == (240, 320)
    for mode in samepic._api.MODES:
        assert samepic.compare(HEIC, scene(11), mode) > 90
        assert samepic.compare(HEIC, scene(12), mode) < 50
    assert samepic.compare(HEIC.read_bytes(), HEIC) == 100
    (tmp_path / "IMG_1.HEIC").write_bytes(HEIC.read_bytes())
    (tmp_path / "IMG_2.heic").write_bytes(HEIC.read_bytes()[:3000])
    (tmp_path / "sent.jpg").write_bytes(jpeg(EDITS["crop"](scene(11))))
    (tmp_path / "other.jpg").write_bytes(jpeg(scene(12)))
    r = samepic.dedupe(tmp_path)
    assert [[p.name for p in g] for g in r] == [["IMG_1.HEIC", "sent.jpg"]] and [p.name for p in r.skipped] == ["IMG_2.heic"]


def test_heic_without_the_extra_package_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pi_heif", None)
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    with pytest.raises(samepic.Unreadable, match="samepic\\[heic\\]"):
        samepic.compare(HEIC, scene(11))
    for i in range(3):
        (tmp_path / f"{i}.heic").write_bytes(HEIC.read_bytes())
    (tmp_path / "a.jpg").write_bytes(jpeg(scene(1)))
    assert len(samepic.dedupe(tmp_path).skipped) == 3
    for command in (["dedupe", str(tmp_path)], ["find", str(tmp_path / "a.jpg"), str(tmp_path)]):
        assert main(command) == 0
        told = capsys.readouterr().err.splitlines()
        assert len(told) == 1 and told[0].startswith("skipped 3 HEIC photos") and "samepic[heic]" in told[0]


@pytest.mark.parametrize("grey", [False, True])
def test_heic_pixels_are_copied_before_the_file_is_let_go(monkeypatch, grey):
    """pi_heif frees the pixels together with the file, even if an array still points at them."""
    pixels = scene(3)[:, :, 0].copy() if grey else scene(3)

    class File:
        size = (630, 480)  # 10 more in each row are padding

        def __init__(self, _):
            self.own = pixels.copy()

        @property
        def __array_interface__(self):
            return {**self.own.__array_interface__, "data": memoryview(self.own.reshape(-1))}

        def __del__(self):
            self.own[:] = 0

    monkeypatch.setitem(sys.modules, "pi_heif", type("heif", (), {"open_heif": File}))
    got = _print._heic(b"")
    want = pixels[:, :630] if grey else cv2.cvtColor(pixels[:, :630], cv2.COLOR_RGB2GRAY)
    assert np.array_equal(got, want)


def test_avif_is_not_taken_for_heic():
    assert _print._is_heic(HEIC.read_bytes())
    assert not _print._is_heic(b"\0\0\0\x20ftypmif1\0\0\0\0mif1avifmiaf") and not _print._is_heic(jpeg(scene(1)))
