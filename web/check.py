"""Compares the browser version with the package on the same pictures.

    python web/check.py pairs.json    # a list of [picture, picture]; needs node
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import samepic

pairs = json.loads(Path(sys.argv[1]).read_text())


def read(p):
    im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    k = 1600 / max(im.shape)  # the page shrinks big pictures first too
    return im if k >= 1 else cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


want = []
with tempfile.NamedTemporaryFile(suffix=".bin") as f:
    for a, b in pairs:
        a, b = read(a), read(b)
        want.append(samepic.compare(a, b))
        for im in (a, b):
            f.write(struct.pack("<ii", im.shape[1], im.shape[0]) + cv2.cvtColor(im, cv2.COLOR_RGB2RGBA).tobytes())
    f.flush()
    got = np.array(json.loads(subprocess.run(["node", Path(__file__).with_name("check.js"), f.name], capture_output=True, check=True).stdout))
want, s = np.array(want), got[:, 0]
gap = np.abs(want - s)
print(f"{len(s)} pairs: same answer on {((want >= 50) == (s >= 50)).mean():.1%}, score differs by {np.median(gap):.2f} (median), {np.percentile(gap, 95):.1f} (95%), {gap.max():.1f} (most)")
print(f"copies: package {(want >= 50).sum()}, browser {(s >= 50).sum()}; compare() {np.median(got[:, -1]):.0f} ms (median)")
for i in np.flatnonzero((want >= 50) != (s >= 50)):
    print(f"  {want[i]:.1f} / {s[i]:.1f}", *(Path(p).name for p in pairs[i]))
