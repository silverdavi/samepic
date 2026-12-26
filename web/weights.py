"""Writes docs/demo/weights.bin: the numbers in tiny.onnx, in the order web/demo.c reads them. Needs `pip install onnx`."""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

here = Path(__file__).parent
model = onnx.load(here.parent / "src/samepic/tiny.onnx").graph
at = {i.name: numpy_helper.to_array(i) for i in model.initializer}
out = []
for n in model.node:
    if n.op_type == "Conv":
        w, b = at[n.input[1]], at[n.input[2]]  # outputs, inputs, height, width
        w = w[:, 0].reshape(len(w), 9).T if w.shape[2] == 3 else w[:, :, 0, 0].T
        out += [w, b]
out += [at["p"], at["out.weight"].T, at["out.bias"]]
flat = np.concatenate([x.ravel() for x in out]).astype("<f4")
(here.parent / "docs/demo/weights.bin").write_bytes(flat.tobytes())
print(len(flat), "numbers")
