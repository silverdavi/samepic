#!/bin/sh
# Builds docs/demo/samepic.wasm. Needs Zig's C compiler: pip install ziglang==0.16.0 (or set ZIG).
set -e
cd "$(dirname "$0")"
${ZIG:-python -m ziglang} cc -target wasm32-wasi -mcpu=generic+simd128+bulk_memory+nontrapping_fptoint -O3 -fno-math-errno -fvisibility=hidden -w -Istub demo.c \
  -mexec-model=reactor -Wl,--gc-sections -Wl,--strip-all -Wl,-z,stack-size=1048576 \
  -Wl,--export=room -Wl,--export=weights_at -Wl,--export=weights_size -Wl,--export=grey_at -Wl,--export=open_rgba -Wl,--export=compare \
  -o ../docs/demo/samepic.wasm
ls -l ../docs/demo/samepic.wasm
