import platform
import sys

from setuptools import Extension, setup

if sys.platform == "win32":
    flags = ["/O2"]
else:
    flags = ["-O3", "-fno-math-errno", "-fvisibility=hidden"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-mpopcnt")

setup(
    ext_modules=[Extension("samepic._engine", ["src/samepic/_engine.c"], extra_compile_args=flags, py_limited_api=True)],
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
