"""Build the teesim shared library (Windows: teesim.dll, Linux/Colab: libteesim.so).

Usage:  python build.py
Needs g++ on PATH (Windows: MSYS2 ucrt64; Colab already has it).
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRCS = [os.path.join(HERE, "sim", f) for f in ("teesim.cpp", "teedemo.cpp", "teepath.cpp")]
OUT = os.path.join(HERE, "teesim.dll" if os.name == "nt" else "libteesim.so")

# No -ffast-math and no FMA contraction: physics must match DDNet's float arithmetic.
FLAGS = ["-O2", "-std=c++17", "-shared", "-fno-fast-math", "-ffp-contract=off", "-fvisibility=hidden"]


def build():
    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        sys.exit("g++ not found on PATH")
    cmd = [cxx, *FLAGS, *SRCS, "-o", OUT]
    if os.name == "nt":
        cmd += ["-static-libgcc", "-static-libstdc++", "-static"]
    else:
        cmd += ["-fPIC"]
    print(" ".join(cmd))
    subprocess.check_call(cmd)
    print("built", OUT)
    return OUT


if __name__ == "__main__":
    build()
