"""Fizik doğrulama testi: seçilmiş demolarda simülatör birebir eşleşmeli.

Çalıştırma: python tee/tests/test_verify.py   (önce: python tee/tools/parse_demos.py)
Tüm demolar için: python tee/tools/verify_demos.py
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
sys.path.insert(0, os.path.join(ROOT, "tee", "tools"))
from verify_demos import PARSED, run  # noqa: E402

MIN_RATIO = 0.999
STEP = 12  # her 12 demodan biri


def main():
    files = sorted(glob.glob(os.path.join(PARSED, "*.npz")))[::STEP]
    if not files:
        print("demo yok; önce parse_demos.py çalıştır")
        return 1
    ok = True
    total = good = 0
    for path in files:
        out = run(path)[3]
        n, m = out["serbest"]
        total += n
        good += m
        if n and m / n < MIN_RATIO:
            ok = False
            print(f"[FAIL] {os.path.basename(path)}: %{100 * m / n:.3f} ({n - m}/{n} uyumsuz)")
    ratio = good / max(total, 1)
    ok &= total > 0 and ratio >= MIN_RATIO
    print(f"[{'OK ' if ok else 'FAIL'}] {len(files)} demo, serbest geçişlerde eşleşme %{100 * ratio:.3f} ({total})")
    print("ALL OK" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
