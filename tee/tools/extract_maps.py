"""Demoların içindeki haritaları data/maps/from_demos/<harita>_<crc>.map olarak çıkarır.

    python tee/tools/extract_maps.py
"""
import hashlib
import os
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from mapio import read_demo_header  # noqa: E402

DEMO_DIR = os.path.join(ROOT, "data", "demos", "raw")
OUT_DIR = os.path.join(ROOT, "data", "maps", "from_demos")


def iter_demos():
    for d, _, files in os.walk(DEMO_DIR):
        for f in sorted(files):
            if f.lower().endswith(".demo"):
                yield os.path.join(d, f)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    n_demo = n_new = 0
    maps, errors = set(), []
    for path in iter_demos():
        n_demo += 1
        try:
            with open(path, "rb") as f:
                h = read_demo_header(f)
                f.seek(h.map_offset)
                data = f.read(h.map_size)
            if not data or len(data) != h.map_size:
                raise ValueError("demoda harita verisi yok")
            if zlib.crc32(data) != h.map_crc:
                raise ValueError("harita CRC uyuşmuyor")
            if h.sha256 and hashlib.sha256(data).digest() != h.sha256:
                raise ValueError("harita SHA256 uyuşmuyor")
            name = f"{h.map_name}_{h.map_crc:08x}.map"
            maps.add(name)
            out = os.path.join(OUT_DIR, name)
            if not os.path.exists(out):
                with open(out, "wb") as f:
                    f.write(data)
                n_new += 1
        except (ValueError, OSError) as e:
            errors.append((path, str(e)))
    print(f"{n_demo} demo, {len(maps)} farklı harita ({n_new} yeni yazıldı), {len(errors)} hata")
    for p, e in errors:
        print("  HATA", os.path.relpath(p, ROOT), e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
