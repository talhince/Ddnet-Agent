"""Haritanın tile kategorilerini PNG olarak çizer.

    python tee/tools/render_map.py                    # tüm haritalar -> data/maps/png/
    python tee/tools/render_map.py Sunrise            # adı eşleşenler
    python tee/tools/render_map.py yol/harita.map -o cikti.png --scale 12
"""
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from mapio import load_map  # noqa: E402
from mapstats import HAZARDS, PICKUPS, entity_cells, find_path  # noqa: E402
from teesim import CAT, TeeMap  # noqa: E402

PNG_DIR = os.path.join(ROOT, "data", "maps", "png")

COLORS = np.zeros((CAT.NUM, 3), np.uint8)
for _cat, _rgb in {
        CAT.AIR: (235, 238, 242), CAT.SOLID: (110, 84, 60), CAT.NOHOOK: (150, 150, 160),
        CAT.FREEZE: (40, 40, 70), CAT.DEATH: (220, 30, 30), CAT.UNFREEZE: (250, 220, 60),
        CAT.FINISH: (230, 40, 200), CAT.START: (40, 190, 70), CAT.STOPPER: (240, 130, 20),
        CAT.TELE: (150, 60, 230), CAT.SPEEDUP: (0, 190, 220), CAT.SPECIAL: (170, 220, 170),
}.items():
    COLORS[_cat] = _rgb


def map_files():
    """data/maps/raw ve from_demos altındaki haritalar (aynı dosya adı bir kez)."""
    out = {}
    for sub in ("raw", "from_demos"):
        for f in glob.glob(os.path.join(ROOT, "data", "maps", sub, "*.map")):
            out.setdefault(os.path.basename(f), f)
    return [out[k] for k in sorted(out, key=str.lower)]


def render(m, path=None, scale=8, max_side=6000):
    spawn = m.spawn or (16.0, 16.0)
    cats = TeeMap(m.game, front=m.front, tele=m.tele, speedup=m.speedup, spawn=spawn).categories
    scale = max(1, min(scale, max_side // max(m.width, m.height)))
    img = COLORS[cats]
    if m.tele is not None:  # tele çıkışları: açık mor
        img[(m.tele[..., 1] == 27) | (m.tele[..., 1] == 30)] = (205, 170, 250)
    im = Image.fromarray(np.repeat(np.repeat(img, scale, axis=0), scale, axis=1))
    d = ImageDraw.Draw(im)

    def center(x, y):
        return (x * scale + scale / 2, y * scale + scale / 2)

    if path is not None:
        for a, b in zip(path[:-1], path[1:]):
            if abs(a - b).sum() == 1:  # tele sıçramasını çizme
                d.line([center(*a), center(*b)], fill=(30, 110, 255), width=max(1, scale // 4))

    def dot(x, y, color):
        cx, cy = center(x, y)
        r = max(2, scale * 0.45)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(0, 0, 0))

    for e, mask in entity_cells(m).items():
        color = (255, 140, 0) if e in PICKUPS else (255, 0, 0) if e in HAZARDS else None
        if color:
            for y, x in zip(*np.nonzero(mask)):
                dot(int(x), int(y), color)
    if m.spawn:
        dot(int(m.spawn[0] // 32), int(m.spawn[1] // 32), (255, 255, 255))
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("maps", nargs="*", help=".map yolu ya da ad parçası (boşsa hepsi)")
    ap.add_argument("-o", "--out", help="tek harita için çıktı yolu")
    ap.add_argument("--scale", type=int, default=8, help="tile başına piksel")
    ap.add_argument("--no-path", action="store_true", help="yol çizgisini çizme")
    args = ap.parse_args()

    files = []
    if not args.maps:
        files = map_files()
    for q in args.maps:
        if os.path.isfile(q):
            files.append(q)
        else:
            files += [f for f in map_files() if q.lower() in os.path.basename(f).lower()]
    if not files:
        sys.exit("harita bulunamadı")
    os.makedirs(PNG_DIR, exist_ok=True)
    for f in files:
        m = load_map(f)
        out = args.out if args.out and len(files) == 1 else os.path.join(
            PNG_DIR, os.path.splitext(os.path.basename(f))[0] + ".png")
        render(m, None if args.no_path else find_path(m), args.scale).save(out)
        print(os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
