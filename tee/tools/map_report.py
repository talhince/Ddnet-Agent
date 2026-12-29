"""Tüm haritalar için rapor, PNG, işlenmiş .npz ve zorluk sıralaması.

    python tee/tools/map_report.py [--no-png]

Çıktılar:
    data/maps/report.csv           kolaydan zora sıralı rapor
    data/maps/png/<harita>.png     tile kategorileri + kaba yol
    data/maps/processed/<harita>.npz   yalnızca destek=evet haritalar (kullanılacak küme)

Zorluk puanı yol ölçülerinden hesaplanır ve KoG kategorisi bilinen haritalarla
(data/kog_mapinfo.txt, data/maps.csv öncelikli) ayarlanır.
Ölçek: 0=Easy, 1=Main, 2=Hard, 3=Insane, 4=Extreme.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
sys.path.insert(0, os.path.join(ROOT, "tee", "tools"))
from mapio import load_map, save_processed  # noqa: E402
from mapstats import (PICKUPS, difficulty_metrics, entity_cells, find_path,  # noqa: E402
                      support_check)
from render_map import PNG_DIR, map_files, render  # noqa: E402

REPORT = os.path.join(ROOT, "data", "maps", "report.csv")
PROCESSED = os.path.join(ROOT, "data", "maps", "processed")
CATS = ["Easy", "Main", "Hard", "Insane", "Extreme"]
METRICS = ["yol_uzunlugu", "yol_genisligi", "dar_oran", "freeze_yogunlugu", "yukselis_sayisi", "uzun_bosluk",
           "yoldaki_freeze"]


def map_name(filename):
    return re.sub(r"_(?:[0-9a-fA-F]{64}|[0-9a-fA-F]{8})$", "", os.path.splitext(filename)[0])


def load_kog_info():
    info = {}
    path = os.path.join(ROOT, "data", "kog_mapinfo.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                p = [s.strip() for s in line.split("|")]
                if len(p) >= 4 and p[1] != "DIFF":
                    info[p[0].lower()] = {"kategori": p[1], "yildiz": p[2].count("★"), "puan": p[3]}
    return info


def load_user_csv():
    """data/maps.csv (kullanıcının dosyası, yalnızca okunur): dosya adı -> kategori."""
    out = {}
    path = os.path.join(ROOT, "data", "maps.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                z = (row.get("zorluk") or "").strip().capitalize()
                if row.get("dosya") and z:
                    out[row["dosya"].strip()] = z
    return out


def target_value(row):
    if row["kategori"] not in CATS:
        return None
    stars = row["yildiz"] or 2
    return CATS.index(row["kategori"]) + (stars - 2) / 3


def features(row):
    return [np.log(row["yol_uzunlugu"] + 1), row["yol_genisligi"], row["dar_oran"], row["freeze_yogunlugu"],
            np.log1p(row["yukselis_sayisi"]), np.log1p(row["uzun_bosluk"]), np.log1p(row["yoldaki_freeze"])]


def ridge(X, y, lam=3.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda A: (A - mu) / sd @ w + y.mean()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def score_difficulty(rows):
    scored = [r for r in rows if r.get("yol_uzunlugu")]
    fit = [r for r in scored if target_value(r) is not None]
    if len(fit) < 10:
        print("zorluk puanı: ayar için yeterli bilinen kategori yok")
        return
    X = np.array([features(r) for r in fit])
    y = np.array([target_value(r) for r in fit])
    # birini dışarıda bırakarak doğrulama
    loo = np.array([ridge(np.delete(X, i, 0), np.delete(y, i))(X[i:i + 1])[0] for i in range(len(fit))])
    err = np.abs(loo - y)
    print(f"zorluk puanı: {len(fit)} haritayla ayarlandı; görülmemiş haritada sıra korelasyonu "
          f"{spearman(loo, y):.2f}, ortalama hata {err.mean():.2f} kategori")
    model = ridge(X, y)
    for r, s in zip(scored, model(np.array([features(r) for r in scored]))):
        r["zorluk_puani"] = round(float(s), 3)
        r["kategori_tahmini"] = CATS[int(np.clip(round(float(s)), 0, len(CATS) - 1))]


def sort_key(r):
    """Bilinen kategori tahminden önce gelir; kategori içinde yıldız ve puan."""
    cat = r["kategori"] if r["kategori"] in CATS else r.get("kategori_tahmini", "")
    rank = CATS.index(cat) if cat in CATS else len(CATS)
    score = r.get("zorluk_puani", 99.0)
    stars = r["yildiz"] if r["kategori"] in CATS and r["yildiz"] else 2
    return (rank, stars, score)


def process(path, kog, user, png):
    fname = os.path.basename(path)
    name = map_name(fname)
    k = kog.get(name.lower(), {})
    row = {"harita": name, "dosya": fname, "kategori": user.get(fname) or k.get("kategori", ""),
           "yildiz": k.get("yildiz", ""), "kog_puani": k.get("puan", "")}
    try:
        m = load_map(path)
        route = find_path(m)
        status, reasons, weapons = support_check(m, route, name)
    except (ValueError, KeyError, IndexError) as e:
        row.update(destek="hayir", neden=f"okunamadı: {e}")
        return row
    ents = entity_cells(m)
    yn = {True: "evet", False: "hayir"}
    row.update(
        genislik=m.width, yukseklik=m.height,
        spawn=yn[bool(m.spawns)], start=yn[bool(m.tile_mask(33).any())], finish=yn[bool(m.tile_mask(34).any())],
        switch=yn[m.switch is not None and bool(m.switch[..., 1].any())],
        tune=yn[m.tune is not None and bool(m.tune[..., 1].any())],
        teleport=yn[m.tele is not None and bool(np.isin(m.tele[..., 1], (10, 26, 63, 31)).any())],
        speedup=yn[m.speedup is not None and bool((m.speedup[..., 0] > 0).any())],
        silah_haritada="+".join(PICKUPS[e] for e in (8, 9, 10, 11) if e in ents),
        silah_yolda="+".join(weapons),
        destek=status, neden="; ".join(reasons))
    if route is not None:
        row.update({k_: round(v, 3) if isinstance(v, float) else v
                    for k_, v in difficulty_metrics(m, route).items()})
    stem = os.path.splitext(fname)[0]
    if png:
        render(m, route).save(os.path.join(PNG_DIR, stem + ".png"))
    npz = os.path.join(PROCESSED, stem + ".npz")
    if status == "evet":
        save_processed(m, npz)
    elif os.path.exists(npz):
        os.remove(npz)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args()
    os.makedirs(PNG_DIR, exist_ok=True)
    os.makedirs(PROCESSED, exist_ok=True)
    kog, user = load_kog_info(), load_user_csv()
    files = map_files()
    rows = []
    for i, f in enumerate(files, 1):
        rows.append(process(f, kog, user, not args.no_png))
        if i % 25 == 0 or i == len(files):
            print(f"{i}/{len(files)}", flush=True)
    score_difficulty(rows)
    rows.sort(key=sort_key)
    cols = ["sira", "harita", "kategori", "yildiz", "kog_puani", "kategori_tahmini", "zorluk_puani", "destek", "neden",
            "genislik", "yukseklik", "spawn", "start", "finish", "switch", "tune", "teleport", "speedup",
            "silah_haritada", "silah_yolda", *METRICS, "dosya"]
    for i, r in enumerate(rows, 1):
        r["sira"] = i
    with open(REPORT, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        wr.writerows(rows)
    count = {}
    for r in rows:
        count[r["destek"]] = count.get(r["destek"], 0) + 1
    print(f"{len(rows)} harita, destek: {count}")
    print("rapor:", os.path.relpath(REPORT, ROOT))


if __name__ == "__main__":
    main()
