"""Veri seti testi: yeniden oynatma, gözlem kesme, harita bölmesi.

Çalıştırma: python tee/tests/test_dataset.py   (önce: python tee/tools/build_dataset.py)
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tee"))
from dataset import (FROZEN, SPLITS, TEST_MAPS, VAL_MAPS, check_replay, crop_obs, list_demos, load_demo,  # noqa: E402
                     load_teemap, split_of)
from demoio import load_parsed  # noqa: E402
from teesim import S, TeeBatch  # noqa: E402

PARSED = os.path.join(ROOT, "data", "demos", "parsed")
STEP = 12
ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'OK ' if cond else 'FAIL'}] {name} {info}")


def main():
    files = [p for split in SPLITS for p in list_demos(split)]
    if not files:
        print("veri seti yok; önce build_dataset.py çalıştır")
        return 1

    # bölme: her dosya kendi kümesinde, her ayrılan haritanın verisi var, hiçbiri train'de değil
    maps = {split: {load_demo(p).map_key.rsplit("_", 1)[0] for p in list_demos(split)} for split in SPLITS}
    check("dosyalar doğru kümede", all(split_of(m) == split for split in SPLITS for m in maps[split]))
    check("test haritaları tam", maps["test"] == set(TEST_MAPS), sorted(set(TEST_MAPS) ^ maps["test"]))
    check("val haritaları tam", maps["val"] == set(VAL_MAPS), sorted(set(VAL_MAPS) ^ maps["val"]))
    check("kümeler ayrık", not (maps["train"] & (maps["val"] | maps["test"])))
    check("split_of crc'li adla", split_of("subdue_1e4cc5fb") == "test" and split_of("Sky_Dungeon") == "val")

    total = bad = 0
    replayed_wrong = None
    for path in files[::STEP]:
        s = load_demo(path)
        d = load_parsed(os.path.join(PARSED, f"{s.name}.npz"))
        teemap = load_teemap(s.map_key)
        n, b = check_replay(s, d.rows, teemap)
        total += n
        bad += b
        assert len(s.state) == len(s.action) == len(s.rem) == len(s.flags) == len(s.meta) == s.seg_start[-1]

        if replayed_wrong is None:
            # kontrol boş geçmiyor: yönü ters çevrilmiş girdiler demoyu üretmemeli
            s.action = s.action.copy()
            s.action[:, 0] = -s.action[:, 0]
            replayed_wrong = check_replay(s, d.rows, teemap)
            s = load_demo(path)

            idx = np.arange(0, len(s), 37)
            pos = s.state[idx][:, [S.POS_X, S.POS_Y]]
            batch = TeeBatch(teemap, len(idx))
            batch.reset(pos=pos)
            same = all(np.array_equal(crop_obs(teemap.categories, pos, oh, ow), batch.obs(oh, ow))
                       for oh, ow in ((31, 41), (8, 9)))
            far = np.array([[-500.0, -500.0], [1e6, 1e6]], np.float32)
            edge = TeeBatch(teemap, 2)
            edge.reset(pos=far)
            same &= np.array_equal(crop_obs(teemap.categories, far, 31, 41), edge.obs(31, 41))
            check("crop_obs == TeeBatch.obs", same, f"({len(idx)} konum)")

    check("yeniden oynatma birebir", total > 0 and bad == 0, f"({len(files[::STEP])} demo, {bad}/{total} satır)")
    check("bozuk girdi yakalanıyor", replayed_wrong[1] > replayed_wrong[0] // 4, f"({replayed_wrong[1]}/{replayed_wrong[0]})")

    # ilerleme: koşu finish'te bitiyor
    ends = [load_demo(p).rem[-1] for p in files]
    check("koşular finish yakınında bitiyor", max(ends) < 10, f"(en fazla {max(ends):.1f} tile)")
    frozen = sum(int((load_demo(p).flags & FROZEN != 0).sum()) for p in files[::STEP])
    check("donuk tick'ler işaretli", frozen > 0, f"({frozen})")
    stray = [p for p in glob.glob(os.path.join(ROOT, "data", "dataset", "*.npz"))]
    check("küme dışında dosya yok", not stray)

    print("ALL OK" if ok_all else "SOME TESTS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
