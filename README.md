# TeeAI

DDNet / King of Gores (KoG) haritalarını oynamayı öğrenen bir pekiştirmeli öğrenme (PPO) ajanı.
Kendi C++ simülatörü (DDNet fiziğinin bire bir taşınması, demolarla %99,998 eşleşiyor), harita ve demo okuyucuları,
taklit öğrenme ile PPO eğitimi, değerlendirme araçları ve **yerel** bir DDNet sunucusunda oynayan bir bot içerir.

> **Durum (dürüst özet):** Ajan görmediği Easy haritalarda denemelerin yaklaşık %18'ini bitiriyor (6 test haritasının
> 4'ünü en az bir kez), Main/Hard/Insane haritalarda neredeyse hiç bitiremiyor. Hedefe ulaşılmadı; denenen şeyler ve
> sonuçları `NOTLAR.md`'de. Yol haritası `PLAN.md`'de.

## Neler var
| Yol | İçerik |
|---|---|
| `tee/sim/` | C++ simülatör (`teesim.cpp`), DDNet `gamecore`/`collision`/`character` kodundan taşındı |
| `tee/env.py`, `tee/model.py`, `tee/ppo.py` | RL ortamı (ödül, müfredat), politika ağı, PPO |
| `tee/tools/` | değerlendirme, izleyici (`player.py`), planlama deneyleri, `ddbot.py` (yerel sunucuda oynayan bot) |
| `tee/tests/` | testler |
| `colab/egitim.ipynb` | Colab T4'te eğitim defteri |
| `runs/ppo/colab/snap_00125M.pt` | eğitilmiş ajan (en iyi doğrulama kaydı), `runs/bc/main/best.pt` taklit modeli |

## Kurulum
`KURULUM.md`'ye bak (Windows; Python 3.11, numpy, PyTorch CPU, g++). Kısaca:
```
python tee/build.py
python tee/tests/test_sim.py
```
Haritalar ve demolar depoda **yok** (başkalarının eseri); nasıl edinileceği `KURULUM.md`'de.

## Ajanı yerel sunucuda oynatmak
`python tee/tools/ddbot.py --map Dandelinux` yerel bir DDNet sunucusu açar ve ajan bağlanır; Steam'deki DDNet ile
`127.0.0.1:8303`'e bağlanıp izleyebilirsin. Bot **yalnızca yerel sunucuya** bağlanır; herkese açık sunuculara
(KoG dahil) bağlanması için kod yoktur ve eklenmemelidir: açık sunucuda bot kullanmak hile sayılır.

## Lisans ve atıf
Bu depo MIT lisanslıdır (`LICENSE`). Fizik kodu DDNet/Teeworlds kodundan taşınmıştır (zlib lisansı,
`THIRD_PARTY_DDNET_LICENSE.txt`).
