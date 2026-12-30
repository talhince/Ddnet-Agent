# Başka bir bilgisayarda kurulum (Windows)

Projenin güncel durumu `NOTLAR.md`'de.

## 1. Programlar (PowerShell)
```powershell
winget install Git.Git
winget install Python.Python.3.11
winget install MSYS2.MSYS2
```

## 2. C++ derleyici
Başlat menüsünden **MSYS2 UCRT64**'ü aç:
```bash
pacman -S mingw-w64-ucrt-x86_64-gcc
```
`C:\msys64\ucrt64\bin` klasörünü Windows **PATH**'ine ekle ("Ortam değişkenlerini düzenle" → Path → Yeni),
sonra terminali kapatıp yeniden aç.

## 3. Projeyi indir
```powershell
git clone -c core.autocrlf=false https://github.com/talhince/Ddnet-Agent
cd Ddnet-Agent
```

## 4. Paketler
```powershell
pip install numpy==2.4.4 pillow==12.2.0
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

## 5. Derle ve dene
```powershell
python tee/build.py
python tee/tests/test_sim.py
python tee/tests/test_bc.py
python tee/tools/verify_demos.py      # veri gerektirir (aşağıya bak)
python tee/tools/player.py --open     # veri gerektirir
```
- İki testte `ALL OK` görülmeli.
- `verify_demos.py` serbest geçişlerde **%99,999** vermeli (~2 dk). Farklı işlemci/derleyici fiziği bozarsa burada görünür.
- Haritalar ve demolar depoda YOK (başkalarının eseri). Aşağıdaki "Veri" bölümüne bak; `test_sim.py` veri istemez.
- Türkçe çıktı bozuksa: `$env:PYTHONIOENCODING = "utf-8"`

## Veri
- Demolar: [Teero888/solo_progress](https://github.com/Teero888/solo_progress) (PLAN.md Faz 1). `data/demos/raw/` altına koy.
- Haritalar: demolardan `tee/tools/extract_maps.py` ile çıkarılır, ya da kendi `.map` dosyalarını `data/maps/raw/` altına koy.
- `data/maps/processed/` (218 işlenmiş harita, ~2 MB) depoda hazır gelir: simülatör ve değerlendirme bununla çalışır. Oyun sunucusu için gereken `.map` dosyaları depoda YOK; demolardan çıkar ya da kendin indir.
- Sonra PLAN.md'deki sırayla: `extract_maps.py`, `parse_demos.py`, `build_progress.py`, `build_dataset.py`.
- DDNet kaynak kodu yalnız referans: `git clone https://github.com/ddnet/ddnet ext/ddnet` (derleme için gerekmez).

## Dikkat
- NVIDIA ekran kartı varsa söyle: kod şu an yalnız CPU kullanıyor.
- Uzun eğitimde laptop prize takılı ve uyku modu kapalı olsun.
