# Çalışma notları (devir teslim)

Son güncelleme: 2026-12-04. Yol haritası ve faz sonuçları `PLAN.md`'de; burada oradan anlaşılmayan ayrıntılar var.

## Durum
- Faz 0–8 **tamam**. **Faz 9 (PPO) sürüyor:** `tee/ppo.py` yazıldı, 40 dakikalık deneme yapıldı (8,1M karar,
  `runs/ppo/main/`, sonuçlar PLAN.md'de). **2026-12-04 15:47'de 10 saatlik eğitim başlatıldı:** `runs/ppo/wide/`,
  ayrı bir PowerShell penceresinde (`--name wide`, main'in 8,1M kaydından). Sıradaki: bitince `runs/ppo/wide/`
  `eval.csv` / `report.html` birlikte incelenecek; devam için `python tee/ppo.py --name wide --hours 10`.
  Aynı deney için ikinci süreç açma. Kullanıcı için `egitim.bat` (çift tıkla; çalışan eğitimi görüp durdurmayı
  teklif eder, saat sorar). Arka planda başlatılan süreç görünmez ve VS Code'un süreç grubunda olabilir: VS Code kapanınca
  durabilir (her tur kaydedildiği için en fazla bir tur kaybolur). Faz 9 kodu ayrı bir dalda commit edildi
  (push yok); `runs/ppo/wide/` eğitim sürdüğü için commit dışı.

## Colab eğitimi: son durum (2026-12-04 akşam)
- Colab T4 çalışıyor (~14 bin karar/sn, dizüstünün ~5-6 katı; Drive: `MyDrive/teeai/colab/`, `--eval-every 15000000`).
  Kullanıcının 200 işlem birimi var (T4 ~1,32/saat). `--envs 1024` belirgin fark etmedi.
- val (medyan / ortalama tile / bitiş): 11M 66/159/11, 14M 90/164/13, **30M 77/164/14**. Val 11M'den beri düz;
  eğitim haritaları yavaş yükseliyor (ort. 313 → 349). 30M'de açık harita 180, seviye ~%20.
- Karar: **80-100M'de tekrar bakılacak** (kullanıcıdan bütün `ölçüm val` satırlarını iste). Val ortalaması hâlâ
  ~160 ise ayar değiştir (ilk aday: harita açılmasını yavaşlatmak, `Curriculum.GROW`).
- Bitince: kullanıcı Drive'dan `colab` klasörünü `runs/ppo/colab/` altına indirecek; dosyayı CPU'da açmayı sına
  (henüz gerçek Colab dosyasıyla denenmedi), karşılaştır, istenirse commit. `egitim.bat` `wide`'a ayarlı.

- **Easy odağı (kullanıcıya önerildi, 30M'den sonra; kullanıcı "yapma, böyle devam etsin" dedi):** 202 eğitim
  haritasının yalnız 22'si Easy (133 Main, 25 Hard, 17 Insane/Extreme); val'in 8/10'u Main. Takılma sürerse seçenek:
  açık haritayı ilk ~50 ile sınırlamak + Easy için ayrı ölçüm. Sorulmadan uygulama.

- **Sıcaklık (Colab 45M `best.pt`, 60 deneme, gerçek spawn):** Greeny bitiş 1,0: 34 · 0,8: 40 · 0,6: **46** · 0,4: 44;
  Cereja 4 · 2 · **12** · 7 (en hızlı ~100 sn, insan demosu 91 sn). İkisi de eğitim haritası. `ppo.py` ölçümü
  sıcaklık 1,0 ile yapıyor, yani gerçek oynayış gücünü düşük gösteriyor; Faz 10'da 0,6 civarı kullanılmalı.
- `player.py` "seçtiğim konum": yol indeksi artık alanla tutarlı seçiliyor (36_5_buse'de "0 tile" hatası). Commit edilmedi.

## Faz 9 notları
- **Colab (2026-12-04):** `colab/egitim.ipynb`; `ppo.py --device auto` CUDA kullanır (ortam yine CPU'da). Kayıtlar
  Drive'da `MyDrive/teeai/colab/`, deney adı `colab` (yereldeki `wide` ile karışmasın). GPU yolu yerelde
  sınanamadı; not defterindeki `test_ppo` ilk sınaması. Dizüstü eğitimi (`wide`) sürüyor.
- Colab'den dönen `last.pt` / `best.pt` `runs/ppo/colab/` altına konursa `player.py` listesinde görünür.
- **Üç değişiklik birlikte girdi (kullanıcı isteği; etkileri ayrı ayrı ölçülmedi):**
  - Görüş 25×31 → **25×47** (DDNet 16:9 görüşü ~45×25). `model.widen` ağırlıkları taşır (yaklaşık: 8,1M ajanında
    val ortalama 121 → 118, KL 0,045). Eski dar modeller `Policy.forward` içindeki ortadan kırpma ile çalışır.
    Hız maliyeti ~%20.
  - PPO'da aynalama (`--mirror 0.5`, bölüm başına).
  - Müfredat: ≥10 deneme ve %90 → +5; ≥20 ve %60 → +2; 300 denemede olmazsa +1. Eski kuralda Circuit
    (1138 deneme, %35) ve Boardwalk sonsuza kadar takılıyordu.
- `ppo.py` artık çıktıyı `runs/ppo/<ad>/train.txt`'ye de yazar; `--from <last.pt>` ile başka deneyden devam eder.
- Harita açılma kuralı (`GROW`) değiştirilmedi; 8M'den 9M'ye 40 → 56 harita. Genişleme fazla hızlıysa bakılacak.
- Dosyalar: `tee/ppo.py`, `tee/tools/train_report.py` (HTML grafik), `tee/tests/test_ppo.py`.
- `model.py`: gradyanlı ileri geçişte gömme one-hot × matris (nn.Embedding geri geçişi sürenin %53'üydü);
  çıktı aynı, güncelleme ~2 kat hızlı. 4 iş parçacığı en iyisi.
- Ayarlar: 512 ortam × 128 adım, paket 2048, 3 tur, lr 3e-4, gamma 0,995, taklit KL cezası 0,1 → 0,005 (50M),
  ilk 8 tur yalnız değer. Donuk adımlar politika kaybında maskeli; nişan yalnız hook boştayken basışta sayılır.
- İlk denemede 3M → 6M arasında ölçümler düz kaldı (val 90, eğitim 150 başlangıç; gürültülü). Uzun eğitimde de
  düzleşirse bakılacaklar: müfredat harita sayısını hızlı büyütüyor (16 → 40, seviye ~%19'da kaldı), KL cezası,
  entropi, lr azaltma, `repeat=1` / `n_aim=64`.
- Eğitim içinde start'tan bitiş 0 görünür (müfredat henüz start'a ulaşmadı) ama ajan Greeny'yi spawn'dan bitiriyor.
- İzleyicide (`player.py`, `watch.py` çıktıları) "Videoyu indir" düğmesi var (MP4/WebM, gerçek zamanlı kayıt);
  headless Edge'de sınandı, kullanıcı henüz denemedi.
- Kullanıcı faz bloklarının sonunda haber verilmesini istiyor.
- Tuxcana, Kero4QshaR, Rosa, Fuga, BlackDoods de elendi (kullanıcı kararı). Güncel: **218 harita, 224 demo**;
  doğrulama serbest %99,999. Eleme kuralı kodda: `mapstats.KNOWN_UNSUPPORTED` ve quad ayarı kontrolü.
- Kullanıcıdan hâlâ beklenen (engelleyici değil): harita PNG'lerini oyunla karşılaştırıp onaylamak, zorluk sıralamasına
  göz atmak, `data/maps/progress_png/` ilerleme çizimlerine göz atmak (yalnızca birkaçı gözle kontrol edildi).
- Yerel git deposu (2026-12-04, `main`, uzak sunucu yok, `core.autocrlf=false`). Depoda her şey var (kod, `data/`, `runs/`, `ext/`; yalnız `__pycache__` ve derlenmiş kütüphane dışarıda). Uzak depo: `origin` = https://github.com/talhince/Ddnet-Agent (private). PPO checkpoint'leri büyürse depoya girmeden önce düşün. Commit/push yalnız kullanıcı isteyince.

## Kullanıcının kararı
Simülatör desteği "belirsiz" (13) ve "hayır" (17) olan haritalar **elendi**. Kullanılan küme: `data/maps/processed/*.npz`
(218 harita). Ham harita ve demolar silinmedi. `parse_demos.py` varsayılan olarak yalnızca bu kümeyi okur (`--all` hepsini).

## Kod
| Dosya | İş |
|---|---|
| `tee/sim/teesim.cpp` | fizik; Faz 3'te `ts_evolve` eklendi, `CoreTick`'e `UseInput` parametresi geldi |
| `tee/sim/teedemo.cpp` | demo chunk açma (Huffman + varint), aynı DLL'e derlenir |
| `tee/mapio.py` | datafile/harita ve demo başlığı okuma, `load_processed`, `to_teemap` |
| `tee/mapstats.py` | kaba start→finish yolu, zorluk ölçüleri, destek kararı |
| `tee/demoio.py` | demo → tick satırları (`COLUMNS`, `C`), `race_segment`, `load_parsed` |
| `tee/verify.py` | demo doğrulama: `verify_demo` (girdiler + eşleşme durumu) |
| `tee/progress.py` | ilerleme: mesafe alanı, demo yolu, `PathTracker`, başlangıç noktaları |
| `tee/sim/teepath.cpp` | ızgara Dijkstra (aynı DLL'e derlenir) |
| `tee/dataset.py` | veri seti biçimi, harita bölmesi, gözlem kesme, yeniden oynatma kontrolü |
| `tee/model.py`, `tee/bc.py` | politika ağı; taklit eğitimi (`runs/bc/`) |
| `tee/env.py` | RL ortamı: `TeeEnv`, `MapBank`, `Curriculum`, gözlem ve aksiyon kodlama |
| `tee/tools/` | `evaluate.py` (politikayı simülatörde ölçme), `player.py` (tarayıcıdan ajan/harita/başlangıç seçip izleme), `watch.py` (ajanı HTML olarak, `runs/watch/`), `view_demo.py` (koşuyu HTML olarak izleme), `check_env_rules.py`, `measure_actions.py`, `build_dataset.py`, `build_progress.py`, `extract_maps.py`, `map_report.py`, `render_map.py`, `parse_demos.py`, `verify_demos.py` |
| `tee/tests/` | `test_sim.py`, `test_maps.py`, `test_demos.py`, `test_verify.py`, `test_progress.py`, `test_dataset.py`, `test_env.py`, `test_bc.py` (2026-12-04'te hepsi geçti) |

Sıfırdan üretim sırası:
```
python tee/build.py
python tee/tools/extract_maps.py     # data/maps/from_demos/ (253 harita)
python tee/tools/map_report.py       # report.csv, png/, processed/  (~2 dk)
python tee/tools/parse_demos.py      # data/demos/parsed/, parsed.csv, png/  (~1,5 dk)
python tee/tools/verify_demos.py     # data/demos/verify.csv  (~2 dk)
python tee/tools/build_progress.py   # data/maps/progress/, progress.csv, progress_png/  (~5 dk)
python tee/tools/build_dataset.py     # data/dataset/{train,val,test}/, index.csv  (~7,5 dk)
```
Windows konsolunda Türkçe çıktı için `PYTHONIOENCODING=utf-8`.

## Demo verisi hakkında bilinmesi gerekenler
- Satır başına bir demo tick'i; çoğu 25 Hz (2 tick arayla), 11 demo 50 Hz.
- Değerler ham ağ tamsayıları: `vel_*` 1/256, `angle` 1/256 rad, `hook_dx/dy` 1/256.
- `core_tick` < `tick` ise veri eskiydi ve `ts_evolve` ile ileri sarıldı (satırların yarıdan fazlası olabiliyor).
- Koşu sınırı: `race_segment(rows)` (sunucunun yarış sayacı). Demo start'tan hemen sonra başlayabildiği için tile kesişimi kullanılmaz.
- `target_x/target_y` (nişan), `freeze_end`, `jumps`, `jumped_total`, `flags` her demoda var.
- `direction` sunucunun uyguladığı girdidir (freeze'de sıfırlanır).
- 92 demoda freeze anları, 5 demoda yakında başka tee, 2 demoda silah ateşleme var.

## Faz 4'ten öğrenilenler
- Doğrulayıcı: `tee/sim/teeverify.inl` (teesim.cpp sonunda include edilir) + `tee/verify.py`. Ardışık satırlar arasında
  tick başına girdi arar, eşleşen durumu gizli alanlarıyla birlikte taşır (ışın demeti 8).
- `verify_demo(d, to_teemap(m), True).inputs` → `[N, 4, 5]` tick başına girdiler (dir, tx, ty, jump, hook):
  Faz 6 bunu kullanıyor (`status == 0` satırları); sonuç `data/dataset/` altında.
  Aynı sonucu veren birden çok girdi olabilir; ilk bulunan seçilir.
- Demoların başında tee'nin havada donuk durduğu duraklatma satırları olabiliyor (Tux4Rookies_158: ~800 satır).
  Veri setinde yalnızca `race_segment` kullan.
- KoG `hook_fire_speed` değerini ~79,25–80,74 arasında oynatıyor. Simülatör varsayılanı 80. Faz 7'de eğitimde bunu
  bölüm başına rastgele vermek mantıklı (`TeeBatch`'e tuning ayarlayan API eklenmeli; C++ tarafında `CTuneParam::Set`).
- `m_ForceRandom` (CTee) yalnızca doğrulayıcı için; normalde -1.
- Kalan 18 serbest uyumsuzluk: 4 tick'lik snapshot boşlukları (ara girdiler tek değer varsayılıyor), Rosa'nın
  shotgun mermisi, tek tük ±1.
- `mapstats.support_check` kaba yola baktığı için gerçek rotadaki tehlikeleri kaçırabiliyor (demosu olmayan
  haritalarda hâlâ olabilir). Faz 5'te daha iyi yol çıkınca destek kontrolü onunla tekrarlanabilir.

## Faz 8'den Faz 9'a
- Kullanıcı `player.py`'yi henüz denemedi; sonra deneyip birlikte geliştirmek istiyor. Tarayıcıdaki tıklamalar (haritadan konum seçme, "Şu andan başlat") elle sınanmadı. Sunucu kapatıldı.
- **Durum:** kullanıcı Faz 9'a geçmeden önce ajanı izlemek istedi; bunun için `tee/tools/player.py` yazıldı
  (yerel web sunucusu: `python tee/tools/player.py --open`, 127.0.0.1:8765). Sırada Faz 9; kullanıcı "geç" deyince başlanacak.
- **PPO checkpoint'leri** `model.save_policy` biçiminde `runs/` altına `.pt` olarak kaydedilirse `player.py`
  listesinde kendiliğinden görünür; `watch.py --policy` ve `evaluate.py` de aynı biçimi okur.
- Kullanıcı uzun eğitimin Faz 9'da olacağını biliyor (gece çalıştırabilir, kaldığı yerden devam etmeli).
  Faz 9 başında gerçek karar/sn ölçülüp süre tahmini kullanıcıya söylenecek. İlerleme grafiği için bir şey gerekli
  (PLAN TensorBoard diyor; kurulu değil, kurmadan önce sor ya da CSV + basit HTML).
- İzleme araçları test haritalarını bilerek açmıyor.
- BC modelinden örnek: Terran'da (val) start'tan denemeler 15–590 tile arası, çok değişken; finish'e 168 tile
  kala başlayanlar bitiriyor.
- Ağ `tee/model.py` (`Policy`): değer başlığı var ama **eğitilmedi**. PPO `runs/bc/main/best.pt` ile başlamalı
  (`load_policy`; `.eval()` döner, dropout/batchnorm yok). Başta değer başlığı ısınırken politika bozulabilir:
  taklit politikasına KL cezası (azalan) ve/veya ilk güncellemelerde yalnız değer eğitimi düşünülmeli.
- Hız (4 iş parçacığı): çıkarım ~55 bin/sn, ileri+geri ~6 bin örnek/sn, ortam ~150 bin karar/sn. PPO'da darboğaz
  güncelleme; tur sayısı ve paket boyu buna göre, gerçek karar/sn Faz 9 başında ölçülecek.
- Sıcaklık 0,7–1 en iyisi; en olası aksiyon (0) belirgin kötü ve sık takılıyor. PPO zaten örnekleyerek çalışacak.
- Ölçüm: `tee/tools/evaluate.py` (`run`, `summary`) eğitim sırasında da kullanılabilir. Test haritalarına bakma.
- TensorBoard kurulu değil (yalnız torch var).
- Eğitim 12 tur ~45 dk; 7. turdan sonra val düzleşti, uzatmanın anlamı yok.

## Faz 7'den Faz 8–9'a
- Ortam `tee/env.py`; kullanım ve kurallar dosyanın başında. Sabitler (ödül, süreler, müfredat) aynı dosyada.
- **Taklit öğrenme için:** gözlem `bank.observe(map_id, state)` (ortamla birebir aynı), etiket
  `env.encode_action(s.action)`. `MapBank.load("train"/"val")` ile `list_demos` aynı harita anahtarlarını kullanır
  (`bank.names.index(s.map_key)`). `s.usable()` olmayan tick'ler atlanmalı; nişan kaybı yalnız `LAUNCH` tick'lerinde.
- Ajan 2 tick'te bir karar veriyor, veri seti tick başına. Etiket için blok indirgeme kuralı
  `tee/tools/measure_actions.py: reduce_actions` (zıplama: blokta herhangi biri; hook atışı varsa 1 ve o tick'in nişanı).
- Ölçüm: açık döngü 2 tick'te hızla sapıyor (2 sn sonunda medyan ~250 px), her kararda düzeltilince medyan ~19 px.
  1 tick belirgin biçimde daha sadık (%87–94'e karşı %75 pencere 1 tile içinde). Faz 9'da dar yerlerde takılma
  görülürse `repeat=1`, `n_aim=64` denenecek.
- Ağ darboğaz olacak: ortam ~150 bin karar/sn, tek çekirdek. Izgara 25×31 uint8; one-hot/embedding model tarafında.
- PPO: `info["truncated"]` için `info["final_obs"]` ile değer tahmini yapılmalı. `info["frozen"]` olan adımlarda
  aksiyon (live freeze hariç) etkisiz: politika kaybında maskelenebilir. `env.curriculum.state_dict()` checkpoint'e.
- `env.reset()` müfredatı sıfırlamaz. Müfredat gerçek bir ajanla henüz denenmedi (yalnız birim testi).
- `test` bankası yalnız `demo=False` ile yüklenir (zorunlu kılındı). Test haritalarında ilerleme mesafe alanından.
- C++'a fizik dışı eklemeler: `ts_batch_set_map`, `ts_batch_fill`, `ts_set_hook_fire_speed`. `verify.csv` oranları aynı.

## Faz 6'dan Faz 7–8'e
- Kullanıcı test haritalarını onayladı (2026-12-04).
- Okuma: `tee/dataset.py` (`list_demos`, `load_demo`, `load_teemap`, `crop_obs`, `split_of`). Demo başına bir `.npz`;
  hepsini birden belleğe almaya gerek yok.
- **Faz 7'de `split_of` kullan:** test haritaları (`TEST_MAPS`) RL'ye de girmez. `VAL_MAPS` taklit öğrenmenin dışında;
  RL'ye de sokulmaması daha temiz bir ölçüm verir.
- `state` = o tick'in girdisinden önceki durum, `TeeBatch.state()` düzeni. Ortamın gözlem fonksiyonu hem bunda hem
  canlı simülatörde aynen çalışmalı. STARTED/TICK/START_TICK/FINISH_TICK/FREEZE_COUNT/TELEPORTED ve ham konum gözleme girmez.
- `action` = ham girdiler (dir, tx, ty, jump, hook). Ayrık nişana (32/64) çevirme yapılmadı. Nişan yalnız `LAUNCH`
  tick'lerinde fiziği etkiler: taklitte nişan kaybı yalnız orada hesaplanmalı. `FROZEN` tick'leri atlanmalı (`usable()`).
- **Kontrol edilmedi:** insan girdileri tick bazında değişiyor; ajan 2 tick'te bir karar verecek ve nişan ayrık
  olacak. Faz 7'de bu aksiyon formatına indirgenmiş girdilerin demoyu ne kadar saptırdığı ölçülmeli (gerekirse
  karar 1 tick, nişan 64).
- Veri dengesizliği: zıplama basılı tick %0,9 (saniyede 0,05 basış), hook basılı %40, yön üç sınıfa eşit dağılmış.
- 8 saatlik insan verisi küçük sayılır; Faz 8'de yatay aynalama (harita + vel_x + yön + nişan x) veriyi ikiye katlar,
  ama stopper/speedup kategorileri yön bilgisi taşımadığı için dikkat.
- `tee/verify.py` artık bölüm boyunca tutarlı girdi veriyor (zincir geriye izleniyor); `ts_verify` imzası değişti,
  `ts_replay` eklendi. Eşleşme oranları değişmedi (`verify.csv` birebir aynı).

## Faz 5'ten Faz 6–7'ye
- `Progress.load(...)`: `dist_rem`, `demo_rem` [h, w] (kalan tile, ulaşılamaz = inf), `path`, `path_rem`,
  `starts`, `start_motion`, `start_rem`, `start_idx` (finish'e yakından uzağa sıralı).
- Ödül: `p.tracker().update(idx, x, y)` → `(idx, kalan)`; ödül = kalanın azalması. Tee başına `idx` ortam tutar,
  başlatırken `start_idx`. Işınlanma cezasıyla pencerenin dışına geri dönülürse takipçi geride kalmaz, eski indekste
  yoldan en fazla 20 tile ceza gösterir: Faz 7'de ceza ışınlanmasında bölümü bitirmek ya da indeksi yeniden kurmak gerek.
- Başlatma: `b.reset(pos=p.starts[k], started=1)` ardından `b.set_motion(p.start_motion[k])` (yeni `ts_set_motion`;
  hook boşta başlar).
- Havadaki başlangıçlar yalnızca "10 tick donmadan kalınabiliyor" süzgecinden geçti; bazıları pratikte kurtarılamaz
  olabilir (hook'u açıkken uçulan bir yerde hook'suz başlamak). Müfredatta sürekli başarısız olunan nokta atlanmalı.
- **Freeze bölüm sonu değil** (kullanıcının 001 haritasında sorduğu yer): oyuncu freeze'den geçip 0,64 sn donuk düşüyor,
  unfreeze'e inip devam ediyor. 85/218 koşuda benzeri var (kazara olanlar dahil). Haritalar elenmeyecek; Faz 7'de
  bölüm yalnızca kurtulunamayan freeze'de bitmeli. Mesafe alanı freeze'den kaçındığı için bu geçişlerde yanıltabilir.
- **`data/maps/png/` içindeki mavi çizgi Faz 2'nin kaba tile yolu**; yerçekimini bilmez ve oynanamaz yerlerden geçebilir
  (kullanıcı bunu fark etti). İlerlemede kullanılmaz; yalnız zorluk tahmini ve destek kontrolünde. Mesafe alanında
  (`dist_rem`) da aynı zaaf var: demosuz haritada gidilemeyecek tarafı "yakın" gösterebilir.
- **Gözlemde demo alanı kullanma:** görülmemiş haritada demo yok. "Bitişe doğru yön" gözlemi `dist_rem`'den
  üretilmeli; demo yolu yalnızca eğitimde ödül ve başlangıç noktası için.
- Test haritaları Faz 6'da seçildi (`dataset.TEST_MAPS`); onların demo yolu da başlangıç noktaları da eğitime girmemeli.

## Test seti (2026-12-04'te bakıldı, henüz bir şey indirilmedi)
- https://github.com/teemods/opengores-maps (`maps/*.map`, 916 harita; KoG listesi + birkaç özel harita).
- KoG'un 32 Easy haritasının hepsi zaten demolarımızda: **repoda yeni resmi Easy harita yok**. README'deki özel
  Easy haritalar yalnızca `Simpler` ve `SunnySideGores` (bizde olup olmadıkları ve destek durumu kontrol edilmedi).
- Öneri: Easy testi kendi 30 Easy haritamızdan ~6 tanesini **eğitimden tamamen ayırarak** yapmak (Faz 5/6'da, harita
  bazında bölme; demoları taklit öğrenmeye ve RL'ye girmeyecek).
- Main testi gerektiğinde (Faz 10–11): repoda bizde olmayan 159 Main harita var. İndirilirse `data/maps/test/`
  altına, eğitim kümesinden ayrı; destek kontrolü sıkı olmalı (haritanın herhangi bir yerinde tehlike/silah/quad yoksa).

## Referans
Ağ nesnesi tanımları `ext/ddnet` klonunda yok. Gerekirse: https://raw.githubusercontent.com/ddnet/ddnet/master/datasrc/network.py
(geçici klasöre indir, `ext/`'e koyma). Gerekli alan düzenleri zaten `tee/demoio.py` içinde.

## Colab 188M ölçümü ve gece eğitimi (2026-12-04)
- `runs/ppo/colab/` Drive'dan alındı (188M). 3 tekrarlı ölçüm, T=0.6: val ort 289 tile / bitiş %21 (45M: 283 / %21);
  eğitim ort 672 / %42 (45M: 623 / %39). T=0.6, 0.7'den az farkla iyi. Val'de denemelerin ~%70'i freeze'de bitiyor.
- Kullanıcı Easy'ye ağırlık vermeyi istemedi: eğitim olduğu gibi gece boyu sürecek.
- Koggers val'den çıkarıldı (`env.VAL_SKIP`): spawn-start arası ~157 tile, insan yolu yok; orada ödül yok,
  ışınlanma = başarısızlık, 15 sn süre işliyor (40 denemenin 9'u start'a vardı). Eğitimde 202 haritanın
  yalnız Eden ve dabushes'ta start'a hiç varılamadı (5'er deneme). Genel start'a varış: eğitim %99.
- f452ae0 ile push edildi: bundan sonraki Colab ölçümleri 9 val haritası (eski satırlar 10; doğrudan kıyaslanmaz).
- Keskin yakın çevre 9x9 -> 17x17 (`ppo.NEAR`, `model.sharpen`). Gerekçe ölçümü: ajan freeze'e insanla aynı
  uzaklıkta ve hızda gidiyor; çarpılan nokta 0,5 sn önce %83-93 görüşte, ama tam ayrıntı yalnız ±4 tile'dı
  (~0,2 sn). Düşmelerin sebebi olduğu KANITLANMADI. Eski kayıt devam ederken otomatik taşınır (yeni ağırlıklar
  sıfır, çıktı aynı). Dizüstünde hız ~%15 düştü (3070 -> 2620), ilk 8 turda bozulma yok.

## 2026-12-05: gece eğitimi, beyin deneyi, yeni harita seçimi
- Beyin deneyi (`runs/ppo/beyin`, `--only` 4 Hard, 188M -> 254M): gerçek start'tan Gradzes 18/40, BlueSky 22/40
  (önce 0/40); Doppel, Protokol3 bitmedi. Ağ bu haritaları öğrenebiliyor.
- Ana eğitim 188M -> 350M: kazanç yok (val bitiş %21 -> %19, ort 298 -> 250; eğitim %39 -> %39; Easy gerçek
  start %38 -> %34, Main %3,6 -> %2,8, Hard/Insane %0). 17x17 keskin görüş belirgin fayda göstermedi.
- Başlangıç noktaları (%7 zemin, %93 demo anı): Hard/Insane demo noktalarının %36/%57'si 4 denemede geçilemedi,
  %19/%31'inde 1 sn içinde donuluyor. Zemin noktaları daha kolay. 4096 rastgele diziyle 1 sn hayatta kalınamayan
  geçilemeyen nokta: Hard %2, Insane %10 (2 sn sonucu bilgi vermiyor: arama zayıf).
- Yeni müfredat: harita ağırlığı 0.15 + 4s(1-s); gerçek start'ta başarı = bitirmek; ADVANCE (30, 0.75, 2);
  80 denemede ~0 başarı olan nokta atlanır. DENENMEDİ: Colab'de 2 saat `--name colab2 --from .../colab/last.pt`,
  sonra 350M ile kategori bazında gerçek start bitişi kıyaslanacak.
- Sonraki fikir (yapılmadı): ajanın kendi ulaştığı durumlardan başlatma.
- Colab2 (yeni müfredat, 350M -> 659M, ~7 sa; bağlantı 521M'de kopup devam etti; `runs/ppo/colab2/`): seviye
  Easy %100, Main %58->76, Hard %18->39, Insane %11->21, AMA gerçek start'tan bitiş değişmedi (Easy %40, Main %3,
  Hard 0, Insane 0). Val'de gerileme: Terran (görülmemiş Easy) bitişi 80 denemede 50-62 (50M-525M) -> 19 (650M) -> 14 (659M);
  2021 hiçbir kayıtta bitmedi. val ort tile 238 (350M) -> 263 (621M best) ama bitiş %19 -> %14.
  Sonuç: 45M'den beri görülmemiş haritalarda yatay; yeni harita seçimi bitişi artırmadı, geç kayıtlarda Terran geriledi.
  Son sınav (test) için ara kayıt seç; son kayıt (659M) uygun değil.

## Faz 10: ilk test ölçümü (2026-12-06)
- Kayıt val'de seçildi (28 kayıt, 9 harita, 2x40 deneme, T=0.6; kural önceden yazıldı): `runs/ppo/colab/snap_00125M.pt`
  (63/720, en yüksek ikili 125M/450M; kayıtlar arası 11-63 oynuyor, seçim kısmen şans). Test haritaları seçimde kullanılmadı.
- Test (6 Easy, harita başına 40 deneme, gerçek start, T=0.6, `python tee/tools/test_eval.py <kayıt>`; çıktı
  `runs/test/snap_00125M.txt`): toplam 43/240 (%18). Dandelinux 14/40, subdue 5/40, VampEz1 12/40, MikuEasy 12/40,
  DyrteeZ 0/40, ChillerDragores25 0/40. Süre (en iyi / insan): Dandelinux 59.9/55.4, subdue 131.5/131.2,
  VampEz1 56.3/57.5 (ajan hızlı), MikuEasy 108.7/104.9. Bitmeyenlerin çoğu freeze (tek noktada kümelenme var:
  Dandelinux (1190,61) 15, subdue (200,116) 23).
- Faz 10 hedefi (görülmemiş Easy'lerin çoğunu bitirmek) tutarlılık açısından ULAŞILMADI; test ayarı bir daha
  bu sonuca bakarak seçilmemeli (test haritaları artık bir kez görüldü).

## 2026-12-06: Dandelinux çukuru ve simülatörle planlama deneyi
- Dandelinux (test, yalnız tanı için; ayar seçiminde kullanılmaz): 52 düşüşün çoğu freeze zeminli çukur. Freeze'e ilk
  temastan 1 sn önce rastgele hareketlerin %7-10'u kurtarıyor, 0,4-0,6 sn önce %0,5 (hook ile bulunuyor, hook'suz 14-32/52).
  Ajan hızı biliyor (vec[2:4]=hız/15) ama fren eşiği geç; havada zıplama hakkı yalnız yere değince geri gelir.
  Freeze'e girmeden önce zıplaması bitmiş: %41-48 (genel havada %19, insan %27).
- `tee/tools/plan_eval.py` (deney): her kararda freeze/ölüm yakınındayken K aday ilk hareket, H karar rollout (politika T=0.6),
  skor = ilerleme ödülü + değer başlığı - ölüm/donma cezası + bitiş. 125M kaydı, val 9 harita x 6 deneme, gerçek start:
  planlamasız 5/54 bitiş, yol %29 | K12 H20: 8, %48 | K12 H20 caution 0.5: 11, %53 | K12 H30: 12, %54.
  Freeze düşüşü 47 -> 3-5; baskın bitiş nedeni 'ilerleyemedi' (35-40). SubLime %13, 2021 %54, Yo1 ~%50 değişmedi.
  Hız: 54 deneme 15-25 dk (gerçek zamanlı için kanıtlanmadı). Sıradaki: takılmaları incele; sonra planlayıcıyı
  öğretmen yapma (damıtma) ya da hızlandırma.

## 2026-12-06: Taklit kaybı, yalnız-start, geç ödül ve damıtma deneyleri (hepsi işe yaramadı)
- Yeni ppo bayrakları: `--bc-weight/--bc-batch` (RL sürerken insan demosu taklit kaybı), `--start-only` (hep gerçek start,
  haritalar eşit sıklıkta), `--late` (ilerleme ödülü yol boyunca artar; toplam sabit). fik4SubLime val'den train'e taşındı
  (train 203, val 8, test 6); `--from` harita listesi farklıysa müfredatı harita adıyla eşler.
- Hepsi `--init snap_00125M.pt` (sayaç 0'dan), Colab T4, val 72 deneme: başlangıç 17/72 (medyan 170 tile), train 61/150.
  * Taklit kaybı 0,3 (normal müfredat ya da start-only): 15M'de val 10-11/72, train 37/150 -> KAYBI KÖTÜLEŞTİRİYOR
    (kontrol: taklit kaybı olmadan 15M val 17/72, train 61/150: sıfırdan başlamanın zararı yok).
  * Start-only + late 2 (taklitsiz, `startlate2`, 75M karar): val bitiş 15,15,13,13,18 / 72; train 60,64,59,56,53 / 150
    -> başlangıçla aynı, hafif geriye eğilim. Fikir tavanı kırmadı.
- Damıtma (`tee/tools/distill.py`, DAgger): öğrenci kendi aksiyonuyla oynar, tehlike yakınında plan_eval planlayıcısı
  (K12 H20) etiket üretir (92k etiket, ~19 dk CPU). İnce ayar sonrası planlamasız val (12 deneme/harita, 4 tohum):
  eski 9,9,10,10 / 96, damıtılmış (lr 1e-4, 6 dönem) 12,8,9,11 / 96 -> fark yok (etiket kaybı 3,28->3,05, politika
  neredeyse değişmedi). Agresif ince ayar (lr 5e-4, 25 dönem) 7,10,8 / 96 -> aşırı uyum, kötü.
  Etiketler gürültülü (aday örnekleme en iyisi seçiyor, politika top-1 ile uyuşmuyor); tek tur yetmedi.
- Sonuç: ödül/müfredat/taklit/tek-tur damıtma tavanı kırmadı. Kazanç sağlayan tek şey çıkarımda planlama
  (bitiş 5 -> 11-12 / 54, freeze düşüşü 47 -> 3-5; izleyicide "Planlama" kutusu). Faz 10 test kaydı: snap_00125M (43/240).

## 2026-12-06: Hafıza (geçmiş kararlar) eklendi, Colab'da denenecek
- Ağ yalnız anlık görüntü ve hızı görüyordu. `--memory N` (ppo.py): gözleme son N kararın [hız x, hız y, yön, zıplama,
  hook, nişan cos, nişan sin] (7 sayı) eklenir; env `TeeEnv(hist=N)`, ağ `Policy(hist=N)`, `model.memorize(net, N)`.
  Yeni girdi ağırlıkları sıfır: başlangıçta politika snap_00125M ile BİREBİR aynı (test edildi), hafızayı eğitimle öğrenir.
  Aynalama (`E.mirror`) geçmişi de aynalar. Kayıt `config.hist` taşır; resume/izleyici/test araçları buna uyar.
  plan_eval hafızalı ağla çalışmaz (planlayıcı geçmişi kurmuyor).
- Deney: `--init snap_00125M.pt --memory 16`, 8+ saat Colab T4. Karşılaştırma: aynı kaydın başlangıcı val 17/72 (medyan 170),
  hafızasız kontrol 15M'de 17/72. Karar: 45M civarında val ve train bitişi bu seviyenin belirgin üstüne çıkıyor mu.

## 2026-12-07: hafıza koşusu sonucu (tavan kırılmadı, geç gerileme)
- `runs/ppo/hafiza` (--memory 16, ~175M). Val 8 harita x 80 deneme, T=0.6, gerçek start: başlangıç 63/640; 25/50/75M:
  67/65/65; 100M 44; 125M 29; 175M 37; best 67. Hafıza fark yaratmadı.
- Uzun koşuların hepsinde (colab, colab2, hafiza) bir süre sonra gerileme var. Gerilemeyle aynı anda: KL cezası tabana
  (0.005, 50M) inmiş ve kl_bc 0.26->1.43; müfredat seviyesi %25->%47. Neden ayrılmadı.
  Önerilen deney (henüz sonuç yok): `--init snap_00125M --kl-end 0.05` (Colab, `--name bag`).

## 2026-12-07: Faz 12 başladı: ajan yerel DDNet sunucusunda oynuyor
- `python tee/tools/ddbot.py --map Dandelinux`: Steam'deki DDNet-Server.exe'yi `runs/ddnet_server/` içinde açar
  (yalnız 127.0.0.1:8303 dinler, netstat ile doğrulandı; sv_register 0), Python bot 0.6+DDNet protokolüyle bağlanır,
  freeze'de 2 sn ya da 15 sn ilerlemesiz kalınca `kill` atar. Bot adresi koda sabit (127.0.0.1).
- İlk oyun içi sonuç (snap_00125M, T=0.6, 4 dk): Dandelinux 2 kez bitirildi (60,9 ve 65,6 sn; insan 55,4), 4-5 kill.
- Protokol: Huffman açma için `ts_huffman_decompress` eklendi (teedemo.cpp; DLL yeniden derlenmeli). Oyun durumu
  demoio `_local_row` + `_evolve` ile satıra, oradan gözleme çevrilir (GROUNDED haritadan, COLLIDING yaklaşık).
- Açık fikir (denenmedi): kullanıcının önerisi, gözleme araba yarışı AI'ları gibi ışın mesafeleri (freeze/duvar) eklemek.
- Yardım modu (P): oyunda `bind p "say .yol"`; bot sohbetten duyar, oyuncunun noktasına sunucunun antrenman komutuyla
  (`/team 1`, `/practice 1`, `/tpxy`) ışınlanıp oradan oynar, takılınca aynı noktaya döner; tekrar p: durur. Sahte
  oyuncuyla sınandı. Hız aktarılmaz (durarak başlar). Port doluysa bot sıradaki boş porta geçer.
- I tuşu (oyuncunun tee'sini ajan sürsün) yapılmadı: istemciye girdi enjekte eden araç açık sunucuda da çalışacağı için
  yazılmaz; yapılacaksa yalnız değiştirilmiş YEREL sunucuda (DDNet sunucusunu kaynaktan derlemek gerekir).
- Güncelleme: tee'ler artık birbirine dokunabilir (sv_solo_server kaldırıldı, ajan takım 0'da). Işınlama antrenman
  takımı yerine rcon ile (sv_test_cmds 1, her açılışta rastgele rcon şifresi, `move_raw` + `unfreeze`). Sohbete
  `.kill`: ajan kill atıp baştan oynar. Sahte oyuncuyla sınandı.
- Kurtarma (elle yazılmış, öğrenilmiş değil): oyuncu 1,5 sn donuk kalırsa ajan son güvenli noktasına gider (rcon
  `move_raw`), oyuncuyu yanına çeker (`tele`) ve çekiçle uyandırır; `.kurtar` aç/kapat. Sahte oyuncuyla sınandı.
  Sunucu kaydı artık porta göre ayrı (`server_<port>.log`).
- Güncelleme (kullanıcı isteği): `.kurtar` artık tek seferlik: ajan oyuncunun yakınına gider, hook+çekiçle çıkarır
  (oyuncu ışınlanmaz), kendi yerine döner. `.bg`: birlikte mod (öndeyse yerde bekler, oyuncu donunca kurtarır, ajan
  donunca oyuncunun kurtarmasını bekler, çok koparsa yanına ışınlanır). Sahte oyuncuyla sınandı.
- VampEz1 oyunda 7 dk: 1 bitiş (56,6 sn), 24 kill; simülatör testinde 12/40 idi. Fark araştırılmadı (açık iş).
- Kullanıcı uzak IP girilen sürüm istedi: yapılmadı (bot yalnız yerel).
- `.kurtar` ve `.bg` artık IŞINLANMASIZ (kullanıcı isteği): ajan haritayı oynayarak gelir, hook menzilinde hook+çekiç;
  oyuncunun ilerisindeyse (geri yürümeyi bilmiyor) kill atıp baştan gelir. Sahte oyuncuyla 2/2 kurtarma (6-7 sn).
  Işınlanma yalnız P (yardım) modunda kaldı.
