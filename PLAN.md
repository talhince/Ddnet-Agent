# TeeAI: DDNet / King of Gores ajanı — Proje Planı

> Bu dosya projenin yol haritasıdır. Bir faz bitince durumunu ✅ yap. **[SEN]** elle yapılacak iş (veri toplama, kontrol),
> **[AI]** kod ve otomasyon tarafı.

## Hedef

- **Ana hedef:** Ajan, KoG haritalarını (Easy, Main, Hard ve diğerleri) **tek başına** baştan sona bitirsin.
  - Bunlar "solo" kategorisindeki haritalar değil, genel haritalar. Ajan onları tek başına oynayacak.
- **Öncelik:** Önce Easy haritalar. Ama ajan Easy'yi ezberlemeyecek, **oyunu öğrenecek**. Başarıyı, ajanın **hiç görmediği** haritaları bitirip bitiremediğiyle ölçeceğiz.
- **Uzun vadeli hedef:** Main ve Hard haritalar, sonra insanlara yardım eden bir mod. Yardım modu yalnızca yerel sunucuda kullanılacak, KoG'un açık sunucularına bot bağlanmayacak.
- **Donanım:** Eğitim bu PC'de yapılacak.
  - i5-1135G7 (4 çekirdek / 8 iş parçacığı), 7,8 GB RAM, ayrı ekran kartı yok.
  - Bu yüzden sinir ağları küçük tutulacak, ağır iş C++ simülatörde yapılacak.
  - Colab gerekirse yedek olarak kullanılabilir.

## Durum özeti

| Faz | Konu | Kim | Durum |
|---|---|---|---|
| 0 | Simülatör çekirdeği | AI | ✅ |
| 1 | Harita ve demo toplama | **SEN** | ✅ 260 demo, 251 harita (ekleme açık) |
| 2 | Harita okuyucu ve görselleştirici | AI | ✅ 253 harita (PNG onayı **SEN**de) |
| 3 | Demo okuyucu | AI | ✅ 229 demo, 223 harita |
| 4 | Simülatörün oyunla birebir aynı olduğunu doğrulama | AI + SEN | ✅ %99,999 eşleşme (224 demo) |
| 5 | Harita yolu ve ilerleme algoritması | AI | ✅ 218 harita (PNG göz kontrolü **SEN**de) |
| 6 | Demolardan veri seti | AI | ✅ 224 demo, 1,52 milyon tick |
| 7 | RL ortamı (ödül, gözlem, müfredat) | AI | ✅ ~150 bin karar/sn, 202 eğitim haritası |
| 8 | Taklit öğrenme (demolardan ön eğitim) | AI | ✅ görülmemiş haritada medyan 52 tile (rastgele 1,8) |
| 9 | PPO eğitimi (bu PC'de) | AI + SEN | ⏸ kapatıldı (2026-12-07): ~650M karar, val tavanı ~45M'den beri aşılamadı; en iyi kayıt `runs/ppo/colab/snap_00125M.pt` |
| 10 | Değerlendirme ve izleme aracı | AI + SEN | ⏸ araçlar hazır (`test_eval.py`, izleyici); Easy hedefi TUTMADI (test 43/240, 4/6 harita en az bir kez); ayrıntı NOTLAR |
| 11 | Zorluğu artırma (Main, Hard) | AI + SEN | ⬜ |
| 12 | DDNet'e bağlama (yerel sunucu, yardım modu) | AI + SEN | 🔄 ajan yerel sunucuda oynuyor (`tee/tools/ddbot.py`; Dandelinux oyunda bitirildi); yardım modu yok |

---

## Faz 0: Simülatör çekirdeği ✅

DDNet kaynak kodundaki fizik kodu bağımsız bir C++ simülatöre taşındı: `tee/sim/teesim.cpp`.

- **Kaynak dosyalar:**
  - `gamecore.cpp`: hareket ve hook
  - `collision.cpp`: çarpışma
  - `server/entities/character.cpp`: freeze ve tile mantığı
- **Simüle edilenler:**
  - Yürüme, zıplama, çift zıplama, hook
  - Freeze, deep freeze, live freeze, unfreeze, death
  - Start ve finish
  - Stopper, teleport (normal, evil, checkpoint), speedup
  - Wall jump, refill jumps, endless hook, sınırsız zıplama
- **Eksikler:** switch katmanı (kapılar), tune bölgeleri, silahlar. Faz 2'deki rapor, hangi haritada bunlara ihtiyaç olduğunu gösterecek.
- **Hız:** Tek çekirdekte saniyede yaklaşık 1,2 milyon tick, gerçek zamanın yaklaşık 25.000 katı.
- **Testler:** `python tee/tests/test_sim.py`

---

## Faz 1: Harita ve demo toplama **[SEN]**

> **Durum (2026-12-04):** [Teero888/solo_progress](https://github.com/Teero888/solo_progress) reposundan
> 260 demo indirildi → `data/demos/raw/Teero/` ve `data/demos/raw/ozurdılerım/`.
> - Hepsi DDNet istemci demosu (sürüm 6) ve **haritayı kendi içinde taşıyor**. Yani 251 farklı haritanın `.map` dosyası demolardan çıkarılacak; ayrıca harita indirmeye gerek yok.
> - KoG zorlukları `data/kog_mapinfo.txt` dosyasında (1053 harita).
> - Demolardaki haritaların dağılımı: Easy 32, Main 168, Hard 26, Insane 15, Extreme 1, Solo 3, Mod 2, bilinmeyen 4.
> - Bunlar başka oyuncuların koşuları. Senin kendi demoların da eklenebilir.

### 1.1 Haritalar
Bütün `.map` dosyalarını tek bir klasöre koy. Zorluğa göre ayırman gerekmiyor:
```
data/maps/raw/
```
- Zorluk Faz 2'de otomatik olarak **tahmin edilecek**.
- Bir haritanın KoG kategorisini biliyorsan `data/maps.csv` dosyasındaki `zorluk` sütununa yazabilirsin. Bilinen kategori tahminden önce gelir.
- Sunucuda oynadığın haritaların dosyaları DDNet'in `maps` / `downloadedmaps` klasöründe birikir. Genelde `%APPDATA%\DDNet\downloadedmaps` yolundadır.
- Dosya adında harita adının yanında bir hash (`_xxxxxxxx`) olabilir. **Adını değiştirme.** Demoyu doğru harita sürümüyle eşleştirmek için bu hash gerekiyor.

### 1.2 Demolar
`.demo` dosyalarını şuraya koy:
```
data/demos/raw/
```
Kaliteli demo için:
- Bir demo, bir haritanın **baştan sona bitirilmiş** koşusunu içersin. Start'tan finish'e kadar, harita başına bir demo.
- Bitiremediğin, freeze'e düştüğün koşular da işe yarar. Bunları `data/demos/raw/fail/` klasörüne koy.
- Demonun ait olduğu `.map` dosyası da mutlaka `data/maps/raw/` klasöründe olsun. Harita güncellendiyse eski demo yeni haritayla eşleşmez.
- Demoda **yalnızca sen** oynuyor olmalısın. Başka biri seni hook'larsa veya sana çarparsa o kısım veri seti için bozuk sayılır.
- DDNet ayarlarında yarış demolarını otomatik kaydetme seçeneği var (genelde `demos/auto` altına kaydeder). Açarsan her bitirdiğin haritanın demosu kendiliğinden oluşur.

### 1.3 Harita listesi
`data/maps.csv` dosyasını doldur. Bilmediğin sütunları boş bırakabilirsin:
```
dosya,zorluk,kog_adi,bitirdim_mi,notlar
Gores1_ab12cd34.map,easy,Gores1,evet,başta zor bir hook var
```

**Faz 1 bitti sayılır:** En az 15–20 harita ve en az 5 bitirilmiş demo olduğunda. Mümkünse haritaların bir kısmı kolay olsun. Daha fazlası her zaman daha iyi; toplamaya diğer fazlarda da devam edebilirsin.

---

## Faz 2: Harita okuyucu ve görselleştirici **[AI]** ✅

> **Sonuç (2026-12-04):** 260 demodan 253 farklı harita çıkarıldı, hepsi okunuyor.
> - Destek: **223 evet, 13 belirsiz** (yolun yakınında silah var), **17 hayır** (kapı, switch, laser/plasma/shotgun/dragger, hareketi değiştiren tune bölgesi).
> - Easy: 32 haritanın 30'u evet, CrispEZ belirsiz (grenade), Planetux hayır (kapı + switch freeze).
> - Zorluk puanı `data/kog_mapinfo.txt` kategorileriyle ayarlandı (244 harita). Görülmemiş haritada sıra korelasyonu 0,82.
> - Destek kararı kaba bir tile yoluna yakınlığa dayanır; kesin doğrulama Faz 3–4'te (demolar).
>
> Komutlar:
> ```
> python tee/tools/extract_maps.py     # demolardan haritalar
> python tee/tools/map_report.py       # report.csv, png/, processed/
> python tee/tools/render_map.py Ad    # tek harita çizimi
> python tee/tests/test_maps.py
> ```
> PNG renkleri: kahve = solid, gri = nohook, lacivert = freeze, yeşil = start, pembe = finish, sarı = unfreeze,
> mor = tele (açık mor: çıkış), turuncu nokta = pickup, kırmızı nokta = tehlike, beyaz nokta = spawn, mavi çizgi = kaba yol.

0. Demoların içindeki haritaları çıkarmak: `data/maps/from_demos/<harita>_<crc>.map`. Header'dan sonra timeline ve SHA256 gelir, ardından `MapSize` bayt harita verisi.
1. `tee/mapio.py`: DDNet `.map` (datafile v4) dosyalarını okumak.
   - Okunacak katmanlar: game, front, tele, speedup, switch, tune.
   - Spawn, start ve finish konumlarının tespiti.
2. `tee/tools/render_map.py`: haritanın tile kategorilerini PNG olarak çizmek. Böylece haritayı gözle kontrol edebilirsin.
3. `tee/tools/map_report.py`: tüm haritalar için `data/maps/report.csv` raporu.
   - Boyut, start/finish var mı
   - Switch, tune, teleport, speedup kullanıyor mu
   - Silah gerekiyor mu, "simülatör destekliyor mu?" kararı
4. Desteklenen haritalar `data/maps/processed/*.npz` olarak hızlı yüklenecek biçimde kaydedilecek.
5. **Otomatik zorluk tahmini.** Her harita için şu ölçüler hesaplanacak:
   - Yol uzunluğu
   - Koridor darlığı
   - Freeze yoğunluğu
   - Hook gerektiren yükselişlerin ve uzun boşlukların sayısı

   Bunlardan bir zorluk puanı çıkarılıp haritalar kolaydan zora sıralanacak.
   - `maps.csv`'de kategorisi yazılı haritalar bu puanı ayarlamak için kullanılacak.
   - Faz 10'dan sonra ajanın kendi başarı oranı da zorluk ölçüsü olarak eklenecek.
   - **[SEN]** Sıralamaya göz atıp bariz yanlışları düzeltirsin.

**Bitti sayılır:** Bütün haritalar okunuyor ve her biri için PNG ile rapor satırı var. Sen birkaç PNG'yi oyundaki haritayla karşılaştırıp onaylıyorsun **[SEN]**.

---

## Faz 3: Demo okuyucu **[AI]** ✅

> **Elenen haritalar:** Simülatör desteği "belirsiz" (13) ve "hayır" (17) olan haritalar kullanılmıyor.
> `data/maps/processed/` yalnızca 223 "evet" haritasını içerir; demoları da yalnızca bunlar için okunur.
> Ham dosyalar silinmedi.
>
> **Sonuç (2026-12-04):** 229 demo hatasız okundu (31'i elenen haritalarda).
> - 229/229 koşu bitirilmiş; yarış süresi dosya adıyla en fazla 0,02 sn farklı. Yaklaşık 9,3 saatlik koşu.
> - Her demoda DDNet ek verisi ve **nişan hedefi (TargetX/Y)** var; Faz 6'da nişan tahmin edilmeyecek.
> - 217 demo Teero'nun, kalanı başka oyuncuların. 11 demo 50 Hz (her tick), gerisi 25 Hz.
> - Faz 6'da dikkat: 92 demoda freeze'e düşülen anlar, 5 demoda yakında başka tee var; 2 demoda silah ateşlenmiş.
> - Dead reckoning (eski karakter verisi) `ts_evolve` ile istemcideki gibi ileri sarılıyor.
> - **Faz 4'te bakılacak:** KoG sunucusu `hook_fire_speed` değerini her mesajda 80 yerine ~79,5–80,4 arası yolluyor.
>   Diğer hareket ayarları varsayılan. Gerçek fiziğin hangisini kullandığı doğrulanacak.
>
> Komutlar: `python tee/tools/parse_demos.py` (özet: `data/demos/parsed.csv`, çizimler: `data/demos/png/`),
> `python tee/tests/test_demos.py`

`.demo` dosyası oyunun sana gönderdiği **anlık görüntüleri (snapshot)** sıkıştırılmış halde saklar. Okuma adımları:
1. Başlık: harita adı, harita CRC'si, demo süresi.
2. Parçalar (chunk): tick numaraları ve sıkıştırılmış snapshot'lar (Huffman + delta).
3. Her snapshot'tan **senin tee'nin** durumu:
   - Konum, hız, hook durumu, hook konumu
   - Yön, nişan açısı, zıplama bitleri
   - DDNet ek bilgileri: freeze durumu, zıplama sayısı vb.
4. Çıktı: `data/demos/parsed/<demo>.npz`, satır başına bir snapshot.
5. Demo, CRC'ye bakılarak doğru `.map` ile eşleştirilir.

**Önemli not:** Sunucu snapshot'ı genelde her tick değil, **her 2 tick'te bir** gönderir (25 Hz). Ayrıca demoda tuş basışların doğrudan yoktur, yalnızca sonuçları vardır. Girdiler Faz 6'da geri çıkarılacak.

**Bitti sayılır:** Bütün demolar okunuyor, tee'nin yolu haritanın üstüne çizilip PNG olarak kaydediliyor.

---

## Faz 4: Simülatörü doğrulama **[AI + SEN]** ✅

> **Sonuç (2026-12-04):** 229 demonun yarış bölümleri tick tick doğrulandı; her birinde oran %99'un üstünde.
>
> | Küme | Eşleşen | Uyumsuz / geçiş |
> |---|---|---|
> | Serbest (freeze yok, başka tee yok) | **%99,998** | 18 / 828.458 |
> | Freeze içeren | %99,539 | 34 / 7.382 |
> | Yakında başka tee (simüle edilmiyor) | %97,187 | 107 / 3.804 |
>
> - **KoG fiziği:** sunucu `hook_fire_speed` değerini sürekli ~79,25–80,74 arasında değiştiriyor ve **fizikte gerçekten
>   kullanıyor**. Bu yok sayılırsa eşleşme ~%96'ya düşüyor. Diğer hareket ayarları varsayılan. Simülatörün fiziğinde
>   hata bulunmadı. **[SEN]** tarafında `/tunes` kontrolüne gerek kalmadı.
> - **Tolerans:** `hook_fire_speed` için ±0,01'lik oynama kabul ediliyor (yaklaşık 130 geçiş buna bağlı; yuvarlama
>   sınırında 1 piksel). Sebebi bilinmiyor.
> - **Simüle edilmeyen mekanik görülen haritalar:** Tuxcana, Kero4QshaR (KoG quad'ları, `sv_kog_qquads_enable`),
>   Rosa, Fuga (crazy shotgun yola yakın), BlackDoods (laser). Faz 2'deki kaba yol bunları kaçırmış.
> - **Bu 5 harita da elendi (kullanıcı kararı).** Güncel küme: **218 harita, 224 demo**.
>   Eleme sonrası: serbest %99,999 (11 / 807.285), freeze %100 (6.697), başka tee yakınında %97,187.
>   Yukarıdaki tablo eleme öncesine aittir.
>
> Komutlar: `python tee/tools/verify_demos.py` (özet: `data/demos/verify.csv`), `python tee/tests/test_verify.py`

Ajanın simülatörde öğrendiği her şeyin oyunda da çalışması için simülatör oyunla **birebir aynı** olmalı.

1. Her demo için, ardışık iki snapshot arasında tuş girdileri aranır (Faz 6'daki yöntemle). Simülatör bu girdilerle bir sonraki snapshot'ı **tam olarak** üretebiliyor mu, buna bakılır.
2. Ölçüt: **eşleşen snapshot oranı**. Hedef: freeze olmayan bölümlerde %99'dan fazla.
3. Eşleşmeyen yerler incelenir. Olası sebepler: eksik tile türü, tune bölgesi, farklı sunucu ayarı. Bunlar düzeltilir.
4. KoG sunucusunun özel fizik ayarı (tuning) kullanıp kullanmadığı burada ortaya çıkar **[SEN: gerekirse sunucuda `/tunes` gibi komutlarla ayarları kontrol edersin]**.

**Bitti sayılır:** Bütün demolarda hedef orana ulaşılması. Bu faz geçilmeden RL eğitimine başlanmaz.

---

## Faz 5: Harita yolu ve ilerleme algoritması **[AI]** ✅

> **Sonuç (2026-12-04):** 218 haritanın hepsinde mesafe alanı, demo yolu, başlangıç noktaları ve PNG var.
> - **Yol takipçisi (`PathTracker`):** demo yolunda her tee'nin yerini hatırlar. 218 koşunun hepsini kopmadan sona
>   kadar izliyor (sonda kalan en fazla 1,9 tile; tek adımda sıçrama medyan 3, en fazla 30 tile). Eğitimde ödül bundan
>   gelecek; yalnız konuma bakan alan, yolun kendi üstünden geçtiği yerlerde belirsiz (en fazla 296 tile sıçrama).
> - **Mesafe alanı (demosuz harita için):** insan koşusuna karşı ölçüldü. Easy'nin 30 haritasından 29'unda koşunun
>   %5'inden azında yanıltıyor (10 tile'dan fazla geri gösteriyor). Zayıf örnekler: Discipline, ChillerDragores10, meew1.
> - **Başlangıç noktaları:** yaklaşık 8 tile arayla, harita başına medyan 306. Zeminde durulan yer çok az olduğu için
>   çoğu demodaki havadaki anlardan (insanın hızı ve zıplama hakkıyla). En büyük boşluk medyan 27, en fazla 140 tile.
> - Henüz elle ara nokta (waypoint) eklenmedi; gerek görülmedi.
>
> Komutlar: `python tee/tools/build_progress.py` (~5 dk; özet `data/maps/progress.csv`,
> çizimler `data/maps/progress_png/`), `python tee/tests/test_progress.py`
> PNG: kırmızı = başta, yeşil = finish'e yakın, şeritler 25 tile, mavi = insan yolu, beyaz nokta = zeminde başlangıç,
> siyah nokta = havada başlangıç; `_dist.png` = yalnız haritadan hesaplanan alan.

**Soru: AI haritadaki yolu nasıl bulacak?**
Ajana yol **söylenmeyecek**. Ajan yolu kendisi bulacak. Bizim yapacağımız tek şey, "bitişe yaklaşıyor muyum?" sorusunu cevaplayan bir **ilerleme ölçüsü** vermek. Bu ölçüyle ajan doğru yönde gittiğinde ödül alır.

Üç katmanlı yaklaşım:

1. **Mesafe alanı (her haritada çalışır):**
   - Finish tile'larından başlayarak haritadaki her hava hücresine "bitişe kaç adım var" değeri hesaplanır (BFS veya Dijkstra).
   - Solid tile'lar geçilmez. Freeze ve death tile'ları geçilmez ya da çok pahalıdır.
   - Tee 28 px büyüklüğünde olduğu için çok dar boşluklar kapalı sayılır.
   - Sonuç: haritanın her noktası için 0–1 arası bir "ilerleme" değeri.
2. **Demo yolu (demosu olan haritalarda, daha doğru):**
   - Mesafe alanı yerçekimini bilmez. Örneğin "önce aşağı inip sonra hook'la yukarı çıkmak" gereken yerlerde yanıltabilir.
   - Demosu olan haritalarda senin gerçek yolun referans alınır: ilerleme = "insan yolunun yüzde kaçındayım".
3. **Kontrol ve düzeltme:**
   - Bir haritada ajan sürekli aynı yerde takılırsa, ilerleme haritası PNG olarak çizilip incelenir.
   - Gerekirse o haritaya elle ara noktalar (waypoint) eklenir **[SEN: istersen haritaya ara nokta işaretlersin]**.

Ek olarak:
- **Başlangıç noktası müfredatı:** Ajan önce yolun sonuna yakın noktalardan başlatılır. Başarılı oldukça başlangıç noktası geriye kayar.
- Başlangıç noktaları, mesafe alanından veya demo yolundan seçilir.

**Bitti sayılır:** Her harita için ilerleme haritası PNG'si var ve gözle mantıklı görünüyor.

---

## Faz 6: Demolardan veri seti **[AI]** ✅

> **Sonuç (2026-12-04):** 224 demonun yarış bölümlerinden tick başına durum + girdi çıkarıldı (33 MB).
>
> | Küme | Demo | Harita | Tick | Süre |
> |---|---|---|---|---|
> | train | 207 | 202 | 1.441.110 | 8,0 saat |
> | val | 11 | 10 | 55.917 | 0,3 saat |
> | test | 6 | 6 | 26.182 | 0,15 saat |
>
> - Yarış tick'lerinin **%99,983'ü** kapsanıyor.
> - **Yeniden oynatma:** kaydedilen girdiler simülatörde oynatıldığında 817.892 demo satırında 0 uyuşmazlık.
>   Bu, koşunun tek parça oynatılması değil: her bölüm bir demo anlık görüntüsünden başlar (yalnız doğrulamanın
>   tutmadığı yerlerde yeni bölüm açılır).
> - **Test haritaları (Easy):** Dandelinux, subdue, VampEz1, MikuEasy, DyrteeZ, ChillerDragores25. Hiçbir verisi eğitime girmez.
> - **Plandan sapma:** gözlem ızgarası diske yazılmadı; saklanan durumdaki konumdan, okurken kesiliyor (`crop_obs`,
>   `TeeBatch.obs` ile aynı sonuç). Izgara boyutu veri seti yeniden üretilmeden değiştirilebilir.
>
> Komutlar: `python tee/tools/build_dataset.py` (~7,5 dk; özet `data/dataset/index.csv`),
> `python tee/tests/test_dataset.py`. Biçim: `tee/dataset.py`.

**Soru: .demo dosyaları nasıl veri setine dönüşecek?**

1. **Girdileri geri çıkarmak:**
   - Snapshot'larda yön, nişan açısı, hook durumu ve zıplama bitleri var.
   - Bunlardan çoğu girdi doğrudan okunur:
     - Yön → sağ/sol tuşu
     - Açı → nişan
     - Hook'un FLYING durumuna geçmesi → hook tuşuna basıldı
     - Zıplama bitleri ve dikey hızdaki sıçrama → zıplama tuşu
   - İki snapshot arasındaki tick'ler için birkaç aday girdi simülatörde denenir ve sonraki snapshot'ı **birebir** üreten seçilir. Simülatör hızlı olduğu için bu arama ucuz.
2. **Örnek üretmek:** Her tick için bir veri satırı:
   - `obs`: tee'nin etrafındaki tile ızgarası (ör. 31×41)
   - `state`: hız, hook durumu, zıplamalar, freeze
   - `action`: yön, zıplama, hook, nişan (ajanın aksiyon formatında)
   - Harita kimliği, tick, ilerleme değeri
3. **Bölmek:** Veri seti **harita bazında** eğitim ve test olarak ayrılır. Test haritalarının hiçbir verisi eğitime girmez.
4. **Kayıt:** `data/dataset/*.npz`, sıkıştırılmış halde. 7,8 GB RAM'e sığması için parça parça yüklenecek.

**Bitti sayılır:** Veri seti oluşmuş ve geri çıkarılan girdilerle simülatörde demonun yeniden oynatılabildiği doğrulanmış.

---

## Faz 7: RL ortamı **[AI]** ✅

> **Sonuç (2026-12-04):** `tee/env.py` (`TeeEnv`, `MapBank`, `Curriculum`). Tek `TeeBatch`, her tee kendi haritasında.
> - **Hız:** 1024 tee ile saniyede ~150 bin karar (ağ hariç, tek çekirdek). 202 harita ~490 MB, yükleme 4 sn.
> - **Aksiyon:** `[yön 3, zıplama 2, hook 2, nişan 32]`, 2 tick. Ölçüm (200 adet 2 sn'lik insan penceresi; her kararda
>   insana en yakın indirgenmiş girdi seçilerek, 1 tile içinde kalan pencere): 2 tick/32 yön %76, 2 tick/64 %75,
>   1 tick/32 %87, 1 tick/64 %94. Nişan sayısından çok karar aralığı belirleyici. İnce hareket yetmezse `repeat=1`.
> - **Gözlem:** 25×31 tile kategorisi + 28 sayılık durum vektörü (bitişe yön, mesafe alanından 8 ve 32 adım).
> - **Plandan sapma:** ilerleme ödülü kalan yolun *en iyi değerindeki* iyileşme (geri gitmek ceza/kazanç değil) ve
>   donukken sayılmaz; freeze'e dalarak ödül toplanamaz.
> - **Bölüm sonu:** finish, ölüm, kurtulunamayan freeze, ceza ışınlanması; 15 sn ilerlemesizlik / 120 sn (kesme).
>   207 insan koşusunda yanlış alarm: stuck 1 koşu, ışınlanma 1 koşu (Discipline), ilerlemesizlik 2 koşu.
> - **Müfredat:** harita başına finish'ten geriye başlangıç seviyesi (başarı: 40 tile ilerlemek), en sonda gerçek
>   start; 16 kolay haritayla başlar, ilerledikçe açılır. Gerçek bir ajanla henüz denenmedi (Faz 9).
>
> Komutlar: `python tee/tests/test_env.py`, `python tee/tools/check_env_rules.py`,
> `python tee/tools/measure_actions.py`

`tee/env.py`: aynı anda çok sayıda paralel tee çalıştıran vektörize ortam.

- **Gözlem:**
  - Tile kategori ızgarası (one-hot); Faz 9'da 25×31'den 25×47'ye genişletildi
  - Durum vektörü: hız, hook durumu ve konumu, zıplama hakları, yere basma, freeze
  - Bitişe doğru yön veya ilerleme değeri
- **Aksiyon:**
  - Yön: sol/dur/sağ
  - Zıplama: 0/1
  - Hook: 0/1
  - Nişan: 32 veya 64 yönden biri
  - Ajan her kararını 2 tick boyunca uygular. Bu, karar sayısını yarıya indirir; gerekirse 1 tick'e düşürülür.
- **Ödül:**
  - İlerleme artışı (Faz 5)
  - Finish'e ulaşma: büyük bonus
  - Ölüm veya kurtulunamayan freeze: ceza ve bölümün bitmesi
  - Her tick küçük bir zaman cezası
- **Bölüm sonu:** finish, ölüm, kurtulunamayan freeze veya süre aşımı.
  - Freeze'e değmek bölümü **hemen bitirmemeli**: bazı yerlerde freeze'in içinden uçup unfreeze'e düşmek gerekiyor
    (218 koşunun 85'inde donup yine de bitirme var). Bölüm, tee donuk halde durunca ya da birkaç saniye içinde
    çözülmezse biter.
- **Müfredat:** Faz 5'teki başlangıç noktası müfredatı ve haritaların kolaydan zora sıralanması.

---

## Faz 8: Taklit öğrenme **[AI]** ✅

> **Sonuç (2026-12-04):** `runs/bc/main/best.pt` (~263 bin parametre, 1,43 milyon örnek, 12 tur, ~45 dk).
> En iyi doğrulama kaybı 2,44 (7. turdan sonra düzleşti). Yön %82, nişan ±1 adımda %84. En zayıf: hook'a basma anı.
>
> Simülatörde (sıcaklık 0,7; her haritada start + 8 ara nokta):
>
> | Küme | Medyan ilerleme | 40+ tile | 100+ tile | Rastgele oyuncu medyanı |
> |---|---|---|---|---|
> | val (10 görülmemiş harita) | 52 tile | %58 | %28 | 1,8 tile |
> | train (30 kolay harita) | 66 tile | %66 | %33 | 4,3 tile |
>
> Gerçek start'tan hiçbir haritayı bitiremiyor (en iyisi yolun %23'ü); bitirdikleri finish'e yakın başlangıçlar.
> Bölümlerin çoğu freeze'de kalarak bitiyor. Beklenen buydu: asıl eğitim Faz 9.
>
> Komutlar: `python tee/bc.py`, `python tee/tools/evaluate.py runs/bc/main/best.pt`, `python tee/tests/test_bc.py`
>
> İzleme: `python tee/tools/player.py --open` (tarayıcıda ajan, harita ve başlangıç konumu seçilir).

- Faz 6'daki veri setiyle ajan, **senin hareketlerini taklit etmeyi** öğrenir (behavior cloning).
- Amaç mükemmel oynamak değil, RL'ye "insan gibi hareket etmeyi bilen" bir başlangıç noktası vermek.
- Küçük CNN + MLP modeli kullanılacak. CPU'da birkaç saatte eğitilir.

---

## Faz 9: PPO eğitimi **[AI + SEN]** 🔄

> **Deneme (2026-12-04, 40 dk, 8,1 milyon karar):** `tee/ppo.py`, taklit modelinden başlar. Ortalama ~3.500 karar/sn
> (10 saatte yaklaşık 120–150 milyon karar beklenir).
>
> | Ölçüm (sabit başlangıçlar) | 0 | 3M | 6M |
> |---|---|---|---|
> | val (görülmemiş), ortalama ilerleme [tile] | 71 | 116 | 118 |
> | val, medyan | 49 | 71 | 65 |
> | eğitim (kolay 30), ortalama | 92 | 253 | 236 |
> | eğitim, bitirilen başlangıç | 12/150 | 25/150 | 24/150 |
>
> Greeny'yi (eğitim haritası) gerçek spawn'dan bitiriyor: 40 denemede 7 (taklit modeli 0).
> 3M–6M arasında ölçümler yükselmedi; iki nokta karar için az, uzun eğitimde izlenecek.

> Denemeden sonra: görüş 25×47'ye genişletildi, PPO'ya aynalama eklendi, müfredat hızlandırıldı. Uzun eğitim
> `runs/ppo/wide/` altında (2026-12-04'te başlatıldı).

- Çalıştırma: `python tee/ppo.py --name wide --hours 10` (kaldığı yerden devam eder, Ctrl+C ile kaydedip durur).
- Checkpoint'ler `runs/ppo/<deney>/`: `last.pt`, `best.pt`, 25 milyonda bir `snap_*.pt`.
- İzleme: TensorBoard yerine `runs/ppo/<deney>/report.html` (+ `log.csv`, `eval.csv`).

---

## Faz 10: Değerlendirme ve izleme **[AI + SEN]**

- `tee/tools/watch.py`: ajanın bir haritadaki koşusunu video veya animasyon olarak gösterir. Ajanın nasıl oynadığını kendi gözünle görebilirsin.
- Görülmemiş test haritalarında şu ölçülür:
  - Bitirme oranı
  - Bitirme süresi (senin sürenle karşılaştırmalı)
  - Ajanın en çok nerede freeze'e düştüğü
- **Easy hedefi:** Görülmemiş Easy haritaların büyük çoğunluğunu bitirmek.

## Faz 11: Zorluğu artırma **[AI + SEN]**
- Main ve Hard haritalar eğitime eklenir.
- Gerekirse daha büyük model, daha ince nişan ve 1 tick'lik karar kullanılır.
- Bu aşamada Main ve Hard demoları da çok değerli olacak.

## Faz 12: DDNet'e bağlama **[AI + SEN]**
- Ajan, kendi bilgisayarındaki **yerel DDNet sunucusunda** gerçek oyunda oynatılır. Ajanın kararları sunucuya oyuncu girdisi olarak gönderilir.
- Yardım modu: insan oyuncuya zor bir bölümde yol veya hareket önerisi gösterilir.
- **Kural:** KoG veya herhangi bir açık sunucuya bot bağlanmaz. Gerekirse KoG yönetiminden izin alınır.

---

## Klasör yapısı
```
PLAN.md                 bu dosya
tee/                    kod
  sim/teesim.cpp        C++ simülatör
  teesim.py             Python arayüzü
  verify.py             demo doğrulama (girdi arama)
  build.py              derleme (g++)
  tests/                testler
data/
  maps/raw/             [SEN] .map dosyaları (hepsi tek klasörde)
  demos/raw/            [SEN] .demo dosyaları
  maps.csv              [SEN] harita listesi
  maps/processed/       [AI] işlenmiş haritalar
  demos/parsed/         [AI] okunmuş demolar
  dataset/              [AI] eğitim verisi
runs/                   eğitim çıktıları
ext/ddnet/              DDNet kaynak kodu (referans, yalnızca okunur)
```
