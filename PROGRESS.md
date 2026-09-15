# RailNet — İlerleme Durumu (2026-09-15)

Bu dosya, uzun bir oturumda yapılan işlerin ve kalan önceliklerin kaydıdır.
Yeni bir oturum/loop firing başlıyorsa **önce bu dosyayı oku**, sonra "Sıradaki adımlar"dan devam et.

## Bu oturumda ne değişti (hepsi `main`'e merge edildi, commit hash'leriyle)

### Yazılım — bilimsel iddiayı ilgilendiren, kritik düzeltmeler
- **KV-cache hiç çalışmıyordu** (`37f7e09` zaten depoda vardı ama `main`'e hiç merge edilmemişti — bu oturumda merge edildi). Her üretilen token sadece kendine bakıyordu, prompt'u görmüyordu.
- **Gerçek Gemma3 1B'de yeniden doğrulama yapıldı** (`--backend numpy --skip-compile --lean`): 182/182 tensör, 262.144/262.144 logit biti, 26/26 katman birebir, greedy generation rail==dense. `results/gemma_repro.json`, tarih: 2026-09-14.
  - **ÖNEMLİ NÜANS:** Bu kanıt sadece `--backend numpy` (float64) için geçerli. Varsayılan üretim kernel'i (`auto` = C++ SIMD float32) 42 bit farkla ayrı, KANITLANMAMIŞ bir yol.
- **INT8 derleyicisinde sessiz yanlış-ağırlık bug'ı** düzeltildi (`434a4b3`) — `exact=True` artık gerçekten kontrol ediyor.
- **`compiler.py`'de NameError** düzeltildi (`1983d08`).
- **README** gerçek duruma göre güncellendi (`17c0c55`) — test sayısı 229→366(→432 şimdi), backend uyarısı eklendi.

### Donanım (RTL) — 6 gerçek bug, hepsi eski koda karşı doğrulanmış testlerle
1. `Fp32ToBf16` Inf/NaN'ı büyük sonlu sayıya bozuyordu — düzeltildi
2. FP32 toplayıcı (`PipelinedFp32Adder`, `CombFp32Adder`) hiç yuvarlama yapmıyordu (sistematik 1 ULP hata), hizalama kaydırması sticky bit kaybediyordu, çıkarmada borrow eksikti, üstel taşma satürasyonu yoktu — hepsi düzeltildi (`da4d9d9`)
3. CDC AXI-Lite köprüsü: W, AW'den önce gelirse host tarafında veri kayboluyordu, core tarafında livelock oluyordu — düzeltildi (`0643e45`)
4. FP32 çarpıcıda Inf/NaN yoktu, `0×Inf` sessizce `0.0` oluyordu — düzeltildi (`b7ea31b`)
5. `StageBBf16.busy`, pipeline tam boşalmadan düşüyordu (art arda reduction'larda veri bozulması riski) — düzeltildi (`d66d034`)
6. Route table + codebook + rail programlama için bank-çakışması interlock'u eklendi (`75eccbe`, `ceeff85`) — compute akışı sürerken host'un aynı banka yazmasını engelliyor

### Donanım — gerçek sky130 P&R kanıtı (yeni)
- Flip-flop tabanlı rota tablosu 9,4× alan yaratıyordu, 4-tile hiç yerleşemiyordu (GRT-0119 routing congestion)
- **Çözüm: gerçek `sky130_sram_1kbyte_1rw1r_8x1024_8` SRAM macro'larına bağlandı** (`360d39a`)
- Bu oturumda: gerçek sky130 PDK + doğru OpenLane image (`ghcr.io/the-openroad-project/openlane:ff5509f6...`) ile **1-tile için P&R** çalıştırıldı. **DÜZELTME (önceki not yanlıştı — "LVS'e ulaştı" ifadesi başarı gibi okunuyordu, değildi):**
  - **Doğrulanan (dar iddia):** TritonRoute (asıl global+detailed router) **0 violation** ile routing'i tamamladı — eski flip-flop route table'ın tıkandığı GRT-0119 congestion hatası SRAM macro ile **oluşmuyor**. Asıl hipotez (congestion sebebi flip-flop tabanlı route table'dı) bu ölçüde doğrulandı.
  - **Doğrulanmayan / hâlâ bozuk:** Tam sign-off temiz DEĞİL. Magic DRC **708.145 violation** raporladı (çoğunluğu SRAM macro'nun iç katmanlarında — muhtemelen Magic'in makroyu black-box olarak görmemesi, kök neden bulunmadı). LVS **3.831 hata** ile **"Netlists do not match"** verdi (pin/device/net sayısı uyuşmuyor, kök neden bulunmadı). Her iki run da (`run3`, `run4`) DRC adımında Docker OOM/çökme yüzünden anormal bitti, temiz bir "flow succeeded" çıkışı yok.
  - Detay ve kanıt: `results/sky130_sram_1tile_pnr.json`, `scripts/verify_all_claims.py` içinde **CLM-17**.
- 4-tile SRAM macro tasarımı hazır (`hardware/asic/openlane/railnet_top_4tile_sram/` scratchpad'de), henüz P&R hiç denenmedi (Docker kesintileri yüzünden).

### Yeni: SuperRail deneysel dalı `main`'e eklendi (kaynak kodu, artifact'lar hariç)
- Ayrı, doğrulanmamış bir sıkıştırma araştırma dalı — ana RailNet mimarisiyle karıştırılmamalı

### Test durumu (2026-09-15 itibarıyla, `main` üzerinde)
```
python -m pytest tests/ hardware/rtl/ -q
```
**432/432 test geçiyor** (366 unit/exactness/hardware + ~44 RTL + ekler). Sıfır hata.

## Devam eden araştırma (tamamlanmadı, düşük öncelik)
- **Evrensel/kanonik BF16 ray tabanı fikri**: tek bir tensörden öğrenilmiş 96 ray, BAŞKA tensörlerde %99,1-100 kapsama gösterdi (güçlü, ama sadece Gemma3 1B içinde test edildi). Tüm modelin havuzlanmış (6790 benzersiz değer, 697M ağırlık) veri setinde TAM coordinate-descent optimizasyonu denendi (150 iterasyon, 55 dakika sürdü) — **beklenenin aksine sadece %56,7 kapsama verdi**, tek-tensör-yeniden-kullanma yönteminden daha kötü. Bu, henüz çözülmemiş bir optimizasyon sorunu (muhtemelen yerel optimum). **Uygulanmadı, kod değişikliği yapılmadı.**

## Şu anki Docker/P&R durumu
- Docker Desktop çalışıyor (`docker info` OK) ama **D: sürücüsü hâlâ Docker Desktop ile paylaşılmıyor** — `docker run -v "D:/...:/test"` mount'u süresiz asılı kalıyor (bu oturumda tekrar doğrulandı, aynı eski sorun). C: altındaki scratchpad üzerinden çalışmaya devam ediliyor.
- 1-tile P&R kanıtlandı (yukarıda, CLM-17 ile düzeltilmiş haliyle), 4-tile hâlâ hiç denenmedi.

## Bu turda tamamlananlar (2026-09-15, aynı oturumun devamı)
1. ✅ **CLM-05/CLM-17 karışıklığı düzeltildi** — CLM-05 ayrı bir ECP5 sorunu, dokunulmadı. Yeni **CLM-17** eklendi: sky130 1-tile SRAM macro sonucunu dar ve dürüst şekilde kaydediyor (routing congestion düzeldi, DRC/LVS düzelmedi). `results/sky130_sram_1tile_pnr.json` yazıldı.
2. ✅ **432/432 test yeniden doğrulandı** (`--junit-xml` ile, çünkü `-q`'nun kendi özet satırı bu ortamda görünmüyor — test başarısızlığı değil, raporlama tuhaflığı, not edildi).
3. ✅ **`railnet` CLI uçtan uca yeniden doğrulandı** gerçek Gemma3 1B ile (`inspect`/`verify`/`generate` çalıştı, ek olarak tek-tensör `compile` de denendi — bkz. not aşağıda).
4. ✅ **README "sunum kalitesi"**: Problem bölümü + Mermaid diyagramı eklendi, test sayısı 432'ye güncellendi, CLM-17 bulgusu (hem pozitif hem negatif yönüyle) eklendi, dosya sonundaki iki hatalı `"# RailNet"` satırı silindi (gerçek bir dosya bozulması bug'ıydı), yeni "Benchmarks & Claim Verification" bölümü eklendi.
5. ✅ **58 eski `F:\Projects\...` / `file:///f:/...` linki** 5 dosyada `D:`'ye düzeltildi (aynı sürücü-taşıma sorunu CLI'ı da bozmuştu).
6. ✅ **`docs/LOOP_LOG.md`** ve **`docs/PROJECT_REALITY_AUDIT.md`** bu turun bulgularıyla güncellendi (var olan, önceki oturumdan kalma disiplinli formatları korunarak).
7. ✅ **8 birleştirilmiş branch silindi** (`fix/*`, `chore/*`, `hardware/sram-macro-route-table`) — hepsi `main`'in ancestor'ı olduğu doğrulandıktan sonra. Commit'ler `main` içinde duruyor, kayıp yok.
8. Tüm bu değişiklikler tek commit'te: `a01da8e`.

## Sıradaki adımlar (öncelik sırasıyla, güncel)
1. **`main` şu anda `origin/main`'in 19 commit ilerisinde ve hiç push edilmedi.** Kullanıcıya sorulmadan push YAPILMADI (yetki her zaman push için ayrıca istenir). Kullanıcı push isterse yapılabilir.
2. **DRC/LVS kök nedenini araştır** (CLM-17) — Magic'in SRAM macro'yu black-box görüp görmediğini kontrol et (`DRC_EXCLUDE_CELL_LIST` veya benzeri OpenLane ayarı), LVS'teki pin-isim uyuşmazlığının kaynağını bul. Bu, 4-tile denemeden önceki en değerli sonraki adım.
3. **D: sürücüsünü Docker Desktop'ta paylaş** (Settings → Resources → File Sharing) — bu olmadan 4-tile P&R ve DRC/LVS debug turu C: scratchpad'e sıkışıp kalıyor.
4. ✅ Tek-tensör `railnet compile` (96 ray, 4 terim, tam exact) ölçüldü: 256×1152 tensör için **31m16s**. `verdict=PASS`, `manifest.json` doğru yazıldı — CLI derleme yolu gerçekten uçtan uca çalışıyor, sadece README'nin zaten söylediği gibi yavaş. Sayı README'ye eklendi.

## Dürüstçe hâlâ kanıtlanmamış / eksik olanlar
- Gerçek fiziksel donanım (FPGA kartı, ASIC tapeout) — hiç yok, bilinçli olarak
- **1-tile sky130 DRC/LVS temiz değil** — Magic DRC 708K violation, LVS 3.831 hata ("netlists do not match"), kök neden araştırılmadı (bkz. CLM-17)
- 4-tile P&R sonucu — hiç denenmedi
- Multi-chip ölçekleme (32B/64B/128B) — mimari hedef, ölçülmedi
- Route-table depolama sıkıştırması — yok (~1,23× dense, kabul edilmiş sınırlama)
- Varsayılan üretim kernel'inin (`auto`/C++ SIMD) tam exactness'i — kanıtlanmadı, sadece `--backend numpy` kanıtlı
- FP16/FP32 dtype desteği — derleyici `NotImplementedError` fırlatıyor, hiç implement edilmedi
