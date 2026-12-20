# RailNet — İlerleme Durumu (2026-12-20)

Bu dosya, uzun bir oturumda yapılan işlerin ve kalan önceliklerin kaydıdır.
Yeni bir oturum/loop firing başlıyorsa **önce bu dosyayı oku**, sonra "Sıradaki adımlar"dan devam et.

## YENİ (2026-12-20): depo yeni adrese taşındı, klasörler düzenlendi, yeni README — PUSH EDİLMEDİ

- **Adres:** depo `https://github.com/ammqr2011/RailNet`'e taşındı (makale, yanıt, `pyproject.toml`, `CITATION.cff`
  güncel; makale hâlâ 6 sayfa). **Kullanıcı isteği: bu değişiklikler push edilmez** (yerel commit'ler; kullanıcı
  projeyi kendi SSD'sine alıyor). Push/main ileri sarma ancak kullanıcı yeniden isterse.
- **Yeni düzen:** kök yalnız paket, donanım, araştırma, sonuçlar, testler ve topluluk dosyaları. Proje kayıtları
  (`HANDOFF`, `PROGRESS`, `ROADMAP`, `MASTER_ACTION_PLAN`, `Checklist`, `HARDENING_DETAILED`) → `docs/project/`;
  `ARCHITECTURE.md`, `SPEC.md` → `docs/`; Eylül raporları ve eski README → `docs/archive/` (arşiv notlu);
  `SuperRail/` → `legacy/SuperRail/`; makalenin önceki sürümleri → `paper/earlier/` (`../references.bib`; PDF'ler
  derlendikleri gibi). Koddaki ve belgelerdeki yollar güncellendi; `docs/README.md` belge dizini.
- **Yeni `README.md`** (tablolarla): yöntem, kanıt katmanları, katmana göre sonuçlar, 11 model kampanyası, FPGA ve
  sky130 uygulaması, tam adım RTL koşuları, projeksiyon, iddia edilmeyenler, depo düzeni, başlangıç, yeniden üretim,
  atıf. Her sayı makaleden veya `results/`'tan (ör. HF en düşük kosinüs Qwen2.5-1.5B 0,9990).

## YENİ (2026-12-19): SCIBT 2027 kamera-hazır makale + hakemlere yanıt (34 not), yeni ölçümler

- **Kabul mektubu:** SCIBT 2027, Paper ID 243, koşullu kabul; kamera-hazır + kayıt + ödeme son tarihi **21 Aralık
  2026**; IEEE PDF eXpress (Conference ID 71700X) doğrulaması ve CMT yüklemesi kullanıcının adımları.
- **`paper/railnet_ieee_v3.tex/.pdf`** (**6 sayfa** — 2026-12-20'de kullanıcı isteğiyle 8'den indirildi, ek sayfa ücreti yok; 8 sayfalık biçim `railnet_ieee_v3_8pages` olarak yalnız başvuru için; US Letter — SCIBT'nin kenar boşlukları Letter şablonununki; yer imi/köprü yok; fontlar gömülü) ve **`paper/response_to_reviewers.tex/.pdf`**
  (34 notun hepsi, hakem metni aynen alıntılanmış, her birine bölüm/tablo). Yeni tablolar: kanıt katmanları,
  her karşılaştırmanın referans aritmetiği (CR/BI/BA), tensör sınıfına göre rota terimleri, RTL tam adım koşuları,
  yeniden oynatılabilir iz, duyarlılık tablosu.
- **Yeni ölçümler (ÖLÇÜLDÜ):** sınıfa göre 1/2/3 terim (Gemma 3 terim %0,13–1,27, LM head %2,38), en yoğun rail
  1.446 terim → 43 bit; token başına ağırlık trafiği dense BF16'nın 0,714×'i (codebook+rail 0,02 bit/ağırlık);
  Tablo V'in 3 kalan çıktısı kesin rasyonel aritmetikle açıklandı (aktivasyon dönüşümü BF16 sınırını ~1e-9 ile
  geçiriyor); 6 checkpoint'te hiç ±0, altnormal, NaN, Inf yok (en geniş 36 ikili basamak); Qwen2.5-0.5B 6 konumlu
  iz: kart/host token ve sertifika her konumda aynı, katman farkı ≤1,2e-6 göreli.
- **Projeksiyon (MODELLENDİ):** model 12 karo RTL adımını 100,41 M / 100,49 M (−%0,08) tuttu; 12 karo 0,50–0,63
  token/s (SİMÜLE çevrim × P&R saat). 1.787 token/s ağırlıklar yongada (11,39 Gbit, 5–7 nm'de ~400–510 mm² SRAM)
  varsayımıyla; akışla 2,56 TB/s gerekir; bant %75/50/25 → 1.342/896/448; bağlam 4.096 → 1.306; 250/500 MHz →
  448/896; tek sonuç sözcüğüyle 938; aynı belleğe dense BF16 324'e karşı 453.
- **İki ortak istek açıkça kapatıldı (kullanıcı denetimi sonrası):** (1) Projeksiyon denklemlerle (Denk. 6–9:
  T = max(C/f, (W·b̄/8 + M_KV)/B_mem); C_pass, C_LU, M_KV açık formüller) ve 12 karo 50 MHz → 4.096 karo 1 GHz
  dört adımlı merdiven (0,50 → 9,95 → 11,9 → 1.787 token/s); bellek (yerel SRAM 5,8 TB/s, akışla 2,59 TB/s), KV
  (256/4.096/32.768 anahtarda 20,5/84,9/437 MB/token, 37/111/231 GB/s), ara bağlantı (R ≥ 3,5 koşulu), güç
  (~40–69 W, MODELLENDİ). (2) Aritmetik: iki yuvarlama noktası (ikisi de en yakına, eşitlikte çifte), dönüşüm
  sınırı (kırpmada 2^e), aşama aşama NaN/Inf/−0/altnormal haritası, |S_j| < 2^112 → float32 taşma/altnormal yok.
- **Kod düzeltmesi:** `block_fixed` yalnız derin altnormallerden oluşan vektörü (en büyük < 2^-1044, ölçek float64'te
  sıfıra düşüyordu) sessizce yanlış dönüştürüyordu; artık açık hata, yeni test (`test_block_fixed_special_activations`).
- **6 sayfaya indirme (2026-12-20):** iki ortak istek ve 34 notun hepsi korundu (denklemler 6–9, dört adımlı
  merdiven, bellek/KV/ara bağlantı/güç, yuvarlama ve özel değer haritası, iz, fuzz tablosu). Derleme tablosu ve RTL
  koşuları metne alındı, ilgili çalışmalar ve açıklamalar sıkıştırıldı, Tablo VIII satırları birleştirildi, 13 eski
  kaynak çıkarıldı (27 kaynak). Denetim: 6 sayfa, Letter, fontlar gömülü, yer imi/köprü yok, kenar boşlukları
  sol 0,67 / sağ 0,65 / alt 1,02 in (sayfa 5'te bir denklem alt simgesi 0,99). Hakem yanıtı yeni numaralara göre.
- Kalan: kullanıcı PDF eXpress + CMT + kayıt/ödeme (21 Ara).

## YENİ (2026-12-10, /loop): iki terimli codebook RTL'de, sky130 gerçek hücre gücü, 44 bit P&R

- **İki terimli codebook kaydı + yan tablo (CLM-120, SİMÜLE; çalışma ÖLÇÜLDÜ):** codebook kelimesi 30 → 20 bit;
  üç terimli rotaların üçüncü terimi yan tabloda, yalnız gerektiğinde okunuyor. Sürücü üç terimli rotaları iki
  blokta yazıyor (kısa kodlu en sık 2^10 içindekiler başta, kalanı sonda), kod çözücü sınırları programlama
  yazmalarından kendisi öğreniyor. İlk tasarım ("hepsi sonda") 128 raillik enerji politikası derlemelerinde
  ağırlık akışına 0,26–0,42 bit/ağırlık (en kötü 1,0) ekliyordu; iki blok **2.533 tensörün hepsinde 0,000**.
  4.096 girişlik yan tablo tüm tensörlere yetiyor (en çok 2.690 üç terimli rota); tile başına 245.760 → 204.800
  codebook biti (−%17). Kod çözücü testleri 7, sürücü+kart RTL testleri 6 geçti (gerçek Gemma dilimi dahil).
  ECP5'te (4096 yan tablo): tohum 1'de 59 → **55 EBR**, +641 LUT4, 90,96 MHz.
- **44 bit kart aynı RTL'de 48'e karşı P&R (YERLEŞTİRİLDİ):** 16.310 / 16.917 LUT4 (−%3,6), 8.147 / 8.403 DFF
  (−%3,0), 59 EBR ikisinde de, çekirdek 86,2–87,7 / 84,9–89,7 MHz.
- **sky130 ile gerçek hücre gücü (CLM-121, kullanıcı onayıyla araçlar kuruldu):** micromamba + OpenROAD/OpenSTA +
  sky130_fd_sc_hd liberty. Tasarımlar sky130 hücrelerine eşlendi, gerçek Gemma akışlarıyla liberty fonksiyonlarından
  simüle edildi (0 uyumsuzluk), güç OpenSTA'dan. **Aritmetik (pJ/ağırlık):** yoğun BF16 10,3–10,6, kesin yoğun
  18,0–18,3, **RailNet 9,2 (q_proj) / 6,1 (down_proj)** → 0,87× / 0,59× BF16. **Sayaçlarla** (flip-flop yazmaç
  dosyası, 32 sıcak rail): enerji politikasında q_proj 21,8 (0,95× kesin, 1,78× BF16), down_proj 18,8 (0,80×,
  1,57×). Bellek RailNet'in üçte ikisi: terim başına okuma 3,1 + yazma saati 2,1 pJ, toplama 2,7 pJ. Flip-flop
  46,5 fJ/saat, 24,4 fJ/veri; mandal 33,0 fJ. **Bit grubu saat kapılama işe yaramadı** (ölçüldü: bir yazma 4 grubun
  3,1'ini değiştiriyor; RailNet −%1, yoğun yazmaçlar −%8).
- **Bölünmüş sayaç (CLM-122, SİMÜLE, sky130):** her railin alt 32 biti her terimde okunup yazılıyor, üst 12 bit
  yalnız alt toplama taşınca/borç alınca (q_proj terimlerinin %13,3'ü, down_proj'un %5,1'i); aynı toplam bit bit
  (tüm netlistler 0 fark). Ağırlık başına q_proj 21,6 → 19,0 pJ, down_proj 18,6 → 16,0 (−%12 / −%14); **mandal
  dosyalarıyla 18,0 / 15,1 → kesin yoğun MAC'in 0,78 / 0,65'i, BF16'nın 1,46 / 1,26 katı (tüm sayaçlar dahil)**.
  Mandal tek başına −%6. Kalan en büyük kalem okuma (terim başına 2,3–2,6 pJ). OpenRAM SRAM makrosu fiyatlanamadı
  (open_pdks paketinde makro kütüphanesi yok). **RTL'de de var:** `StageALaneBatched(split_low)` /
  kart `acc_split=32` — üst kısım taşmada okunup bir aşama sonra yazılıyor, ileri besleme bir derinlikte; şerit
  testleri 11 (ileri besleme kaldırılınca 5'i düşüyor), kart testleri 4 (gerçek Gemma dilimi dahil) geçti.
- **İki terimli kart P&R'ı (4096 yan tablo, YERLEŞTİRİLDİ):** 55 EBR (59'a karşı), 16.951 LUT4 (+641), 8.221 DFF,
  82,95 / 90,96 / 91,32 MHz, hepsi zamanlamayı tuttu.
- Testler: donanım 60, birim 1.170 geçti → main ileri sarıldı.
- Disk dolmuştu: yeniden kurulabilen plan önbelleği (18 GB) temizlendi.
- Sıradaki: Qwen2.5-0.5B tam modeli iki terimli kartta (Verilator, koşuyor); bölünmüş sayacı RTL'de (ASIC yolu)
  ve okuma portunu ucuzlatmak; sunum/panoya sky130 sonuçları.

## YENİ (2026-12-09, /loop): sayaç genişliği, Qwen3 kartta, enerji iyileştirmeleri

- **44 bit sayaç 11 modelin hepsine yetiyor (CLM-118, ÖLÇÜLDÜ):** 2.125 tensörün (18,35 G parametre, LM head'ler dahil)
  her satır/şerit/railinde terim sayısı n sayıldı → 32 + ⌈log2 n⌉: modeller 41–44 bit, en genişi Gemma 3 4B ve Mistral
  7B down_proj (2.091 / 2.990 terim); RTL 48 kuruyor. 128 rail daha geniş istemiyor. Derleyici artık her tensöre
  `acc_bits`, manifeste `acc_bits_max` yazıyor (`railnet/compiler/acc_width.py`, testli).
- **44 bitte enerji (SİMÜLE/MODELLENDİ):** sayaç + 32 sıcak rail ile ağırlık başına %6–7 az: down_proj 256 rail 0,71×
  kesin MAC / 1,28× BF16; q_proj 128 rail 0,85× / 1,48×. İki terimli codebook kaydı (30 → 21 bit) ile token başına
  (Mistral 7B): DDR B=1 0,72×, HBM B=1 0,78–0,80×, yonga içi B=1 0,99–1,17× (önce 1,10–1,32×) BF16.
- **Qwen3-0.6B kart RTL'inde tümüyle kesin (CLM-111)**; **Qwen iki birim tam model: bellek engeli** (dışa aktarım 13,8 GB).
- **Kart sayaç genişliğini bildiriyor, sürücü denetliyor; en iyi yapılandırma varsayılan (CLM-119, SİMÜLE):** kartlar
  varsayılan 44 bit sayaçla kuruluyor (`CARD_ACC_W`), genişlik yetenek kaydında (0xA8 [20:26]; eski kart = 48); sürücü
  her katmanı yüklerken gereken genişliği rotalardan sayıp fazlasını reddediyor. 44 bitlik kartlar gerçek Gemma 3 1B
  dilimlerinde bit bit kesin (donanım testleri 31/31). `railnet compile` artık varsayılan `--rails-policy energy`:
  kartta daha az enerji, yarı uzunlukta B aşaması, yarı sayaç belleği; CPU'da hız aynı (SmolLM2-135M ~8 tok/s).
  Birim testler 1.160 geçti. Gerçek Gemma testleri LFS işaretçisi yerine derlemenin kaynak checkpoint'ini okuyor.
- Sıradaki: iki terimli codebook kaydını ve sıcak rail dosyasını RTL'de denemek; 44 bitlik kartın ECP5 P&R'ı.

## YENİ (2026-12-08, /loop, ikinci yarı): kapı düzeyinde enerji A/B'si + kampanya veri panosu

- **"Toplama arttı, kazanç ne?" kapı düzeyinde cevaplandı (CLM-112; kapı sayısı ÖLÇÜLDÜ, anahtarlama SİMÜLE,
  enerji MODELLENDİ).** `research/gate_level_energy_ab.py`: dört veri yolu RTL genişliklerinde Amaranth'ta yazılıp
  Yosys ile CMOS kapılarına (`abc -g cmos3`) sentezlendi, Gemma 3 1B katman 0'ın gerçek ağırlık, rota ve
  aktivasyonlarıyla kapı kapı koşuldu (q_proj K=1.152, down_proj K=6.912; 24 satır × 4 token; 3,06 M işlem, her
  netlist referansla 0 fark). Transistör: BF16 MAC 15.914, aynı kesinlikte yoğun MAC 21.076, **Aşama A terimi 3.084**,
  Aşama B raili 38.032. **Ağırlık başına aritmetik enerji: RailNet / kesin yoğun MAC 0,63 (kısa satır) – 0,41 (uzun);
  / BF16 MAC 1,03 – 0,69.** Model izdüşümü (MODELLENDİ): kesin MAC'e göre 0,87× (SmolLM2-135M) … 0,38× (Llama 70B);
  BF16'ya göre başabaş ~1B (135M'de 1,45×, Gemma 3 1B 0,97×, Mistral 7B 0,70×).
- **Rail sayısı düzeltmesi:** bir Aşama B raili 7–8 Aşama A terimi kadar enerji → enerjice en iyi rail kısa satırda
  128, uzun satırda **256** (1024 uzun satırda %24 daha pahalı). Rail deneyinin "30B'de 1024" okuması yalnız toplama
  sayısı için doğruydu; sunum sayfaları (TR/EN Sorular) düzeltildi ve yeniden yayımlandı.
- **Sayılmayan (açık soru):** Aşama A her terimde sayaç SRAM'inde 48 bit oku-yaz (~1,9 × 96 bit/ağırlık/token);
  şerit grubu başına 36.864 bit sayaç (6T'de 221 k transistör, yoğun MAC'in 10 katı). PDK'lı güç analizi hâlâ
  araç kurulumunu bekliyor.
- **Enerjiye göre rail seçimi (CLM-113):** `railnet compile --rails-policy energy` — satırı 3.000 girdiden kısa
  tensörler 128 railden başlıyor. 3 modelin 63 gerçek tensörü 128 railde kayıpsız (ÖLÇÜLDÜ), 62'sinde 128 daha ucuz
  (MODELLENDİ; K* medyan 3.175). **SmolLM2-135M tümüyle 128 railde: 211/211 PASS, uçtan uca bit bit kesin** (134,5 M
  ağırlık 0 bit hata, logitler 0, açgözlü ve sohbetler aynı); enerji kesin MAC'e göre 0,86 → 0,65, BF16'ya göre
  1,43 → 1,09; sayaç belleği yarıya iniyor, terim/ağırlık 1,85 → 2,13. Kart değişikliği gerekmiyor (n_rails katman
  başına).
- **Sayaç belleği dahil enerji (CLM-114) — önemli düzeltme:** A aşamasının rail sayaçları standart hücreli yazmaç
  dosyası olarak kuruldu (okuma portu tek-sıcak VE-VEYA 100.362 transistör; çözücü; flip-floplar sabit), gerçek terim
  akışlarıyla kapı kapı benzetildi. Terim + sayacı ~3.650 birim = toplayıcının 1,6 katı; sayaçlar enerjinin %51–60'ı.
  **Ağırlık başına RailNet / kesin yoğun MAC: q_proj 1,12 (256 rail) / 1,00 (128), down_proj 0,89 / 0,95; BF16 MAC'e
  göre 1,6–2,0.** Aritmetik kazanç sayaçlarda geri veriliyor; sunum sayfaları buna göre düzeltildi. Sayılmayan (RailNet
  lehine): ağırlık belleği trafiği (11,39 / 16 bit). Kaldıraç (ölçülen sayım): satırın terimlerini raile göre gruplamak
  sayaç erişimini 8,4× (q_proj) – 43× (down_proj) azaltır; bedeli aktivasyonların satır sırasıyla okunması (ölçülecek).
  Rail kullanımı çarpık: en sık 16 rail terimlerin %43–49'u.
- **Raile göre gruplanmış A aşaması ölçüldü — olumsuz sonuç (CLM-115):** sayaçlar kalkıyor ama her terim aktivasyonunu
  bankalı bir tampondan rastgele okuyor (terim başına 2.200–2.590 birim, sayaç okuması kadar). Enerji akış biçimine göre
  0,81–0,98× (yalnız %2–19 az), rota akışı 11,39 → 16,0–17,2 bit/ağırlık (+%40–51). Ortak taban: terim başına geniş
  rastgele okuma + toplayıcı + saatli yazmaç; BF16 MAC'i geçmek için ~%30 inmeli (daha dar kelimeler, sıcak rail
  yazmaç kümesi, daha ucuz saatleme).
- **Bellek dahil token başına enerji (CLM-117, MODELLENDİ):** kapı düzeyi hesap (tek bir literatür çapasıyla pJ'ye) +
  ağırlık okuma (16 / 11,39 bit) + RailNet'in ağırlık başına 30 bitlik codebook okuması, literatür aralıklarıyla.
  RailNet / BF16 (Mistral 7B): DDR B=1 0,73; HBM B=1 0,81–0,84, B=64 1,10–1,21; yonga içi SRAM 1,10–1,35. Kesin
  yoğun tasarıma göre yonga dışında her durumda daha az. **Kazanç belleğin darboğaz olduğu yerde** (tek kullanıcı,
  ağırlıklar dışarıda); codebook okuması (4,8–9,3 pJ/ağırlık/geçiş) yonga içinde ve büyük toplu işte kaybettiriyor.
- **Sıcak rail yazmaç dosyası (CLM-116):** her şeridin en sık 16–32 raili ayrı küçük dosyada → terimlerin %50–94'ü oraya,
  toplam enerji %9–15 az; en iyi 0,76–0,90× kesin yoğun MAC, 1,36–1,58× BF16 MAC (down_proj 256+32 sıcak; q_proj
  128+32 sıcak). N = 16–32'de doyuyor. Terim başına kalan: toplayıcı ~2.250, okuma ~1.450–1.700, saat 768, çözme+bit
  ~480 birim; BF16'yı yakalamak ~4.150 ister. **Qwen3-0.6B enerji politikasıyla: 165 tensör 128, 28 down_proj 256,
  4'ü 192 railde (128'de 2–50 değer yazılamadı → basamak çıktı); 197/197 PASS, uçtan uca bit bit kesin** (596 M ağırlık
  0 hata, logitler 0, açgözlü + sohbetler aynı); aritmetik enerji 0,62 → 0,55× kesin MAC, 1,04 → 0,92× BF16.
- **Qwen iki birim + şeritler, Verilator tam model: engelli (bellek).** Verilog dışa aktarımı iki denemede (8 ve 4
  dikkat şeridi) 13,8 GB'ta bellek sınırına takıldı; tek birimli kart ~10 GB istiyor. Dışa aktarımı alt modüllere
  bölmek gerekiyor (HANDOFF 00.f).
- **Qwen3-0.6B kart RTL'inde tümüyle bit bit kesin (SİMÜLE, CLM-111):** iki decode adımı (785, 6722): gizli durum ve
  son norm 1024/1024 bit, top-8 ve sertifikalı tokenler 15846 ve 315 ana makineninki; 61,81 M çevrim/adım (doğrusallar
  %99,5), adım başına 44,9 M kart belleği okuması. Verilator bu yapıda 7,1–7,7 k çevrim/s (Qwen2.5'te ~80 k): adım
  2,2–2,4 sa. Kartta tam model koşan üçüncü aile (Gemma 3 katmanları, Qwen2.5, Qwen3).
- **Kampanya veri panosu** (claude.ai Data panosu "RailNet Model Kampanyası"): 11 model, özet kartları, çarpma
  azalması / bilgi / rail deneyi grafikleri, tablo; her sayı `models.json` / `rail_sweep.json`'dan.

## YENİ (2026-12-08, /loop): tanıtım sunumu demosu + kampanya ilerlemesi

- **Kampanya tamam (ÖLÇÜLDÜ, `results/model_campaign.json`):** beş aileden 11 model uçtan uca bit bit kesin —
  SmolLM2-135M/360M, Gemma 3 270M/1B/4B, Qwen2.5-0.5B/1.5B, Qwen3-0.6B/1.7B, TinyLlama 1.1B, **Mistral 7B**:
  18,35 G parametre, 18,01 G ağırlık ve 4,07 M logit, 0 bit hata. HF ile 10/10 aynı (Mistral'ınki 14,5 GB RAM ister,
  koşulmadı). Qwen3-1.7B'nin bf16 HF karşılaştırmasındaki greedy 1/3 HF'nin bf16 yuvarlamasıymış: fp32'de 3/3.
- **Derleme sızıntısı (düzeltildi, main 1a58149):** paralel derleme her bitmiş tensörü (8 B/ağırlık) havuz kapanana
  dek tutuyordu: Mistral'da ana süreç 13,6 GB → 0,29 GB; Qwen3-1.7B ve Gemma 3 4B'yi de bu öldürmüştü.
- **Rail sayısı deneyi** (`results/rail_count_sweep.json`) ve **sunum** (TR + EN, Sorular bölümü) güncel.
- **Engelli:** enerji A/B'si için araç kurulumu (micromamba + OpenROAD + sky130 kütüphaneleri) otomatik izin
  denetiminde reddedildi; kullanıcı onayı bekleniyor.

- **İki düzeltme (main b80894f):** (1) yeni Gemma3 yapılandırmaları `layer_types` veriyor; çalışma zamanı yalnız
  `sliding_window_pattern` okuyup her katmanı global sayıyordu (yerel katmanlarda yanlış RoPE tabanı) → 270M HF ile
  greedy 0/3 idi, şimdi 3/3. (2) Kaynak kontrolü tensörü tek seferde float64'e açıyordu (Gemma 1B LM head 13,9 GB
  OOM) → rota tablosu + 8 M'lik parçalar: Gemma 3 1B'nin 999,8 M ağırlığı bit bit, 60 s, 6,4 GB.
- **Kampanya (ÖLÇÜLDÜ, `results/model_campaign.json`):** 5 model uçtan uca kesin (SmolLM2-135M/360M, Gemma 3
  270M/1B, Qwen2.5-0.5B): 2,12 G ağırlık 0 bit hata, 2,32 M logit 0 hata; 5/5 Hugging Face ile greedy 3/3.
  TinyLlama 1.1B derlendi (1.103 s); kuyruk sürüyor.
- **Ölçeklenme darboğazları (kampanya):** (1) tam kesinlik koşusu ağırlık başına ~10 bayt tutuyor → 1.5B ve üstü
  sığmaz: `RailNetModel.stream_layers` + `second_model_family --light auto` (>1,2 G ağırlıkta; SmolLM2-135M light:
  aynı token ve cevaplar, 0,52 GB). (2) Disk (25 GB boş): parçalı indirme artık her parçayı birleştirdikçe siliyor
  (7B tepe ~29 → ~19 GB); bitmiş büyük modellerin checkpoint'i siliniyor (derleme ve sonuçlar kalır; yeniden
  koşmak için yeniden indirilmeli). Kuyruk: Qwen2.5-1.5B → TinyLlama HF → Qwen3-0.6B → Qwen3-1.7B → Gemma 3 4B
  → Mistral 7B; R1-Distill-1.5B, SmolLM2-1.7B, Qwen2.5-3B disk yüzünden ertelendi.
- **Sonuç şeritleri doğrulandı (SİMÜLE, CLM-110):** `[2-2-amaranth-lanes]` 41 dk, `[4-2-amaranth-lanes]` 58 dk
  geçti; **Qwen3 sıralayıcıda (CLM-111)**. main ileri sarıldı → 8cc6482.
- **Sunum HTML oldu:** kullanıcı slaytları beğenmedi → three.js ile kaydırmalı etkileşimli sayfa
  (`docs/presentation/railnet_hikaye.html`; claude.ai'de yayımlandı). "%93 her modelde mi?" → hayır, 1 − 256/K:
  SmolLM2-135M %61,0 / Qwen2.5-0.5B %76,4 (ÖLÇÜLDÜ), 7B-70B %95-97,5; eski %93,6 düzeltildi
  (`results/mul_reduction_by_model.json`).
- **Gemma 3 1B derlemesi tamam:** `--resume --lm-head` ile LM head tek başına 32 s; 183/183 PASS. Sıralı koşucu
  (`campaign/serial.sh`) kesinlik + HF karşılaştırmasına geçti. (Koşucu bir kez durdurulmuş kuyrukların zombi
  çocuklarını bekleyip takıldı; artık zombileri bitmiş sayıyor.)

- **Sunum (kullanıcı isteği):** 12 slaytlık Türkçe demo claude.ai Slides belgesi olarak yayımlandı: Merhaba →
  sorun → çözüm → rail nedir → 256 rail = tile → 4.096 tile = kart (32B) → "aslında çok basit" → beyin
  benzetmesi → **3D tek rail** → **3D geri çekilme, 1 → 1.048.576 rail** → kanıt tablosu → teşekkür. Her sayı
  kademesiyle; plan ve kaynaklar `docs/presentation/DEMO_DECK_PLAN.md`. Görüntüleyicide 12/12 slayt, 0 hata.
- **Kampanya:** SmolLM2-135M derlendi (1.907 s) ve **CPU yolunda kesin** (`results/smollm2_135m_end_to_end.json`,
  `all_exact: true`). Gemma 3 270M derlendi (1.477 s); kesinlik koşusu **bellek yetmediği için öldürüldü**
  (cgroup OOM, aynı anda Gemma 1B derlemesi + iki şerit testi) → yeniden koşulacak. Kapılı kuyruk Gemma 3 4B'den
  önce durduruldu (SIGSTOP), bellek boşalınca devam edecek. Llama hâlâ 403. Mistral 7B kuyrukta.
- **Gemma 3 1B derlemesi 183/183'te OOM** (LM head, 262.144 × 1.152; 7,5 GB anonim bellek, 2.034 s). 182 doğrusal
  katman `compiled/`'da kaldı; `--resume --lm-head` yalnız LM head'i derliyor. Ders: ağır işler artık tek bir
  sıralı koşucudan (`campaign/serial.sh`): Gemma 1B LM head → kesinlik → HF → 270M kesinlik → kapısız kuyruk →
  kapılı kuyruk. İki kuyruk aynı anda koşmuyor.
- **Qwen3 kart testi geçti** (`test_layer_card_qwen.py[qwen3]`, q/k norm programı, 29 dk).

## YENİ (2026-12-05, /loop): yan yana katman birimleri (LayerSeqArray)

- **main ileri sarıldı → 3e7dfce** (regresyon: tek sıralayıcı 12 test + tam token kartları + yetenek kayıtları, 6
  parçada paralel, hepsi geçti). Kart düzeyinde iki birime yayılmış prefill (Verilator, KV kart belleğinde) geçti.
- **ECP5 P&R ayrıştırıcısı düzeltildi:** çekirdek saat ağı artık `$glbnet$card.axi.core_clk`; K-split=2'li 4 karo
  tohum 1: çekirdek 87,09 MHz (62,5 hedef, karşılandı). Tohumlar ve K-split'siz karşılaştırma sürüyor.

- **Tam model, KV kart belleğinde (SİMÜLE, CLM-109):** Qwen2.5-0.5B Hugging Face'ten indirildi (kapısız), derlendi
  (169/169, 811 s); 12 karoluk kart + sıralayıcı + `CardMemory` (ağırlıklarla tek port), Verilator: iki adımda gizli
  durum/son norm 896/896 bit, top-8 ve tokenlar (2701, 315) host'un; adım başına 52.089.664 çevrim (KV çipteyken
  52.079.728: +%0,02), adım başına 768 KV yazması. Gemma3 1B checkpoint'i hâlâ LFS'te (depo taşınması).

- **Darboğaz (MODELLENDİ):** 4.096 karoda toplu decode'da tek sıralayıcı B dizinin katman işini sırayla
  yapıyor → B=64'te geçişin %87'si katman birimi; B 8'den 64'e çıkınca kazanç yalnız 4,0 → 4,55 bin tok/s.
- **Yapıldı (RTL):** `hardware/rtl/layer_seq_array.py` — P sıralayıcı, her biri B/P dizi; doğrusallarda kilitli
  adımla buluşuyorlar (B kelimelik tek vuruş), arada bağımsız çalışıyorlar; sonuçlar token'a göre, ham top-k
  sayılarak dağıtılıyor. `kv_port` ile önbellekler tek kart belleği portunda (round robin + sahip FIFO'su).
  **Prefill birimlere yayılıyor:** prefill KVW/ATTN yuvaları paylaşılıyor (`kv_shared`), ATTN her birimde
  tüm anahtarlar yazılınca birlikte başlıyor (`attn_go`/`attn_wait` bariyeri). `LayerCardTop(seq["units"])`.
- **Doğrulandı (SİMÜLE, CLM-108):** toplu katman kartı B=2, 2 birim: 3 token, katmanlar/son norm/top-k host
  bitleri; adım başına 7.364-7.379 çevrim (tek birimde 9.365-9.404). **Aynı kart Verilator'da, iki birimin KV'si
  kart belleğinde** (ağırlıklarla tek port): host bitleri, 7.729-7.753 çevrim. Sıralayıcı dizisi
  (`tests/hardware/test_layer_seq_array.py`): B=2/2 birim KV kart belleğinde + ağırlık okuma, KV birim içinde,
  **2 birime yayılmış prefill** — hepsi geçti (Amaranth'ta ~55 dk). [4-2-True] henüz koşulmadı.
  İlk koşuda bulunan hata: dizi portları init'siz kopyalıyordu (`res_keep` 0) → düzeltildi.
- **Model (MODELLENDİ, `layer_units_4096_tiles`):** B=64, 256 anahtar, ağırlıklar kalıcı: 1 birim 4.551 →
  2: 8.067 → 4: 13.146 → **8: 19.185** → 16: 24.905 tok/s (4,2× / 5,5×); 4.096 anahtarda 4 birim KV bant
  genişliğine (7.713) dayanıyor. **DİKKAT: bu satırlar sonuçların her token için aynı anda 8 kelime/çevrim
  döndüğünü varsayıyor (8×B) — YAPILMADI.** Kartın toplayıcısı yapıldığı haliyle 8 kelime/vuruş, token token:
  B=64'te 1 birim 3.332 → 8 birim 7.548 tok/s (2,3×). Sıradaki RTL adımı: token-paralel sonuç yolu. Mantık bütçesinde 4 şeritli birimler daha verimli (8×4 şerit: 17.054 tok/s,
  39 M LUT4). Prefill (MODELLENDİ, `prefill_over_layer_units_4096_tiles`): 4.096 tokenlık istemde TTFT tek birimle
  en iyi 1,42 s (B=64; token token 2,73 s) → 8 birimle 0,37 s (3,8×).
- **Kart belleği düzeltmesi ölçüldü (CLM-107):** vuruş genişliğinde kelime + 64 vuruş önden: 1,016× (eskiden
  1,758×); 16 vuruş: 1,391×; 512 bit kelime: 6,42×.

## YENİ (2026-12-05, /loop): prefill, K-split RTL'de, kart belleği düzeltmesi

- **K-split (ana tasarımın 5. adımı) artık RTL'de (SİMÜLE, CLM-106):** bir satırın S parçasının kesin Stage B
  tamsayıları aynı ölçekte → 0. parçanın karosu diğerlerini yuvarlamadan önce ekliyor (geçiş başına bir kayıtlı
  toplama; model 256 kelimelik birleştirme varsaymıştı). Karo düzeyi 5 test, ağırlık akışlı kart 3 test, kalıcı
  kart 2 test — hepsi altın model/tek karo bitleri. 384 girişli satır: 620 / 428 / 332 çevrim (S = 1 / 2 / 4).
  Sıralayıcı da parçaları bir vuruşta gönderiyor (LIN_BSEND): K-split katman kartında tam token host bitleri.
- **Prefill kartta (SİMÜLE, CLM-105):** KVW/ATTN n=1 → batch'in tüm dizileri ilk dizinin yuvasında; 5 tokenlık
  istem 3 geçişte, her konum host bitleri. MODELLENDİ: TTFT 12 karoda 6,2×, 4.096 karoda 1,29×.
- **CardMemory hatası bulundu ve düzeltildi:** genişletici her vuruşu bir çevrim fazla tutuyordu (yarı hız);
  hız testi eski kodda başarısız, yenide geçiyor. `kv_first` ağırlık trafiğini tamamen gizliyor (ölçüldü).
- **16 şerit sentezi (CLM-104):** 9,68 M LUT4, 1,88× alan / 1,43× hız. Kapasite modeli: 24 GB HBM3, 32K'da
  halkayla 47 dizi (halkasız 8).
- Ortam: `python3.13` (paketler orada); ağır işler tek tek (Verilator C++ üretimi 9,5 GB'a çıkıyor).

## YENİ (2026-12-05): pencere kırpma, tek kart belleği portu, yerel katmanlar için halka

Kullanıcının onayladığı sıra: 0 araçlar → 1 pencere kırpma → 2 kart belleği paylaşımı → 3 16 şerit sentezi → /loop.

0. **Araçlar:** konteyner yeniden kurulmuştu (Verilator, Yosys, openXC7, `compiled/`, `compiled_qwen/` yok). `pip install
   -e ".[dev,rtl,gemma]"` **Python 3.13'e** kuruyor: testleri `python3.13 -m pytest` ile koşun (`python` 3.11, paketsiz).
   `apt-get install verilator yosys` (5.020 / 0.33).
1. **Pencere kırpma (SİMÜLE):** `AttnHead(trim=True)` (varsayılan): pencereli koşunun skorları `lo`'nun max(8, D)'ye
   aşağı yuvarlanmışından, karışımı `lo`'dan başlıyor; bitler tüm önbelleğinki. 19 eski AttnHead testi + yeni 4 vakalık
   test (pencere dışında dev değerler, -0.0'lar, 1/4/16 şerit) host bitleri. **MODELLENDİ:** model yerel katmanı zaten
   pencerede sayıyordu (RTL yapmıyordu); `attention_trim=False` ile eski RTL: 4.096 bağlamda 657,5 → 1.340,1 tok/s
   (2,0×), 8.192'de 389,6 → 1.102,3 (2,8×), 32.768'de 113,1 → 533,9 (4,7×). Verilator 4.096 anahtar ölçümü
   (`research/attn_long_context.py` → `results/attn_long_context_trim.json`) koşuyor.
2. **Tek kart belleği portu (SİMÜLE):** `hardware/rtl/card_mem.py` `CardMemory`: ağırlık getirme, KVW yazmaları,
   anahtar/değer okumaları tek portta (round robin, sahip FIFO'su, bir vuruş D/U kelime). `windows=`: yerel katmanın
   anahtarları **halkada** (Gemma3 1B: her bağlamda 1.024 anahtar). Testler: `tests/hardware/test_card_memory.py`
   (8 geçti: rastgele trafik, yazmadan hemen sonra okuma, **halka 2-3 kez sarıldı, host bitleri**); iki katman +
   sürekli ağırlık okuyan istemci tek portta (`test_layer_seq.py`, 28 dk, host bitleri); **tam kart Verilator'da KV
   kart belleğinde** (`test_layer_card.py[verilator-kv]`: 3 token, katmanlar + LM head + token host bitleri, 12 KV
   yazması). MODELLENDİ: KV/dizi 8.192'de 654 → 170 MB, 32.768'de 2.617 → 472 MB. Çevrim kaybı ölçümü
   (`research/card_mem_cycles.py`) koşuyor.
   **Engel:** tam Gemma adımı (`rtl_token_on_card_verilator.py --kv-in-card-memory 8`) checkpoint ister;
   `model_data/model.safetensors` LFS işaretçisi, LFS uç noktası depoyu `ammqr2011/RailNet`'e yönlendiriyor (depo
   taşınmış), git-lfs takılıyor; yeni sahibi oturuma ekleme izni verilmedi → kullanıcıya soruldu.

## YENİ: kullanıcının onayladığı 9 madde (2026-10-26/28) — HEPSİ TAMAM

1. **Kartta batch'li decode (SİMÜLE, CLM-98):** iki dizi birlikte her adım host bitleriyle aynı; 9.365 çevrim/adım
   (iki dizi) vs 6.656 (tek dizi) → **çevrim başına 1,42× token**.
2. **RMSNorm / dikkat (SİMÜLE + MODELLENDİ):** yaprak ağacı boru hattında (1.152 satır 452 → 412). Dikkat şeritleri
   (`research/attn_lanes_cycles.py`, Verilator, host bitleri): Gemma3 başı **8 şerit 10,0 → 16 şerit 7,0 çevrim/anahtar**
   (32 şerit: netlist 14 GB'ye sığmadı, ölçülemedi); Qwen başı 2/4/8 şerit 8,0/5,5/4,5. MODELLENDİ: 4.096 karo, 4.096
   anahtar 1.340 → 1.504 tok/s. Satır örtüşmesi uçtan uca <%1 → ertelendi.
3. **Rota kodlaması (ÖLÇÜLDÜ):** Huffman ≤16 bit 10,50 bit/ağırlık (−%7,8).
4. **Stage B 4 ray/çevrim (SİMÜLE, CLM-97):** 64 girişli grup 273 → 84, 2.048 girişte sabit 596 → 408. MODELLENDİ:
   Gemma 4.096 karo 1.787 → 1.852 tok/s (8.192: 2.315 → 2.426).
5. **KV önbelleği kart belleğinde (SİMÜLE):** v32 değerler kesin; `AttnHead(kv_port)` 4/4 test (1–37 çevrim gecikme,
   %0–50 ret), `LayerSeq(kv_port)` sıralayıcı testi host bitleri. Kart belleği arbitrasyonu (ağırlık getirme ile
   paylaşım) açık iş.
6. **8 genişlikli birimin sentezi (SENTEZLENDİ, CLM-103):** `research/layer_seq_synth.py --attn-lanes 8 --hierarchy
   --native` (apt Yosys 0.33; yowasp'ın 4 GB Wasm yığını yetmedi; RTLIL çatallanmış çocukta): **7.146.236 LUT4,
   926.608 FF, 7.455 MULT18X18D, 344 DP16KD** (ECP5-85F'in 85×'i: ASIC bloğu). `--attn-only`: dikkat birimi 5.154.590
   LUT4 / 5.244 çarpıcı → **%72 / %70**. Yerleştirme/zamanlama yok.
7. **Artix-7 bitstream (YERLEŞTİRİLDİ/YÖNLENDİRİLDİ, CLM-101, kullanıcı izniyle openXC7):** 4 karo 62,5 MHz hedefte
   zamanlama temiz (64,98 MHz), 12 karo 50 MHz hedefte temiz (**54,69 MHz**; 62,5'te kaçırdı), bitstream'ler
   9.730.8xx bayt (prjxray). Açık araç tahmini, Vivado değil; PCIe çekirdeği/DRAM yok; karta yüklenmedi.
8. **Uzun bağlam (SİMÜLE, CLM-102):** AttnHead (Gemma3 başı, 8 şerit) 512/1.024/2.048/4.096 anahtar, global ve 512'lik
   pencere: her çıktı host'un attend() bitleri; 9,993 çevrim/anahtar, doğrusal. Pencereli koşu globalle aynı süre →
   yerel katmanın önbelleğini pencereye kırpmak sıradaki kaldıraç.
9. **Qwen2.5-0.5B tamamen kartta (SİMÜLE, CLM-100):** 169/169 tensör, 493,96 M ağırlık; 12 karolu kesin kart +
   sıralayıcı, iki decode adımı: gizli durum ve son norm 896/896 bit, top-8 ve açgözlü tokenler (2701, 315) host'unki;
   52,08 M çevrim/adım. Verilator dışa aktarımı çatallanmış çocukta (`_verilog_isolated`): ebeveyn 10 → 2,25 GB.
- **Makale yazar bloku (2026-11-06, kullanıcı bilgisi):** Ammar Negm (birinci yazar) ve Mohamed Negm (sorumlu yazar,
  negmstar2012@gmail.com), ikisi de Arab Open University, Muscat, Oman; bölüm satırı kaldırıldı; PDF üst verisi
  (başlık, yazarlar) eklendi; yapay zekâ beyanı çoğul. Artık yer tutucu yok.
- **Makale** (`paper/railnet_ieee_v2.tex/.pdf`): 6 sayfa, 37 kaynak (bibtex ile: `scratchpad/build_paper.sh`),
  103 iddia, 1.620 test (tests + hardware); 9 maddenin sonuçları işlendi.
- fp64 fuzz: 10 birim × 10^8 = **1,0 milyar işlenen, 0 uyumsuzluk** (CLM-95).
- Sıradaki: kart belleği arbitrasyonu (KV + ağırlık), yerel katman önbelleğini pencereye kırpma (RTL), dikkat
  şeritlerinin alan/hız ödünleşimi (16 şerit sentezi), Artix-7 bitstream'ini gerçek PCIe kartına yükleme (donanım
  gerekli), katman biriminin P&R'si (ASIC akışı).

## YENİ: fp64 birimleri 80 milyon işlenende host'la bit bit aynı; yeni 6 sayfalık IEEE makalesi (2026-10-26)

- **fp64 fuzz (SİMÜLE, Verilator, CLM-95):** `research/fp64_fuzz_verilator.py` katman biriminin 8 fp64 operatörünü
  (add/sub, mul, div, sqrt, rint, exp, GELU×up, Rope) tek tek Verilator'la derleyip her çevrim bir işlenen kümesi
  akıtıyor; referans numpy IEEE-754 float64 ve hostmath (exp, GELU), transformer.py (rotary). Birim başına
  10.000.000, toplam **80.000.000 işlenen, 0 uyumsuzluk**; karonun tek yuvarlaması (Stage B, `IntToFp32Pipe(113)`) da
  10.000.000 tamsayıda temiz (1,72 M tam beraberlik, 1,63 M üst binade'e taşma) → toplam **90.000.000**; ardından
  birim başına **10^8: toplam 900.000.000 işlenen, 0 uyumsuzluk** (`results/fp64_fuzz_verilator.json`; 10^7'lik `_1e7`); her sonuç sınıfı görüldü (exp: 2,1 M subnormal, 0,63 M
  inf, 0,21 M NaN). Testler: `tests/hardware/test_fp64_fuzz.py` (24 geçti: sınıf kapsamı, tek bit hatası
  yakalanıyor, birim başına 40.000 Verilator vakası). Gecikmeler: add/mul 3, div/sqrt 13, rint 1, exp 99,
  GELU 138, Rope 7 çevrim. Birim başına 10^8'lik koşu da başlatıldı.
- **İki KV başı aynı anda (SİMÜLE):** `AttnHead(banks=2)` (skor/softmax ve karışım ayrı FSM, sorgu ve olasılık
  belleği iki bank, `ready`/`q_ready`, bekleyen koşu kaydı) ve `LayerSeq` ATTN'i (sonraki KV başının sorguları önceki
  karışırken yükleniyor, çıktılar geldikçe yazılıyor). Doğrulandı: tüm AttnHead testleri, arka arkaya testi (3/3),
  `test_layer_seq` (7/7), `test_layer_card` (amaranth + amaranth-wide). `hardware/rtl/verilator_unit.py`: herhangi bir
  bileşen Verilator'da set/get/tick. Ölçüm (`research/attn_overlap_cycles.py`, Verilator, host bitleri): 64 genişlik,
  2 sorgu, 3 KV başı, 2 şerit → anahtar başına 9,25 → 6,58 çevrim (1,41×); **32B şekli (128, 5, 8 KV, 8 şerit):
  6,039 → 4,125 (1,46×), host bitleri** (CLM-96). MODELLENDİ: 32B, 8.192 bağlam, dört HBM3 → 25,6 → **33,9 tok/s**.
- **KV cache modelde (MODELLENDİ):** her adım tüm KV'yi kart belleğinden okuyor; anahtar 8 B, değer 4 B (kartın
  float32 çıktısı × vektör üssü: kayıpsız, `tests/unit/test_kv_value_bits.py`). Gemma HBM tek dizi 459,8 → 453,3;
  16 dizi 7.357 → 5.984 tok/s; 32B tek dizi 14,4/57,6 → 14,1/56,6. Port modeli sonuçları 8/vuruş alıyor (RTL gibi).
- **GitHub CI:** işler 2 s'de, log olmadan düşüyor (2026-10-24'ten beri; önceki notlardaki faturalandırma sorunu) —
  kod hatası değil; kapı yerel testler.
- **Makale v2:** `paper/railnet_ieee_v2.tex` (6 sayfa, IEEEtran): daha kesin ve iddialı dil; MODELLENDİ sonuçlar ayrı
  tabloda; yeni sonuçlar (8 genişlikli birim ve tam Gemma adımı RTL'de, fuzz tablosu, kapılı saatle 15× doğrulama
  yöntemi ve A/B eşdeğerliği, katman birimi evrimi tablosu).

## YENİ: Verilator 14× hızlı ve dakikalar içinde derleniyor; dikkat karışımı dolgusuz (2026-10-23)

- **Kök neden (ÖLÇÜLDÜ):** saat etkinleştirme (`EnableInserter`) birimlerin kayıtlarını durduruyordu ama
  Verilator kombinasyonel mantıklarını yine her çevrim hesaplıyordu (bir token'ın %99'u doğrusallarda).
  Çözüm: `LayerSeq(unit_clock="gated")` — birimler aynı etkinleştirmeyle kapılı bir saatte (etkinleştirme
  düşen kenarda örnekleniyor; çevrim çevrim aynı davranış). Verilator bir saat bölgesinin mantığını yalnız o
  saat attığında çalıştırıyor (üretilen C++'ta doğrulandı). `VerilatorBridge` katman kartını böyle kuruyor;
  sentez etkinleştirmeyi koruyor; Amaranth benzeticisi kapılı saati reddediyor (türetilmiş saatin kenarını geç
  sıralıyor).
- **Hız (ÖLÇÜLDÜ, SİMÜLE RTL):** küçük katman kartı boşta 4,7 → **127** kçevrim/s; Gemma3 1B kartı ilk
  doğrusallarında tek iş parçacığıyla 4,6 → **66,1** kçevrim/s (birimler 8 genişlik olmadan önce 32,9 idi).
  Bir decode adımı (~103 M çevrim) ~6 saat yerine ~26 dakika.
- **Eşdeğerlik (A/B, Gemma ölçeğinde):** aynı RTL kapılı ve etkinleştirmeli derlendi, 7.000.000 çevrimde durduruldu:
  sayaçlar (run 7.000.000, doğrusallarda 6.986.999, komut 56) ve vmem'in tüm kelimeleri (SHA1 37381492…) aynı;
  hız 66,1'e karşı 4,3 kçevrim/s (**15,4×**). Küçük ölçekte: kapılı Verilator katman kartı tüm bir token'da
  (katmanlar, doğrusallar, LM head) host bitlerini veriyor (`test_layer_card`), birleştirilmiş modüllerle Verilator
  kartı Amaranth'la çevrim çevrim aynı (`test_verilator_bridge`). CLM-94.
- **Derleme:** Amaranth her örneği ayrı modül yazıyor (8 GELU × ~30 fp64 birimi = yüzlerce aynı modül).
  `dedupe_rtlil` birebir aynı modülleri birleştiriyor: RTLIL 892 modül / 152 MB → 129 / 25 MB, yosys dönüşümü
  **34 dk → 7 dk**, Verilog 26 → 4,6 MB. Denenip bırakılanlar: yalnız `proc; opt_clean` (21 s ama model 127
  yerine 70,8 kçevrim/s), Ubuntu'nun yerel yosys 0.33'ü (burada yowasp 0.69'dan yavaş).
- **Dikkat karışımı:** 8 şeritte 256 genişlikli başlığın 32 parçası 3'lük turlarla 48 gruba dolduruluyordu
  (karışımın üçte biri boş). `AttnMix8(interleave)` 3–5'lik turları destekliyor (toplam, toplayıcıya
  `interleave − 3` çevrim bekleyerek dönüyor; toplama sırası aynı); `AttnHead` en az dolgulu turu seçiyor: Gemma3
  başlıklarında 4 → 32 grup. Host bitleri: tüm AttnHead durumları (24–256 genişlik, gruplu, 1–8 şerit) ve
  `test_layer_seq` (7/7). **Ölçüldü (SİMÜLE):** anahtar başına çevrim/katman 1 şerit 66,6 → 65,7, 4 şerit 18,6 →
  17,7, **8 şerit 11,5 → 9,8**; 256 anahtarda ATTN 3.443 → 3.026 (konum 0 aynı: 521 — tek anahtarda süre çıktı
  yazımında). **Model (MODELLENDİ):** 256 bağlamda token başına katman matematiği 202 k → 192 k çevrim; 4.096 karo
  tek dizi 1.753 → **1.787** tok/s (8.192 karo 2.258 → 2.315); 32B: 128 genişlikli başlıkta karışım turu değişmiyor (16 parça / 8 şerit → 24 grup);
  doğrudan RTL ölçümüyle (AttnHead 6,75 / 9,25 çevrim/anahtar) **8.192 bağlam 25,6** tok/s (ayrıştırma formülü
  27,7, bir gün yanlışlıkla 34,2 diyordu); B = 32 tek paylaşılan birim ~146.
- **İş parçacığı ölçeklenmesi (ÖLÇÜLDÜ, sakin makine, kapılı tasarım, Gemma kartı):** 1 → **63,5**, 2 → 47,2,
  4 → 25,8 kçevrim/s; üçü de 7 M çevrimde aynı durumda (sayaçlar + vmem SHA1). Kapılı saatle çevrim başına iş küçük;
  iş parçacıkları arası eşitleme (çevrim başına iki değerlendirme) baskın. Etkinleştirmeli tasarımda 2 iş parçacığı
  yardım ediyordu (4,6 → 7,1). **Varsayılan 1 iş parçacığı** (`RAILNET_VERILATOR_THREADS` ile seçilebilir).
- **Gemma3 1B, tüm yeni birimlerle kart RTL'inde, KESİN (SİMÜLE, Verilator):** 8 genişlik birim (kapılı saat), 8 şeritli
  gruplu dikkat (4'lük karışım), codebook çift tamponu, sonuçlar 8 kelime/vuruş: iki adım, gizli durum ve son norm
  1.152/1.152 bit, top-8 ve host token'ı (1106, 607). Adım 100,5 M çevrim (önce 103,5 M); katman matematiği
  **1,12 M → 127 k**. Adım başına ~29 dk benzetim (57 kçevrim/s). `results/rtl_token_on_card_verilator_wide.json`.
  Yolda: host referansı (~7 GB) derlemeyle yan yana iki kez belleği aştı → kart artık referanstan önce kuruluyor;
  derleme ara dosyaları diski doldurdu (96 MB kalmıştı) → köprü artık bağlamadan sonra `obj_dir`'i siliyor.
- **main ileri sarıldı (2026-10-23):** aa5f69d → 3e4869f (force yok). Tam paket 125 dosya yeşil (`test_layer_card`
  ve `test_layer_seq` yeni RTL'le yeniden), ruff/mypy temiz.
- **Ölçüm disiplini (bellek):** aynı anda çok sayıda ağır iş (Gemma kartı ~5 GB, katman benzetimleri 2,4 GB,
  test paketi) 16 GB'ı aştı; bellek yetersizliği bir A/B koşusunu ve `test_layer_card`'ı öldürdü (mantık hatası
  değil). Ağır işler artık tek sıralı kuyrukta (`scratchpad/master.sh`).

## YENİ: katman birimi 8 genişlik, gruplu ve şeritli dikkat, codebook çift tamponu (2026-10-18/20)

- **Katman birimi 8 eleman/çevrim (CLM-92, SİMÜLE):** LayerSeq vmem/wmem 8 bank; RmsNorm8; 8'er Fp64Add/GeluTanh/
  Rope. Gemma3 1B katmanı (pos 0, doğrusallar anında yanıtlı): katman matematiği **29.155 → 4.859** çevrim
  (NORM 13.031 → 2.623, GELU 7.054 → 1.006, ROPE 2.582 → 342, ADD 2.317 → 301, ATTN 3.463 → 517). Bitler aynı.
- **Dikkatin paralelleşmesi:** `AttnHead(heads=P)` bir K/V başlığının sorgu başlıkları birlikte (okumalar paylaşılır);
  `AttnHead(lanes=D)` anahtarlar ve değer sütunları D şeride bölünür. Anahtar başına çevrim/katman: 268 → 66,6
  (gruplu) → 18,6 (4 şerit) → 11,5 (8 şerit); 256 anahtarda ATTN 70.963 → 3.443. 8 şeritte 32 parça 48 gruba
  dolduruluyor (karışımın üçte biri dolgu; host sırası şeritler arası bölünemez).
- **Model (MODELLENDİ):** token başına katman matematiği (256 bağlam) 2,51 M → 202 k çevrim; 4.096 karo tek dizi
  **347 → 1.753 tok/s** (8.192 karo 2.258). 32B: tek dizi 1.024 bağlamda 14,4 / 57,6 tok/s (1 / 4 HBM3; sınır
  ağırlık belleği), 8.192 bağlamda 27,7 (önce 9,9 ve 1,4).
- **Codebook çift tamponu (CLM-91, SİMÜLE):** `ResidentWeightTop(prog_overlap=True)`; 4 karo: doğrusal başına
  1.182–1.200 → 864 çevrim, bitler aynı.
- **Model dürüstlüğü (2026-10-20):** ana tasarım modeli karo dizisinden sonuçların çıkışını saymıyordu. RTL'de
  sonuçlar çevrim başına 1 kelime toplanıyor (gather + top-k birimi). 4.096 karoda bir geçişin 4.096 sonucu
  geçişten (1.152 giriş) uzun sürüyor: adım 7 artık 1.062 tok/s (katman birimi yerleşik: 929). Yeni adım 8
  (sonuçlar 8 kelime/çevrim, VARSAYIM) 2.296'yı geri getiriyor. 12 karoda değişiklik yok.
- **Verilator yavaşladı, düzeltildi (2026-10-23, yukarıda):** 8 genişlikli birimlerle Gemma kartı Verilator'da
  32,9 → 2,15 kçevrim/s (~15×). gdb örneklemesiyle sıcak fonksiyonların hepsi katman birimi (dikkat, GELU,
  RmsNorm8) çıktı. Saat etkinleştirme 4,6'ya (2 iş parçacığıyla 7,1) çıkardı; kapılı saat 66,1'e.
- **Kalan sınır:** sıralayıcının doğrusal portu ve karo dizisinin sonuç toplama yolu kelime/çevrim → sıradaki
  RTL işi: çevrim başına 8 sonuç (gather, top-k, LinDispatch, LIN_RECV).

## YENİ: 32B modelin hızları (MODELLENDİ, 2026-10-18)

- `research/scale_32b.py` → `results/scale_32b.json`, docs/MAIN_DESIGN.md bölüm 7, CLM-90. Qwen2.5-32B şekli
  (32,76 G parametre; QwQ-32B ve R1-Distill-32B aynı); ağırlık istatistikleri derlenmiş Qwen2.5-0.5B ve Gemma3 1B'den
  (terim payları, 11,39 bit/ağırlık, codebook büyümesi ~874/onlu: en büyük 6.514 < 8.192). Aynı kod Gemma3 1B'de
  main_design'ın sayılarını birebir veriyor (kalibrasyon).
- 4.096 karo, 1 GHz, 1.024 bağlam, tek dizi: katman birimi olduğu gibi **9,9 tok/s** (8.192 bağlamda 1,4);
  ana tasarımın birimiyle **14,4** (1 HBM3) / **57,6** (4 HBM3) — sınır ağırlık belleği (token başına 45,5 GB).
  Çok dizi: B=32'de 432 (4.096 karo), 809 (8.192 karo, 4 HBM3) tok/s.
- CPU kesin yol: plan 176 GB (bu makineye sığmaz); sunucuda bellek sınırlı ~0,9/0,4/0,2 s/token. FPGA kartları
  modeli taşıyamaz (≤1 GB DDR3).

## YENİ: Gemma3 1B'nin decode adımının tamamı kart RTL'inde, host'un bitleri ve token'ı (2026-10-17)

- **CLM-89 (SİMÜLE, Verilator):** 12 karolu kesin kart + katman sıralayıcısı + dağıtıcı + top-8 birimi; 183 doğrusal
  (LM head dahil) kart belleğinde (73,1 M sözcük, 156 s, host tepe RSS 5,2 GB), 523 komutluk program. İki adım
  (token 2, 9259): gizli durum ve son norm 1.152/1.152 bit host'unki, top-8 emülatörünki, sertifikalı token host'unki
  (1106, 607), adım sırasında host arayüzünde hiçbir şey yok. 103,5 M çevrim/adım: %98,9 doğrusallar, 1,12 M katman
  matematiği. RTL: 97c468a.
- **Tam boyutta çıkan üç hata, düzeltildi:** (1) LM head yüklemesi host belleğini taşırıyordu (13,7 GB'ta OOM) —
  `np.unique` yerine sayım + tablo, akış parça parça uint32 sözcük dizisine, Verilator kart belleği sayfalı:
  tepe 2,78 GB; (2) komut sözcüğünün `w` alanı 16 bitti, 134.272 norm ölçeği sözcüğünü adresleyemiyordu → 24 bit
  (INSTR_W 188); (3) `AttnHead`'in sütun grubu sayacı önbellek uzunluğundan boyutlanmıştı: 256 genişlikli kafa
  (33 grup) + 2 anahtar → 3 bit, sarıyor, karışım hiç bitmiyordu (ilk koşu 70 dakika katman 0'ın dikkatinde
  takıldı; gdb ile Verilator modelinin durumu okunarak bulundu).
- **Katman matematiği nereye gidiyor** (`research/layer_seq_cycles.py`, ÖLÇÜLDÜ-SİMÜLE): katman başına 42.782 çevrim,
  %62'si RMSNorm. Değişiklikler (bitler aynı): NORM ölçeği wmem'den okuyor (kopya yok), RmsNorm kareler toplamını
  satır gelirken biriktiriyor (iki şerit bankası, yaprak kendi toplayıcısıyla), LIN_SEND her çevrim bir sözcük,
  aynı girdili doğrusal (k/v, up) büyüklüğü yeniden taramıyor → **29.155** (katman tümüyle 101.571 → 70.791).
  Kalan sınır: çevrim başına bir eleman (NORM 13.031, GELU 7.054, ATTN 3.463, ROPE 2.582, ADD 2.317).
- **İzlenebilirlik:** `seq_run(progress=...)` uzun adımda nerede olduğunu (çevrim, doğrusal çevrimi, pc) bildiriyor.
- **16 karo ECP5:** yerleşti (LUT %79, EBR 189/208, tahmin 43,6 MHz < 50), router2 iterasyon 13'ten sonra ıraksadı →
  yönlendirilemedi; kayıt `results/fpga_railnet_card16_two_lane_pnr_attempts.json`. 14 karo hâlâ en büyük yönlenen.
- Makale (paper/railnet_ieee.pdf, 8 sayfa) ve docs/MAIN_DESIGN.md güncellendi.
- **Hızlı sıralayıcıyla yeniden koşu** (RTL 2b8d071): iki adım yine tam kesin (1106, 607); 102,73 M çevrim/adım,
  katman matematiği 0,76 M (`results/rtl_token_on_card_verilator_fastseq.json`).
- **Girdinin büyüklüğü yazılırken** (ea83e83): önceki komutun yazdığı vektör tam bir LIN'in girdisiyse LIN_MAX yok →
  sıralayıcının doğrusal tarafı 31.388 çevrim/katman; katman tümüyle 60.543 (başta 101.571). Testler geçti.
- **Sıralayıcının sentezi** (ÖLÇÜLDÜ-SENTEZ, `results/layer_seq_synth_ecp5.json`): 253.973 LUT4, 108.682 FF,
  571 MULT18, 325 DP16KD — ECP5-85F'in ~3 katı; FPGA kartlarında katman matematiği host'ta kalır.
- **Bağlamla büyüme** (`results/layer_seq_cycles_context.json`): dikkat ~268 çevrim/anahtar/katman (8 MAC/çevrim),
  geri kalan 25.692. **Model** (MODELLENDİ, `main_design.py` `layer_unit_as_built`): 256 bağlamda 2,51 M çevrim/token
  (varsayılan birim 67 k); 4.096 karoda tek dizi 347 tok/s (varsayılan 2.296; HBM'de 460) — sınır katman birimi.
- Tam test paketi: 1.515 geçti, 10 atlandı (tests + hardware/rtl); ruff/mypy temiz; `main` ileri sarıldı (93ea2cb).

## YENİ: Bir decode adımının tamamı kartta; main güncel; makalede yazar (2026-10-16)

- **Tüm adım kartta** (CLM-88, SİMÜLE): sıralayıcı programı son norm + LM head (top-k birimi) ile bitiyor; top-k
  kelimeleri ve üsleri vmem'de ham kalıyor; host kendi açgözlü token'ını bunlardan sertifikayla alıyor (her adımda).
  Küçük model: gizli durum ve son norm host'un bitleri, top-4 = emülatörünki, ~9.200 çevrim/token.
  İlk koşuda değerler 2^29 büyük çıktı (mx üs yazılmadan bir çevrim önce sıfırlanıyordu) — düzeltildi.
- `main` kullanıcının izniyle ileri sarıldı (bd744c8 → 76ea34d, force yok).
- Makale: yazar Ammar Negm, ammarnegm2023@gmail.com, depo URL'si; kurum bilgisi tek yer tutucu.

## YENİ: Kart katmanın doğrusallarını kendisi çalıştırıyor; LM head 4 GB altında derleniyor; IEEE makalesi (2026-10-15)

- **Katman sıralayıcısı kartın kendi doğrusallarını çağırıyor** (CLM-87, SİMÜLE): `hardware/rtl/layer_card.py` — `LinDispatch` her doğrusal için
  sürücünün yazmaç yazımlarını kartta tekrarlıyor (`resident_dispatch`), aktivasyonları kabarcıklarla akıtıyor, sonuçları geri veriyor.
  2 katmanlı Gemma3 modeli, 4 karolu 2 şeritli kart: her token'da host'un gizli durumu bit bit; token sırasında host arayüzünde
  hiçbir şey yok; ~8.600 çevrim/token.
- **LM head derlemesi 3,96 GB'ta** (CLM-86, ÖLÇÜLDÜ): 10,5 GB'ta ölüyordu; `compact_remap` ve `pack_route_ids` parça parça.
  301.989.888 ağırlığın tamamı checkpoint bitlerinde, 81 s.
- **IEEE makalesi**: `paper/railnet_ieee.pdf` (IEEEtran, 7 sayfa, 36 kaynak; yazar/kurum/URL yer tutucu).
- Düzeltme: '≥%93 daha az çarpma' 96 raylık eski varsayılana aitti; 256 rayda **%83,2** (README ve üç sunum düzeltildi).
- ECP5 16 karo P&R yeniden başlatıldı (konteyner yeniden başlamaları önceki denemeleri öldürdü; son denemede yerleştirme
  tamamlanmıştı: LUT %79, DP16KD 189/208, MULT18 49; yönlendirme sürerken kesildi).
- Tam yerel test paketi (1.511 test): tek hata `test_random_aborts_recover[10]` — simüle kart üstünde sürücü iptali
  1 s duvar saatiyle bekliyordu; `RtlDmaTransport`/`CardDmaBridge` artık simülasyonun süresini veriyor. DMA köprüsü
  üzerinden çalışan 61 test yeşil. `main`'e ileri sarma izin sisteminde engellendi (kullanıcı kararı bekleniyor).

## YENİ: 2 şeritli karo sky130'da temiz; üç dilli sunum (2026-10-12, akşam)

- **2 şeritli SRAM karo** (`exact_tile_sram2`, d3, CLM-85, YERLEŞTİRİLDİ VE YÖNLENDİRİLDİ): 4 makro, 1.605 mm^2 kalıp
  (3 şeritli s12: 2.4 mm^2 → **1.50x küçük**); route DRC 0, LVS 0, Magic DRC 0; dokuz köşenin hepsinde setup/hold
  temiz (yavaş köşe +3.13 ns); 8 anten ağı; 22.0 mW. d2 (alan betiği) yavaş köşede −0.934 ns idi: ABC geniş bir OR'u
  21 OR kapılık zincir yaptı; `SYNTH_STRATEGY: "DELAY 1"` ağaç kuruyor (+%25 hücre). Kabarcıklarla (%0.137) alan başına
  verim ~1.49x.
- **Sunum** (depo dışı, claude.ai artifact): Arapça (ana, RTL), Türkçe, İngilizce; 8 slayt: amaç, fikir, karşılaştırma,
  kanıt (kanıt düzeyleriyle), büyüme, vizyon, kapanış.
- ECP5 16 karolu 2 şeritli P&R konteyner yeniden başlamalarında iki kez öldü; yeniden başlatıldı (uzun sürüyor).

## YENİ: LM head kartta (host'un token'ı kesin) ve katman biriminin birimleri (2026-10-12)

- **LM head kartta** (CLM-83): kartın top-k birimi (`hardware/rtl/topk.py`; yerleşik üstte `REG_TOPK`) k en büyük
  logiti ve satırlarını döndürür (262,144 değer yerine 2k kelime); hata sınırı (`railnet/runtime/card_lm_head.py`)
  host'un açgözlü token'ını ya kanıtlar (sınır içindeki birkaç satır kesin hesaplanır) ya da host kendi LM head'ine
  döner → token her durumda host'unki. `railnet compile --lm-head`; küçük model kart üstü RTL'inde LM head kartta
  → host'un token'ları (simülasyon). Gemma3 1B'de sertifika oranı ölçülüyor (`research/card_lm_head.py`).
- **Katman birimi** (CLM-82, 29 test, hepsi host'un bitleri): toplama/çarpma/bölme/karekök/rint/exp, softmax,
  RMSNorm, dikkat skoru/karışımı, GELU, RoPE; `AttnHead` bir decode adımının dikkat başlığı (8 çarp-topla/çevrimin
  %91'i). Kalan: sıralayıcı.

## YENİ: Geniş programlama — kart çevrim başına birden çok codebook girdisi/ray yazar (2026-10-08)

- `prog_entries = w`: codebook'lar ve paylaşılan ray belleği girdinin düşük bitleriyle serpiştirilmiş w bellek;
  motor sürücünün w'li paketlediği program kelimelerinden çevrim başına w girdi yazar; AXI-Lite yazımı tek girdi
  (maskeli yuva). Simülasyonda golden modelle bit-bit (w=2/4, program kelimeleri çip üstü ve kart belleğinden,
  3 katman; in-band tablo/akış yolları). Bir katmanda dağıtım 1,212 → 983 çevrim (306 girdi 77 kelimede).
  Modellenmiş: 4,096 tile'da kartın token payı 1.26 M → 0.62 M çevrim (w=8). Yetenek kelimesi 0xA8.
- ECP5-85F'te 2 şeritli **16 tile**'lı kart sentezde sığdı: DP16KD 189/208 (3 şeritli 14 tile: 194), LUT %83;
  yerleştirme/yönlendirme sürüyor. sky130 `exact_tile_sram2` (4 makro) OpenLane koşusu sürüyor.

## YENİ: 2 şeritli kesin tile — bir akümülatör şeridi eksik, aynı bitler (2026-10-08)

- `RailNetBf16wTile(lanes=3, acc_lanes=2, defer_depth=16)`: 3. rota terimi FIFO'ya ertelenir, 1-terimli ağırlığın
  boş bıraktığı şeritte eklenir (tamsayı toplama → sonuç 3 şeritli tile'ınkiyle bit-bit aynı). Sürücü katmanı
  yüklerken FIFO'nun taşmaması ve geçiş sonunda boşalması için **kabarcıklar** (x=0, boş codebook girdisi) yerleştirir
  (`railnet/runtime/defer_plan.py`, `load_resident`).
- **Ölçüldü** (`results/two_lane_tile.json`, tüm Gemma3 1B satırları): 16 girdili FIFO ile kabarcıklar 12 tile'da geçiş
  çevrimlerinin **%0.137**'si, 4,096 tile'da **%0.094**'ü; en yüksek doluluk 38 (459,264 satırdan birinde).
- Doğrulandı: RTL simülasyonu golden modelle bit-bit (tek/batch, term_reg, rmw_reg, SRAM modeli; kuyruk kabarcıkları
  çıkarılınca bozulduğu mutasyonla gösterildi); sürücü + yerleşik kart ko-simülasyonu (sentetik 3-terim ağırlıklı,
  FIFO 2 ve 16; gerçek Gemma3 1B dilimi). Izgara/üst/yerleşik üst/köprü/yetenek kayıtları `acc_lanes`/`defer_depth`
  taşıyor; REG_STATUS bit 5 taşmayı bildirir. sky130 sertleştirmesi (`exact_tile_sram2`, 4 makro) koşuyor.

## YENİ: Ana kart tasarımı — binlerce tile, bir token'ın zamanı nereye gidiyor (2026-10-08)

- `docs/MAIN_DESIGN.md`, `research/main_design.py` → `results/main_design.json` (MODELLENMİŞ; girdiler ölçülmüş: RTL
  geçiş çevrimleri (%0.2 içinde), 182 doğrusalın şekli/rayları/rotaları/satır başına 3 terimli ağırlıkları, LM head'in
  6,094 farklı değeri, host'un token başına işi, sky130 tile alanı/gücü/saati).
- Bulgular: (1) **duvar host**: 26.3 ms/token → tile sayısı ne olursa olsun tek dizi ≤38 tok/s; (2) 4,096 tile'da
  kartın kendi payı 1.26 ms, %58'i codebook motoru (doğrusallar *arasında* giriş başına 1 çevrim); (3) codebook'u
  önceki doğrusalın altında yükleme + q/k/v ve gate/up tek dispatch + K-split + LM head ve katman matematiği kartta →
  tek dizi ~2,300 tok/s (4,096 tile, yerleşik ağırlıklar, 1 GHz varsayımı), HBM3 tek yığından akışla ~460, çok dizi
  B=16 ~7,400, tavan ~10,000 tok/s; (4) **ölçüldü**: ağırlıkların %98.9'u ≤2 terim (%13.0 / %85.9 / %1.10) →
  2 şeritli tile (3 terimli ağırlık 2 çevrim) ~%1 çevrim karşılığında akümülatör belleğinin üçte birini atar
  (sky130 tile hücrelerinin %88'i) → alan başına 1.47× verim.
- Sıradaki (sırayla): codebook'u önceki doğrusalın altında yükleyen motor (RTL), 2 şeritli tile (RTL + sky130),
  K-split kesin birleştirme, birleşik dispatch, LM head kartta, host işi.

## Yerel doğrulama (2026-10-07, 7fbfbb0) — GitHub CI faturalandırma yüzünden başlamıyor

- `pytest tests`: **1,331 geçti, 10 atlandı, 0 hata** (22 dk, 4 vCPU); `pytest hardware/rtl`: **87 geçti**.
- B=4: 12 tile'lı, geçiş başına 4 token'lı kart XC7A200T'de açık araçlarla üç denemede yönlenmedi (router2 ×2,
  router1 ×1; `results/artix7_card_pnr_t12_b4_attempts.json`); 8 tile × B=4 yerleştiriliyor.

## YENİ: K6c — SRAM makrolu tam tile sky130'da DRC/LVS temiz, 9 köşede 50 MHz (2026-10-07, gece)

- `exact_tile_sram` s12 (CLM-79): Magic DRC 0 (GDS, makrolar LEF özeti; pozitif kontrolle doğrulanmış yöntem),
  LVS 0, rota DRC 0, kurulum ve tutma 9 köşede (en kötü +0.032 ns yavaş köşe, +6.49 ns tipik); 14 anten ağı kaldı;
  37,366 hücre, 2.4 mm² kalıp, 20.5 mW. Yol boyunca bulunanlar: makrolar güç ağına bağlı değildi; OpenROAD anten
  kontrolü diyot yığılmasında çöküyordu (diyot dolgusu); Magic DRC OpenRAM GDS'inde ve DEF'te kullanılamıyor (makro
  özeti yöntemi); **makro okuma verisini düşen kenarda veriyor → makrolar artık ters saatle** (RTL'de, döngü döngü
  aynı bellek). Aynı tile flip-flop akümülatörlerle (aynı akış, t3, `results/sky130_exact_tile.json`): DRC 0, LVS 0 ama 2.34 mm² hücre, 5.03 mm² kalıp, 386 anten ağı, yavaş köşede −2.41 ns kurulum, −1.89 ns tutma, 177 mW → SRAM tile'ının kalıbı ~2.1× küçük, gücü ~8.6× düşük (önceki "küçük değil" notu sentez tahminiyle kıyaslıyordu; düzeltildi).

## YENİ: K4 tamamlandı — Gemma3 1B'nin tamamı kart üstünün PCIe yolundan bit-bit (2026-10-07, gece)

- `research/rtl_full_model_verilator.py --board --rmw-reg`: 182 doğrusalın hepsi kart belleğine LitePCIe DMA'sıyla
  yüklendi ve kart üstü gateware'inden (uç nokta, DMA motorları, MSI, LiteX bus, FrameGate/FramePad, yükleyici,
  kayıtlı terimler + akümülatör yazımlı 12 tile'lı kart) dispatch edildi; railnet'in transport'u ve sürücüsü stok
  LitePCIe çekirdek sürücüsü modelinin üstünde değiştirilmeden. **Logitler kart modeliyle 262,144 / 262,144 bit-bit**,
  CPU kesin yolunun BF16 bitleriyle 262,105 / 262,144 (yalnız kart RTL'iyle CLM-61'deki ile aynı), açgözlü token aynı (607).
  1,655,295,776 bayt kart belleği (216,529 halka tamponu), 3,496,146 DMA okuma TLP'si, 219,549 MSI, sonuç tamponu
  kaybı yok; 141.6 M çekirdek / 184.0 M host çevrimi; yükleme 2,764 s, koşu 843 s (218 kçevrim/s). SİMÜLASYON: PCIe
  bağlantı katmanı, hard IP ve DDR3 yok.

## YENİ: K5'e Llama mimarisi (SmolLM2-360M) kesin; K6 SRAM tile'ının güç hatası (2026-10-07, akşam)

- **SmolLM2-360M-Instruct** (llama: 32 katman, 960 gizli, 15/5 kafa, bağlı gömmeler, 49,152 sözlük;
  Apache-2.0): `railnet compile` 224/224 PASS (1,431 s, 552 MB); 314,572,800 ağırlık 0 BF16 bit farkı;
  3 prompt'ta logitler ve 32 katmanın gizli durumları yoğun referansla bit-bit; 12 greedy token aynı;
  6 sohbet (sohbet şablonu, 3 greedy + 3 seed'li örnekleme) birlikte serviste tek başına koşulduğundaki
  token'lar. **Tüm ileri geçiş 12 tile'lı kart RTL'inde** (Verilator): logitler kart modeliyle 49,152 /
  49,152 bit-bit, CPU kesin yolunun BF16 bitleriyle 49,141 / 49,152 (kart her doğrusalı bir kez
  float32'ye yuvarlıyor), açgözlü token aynı (" Paris"); 169.8 M çekirdek çevrimi (CLM-78). Kod
  değişmedi: Llama bağlamı ilk gerçek checkpoint'ini koşturdu. Model Türkiye'nin başkentine "Bursa"
  diyor (360M'lik modelin yanıtı; iki yolda da aynı).
- **K6 — SRAM makrolu tile:** önceki koşuda (s2) altı SRAM makrosu güç ağına bağlanmamıştı:
  `PDN_MACRO_CONNECTIONS` tasarımda olmayan `vccd1`/`vssd1` ağlarını gösteriyordu (makronun pin adları),
  PDN yalnız uyarı verdi. `VPWR VGND vccd1 vssd1` ile her makroya ızgara kuruluyor;
  `tests/unit/test_sky130_configs.py` bunu (ve yerleştirilen örneklerin netlistte olduğunu) denetliyor —
  eski yapılandırmada başarısız. s3: sezgisel diyot yerleştirme bir diyotun pinini aynı ağın başka bir
  pinine koydu → OpenROAD anten kontrolü `ODB-0391 order_wires failed` ile durdu (o ana kadar TT köşesinde
  kurulum +3.78 ns, tutma +0.25 ns; GRT sonrası 153 anten ağı onarım bekliyordu). s4: yalnız router'ın
  anten onarımı (koşuyor).
- **K4:** Gemma3 1B'nin bir katmanı kart üstü yolundan (stok sürücü + LitePCIe DMA + çerçeveleme + kart)
  logitlerde kart modeliyle 262,144 / 262,144 bit-bit (yükleme 106 s, koşu 81 s; 134,722 DMA okuma TLP'si,
  8,460 MSI); tüm model koşuyor.
- Konteyner bu akşam yeniden başladı (arka plan işleri öldü, disk duruyor): B=4 Artix P&R (önceki deneme
  router2'de ~350 aşırı kullanılmış düğümde takılmıştı) beta 0.25 / seed 1 ile yeniden.

## YENİ: K4 — kart üstünün PCIe yolu stok LitePCIe sürücüsüyle simülasyonda; 4 gerçek hata bulundu (2026-10-07)

- **`hardware/fpga/board_sim.py`:** Acorn kart üstü, kart gerektiren parçalar değiştirilmiş hâliyle (PCIe hard IP →
  TLP portları, DDR3 → kart belleği modeli): LitePCIe uç noktası (128 bit), BAR0 master, iki DMA motoru
  (tanımlayıcı tabloları, buffering/loopback), MSI, LiteX bus/CSR'lar, FrameGate/FramePad/yükleyici ve kartın
  kendisi — hepsi birlikte Verilator'da (20 s derleme). Host: TLP seviyesinde bellek + root complex
  (tamamlamalar bölünüp yeniden sıralanıyor; LitePCIe'nin kendi test modeli, `litepcie_model.py`) ve stok
  kernel sürücüsünün modeli (`main.c`: halkalar, döngü kipi, kesme işleyicisinin sayaçları,
  read/write/poll/ioctl koşulları). `LitePCIeCardTransport` + `CardDmaBridge` + `RailNetPCIeDriver`
  değiştirilmeden üstünde koşuyor (kanalın syscall'ları enjekte edilen bir nesne).
- **Bulunan ve düzeltilen hatalar (gerçek kartta da olurdu):** (1) kart üstü DMA verisini okuyucunun kendi
  `source`'undan alıyordu — zincir zaten sürüyordu, hiçbir veri akmazdı → `dma.source/sink`; (2) LitePCIe'nin
  TLP paketleyicisi (2024.12 ve master) 3/4-DW başlık seçimini bekleyen TLP'den yapıyor: 64-bit adres + 4 GB'ın
  iki yanında halkalar → TLP'ler karışıyor → kart üstü 32-bit DMA adresi; (3) stok sürücü bir tamponu ancak
  sonraki bitince sayıyor (loop status'un index'i ilk tanımlayıcıda 0'a dönüyor) ve `poll()` POLLIN için >2
  tampon istiyor → tek tamponluk sonuç çerçevesi hiç okunmazdı → FramePad her çerçeveden sonra bir boş
  "kuyruk" tamponu, kanal poll yerine sürücünün sayaçlarını bekliyor; (4) `card_mem_write` çerçeve spacer'ların
  arkasındayken dönüyordu → sonraki yükleme kapıyı yeniden kuruyor, ilk katman karta hiç ulaşmıyordu →
  yükleyicinin kelime sayacı beklenir.
- **Ölçülen (simülasyonda):** gerçek halka (256 × 8 KB), 12 dispatch hepsi kesin. Spacer taraması: en az
  **3** gerekiyor (2 ile yükleme çerçevesi underflow'a gidiyor); 4 = 1 tampon pay. MMIO TLP'lerle: LiteX scratch
  0x12345678, kartın yetenek registerları BAR0+0x10000'de.
- **5. hata — yavaş host yarışı:** kapı çerçeve yazılmadan kurulunca (eski sıra) host 20,000 çevrim (200 µs)
  gecikirse DMA motoru yazılmamış tamponlara geçiyor, çerçeve kayboluyor. Artık çerçeve önce bütünüyle yazılıyor,
  sonra kapı kuruluyor (kurulmamış kapı motoru tampon sınırında tutuyor; önden okuma FIFO kadar < spacer);
  yüklemeler ≤64 tamponluk parçalarda. 1k/20k/200k çevrim gecikmede hepsi kesin.
- **Çerçeveleme 128 bit:** `WideFrameGate`/`WideFramePad` (32-bit sürümlerle kelime kelime aynı, aynı testler):
  dispatch **14,000 → 6,085 çevrim** (140 → 61 µs; 3 spacer ile 3,171).
- **64-bit adres hatası yalnız eşzamanlı trafikte:** halkalar 4 GB'ın iki yanında + dispatch sırasında yükleme →
  bozuk TLP; 32-bit ile aynı trafik kesin (`results/board_dma_cosim.json`, CLM-77).
- **DDR3 başlatması (gerçek donanım açığı, kapatıldı):** kart üstünde CPU yoktu → DDR3'ü hiçbir şey
  başlatmıyor/kalibre etmiyordu. Artık VexRiscv + LiteX BIOS (64 KB ROM; açılışta `sdram_init` + A7DDRPHY okuma
  seviyelemesi + bellek testi; konsol crossover UART `/dev/ttyLXU0`). BIOS burada derlendi (28 KB; litex-hub
  gcc-riscv64-elf-newlib + picolibc 2024.12). CSR tabanı 0xF0000000 → transport kart tabanını csr.csv'den okuyor.
- **K5 kartta:** Qwen2.5-0.5B'nin tüm ileri geçişi 12 tile'lı kart RTL'inde (Verilator): logitler kart modeliyle
  151,936/151,936 bit-bit, açgözlü token CPU ile aynı.

## YENİ: K7 — uzun bağlam: pencereli KV önbelleği bit-bit kesin, 32k'da 6× az bellek (2026-10-07)

- **Pencereli KV önbelleği:** Gemma3 1B'nin 26 katmanının 22'si yalnız son 512 token'a bakıyor; her
  katman her anahtarı tutuyordu (float64'te token başına 106 KB; 32k'lık tek sohbet 3.3 GB). Artık yerel
  katmanın önbelleği hiçbir sorgunun göremeyeceği anahtarları 8'in katları hâlinde düşürüyor
  (`KVCache.trim`, `start`/`window`). Düşen anahtar her satırda maskeli olduğundan softmax şeridine +0.0,
  ağırlıklı toplama ±0.0 ekliyordu; başlangıç 8'in katı olunca diğer anahtarlar şeritlerinde kalıyor →
  **bitler tam önbelleğinkiyle aynı** (testli; 1k–32k'da gerçek modelde de ölçüldü).
- **Ölçüm (`results/long_context_scaling.json`):** 32k'da KV 3,335 → 563 MB, adım 1,146 → 495 ms, dikkat
  721 → 123 ms; 32k bağlam bir token'a 1k'ya göre yalnız ~%25 ek maliyet.
- **Uzun prompt'lar** 512'lik parçalarla dolduruluyor (generate, spekülatif; skorlar (başlık, n, n) değil).
- **KV bütçesi:** `railnet serve --kv-cache-mb`; sığmayan istek bekliyor, hiç sığmayacak veya model
  bağlamını aşan istek 400 alıyor.
- **Gerçek uzun prompt taraması** (depo belgelerinden 611–3,011 token, açgözlü/örneklemeli; CLM-75): 8'in 8'i
  pencereli = tam önbellek, birlikte sunumda da aynı token'lar.
- **Ağ açıldı:** huggingface.co erişilebilir; Qwen2.5-0.5B-Instruct indirildi (K5).

## YENİ: K6 açıldı — kesin Stage B sky130'da DRC/LVS temiz; önek önbelleği; logprobs (2026-10-07)

- **K6 (CLM-74, YERLEŞTİRİLDİ/YÖNLENDİRİLDİ):** Docker olmadan sky130 akışı: OpenROAD/Magic/Netgen/Yosys
  litex-hub conda kanalından (2024-02 derlemeleri; libboost 1.73 Anaconda defaults'tan, fmt 8),
  sky130A PDK'nın gereken kısmı litex-hub open_pdks paketinden, OpenLane 2.0.8 PyPI'dan
  (`scripts/setup_sky130_tools.sh`). Kartın **kesin Stage B'si** (`StageBExact`, FP16'lı, paylaşılan
  rail belleği): 17,986 hücre, 0.233 mm², **Magic DRC 0, yönlendirme DRC 0, Netgen LVS 0, anten 0,
  9 köşenin hepsinde 50 MHz** (en kötü kurulum +0.15 ns, tipik köşe ~100 MHz), 9.4 mW. Atlanan:
  KLayout (kurulu değil; GDS'i Magic yazıyor), IR düşümü ve LEF anten-özellik kontrolü (OpenLane
  2.0.8'in bu OpenROAD'da olmayan iki çağrısı). Tam tile için lane akümülatörleri → SRAM makroları
  (efabless/sky130_sram_macros git ile alınabiliyor) sıradaki adım.
- **Tam tile, sky130 (sürüyor):** kartın tile'ı (paylaşılan kod çözücü/rail'ler, kayıtlı terim ve yazmalar,
  FP16) iki biçimde: akümülatörler flip-flop (125,499 hücre, 1.73 mm² hücre alanı; P&R sürüyor) ve
  **OpenRAM SRAM makrolarıyla** (`sram="sky130"`: lane başına 2 × sky130_sram_1kbyte_1rw1r_32x256_8;
  1.5 × 1.5 mm kalıp; P&R sürüyor). Makronun simülasyon modeli (aynı çevrimde yazılan kelimenin
  okunması tanımsız) gerçek bir bağımlılık yakaladı: Stage B'nin oku-ve-temizle'si aynı çevrimdeydi;
  makroyla temizleme bir çevrim sonraya alındı (FPGA yolu değişmedi). 14 tile testi modelle de geçiyor.
- **Önek önbelleği ölçümü:** 5 turlu Gemma3 sohbeti, 5. turun ilk token'ı 18.88 → 1.51 s, toplam 140.6 → 93.2 s.
- **Önek (prefix) KV önbelleği:** sohbetin bir sonraki turu yalnız yeni kısmı koşuyor; token'lar tüm
  prompt'unkiyle aynı (testli). `usage.prompt_tokens_details.cached_tokens`.
- **logprobs / top_logprobs / echo:** kesin logitlerden, `hostmath.log_softmax` ile her makinede aynı;
  parça parça puanlanan prompt bütününkiyle bit-bit aynı; lm-evaluation-harness'ın `local-completions`
  isteği biçiminde testli (veri setleri huggingface.co'dan geldiği için burada koşulamadı).
- **Tam yerel test takımı:** ~1,310 test; yalnız koşu sırasında `serve.py`'yi değiştirdiğim için iki
  HTTP testi karışık sürümle düştü (güncel kodla 13/13 geçiyor). GitHub CI hâlâ faturalandırma
  yüzünden başlamıyor.

## YENİ: Adım bütçesi — uzun prompt gelince üretenler donmuyor; iki makinede ölçüm (2026-10-07)

- **`max_step_tokens` (varsayılan 32, `railnet serve --max-step-tokens`):** adım başına en çok 32 satır —
  önce üreten dizilerin token'ları, kalan bütçe prompt parçalarına. Ölçüm (makine 2): 4 kullanıcı üretirken
  256 token'lık prompt gelince en uzun token aralığı **15.52 s → 1.88 s** (16'da 1.07 s), uzun isteğin ilk
  token'ı 16.0 → 17.1 s; token'lar her bütçede tek başınakiyle aynı (`results/serving_latency.json`).
  Toplam veriyi değiştirmiyor (8 kullanıcı 11.87 bütçesiz / 11.56 bütçeli).
- **Konteyner yeniden başladı, yeni makine:** Xeon 2.1 GHz, çekirdek başına **2 MB L2** (öncekinde 1 MB).
  Çekirdeğin token tabloları L2'ye sığınca toplu doğrusallar çok daha ucuz: 8 kullanıcı **11.56 tok/s**
  (makine 1'de 6.62), 8 dizilik adım 566 ms (997), AVX-512 kazancı 8/16 satırda 1.25×/1.37×. Sonuç
  dosyalarında artık CPU modeli ve önbellekleri var (`research/_host.py`); makine 1 sayıları
  `*_host1.json`/eski dosyalar, makine 2 `*_host2.json`/yeni dosyalar.
- **ECP5 14 tile (Stage B start kayıtlı) P&R durduruldu:** router2 18 iterasyonda taşma 6142 → 6571
  artıyordu (62,111 LUT4, 194/208 EBR; CLM-64'te 61,874). Hedef kart Artix-7; 14 tile ECP5 bu RTL ile
  doğrulanmadı. Artix-7 B=4 P&R'ı yeniden başlatılıyor (konteyner yeniden başlayınca öldü).

## YENİ: Sunucu 8 kullanıcıda 6.6 tok/s — yığılmış ileri geçiş + AVX-512 (2026-10-06, gece geç)

- **Yığılmış çoklu-dizi ileri geçiş:** motor her diziyi ayrı thread'de koşup her doğrusalda bariyerde
  buluşturuyordu (norm/GELU/artık dizi başına GIL altında). Artık `RailNetModel.run_layers_multi` tüm
  dizilerin satırlarını tek blokta koşuyor; yalnız dikkat dizi başına kendi KV önbelleği üzerinde
  (`Segments`). Satırlar ve her katmanın K/V'si dizi tek başına koşulduğundaki ile **bit-bit aynı**
  (testli; Llama ve Qwen'de de motor `generate()` token'larını veriyor).
- **AVX-512 8-token bloğu:** şerit başına tek 512-bit vektör (AVX2'de iki); çalışma zamanında CPU+OS
  desteğine göre seçiliyor, aynı IEEE toplamaları aynı sırada → aynı bitler (testli). Gemma3 1B 182
  doğrusal: 8 satır 0.834 → 0.740 s, 256 satır 26.3 → 23.4 s (`results/kernel_avx512_ab.json`); gate/up
  1.5×, down_proj kazançsız (tablo 885 KB > L2'nin yarısı).
- **Ölçüm (ÖLÇÜLDÜ, boş 4 vCPU):** 1/2/4/8 kullanıcı: 2.24 / 3.14 / 5.91 / **6.62 tok/s** (önce 2.0 / 2.6 /
  3.7-4.0 / 4.1); her isteğin token'ları tek başınakiyle aynı. 8 dizilik decode adımı 997 ms: doğrusallar
  777, dikkat 101, LM head 86, diğer host işi 39 (`results/serving_step_profile.json`).
- **CI:** f62da47'den itibaren GitHub Actions işleri **faturalandırma nedeniyle başlamıyor** (hesap ödemesi
  başarısız / harcama limiti). Kod hatası değil; kullanıcının GitHub → Settings → Billing & plans'ı
  düzeltmesi gerekiyor. `main` yalnız CI'da yeşil olan bd744c8'e fast-forward edildi.

## YENİ: Kızılelma hedefleri, RailNet Serve, kart üstünde tam token (2026-10-06, gece)

- **Büyük hedefler belirlendi (ROADMAP.md "Kızılelma"):** K1 sunucu, K2 kartta çok kullanıcı, K3 kart
  CPU'yu geçsin (toplam throughput), K4 donanımsız tam sistem doğrulama, K5 ikinci gerçek model ailesi
  (⛔ huggingface.co bu ortamda 403), K6 ASIC (⛔ Docker/OpenLane).
- **K1 — `railnet serve` (CLM-72, TESTLİ):** OpenAI uyumlu API (`/v1/completions`, `/v1/chat/completions`,
  SSE akış, stop dizeleri, `/v1/models`, `/health`), sürekli toplu işleme (`railnet/runtime/serving.py`):
  istekler adım sınırlarında katılıp ayrılıyor, doğrusallar tüm dizilerin satırlarıyla tek çağrıda. **Her
  istek, tek başına `generate()` ile alacağı token'ların aynısını alıyor** (açgözlü ve seed'li örnekleme;
  CPU yolunda, kart emülatöründe ve **toplu-geçişli kart üstü RTL'inde** test edildi). Seed verilmeyen
  örneklemeye seed atanıp yanıtta döndürülüyor. Gemma3 1B sohbet şablonuyla API'den "Ankara" dedi.
- **Softmax toplamı tanımlı sırada (HOST_MATH_VERSION 2):** satırın sonunda maskelenmiş anahtarlar
  toplamı değiştirmiyor → prompt bütün/parça/satır satır aynı bitler. Sunucu uzun prompt'ları adım başına
  256 token'lık parçalarla dolduruyor (token'lar değişmeden); spekülatif doğrulama artık satır satır
  dikkat gerektirmiyor.
- **K4 — güncel RTL'de tam token (CLM-73, SİMÜLE):** 182 doğrusalın hepsi kayıtlı akümülatör yazımı +
  kayıtlı Stage B başlatma + abort motoruyla: 262,144/262,144 logit emülatörle bit-bit aynı, token 607 CPU
  ile aynı, 70,146,617 çevrim/token. **Kartın kart üstü sürümü (iki saat, PCIe tarafı CDC FIFO'ları,
  AxisSkid) Verilator'da**: küçük katmanlarda Amaranth ile aynı sonuçlar, tam token'da da bit-bit aynı
  (70,155,352 çekirdek çevrimi/token: saat geçişi +%0.01).
- **Ölçülmeyi bekleyen:** Gemma3 1B'de eşzamanlılığa göre toplam tok/s (`research/serving_throughput.py`,
  boş makine gerekiyor); Artix-7 B=4 P&R'ı (K3 için; 1.94 M tel, yönlendirme sürüyor); ECP5 14 tile yeni
  RTL ile P&R; CLM-69 hash'i (softmax sırası değişti, host_cross_machine yeniden koşulmalı).

## YENİ: Seed'li örnekleme, kesin top-k, disk plan önbelleği (2026-10-06, akşam)

- **Örnekleme (CLM-70, DOĞRULANDI):** `generate()` yalnız açgözlüydü. Artık `temperature`, `top_k`,
  `top_p`, `seed` (CLI: `--temperature --top-k --top-p --seed`, kart yollarında da). Prosedür adım adım
  tanımlı (`railnet/runtime/sampling.py`): kesin top-k adayları, `z = logit/T`, `hostmath.exp`, top-p
  öneki, numpy PCG64'ten tek çekiliş → logitler makineden bağımsız olduğu için token'lar da: Gemma3 1B,
  seed 1234, 24 token üç CPU profilinde aynı. Top-k int8 LM head'in hata sınırından (`topk_rows`): k-ıncı
  en büyük alt sınıra ulaşan satırlar kesin hesaplanıyor — tam head'in top-k'sı; top-40 için ortalama
  128, en çok 298 satır (262,144 yerine). Açgözlü (T=0) varsayılan ve değişmedi.
- **v3 plan önbelleği (`railnet/runtime/plan_cache.py`):** planlar (Gemma3 1B: 2.76 GB, ~8 s 4 çekirdek)
  her koşuda yeniden kuruluyordu. Artık kullanıcının önbelleğinde (`~/.cache/railnet/plans`), türetildiği
  şeyin hash'iyle (artifact + rota haritası SHA-256'sı / `.rnmodel` bölüm hash'leri, şekil, yerel kütüphane
  kaynağı) saklanıyor ve sonraki koşularda dosyadan eşleniyor (mmap): rota kimliği açılmıyor, plan
  kurulmuyor, sayfalar dosyanın (paylaşılan, geri alınabilir). Tensörler rota kimliklerini ilk istendiğinde
  okuyor. `RAILNET_PLAN_CACHE=0` kapatır. Testler: sonraki koşu hiç rota haritası okumuyor, logitler aynı.
- **Konteyner yeniden başladı** (oturum ~3 saat boşta kaldı): seed-2 çifti (flushreg 311 / localx 454
  aşırı kullanımda, 44/32 iterasyonda takılıydı — muhtemelen yönlenmeyecekti) ve skid seed 3 öldü.
  Skid seed 1 **yönlenmedi** (173 iterasyon sonra tile 11 Stage B'de 7 aşırı kullanılmış tel; cihazın üst
  kenarı). Skid seed 3: 53.50 MHz — kritik yol `aborting` → durum makinesi → her tile'ın Stage B
  `_starting`'i → uzak FF'lerin senkron reset'i (18.7 ns'nin 18.0'ı yönlendirme). 24 tile Artix-7 iter 4'te
  (1,759) ~3 saatte ilerlemediği için durduruldu — açık araçlarla fizibilitesi açık.
- **Stage B başlatması hub'da ve her tile'da kayıtlı (grid.py `start_hub`/`start_t`, LOCAL_COPY):** tile'lar
  yine birlikte, 2 çevrim geç başlıyor; yoldaki başlatma `tile_busy` sayılıyor (abort onu da bekliyor).
  **Artix-7 12 tile aynı seed: 53.50 → 63.08 MHz** (host 105.46; açık araç zamanlaması, Vivado değil) —
  şimdiye kadarki en iyi 12 tile sonucu. Geçiş 2 çevrim uzun (in + R + 23); donanım takımı geçti (çevrim
  sayısı testleri güncellendi). Acorn modeli 0.80 → 0.90 tok/s (MODELLENMİŞ). ECP5 14 tile yeni RTL ile
  yeniden P&R ediliyor (önceki 63.01 MHz).

## YENİ: Host matematiği her makinede aynı bitler (2026-10-06, ikinci yarı)

- **Bulgu (ÖLÇÜLDÜ, diğer CPU'lar bu makinede emüle edildi):** doğrusallar kesin, LM head tanımlı sırada
  ama host'un geri kalanı numpy'ındı ve makineye bağlıydı. numpy'ın `exp`'i AVX-512'siz makinede
  değerlerin %4.7'sinde, `tanh` AVX2'siz makinede %26.6'sında, `power` %3.9'unda farklı son bit veriyor;
  `sin`/`cos` C kütüphanesinden (Linux ≠ Windows); dikkat çarpımları OpenBLAS'ın CPU'ya göre seçilen
  çekirdeğinde (Haswell/Zen ya da Sandy Bridge çekirdeğinde değerlerin %80–91'i farklı). Gemma3 1B'nin
  300 token prefill + 2 decode adımı sonrası gizli durumları üç profilde değerlerin **%98'inde farklı**,
  üç ayrı hash (`NPY_DISABLE_CPU_FEATURES`, `OPENBLAS_CORETYPE` ile emülasyon).
- **Çözüm (`railnet/hostmath.py`, `HOST_MATH_VERSION = 1`):** exp, tanh, GELU, RoPE'nin sin/cos/power'ı
  ve dikkatin iki çarpımı yalnız eleman bazlı IEEE işlemleriyle sabit sırada tanımlı (Cody–Waite + 13.
  derece Taylor; numpy'a göre 1–3 ulp; skorlar LM head'in 8 şeritli sırasında, ağırlıklı toplam anahtar
  sırasında). Yerel kütüphanede `railnet_host_*` aynı işlemleri aynı sırada yapıyor (AVX2, FMA yok) —
  numpy tanımıyla bit-bit aynı (her hizalama, özel değerler, önbellek görünümleri); numpy tanımı yedek.
- **Sonuç:** üç profilde tek hash (`bb5176a146fd1a88`; `results/host_cross_machine.json`).
  `tests/unit/test_hostmath.py` (9 test) farklı SIMD/OpenBLAS ortamlarında alt süreçte yeniden koşuyor.
  GELU tek yerel geçiş (× up), ağırlıklı toplam değer satırlarını sırayla okuyor (sütun sütun gezmek her
  satırda önbellek ıskalatıyordu). Host işi/decode adımı aynı düzeyde (yüklü makinede iç içe A/B: 1024
  bağlamda 29.9 vs 32.7 ms, 256'da 16.5 vs 14.4; 256 token prefill 1.45 vs 1.31 s). Bitler bir kez değişti
  (ulp düzeyi); 3 istemin 61 açgözlü token'ı numpy matematiğiyle aynı. CLM-69 (DOĞRULANDI).
- `main` = fb03ddc'ye ileri sarıldı (CI yeşil).

## YENİ: Tile başına aktivasyon kopyası, rastgele abort taraması (2026-10-06)

- **Artix-7 kritik yolunun kök nedeni bulundu (sentezlenmiş netlist'ten DOĞRULANDI):** yayıcı her
  tile'ın aktivasyon girişini tek kayıttan sürüyor; grid'in `x_q`'ları ve tile'ların `x_d`/`x_dd`'leri aynı
  bitleri tutuyor ve Yosys aynı flip-flop'ları birleştiriyor. 12 tile'lı kartın netlist'inde her tile'ın
  `x_q`/`x_d`'si ve her şeridin `r1_x`'i TEK net'ti: bir kayıt 36 şeridin hepsini besliyor, işaretin
  negasyonu tile 0'da bir kez hesaplanıp her şeridin toplayıcısına çipin öbür ucuna gidiyordu (kritik yol:
  tile 0 `r1_x` → tile 6 şerit 2 akümülatörü, 18.4 ns'nin 15.2'si yönlendirme, 54.17 MHz).
  `hardware/rtl/synth_attrs.py`: `LOCAL_COPY` bu kayıtları işaretliyor (`equivalent_register_removal="no"`,
  `keep` — Vivado okur); ECP5, Artix-7 ve kart dışa aktarma Yosys betikleri önce bu kayıtların
  flip-flop'larına `keep` koyuyor. Dışa aktarılan Verilog artık öznitelik taşıyor (önce `opt` birleştiriyor,
  `-noattr` işareti siliyordu) → Vivado da kopyaları görecek. Yeniden sentezlenen 12 tile: 12 ayrı `x_d`
  ve `r1_x` (önce 1), +1,400 FF. Testler geçti. **P&R sonucu bekleniyor** (Artix-7 12 tile, 54.17 MHz'e karşı).
- **40 rastgele abort, hepsinde sonraki dispatch'ler kesin (SİMÜLE):** kesik DMA (girdilerin %0–93'ü) ya da
  hiç okunmayan sonuçlar; B=1/2; kart belleği gecikmesi 1–40; saat geçişi var/yok. 40/40 kart boşta, sonraki
  iki dispatch bit-exact, model yüklü. Kullanıcının kayıtlı abort bitiş koşuluyla (919d4fe) + `resp_r`.
  `results/card_abort_fuzz.json`; iki örnek CI'da.
- **ECP5-85F'te 14 tile ABORT MOTORUYLA timing-temiz (P&R, ÖLÇÜLDÜ):** çekirdek 63.01 MHz, host 117.07 MHz
  (50/100 karşılandı; motorsuz 14 tile host'ta 98.79'da kalıyordu), 61,874 LUT4, 194/208 EBR, 43 DSP, seed 1.
  Önceki üç deneme yönlenmemişti. Aradaki değişiklikler: kullanıcının 919d4fe'si (abort bitişi kayıtlardan,
  `load_pending` tek kayıt), `resp_r`, tile başına aktivasyon kopyası — hangisinin etkili olduğu ayrıştırılmadı.
  Model: 1.047 tok/s (host işiyle 1.019), ECP5'in en iyi satırı. CLM-64/66 güncellendi.
- **Artix-7 12 tile (açık araçlar):** kopyalarla 54.17 → 55.93 MHz; sonraki yol flush darbesinin yayılımıydı →
  hub'da ve tile başına kayıtlı flush (seed 1: 50.36 MHz — yeni kritik yol: abort → çekirdeğin ready'si →
  aktivasyon CDC FIFO'sunun okuma işaretçisi, 18.0 ns yönlendirme). Tek seed sıralama için yetmiyor; seed 2
  koşuyor. `AxisSkid` (iki yuvalı AXI-Stream kayıt dilimi) CDC ile çekirdek arasına kondu; testler geçti.
- **Vivado için:** Acorn SoC'sinde kartın iki saati asenkron (`set_clock_groups`), senkronizörlerde `ASYNC_REG`.
  Dışa aktarılan Verilog artık öznitelik taşıyor ve kopyaları koruyor.
- **İlk token:** derlenmiş tensörler ayrıştırılmış önbellekten (dizi olarak) yükleniyor: 182 tensör 0.9–3.0 s
  (önce 1.7–5.5 s, gürültülü ölçüm).
- **Dikkat:** konteyner oturum boşta kalınca geri alınıyor (iki kez); P&R'ler ancak tur sürerken koşabiliyor.

## YENİ: Kullanıcı commit'lerinin incelenmesi, host işi 34.2 → 26.3 ms/token, kart için CLI (2026-10-05)

- **Kullanıcının 919d4fe / 16cb7f5 commit'leri çekildi ve incelendi.** CI kırmızıydı (yeni betikte ruff;
  Linux'ta mypy `ctypes.windll` / `msvcrt.get_osfhandle`'ı reddediyor) → düzeltildi, niyet korundu:
  - *Abort bitiş koşulu kayıtlardan* (grid_idle / owed / give_up bir çevrim eski): doğru, tek bir istisna
    hariç — vazgeçme çevriminde gelen bir DRAM yanıtı geri kalan borcu silip `mem_lost`'u yanlış
    kurardı. Bir yanıtı izleyen çevrim artık iptali bitirmiyor (`resp_r`). Abort/kart üstü/LitePCIe/kart
    tepesi takımları geçti (30 test). **P&R ile doğrulanmadı** — 14 tile abort'lu P&R yeni RTL ile koşuyor.
  - *`load_pending` tek kayıt:* yüklemenin ilk kelimesiyle aynı çevrimde gelen yazma artık bekletilmiyor;
    Acorn yükleme akışı kullanmadığı için (s_axis_load boşta) etkisi yok — yorumda yazıldı.
  - *Windows DMA beklemesi:* `sys.platform` bloğunda (mypy temiz); pipe olmayan tutamaçta süre sonuna dek
    dönmüyor.
  - *`preload` LM head int8 kopyasını başlatıyor:* `embedding.start_q8_head` ile (atılan tam LM head
    hesabı ve tüm istisnaları yutma kaldırıldı).
  - *`host_step_cost.py`:* int8 kopyanın kurulmasını yine bekliyor (kurulurken ölçülen adımlar tam LM
    head'i ölçüyordu, CPU'yu da kurulumla paylaşarak — kullanıcının 12 CPU'lu ölçümü bu yüzden 4× yavaştı);
    `host_ms_per_token` yine kod çözmenin gerçek maliyeti (int8 head), model bunu okuyor.
  - *`scripts/build_acorn_bitstream.py`:* `--rmw-reg` eklendi (XC7A200T'de P&R edilen 12 tile kart); burada
    Vivado'suz uçtan uca çalıştı (12 tile Verilog, SoC, Yosys denetimi ok, sürücü, csr.csv).
  - *`docs/HARDWARE_ACORN_SETUP.md`:* var olan komutlarla yeniden yazıldı (Linux host şart; sürücü
    yapıdan; `card-selftest`; `generate --litepcie`); durum açıkça: hiçbiri kartta çalışmadı.
- **Kart için yeni:** `railnet_acorn.write_driver` — SoC'ye özgü LitePCIe kernel sürücüsü,
  `DMA_BUFFER_PER_IRQ 1` ve 8 KB buffer ile (önceden elle düzenlenmesi gerekiyordu; test). `railnet generate
  <compiled> --litepcie DMA0 DMA1 CSR_CSV`: modelin tüm doğrusalları kartta (`ExactCardDevice`); kart RTL'i
  aygıtların yerine konarak test edildi, token'lar CPU yolununkiyle aynı. Kernel modülü burada derlenemedi
  (kernel başlıkları yok).
- **Host işi/token 34.2 → 26.3 ms (256 bağlam; 16: 30.7 → 28.1, 1024: 58.9 → 46.8), ÖLÇÜLDÜ:**
  - GELU'nun küpü `x**3` idi: numpy eleman başına `pow()` çağırıyor — 256 token'lık prefill'de GELU'nun
    147 ms'sinin 128'i. Artık `x * x * x` (PyTorch'un tanh GELU'su da böyle), yerinde (9 dizi yerine 2; aynı
    bitler). Bitler `pow`'unkinden ~1 ulp farklı; tüm yollar host kodunu paylaştığı için kesinlik
    karşılaştırmaları geçerli (exactness + unit takımları geçti).
  - **OpenBLAS çökmesi:** numpy'nin BLAS'ı dikkatin küçük çarpımlarını her çekirdekte koşuyordu; herhangi
    bir çekirdek meşgulse (başka program ya da çalışma zamanının kendi arka plan iş parçacıkları) iş
    parçacıkları birbirini bekliyor: 1024 bağlamda adımın host işi 20.8 → 143 ms (bir çekirdekte meşgul
    döngü), P&R yanında 596 ms. `railnet/blas.py` model oluşturulurken 1 iş parçacığı kuruyor
    (`RAILNET_BLAS_THREADS`; kullanıcının `OPENBLAS_NUM_THREADS`'ine dokunmuyor): yüklü/boşta 30–38 ms, 256
    bağlamda fark yok, CPU decode aynı (3.01 tok/s, aynı token'lar). Ayrıca **gizli durumlar artık çekirdek
    sayısına bağlı değil** (1 ve 2 iş parçacığı aynı bitler; 3 ve 4 farklı — prefill çarpımları iş
    parçacığı sayısına göre bölünüyor). `results/host_blas_threads.json`.
  - Model (MODELLENMİŞ): host işiyle 256 tile 11.1 → 12.1 tok/s, 64 tile 5.5 → 5.8, ECP5 14 tile 0.98.
- **CPU yolunun belleği tepe 5.1 → 3.9 GB (ÖLÇÜLDÜ):** süreç her tensörün rota kimliklerini (1.33 GB) v3
  planlarının (2.76 GB) yanında tutuyordu; v3 çekirdeği yalnız planı okuyor. Plan kurulunca rota kimlikleri
  bırakılıyor (`CompiledTensor.release_route_ids`; gerekirse derlenmiş dizinden/.rnmodel'den yeniden
  okunuyor) ve plan iş parçacığı her katmandan sonra belleği sisteme geri veriyor (glibc `malloc_trim`;
  0.7 GB). 8 token'lık decode sonrası: tepe 5,106 → 3,859 MB, son 3,776 MB, aynı token'lar
  (`results/host_memory.json`). `RAILNET_KEEP_ROUTE_IDS=1` eski davranış.
- **İlk token süresi:** bu konteynerde çok gürültülü (aynı ayarda 11–17 s); `preload`'un int8 kopyayı
  erkenden kurmasının TTFT'ye zararı ölçülebilir değil — kullanıcının değişikliği bırakıldı.
- **Bilinen sınır (yeni bulgu):** host'un transandantal fonksiyonları (numpy `exp`/`tanh`, libm) ve
  OpenBLAS çekirdek seçimi CPU'ya/işletim sistemine göre değişebilir → farklı makinelerde son bitler
  farklı olabilir. Kart-CPU token eşitliği aynı makinede geçerli; makineler arası bit eşitliği iddia edilmiyor.
- `main` → `89b0a93` (CI yeşil; kullanıcı commit'leri + düzeltmeler), force yok.

## YENİ: Kart iptali/kurtarma, kesin int8 LM head argmax'ı, geniş kalite örneği (2026-10-01)

- **Kart takılınca kurtarma (CLM-66, simülasyonda DOĞRULANDI + P&R):** CTRL bit 1 (yumuşak sıfırlama) bir
  sonraki CTRL yazımına dek *set kalıyordu* — sıralayıcılı kart CTRL'e hiç yazmadığı için çekirdek kalıcı
  sıfırda kalıyordu — ve yalnız geçiş FSM'ini sıfırlıyordu. Yarıda kalan bir katmandan sonra (DMA kesildi,
  sonuçlar okunmadı) programlama motoru hiç durmayan bir fetch'i bekliyor, hiçbir register yazımı kabul
  edilmiyordu: kart ancak FPGA yeniden yüklenerek kurtulurdu (eski RTL'de test edildi). Şimdi: darbe;
  çekirdek (FSM, tile'lar, yayıcı, toplayıcı) iptal boyunca sıfırda; resident motor sıralayıcıyı/fetch'i
  durduruyor, gelen aktivasyonları boşaltıyor, sonuçları ve borçlu DRAM yanıtlarını atıyor, 64 sessiz
  çevrimden sonra FIFO/çözücüleri temizliyor; yazmalar o zamana dek bekletiliyor. `REG_CARD_STATE` /
  `REG_CARD_PROGRESS` (0xA0/0xA4) kartın nerede olduğunu söylüyor; yetenek biti `abort`. Kart üstü: saat
  geçişindeki eski sonuçlar düşürülüyor; FrameGate/FramePad kesik çerçeveleri temizliyor; LitePCIe
  taşıyıcısı DMA'yı zaman aşımıyla yokluyor. Sürücü: `abort()`, `CardTimeoutError` ("1/4 çıkış grubunda,
  96 girdinin 48'i alınmış"), `load_resident` önceki çalışmanın bıraktığını iptal ediyor. 10 RTL testi
  (Verilator dahil) + kart üstü + taşıyıcı testleri; tüm donanım takımı geçti. 4 tile P&R: 94.88 MHz medyan
  (önce 94.18), +438 LUT4 (%2.7).
- **LM head'den kesin açgözlü token, int8 kopyadan (CLM-67):** satır başına ölçekli int8 tablo (302 MB, arka
  planda 4.7 s'de kuruluyor) + kanıtlı satır hata sınırı (artığın Cauchy-Schwarz'ı + h'nin int16 yuvarlaması);
  yalnız maksimumu taşıyabilecek satırlar (medyan 4, en çok 52) LM head sırasında kesin hesaplanıyor →
  tam LM head'in argmax'ı (eşitlikte ilk indeks). 198/198 durum ve açgözlü decode aynı; tek vektör 41.0 →
  25.6 ms, dört 97.3 → 42.5 ms (int8 geçişi bellek tabanında). `generate`, spekülatif ve çoklu dizi bunu
  kullanıyor. Kartlı host işi/token 49.7 → 39.1 ms: 256 tile 9.5 → 10.5 tok/s (modellenmiş).
- **CLM-36 geniş örnek (DOĞRULANDI):** 24 istem × 32 token, 24/24 aynı devam (768/768); 295 token'lık pasaj
  teacher-forced: top-1 295/295, perpleksite 26.0839258 vs 26.0839259.
- **CLM-65 (ÖLÇÜLDÜ, CPU):** kesin CPU yolu 2.80 tok/s; spekülatif 2.97 (1.06×); 4 dizi birlikte 5.65 (2.02×);
  tüm token'lar aynı.

## YENİ: Toplu geçişler (B token / ağırlık okuması) ve Gemma3 1B'nin tamamı kart RTL'inde (2026-09-30)

- **Tüm Gemma3 1B kart RTL'inde (CLM-61, DOĞRULANDI):** `hardware/rtl/verilator_sim.py` kartı Verilator ile
  derliyor (Amaranth simülasyonuyla aynı sonuç, aynı çevrim — test). 182/182 doğrusal gerçek ağırlıklarla
  yerleştirilen 12 tile'lı kartta (50,994,388 kelime, hepsi kodlu): logitler emülatörle **262,144/262,144 bit
  bit aynı**, CPU kesin yolunun BF16 bitlerinde 262,105, açgözlü token aynı (607); **70,031,100 çevrim/token**
  (4 tile uydurmasından %1.44 fazla). 22 dk kart geçişi, 106.5 k çevrim/s. MEASURED (simülasyon).
- **Toplu geçişler (YAPILDI, simülasyonda tam):** `batch=B` tile → grid → NoC toplayıcı → çekirdek →
  resident motor → sürücü → yetenek registerı (CAPS6 [22:26]). Her şerit kelimesi B akümülatör; Stage B
  rail'leri token başına bir kez yürüyor; host her girdinin B aktivasyonunu ardışık gönderiyor, motor tek
  geniş vuruşa topluyor; sonuçlar grup başına token token. Sürücü her token'a kendi blok-sabit ölçeğini
  veriyor, kısa partiyi sıfırla dolduruyor, 2-B çağrıları B'lik geçişlere bölüyor. Testler: B = 2/3/4, overlap,
  kodlu akış, kayıtlı terimler — her token altın modele eşit; Verilator = Amaranth çevrimi; B=4 geçişi 4 tekli
  geçişin < %60'ı. Grup maliyeti (4 tile, 256 rail, `research/card_batched_cycles.py`): overlap'le
  max(girdi + 8, Stage B); B=2'de Stage B sınırı 534 çevrim → girdisi ≥ 526 olan her grup (Gemma'nın hepsi)
  B=1 ile **aynı çevrimde iki token**.
- **Çoklu dizi çözme (`railnet/runtime/batched_generation.py: generate_batch`):** her dizi kendi iş
  parçacığında kendi KV önbelleğiyle; aynı doğrusala gelen çağrılar tek kart çağrısında toplanıyor. Emülatörde
  ve toplu kart üstünde (DMA baytları, iki saat) her dizi tek başına aldığı token'ları alıyor (test).
- **12 tile kritik yolu:** başlangıç darbesinin tüm Stage B akümülatörlerini temizlemesi kaldırıldı (ilk terim
  yükler). ECP5 seed 2: kritik yol artık programlama motorunun tile'lara yayını (16.24 ns yönlendirme,
  55.82 MHz). Yayın bir kayıt katmanına alındı (motor son yazma inene dek meşgul); P&R sürüyor.
- **Gerçek katmanda ölçüldü (CLM-62):** Gemma3 1B katman 0, 8 token'lık istemin gerçek girdileri, 12 tile
  kart (Verilator): token başına çevrim B=1/2/4: 2.69 M / 1.55 M (1.74×) / 0.98 M (2.75×); overlap ile 2.28 M /
  1.15 M (1.99×) / **0.58 M (3.91×)**; token başına kart belleği okuması B ile ters orantılı; hepsi emülatörle bit
  bit aynı. 4 tile uydurmasının 12 tile tahminiyle %0.5 içinde. 12 tile B=2 ECP5-85F'e sığıyor (207/208 EBR).
- **Spekülatif doğrulama (CLM-63):** `generate_speculative` — bağlamdan n-gram tahmini, son token + tahminler tek
  parça (tek toplu geçiş); `TransformerContext.row_exact` dikkat (parça satırları tek-token adımıyla bit bit aynı;
  onsuz 96 logit'in 75'i farklı). Gemma3 1B, 5 istem, 200 token hepsi `generate` ile aynı; geçiş başına 1.22
  (B=2) / 1.31 (B=4) token (öyküde 1.04, tekrarda 2.0) → B=4 kartta tek dizi decode ~1.28× (modellenmiş).
- **12 tile saat:** programlama yayını kayda alındı → **59.69 MHz** (seed 1; kritik: şerit akümülatör RMW, 13.5
  ns yönlendirme). Host saati 100 MHz'i 0.03 ile kaçırdı → yükleme FIFO seviyesi kayda alındı. Ardından
  `rmw_reg`: şerit yeni değeri kaydedip bir çevrim sonra yazıyor, iki yazma yönlendiriliyor (isabetler bir çevrim
  önce), geçiş +1 çevrim; testler + mutasyon kontrolü. P&R sürüyor.
- **Bekleyen:** ECP5 12 tile `rmw_reg` ve B=2 P&R; Acorn 12 tile overlap B=2 ve 24 tile; modelde toplu satırlar
  (P&R'li kart olmadan "pending").

## YENİ: Varsayılan 256 rail / 3 terim — ölçülerek seçildi, uçtan uca doğrulandı; kartta örtüşmeli geçişler (2026-09-29)

- **Karar (docs/RAILS.md, CLM-49/52):** 96/128/256/512/1024 rail × 3/4 terim, katman 0'ın 7 doğrusalı;
  her varyantın v3 sonucu bit bit kontrol, zamanlamalar dönüşümlü (sıralı koşular aynı ayarda %30'a
  varan fark verdi). 96/4 → 256/3: terim/ağırlık −%23, tek token 9.77 → 8.41 ms, prefill16 40.6 → 39.3,
  derleme 126 → 105 s, v3 plan −%20. 512/1024 prefill'de %12/%40 yavaş; 96/3 MLP'de kayıpsız değil.
- **Tüm model 256/3:** 182/182 kayıpsız, yükseltme yok, **708 s** (96: 1,141 s); terim/ağırlık 2.425 →
  1.881; kaynak bitleri 0 uyuşmazlık (dizin + .rnmodel); yoğun referansa 0/262,144, 26/26; v3 == v2;
  **decode 504 → 454 ms/token (−%9.9)**, ilk prompt (tüm planlar) 20.4 → 14.2 s, tokenler aynı.
  `compiled/` artık 256-rail; eski `compiled_r96/`.
- **Kart:** read-and-clear (geçiş = girdi + R + 20), `overlap=True` (grup başına girdi + 8, her rail
  sayısında), REG_PLAYER_GO 10-bit rail alanı (eski alan 256'yı 0 okuyordu; test 10/10 yakalıyor),
  Stage B'de rail çözümü okuma çevrimine alındı (ilk 256-rail kart 59.94 MHz ile kaçırmıştı).
  Tüm kart P&R: 96/4 72.87 MHz 16,982 LUT 104 EBR; **256/3 71.29 MHz 16,073 LUT 92 EBR**; örtüşmeli
  74.11 MHz 18,295 LUT 116 EBR. Gerçek Gemma satırları (16 × 1,152) resident kartta tam, 16/16 CPU ile
  aynı BF16 bitleri. Model tok/s (96/4, 256/3, 256/3+örtüşme): ECP5-85F 0.77/0.77/0.73; 64 tile 5.8/5.2/6.3.
- **Reddedilen fikir (ölçüldü):** blok memset yerine sadece yazılmayan slotları sıfırlamak daha YAVAŞ
  (dağınık yazımlar önbellekte kaçırıyor); geri alındı.
- **Codebook paylaşımı (CLM-54, YAPILDI):** iki tile bir codebook'u gerçek çift portlu EBR'den okuyor
  (`RouteDecoderPair`, `codebook_share=2`). İlk sentez belleği kopyaladı (çift başına 30 EBR): yosys,
  B portunun aynı adrese yazılırken eski değeri döndürmesini istiyor, DP16KD bunu portlar arası
  garanti etmiyor; B yazmaya "şeffaf" tanımlandı → 15 EBR. Tüm kart 256/3: **92 → 62 EBR**, 15,065 LUT4,
  73.27 MHz; örtüşmeli 86 EBR. ECP5-85F'e 12 tile (önce 9), model 0.77 → **0.97 tok/s**, artık kart
  belleği bant genişliği sınırlı. Sürücü host geçişlerinde codebook'u çift başına kuruyor; paylaşımdan
  habersiz sürücü yanlış sonuç veriyor (test).
- **Rota kimliği akışı ölçüldü (`research/route_id_entropy.py`):** bugün 13 bit/ağırlık; katman başına sabit
  genişlik 12.82 (−%1.4), tek çevrimde çözülebilen iki seviyeli kod 11.35 (−%12.7), order-0 entropi 10.44
  (−%19.7).
- **Kodlu ağırlık akışı (CLM-55, YAPILDI):** `ResidentWeightTop(route_code_short=10)`: rota kimliği 0+10 bit
  (katmanın en sık 1,024 rotası; sürücü codebook'u sıklığa göre diziyor) ya da 1+13 bit; katman başına tek
  sürekli bit akışı. `hardware/rtl/route_code.py: RouteCodeDecoder` FIFO ile çekirdek arasında çevrim başına
  bir vuruş çözüyor. Tüm model: **11.39 bit/ağırlık** (−%12.4). Gerçek Gemma satırları: 4,608 → 4,327 kelime,
  16/16 tam, aynı 8,327 çevrim. Tüm kart: 73.48 MHz, 16,668 LUT4 (+1,603), 62 EBR. İlk yapı 51.64 MHz'de
  kaçırdı (beat uzunluğu DSP çarpıcısına gitti + çözme ile çekirdek el sıkışması tek yol) → sabit tablo +
  kayıtlı çıkış. Host'un başlattığı grup (`REG_X_MODE`) kodu kapatıyor (test onsuz kırılıyor). Kodlayıcı ve
  kodsuz paketleme vektörel (8 M kimlik ~4 s; eskiden ağırlık başına Python döngüsü). Model: ECP5 0.97 →
  **1.05 tok/s** (yeniden hesap sınırlı), 256 tile 15.7 → **17.6**.
- **Demo yeni varsayılanla uçtan uca (235 s):** adım 2b eklendi — tam doğru CPU yolu " Paris.\n\nThe largest
  city in France is Paris." üretiyor, 389 ms/token (2.57 tok/s, exact fp64).
- **Kart kendini tanıtıyor (CLM-57, YAPILDI, 2026-09-30):** 0x60 `CARD_ID` + 0x64–0x7C `CAPS0–6` salt
  okunur registerlar: tile, şerit, rail, route_w, codebook derinliği/bankası/paylaşımı, kodlu akış, FP16, overlap,
  kelime genişlikleri, bellek boyutları, datapath. Sürücü bir kez okuyor (`card_caps()`); köprünün ya da
  `hw_caps=`'in verdiği yapılandırma özelliği kapatabilir/belleği küçük söyleyebilir, ama farklı geometri ya da
  kartta olmayan özellik HATA (önceden `codebook_share=1` sessizce yanlış sonuç veriyordu). `CardDmaBridge`
  genişlikleri karttan okuyor; `RtlSimBridge.hw_caps` artık RTL'in kendisinden. `export --exact-card` ölçülen
  kartı üretiyor; `docs/CARD_INTERFACE.md` register haritası düzeltildi (PLAYER_GO 10-bit, SEQ_SHAPE bit 24,
  SEQ_GO uzunluk, CTRL bit 7). 4 tile'lı kart registerlarla: 71.88 MHz, 16,338 LUT4, 62 EBR (kritik yol Stage B
  float yuvarlamasında; fark yerleşim gürültüsü). Model güncel yapıyla: ECP5 1.03 tok/s, 256 tile 17.2.
- **Seed oynaklığı ölçüldü:** aynı kart 5 seed: 71.68 / 72.70 / 73.22 / 73.50 / 75.19 MHz (medyan 73.22),
  kaynaklar aynı; model artık taranmış kartın medyanını kullanıyor (ECP5 1.05, 256 tile 17.6 tok/s).
  `pnr_harness.py --seed/--seeds/--router`.
- **Tek rail belleği (CLM-58, YAPILDI):** tile'lar Stage B'de aynı rail indeksini aynı çevrimde okuyor ve rail'ler
  yayınla yazılıyor → grid'de tek bellek. 4 tile: 62 → 59 EBR, 16,222 LUT4, 72.83 MHz. ECP5'e 14 tile
  (4 tile kaynaklarına göre; ölçülen 12 tile kart aşağıda). `export --exact-card` artık bunu içeriyor.
- **Model yerleştirilen kartta uçtan uca:** 256-rail/3-terim derleme, paylaşımlı codebook + tek rail belleği +
  kodlu akış, sürücüye yapılandırma verilmeden (registerlardan) — logitler emülatörle bit-bit aynı, tokenler aynı.
- **Artix-7 (LitePCIe'nin ECP5 PHY'si yok):** kesin kart Yosys synth_xilinx ile: tile başına 2,367 LUT + 7.25 BRAM36
  + 3 DSP → XC7A100T'ye 18, XC7A200T'ye 46 tile (yalnız eşleme; zamanlama yok, Vivado yok).
- **Artix-7 kart üstü (YAZILDI, derlenmedi):** `hardware/fpga/boards/railnet_acorn.py` — SQRL Acorn CLE-215+
  için LiteX SoC: LitePCIe (BAR0 → CSR, kart registerları BAR0+0x10000), DMA0 aktivasyon/sonuç, DMA1 → DDR3
  model yükleme (`CardMemoryLoader`), kartın ağırlık okumaları LiteDRAM native portundan kendi saat alanında,
  IRQ → MSI. Verilog/XDC/Vivado betiği üretiliyor; Yosys kartla birlikte ayrıntılandırıyor (tüm portlar doğru
  genişlikte). Vivado yok → bitstream/zamanlama yok. migen 2024 commit'ine sabitlendi.
- **12 tile'lı kart (CLM-56, KISMİ):** ECP5-85F'e SIĞDI ve YÖNLENDİRİLDİ (46,021 LUT4 %55, 178/208 EBR, 37 DSP;
  router1 101 dk) ama **37.94 MHz** (hedef 62.5): kritik yol kodlu akış çözücüsündeki 12 kademeli zincir (id t, kendinden
  önceki her id'nin uzunluğunu bekliyordu). Düzeltme: vuruş biçimi **bayraklar başta** — id başlangıcı bayrakların
  popcount'u, zincir yok; bit sayısı aynı (gerçek dilim 4,327 kelime, 8,327 çevrim, tam). Yeni RTL ile 12 tile P&R
  (paylaşımlı rail'lerle) SÜRÜYOR. Model: yerleştirilen kart "zamanlama tutmadı" olarak kayıtlı, ECP5 satırı 4 tile tahmininde.
- **Stok LitePCIe sürücüsü için çerçeveli DMA:** sürücü 8 KB'lık tam arabelleklerle halkada çalışıyor, DMA önden okuyup eski
  arabellekleri gönderiyor, arabellekten kısa sonuç hosta ulaşmıyor. Kart üstüne `FrameGate`/`FramePad`, hosta
  `LitePCIeCardTransport` (başlık+seq+sayı; silahlanan çerçeve bir kez; eski/tekrar/dolgu atılır; sonuçlar tam arabellek).
  ioctl kodları sürücü başlığı gcc ile derlenerek doğrulandı. Migen simülasyonu + taşıyıcı üzerinden RTL kartta katman tam.
  Gereksinim: çekirdek modülü `DMA_BUFFER_PER_IRQ 1` ile. Kartta koşmadı.
- **12 tile, yeni çözücü + paylaşımlı rail (CLM-56):** 47,012 LUT4, 167/208 EBR, **56.96 MHz** (hedef 62.5; eski 37.94).
  Kritik yol yine 12 tile'ı besleyen tek çözücü (17.56 ns, 13.78'i yönlendirme). Tek başına çözücü: 4 tile 2,431 LUT4 /
  106.8 MHz, 12 tile 14,864 LUT4 / 63.6 MHz — ölçeklenmiyor. Kelime penceresi denemesi: 8,812 LUT4 ama 38 MHz (geri alındı).
  Model artık yerleştirilmiş kartı ulaşılan saatinde kullanıyor: ECP5-85F **0.82 tok/s** (önceki 1.11, 4 tile tahminiydi).
  50 MHz hedefli 12 tile P&R sürüyor (zamanlama-temiz kart için).
- **12 tile zamanlama-temiz (CLM-56 DOĞRULANDI, 2026-09-30):** 50 MHz'e yerleştirilen aynı kart yönlendirme sonrası
  **62.89 MHz** (her iki saat PASS): 47,885 LUT4 (%57), 167/208 EBR, 37 DSP. Kritik yol hâlâ tek çözücü (15.9 ns,
  12.59 yönlendirme), 62.5'e %0.6 pay. Model ECP5-85F: **0.90 tok/s** (0.82 idi), hesap sınırlı.
- **Grup başına çözücü (YAPILDI, `route_code_groups`):** her 4 tile'a bir `RouteCodeDecoder`, kendi akışı (lane'ler, kart
  kelimesi başına G lane), getirme motorunda kanal başına sayaç + FIFO, ortak port (düşük indeks önce), sıralı yanıtlar için
  etiket FIFO'su; `REG_CODE_LEN` (0x80+4(g−1)); yeni akışta kanallar boşaltılıyor (test onsuz kırılıyor); CAPS6 [18:22].
  12 tile / 3 grup, 96 gerçek satır: 96/96 bit-exact; 14,814 döngü (kodsuz/tek çözücü 14,808). Yerleşim sonrası:
  45,751 LUT4 (tek çözücü 47,885), EBR aynı (FIFO'lar LUT RAM'e). 12 tile P&R'si sürüyor (62.5 hedefli koşu çok yavaş
  yönleniyor; 50 MHz hedefli, seed 1 koşusu da başlatıldı).
- **P&R kaydı düzeltmesi:** zamanlamayı kaçıran ama yönlenen tasarımın saatleri ve kritik yolları artık sonuçta
  (`parse_nextpnr_critical_paths`); eski 12 tile koşularında kaybolmuştu (aynı adlı sonraki koşu log'u ezmişti).
- **Artix-7 açık araçlarla P&R (openXC7, YENİ):** nextpnr-xilinx kaynaktan derlendi, xc7a200t-fbg484-3 (Acorn CLE-215+)
  chipdb'si Project X-Ray veritabanından üretildi (`research/artix7_card_pnr.py`). 4 tile kesin kart: yönlendi,
  **61.19 MHz** çekirdek (75 hedef), 114.6 MHz host; 14,229 LUT, 31 RAMB18 + 14 RAMB36, 13 DSP; kritik yol Stage B
  yuvarlama (16.3 ns, 12.4 yönlendirme). Açık kaynak zamanlama modeli — Vivado imzası değil. 12 tile / 3 grup ilk denemede
  (seed 1, 75 MHz) yönlenemedi (42 aşırı kullanılan tel); seed 2 / 62.5 MHz sürüyor. Araçlar /home/user/openxc7 altında
  (konteyner geçici; yeniden kurulum: nextpnr-xilinx klon + prjxray-db sparse artix7 + meta, cmake -DARCH=xilinx,
  pypy3 bbaexport ~1.5 dk, bbasm).
- **Stage B float dönüşümü 4 aşama (CLM-60, YAPILDI):** `IntToFp32Pipe`'ın son aşaması (118-bit normalize kaydırma +
  sticky OR + yuvarlama taşıması) normalize ve yuvarla+paketle olarak ikiye bölündü. 4 tile ECP5, seed 1/2/3:
  69.70/78.57/73.46 → **81.39/90.51/88.37 MHz** (medyan 73.46 → **88.37**, +%20), 16,264 LUT4, 7,587 FF (+516), 59 EBR.
  Artix-7 (açık araç): 61.19 → 71.41 MHz. Geçiş bir döngü uzun (girdi + R + 21; katman uyumu grup başına +280).
  Model: 64 tile 5.3 → 6.4 tok/s, 256 tile 17.8. Yeni kritik yol: ECP5'te codebook EBR çıkışı (clk→Q 4.26 ns,
  çıkış kaydı yok) → terim çözme → akümülatör bellek adres mux'ı (12.3 ns); Artix-7'de kodlu akış çözücüsünün döngüsü.
- **Kayıtlı rota terimleri (`term_reg`, YAPILDI, CLM-60):** çözülen terimler kulvarlardan önce kaydediliyor, x bir döngü
  daha bekliyor, top'un drain'i ızgaradan (`drain_cycles`). 4 tile ECP5 seed 1/2/3: **95.17/91.67/94.18 MHz** (medyan
  88.37 → **94.18**), 16,418 LUT4, 7,740 FF, 59 EBR. Kritik yol artık akümülatör belleğinin kendi oku-değiştir-yaz'ı
  (10.5-10.9 ns). Karta (export --exact-card, demo, as-placed testi, Artix-7) eklendi. Model: 64 tile **6.8 tok/s**.
- **Çözülmüş vuruş FIFO'su (YAPILDI):** çözücüler artık çekirdeğin el sıkışmasını görmüyor (Artix-7'de `take` tüm
  çözücülere çipin öbür ucuna gidiyordu); 4 girişli FIFO, yeni akışta boşaltılıyor (sondaki dolgudan "hayalet" vuruş
  çözülebilir). Döngü maliyeti ölçülemeyecek kadar küçük.
- **Artix-7'de 12 tile (açık araç):** yönlendi, **58.98 MHz** (41,000 LUT, 91 RAMB18 + 38 RAMB36, 37 DSP; yerleştirici
  yoğunluğu 0.3). Varsayılan yoğunlukta iki yerleşim yönlenemedi; saati açık yerleştiricinin kalitesi belirliyor
  (`results/artix7_card_pnr_t12_attempts.json`). 24 tile denemesi sürüyor.
- **Sıradaki:** tüm düzeltmelerle 12 tile ECP5 (yerleşim sonrası tahmin 65.66 MHz; yönlendirme sürüyor) → CLM-56/model
  ECP5 satırı; Artix-7'de 24 tile; akümülatör oku-değiştir-yaz döngüsü (4 tile'ın yeni kritik yolu); gerçek kart.

## YENİ: Tam model yeni derleyiciyle 19 dk, birebir aynı; CPU yükü altında decode 2.75× hızlı; rail sayısı ödünleşimi (2026-09-26, ellinci tur)

- **`main` güncellendi:** kullanıcı onayıyla `main` bu dala ileri sarıldı (`70c61e9..365fa65`, force yok).
- **Tam yeniden derleme:** 182/182 PASS, **1,141 s** (4 iş); her artefakt (sha256) ve rota-kimliği dosyası
  kayıtlı derlemeyle bayt bayt aynı (`results/full_compile_v4.json`). Eski derleyicilerin tüm model için
  kontrollü süresi bu makinede yok (tahmin ~4–6 saat); hızlanmanın kontrollü ölçümleri tensör başına.
- **Bulunan sağlamlık sorunu:** bir çalışmanın çekirdek süreleri başka süreç koşarken 20–80× yavaş çıktı.
  Kontrollü: tek `yes` süreci varken kesin decode 390 → **1,445 ms/token**. Neden: libgomp boşta kalan
  iş parçacıklarını çağrılar arasında döndürüyor (GOMP_SPINCOUNT 300,000) ve çalışanları eziyor.
  Çözüm: kütüphane yüklenmeden `GOMP_SPINCOUNT=1000` (kullanıcı bir bekleme politikası seçmediyse) +
  satır döngülerinde `schedule(guided)` (satırların aritmetiği aynı). Yük altında **525 ms**, boşta aynı
  (gürültü içinde), tokenler aynı (CLM-50, `research/openmp_contention.py`).
- **Rail sayısı ödünleşimi (CLM-49):** 96 → 128 → 192 → 256 rail'de terim/ağırlık %9–10 / %14–19 /
  %17–23 azalıyor (down_proj çekirdeği 3.06 → 2.85 → 2.52 → 2.53 ms); kartta geçiş = girdi + 2 × rail +
  24 çevrim (48/96/192'de ölçüldü); kiremit alanı sabit (rail'ler blok RAM'de). Varsayılan 96 kaldı;
  karar verisi hazır. İlk koşu, zamanlamaları eşzamanlı yük altında alındığı için atıldı.
- **Küçükler:** `CompiledTensor` terim tabloları vektörel (gerçek artefaktlarda döngüyle aynı diziler);
  artımlı onarım izi yönlendiriciyi yeniden üretemezse uyarı verip tam yeniden yönlendirmeye düşüyor.
- Tam paket 1163 geçti, 10 atlandı. `main` 0b382f9'a ileri sarıldı (CI yeşil).
- **İlk token 18.4 → 11.6 s (CLM-51):** `build_plans_ahead()` v3 planlarını arka planda katman katman
  kuruyor; planı hazır olmayan doğrusal katman v2 çalıştırıyor (aynı bitler). `generate()` varsayılan
  olarak yapıyor. İlk ~4 decode adımı 1.1–1.6 s (planlar kurulurken), sonra ~0.4 s; ilk token + 8
  adım 21.8 → 18.2 s; tokenler aynı. Tembel katman listesine kilit (her katman bir kez yükleniyor).
- **FP16'lı kartın tamamı P&R (CLM-46):** 17,635 vs 17,537 LUT4 (+%0.6), aynı EBR/DSP, iki saat de
  karşılanıyor (çekirdek 66.0 / 64.1 MHz). fp32 yolunun bu Xeon'da yavaş olduğu belgelendi.

## YENİ: Derleyici ~3× hızlı (artımlı onarım denemeleri) + FP16 kiremidi P&R (2026-09-26, kırk dokuzuncu tur)

- **Önce ölçüm (CPU çekirdeği):** v3 adım döngüsü bu CPU'da pratik sınırında — AVX-512 gather 2.5×
  YAVAŞ (9.7 vs 3.9 ns/adım; bu Xeon'da gather mikrokodu yavaş, fp32 çekirdeğin yavaşlığıyla aynı
  neden), movzx/karışık/bayt-ofset varyantları 3.6–4.1 ns; mevcut döngü (3.5 ns) en iyisi. Değiştirilmedi.
- **Derleyici profili (k_proj):** 34.1 s'nin 20.4 s'si açgözlü yönlendirici (14,946 çağrı), neredeyse
  tamamı tek rail değiştiren onarım denemeleri — her deneme ~2,800 hedefin hepsini yeniden
  yönlendiriyordu.
- **Çözüm (kesin):** yönlendirici hedef başına çalışır; rail j'yi c ile değiştirmek bir hedefin
  rotasını ancak (a) rota j'yi kullanıyorsa, (b) c bir adımda seçilen rail'i yeniyorsa (daha küçük
  hata ya da eşit hata ve j daha küçük indeks), (c) durduğu adımda c'nin hatası |r| − 1e-12'nin
  altındaysa değiştirebilir. `_GreedyTrace` her onarım çağrısında bir kez adım adım artık/rail/hata
  kaydeder (yönlendiricinin artıklarını bit-bit yeniden üretir), denemede yalnız etkilenen hedefler
  (%2–5) yeniden yönlendirilir; puan tüm dizi üzerinden eskisi gibi hesaplanır → her kabul/ret aynı.
  Ayrıca onarım döngüsü atılacak rota tablolarını kurmak yerine yerel aramanın dizilerinden sayıyor
  (`exact_route_count`).
- **Ölçüm:** k_proj 29.7 → **9.5 s**, q_proj 22.1 → **7.3 s** (orijinal Python derleyiciye göre 23×);
  raylar ve rotalar aynı. Testler: her deneme tam yeniden yönlendirmeyle aynı (eşitlik tuzaklı
  girdiler, iki biçim), tüm derlemeler kısayol açık/kapalı aynı, sayım = tablo sayımı (CLM-48).
- **FP16 kiremidi P&R (CLM-46):** `yowasp-nextpnr-ecp5` PyPI'dan kuruldu. Aynı oturumda: 3 şerit
  71.3 MHz / 3,557 LUT4 (yalnız-BF16 71.0 / 3,535); 4 şerit 71.0 / 3,874 (73.6 / 3,854) — FP16'nın
  bedeli ~20 LUT4 + 15 FF, DSP/BRAM aynı, Fmax farkı tek tohum gürültüsü içinde. Kartın tamamı P&R
  edilmedi.
- Tam paket 1160 geçti, 10 atlandı.

## YENİ: LM head tanımlı sırayla — 9× hızlı, makineden bağımsız logit; kesin decode 355 ms/token (2026-09-26, kırk sekizinci tur)

- **Ölçüm önce:** 182 doğrusal model sırasıyla (tüm planlar soğuk) 271 ms/token, sıcak 221 ms; 1/2/4
  iş parçacığında 815/435/271 ms → çekirdek komut sınırlı, plan bant genişliği sınırlı DEĞİL (önceki
  turun notu düzeltildi). Python yükü ~10 ms. En büyük kalem LM head'di (~270 ms): her token 2.4 GB
  float64 yazıp okuyan dgemv, üstelik sırası tanımsız (BLAS derlemesine, bloklamasına, iş
  parçacığı sayısına bağlı → logitlerin son bitleri makineye bağlıydı).
- **Çözüm:** LM head sıra sürümü 1 — p_k (k=0..7) +0.0'dan başlar, i ≡ k (mod 8) için artan i ile
  fl(E·h) ekler (çarpım ve toplam ayrı yuvarlanır, FMA yok); logit = ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7)).
  `railnet_lm_head_fp64` BF16 tabloyu olduğu gibi okur (4 satır birden, AVX2); `lm_head_reference`
  aynı tanım numpy'de (kütüphane yoksa da LM head bu, ~2.4–4 s).
- **Doğrulama:** referans = düz Python float'larıyla yazılmış tanım (her parçalamada); çekirdek =
  referans (NaN olmayan her logit bit-bit, NaN'lar aynı yerde — NaN işaret/yükü IEEE 754'te donanıma
  bırakılmış) BF16 ve FP16'da, 8'in katı olmayan genişlikler, özel değerler, 0 × Inf; iş parçacığı
  sayısı ve parçalama hiçbir şeyi değiştirmiyor. Gerçek tabloda çekirdek = referans bit-bit; dgemv'e
  göre en büyük fark en büyük logitin 9.5e-16'sı, açgözlü token aynı.
- **Ölçüm:** LM head 302.8 → **33.2 ms** (9.1×); kesin decode 678 → **354.9 ms/token (2.82 tok/s)**
  — günün başındaki 1,539 ms'ye göre 4.3×. Tüm model yine: 0 / 262,144 logit biti (ray vs yoğun),
  26/26 katman, aynı 8 token; v3 = v2 bit-bit. Tam paket 1048 geçti, 10 atlandı.
- **Dürüst not:** SAYISAL DEĞİŞİKLİK — bugünden önce kaydedilen tüm logitler dgemv ile üretildi; son
  bitleri bugünkülerden farklı (<1e-15 bağıl). Ray-yoğun eşitliği etkilenmez (tüm backend'ler aynı
  LM head'i kullanıyor).
- **İlk token süresi (TTFT) 31.4 → 18.0 s:** profil — rota kimliklerini numpy ile açmak 13.1 s (numba
  yok), 182 v3 planını kurmak 11.1 s. `railnet_unpack_route_ids` (tüm çekirdeklerde, doğrudan uint16;
  1–25 bit genişlikte bit-bit referansla aynı) ve planlayıcının rota başına etkin terim tablosu (katman
  başına ~0.41 → ~0.28 s). Ortam notu: bu VM'de numpy'nin varsayılan huge-page madvise'ı büyük dizilerin
  ilk dokunuşunu ~10× yavaşlatıyor (huge page de alınamıyor); `NUMPY_MADVISE_HUGEPAGE=0` ile 15.6 s.

## YENİ: v3 planı şerit-zamanlamalı — %16 daha az bellek, doğrusallar ~1.3× hızlı, bitler aynı (2026-09-26, kırk yedinci tur)

- **Sorun:** v3 planı sabit 8'li gruplar (grup en uzun rail'ine dolduruluyordu) + satır boyu bir
  eşlik şeridi kullanıyordu: Gemma3 1B'de planın %25.6'sı dolgu; satırın baskın rail'i (terimlerin
  ~1/7'si) diğer şeritleri boşta bırakıyordu.
- **Çözüm:** 9 şerit rail'lerini gruplar boyunca art arda çalıştırır; grup sonunda şerit
  akümülatörünü yazar ve +0.0'dan yeniden başlar ya da dokunulmadan sürer (tamamı-0/tamamı-1
  maskeyle bit düzeyinde AND → her iki durumda da bitler kesin). Satırlar ikişerli blok: bir
  satırın baskın rail'i diğer satırın işinin yanında koşar. Rail'ler en uzun önce liste-zamanlanır;
  grup, kalan en kısa rail bitince biter ve 3/2 içindeki şeritleri de alır (5/4, 2/1, 1/1 ölçüldü,
  daha yavaş).
- **Ölçüm (boş VM, art arda, katman 0 × 26):** plan 6.57 → **5.50 bayt/ağırlık** (182 plan 4.50 →
  3.81 GB); decode 270.4 → **201.2 ms** (ikinci koşu 210.0); 16 token prefill 1,260 → 1,030 ms.
  65,535 adımdan uzun bir liste (eskiden v2'ye düşüyordu) artık gruplara yayılıyor.
- **Doğrulama:** v1 ile bit-bit (saldırgan terim tabloları, tek sayıda satır, 32,766 rail = en büyük
  16-bit yuva, tekli ve toplu çekirdek); tüm model float64 logitleri v2 ile aynı, yoğun referansa
  karşı 0 / 262,144. Uçtan uca decode 705 → 678 ms/token. (DÜZELTME, kırk sekizinci tur: "doğrusallar
  plan baytıyla sınırlı" yanlıştı — kontrollü ölçümde soğuk 271 ms, sıcak 221 ms ve iş parçacığıyla
  ölçekleniyor: komut sınırlı.)

## YENİ: v3 tüm modelde uçtan uca + kesin decode 2.2× hızlı (LM head yerel) (2026-09-26, kırk altıncı tur)

- **Tam derleme bitti:** 182/182 tensör PASS (bu makinede, yeni derleyiciyle). `reproduce_gemma.py
  --backend auto` (lean değil → tüm doğrusal katmanlar v3): 0 / 262,144 logit biti farklı, 26/26
  katman, 8 açgözlü token aynı, 182 v3 planı (4.50 GB) → `results/gemma_repro_v3.json`.
  `research/v3_full_model_identity.py`: tüm modelin float64 logitleri v3 ve v2'de bit-bit aynı
  (0 / 262,144) → `results/v3_full_model_identity.json`.
- **Profil:** bir kesin decode adımı ≈ doğrusallar ~370 ms + LM head 640–800 ms; LM head'in ~%90'ı
  numpy'nin 262,144 × 1,152 BF16 gömme tablosunu tek çekirdekte float64'e çevirmesi (dgemv parça
  başına ~7 ms).
- **Çözüm:** `railnet_u16_to_f64_lut` — numpy çözücüsünün kurduğu 65,536 girişli tablo üzerinden,
  tüm çekirdeklerde; dgemv aynı double'ları alır → logitler yapı gereği ve testle bit-bit aynı
  (65,536 desenin tümü, iki biçim, NaN yükleri dahil; gerçek tabloda da). 302 MB parça tamponu
  token'lar arasında tutuluyor. `_bits_to_f64` büyük dizilerde aynı yolu kullanıyor.
- **Ölçüm (aynı VM, 8 token):** kesin fp64 **1,539 → 706 ms/token** (0.65 → 1.42 tok/s), fp32
  6,614 → 4,339, yoğun referans 4,680 → 3,118; metin her seferinde aynı. LM head tek başına
  (numpy yedek yolu 2,115 ms) → 322 ms; decode içinde ~280 ms. OMP_WAIT_POLICY=passive LM head'e
  ~40 ms kazandırıp doğrusalları ~50 ms yavaşlattığı için ayarlanmadı (CLM-47).

## YENİ: Kesin kart FP16 rail'leri de çalıştırıyor (2026-09-26, kırk beşinci tur)

- **Sorun:** FP16 modeller CPU'da uçtan uca kayıpsız çalışıyordu ama kesin kart (bf16w) yalnız BF16
  rail'lerini çözüyordu; FP16 model karta yüklenemiyordu.
- **Çözüm (RTL):** `StageBExact(fp16_rails=True)` FP16 rail'i de çözer (5 bit üs, 11 bit anlamlı
  kısım, alt-normaller üs 1'de); tamsayı toplam aynı kalır, tek yuvarlama son float32. Biçim katman
  başına `REG_RAIL_EXP_BASE` (0x2C) bit 8 ile seçilir; ölçek 2^(base − 25). Seçenek varsayılan
  kapalı ve o zaman üretilen RTL öncekiyle aynı (yayınlanmış P&R geçerli). FP16'lı yapı P&R
  edilmedi (Stage B çarpanı 3 bit geniş).
- **Sürücü/emülatör/altın model:** `_set_rail_format` biti yalnız biçim değişince yazar (tüm FP16
  model için +1 CSR yazması); `hw_caps` `fp16_rails` içermiyorsa FP16 rail'i reddeder.
  `RAIL_FORMATS`, `rail_parts(..., fmt)`, `Bf16wCardEmulator` (FP16 bandı 13, BF16 16).
- **Testler (CLM-46, SIMULATED):** kiremit testleri 19/19 (FP16 altın modele eşit, tüm fp16
  aralığı; ölçekli çıktı kesin rasyonel toplamın float32 yuvarlaması; tek kiremit BF16 → FP16 →
  BF16); kart üstünde derlenmiş FP16 model (ağırlıklar BF16 değeri değil) emülatörle bit-bit aynı
  logit, kesin CPU yolunun BF16 bitlerinde, açgözlü tokenler aynı; yalnız-BF16 kart reddediyor.

## YENİ: Derleyici ~7.5× hızlı, çıktı birebir aynı (2026-09-26, kırk dördüncü tur)

- **Profil (gerçek k_proj):** sürenin %68'i açgözlü yönlendirici (`greedy_routes`, numpy; her
  terimde hedef × rail hata matrisi; tensör başına ~15 bin çağrı), %25'i kapsamlı rota araması
  (Python sözlük aramaları).
- **İkisi de yerel kütüphanede:** `railnet_greedy_routes` (rail'ler üzerinde AVX2; çağrı başına
  numpy 17.9 ms → 0.9 ms) ve `railnet_exhaustive_routes` (Python sözlüğü gibi anahtarlanan açık
  adresli tablo: float64 eşitliği, 0.0/-0.0 tek anahtar). Numpy/Python sürümleri referans olarak
  kaldı; kütüphane yoksa onlar çalışır. Yaklaşık değil: tüm eşitlik kuralları birebir (eşit
  hatada ilk rail, |r−v| == |r+v| ise +, 1e-12 eşiği, çift tablosunda ilk ekleme, aşama ve sözlük
  sırası).
- **Ölçüm** (`research/compile_speed.py` → `results/compile_speed.json`, aynı yük altında art arda):
  k_proj 222.4 → **29.7 s**, q_proj 168.6 → **22.1 s**; raylar ve tüm rotalar aynı. Tam mantisli
  FP16 çalışması 1,350 → 149.5 s. Arka plandaki tam model derlemesi yeni kodla yeniden başlatıldı
  (`--resume`).
- **Testler:** `test_greedy_routes_native.py` (23), `test_exhaustive_routes_native.py` (101): çıktılar
  (rotalar, işaretler, artık double'lar, sözlük sırası) eşitlik tuzaklı girdilerde her iki biçimde
  birebir; yerel yollar kapalıyken tüm derleme aynı. Tam paket 1014 geçti, 11 atlandı.

## YENİ: FP16 kayıpsız derleniyor (EXPERIMENTAL) — rail codec'leri (2026-09-26, kırk üçüncü tur)

- **Sorun:** derleyici yalnız BF16 ve INT8 derliyordu; FP16 `NotImplementedError`. Rail öğrenici,
  rota araması ve onarım geçişleri ~80 yerde BF16 yardımcılarına sabit bağlıydı.
- **Çözüm:** `railnet/rails/codec.py` — biçim yalnız codec üzerinden girer (çöz, kodla, kesinlik);
  `use_codec(...)` ile tensör başına ayarlanır (contextvar). Varsayılan BF16 ve öncekiyle bit-bit
  aynı (BF16 codec'i 65,536 desenin hepsinde eski yardımcılara eşit; aynı taban ve rotalar).
  FP16'da kesinlik daha sıkı: float64 yeniden kurulum fp16 değerine **eşit** olmalı (işaretli
  sıfırlar ayrı), BF16'daki kesme kuralı değil.
- `compile_model(dtype="auto")` (CLI varsayılanı da) checkpoint'in biçimini alır, uyuşmayanı
  reddeder; `CompiledTensor`, `verify_against_source`, `verify_rnmodel_against_source` dtype'a göre
  çözer/denetler. `read_tensor_raw` artık F16'yı `assert` yerine açık hatayla reddeder (F16 bitleri
  asla BF16 sanılmaz); `read_tensor_bits` biçimi de döndürür.
- **Ölçüm:** Gemma3 1B k_proj tam fp16 mantisiyle yeniden kuruldu (13,799 farklı değer, BF16'nın
  5 katı) → **96 rail ile kayıpsız** (`research/fp16_compile_study.py`). Ama yavaş: 1,350 s
  (yük altında). Profil: derleme süresinin %68'i `greedy_routes` (numpy, çağrı başına 13 ms,
  tensör başına ~15 bin çağrı), %25'i kapsamlı rota araması → sıradaki iş derleyici hızı.
- **Testler:** `tests/unit/test_fp16_compile.py` (12): codec'ler, tam mantisli fp16 tensör,
  F16 checkpoint'ten `compile_model` + kaynağa karşı bit-bit doğrulama, 1 ulp rail bozulması
  yakalanıyor, fp16 tensörde v3/v2 çekirdekleri referansla bit-bit aynı, biçim uyuşmazlığı hataları.
- **FP16 model uçtan uca (aynı tur, sonra):** `MmapRowLookup`, `tied_logits`, `.rnmodel` (ham
  tensörün biçimini kaydeder) ve `RailNetModel` norm, embedding, LM head ve dense referansı her
  tensörün kendi biçiminde çözüyor. Tüm tensörleri F16 olan sentetik Gemma3 modelinde rail forward
  dense ile katman katman bit-bit aynı (BF16 ve fp16 ayrıntısında); dizinden, başvurulu ve kendi
  içinde tam `.rnmodel`'den (`tests/unit/test_fp16_model.py`, 5 test).
- **Yapılmadı:** F16'dan int8/karma hassasiyet, gerçek bir FP16 checkpoint.

## YENİ: Kesin CPU çekirdeği v3 (rail-major) — v2'den 3.7×, v1'den 14× hızlı, bit-bit aynı; main'deki kırık CI düzeltildi (2026-09-26, kırk ikinci tur)

- **CI (`main` = `269f2a1` kırmızıydı, iki iş akışı da):** `mypy railnet` 22 hata → 0 (kaynağında
  düzeltildi, `ignore` yok). Bulunan gerçek hata: `compile_tensor(dtype=None)` `None.lower()` ile
  çöküyordu. `test_parallel_compile_survives_a_dead_worker` Linux'ta (fork) monkeypatch işçiye
  geçtiği için sonsuz özyinelemeye giriyordu. `build_fpga.py` yalnız Yosys gereken yerde
  nextpnr-ecp5 istiyordu (`pip install -e .[rtl]` ile iki test kırılıyordu). Commit `c11e2d3`.
- **v3 çekirdeği (`railnet_fp64_v3_plan`, `railnet_linear_fp64_v3`, `_batch_v3`):** tensör başına bir
  kez kurulan plan, her satır için her rail'in işaretli girdi indekslerini v1 sırasıyla listeler;
  satır rail-major yürür: 8 rail adım adım iç içe, register'da toplanır; satırın en uzun rail'i
  (çoğu zaman sonrakinin 3-4 katı) satır boyunca bir "eşlik şeridinde" (companion lane). Negatif
  terim önceden negatiflenmiş x kopyasını indeksler: terim başına bir yükleme + bir toplama; bir
  adımın 8 girdisi iki 64-bit kelimeyle okunur (döngü yükleme sınırlı, %10–18).
  Dolgu +0.0 yuvasını gösterir; +0.0'dan başlayan toplayıcı asla −0.0 olmadığı için etkisizdir.
  Stage B değişmedi → toplama sırası aynı, `exact_order_version` 1 kalıyor.
- **Ölçüm (bu oturumun makinesi: boşta 4 vCPU bulut Xeon; LFS'ten çekilen checkpoint
  `3d4ef8d7…`, 0. katman yeniden derlendi, 620 s):** 26 katman × 7 linear, decode token başına
  v1 3,866 ms → v2 1,016 ms → **v3 277 ms**; BLAS fp64 93 ms → kesin yol artık BLAS'tan **3.0×**
  yavaş (README "~14×" diyordu). 16 token prefill v2 3,008 → v3 1,387 ms. Ölçüm sırasında arka
  plandaki tam derleme SIGSTOP ile duraklatıldı. Zamanlanan her
  çekirdek önce 7 gerçek tensörde v1 ile bit-bit karşılaştırıldı.
  `results/linear_vs_blas_benchmark_xeon4.json`, CLM-43.
- **Bedeli (dürüstçe):** plan RAM'de ağırlık başına 5.4–6.9 bayt (ağırlıklı 6.57; tüm linear'lar
  ~4.6 GB; rota kimlikleri 2 bayt). Artefakta yazılmaz, yüklemede türetilir. `lean` model plan
  kurmaz, v2 çalışır (aynı bitler).
- **Denenip bırakılanlar:** 8 şerit için AVX2 gather (bu CPU'da skaler yüklemeden yavaş), 0/2/3
  eşlik şeridi (daha çok dolgu, hız yok). Batch tablosu cache line'a hizalandı ve L2 boyutlu
  gruplarla işleniyor (öncesinde down_proj'da v3 prefill v2'den yavaştı).
- **Testler:** `tests/unit/test_cpp_kernel_v3.py` (yeni): rastgele zorlu tablolarda v3 ve batch v3
  == v1 bit-bit (aralık dışı rail, sıfır işaret, rota içinde tekrarlanan rail, max_terms 1–6, ±0,
  ±Inf, ~80 ikili mertebe), iş parçacığı sayısı, tek rail'li / aktif terimsiz satırlar, çok geçişli
  batch, plan hata kodları, sarmalayıcının plan önbelleği, `plan=False`, kodlanamayan uzun liste →
  v2'ye düşüş.
- **Hâlâ açık:** v3 ile tam modelde uçtan uca logit denetimi (tam derleme bu makinede arka planda
  sürüyor, ~4–6 saat); v3'ün 12 iş parçacıklı masaüstünde ölçümü; fp32 (kesin olmayan) çekirdek
  bu CPU'da kesin v3'ten 13× yavaş — ya v3 planına taşınmalı ya da kaldırılmalı.

## YENİ: .rnmodel yükleme süresi 6× + sky130 kök nedenleri (2026-09-25, kırk birinci tur)

- **Yükleme (aynı koşullarda önce/sonra, 3 tekrarın medyanı, `compiled_v2.rnmodel`):** açılış
  3.55 s → **0.057 s** (+1,155 MB → +3 MB); tüm rota kimlikleri 86.2 s → **10.5 s**; açılış + ilk
  token 98.5 s → **16.0 s**; doğrulamalı açılış 9.6 → 8.0 s.
- **Üç neden:** (1) `MmapRowLookup` mmap'i dilimleyip 604 MB gömmeyi her yüklemede belleğe
  kopyalıyordu (dizin ve dense yolu dahil) → artık görünüm. (2) `verify=False` gömmenin SHA-256'sını
  yine de hesaplıyordu (~2.5 s) → `verify` tüm özetleri kapsıyor; varsayılan `verify=True` farklı
  gömmeyi hâlâ reddediyor. (3) Rota kimliği açıcı kimlik başına ~100 bayt geçici bellek harcıyordu →
  numba döngüsü (202 M kimlik/s; 697,761,792 kimlik 3.5 s), numba yoksa numpy satır yöntemi.
  Eski açıcı referans olarak duruyor; 1–25 bit, iki motor, parça sınırları testte birebir.
  CLI'ya `--no-verify`.
- **Auto backend:** kodda zaten kesin (fp64, CLM-23); README'deki eski "auto hızlı ama kesin değil"
  ifadesi ve ".rnmodel binary yazıcısı henüz yok" sınırlaması düzeltildi.
- **Yeniden derleme:** `compiled_v2` (bugün, bağımsız ikinci derleme, 182/182, doğrulanmış) bu işi
  gördü; yeni bir tam derleme (~1 gün) yeni bilgi getirmez.
- **sky130 (Docker'sız günlük analizi, `research/sky130_signoff_root_cause.py`):** LVS'de kalan fark
  (30 cihaz, 72 ağ) = **85 hücrenin n-well'i (VPB) hiçbir yere bağlı değil** (22 anten diyotu +
  tamponlar); `FP_TAP_*_HALO=10` makro çevresinde 10 µm tap koymuyor, `PL_MACRO_HALO` ise `0 0`.
  14 DRC ihlali alttaki SRAM makrosunun sol/sağ kenarının 0.22 µm içinde (README "makroyla ilgisiz"
  diyordu — düzeltildi). `config.signoff3.json` (`PL_MACRO_HALO 10 10`) hazırlandı; Docker açıldı,
  koşu C: üzerinde başladı (~6.5 saat).

## YENİ: Kesin kart derlenmiş modeli tüm yığın üzerinden çalıştırıyor + sıfır rail hatası (2026-09-25, kırkıncı tur)

- **`ExactCardDevice(driver, model)`:** kayıpsız derlemenin kendi BF16 rail + rotalarını kesin kartın
  belleğine yüklüyor, her linear'ı kartta çalıştırıyor.
- **Sonuç (SİMÜLE):** küçük Gemma3 mimarili model (`compile_model` 14/14 PASS) BF16 kart top RTL'inde,
  aynı yığın üzerinden: logit'ler `Bf16wCardEmulator` ile **bit-bit aynı**, kesin CPU rail yoluna göre
  24 logit'in **0'ı** farklı BF16 bitinde (en büyük göreli fark 1.8×10⁻⁸), greedy token'lar üçünde aynı.
- **Bulunan donanım hatası:** kesin kart, içinde sıfır rail olan hiçbir paleti kabul etmiyordu. Stage B
  her rail'in kaydırmasını denetliyordu; ±0 rail'ler tabanı 1'e çekiyor ya da negatif kaydırma veriyordu
  → her durumda `range_error`; sürücü katmanı reddediyordu, golden model negatif kaydırmada çöküyordu.
  Derleyici palet ihtiyaçtan büyükse sıfırlarla dolduruyor (bu modelde 32 rail'in 8'i). Düzeltildi:
  golden, RTL ve sürücü sıfır rail'leri yok sayıyor. Gemma'nın iki derlemesinde de sıfır rail yok
  (182/182) → yayımlanmış sonuç değişmiyor. Yeni tile testi; eski denetime dönünce düşüyor.

## YENİ: Model kartta — tüm yığın üzerinden RTL'de metin üretimi (2026-09-25, otuz dokuzuncu tur)

- **Eksik:** `RailNetModel.attach_card` yalnızca CPU emülatörünü çalıştırabiliyordu; gerçek bir karta
  giden runtime arka ucu yoktu.
- **`CardDevice(driver, kart_görüntüsü)`:** kart görüntüsünü kart belleğine yüklüyor (ağırlıklar +
  her katmanın rail/codebook'u), her linear'ı `dispatch_layer` ile kartta çalıştırıyor
  (`dequantize=False` kartın tamsayılarını döndürüyor). Host tarafı (int16 nicemleme, geri ölçekleme)
  emülatörle ortak → kart aynı tamsayıları döndürdüğü sürece çıktı bit-bit aynı.
- **Sonuç (SİMÜLE):** küçük Gemma3 mimarili model (sentetik ağırlıklar, 14 linear) iki saatli kart
  top RTL'inde, bayt düzeyi arayüz üzerinden, DRAM'de ağırlık + programla metin üretiyor: logit'ler
  emülatörle **bit-bit aynı**, token'lar aynı ([17, 8, 17, 8]); 5 token'lık ileri geçiş 70 vektör,
  420 yazım (linear başına 6), 0 okuma. Tek sonuç biti bozulunca tüm logit'ler tutmuyor (mutasyon).
- Demo'ya 3c adımı eklendi (~55 s). CLM-41.

## YENİ: Eski PCIe yolları kart sözleşmesine taşındı ya da legacy işaretlendi (2026-09-25)

- **LitePCIeBridge → taşındı:** aynı cihaz düğümleri üzerinde `DmaTransport` metotları
  (`mmio_write/read`, `h2c(0)`, `c2h(0)`); `CardDmaBridge(LitePCIeBridge(...))` kartın baytlarını
  gönderiyor (sahte BAR0 + OS pipe'larıyla test edildi). Model yükleme yolları (H2C kanal 1, kart
  belleği) için düğüm yok → açık `NotImplementedError`. Sürücü de artık model yükleyemeyen bir
  köprüde nedenini söylüyor (eskiden eksik öznitelik hatası). Düğüm düzeni hâlâ doğrulanmamış varsayım.
- **Legacy işaretlenenler:** int16 `stream_activations`, sürücünün XDMA yolu, `MockPCIeBridge`,
  `railnet_pcie_wrapper.v`, `RailNetDualClockTop`, iki eski test modülü (yeniden deneme / parçalama /
  zaman aşımı testleri olarak kalıyor).
- **FPGA akışı:** `--with-wrapper` artık kart sarmalayıcısını hedefliyor: kart Verilog'u dışa aktarılıyor,
  Yosys port genişliği denetimi, Artix-7 için bağlam dışı Vivado TCL (kartın genişlikleri generic
  olarak, iki asenkron saat) ya da Vivado'suz `synth_xilinx`. Varsayılan INT8 kart: 3,330 mantık LUT +
  205 LUT-RAM hücresi, 3,553 FF, 9 DSP48E1, 5 blok RAM (zamanlama yok). Kısıt dosyaları "henüz
  yazılmamış kart top'u için, pin yerleri doğrulanmamış" olarak etiketlendi; kısıtladıkları her port
  ya kart sarmalayıcı portu ya da adı verilmiş kart pini (test). CI yeni denetimi çağırıyor.
- **Düzeltilen dürüstlük hatası:** Artix-7 akışı Vivado'suz sentezde hedef saati "ulaşılan Fmax" ve
  `timing_met: true` yazıyordu; Vivado statik zamanlamasını "FPGA-MEASURED" diye etiketliyordu. Artık
  sentezde Fmax yok, Vivado için "PLACED & ROUTED … fiziksel kart yok". Yayımlanmış hiçbir sonuç
  etkilenmedi. Testler 704/704; iddia denetimi 39 PASS / 1 SKIPPED.

## YENİ: Kartın host arayüzü bayt düzeyinde (2026-09-25, otuz yedinci tur)

- **Bulunan eksik:** sürücünün gerçek kart yolları ne birbiriyle ne de kartla uyumluydu:
  `LitePCIeBridge` aktivasyonları int16 gönderiyordu (32 bitlik beat başına iki aktivasyon) ve ne o
  ne de XDMA yolu model yükleyebiliyordu (`load_words` yok). İkisi de eski route-table
  sarmalayıcısına göre yazılmış; belgelendi.
- **`railnet/runtime/card_dma.py`:** kartın bayt sözleşmesi tek yerde — aktivasyon başına 32 bit LE,
  yükleme kelimeleri 2'nin kuvveti adımla, sonuç başına 32 bit, kart belleğinde kelime `a` bayt
  `a × adım`'da. `CardDmaBridge`: sürücü herhangi bir `DmaTransport` üzerinde çalışıyor (kart
  entegrasyonunun yazacağı 5 metot: `mmio_write/read`, `h2c`, `c2h`, `card_mem_write`).
- **Test (baytları RTL'in kendi port genişlikleriyle çözen `RtlDmaTransport` üzerinden):** INT8 kart
  top'u (DRAM'de ağırlık + program, iki katman ikişer kez, tam int16 aralığı, bayt sayıları birebir),
  BF16 kart (52 bit kelime, 8 bayt adım), çip üstü program belleği (H2C kanal 1) — hepsi kesin.
  int16 paketleme yanlış sonuç veriyor (negatif test).
- **`docs/CARD_INTERFACE.md`:** kart entegrasyonu için devir belgesi — portlar ve saatler, register
  haritası, kanal başına baytlar, kart bellek düzeni, katman başına 6 yazım, kartın sağlaması
  gerekenler, neyin doğrulandığı. CLM-40.

## YENİ: Tüm modelin rail + codebook'ları kart belleğinde (2026-09-25, otuz altıncı tur)

- **Sorun:** çip üstü program belleği bir model tutamıyordu. Gemma3 1B: INT8 **52,234** program
  kelimesi (ECP5-85F blok RAM'inin yarısı), BF16 kesin kart **704,773** (25 Mbit ≈ cihazın tüm
  blok RAM'inin 7 katı). Sürücü birkaç katmandan sonra `MemoryError` veriyordu.
- **`ResidentWeightTop(prog_port="external")`:** programlama motoru rail ve codebook'u kart
  DRAM'inden, ağırlık portu üzerinden okuyor (ağırlık getirme boştayken; sıralı yanıtlar sayesinde
  etiket gerekmiyor). Sürücü programı katmanın ağırlıklarının hemen arkasına, aynı yolla (host DMA)
  yüklüyor; `REG_LOAD_TARGET` yazımı yok. 4 tile'lı kartta DRAM'de ağırlıkların %0.03'ü (INT8) /
  %0.4'ü (BF16) kadar yer. Motor yine çevrim başına bir giriş yayınlıyor; DRAM katman başına bir
  bellek gecikmesi ekliyor.
- **Co-sim (hepsi kesin):** sentetik kart görüntüsünün 14 katmanı iki sırayla, 23 çevrim gecikmeli
  yarı hızlı DRAM üzerinden; katman başına 6 yazım / 0 okuma ve tam olarak ağırlık + program kadar
  DRAM okuması. Aynı kart 256 kelimelik çip üstü program belleğiyle yer bulamıyor. BF16 kesin kart
  (36 bit codebook kelimeleri, 9 bit × 4 tile). Kart top'u: ağırlıklar + programlar DRAM'de, DRAM
  modeli artık çekirdek saatinde; çekirdek yavaş ve hızlı.
- **Mutasyonlar (3/3 yakalandı):** tüm yanıtları getirmeye yönlendirmek, katman başına giriş sayacını
  sıfırlamamak, programı katmanın ağırlıklarının üstüne koymak.
- **P&R (varsayılan artık DRAM'de program):** INT8 kart **çekirdek 89.79 / host 135.78 MHz, 6 EBR**
  (çip üstü programla 8); kesin ağırlık kartı **70.69 / 134.93 MHz, 104 EBR** (106). Önceki koşular
  `*_onchip_prog_pnr.json` adıyla saklandı. Testler 690/690. CLM-39.

## YENİ: Kart üst modülü — iki saat alanı, Verilog sarmalayıcı, iki saatli P&R (2026-09-25, otuz beşinci tur)

- **`RailNetCardTop` (`hardware/rtl/card.py`):** resident top kendi çekirdek saatinde; AXI-Lite,
  aktivasyon, model yükleme ve sonuç akışları Gray kodlu asenkron FIFO'larla PCIe saatine
  geçiyor; DRAM portu çekirdek alanında. Eski `RailNetDualClockTop`'un (route-table top) yerini
  alan entegrasyon hedefi bu.
- **Co-sim (değişmemiş PCIe sürücüsüyle):** 100 MHz host, çekirdek 77 MHz (daha yavaş) ve 143 MHz
  (daha hızlı); INT8 resident katman iki kez arka arkaya (her biri 6 yazım / 0 okuma) ve BF16
  kesin katman — hepsi kesin.
- **Bulunan hata:** çekirdek yavaşken model yüklemesinin son kelimeleri hâlâ yükleme FIFO'sundayken
  sürücünün sonraki yazımı (`REG_LOAD_TARGET`) karşıya geçiyordu → kelimeler yanlış belleğe →
  tüm çıktılar yanlış. Kart artık yükleme FIFO'su boşalana kadar AXI-Lite yazımlarını bekletiyor
  (`AxisCDCFIFO.w_level`). Kapıyı kaldırınca iki yavaş-çekirdek testi yine düşüyor (mutasyon).
- **Verilog:** `python -m hardware.rtl.export --card` → `railnet_card_top.v` + sarmalayıcı için
  genişlikler (JSON). `hardware/fpga/railnet_card_wrapper.v`: sıfırlama senkronizörleri, iki H2C
  kanalı, C2H, IRQ, DRAM portu. Yosys ikisini birlikte elaborate ediyor; port genişliği uyuşmazlığında
  test düşüyor (yanlış genişlik testi bunu kanıtlıyor).
- **İki saatli P&R (`pnr_harness.py --card`):** host 100 MHz pinden, çekirdek ECP5 PLL'inden (75 MHz).
  `parse_nextpnr_clocks` her saat için ayrı Fmax okuyor (çok saatli tasarımda son saatin Fmax'ı artık
  tasarımın Fmax'ı gibi raporlanmıyor). INT8 kart (4 tile, 32 rail, 256'lık codebook, DRAM portu),
  post-route: **çekirdek 89.01 MHz, host 139.92 MHz**, 8,852 LUT4 / 8 EBR / 9 DSP (~95 s). Kesin ağırlık
  kartı (96 rail, tek bankalı 8,192'lik codebook, 4 şerit, 13 bit rota): **çekirdek 69.48 MHz (hedef 62.5),
  host 132.94 MHz**, 18,630 LUT4 / 106 EBR — CDC + resident + sıralayıcı grid'e ~2,100 LUT4 ve 6 EBR ekliyor.
  Talep denetimi: 37 PASS, 1 SKIPPED (CLM-04). Testler: 685/685. CLM-38.
- **Gerçek donanım gerektiren (hâlâ):** PCIe hard IP + DMA motoru, DRAM denetleyicisi, kart pin
  kısıtları ve kart üzerinde çalıştırma.

## YENİ: Rota alanı genişliği + modeller RTL'in gerçek davranışına göre (2026-09-25, otuz dördüncü tur)

- **`route_w`:** ağırlık kelimesindeki tile başına rota alanı artık codebook'un gerektirdiği kadar
  (INT8: 8 bit, BF16: 13 bit; varsayılan 16). INT8 kartın bellek trafiği yarıya iniyor ve modelin
  "ağırlık başına 1 bayt" varsayımı artık RTL'de gerçek. INT8 8/16 bit, BF16 6/16 bit co-sim kesin;
  yanlış genişlikte paketleme mutasyonu yakalandı.
- **Modeller düzeltildi:** RTL (önden getirme FIFO'su) ağırlık akışını hesapla zaten örtüştürüyor —
  DRAM taramasında yarı bant genişliğinde 4 gruplu katman 2,163 çevrim (bellek sınırı 2,048; seri
  olsaydı 3,470). "RTL as built" (MODELLENMİŞ): INT8 ECP5 38 tile **1.58**, 64 tile **7.3**, 256 tile
  **25.3** tok/s; kesin kart 8 tile **0.69**, 64 **5.2**, 256 **15.7** tok/s.

## YENİ: İkinci bağımsız derleme (compiled_v2) uçtan uca doğrulandı (2026-09-25)

- Yeni derleme (rail'ler sıfırdan öğrenildi; son 128 tensör ~8.5 saat, 9 işçi, C: diskinde) **182/182 PASS**.
- `verify-source`: 697,761,792 ağırlığın **0'ı** checkpoint'ten farklı.
- `compiled_v2.rnmodel` (1,156,333,112 bayt): 1,250 bölüm karması doğru; rota toplamları
  birebir; rail ileri geçişi **0 / 262,144 logit biti**, 26/26 katman (46 s).
- İlk artifact'a göre: aynı 687,013 rota; 7 tensörde farklı rail kümesi; 96'dan fazla rail
  isteyen tensör 7 → 2 (en fazla 128 → BF16 kartın 9 bitlik terimleri tüm katmanlara yetiyor).
- D:'ye kopyalandı (karmalar aynı). C: kopyası (`RailNetWork`) kullanıcı onayıyla silinebilir.

## YENİ: Tek bankalı codebook + kesin kartın throughput modeli (2026-09-25, otuz ikinci tur)

- **`codebook_banks=1`:** ikinci codebook bankası kaldırılabiliyor (yarı blok RAM; pas sürerken
  programlama her zaman engelli, auto-swap yok). 8,192'lik tek bankalı codebook tüm Gemma
  katmanlarını tutuyor ve iki bankalı 4,096'lıkla aynı maliyette: 4-tile grid **68.89 MHz,
  100 EBR** → ECP5-85F'e ~8 tile. Resident co-sim iki modda da kesin.
- **Geçiş çevrimi (RTL sayacı):** kesin grid'de tam olarak in_features + **216** (INT8: + 81).
- **Throughput (MODELLENMİŞ, CLM-37):** ECP5 8 tile 0.37 tok/s (örtüşmeli 0.69); 64 tile 2.9 (5.2);
  256 tile 7.4 (12.8). Aynı tile sayısında INT8 kartın ~yarısı — karşılığında kesin sonuç.

## YENİ: Kesin ağırlık kartı kalıcı ağırlık top'unda (2026-09-25, otuz birinci tur)

- **`ResidentWeightTop(datapath="bf16w")`:** ağırlıklar kart belleğinde, rail+codebook kart
  üstü motordan, tüm çıkış grupları sıralayıcıdan. Rail üs tabanı `REG_PLAYER_GO[24:32]` ile
  taşınıyor → katman başına yine **6 yazım, 0 okuma**. Sentetik katman ve gerçek gate_proj
  dilimi golden modele bit-bit eşit; yanlış üs tabanı mutasyonu yakalandı.
- **Bellek bulgusu:** resident modda her tile'ın codebook'u katmanın tüm rotalarını tutmalı.
  BF16 Gemma tensörleri **2,676–4,780** farklı rota kullanıyor (INT8'de en fazla 256). 4,096'lık
  codebook ile 4-tile grid: 66.76 MHz, **100 EBR** (tile başına 25) → ECP5-85F'e ~8 tile.
  Tek bankalı codebook bunu yarıya indirir (8 tile'da tüm katmanların rotalarını yüklemek token
  hesabının ~%0.8'i; en küçük katmanlarda ~%10).
- **Gizli hata düzeltildi:** 2'nin kuvveti olmayan codebook derinliğinde 1. banka belleğin
  dışına taşıyordu (hiçbir gerçek yapılandırma etkilenmedi); test eklendi.

## YENİ: Tüm model kesin ağırlık kartından + blok RAM tasarrufu (2026-09-25, 29–30. turlar)

- **`Bf16wCardEmulator`:** kartın aritmetiğini bit-bit hesaplıyor (rail toplamı = ağırlık
  eşitliğinden: kesin Σ W·x, tek RNE). Aktivasyonlar 16 bitlik iki yarıya, ağırlıklar 16 ikili
  basamaklık bantlara ayrılıyor; her parça float64'te kesin, Python tamsayılarıyla birleşiyor.
  Rasyonel aritmetiğe ve gerçek Gemma ağırlıklarında rail/rota golden modeline eşit.
- **Tüm model (3 prompt × 8 token, float64 kesin referansa karşı):** top-1 3/3, ortalama KL
  ~4×10⁻¹⁵, greedy **24/24 aynı metin**, 786,432 logitin 39'u farklı BF16 bitinde, en büyük logit
  farkı 3.4×10⁻⁶. INT8 kart aynı promptlarda KL 3.5×10⁻⁴.
- **Blok RAM:** şerit akümülatörleri Stage B için ikinci okuma portu yüzünden iki kopya
  tutuluyordu; Stage B, Stage A bitince okuduğu için port paylaşıldı. 4-tile BF16 grid:
  72 → **40 EBR**, 64.98 MHz; ECP5-85F'e ~11 yerine **~18 tile** sığıyor.
- **Demo:** adım 3b — aynı dilim kesin BF16 ağırlıklarla RTL kartta, 2.1×10⁻⁸ hata (28 s).
- **D: yine koptu:** bir P&R koşusunun sonucu yazılamadı, log yarıda kaldı; bayat dosya
  kullanılmadı, koşu yeniden yapıldı.

## YENİ: BF16 ağırlık kartı sürücüden RTL'e çalışıyor (2026-09-25, yirmi sekizinci tur)

- **Entegrasyon:** grid, top, AXI, broadcaster, co-sim köprüsü ve sürücü `datapath="bf16w"`
  alıyor. 32 bit aktivasyon alanı; 32 biti aşan codebook kelimeleri için `REG_PROG_DATA_HI`
  (0x28); katmanın rail üs tabanı `REG_RAIL_EXP_BASE` (0x2C); STATUS bit 4 = `range_error`.
  128'den fazla rail için 10 bitlik terim alanı (Gemma'nın 7 tensörü 128–192 rail kullanıyor).
- **Sürücü:** rail'leri BF16 bitleri olarak yazıyor, aktivasyonu 32 bit blok sabit noktaya
  çeviriyor, float32 sonucu iki üslü ölçekle geri dönüştürüyor. INT8 yolu değişmedi.
- **Doğrulama:** sürücü → RTL → sürücü, sentetik katman (iki mod) ve gerçek q_proj dilimi golden
  modele **bit-bit eşit**. 5 sistem düzeyi mutasyonun 5'i yakalandı.
- **INT8 ile aynı dilimde karşılaştırma** (8×128 gate_proj, gerçek token gömmesi): INT8 kart
  %1.9 hata, BF16 ağırlık kartı **2.1×10⁻⁸**. 8/8 çıktı CPU'nun kesin sonucuyla aynı BF16 bitinde.
- **DÜZELTME:** "gerçek Gemma satırı" tile testleri bit-paketli `.routeids.npy`'yi düz `np.load`
  ile okuyordu → gerçek rail ve rotalar, ama yanlış ağırlık ataması. Artık
  `load_tensor_route_ids` + checkpoint ağırlık kontrolü var; testler gerçek ağırlıklarla da geçiyor.
  İki eski araştırma betiği aynı hatayı taşıyor olabilir → ayrı görev açıldı.
- **Henüz yok:** resident top (kart belleğinde ağırlık + motor + sıralayıcı) BF16 yolu için.

## YENİ: Kesin Stage B + 4. şerit; FPGA frekansları düzeltildi (2026-09-25, yirmi yedinci tur)

- **Kesin Stage B (`stage_b="exact"`, artık varsayılan):** BF16 ağırlık tile'ında hiç float
  toplayıcı kalmadı. Rail = işaretli 8 bit anlamlı kısım + katmanın en küçük üssünden kaydırma
  (`rail_exp_base`). Terimler 113 bitlik tamsayı akümülatörde kesin toplanıyor; sonda tek RNE.
  Kart, kesin nokta çarpımını tek yuvarlamayla döndürüyor. Rail'ler 47 ikili basamaktan fazla
  yayılırsa `range_error` (Gemma3 1B: en fazla 36).
- **4. şerit:** 36 bitlik codebook kelimesi (`RouteDecoderN`), 4 terimli rotalar çalışıyor.
- **Doğrulama:** 11 RTL testi. Gerçek bir Gemma satırının **tüm ağırlıkları** (4 terimli rota dahil)
  kesin rasyonel nokta çarpımının tek yuvarlamasına bit-bit eşit. 6 mutasyonun 6'sı yakalandı.
- **Hassasiyet:** 32 bit aktivasyon + kesin Stage B → 317,952 çıktının **3'ü** (%0.0009) farklı.
- **ECP5 (routing sonrası):** 70.9 MHz / 3,632 LUT4 (4 şerit: 72.0 / 4,005). Float Stage B 35.9 MHz idi.
- **DÜZELTME — FPGA frekansları:** iki ayrıştırıcı da nextpnr log'undaki ilk "Max frequency"
  satırını, yani routing ÖNCESİ yerleştirme tahminini alıyordu. Artık routing sonrası rapor
  okunuyor (`parse_nextpnr_fmax`, test edildi). Hepsi yeniden koşuldu (eski → yeni):
  4-tile grid 97.63 → **93.01**; akış 93.34 → **90.98**; kalıcı 97.27 → **93.34**;
  1/4/8 tile 102.1/91.5/71.9 → **97.9/89.8/84.8** MHz. Throughput modeli (modellenmiş):
  4/38/64/256 tile → 0.36 / 1.2 / 4.7 / 13.3 tok/s.
- **DÜZELTME — bayat log:** "BF16 tile 11.69 MHz / 10,207 LUT4" bir ölçüm değildi. O günkü
  koşu log yazamadı (D: kopması), ayrıştırıcı 09-08'den kalma yarım bir log'u okudu. Artık eski
  log önce siliniyor. Taze ve tamamlanmış koşu: 13.65 MHz, 10,207 LUT4.

## YENİ: BF16 ağırlık tile'ı — kesin BF16 rail, sabit nokta aktivasyon (2026-09-25, yirmi altıncı tur)

- **`hardware/rtl/bf16w_tile.py` (`RailNetBf16wTile`):** INT8 tile'ın yapısı, ama rail'ler
  modelin kendi BF16 değerleri.
  - Stage A: INT8 şeridi genişletildi (`StageAInt8Bram(act_w, acc_w)`, varsayılanlar değişmedi).
    32 bit blok sabit nokta aktivasyon, 48 bit tamsayı G. Kesin; giriş döngüsünde float toplayıcı yok.
  - Stage B: G0+G1+G2 → float32 (RNE, yeni `IntToFp32`) → çarpıcı → float32 akümülatör. Pipeline'lı.
- **Golden model:** `fixed_tile_row`. RTL bit-bit eşit: rastgele veri (24 ve 32 bit) + gerçek
  Gemma satırı. 4 mutasyonun 4'ü yakalandı.
- **Neden 32 bit:** çalışma, 32 bit sabit noktanın float32 aktivasyon kadar iyi olduğunu gösterdi
  (%0.018 vs %0.020).
- **Henüz yok:** grid'e/top'a/sürücüye bağlanmadı (4. şerit 27. turda eklendi).

## YENİ: BF16 kartın hassasiyeti ölçüldü + çarpıcı hatası düzeltildi (2026-09-25, yirmi beşinci tur)

- **Çalışma (`research/bf16_datapath_study.py`, CLM-33):** 21 gerçek katman, 317,952 çıktı.
  CPU'nun kesin sonucundan BF16 bitinde ayrılan çıktılar:
  - BF16 aktivasyon: **%39.1**, akümülatör ne olursa olsun (yoğun BF16 hızlandırıcı da %39.1).
  - Sabit nokta 16/24/32 bit: %11.6 / %0.11 / **%0.018**. float32 aktivasyon: %0.020.
  - Sonuç: fark girişin BF16'ya yuvarlanmasından geliyor, akümülatörden değil.
- **Rail toplamları ağırlıklara gerçek sayılarda birebir eşit:** 80.5M ağırlığın 0'ında fark.
- **RTL hatası:** `Fp32Multiplier` yuvarlamıyor, kesiyordu (404 çarpımın 194'ü 1 ULP düşük);
  subnormal girişler 2'nin kuvveti çıkıyordu. İkisi düzeltildi, bit-bit testler eklendi.
- **BF16 tile artık golden modele bit-bit eşit** (`railnet/runtime/bf16_tile_model.py`); eski tek
  testi `atol=0.05` idi. Eski "gerçek tensör" testi 4 terimli bir rotayı 3'e kesiyordu; düzeltildi.
- **Düzeltme:** brief ve HARDWARE.md "BF16 tile 34 MHz" diyordu; bu yalnızca Stage A. Tüm tile 13.65 MHz (routing sonrası).
- **Not:** `railnet.dtypes` BF16 dönüştürücüsü keser (yalnızca karşılaştırmada kullanılıyor).

## YENİ: Yatırımcı brief'i + canlı demo (2026-09-25, yirmi dördüncü tur)

- **`docs/INVESTOR_BRIEF.md`:** tek sayfa. Her sonuç kanıt düzeyiyle (Measured / Simulated /
  Placed & routed / Modelled) ve kanıt dosyasıyla veriliyor. Dürüst sınırlar ve gerçek donanım
  gerektiren adımlar da açıkça yazılı.
- **`demo/run_demo.py`:** gerçek modelde canlı hesaplıyor, ~5 dk (`--quick` ~30 s).
  - Adım 1: 0 bit hatası.
  - Adım 2: 0/262,144 logit biti, 26/26 katman exact.
  - Adım 3: RTL exact, 6 yazım.
  - Adım 4: kart yolunda "Paris".
- README artık brief ve demo ile açılıyor.

## YENİ: Gruplar arası önden getirme (2026-09-25, yirmi üçüncü tur)

- **Değişiklik:** Sıralayıcı artık `REG_SEQ_GO`'da katmanın tüm ağırlıklarını tek ve kesintisiz
  bir akış olarak istiyor. Bir grubun pası sürerken sonraki grubun ağırlıkları FIFO'ya akıyor.
- **Sonuç:** DRAM gecikmesi katman başına bir kez ödeniyor.
  - Gecikme 200 + FIFO 256: +%47 → **+%11.7**.
  - Gecikme 100: 1,690 → 1,488 çevrim.
  - Tüm koşular exact.

## YENİ: DRAM'e hazır ağırlık getirme (2026-09-25, yirmi ikinci tur)

- **Değişiklik:** Ağırlık getirme artık genel bir istek/yanıt bellek portu ve önden getirme
  FIFO'su üzerinden yapılıyor; herhangi bir DRAM denetleyicisine bağlanabilir. Co-sim
  köprüsünde DRAM modeli var: gecikme, bant genişliği ve host'un DMA ile yüklemesi.
- **Sonuç:** gecikme 1–200, FIFO 16/64/256, tam ve yarım bant genişliğinde **30/30 koşu exact**.
  - FIFO ≥ gecikme olunca gecikme gizleniyor.
  - Yarım bant genişliği ~1.6× yavaşlatıyor.
  - Çok uzun gecikme hâlâ grup başına bir kez ödeniyor; sıradaki adım gruplar arası önden getirme.
- **Yakalanan hata:** pas bittikten sonra açık kalan getirme, bir sonraki katmanın ağırlık
  tabanıyla devam ediyor ve FIFO'ya bayat kelime bırakıyordu. Düzeltildi. CLM-32.

## YENİ: Kart yolu uçtan uca — emülatör + `railnet generate --card` (2026-09-25, yirmi birinci tur)

- **Emülatör:** `CardEmulator`, `.rncard`'dan kartın döndüreceği tam sayıların aynısını
  hesaplıyor. Test, sentetik modelin her katmanında tam int16 aralığında **RTL ile bit-bit
  eşitliği** doğruluyor.
- **Runtime:** `RailNetModel.attach_card()` + `backend="card"`. Norm, attention, embedding ve LM
  head host'ta kalıyor.
- **Gerçek demo:** `railnet generate model.safetensors --card gemma3_1b.rncard --prompt "The
  capital of France is"` → " Paris.\n\nThe largest city in France is Paris." İlk 8 token BF16 ile
  aynı. CPU'da 12 token 135 s sürdü; bu emülatör hızı, kart hızı değil. CLM-31.

## YENİ: INT8 kalite ölçümü + kart dosyası `.rncard` (2026-09-25, yirminci tur)

- **INT8 kalite** (CLM-29, 3 prompt × 8 token; gösterge, benchmark değil): tüm Gemma3 1B, kartın
  tam sayı aritmetiği birebir taklit edilerek koşturuldu. Sonuçlar:
  - **Satır başına int8 + tam int16 aktivasyon:** üretilen metin BF16 ile **birebir aynı**
    (24/24 token), KL 0.00035.
  - **Tensör başına ölçek:** 20/24.
  - **Dar aktivasyon (A=4096):** 21/24.
  - **int32 taşması:** hiç yok.
- **Kart dosyası** (CLM-30):
  - `railnet pack-card` modelin INT8 halini tek dosyaya paketliyor: rail + codebook + ağırlık
    başına 1 bayt indeks + satır başına ölçek.
  - Gemma3 1B **0.70 GB**, ~205 s'de paketleniyor. 697.7M ağırlığın hepsi bağımsız nicelemeyle
    birebir çözülüyor.
  - Sürücü: `load_card_image` + `dispatch_layer`. Sentetik modelin 14 katmanı RTL kartında exact.
- **Derleme** C:'de 9 worker ile sürüyor.

## YENİ: Tam gerçek tensör RTL'de + belge düzeltmeleri (2026-09-25, on dokuzuncu tur)

- **Tam gerçek tensör:** layer-0 `q_proj` (1024×1152, 1.18M ağırlık) INT8 derlendi ve tüm kart
  akışından geçirildi (resident yükleme → motor → sıralayıcı). Sonuç: **1,024 çıkışın tamamı
  exact**, 6 CSR yazımı, 0 okuma. **316,370 çevrim, tahmin 315,648 (+%0.23):** throughput
  modelinin çevrim formülü tam boyutlu gerçek katmanda doğrulandı. CLM-28.
- **Belge düzeltmesi:** `MASTER_ACTION_PLAN.md` (15 Eylül) FP16'yı "tamamlandı" gösteriyordu
  (yanlış), Llama/Qwen'i "tam destekli" diyordu (yalnızca sentetik), TCO/sub-watt'ı sonuç gibi
  sunuyordu. Başa düzeltme tablosu eklendi; README'deki model desteği satırı düzeltildi.
- **D: diski (harici USB SSD) 00:19'da tekrar koptu ve derlemeyi öldürdü.** 9 worker 2 saattir
  büyük MLP tensörlerindeydi; hiçbiri bitmemişti. Derleme dahili C: diskine taşınıyor.

## YENİ: Kart üstü katman sıralayıcısı (2026-09-25, on sekizinci tur)

Branch: `feature/layer-sequencer`.
- **Ne değişti:** `REG_SEQ_SHAPE` + `REG_SEQ_GO` ile kart bir katmanın tüm çıkış gruplarını
  kendisi yürütüyor: ağırlık tabanı, record/replay, tile maskesi, başlatma, `pass_done` bekleme.
- **Sonuç:** Gerçek dilimde çıkarım başına **6 CSR yazımı, 0 okuma** (önce 31), 1,044 çevrim,
  exact.
- **Yakalanan hata:** İlk sürümde yarış durumu vardı. Host'un ilk beat'i, sıralayıcının grup
  kurulum çevrimine denk gelince önceki grubun ağırlık tabanıyla eşleşiyor ve tüm ağırlıklar bir
  kayıyordu. Kurulum çevriminde beat kabulü kapatıldı; mutasyon testi bu kilidin gerekli
  olduğunu doğruluyor.
- **Model:** host programlama token başına ~0.55 ms. Bugün 64 tile 4.2, 256 tile 12.2 tok/s.
- **Kalan (karta bağlı, tasarlanmadı):** DRAM denetleyicisi, PCIe endpoint + DMA, ağırlık akışı
  ile hesaplamanın örtüştürülmesi.

## YENİ: Kart üstü programlama motoru (2026-09-24, on yedinci tur)

Branch: `feature/resident-codebooks`.
- **Ne değişti:** Katmanların rail ve codebook'ları, ağırlıklarla birlikte kart program
  belleğinde duruyor. Host `REG_PLAYER_BASE` + `REG_PLAYER_GO` yazınca motor tile'ları
  broadcast ile, çevrim başına bir giriş programlıyor. Motor çalışırken AXI yazımları bekletiliyor.
- **Sonuç:** Gerçek dilimde çıkarım başına CSR 213'ten **31**'e indi, hâlâ exact. Başlangıçta
  (route-table) 10,803'tü.
- **Mutasyon testi:** bekletme kaldırılınca 9 çıkışın 9'u yanlış çıkıyor, yani bekletme gerekli.
- **Model** (bugün): 64 tile 3.7 tok/s, 256 tile 11.3 tok/s.
- **Kalan en büyük host maliyeti:** grup başına kontrol yazımları. Sıradaki adım kart üstü
  **katman sıralayıcısı** (bir komutla katmanın tüm grupları).

## YENİ: Codebook blok RAM'e taşındı, tile başına alan ~2× küçük (2026-09-24, on altıncı tur)

Branch: `feature/codebook-ebr`.
- **Değişiklik:** `RouteDecoderInt8` artık registered okuma yapıyor, codebook EBR'ye eşleniyor.
  Maliyeti 1 çevrim decoder gecikmesi ve 1 çevrim daha uzun DRAIN; pas = in_f + **81**.
- **Doğrulama:** Tüm testler değişmeden geçiyor. Mutasyon testi: DRAIN eski haline dönünce 6 test
  düşüyor, yani uzatma gerekli.
- **ECP5 ölçekleme** (`-noabc9`):

  | Tile | LUT4 | Fmax |
  |---|---|---|
  | 1 | 2,561 | 102 MHz |
  | 4 | 7,984 | 92 MHz |
  | 8 | 15,243 | 72 MHz |

  Tile başına ~1,810 LUT (önce ~3,660). ECP5-85F'e ~38 tile sığıyor (önce ~19).
- **Araç bulgusu:** ABC9, 8 tile EBR grid'inde 40+ dakika takılıyor; klasik ABC 46 s'de bitiriyor.
- **Model güncellendi:** ECP5 max 1.0 tok/s (önce 0.76), 64 tile 3.4, 256 tile 8.8.
- **CLM-05/25/26 P&R güncel RTL ile yeniden ölçüldü:** 97.63 / 93.34 / 97.27 MHz.
- **Derleme:** 9 worker ile düşük öncelikte yeniden başlatıldı (kullanıcı: "tüm sistem gücünü kullan").

## YENİ: Kart throughput modeli + broadcast programlama (2026-09-24, on beşinci tur)

Branch: `feature/throughput-model` (main'den).
- **Ölçülen girdiler:**
  - Pas başına çevrim = **in_features + 80**; RTL'nin kendi REG_CYCLE_COUNT sayacından.
  - Tile başına ~3,660 LUT; Fmax 1/4/8 tile için 96 / 79 / 69 MHz (nextpnr).
- **Model** (MODELLED, `results/card_throughput_model.json`): INT8 Gemma3 1B için ECP5 4 tile
  0.26 tok/s, 19 tile 0.76; 64 tile 3.3; 256 tile 8.6 tok/s. Resident codebook ve örtüşme ile
  6.0 / 23.2.
- **Modelin bulduğu darboğaz:** tile başına CSR programlaması (256 tile'da token başına 20 s!).
  Çözüm RTL'e eklendi: broadcast + otomatik artış (`REG_PROG_DATA_INC`). Gerçek dilimde resident
  mod 2,213 → **213** CSR ve hâlâ exact.
- **Açık optimizasyon:** codebook comb okunuyor, bu yüzden LUT'la kuruluyor. Registered okuma
  EBR'ye eşler ve tile başına maliyeti düşürür.
- Sürücü artık simülasyon köprüsünün zaman aşımını kullanıyor; 1 s'lik varsayılan uzun paslarda
  hata veriyordu.

## YENİ: Kalıcı ağırlıklar — kart üstü getirme motoru + aktivasyon tekrarı (2026-09-24, on dördüncü tur)

Branch: `feature/resident-weights` (main'den). `hardware/rtl/resident.py`
(`ResidentWeightTop`), weight-stream çekirdeğinin önünde çalışıyor:
- **Ağırlık belleği:** model yüklenirken bir kez dolduruluyor.
- **Getirme motoru:** her aktivasyon için ilgili rota word'ünü okuyup beat'i kendisi kuruyor.
- **Record/replay tamponu:** x yalnızca ilk çıkış grubunda host'tan geliyor, sonraki gruplarda
  kart kendi tamponundan tekrar oynatıyor.

Sürücü: `load_resident(compiled)` + otomatik kalıcı dispatch.

Gerçek Gemma 16×128 dilimi, 4 çıkış grubu, **üç mod da exact**
(`results/rtl_cosim_modes_16x128.json`):

| Mod | Pas | Çevrim | CSR | Host→kart bayt/çıkarım |
|---|---|---|---|---|
| route-table | 8 | 33,413 | 10,803 | 2,048 |
| weight-stream | 4 | 7,448 | 2,204 | 5,120 |
| **resident** | 4 | 7,465 | 2,213 | **512** |

ECP5-85F P&R (harness, 4,096 ağırlık word'ü + 2,048'lik aktivasyon tamponu on-chip):
**79.99 MHz**, 6,342 LUT, 10 EBR. Not: aynı P&R arka plan süreci olarak iki kez rotalama
ortasında sessizce öldü. Ön planda koşunca sorunsuz tamamlandı, yani sorun ortamdaydı,
tasarımda değil. Uzun nextpnr koşuları ön planda yapılmalı.

Kalan CSR'ın neredeyse tamamı her token'da yeniden yazılan rail + codebook. Sıradaki adım:
katman codebook'larını da kartta tutmak. Bellekler on-chip `Memory`, yani kart DRAM'inin
yerine geçen bir model. Gerçek kartta DRAM denetleyicisi (ör. LiteDRAM) gerekiyor; bu,
**kart seçimine bağlı** ve tasarlanmadı. CLM-26.

## YENİ: Weight streaming — ağırlıklar CSR yerine akışla (2026-09-24, on üçüncü tur)

Branch: `feature/weight-streaming` (main'den). Önceki turun ölçtüğü mimari açığın ilk adımı:
`RailNetTop(weight_stream=True)` ile rota ID'leri aktivasyon akışında taşınıyor. Beat =
`{x, tile başına rota ID}`, 4 tile için 80 bit. Tile'larda rota tablosu yok. Sürücü katman
başına yalnızca rail ve codebook programlıyor.

| Ölçüm (gerçek Gemma 8×128 dilimi, RTL co-sim) | Route-table | Weight-stream |
|---|---|---|
| Exact tam sayı eşleşme | ✅ | ✅ |
| Pas | 4 | 2 |
| Simüle çevrim | 16,909 | 5,704 |
| CSR yazımı | 5,469 (5.3/ağırlık) | 1,762 (katman başına sabit) |
| ECP5 P&R (harness, aynı config) | 85.57 MHz, 4 EBR | **97.98 MHz, 0 EBR** |

Kalan: bu akışı besleyecek **kart üstü bellek + DMA motoru** (tasarlanmadı; şu an host beat
üretiyor). LitePCIe/XDMA backend'leri stream beat'leri için `NotImplementedError` veriyor,
paketlemeyi tahmin etmiyor. CLM-25.

## YENİ: Dürüst CPU karşılaştırması, 9× exact prefill, 4-tile FPGA P&R, sürücü↔RTL co-sim (2026-09-24, on ikinci tur)

Branch: `feature/learn-basis-exact-stop`. Commit'ler: `6ac8cdd`, `8405591`, `1f5ac88` ve sürücü commit'i.

| İş | Sonuç | Kanıt |
|---|---|---|
| Adil CPU baseline | Exact rail kernel, RAM'deki fp64 BLAS'tan **~14× yavaş** (fp32'de ~27×). "Dense'den 2.4× hızlı" iddiası **geri çekildi** (kıyas doğrulama referansına karşıydı) | `results/linear_vs_blas_benchmark.json` |
| LM head | 3.6 s → 2.1 s/token, **bit-bit aynı** (chunk 32768'de sabit: BLAS dgemv satır sayısına göre bit değiştiriyor — ölçüldü) | `tests/unit/test_tied_logits.py` |
| Toplu exact prefill kernel | 16 token 3.79 s → 0.42 s (**9.1×**), 64 token 8.0×, **bit-bit aynı** | `railnet_linear_fp64_batch`, 25 yeni test |
| CLM-23 tam model | `--backend auto` (C++ fp64): **0 / 262,144 logit biti farklı, 26/26 katman exact** | `results/gemma_repro_auto.json` |
| 4-tile grid FPGA P&R (CLM-05) | İlk kez yerleşti+rotalandı: ECP5-85F **85.57 MHz** (hedef 20), 6,166 LUT / 8 DSP | `results/fpga_grid_harness_pnr.json` |
| Sürücü ↔ RTL co-sim (CLM-24) | Sürücünün donanım kod yolu gerçek RTL'de **tam sayı exact** sonuç veriyor (6×40 katman, 2 grup × 3 chunk); mutasyon testi doğrulandı | `tests/hardware/test_driver_rtl_cosim.py` |
| Sürücü hataları (co-sim buldu) | tile sayısından fazla çıkış → yalnız ilk 4 döndü; codebook ilk 64 rota; BF16 rail'ler sessizce 0'a yuvarlanıyordu — **düzeltildi** | CHANGELOG *Fixed* |
| INT8 derleyici ↔ donanım uyumsuzluğu | Kanonik taban rail **128** içeriyordu, oysa tile rail belleği işaretli 8 bit; hiçbir int8 katman programlanamazdı. Taban 112'de bitiyor ([−128,127] tam kapsama, kaba kuvvetle doğrulandı) | `tests/unit/test_int8_compiler.py` |
| **Gerçek Gemma ağırlıkları RTL'de** | layer-0 gate_proj'dan 8×128 dilim → int8 derleme → sürücü → RTL: **tam sayı exact**, 4 pas, 16,909 çevrim. W8A16 niceleme hatası %1.9 (bilgi amaçlı) | `results/rtl_cosim_real_slice.json` |
| Codebook'a göre pas planlama | Sürücü chunk'ları codebook'a sığacak şekilde kendisi bölüyor (4 girişlik codebook'la bile exact) | `_plan_chunks`, co-sim testleri |

**Önceki turdaki yanlış ifadeler düzeltildi** (aşağıdaki on birinci tur bölümünde işaretli):
"tüm 23 iddia VERIFIED", "50× yükleme hızlanması", "dense'den %28/2.4× hızlı". Ayrıca README'de
Taalas die alanı / TCO rakamları "Verified" başlığı altındaydı. Artık **model çıktısı** olarak
etiketli.

### Gerçek donanım gerektiren adımlar (simülasyonla kapatılamaz)
1. **PCIe kartı üzerinde bring-up.** LitePCIe/XDMA ile gerçek MMIO+DMA (CLM-08) ve bir kartta
   `railnet_pcie_wrapper.v` + PLL + CDC. Bunun için bir FPGA kartı gerekiyor (ECP5 Versa ya da
   Artix-7 PCIe). Co-sim, sürücü↔RTL protokolünü kapatıyor, ama PCIe link'ini, DMA motorunu ve
   saat alanı geçişini kapatmıyor.
2. **Kartta ölçülen Fmax/güç.** Şu an nextpnr statik zamanlama tahmini (Tier 5).
3. **ASIC.** sky130 LVS hâlâ eşleşmiyor (~30 cihaz farkı), 4-tile sky130 grid hiç denenmedi,
   tape-out yok.

### Mimari gerçeklik (yatırımcı sunumu için net)
- Kanıtlanmış olan **yazılım**: kayıpsız rail+route gösterimi, Gemma3 1B'de exact (bit-bit)
  çıkarım, tek dosyalık `.rnmodel`.
- **Donanım datapath'i şu an INT8 W8A16** (int8 rail, int16 aktivasyon, rota başına ≤3 terim).
  BF16 Gemma3 1B bu tile grid'inde koşmuyor. Bunun için BF16 tile (`bf16_tile.py`, ECP5'te
  34 MHz) ya da modelin INT8'e derlenmesi gerekiyor. İkisi de açık iş.
- CPU runtime'ı hız ürünü değil; exactness referansı ve datapath'in yazılım modeli.
- **Ölçülen mimari açık, bellek sistemi** (`results/hw_codebook_pressure.json`): gerçek
  satırlarda satır başına ~650–1,600 farklı rota var. Varsayılan 64'lük tile codebook'u ile
  bir pas ~64 girişi kapsıyor. Codebook büyütülse de, her pasta rota tablosu yeniden yazıldığı
  için CSR yazımı **ağırlık başına ~5.5–5.9'da** sabit kalıyor: 1B modelde token başına ~4×10⁹
  register yazımı. Gerçek kart için rota tabloları kart üstünde kalıcı durmalı (~1.1 GB) ve
  DMA ile tile'lara akmalı. Bu bellek sistemi henüz tasarlanmadı (`docs/HARDWARE.md`).
  Sürücü artık chunk'ları codebook'a sığacak şekilde kendisi bölüyor (`_plan_chunks`).

### Sıradaki adımlar
1. `compiled_v2/` yeniden derlemesi (arka planda, `--resume`, 4 worker) bitince: `verify-source`,
   `.rnmodel` yeniden paketleme.
2. INT8 derlenmiş gerçek bir Gemma katmanını (`--mixed-precision` MLP int8) co-sim üzerinden
   çalıştırmak. Codebook derinliği ve rota tablosu boyutu, gerçek satırlara karşı ölçülecek.
3. sky130 LVS kalan fark (resizer/CTS round-trip hipotezi).
4. Main'e `--no-ff` merge (push için kullanıcıya sorulacak).

## YENİ: Lazy Yükleme + Çıkarım Profili + Tam Model Yeniden Derlemesi (2026-09-24, on birinci tur)

Branch: `feature/learn-basis-exact-stop`. Bu turda dört ayrı iş yapıldı:

### 1. Paralel Derleyici OOM Güvenilirlik Yaması (commit `fd1545b`)
`POOL_RESTARTS = 3`: paralel derleme sırasında bir işçi süreç OOM veya başka bir nedenle 
ölürse havuz yeniden kurulup kalan tensörler derleniyor. `tests/unit/test_compile_parallel.py`'e
iki yeni test eklendi: ölüp-sonra-derle senaryosu ve sürekli ölüm → RuntimeError + `--resume`
yönlendirmesi. **5/5 PASS**.

### 2. CLM-22 Yeşile Döndü: `compiled.rnmodel` Tam Doğrulaması
`research/verify_rnmodel.py` çalıştırıldı: 1.250 SHA-256 bölümü kontrol edildi,
**182/182 tensör dizin formatıyla bit-birebir aynı**, **697.761.792 ağırlık 0 BF16 bit hatasıyla**
checkpoint'e eşit. `results/rnmodel_verification.json` üretildi.
`scripts/verify_all_claims.py` → yeniden üretim komutu olan 22 iddianın 22'si exit 0 ile
tekrarlandı (CLM-04'ün komutu yok). **Düzeltme (on ikinci tur):** burada önceden "tüm 23 iddia
artık VERIFIED" yazıyordu — yanlış. "Yeniden üretildi" ≠ "doğrulandı": statüler değişmedi;
yalnızca CLM-18…23 `VERIFIED`, diğerleri `MODELLED_ONLY`, `PARTIALLY_VERIFIED` (CLM-17),
`UNSUBSTANTIATED` (CLM-05) vb. olarak kalıyor.

### 3. Tembel Yükleme (Lazy Layer Loading) (commit `72016ae`)

**Düzeltme (on ikinci tur):** Başlıkta önceden "50x+ Hızlanma" yazıyordu. Tembel yükleme
açılışı hızlandırır, işi **ortadan kaldırmaz**: rota indekslerinin açılması (unpack) ilk
forward pass'e (veya `generate()` içindeki `preload()`'a) kayar. İlk token'a kadar geçen toplam
süre bu yüzden kısalmadı. Kazanç şurada: modeli yalnızca incelemek, doğrulamak veya bir kısmını
kullanmak isteyen araçlar artık 697M indeksin tamamını açmak zorunda değil.
**Sorun:** `RailNetModel.load()` 182 tensörün 697.7 M rota indeksini başlangıçta peşin unpack
ediyordu → 52 saniye yükleme, +3.85 GB RAM.

**Çözüm:** `_LazyLinearsList` — katmanlar yalnızca forward pass'te ilk kez kullanıldıklarında
açılıp önbelleğe alınıyor. `is_fully_compiled` manifest meta verisinden O(1) kontrol ediyor
(tüm katmanları açmadan).

**Ölçüm** (`results/model_loading_benchmark.json`):
| Format | Eski | YENİ | Kazanım |
|---|---|---|---|
| `.rnmodel` (lazy) | 52.70 sn | **2.24 sn** | ~24x |
| `compiled/` (lazy) | 56.95 sn | **0.55 sn** | ~104x |
| Başlangıç RAM | +3.85 GB | +1.16 GB | **2.7 GB tasarruf** |

Geriye dönük uyumluluk: `lazy=True` varsayılan; `lazy=False` eskisi gibi peşin yüklüyor.
`preload()` metodu isteğe bağlı tam yüklemeye izin veriyor. **445/445 test PASS**.

### 4. Çıkarım Hızı Benchmark'ı (commit `1ca14d6`)
`benchmarks/benchmark_inference_speed.py` (TTFT + token başına decode + tok/s).
Sonuçlar (`results/inference_speed_benchmark.json`, Gemma-3 1B, 2 giriş token):
| Kernel | Decode | Tok/s | Çıktı |
|---|---|---|---|
| C++ AVX2 fp64 (Exact) | 4,845 ms/tok | 0.21 tok/s | ` Paris.\n\n` |
| C++ AVX2 fp32 (Fast) | 5,212 ms/tok | 0.19 tok/s | ` Paris.\n\n` |
| Dense Baseline | 6,208 ms/tok | 0.16 tok/s | ` Paris.\n\n` |

**Düzeltme (on ikinci tur):** Burada önceden "rail kernel dense baseline'dan %28 daha hızlı"
(sonraki commit'te "2.4×") yazıyordu — **yanlış karşılaştırma**. Buradaki "dense baseline"
runtime'ın `backend="dense"` **doğrulama referansı**: ağırlığı her çağrıda BF16→float64'e
yeniden çözüyor, üstelik lean modda dosyadan tekrar okuyor. Gerçek CPU baseline'ı, ağırlığı
RAM'de hazır bekleyen bir BLAS matmul'dur. `benchmarks/benchmark_linear_vs_blas.py` ile adil
ölçümde exact rail kernel **~14× daha yavaş** (fp64), fp32'de ~27× (aşağıda, on ikinci tur).

TTFT 70 sn yüksek — kök neden soruşturması: `benchmarks/profile_inference.py` eklendi
(per-katman zamanlama). Ölçüm süregidiyor.

### 5. Tam Model Yeniden Derlemesi (`compiled_v2/`) — SÜRÜYOR
`railnet compile model_data/model.safetensors --out compiled_v2 --resume --jobs 4`.
8 tensör zaten hazır, kalan 174 tensör arka planda çalışıyor.

### Sıradaki Adımlar (bu tur sonunda kalan)
1. **TTFT darboğazını anlamak** — profiling tamamlanınca per-katman süre dağılımı netleşecek.
   Olası: lazy loading'in ilk katman açılmasında (697M routing unpack, sadece katman başına) 
   maliyet var; veya lm_head embedding lookup (vocab=262K, 2GB) darboğaz.
2. **`compiled_v2/` derlemesinin tamamlanması** — arka planda, saatler sürecek, `--resume` ile
   yönetiliyor.
3. **Profil bulgusuna göre optimizasyon** — embedding lookup chunk'laması veya lm_head logit
   hesabını optimize etmek.

## YENİ: `.rnmodel` binary format + `auto` backend EXACT (2026-09-23, onuncu tur)

Branch: `feature/learn-basis-exact-stop`. Kullanıcı beş iş istedi: `.rnmodel` formatını bitir,
modeli yeniden derle, yükleme süresini ölç, sky130 DRC/LVS'i temizle, `auto` backend'i exact yap.

### 1. Paralel derleme (`--jobs`) — yeniden derlemeyi mümkün kılmak için önce bu
`compile_model(jobs=N)` / `railnet compile --jobs N`: tensörler N işçi süreçte derleniyor.
İşçiler yalnızca hesaplıyor; **tüm artifact'ları ve manifest'i ana süreç yazıyor**, bu yüzden
çıktı seri derlemeyle **bayt bayt aynı** (derleyici deterministik) ve `--resume` aynı şekilde
çalışıyor. Test: `tests/unit/test_compile_parallel.py` (seri vs paralel bayt-birebir + resume).

### 2. `.rnmodel` binary format (v2) — `docs/ARTIFACT.md`'deki "AÇIK TASARIM" maddesi kapandı
`railnet/artifacts/rnmodel.py`, `railnet pack`. Her bölüm 64-bayt hizalı ham dizi, `np.memmap`
ile tembel okunuyor; her bölümün kendi SHA-256'sı var ve header kendi SHA-256'sını taşıyor
(header hash → bölüm hash'leri → baytlar). Açık kalan üç soru şöyle cevaplandı:
- **Norm + embedding:** norm/bias gibi küçük tensörler dosyanın içinde (Gemma3 1B'de 0,27 MB).
  604 MB'lık embedding varsayılan olarak **referans**: adı, şekli ve SHA-256'sı header'a
  sabitleniyor, yükleyici dış checkpoint'i bu hash'e karşı doğruluyor ve uyuşmazsa reddediyor.
  `--include-embedding` ile dosya tamamen kendi kendine yeterli oluyor.
- **Route map:** header'da base64 değil, ikili bölümler. Routing table de dizi olarak
  (`route_keys`, `route_len`, düz `route_rail`, paketlenmiş işaret bitleri).
- **Config + tokenizer:** config header'da, `tokenizer.json` gömülü (`--no-tokenizer` ile hariç).

**Gerçek modelde ölçüm** (`results/rnmodel_verification.json`): derlenmiş linear'lar dosyada
1.122.363.520 bayt = **dense'in 0,804 katı**; aynı içerik dizin formatında 1.208.062.224 bayt =
0,866 kat. Tüm dosya 1.156.331.448 bayt (norm + config + tokenizer dahil, embedding referans).
Doğrulama: 182 tensörün 182'si için dosyadan ve dizinden kurulan `CompiledTensor` **birebir aynı**
(term tabloları, route id'ler, rails, scale, shape) — yani dosya, dizinin forward-pass sonucunu
(0/262.144) devralıyor; ayrıca her ağırlık checkpoint'in BF16 bitlerine çözülüyor.

### 3. `auto` backend artık EXACT
Sorun: numpy referansı ile C++ çekirdeği **farklı toplama sırası** kullanıyordu (numpy term-major
+ pairwise sum; C++ eleman-major + 4 kanallı FMA SIMD). Kayan noktada toplama birleşmeli olmadığı
için sonuçlar farklıydı (fp32'de ~3e-5, fp64'te ~9e-14).

Çözüm: `railnet/kernel.py` artık **tek bir sırayı tanımlıyor** — Stage A eleman-major, Stage B
rail'ler üzerinde sıralı toplam, çarpma-toplama füzyonu (FMA) yok. numpy referansı, hazırlanmış
hızlı yol, C++ fp64 ve numba fp64 hepsi bu sırayı izliyor → **bit düzeyinde aynı** sonuç.
- numba fp64'ten `fastmath` kaldırıldı (yeniden sıralamaya izin veriyordu).
- C++ derlemesine `-ffp-contract=off` / `/fp:precise` eklendi; Stage B çarpma ile toplamayı ayrı tutuyor.
- Varsayılan precision **fp64**; fp32 hızlı ama exact değil, artık açıkça opt-in.
- Kütüphane `railnet_exact_order_version` bildiriyor; `auto` C++'ı yalnızca bu sürüm eşleşirse
  kullanıyor. Builder de kaynak değişince yeniden derliyor (önceden eski derleme sessizce
  kullanılıyordu — gerçek bir tuzak).
Test: `tests/unit/test_exact_backends.py` (5 tensör şekli, ~16 büyüklük mertebesine yayılan
girdiler, işaretli sıfırlar dahil; chunk boyutundan bağımsızlık; eski kütüphaneye güvenilmemesi).

### 4. Tam model yeniden derlemesi — SÜRÜYOR
`compiled_v2/` dizinine, yeni varsayılanla, `--jobs` ile arka planda. Tek çekirdekte ~26 saatlik
iş; oturumlar sık sık kesildiği için `--resume` ile devam ettiriliyor. **Henüz bitmedi.**

### 5. sky130 DRC/LVS — DÜZELTME UYGULANDI, AKIŞ TAMAMLANDI: DRC neredeyse temiz, LVS hâlâ değil
Önceki turda kök nedenler bulunmuş ama düzeltme tamamlanamamıştı. Bu turda düzeltme akışa
işlendi (`hardware/asic/openlane/railnet_top_1tile_sram_signoff/`, mevcut yapılandırmaya
dokunmadan, ayrı bir tasarım kopyasında) ve **akış baştan sona tamamlandı**
(`[SUCCESS]: Flow complete.`, run `signoff2`, Docker'da arka planda, ~2 saat):
- **DRC:** `MAGIC_DRC_USE_GDS=0`. OpenLane'in `scripts/magic/drc.tcl` dosyasından doğrulandı:
  bu değişken 0 iken DEF, **maglef** görünümüyle okunuyor; yani üreticinin önceden doğrulanmış
  SRAM makrosu soyut kara kutu oluyor ve iç geometrisi genel kurallarla taranmıyor.
- **LVS:** PDK'nın kendi `sky130A_setup.tcl` dosyasının kopyası alınıp **tek koşul** değiştirildi:
  dolgu hücrelerini (fill/tap/fakediode) LVS karşılaştırmasından çıkaran `ignore class` bloğu
  `MAGIC_EXT_USE_GDS`'e bağlıydı; koşulsuz hale getirildi ve PDK'nın yorum satırında bıraktığı
  `decap` hücreleri de eklendi. (Diff sadece bu üç değişikliği gösteriyor.) Böylece GDS-mode'a
  geçmeye gerek kalmıyor — önceki tur GDS-mode'da SRAM'ı transistör transistör çıkarırken
  takılmıştı.

**Sonuç — ölçüldü, `results/sky130_signoff_1tile.json` (`research/collect_sky130_signoff.py`):**

| | Eski (temmuz) | Yeni (bu tur) |
|---|---|---|
| Magic DRC | 708.145 ihlal | **14 ihlal**, tek kural (`met3.3d`, metal3 aralık), makroyla ilgisiz, 2 nokta |
| LVS karşılaştırılan cihaz | 149.689 | **~45.100** (dolgu hücreleri artık gerçekten hariç) |
| LVS cihaz/net farkı | 593 / — | **30 / 72** |
| LVS sonucu | "Netlists do not match" | **hâlâ "Netlists do not match"** (~%95 küçülmüş sorun) |
| TritonRoute | 0 ihlal | 0 ihlal (aynı) |
| Timing | — | hold/setup ihlali yok |

**Dürüst özet:** DRC hipotezi tam doğrulandı ve pratik düzeltme işe yaradı — 708K'dan 14'e,
kalan da makroyla alakasız tek basit bir kural. LVS hipotezi de kısmen doğrulandı (fark %95
küçüldü) ama **hâlâ tam eşleşmiyor** — kalan ~30 cihazlık farkın sebebi bulunamadı. Bunu
"LVS düzeldi" diye okumamak lazım. `CLM-17` bu sonuca göre güncellendi; eski çalıştırma
(`results/sky130_sram_1tile_pnr.json`) karşılaştırma için saklandı.

**Ek bulgu (bu tur, log okuyarak — yeni P&R gerektirmedi):** kalan LVS farkının kaynağı bulundu, tam çözülmedi. `38-railnet_top.lef.lvs.log`'daki 'NET mismatches: Class fragments' bölümünün sonunda **isimsiz, otomatik adlandırılmış hücreler** var (`_44582_`, `_29690_` gibi — tümü `mux2_1` pin imzasıyla: A0/A1/S/X): layout tarafında **102** böyle hücre şematik tarafında karşılıksız, şematik tarafında **52** hücre layout'ta karşılıksız. Bu, eski dolgu-hücresi birleşme sorunundan **farklı bir mekanizma** — muhtemelen zamanlama optimizasyon adımlarının (`15-resizer`, `16-resizer_design`) eklediği hücrelerin güçlü Verilog ihracına (`36-write_powered_verilog`) tam yansımaması. Sonraki adım: bu isimsiz örneklerin GDS'teki koordinatlarını bulup hangi optimizasyon adımının eklediğini doğrulamak — bu tur yapılmadı, zaman/kaynak ayrılmadı.

## YENİ: Derleyicinin "exact stop" hatası bulundu ve düzeltildi (2026-09-22, dokuzuncu tur)

Branch: `feature/learn-basis-exact-stop`. Tam rapor: **`docs/research/COMPILER_EXACT_STOP_2026-09-22.md`**.

**Hata.** `learn_basis` içindeki *"Full exact stop"* çıkışı, basis exact olunca öğrenmeyi
bitirmek için yazılmış — ama **greedy** kapsamaya bakıyordu. Gerçek Gemma3 1B tensörlerinde
greedy kapsam yarı civarında kalırken (`k_proj`: 20 iterasyonda 1.269 / 2.774), `compile_tensor`'ın
asıl zorladığı **exhaustive** arama çoktan tamamdı. Çıkış hiç tetiklenmedi → her derleme 300
iterasyonun hepsini koştu.

**Nasıl bulundu — önce ölç.** İlk hipotezim (`_route_value` / 4-terimli döngü darboğaz) ölçümle
**çürüdü**: öğrenilmiş basis'te route araması 0,1 s. Profil: zamanın %75'i `try_residual_repairs`.
Tek iterasyon (3,3 s) bile exhaustive-exact basis veriyordu → greedy/exhaustive uyuşmazlığı ortaya çıktı.

**Düzeltme.** Her 2'nin kuvveti iterasyonda best-so-far basis bir *kopya* üzerinde finalize edilip
exhaustive aramayla kontrol ediliyor. Varsayılan `exact_stop="best"`: **64 iterasyonluk
iyileştirme bütçesi** içinde ağırlık başına en az route terimli exact basis'i seç; o ana kadar exact
yoksa `max_iters`'a (300) kadar **eskisi gibi** aramaya devam et. Bütçe yalnızca *iyileştirmeyi*
sınırlar, exactness aramasını asla — bu yüzden **rail sayısı eskisinden kötü olamaz** (yapı gereği;
testle sabitlendi). `railnet compile --exact-stop {best,first,off} --refine-iters N`.

**Politika veriyle seçildi (deney 19–20).** Eski döngü, her checkpoint'i sonucu değiştirmeden
kaydeden bir trace ile 3 gerçek tensörde koşuldu; aday politikalar aynı kayıtlı eğrilerde
karşılaştırıldı. Bulgular:
- Eğri düzleşiyor: `q_proj`'da 128, 256 ve 300. iterasyonda basis **birebir aynı** — kuyruk saf israf.
- Bitiş durumu en iyi durum değil: `8.down_proj` 32. iterasyonda 2,460 terim/ağırlık, sonunda 2,598
  (eski döngü neyle biterse onu döndürüyor). En iyi checkpoint'i tutmak **%5,3 kazanç**.
- "first" (ilk exact) en hızlısı ama route'lar **%1,6–20 daha uzun** → throughput kaybı, varsayılan olamaz.
- Sabırlı (patience) kurallar kırılgan; sabit 64 bütçe, tüm eğrilerde en-iyi-sonucun %0,5 içinde.

**Doğrulama (deney 18, gerçek escalation ladder, her ağırlık checkpoint'e karşı kontrol).**
Bu host'un kendi 300 iterasyonluk sonucuna göre route maliyeti **−%5,3 … +%0,4**; ör. `k_proj`
(README'deki eski referansla aynı tensör) **524 s vs 1.876 s, route maliyeti birebir aynı (2,1691)**.
Tam tablo raporda.

**Çürüyen bir hipotez daha (dürüstçe kayıt).** Shipped artifact'te 7 tensör 128/192 rail'e
yükselmişti; "döngü exactness'ten sürüklendi, gereksiz escalation'a yol açtı" diye düşündüm.
**Bu host'ta çürüdü:** eski döngü kontrol edilen iki tensörü (`3.q_proj`, `8.down_proj`) burada
96 rail'de exact derliyor. Shipped escalation'lar Ağustos artifact'inin derlendiği diğer makineden
geliyor; sebebi belirlenmedi. (Yeni varsayılanla bu host'ta 7'den 6'sı 96'da exact —
`17.gate_proj` her iki döngüyle de 96'da hiç exact olmuyor, 128'e çıkıyor.)

**Kapsam:** 182 tensörün 14'ü yeni varsayılanla derlendi (tüm layer-0 rolleri + shipped'de
escalate olan 7 tensör). Tüm model yeniden derlenmedi.

## YENİ: Tam 182-tensörlük gerçek model doğrulaması TAMAMLANDI (2026-09-21, sekizinci tur)

Önceki turun açık bıraktığı **en değerli adım** kapatıldı: "tam 182-tensörlük gerçek model
üzerinde yeniden derleme + doğrulama". Branch: `feature/compact-artifact-migration`.

**Anahtar içgörü — yeniden derlemeye gerek yok.** Compact encoding, *zaten çözülmüş* bir
routing table'ın yeniden etiketlenmesinden ibaret; pahalı olan kısım (rail-basis arama,
tensör başına ~31 dk → 182 tensör = günler) hiç değişmiyor. Bu yüzden yeniden derleme yerine
**migrasyon** yazıldı.

### Yeni araçlar
- **`railnet migrate <dir>`** (`railnet/artifacts/migrate.py`): legacy artifact dizinini
  yerinde compact encoding'e çeviriyor. Her tensör **yazmadan önce** üç bağımsız kontrolden
  geçiyor: (1) legacy ve compact tablolardan yeniden kurulan ağırlıklar float64 **bit-birebir**
  aynı mı (uint64 olarak karşılaştırılıyor, `-0.0`/NaN kaçamıyor), (2) bit-pack round-trip
  index dizisini birebir geri veriyor mu, (3) (checkpoint erişilebilirse) her ağırlık hâlâ
  kaynak BF16 bit desenine çözülüyor mu. Herhangi biri başarısızsa **yazmıyor, hata fırlatıyor**.
  Idempotent; `--dry-run` var.
- **`railnet verify-source <dir> --source <model.safetensors>`**
  (`railnet/verification/source.py`): diskteki artifact'ten **her ağırlığı** `rails + routes +
  route_ids` üzerinden çözüp kaynak checkpoint'in BF16 bit desenine eşit olmasını şart koşuyor.
  Forward pass, tokenizer, referans implementasyon gerektirmiyor. Encoding'den bağımsız
  (legacy ve compact dizinleri aynı kodla kontrol ediyor). Hata varsa **exit code 1**.
- **`research/verify_compact_migration.py`**: yapısal kontrol + ağırlık doğrulaması + depolama
  muhasebesini tek raporda topluyor → `results/compact_migration_verification.json` (`CLM-19`).

### Gerçek model sonuçları (Gemma3 1B, `compiled/`)
- **Migrasyon: 182/182 tensör.** Route map'ler 1.395.523.584 → 1.118.306.304 bayt = **0,8014×**
  (araştırmanın öngördüğü 0,803× ile örtüşüyor). Bit genişlikleri: 12 bit × 110 tensör,
  13 bit × 72 tensör.
- **Ağırlık doğrulaması: 697.761.792 ağırlığın tamamı, 0 BF16 bit uyuşmazlığı**, 182/182
  tensör, 203,68 saniyede. Yapısal doğrulama da temiz (6,88 s).
- **Depolama muhasebesi düzeltildi (önemli).** README'nin "~0,80× dense" rakamı sadece
  per-weight index'i sayıyordu. Gerçek tablo:
  | Sayılan | dense BF16'ya göre |
  |---|---|
  | Sadece route index | **0,801×** |
  | \+ routing table binary paketli (1 B/term + 2 B/rail, tüm model **1,76 MB**) | **0,803×** |
  | \+ routing table bugün diskte olduğu gibi `indent=2` JSON (89,8 MB, **51× şişik**) | 0,866× |
  Yani ~0,80× iddiası *temsilin* maliyeti olarak doğru; ama bugünkü dizin JSON yüzünden
  0,866×. `.rnmodel` binary writer'ı bunun düzeleceği yer.

### Yol boyunca bulunan ve düzeltilen gerçek hatalar
1. **İşaretli sıfır (`-0.0`) yeniden kurulumda kayboluyordu.** `-0.0` kodlayan bir route,
   değeri `-0.0` olan bir rail üzerinde tek `+1` terimdir; terimleri `0.0` tohumuna eklemek
   işareti sessizce siliyordu (IEEE-754: `0.0 + (-0.0) == +0.0`), yani `0x8000` deseni
   `0x0000` gibi test ediliyordu. `_route_value` ve `reconstruct_value` artık akümülatörü
   **ilk terimden** başlatıyor — diğer tüm route'lar için birebir aynı aritmetik.
   **Gemma3 1B'yi hiç etkilememişti: 697.761.792 ağırlığın hiçbirinde işaretli sıfır yok
   (ölçüldü, varsayılmadı).** Yine de yanlışlık şansa bağlı kalmasın diye düzeltildi.
   Regresyon: `test_signed_zero_weights_survive_reconstruction`.
2. **`np.save()` geçici dosya adına `.npy` ekliyordu** → atomik replace hiç var olmayan bir
   dosyayı hedefliyordu. Testler yakaladı; artık açık dosya nesnesine yazılıyor.
3. **Manifest'teki `source_model` başka makinenin mutlak yolu.** Gerçek artifact bir macOS
   yolu (`/Volumes/SSD/...`) kaydetmiş, bu yüzden kaynak kontrolü Windows'ta sessizce
   atlanıyordu. `resolve_source_model()` artık sırayla: açık `--source`, kayıtlı yol,
   `model_data/<isim>` fallback'i deniyor.
4. **CLI çıkış kodu yutuluyordu** — `main()` artık komutun dönüş değerini `SystemExit` ile
   iletiyor, böylece başarısız bir doğrulama CI adımını düşürüyor.

### Forward-pass reprodüksiyonu — compact artifact üzerinde YENİDEN (ikinci bağımsız teyit)
`research/reproduce_gemma.py --skip-compile --backend numpy --lean`, migrate edilmiş compact
artifact üzerinde: **verdict PASS — 0 / 262.144 logit biti farklı, 26 / 26 katman birebir,
8 / 8 greedy token aynı** (`results/gemma_repro.json`). Önceki turun "henüz ikinci bağımsız
teyit değil" uyarısı artık geçersiz.

### Sıfırdan yeniden derleme vs migrasyon (tek gerçek tensör)
`layers.0.self_attn.k_proj` (294.912 ağırlık) bugünkü kodla sıfırdan derlendi
(`research/compare_fresh_vs_migrated.py` → `results/fresh_vs_migrated_comparison.json`, `CLM-20`):
- **Temsil farklı:** 96 rail'in 80'i farklı, routing table'lar farklı.
- **Anlam birebir aynı:** per-weight route id'ler **aynı**, 294.912 ağırlığın hepsi float64'te
  **bit-birebir** aynı değere çözülüyor.
- **Yeni ve daha güçlü özellik ölçüldü:** her iki derlemede de **2774 / 2774 route hedefin tam
  float64 değerini** veriyor — belgelenen kriterden ("BF16'ya yuvarlanınca aynı desen") daha
  güçlü. Yapı gereği böyle: `_build_pair_sum_table` adayları tam float64 toplamıyla anahtarlıyor.
  Farklı basis'lerin aynı ağırlıkları vermesinin sebebi bu. `docs/EXACTNESS.md`'ye eklendi.
- **Derleyici deterministik** (aynı host + revizyonda tekrar derleme → aynı rails + routes).
  Git, 2026-08-29'dan beri `_optimize.py`/`_analysis.py`'de değişiklik göstermiyor; migrate
  edilen artifact başka bir makinede (macOS) derlenmiş. Yani basis farkı rastlantı veya kayıtlı
  kod değişikliği değil — en olası sebep platform sayısalları (numpy/BLAS), **doğrulanmadı**.

### Testler
**497/497 geçiyor, 0 hata, 0 atlanan** (`pytest tests/ hardware/rtl/`, JUnit XML ile
doğrulandı — 471 önceki + 26 yeni: 12 migrasyon + 7 kaynak doğrulama + 4 CLI + 3 route
exactness özelliği). Mevcut testlerin hiçbiri değiştirilmedi. Özellik testinin fixture'ı
bilinçli olarak çok-terimli route'ları zorluyor — ilk sürümü tüm route'ları tek-terimli
yaptığı için boş yere geçiyordu; bunu yakalayan koruma testi de eklendi.

### Sıradaki adımlar (bu turun ölçümlerinden çıkan)
1. **`.rnmodel` binary format** — `railnet/artifacts/writer.py` routing table'ı hâlâ JSON
   olarak header'a gömüyor. Ölçülmüş kazanç: 89,8 MB → 1,76 MB (51×), diskteki artifact
   0,866× → 0,803× dense.
2. **Derleyici hızı** — tensör başına ~31 dk, model başına günler; bu turda yeniden derleme
   yerine migrasyon gerekmesinin sebebi bu. **(Düzeltme: aşağıdaki ilk hipotezim ÖLÇÜMLE
   ÇÜRÜTÜLDÜ.)** `_route_value` ve `max_terms>=4` döngüsünün darboğaz olduğunu tahmin etmiştim;
   gerçek tensörde ölçünce öğrenilmiş basis üzerinde route araması **0,1 s** sürüyor. Zamanın
   %75'i `learn_basis` içindeki `try_residual_repairs`'te; asıl yapısal sorun döngünün
   "Full exact stop" kontrolünün *greedy* kapsamaya bakması (hiç %100 olmuyor) — bkz. 9. tur.
3. sky130 DRC/LVS (Docker + D: paylaşımı gerekiyor — önceki turlardan devam).

### Kapsam — ne kanıtlandı, ne kanıtlanmadı
- **Kanıtlandı:** compact encoding gerçek veride, tam ölçekte kayıpsız; diskteki artifact'in
  her ağırlığı checkpoint'i birebir yeniden üretiyor.
- **Kısmen kanıtlandı:** 182 tensörün tamamı *migrate* edildi, sıfırdan derlenmedi. Sıfırdan
  derleme **yalnızca bir** gerçek tensörde yapıldı ve migrasyonla anlamsal olarak birebir
  örtüştü (`CLM-20`). Tüm modelin sıfırdan yeniden derlenmesi (günler) yapılmadı; basis-learning
  kodu değişirse gerekir.

## YENİ: Compact route indexing GERÇEKTEN ENTEGRE EDİLDİ (2026-09-15, yedinci tur — "tamam compile et")

Kullanıcı önceki turdaki araştırma bulgusunu ("compact route indexing" prototipi) gerçek pipeline'a entegre etmemi istedi. `feature/compact-route-indexing` branch'inde tamamlandı:

- **`railnet/compiler/model.py`**: `compile_model()` artık her BF16 tensörü compact index'e çeviriyor (`_compact_route_encoding`) ve bit-packing yapıyor (`pack_route_ids`) — manifest'e gerçek `route_bit_width` kaydediliyor. `--resume` ve `verify_compiled()` da yeni formatı doğru tanıyacak şekilde düzeltildi (eski kod `np.load(...).shape == tensor_shape` kontrolü yapıyordu — bu, 1D paketlenmiş byte array'e karşı anlamsız).
- **`railnet/kernel.py`**: `CompiledTensor` artık term tablolarını gerçek route sayısına göre boyutlandırıyor (65.536 satır yerine) — bu hem depolama hem RUNTIME BELLEK kazancı demek.
- **`railnet/runtime/transformer.py`**: yükleme sırasında paketi açan ortak `load_route_ids()` helper'ı kullanıyor.
- **3 tane sessizce bozulacak tüketici bulundu ve düzeltildi**: `railnet/analysis/compute.py` (`railnet cost`), `railnet/analysis/fpga.py` (BOZUK bir çağrısı vardı, crash olurdu), `railnet/analysis/route_compression.py`. `railnet/analysis/cost.py`'deki `tensor_cost()` — README'nin ünlü "~1,23× dense" iddiasının kaynağı — artık gerçek paketlenmiş genişliği raporluyor.
- **Kesin doğruluk kanıtı**: `tests/unit/test_compact_route_encoding.py::test_compact_encoding_is_bit_identical_to_legacy_encoding` — aynı tensörü hem compact hem legacy (ham bit-pattern) yoldan derleyip `rail_linear()` çıktısını BİREBİR karşılaştırıyor (`assert_array_equal`, tolerans yok) — BLAS-vs-bincount toplama sırası gürültüsünü (yaklaşık 1e-16, CLM-18'de de görülen aynı fenomen) devreye sokmadan.
- **471/471 test geçiyor** (462 önceki + 8 yeni entegrasyon testi + 1 yeni compute_cost testi). Sadece 1 eski test güncellendi (`test_representation_cost_is_honest`) çünkü ESKİ "sıkıştırma yok" davranışını sabit gerçek olarak varsayıyordu — artık düzeltilmiş haliyle doğru.
- README, `docs/MEMORY.md`, `docs/research/ENGINEERING_RESEARCH_2026-09-15.md` güncellendi.
- **Devam eden gerçek doğrulama**: tek bir gerçek tensör (`model.layers.0.self_attn.k_proj.weight`, 256×1152) yeni kodla derleniyor arka planda (~30 dk sürüyor, önceki oturumda aynı boyuttaki tensör 31m16s sürmüştü) — tamamlanınca sonucu kaydedeceğim. **Henüz tam 182-tensörlük gerçek model üzerinde yeniden derleme + "0/262144 mismatch" iddiasının yeniden doğrulanması yapılmadı** — bu, mergeden sonraki en değerli sıradaki adım.

## Araştırma-mühendislik turu (2026-09-15, altıncı tur) — configurable AI chip hedefine yönelik

Kullanıcı, araştırma mühendisi gibi çalışmamı istedi: mevcut literatürü (weight compression, alternatif rail tasarımları, accelerator mimarileri) gerçek kaynaklarla araştır, RailNet'e uygula, gerçek deneyle doğrula. Tam rapor: **`docs/research/ENGINEERING_RESEARCH_2026-09-15.md`**.

**En değerli bulgu (Implement Now, prototiplendi):** RailNet'in route-table'ı hiç sıkıştırmıyordu çünkü `route_ids` her ağırlık için ham 16-bit BF16 bit desenini saklıyor (`railnet/compiler/compiler.py: route_ids=bits_raw`) — routing table da bu desenle indexleniyor. Gerçek Gemma3 1B'de ölçtüm: her tensörde sadece ~2.700-4.800 benzersiz değer var (65.536 olasıdan), yani 16 bit yerine 12-13 bit yeterli.
- **Tüm modelde (182 tensör, 697.761.792 ağırlık) gerçek ölçüm:** mevcut şema dense'e göre **1,003×** (sıkıştırma yok) — kompakt bit-paketlenmiş index (lossless) **0,803×** (dense'in **%19,7 altında**, mevcut şemadan **%19,9 daha küçük**). Entropy-coding teorik alt sınırı 0,654× (uygulanmadı, donanımda paralel decode zor).
- **Prototip yazıldı ve test edildi:** `railnet/artifacts/route_packing.py` (vektörize numpy bit-pack/unpack), `tests/unit/test_route_packing.py` (15 test, hepsi geçiyor), `research/experiments/17_compact_route_indexing.py` (deney script'i, gerçek sonuç `results/route_compression_experiment.json`).
- **Henüz yapılmadı (kasıtlı):** `compile_model`/`CompiledTensor`'a tam entegrasyon — artifact formatını değiştiren riskli bir iş, mevcut 462 testi ve gerçek Gemma3 1B reproduction'ı bozmadan ayrı bir görevde yapılmalı. Ayrıca unpack maliyeti tüm model için ölçülmeli (en büyük tensörde 1,2s, 182 tensörde toplam profillenmedi).
- **462/462 test geçiyor** (447 önceki + 15 yeni).

**İkinci önemli bulgu:** AQLM (ICML 2024, additive quantization) RailNet'in en yakın akademik benzeri — ama AQLM vektör codebook'ları GPU'da dequantize edilip yoğun matmul'a dönüyor; RailNet'in scalar rail'leri decompress edilmeden DOĞRUDAN çarpımda kullanılıyor. Bu, "RailNet'i sıradan quantization'dan nasıl ayırırız" sorusuna somut, literatüre dayalı bir cevap.

Rapor ayrıca: Groq'un statik/compiler-scheduled mimarisinin RailNet'in zaten yaptığı şeyi doğruladığını, d-Matrix'in in-memory-compute yaklaşımının uzun-vadeli bir yön olduğunu (şimdilik reddedildi — foundry seviyesinde bir iş), ve 10 stratejik sorunun tam cevaplarını içeriyor.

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

## DRC/LVS kök neden araştırması (2026-09-15, Docker'sız — sadece kayıtlı log/script analizi)
Docker/D: mount hâlâ çalışmıyor, ama `run3`/`run4`'ün loglarını ve OpenLane'in kendi Tcl script'lerini (scratchpad'deki klonda) inceleyerek gerçek ilerleme kaydedildi:
- **DRC:** Violation mesaj METNİ doğrudan "SRAM core" diyor (örn. `P-Transistor in SRAM core width < 0.14um`), ve en yüksek hacimli mesajlar hep iç transistör/local-interconnect katmanları (`li.*`, `diff/tap.*`, `licon.*`, `poly.*`) + "This layer can't abut or partially overlap between subcells" (51.208x, bir makro-sınırı abutment kuralı). Bu OpenLane sürümünde (`configuration/general.tcl`) `DRC_EXCLUDE_CELL_LIST` gibi bir makro-hariç-tutma mekanizması YOK; `scripts/magic/gds/drc_batch.tcl` tüm birleştirilmiş GDS üzerinde tek, düz bir `select top cell; drc check` çalıştırıyor — SRAM macro'nun kendi iç geometrisi de generic dijital-hücre kurallarıyla kontrol ediliyor. Bu, hipotezi (macro black-box olarak görülmüyor) doğrudan kanıtla destekliyor, ama HENÜZ düzeltilip yeniden test edilmedi.
- **LVS:** Bu "3.831 hata, açıklanamıyor" değil — çok daha dar bir sorun. `run3`'ün `38-lvs.lef.log`'unda netgen, merge ÖNCESİ iki devrenin de **birebir aynı 149.689 device** olduğunu raporluyor. Sonra "Circuit was modified by parallel/series device merging." satırı geliyor, ve ancak BUNDAN SONRA 45.696 (layout) / 45.103 (schematic) olarak ayrışıyor — 593 device'lık fark tamamen bu merge adımından geliyor, ham extraction'dan değil. Device popülasyonunun yarısından fazlası (149.689'un ~80.000'i) decap/fill/tap dolgu hücreleri (`tapvpwrvgnd_1`: 17.327, `decap_12`: 30.537, `fill_1/2`: 25.368, vb.) — bunlar netgen'in paralel/seri merge sezgiselinin fiziksel çıkarım (gerçek substrate/well-tie bağlantısı) ile ideal şematik arasında farklı gruplamasına en yatkın hücre sınıfları. Bu aynı zamanda "mismatch" pin listesinin neden anlamsız göründüğünü de açıklıyor (örn. bir SRAM `prog_route_data[4]`'ün alakasız bir `s_axi_rdata[30]` ile eşleştirilmesi) — device sayıları ayrıştıktan sonra netgen'in net-eşleştirme algoritması "en iyi çaba" moduna geçip gürültü üretiyor, 3.831 bağımsız gerçek hata değil.
- **HENÜZ KANITLANMADI:** Hangi hücre sınıfının tam olarak asimetrik merge olduğu, ya da SRAM macro'nun bu LVS sorununa hiç karışıp karışmadığı. Bu, eleme yoluyla güçlü bir daraltma — doğrulanmış bir düzeltme değil.
- Detay: `results/sky130_sram_1tile_pnr.json`'un `interpretation.drc_root_cause_evidence` / `lvs_root_cause_evidence` alanları, `CLM-17` güncellendi.

## Bu turda yapıldı (2026-09-15, üçüncü ardışık tur — Docker hâlâ D:/C: paylaşmıyor)
Docker Desktop bu turda "UP" ama **artık D: VE C: scratchpad de dahil hiçbir yol paylaşılmıyor** (önceki turlarda hızlıca hata veriyordu, bu sefer de hızlı hata — asılı kalma yok, ama mount tamamen engelli). `docker images` listesi RailNet'le hiç ilgisi olmayan başka bir projenin (vela-ai/learnhouse) konteynerlerini gösteriyor — bu Docker Desktop kullanıcının başka işleri için paylaşılan, RailNet'e özel olmayan bir kurulum. 4-tile P&R'ı bu turda da denemedim; bunun yerine Docker gerektirmeyen gerçek bir teknik eksikliği kapattım:

**`auto` backend'in exactness'i "kanıtlanmadı" — artık kanıtlandı, kısmen.** İncelemede `railnet/runtime/linear.py`'de zaten test edilmiş (`test_cpp_kernel_fp64`, `rtol=1e-10`) ama **hiçbir yerden erişilemeyen** bir `precision="fp64"` modu bulundu — ne `RailNetModel`, ne CLI bunu dışarı açmıyordu. Yani hızlı VE doğru (cpp+fp64) bir yol zaten vardı ama kullanıcı ona hiç ulaşamıyordu.
- **Ölçüldü (gerçek Gemma3 1B, 26 katman, 3 token, 262.144 logit):** `auto` (fp32) vs `numpy` (fp64): **max abs fark = 3.15e-5**, tüm 262.144 logit farklı ama küçük, **argmax birebir aynı** (ikisi de token 107). Bug değil, float32 vs float64'ün beklenen maliyeti.
- **Düzeltildi:** `precision` parametresi `RailNetModel.__init__`/`.load()`'a eklendi, `_rail_backend`'e taşındı; `railnet run`/`railnet generate` CLI'a `--backend` ve `--precision` flag'leri eklendi (**daha önce CLI'dan backend seçmek bile mümkün değildi** — sadece env var `RAILNET_BACKEND` ile).
- **Test edildi:** `tests/exactness/test_mixed_precision_runtime.py::test_cpp_fp64_precision_matches_numpy_closely` (yeni) — `precision="fp64"`'ün `fp32`'den ÖLÇÜLEBİLİR şekilde daha yakın olduğunu doğruluyor. 433/433 test geçiyor (432 eski + 1 yeni).
- **Devam eden ölçüm (arka planda, `brpxzkxz2`):** gerçek 1B modelde `cpp+fp64` vs `numpy` karşılaştırması — senteti-tensör seviyesinde (~8.88e-16) zaten doğrulandı, tam model sonucu bekleniyor.
- `results/backend_precision_comparison.json` yazıldı, `README.md` güncellendi.

## Bu turda yapıldı (2026-09-15, dördüncü ardışık tur — Docker bu sefer tamamen KAPALI)
`docker info` bu turda bağlantı hatası verdi (`dockerDesktopLinuxEngine` pipe bulunamadı) — önceki turlarda en azından "UP" idi, şimdi daemon hiç çalışmıyor. 4-tile P&R/DRC-LVS düzeltmesi yine denenemedi. Bunun yerine, `precision` CLI gap'iyle AYNI KALIPTA ikinci bir gerçek eksiklik bulundu ve düzeltildi:

**`compile_model()`'in `mixed_precision` parametresi (MLP=int8, attention=bf16 — zaten test edilmiş, `tests/exactness/test_mixed_precision_runtime.py`) CLI'dan hiç erişilemiyordu.** `railnet compile` komutunda `--mixed-precision` flag'i yoktu.
- **Düzeltildi:** `railnet/cli.py`'ye `--mixed-precision` flag'i eklendi, `compile_model(..., mixed_precision=args.mixed_precision)` olarak geçiriliyor.
- **Gerçek Gemma3 1B üzerinde doğrulandı:** `railnet compile ... --only "model.layers.0.mlp.gate_proj.weight" --mixed-precision` → manifest `mixed_precision: true`, `policy: {mlp: int8, attn: bf16}`, tensör gerçekten `dtype=int8` ile `PASS` derlendi.
- **Yeni:** `tests/unit/test_cli.py` (14 test) — CLI'nın hiç test edilmediği fark edildi (bu iki gap da testle değil, elle okuyarak bulunmuştu), argparse dispatch'inin flag'leri gerçekten doğru kwarg'lara ilettiğini doğruluyor (`compile_model`/`RailNetModel.load` mock'lanarak, gerçek model gerektirmeden hızlı).
- **447/447 test geçiyor** (433 önceki + 14 yeni).
- README güncellendi.

## Docker nihayet çalışıyor (2026-09-15, beşinci tur) — P&R devam ediyor
Kullanıcı Docker Desktop'ı sıfırdan kurdu. `docker info` hızlı yanıt veriyor, **D: sürücüsü paylaşımı aktif ve mount gerçekten çalışıyor** (`docker run -v "D:/...:/test"` artık dosyaları listeliyor). Görüntü önbelleği sıfırlanmıştı; `ghcr.io/the-openroad-project/openlane:ff5509f6...` (1.62GB) yeniden çekildi, sorunsuz. `pdk_root`/`pdk_root2` (scratchpad'de, Docker'ın kendi reset'inden etkilenmeyen host diskinde) hâlâ duruyordu — PDK'yı yeniden indirmeye gerek kalmadı, `pdk_root2`'deki `0fe599b2af...` sürümü (OpenLane image'ının eşleştiği PDK) `sky130_sram_1kbyte_1rw1r_8x1024_8` macro dosyalarıyla birlikte tam.

İlk mount denemesi PDK_ROOT yapısını yanlış anladığım için başarısız oldu (`/pdk/sky130A` bulunamadı) — `volare`'nin normalde oluşturduğu `$PDK_ROOT/sky130A` sembolik bağını taklit etmek için ikinci bir `-v` mount'u (`.../sky130A:/pdk/sky130A`) eklendi, düzeldi.

**`run5` tamamlandı — KESİN DOĞRULAMA.** Hiçbir rakip container olmadan, Docker VM'in tüm 7,7GB belleğiyle, flow başından sonuna kadar kesintisiz çalıştı (`manufacturability.rpt`, `metrics.csv` normal şekilde yazıldı). Sonuç: `tritonRoute_violations=0`, `magic_drc_violations=708145`, `lvs_total_errors=3831` — **`run3`/`run4` ile birebir aynı sayılar.** Bu artık kanıtlanmış: DRC/LVS sorunları kesintiye uğramış run'ların yan etkisi DEĞİL, gerçek ve deterministik. DRC rapor dönüştürme adımı (`drc_rosetta.py`) yine "child killed" ile öldü ama bu sefer net: container'ın kendisi hiç bellek baskısı görmedi (`docker stats` hep düşüktü) — sadece o tek Python alt-süreci, muhtemelen 708K violation'ı Python nesnesine çevirirken kendi içinde patlıyor. `QUIT_ON_MAGIC_DRC=0` sayesinde flow devam edip final raporları üretti.

**LVS kök nedeni artık KANITLANDI (tahmin değil):** PDK'nın kendi `libs.tech/netgen/sky130A_setup.tcl` dosyasını okudum — decap/fill/tapvpwrvgnd/fakediode hücrelerini LVS karşılaştırmasından hariç tutan `ignore class` bloğu ZATEN VAR, ama `if { $::env(MAGIC_EXT_USE_GDS) }` şartına bağlı — bu tasarımın config.json'ı bu değişkeni hiç ayarlamamıştı (varsayılan 0). Ayrı, koşulsuz bir blok ise aynı hücreleri "parallel enable" (merge-edilebilir) işaretliyor — işte asimetrinin kaynağı tam olarak bu.

**`run6` (fix denemesi) SONUÇSUZ — pratikte takıldı, iptal edildi.** `config.json`'a `MAGIC_EXT_USE_GDS: 1` + `LVS_EXTRA_STD_CELL_LIBRARY` eklenerek denendi (scratchpad'deki çalışma kopyasında, henüz repo'ya işlenmedi). Flow sorunsuz ilerledi (step 35'e kadar), AMA `MAGIC_EXT_USE_GDS=1` LVS extraction'ı LEF-mode'dan GDS-mode'a çevirdiği için Magic artık SRAM macro'nun TAM TRANSİSTÖR SEVİYESİNDE extraction'ını (`ext2spice`, hücre hücre: `bitcell_array`, `dummy_array`, `replica_column`, ...) yapmaya başladı — bu adım `railnet_top`'un (üst seviye, tüm hiyerarşi) extraction'ında **~1 saat boyunca hiç ilerlemeden takıldı** (CPU/disk I/O sıfıra yakın, log dosyası değişmedi — gerçek bir hang, sadece yavaşlık değil). Aynı zamanda host makinenin geneli de yavaşladı (basit `docker stats` bile gecikti, yerel pytest normalde ~160s sürerken 645s sürdü). Kullanıcıyla görüşüldü, **container durduruldu, LVS/DRC konusu şimdilik bırakıldı.**

**Sonuç:** LVS kök nedeni hâlâ doğru anlaşılmış durumda (PDK'nın kendi netgen setup'ındaki `MAGIC_EXT_USE_GDS`'e bağlı `ignore class` bloğu) ama pratik düzeltme yolu (`MAGIC_EXT_USE_GDS=1`) bu tasarım için pratikte çok maliyetli/hang'e yatkın çıktı. Repo'daki `config.json`'daki PDK yol düzeltmesi (yanlış `c6d73a35f5...` → doğru `0fe599b2af...`) commit edildi (`8793d08`), ama `MAGIC_EXT_USE_GDS` fix'i repo'ya İŞLENMEDİ (doğrulanamadı).

## Sıradaki adımlar (öncelik sırasıyla, güncel — 6. turun sonu)
1. **`main` şu anda `origin/main`'in çok sayıda commit ilerisinde ve hiç push edilmedi.** Kullanıcıya sorulmadan push YAPILMADI. Kullanıcı push isterse yapılabilir.
2. **En değerli sıradaki iş (Docker'sız, düşük risk):** Bölüm 7'de önceliklendirilen **compact route indexing**'i `compile_model`/`CompiledTensor`'a entegre etmek — gerçek, ölçülmüş, lossless ~%20 depolama kazancı, prototip zaten hazır ve test edilmiş (`railnet/artifacts/route_packing.py`). Bkz. `docs/research/ENGINEERING_RESEARCH_2026-09-15.md` §1, §7.
3. **LVS düzeltmesi için alternatif bir yol düşünülmeli** (GDS-mode yerine): örneğin sadece LVS adımını izole çalıştırıp `MAGIC_EXT_USE_GDS`'in NEDEN bu kadar yavaş/hang olduğunu Magic loglarından anlamak, ya da netgen setup'ını GDS-mode'a geçmeden decap/fill/tap'i hariç tutacak şekilde manuel özelleştirmek (PDK dosyasını değiştirmeden, tasarıma özel bir netgen setup override'ı ile). Düşük öncelik — büyük P&R zaman maliyeti riskli.
4. DRC (708K violation) için ayrı bir kök-neden-temelli düzeltme hâlâ denenmedi (macro'yu DRC adımında LEF-abstract geçirme fikri).
5. 4-tile SRAM macro P&R'ı hiç denenmedi.
6. ✅ precision fp64 CLI erişimi, ✅ mixed_precision CLI erişimi, ✅ compact route indexing prototipi — hepsi bu oturumda tamamlandı.

## Dürüstçe hâlâ kanıtlanmamış / eksik olanlar
- Gerçek fiziksel donanım (FPGA kartı, ASIC tapeout) — hiç yok, bilinçli olarak
- **1-tile sky130 DRC/LVS temiz değil** — Magic DRC 708K violation, LVS 3.831 hata ("netlists do not match"). Kök neden ANLAŞILDI (PDK netgen setup'ının `MAGIC_EXT_USE_GDS`'e bağlı ignore-class mantığı) ama pratik düzeltme denemesi (`run6`) GDS-mode'un aşırı yavaşlığı/hang'i yüzünden sonuçsuz kaldı — bkz. CLM-17
- 4-tile P&R sonucu — hiç denenmedi
- **Route-table depolama sıkıştırması — artık gerçek bir çözümü var** (compact indexing, ~%20 lossless kazanç, ölçüldü ve prototiplendi) ama henüz `compile_model`/runtime'a entegre edilmedi — bkz. `docs/research/ENGINEERING_RESEARCH_2026-09-15.md`
- Multi-chip ölçekleme (32B/64B/128B) — mimari hedef, ölçülmedi
- ~~Varsayılan üretim kernel'inin (`auto`/C++ SIMD) tam exactness'i — kanıtlanmadı~~ **ÖLÇÜLDÜ (2026-09-15):** `auto`/fp32 max abs logit farkı 3.15e-5 (bug değil, float32 maliyeti), `cpp+fp64` (artık CLI'dan erişilebilir) 8.70e-14'e düşürüyor. Bkz. CLM-18, `results/backend_precision_comparison.json`. Hâlâ bit-exact DEĞİL (farklı toplama sırası) — bu beklenen, çözülecek bir "bug" değil.
- FP16/FP32 dtype desteği — derleyici `NotImplementedError` fırlatıyor, hiç implement edilmedi (büyük bir iş, "yeni özellik" kategorisinde — sağlamlaştırmadan düşük öncelikli)
