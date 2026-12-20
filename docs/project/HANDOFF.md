# Devir notu — RailNet (2026-10-06, bulut oturumu)

> İşi devralacak ajan içindir. Bu dosya git'te tutulur (kullanıcı kararı, 2026-09-26). Gizli bilgi
> (anahtar, token) yazmayın. Kalıcı proje bilgisi `PROGRESS.md`'ye, ölçüm sonuçları `results/`'a
> aittir.

## 0. Önce okuyun

- **2026-12-20:** depo `https://github.com/ammqr2011/RailNet`'e taşındı ve klasörler düzenlendi: bu dosya ve
  `PROGRESS.md` artık `docs/project/`'te, `ARCHITECTURE.md`/`SPEC.md` `docs/`'ta, eski belgeler `docs/archive/`'da,
  makalenin önceki sürümleri `paper/earlier/`'da (ayrıntı: `PROGRESS.md` en üst girdi). Aşağıdaki eski yollar
  (`PROGRESS.md`, `SuperRail/` ...) bu yeni yerlere göre okunmalı. **Kullanıcı bu değişikliklerin push
  edilmemesini istedi.**

- Kullanıcı Türkçe yazar; **raporları Türkçe verin**. Adımlar arasında onay beklemeyin; işi uçtan uca
  (kod → test → gerçek veriyle doğrulama → dokümanlar → commit → push) bitirin.
- Temel hedef (değişmez): yapılandırılabilir, modelden bağımsız bir AI çipi. Her iddia **ölçülmüş mü
  modellenmiş mi** açıkça yazılır; çürüyen hipotezler dokümanlarda açıkça belirtilir, silinmez.
- `PROGRESS.md`'nin en üstteki girdisi bu turun ayrıntılı kaydıdır.

## 1. Bu oturumun ortamı (Linux bulut konteyneri — kullanıcının Windows makinesi DEĞİL)

| Konu | Durum |
|---|---|
| Dal | `claude/focused-keller-vapsug`. Kullanıcı `main`'e push'u onayladı (2026-09-26): `main` bu dala ileri sarıldı (`70c61e9..365fa65`, force-push yok, CI yeşil commit). Yeni iş yine bu dalda, CI yeşil olunca `main`'e ileri sarılır. |
| Makine | 4 vCPU Intel Xeon @ 2.8 GHz (AVX-512 var, kütüphane `-mavx2` ile derleniyor), 15 GB RAM, L2 1 MB/çekirdek |
| Model | `git lfs pull --include=model_data/model.safetensors` çalışıyor (sha256 `3d4ef8d7…`, LFS oid'iyle aynı). Hugging Face ağ politikasıyla kapalı (403). |
| Docker | İstemci var, daemon yok → OpenLane/sky130 burada koşulamaz. |
| Araçlar | `pip install -e ".[dev,rtl]"` yeterli; P&R için `pip install yowasp-nextpnr-ecp5` çalışıyor. `tokenizers` bu turda kuruldu (reproduce_gemma ister). Editable kurulum: eski bir commit'i ölçmek için worktree + `PYTHONPATH=<worktree>` şart, yoksa yeni kod yüklenir. |

## 2. Bu oturumda yapılanlar (hepsi `claude/focused-keller-vapsug`'da)

`main` = bu dal (365fa65'e kadar ileri sarıldı; kullanıcı onayı).

1. **`main`'deki kırık CI** (`c11e2d3`, `76e6ab1`, `90b78a0`).
2. **Kesin fp64 çekirdeği v3** (`22d47d7`) ve **şerit zamanlamalı planı** (`9413a4d`): v1 ile bit-bit
   aynı; katman 0 × 26 decode 201 ms (v2 922, BLAS fp64 89), plan 5.50 B/ağırlık (CLM-43).
3. **FP16** (`444bef3`, `70ad7eb`): kayıpsız derleme + FP16 model uçtan uca (CLM-44).
4. **Derleyici ~7.5× hızlı** (`50ff3ca`, CLM-45).
5. **Kesin kart FP16 rail'leri** (`85ce0dd`, CLM-46, yalnız simülasyon; FP16'lı yapı P&R edilmedi).
6. **Tam model derlemesi (182/182 PASS) + v3 uçtan uca** (`1d17f1f`): 0 / 262,144 logit biti, 26/26
   katman, v3 ve v2 float64 logitleri bit-bit aynı (`results/gemma_repro_v3.json`,
   `results/v3_full_model_identity.json`). `compiled/` git dışında, bu konteynerde duruyor.
7. **LM head** (`1d17f1f` yerel çözme; bu turda **tanımlı toplama sırası**, CLM-47): LM head
   302.8 → 33.2 ms; kesin decode 1,539 → 706 → 678 → **355 ms/token (2.82 tok/s)**. SAYISAL
   DEĞİŞİKLİK: logitlerin son bitleri artık makineden bağımsız; önceki kayıtlar dgemv ile.
8. **Derleyici ~3× hızlı** (bu tur, CLM-48): artımlı onarım denemeleri + sayım-yalnız arama; k_proj
   29.7 → 9.5 s, çıktı aynı. **FP16 kiremidi P&R** (CLM-46): +~20 LUT4, Fmax aynı (gürültü içinde).
9. **Bu tur:** tam model yeni derleyiciyle 1,141 s, bayt bayt aynı; CPU yükü altında decode 1,445 →
   525 ms/token (GOMP_SPINCOUNT + guided, CLM-50); rail sayısı ödünleşimi ölçüldü (CLM-49).
10. Sonra: ilk token 18.4 → 11.6 s (planlar arka planda, CLM-51); FP16'lı kartın tamamı P&R (+%0.6 LUT).
    Testler: 1170 geçti, 10 atlandı (numba kurulu değil).
11. **Ölçüm disiplini:** zamanlama ölçerken başka hiçbir şey koşturmayın (tek meşgul çekirdek bile
    OpenMP çağrılarını 20–80× yavaşlatabiliyordu; şimdi ~1.3×).

3c. **2026-10-01:** kart iptali/kurtarma (CLM-66; `docs/CARD_INTERFACE.md` "Aborting a dispatch"),
   kesin int8 LM head argmax'ı (CLM-67, host işi 49.7 → 39.1 ms/token), CLM-36 geniş örnekte doğrulandı
   (24 istem + 295 token pasaj), CLM-65 CPU çoklu dizi 2.02×. `main` = 31e6cf1 (CI yeşil); 184d75c ve
   e32aa36 CI'da.

3d. **2026-10-05:** kullanıcının 919d4fe/16cb7f5 commit'leri incelendi (CI kırmızıydı → düzeltildi;
   abort bitişi kayıtlardan + `resp_r` istisnası; Windows DMA beklemesi mypy-temiz; `preload` int8 kopyayı
   `start_q8_head` ile başlatıyor; `host_step_cost.py` kopyayı bekliyor). Kart için: `write_driver`
   (LitePCIe sürücüsü `DMA_BUFFER_PER_IRQ 1`), `railnet generate --litepcie`, `build_acorn_bitstream.py
   --rmw-reg` (burada Vivado'suz uçtan uca çalıştı), `docs/HARDWARE_ACORN_SETUP.md` gerçek komutlarla.
   Host işi/token 34.2 → 26.3 ms (GELU `x*x*x`; OpenBLAS 1 iş parçacığı — her çekirdekte koşunca tek
   meşgul çekirdek 1024 bağlamda adımı 20.8 → 143 ms yapıyordu; `railnet/blas.py`). CPU yolunun belleği
   tepe 5.1 → 3.9 GB (rota kimlikleri plan kurulunca bırakılıyor). `main` = 89b0a93.
   **Dikkat:** `run_in_background` ile başlatılan bir işi `kill -STOP` ile duraklatmayın — görev
   yöneticisi onu bitmiş sayıp öldürüyor (exit 147). Uzun P&R'leri `setsid nohup ... &` ile başlatın.
   **Dikkat:** oturum boşta kalınca konteyner geri alınıyor (2026-10-05'te iki kez) ve `setsid nohup`
   ile başlatılan P&R'ler de ölüyor. Saatler süren P&R'leri ancak oturum aktifken koşturun ve
   bitene dek düzenli yoklayın; tur bitince kaybolurlar.
   **Dikkat:** `scripts/verify_all_claims.py` araştırma betiklerini yeniden koşturup `results/`'u
   (yüklü makinede ölçülmüş sayılarla) üzerine yazıyor — sonra `git status`'a bakıp geri alın.

3e. **2026-10-06:** 40 rastgele abort (hepsi kesin; `research/card_abort_fuzz.py`); tile başına aktivasyon
   kopyası (`hardware/rtl/synth_attrs.py`: Yosys aynı FF'leri birleştiriyordu — 12 tile'ın aktivasyonu tek
   kayıttı) ve dışa aktarılan Verilog'da Vivado öznitelikleri; **ECP5-85F'te 14 tile abort motoruyla
   timing-temiz (63.01 MHz)**; Artix-7 12 tile 55.93 MHz (kopyalarla); flush hub+tile kayıtlı (seed 1'de
   50.36 — seed 2 karşılaştırması koşuyordu); `AxisSkid` CDC ile çekirdek arasına; Acorn XDC'sinde saat
   grupları + `ASYNC_REG`; ayrıştırılmış artifact önbelleği (ilk token). Artix-7 P&R'ı yük altında yavaş:
   12 tile ~15 dk tek başına, 4 iş paralelken router iterasyonu 2–3 dk. 24 tile Artix-7 yönlendirmesi
   koşuyordu (iter 2: 5,945 aşırı kullanım). Sonuçlar: `results/artix7_card_pnr_t12_*`, `..._t24_*`.

3f. **2026-10-06 (ikinci yarı):** host matematiği makineden bağımsız (CLM-69, `railnet/hostmath.py`,
   `railnet_host_*`): numpy'ın exp/tanh/power'ı SIMD hedefine, sin/cos C kütüphanesine, dikkat çarpımları
   OpenBLAS çekirdeğine bağlıydı → Gemma3 1B gizli durumlarının %98'i makineden makineye farklıydı; şimdi
   emüle edilmiş üç CPU profilinde tek hash. float64 yolu artık BLAS çağırmıyor (fp32 yolu ve yoğun
   referans hâlâ numpy). Yeni bir host işlemi eklerken numpy'ın transandantallerini/`@`'ını float64
   yolunda KULLANMAYIN — `hostmath` üzerinden gidin (test: `tests/unit/test_hostmath.py`).

3g. **2026-10-06 (akşam):** seed'li örnekleme (CLM-70: `--temperature --top-k --top-p --seed`; top-k int8
   LM head'in sınırından kesin; aynı seed → üç CPU profilinde aynı token'lar). v3 plan önbelleği (CLM-71,
   `railnet/runtime/plan_cache.py`, `~/.cache/railnet/plans`, 2.76 GB): ilk token 13.8 → **3.85 s**; rota
   kimlikleri artık ilk istendiğinde okunuyor (`route_ids_loader`). Plan kurmayı test eden testler önbelleği
   kapatıyor (`RAILNET_PLAN_CACHE=0`) — yeni bir plan testi yazarken aynısını yapın ya da
   `RAILNET_CACHE_DIR`'i tmp'ye çevirin. **Konteyner ~3 saat boşta kalınca yeniden başladı** (P&R'ler öldü;
   dosyalar kaldı) ve sonrasında aynı kod ~%40 yavaş ölçtü: CPU ölçümlerini aynı oturumda eski kodla A/B
   yapın (`git archive <rev> railnet | tar -x` + `compiled`/`model_data` symlink). Artix-7: skid seed 1
   yönlenmedi; skid seed 3 53.50 MHz (kritik yol: `aborting` → Stage B `_starting` → uzak FF reset'i).
   Stage B başlatma hub + tile başına kayıtlı yapıldı (grid.py `start_hub`/`start_t`; yoldaki başlatma
   `tile_busy` sayılıyor) — P&R ve donanım testleri koşuyordu.

3h. **2026-10-06 (gece) — Kızılelma:** ROADMAP'te büyük hedefler K1–K6. K1 `railnet serve` bitti (CLM-72;
   `docs/SERVING.md`), K4'te güncel RTL ve kart üstü ile tam Gemma token'ı bit-bit (CLM-73,
   `VerilatorBridge(card_top=True)`). `HOST_MATH_VERSION` 2 (softmax 8 şeritli toplam) — hidden state
   bitleri bir kez daha değişti; `research/host_cross_machine.py` boş makinede yeniden koşulup CLM-69'daki
   hash güncellenmeli. Sıradaki: sunucu throughput ölçümü (boş makine), Artix-7 B=4 P&R sonucu → K3 modeli
   (`card_throughput_model_bf16w.py`'de B=4 Acorn satırı hazır), ECP5 14 tile yeni RTL, K4 için LitePCIe
   DMA + LiteDRAM'li tam SoC simülasyonu (PHY'ler yerine model gerekiyor).

3i. **2026-10-06 (gece, devam) — K1 hızlandı:** sunucu artık dizi başına thread yerine tek yığılmış ileri
   geçiş koşuyor (`RailNetModel.run_layers_multi`, `railnet.transformer.Segments`; dikkat dizi başına,
   gerisi tüm satırlarla bir kez; Gemma/Llama/Qwen ortak `self_attention`). Çekirdeğin 8-token blokları
   AVX-512'de (çalışma zamanında seçiliyor, `railnet_v3_avx512`, `RAILNET_AVX512=0`; bitler AVX2 ile
   aynı, testli). Gemma3 1B, 8 kullanıcı: 4.1 → 5.7 → **6.6 tok/s**; kararlı durumda 8 dizilik adım
   997 ms (doğrusallar 777, dikkat 101, LM head 86). Sınır doğrusallar: satır başı maliyet ~8 satırdan
   sonra düşmüyor (token tabloları rastgele okunuyor; down_proj'un 885 KB tablosu L2'yi aşıyor — işaretli
   tek tablo ile yarıya inebilir, plan biçimi değişir). **CI bu commit'lerde faturalandırma yüzünden hiç
   başlamadı** (GitHub: "recent account payments have failed or your spending limit needs to be
   increased") — kullanıcı GitHub Billing'i düzeltmeli; o zamana kadar main yalnız yeşil commit'e
   (bd744c8) ilerletildi, yerel ruff/mypy/pytest koşuluyor.

3j. **2026-10-07:** sunucuda adım bütçesi (`max_step_tokens` 32): uzun prompt gelince üretenlerin en uzun
   beklemesi 15.5 → 1.9 s, token'lar aynı. Konteyner yeni makinede (2 MB L2): 8 kullanıcı 11.6 tok/s.
   ECP5 14 tile + startreg yönlenmedi (durduruldu). Sıradaki: Artix-7 B=4 P&R (yeniden), tam yerel test
   koşusu (GitHub CI faturalandırma yüzünden kapalı), down_proj tablosunu yarıya indirmek (işaretli giriş).

3k. **K4'ün kalanı — LitePCIe DMA'lı tam yol (plan, 2026-10-07):** LitePCIe 2024.12'nin depo içi test
   modelleri (`test/model/{host,chipset,phy,tlp}.py`: TLP seviyesinde host belleği, MWr/MRd/CplD) GitHub'dan
   alınabiliyor (PyPI paketinde yok). Gerçek DMA motorları (`LitePCIeDMA` okuyucu/yazıcı, döngü kipi,
   MSI) + `FrameGate`/`FramePad` + dönüştürücüler migen simülasyonunda koşar; eksik olan kartın kendisi:
   Verilator köprüsü yüksek seviyeli çağrılar sunuyor (write_csr / stream_activations / read_results),
   migen ile çevrim çevrim eşleme için C++ harness'a port-seviyesinde `set/get + tick` API'si
   eklenmeli (AXI-Stream s_axis/m_axis, AXI-Lite, iki saat). Sürücü tarafı: litepcie çekirdek
   sürücüsünün halka tampon mantığının (DMA_BUFFER_COUNT × 8 KB, DMA_BUFFER_PER_IRQ 1, yazıcı/okuyucu
   sayaçları) Python modeli, `LitePCIeCardTransport`'un dosya arayüzünün yerine. Tahmini iş: 1 gün.

3l. **2026-10-07 — K6 açıldı:** `scripts/setup_sky130_tools.sh` (conda + PyPI, Docker yok) ve
   `research/sky130_ol2.py export|collect`; `hardware/asic/ol2/stage_b_exact` r5 temiz (CLM-74).
   Sıradaki K6 adımı: tam bir kesin tile — lane akümülatörleri (256 × ~48 bit × 3 lane) için OpenRAM
   sky130 makroları (`git clone https://github.com/efabless/sky130_sram_macros`; git erişimi var,
   GitHub release indirmeleri yok), kod çözücü dışarıda (paylaşılan) tutulabilir. Ayrıca önek önbelleği
   ölçümü (`research/serving_prefix_cache.py`) boş makinede koşulmalı.
3m. **2026-10-07 — K7 uzun bağlam:** `KVCache` artık `start`/`window` taşıyor; yerel (kayan pencereli)
   katman önbelleği görünmeyen anahtarları 8'in katları hâlinde düşürüyor → bitler tam önbellekle aynı
   (`tests/unit/test_long_context.py`, `docs/LONG_CONTEXT.md`); 32k'da KV 3,335 → 563 MB. Uzun
   prompt'lar 512'lik parçalarla (`generation.PREFILL_CHUNK`). Sunucuda `--kv-cache-mb`. Dikkat: disk
   dolunca (OpenLane koşuları) her şey ölüyor — OpenLane koşularından sonra ara adımları silin, yalnız
   `final/` tutun. Ağ açıldı: `model_data_qwen/` (Qwen2.5-0.5B-Instruct) indirildi;
   `research/second_model_family.py` derlemeden sonra K5 doğrulamasını yapıyor
   (`railnet compile model_data_qwen/model.safetensors --out compiled_qwen --jobs 4`).
   Ölçüm betiklerinde P&R'ı duraklatırken `pkill -f`/`pgrep -f` kullanmayın (kendi kabuğunuzu
   eşler ve durdurur): `pgrep -x nextpnr-xilinx`.

3n. **2026-10-07 — K4 kart üstü simülasyonu, K5 bitti, DDR3 açılışı:** `hardware/fpga/board_sim.py`
   (Verilator: LitePCIe uç noktası/DMA/MSI/LiteX bus/çerçeveleme/kart; TLP host + stok sürücü modeli;
   transport ve sürücü değiştirilmeden; `tests/hardware/test_board_sim.py`, `research/board_dma_cosim.py`).
   Bulduğu 4 hata düzeltildi (DMA uçları, 32-bit DMA adresi, FramePad kuyruk tamponu + sayaçla bekleme,
   yükleme bariyeri; ayrıntı PROGRESS ve docs/CARD_INTERFACE.md). Kart üstünde artık VexRiscv + BIOS (DDR3
   `sdram_init` + seviyeleme). BIOS derlemesi için: litex-hub `gcc-riscv64-elf-newlib` (+ anaconda main
   kanalı), `pythondata-software-picolibc@2024.12` (`SETUPTOOLS_USE_DISTUTILS=stdlib --no-build-isolation`),
   `ninja<1.12`, `pythondata-cpu-vexriscv`, `pythondata-software-compiler_rt`. K5: Qwen2.5-0.5B CPU'da ve
   kart RTL'inde kesin (CLM-76); `eos_token_id` tek sayı hatası düzeltildi. Disk: `hardware/fpga/build/
   board_sim/` her yapı 138 MB (önbellek anahtarı artık zaman damgasız; eski yapılar silinebilir).
   Sonra (aynı gün): transport çerçeveyi önce yazıp sonra kapıyı kuruyor (yavaş host yarışı, simülasyonda
   gösterildi), yüklemeler ≤64 tampon; çerçeveleme 128 bit (`WideFrameGate`/`WideFramePad`): dispatch
   14,000 → 6,085 çevrim. CLM-77. `research/rtl_full_model_verilator.py --board`: tüm Gemma token'ı kart
   üstü simülasyonundan (1 katman ✅; tamamı koşuyor, ~1-2 saat). SmolLM2-360M (Llama mimarisi, Apache-2.0)
   indirildi, `compiled_smollm2` derleniyor → `research/second_model_family.py --compiled compiled_smollm2
   --source model_data_smollm2/model.safetensors --out results/smollm2_360m_end_to_end.json`.
   GitHub push bir süre 500 verdi (GitHub tarafı; birkaç dakika sonra geçti). CI hâlâ faturalandırma
   yüzünden başlamıyor. Sıradaki: B=4 Artix P&R sonucu → K2/K3 modeli; K6 tile koşuları (disk!).

3o. **2026-10-07 (akşam) — konteyner yeniden başladı (arka plan işleri öldü):** `ps` boşsa önce bunu
   düşünün; diskteki her şey (scratchpad dahil) duruyor. Disk önbelleği (prefix cache) tamamlandı
   (`e63072c`: silinen/bozuk girdi unutuluyor). **SmolLM2-360M-Instruct kesin** (CLM-78, `b8888d8`):
   224/224 PASS, 314.6M ağırlık 0 bit, 3 prompt logit + 32 katman bit-bit, 6 sohbet serviste aynı; kart
   RTL koşusu (`results/rtl_full_model_verilator_smollm2.json`) sürüyor. **K4:** `--board --layers 1`
   Gemma katmanı kart üstü yolundan bit-bit (yükleme 106 s, koşu 81 s) → tam model koşuyor
   (`results/rtl_full_model_verilator_board.json`, ~1.5 saat). **B=4 Artix P&R:** önceki deneme (beta
   0.3, seed 3) router2'de ~350 aşırı kullanılmış düğümde takıldı (7 iterasyon, saatler) → beta 0.25 /
   seed 1 ile yeniden (`scratchpad/a7b4.sh`, worktree `scratchpad/wt_b4`). **K6:** sky130 araçları
   `scratchpad/ext/mamba/ol2/bin` (PDK `scratchpad/ext/pdk/share/pdk`); SRAM'li tile'ın eski koşusu
   (s2) disk dolunca öldü ve SRAM makroları güç ağına bağlanmamıştı (`PDN_MACRO_CONNECTIONS` yok olan
   `vccd1` ağına bakıyordu → `VPWR VGND vccd1 vssd1`); s3 koşuyor (`scratchpad/ext/run_tile_sram3.sh`,
   sonra `python research/sky130_ol2.py collect exact_tile_sram --run s3`). Plan önbelleği
   `~/.cache/railnet/plans` 5.4 GB (Gemma+Qwen+SmolLM2; `railnet cache --clear plans`).

3p. **2026-10-07 (gece) — K4 ✅, K6 SRAM tile'ı:** tüm Gemma3 1B kart üstü yolundan bit-bit (CLM-77,
   `results/rtl_full_model_verilator_board.json`, ~1 saat). SmolLM2 kart RTL'inde de bit-bit (CLM-78).
   **K6c SRAM tile'ı (`hardware/asic/ol2/exact_tile_sram`):** s2–s11 denemeleri commit mesajlarında. Öğrenilenler:
   (1) `PDN_MACRO_CONNECTIONS` tasarımın ağlarını (VPWR/VGND) ister — testi var; (2) OpenROAD 2024-02'nin
   GRT anten kontrolü diyotlar sürücünün yanına yığılınca `ODB-0390/0391 order_wires failed` ile düşüyor →
   `DIODE_PADDING: 2` çözdü, sezgisel diyot kapalı; (3) Magic'in DEF kipindeki DRC'si LEF özetleriyle her
   satırda sahte nwell.4 verir, GDS kipindeki DRC OpenRAM bit hücrelerinde patlar (725 MB rapor, OOM) →
   `RUN_MAGIC_DRC: false` + `hardware/asic/ol2/drc_macro_abstract.tcl` (makrolar LEF özeti; pozitif kontrolle
   doğrulandı: 0.05 µm met1 karesi 12 hata); (4) OpenRAM makrosu dout'u düşen kenardan sonra veriyor →
   yarım çevrimlik yol (yavaş köşe −2.4/−3.1 ns) → makrolar ters saatle (`bf16w_tile.py`); (5) makro pinleri
   dört kenarda → kanallar genişletildi (s11, 1500×1600 µm). s4: LVS temiz, DRC 0 (özet yöntemi), anten 77;
   s10: LVS temiz, anten 98. **OOM dikkat:** GDS DRC + nextpnr birlikte 15 GB'ı aştı; uzun işlerin
   `oom_score_adj`'ini yükseltin (kendi süreçlerinizi düşüremezsiniz). B=4 Artix P&R: router2 iki kez
   takıldı (~350 / ~1,100 aşırı kullanım); `--router router1` ile koşuyor (`scratchpad/a7b4r1.sh`).

3q. **2026-10-08 (gece yarısı) — K6c ✅ (kısmi), yerel testler, B=4 teşhisi, uzun işler:** K6c SRAM tile'ı
   s12 (CLM-79): Magic DRC 0 (makro özeti yöntemi), LVS 0, 9 köşede 50 MHz; 14 anten ağı. Yerel testler
   7fbfbb0'da: `tests` 1,331 geçti / 10 atlandı, `hardware/rtl` 87 geçti (GitHub CI hâlâ faturalandırma).
   Disk önek önbelleği ölçüldü: yeniden başlatmadan sonra TTFT 106.8 → 1.98 s. **B=4 Artix:** 12 tile üç
   denemede yönlenmedi; 8 tile da router2'de **aynı 1,141 aşırı kullanımda** takıldı → tile sayısından
   bağımsız, ortak bir yapı (aktivasyon/sonuç yolu, CDC'ler?) şüpheli; teşhis için 4 tile × B=4 koşuyor
   (`scratchpad/a7b4t4.sh`; 2 tile mümkün değil: program kelimesi kart belleği kelimesine sığmıyor).
   **K6b FF tile (`exact_tile`, t3):** heuristic diyotla OpenROAD anten denetleyicisi segfault (t2) →
   kapalı; GRT sonrası 1,503 → 1,334 anten ağı (uzun teller; tam imza beklenmez, alan/zamanlama için).
   **Konteyner bu gece 3 kez yeniden başladı:** uzun OpenLane koşuları kaldığı adımdan
   `--run-tag <t> --from <Step>` ile sürer — ama `prune_run.py` silinmiş dosyaları eski state'lerde
   null'lamalı (yapıyor) ve state dosyalarının mtime'ını korumalı (OpenLane en yeni state_out'tan başlar;
   yapıyor). Yarım kalan adım dizinini silip sonraki adımdan `--from` verin.

3r. **2026-10-08 (sabah) — son durum:** K2: B=4 kart Artix-7'de açık araçlarla **4 tile'da yönlendi**
   (61.97 MHz, modellenmiş 4 dizide 0.83 tok/s); 6, 8, 12 tile yönlenmedi (~500 / ~1,140 / ~350–1,140 aşırı
   kullanımda plato; `results/artix7_card_pnr_t12_b4_attempts.json`). K3'ün Acorn satırı 12 tile × B=4 ister →
   Vivado ya da daha az sıkışık akümülatör düzeni. K6b: flip-flop'lu tile (t3) DRC 0 / LVS 0 ama 5.03 mm²,
   386 anten, yavaş köşede −2.41 ns, 177 mW (`results/sky130_exact_tile.json`); K6c SRAM tile'ı ~2.1× küçük,
   ~8.6× az güç. Disk: plan önbelleği temizlendi (ilk Gemma koşusu planları yeniden kurar), eski koşular
   silindi (9.5 GB boş). İddia komutları artık `python -m pytest` (PATH'teki pytest başka bir Python).
   Sıradaki: K6d (iki tile + paylaşılan çözücü + rail belleği, SRAM makrolu), K6c'nin 14 anten ağı.
3s. **2026-10-08 (öğleden sonra) — "ana kart: binlerce tile, ultra hızlı" isteği:** Kullanıcı projeyi
   finale taşımamı, ana kartı binlerce tile'lık ultra hızlı bir tasarıma çevirmemi ve tile'ı optimize etmemi
   istedi. Yapılanlar: (1) `docs/MAIN_DESIGN.md` + `research/main_design.py` (MODELLENMİŞ, ölçülmüş
   girdiler): duvar host'un 26.3 ms'si (tile sayısı ne olursa olsun tek dizi ≤38 tok/s); 4,096 tile'da
   kartın payının %58'i codebook motoru; adımlar sonunda tek dizi ~2,300 tok/s (yerleşik ağırlık, 1 GHz).
   (2) **2 şeritli tile** (`acc_lanes=2`, erteleme FIFO'su + sürücü kabarcıkları, `defer_plan.py`):
   bit-bit aynı, kabarcık maliyeti ölçülmüş %0.137 / %0.094 (CLM-80); sky130 `exact_tile_sram2` (4 makro)
   OpenLane d1 ve ECP5'te 16 tile (189/208 EBR) P&R arka planda. (3) **Geniş programlama**
   (`prog_entries`, CLM-81): bankalı codebook/ray bellekleri, motor çevrimde w girdi; tek katmanda
   1,212 → 983 çevrim. (4) **Katman birimi temeli:** `hardware/rtl/fp64.py` (IEEE binary64 toplama/çarpma,
   numpy ile 15,169 işlenen çiftinde bit-bit) ve `layer_unit.py: AttnDot8` (host'un 8 şeritli sırasıyla
   dikkat skorları, `hostmath.attn_scores_reference` ile bit-bit). (5) `research/card_lm_head.py`
   (karttaki LM head'in argmax'ı host'un açgözlü token'ıyla aynı mı; koşulacak).
   Sıradaki: katman biriminin kalanı (softmax/exp, RMSNorm, GELU), K-split, birleşik dispatch, LM head kartta.
3t. **2026-10-12 — katman birimi tamam (birimler), LM head kartta:** (1) Katman biriminin her float64
   adımı RTL'de, host'un bitleriyle (CLM-82, 29 test): `Fp64Div/Sqrt/Rint/Exp`, `Softmax`, `RmsNorm`
   (numpy'nin ikili toplama ağacı), `AttnMix8`, `GeluTanh`, `Rope`; `AttnHead` bunları bir decode adımının
   dikkat başlığında birleştiriyor (256 genişlik × 64 anahtar 4,506 çevrim, 8 çarp-topla/çevrimin %91'i).
   Kalan: bir katmanın vektörlerini bu birimlerden host sırasıyla geçiren sıralayıcı. (2) **LM head kartta,
   host'un token'ı kesin** (CLM-83): kartın logitleri host'unkinden en fazla delta·||E[v]||_1 + 2^-23|a_v| + slack
   farklı; kartın top-k birimi (`hardware/rtl/topk.py`, `REG_TOPK`, yetenek 0xA8 bit 5-11) k en büyüğü döndürür,
   host sınır içindeki birkaç satırı kesin hesaplar ya da (sertifika yoksa) kendi LM head'ine döner
   (`railnet/runtime/card_lm_head.py`). `railnet compile --lm-head`, `RailNetModel.lm_head_linear()`,
   `ExactCardDevice.lm_head_topk`, `attach_card(..., lm_head=True)`; küçük model kart üstü RTL'inde LM head
   kartta → host'un açgözlü token'ları. Gemma3 1B'de sertifika oranı `research/card_lm_head.py` ile ölçülüyor
   (önceki koşu konteyner yeniden başlarken öldü: 176/176 adımda kartın argmax'ı host'unkiyle aynıydı).
   Konteyner yeniden başlaması arka plan işlerini öldürüyor: `card_lm_head.py` artık her prompttan sonra
   kaydediyor ve kaldığı yerden sürüyor; OpenLane d2 `--from OpenROAD.DetailedRouting` ile devam ettirildi.
   Arka planda: sky130 `exact_tile_sram2` d2, ECP5 16 tile 2 şeritli P&R, LM head çalışması.
3u. **2026-10-12 (akşam) — sunum + 2 şeritli karo sky130:** Kullanıcı üç dilli (Arapça ana, Türkçe, İngilizce)
   bir sunum istedi, ardından 25 slaytı fazla bulup 7–8 slayt istedi (amaç, fikir, mevcut teknolojilerle
   karşılaştırma, fikrin büyümesi, gelecekte ne olabileceği). 8 slaytlık üç sunum claude.ai artifact olarak
   yayınlandı (depo dışı; her sayı sonuç dosyalarından, kanıt düzeyiyle). sky130 `exact_tile_sram2` d3
   (`SYNTH_STRATEGY: "DELAY 1"`) temiz: 1.605 mm^2, tüm köşelerde zamanlama, DRC/LVS 0, Magic DRC 0 (CLM-85).
   Konteyner yeniden başlamaları arka plan işlerini öldürüyor: ECP5 16 karo P&R yeniden başlatıldı.
   Sıradaki: 16 karo P&R sonucu; katman sıralayıcısının lineer portunu yerleşik üstün akışlarına bağlamak; LM head
   derlemesini parça parça yapmak (10.5 GB RSS'te OOM).
3v. **2026-10-15 — açık işler + IEEE makalesi:** Kullanıcı açık işleri bitirmemi, ardından resmi kurumlara verilecek
   IEEE standartlarında bir makale yazmamı istedi. Yapılanlar: (1) LM head derlemesi sınırlı bellekte (CLM-86).
   (2) Sıralayıcının doğrusal portu yerleşik üste bağlandı (`layer_card.py`, CLM-87); sürücünün dağıtım yazımları
   `_player_writes`/`_sequencer_writes`/`resident_dispatch` olarak ayrıldı (dispatch_linear aynı yazımları yapıyor).
   (3) `paper/` (IEEEtran; `latexmk -pdf railnet_ieee.tex`; TeX Live paketleri README'de). (4) Çarpma azaltımı rakamı
   256 ray için düzeltildi (%83,2). Sıradaki: ECP5 16 karo P&R sonucu; sıralayıcıda LM head ve son norm; makalenin
   hedef dergiye göre şablon/sayfa sınırı; ilk kart (Acorn). Tam paket: 1 hata (simüle kart üstünde iptal zaman
   aşımı, düzeltildi). `git push origin HEAD:main` otomatik izin sınıflandırıcısı tarafından reddedildi: main 90
   commit geride; ileri sarma kullanıcıya bırakıldı.
3w. **2026-10-16 — main güncel, tüm decode adımı kartta:** Kullanıcı main'i güncellememe izin verdi (ileri sarma
   yapıldı), yazar bilgisini verdi (Ammar Negm, ammarnegm2023@gmail.com) ve devam etmemi istedi. CLM-88: son norm ve
   LM head sıralayıcı programında (LIN aux=1 ham sonuç + üs; Gemma3Layout topk; resident_dispatch(topk=True)).
   Sıradaki: bu yolda bir Gemma3 1B token'ı (Verilator ile LayerCardTop), codebook ön yükleme (adım 3), 16 karo P&R.

3x. **2026-10-17 — Gemma3 1B adımı kartta (CLM-89):** iki adım tam kesin (gizli durum, son norm, top-8, token).
   Yolda: LM head yükleme OOM'u (2,78 GB'a indi), `w` alanı 24 bit, `AttnHead` sayaç hatası. Katman matematiği
   42.782 → 29.155 çevrim/katman (aynı bitler). 16 karo ECP5 yönlenmedi (kayıtlı). Uzun Verilator koşusu takılırsa:
   `seq_run(progress=...)` pc'yi gösterir; çalışan süreçte gdb + `offsetof` ile Verilated sinyaller okunabilir
   (kök işaretçi `Vrailnet_resident+496`, bkz. PROGRESS). Bir Gemma adımı Verilator'da ~57 dk (30 kcycle/s).
   Sonra: LIN_MAX artık vektör yazılırken alınıyor (ea83e83); sıralayıcı sentezi ECP5'in ~3 katı; modelde
   katman birimi "olduğu gibi" 347 tok/s (4.096 karo) — sınır o. Tam paket yeşil, main = 93ea2cb.
   Sıradaki: katman biriminin 8 eleman genişliğinde akması (önce RmsNorm: 3 yaprak dönüşümlü, AttnDot8 gibi;
   sonra GELU/ADD/ROPE), dikkatin daha geniş (anahtar başına 268 çevrim), codebook çift tamponu (adım 3b).

3y. **2026-10-18/20 — kullanıcının dört isteği (katman birimi 8 genişlik, dikkatin paralelleşmesi, codebook çift
   tamponu, çok iş parçacıklı Verilator) + acil makale PDF'i:** (1) Makale: yazar bloğunda bölüm/kurum/şehir/ülke
   "to be determined"; 347 tok/s, 32B, çift tampon eklendi; PDF yeniden derlendi ve kullanıcıya gönderildi.
   (2) Codebook çift tamponu (CLM-91, `prog_overlap`): RouteDecoderPair(banks=2), motor öteki banka yükler, bant
   genişliğini ağırlık okumasıyla paylaşır (sahip FIFO'su); 4 karoda doğrusal başına 1.182–1.200 → 864 çevrim, bitler
   aynı. Yolda bulunan hata: motorun eski "yanıtlar benim" kuralı FIFO'nun kararını eziyordu (tek atama).
   (3) LayerSeq 8 bank / RmsNorm8 / 8'er GELU-ADD-ROPE; AttnHead(heads=P) gruplu, AttnHead(lanes=D) şeritli:
   Gemma3 1B katman matematiği 29.155 → 4.859 çevrim (pos 0); dikkat anahtar başına 268 → 66,6 (gruplu) → 18,6
   (4 şerit) → ~11,4 (8 şerit). (4) `--threads` derleme seçeneği hazır; ölçüm sürüyor (`bench_threads2.sh`).
   Konteyner 2026-10-20'de yeniden başladı; kayıp ölçümler yeniden başlatıldı.
   Sıradaki: sıralayıcının doğrusal portu kelime/çevrim (katmanın 31.388 çevrimi; ana tasarımda port sınır olur),
   8 şeritte karışımın dolgu israfı (32 parça → 48 grup), yeni RTL ile Gemma adımı (Verilator, --prog-overlap).

3z. **2026-10-23 — Verilator 14× (kapılı birim saati), dönüşüm 34 → 7 dk (modül birleştirme), dikkat karışımı
   dolgusuz:** (1) Kök neden: `EnableInserter` kayıtları durduruyor, Verilator ise kombinasyonel mantığı yine
   her çevrim hesaplıyordu. `LayerSeq(unit_clock="gated")` (yalnız simülasyon; sentez etkinleştirmeyi koruyor):
   küçük kart 4,7 → 127, Gemma kartı 4,3–4,6 → 66,1 kçevrim/s (tek iş parçacığı); A/B: iki derleme 7 M çevrimde
   aynı durumda (sayaçlar + tüm vmem SHA1'i), CLM-94. (2) `dedupe_rtlil`: 892 → 129
   modül, yosys 34 → 7 dk. (3) `AttnMix8(interleave)` + `AttnHead` en az dolgulu karışım turu (Gemma3: 4; 8
   şeritte 48 → 32 grup), host bitleri tüm AttnHead testlerinde ve test_layer_seq'te; anahtar başına 8 şeritte
   11,5 → 9,8 çevrim; model: 4.096 karo 1.753 → 1.787 tok/s, 32B 8 k bağlam 25,6 (128 genişlikli başlığın doğrudan ölçümüyle; 34,2 hatalıydı). main = 3e4869f. (4) 4 iş parçacıklı eski ölçüm çekişmeli CPU'da
   güvenilmez çıktı, durduruldu; sakin makinede kapılı tasarım: 1 / 2 / 4 iş parçacığı 63,5 / 47,2 / 25,8
   kçevrim/s (aynı durma durumu) → varsayılan 1 iş parçacığı (eşitleme maliyeti çevrim başına işi aşıyor).
   Bellek yetersizliği bir A/B koşusunu ve `test_layer_card`'ı öldürdü → ağır işler tek sıralı kuyrukta
   (`scratchpad/master.sh`): 8/4/1 şerit katman çevrimleri (konum 0 ve 255), etkinleştirmeli A/B (kapılı ile
   aynı durma durumu mu?), tüm yeni birimlerle iki tam Gemma adımı (8 şerit, çift tampon, 8 kelime sonuç),
   `test_layer_seq` yeniden.
   (5) Gemma3 1B iki adım tüm yeni birimlerle kartta KESİN (100,5 M çevrim/adım, katman matematiği 127 k;
   `results/rtl_token_on_card_verilator_wide.json`). Dersler: ağır işler tek tek (16 GB), `pgrep -f` kendi komut
   satırını yakalar (PID'yi ebeveynden bul), Verilator derlemeleri disk doldurur (artık obj_dir siliniyor).
   (6) 32B projeksiyonu düzeltildi: dolgusu hâlâ 3'lük turdaydı (8 k'da yanlışlıkla 34,2); artık Gemma'nın ölçülen
   dikkati AttnHead'in iki başlık şeklindeki doğrudan ölçümüyle ölçekleniyor (6,75 / 9,25 çevrim/anahtar) → 25,6 tok/s.
   Sıradaki (öncelik sırasıyla): (a) 128 genişlikli başlıkta 8 şeritte karışım 16 yerine 24 grup (üçte biri dolgu) —
   karışımı sütun grupları yerine sorgu başlıkları arasında iç içe işlemek (P = 5) dolguyu kaldırır, 32B'nin uzun
   bağlam sınırı bu; (b) 8 genişlikli katman biriminin sentezi (alan bilinmiyor; birim sayımı × sky130 birim alanı ile
   en azından MODELLENMİŞ bir tahmin); (c) softmax'ın anahtar başına ~1,3–1,8 çevrim tabanı; (d) Gemma koşusunun host
   tarafı derlemeden önce ~7 GB tutuyor (model yükleme) — daha da azaltılabilir.

3za. **2026-10-26 — kullanıcının isteği: yeni 6 sayfalık IEEE makalesi (daha kesin/iddialı dil) ve gücü kanıtlayan
   testler:** (1) fp64 fuzz (CLM-95): `research/fp64_fuzz_verilator.py`, katman biriminin 8 fp64 operatörü Verilator'da,
   birim başına 10^7 (toplam 8×10^7) işlenen, **0 uyumsuzluk**, her sonuç sınıfı (subnormal/inf/NaN) görüldü;
   `tests/hardware/test_fp64_fuzz.py` (24). Birim başına 10^8'lik koşu `scratchpad/fuzz_1e8.json`'a yazılıyor.
   (2) `paper/railnet_ieee_v2.tex` (6 sayfa): iddialı ama kanıta bağlı dil; MODELLENDİ projeksiyonlar ayrı tabloda;
   fuzz tablosu `scratchpad/fill_fuzz.py` ile JSON'dan dolduruluyor (`% fuzz-rows-begin/end`). (3) İki KV başı
   aynı anda (AttnHead `banks=2`, LayerSeq ATTN örtüşmesi): testler sürüyor; `hardware/rtl/verilator_unit.py`
   (herhangi bir Amaranth bileşeni Verilator'da set/get/tick) ve `research/attn_overlap_cycles.py` ile 32B başlık
   şeklinde (128, 5 sorgu başı, 8 KV başı, 8 şerit) ölçüm. Amaranth simülatörü bu boyutta saatler sürüyordu
   (5 baş × 4 şerit × 128 test vakası küçültüldü: (3, 4, 64, 32)). Doğrulama: arka arkaya testi 3/3, test_layer_seq
   7/7, test_layer_card amaranth + amaranth-wide, tüm `tests/` (rc=0). fuzz birim başına 10^8: 900 M işlenen, 0
   uyumsuzluk. **main = 7376142** (fast-forward). GitHub CI faturalandırma yüzünden 2 s'de düşüyor (kod değil).
   Konteyner 2026-10-26'da bir kez yeniden başladı (dosyalar kaldı; 32B ölçümü yeniden başlatıldı).

3zb. **2026-10-27/28 — onaylı 9 maddenin tamamı + makale:** batch'li decode (CLM-98), Stage B 4 ray/çevrim (CLM-97),
   rota kodlaması 10,50 bit, KV kart belleğinde (`kv_port`), Qwen2.5-0.5B tamamen kartta (CLM-100), Artix-7
   bitstream'leri 4/12 karo (CLM-101), 4.096 anahtara kadar kesin dikkat (CLM-102), 8 genişlikli birimin sentezi
   (CLM-103: 7,15 M LUT4, %72'si dikkat). Makale 6 sayfa / 37 kaynak / 103 iddia. main ileri sarıldı.

## 3. Ölçülen darboğaz (kesin decode, tüm model, 4 vCPU)

2026-09-29: 256-rail derlemede decode aynı süreçte 96-rail'e göre −%9.9 (454 vs 504 ms; bu gün VM
26 Eylül'den yavaştı); ilk prompt (tüm planlar) 14.2 s. Aşağıdaki kırılım 96-rail ölçümüdür.

Token başına ~355 ms: v3 doğrusallar ~270 ms (komut sınırlı: soğuk 271 / sıcak 221 ms, iş
parçacığıyla ölçekleniyor — plan bant genişliği sınırlı DEĞİL), LM head ~33 ms, gelu ~25 ms, geri
kalan ~25 ms. İlk token 11.6 s (`generate()` planları arka planda kuruyor; 31 s idi): rota yükleme ~3–4 s, CompiledTensor ~2 s, v2 ile prefill.
Ortam: `NUMPY_MADVISE_HUGEPAGE=0` bu VM'de TTFT'yi 15.6 s'ye indiriyor (THP sıkıştırması takılıyor).

## 4. Sıradaki adımlar (öncelik sırasıyla)

**000a (2026-12-19) — SCIBT 2027 kamera-hazır makale, SON TARİH 21 ARALIK 2026.** `paper/railnet_ieee_v3.pdf`
(**6 sayfa** — kullanıcı 2026-12-20'de 6 sayfayı seçti, ek sayfa ücreti yok; US Letter, yer imi/köprü yok) ve
`paper/response_to_reviewers.pdf` (34 not; tablo/bölüm numaraları 6 sayfalık sürüme göre) hazır ve push edildi.
8 sayfalık biçim yalnız başvuru için `paper/railnet_ieee_v3_8pages.{tex,pdf}`'te duruyor (gönderilmeyecek).
Kullanıcının adımları: IEEE PDF eXpress (Conference ID 71700X) ile PDF doğrulama → CMT
(https://cmt3.research.microsoft.com/SCIBT2027, Paper ID 243) kamera-hazır yükleme → kayıt + ödeme
(normal ücret; 6 sayfa olduğu için ek sayfa ücreti yok). 6 sayfa için: derleme tablosu ve RTL koşuları listesi
metne alındı (VI-A, VI-C), ilgili çalışmalar kısaldı, 13 eski kaynak çıkarıldı, Şekil 1 yalnız karo; tablolar artık
I kanıt, II sınıf, III referans, IV fuzz, V formatlar, VI iz, VII uygulama, VIII projeksiyon.


000. **(2026-12-10, /loop) İki terimli codebook, sky130 gücü, 44 bit P&R** (PROGRESS'in en üstü):
   a) **İki terimli codebook (CLM-120, SİMÜLE):** RTL (`RouteDecoderN/Pair(side=S)`, `_SideBlocks`), sürücü
      (`_side_layout`: üç terimli rotalar başta [kısa kodlu en sık 2^10 içindekiler] ve sonda iki blok, tam program
      kelimeleri), yetenek alanı `cb_side` (0xA8 [26:31]). Testler 7 + 6 geçti. Çalışma (2.533 tensör): blok düzeni
      akışa 0,000 bit/ağırlık; "hepsi sonda" 128 railde 0,26–0,42 bit. 4.096 girişlik yan tablo hepsine yetiyor; tile
      başına 245.760 → 204.800 bit. P&R (4096 yan tablo, 44 bit): 59 → 55 EBR, +641 LUT4, 82,95–91,32 MHz
      (`results/fpga_*_acc44_side4096_*_seeds_pnr.json`).
      **Kalan:** Qwen2.5-0.5B tam modeli iki terimli kartta Verilator'da (`rtl_token_on_card_verilator.py --cb-side
      4096 ...`, ~10 GB, tek başına); kartların varsayılanını `cb_side=4096` yapmak mı (EBR −4, LUT +641).
   b) **sky130 gücü (CLM-121, kullanıcı onayıyla araçlar kuruldu):** scratchpad'de micromamba + OpenROAD 2.0-12381
      (OpenSTA `sta`) + sky130_fd_sc_hd liberty (open_pdks paketinden akışla); kapsayıcı yeniden kurulursa
      `eda/` yeniden kurulmalı (tarif: `research/sky130_power.py` başı + bu not). Aritmetik: RailNet q_proj 9,2 pJ,
      down_proj 6,1 pJ / ağırlık; yoğun BF16 10,3–10,6, kesin 18,0–18,3. Sayaçlarla (flip-flop yazmaç dosyası, 32
      sıcak): enerji politikasında q_proj 21,8 (0,95× kesin, 1,78× BF16), down_proj 18,8 (0,80×, 1,57×). Bellek
      RailNet'in 2/3'ü; terim başına okuma 3,1 + yazma saati 2,1 pJ. **Bit grubu saat kapılama işe yaramadı**
      (yazma 4 grubun 3,1'ini değiştiriyor; 32 bit aktivasyonlar alt bitleri hep oynatıyor). Mandal (latch) tabanlı
      dosya −%6 (YAPILDI). **Bölünmüş sayaç (CLM-122):** alt 32 bit her terim, üst 12 bit yalnız taşmada (%5–13) →
      −%12–14, mandalla −%17–19: 0,65–0,78× kesin, 1,26–1,46× BF16. SRAM makrosu: open_pdks paketinde yok.
      Bölünmüş sayaç RTL'de YAPILDI (`acc_split=32`, testli). Sıradaki: okuma portunu ucuzlatmak (2,3–2,6 pJ/terim),
      sky130'da bir tile'ın OpenROAD ile yerleşimi (araçlar kurulu; OpenLane yok, akış betikleri yazılmalı).
   c) **44 bit kart P&R (YERLEŞTİRİLDİ):** aynı RTL'de 44 bit 16.310 LUT4 / 8.147 DFF / 59 EBR, 86,2–87,7 MHz;
      48 bit 16.917 / 8.403 / 59, 84,9–89,7 MHz.
   d) **Disk:** oturum payı dolmuştu; `railnet cache --clear plans` (18 GB, kendiliğinden yeniden kurulur) temizlendi.

00. **(2026-12-08, /loop) Kampanya, ölçeklenme, sunum** (PROGRESS'in en üstü):
   a) **Enerji A/B (kullanıcının sorusu: "toplama arttı, kazanç ne?")** — sky130'da aynı iş hacminde klasik BF16
      çarp-topla tile'ı ile RailNet tile'ının güç/alanı. Araçlar bu konteynerde yok (yalnız Yosys/Verilator):
      litex-hub conda kanalı erişilebilir (`conda.anaconda.org/litex-hub/linux-64`: openroad 2.0_12381 = önceki
      sky130 koşusunun sürümü, OpenSTA içinde); `open_pdks.sky130a` noarch kanalında (2026-12-08'de 503 verdi);
      github.com 403 (volare'nin varsayılanı çalışmaz). micromamba conda-forge'dan tarball olarak indirilebilir.
   b) **Kampanya:** 8 model kesin + HF ile aynı (SmolLM2-135M/360M, Gemma 3 270M/1B, Qwen2.5-0.5B/1.5B,
      Qwen3-0.6B, TinyLlama 1.1B); Mistral 7B derlendi (225/225), hafif kesinlik koşusu sürüyor; Qwen3-1.7B ve
      Gemma 3 4B derleme sızıntısı yüzünden ölmüştü → `campaign/queue3.sh` yeniden indirip `--resume` ile bitiriyor.
      Gemma 3 4B'nin host çalışma zamanı HF ile aynı (argmax 3/3, greedy 3/3). Mistral'ın HF karşılaştırması
      14,5 GB RAM ister (bu oturuma sığmaz) → katman katman bir HF referansı ya da atla.
   c) **Bulunan/düzeltilen ölçek hataları:** Gemma3 `layer_types`; kaynak kontrolü parça parça; `stream_layers`
      (hafif kesinlik koşusu); derleme döngüsü her tensörü tutuyordu (13,6 GB → 0,29 GB); parçalı indirme parça
      parça siliyor; `~/.cache/railnet/plans` tam modda büyüyor (17 GB'ı silindi) — kampanyada temizlenmeli.
   a0) **(2026-12-09) Sayaç genişliği (CLM-118):** 44 bit 11 modelin 2.125 tensörüne yetiyor (RTL 48); derleyici
      `acc_bits` yazıyor. 44 bit + sıcak rail + iki terimli codebook: token başına HBM B=1 0,78–0,80× BF16, yonga içi
      0,99–1,17×. (i) kart yetenek kaydına `acc_w` + sürücü denetimi YAPILDI, (ii) RTL'de acc_w parametresi YAPILDI
      (kart varsayılanı 44, CLM-119), (iii) sıradaki: iki terimli codebook kaydı + yan tablo ve sıcak rail dosyası RTL'de;
      44 bitlik kartın ECP5 P&R'ı (LUT/Fmax kazancı). Derleyici varsayılanı artık `--rails-policy energy`.
   a1) **Sayaç belleği dahil (CLM-114):** RailNet kesin yoğun MAC'le başa baş (0,89–1,12×), BF16'dan pahalı (1,6–2,0×);
      sayaç okuması darboğaz. (i) Raile göre gruplama ÖLÇÜLDÜ (CLM-115): olumsuz — aktivasyon okuması sayaç okuması
      kadar pahalı, enerji yalnız %2–19 az, rota akışı +%40–51. **Sıradaki:** terim başına tabanı (~5.700 birim:
      rastgele geniş okuma + toplayıcı + saatli yazmaç) ~%30 indirmek — (a) daha dar kelimeler (48 bit sayaç / 32 bit
      aktivasyon; `research/bf16_datapath_study.py` uyumsuzluk oranlarıyla), (b) sıcak rail yazmaç kümesi — ÖLÇÜLDÜ
      (CLM-116): %9–15, N = 16–32'de doyuyor; en iyi 1,36× BF16. (c) Kalan: saat (768/terim: latch'li dosya), sayaç
      genişliği (tensörün en büyük rail toplamına göre), terim/ağırlık. Enerjide BF16'yı geçmek bugünkü yapıda zor;
      RailNet'in enerji iddiası ağırlık trafiğine (11,39 / 16 bit) dayanmalı — YAPILDI (CLM-117): bellek
      dahil, ağırlıklar dışarıda ve B küçükken %16–27 az; yonga içinde / büyük B'de %10–35 fazla. Yeni kaldıraç: codebook
      okuması (30 bit/ağırlık/geçiş; daha küçük tablo, daha az bit/kayıt — ör. terim alanlarını sıkıştırmak).
   a2) **Kapı düzeyi enerji A/B'si YAPILDI (CLM-112, `hardware/research/gate_level_energy.md`):** aritmetik
      ağırlık başına kesin yoğun MAC'in 0,41–0,63'ü, BF16 MAC'in 0,69–1,03'ü. Kalan: bellek (Aşama A sayaç SRAM
      oku-yaz) dahil güç — sky130 araçları (a) ile; ya da sayaç trafiğini azaltan tasarım: rotaları satır içinde
      raile göre sıralayıp her rail için yazmaçta toplamak (sayaç belleği yok, ama aktivasyon rastgele okunur ve
      terim başına girdi indeksi saklanır) — ödünleşim ölçülmeli.
   d) **Rail sayısı** (`results/rail_count_sweep.json` + CLM-112): toplama sayısına göre uzun satırda 1024, ama
      **enerjiye göre kısa satırda 128, uzun satırda 256** (Aşama B raili = 7–8 Aşama A terimi). **YAPILDI (CLM-113):**
      `--rails-policy energy` (K < 3.000 → 128 rail); SmolLM2-135M tümüyle 128 railde uçtan uca bit bit kesin.
      Kalan: varsayılanı `energy` yapmak mı (kampanya modelleri yeniden derlenmeli), bir 128 railli modelin kart RTL
      koşusu, sayaç SRAM trafiği (+%15–18 terim) dahil güç.
   e) **Sunum:** TR `docs/presentation/railnet_hikaye.html`, EN `railnet_story_en.html` (claude.ai'de yayımlı, birbirine
      bağlı). Kullanıcıya açık sorular: okuduğu nörobilim kitabının adı; eski slayt destesi silinsin mi.
   f) **Qwen'in iki birim + şeritlerle Verilator tam modeli ENGELLİ (bellek):** Verilog dışa aktarımı (Amaranth →
      Yosys, çatallanmış çocukta) iki birimli Qwen kartında oturumun ~14 GB sınırını aşıyor (8 şeritle 13,8 GB'ta
      öldürüldü; 4 şeritle de) — tek birimlisi zaten ~10 GB. Aynı yapı sentetik modelde Verilator'le geçiyor
      (`[2-2-verilator-kv]`). Çözüm: dışa aktarımı alt modüllere bölmek (ızgara / sıralayıcı ayrı Verilog, sonra
      birleştirme) ya da daha büyük bellekli bir oturum. Qwen3-0.6B kart üstü tam adım YAPILDI (CLM-111); kampanya
      istatistik sayfası YAPILDI (claude.ai veri panosu).

0a. **(2026-12-05, /loop) Yan yana katman birimleri** (`LayerSeqArray`, CLM-108; PROGRESS'in en üstü). Toplu decode'da
   tek sıralayıcı darboğazdı (B=64'te geçişin %87'si); 8 birim 4,2× (MODELLENDİ). Açık işler:
   a) Birimler × KV kart belleğinde, Gemma ölçeğinde çevrim ölçümü (Verilator köprüsü toplu kartı henüz sürmüyor:
      `seq_run` tek konum, `pos` 64 bit) — köprüyü B ≤ 4 için genişletmek.
   b) Birim başına daha az dikkat şeridi (4) mantık bütçesinde daha verimli: sentezle doğrulamak (4 şerit LUT4'ü
      8 ile 16 arasından doğrusal tahmin).
   c) Tek port P birimin KV'sini taşıyor: P×(anahtar+değer) istemcisi bant genişliğini paylaşıyor — çok kanallı
      bellek (HBM'in 16+ kanalı) için CardMemory'yi kanallara bölmek.
   d) ECP5 P&R: K-split kartın zamanlaması YAPILDI — medyan 86,07 MHz (K-split'siz aynı RTL 89,50), +%1,4 LUT,
      62,5 MHz hedefi her tohumda karşılandı.
0. **(2026-12-05) Pencere kırpma + tek kart belleği portu + halka** (ayrıntı PROGRESS'in en üstünde). Ortam notu:
   paketler Python 3.13'te (`python3.13 -m pytest`), Verilator/Yosys apt'tan. Açık işler (öncelik sırasıyla):
   a) **Tam Gemma adımı KV kart belleğinde** (`research/rtl_token_on_card_verilator.py --kv-in-card-memory 1`;
      8 değil: Verilator tezgâhının belleği her adrese tam kelime ayırıyor — 4.096 bitlik kelimeyle Gemma'nın 73 M
      ağırlık adresi ~37 GB tutar). Qwen2.5-0.5B Hugging Face'ten indirildi (kapısız) ve derlendi (169/169, 811 s);
      **Qwen tam modeli KV kart belleğinde YAPILDI (CLM-109: bit-exact, +%0,02 çevrim).** Gemma için hâlâ:
      checkpoint gerekli — `model_data/model.safetensors` LFS işaretçisi, LFS uç noktası `ammqr2011/RailNet`'e
      yönleniyor (depo taşınmış); oturuma eklenmesi kullanıcıya soruldu. Sonra `compiled/` yeniden derlenmeli.
   b) **Prefill, büyük kart:** prefill (KVW/ATTN n=1) bit-exact; 12 karoda TTFT 6,2×, 4.096 karoda 1,29× —
      orada katman birimi tokenları sırayla işliyor ve dikkat işlem sınırlı. Kaldıraç katman biriminin iş hacmi
      (şerit/birim); B sorgunun bir anahtar okumasını paylaşması yalnız bellek okumasını azaltır, çarp-topla işini
      değil (KV bant genişliği sınırlı kartta işe yarar).
   c) **K-split (ana tasarımın 5. adımı) RTL'de:** karo/ızgara/üst modül/kalıcı kart/sürücü/sıralayıcı
      (CLM-106; `tests/hardware/test_ksplit.py` 10 test, `hardware/rtl/test_layer_seq.py -k k_split`).
      Tam token katman kartında `test_layer_card.py[amaranth-ksplit]`. İki şeritli karolarla birlikte değil.
      Sıradaki: Gemma ölçekli bir kartta K-split'in çevrim kazancını ölçmek (12 karo, S = 2/4, down_proj).
   d) Değerlerin v32'de bir 512-bit birime iki parça paketlenmesi (taban 13 bit için yer yok: ayrı bölge?).
   e) **Depo taşınmış:** GitHub `Ammar2033/RailNet` → `ammqr2011/RailNet` yönlendiriyor; git push çalışıyor,
      ama LFS ve GitHub API (Actions) eski adla çalışmıyor. Yeni adın oturuma eklenmesi kullanıcıya soruldu.
   d) `card_mem_cycles` düzeltilmiş genişletici ile ÖLÇÜLDÜ (CLM-107): 1,016× (64 vuruş önden), 1,391× (16),
      512 bit kelime 6,42×; kv_first ağırlık trafiğini tamamen gizliyor. 4.096 anahtarlık koşu kesildi (yeniden).
   e) Makale: kırpma, tek port, halka sonuçları (kullanıcı makaleyi gönderiyor: değişikliği ona sorarak).
   openXC7: /home/user/openxc7 yok (konteyner yenilendi); gerekirse yeniden kurulur.

1. **TTFT kalanı** (18 s): plan kurmada boyutlandırma ve doldurma iki kez zamanlıyor; CompiledTensor
   JSON'u satır satır dolduruyor (~3 s); isteğe bağlı plan önbelleği (3.8 GB — ölç, karar ver).
2. **v3 adım döngüsü ölçüldü, sınırda:** AVX-512 gather 2.5× yavaş (bu Xeon), movzx/bayt-ofset
   varyantları kazandırmıyor. Doğrusal hız için geriye terim/ağırlık (derleyici: daha çok rail?) kalıyor.
3. **Varsayılan rail sayısı: YAPILDI (2026-09-29)** — 256 rail / 3 terim (docs/RAILS.md, CLM-52/53).
   `compiled/` artık 256-rail derleme, eskisi `compiled_r96/`. Codebook paylaşımı da YAPILDI
   (CLM-54: 62 EBR, ECP5'e 12 tile, ~0.97 tok/s modellenmiş). Kodlu ağırlık akışı da YAPILDI (CLM-55:
   11.39 bit/ağırlık, 73.48 MHz; kart yeniden hesap sınırlı). Kart kendini tanıtıyor (CLM-57: yetenek
   registerları, sürücü çelişen yapılandırmayı reddediyor), tek rail belleği (CLM-58: ECP5'e 14 tile),
   seed taraması (73.22 MHz medyan). 12 tile P&R (CLM-56, DOĞRULANDI): 37.94 → 56.96 → **62.89 MHz zamanlama-temiz**
   (50 MHz'e yerleştirildi); kritik yol hâlâ tek çözücü → grup başına çözücü YAPILDI (`route_code_groups`, simülasyonda
   tam), 12 tile P&R'si sürüyor. Artix-7'de açık araçlarla P&R (openXC7): 4 tile 61.19 → 71.41 MHz. Stage B
   dönüşümü 4 aşama (CLM-60): 4 tile ECP5 medyan 73.46 → 88.37 MHz; kayıtlı terimler (`term_reg`) → **94.18 MHz**;
   çözülmüş vuruş FIFO'su; Artix-7'de 12 tile yönlendi (58.98 MHz, açık araç). Araç zinciri /home/user/openxc7
   (konteyner geçici; PROGRESS'te yeniden kurulum adımları). Artix-7 kart üstü (LiteX, `hardware/fpga/boards/`)
   + stok LitePCIe sürücüsü için çerçeveli DMA yazıldı (Vivado yok → derlenmedi). LiteX kurulumu: migen 2024 commit'i.
3b. **2026-09-30 (bu tur):** tüm Gemma3 1B kart RTL'inde (CLM-61, Verilator köprüsü, 70.0 M
   çevrim/token, emülatörle bit bit aynı); toplu geçişler (CLM-62: `batch=B`, gerçek katmanda B=4 +
   overlap ile token başına 3.91× az çevrim; `generate_batch` çoklu dizi); 12 tile kritik yolu:
   başlangıç darbesi → programlama yayını → kayıtlı yayın (P&R sürüyor). Bekleyen P&R'ler:
   ECP5 12 tile programlama kaydıyla (seed 1), ECP5 12 tile B=2 (207/208 EBR sığıyor), Acorn
   12 tile overlap B=2, Acorn 24 tile. Sonuçlar modelin toplu satırlarını açacak
   (`research/card_throughput_model_bf16w.py`, şu an "pending").
4. fp32 (kesin olmayan) çekirdek: KAPANDI (2026-10-01) — CLI yardımı ve çalışma zamanı uyarısı artık "kesin değil, fp64'ten ~10× yavaş" diyor; karşılaştırma için duruyor.
4a. Sıradaki adaylar (2026-10-05): 14 tile ECP5 P&R sonuçları (abort'lu, yeni RTL — kullanıcının
    "tıkanıklık çözüldü" iddiasının testi; abort'suz, eski RTL — CLM-64 teyidi; sonra abort'suz yeni RTL ile
    host saati 98.79 → ≥100 MHz mi?); host transandantallerinin (exp/tanh, libm) makineler arası bit
    eşitliği — gerekirse yerel deterministik çekirdek; host prefill'i (256 token 2 s, kopyalarla bellek
    sınırlı) — kartta önemsiz (kartın prefill'i dakikalar), CPU yolunda doğrusallar baskın.
4b. Sıradaki adaylar (2026-10-01): kart üstünde iptalin 12/14 tile P&R maliyeti (4 tile'da kayıp yok);
    LM head örnekleme/log-olasılık için de sınırlı hesap (şu an yalnız açgözlü token); host dikkatini
    (13.5 ms/token, 256 bağlam) kısaltmak; kartta zaman aşımı sayaçlı donanım bekçisi (watchdog).
5. Gerçek bir FP16 checkpoint (HF kapalı); F16'dan int8/karma hassasiyet.
6. sky130 signoff4 (CLM-17): Docker'lı ortamda (FP16'lı kart ECP5'te P&R edildi).
7. `C:\Users\Mohamed NEGM\RailNetWork`: kullanıcının Windows makinesinde; bu bulut konteynerinden erişilemez (silme orada yapılmalı).

## 5. Kullanıcının beklentisi (döngü talimatının özü)

"Konfor alanından çık, kolaya kaçma": en zor ve en kritik işi seç, kodu yaz, test et, doğrula.
Yapılmamış işi yapılmış gibi gösterme. Onay bekleme. Son raporda (Türkçe): hangi aşamadayız;
değişen dosyalar; tamamlanan özellikler; çalıştırılan testler ve sonuçları; çözülen sorunlar;
bekleyen kritik işler; bir sonraki en önemli adım.
