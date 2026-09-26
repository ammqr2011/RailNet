# Devir notu — RailNet (2026-09-26, ~07:00)

> Bu dosya işi devralacak ajan içindir. **Commit etmeyin / GitHub'a göndermeyin**: yerel yollar ve
> oturuma özgü durum içerir. İşi devraldıktan sonra kalıcı bilgileri `PROGRESS.md`'ye taşıyıp bu
> dosyayı silin.

## 0. Önce okuyun

- Kullanıcı Türkçe yazar; **raporları Türkçe verin**. Adımlar arasında onay beklemeyin; işi uçtan uca
  (kod → test → gerçek veriyle doğrulama → dokümanlar → commit → birleştirme) bitirin.
- Proje hafızası: `C:\Users\Mohamed NEGM\.claude\projects\D--Projects-2026-Ongoing-RailNet\memory\`
  (`MEMORY.md` dizindir). Özellikle: `project_core_vision.md`, `feedback_autonomous_completion.md`,
  `openlane_docker_recipe.md`, `verify_fresh_outputs.md`, `powershell_utf8_gotcha.md`,
  `superrail_vs_railnet.md`.
- Temel hedef (değişmez): yapılandırılabilir, modelden bağımsız bir AI çipi. Her iddia **ölçülmüş mü
  modellenmiş mi** açıkça yazılır; çürüyen hipotezler dokümanlarda açıkça belirtilir, silinmez.

## 1. Kurallar ve kararlar

| Konu | Durum |
|---|---|
| Birleştirme | Özellik dalı → yerelde `main`'e `git merge --no-ff` (repo geleneği) |
| GitHub push | **İzin verildi (2026-09-26):** "tumunu githup yolla benim adima Ammar2033". `origin` = `https://github.com/Ammar2033/RailNet.git`, git kullanıcısı `Ammar2033`. Push öncesi: `git fetch`, ileri sarma kontrolü, en büyük blob < 100 MB, gizli anahtar taraması. **Force-push yok**, uzak dal silme / yeni remote yine sorulur. |
| `C:\Users\Mohamed NEGM\RailNetWork` | `compiled_v2`'nin C: kopyası. **Kullanıcı onayı olmadan silmeyin** (soruldu, cevap yok). |
| Commit sonu | `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (sizin model adınız farklıysa kendi ek satırınızı kullanın) |
| Arka plan işleri | Az tutun: uzun bir iş başına en fazla bir bekleyici. |
| Sistem | Alakasız süreçlere ve sistem ayarlarına dokunmayın. |

**Çakışma uyarısı:** Önceki oturumda 30 dakikada bir tetiklenen bir `/loop` vardı (cron
`d1712a93`). Kullanıcı o oturumu ya da döngüyü durdurmadıysa iki ajan aynı dalda çalışabilir.
Dala yazmadan önce `git log -1` ve `git status` ile beklenmedik yeni değişiklik olup olmadığını
kontrol edin.

**İzin denetleyicisi uyarısı:** Bu oturumun sonunda otomatik izin denetleyicisi iki zararsız
salt-okuma komutunu reddetti: eski test günlüğünü okumak ve `git status` /
`git check-ignore`. Aynı sorun sizde de çıkarsa kullanıcıdan izin kuralı eklemesini isteyin;
denetleyiciyi dolambaçlı yollarla aşmaya çalışmayın.

**Windows tuzakları:**
- Repo dosyaları CRLF. Değişiklikleri Python'da `read_bytes` → `\r\n`→`\n` → değiştir → geri
  CRLF → `write_bytes` ile yapın.
- PowerShell `Get-Content`/`Set-Content` ile dosyaya dokunmayın (UTF-8 bozulur).
- Commit mesajı dosyadan verin: `git commit -F dosya`.
- Git Bash'te docker için `MSYS_NO_PATHCONV=1` kullanın.

## 2. Nerede kaldık

- `main` = `71f1d80` ve **GitHub'a gönderildi** (`70c7274..71f1d80`, 115 commit).
- Çalışma dalı: `feature/fast-exact-kernel`. Dal `main` ile aynı noktadan açıldı; değişiklikler
  **commit edilmedi**.

### 2a. Dal üzerindeki commit edilmemiş iş: dalsız (branch-free) exact fp64 çekirdek "v2"

Amaç: CPU exact yolunu (`backend=auto`, `precision=fp64`) hızlandırmak. Toplama sırası **aynı**
kalır (exact order version 1: element-major Stage A, `volatile` ardışık Stage B, FMA yok). Bu
yüzden sonuç bit-bit aynıdır ve `railnet_exact_order_version` artırılmaz.

Değişen dosyalar:

- **`railnet/csrc/rail_kernel.cpp` / `.h`** — yeni `railnet_linear_fp64_v2` ve
  `railnet_linear_fp64_batch_v2`. v1 fonksiyonları dokunulmadı. Tasarım:
  - Etkin olmayan ya da aralık dışı terimler, Stage B'nin hiç okumadığı `RN_SINKS=8` "yutak"
    toplayıcıya eklenir; dal yoktur.
  - İşaret, işaret bitinin XOR'uyla uygulanır; çarpma yoktur.
  - Tek-satır yolunda 4 çıkış satırı iç içe işlenir (`RN_ROWS`).
  - Rota kimlikleri uint16 (`route_bytes=2`) veya int32 (`4`) olabilir.
  - Batch yolu AVX2 kullanır, 16 token'lık bloklarla.
  - Dönüş kodları: -1 boş işaretçi; -2 geçersiz boyut, `route_bytes` ya da `rail_count > 65527`;
    -3 bellek ayrılamadı.
  - Denenip **geri alınan** varyant: rota başına paketlenmiş 64-bit kelime (kazanç yok). Bunu
    CHANGELOG'a çürüyen hipotez olarak yazın.
- **`railnet/csrc/builder.py`** — v2 için ctypes argtypes, `hasattr` korumalı (eski kütüphanelerde
  sembol yok). Kütüphane, kaynak hash'i değişince otomatik yeniden derlenir. Yüklü bir DLL'nin
  üzerine yazılamazsa eski kütüphane kullanılır.
- **`railnet/runtime/linear.py`**:
  - `cpp_rail_linear` (fp64) ve `rail_linear_batch` (fp64, n>1) önce v2'yi dener. Koşul
    `_v2_fits`: int8 değil ve `rail_count ≤ 65527`.
  - `_routes_for_v2` uint16/int32 kimlikleri kopyalamadan verir.
  - `_routes_int32` yalnız int32 alan yollar (fp32, int8, v1) içindir: uint16 tensörü bir kez
    dönüştürür ve `c._route_ids_i32` içinde önbelleğe alır.
- **`railnet/kernel.py`** — `_route_id_array()`: `CompiledTensor` uint16 kimlikleri uint16 tutar,
  diğer her şeyi int32'ye çevirir. `__init__`, `from_parts` ve `compressed_routes` yollarının
  üçü de bunu kullanır.
- **`railnet/artifacts/rnmodel.py`** — `route_ids()`, bit genişliği ≤ 16 ise uint16, değilse int32
  döndürür.
- **`railnet/artifacts/route_packing.py`** — `load_route_ids()`, bit genişliği ≤ 16 ise uint16,
  değilse int64 döndürür.
- **`benchmarks/benchmark_linear_vs_blas.py`** — v1'i aynı çalıştırmada ayrı bir sütunda ölçer
  (`rail_cpp_fp64_exact_v1`). Her zamanlanan fp64 çekirdeğini önce v1'le bit-bit karşılaştırır.
  JSON'a `fp64_kernel`, `route_id_dtype` ve `rail_fp64_exact_speedup_vs_v1_*` oranlarını yazar.
  **Henüz çalıştırılmadı**; yalnızca `py_compile` ile kontrol edildi.
- **`tests/unit/test_cpp_kernel_v2.py`** (yeni):
  - v2 == v1 ve batch_v2 == batch_v1, bit-bit: uint16/int32, `max_terms` 1–6, aralık dışı raylar,
    sıfır işaretler, −0.0, geniş üs aralığı.
  - İş parçacığı sayısı sonucu değiştirmiyor.
  - Hatalı `route_bytes` reddediliyor.
  - `CompiledTensor` uint16'yı koruyor.
  - Sarmalayıcı referansa eşit; int32 önbelleği çalışıyor.

Testlerin durumu (dürüstçe):

- Hedefli çalıştırma **208 passed**: `test_cpp_kernel_v2`, `test_exact_backends`,
  `test_artifact_migration`, `test_verify_against_source`, `test_route_packing`, `test_rnmodel`.
  Bu çalıştırma `_route_id_array` / `load_route_ids` değişikliğinden sonra, **`_v2_fits`
  korumasından önce** yapıldı.
- **Tam paket son kodla (koruma dahil) geçti:** 749 testin hepsi `.`, hiç `F`/`E`/`s` yok.
  - O çalıştırmada `-q` verildi. `pyproject.toml` zaten `addopts = "-q"` içerdiği için `-qq`
    oldu ve pytest "N passed" özet satırını basmadı. Pytest'in çıkış kodu da yakalanmadı.
    Küçük bir kontrol çalıştırmasında aynı komutla çıkış kodu 0 idi.
  - Özet satırı için `-q` eklemeden çalıştırın:
    `python -m pytest -p no:cacheprovider tests; echo exit=$?`
  - README "735/735" diyor. 749 − 81 yeni test = 668; bu farkı özet satırıyla (deselected
    sayısı dahil) kontrol edip README'yi düzeltin.

Ön ölçümler (`scratchpad/try_v2.py`, gerçek `gate_proj`; **OpenLane aynı anda çalışırken**,
yani gürültülü):

| Ölçüm | v1 | v2 (uint16) |
|---|---|---|
| 1 iş parçacığı (M ağırlık/s) | ~34–42 | ~133–151 |
| 12 iş parçacığı (M ağırlık/s) | ~157–234 | ~506–684 |
| 16 token batch (G ağırlık·token/s) | ~1.8–2.0 | ~2.7–3.2 (int32) |

Bunlar yayımlanacak sayı **değil**. Yayımlanacak sayılar benchmark'tan gelmeli.

### 2b. sky130 sign-off (CLM-17): signoff4 koşusu sürüyor

- Önceki durum (signoff2): 14 DRC (`met3.3d`), LVS eşleşmiyor (30 cihaz / 72 net farkı).
- Kök nedenler `results/sky130_signoff_root_cause.json` dosyasında (commit edildi):
  - **LVS:** Makrolar x=50'deydi, `FP_TAP_HORIZONTAL_HALO=10` ile. Makro bandındaki her satırda
    çekirdek kenarı (x=30) ile halo (x=40) arasında ~9.2 µm'lik tapsız bir parça kalıyordu. Buraya
    yerleşen tampon ve anten diyotlarının n-well'i (VPB) boşta kalıyordu (85 hücre).
    `PL_MACRO_HALO` (signoff3) yalnız otomatik makro yerleşiminde geçerli, **hiçbir şeyi
    değiştirmedi**.
  - **DRC:** Yönlendirici, makronun kenar şeridindeki met3'e (makro kenarından 0.22 µm içeride)
    tel çekiyordu.
- signoff4'teki düzeltmeler (**commit edilmemiş** dosyalar,
  `hardware/asic/openlane/railnet_top_1tile_sram_signoff/`):
  - `make_edge_obs.py` üretir:
    - `macro_placement.signoff4.cfg`: makrolar **x=40**'ta, y=60 ve 580, N yönünde;
    - `config.signoff4.json`: `config.json` + `MACRO_PLACEMENT_CFG` + `GRT_OBS` (makroların
      kenar met3 şeritlerinde, pin pencereleri ±0.5 µm hariç, 40 engel).
  - `research/sky130_untapped_wells.py` (commit edilmemiş): DEF'ten tapsız n-well parçalarını
    bulur, sonucu `results/sky130_untapped_wells.json`'a yazar.
- Koşu: docker konteyneri **`railnet_signoff4`**, 2026-09-26 ~06:40'ta başladı. Oturum sonunda
  global yerleşimdeydi (adım 8). Tam koşu saatler sürer; bilgisayar uyursa VM de duraklar.
  - Koşu dizini:
    `C:/Users/MOHAME~1/AppData/Local/Temp/claude/D--Projects-2026-Ongoing-RailNet/ac4006e0-2116-4944-8c04-b46dbdde1fcb/scratchpad/sky130_work/railnet_top_1tile_sram_signoff/runs/signoff4`
  - Konsol günlüğü: bir üst dizinde `signoff4_console.log`.
  - Kontrol: `docker ps --filter name=railnet_signoff4`
- Şimdiden doğrulananlar:
  - Makrolar x=40'a yerleşti (`logs/placement/5-macro_placement.log`).
  - `tmp/floorplan/6-tapcell.def`'e göre makro bandındaki 150 satırın her biri tek parça ve
    505.54 µm'de başlıyor. Makronun solunda kısa ya da tapsız parça yok.
  - **LVS/DRC sonucu henüz yok.**
- Koşu bitince yapılacaklar:
  1. netgen LVS ve Magic DRC sayılarını signoff2 ile karşılaştırın (`logs/signoff/`,
     `reports/signoff/`).
  2. `python research/sky130_untapped_wells.py <koşu dizini>` çalıştırın; beklenen: tapsız parçada
     mantık hücresi yok.
  3. Koşu sonuçlarını repo içindeki `runs/signoff4`'e kopyalayın (signoff2 nasıl kopyalandıysa
     öyle).
  4. `results/sky130_signoff_1tile.json`, `README.md`, `docs/HARDWARE.md`, `docs/INVESTOR_BRIEF.md`
     ("DRC 14, LVS eşleşmiyor" satırı) ve `scripts/verify_all_claims.py` içindeki CLM-17'yi
     güncelleyin.
  5. Temiz değilse kalan ihlali bulun ve yineleyin (signoff5).
  - Docker tarifi: `openlane_docker_recipe.md` hafızası.

## 3. Sıradaki adımlar (öncelik sırasıyla)

1. Tam paket geçti (bkz. 2a). v2 işini commit edin (kod + test). Ayrı bir commit'te sky130
   signoff4 hazırlık dosyalarını ekleyin ("koşu sürüyor" diye dürüstçe belirterek). `main`'e
   `--no-ff` birleştirin ve gönderin. **`HANDOFF.md`'yi eklemeyin**: `git add -A` yerine yolları
   tek tek verin.
2. **Ölçün** (makine olabildiğince boştayken; OpenLane çalışıyorsa bunu `--note` ile yazın):
   - `python benchmarks/benchmark_linear_vs_blas.py --note "..."` →
     `results/linear_vs_blas_benchmark.json`. Önceki değerler (v1, 2026-09-24): exact fp64 decode
     BLAS fp64'ten ~14× yavaş, fp32 ~27×.
   - Uçtan uca kesinlik: `python research/reproduce_gemma.py --skip-compile --backend auto --lean
     --json-out results/gemma_repro_auto.json`. Beklenen: 0 / 262,144 logit biti farklı, 26/26
     katman exact, token dizisi aynı.
   - Decode hızı: `python benchmarks/benchmark_inference_speed.py`. Önceki değer: cpp fp64 decode
     ~4.8 s/token (`results/inference_speed_benchmark.json`).
3. Ölçülen sayılarla dokümanları güncelleyin:
   - `README.md` ~303. satır ("~14× slower" cümlesi);
   - `docs/INVESTOR_BRIEF.md` ~63. satır;
   - `CHANGELOG.md` (Performance başlığı; geri alınan paketli-kelime denemesi dahil);
   - `PROGRESS.md` (Türkçe);
   - `scripts/verify_all_claims.py` içinde yeni iddia (CLM-43: v2 bit-bit aynı + ölçülen hız).
   - Sonra commit, birleştirme, push.
4. signoff4 bitince 2b'deki adımlar.
5. Açık kullanıcı kararı: `C:\Users\Mohamed NEGM\RailNetWork` silinsin mi?

## 4. Kullanıcının beklentisi (döngü talimatının özü)

"Konfor alanından çık, kolaya kaçma": en zor ve en kritik işi seç, kodu yaz, test et, doğrula.
Yapılmamış işi yapılmış gibi gösterme. Onay bekleme. Son raporda (Türkçe) şunları yaz:
- hangi aşamadayız;
- değişen dosyalar;
- tamamlanan özellikler;
- çalıştırılan testler ve sonuçları;
- çözülen sorunlar;
- bekleyen kritik işler;
- bir sonraki en önemli adım.
