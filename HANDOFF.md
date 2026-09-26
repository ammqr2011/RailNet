# Devir notu — RailNet (2026-09-26, ~05:00 UTC, bulut oturumu)

> İşi devralacak ajan içindir. Bu dosya git'te tutulur (kullanıcı kararı, 2026-09-26). Gizli bilgi
> (anahtar, token) yazmayın. Kalıcı proje bilgisi `PROGRESS.md`'ye, ölçüm sonuçları `results/`'a
> aittir.

## 0. Önce okuyun

- Kullanıcı Türkçe yazar; **raporları Türkçe verin**. Adımlar arasında onay beklemeyin; işi uçtan uca
  (kod → test → gerçek veriyle doğrulama → dokümanlar → commit → push) bitirin.
- Temel hedef (değişmez): yapılandırılabilir, modelden bağımsız bir AI çipi. Her iddia **ölçülmüş mü
  modellenmiş mi** açıkça yazılır; çürüyen hipotezler dokümanlarda açıkça belirtilir, silinmez.
- `PROGRESS.md`'nin en üstteki girdisi bu turun ayrıntılı kaydıdır.

## 1. Bu oturumun ortamı (Linux bulut konteyneri — kullanıcının Windows makinesi DEĞİL)

| Konu | Durum |
|---|---|
| Dal | `claude/focused-keller-vapsug` (yalnız bu dala push izni var). `main` = `269f2a1`, **CI kırmızı**; düzeltmeler bu dalda. `main`'e birleştirme kullanıcının kararı (PR ya da yerel `--no-ff`). |
| Makine | 4 vCPU Intel Xeon @ 2.8 GHz (AVX-512 var, kütüphane `-mavx2` ile derleniyor), 15 GB RAM, L2 1 MB/çekirdek |
| Model | `git lfs pull --include=model_data/model.safetensors` çalışıyor (sha256 `3d4ef8d7…`, LFS oid'iyle aynı). Hugging Face ağ politikasıyla kapalı (403). |
| Docker | İstemci var, daemon yok → OpenLane/sky130 burada koşulamaz. |
| Araçlar | `pip install -e ".[dev,rtl]"` yeterli; nextpnr gerekmez (bkz. §2). |

## 2. Bu oturumda yapılanlar

1. **`main`'deki kırık CI** (`c11e2d3`, `76e6ab1`, + `ci.yml` commit'i): mypy 22 → 0 hata (kaynağında;
   gerçek hata: `compile_tensor(dtype=None)`), fork altında sonsuz özyinelemeye giren ölü-işçi
   testi, yalnız Yosys gereken yerde nextpnr isteyen `build_fpga.py`, `ci.yml`'nin `rtl` ekstrasını
   kurmaması (pytest 19 modülü toplayamıyordu). Gate 2 CI bu dalda yeşil.
   Testler: `tests/` 811 geçti + 11 atlandı (numba 10, tokenizers 1 — kurulu değil), `hardware/rtl/`
   67 geçti.
2. **Kesin fp64 çekirdeği v3** (rail-major, tensör başına plan): v1 ile bit-bit aynı, decode'da
   v2'den 3.7×, v1'den 14× hızlı; BLAS fp64'ten 3.0× yavaş (README "~14×" diyordu). Ayrıntı:
   CHANGELOG, PROGRESS, CLM-43, `results/linear_vs_blas_benchmark_xeon4.json`,
   `tests/unit/test_cpp_kernel_v3.py`. Plan RAM'de ~6.6 B/ağırlık (~4.6 GB tüm model); `lean` kurmaz.

## 3. Sürmekte olan iş: tam model derlemesi (uçtan uca v3 doğrulaması için)

- Başlatıldı: 2026-09-26 ~04:25 UTC, `nohup`, `--resume --jobs 3`, çıktı `compiled/` (git dışı).
  Günlük: oturumun scratchpad'inde `compile_full.log`. 0. katman ~620 s sürdü (4 işçi) → tam model
  ~5–7 saat.
- Konteyner geri alınırsa derleme ölür ama kaybolmaz: aynı komutla devam edin:
  `python -m railnet.cli compile model_data/model.safetensors --out compiled --resume --jobs 3`
- Durum: `ls compiled/layers | wc -l`, `pgrep -f "cli compile"`. **Dikkat:** `pgrep -f` kendi kabuk
  komutunuzu da yakalar (komut satırında aynı metin geçiyorsa) — süreç duraklatırken PID'leri
  `ps` ile süzün.
- Bitince:
  1. `python research/reproduce_gemma.py --skip-compile --backend auto --json-out results/gemma_repro_v3.json`
     (**`--lean` vermeyin**: lean v3 planı kurmaz, v2 koşar). Beklenen: 0 / 262,144 logit biti
     farklı, 26/26 katman exact, token dizisi aynı; rapordaki `v3_plans.tensors` = 182.
  2. `python benchmarks/benchmark_inference_speed.py` (decode s/token; önceki cpp fp64 ~4.8 s/token,
     başka makine).
  3. CLM-43 notundaki "end-to-end … awaits" cümlesini sonuçla değiştirin; CLM-23'e v3 satırı;
     README/PROGRESS.

## 4. Sıradaki adımlar (öncelik sırasıyla)

1. Bu daldaki CI'ın (`ci` + Gate 2) yeşil olduğunu doğrulayın; kırmızıysa düzeltin.
2. §3'teki uçtan uca doğrulama.
3. fp32 (kesin olmayan) çekirdek bu CPU'da kesin v3'ten ~13× yavaş (AVX2 gather). Ya v3 planına
   float tabloyla taşıyın ya da `--precision fp32` seçeneğinin değerini dokümanlarda düzeltin.
4. v3 planını küçültmek (bellek 4.6 GB): dolgu ~%25–35; 8-bit delta kodlama denenebilir (ALU
   maliyeti karşılığında plan yarıya iner).
5. sky130 signoff4 (CLM-17) kullanıcının Windows makinesinde koşuyordu; sonuçları orada.
   Docker'lı bir ortamda devam edilmeli (eski notun §2b adımları `git show 269f2a1:HANDOFF.md`).
6. Açık kullanıcı kararı: `C:\Users\Mohamed NEGM\RailNetWork` silinsin mi?

## 5. Kullanıcının beklentisi (döngü talimatının özü)

"Konfor alanından çık, kolaya kaçma": en zor ve en kritik işi seç, kodu yaz, test et, doğrula.
Yapılmamış işi yapılmış gibi gösterme. Onay bekleme. Son raporda (Türkçe): hangi aşamadayız;
değişen dosyalar; tamamlanan özellikler; çalıştırılan testler ve sonuçları; çözülen sorunlar;
bekleyen kritik işler; bir sonraki en önemli adım.
