# Devir notu — RailNet (2026-09-26, ~06:10 UTC, bulut oturumu)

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

## 2. Bu oturumda yapılanlar (hepsi `claude/focused-keller-vapsug`'da, CI yeşil)

`main`'e PR #2 ile yalnız `c11e2d3` girdi; sonrası bu dalda, birleştirme kullanıcının kararı.

1. **`main`'deki kırık CI** (`c11e2d3`, `76e6ab1`, `90b78a0`): mypy 22 → 0, fork altında ölü-işçi
   testi, yalnız-Yosys kurulumu, `ci.yml`'e `rtl` ekstrası.
2. **Kesin fp64 çekirdeği v3** (`22d47d7`): v1 ile bit-bit aynı, decode v2'den 3.7× (CLM-43).
3. **FP16** (`444bef3`, `70ad7eb`): rail codec'leri (`railnet/rails/codec.py`), FP16 kayıpsız
   derleme, FP16 model uçtan uca bit-exact (sentetik) (CLM-44). `compile_model`/CLI `dtype="auto"`.
4. **Derleyici ~7.5× hızlı, çıktı birebir aynı** (`50ff3ca`): açgözlü yönlendirici ve kapsamlı rota
   araması C++'ta (CLM-45, `results/compile_speed.json`).
5. Testler: `tests/` + `hardware/rtl/` 1019 geçti, 11 atlandı (numba/tokenizers kurulu değil).

## 3. Sürmekte olan iş: tam model derlemesi (v3 uçtan uca doğrulaması için)

- Yeni (hızlı) kodla yeniden başlatıldı: 2026-09-26 ~05:27 UTC, `nohup`, `--resume --jobs 3`,
  çıktı `compiled/` (git dışı), günlük scratchpad'de `compile_full2.log`.
- Konteyner geri alınırsa aynı komutla devam: 
  `python -m railnet.cli compile model_data/model.safetensors --out compiled --resume --jobs 3`
- **Dikkat:** `pgrep -f`/`pkill -f` kendi kabuk komutunuzu da yakalar; PID'leri
  `ps -eo pid,args | awk '$2=="python" && $3=="-m"'` ile süzün.
- Bitince:
  1. `python research/reproduce_gemma.py --skip-compile --backend auto --json-out results/gemma_repro_v3.json`
     (**`--lean` vermeyin**: lean v3 planı kurmaz). Beklenen: 0 / 262,144 logit biti farklı, 26/26
     katman, `v3_plans.tensors` = 182.
  2. `python benchmarks/benchmark_inference_speed.py`.
  3. CLM-43 notu, CLM-23, README, PROGRESS.

## 4. Sıradaki adımlar (öncelik sırasıyla)

1. §3'teki uçtan uca doğrulama.
2. Açgözlü yönlendirici hâlâ derleme süresinin ~%60'ı (AVX2 ile çağrı başına 0.9 ms); sonraki
   hız adımı algoritmik (try_residual_repairs tensör başına ~15 bin çağrı yapıyor).
3. v3 plan belleği (~4.6 GB): dolgu ~%25–35; 8-bit delta kodlama.
4. fp32 (kesin olmayan) çekirdek bu CPU'da kesin v3'ten ~13× yavaş (AVX2 gather).
5. Gerçek bir FP16 checkpoint (HF bu ortamda kapalı); F16'dan int8/karma hassasiyet.
6. sky130 signoff4 (CLM-17): Docker'lı ortamda (bu konteynerde daemon yok).
7. Açık kullanıcı kararı: `C:\Users\Mohamed NEGM\RailNetWork` silinsin mi?

## 5. Kullanıcının beklentisi (döngü talimatının özü)

"Konfor alanından çık, kolaya kaçma": en zor ve en kritik işi seç, kodu yaz, test et, doğrula.
Yapılmamış işi yapılmış gibi gösterme. Onay bekleme. Son raporda (Türkçe): hangi aşamadayız;
değişen dosyalar; tamamlanan özellikler; çalıştırılan testler ve sonuçları; çözülen sorunlar;
bekleyen kritik işler; bir sonraki en önemli adım.
