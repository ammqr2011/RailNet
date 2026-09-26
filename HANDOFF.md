# Devir notu — RailNet (2026-09-26, ~07:15 UTC, bulut oturumu)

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
| Dal | `claude/focused-keller-vapsug` (yalnız bu dala push izni var). `main`'e yalnız `c11e2d3` girdi (PR #2); sonrası bu dalda, birleştirme kullanıcının kararı. |
| Makine | 4 vCPU Intel Xeon @ 2.8 GHz (AVX-512 var, kütüphane `-mavx2` ile derleniyor), 15 GB RAM, L2 1 MB/çekirdek |
| Model | `git lfs pull --include=model_data/model.safetensors` çalışıyor (sha256 `3d4ef8d7…`, LFS oid'iyle aynı). Hugging Face ağ politikasıyla kapalı (403). |
| Docker | İstemci var, daemon yok → OpenLane/sky130 burada koşulamaz. |
| Araçlar | `pip install -e ".[dev,rtl]"` yeterli; nextpnr gerekmez. `tokenizers` bu turda kuruldu (reproduce_gemma ister). Editable kurulum: eski bir commit'i ölçmek için worktree + `PYTHONPATH=<worktree>` şart, yoksa yeni kod yüklenir. |

## 2. Bu oturumda yapılanlar (hepsi `claude/focused-keller-vapsug`'da)

`main`'e PR #2 ile yalnız `c11e2d3` girdi; sonrası bu dalda, birleştirme kullanıcının kararı.

1. **`main`'deki kırık CI** (`c11e2d3`, `76e6ab1`, `90b78a0`).
2. **Kesin fp64 çekirdeği v3** (`22d47d7`) ve **şerit zamanlamalı planı** (`9413a4d`): v1 ile bit-bit
   aynı; katman 0 × 26 decode 201 ms (v2 922, BLAS fp64 89), plan 5.50 B/ağırlık (CLM-43).
3. **FP16** (`444bef3`, `70ad7eb`): kayıpsız derleme + FP16 model uçtan uca (CLM-44).
4. **Derleyici ~7.5× hızlı** (`50ff3ca`, CLM-45).
5. **Kesin kart FP16 rail'leri** (`85ce0dd`, CLM-46, yalnız simülasyon; FP16'lı yapı P&R edilmedi).
6. **Tam model derlemesi (182/182 PASS) + v3 uçtan uca** (`1d17f1f`): 0 / 262,144 logit biti, 26/26
   katman, v3 ve v2 float64 logitleri bit-bit aynı (`results/gemma_repro_v3.json`,
   `results/v3_full_model_identity.json`). `compiled/` git dışında, bu konteynerde duruyor.
7. **LM head yerel çözme** (`1d17f1f`, CLM-47): kesin decode 1,539 → 706 ms/token; şerit
   zamanlamasıyla 678 ms/token (1.47 tok/s). Logitler bit-bit aynı.
8. Testler: 1032 geçti, 10 atlandı (numba kurulu değil). CI: `85ce0dd`, `1d17f1f` yeşil; `9413a4d`
   koşuyordu.

## 3. Ölçülen darboğaz (kesin decode, tüm model, 4 vCPU)

Token başına ~678 ms: doğrusallar ~310–380 ms (182 planın tamamı soğuk; token başına 3.8 GB plan
akıyor — katman 0'ı tekrarlayan ölçümde 208 ms), LM head ~260 ms (262,144 × 1,152 tabloyu float64'e
çözüp 2.4 GB yazıp okuyor; OpenMP ↔ OpenBLAS iş parçacıkları 4 vCPU için yarışıyor), geri kalan ~40 ms.

## 4. Sıradaki adımlar (öncelik sırasıyla)

1. **Plan baytı = doğrusal hızı** (artık bellek sınırlı): girişler 16 bit; 9 × 14 bit = 126 bit
   (tüm Gemma tensörleri 2n+1 < 16384) ile adım 18 → 16 bayt ve 3 → 2 yükleme; ya da şerit içi
   delta kodlama (8 bit; atlama girişi için xx'e sıfır bölgesi). Önce simülasyon/ölçüm.
2. **LM head için tanımlı toplama sırası**: bugün logitler BLAS dgemv'in bloklamasına ve iş parçacığı
   sayısına bağlı (makineye bağımlı). BF16'yı doğrudan okuyan, sırası belgelenmiş (ör. 8 şeritli
   kısmi toplam + sabit ağaç, FMA yok) bir C++ çekirdek hem ~3× hız hem makineden bağımsız logit
   verir; ama tüm backend'lerin LM head sayısal tanımını değiştirir → kayıtlı sonuçlar yeniden
   üretilmeli, dürüstçe belgelenmeli.
3. Açgözlü yönlendirici hâlâ derleme süresinin ~%60'ı; algoritmik adım.
4. fp32 (kesin olmayan) çekirdek bu CPU'da kesin v3'ten yavaş (AVX2 gather) — ya düzelt ya kaldır.
5. Gerçek bir FP16 checkpoint (HF kapalı); F16'dan int8/karma hassasiyet.
6. sky130 signoff4 (CLM-17) ve FP16'lı kartın P&R'ı: Docker'lı ortamda.
7. Açık kullanıcı kararları: `main`'e birleştirme (PR); `C:\Users\Mohamed NEGM\RailNetWork` silinsin mi?

## 5. Kullanıcının beklentisi (döngü talimatının özü)

"Konfor alanından çık, kolaya kaçma": en zor ve en kritik işi seç, kodu yaz, test et, doğrula.
Yapılmamış işi yapılmış gibi gösterme. Onay bekleme. Son raporda (Türkçe): hangi aşamadayız;
değişen dosyalar; tamamlanan özellikler; çalıştırılan testler ve sonuçları; çözülen sorunlar;
bekleyen kritik işler; bir sonraki en önemli adım.
