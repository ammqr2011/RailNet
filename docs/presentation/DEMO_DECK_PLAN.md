# RailNet tanıtım sunumu — plan ve demo (2026-12-08)

> **Güncelleme:** Kullanıcı slaytları beğenmedi; yerine etkileşimli bir three.js HTML deneyimi yapıldı:
> `docs/presentation/railnet_hikaye.html` (claude.ai'de kullanıcıya özel sayfa olarak da yayımlandı). Değişiklikler:
> "Neyi kanıtladık" bölümü çıkarıldı; gece 02.30 nörobilim hikâyesi kaynaklarıyla (Hebb 1949, Bliss ve Lømo 1973,
> Huttenlocher 1979, Fields 2015) eklendi; "%93 her modelde mi?" sorusu modele göre değişen 1 − 256/K eğrisi ve
> model çubuklarıyla cevaplandı (`results/mul_reduction_by_model.json`). Aşağıdaki slayt planı tarihsel kayıttır.

Kullanıcının istediği büyük, etkileyici slayt gösterisinin planı ve ilk demosu. Demo, claude.ai'de
kullanıcıya özel bir Slides belgesi olarak yayımlandı (bağlantı oturum raporunda). Bu dosya, sunumun
akışını, her slayttaki sayının kaynağını ve kanıt kademesini kalıcı olarak kaydeder.

## Akış (kullanıcının sırası, 12 slayt)

| # | Slayt | Söylediği | Sayılar ve kaynak | Kademe |
|---|---|---|---|---|
| 1 | Merhaba | RailNet: büyük dil modellerini çarpmadan, bit bit kesin çalıştıran çip mimarisi | — | — |
| 2 | Sorun | Yapay zekâ çarpmaya, belleğe ve kayan nokta bit kaymasına boğuluyor | Gemma 3 1B: token başına 1,0 G ağırlık (`compiled/manifest.json`, `docs/MAIN_DESIGN.md` §1) | ÖLÇÜLDÜ |
| 3 | Çözüm | Ağırlığı çarpma, yola çevir: `y = Σ rₖ · Aₖ` | %93,6 daha az çarpma (`railnet.analysis.compute_cost`); 0 bit fark | ANALİTİK / ÖLÇÜLDÜ |
| 4 | Bir rail nedir? | Tensörün paylaşılan 256 değerinden biri; ağırlık ≤3 railin toplamı (rota); Aşama A topla, Aşama B bir kez çarp | ortalama 1,88 terim (Gemma 3 1B) | ÖLÇÜLDÜ |
| 5 | 256 rail = 1 tile | 16×16 ızgara, dalga animasyonu | sky130: 2,4 mm², 9 köşede 50 MHz, 20,5 mW, 37.366 hücre, DRC 0 / LVS 0 (`results/sky130_exact_tile_sram.json`) | YERLEŞTİRİLDİ VE YÖNLENDİRİLDİ |
| 6 | 4.096 tile = 1 kart | 4.096 × 256 = 1.048.576 rail; 32B sınıfı model | Gemma 3 1B ~1.800 tok/s (yapıldığı gibi, ağırlıklar kartta); 32B: tek kullanıcı 14 → 57 tok/s (1 / 4 HBM3 yığını), 32 kullanıcı toplam 141 tok/s (`results/scale_32b.json`, "as built + K-split") | MODELLENDİ (1 GHz varsayımı) |
| 7 | Aslında çok basit | Vurgu slaytı: üç adım | — | — |
| 8 | Beyin benzetmesi | Hesap yolda yapılır; benzetmenin sınırı açıkça söyleniyor (RailNet dijital ve kesin) | — | — |
| 9 | 3D: bir rail çalışırken | Girdiler rotalarıyla raile akar, sayaç tam sayı toplar, sonunda tek çarpma | canlı sahne | temsilî |
| 10 | 3D: büyük resim | 1 railden geri çekilme: 256 rail → tile'lar → 4.096 tile'lık kart; sayaç 1 → 1.048.576 | canlı sahne | temsilî |
| 11 | Kanıt | Hangi iddia hangi kademede | Gemma 3 1B, Qwen2.5-0.5B (+HF), SmolLM2-135M kesin; RTL tüm adım; sky130; hız modelleri | karışık, her satırda belirtildi |
| 12 | Teşekkürler | "Aynı model. Aynı bitler. Çarpmasız." + sıradakiler | — | — |

Ana tasarımın ileri adımlarıyla 32 kullanıcıda ~430 tok/s modelleniyor; bu adımlar yapılmadığı için slayta
değil, konuşmacı notuna yazıldı.

## 3D sahneler nasıl yapıldı

- Slides belgesindeki canlı gömüler ağ erişimsiz ve 16 KB sınırlı; bu yüzden three.js yüklenemiyor.
  İki sahne de tek bir `<canvas>` üzerinde elle yazılmış perspektif izdüşümüyle (yaklaşık 6 KB'lık JS) çiziliyor.
  WebGL gerekmiyor.
- Tasarım rehberi olarak `freshtechbro/claudedesignskills` deposundaki three.js, hafif 3D efektleri ve modern
  web tasarımı becerileri okundu: kamera hareketi, ayrıntı düzeyi (LOD), örnekleme ve hareket ilkeleri. Depodan
  kod çalıştırılmadı.
- **Rail sahnesi:** 12 girdi sütunu, her birinin rotası bu raile ya da komşu raillere; paketler yay boyunca raile,
  oradan sayaca akıyor. Sayaç çubuğu toplamla yükseliyor; sonra tek "× r" darbesi ve `y` çıktısı. Her turda
  yeni rastgele girdiler.
- **Yakınlaştırma sahnesi:** 64×64 tile, her biri 16×16 hücre. Yakındaki tile'lar hücre hücre, uzaktakiler tek
  dörtgen olarak çiziliyor (LOD). Parlaklık kovalara ayrılıp her kova tek `fill` ile basılıyor. Turuncu dalgalar
  token'ları temsil ediyor. Kamera 32 saniyelik döngüde log ölçekli geri çekilip yeniden yaklaşıyor.
- Görüntüleyicide kontrol edildi: 12 slaytın hepsi açılıyor, konsolda hata yok. Başsız Chromium'da (yazılım
  çizimi, yüklü makine) rail sahnesi ~35-39 kare/s, yakınlaştırma sahnesi ~12-15 kare/s; GPU'lu bir tarayıcıda
  daha akıcı olması beklenir.

## Sıradaki (sunum)

- Kampanya bittikçe Kanıt slaytına yeni kesin modeller ve bir model istatistik grafiği.
- İsteğe bağlı: İngilizce sürüm; kapakta logo; 4.096 tile slaytına güç ve alan grafiği.
