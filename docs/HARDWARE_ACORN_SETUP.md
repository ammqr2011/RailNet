# Acorn CLE-215+ (Artix-7 XC7A200T) Kurulum ve Bitstream Rehberi

Bu belge, RailNet exact kartının SQRL Acorn CLE-215+ üzerinde çalıştırılması için gereken
donanımı, araç zincirini, bitstream üretimini ve sürücü kurulumunu anlatır.

> **Durum:** Bu adımların hiçbiri henüz gerçek bir kartta çalıştırılmadı. Bu depoda
> doğrulananlar: kart RTL'i simülasyonda (cocotb/Amaranth ve Verilator) bit-exact; Acorn SoC
> üst modülü (LiteX) üretiliyor ve Yosys ile kartla birlikte elaborate ediliyor; 12 tile'lı
> kart açık araçlarla (openXC7 nextpnr-xilinx) XC7A200T üzerinde yerleşip yönlendiriliyor
> (54.17 MHz, `results/artix7_card_pnr_t12_cg3_rmwreg_abort.json`). Vivado bu ortamda yok:
> bitstream, Vivado zamanlaması ve kernel sürücüsünün derlenmesi doğrulanmadı.

---

## 1. Donanım ve Sistem Gereksinimleri

* **FPGA kartı:** SQRL Acorn CLE-215+
  * FPGA: AMD/Xilinx Artix-7 XC7A200T (FBG484)
  * PCIe: Gen2 x4 (LitePCIe; aygıt kimliği `10ee:7024`, LitePCIe'nin S7 Gen2 x4 kimliği)
  * Bellek: 1 GB DDR3 (LiteDRAM)
  * Form faktörü: M.2 2280 Key M (adaptörle PCIe x4/x16 yuvasına takılabilir)
* **Host makine:**
  * **Linux gerekli** (Ubuntu 22.04 önerilir): LitePCIe kernel sürücüsü yalnızca Linux içindir
    ve `LitePCIeCardTransport` kayıt erişimi için Linux `ioctl` kullanır. Windows'ta
    yalnızca simülasyon ve testler çalışır (DMA beklemesi orada pipe'lar üzerinden yapılır).
  * Kernel başlıkları (`linux-headers-$(uname -r)`), `make`, `gcc`
  * Secure Boot kapalı (imzasız kernel modülü yüklenecek)
  * Yeterli soğutma (küçük bir fan önerilir)

---

## 2. Araç Zinciri

### A. Vivado (bitstream için)
AMD/Xilinx Vivado ML Standard 2022.2 veya üzeri (XC7A200T ücretsiz sürümde desteklenir):
```bash
source /tools/Xilinx/Vivado/2022.2/settings64.sh
```

### B. Python ve LiteX
```bash
pip install -e ".[dev,rtl]"
pip install litex litedram litepcie litex-boards
# Migen, belirli bir commit'ten (PyPI'deki 0.9.2 Python 3.11'de saat alanlarını adlandıramıyor):
SETUPTOOLS_USE_DISTUTILS=stdlib pip install --no-build-isolation git+https://github.com/m-labs/migen@6e3a9e1
# Kart üstündeki CPU (DDR3'ü açılışta başlatan BIOS) için: VexRiscv ve BIOS'un kütüphaneleri
pip install git+https://github.com/litex-hub/pythondata-cpu-vexriscv.git \
    git+https://github.com/litex-hub/pythondata-software-compiler_rt.git meson "ninja<1.12"
SETUPTOOLS_USE_DISTUTILS=stdlib pip install --no-build-isolation \
    git+https://github.com/litex-hub/pythondata-software-picolibc.git@2024.12
```
(picolibc LiteX 2024.12 ile aynı sürümde olmalı: daha yenisi `libc.a`'yı başka yere yazıyor
ve BIOS derlemesi `cp: cannot stat 'newlib/libc.a'` ile durur; pip'in ninja 1.12+ sürümü
make'in jobserver'ına bağlanamıyor.)

### C. RISC-V GCC (BIOS için)
Kart üstü küçük bir VexRiscv CPU taşır; BIOS'u açılışta DDR3'ü başlatır ve okumalarını
kalibre eder (`sdram_init`: mod registerları, A7DDRPHY'nin okuma seviyelemesi; ardından bellek
testi). CPU olmadan kartın belleğini (DDR3) hiçbir şey açmaz. BIOS, bitstream derlenirken
derlenir ve bir RISC-V derleyicisi ister: `litex_setup.py --gcc=riscv`, ya da conda ile
`micromamba create -p riscv -c litex-hub -c conda-forge -c https://repo.anaconda.com/pkgs/main
gcc-riscv64-elf-newlib` ve `PATH=riscv/bin:$PATH` (bu depoda böyle derlendi: 28 KB BIOS,
64 KB ROM). CPU'suz bir kart için `--no-cpu` (o zaman DDR3'ü host başlatmalı -- yazılmadı).

---

## 3. Bitstream Üretimi

```bash
python scripts/build_acorn_bitstream.py --tiles 12 --railnet-clk 75e6 --build
```

Bu komut:
1. Exact `RailNetCardTop`'ı Verilog olarak dışa aktarır (`--exact-card --rmw-reg`: 12 tile,
   BF16 ağırlıklar, FP16 raylar, tile çifti başına bir codebook, tek ray belleği, kodlu ağırlık
   akışı ve 4 tile başına bir çözücü, kayıtlı terimler ve akümülatör yazımları, abort motoru) →
   `<çıktı>/card/railnet_card_top.v` ve `.json`.
2. LitePCIe (iki DMA kanalı) ve LiteDRAM (DDR3) içeren Acorn SoC'sini üretir
   (`hardware/fpga/boards/railnet_acorn.py`); SoC'nin kayıt haritası `<çıktı>/csr.csv`.
3. Bu SoC'ye özgü LitePCIe kernel sürücüsünü `<çıktı>/driver/kernel` altına yazar; taşıma
   katmanının gerektirdiği ayarlarla: `DMA_BUFFER_PER_IRQ 1` (varsayılan 32 ile tek
   buffer'lık sonuç çerçevesi 31 buffer daha beklerdi) ve `DMA_BUFFER_SIZE 8192`. Kart üstü
   32-bit DMA adresi kullanır (sürücünün DMA maskesi 32 bit; halkalar 4 GB'ın altında):
   64-bit adreslerle ve 4 GB'ın iki yanına düşen halkalarla LitePCIe'nin TLP paketleyicisi
   akışını bozuyor (`docs/CARD_INTERFACE.md`, simülasyonda bulundu).
4. Yosys ile kartın her portunun genişliğiyle bağlandığını denetler (`check_railnet.ys`).
5. `--build` verilmiş ve Vivado bulunmuşsa sentez, yerleşim, yönlendirme ve bitstream:
   `<çıktı>/gateware/sqrl_acorn.bit`.

Varsayılan çıktı dizini `hardware/fpga/build/railnet_acorn` (`--output-dir` ile değişir).
Vivado yoksa adım 1–4 yine çalışır; `<çıktı>/gateware` Vivado olan bir makineye taşınıp
oradaki `.tcl` betiğiyle derlenebilir.

**Saat:** Kart çekirdeği varsayılan 75 MHz. Açık araçlar (nextpnr-xilinx) 12 tile'ı 54.17 MHz'de
kapattı; Vivado'nun genelde daha iyi sonuç vermesi beklenir ama bu doğrulanmadı. Vivado 75
MHz'de zamanlamayı kapatamazsa `--railnet-clk 50e6` ile yeniden derleyin.

---

## 4. Kartın Kurulumu ve Doğrulama

### Adım 1: FPGA'yı programlama
JTAG ile `.bit` dosyasını yükleyin: Vivado Hardware Manager (Open Target → Program Device)
veya openFPGALoader. Kalıcı olması için SPI flash'a yazın; aksi halde her güç kesiminde
yeniden yüklemek gerekir.

### Adım 2: PCIe ve sürücü
```bash
echo 1 | sudo tee /sys/bus/pci/rescan      # ya da bilgisayarı yeniden başlatın
lspci -d 10ee: -nn                          # 10ee:7024 görünmeli

cd hardware/fpga/build/railnet_acorn/driver/kernel
make
sudo ./init.sh                              # insmod + /dev/litepcie* izinleri
ls /dev/litepcie*                           # kart başına iki aygıt: DMA0 ve DMA1
cat /dev/ttyLXU0                            # BIOS konsolu (crossover UART): "Memtest OK"
```
BIOS'un açılış çıktısında DDR3 başlatması, okuma seviyelemesi ve bellek testi görünür
(`litex_term /dev/ttyLXU0` ile `sdram_cal`, `sdram_test` komutları da çalışır). Bellek testi
geçmeden karta model yüklemeyin.

### Adım 3: Kart öz-testi (model dosyası gerekmez)
```bash
python -m railnet.cli card-selftest --litepcie /dev/litepcie0 /dev/litepcie1 \
    hardware/fpga/build/railnet_acorn/csr.csv
```
Kartın yetenek kayıtlarını okur, kartın bildirdiği boyutlarda bir katman üretir, kart
belleğine yükler, rastgele aktivasyonlarla çalıştırır ve her sonucu golden modelle bit bit
karşılaştırır; yalnızca PASS'te çıkış kodu 0'dır (`docs/CARD_INTERFACE.md`, bölüm 6).
Aynı komut kartın RTL'inde de çalışır (`--sim rtl | card-top | verilator`):
`tests/hardware/test_card_selftest.py`.

### Adım 4: Gemma 3 1B kart üzerinde
```bash
python -m railnet.cli generate compiled \
    --litepcie /dev/litepcie0 /dev/litepcie1 hardware/fpga/build/railnet_acorn/csr.csv \
    --prompt "Türkiye'nin başkenti" --max-tokens 16
```
Derlenmiş modelin her lineer katmanı kart belleğine yüklenir ve kartta çalışır; gömme,
normlar, dikkat ve LM head host'ta kalır. Üretilen tokenlar CPU'daki exact yolun tokenlarıyla
aynı olmalıdır (aynı komut `--litepcie` olmadan CPU'da çalışır). Bu yol kartın RTL'ine karşı
test edildi (`tests/hardware/test_card_device.py::test_railnet_generate_runs_on_a_board`);
gerçek kartta henüz çalışmadı.
