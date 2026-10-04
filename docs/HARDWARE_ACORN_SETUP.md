# Acorn CLE-215+ (Artix-7 XC7A200T) Kurulum ve Bitstream Rehberi

Bu belge, SQRL Acorn CLE-215+ kartı üzerinde RailNet hızlandırıcısının fiziksel olarak çalıştırılması için gereken donanım, araç zinciri, bitstream üretimi ve sürücü kurulum adımlarını açıklar.

---

## 1. Donanım ve Sistem Gereksinimleri

* **Hedef FPGA Kartı:** SQRL Acorn CLE-215+
  * **FPGA:** AMD/Xilinx Artix-7 XC7A200T-2FBG484I
  * **PCIe:** Gen2 x4 (LitePCIe üzerinden çalışır)
  * **Bellek:** 1 GB DDR3 (LiteDRAM native arayüzü ile)
  * **Form Faktör:** M.2 2280 Key M (PCIe adaptörü ile PCIe x4/x16 yuvasına takılabilir)
* **Host Makine:**
  * İşletim Sistemi: Ubuntu 22.04 LTS (Önerilen) veya Windows 10/11 x64
  * PCIe 3.0/4.0 yuvası (kart doğrudan veya riser/adaptör ile bağlanır)
  * Yeterli soğutma (Acorn CLE-215+ yüksek güç tüketir, küçük bir fan önerilir)

---

## 2. Araç Zinciri Kurulumu

### A. Vivado (Bitstream Üretimi İçin)
Bitstream derlemek için AMD/Xilinx Vivado ML Standard (veya Lab Edition) 2022.2 veya üzeri gereklidir.
* Vivado path ortam değişkenine eklenmelidir:
  ```bash
  source /tools/Xilinx/Vivado/2022.2/settings64.sh
  ```

### B. Python ve LiteX Bağımlılıkları
Acorn SoC top-level mantığı LiteX ile inşa edilmiştir:
```bash
# Python ortamı (Python 3.10 veya 3.11 önerilir)
pip install litex litedram litepcie litex-boards

# Migen (belirli commit gereklidir):
SETUPTOOLS_USE_DISTUTILS=stdlib pip install --no-build-isolation git+https://github.com/m-labs/migen@6e3a9e1
```

---

## 3. Otomatik Bitstream Derleme Adımları

Projede bitstream derleme sürecini tek komuta indirgeyen `scripts/build_acorn_bitstream.py` betiği mevcuttur.

### Adım 1: Bitstream Üretimi
Vivado kurulu makinede şu komutu çalıştırın:
```bash
python scripts/build_acorn_bitstream.py --tiles 12 --railnet-clk 75e6 --build
```

Bu komut:
1. `RailNetCardTop`'ı (12 tile, BF16 ağırlıklar, FP16 raylar, paylaşımlı codebook, abort motoru) Verilog olarak ihraç eder (`railnet_card_top.v`).
2. LitePCIe (DMA) ve LiteDRAM (DDR3) içeren Acorn SoC'sini oluşturur.
3. Yosys ile port genişliklerini ve bağlantı bütünlüğünü denetler (`check_railnet.ys`).
4. Vivado'yu batch modda çalıştırarak sentez, yerleşim, yönlendirme ve zamanlama analizini yapar.
5. `hardware/fpga/build/railnet_acorn/gateware/sqrl_acorn.bit` dosyasını üretir.

---

## 4. Fiziksel Kart Kurulumu ve Doğrulama

### Adım 1: Kartın Takılması ve Programlanması
* Acorn CLE-215+ kartını PCIe M.2 adaptörüne takın.
* JTAG programlayıcı (veya OpenOCD/xc3sprog) ile `.bit` dosyasını FPGA'ya yükleyin:
  ```bash
  openocd -f interface/ftdi/digilent_jtag.cfg -f target/xilinx-artix7.cfg -c "init; pld load 0 sqrl_acorn.bit; exit"
  ```
  *(Veya SPI Flash belleğe yazarak her açılışta otomatik yüklenmesini sağlayın).*

### Adım 2: Host PCIe Rescan ve LitePCIe Sürücüsü
Bitstream yüklendikten sonra host sistem kartı tanımalıdır:
```bash
# Linux ortamında PCIe veriyolunu yeniden tara:
echo 1 | sudo tee /sys/bus/pci/rescan

# LitePCIe cihazını doğrula (VID 0x10ee / PID 0x7021):
lspci -d 10ee:7021 -v
```

LitePCIe çekirdek modülünü derleyin ve yükleyin:
```bash
cd litepcie/kernel
make
sudo insmod litepcie.ko
sudo chmod 666 /dev/litepcie*
```

### Adım 3: Kart Öz-Testi (Selftest)
RailNet çalışma zamanı ile kartın hazır olduğunu doğrulayın:
```bash
# Donanım testlerini kart üzerinde çalıştır:
pytest tests/hardware/test_card_selftest.py
pytest tests/hardware/test_pcie_end_to_end.py
```

### Adım 4: Gemma 3 1B Kart Üzerinde Çıkarım
```bash
python -m railnet.cli generate --model model_data/model.safetensors --compiled compiled --device litepcie:0 --prompt "Hello, tell me about railways"
```
