# MedGemma 2 ve Qwen3-VL-8B: sıfır atış ve LoRA

| | |
|---|---|
| **Sahip** | Muhammed |
| **Yol** | 1. yol: 2B kesit, doğrudan soru-cevap |
| **Kaynak** | MedGemma 2 E4B (Gemma 4 mimarisi), https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| **GPU (tahmini)** | Colab; 4-bit NF4, çift nicemleme, bf16 hesap |
| **Notebook** | [`colab_tam_degerlendirme_lora.ipynb`](colab_tam_degerlendirme_lora.ipynb) |

Bu klasördeki defterler ortak paketi (`mrvqa`) kullanmaz; Colab'da baştan sona kendi başına çalışır.

## Defterler

| Defter | Ne yapar | Rapor |
|---|---|---|
| [`colab_tam_degerlendirme_lora.ipynb`](colab_tam_degerlendirme_lora.ipynb) | Ana defter. MR arşivlerinden kesit hazırlama, MedGemma 2 ve Qwen3-VL-8B için görüntüsüz ve görüntülü sıfır atış, LoRA ince ayar (r=16, α=32), puanlama ve McNemar karşılaştırmaları | [01](raporlar/01_tam_degerlendirme_lora.pdf), sonuçlar ve hata analizi: [02](raporlar/02_tam_degerlendirme_sonuclari.pdf) |
| [`colab_onisleme_deneyi.ipynb`](colab_onisleme_deneyi.ipynb) | Görüntülerin modele nasıl verildiğine dair ön işleme varyantları (Qwen3-VL-8B), sıfır atış ve LoRA | [03](raporlar/03_onisleme_deneyi.pdf) |
| [`../../notebooks/01_mr_arsivlerini_topla.ipynb`](../../notebooks/01_mr_arsivlerini_topla.ipynb) | Drive'daki MR arşivlerini tek dosyada toplar | [04](raporlar/04_mr_arsivlerini_toplama.pdf) |
| Dizüstü bilgisayarda ilk (yerel) değerlendirme | MedGemma 2 ve Qwen3-VL'nin ilk yerel denemesi | [05](raporlar/05_yerel_degerlendirme.pdf) |

Raporların LaTeX kaynakları `raporlar/` altında; hepsi ortak başlığı `ortak.tex` dosyasından alır. Bitirme raporunun kendisi: [docs/bitirme_raporu](../../docs/bitirme_raporu/).

Defterlerin çıktıları repo kuralı gereği temizlendi (MR kesitleri ve soru metinleri repoya girmez). Ana defterin gece koşusundaki çıktılı kopyası repoya konmadı; sonuçları rapor 02'de.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |
