# MedGemma 1.5 4B

| | |
|---|---|
| **Sahip** | Muhammed |
| **Yol** | 1. yol: 2B kesit, doğrudan soru-cevap |
| **Kaynak** | https://huggingface.co/google/medgemma-1.5-4b-it |
| **GPU (tahmini)** | T4 yeter (4B bf16 ~9 GB); L4/A100 daha hızlı |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Hugging Face'te model koşullarını kabul et, Colab Secrets'a `HF_TOKEN` ekle.
2. `starter.ipynb` model hücresi (`MedGemma` sınıfı) dolu: önce `val_mini_50` ile 5–10 cevabı elle kontrol et.
3. Sıfır atış: `val_mini_50` → `test_mini_100`. Ardından LoRA (Qwen pilotundaki eğitim hücresi uyarlanabilir).

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
