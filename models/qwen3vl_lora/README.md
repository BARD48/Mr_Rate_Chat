# Qwen3-VL-8B + LoRA (referans pilot)

| | |
|---|---|
| **Sahip** | Baha |
| **Yol** | 1. yol: 2B kesit, ince ayar |
| **Kaynak** | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| **GPU (tahmini)** | A100: 8B bf16; L4: 8B 4-bit; T4: 4B 4-bit (otomatik) |
| **Notebook** | [`pilot_colab.ipynb`](pilot_colab.ipynb) |

## İlk adımlar
1. `pilot_colab.ipynb`: 150 train / 50 test çiftiyle sıfır atış + LoRA, checkpoint ve devam. Ortak kodu (`mrvqa`) kullanır; model ve LoRA kısmı `QwenVL` sınıfı ve eğitim hücresi.
2. Pilot çiftleri `samples/train_pilot_150` ve `samples/test_pilot_50` dosyalarından okur; sonuçlar `mrvqa_runs/qwen3vl_lora/` altında `metrics.json` olarak yazılır.
3. Sonraki adım: `EVAL_SAMPLE='test_mini_100'` ile diğer modellerle aynı örneklemde ölçmek; `IMAGE['align']=False` ile hizalama katkısını ölçmek.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (makro / mikro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| [baha_zeroshot_testpilot](results/baha_zeroshot_testpilot/metrics.json) | test_pilot_50 (289 soru) | sıfır atış | 2 seri × 5 kesit × 2 çalışma, rijit hizalı, 2B, 384 px | 0,654 | 0,657 | 0,524 / 0,561 | %0 | L4, 8B 4-bit, ~30 dk | Tabanı geçti; zayıf: lesion_location (0,43), surgical_status (0,13) |
| baha_lora150_testpilot | test_pilot_50 | LoRA (train_pilot_150, 2 epoch) | aynı | | | | | L4 | eğitim sürüyor |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
