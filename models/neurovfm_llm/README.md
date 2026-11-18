# NeuroVFM-LLM

| | |
|---|---|
| **Sahip** | Murat |
| **Yol** | 2. yol: 3B, çalışma başına bulgu → ortak cevaplayıcı |
| **Kaynak** | https://huggingface.co/mlinslab/neurovfm-llm · https://github.com/MLNeurosurg/neurovfm |
| **GPU (tahmini)** | A100 önerilir (14B dil modeli + 3B kodlayıcı); cevaplayıcı ayrı yüklenir |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Model erişim koşullarını kabul et; depoya göre kur.
2. Starter'daki `load_vlm` örneği literatür raporundan; çalıştırılmadı, depoyla doğrula.
3. Önce birkaç çalışmada bulgu metnini oku; sonra bütün örneklem için raporları üret (Drive'a kaydedilir), ardından cevaplayıcıyla soruları cevapla.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (makro / mikro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
