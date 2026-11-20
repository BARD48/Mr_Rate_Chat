# PIRTA

| | |
|---|---|
| **Sahip** | boşta: almak için önce [docs/MODEL_PLANI.md](../../docs/MODEL_PLANI.md) tablosuna adını yaz ve buraya da yaz |
| **Yol** | 2. yol: retrieval destekli 3B rapor → ortak cevaplayıcı |
| **Kaynak** | https://github.com/jhlee0619/PIRTA |
| **GPU (tahmini)** | Depoya bak |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Retrieval havuzu **yalnızca train** çiftlerinden kurulmalı.
2. Starter'daki `PIRTA` sınıfının `load` ve `generate_study_report` yöntemlerini doldur (havuz: `exp.data['train']`).

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
