# M3D-LaMed

| | |
|---|---|
| **Sahip** | boşta: almak için önce [docs/MODEL_PLANI.md](../../docs/MODEL_PLANI.md) tablosuna adını yaz ve buraya da yaz |
| **Yol** | 1. yol: 3B hacim, doğrudan soru-cevap |
| **Kaynak** | https://github.com/BAAI-DCAI/M3D |
| **GPU (tahmini)** | Depoya bak |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Hacimler starter'da hazır (`M3DLaMed.prepare` → `self.vols`: hizalı önceki + güncel NIfTI).
2. İki hacmin modele nasıl verileceğine karar ver ve yaz.
3. `M3DLaMed` sınıfının `load` ve `predict` yöntemlerini doldur.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (makro / mikro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
