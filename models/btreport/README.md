# BTReport

| | |
|---|---|
| **Sahip** | boşta: almak için önce [docs/MODEL_PLANI.md](../../docs/MODEL_PLANI.md) tablosuna adını yaz ve buraya da yaz |
| **Yol** | 3. yol: tümör maskesi + ölçüm → rapor → ortak cevaplayıcı |
| **Kaynak** | https://github.com/KurtLabUW/BTReport |
| **GPU (tahmini)** | Segmentasyon modeline bağlı |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Tümör segmentasyon maskesi gerekiyor (BraTS biçimi); önce bir segmentasyon modeli seç.
2. Yalnızca tümörlü çiftlerle örneklem kur (bkz. starter 3b).
3. Starter'daki `BTReport` sınıfının (`MeasurementModel`) `measure` (maske + ölçüm) ve `describe` (rapor) yöntemlerini doldur.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (makro / mikro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
