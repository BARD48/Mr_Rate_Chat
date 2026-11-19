# AutoRG-Brain

| | |
|---|---|
| **Sahip** | Muhammed |
| **Yol** | 2. yol: çok sekanslı 3B, bölgesel rapor → ortak cevaplayıcı |
| **Kaynak** | https://github.com/ljy19970415/AutoRG-Brain |
| **GPU (tahmini)** | Depoya bak |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Depodaki kurulum ve ağırlık bağlantılarını kontrol et.
2. Modelin beklediği sekans adlarını/sıralamasını `ctx.prep.export_study` klasöründeki dosyalarla eşle.
3. Starter'daki `AutoRGBrain` sınıfının `generate_study_report` yöntemini (ve gerekiyorsa `load`) doldur; gerisi hazır.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (makro / mikro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
