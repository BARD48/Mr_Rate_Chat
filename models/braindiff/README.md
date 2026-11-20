# BrainDiff

| | |
|---|---|
| **Sahip** | Yusuf Demiray |
| **Yol** | 2. yol: çift için değişim raporu → ortak cevaplayıcı |
| **Kaynak** | https://github.com/jhuldr/BrainDiff · arXiv:2609.00593 |
| **GPU (tahmini)** | Muhtemelen A100 (NeuroVFM tabanlı); depoya bak |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Üretim checkpoint'inin indirilebildiğini ve NeuroVFM temel ağırlıklarına erişimi doğrula (literatür raporu bunu doğrulanmamış olarak işaretliyor).
2. Girdi seçimi: iki çalışma klasörü (`ctx.prep.export_study`) ya da hizalı hacimler (`ctx.prep.export_pair_volumes`); seçimini README'ye yaz.
3. Starter'daki `BrainDiff` sınıfının (`PairReportModel`) `load` ve `generate_pair_report` yöntemlerini doldur.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
