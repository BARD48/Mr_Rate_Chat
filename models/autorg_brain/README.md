# AutoRG-Brain

| | |
|---|---|
| **Sahip** | İbrahim |
| **Yol** | 2. yol: 3B, sekans başına bölgesel rapor → ortak cevaplayıcı |
| **Kaynak** | https://github.com/ljy19970415/AutoRG-Brain · ağırlıklar: https://huggingface.co/JiayuLei/AutoRG_Brain (MIT, kapısız) |
| **GPU (tahmini)** | Depoda yazmıyor; T4 ile başla, bellek yetmezse L4/A100 |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## İlk adımlar
1. Model hücresi dolu: `load` kodu klonlar ve ağırlıkları indirir (~6,7 GB: SEG ~0,6 GB + RGv1 ~6,1 GB). Tokenizer ilk çalışmada HF'den gelir (`healx/gpt-2-pubmed-medium`).
2. `exp.preview(model)` ile tek bir çalışmanın raporuna bak: kod hatasız çalışıyor mu, rapor anlamlı mı?
3. Sıfır atış: `report_valmini` (`val_mini_50`) → `report_testmini` (`test_mini_100`).

## Girdi tasarımı

AutoRG-Brain bir seferde tek sekans alır (`T1WI`, `T2WI`, `T2FLAIR`, `DWI`). Her çalışma için FLAIR, T2 ve kontrastsız T1 serilerinden birer tane seçilir (eksenel > koronal > sagital). Her seri için ayrı rapor üretilir ve raporlar birleştirilir. Veride DWI yok. Kontrastlı T1 (`t1w-*-2`) modelin listesinde olmadığı için atlanır.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.

- **Henüz Colab'da çalıştırılmadı** (model hücresi 03.12.2026'da depoya göre yazıldı).
- Depoda kurulum talimatı ve requirements dosyası yok; geliştirme ortamı Python 3.8. Colab'da eksik paket çıkarsa model hücresindeki `!pip install` satırına eklenecek.
- Demo girdisi 155×240×240, 1 mm hacim (BraTS benzeri, büyük olasılıkla kafatası çıkarılmış). Bizim NIfTI'ler ham. Raporlar anlamsızsa kafatası çıkarma eklemek gerekebilir.
- AutoRG çoklu vakada sonuçları girdi sırasıyla döndürmeyebilir. Bu yüzden her seri ayrı çağrılıyor.
