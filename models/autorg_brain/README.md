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

- **Yerelde çalıştırıldı (04.12.2026):** Windows 11, RTX 5070 Ti Laptop (12 GB), Python 3.12, torch 2.11 + CUDA 12.8, transformers 5, NumPy 2. Colab'da henüz denenmedi.
- Depoda kurulum talimatı ve requirements dosyası yok (geliştirme ortamı Python 3.8). Gereken paketler model hücresindeki `!pip install` satırlarında. Yeni kütüphanelerle çalışması için gereken yamalar `_autorg_compat` içinde.
- **Hız:** Model planları 1 mm izotrop. Bizim seriler 0,5 mm ya da 4–5 mm kalın kesitli. Yeniden örneklemeyi AutoRG'ye bırakınca bir çalışma (3 seri) ~15 dk sürüyordu; girdiyi önce 1 mm'ye örnekleyince (`resample_mm=1.0`) ~2 dk. GPU tepe ~5 GB.
- İlk gerçek raporlar anlamlı görünüyor (ör. "The bilateral frontal and parietal lobes show high signal intensity on FLAIR images…"). Kafatası çıkarma şimdilik yok. Küresel cümlelerde bazen tekrara düşme oluyor.
- AutoRG çoklu vakada sonuçları girdi sırasıyla döndürmeyebilir. Bu yüzden her seri ayrı çağrılıyor.
