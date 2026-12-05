# AutoRG-Brain

| | |
|---|---|
| **Sahip** | İbrahim |
| **Yol** | 2. yol: 3B, sekans başına bölgesel rapor → ortak cevaplayıcı |
| **Kaynak** | https://github.com/ljy19970415/AutoRG-Brain · ağırlıklar: https://huggingface.co/JiayuLei/AutoRG_Brain (MIT, kapısız) |
| **GPU** | AutoRG tepe ~5 GB (1 mm girdiyle); cevaplayıcı Qwen3-8B 4-bit ~7 GB. 12 GB kart yetiyor, T4 da yetmeli |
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
| [ibrahim_report_valmini](results/ibrahim_report_valmini/metrics.json) | val_mini_50 (294 soru) | sıfır atış (RGv1 + SEG, `region_segtool`) | Çalışma başına FLAIR + T2 + kontrastsız T1, birer seri; 1 mm izotrop, 3B, hizalama yok, kafatası çıkarma yok. Cevaplayıcı Qwen3-8B 4-bit | 0,459 | 0,459 | 0,554 / 0,535 | %0 | RTX 5070 Ti 12 GB; raporlar 193 dk, cevaplama 73 dk | Tabanın altında. Zayıf: overall_summary 0,14 (21 "stable" sorusunun çoğuna mixed/progression), surgical_status 0,24, lesion_location 0,44 (31 "left" sorusunun 25'ine "right"). Anormallik maskesi lezyona oturmuyor, beyne dağılıyor (bkz. Notlar) |
| [ibrahim_report_testmini](results/ibrahim_report_testmini/metrics.json) | test_mini_100 (617 soru) | sıfır atış, val ile aynı ayar (son ayar; test bir kez) | aynı | 0,396 | 0,441 | 0,540 / 0,520 | %0 | RTX 5070 Ti 12 GB; raporlar 351 dk, cevaplama ~3,5 sa (kesintiler yüzünden 3 parça; kayıtlı cevaplar korundu, ayar aynı) | Tabanın altında, val ile tutarlı. En zayıf: treatment_response 0,06, surgical_status 0,09, overall_summary 0,15. En iyi: complication 0,69, new_finding 0,63, stability 0,61 |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.

- **Yerelde çalıştırıldı (04.12.2026):** Windows 11, RTX 5070 Ti Laptop (12 GB), Python 3.12, torch 2.11 + CUDA 12.8, transformers 5, NumPy 2. Colab'da henüz denenmedi.
- Depoda kurulum talimatı ve requirements dosyası yok (geliştirme ortamı Python 3.8). Gereken paketler model hücresindeki `!pip install` satırlarında. Yeni kütüphanelerle çalışması için gereken yamalar `_autorg_compat` içinde.
- **Hız:** Model planları 1 mm izotrop. Bizim seriler 0,5 mm ya da 4–5 mm kalın kesitli. Yeniden örneklemeyi AutoRG'ye bırakınca bir çalışma (3 seri) ~15 dk sürüyordu; girdiyi önce 1 mm'ye örnekleyince (`resample_mm=1.0`) ~2 dk. GPU tepe ~5 GB.
- İlk gerçek raporlar anlamlı görünüyor (ör. "The bilateral frontal and parietal lobes show high signal intensity on FLAIR images…"). Kafatası çıkarma şimdilik yok. Küresel cümlelerde bazen tekrara düşme oluyor.
- AutoRG çoklu vakada sonuçları girdi sırasıyla döndürmeyebilir. Bu yüzden her seri ayrı çağrılıyor.
- **Sıfır atış val analizi (04.12.2026):** Taraf yanlışlığının nedeni görüntü yönü değil. AutoRG'nin anatomi bölütlemesi (Hammers etiketleri) sol ve sağ bölgeleri fiziksel olarak doğru tarafa koyuyor. Rapordaki taraf, anormallik maskesinin örtüştüğü anatomik bölgeden geliyor. Sorun şu: anormallik maskesi lezyonu bulmuyor, beyne dağılıyor. Örneğin sol beyincikte metastazı olan bir çalışmada maskenin %61'i sağda kalıyor ve rapor "right temporal lobe" diyor. Olası neden: bölütleme modeli kafatası çıkarılmış verilerle (BraTS, ISLES, WMH) eğitildi, bizim girdilerde kafatası duruyor.
- **Kafatası çıkarma denemesi (val, 8 çalışma, gerçek tarafı bilinen lesion_location soruları):** AutoRG'nin kendi anatomi maskesi beyin maskesi olarak kullanıldı (doldur + 3 mm genişlet, görüntüye uygula, raporu yeniden üret). Anormallik maskesinin çoğunluk tarafı gerçek tarafla karşılaştırıldı. Kafatası çıkarmadan: 3 doğru, 2 yanlış, 3 karışık. Kafatası çıkararak: 3 doğru, 3 yanlış, 2 karışık. Belirgin kazanç yok ve AutoRG süresi iki katına çıkıyor. Bu yüzden sıfır atış ayarı son ayar olarak kaldı. Rapor metinleri iki ayarda da bazen olmayan sekanslardan (ADC, kontrast sonrası) söz ediyor. HD-BET ile kafatası çıkarma denenmedi.
- **Yerel cevaplama:** transformers 5, `kernels` paketi kuruluysa HF Hub çekirdeklerini (liger) varsayılan olarak açıyor. Bu çekirdekler triton istiyor, triton da Windows'ta yok. Yerelde `USE_HUB_KERNELS=NO` gerekiyor; Colab'da sorun olmaz. 12 GB kartta 4-bit Qwen3-8B soru başına ~15 sn sürüyor (cevap gerekçeyle birlikte ~60 token).
