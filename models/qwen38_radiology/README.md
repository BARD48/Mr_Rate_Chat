# Qwen3.8-27B + radyoloji LoRA'sı (Medico)

| | |
|---|---|
| **Sahip** | İbrahim |
| **Yol** | 1. yol: 2B kesit, doğrudan soru-cevap |
| **Kaynak** | Temel model: https://huggingface.co/Qwen/Qwen3.8-27B (görüntü-dil, Apache-2.0, kapısız) · adaptör: https://huggingface.co/Medico/Qwen3.8-27B-Radiology-Impression (LoRA, Apache-2.0, kapısız) |
| **GPU (tahmini)** | 4-bit ~20 GB: **L4 (24 GB) ya da A100**. Ücretsiz T4 (16 GB) ve 12 GB yerel kart yetmez. İlk açılışta ~56 GB indirme |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |

## Model hakkında

- **Temel model** Qwen3.8-27B bir görüntü-dil modeli. Dil modelinin 64 katmanından 16'sı tam dikkat, kalanı doğrusal dikkat (Gated DeltaNet). Hızlı çekirdekler yoksa doğrusal dikkat yavaş yoldan çalışır; Colab'da transformers bu çekirdeği Hub'dan kendisi indirir.
- **Medico adaptörü** (r=16, alpha=16) yalnızca metinle eğitildi: 659 bin radyoloji raporunda bulgulardan sonuç (impression) yazmak için (BT, MR, akciğer grafisi, ultrason). Görüntü kodlayıcıya dokunmuyor, boylamsal karşılaştırma için eğitilmedi. Model kartında değerlendirme sonucu yok.
- **Ad uyumsuzluğu:** Adaptörün ağırlık adları metin modeline göre (`model.layers.N`); görüntü-dil modelinde aynı katmanlar `model.language_model.layers.N` altında. Model kartındaki yükleme kodu bu modelde adaptörü sessizce yüklemez. Model hücresi adları çevirir ve 256 LoRA katmanının hepsi yüklenmezse durur.
- **Düşünme modu:** Qwen3.8 varsayılanda cevaptan önce `<think>` metni yazar. `enable_thinking=False` ile kapatıldı.

## İlk adımlar

1. Colab'da **L4 ya da A100** seç, `starter.ipynb`'yi aç.
2. `exp.preview(model)`: cevap `Label:` ile başlıyor mu, görüntüler doğru mu? Soru başına süreyi not et.
3. Sıfır atış `val_mini_50`, iki koşu aynı oturumda: `lora_valmini` (adaptör açık, 6. bölüm) ve `base_valmini` (adaptör kapalı, 7. bölüm). Radyoloji adaptörünün katkısı bu karşılaştırmadan görülür.
4. Val'de daha iyi olan ayarla `test_mini_100`, bir kez.
5. İnce ayar (sonra): yalnızca **train** çiftleriyle. 350 raporluk yapılandırılmış bulgu seti val/test raporlarından üretildiği için eğitimde kullanılamaz.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| [ibrahim_lora_valmini](results/ibrahim_lora_valmini/metrics.json) | val_mini_50 (294 soru) | sıfır atış, Medico adaptörü açık | 2 seri × 5 kesit, hizalı (önceki → güncel, rijit), 2B, 384 px; 4-bit, `enable_thinking=False` | 0,632 | 0,656 | 0,554 / 0,535 | %0,7 (2 soru: serisi olmayan çift) | Colab L4 24 GB; ~70 dk (~14 sn/soru) | Tabanın üstünde ama adaptörsüz koşunun altında. stability, new_finding, overall_summary ve complication türlerinde neredeyse hep çoğunluk cevabı ("stable"/"no"), doğruluk tabana eşit. Kazanç interval_change (0,63; taban 0,19) ve enhancement_pattern'den (0,64; taban 0,44) |
| [ibrahim_base_valmini](results/ibrahim_base_valmini/metrics.json) | val_mini_50 (294 soru) | sıfır atış, adaptör kapalı (aynı yüklü model) | aynı | 0,668 | 0,673 | 0,554 / 0,535 | %0,7 (aynı 2 soru) | Colab L4 24 GB; ~65 dk (~13 sn/soru) | Val'de en iyisi. Adaptörlü koşuyla 294 sorunun yalnızca 21'inde farklı cevap; fark surgical_status (0,47 / 0,35), resolution (0,46 / 0,31) ve treatment_response'tan (0,50 / 0,38) |
| [ibrahim_noimg_valmini](results/ibrahim_noimg_valmini/metrics.json) | val_mini_50 (294 soru) | sıfır atış, adaptör kapalı, **görüntüsüz** (aynı sistem istemi ve soru, görüntü yok) | görüntü yok (serisi olmayan çift yine atlandı, soru kümesi aynı) | 0,618 | 0,612 | 0,554 / 0,535 | %0,7 (aynı 2 soru) | Colab L4; indirme dahil ~25 dk | Görüntülü koşudan anlamlı düşük (mikro 0,612 / 0,673; kesin McNemar p = 0,027; yalnız görüntülü doğru 39, yalnız görüntüsüz doğru 21). En büyük düşüş lesion_location'da (0,32 / 0,56): görüntüsüz model 50 sorunun 44'üne "right" diyor |
| [ibrahim_base_testmini](results/ibrahim_base_testmini/metrics.json) | test_mini_100 (617 soru) | sıfır atış, adaptör kapalı (val'de seçilen son ayar; test bir kez) | aynı | 0,607 | 0,655 | 0,540 / 0,520 | %0,3 (2 soru: serisi olmayan çiftler) | Colab L4 24 GB; kesit hazırlığı 30 dk, tahmin ~2,3 sa (~13 sn/soru) | Tabanın üstünde, mikro val ile aynı düzeyde (0,655 / 0,673). Tabana göre en büyük kazanç surgical_status (0,42; taban 0), interval_change (0,59 / 0,27), overall_summary (0,67 / 0,44) ve lesion_location'da (0,66 / 0,46). Tabanın altında kalanlar: treatment_response 0,25 (taban 0,69), stability 0,93 (0,99), new_finding 0,63 (0,66) |
| [ibrahim_base_testpilot](results/ibrahim_base_testpilot/metrics.json) | test_pilot_50 (289 soru) | sıfır atış, adaptör kapalı (aynı son ayar; Qwen3-VL ve MedGemma 2 ile aynı örneklemde karşılaştırma için) | aynı | 0,585 | 0,654 | 0,561 / 0,524 | %0 | Colab L4; kesit hazırlığı 12 dk, tahmin ~65 dk | Aynı örneklemde Qwen3-VL-8B sıfır atış mikro 0,657, LoRA'lı 0,727 ([qwen3vl_lora](../qwen3vl_lora/README.md)). Tabana göre kazanç interval_change (0,62 / 0,28), surgical_status (0,63 / 0), lesion_location (0,54 / 0,46). treatment_response 0/4 |

## Notlar

- **Yerel sınama (10.12.2026):** Model hücresi, gerçek yapılandırmanın küçültülmüş ve rastgele ağırlıklı bir kopyası ve Medico ile aynı ad biçiminde sahte bir adaptörle sentetik veride uçtan uca çalıştırıldı (bf16 ve 4-bit). Adaptörün bütün katmanları yüklendi; adaptör açık ve kapalıyken çıktılar farklı; iki koşu ayrı kaydedildi. Gerçek 27B model henüz çalıştırılmadı.
- **Colab, L4 (11.12.2026):** Gerçek modelde adaptörün bütün katmanları yüklendi (512 tensör, 256 LoRA katmanı, eksik 0, fazla 0). Cevaplar `Label: ...` ile başlıyor, ardından tek cümlelik bir gerekçe geliyor; `<think>` yok. İlk açılışta indirme ve yükleme ~7,5 dk sürdü.
- **Val karşılaştırması:** Radyoloji adaptörü val'de katkı sağlamadı, tersine biraz düşürdü (makro 0,632'ye karşı 0,668). Adaptör yalnızca metinle, bulgulardan sonuç yazmak için eğitildi; kesitlere bakıp soru cevaplamaya yardımı görünmüyor. Test için val'deki en iyi ayar **adaptör kapalı** (`base_testmini`).
- **Test (11.12.2026):** Adaptör kapalı ayarla bir kez koşuldu; makro 0,607, mikro 0,655 (taban 0,520 / 0,540). Ayar val'dekiyle aynı.
- **McNemar (val, kesin binom testi, aynı 294 soru):** adaptörlü / adaptörsüz p = 0,30 (yalnız adaptörlü doğru 5, yalnız adaptörsüz doğru 10): fark anlamlı değil. Görüntülü / görüntüsüz p = 0,027: model görüntüyü kullanıyor, en çok lezyonun yerinde.
- **test_pilot_50 (11.12.2026):** Diğer modellerle aynı örneklemde karşılaştırmak için son ayar (adaptör kapalı) bu örneklemde de bir kez koşuldu; ayar değişmedi.
