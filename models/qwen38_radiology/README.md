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
| | | | | | | | | | |

## Notlar

- **Yerel sınama (10.12.2026):** Model hücresi, gerçek yapılandırmanın küçültülmüş ve rastgele ağırlıklı bir kopyası ve Medico ile aynı ad biçiminde sahte bir adaptörle sentetik veride uçtan uca çalıştırıldı (bf16 ve 4-bit). Adaptörün bütün katmanları yüklendi; adaptör açık ve kapalıyken çıktılar farklı; iki koşu ayrı kaydedildi. Gerçek 27B model henüz çalıştırılmadı.
