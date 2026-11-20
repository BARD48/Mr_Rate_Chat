# Qwen3-VL-8B + LoRA (referans pilot)

| | |
|---|---|
| **Sahip** | Baha |
| **Yol** | 1. yol: 2B kesit, ince ayar |
| **Kaynak** | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| **GPU (tahmini)** | A100: 8B bf16; L4: 8B 4-bit; T4: 4B 4-bit (otomatik) |
| **Notebook** | [`pilot_colab.ipynb`](pilot_colab.ipynb) |

## İlk adımlar
1. `pilot_colab.ipynb`: 150 train / 50 test çiftiyle sıfır atış + LoRA, checkpoint ve devam. Ortak kodu (`mrvqa`) kullanır; model ve LoRA kısmı `QwenVL` sınıfı ve eğitim hücresi.
2. Pilot çiftleri `samples/train_pilot_150` ve `samples/test_pilot_50` dosyalarından okur; sonuçlar `mrvqa_runs/qwen3vl_lora/` altında `metrics.json` olarak yazılır.
3. Sonraki adım: `EVAL_SAMPLE='test_mini_100'` ile diğer modellerle aynı örneklemde ölçmek; `IMAGE['align']=False` ile hizalama katkısını ölçmek.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| [baha_zeroshot_testpilot](results/baha_zeroshot_testpilot/metrics.json) | test_pilot_50 (289 soru) | sıfır atış | 2 seri × 5 kesit × 2 çalışma, rijit hizalı, 2B, 384 px | 0,654 | 0,657 | 0,561 / 0,524 | %0 | L4, 8B 4-bit, ~30 dk | Tabanı geçti; zayıf: lesion_location (0,43), surgical_status (0,13) |
| [baha_lora150_testpilot](results/baha_lora150_testpilot/metrics.json) | test_pilot_50 (289 soru) | LoRA r=16 (train_pilot_150: 694 soru, 2 epoch, 172 adım, lr 1e-4) | aynı | 0,689 | 0,727 | 0,561 / 0,524 | %0 | L4, 8B 4-bit; eğitim ~3 sa, ölçüm ~45 dk | Sıfır atışa göre +7 puan (eşleştirilmiş McNemar p = 0,029: 48 soru düzeldi, 28 bozuldu). new_finding 0,61→0,82, enhancement 0,47→0,65; lesion_location 0,52: hataların 22/26'sı sağ↔sol karışması |

## Notlar

- **Pilot raporu:** [Qwen3-VL_pilot_sonuc_raporu.pdf](Qwen3-VL_pilot_sonuc_raporu.pdf): deney düzeni, soru türüne ve sekansa göre sonuçlar, eğitim kaybı, hata analizi ve sonraki adımlar.
- **Pilot (19.11.2026):** LoRA, sıfır atışa göre anlamlı iyileşme verdi (mikro 0,657 → 0,727, makro 0,654 → 0,689; taban 0,561 / 0,524). Örneklem küçük (289 soru, ±5 puan); tür bazındaki farklar tek başına yorumlanmamalı.
- **Sağ/sol sorunu:** `lesion_location` sorularında model tabana yakın (0,52 / 0,46) ve hataların çoğu taraf karışması. Görüntüler radyolojik düzende (hastanın sağı görüntünün solunda) ve istemde bu yazıyor; yine de model tarafı görüntüden okuyamıyor gibi. Denenecekler: kesitlere köşe işareti (R/L) basmak, yatay çevirme + etiket değiştirme ile veri artırma, aynı soruları aynalanmış görüntüyle sorup cevabın değişip değişmediğine bakmak.
- **Görüntüye bakıyor mu:** aynı soruları görüntüsüz sormak (yalnızca metin) henüz yapılmadı; modelin sorudaki ipuçlarından ne kadar tahmin ettiğini gösterir.

Modele özgü gözlemler, sorunlar, erişim durumu.
