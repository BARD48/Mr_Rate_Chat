# Lingshu-7B (sıfır atış + LoRA)

| | |
|---|---|
| **Sahip** | Yusuf Demiray |
| **Yol** | 1. yol: 2B kesit, doğrudan soru-cevap, ince ayar |
| **Kaynak** | https://huggingface.co/lingshu-medical-mllm/Lingshu-7B · arXiv:2506.07044 |
| **Erişim** | Açık (MIT); Hugging Face anahtarı gerekmez. Ağırlıklar 16,6 GB |
| **GPU** | Sıfır atış: L4 yeter (tepe bellek ~7 GB). LoRA eğitimi: A100 (40 GB); L4'e sığmadı. Model her ikisinde de 4-bit yüklenir |
| **Notebook** | [`lora_colab.ipynb`](lora_colab.ipynb) |
| **Durum (15.12.2026)** | Sıfır atış ölçüldü: mikro 0,585 / makro 0,579 (`test_pilot_50`). **LoRA eğitimi henüz yapılmadı**: L4'te belleğe sığmadı, A100 ile denenecek |

## Neden bu model

Lingshu, MRI dahil 12'den fazla görüntüleme türüyle eğitilmiş bir tıbbi görüntü-dil modeli (Qwen2.5-VL tabanlı). Ekipteki referans, genel amaçlı Qwen3-VL-8B ([`models/qwen3vl_lora`](../qwen3vl_lora)). Bu klasör aynı deneyi tıbbi bir modelle tekrarlar ve şu soruya cevap arar:

> Tıbbi ön eğitim, boylamsal beyin MR soru-cevabında genel amaçlı bir modele göre fark yaratıyor mu: eğitimsizken ve LoRA'dan sonra?

Karşılaştırmanın adil olması için notebook, Qwen3-VL pilotunun **aynı çiftlerini ve aynı ayarlarını** kullanır; değişen yalnızca modeldir.

| | Qwen3-VL pilotu | Bu notebook |
|---|---|---|
| Eğitim çiftleri | `train_pilot_150` (694 soru) | aynı |
| Ölçüm çiftleri | `test_pilot_50` (289 soru) | aynı |
| Girdi | 2 seri × 5 kesit × 2 çalışma, rijit hizalı, 384 px | aynı |
| LoRA | r=16, α=32, dropout 0,05; dil modelinin dikkat ve MLP katmanları | aynı |
| Eğitim | 2 epoch, lr 1e-4, toplu boyut 1 × 8 birikim | aynı |
| Tohum | 20261118 | aynı |

**Referans sonuç** (Qwen3-VL-8B, `test_pilot_50`): sıfır atış mikro 0,657 / makro 0,654; LoRA mikro 0,727 / makro 0,689; taban mikro 0,561 / makro 0,524.

## Çalıştırma

1. Colab'da GPU seç: **A100**. (Yalnızca sıfır atış ölçümü için L4 yeter.)
2. [`lora_colab.ipynb`](lora_colab.ipynb) dosyasını baştan sona çalıştır. Sırayla: kesit hazırlığı, sıfır atış ölçümü, LoRA eğitimi, eğitim sonrası ölçüm.
3. Colab koparsa baştan **Run all**: kesitler, tahminler ve eğitim kaldığı yerden devam eder.
4. İki `metrics.json` dosyasını `results/<sahip>_<koşu>/` altına ekle, `python scripts/update_leaderboard.py` çalıştır, PR aç.

Ölçülen süreler (L4): kesit hazırlığı 46 dakika (707 çift-seri), model yükleme 1,5 dakika, sıfır atış ölçümü 13 dakika (289 soru). Eğitim süresi henüz ölçülmedi; Qwen3-VL pilotunda L4'te yaklaşık 3 saatti.

## Sınananlar ve sınanmayanlar

**Sınandı (GPU'suz):**
- Model erişimi açık. Mimariyi transformers 5 tanıyor (yerelde 5.27 ile denendi; Colab'da 14.12.2026'da 5.24 kurulu) ve modelin görüntü konum ayarı (`mrope_section`) eski yapılandırma biçiminden doğru okunuyor.
- 20 kesitlik bir soru modelin kendi işlemcisiyle 4.030 jeton tutuyor (kesit başına ~196); eğitimdeki 6.000 jeton sınırının altında.
- Sohbet biçimi pilotla aynı (`<|im_start|>assistant`), yani kaybın yalnızca cevap kısmında hesaplanması değişmeden çalışıyor.
- Notebook'un model ve LoRA hücreleri, Lingshu'nun mimarisindeki küçük rastgele bir modelle CPU'da uçtan uca çalışıyor: sıfır atış, eğitim, adaptör kaydı, eğitim sonrası ölçüm (`tests/test_notebooks.py`, `MRVQA_TINY_MODELS=1`).
- LoRA yalnızca dil modelinin katmanlarına ekleniyor; görü kodlayıcısı dokunulmadan kalıyor (bu mimaride görü tarafında aynı adlı katmanlar var, notebook bunu denetliyor).

**Gerçek koşu (14-15.12.2026, Colab L4, 4-bit):**
- Kesitler: eğitimde 527 çift-serinin 495'i, testte 180'in 179'u hizalandı; hata yok. 694 eğitim sorusunun 688'i için örnek kuruldu (6 sorunun serisi yok), örnek başına ortalama 16 kesit.
- Sıfır atış: 289 sorunun hepsi cevaplandı ve etikete çevrildi (eksik tahmin 0). Model cevabı çoğunlukla `Label:` yazmadan kısaca veriyor ("Stable.", "Increased."); ortak ayrıştırıcı bunları etikete çeviriyor.
- **LoRA eğitimi L4'e sığmadı.** İlk adımda bellek yetmedi: 18,2 GB kullanılırken 2,4 GB daha istendi (GPU 22 GB). Lingshu'da bir kesit ~211 jeton tutuyor, bir eğitim örneği ~4.200 jeton.

**Henüz doğrulanmadı:**
- LoRA eğitiminin A100'de belleğe sığması ve süresi.
- Eğitim sonrası sonuç.

## Bilinen sınırlar

- **Eski nesil taban.** Lingshu Qwen2.5-VL üzerine kurulu (kart: Haziran 2025); Qwen3-VL daha yeni. Lingshu geride kalırsa bunun sebebi tıbbi ön eğitim değil taban model olabilir; iki etki bu deneyle ayrılamaz.
- **Beyin MR'ı özel olarak geçmiyor.** Model kartı "MRI" diyor; beyin MR'ı ya da takip karşılaştırması demiyor.
- **Ölçüm test çiftlerinde.** Pilotla karşılaştırılabilmesi için `test_pilot_50` kullanılıyor. Ayarlar pilottan aynen alındığı ve bu örneklemde ayar seçilmediği için protokolün "test'e dokunma" kuralıyla çelişmez; yeni bir ayar denenecekse `val_mini_50` kullanılmalı.
- **Örneklem küçük.** 289 soruda ±5 puanlık farklar tek başına yorumlanmamalı; iki modelin farkı için aynı sorularda eşleştirilmiş McNemar testi yapılmalı.

## Sonuçlar

**Sıfır atış (15.12.2026, `test_pilot_50`, 289 soru; `metrics.json` Drive'da, repoya henüz eklenmedi):**

| | Mikro | Makro |
|---|---:|---:|
| Lingshu-7B, sıfır atış | 0,585 | 0,579 |
| Qwen3-VL-8B, sıfır atış (pilot) | 0,657 | 0,654 |
| En sık etiket tabanı | 0,561 | 0,524 |

Lingshu eğitimsizken tabanın biraz üstünde, genel amaçlı Qwen3-VL'in yaklaşık 7 puan altında. 289 soruda birkaç puanlık farklar tek başına anlamlı sayılmamalı; iki modelin farkı için eşleştirilmiş test yapılmadı.

| Soru türü | n | Lingshu | Taban |
|---|---:|---:|---:|
| lesion_location | 54 | 0,407 | 0,463 |
| stability | 52 | 0,923 | 1,000 |
| new_finding | 49 | 0,551 | 0,510 |
| interval_change | 39 | 0,513 | 0,282 |
| overall_summary | 29 | 0,552 | 0,517 |
| enhancement_pattern | 17 | 0,294 | 0,471 |
| complication | 15 | 0,933 | 0,867 |
| measurement_change | 12 | 0,667 | 0,500 |
| resolution | 10 | 0,400 | 0,400 |
| surgical_status | 8 | 0,125 | 0,000 |
| treatment_response | 4 | 1,000 | 0,750 |

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
