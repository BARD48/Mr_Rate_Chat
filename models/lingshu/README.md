# Lingshu-7B (sıfır atış + LoRA)

| | |
|---|---|
| **Sahip** | Yusuf Demiray |
| **Yol** | 1. yol: 2B kesit, doğrudan soru-cevap, ince ayar |
| **Kaynak** | https://huggingface.co/lingshu-medical-mllm/Lingshu-7B · arXiv:2506.07044 |
| **Erişim** | Açık (MIT); Hugging Face anahtarı gerekmez. Ağırlıklar 16,6 GB |
| **GPU** | Sıfır atış: L4 yeter (tepe bellek ~7 GB). LoRA eğitimi: A100 (40 GB); L4'e sığmadı. Model her ikisinde de 4-bit yüklenir |
| **Notebook** | [`lora_colab.ipynb`](lora_colab.ipynb) |
| **Durum (15.12.2026)** | İki ölçüm de tamam (`test_pilot_50`, 289 soru). Sıfır atış: mikro 0,585 / makro 0,579. **LoRA: mikro 0,713 / makro 0,690** (A100'de eğitildi) |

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

Ölçülen süreler: kesit hazırlığı 46 dakika (L4, 707 çift-seri), model yükleme 1,5 dakika, sıfır atış ölçümü 13 dakika (L4, 289 soru). LoRA eğitimi A100'de 2 saat 38 dakika (172 adım, adım başına ~55 saniye), eğitim sonrası ölçüm 32 dakika. Kesitler hazırken A100 oturumu baştan sona 3,6 saat sürdü (yaklaşık 34 Colab birimi).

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

**Gerçek koşu (15.12.2026, Colab A100, 4-bit):**
- LoRA eğitimi belleğe sığdı: en uzun örnek 4.291 jeton (ortalama 3.435), tek ileri-geri geçişte tepe bellek 21,8 GB (GPU 42 GB). L4'ün 22 GB'ı bu yüzden yetmedi.
- 172 adım, 2 epoch. Eğitim kaybı 2,14'ten 1,0 civarına indi (son kayıt 1,02; Qwen3-VL pilotunda 0,97).
- Eğitim sonrası ölçüm: 289 sorunun hepsi etikete çevrildi (eksik tahmin 0).

**Henüz yapılmadı:**
- Qwen3-VL ile aynı sorularda eşleştirilmiş McNemar testi (iki modelin tahmin dosyaları Drive'da).
- Beş sekanslı girdiyle (`baha/bes-sekans` dalı) tekrar.

## Bilinen sınırlar

- **Eski nesil taban.** Lingshu Qwen2.5-VL üzerine kurulu (kart: Haziran 2025); Qwen3-VL daha yeni. Lingshu geride kalırsa bunun sebebi tıbbi ön eğitim değil taban model olabilir; iki etki bu deneyle ayrılamaz.
- **Beyin MR'ı özel olarak geçmiyor.** Model kartı "MRI" diyor; beyin MR'ı ya da takip karşılaştırması demiyor.
- **Ölçüm test çiftlerinde.** Pilotla karşılaştırılabilmesi için `test_pilot_50` kullanılıyor. Ayarlar pilottan aynen alındığı ve bu örneklemde ayar seçilmediği için protokolün "test'e dokunma" kuralıyla çelişmez; yeni bir ayar denenecekse `val_mini_50` kullanılmalı.
- **Örneklem küçük.** 289 soruda ±5 puanlık farklar tek başına yorumlanmamalı; iki modelin farkı için aynı sorularda eşleştirilmiş McNemar testi yapılmalı.

## Sonuçlar

`test_pilot_50`, 289 soru, 15.12.2026. Girdi: soruya göre seçilen en çok 2 seri × 5 kesit × 2 çalışma, rijit hizalı, 384 px.

| | Mikro | Makro | Doğru |
|---|---:|---:|---:|
| **Lingshu-7B + LoRA** | **0,713** | **0,690** | 206 / 289 |
| Lingshu-7B, sıfır atış | 0,585 | 0,579 | 169 / 289 |
| Qwen3-VL-8B + LoRA (pilot) | 0,727 | 0,689 | 210 / 289 |
| Qwen3-VL-8B, sıfır atış (pilot) | 0,657 | 0,654 | 190 / 289 |
| En sık etiket tabanı | 0,561 | 0,524 | 162 / 289 |

- **Eğitimsizken** Lingshu tabanın biraz üstünde ve genel amaçlı Qwen3-VL'in yaklaşık 7 puan altında.
- **LoRA'dan sonra** fark kapanıyor: mikroda 4 soru geride, makroda aynı. Lingshu eğitimle 37 soru kazandı (Qwen3-VL 20).
- Bu örneklemde tıbbi ön eğitim bir üstünlük sağlamadı: eğitimsizken geride, eğitimden sonra başa baş. 289 soruda birkaç puanlık fark tek başına anlamlı sayılmamalı; eşleştirilmiş test yapılmadı.

### Soru türüne göre

| Soru türü | n | Lingshu sıfır atış | Lingshu LoRA | Qwen3-VL LoRA | Taban |
|---|---:|---:|---:|---:|---:|
| lesion_location | 54 | 0,407 | 0,519 | 0,519 | 0,463 |
| stability | 52 | 0,923 | 1,000 | 1,000 | 1,000 |
| new_finding | 49 | 0,551 | 0,755 | 0,816 | 0,510 |
| interval_change | 39 | 0,513 | 0,641 | 0,667 | 0,282 |
| overall_summary | 29 | 0,552 | 0,655 | 0,586 | 0,517 |
| enhancement_pattern | 17 | 0,294 | 0,588 | 0,647 | 0,471 |
| complication | 15 | 0,933 | 1,000 | 1,000 | 0,867 |
| measurement_change | 12 | 0,667 | 0,583 | 0,667 | 0,500 |
| resolution | 10 | 0,400 | 0,600 | 0,800 | 0,400 |
| surgical_status | 8 | 0,125 | 0,500 | 0,375 | 0,000 |
| treatment_response | 4 | 1,000 | 0,750 | 0,500 | 0,750 |

`stability` ve `complication` türlerinde taban zaten çok yüksek (tek etiket baskın); bu türlerdeki tam puan modelin görüntüyü okuduğunu göstermez.

### Sekansa göre

Sorunun gerektirdiği sekans (`sequence_focus`). Bu örneklemdeki 289 sorunun hepsinde sekans etiketi soruyu yazan modelden geliyor (`sequence_source = writer`); raporda açıkça yazan yok. Ayrıntı: [`results/sekans_kirilimi_test_pilot_50.json`](results/sekans_kirilimi_test_pilot_50.json).

| Gereken sekans | n | Sıfır atış | LoRA | Taban |
|---|---:|---:|---:|---:|
| T1c (kontrastlı T1) | 123 | 0,471 | 0,585 | 0,480 |
| T2 | 78 | 0,590 | 0,744 | 0,615 |
| FLAIR | 52 | 0,808 | 0,846 | 0,635 |
| multiple | 16 | 0,625 | 0,875 | 0,625 |
| SWI | 11 | 0,727 | 0,909 | 0,636 |
| T1pre | 9 | 0,556 | 0,889 | 0,556 |

- **En zayıf grup kontrastlı T1** ve soruların %43'ü bu grupta. Kontrast gerektirmeyen 166 soruda LoRA 0,807 (taban 0,621); 123 T1c sorusunda 0,585 (taban 0,480).
- 123 T1c sorusunun hepsinde modele adı `-N` ile biten bir T1 serisi gösterildi. Bu ek, kontrast için kullanılan **sezgisel** işarettir; serinin gerçekten kontrastlı olduğu doğrulanmadı. T1c'deki düşük başarının bir kısmı buradan geliyor olabilir.
- Sagital serisi olan sorularda (100 soru) LoRA 0,600, yalnız aksiyel serilerle sorulanlarda (130 soru) 0,800. Bu iki grup sekans bakımından da farklı olduğu için fark yalnızca düzleme bağlanamaz.
- Küçük gruplar (SWI 11, T1pre 9 soru) yalnızca yön gösterir.

### Koşular

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| [zeroshot](results/yusuf_demiray_zeroshot_Lingshu-7B_4bit_align1_testpilot/metrics.json) | `test_pilot_50` | Sıfır atış | 2 × 5, hizalı, 2B | 0,579 | 0,585 | 0,561 / 0,524 | %0,0 | L4 / 13 dk | 4-bit |
| [lora](results/yusuf_demiray_lora_Lingshu-7B_4bit_align1_trainhard_train_pilot_150_2ep_lr0.0001_testpilot/metrics.json) | `test_pilot_50` | LoRA, `train_pilot_150`, 2 epoch | 2 × 5, hizalı, 2B | 0,690 | 0,713 | 0,561 / 0,524 | %0,0 | A100 / eğitim 2 sa 38 dk, ölçüm 32 dk | 4-bit, r=16 |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
