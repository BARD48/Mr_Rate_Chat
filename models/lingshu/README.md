# Lingshu-7B (sıfır atış + LoRA)

| | |
|---|---|
| **Sahip** | Yusuf Demiray |
| **Yol** | 1. yol: 2B kesit, doğrudan soru-cevap, ince ayar |
| **Kaynak** | https://huggingface.co/lingshu-medical-mllm/Lingshu-7B · arXiv:2506.07044 |
| **Erişim** | Açık (MIT); Hugging Face anahtarı gerekmez. Ağırlıklar 16,6 GB |
| **GPU** | L4 (24 GB): 4-bit. A100 (40 GB): bf16. T4 (16 GB): sıfır atış için yeter, LoRA eğitimi sığmayabilir |
| **Notebook** | [`lora_colab.ipynb`](lora_colab.ipynb) |
| **Durum (14.12.2026)** | Notebook hazır. **Colab'da gerçek modelle henüz çalıştırılmadı**; sonuç yok |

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

1. Colab'da GPU seç: L4 ya da A100.
2. [`lora_colab.ipynb`](lora_colab.ipynb) dosyasını baştan sona çalıştır. Sırayla: kesit hazırlığı, sıfır atış ölçümü, LoRA eğitimi, eğitim sonrası ölçüm.
3. Colab koparsa baştan **Run all**: kesitler, tahminler ve eğitim kaldığı yerden devam eder.
4. İki `metrics.json` dosyasını `results/<sahip>_<koşu>/` altına ekle, `python scripts/update_leaderboard.py` çalıştır, PR aç.

Qwen3-VL pilotu aynı boyuttaki modelle L4'te yaklaşık 3 saat eğitim ve 45 dakika ölçüm sürdü; Lingshu için süre ölçülmedi.

## Sınananlar ve sınanmayanlar

**Sınandı (GPU'suz):**
- Model erişimi açık. Mimariyi transformers 5 tanıyor (yerelde 5.27 ile denendi; Colab'da 14.12.2026'da 5.24 kurulu) ve modelin görüntü konum ayarı (`mrope_section`) eski yapılandırma biçiminden doğru okunuyor.
- 20 kesitlik bir soru modelin kendi işlemcisiyle 4.030 jeton tutuyor (kesit başına ~196); eğitimdeki 6.000 jeton sınırının altında.
- Sohbet biçimi pilotla aynı (`<|im_start|>assistant`), yani kaybın yalnızca cevap kısmında hesaplanması değişmeden çalışıyor.
- Notebook'un model ve LoRA hücreleri, Lingshu'nun mimarisindeki küçük rastgele bir modelle CPU'da uçtan uca çalışıyor: sıfır atış, eğitim, adaptör kaydı, eğitim sonrası ölçüm (`tests/test_notebooks.py`, `MRVQA_TINY_MODELS=1`).
- LoRA yalnızca dil modelinin katmanlarına ekleniyor; görü kodlayıcısı dokunulmadan kalıyor (bu mimaride görü tarafında aynı adlı katmanlar var, notebook bunu denetliyor).

**Colab'da ilk çalıştırmada doğrulanacak:**
- Gerçek ağırlıkların 4-bit yüklenmesi ve L4'te bellek kullanımı.
- Eğitim ve ölçüm süresi.
- Modelin cevabı `Label: <etiket>` ile başlatıp başlatmadığı (ayrıştırılamayan cevap oranı).

## Bilinen sınırlar

- **Eski nesil taban.** Lingshu Qwen2.5-VL üzerine kurulu (kart: Haziran 2025); Qwen3-VL daha yeni. Lingshu geride kalırsa bunun sebebi tıbbi ön eğitim değil taban model olabilir; iki etki bu deneyle ayrılamaz.
- **Beyin MR'ı özel olarak geçmiyor.** Model kartı "MRI" diyor; beyin MR'ı ya da takip karşılaştırması demiyor.
- **Ölçüm test çiftlerinde.** Pilotla karşılaştırılabilmesi için `test_pilot_50` kullanılıyor. Ayarlar pilottan aynen alındığı ve bu örneklemde ayar seçilmediği için protokolün "test'e dokunma" kuralıyla çelişmez; yeni bir ayar denenecekse `val_mini_50` kullanılmalı.
- **Örneklem küçük.** 289 soruda ±5 puanlık farklar tek başına yorumlanmamalı; iki modelin farkı için aynı sorularda eşleştirilmiş McNemar testi yapılmalı.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

Modele özgü gözlemler, sorunlar, erişim durumu.
