# Model Planı ve Dağıtım

Amaç: boylamsal beyin MR soru-cevabında **en sık etiket tabanını açıkça geçen** ve iki çekim arasındaki değişimi gerçekten görüntüden çıkaran bir model geliştirmek. Literatür raporundaki ([literatur/Longitudinal_MRI_LLM_Akademik_Model_Inceleme_2026.pdf](literatur/Longitudinal_MRI_LLM_Akademik_Model_Inceleme_2026.pdf)) modelleri aynı veri, aynı örneklem ve aynı ölçüyle karşılaştırıyoruz.

## 1. Kural: bir model, bir kişi

- **Tek sahip:** Her modelin bir sahibi olur; aynı modeli iki kişi almaz.
- **Önce yaz, sonra başla:** Boşta bir modeli almak için önce aşağıdaki tabloya adını yaz ve PR aç (ya da tabloyu güncelleyen bir commit at), sonra başla.
- **Model değiştirme:** Önce tablodaki adını sil, sonra yenisini al.
- **Varyantlar aynı klasörde:** Aynı modelin varyantları (ör. 4B ve 27B, zero-shot ve LoRA) aynı klasörde, aynı sahipte kalır.
- **Klasör adı = model:** Model klasörü modelin adıyla açılır (`models/<model>/`). Sahip, klasördeki `README.md` ile sonuç klasörlerinin adında (`results/<sahip>_<koşu>/`) yazar.

## 2. Dağıtım (öneri: değiştirmek için tabloyu güncelle)

| Model | Klasör | Yol | Sahip | Durum |
|---|---|---|---|---|
| Qwen3-VL-8B + LoRA (referans pilot) | [`models/qwen3vl_lora`](../models/qwen3vl_lora) | 1. yol, 2B kesit, ince ayar | **Baha** | Pilot notebook hazır, test edildi |
| MedGemma 1.5 4B | [`models/medgemma_1_5`](../models/medgemma_1_5) | 1. yol, 2B kesit | **Muhammed** | Starter hazır (model hücresi dolu) |
| MedGemma 2 E4B + Qwen3-VL-8B (sıfır atış + LoRA) | [`models/medgemma2`](../models/medgemma2) | 1. yol, 2B kesit, ince ayar | **Muhammed** | Colab defterleri ve raporları hazır |
| NeuroVFM-LLM | [`models/neurovfm_llm`](../models/neurovfm_llm) | 2. yol, 3B, çalışma başına bulgu | **Murat** | Starter hazır (model API'si doğrulanmalı) |
| AutoRG-Brain | [`models/autorg_brain`](../models/autorg_brain) | 2. yol, çok sekanslı 3B, bölgesel rapor | **İbrahim** | Sıfır atış bitti (val + test, tabanın altında) |
| BrainDiff | [`models/braindiff`](../models/braindiff) | 2. yol, çift için değişim raporu | **Yusuf Demiray** | Starter hazır (checkpoint erişimi doğrulanmalı) |
| Lingshu-7B (sıfır atış + LoRA) | [`models/lingshu`](../models/lingshu) | 1. yol, 2B kesit, ince ayar | **Yusuf Demiray** | Çalıştırıldı (15.12.2026, Qwen3-VL pilotuyla aynı çiftler ve ayarlar). `test_pilot_50`: sıfır atış mikro 0,585 / makro 0,579; LoRA mikro 0,713 / makro 0,690 |
| Qwen3.8-27B + radyoloji LoRA'sı (Medico) | [`models/qwen38_radiology`](../models/qwen38_radiology) | 1. yol, 2B kesit | **İbrahim** | Sıfır atış bitti (val + test, adaptör kapalı; tabanın üstünde) |
| M3D-LaMed | [`models/m3d_lamed`](../models/m3d_lamed) | 1. yol, 3B hacim | boşta | Starter hazır (model hücresi doldurulacak) |
| PIRTA | [`models/pirta`](../models/pirta) | 2. yol, retrieval destekli rapor | boşta | Starter hazır (model hücresi doldurulacak) |
| Brainfound | [`models/brainfound`](../models/brainfound) | 2. yol | boşta | Starter hazır (erişim doğrulanmalı) |
| BTReport | [`models/btreport`](../models/btreport) | 3. yol, tümör maskesi + ölçüm | boşta | Starter hazır (maske üretimi gerekli) |

Listede olmayan bir modeli denemek için: `models/_sablon/` klasörünü kopyala, tabloya satır ekle.

## 3. Üç yol

| Yol | Nasıl çalışır | Modeller | Ortak parçalar |
|---|---|---|---|
| **1. yol: doğrudan soru-cevap** | Model önceki + güncel görüntüleri ve soruyu görür, `Label: <etiket>` ile cevaplar | Qwen3-VL, MedGemma, M3D-LaMed | `VQAModel.predict`; görüntüler `ctx.prep.views` (kesit) ya da `ctx.prep.export_pair_volumes` (hacim), istem `ctx.prompts.chat` |
| **2. yol: rapor → cevap** | Model her çalışma için bulgu (ya da çift için değişim raporu) yazar; **ortak metin cevaplayıcı** (`mrvqa.answerer.TextAnswerer`, Qwen3-8B) bu metinlerden soruyu cevaplar | NeuroVFM-LLM, AutoRG-Brain, BrainDiff, PIRTA, Brainfound | `StudyReportModel.generate_study_report` ya da `PairReportModel.generate_pair_report`; girdi `ctx.prep.export_study` / `export_pair_volumes`; cevap `PromptBuilder.report_answer` + `TextAnswerer` |
| **3. yol: ölçüm → rapor → cevap** | Segmentasyon + ölçüm (hacim, çap) → yapılandırılmış kanıt → rapor → cevap | BTReport | `MeasurementModel.measure` + `describe`; tümör segmentasyonu ayrıca gerekir |

2. yolda bütün modeller **aynı cevaplayıcıyı** kullanır; böylece fark cevaplayıcıdan değil rapor üreten modelden gelir. 2. yol modelleri soruyu görmeden rapor yazdığı için soru-cevapta dezavantajlıdır. Bu beklenen bir sonuç ve tezde tartışılacak bir karşılaştırma.

## 4. Modeller hakkında bilinenler

Kaynak: literatür raporu (18.11.2026). Erişim koşulları değişebilir; başlamadan önce resmî depoyu kontrol et.

| Model | Kaynak | Erişim | Not |
|---|---|---|---|
| MedGemma 1.5 4B | https://huggingface.co/google/medgemma-1.5-4b-it | Kapılı (HF koşulları + `HF_TOKEN`) | 2B/3B tıbbi görüntü + metin; 4B, T4'te bile çalışır. Kesitler ayrı görüntüler olarak verilir. |
| NeuroVFM-LLM | https://huggingface.co/mlinslab/neurovfm-llm · https://github.com/MLNeurosurg/neurovfm | Koşullu ağırlıklar | 3B ViT + Qwen3-14B; tek çalışmadan bulgu üretir. 270 bin+ MR/CT ile eğitilmiş. Büyük; A100 önerilir. |
| AutoRG-Brain | https://github.com/ljy19970415/AutoRG-Brain | Kod/model bağlantıları depoda | Anomali segmentasyonu + bölgesel/global rapor; IEEE JBHI 2026 |
| BrainDiff | https://github.com/jhuldr/BrainDiff · arXiv:2609.00593 | Kod açık; checkpoint indirilebilirliği doğrulanmalı | Doğrudan boylamsal (interval-change) rapor; araştırma sorumuza en yakın. NeuroVFM temel ağırlıklarına bağlı. |
| M3D-LaMed | https://github.com/BAAI-DCAI/M3D | Açık | Genel 3B tıbbi VLM; beyin MR'ına aktarımı doğrulanmalı |
| PIRTA | https://github.com/jhlee0619/PIRTA | Kod açık | Retrieval destekli 3B beyin MR raporu (MICCAI 2026). Retrieval havuzu yalnızca train olmalı. |
| Brainfound | https://doi.org/10.1016/j.patter.2026.101538 | Doğrulanmalı | Beyin CT/MR çok görevli temel model |
| BTReport | https://github.com/KurtLabUW/BTReport | Açık | BraTS biçimi NIfTI + tümör maskesi bekler; yalnızca tümörlü çiftler |
| Qwen3-VL | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct | Açık | Genel VLM; LoRA ile ince ayar referansımız |
| Lingshu-7B | https://huggingface.co/lingshu-medical-mllm/Lingshu-7B · arXiv:2506.07044 | Açık (MIT) | Tıbbi VLM (MRI dahil 12'den fazla görüntüleme türü), Qwen2.5-VL tabanlı. Genel amaçlı Qwen3-VL ile aynı çiftlerde karşılaştırma: tıbbi ön eğitim fark yaratıyor mu? Kartında beyin MR'ı ya da takip karşılaştırması özel olarak geçmiyor. |
| Qwen3.8-27B + Medico LoRA | https://huggingface.co/Medico/Qwen3.8-27B-Radiology-Impression | Açık (Apache-2.0) | Temel model görüntü-dil; adaptör yalnızca metinle (bulgu → sonuç) eğitildi, değerlendirme sonucu yayımlanmadı. 27B: 4-bit ~20 GB |

## 5. Aşamalar

| Aşama | Ne | Örneklem | Çıktı |
|---|---|---|---|
| 0. Hazırlık | Drive erişimi, `notebooks/00_ortak_hazirlik.ipynb` ile kesit/hacim önbelleği | `val_mini_50`, `test_mini_100` | Önbellek hazır |
| 1. Çalışıyor mu? | Modeli kur, 5–10 soruda elle kontrol et (cevap `Label:` ile başlıyor mu, görüntüler doğru mu) | `val_mini_50` | Notebook çalışıyor |
| 2. Sıfır atış | Eğitimsiz ölçüm, istem ayarı yalnızca val'de | `val_mini_50` → `test_mini_100` | İlk `metrics.json` |
| 3. İnce ayar | Mümkünse LoRA (yalnızca train çiftleriyle) | train: `train_pilot_150` ya da daha büyük; ölçüm: `val_mini_50` | Adaptör (Drive), `metrics.json` |
| 4. Son ölçüm | En iyi ayar, test setinde bir kez | test (tamamı) ya da `test_mini_100` | Sonuç tablosu |
| 5. Analiz | Hizalama açık/kapalı, kesit sayısı, soru türü ve hata türü analizi | aynı örneklem | Tez bölümü |

Hata analizinde ayrı raporlanacak durumlar (literatür raporu 6.4'ten setimize uyarlandı):

| Durum | Setteki karşılığı |
|---|---|
| Yeni küçük lezyon | `new_finding` = yes |
| Stabil lezyon | `stability`, `interval_change` = unchanged |
| Büyüme / küçülme | `interval_change`, `measurement_change` |
| Postoperatif değişiklik | `surgical_status` |
| Farklı sekans protokolü | `sequence_focus` |
| Kötü hizalama | hizalama QC'si geçmeyen çift-seriler (`mrvqa_cache/align_log.jsonl`) |
| Eksik seri | `prep.views(r)` boş olan sorular |
| Çeldirici | `distractor` = true |
