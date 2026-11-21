# Değişiklik Günlüğü

Ortak koddaki (`mrvqa`) ve repo düzenindeki önemli değişiklikler. Biçim: [Keep a Changelog](https://keepachangelog.com/tr-TR/1.1.0/); sürüm numarası `mrvqa.__version__`.

## [Yayımlanmamış]

### Eklendi

- **Beş sekans modu** (`ExperimentConfig(series_mode='five')`): her soruda kontrastsız T1, kontrastlı T1, T2, FLAIR ve SWI birlikte verilir; eksik sekans istemde belirtilir. `mrvqa.five_sequence_budget(gpu_gb)` GPU belleğine göre kesit sayısı önerir (T4 2, L4 3, A100 5). Varsayılan `'question'` olduğu için eski koşular, istemler ve `run.json` değişmedi. Ayrıntı: `docs/DENEY_PROTOKOLU.md`, 3. bölüm.
- Beş sekans modunun ekleri: `key_sequences=True` (model cevabında gereken sekansları `Key sequences:` satırıyla söyler), `imaging.sequence_dropout` (eğitimde sekans düşürme), `drop_sequences=(...)` (sekans çıkarma ölçümü) ve `evaluate.sequence_breakdown` (gereken sekans varken / eksikken doğruluk). Hepsi varsayılan olarak kapalı.
- Qwen pilot notebook'u varsayılan olarak beş sekans modunda çalışır (`SERIES_MODE`); koşu adına `_five<kesit>` eklenir.
- `scripts/pilot_eval_to_metrics.py`: eski pilot notebook'un değerlendirme dosyasını ortak kurala göre `metrics.json`'a çevirir.
- `models/qwen3vl_lora/results/baha_zeroshot_testpilot/metrics.json`: Qwen3-VL-8B sıfır atış, test_pilot_50 (mikro 0,657 / makro 0,654; taban 0,561 / 0,524).
- `models/qwen3vl_lora/results/baha_lora150_testpilot/metrics.json`: Qwen3-VL-8B + LoRA (train_pilot_150, 2 epoch), test_pilot_50 (mikro 0,727 / makro 0,689; sıfır atışa göre eşleştirilmiş McNemar p = 0,029).

### Değişti

- `README.md` projenin genel tanıtımı oldu (amaç, veri, yöntem, değerlendirme, durum). Veri akışı, sınıf diyagramı ve model bağlama örneği `docs/MIMARI.md`'ye, dal şeması `CONTRIBUTING.md`'ye taşındı.
- Starter notebook'ların ve `00_ortak_hazirlik`'ın varsayılan örneklemi `val_mini_50` (önceden `test_mini_100`): ayarlar val'de seçilir, test yalnızca son ölçümde bir kez çalıştırılır (protokol, 1. kural). Varsayılan koşu adları `*_valmini`.

### Düzeltildi

- Kesit önbelleği: Colab kopunca `manifest.json` Drive'a yazılıp bazı PNG'ler yazılamayabiliyordu; eğitim `FileNotFoundError` ile düşüyordu. Bir manifest kaydı artık ancak bütün PNG dosyaları diskteyse kullanılıyor, eksikse yalnızca o seri yeniden çıkarılıyor (`imaging.cache.files_ok`).
- Qwen pilotu: kopma sırasında yarım kalan son checkpoint atlanıp bir öncekinden devam ediliyor (`runs.last_good_checkpoint`).
- Model README'lerindeki ve PR şablonundaki sonuç tablosunda taban başlığı `mikro / makro` oldu; protokol ve `LEADERBOARD.md` ile aynı sıra.
- `docs/DRIVE_LINKLERI.md`: `vqa_pilot/` eski pilot çıktısı olarak işaretlendi.

## [0.2.0] - 2026-11-18

Repo çok kişinin birlikte çalışacağı yapıya getirildi. **Deneyin anlamı değişmedi:** istem metni, izinli etiketler, ölçü, `samples/` ve görüntü hazırlığı (hizalama parametreleri, kesit seçimi, önbellek klasör düzeni) aynı. Eski ve yeni kod sentetik veride karşılaştırıldı: kesit PNG'leri, hacimler, istemler, tahmin dosyaları ve `metrics.json` bayt düzeyinde aynı.

### Eklendi

- `ExperimentConfig`: bir deneyin bütün ayarları tek yerde, ad ve örneklem/bölüm uyumu denetimiyle.
- `Experiment`: örneklem → görüntü hazırlığı → tahmin → `Run` → `metrics.json` akışı; kopmaya dayanıklı; `preview`, `generate_reports`, `make_sample`, `summary`.
- Model sözleşmesi (`mrvqa.models`): `VQAModel` (1. yol), `StudyReportModel` ve `PairReportModel` (2. yol), `MeasurementModel` (3. yol); `@register` ile ad → sınıf kaydı; `load`/`unload` ile GPU belleği yönetimi.
- `PromptBuilder`: ortak istem ve cevap ayrıştırma (`chat`, `report_answer`, `parse`).
- `mrvqa.imaging` alt paketi: `series`, `archive` (`StudyArchive`), `registration` (`RigidRegistrar`), `slicing` (`SliceRenderer`), `cache` (`CacheLayout`), `prep` (`MRIPreparer`), `qc`.
- Paket kurulumu (`pyproject.toml`, `pip install -e ".[dev]"`), komut satırı: `mrvqa-evaluate`, `mrvqa-leaderboard`.
- Araçlar: ruff, pre-commit (nbstripout, veri dosyası engeli), GitHub Actions CI (Python 3.10-3.12), `.editorconfig`.
- İşbirliği: `CONTRIBUTING.md`, PR ve issue şablonları, `CODEOWNERS`, bu dosya.
- Testler pytest'e taşındı ve genişledi: istem metni birebir, uçtan uca üç yol, uyumluluk, notebook yapı denetimi ve sentetik veriyle notebook çalıştırma; isteğe bağlı küçük gerçek modellerle (`MRVQA_TINY_MODELS=1`).
- `Paths`: `MRVQA_DRIVE_ROOT` ortam değişkeni (yerelde ve testlerde).

### Değişti

- Kütüphanede `print` yerine `logging` (`mrvqa.set_verbosity`); notebook'ta mesajlar eskisi gibi görünür.
- Bütün starter notebook'lar ve `00_ortak_hazirlik` yeni API'ye geçti; modele özgü kısım tek bir sınıf (⚠️ hücre). Hücreler etiketli (`setup`, `parameters`, `model`).
- Kurulum hücresi paketi `pip install -e` ile kurar.
- Qwen pilotu (`models/qwen3vl_lora/pilot_colab.ipynb`) ortak koda taşındı. Model ve LoRA mantığı aynı; farklar:
  - çiftler `samples/train_pilot_150` ve `samples/test_pilot_50` dosyalarından okunur (pilotun kendi seçtiği çiftler); eğitim örneklerinin sırası dosya sırasıdır;
  - kesitler ortak önbellekte (`mrvqa_cache/`), koşular, checkpoint ve adaptör `mrvqa_runs/qwen3vl_lora/` altında (`vqa_pilot/` artık kullanılmıyor);
  - ölçüm ortak kurala göre: `differential_reasoning` hariç, serisi olmayan soru eksik tahmin (yanlış); taban train'in tamamından;
  - seri yedek seçimi ortak koddaki gibi alfabetik sırayla (pilotta arşiv sırasıydı);
  - arşiv başına süre ölçümü (`archive_timing.jsonl`) kaldırıldı.
- M3D-LaMed starter'ı 2B kesit hazırlamaz, yalnızca 3B hacimleri hazırlar (kullanılmayan iş).
- `00_ortak_hazirlik` CPU çalışma zamanı içindir (`accelerator: GPU` kaldırıldı).

### Düzeltildi

- Aynı çiftin iki serisi paralel hazırlanınca `manifest.json` birbirinin kaydını siliyordu; artık kilit altında birleştirilir.
- `export_study`: önce süzgeçli (ör. AutoRG-Brain), sonra tam (ör. NeuroVFM) dışa aktarımda ortak çalışma klasörü eksik kalıyordu; eksik seriler artık eklenir. Eski sürümün boş `.done` işaretleri eskisi gibi "tamam" sayılır.
- Pilot: transformers 5'te kaldırılan `TrainingArguments(warmup_ratio=...)` yerine sürüme göre `warmup_steps` oranı (%3 ısınma aynı).

### Eskidi (çalışır, `DeprecationWarning` verir)

- `mrvqa.mri.MRIPrep` → `mrvqa.MRIPreparer` (`PAIR`/`SL` → `pair_slices`/`study_slices`)
- `mrvqa.mri.resolve`, `orient`, `window`, `study_id`, `SEQ_PREFIX`, `PLANE_AXIS` → `mrvqa.imaging`; `mrvqa.mri.ALIGNED_NOTE` → `mrvqa.prompts`
- `prompts.chat_messages`, `text_only_prompt`, `question_text`, `parse_label` → `PromptBuilder` yöntemleri

## [0.1.0] - 2026-11-18

- İlk iskelet: ortak kod (`mrvqa`), model starter'ları, Qwen3-VL pilotu, veri belgeleri, örneklemler, sonuç tablosu.
