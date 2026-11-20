# Katkı Rehberi

Bu repoda beş-altı kişi aynı anda farklı modeller üzerinde çalışıyor. Sonuçların karşılaştırılabilir kalması ve kimsenin işinin bozulmaması için aşağıdaki düzen geçerli. Deneylerin kuralları (örneklemler, test'e dokunmama, koşu adları) ayrıca [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md) içinde.

## İçindekiler

1. [Kim neyi değiştirir](#1-kim-neyi-değiştirir)
2. [Geliştirme ortamı](#2-geliştirme-ortamı)
3. [Dal ve commit düzeni](#3-dal-ve-commit-düzeni)
4. [Pull request akışı](#4-pull-request-akışı)
5. [5 adımda yeni model](#5-5-adımda-yeni-model)
6. [Sonuç eklemek](#6-sonuç-eklemek)
7. [Ortak kodu (`mrvqa`) değiştirmek](#7-ortak-kodu-mrvqa-değiştirmek)
8. [Veri ve gizlilik](#8-veri-ve-gizlilik)
9. [Kod stili](#9-kod-stili)

## 1. Kim neyi değiştirir

| Alan | Sahibi | Nasıl |
|---|---|---|
| `models/<model>/` | O modelin sahibi ([MODEL_PLANI](docs/MODEL_PLANI.md)) | Kendi dalında serbestçe; PR ile `main`e |
| `mrvqa/`, `tests/` (ortak kod) | Herkes, ama herkesi etkiler | Ayrı PR, testler, inceleme (bkz. 7. bölüm) |
| `samples/` | Herkes | Yalnızca yeni örneklem eklenir; var olan örneklem **değiştirilmez** |
| `docs/`, `README.md` | Herkes | PR ile |
| `results/LEADERBOARD.md` | Betik | Elle düzenlenmez: `python scripts/update_leaderboard.py` |

İnceleme isteği [.github/CODEOWNERS](.github/CODEOWNERS) dosyasına göre otomatik gider.

## 2. Geliştirme ortamı

### Yerelde

```bash
git clone https://github.com/BARD48/Mr_Rate_Chat.git && cd Mr_Rate_Chat
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
pytest
```

- **`pip install -e .`** `mrvqa` paketini düzenlenebilir kurar; kodu değiştirince yeniden kurmak gerekmez.
- **`pre-commit install`** her commit'te şunları çalıştırır: ruff (lint + biçim), notebook çıktısı temizliği (nbstripout), veri dosyası engeli. Bir kanca dosyayı düzelttiyse dosyayı tekrar `git add` edip commit'i yinele.
- **Testler** sentetik veriyle çalışır; gerçek veri, Drive ve GPU gerekmez. Model kodunu küçük rastgele modellerle de denemek için (isteğe bağlı, internetten küçük model indirir):

  ```bash
  pip install -e ".[dev,models]"
  MRVQA_TINY_MODELS=1 pytest tests/test_notebooks.py -k tiny
  ```

- **Yerelde gerçek veriyle** çalışmak için Drive klasörünün yolunu ver: `export MRVQA_DRIVE_ROOT="/yol/Bitirme Projesi"` (ya da `Paths(drive_root=...)`).

### Colab'da

Starter notebook'ların ilk hücresi repoyu klonlar (ya da `git pull`), `pip install -e` ile paketi kurar ve Drive'ı bağlar. Bir kez yapılacaklar: [protokol, 7. bölüm](docs/DENEY_PROTOKOLU.md#7-colab-kurulumu-bir-kez). Colab'da değiştirdiğin notebook'u repoya geri koymak için: *Dosya → GitHub'a kopya kaydet* (kendi dalına) ya da dosyayı indirip yerelden commit et. Çıktıları temizlemeyi unutursan pre-commit ve CI yakalar.

## 3. Dal ve commit düzeni

**Dal adları:**

| İş | Biçim | Örnek |
|---|---|---|
| Model çalışması | `<adin>/<model>` | `ibrahim/medgemma_1_5` |
| Ortak kod, belge, araç | `<adin>/<konu>` | `yusuf/repo-duzenleme` |

`main`e doğrudan push edilmez. Uzun yaşayan dallarda ara sıra `git pull --rebase origin main` ile güncel kal.

**Commit mesajları:** [Conventional Commits](https://www.conventionalcommits.org/) biçimi, açıklama Türkçe:

```text
<tür>(<kapsam>): <kısa açıklama>

feat(braindiff): çift raporu üretimi
fix(mrvqa): export_study eksik serileri tamamlıyor
results(medgemma_1_5): zeroshot_valmini
docs: Colab kurulumu güncellendi
```

Türler: `feat` (yeni özellik), `fix` (hata düzeltme), `results` (metrics.json ve tablo), `refactor`, `test`, `docs`, `ci`, `build`, `chore`. Bir commit tek bir mantıklı değişiklik içersin.

## 4. Pull request akışı

1. Dalını push et, `main`e PR aç. Şablondaki kontrol listesini doldur.
2. **CI yeşil olmalı:** kod stili ve veri engeli (pre-commit), notebook çıktıları temiz mi, testler (Python 3.10 / 3.11 / 3.12).
3. **İnceleme:** kod sahibi (CODEOWNERS) en az bir onay verir. Ortak koda dokunan PR'larda repo sahibinin onayı gerekir.
4. **Birleştirme:** "Squash and merge"; PR başlığı commit mesajı olur (Conventional Commits biçiminde).

```mermaid
gitGraph
    commit id: "iskelet"
    branch ibrahim-medgemma
    checkout ibrahim-medgemma
    commit id: "model sınıfı"
    commit id: "zeroshot valmini"
    checkout main
    branch yusuf-braindiff
    checkout yusuf-braindiff
    commit id: "rapor üretimi"
    checkout main
    merge ibrahim-medgemma id: "PR: CI + onay"
    checkout yusuf-braindiff
    commit id: "metrics.json"
    checkout main
    merge yusuf-braindiff id: "PR: sonuç + LEADERBOARD"
```

Dal adı biçimi `<adin>/<model>` (ör. `ibrahim/medgemma_1_5`); diyagramda `/` yerine `-` kullanıldı.

Önerilen dal koruması (repo sahibi ayarlar: *Settings → Branches → main*): PR zorunlu, en az 1 onay, CODEOWNERS onayı, CI kontrolleri zorunlu.

## 5. 5 adımda yeni model

1. **Modeli al:** [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md) tablosuna adını yaz (bir model bir kişi).
2. **Klasörü kopyala:** `cp -r models/_sablon models/<model_adi>`; `README.md`'de sahip ve kaynağı doldur, [.github/CODEOWNERS](.github/CODEOWNERS) dosyasına satır ekle.
3. **Yolunu seç ve model sınıfını yaz:** `starter.ipynb`'nin ayar hücresinde `owner`, `model`, `run_name` alanlarını doldur. ⚠️ hücrede uygun temel sınıfı genişlet ve `@register('<model_adi>')` ile kaydet:

   | Model ne yapıyor? | Sınıf | Yazman gereken |
   |---|---|---|
   | Görüntü + soru → cevap | `VQAModel` | `predict(record, ctx)` |
   | Çalışma başına rapor | `StudyReportModel` | `generate_study_report(archive, ctx)` |
   | Çift için değişim raporu | `PairReportModel` | `generate_pair_report(record, ctx)` |
   | Segmentasyon + ölçüm → rapor | `MeasurementModel` | `measure(...)`, `describe(...)` |

   Ağırlıkları `load(ctx)` içinde yükle. Örnekler: `models/medgemma_1_5`, `models/neurovfm_llm`, `models/braindiff`, `models/btreport`.
4. **Val'de dene:** `ExperimentConfig(split='val', sample='val_mini_50', run_name='zeroshot_valmini')`; önce `exp.preview(model)`, sonra `exp.run(model)`. İstem ve ayarları yalnızca val'de seç.
5. **Son ölçüm ve PR:** son ayarla test örnekleminde **bir kez** çalıştır, sonucu ekle (6. bölüm) ve PR aç.

## 6. Sonuç eklemek

1. Drive'daki `mrvqa_runs/<model>/<sahip>_<koşu>/metrics.json` dosyasını repoda `models/<model>/results/<sahip>_<koşu>/metrics.json` olarak ekle (yalnızca bu dosya; `predictions.jsonl` Drive'da kalır).
2. `python scripts/update_leaderboard.py` çalıştır ([results/LEADERBOARD.md](results/LEADERBOARD.md) güncellenir; bir test bunun güncel olduğunu denetler).
3. Model klasörünün `README.md` tablosuna bir satır ekle: örneklem, sıfır atış / ince ayar, girdi tasarımı, mikro / makro, taban, ayrıştırılamayan oranı, GPU ve süre.
4. Commit: `results(<model>): <koşu>`.

## 7. Ortak kodu (`mrvqa`) değiştirmek

Ortak kod herkesin sonucunu etkiler. Bu yüzden:

- **Deneyin anlamı korunur.** İstem metni, izinli etiketler, ölçü, örneklemler ve görüntü hazırlığı (hizalama parametreleri, kesit seçimi, önbellek düzeni) değişirse eski sonuçlarla karşılaştırma bozulur. Böyle bir değişiklik önce ekiple konuşulur, CHANGELOG'da ayrıca belirtilir. `tests/test_prompts.py` istem metnini birebir denetler.
- **Geriye dönük uyumluluk:** bir adı değiştirirsen eski adı `mrvqa._compat.deprecated` ile bir süre çalışır bırak (bkz. `mrvqa/mri.py`).
- **Test yaz:** yeni davranış için `tests/` altına test ekle; testler sentetik veriyle çalışmalı (`tests/_synth.py`).
- **CHANGELOG:** [CHANGELOG.md](CHANGELOG.md) dosyasına "Yayımlanmamış" altında bir satır ekle.
- Ortak kod değişikliği model sonucu ya da notebook değişikliğiyle **aynı PR'a konmaz**.

## 8. Veri ve gizlilik

- Soru-cevaplar, rapor metinleri, MR görüntüleri, kesitler, tahminler ve model ağırlıkları **repoya girmez** (MR-RATE CC BY-NC-SA). `.gitignore` ve pre-commit'in veri engeli bunları durdurur; yine de commit'ten önce `git status` ile bak.
- Notebook çıktıları (kesit görüntüleri, soru ve rapor metinleri içerebilir) commit'te otomatik temizlenir.
- Veriyi harici bir API'ye (kapalı model servisleri) göndermeden önce ekiple konuş ve kullanım koşullarını kontrol et.
- Drive bağlantılarını herkese açık yapma ve repo dışına kopyalama.

## 9. Kod stili

- **ruff** (lint + biçim): satır uzunluğu 120, tek tırnak. `pre-commit run --all-files` ya da `ruff check . && ruff format .`.
- Tip ipuçları ve Türkçe docstring; kütüphane kodunda `print` yerine `logging` (`mrvqa.log.get_logger(__name__)`).
- Notebook'larda modele özgü kod ⚠️ işaretli, `model` etiketli tek hücrede; ayarlar `parameters` etiketli hücrede.
