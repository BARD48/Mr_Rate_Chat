# Mr_Rate_Chat · Boylamsal Beyin MR Soru-Cevap

[![CI](https://github.com/BARD48/Mr_Rate_Chat/actions/workflows/ci.yml/badge.svg)](https://github.com/BARD48/Mr_Rate_Chat/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Kod stili: ruff](https://img.shields.io/badge/kod%20stili-ruff-261230)
![Veri lisansı](https://img.shields.io/badge/veri-CC%20BY--NC--SA-lightgrey)

Aynı hastanın iki beyin MR çekimine (önceki → güncel) bakıp bir nöroradyoloğun soracağı soruları cevaplayan modeller geliştiriyor ve karşılaştırıyoruz. Bütün modeller **aynı soruları, aynı görüntü hazırlığını ve aynı ölçüyü** kullanır; sonuçlar tek bir tabloda karşılaştırılır.

> "Lezyon büyüdü mü?" · "Yeni kontrastlanan lezyon var mı?" · "Rezeksiyon sonrası rezidü var mı?" · "Lezyon hangi tarafta?"

**Veri:** MR-RATE'ten türetilmiş **20.830 soru-cevap** (5.612 çalışma çifti, 4.121 hasta). Bu repo kodu, deney notebook'larını ve belgeleri içerir; **veri burada değil**, ekibin özel Drive klasöründe (lisans: [Veri ve gizlilik](#veri-lisans-ve-gizlilik)).

## İçindekiler

- [Hızlı başlangıç](#hızlı-başlangıç)
- [Mimari](#mimari)
- [Bir modeli bağlamak](#bir-modeli-bağlamak)
- [Klasör yapısı](#klasör-yapısı)
- [Deney kuralları ve sonuçlar](#deney-kuralları-ve-sonuçlar)
- [Ekip ve modeller](#ekip-ve-modeller)
- [Katkı akışı](#katkı-akışı)
- [Veri, lisans ve gizlilik](#veri-lisans-ve-gizlilik)
- [Belgeler](#belgeler)

## Hızlı başlangıç

### Colab'da (deneyler)

1. **Belgeleri oku:** [docs/VERI_YONERGESI.md](docs/VERI_YONERGESI.md) (set, etiketler, değerlendirme) ve [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md) (kurallar, örneklemler, koşu adları).
2. **Modelini al:** [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md) tablosunda adının yanındaki model senin. Boşta olanı almak için önce tabloya adını yaz.
3. **Colab'ı bir kez kur:** Secrets'a `GH_TOKEN` (bu repo, *Contents: Read-only*) ve gerekiyorsa `HF_TOKEN` ekle; paylaşılan `Bitirme Projesi` klasörünü Drive'ına kısayol olarak ekle ([protokol, 7. bölüm](docs/DENEY_PROTOKOLU.md#7-colab-kurulumu-bir-kez)).
4. **Notebook'u çalıştır:** `models/<model>/starter.ipynb`. Ayarlar tek hücrede (`ExperimentConfig`); modele özgü tek yer ⚠️ işaretli model sınıfı. Kesitleri GPU harcamadan önce [notebooks/00_ortak_hazirlik.ipynb](notebooks/00_ortak_hazirlik.ipynb) ile CPU'da hazırlayabilirsin.
5. **Sonucu ekle:** `metrics.json` → `models/<model>/results/<sahip>_<koşu>/`, sonra `python scripts/update_leaderboard.py` ve PR ([CONTRIBUTING.md](CONTRIBUTING.md)).

### Yerelde (ortak kod geliştirme)

```bash
git clone https://github.com/BARD48/Mr_Rate_Chat.git && cd Mr_Rate_Chat
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # mrvqa paketi + pytest, ruff, pre-commit
pre-commit install               # commit öncesi: ruff, notebook çıktısı temizliği, veri dosyası engeli
pytest                           # sentetik veriyle; gerçek veri ve GPU gerekmez
```

## Mimari

Ortak kod `mrvqa` paketidir. Deney akışını `Experiment` yönetir; her model yalnızca kendi sınıfını yazar. Üç yol var:

```mermaid
flowchart LR
    P["Önceki çalışma<br/>MR arşivi"] --> PREP
    C["Güncel çalışma<br/>MR arşivi"] --> PREP
    PREP["MRIPreparer<br/>rijit hizalama · kesit · hacim"]
    Q["Soru + izinli etiketler"]
    PREP --> Y1["1. yol · VQAModel<br/>görüntü + soru → cevap"]
    PREP --> Y2["2. yol · StudyReportModel / PairReportModel<br/>çalışma ya da çift raporu"]
    PREP --> Y3["3. yol · MeasurementModel<br/>segmentasyon + ölçüm → rapor"]
    Q --> Y1
    Y2 --> A["Ortak cevaplayıcı<br/>TextAnswerer · Qwen3-8B"]
    Y3 --> A
    Q --> A
    Y1 --> L["Label: etiket"]
    A --> L
    L --> E["Run + evaluate<br/>mikro / makro doğruluk + taban"]
```

| Yol | Ne yapar | Temel sınıf | Modeller |
|---|---|---|---|
| 1. Doğrudan soru-cevap | Görüntüler + soru → etiket | `VQAModel` | Qwen3-VL, MedGemma, M3D-LaMed |
| 2. Rapor → cevap | Model rapor yazar → ortak cevaplayıcı rapordan cevaplar | `StudyReportModel`, `PairReportModel` | NeuroVFM-LLM, AutoRG-Brain, BrainDiff, PIRTA, Brainfound |
| 3. Ölçüm → rapor → cevap | Segmentasyon ve ölçümden rapor | `MeasurementModel` | BTReport |

2. ve 3. yolda bütün modeller **aynı cevaplayıcıyı** kullanır; böylece fark rapor üreten modelden gelir.

### Veri akışı

Veri ve ara çıktılar Drive'da, kod ve sonuç özetleri repoda durur. Her adım kaldığı yerden devam eder (Colab kopmasına dayanıklı).

```mermaid
flowchart TB
    subgraph Drive["Google Drive · Bitirme Projesi/"]
        QA[("zorlastirilmis_set_20830<br/>qa_*.jsonl")]
        MRI[("MR-RATE_Longitudinal_8374<br/>mri_sade/*.zip")]
        CACHE[("mrvqa_cache/<br/>kesitler · hacimler · align_log")]
        RUNS[("mrvqa_runs/model/sahip_koşu/<br/>predictions · config · metrics")]
    end
    subgraph Repo["GitHub · BARD48/Mr_Rate_Chat"]
        S["samples/*.txt<br/>standart örneklemler"]
        NB["models/model/starter.ipynb"]
        RES["models/model/results/…/metrics.json"]
        LB["results/LEADERBOARD.md"]
    end
    QA --> EXP["Experiment"]
    S --> EXP
    NB --> EXP
    MRI --> PREP["MRIPreparer"]
    PREP --> CACHE
    CACHE --> EXP
    EXP --> RUNS
    RUNS -- "metrics.json (PR ile)" --> RES
    RES -- "scripts/update_leaderboard.py" --> LB
```

### Sınıflar

```mermaid
classDiagram
    direction LR
    class ExperimentConfig {
        owner, model, run_name
        split, sample
        align, slices_per_series, img_size, max_series
        run_config(sample) dict
    }
    class Experiment {
        records
        labels
        prepare_images(model)
        preview(model) str
        generate_reports(model) dict
        run(model) dict
    }
    class BaseModel {
        <<abstract>>
        name
        model_id
        load(ctx)
        unload()
        prepare(records, ctx)
    }
    class VQAModel {
        <<abstract>>
        predict(record, ctx) str
    }
    class ReportModel {
        <<abstract>>
        report_units(records) list
        generate_report(unit, ctx) str
        answer_prompt(record, reports, ctx) str
    }
    class StudyReportModel {
        generate_study_report(archive, ctx) str
    }
    class PairReportModel {
        generate_pair_report(record, ctx) str
    }
    class MeasurementModel {
        measure(archive, ctx) dict
        describe(measurements, archive, ctx) str
    }
    class MRIPreparer {
        prepare(records)
        views(record) list
        export_study(archive) str
        export_pair_volumes(record, series) tuple
    }
    class PromptBuilder {
        chat(record, views) tuple
        report_answer(record, prior, current, interval) str
        parse(text, qtype) str
    }
    class Run {
        done(qa_id) bool
        add(record, raw, label)
        finish(gold, train) dict
    }
    class TextAnswerer {
        answer(prompt) str
    }
    BaseModel <|-- VQAModel
    BaseModel <|-- ReportModel
    ReportModel <|-- StudyReportModel
    ReportModel <|-- PairReportModel
    StudyReportModel <|-- MeasurementModel
    Experiment --> ExperimentConfig
    Experiment --> MRIPreparer
    Experiment --> PromptBuilder
    Experiment --> Run
    Experiment ..> BaseModel : çalıştırır
    Experiment ..> TextAnswerer : 2. ve 3. yol
```

`MRIPreparer` görüntü işini tek sorumluluklu parçalara böler (`mrvqa/imaging/`): seri eşleme (`series`), zip okuma (`StudyArchive`), rijit hizalama ve QC (`RigidRegistrar`), kesit ve PNG (`SliceRenderer`), önbellek düzeni (`CacheLayout`).

## Bir modeli bağlamak

Bir notebook'ta yalnızca ayarlar ve model sınıfı modele özgüdür; geri kalan her şeyi `Experiment` yapar.

```python
from mrvqa import Experiment, ExperimentConfig, Paths, PairReportModel, register

cfg = ExperimentConfig(owner='yusuf_demiray', model='braindiff', run_name='interval_valmini',
                       split='val', sample='val_mini_50')
exp = Experiment(cfg, Paths().check())


@register('braindiff')
class BrainDiff(PairReportModel):
    model_id = 'BrainDiff'

    def load(self, ctx):                       # ağırlıklar (gerekince bir kez)
        self.net = ...

    def generate_pair_report(self, record, ctx):
        prior_dir = ctx.prep.export_study(record['images']['prior_archive'])
        current_dir = ctx.prep.export_study(record['images']['current_archive'])
        return self.net.report(prior_dir, current_dir)


model = BrainDiff()
print(exp.preview(model))     # ilk çiftte dene
metrics = exp.run(model)      # raporlar -> ortak cevaplayıcı -> metrics.json (kaldığı yerden devam eder)
```

1. yolda `VQAModel.predict(record, ctx)` yazılır: görüntüler `ctx.prep.views(record)`, hazır sohbet mesajları `ctx.prompts.chat(record, views)`. Sözleşmenin tamamı: [mrvqa/models/base.py](mrvqa/models/base.py).

## Klasör yapısı

```text
Mr_Rate_Chat/
├── mrvqa/                       ortak kod (pip install -e .)
│   ├── config.py                 ExperimentConfig: bütün ayarlar tek yerde
│   ├── experiment.py             Experiment: örneklem → görüntü → tahmin → Run → metrics.json
│   ├── models/                   model sözleşmesi (VQAModel, ReportModel, ...) ve kayıt (register)
│   ├── imaging/                  seri eşleme, zip okuma, rijit hizalama, kesit, önbellek düzeni
│   ├── prompts.py                PromptBuilder: ortak istem ve cevap ayrıştırma
│   ├── data.py · sampling.py     kayıtlar, izinli etiketler, örneklemler
│   ├── runs.py · evaluate.py     tahmin kaydı ve ortak ölçü (komut satırı: mrvqa-evaluate)
│   ├── answerer.py               2. ve 3. yolun ortak metin cevaplayıcısı
│   ├── leaderboard.py            results/LEADERBOARD.md üretimi
│   └── mri.py · _compat.py       eski adlar (uyumluluk, DeprecationWarning)
├── models/<model>/              her model bir klasör, her klasörün bir sahibi
│   ├── README.md · starter.ipynb
│   └── results/<sahip>_<koşu>/metrics.json
├── notebooks/00_ortak_hazirlik.ipynb   örneklem + kesit/hacim önbelleği (CPU), hizalama QC
├── samples/                     standart örneklemler (yalnızca çift kimlikleri)
├── results/LEADERBOARD.md       bütün sonuçların ortak tablosu (betikle üretilir)
├── docs/                        veri yönergesi, protokol, model planı, Drive bağlantıları, literatür
├── tests/                       pytest; sentetik veri ve sahte modellerle uçtan uca
├── .github/                     CI, PR ve issue şablonları, CODEOWNERS
├── pyproject.toml               paket, bağımlılıklar, ruff ve pytest ayarları
└── .pre-commit-config.yaml      ruff, nbstripout, veri dosyası engeli
```

## Deney kuralları ve sonuçlar

- **Ölçü:** kapalı etiket doğruluğu, mikro (bütün sorular) ve makro (soru türü ortalaması); `differential_reasoning` hariç, eksik tahmin yanlış.
- **Taban:** her soru türü için en sık etiket. Test setinde **0,572 / 0,533**; standart küçük testte (`test_mini_100`) **0,540 / 0,520**. Bir modelin işe yaradığını söylemek için bu tabanı geçmesi gerekir.
- **Test'e dokunma:** ayarlar val'de (`val_mini_50`) seçilir; test yalnızca son ayarla bir kez çalıştırılır.
- Ayrıntı: [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md) · Sonuçlar: [results/LEADERBOARD.md](results/LEADERBOARD.md)

## Ekip ve modeller

| Model | Klasör | Yol | Sahip |
|---|---|---|---|
| Qwen3-VL-8B + LoRA (referans pilot) | [`models/qwen3vl_lora`](models/qwen3vl_lora) | 1 | Baha |
| MedGemma 1.5 4B | [`models/medgemma_1_5`](models/medgemma_1_5) | 1 | İbrahim |
| NeuroVFM-LLM | [`models/neurovfm_llm`](models/neurovfm_llm) | 2 | Murat |
| AutoRG-Brain | [`models/autorg_brain`](models/autorg_brain) | 2 | Muhammed |
| BrainDiff | [`models/braindiff`](models/braindiff) | 2 | Yusuf Demiray |
| M3D-LaMed · PIRTA · Brainfound · BTReport | `models/…` | 1 · 2 · 2 · 3 | boşta |

Güncel dağıtım ve durum: [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md).

## Katkı akışı

Herkes kendi dalında çalışır, `main`e PR ile girilir; CI (ruff, notebook temizliği, testler) yeşil olmalı ve kod sahibi onaylamalı. Ayrıntı: [CONTRIBUTING.md](CONTRIBUTING.md).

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

## Veri, lisans ve gizlilik

- **MR-RATE CC BY-NC-SA lisanslı:** ticari olmayan kullanım, kaynak göstererek, türevler aynı lisansla. Soru-cevap setimiz raporlardan türetildiği için aynı koşullara tabi.
- **Repoya girmeyenler:** soru-cevaplar, rapor alıntıları, MR görüntüleri, kesitler, tahminler ve eğitilmiş ağırlıklar. `pre-commit` bunları engeller; notebook çıktıları commit'te otomatik temizlenir.
- **Atıf:** Tezde ve yayında MR-RATE'e atıf yapılır: [Forithmus/MR-RATE](https://huggingface.co/datasets/Forithmus/MR-RATE) (makale atfı için veri kartındaki BibTeX kullanılır). Ayrıntı: [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md#10-lisans-ve-kullanım-koşulları).
- **Kodun lisansı:** henüz belirlenmedi (ekip kararı).

## Belgeler

| Belge | İçerik |
|---|---|
| [docs/VERI_YONERGESI.md](docs/VERI_YONERGESI.md) | Set, alanlar, etiketler, değerlendirme kuralı |
| [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md) | Verinin kaynağı ve ayrıntılı açıklaması |
| [docs/DRIVE_LINKLERI.md](docs/DRIVE_LINKLERI.md) | Drive'daki klasör ve dosyaların bağlantıları |
| [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md) | Kurallar, örneklemler, koşu adları, Colab kurulumu |
| [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md) | Hangi model kimde, üç yol, aşamalar |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Geliştirme ortamı, dal/commit/PR akışı, yeni model ekleme |
| [CHANGELOG.md](CHANGELOG.md) | Ortak koddaki değişiklikler |
