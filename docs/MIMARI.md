# Mimari

Ortak kod `mrvqa` paketidir. Deney akışını `Experiment` yönetir; her model yalnızca kendi sınıfını yazar. Üç yolun (doğrudan soru-cevap, rapor → cevap, ölçüm → rapor → cevap) özeti ve şeması: [README](../README.md#yöntem-üç-yol). Bu belge ortak kodu geliştiren ya da bir modeli bağlayan ekip üyeleri için.

## Veri akışı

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

## Sınıflar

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

1. yolda `VQAModel.predict(record, ctx)` yazılır: görüntüler `ctx.prep.views(record)`, hazır sohbet mesajları `ctx.prompts.chat(record, views)`. Sözleşmenin tamamı: [mrvqa/models/base.py](../mrvqa/models/base.py).

Adım adım: [CONTRIBUTING.md](../CONTRIBUTING.md#5-5-adımda-yeni-model).
