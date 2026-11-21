"""Deney akışı: örneklem -> görüntü hazırlığı -> tahmin -> Run -> metrics.json.

    cfg = ExperimentConfig(owner='yusuf_demiray', model='braindiff', run_name='interval_valmini',
                           split='val', sample='val_mini_50')
    exp = Experiment(cfg, Paths().check(), repo_dir=REPO_DIR)
    exp.prepare_images(model)        # 1. yol: kesitler (ortak önbellek); 2. yolda gerekmez
    print(exp.preview(model))        # ilk kayıtta dene
    metrics = exp.run(model)         # kaldığı yerden devam eder

Bütün ara çıktılar Drive'a tek tek yazılır; Colab koparsa notebook'u baştan çalıştırmak yeterli.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

from .answerer import Answerer
from .config import ExperimentConfig
from .data import OPEN_ENDED, Record, allowed_labels, by_case, describe_splits, load_all
from .evaluate import sample_baselines
from .imaging.prep import MRIPreparer
from .log import get_logger
from .models.base import BaseModel, ModelContext, ReportModel, VQAModel
from .models.registry import create_model
from .paths import Paths
from .prompts import PromptBuilder
from .runs import Run
from .sampling import load_sample, make_sample, save_sample, select

log = get_logger(__name__)
REPO_ROOT = str(Path(__file__).resolve().parents[1])


class ReportStore:
    """`generated_reports.json`: {anahtar: rapor}; her rapordan sonra diske yazılır (kopmaya dayanıklı)."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.reports: dict[str, str] = {}
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                self.reports = json.load(f)

    def __contains__(self, key: object) -> bool:
        return key in self.reports

    def __len__(self) -> int:
        return len(self.reports)

    def add(self, key: str, text: str) -> None:
        self.reports[key] = text
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump(self.reports, f, ensure_ascii=False)


class Experiment:
    """Bir deneyin bütün ortak adımları. Modele özgü kısım `BaseModel` alt sınıfındadır."""

    def __init__(
        self,
        config: ExperimentConfig,
        paths: Paths | None = None,
        repo_dir: str | None = None,
        answerer: Answerer | None = None,
    ) -> None:
        self.config = config
        self.paths = paths if paths is not None else Paths().check()
        self.repo_dir = repo_dir or REPO_ROOT
        self._answerer = answerer
        self._records: list[Record] | None = None
        self._sample_name = config.sample
        self._prepared = False

    def __repr__(self) -> str:
        c = self.config
        return (
            f'Experiment(model={c.model}, run={c.owner}_{c.run_name}, split={c.split}, sample={self.sample_name}, '
            f'align={c.align}, slices={c.slices_per_series}, img_size={c.img_size}, max_series={c.max_series})'
        )

    # ------------------------------------------------------------------ veri
    @cached_property
    def data(self) -> dict[str, list[Record]]:
        """Bölüm -> kayıtlar (train, val, test)."""
        return load_all(self.paths.qa_dir)

    @property
    def train(self) -> list[Record]:
        return self.data['train']

    @cached_property
    def labels(self) -> dict[str, list[str]]:
        """Soru türü -> izinli etiketler (`config.label_splits` bölümlerinden)."""
        return allowed_labels([r for s in self.config.label_splits for r in self.data[s]])

    @property
    def samples_dir(self) -> str:
        return os.path.join(self.repo_dir, 'samples')

    @property
    def sample_name(self) -> str | None:
        return self._sample_name

    @property
    def records(self) -> list[Record]:
        """Örneklemdeki kayıtlar (örneklem yoksa bölümün tamamı)."""
        if self._records is None:
            split_records = self.data[self.config.split]
            if self.config.sample:
                case_ids = load_sample(os.path.join(self.samples_dir, self.config.sample))
                self._set_records(select(split_records, case_ids), self.config.sample, len(case_ids))
            else:
                self._set_records(list(split_records), None)
        assert self._records is not None
        return self._records

    def _set_records(self, records: list[Record], name: str | None, n_cases: int | None = None) -> None:
        if not records:
            raise ValueError(
                f'{name or self.config.split}: {self.config.split} bölümünde hiç kayıt seçilmedi '
                '(örneklem dosyası doğru bölüme mi ait?)'
            )
        self._records, self._sample_name, self._prepared = records, name, False
        n_cases = n_cases if n_cases is not None else len(by_case(records))
        log.info(
            '%s: %d çift, %d soru (%s)',
            name or f'{self.config.split} (tamamı)',
            n_cases,
            len(records),
            self.config.split,
        )

    def use_sample(self, case_ids: Sequence[str], name: str | None = None) -> list[Record]:
        """Kendi örneklemini kullan (adını sonuç raporunda yaz)."""
        self._set_records(select(self.data[self.config.split], case_ids), name, len(set(case_ids)))
        return self.records

    def make_sample(self, name: str, n_pairs: int, save: bool = True, note: str = '', **criteria: Any) -> list[str]:
        """Örneklem kurar, `samples/<name>.txt|.json` olarak kaydeder ve kullanır.

        criteria: `sampling.make_sample` ayarları (seed, strategy, question_types, distractor, sequence_focus,
        min_interval_days).
        """
        ids = make_sample(self.data[self.config.split], n_pairs, **criteria)
        if save:
            meta = dict(
                split=self.config.split,
                seed=criteria.get('seed', 20261118),
                strategy=criteria.get('strategy', 'random'),
            )
            save_sample(ids, os.path.join(self.samples_dir, name), **meta, note=note)
        self.use_sample(ids, name)
        return ids

    def summary(self) -> str:
        """Setin özeti ve standart örneklemlerin en sık etiket tabanları."""
        return describe_splits(self.data) + '\n' + sample_baselines(self.data, self.samples_dir)

    # ------------------------------------------------------------------ ortak parçalar
    @cached_property
    def prompts(self) -> PromptBuilder:
        return PromptBuilder(self.labels, key_sequences=self.config.key_sequences)

    @cached_property
    def prep(self) -> MRIPreparer:
        return MRIPreparer.from_config(self.config, self.paths)

    @cached_property
    def context(self) -> ModelContext:
        return ModelContext(config=self.config, paths=self.paths, prep=self.prep, prompts=self.prompts)

    @property
    def answerer(self) -> Answerer:
        """Ortak metin cevaplayıcı (ilk kullanımda yüklenir)."""
        if self._answerer is None:
            from .answerer import TextAnswerer

            self._answerer = TextAnswerer(model_id=self.config.answerer_id)
        return self._answerer

    # ------------------------------------------------------------------ görüntü
    def prepare_images(self, model: BaseModel | None = None) -> None:
        """Örneklemin girdilerini hazırlar: model verilirse `model.prepare`, yoksa 2B kesitler."""
        if model is None:
            self.prep.prepare(self.records, workers=self.config.workers)
        else:
            model.prepare(self.records, self.context)
        self._prepared = True

    def export_pair_volumes(self) -> dict[str, tuple[str | None, str | None, dict[str, Any]]]:
        """Her çift için soruya uygun ilk serinin önceki (hizalı) ve güncel hacmi (3B modeller)."""
        return {
            case_id: self.prep.export_pair_volumes(rs[0], self.prep.wanted_series(rs[0])[0])
            for case_id, rs in by_case(self.records).items()
        }

    def export_studies(self, series_prefixes: Sequence[str] | None = None) -> list[str]:
        """Örneklemdeki bütün çalışmaların NIfTI klasörleri (çalışma klasörü bekleyen modeller)."""
        archives = sorted(
            {a for r in self.records for a in (r['images']['prior_archive'], r['images']['current_archive'])}
        )
        return [self.prep.export_study(a, series_prefixes) for a in archives]

    # ------------------------------------------------------------------ model
    def resolve_model(self, model: BaseModel | str | None = None) -> BaseModel:
        """Model nesnesi, kayıtlı ad ya da None (= `config.model` adıyla kayıtlı model)."""
        if model is None:
            if not self.config.model:
                raise ValueError('model verilmedi ve config.model boş')
            model = self.config.model
        if isinstance(model, str):
            model = create_model(model)
        if model.name and self.config.model and model.name != self.config.model:
            log.warning(
                'model %r olarak kayıtlı ama sonuçlar config.model=%r klasörüne yazılacak',
                model.name,
                self.config.model,
            )
        return model

    def preview(self, model: BaseModel | str | None = None, record: Record | None = None) -> str | None:
        """Modeli tek kayıtta dene (tahmin kaydedilmez; 2. yolda üretilen rapor kaydedilir ve tekrar kullanılır)."""
        model = self.resolve_model(model)
        record = record or self.records[0]
        ctx = self.context
        if isinstance(model, ReportModel):
            key, unit = model.report_units([record])[0]
            store = self._report_store()
            if key not in store:
                model.ensure_loaded(ctx)
                store.add(key, model.generate_report(unit, ctx))
            return store.reports[key]
        if not self._prepared:
            self.prepare_images(model)
        model.ensure_loaded(ctx)
        return model.predict(record, ctx)  # type: ignore[attr-defined]

    def _report_store(self) -> ReportStore:
        cfg = self.config
        cfg.require_run_identity()
        return ReportStore(os.path.join(self.paths.runs_dir, str(cfg.model), cfg.run_id, 'generated_reports.json'))

    def generate_reports(self, model: BaseModel | str | None = None) -> dict[str, str]:
        """2. yol: örneklemdeki bütün birimlerin raporları (kayıtlı olanlar atlanır)."""
        model = self.resolve_model(model)
        if not isinstance(model, ReportModel):
            raise TypeError(f'{type(model).__name__} rapor üreten bir model değil (ReportModel)')
        ctx = self.context
        store = self._report_store()
        units = model.report_units(self.records)
        for i, (key, unit) in enumerate(units, 1):
            if key in store:
                continue
            model.ensure_loaded(ctx)
            store.add(key, model.generate_report(unit, ctx))
            if i % 10 == 0:
                log.info('%d/%d rapor', i, len(units))
        log.info('%d rapor hazır: %s', len(store), store.path)
        return dict(store.reports)

    def open_run(self, model: BaseModel, **extra: Any) -> Run:
        """Bu deneyin koşu kaydı (`mrvqa_runs/<model>/<sahip>_<koşu>/`)."""
        cfg = self.config
        cfg.require_run_identity()
        config = cfg.run_config(self.sample_name, **model.run_config(), **extra)
        return Run(self.paths.runs_dir, str(cfg.model), str(cfg.owner), str(cfg.run_name), config=config)

    def _todo(self, run: Run) -> list[Record]:
        return [r for r in self.records if r['question_type'] not in OPEN_ENDED and not run.done(r['qa_id'])]

    def _finish(self, run: Run) -> dict[str, Any]:
        return run.finish(self.records, self.train, sample_name=self.sample_name, split=self.config.split)

    def run(self, model: BaseModel | str | None = None) -> dict[str, Any]:
        """Tahmin ve ölçüm. Her cevap Drive'a tek tek yazılır; kopma olursa tekrar çağırmak yeterli."""
        model = self.resolve_model(model)
        if isinstance(model, ReportModel):
            return self._run_reports(model)
        if isinstance(model, VQAModel):
            return self._run_vqa(model)
        raise TypeError(f'{type(model).__name__}: VQAModel ya da ReportModel alt sınıfı olmalı')

    def _run_vqa(self, model: VQAModel) -> dict[str, Any]:
        ctx = self.context
        if not self._prepared:
            self.prepare_images(model)
        run = self.open_run(model)
        todo = self._todo(run)
        if todo:
            model.ensure_loaded(ctx)
        for i, r in enumerate(todo, 1):
            raw = model.predict(r, ctx)
            run.add(r, raw, ctx.prompts.parse(raw, r['question_type']))
            if i % self.config.log_every == 0:
                log.info('%d/%d', i, len(todo))
        return self._finish(run)

    def _run_reports(self, model: ReportModel) -> dict[str, Any]:
        ctx = self.context
        reports = self.generate_reports(model)
        model.unload()  # rapor modeli bellekten atılır, yerine cevaplayıcı yüklenir
        answerer = self.answerer
        run = self.open_run(model, answerer=answerer.model_id)
        todo = self._todo(run)
        for i, r in enumerate(todo, 1):
            raw = answerer.answer(model.answer_prompt(r, reports, ctx))
            run.add(r, raw, ctx.prompts.parse(raw, r['question_type']))
            if i % self.config.log_every == 0:
                log.info('%d/%d', i, len(todo))
        return self._finish(run)
