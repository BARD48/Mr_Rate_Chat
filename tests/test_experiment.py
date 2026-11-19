"""Experiment üzerinden uçtan uca: 1. yol (kesit + soru), 2. yol (çalışma ve çift raporu), 3. yol (ölçüm)."""

from __future__ import annotations

import json
import os

import pytest
from _synth import FakeAnswerer

from mrvqa import (
    Experiment,
    ExperimentConfig,
    MeasurementModel,
    PairReportModel,
    StudyReportModel,
    VQAModel,
    register,
)
from mrvqa.data import OPEN_ENDED


def make_exp(project, paths, answerer=None, **kw) -> Experiment:
    kw.setdefault('owner', 'tester')
    kw.setdefault('run_name', 'deneme_testmini')
    cfg = ExperimentConfig(slices_per_series=3, img_size=64, workers=2, **kw)
    return Experiment(cfg, paths, repo_dir=project.repo_dir, answerer=answerer)


@register('fake_vqa')
class FakeVQA(VQAModel):
    model_id = 'fake/vqa'

    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = 0
        self.loads = 0

    def load(self, ctx):
        self.loads += 1
        self.net = 'ağırlıklar'

    def predict(self, record, ctx):
        self.calls += 1
        views = ctx.prep.views(record)
        if not views:
            return None
        msgs, images = ctx.prompts.chat(record, views)
        assert images and msgs[-1]['content'][-1]['text'].startswith('Question:')
        return f'Label: {record["answer_label"]}\nfake'  # her zaman doğru: akışı test eder


@register('fake_study')
class FakeStudy(StudyReportModel):
    model_id = 'fake/study'
    loads = 0

    def load(self, ctx):
        type(self).loads += 1
        self.generator = 'büyük model'

    def generate_study_report(self, archive, ctx):
        study_dir = ctx.prep.export_study(archive)
        assert self.generator
        return f'{os.path.basename(archive)}: ' + ', '.join(sorted(os.listdir(study_dir)))


@register('fake_pair')
class FakePair(PairReportModel):
    model_id = 'fake/pair'

    def generate_pair_report(self, record, ctx):
        return f'interval {record["case_id"]}'


@register('fake_measure')
class FakeMeasure(MeasurementModel):
    def measure(self, archive, ctx):
        return {'n_series': len(os.listdir(ctx.prep.export_study(archive))) - 1}

    def describe(self, measurements, archive, ctx):
        return f'{measurements["n_series"]} series'


def test_records_sample_and_labels(project, fresh_paths):
    exp = make_exp(project, fresh_paths, model='fake_vqa')
    assert {r['case_id'] for r in exp.records} == set(
        open(os.path.join(project.samples_dir, 'test_mini_100.txt')).read().split()
    )
    assert exp.sample_name == 'test_mini_100'
    assert exp.labels['interval_change'] == ['increased', 'no']
    assert 'test_mini_100' in repr(exp)
    full = make_exp(project, fresh_paths, model='fake_vqa', sample=None)
    assert len(full.records) == len(project.records['test']) and full.sample_name is None


def test_wrong_sample_for_split_is_an_error(project, fresh_paths):
    with pytest.raises(ValueError, match='train örneklemi'):
        make_exp(project, fresh_paths, model='fake_vqa', sample='train_pilot_150')  # split='test'
    exp = make_exp(project, fresh_paths, model='fake_vqa', sample='olmayan_ornek')
    with pytest.raises(FileNotFoundError):
        exp.records  # noqa: B018
    exp = make_exp(project, fresh_paths, model='fake_vqa')
    with pytest.raises(ValueError, match='hiç kayıt seçilmedi'):
        exp.use_sample(['yok'], 'bos')


def test_make_and_use_sample(project, fresh_paths, tmp_path):
    exp = make_exp(project, fresh_paths, model='fake_vqa')
    exp.repo_dir = str(tmp_path)
    ids = exp.make_sample('tester_strat_2', n_pairs=2, strategy='stratified', note='deneme')
    assert exp.sample_name == 'tester_strat_2' and {r['case_id'] for r in exp.records} == set(ids)
    meta = json.load(open(tmp_path / 'samples' / 'tester_strat_2.json'))
    assert meta == dict(n_pairs=2, split='test', seed=20261118, strategy='stratified', note='deneme')
    assert 'test' in exp.summary()


def test_pathway1_end_to_end_and_resume(project, fresh_paths):
    exp = make_exp(project, fresh_paths, model='fake_vqa')
    model = FakeVQA()
    assert exp.preview(model) == f'Label: {exp.records[0]["answer_label"]}\nfake'
    metrics = exp.run(model)
    scored = [r for r in exp.records if r['question_type'] not in OPEN_ENDED]
    assert metrics['result']['n'] == len(scored)
    assert metrics['result']['micro'] == 1.0 and metrics['unparsed_rate'] == 0.0
    assert metrics['config'] == dict(
        sample='test_mini_100', split='test', align=True, slices=3, img_size=64, max_series=2, model_id='fake/vqa'
    )
    run_dir = os.path.join(fresh_paths.runs_dir, 'fake_vqa', 'tester_deneme_testmini')
    assert sorted(os.listdir(run_dir)) == ['config.json', 'metrics.json', 'predictions.jsonl']
    calls, loads = model.calls, model.loads
    again = make_exp(project, fresh_paths, model='fake_vqa').run(model)  # kopma sonrası: hepsi kayıtlı
    assert (model.calls, model.loads) == (calls, loads) and again['result'] == metrics['result']


def test_pathway1_model_by_registry_name(project, fresh_paths):
    exp = make_exp(project, fresh_paths, model='fake_vqa', run_name='kayit_adi')
    assert exp.run()['model'] == 'fake_vqa'


def test_pathway2_study_reports(project, fresh_paths):
    answerer = FakeAnswerer()
    exp = make_exp(project, fresh_paths, answerer=answerer, model='fake_study')
    model = FakeStudy()
    FakeStudy.loads = 0
    first = exp.preview(model)
    assert first.endswith('.done, flair-raw-axi.nii.gz, t2w-raw-axi.nii.gz')
    reports = exp.generate_reports(model)
    archives = {a for r in exp.records for a in (r['images']['prior_archive'], r['images']['current_archive'])}
    assert set(reports) == archives
    metrics = exp.run(model)
    assert not hasattr(model, 'generator')  # cevaplayıcıdan önce bellekten atıldı
    assert metrics['config']['answerer'] == 'fake/answerer' and metrics['config']['model_id'] == 'fake/study'
    assert 'PRIOR STUDY FINDINGS:' in answerer.prompts[0] and 'CURRENT STUDY FINDINGS:' in answerer.prompts[0]
    assert FakeStudy.loads == 1
    store = os.path.join(fresh_paths.runs_dir, 'fake_study', 'tester_deneme_testmini', 'generated_reports.json')
    assert json.load(open(store)) == reports
    # Kopma sonrası: raporlar kayıtlı, model hiç yüklenmez
    make_exp(project, fresh_paths, answerer=FakeAnswerer(), model='fake_study').run(FakeStudy())
    assert FakeStudy.loads == 1


def test_pathway2_pair_reports(project, fresh_paths):
    answerer = FakeAnswerer()
    exp = make_exp(project, fresh_paths, answerer=answerer, model='fake_pair')
    metrics = exp.run(FakePair())
    assert metrics['result']['n'] > 0
    assert all('INTERVAL-CHANGE REPORT:\ninterval ' in p and 'PRIOR STUDY' not in p for p in answerer.prompts)


def test_pathway3_measurement(project, fresh_paths):
    exp = make_exp(project, fresh_paths, answerer=FakeAnswerer(), model='fake_measure')
    reports = exp.generate_reports(FakeMeasure())
    assert set(reports.values()) <= {'1 series', '2 series'}
    assert exp.run(FakeMeasure())['result']['n'] > 0


def test_model_name_mismatch_warns(project, fresh_paths, caplog):
    exp = make_exp(project, fresh_paths, model='fake_pair')
    with pytest.raises(TypeError, match='rapor üreten'):
        exp.generate_reports(FakeVQA())


def test_volume_and_study_exports(project, fresh_paths):
    exp = make_exp(project, fresh_paths, model='fake_vqa')
    vols = exp.export_pair_volumes()
    assert set(vols) == {r['case_id'] for r in exp.records}
    dirs = exp.export_studies(series_prefixes=['flair'])
    assert all(os.path.exists(os.path.join(d, '.done')) for d in dirs)


def test_run_requires_identity(project, fresh_paths):
    exp = Experiment(ExperimentConfig(slices_per_series=3, img_size=64), fresh_paths, repo_dir=project.repo_dir)
    exp.prepare_images()  # koşu kimliği olmadan da görüntü hazırlanabilir
    with pytest.raises(ValueError, match='config.model boş'):
        exp.run()
    with pytest.raises(ValueError, match='owner'):
        exp.run(FakeVQA())
