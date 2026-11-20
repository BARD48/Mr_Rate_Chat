"""ExperimentConfig, model sözleşmesi ve kayıt defteri, Run."""

from __future__ import annotations

import json
import os

import pytest
from _synth import fake_records

from mrvqa import (
    BaseModel,
    ExperimentConfig,
    MeasurementModel,
    PairReportModel,
    Run,
    StudyReportModel,
    VQAModel,
    available_models,
    create_model,
    get_model,
    register,
)


# ---------------------------------------------------------------------------- config
def test_config_defaults_match_notebook_defaults():
    cfg = ExperimentConfig(owner='adin', model='model_adi', run_name='zeroshot_testmini')
    assert (cfg.split, cfg.sample, cfg.align, cfg.slices_per_series, cfg.img_size, cfg.max_series) == (
        'test',
        'test_mini_100',
        True,
        5,
        384,
        2,
    )
    assert cfg.run_id == 'adin_zeroshot_testmini'
    assert list(cfg.run_config('s', model_id='m', answerer='a')) == [
        'sample',
        'split',
        'align',
        'slices',
        'img_size',
        'max_series',
        'model_id',
        'answerer',
    ]


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(split='dev'),
        dict(owner='Yusuf'),
        dict(owner='ibrahim çelik'),
        dict(model='MedGemma'),
        dict(run_name='a b'),
        dict(split='test', sample='val_mini_50'),
        dict(slices_per_series=0),
        dict(label_splits=('train', 'x')),
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)


def test_config_custom_sample_and_missing_identity():
    cfg = ExperimentConfig(sample='ibrahim_t1c_100')  # örneklem adı bölümle başlamıyorsa denetlenmez
    with pytest.raises(ValueError, match='owner, model, run_name'):
        cfg.require_run_identity()


# ---------------------------------------------------------------------------- modeller
class _Dummy(VQAModel):
    model_id = 'dummy/v1'
    max_new_tokens = 80

    def load(self, ctx):
        self.weights = object()

    def predict(self, record, ctx):
        return 'Label: x'


def test_register_create_and_overrides():
    cls = register('dummy_test')(_Dummy)
    assert cls.name == 'dummy_test' and get_model('dummy_test') is _Dummy
    assert 'dummy_test' in available_models()
    m = create_model('dummy_test', max_new_tokens=5)
    assert m.max_new_tokens == 5 and _Dummy.max_new_tokens == 80
    with pytest.raises(AttributeError):
        _Dummy(yok=1)
    with pytest.raises(KeyError, match='kayıtlı değil'):
        get_model('yok_boyle_bir_model')
    with pytest.raises(ValueError):
        register('Bad Name')
    with pytest.raises(TypeError):
        register('not_a_model')(dict)


def test_abstract_methods_are_enforced():
    class Incomplete(VQAModel):
        pass

    with pytest.raises(TypeError):
        Incomplete()
    with pytest.raises(TypeError):
        StudyReportModel()


def test_load_unload_lifecycle():
    m = _Dummy()
    m.ensure_loaded(ctx=None)
    w = m.weights
    m.ensure_loaded(ctx=None)
    assert m.weights is w  # ikinci kez yüklenmez
    m.unload()
    assert not hasattr(m, 'weights') and not m._loaded
    assert m.run_config() == {'model_id': 'dummy/v1'}


def test_report_units():
    recs = fake_records(4)

    class Study(StudyReportModel):
        def generate_study_report(self, archive, ctx):
            return archive

    class Pair(PairReportModel):
        def generate_pair_report(self, record, ctx):
            return record['case_id']

    units = Study().report_units(recs)
    assert [k for k, _ in units] == sorted(
        {a for r in recs for a in (r['images']['prior_archive'], r['images']['current_archive'])}
    )
    pair_units = Pair().report_units(recs)
    assert [k for k, _ in pair_units] == sorted({r['case_id'] for r in recs})
    assert all(rec['case_id'] == k for k, rec in pair_units)
    assert Study.pathway == Pair.pathway == 2 and VQAModel.pathway == 1


def test_measurement_model_composes_measure_and_describe():
    class Tumor(MeasurementModel):
        def measure(self, archive, ctx):
            return {'volume_ml': 12.5}

        def describe(self, measurements, archive, ctx):
            return f'{archive}: {measurements["volume_ml"]} ml'

    assert Tumor().generate_study_report('a.zip', None) == 'a.zip: 12.5 ml'
    assert Tumor.pathway == 3 and issubclass(Tumor, BaseModel)


# ---------------------------------------------------------------------------- Run
def test_run_resume_and_finish(tmp_path):
    recs, train = fake_records(), fake_records(split='train')
    run = Run(str(tmp_path), 'dummy', 'baha', 't1', config=dict(x=1))
    for r in recs[:5]:
        run.add(r, 'Label: x', str(r['answer_label']))
    run2 = Run(str(tmp_path), 'dummy', 'baha', 't1')  # "kopma" sonrası
    assert run2.done(recs[0]['qa_id'])
    for r in recs:
        if not run2.done(r['qa_id']):
            run2.add(r, 'Label: x', str(r['answer_label']))
    m = run2.finish(recs, train, sample_name='s', split='val')
    assert m['result']['micro'] == 1.0 and m['sample'] == 's' and m['split'] == 'val'
    assert json.load(open(os.path.join(run2.dir, 'metrics.json')))['run'] == 't1'
    assert json.load(open(os.path.join(run2.dir, 'config.json'))) == {'model': 'dummy', 'owner': 'baha', 'name': 't1'}


def test_last_good_checkpoint_skips_incomplete(tmp_path):
    """Kopma sırasında yarım kalan son checkpoint atlanır, bir öncekinden devam edilir."""
    from mrvqa.runs import CHECKPOINT_FILES, last_good_checkpoint

    for step, complete in ((10, True), (20, True), (30, False)):
        d = tmp_path / f'checkpoint-{step}'
        d.mkdir()
        for name in CHECKPOINT_FILES:
            if complete or name == 'trainer_state.json':
                (d / name).write_text('{}' if name.endswith('.json') else 'x')
    (tmp_path / 'checkpoint-40').mkdir()  # boş klasör
    assert last_good_checkpoint(str(tmp_path)).endswith('checkpoint-20')
    assert last_good_checkpoint(str(tmp_path / 'yok')) is None
