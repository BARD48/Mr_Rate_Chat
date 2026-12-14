"""Beş sekans modu: standart sekans çözümü, istenen seriler, istem ve ayar."""

import pytest

from mrvqa.config import ExperimentConfig, five_sequence_budget
from mrvqa.imaging.series import FIVE_SEQUENCES, resolve, wanted_series
from mrvqa.prompts import PromptBuilder

AVAILABLE = [
    'flair-raw-sag',
    'flair-raw-axi',
    't1w-raw-sag',
    't1w-raw-axi',
    't1w-raw-sag-2',
    't1w-raw-cor-2',
    't1w-raw-axi-3',
    't2w-raw-axi-2',
    't2w-raw-cor',
]


def test_standard_requests_pick_one_series_per_sequence():
    got = {s: resolve(s, AVAILABLE) for s in FIVE_SEQUENCES}
    assert got == {
        'std-t1pre': 't1w-raw-axi',  # eksiz = kontrastsız, eksenel önce
        'std-t1c': 't1w-raw-cor-2',  # -2, -3'ten önce; koronal, sagittalden önce
        'std-t2': 't2w-raw-cor',  # eksiz seri, tekrar çekimden önce
        'std-flair': 'flair-raw-axi',
        'std-swi': None,  # çalışmada yok: başka sekansla doldurulmaz
    }


def test_contrast_state_never_falls_back():
    assert resolve('std-t1c', ['t1w-raw-axi', 't1w-raw-sag']) is None
    assert resolve('std-t1pre', ['t1w-raw-axi-2']) is None
    assert resolve('std-t1c', ['t1w-raw-axi-3']) == 't1w-raw-axi-3'


def test_question_mode_resolution_is_unchanged():
    assert resolve('t1w-raw-axi-2', ['t1w-raw-axi']) == 't1w-raw-axi'
    assert resolve('swi-raw-axi', ['t1w-raw-axi']) is None


def test_wanted_series_ignores_the_record_in_five_mode():
    rec = {'images': {'relevant_series': ['flair-raw-axi']}, 'sequence_focus': ['FLAIR']}
    assert wanted_series(rec, 2, 'five') == list(FIVE_SEQUENCES)
    assert wanted_series(rec, 2) == ['flair-raw-axi']


def test_config_validates_and_keeps_old_run_config():
    base = dict(owner='baha', model='qwen3vl_lora', run_name='x_valmini', split='val', sample='val_mini_50')
    assert 'series_mode' not in ExperimentConfig(**base).run_config('s')
    assert ExperimentConfig(**base, series_mode='five').run_config('s')['series_mode'] == 'five'
    with pytest.raises(ValueError, match='series_mode'):
        ExperimentConfig(**base, series_mode='all')


@pytest.mark.parametrize(('gpu_gb', 'slices', 'images'), [(15, 2, 20), (22.5, 3, 30), (40, 5, 50), (80, 5, 50)])
def test_budget_scales_with_gpu_memory(gpu_gb, slices, images):
    b = five_sequence_budget(gpu_gb)
    assert (b['slices_per_series'], b['max_images']) == (slices, images)
    assert b['max_tokens'] > images * 166


def _texts(views):
    rec = {
        'question': 'Is there a new lesion?',
        'question_type': 'new_finding',
        'interval_days': 90,
        'images': {},
    }
    msgs, images = PromptBuilder({'new_finding': ['yes', 'no']}).chat(rec, views)
    content = msgs[-1]['content']
    return [c['text'] for c in content if c['type'] == 'text'], images


def test_prompt_names_sequences_and_lists_missing_ones():
    views = [('std-t1c', ['p0.png'], ['c0.png'], True), ('std-flair', ['p1.png'], ['c1.png'], False)]
    texts, images = _texts(views)
    joined = ' '.join(texts)
    assert 'post-contrast T1' in joined and 'FLAIR' in joined and 'std-' not in joined
    assert 'Not available in one or both studies: pre-contrast T1, T2, SWI.' in texts
    assert images == ['p0.png', 'c0.png', 'p1.png', 'c1.png']


def test_question_mode_prompt_has_no_missing_note():
    texts, _ = _texts([('flair-raw-axi', ['p.png'], ['c.png'], True)])
    assert not any('Not available' in t for t in texts)
    assert any('flair-raw-axi' in t for t in texts)


def test_five_mode_end_to_end_on_synthetic_project(project, fresh_paths):
    from mrvqa.imaging import MRIPreparer

    prep = MRIPreparer(
        fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=2, img_size=64, align=True, series_mode='five'
    )
    rec = next(r for r in project.records['test'] if r['case_id'].startswith('3_'))
    assert prep.wanted_series(rec) == list(FIVE_SEQUENCES)
    assert prep.prepare([rec], workers=2) == []
    views = prep.views(rec)
    shown = [v[0] for v in views]
    assert shown and set(shown) <= set(FIVE_SEQUENCES)
    assert 'std-swi' not in shown  # sentetik çalışmalarda SWI yok
    assert all(len(v[1]) == len(v[2]) == 2 for v in views)
    msgs, images = PromptBuilder({rec['question_type']: ['a', 'b']}).chat(rec, views)
    assert len(images) == 4 * len(views)
    assert any('Not available in one or both studies' in c.get('text', '') for c in msgs[-1]['content'])


# ---------------------------------------------------------------- gereken sekans, sekans düşürme, sekans çıkarma
def test_key_sequences_from_focus_and_relevant_series():
    from mrvqa.imaging.series import key_sequences

    assert key_sequences({'sequence_focus': 'FLAIR'}) == ['std-flair']
    assert key_sequences({'sequence_focus': 'T2', 'requires_contrast': True}) == ['std-t1c', 'std-t2']
    rec = {
        'sequence_focus': 'multiple',
        'images': {'relevant_series': ['flair-raw-sag', 't1w-raw-axi-2', 't1w-raw-axi']},
    }
    assert key_sequences(rec) == ['std-t1pre', 'std-t1c', 'std-flair']
    assert key_sequences({'sequence_focus': 'multiple', 'images': {}}) == []


def test_training_target_names_key_sequences_and_flags_missing():
    rec = {
        'question': 'Is there new enhancement?',
        'question_type': 'new_finding',
        'answer_label': 'yes',
        'answer': 'A new enhancing nodule.',
        'sequence_focus': 'multiple',
        'requires_contrast': True,
        'images': {'relevant_series': ['flair-raw-axi']},
    }
    views = [('std-flair', ['p.png'], ['c.png'], True)]
    pb = PromptBuilder({'new_finding': ['yes', 'no']}, key_sequences=True)
    msgs, _ = pb.chat(rec, views, with_answer=True)
    assert 'Key sequences' in msgs[0]['content'][0]['text']
    target = msgs[-1]['content'][0]['text']
    assert target == 'Label: yes\nKey sequences: post-contrast T1 (not available), FLAIR\nA new enhancing nodule.'
    assert pb.parse(target, 'new_finding') == 'yes'
    # kapalıyken istem ve hedef eskisiyle aynı
    old, _ = PromptBuilder({'new_finding': ['yes', 'no']}).chat(rec, views, with_answer=True)
    assert old[-1]['content'][0]['text'] == 'Label: yes\nA new enhancing nodule.'
    assert 'Key sequences' not in old[0]['content'][0]['text']


def test_parse_sequences():
    from mrvqa.prompts import parse_sequences

    text = 'Label: yes\nKey sequences: post-contrast T1 (not available), FLAIR, SWI\nBecause...'
    assert parse_sequences(text) == {'std-t1c': False, 'std-flair': True, 'std-swi': True}
    assert parse_sequences('Key sequence: T1c, pre-contrast T1, T2') == {
        'std-t1c': True,
        'std-t1pre': True,
        'std-t2': True,
    }
    assert parse_sequences('Label: no\nStable.') is None


def test_sequence_dropout_keeps_key_and_is_deterministic():
    from mrvqa.imaging.series import sequence_dropout

    views = [(s, ['p'], ['c'], True) for s in FIVE_SEQUENCES]
    assert sequence_dropout(views, 0.0, 1) == views
    for seed in range(40):
        out = sequence_dropout(views, 1.0, seed, keep=['std-t1c'])
        assert len(out) == 4 and 'std-t1c' in [v[0] for v in out]
        assert out == sequence_dropout(views, 1.0, seed, keep=['std-t1c'])
    assert len({tuple(v[0] for v in sequence_dropout(views, 1.0, s)) for s in range(40)}) > 1
    assert sequence_dropout(views[:1], 1.0, 1) == views[:1]  # en az bir sekans kalır
    assert sequence_dropout(views, 1.0, 1, keep=FIVE_SEQUENCES) == views


def test_drop_sequences_config_and_views(project, fresh_paths):
    from mrvqa.imaging import MRIPreparer

    base = dict(owner='baha', model='qwen3vl_lora', run_name='x_valmini', split='val', sample='val_mini_50')
    cfg = ExperimentConfig(**base, series_mode='five', drop_sequences=('FLAIR', 'std-swi'), key_sequences=True)
    assert cfg.drop_sequences == ('std-flair', 'std-swi')
    rc = cfg.run_config('s')
    assert rc['drop_sequences'] == ['std-flair', 'std-swi'] and rc['key_sequences'] is True
    assert not {'drop_sequences', 'key_sequences'} & set(ExperimentConfig(**base, series_mode='five').run_config('s'))
    with pytest.raises(ValueError, match='five'):
        ExperimentConfig(**base, drop_sequences=('T2',))
    with pytest.raises(ValueError, match='bilinmeyen sekans'):
        ExperimentConfig(**base, series_mode='five', drop_sequences=('DWI',))

    prep = MRIPreparer.from_config(
        ExperimentConfig(**base, series_mode='five', drop_sequences=('FLAIR',), slices_per_series=2, img_size=64),
        fresh_paths,
    )
    rec = next(r for r in project.records['test'] if r['case_id'].startswith('3_'))
    prep.prepare([rec], workers=1)
    views = prep.views(rec)
    assert views and 'std-flair' not in [v[0] for v in views]
    msgs, _ = PromptBuilder({}).chat(rec, views)
    assert any('FLAIR' in c.get('text', '') and 'Not available' in c.get('text', '') for c in msgs[-1]['content'])


def test_sequence_breakdown():
    from mrvqa.evaluate import sequence_breakdown

    recs = [
        dict(qa_id='a', question_type='new_finding', answer_label='yes', sequence_focus='T1c'),
        dict(qa_id='b', question_type='new_finding', answer_label='no', sequence_focus='T1c'),
        dict(qa_id='c', question_type='stability', answer_label='stable', sequence_focus='FLAIR'),
    ]
    rows = {
        'a': dict(pred_label='yes', raw='Label: yes\nKey sequences: post-contrast T1\n...'),
        'b': dict(pred_label='yes', raw='Label: yes\nKey sequences: post-contrast T1 (not available)\n...'),
        'c': dict(pred_label='stable', raw='Label: stable\nKey sequences: T2\n...'),
    }
    shown = {'a': ['std-t1c', 'std-flair'], 'b': ['std-flair'], 'c': ['std-flair']}
    sb = sequence_breakdown(recs, rows, lambda r: shown[r['qa_id']])
    assert sb['key_available'] == dict(correct=2, n=2, accuracy=1.0)
    assert sb['key_missing'] == dict(correct=0, n=1, accuracy=0.0)
    assert sb['by_focus']['T1c']['accuracy'] == 0.5
    assert sb['key_naming'] == dict(n=3, exact=2, overlap=2, missing_n=1, flagged=1)
