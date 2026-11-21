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
