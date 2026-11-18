"""Eski adlar çalışmaya devam eder, yeni adlarla aynı sonucu verir ve DeprecationWarning verir."""

from __future__ import annotations

import pytest
from _synth import fake_records

from mrvqa import MRIPreparer, PromptBuilder, prompts

LABELS = {'interval_change': ['increased', 'no'], 'resolution': ['partially_resolved', 'persistent', 'resolved']}
VIEWS = [('flair-raw-axi', ['p'], ['c'], True)]


def test_prompt_functions():
    r = fake_records(1)[0]
    pb = PromptBuilder(LABELS)
    with pytest.warns(DeprecationWarning, match='prompts.chat_messages eskidi'):
        assert prompts.chat_messages(r, VIEWS, LABELS, with_answer=True) == pb.chat(r, VIEWS, with_answer=True)
    with pytest.warns(DeprecationWarning):
        assert prompts.text_only_prompt(r, LABELS, 'P', 'C') == pb.report_answer(r, 'P', 'C')
    with pytest.warns(DeprecationWarning):
        assert prompts.question_text(r, LABELS) == pb.question(r)
    with pytest.warns(DeprecationWarning):
        assert prompts.parse_label('It is partially_resolved now', 'resolution', LABELS) == 'partially_resolved'


def test_mri_module_names():
    from mrvqa import mri
    from mrvqa.imaging import series

    with pytest.warns(DeprecationWarning, match='mrvqa.mri.resolve'):
        assert mri.resolve is series.resolve
    with pytest.warns(DeprecationWarning):
        assert mri.ALIGNED_NOTE == prompts.ALIGNED_NOTE
    with pytest.raises(AttributeError):
        mri.yok_boyle_bir_ad  # noqa: B018


def test_mriprep_is_a_preparer_with_old_attributes(project, fresh_paths):
    from mrvqa.mri import MRIPrep

    with pytest.warns(DeprecationWarning, match='MRIPrep eskidi'):
        prep = MRIPrep(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True)
    assert isinstance(prep, MRIPreparer)
    rec = next(r for r in project.records['test'] if r['case_id'].startswith('0_'))
    assert prep.prepare([rec], workers=1) == []
    assert prep.PAIR is prep.pair_slices and prep.SL is prep.study_slices
    assert prep.PAIR[rec['case_id']]['flair-raw-axi']['qc']['ok']
    assert (prep.cache, prep.seed, prep.max_rot, prep.max_shift, prep.min_gain) == (
        fresh_paths.cache_dir,
        20261118,
        30.0,
        80.0,
        -0.01,
    )
