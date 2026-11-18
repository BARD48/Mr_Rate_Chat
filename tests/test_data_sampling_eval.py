"""Veri okuma, örneklem ve değerlendirme."""

from __future__ import annotations

import gzip
import json
import os

import pytest
from _synth import fake_records

from mrvqa import data, evaluate, sampling


def test_load_split_plain_and_gz(tmp_path):
    recs = fake_records(3)
    (tmp_path / 'qa_val.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs) + '\n')
    with gzip.open(tmp_path / 'qa_train.jsonl.gz', 'wt', encoding='utf-8') as f:
        f.write(''.join(json.dumps(r) + '\n' for r in recs))
    assert data.load_split(str(tmp_path), 'val') == recs
    assert data.load_split(str(tmp_path), 'train') == recs
    with pytest.raises(FileNotFoundError):
        data.load_split(str(tmp_path), 'test')


def test_labels_majority_and_model_input():
    recs = fake_records()
    labels = data.allowed_labels(recs)
    assert labels['interval_change'] == ['increased', 'no']
    assert data.majority_labels(recs)['interval_change'] == 'increased'
    assert not set(data.ANSWER_FIELDS) & set(data.model_input(recs[0]))
    assert data.model_input(recs[0])['question'] == recs[0]['question']


def test_describe_splits():
    text = data.describe_splits({'test': fake_records(4)})
    assert text.startswith('test :')
    assert '4 çift' in text


def test_sampling_is_deterministic_and_pair_level():
    recs = fake_records()
    a = sampling.make_sample(recs, 10, seed=1)
    assert a == sampling.make_sample(recs, 10, seed=1)
    assert len(a) == 10
    sel = sampling.select(recs, a)
    assert {r['case_id'] for r in sel} == set(a)
    assert len(sel) == sum(1 for r in recs if r['case_id'] in set(a))  # bir çiftin bütün soruları gelir


def test_stratified_covers_rare_types():
    recs = fake_records()
    ids = sampling.make_sample(recs, 6, strategy='stratified', seed=3)
    types = {r['question_type'] for r in sampling.select(recs, ids)}
    assert {'surgical_status', 'differential_reasoning'} <= types


def test_filters_and_unknown_strategy():
    recs = fake_records()
    ids = sampling.make_sample(recs, 100, distractor=True)
    assert all(int(c.split('_')[0]) % 5 == 0 for c in ids)
    assert len(sampling.make_sample(recs, 100, min_interval_days=125)) == 5
    with pytest.raises(ValueError):
        sampling.make_sample(recs, 3, strategy='yok')


def test_save_load_sample(tmp_path):
    p = sampling.save_sample(['a', 'b'], os.path.join(tmp_path, 's', 'x'), seed=1, strategy='random')
    assert sampling.load_sample(p) == ['a', 'b']
    assert sampling.load_sample(p[:-4]) == ['a', 'b']
    assert json.load(open(p[:-4] + '.json'))['n_pairs'] == 2


def test_score_excludes_open_ended_and_counts_missing():
    recs = fake_records()
    perfect = {r['qa_id']: str(r['answer_label']) for r in recs}
    res = evaluate.score(recs, perfect)
    assert (res['micro'], res['macro'], res['missing']) == (1.0, 1.0, 0)
    assert 'differential_reasoning' not in res['per_type']
    res = evaluate.score(recs, {})
    assert res['micro'] == 0.0
    assert res['missing'] == res['n']


def test_baseline_and_report():
    recs = fake_records()
    base = evaluate.baseline(recs, recs)
    assert 0 < base['micro'] < 1
    text = evaluate.report(base, base, 'başlık')
    assert text.splitlines()[0].startswith('başlık |')
    assert 'mikro doğruluk' in text and '(taban' in text


def test_read_predictions_skips_broken_lines(tmp_path):
    p = tmp_path / 'p.jsonl'
    p.write_text('{"qa_id": "a", "pred_label": " Left "}\n{"qa_id": "b", "pred_label": null}\n{"qa_id": "c", "pr')
    assert evaluate.read_predictions(str(p)) == {'a': 'left', 'b': None}


def test_cli_and_sample_baselines(project, tmp_path, capsys):
    evaluate.main(['--qa-dir', project.qa_dir, '--baseline'])
    assert 'en sık etiket tabanı' in capsys.readouterr().out
    pred = tmp_path / 'p.jsonl'
    pred.write_text(
        ''.join(
            json.dumps({'qa_id': r['qa_id'], 'pred_label': r['answer_label']}) + '\n' for r in project.records['val']
        )
    )
    out = tmp_path / 'ev.json'
    evaluate.main([str(pred), '--qa-dir', project.qa_dir, '--split', 'val', '--out', str(out)])
    assert json.loads(out.read_text())['result']['micro'] == 1.0
    text = evaluate.sample_baselines(data.load_all(project.qa_dir), project.samples_dir)
    names = [line.split()[0] for line in text.splitlines()]
    assert names == ['test_mini_100', 'test_pilot_50', 'val_mini_50']  # train örneklemleri atlanır
