"""Sonuç tablosu üretimi."""

from __future__ import annotations

import json
import os

from mrvqa import leaderboard


def _metrics(root, model, owner, run, macro, sample='test_mini_100'):
    d = os.path.join(root, 'models', model, 'results', f'{owner}_{run}')
    os.makedirs(d)
    m = dict(
        model=model,
        owner=owner,
        run=run,
        split='test',
        sample=sample,
        date='2026-11-18',
        result=dict(n=100, micro=macro + 0.01, macro=macro),
        baseline=dict(micro=0.54, macro=0.52),
        unparsed_rate=0.02,
    )
    with open(os.path.join(d, 'metrics.json'), 'w') as f:
        json.dump(m, f)


def test_empty(tmp_path):
    text = leaderboard.render(leaderboard.collect(str(tmp_path)))
    assert 'Henüz sonuç yok' in text


def test_grouped_and_sorted(tmp_path, capsys):
    _metrics(tmp_path, 'medgemma_1_5', 'ibrahim', 'zeroshot_testmini', 0.50)
    _metrics(tmp_path, 'qwen3vl_lora', 'baha', 'lora_testmini', 0.61)
    _metrics(tmp_path, 'braindiff', 'yusuf_demiray', 'interval_val', 0.40, sample=None)
    leaderboard.main(str(tmp_path))
    text = (tmp_path / 'results' / 'LEADERBOARD.md').read_text(encoding='utf-8')
    assert '## test_mini_100 (test, 100 soru) · taban mikro 0.54 / makro 0.52' in text
    assert '## test (tamamı)' in text
    row = {m: line for line in text.splitlines() for m in ('qwen3vl_lora', 'medgemma_1_5') if f'| {m} |' in line}
    assert row['qwen3vl_lora'].startswith('| 1 |') and '✅' in row['qwen3vl_lora'] and '2.0%' in row['qwen3vl_lora']
    assert row['medgemma_1_5'].startswith('| 2 |') and '| — |' in row['medgemma_1_5']
    assert '3 sonuç, 2 örneklem' in capsys.readouterr().out


def test_repo_leaderboard_is_up_to_date():
    """Repodaki results/LEADERBOARD.md betiğin ürettiğiyle aynı olmalı (elle düzenlenmez)."""
    root = leaderboard.REPO_ROOT
    expected = leaderboard.render(leaderboard.collect(root))
    with open(os.path.join(root, 'results', 'LEADERBOARD.md'), encoding='utf-8') as f:
        assert f.read() == expected
