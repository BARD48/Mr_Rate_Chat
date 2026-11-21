"""Ortak değerlendirme. Bütün modeller bununla ölçülür; sonuçlar ancak böyle karşılaştırılabilir.

Kural: ölçü answer_label doğruluğu; differential_reasoning (açık uçlu) hariç; eksik tahmin yanlış sayılır;
mikro (genel) ve makro (soru türü ortalaması) doğruluk raporlanır; her zaman en sık etiket tabanıyla birlikte.

Komut satırı:
    python -m mrvqa.evaluate tahminler.jsonl --qa-dir <klasör> [--split test] [--sample samples/test_mini_100.txt]
    python -m mrvqa.evaluate --baseline --qa-dir <klasör>
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from .data import OPEN_ENDED, Record, load_split, majority_labels
from .sampling import load_sample, select

Result = dict[str, Any]


def read_predictions(path: str) -> dict[str, str | None]:
    """{qa_id: pred_label}; bozuk (yarım yazılmış) satırlar atlanır."""
    out: dict[str, str | None] = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            p = r.get('pred_label')
            out[r['qa_id']] = str(p).strip().lower() if p is not None else None
    return out


def read_rows(path: str) -> dict[str, dict[str, Any]]:
    """{qa_id: predictions.jsonl satırı}; bozuk satırlar atlanır."""
    out: dict[str, dict[str, Any]] = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            out[r['qa_id']] = r
    return out


def sequence_breakdown(
    gold_records: Sequence[Record],
    rows: Mapping[str, Mapping[str, Any]],
    shown_of: Callable[[Record], Collection[str]],
) -> Result:
    """Beş sekans modu için ek ölçüm (ana ölçüyü değiştirmez).

    rows: `read_rows(predictions.jsonl)`; shown_of(record): modele verilen standart sekanslar
    (ör. `lambda r: [v[0] for v in exp.prep.views(r)]`).

    - `key_available` / `key_missing`: sorunun gerektirdiği sekansların hepsi verildiğinde ve en az biri
      eksikken doğruluk.
    - `by_focus`: `sequence_focus` değerine göre doğruluk.
    - `key_naming`: modelin 'Key sequences:' satırı kayıttaki sekanslarla ne kadar örtüşüyor (`exact` tam aynı,
      `overlap` en az biri ortak) ve eksik bir anahtar sekansı '(not available)' diye işaretleme oranı (`flagged`).
    """
    from .imaging.series import key_sequences
    from .prompts import parse_sequences

    def acc(d: dict[str, int]) -> dict[str, Any]:
        return dict(d, accuracy=round(d['correct'] / d['n'], 4) if d['n'] else None)

    avail = {k: dict(correct=0, n=0) for k in ('key_available', 'key_missing')}
    focus: dict[str, dict[str, int]] = collections.defaultdict(lambda: dict(correct=0, n=0))
    naming = dict(n=0, exact=0, overlap=0, missing_n=0, flagged=0)
    for r in gold_records:
        keys = set(key_sequences(r))
        if r['question_type'] in OPEN_ENDED or not keys:
            continue
        row = rows.get(r['qa_id'], {})
        pred = row.get('pred_label')
        ok = pred is not None and str(pred).strip().lower() == str(r['answer_label']).lower()
        lost = keys - set(shown_of(r))
        for g in (avail['key_missing' if lost else 'key_available'], focus[str(r.get('sequence_focus'))]):
            g['n'] += 1
            g['correct'] += ok
        named = parse_sequences(row.get('raw'))
        if named is not None:
            naming['n'] += 1
            naming['exact'] += set(named) == keys
            naming['overlap'] += bool(set(named) & keys)
            if lost:
                naming['missing_n'] += 1
                naming['flagged'] += any(named.get(s) is False for s in lost)
    return dict(
        {k: acc(v) for k, v in avail.items()},
        by_focus={k: acc(v) for k, v in sorted(focus.items())},
        key_naming=naming,
    )


def score(gold_records: Sequence[Record], pred: Mapping[str, str | None]) -> Result:
    """gold_records: değerlendirilecek kayıtlar; pred: {qa_id: etiket}. Sonuç sözlüğü döner."""
    gold = [r for r in gold_records if r['question_type'] not in OPEN_ENDED]
    by: dict[str, dict[str, int]] = collections.defaultdict(lambda: dict(correct=0, n=0, missing=0))
    for r in gold:
        p = pred.get(r['qa_id'])
        b = by[r['question_type']]
        b['n'] += 1
        b['missing'] += p is None
        b['correct'] += p == str(r['answer_label']).lower()
    per_type = {q: dict(v, accuracy=round(v['correct'] / v['n'], 4)) for q, v in by.items()}
    n = sum(v['n'] for v in by.values())
    return dict(
        n=n,
        micro=round(sum(v['correct'] for v in by.values()) / max(n, 1), 4),
        macro=round(sum(v['accuracy'] for v in per_type.values()) / max(len(per_type), 1), 4),
        missing=sum(v['missing'] for v in by.values()),
        per_type=per_type,
    )


def baseline(gold_records: Sequence[Record], train_records: Sequence[Record]) -> Result:
    """En sık etiket tabanı: her soru türü için train'deki en sık etiketi tahmin eder."""
    major = majority_labels(train_records)
    return score(gold_records, {r['qa_id']: major.get(r['question_type']) for r in gold_records})


def report(result: Result, base: Result | None = None, title: str = '') -> str:
    """Soru türü tablosu ve mikro/makro doğruluk (varsa tabanla birlikte)."""
    lines = [
        f'{title} | {result["n"]} soru (differential_reasoning hariç), eksik tahmin {result["missing"]}',
        f'{"soru türü":24s} {"n":>6s} {"doğruluk":>9s}' + (f' {"taban":>7s}' if base else ''),
    ]
    for q, v in sorted(result['per_type'].items(), key=lambda kv: -kv[1]['n']):
        lines.append(
            f'{q:24s} {v["n"]:6d} {v["accuracy"]:9.3f}' + (f' {base["per_type"][q]["accuracy"]:7.3f}' if base else '')
        )
    lines.append(f'\nmikro doğruluk: {result["micro"]:.3f}' + (f'   (taban {base["micro"]:.3f})' if base else ''))
    lines.append(f'makro doğruluk: {result["macro"]:.3f}' + (f'   (taban {base["macro"]:.3f})' if base else ''))
    return '\n'.join(lines)


def sample_baselines(splits: Mapping[str, Sequence[Record]], samples_dir: str) -> str:
    """`samples/` altındaki val ve test örneklemlerinin en sık etiket tabanları (train örneklemleri atlanır)."""
    lines = []
    for f in sorted(glob.glob(os.path.join(samples_dir, '*.txt'))):
        name = os.path.basename(f)[:-4]
        sp = 'val' if name.startswith('val') else ('train' if name.startswith('train') else 'test')
        if sp == 'train':
            continue
        recs = select(splits[sp], load_sample(f))
        b = baseline(recs, splits['train'])
        lines.append(f'{name:16s} {sp:5s} {len(recs):5d} soru   taban mikro {b["micro"]:.3f}  makro {b["macro"]:.3f}')
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Komut satırı girişi (`python -m mrvqa.evaluate` ya da `mrvqa-evaluate`)."""
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='Tahmin dosyasını ortak kurala göre ölçer.')
    ap.add_argument('pred', nargs='?')
    ap.add_argument('--qa-dir', required=True)
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--sample', help='örneklem dosyası (case_id listesi); verilmezse bölümün tamamı')
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--out', help='sonucu JSON olarak yaz')
    a = ap.parse_args(argv)
    gold = load_split(a.qa_dir, a.split)
    if a.sample:
        keep = set(load_sample(a.sample))
        gold = [r for r in gold if r['case_id'] in keep]
    base = baseline(gold, load_split(a.qa_dir, 'train'))
    if a.baseline:
        res, title = base, 'en sık etiket tabanı (train)'
    elif a.pred:
        res, title = score(gold, read_predictions(a.pred)), os.path.basename(a.pred)
    else:
        ap.error('tahmin dosyası ya da --baseline ver')
    print(report(res, None if a.baseline else base, f'{title} | {a.split}' + (f' | {a.sample}' if a.sample else '')))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(dict(result=res, baseline=base, split=a.split, sample=a.sample), f, ensure_ascii=False, indent=1)
            f.write('\n')


if __name__ == '__main__':
    main()
