"""Soru-cevap kayıtlarını okuma ve setten türetilen sabitler (izin verilen etiketler, en sık etiket tabanı)."""

from __future__ import annotations

import collections
import gzip
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

Record = dict[str, Any]
Labels = dict[str, list[str]]

SPLITS = ('train', 'val', 'test')
#: Etiketi "see_answer": etiket doğruluğuna katılmaz.
OPEN_ENDED = {'differential_reasoning'}
#: Cevabı içerdiği için modele asla girdi olarak verilmeyecek alanlar.
ANSWER_FIELDS = ('answer', 'answer_label', 'answer_label_original', 'evidence', 'audit', 'measurement', 'location')


def load_split(qa_dir: str, split: str) -> list[Record]:
    """`qa_<split>.jsonl` ya da `qa_<split>.jsonl.gz` okur."""
    path = os.path.join(qa_dir, f'qa_{split}.jsonl')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    if os.path.exists(path + '.gz'):
        with gzip.open(path + '.gz', 'rt', encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    raise FileNotFoundError(path + '(.gz)')


def load_all(qa_dir: str, splits: Sequence[str] = SPLITS) -> dict[str, list[Record]]:
    """Bölüm adı -> kayıtlar."""
    return {s: load_split(qa_dir, s) for s in splits}


def by_case(records: Iterable[Record]) -> dict[str, list[Record]]:
    """Çalışma çifti (case_id) -> o çiftin kayıtları (dosyadaki sırayla)."""
    d: dict[str, list[Record]] = collections.defaultdict(list)
    for r in records:
        d[r['case_id']].append(r)
    return dict(d)


def allowed_labels(records: Iterable[Record]) -> Labels:
    """Soru türü -> izin verilen etiketler (bütün setten). İstemde ve cevap ayrıştırmada kullanılır."""
    labels: dict[str, set[str]] = collections.defaultdict(set)
    for r in records:
        labels[r['question_type']].add(str(r['answer_label']))
    return {k: sorted(v) for k, v in labels.items()}


def majority_labels(train_records: Iterable[Record]) -> dict[str, str]:
    """Her soru türü için train'deki en sık etiket (taban)."""
    c: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in train_records:
        c[r['question_type']][str(r['answer_label'])] += 1
    return {q: cnt.most_common(1)[0][0] for q, cnt in c.items()}


def model_input(record: Mapping[str, Any]) -> Record:
    """Bir kaydın modele verilebilecek kısmı: cevap içeren alanlar çıkarılmış kopya."""
    return {k: v for k, v in record.items() if k not in ANSWER_FIELDS}


def describe_splits(splits: Mapping[str, Sequence[Record]]) -> str:
    """Her bölüm için soru, çift ve hasta sayısı (ortak hazırlık notebook'undaki özet)."""
    lines = []
    for sp, rs in splits.items():
        n_cases = len({r['case_id'] for r in rs})
        n_patients = len({r['patient_uid'] for r in rs})
        lines.append(f'{sp:5s}: {len(rs):6d} soru, {n_cases:5d} çift, {n_patients:5d} hasta')
    return '\n'.join(lines)
