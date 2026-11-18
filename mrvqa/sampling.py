"""Örneklem seçimi. Örneklem her zaman *çalışma çifti* düzeyindedir (bir çiftin bütün soruları birlikte alınır).

Standart örneklemler `samples/` klasöründe; kendi örneklemini `make_sample(...)` ile kurup `save_sample(...)` ile
kaydet ve sonuç raporunda adını yaz. Aynı örneklem dosyasını kullanan sonuçlar birbiriyle karşılaştırılabilir.
"""

from __future__ import annotations

import collections
import json
import os
import random
from collections.abc import Collection, Iterable, Sequence
from typing import Any

from .data import Record, by_case


def make_sample(
    records: Sequence[Record],
    n_pairs: int,
    seed: int = 20261118,
    strategy: str = 'random',
    question_types: Collection[str] | None = None,
    distractor: bool | None = None,
    sequence_focus: Collection[str] | None = None,
    min_interval_days: int | None = None,
) -> list[str]:
    """Çift kimlikleri (case_id) listesi döner.

    strategy:
      'random'     : çiftlerden rastgele n_pairs
      'stratified' : her soru türünden mümkün olduğunca eşit sayıda çift (az görülen türler de örneklemde olsun)
    Filtreler (isteğe bağlı) yalnızca uygun soruları içeren çiftleri bırakır:
      question_types=['interval_change', ...], distractor=True/False, sequence_focus=['T1c', ...], min_interval_days=180
    """

    def keep(r: Record) -> bool:
        return (
            (question_types is None or r['question_type'] in question_types)
            and (distractor is None or bool(r.get('distractor')) == distractor)
            and (sequence_focus is None or r.get('sequence_focus') in sequence_focus)
            and (min_interval_days is None or (r.get('interval_days') or 0) >= min_interval_days)
        )

    cases = dict(by_case([r for r in records if keep(r)]).items())
    ids = sorted(cases)
    rnd = random.Random(seed)
    if n_pairs >= len(ids):
        return ids
    if strategy == 'random':
        return sorted(rnd.sample(ids, n_pairs))
    if strategy == 'stratified':
        by_type: dict[str, list[str]] = collections.defaultdict(list)
        for c in ids:
            for t in {r['question_type'] for r in cases[c]}:
                by_type[t].append(c)
        for lst in by_type.values():
            rnd.shuffle(lst)
        chosen: list[str] = []
        order = sorted(by_type, key=lambda t: len(by_type[t]))  # en az görülen tür önce
        while len(chosen) < n_pairs and any(by_type.values()):
            for t in order:
                while by_type[t] and by_type[t][-1] in chosen:
                    by_type[t].pop()
                if by_type[t] and len(chosen) < n_pairs:
                    chosen.append(by_type[t].pop())
        return sorted(chosen)
    raise ValueError(f'bilinmeyen strategy: {strategy}')


def save_sample(case_ids: Sequence[str], path: str, **meta: Any) -> str:
    """Örneklemi kaydeder: `<ad>.txt` (her satırda bir case_id) ve `<ad>.json` (nasıl seçildiği)."""
    base = path[:-4] if path.endswith('.txt') else path
    os.makedirs(os.path.dirname(base) or '.', exist_ok=True)
    with open(base + '.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(case_ids) + '\n')
    with open(base + '.json', 'w', encoding='utf-8') as f:
        json.dump(dict(n_pairs=len(case_ids), **meta), f, ensure_ascii=False, indent=1)
    return base + '.txt'


def load_sample(path: str) -> list[str]:
    """Örneklem dosyasındaki çift kimlikleri (`.txt` uzantısı isteğe bağlı)."""
    with open(path if path.endswith('.txt') else path + '.txt', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def select(records: Iterable[Record], case_ids: Iterable[str]) -> list[Record]:
    """Örneklemdeki çiftlerin bütün kayıtları (dosyadaki sırayla)."""
    want = set(case_ids)
    return [r for r in records if r['case_id'] in want]
