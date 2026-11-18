"""Seri adları: hangi seri istenir, çalışmada yoksa hangisine düşülür.

Seri adları `<sekans>-raw-<düzlem>[-N]` biçimindedir (ör. `flair-raw-axi`, `t1w-raw-sag-2`).
"""

from __future__ import annotations

import os
from collections.abc import Collection

from ..data import Record

#: sequence_focus -> aranacak seri önekleri (relevant_series boşsa kullanılır).
SEQ_PREFIX: dict[str | None, list[str]] = {
    'FLAIR': ['flair'],
    'T2': ['t2w'],
    'T1c': ['t1w'],
    'T1pre': ['t1w'],
    'SWI': ['swi'],
    'multiple': ['flair', 't2w', 't1w'],
    None: ['t2w'],
}
#: Düzlem -> kanonik (RAS) hacimde kesit ekseni.
PLANE_AXIS = {'sag': 0, 'cor': 1, 'axi': 2}


def study_id(archive: str) -> str:
    """`mri_sade/batch01/<study_uid>_mri_only.zip` -> `<study_uid>`."""
    return os.path.basename(archive).split('_')[0]


def resolve(series: str, available: Collection[str]) -> str | None:
    """Çalışmada aynı seri varsa o; yoksa aynı sekans ve düzlem; o da yoksa aynı sekans."""
    if series in available:
        return series
    seq, plane = series.split('-')[0], (series.split('-') + ['', ''])[2]
    same = sorted(s for s in available if s.startswith(seq + '-'))
    for s in same:
        if f'-{plane}' in s:
            return s
    return same[0] if same else None


def plane_of(series: str) -> str | None:
    """Seri adındaki düzlem (`sag`, `cor`, `axi`) ya da None."""
    return next((p for p in PLANE_AXIS if f'-{p}' in series), None)


def wanted_series(record: Record, max_series: int) -> list[str]:
    """Soru için istenen seriler: `images.relevant_series`, boşsa `sequence_focus`tan türetilen eksenel seriler."""
    rs = (record.get('images') or {}).get('relevant_series') or []
    if not rs:
        rs = [p + '-raw-axi' for p in SEQ_PREFIX.get(record.get('sequence_focus'), ['t2w'])]
    return rs[:max_series]
