"""Seri adları: hangi seri istenir, çalışmada yoksa hangisine düşülür.

Seri adları `<sekans>-raw-<düzlem>[-N]` biçimindedir (ör. `flair-raw-axi`, `t1w-raw-sag-2`).
"""

from __future__ import annotations

import os
import re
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
#: Beş sekans modu (`series_mode='five'`): her soruda aynı beş standart sekans istenir. İstek adları gerçek seri adı
#: değildir; `resolve` bunları çalışmadaki uygun seriye çevirir (yoksa None: o sekans atlanır).
FIVE_SEQUENCES: tuple[str, ...] = ('std-t1pre', 'std-t1c', 'std-t2', 'std-flair', 'std-swi')
#: İstemde görünen adlar.
SEQUENCE_LABEL: dict[str, str] = {
    'std-t1pre': 'pre-contrast T1',
    'std-t1c': 'post-contrast T1',
    'std-t2': 'T2',
    'std-flair': 'FLAIR',
    'std-swi': 'SWI',
}
_STD_PREFIX = {'std-t1pre': 't1w', 'std-t1c': 't1w', 'std-t2': 't2w', 'std-flair': 'flair', 'std-swi': 'swi'}
_PLANE_ORDER = ('axi', 'cor', 'sag', 'obl')
_REPEAT_RE = re.compile(r'-(\d+)$')
#: Düzlem -> kanonik (RAS) hacimde kesit ekseni.
PLANE_AXIS = {'sag': 0, 'cor': 1, 'axi': 2}


def study_id(archive: str) -> str:
    """`mri_sade/batch01/<study_uid>_mri_only.zip` -> `<study_uid>`."""
    return os.path.basename(archive).split('_')[0]


def resolve(series: str, available: Collection[str]) -> str | None:
    """Çalışmada aynı seri varsa o; yoksa aynı sekans ve düzlem; o da yoksa aynı sekans.

    `std-...` istekleri (beş sekans modu) katı çözülür: başka bir sekansa ya da kontrast durumuna düşülmez.
    """
    if series in _STD_PREFIX:
        return resolve_standard(series, available)
    if series in available:
        return series
    seq, plane = series.split('-')[0], (series.split('-') + ['', ''])[2]
    same = sorted(s for s in available if s.startswith(seq + '-'))
    for s in same:
        if f'-{plane}' in s:
            return s
    return same[0] if same else None


def resolve_standard(request: str, available: Collection[str]) -> str | None:
    """Standart sekans isteğini (`std-t1c` ...) çalışmadaki seriye çevirir; uygun seri yoksa None.

    T1'de kontrast ayrımı seri adındaki tekrar ekinden yapılır: eksiz `t1w-*` kontrastsız, `t1w-*-2` (yoksa `-3`)
    kontrast sonrası kabul edilir (MR-RATE'te pratikte böyle; DICOM'da güvenilir bir kontrast alanı yok).
    Diğer sekanslarda eksiz seri tercih edilir. Düzlem önceliği: eksenel, koronal, sagittal, oblik.
    """
    cands = [s for s in available if s.startswith(_STD_PREFIX[request] + '-')]

    def repeat(s: str) -> int:
        m = _REPEAT_RE.search(s)
        return int(m.group(1)) if m else 1

    if request == 'std-t1pre':
        cands = [s for s in cands if repeat(s) == 1]
    elif request == 'std-t1c':
        cands = [s for s in cands if repeat(s) in (2, 3)]

    def rank(s: str) -> tuple[int, int, str]:
        plane = next((i for i, p in enumerate(_PLANE_ORDER) if f'-{p}' in s), len(_PLANE_ORDER))
        return (repeat(s), plane, s)

    return min(cands, key=rank) if cands else None


def plane_of(series: str) -> str | None:
    """Seri adındaki düzlem (`sag`, `cor`, `axi`) ya da None."""
    return next((p for p in PLANE_AXIS if f'-{p}' in series), None)


def wanted_series(record: Record, max_series: int, series_mode: str = 'question') -> list[str]:
    """Soru için istenen seriler.

    'question' (varsayılan): `images.relevant_series`in ilk `max_series` serisi, boşsa `sequence_focus`tan türetilen
    eksenel seriler. 'five': her soruda aynı beş standart sekans (`FIVE_SEQUENCES`); `max_series` kullanılmaz.
    """
    if series_mode == 'five':
        return list(FIVE_SEQUENCES)
    rs = (record.get('images') or {}).get('relevant_series') or []
    if not rs:
        rs = [p + '-raw-axi' for p in SEQ_PREFIX.get(record.get('sequence_focus'), ['t2w'])]
    return rs[:max_series]
