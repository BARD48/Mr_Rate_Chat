"""Seri adları: hangi seri istenir, çalışmada yoksa hangisine düşülür.

Seri adları `<sekans>-raw-<düzlem>[-N]` biçimindedir (ör. `flair-raw-axi`, `t1w-raw-sag-2`).
"""

from __future__ import annotations

import os
import random
import re
from collections.abc import Collection, Iterable, Sequence
from typing import Any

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
#: `sequence_focus` değeri -> standart sekans.
FOCUS_TO_STD: dict[str, str] = {
    'T1pre': 'std-t1pre',
    'T1c': 'std-t1c',
    'T2': 'std-t2',
    'FLAIR': 'std-flair',
    'SWI': 'std-swi',
}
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


def standard_of(series: str) -> str | None:
    """Gerçek seri adının standart sekansı (`t1w-raw-axi-2` -> `std-t1c`); tanınmıyorsa None."""
    if series in _STD_PREFIX:
        return series
    prefix = series.split('-', 1)[0]
    if prefix == 't1w':
        m = _REPEAT_RE.search(series)
        return 'std-t1c' if m and int(m.group(1)) >= 2 else 'std-t1pre'
    return {'t2w': 'std-t2', 'flair': 'std-flair', 'swi': 'std-swi'}.get(prefix)


def normalize_sequences(names: Iterable[str]) -> tuple[str, ...]:
    """'T1c', 'flair', 'std-swi' gibi adları standart adlara çevirir (sıra `FIVE_SEQUENCES` sırası)."""
    by_name = {k.lower(): v for k, v in FOCUS_TO_STD.items()} | {s: s for s in FIVE_SEQUENCES}
    out = set()
    for n in names:
        if str(n).lower() not in by_name:
            raise ValueError(f'bilinmeyen sekans {n!r}; kullanılabilir: {", ".join(FOCUS_TO_STD)}')
        out.add(by_name[str(n).lower()])
    return tuple(s for s in FIVE_SEQUENCES if s in out)


def key_sequences(record: Record) -> list[str]:
    """Soruyu cevaplamak için gereken standart sekanslar (kaydın `sequence_focus` alanından).

    `sequence_focus='multiple'` ise `images.relevant_series`teki serilerin sekansları alınır;
    `requires_contrast` doğruysa kontrastlı T1 eklenir. Bu alanların çoğu rapordan değil, kuraldan ya da soruyu
    yazan modelden gelir (`sequence_source`); kesin doğru sayılmaz.
    """
    focus = record.get('sequence_focus')
    if focus in FOCUS_TO_STD:
        keys = {FOCUS_TO_STD[focus]}
    else:
        keys = {standard_of(s) for s in record.get('images', {}).get('relevant_series', [])} - {None}
    if record.get('requires_contrast'):
        keys.add('std-t1c')
    return [s for s in FIVE_SEQUENCES if s in keys]


def sequence_dropout(views: Sequence[Any], p: float, seed: Any, keep: Collection[str] = ()) -> list[Any]:
    """Eğitim artırması: `p` olasılıkla bir sekansı girdiden çıkarır (model eksik sekansla çalışmayı öğrensin).

    views: `MRIPreparer.views` çıktısı. keep: çıkarılmayacak sekanslar (genellikle `key_sequences(record)`; cevabın
    dayandığı sekans çıkarılırsa model görmeden tahmin etmeyi öğrenir). En az bir sekans kalır. Aynı `seed` aynı sonucu verir.
    """
    rng = random.Random(str(seed))
    candidates = [v for v in views if v[0] not in keep]
    if len(views) < 2 or not candidates or rng.random() >= p:
        return list(views)
    drop = rng.choice(candidates)
    return [v for v in views if v is not drop]


def plane_of(series: str) -> str | None:
    """Seri adındaki düzlem (`sag`, `cor`, `axi`) ya da None."""
    return next((p for p in PLANE_AXIS if f'-{p}' in series), None)


def wanted_series(
    record: Record, max_series: int, series_mode: str = 'question', drop: Collection[str] = ()
) -> list[str]:
    """Soru için istenen seriler.

    'question' (varsayılan): `images.relevant_series`in ilk `max_series` serisi, boşsa `sequence_focus`tan türetilen
    eksenel seriler. 'five': her soruda aynı beş standart sekans (`FIVE_SEQUENCES`); `max_series` kullanılmaz.
    """
    if series_mode == 'five':
        return [s for s in FIVE_SEQUENCES if s not in drop]  # drop: sekans çıkarma ölçümü
    rs = (record.get('images') or {}).get('relevant_series') or []
    if not rs:
        rs = [p + '-raw-axi' for p in SEQ_PREFIX.get(record.get('sequence_focus'), ['t2w'])]
    return rs[:max_series]
