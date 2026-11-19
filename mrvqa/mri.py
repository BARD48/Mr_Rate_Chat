"""Eski modül adı (uyumluluk). Yeni kod `mrvqa.imaging` kullanır:

    eski                         yeni
    mrvqa.mri.MRIPrep        ->  mrvqa.MRIPreparer (ya da Experiment.prep)
    mrvqa.mri.resolve        ->  mrvqa.imaging.resolve
    mrvqa.mri.orient/window  ->  mrvqa.imaging.orient / window
    mrvqa.mri.ALIGNED_NOTE   ->  mrvqa.prompts.ALIGNED_NOTE

Eski adlar aynı sonucu verir ama `DeprecationWarning` verir.
"""

from __future__ import annotations

from typing import Any

from ._compat import deprecated
from .imaging.prep import MRIPreparer


class MRIPrep(MRIPreparer):
    """Eski ad: `mrvqa.MRIPreparer`. `PAIR`, `SL`, `cache` gibi eski öznitelikler korunur."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        deprecated('mrvqa.mri.MRIPrep', 'mrvqa.MRIPreparer (ya da Experiment.prep)')
        super().__init__(*args, **kwargs)

    @property
    def PAIR(self) -> dict[str, dict[str, Any]]:  # noqa: N802 - eski ad
        return self.pair_slices

    @property
    def SL(self) -> dict[str, dict[str, list[str]]]:  # noqa: N802 - eski ad
        return self.study_slices

    @property
    def cache(self) -> str:
        return self.cache_dir

    @property
    def seed(self) -> int:
        return self.registrar.seed

    @property
    def max_rot(self) -> float:
        return self.registrar.max_rot_deg

    @property
    def max_shift(self) -> float:
        return self.registrar.max_shift_mm

    @property
    def min_gain(self) -> float:
        return self.registrar.min_gain


_MOVED = {
    'SEQ_PREFIX': ('mrvqa.imaging.series', 'SEQ_PREFIX'),
    'PLANE_AXIS': ('mrvqa.imaging.series', 'PLANE_AXIS'),
    'study_id': ('mrvqa.imaging.series', 'study_id'),
    'resolve': ('mrvqa.imaging.series', 'resolve'),
    'orient': ('mrvqa.imaging.slicing', 'orient'),
    'window': ('mrvqa.imaging.slicing', 'window'),
    'ALIGNED_NOTE': ('mrvqa.prompts', 'ALIGNED_NOTE'),
}


def __getattr__(name: str) -> Any:
    if name in _MOVED:
        import importlib

        module, attr = _MOVED[name]
        deprecated(f'mrvqa.mri.{name}', f'{module}.{attr}')
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
