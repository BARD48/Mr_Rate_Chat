"""Hacimden 2B kesit: yönlendirme, pencereleme, kesit seçimi ve PNG yazımı.

Eksenel ve koronal kesitler radyolojik düzende: hastanın sağı görüntünün solunda.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image

from ._sitk import sitk


def orient(a2d: np.ndarray, axis: int) -> np.ndarray:
    """Kanonik RAS kesit -> ekran: üst/ön yukarıda; eksenel ve koronal radyolojik düzende."""
    a = np.rot90(a2d)
    return np.fliplr(a) if axis in (1, 2) else a


def window(vol: np.ndarray) -> Any:
    """Ön planın %1 ve %99,5 yüzdelikleri (yoğunluk penceresi)."""
    fg = vol[vol > 0]
    return np.percentile(fg, [1, 99.5]) if fg.size else (0.0, 1.0)


def pick_slices(keep_frac: np.ndarray, n: int) -> np.ndarray:
    """Ön planı yeterli düzlemlerin %15-%85 aralığından eşit aralıklı `n` kesit indisi."""
    keep = np.where(keep_frac > 0.2 * keep_frac.max())[0] if keep_frac.max() > 0 else np.arange(len(keep_frac))
    a, b = keep.min(), keep.max()
    return np.unique(np.linspace(a + 0.15 * (b - a), b - 0.15 * (b - a), n).round().astype(int))


def sitk_to_canonical(img: Any) -> np.ndarray:
    """SimpleITK görüntüsünü kanonik (RAS) numpy dizisine çevirir (nibabel üzerinden)."""
    sk = sitk()
    with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as f:
        path = f.name
    try:
        sk.WriteImage(img, path)
        arr = np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)
    finally:
        os.remove(path)
    return arr


@dataclass
class SliceRenderer:
    """Kesitleri kare PNG olarak yazar."""

    img_size: int

    def to_png(self, arr2d: np.ndarray, lo: float, hi: float, path: str, axis: int) -> None:
        a = np.clip((arr2d - lo) / max(hi - lo, 1e-6), 0, 1)
        a = (orient(a, axis) * 255).astype(np.uint8)
        h, w = a.shape
        side = max(h, w)
        canvas = np.zeros((side, side), np.uint8)
        canvas[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = a
        Image.fromarray(canvas).resize((self.img_size, self.img_size), Image.BILINEAR).save(path)

    def overlay(
        self,
        cur2d: np.ndarray,
        pri2d: np.ndarray,
        lo_c: float,
        hi_c: float,
        lo_p: float,
        hi_p: float,
        path: str,
        axis: int,
    ) -> None:
        """Hizalama QC bindirmesi: önceki kırmızı, güncel yeşil; iyi hizalamada beyin gri görünür."""
        c = orient(np.clip((cur2d - lo_c) / max(hi_c - lo_c, 1e-6), 0, 1), axis)
        p = orient(np.clip((pri2d - lo_p) / max(hi_p - lo_p, 1e-6), 0, 1), axis)
        rgb = np.stack([p, c, p * 0.5 + c * 0.5], -1)
        Image.fromarray((rgb * 255).astype(np.uint8)).resize((self.img_size, self.img_size)).save(path)
