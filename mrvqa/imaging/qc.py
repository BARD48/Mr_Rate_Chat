"""Hizalama kalite kontrolü özetleri (ortak hazırlık notebook'u için)."""

from __future__ import annotations

import glob
import os

from .cache import CacheLayout


def align_summary(cache_dir: str) -> str | None:
    """`align_log.jsonl` özeti: QC geçen oran, NCC önce/sonra, dönme ve kayma medyanı. Günlük yoksa None."""
    log_path = CacheLayout(cache_dir, 0, 0).align_log
    if not os.path.exists(log_path):
        return None
    import pandas as pd

    a = pd.read_json(log_path, lines=True).drop_duplicates(['case', 'series'], keep='last')
    return (
        f'{len(a)} çift-seri, QC geçen {a.ok.mean():.1%}, NCC {a.ncc_before.mean():.3f} -> {a.ncc_after.mean():.3f}, '
        f'dönme medyan {a.rot_deg.median():.1f}°, kayma medyan {a.shift_mm.median():.1f} mm'
    )


def overlay_paths(cache_dir: str, limit: int = 4) -> list[str]:
    """Hizalama bindirmeleri (önceki kırmızı, güncel yeşil)."""
    return sorted(glob.glob(f'{cache_dir}/slices_aligned_*/*/qc_*.png'))[:limit]
