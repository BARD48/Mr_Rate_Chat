"""Geriye dönük uyumluluk yardımcıları: eski adlar çalışır ama `DeprecationWarning` verir."""

from __future__ import annotations

import warnings


def deprecated(old: str, new: str, stacklevel: int = 3) -> None:
    """`old` adının eskidiğini ve yerine `new` kullanılması gerektiğini bildirir."""
    warnings.warn(
        f'{old} eskidi ve ileride kaldırılacak; yerine {new} kullan.',
        DeprecationWarning,
        stacklevel=stacklevel,
    )
