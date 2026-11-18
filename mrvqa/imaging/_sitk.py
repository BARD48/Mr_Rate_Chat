"""SimpleITK'yi tembel yükler (Colab'da kurulum hücresi atlanmışsa kurar)."""

from __future__ import annotations

from types import ModuleType


def sitk() -> ModuleType:
    try:
        import SimpleITK
    except ModuleNotFoundError:  # pragma: no cover - yalnız kurulum hücresi atlanınca
        import subprocess
        import sys

        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'SimpleITK'])
        import SimpleITK
    return SimpleITK
