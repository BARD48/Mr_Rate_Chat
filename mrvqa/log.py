"""Paket günlüğü.

Kütüphane kodu `print` yerine `logging` kullanır. Notebook'ta ilerleme mesajlarının görünmesi için `mrvqa` kök
günlükçüsüne varsayılan olarak stdout'a yazan bir işleyici eklenir (Hugging Face kütüphanelerindeki gibi). Ayrıntı
düzeyini değiştirmek için:

    import logging, mrvqa
    mrvqa.set_verbosity(logging.WARNING)   # yalnızca uyarılar
"""

from __future__ import annotations

import logging
import sys

ROOT_LOGGER = 'mrvqa'


class _StdoutHandler(logging.StreamHandler):
    """Her kayıtta o anki `sys.stdout`'a yazar (Jupyter ve `redirect_stdout` ile uyumlu)."""

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stdout
        super().emit(record)


def get_logger(name: str) -> logging.Logger:
    """Paket altında bir günlükçü döndürür (ör. `get_logger(__name__)`)."""
    return logging.getLogger(name if name.startswith(ROOT_LOGGER) else f'{ROOT_LOGGER}.{name}')


def install_default_handler() -> None:
    """`mrvqa` kök günlükçüsüne bir kez sade biçimli stdout işleyicisi ekler."""
    root = logging.getLogger(ROOT_LOGGER)
    if any(getattr(h, '_mrvqa_default', False) for h in root.handlers):
        return
    handler = _StdoutHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))
    handler._mrvqa_default = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False


def set_verbosity(level: int | str) -> None:
    """Paket günlük düzeyini ayarlar (ör. `logging.WARNING` ya da `'DEBUG'`)."""
    logging.getLogger(ROOT_LOGGER).setLevel(level)
