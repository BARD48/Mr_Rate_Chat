"""Ad -> model sınıfı kaydı.

@register('medgemma_1_5')
class MedGemma(VQAModel): ...

model = create_model('medgemma_1_5')
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypeVar

from ..log import get_logger
from .base import BaseModel

log = get_logger(__name__)
M = TypeVar('M', bound=type[BaseModel])
_NAME_RE = re.compile(r'^[a-z0-9_]+$')
_REGISTRY: dict[str, type[BaseModel]] = {}


def register(name: str) -> Callable[[M], M]:
    """Sınıfı `name` adıyla kaydeder ve `cls.name` atar. Notebook hücresi tekrar çalışınca yeni tanım geçerli olur."""
    if not _NAME_RE.match(name):
        raise ValueError(f'model adı küçük harf, rakam ve _ olmalı: {name!r}')

    def deco(cls: M) -> M:
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            raise TypeError(f'@register yalnızca BaseModel alt sınıflarına uygulanır: {cls!r}')
        prev = _REGISTRY.get(name)
        if prev is not None and prev.__qualname__ != cls.__qualname__:
            log.warning('%r adı %s için kayıtlıydı; %s ile değiştirildi', name, prev.__qualname__, cls.__qualname__)
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def get_model(name: str) -> type[BaseModel]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f'{name!r} kayıtlı değil. Kayıtlı modeller: {available_models()}') from None


def create_model(name: str, **overrides: Any) -> BaseModel:
    return get_model(name)(**overrides)


def available_models() -> list[str]:
    return sorted(_REGISTRY)
