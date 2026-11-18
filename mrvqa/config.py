"""Deney ayarları tek yerde: `ExperimentConfig`.

    cfg = ExperimentConfig(owner='ibrahim', model='medgemma_1_5', run_name='zeroshot_valmini',
                           split='val', sample='val_mini_50')

Görüntü ayarlarını (`align`, `slices_per_series`, `img_size`, `max_series`) değiştirirsen önbellekte yeni kesitler
çıkarılır ve sonuç başka bir girdi tasarımı olur: sonuç raporunda yaz (bkz. docs/DENEY_PROTOKOLU.md).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .answerer import DEFAULT_TEXT_MODEL
from .data import SPLITS

_NAME_RE = re.compile(r'^[a-z0-9_]+$')
_RUN_RE = re.compile(r'^[A-Za-z0-9_.-]+$')
_SAMPLE_SPLIT_RE = re.compile(r'^(train|val|test)_')


@dataclass
class ExperimentConfig:
    """Bir deneyin bütün ayarları.

    owner, model ve run_name koşu klasörünü belirler: `mrvqa_runs/<model>/<owner>_<run_name>/`. Yalnızca görüntü
    hazırlayan (koşu açmayan) notebook'larda boş bırakılabilir.
    """

    #: docs/MODEL_PLANI.md'deki adın: küçük harf, Türkçe karakter yok (ör. 'yusuf_demiray').
    owner: str | None = None
    #: Model klasörünün adı (`models/<model>/`), ör. 'braindiff'.
    model: str | None = None
    #: Koşunun kısa adı, `<yöntem>_<örneklem>`; aynı adla tekrar çalıştırınca kaldığı yerden devam eder.
    run_name: str | None = None
    #: Ayar denemeleri 'val' ile; 'test' yalnızca son ölçüm için.
    split: str = 'test'
    #: `samples/` altındaki örneklem adı; None = bölümün tamamı.
    sample: str | None = 'test_mini_100'
    #: Önceki çekimi güncel çekime rijit hizala.
    align: bool = True
    slices_per_series: int = 5
    img_size: int = 384
    max_series: int = 2
    #: Görüntü hazırlığında paralel iş sayısı.
    workers: int = 4
    #: Kaç tahminde bir ilerleme yazılsın.
    log_every: int = 25
    #: İzinli etiket listesi hangi bölümlerden kurulur (istemde ve ayrıştırmada kullanılır).
    label_splits: tuple[str, ...] = SPLITS
    #: 2. ve 3. yolda ortak metin cevaplayıcının modeli.
    answerer_id: str = DEFAULT_TEXT_MODEL

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f'split {SPLITS} içinden olmalı, verilen: {self.split!r}')
        if not set(self.label_splits) <= set(SPLITS):
            raise ValueError(f'label_splits {SPLITS} içinden olmalı, verilen: {self.label_splits!r}')
        self.label_splits = tuple(self.label_splits)
        for field_name, pattern in (('owner', _NAME_RE), ('model', _NAME_RE), ('run_name', _RUN_RE)):
            value = getattr(self, field_name)
            if value is not None and not pattern.match(value):
                raise ValueError(
                    f'{field_name}={value!r} geçersiz: küçük harf, rakam ve _ kullan (Türkçe karakter ve boşluk yok)'
                )
        m = _SAMPLE_SPLIT_RE.match(self.sample or '')
        if m and m.group(1) != self.split:
            raise ValueError(f'sample={self.sample!r} {m.group(1)} örneklemi ama split={self.split!r}')
        for field_name in ('slices_per_series', 'img_size', 'max_series', 'workers', 'log_every'):
            if getattr(self, field_name) < 1:
                raise ValueError(f'{field_name} en az 1 olmalı')

    @property
    def run_id(self) -> str:
        """`<owner>_<run_name>` (koşu klasörünün adı)."""
        self.require_run_identity()
        return f'{self.owner}_{self.run_name}'

    def require_run_identity(self) -> None:
        missing = [k for k in ('owner', 'model', 'run_name') if not getattr(self, k)]
        if missing:
            raise ValueError(f'Koşu açmak için ExperimentConfig içinde şunlar gerekli: {", ".join(missing)}')

    def run_config(self, sample: str | None, **extra: Any) -> dict[str, Any]:
        """`config.json` ve `metrics.json` içine yazılan ayarlar (anahtarlar ve sıra eski notebook'larla aynı)."""
        return dict(
            sample=sample,
            split=self.split,
            align=self.align,
            slices=self.slices_per_series,
            img_size=self.img_size,
            max_series=self.max_series,
            **extra,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
