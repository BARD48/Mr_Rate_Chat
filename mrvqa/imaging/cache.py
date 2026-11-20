"""Ortak önbelleğin klasör düzeni ve dosya yardımcıları.

Düzen (Drive'daki mevcut önbellekle birebir aynı; değiştirmek herkesin kesitlerini geçersiz kılar):

    <cache_dir>/slices_<tag>/<study_uid>/            hizalamasız kesitler + manifest.json
    <cache_dir>/slices_aligned_<tag>/<case_id>/      hizalı kesitler, qc_<seri>.png + manifest.json
    <cache_dir>/studies/<study_uid>/                 çalışma klasörü (NIfTI) + .done
    <cache_dir>/volumes/<case_id>/                   hizalı/hizalamasız 3B hacimler + qc json
    <cache_dir>/align_log.jsonl                      hizalama kalite kontrol günlüğü

`tag` = `s<kesit sayısı>_px<görüntü boyutu>`: farklı ayarların kesitleri karışmaz.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CacheLayout:
    root: str
    slices_per_series: int
    img_size: int

    @property
    def tag(self) -> str:
        return f's{self.slices_per_series}_px{self.img_size}'

    def study_slices_dir(self, sid: str) -> str:
        return f'{self.root}/slices_{self.tag}/{sid}'

    def pair_slices_dir(self, case_id: str) -> str:
        return f'{self.root}/slices_aligned_{self.tag}/{case_id}'

    def study_export_dir(self, sid: str) -> str:
        return f'{self.root}/studies/{sid}'

    def volumes_dir(self, case_id: str) -> str:
        return f'{self.root}/volumes/{case_id}'

    @property
    def align_log(self) -> str:
        return f'{self.root}/align_log.jsonl'


def files_ok(paths: Any) -> bool:
    """Listedeki bütün dosyalar diskte mi? (Colab kopunca manifest Drive'a yazılıp bazı PNG'ler yazılamayabiliyor.)"""
    return bool(paths) and all(os.path.exists(p) for p in paths)


def read_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


class Manifest:
    """Bir önbellek klasöründeki `manifest.json`: {istenen seri: sonuç}.

    Aynı klasöre paralel yazan iş parçacıkları birbirinin kaydını silmesin diye güncelleme kilit altında diskteki
    son hâlin üzerine yapılır.
    """

    def __init__(self, path: str, lock: threading.Lock) -> None:
        self.path = path
        self._lock = lock

    def load(self) -> dict[str, Any]:
        return read_json(self.path)

    def update(self, entries: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            have = self.load()
            have.update(entries)
            with open(self.path, 'w') as f:
                json.dump(have, f)
        return have


def append_jsonl(path: str, obj: Mapping[str, Any]) -> None:
    with open(path, 'a') as f:
        f.write(json.dumps(dict(obj)) + '\n')
