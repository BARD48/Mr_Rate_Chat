"""Drive yolları.

Varsayılanlar Colab içindir. Kendi Drive yapın farklıysa notebook'ta `Paths(drive_root=...)` yaz ya da
`MRVQA_DRIVE_ROOT` ortam değişkenini ayarla (yerelde ve testlerde kullanışlı).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_DRIVE_ROOT = '/content/drive/MyDrive/Bitirme Projesi'
DRIVE_ROOT_ENV = 'MRVQA_DRIVE_ROOT'


def _default_drive_root() -> str:
    return os.environ.get(DRIVE_ROOT_ENV) or DEFAULT_DRIVE_ROOT


@dataclass
class Paths:
    """Projenin Drive klasörleri. Boş bırakılan alanlar `drive_root` altından türetilir."""

    drive_root: str = field(default_factory=_default_drive_root)
    #: Soru-cevap dosyaları (qa_train.jsonl.gz, qa_val.jsonl, qa_test.jsonl).
    qa_dir: str = ''
    #: MR arşivleri (*_mri_only.zip); kayıtlardaki images.*_archive buna göre göreli.
    data_root: str = ''
    #: Ortak kesit/hacim önbelleği: bir kez çıkarılan kesiti herkes kullanır.
    cache_dir: str = ''
    #: Deney çıktıları (tahminler, checkpoint, adaptör).
    runs_dir: str = ''

    def __post_init__(self) -> None:
        r = self.drive_root
        self.qa_dir = self.qa_dir or f'{r}/zorlastirilmis_set_20830'
        self.data_root = self.data_root or f'{r}/data/Mr-Rate/MR-RATE_Longitudinal_8374'
        self.cache_dir = self.cache_dir or f'{r}/mrvqa_cache'
        self.runs_dir = self.runs_dir or f'{r}/mrvqa_runs'

    def check(self, need_images: bool = True) -> Paths:
        """Veri klasörlerinin var olduğunu doğrular, önbellek ve koşu klasörlerini oluşturur."""
        problems = [
            f'{name}: {p}'
            for name, p in (('qa_dir', self.qa_dir), ('data_root', self.data_root))
            if (name == 'qa_dir' or need_images) and not os.path.isdir(p)
        ]
        if problems:
            raise FileNotFoundError('Klasör bulunamadı (Drive kısayolunu ekledin mi?):\n  ' + '\n  '.join(problems))
        for p in (self.cache_dir, self.runs_dir):
            os.makedirs(p, exist_ok=True)
        return self


def mount_colab() -> bool:
    """Colab'da Drive'ı bağlar; Colab dışında hiçbir şey yapmaz."""
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError:
        return False
    drive.mount('/content/drive')
    return True
