"""MR görüntü hazırlığı: arşiv okuma, seri eşleme, rijit hizalama, kesit çıkarma ve ortak önbellek.

Modüller tek sorumluluklu:

- `series`        hangi seri istenir, çalışmada yoksa hangisine düşülür
- `archive`       zip arşivinden NIfTI okuma (`StudyArchive`)
- `registration`  rijit hizalama ve kalite kontrolü (`RigidRegistrar`)
- `slicing`       yönlendirme, pencereleme, kesit seçimi, PNG (`SliceRenderer`)
- `cache`         önbellek klasör düzeni ve manifest dosyaları (`CacheLayout`)
- `prep`          hepsini birleştiren hazırlayıcı (`MRIPreparer`)
- `qc`            hizalama kalite kontrol özetleri
"""

from .archive import StudyArchive
from .cache import CacheLayout
from .prep import MRIPreparer, View
from .qc import align_summary, overlay_paths
from .registration import RigidRegistrar
from .series import (
    FIVE_SEQUENCES,
    FOCUS_TO_STD,
    PLANE_AXIS,
    SEQ_PREFIX,
    SEQUENCE_LABEL,
    key_sequences,
    normalize_sequences,
    plane_of,
    resolve,
    resolve_standard,
    sequence_dropout,
    standard_of,
    study_id,
    wanted_series,
)
from .slicing import SliceRenderer, orient, pick_slices, window

__all__ = [
    'FIVE_SEQUENCES',
    'FOCUS_TO_STD',
    'PLANE_AXIS',
    'SEQ_PREFIX',
    'SEQUENCE_LABEL',
    'CacheLayout',
    'MRIPreparer',
    'RigidRegistrar',
    'SliceRenderer',
    'StudyArchive',
    'View',
    'align_summary',
    'key_sequences',
    'normalize_sequences',
    'orient',
    'overlay_paths',
    'pick_slices',
    'plane_of',
    'resolve',
    'resolve_standard',
    'sequence_dropout',
    'standard_of',
    'study_id',
    'wanted_series',
    'window',
]
