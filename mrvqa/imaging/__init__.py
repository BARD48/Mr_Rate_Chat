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
from .series import PLANE_AXIS, SEQ_PREFIX, plane_of, resolve, study_id, wanted_series
from .slicing import SliceRenderer, orient, pick_slices, window

__all__ = [
    'PLANE_AXIS',
    'SEQ_PREFIX',
    'CacheLayout',
    'MRIPreparer',
    'RigidRegistrar',
    'SliceRenderer',
    'StudyArchive',
    'View',
    'align_summary',
    'orient',
    'overlay_paths',
    'pick_slices',
    'plane_of',
    'resolve',
    'study_id',
    'wanted_series',
    'window',
]
