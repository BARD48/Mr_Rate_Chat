"""Bir çalışmanın MR arşivi: `<data_root>/<archive>` -> `<çalışma>/img/<çalışma>_<seri>.nii.gz`.

Arşiv indirilmez; Drive'dan yalnızca gereken üye okunur.
"""

from __future__ import annotations

import gzip
import os
import re
import tempfile
import zipfile
from typing import Any

import nibabel as nib
import numpy as np

from ._sitk import sitk
from .series import study_id

NIFTI_RE = re.compile(r'\.nii(\.gz)?$')


class StudyArchive:
    """Tek bir çalışmanın zip arşivi. Bağlam yöneticisi olarak kullanılır:

    with StudyArchive(data_root, archive) as a:
        members = a.members()                       # {seri: zip üyesi}
        vol, axis_img = a.read_canonical(members['flair-raw-axi'])
    """

    def __init__(self, data_root: str, archive: str) -> None:
        self.archive = archive
        self.sid = study_id(archive)
        self.path = os.path.join(data_root, archive)
        self._zf: zipfile.ZipFile | None = None

    def __enter__(self) -> StudyArchive:
        self._zf = zipfile.ZipFile(self.path)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    @property
    def zf(self) -> zipfile.ZipFile:
        if self._zf is None:
            raise RuntimeError('StudyArchive bağlam yöneticisi (with) içinde kullanılmalı')
        return self._zf

    def members(self) -> dict[str, str]:
        """{seri adı: zip üyesi}; yalnızca bu çalışmanın NIfTI dosyaları."""
        sid = self.sid
        members = [m for m in self.zf.namelist() if m.startswith(f'{sid}/img/{sid}_') and NIFTI_RE.search(m)]
        return {NIFTI_RE.sub('', m.split(f'{sid}_', 1)[1]): m for m in members}

    def read(self, member: str) -> bytes:
        return self.zf.read(member)

    def read_canonical(self, member: str) -> tuple[np.ndarray, Any]:
        """Üyeyi kanonik (RAS) yöne çevrilmiş float32 3B dizi olarak okur: (hacim, nibabel görüntüsü)."""
        data = self.read(member)
        if member.endswith('.gz'):
            data = gzip.decompress(data)
        img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(data))
        vol = np.asanyarray(img.dataobj).astype(np.float32)
        vol = vol[..., 0] if vol.ndim == 4 else vol
        return vol, img

    def read_sitk(self, member: str) -> Any:
        """Üyeyi SimpleITK görüntüsü (float32, 3B) olarak okur; 4B ise ilk hacim alınır."""
        sk = sitk()
        suffix = '.nii.gz' if member.endswith('.gz') else '.nii'
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(self.read(member))
            path = f.name
        try:
            img = sk.ReadImage(path)
        finally:
            os.remove(path)
        if img.GetDimension() == 4:
            size = list(img.GetSize())
            size[3] = 0
            img = sk.Extract(img, size, [0, 0, 0, 0])
        return sk.Cast(img, sk.sitkFloat32)
