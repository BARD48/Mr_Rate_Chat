"""Aynı hastanın iki çekimi için rijit (6 serbestlik derecesi) hizalama ve kalite kontrolü.

Literatür (MSSEG-2, MICCAI 2021; Reuter ve ark., NeuroImage 2010) takip çekimleri için rijit hizalamayı önerir;
deforme edici hizalama gerçek değişimi silebildiği için kullanılmaz.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._sitk import sitk


@dataclass
class RigidRegistrar:
    """Mattes karşılıklı bilgi ile rijit hizalama; dönüşüm 2 mm'lik kopyalarda iki seviyeli piramitle hesaplanır.

    Kalite kontrolü: hizalama sonrası korelasyon `min_gain`den fazla düşerse, dönme `max_rot_deg`i ya da kayma
    `max_shift_mm`yi aşarsa sonuç `ok=False` olur (çağıran hizalamasız kesitlere döner).
    """

    seed: int = 20261118
    max_rot_deg: float = 30.0
    max_shift_mm: float = 80.0
    min_gain: float = -0.01

    @staticmethod
    def iso(img: Any, mm: float = 2.0) -> Any:
        """Dönüşümü hesaplamak için yumuşatılmış izotropik kopya (hızlı; kalın kesitlerle de çalışır)."""
        sk = sitk()
        sp, sz = img.GetSpacing(), img.GetSize()
        new_sz = [max(int(round(sz[i] * sp[i] / mm)), 1) for i in range(3)]
        sm = sk.SmoothingRecursiveGaussian(img, [max(mm / 2 - s / 2, 0.01) for s in sp])
        return sk.Resample(
            sm,
            new_sz,
            sk.Transform(),
            sk.sitkLinear,
            img.GetOrigin(),
            [mm] * 3,
            img.GetDirection(),
            0.0,
            sk.sitkFloat32,
        )

    @staticmethod
    def ncc(a: Any, b: Any) -> float:
        """Ön planda normalize çapraz korelasyon."""
        sk = sitk()
        x, y = sk.GetArrayViewFromImage(a).ravel(), sk.GetArrayViewFromImage(b).ravel()
        m = (x > np.percentile(x, 20)) & (y > 0)
        if m.sum() < 1000:
            return 0.0
        x, y = x[m] - x[m].mean(), y[m] - y[m].mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))

    def register(self, fixed: Any, moving: Any) -> tuple[Any, dict[str, Any]]:
        """`moving` (önceki) -> `fixed` (güncel). (dönüşüm, qc) döner; qc: ncc_before/after, rot_deg, shift_mm, ok."""
        sk = sitk()
        f2, m2 = self.iso(fixed), self.iso(moving)
        best = None
        for mode in (sk.CenteredTransformInitializerFilter.MOMENTS, sk.CenteredTransformInitializerFilter.GEOMETRY):
            init = sk.CenteredTransformInitializer(f2, m2, sk.Euler3DTransform(), mode)
            R = sk.ImageRegistrationMethod()
            R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
            R.SetMetricSamplingStrategy(R.RANDOM)
            R.SetMetricSamplingPercentage(0.10, self.seed)
            R.SetInterpolator(sk.sitkLinear)
            R.SetOptimizerAsRegularStepGradientDescent(
                learningRate=2.0, minStep=1e-3, numberOfIterations=300, relaxationFactor=0.6
            )
            R.SetOptimizerScalesFromPhysicalShift()
            R.SetShrinkFactorsPerLevel([2, 1])
            R.SetSmoothingSigmasPerLevel([2.0, 0.0])
            R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            R.SetInitialTransform(init, inPlace=False)
            tx = R.Execute(f2, m2)
            score = self.ncc(f2, sk.Resample(m2, f2, tx, sk.sitkLinear, 0.0))
            if best is None or score > best[1]:
                best = (tx, score)
        tx, after = best
        before = self.ncc(f2, sk.Resample(m2, f2, sk.Transform(), sk.sitkLinear, 0.0))
        # dönme açısı ve merkez kayması, dönüşümün etkisinden okunur (her dönüşüm türünde çalışır)
        c = np.array(fixed.TransformContinuousIndexToPhysicalPoint([s / 2 for s in fixed.GetSize()]))
        tc = np.array(tx.TransformPoint(c.tolist()))
        Rm = np.stack([np.array(tx.TransformPoint((c + 10 * e).tolist())) - tc for e in np.eye(3)], 1) / 10
        rot = float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))
        shift = float(np.linalg.norm(tc - c))
        ok = (after - before) >= self.min_gain and rot <= self.max_rot_deg and shift <= self.max_shift_mm
        return tx, dict(
            ncc_before=round(before, 3),
            ncc_after=round(after, 3),
            rot_deg=round(rot, 1),
            shift_mm=round(shift, 1),
            ok=bool(ok),
        )
