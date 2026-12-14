"""MR arşivlerinden model girdisi hazırlama: 2B kesitler (VLM'ler için) ve 3B hacimler (3B modeller için).

Görüntüler hasta uzayında; önceki ve güncel çekim hizalı değil. align=True iken önceki hacim güncel hacme rijit
(6 serbestlik derecesi) hizalanır, güncel hacmin ızgarasına yeniden örneklenir ve iki çekimden aynı fiziksel düzlemler
kesilir. Hizalama kalite kontrolünden geçmezse o seri hizalamasız kesitlere döner.
Eksenel ve koronal kesitler radyolojik düzende: hastanın sağı görüntünün solunda.

Bütün çıktılar cache_dir altına yazılır ve tekrar çalıştırınca hazır olanlar atlanır (Colab kopmasına dayanıklı).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any

import numpy as np

from ..data import Record
from ..log import get_logger
from ._sitk import sitk
from .archive import StudyArchive
from .cache import CacheLayout, Manifest, append_jsonl, files_ok, read_json
from .registration import RigidRegistrar
from .series import PLANE_AXIS, plane_of, resolve, study_id, wanted_series
from .slicing import SliceRenderer, pick_slices, sitk_to_canonical, window

if TYPE_CHECKING:
    from ..config import ExperimentConfig
    from ..paths import Paths

log = get_logger(__name__)

#: (seri, önceki_png_listesi, güncel_png_listesi, hizalı_mı)
View = tuple[str, list[str], list[str], bool]
SliceResult = dict[str, Any]


class MRIPreparer:
    """Kesit ve hacim hazırlayıcı. Örnek:

    prep = MRIPreparer(paths.data_root, paths.cache_dir, slices_per_series=5, img_size=384, align=True)
    prep.prepare(records, workers=4)        # örneklemdeki bütün çift-seriler için kesitleri hazırlar
    views = prep.views(record)              # [(seri, önceki_png_listesi, güncel_png_listesi, hizalı_mı), ...]
    prior_nii, current_nii, qc = prep.export_pair_volumes(record, 'flair-raw-axi')   # 3B modeller için
    study_dir = prep.export_study(record['images']['current_archive'])               # çalışma klasörü
    """

    def __init__(
        self,
        data_root: str,
        cache_dir: str,
        slices_per_series: int = 5,
        img_size: int = 384,
        max_series: int = 2,
        align: bool = True,
        seed: int = 20261118,
        max_rot_deg: float = 30.0,
        max_shift_mm: float = 80.0,
        min_gain: float = -0.01,
        series_mode: str = 'question',
        drop_sequences: Sequence[str] = (),
    ) -> None:
        self.data_root, self.cache_dir = data_root, cache_dir
        self.series_mode = series_mode
        self.drop_sequences = tuple(drop_sequences)
        self.n_slices, self.img_size, self.max_series, self.align = slices_per_series, img_size, max_series, align
        self.registrar = RigidRegistrar(
            seed=seed, max_rot_deg=max_rot_deg, max_shift_mm=max_shift_mm, min_gain=min_gain
        )
        self.layout = CacheLayout(cache_dir, slices_per_series, img_size)
        self.renderer = SliceRenderer(img_size)
        self._lock = threading.Lock()
        #: arşiv -> {seri: hizalamasız png listesi}
        self.study_slices: dict[str, dict[str, list[str]]] = {}
        #: case_id -> {seri: dict(prior, current, qc)}
        self.pair_slices: dict[str, dict[str, SliceResult]] = {}

    @classmethod
    def from_config(cls, config: ExperimentConfig, paths: Paths) -> MRIPreparer:
        return cls(
            paths.data_root,
            paths.cache_dir,
            config.slices_per_series,
            config.img_size,
            config.max_series,
            align=config.align,
            series_mode=config.series_mode,
            drop_sequences=config.drop_sequences,
        )

    def __repr__(self) -> str:
        return (
            f'{type(self).__name__}(cache={self.cache_dir!r}, tag={self.tag}, max_series={self.max_series}, '
            f'align={self.align})'
        )

    @property
    def tag(self) -> str:
        return self.layout.tag

    # ---------- hangi seriler ----------
    def wanted_series(self, r: Record) -> list[str]:
        return wanted_series(r, self.max_series, self.series_mode, self.drop_sequences)

    # ---------- hizalamasız, çalışma başına ----------
    def extract_study(self, archive: str, series_list: Sequence[str]) -> dict[str, list[str]]:
        """{istenen_seri: [png yolları]} — tek çalışmanın kendi uzayında kesitleri."""
        sid = study_id(archive)
        out_dir = self.layout.study_slices_dir(sid)
        os.makedirs(out_dir, exist_ok=True)
        manifest = Manifest(f'{out_dir}/manifest.json', self._lock)
        have = manifest.load()
        # PNG'leri eksik kayıt (kopma) yeniden çıkarılır; [] = çalışmada bu seri yok
        todo = [s for s in series_list if s not in have or (have[s] and not files_ok(have[s]))]
        if not todo:
            return have
        new: dict[str, list[str]] = {}
        with StudyArchive(self.data_root, archive) as arc:
            available = arc.members()
            for s in todo:
                real = resolve(s, available)
                if real is None:
                    new[s] = []
                    continue
                vol, img = arc.read_canonical(available[real])
                plane = plane_of(real)
                axis = PLANE_AXIS[plane] if plane else int(np.argmax(img.header.get_zooms()[:3]))
                lo, hi = window(vol)
                idx = pick_slices((vol > lo).mean(axis=tuple(i for i in range(3) if i != axis)), self.n_slices)
                paths = []
                for i, k in enumerate(idx):
                    p = f'{out_dir}/{s}_{i}.png'
                    self.renderer.to_png(np.take(vol, k, axis=axis), lo, hi, p, axis)
                    paths.append(p)
                new[s] = paths
        return manifest.update(new)

    # ---------- hizalı, çift başına ----------
    def _load_pair(self, r: Record, series: str) -> dict[str, tuple[str | None, Any]]:
        vols: dict[str, tuple[str | None, Any]] = {}
        for side in ('prior', 'current'):
            with StudyArchive(self.data_root, r['images'][f'{side}_archive']) as arc:
                available = arc.members()
                real = resolve(series, available)
                vols[side] = (real, arc.read_sitk(available[real]) if real else None)
        return vols

    def rigid_register(self, fixed: Any, moving: Any) -> tuple[Any, dict[str, Any]]:
        """Önceki (`moving`) -> güncel (`fixed`) rijit hizalama ve QC (bkz. `RigidRegistrar`)."""
        return self.registrar.register(fixed, moving)

    def extract_pair(self, r: Record, series: str) -> SliceResult:
        """Bir çiftin bir serisi için hizalı kesitler: dict(prior=[...], current=[...], qc={...})."""
        sk = sitk()
        case_id = r['case_id']
        out_dir = self.layout.pair_slices_dir(case_id)
        os.makedirs(out_dir, exist_ok=True)
        manifest = Manifest(f'{out_dir}/manifest.json', self._lock)
        have = manifest.load()
        if series in have:
            cached = have[series]
            # QC'den geçmiş kayıt ancak bütün PNG'leri diskteyse kullanılır; eksikse yeniden çıkarılır
            if not (cached['qc'].get('ok') and cached['prior']) or files_ok(cached['prior'] + cached['current']):
                return cached
        t0 = time.time()
        pair = self._load_pair(r, series)
        (preal, pimg), (creal, cimg) = pair['prior'], pair['current']
        if pimg is None or cimg is None:
            res: SliceResult = dict(prior=[], current=[], qc=dict(ok=False, reason='series missing'))
        else:
            tx, qc = self.rigid_register(cimg, pimg)
            qc.update(prior_series=preal, current_series=creal)
            res = dict(prior=[], current=[], qc=qc)
            if qc['ok']:
                pri = sitk_to_canonical(sk.Resample(pimg, cimg, tx, sk.sitkLinear, 0.0))
                cur = sitk_to_canonical(cimg)
                plane = plane_of(creal)
                axis = PLANE_AXIS[plane] if plane else int(np.argmin(cur.shape))
                (lo_c, hi_c), (lo_p, hi_p) = window(cur), window(pri)
                other = tuple(i for i in range(3) if i != axis)
                # iki çekimin de kapsadığı düzlemler
                idx = pick_slices(
                    np.minimum((cur > lo_c).mean(axis=other), (pri > lo_p).mean(axis=other)), self.n_slices
                )
                for i, k in enumerate(idx):
                    for side, vol, lo, hi in (('prior', pri, lo_p, hi_p), ('current', cur, lo_c, hi_c)):
                        pth = f'{out_dir}/{side}_{series}_{i}.png'
                        self.renderer.to_png(np.take(vol, k, axis=axis), lo, hi, pth, axis)
                        res[side].append(pth)
                mid = idx[len(idx) // 2]
                self.renderer.overlay(
                    np.take(cur, mid, axis=axis),
                    np.take(pri, mid, axis=axis),
                    lo_c,
                    hi_c,
                    lo_p,
                    hi_p,
                    f'{out_dir}/qc_{series}.png',
                    axis,
                )
        res['qc']['seconds'] = round(time.time() - t0, 1)
        manifest.update({series: res})
        with self._lock:
            append_jsonl(self.layout.align_log, dict(case=case_id, series=series, **res['qc']))
        return res

    # ---------- toplu hazırlık ve okuma ----------
    def ensure(self, r: Record, series: str) -> None:
        """Bir çift-seri için kesitleri hazırlar: önce hizalı, olmazsa hizalamasız."""
        if self.align:
            res = self.extract_pair(r, series)
            self.pair_slices.setdefault(r['case_id'], {})[series] = res
            if res['qc'].get('ok') and res['prior']:
                return
        for a in (r['images']['prior_archive'], r['images']['current_archive']):
            got = self.extract_study(a, [series])
            with self._lock:
                self.study_slices.setdefault(a, {}).update(got)

    def prepare(self, records: Sequence[Record], workers: int = 4, log_every: int = 25) -> list[tuple[Any, str]]:
        """Örneklemdeki bütün çift-seriler için kesitleri hazırlar (önbellekte olanları atlar). Hataları döndürür."""
        jobs: dict[tuple[str, str], Record] = {}
        for r in records:
            for s in self.wanted_series(r):
                jobs[(r['case_id'], s)] = r
        t0 = time.time()
        errors: list[tuple[Any, str]] = []
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(self.ensure, r, s): (c, s) for (c, s), r in jobs.items()}
            for n, fu in enumerate(as_completed(futs), 1):
                try:
                    fu.result()
                except Exception as e:  # noqa: BLE001 - bir çift-serinin hatası diğerlerini durdurmasın
                    errors.append((futs[fu], repr(e)[:200]))
                if log_every and n % log_every == 0:
                    log.info('%d/%d çift-seri, %.0f s', n, len(futs), time.time() - t0)
        qcs = [v['qc'] for d in self.pair_slices.values() for v in d.values()]
        log.info(
            '%d çift-seri hazır (%d hizalı), hata %d, %.0f s',
            len(jobs),
            sum(q.get('ok', False) for q in qcs),
            len(errors),
            time.time() - t0,
        )
        for e in errors[:5]:
            log.warning('  hata %s', e)
        return errors

    def views(self, r: Record) -> list[View]:
        """[(seri, önceki_pngler, güncel_pngler, hizalı_mı)] — prepare() sonrası; boş seriler atlanır."""
        out: list[View] = []
        for s in self.wanted_series(r):
            al = self.pair_slices.get(r['case_id'], {}).get(s) if self.align else None
            if al and al['qc'].get('ok') and al['prior']:
                out.append((s, al['prior'], al['current'], True))
                continue
            pr = self.study_slices.get(r['images']['prior_archive'], {}).get(s, [])
            cu = self.study_slices.get(r['images']['current_archive'], {}).get(s, [])
            if pr and cu:
                out.append((s, pr, cu, False))
        return out

    # ---------- 3B modeller için ----------
    def export_study(self, archive: str, series_prefixes: Sequence[str] | None = None) -> str:
        """Bir çalışmanın bütün (ya da seçilen sekanslardaki) NIfTI dosyalarını bir klasöre çıkarır; klasör yolunu döner.

        Bir çalışma klasörü bekleyen modeller içindir (ör. tek çalışmadan rapor üretenler). Hizalama yapılmaz.
        Klasör modeller arasında ortaktır: önce yalnız bazı sekanslar çıkarıldıysa (`.prefixes.json`), daha geniş
        bir istek eksik serileri ekler. Önek süzgeci yalnızca hangi serilerin *çıkarılacağını* belirler; klasörde
        başka bir istekle çıkarılmış seriler de bulunabilir.
        """
        series_prefixes = list(series_prefixes) if series_prefixes else None  # boş liste = hepsi (eski davranış)
        sid = study_id(archive)
        out_dir = self.layout.study_export_dir(sid)
        done, prefix_file = f'{out_dir}/.done', f'{out_dir}/.prefixes.json'
        if os.path.exists(done):
            if not os.path.exists(prefix_file):  # tam dışa aktarım (ya da eski sürümün işareti)
                return out_dir
            exported = set(read_json(prefix_file, default=[]))
            if series_prefixes is not None and set(series_prefixes) <= exported:
                return out_dir
        else:
            exported = set()
        os.makedirs(out_dir, exist_ok=True)
        with StudyArchive(self.data_root, archive) as arc:
            for s, m in arc.members().items():
                if series_prefixes and not any(s.startswith(p) for p in series_prefixes):
                    continue
                target = f'{out_dir}/{s}' + ('.nii.gz' if m.endswith('.gz') else '.nii')
                if exported and os.path.exists(target):
                    continue
                with open(target, 'wb') as f:
                    f.write(arc.read(m))
        if series_prefixes:
            with open(prefix_file, 'w') as f:
                json.dump(sorted(exported | set(series_prefixes)), f)
        elif os.path.exists(prefix_file):
            os.remove(prefix_file)
        open(done, 'w').close()
        return out_dir

    def export_pair_volumes(
        self, r: Record, series: str, align: bool | None = None
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        """Önceki ve güncel hacmi NIfTI olarak yazar: (prior_path, current_path, qc).

        align=True: önceki hacim güncel hacmin ızgarasına rijit hizalanmış olarak yazılır (QC geçmezse hizalamasız).
        """
        sk = sitk()
        align = self.align if align is None else align
        out_dir = self.layout.volumes_dir(r['case_id'])
        os.makedirs(out_dir, exist_ok=True)
        pp = f'{out_dir}/prior_{series}{"_aligned" if align else ""}.nii.gz'
        cp = f'{out_dir}/current_{series}.nii.gz'
        qc_path = pp.replace('.nii.gz', '.json')
        if os.path.exists(pp) and os.path.exists(cp):
            return pp, cp, read_json(qc_path)
        pair = self._load_pair(r, series)
        (preal, pimg), (creal, cimg) = pair['prior'], pair['current']
        if pimg is None or cimg is None:
            return None, None, dict(ok=False, reason='series missing')
        qc: dict[str, Any] = dict(ok=False, aligned=False, prior_series=preal, current_series=creal)
        if align:
            tx, q = self.rigid_register(cimg, pimg)
            qc.update(q)
            if q['ok']:
                pimg = sk.Resample(pimg, cimg, tx, sk.sitkLinear, 0.0)
                qc['aligned'] = True
        sk.WriteImage(pimg, pp)
        sk.WriteImage(cimg, cp)
        with open(qc_path, 'w') as f:
            json.dump(qc, f)
        return pp, cp, qc
