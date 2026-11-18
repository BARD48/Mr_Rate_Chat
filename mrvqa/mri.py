"""MR arşivlerinden model girdisi hazırlama: 2B kesitler (VLM'ler için) ve 3B hacimler (3B modeller için).

Arşiv yapısı: <data_root>/<images.prior_archive>  ->  <çalışma>/img/<çalışma>_<seri>.nii.gz
Görüntüler hasta uzayında; önceki ve güncel çekim hizalı değil. align=True iken önceki hacim güncel hacme rijit
(6 serbestlik derecesi) hizalanır, güncel hacmin ızgarasına yeniden örneklenir ve iki çekimden aynı fiziksel düzlemler
kesilir. Hizalama kalite kontrolünden geçmezse o seri hizalamasız kesitlere döner.
Eksenel ve koronal kesitler radyolojik düzende: hastanın sağı görüntünün solunda.

Bütün çıktılar cache_dir altına yazılır ve tekrar çalıştırınca hazır olanlar atlanır (Colab kopmasına dayanıklı).
"""
import gzip
import json
import os
import re
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from PIL import Image

SEQ_PREFIX = {'FLAIR': ['flair'], 'T2': ['t2w'], 'T1c': ['t1w'], 'T1pre': ['t1w'], 'SWI': ['swi'],
              'multiple': ['flair', 't2w', 't1w'], None: ['t2w']}
PLANE_AXIS = {'sag': 0, 'cor': 1, 'axi': 2}   # as_closest_canonical (RAS) sonrası eksen
ALIGNED_NOTE = ', rigidly aligned to the current study (same planes)'


def _sitk():
    try:
        import SimpleITK as sitk
    except ModuleNotFoundError:
        import subprocess, sys
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'SimpleITK'])
        import SimpleITK as sitk
    return sitk


def study_id(archive):
    return os.path.basename(archive).split('_')[0]


def resolve(series, available):
    """Çalışmada aynı seri varsa o; yoksa aynı sekans ve düzlem; o da yoksa aynı sekans."""
    if series in available:
        return series
    seq, plane = series.split('-')[0], (series.split('-') + ['', ''])[2]
    same = sorted(s for s in available if s.startswith(seq + '-'))
    for s in same:
        if f'-{plane}' in s:
            return s
    return same[0] if same else None


def orient(a2d, axis):
    """Kanonik RAS kesit -> ekran: üst/ön yukarıda; eksenel ve koronal radyolojik düzende."""
    a = np.rot90(a2d)
    return np.fliplr(a) if axis in (1, 2) else a


def files_ok(paths):
    return bool(paths) and all(os.path.exists(p) for p in paths)


def window(vol):
    fg = vol[vol > 0]
    return np.percentile(fg, [1, 99.5]) if fg.size else (0.0, 1.0)


class MRIPrep:
    """Kesit ve hacim hazırlayıcı. Örnek:

        prep = MRIPrep(paths.data_root, paths.cache_dir, slices_per_series=5, img_size=384, align=True)
        prep.prepare(records, workers=4)            # örneklemdeki bütün çift-seriler için kesitleri hazırlar
        views = prep.views(record)                  # [(seri, önceki_png_listesi, güncel_png_listesi, hizalı_mı), ...]
        prior_nii, current_nii, qc = prep.export_pair_volumes(record, 'flair-raw-axi')   # 3B modeller için
    """

    def __init__(self, data_root, cache_dir, slices_per_series=5, img_size=384, max_series=2, align=True,
                 seed=20261118, max_rot_deg=30.0, max_shift_mm=80.0, min_gain=-0.01):
        self.data_root, self.cache = data_root, cache_dir
        self.n_slices, self.img_size, self.max_series, self.align = slices_per_series, img_size, max_series, align
        self.seed, self.max_rot, self.max_shift, self.min_gain = seed, max_rot_deg, max_shift_mm, min_gain
        self.tag = f's{slices_per_series}_px{img_size}'          # farklı ayarların kesitleri karışmasın
        self._lock = threading.Lock()
        self._mlock = threading.Lock()
        self.SL, self.PAIR = {}, {}

    def _write_manifest(self, manifest, updates):
        """Güncellemeyi diskteki manifest'e birleştirerek yazar (başka bir iş parçacığı arada yazmış olabilir)."""
        with self._mlock:
            cur = json.load(open(manifest)) if os.path.exists(manifest) else {}
            cur.update(updates)
            with open(manifest, 'w') as f:
                json.dump(cur, f)
            return cur

    # ---------- hangi seriler ----------
    def wanted_series(self, r):
        rs = (r.get('images') or {}).get('relevant_series') or []
        if not rs:
            rs = [p + '-raw-axi' for p in SEQ_PREFIX.get(r.get('sequence_focus'), ['t2w'])]
        return rs[:self.max_series]

    # ---------- arşiv okuma ----------
    def _members(self, zf, sid):
        members = [m for m in zf.namelist() if m.startswith(f'{sid}/img/{sid}_') and re.search(r'\.nii(\.gz)?$', m)]
        return {re.sub(r'\.nii(\.gz)?$', '', m.split(f'{sid}_', 1)[1]): m for m in members}

    def _to_png(self, arr2d, lo, hi, path, axis):
        a = np.clip((arr2d - lo) / max(hi - lo, 1e-6), 0, 1)
        a = (orient(a, axis) * 255).astype(np.uint8)
        h, w = a.shape
        side = max(h, w)
        canvas = np.zeros((side, side), np.uint8)
        canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = a
        Image.fromarray(canvas).resize((self.img_size, self.img_size), Image.BILINEAR).save(path)

    def _pick(self, keep_frac, n):
        keep = np.where(keep_frac > 0.2 * keep_frac.max())[0] if keep_frac.max() > 0 else np.arange(len(keep_frac))
        a, b = keep.min(), keep.max()
        return np.unique(np.linspace(a + 0.15 * (b - a), b - 0.15 * (b - a), n).round().astype(int))

    # ---------- hizalamasız, çalışma başına ----------
    def extract_study(self, archive, series_list):
        """{istenen_seri: [png yolları]} — tek çalışmanın kendi uzayında kesitleri."""
        sid = study_id(archive)
        out_dir = f'{self.cache}/slices_{self.tag}/{sid}'
        os.makedirs(out_dir, exist_ok=True)
        manifest = f'{out_dir}/manifest.json'
        have = json.load(open(manifest)) if os.path.exists(manifest) else {}
        # PNG'leri eksik kayıt (kopma) yeniden çıkarılır; [] = çalışmada bu seri yok
        todo = [s for s in series_list if s not in have or (have[s] and not files_ok(have[s]))]
        if not todo:
            return have
        with zipfile.ZipFile(os.path.join(self.data_root, archive)) as zf:
            available = self._members(zf, sid)
            for s in todo:
                real = resolve(s, available)
                if real is None:
                    have[s] = []
                    continue
                data = zf.read(available[real])
                if available[real].endswith('.gz'):
                    data = gzip.decompress(data)
                img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(data))
                vol = np.asanyarray(img.dataobj).astype(np.float32)
                vol = vol[..., 0] if vol.ndim == 4 else vol
                plane = next((p for p in PLANE_AXIS if f'-{p}' in real), None)
                axis = PLANE_AXIS[plane] if plane else int(np.argmax(img.header.get_zooms()[:3]))
                lo, hi = window(vol)
                idx = self._pick((vol > lo).mean(axis=tuple(i for i in range(3) if i != axis)), self.n_slices)
                paths = []
                for i, k in enumerate(idx):
                    p = f'{out_dir}/{s}_{i}.png'
                    self._to_png(np.take(vol, k, axis=axis), lo, hi, p, axis)
                    paths.append(p)
                have[s] = paths
        return self._write_manifest(manifest, {s: have[s] for s in todo})

    # ---------- hizalı, çift başına ----------
    def _sitk_from_member(self, zf, member):
        sitk = _sitk()
        suffix = '.nii.gz' if member.endswith('.gz') else '.nii'
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(zf.read(member)); path = f.name
        try:
            img = sitk.ReadImage(path)
        finally:
            os.remove(path)
        if img.GetDimension() == 4:
            size = list(img.GetSize()); size[3] = 0
            img = sitk.Extract(img, size, [0, 0, 0, 0])
        return sitk.Cast(img, sitk.sitkFloat32)

    @staticmethod
    def _iso(img, mm=2.0):
        sitk = _sitk()
        sp, sz = img.GetSpacing(), img.GetSize()
        new_sz = [max(int(round(sz[i] * sp[i] / mm)), 1) for i in range(3)]
        sm = sitk.SmoothingRecursiveGaussian(img, [max(mm / 2 - s / 2, 0.01) for s in sp])
        return sitk.Resample(sm, new_sz, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), [mm] * 3, img.GetDirection(), 0.0, sitk.sitkFloat32)

    @staticmethod
    def _ncc(a, b):
        sitk = _sitk()
        x, y = sitk.GetArrayViewFromImage(a).ravel(), sitk.GetArrayViewFromImage(b).ravel()
        m = (x > np.percentile(x, 20)) & (y > 0)
        if m.sum() < 1000:
            return 0.0
        x, y = x[m] - x[m].mean(), y[m] - y[m].mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))

    def rigid_register(self, fixed, moving):
        """Aynı hasta için rijit hizalama: Mattes karşılıklı bilgi, 2 mm kopyalarda iki seviyeli piramit."""
        sitk = _sitk()
        f2, m2 = self._iso(fixed), self._iso(moving)
        best = None
        for mode in (sitk.CenteredTransformInitializerFilter.MOMENTS, sitk.CenteredTransformInitializerFilter.GEOMETRY):
            init = sitk.CenteredTransformInitializer(f2, m2, sitk.Euler3DTransform(), mode)
            R = sitk.ImageRegistrationMethod()
            R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
            R.SetMetricSamplingStrategy(R.RANDOM)
            R.SetMetricSamplingPercentage(0.10, self.seed)
            R.SetInterpolator(sitk.sitkLinear)
            R.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3, numberOfIterations=300, relaxationFactor=0.6)
            R.SetOptimizerScalesFromPhysicalShift()
            R.SetShrinkFactorsPerLevel([2, 1])
            R.SetSmoothingSigmasPerLevel([2.0, 0.0])
            R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            R.SetInitialTransform(init, inPlace=False)
            tx = R.Execute(f2, m2)
            score = self._ncc(f2, sitk.Resample(m2, f2, tx, sitk.sitkLinear, 0.0))
            if best is None or score > best[1]:
                best = (tx, score)
        tx, after = best
        before = self._ncc(f2, sitk.Resample(m2, f2, sitk.Transform(), sitk.sitkLinear, 0.0))
        c = np.array(fixed.TransformContinuousIndexToPhysicalPoint([s / 2 for s in fixed.GetSize()]))
        tc = np.array(tx.TransformPoint(c.tolist()))
        Rm = np.stack([np.array(tx.TransformPoint((c + 10 * e).tolist())) - tc for e in np.eye(3)], 1) / 10
        rot = float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))
        shift = float(np.linalg.norm(tc - c))
        ok = (after - before) >= self.min_gain and rot <= self.max_rot and shift <= self.max_shift
        return tx, dict(ncc_before=round(before, 3), ncc_after=round(after, 3), rot_deg=round(rot, 1),
                        shift_mm=round(shift, 1), ok=bool(ok))

    @staticmethod
    def _sitk_to_canonical(img):
        sitk = _sitk()
        with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as f:
            path = f.name
        try:
            sitk.WriteImage(img, path)
            arr = np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)
        finally:
            os.remove(path)
        return arr

    def _load_pair(self, r, series):
        pa, ca = r['images']['prior_archive'], r['images']['current_archive']
        vols = {}
        for side, archive in (('prior', pa), ('current', ca)):
            sid = study_id(archive)
            with zipfile.ZipFile(os.path.join(self.data_root, archive)) as zf:
                available = self._members(zf, sid)
                real = resolve(series, available)
                vols[side] = (real, self._sitk_from_member(zf, available[real]) if real else None)
        return vols

    def extract_pair(self, r, series):
        """Bir çiftin bir serisi için hizalı kesitler: dict(prior=[...], current=[...], qc={...})."""
        sitk = _sitk()
        case_id = r['case_id']
        out_dir = f'{self.cache}/slices_aligned_{self.tag}/{case_id}'
        os.makedirs(out_dir, exist_ok=True)
        manifest = f'{out_dir}/manifest.json'
        have = json.load(open(manifest)) if os.path.exists(manifest) else {}
        if series in have:
            res = have[series]
            if not (res['qc'].get('ok') and res['prior']) or files_ok(res['prior'] + res['current']):
                return res      # önbellekte; QC'den geçmiş kayıt ancak bütün PNG'leri varsa kullanılır
        t0 = time.time()
        (preal, pimg), (creal, cimg) = self._load_pair(r, series).values()
        if pimg is None or cimg is None:
            res = dict(prior=[], current=[], qc=dict(ok=False, reason='series missing'))
        else:
            tx, qc = self.rigid_register(cimg, pimg)
            qc.update(prior_series=preal, current_series=creal)
            res = dict(prior=[], current=[], qc=qc)
            if qc['ok']:
                pri = self._sitk_to_canonical(sitk.Resample(pimg, cimg, tx, sitk.sitkLinear, 0.0))
                cur = self._sitk_to_canonical(cimg)
                plane = next((p for p in PLANE_AXIS if f'-{p}' in creal), None)
                axis = PLANE_AXIS[plane] if plane else int(np.argmin(cur.shape))
                (lo_c, hi_c), (lo_p, hi_p) = window(cur), window(pri)
                other = tuple(i for i in range(3) if i != axis)
                idx = self._pick(np.minimum((cur > lo_c).mean(axis=other), (pri > lo_p).mean(axis=other)), self.n_slices)
                for i, k in enumerate(idx):
                    for side, vol, lo, hi in (('prior', pri, lo_p, hi_p), ('current', cur, lo_c, hi_c)):
                        pth = f'{out_dir}/{side}_{series}_{i}.png'
                        self._to_png(np.take(vol, k, axis=axis), lo, hi, pth, axis)
                        res[side].append(pth)
                mid = idx[len(idx) // 2]
                self._overlay(np.take(cur, mid, axis=axis), np.take(pri, mid, axis=axis), lo_c, hi_c, lo_p, hi_p,
                              f'{out_dir}/qc_{series}.png', axis)
        res['qc']['seconds'] = round(time.time() - t0, 1)
        have[series] = res
        self._write_manifest(manifest, {series: res})
        with self._lock:
            with open(f'{self.cache}/align_log.jsonl', 'a') as f:
                f.write(json.dumps(dict(case=case_id, series=series, **res['qc'])) + '\n')
        return res

    def _overlay(self, cur2d, pri2d, lo_c, hi_c, lo_p, hi_p, path, axis):
        c = orient(np.clip((cur2d - lo_c) / max(hi_c - lo_c, 1e-6), 0, 1), axis)
        p = orient(np.clip((pri2d - lo_p) / max(hi_p - lo_p, 1e-6), 0, 1), axis)
        rgb = np.stack([p, c, p * 0.5 + c * 0.5], -1)   # önceki kırmızı, güncel yeşil
        Image.fromarray((rgb * 255).astype(np.uint8)).resize((self.img_size, self.img_size)).save(path)

    # ---------- toplu hazırlık ve okuma ----------
    def ensure(self, r, series):
        if self.align:
            res = self.extract_pair(r, series)
            self.PAIR.setdefault(r['case_id'], {})[series] = res
            if res['qc'].get('ok') and res['prior']:
                return
        for a in (r['images']['prior_archive'], r['images']['current_archive']):
            got = self.extract_study(a, [series])
            with self._lock:
                self.SL.setdefault(a, {}).update(got)

    def prepare(self, records, workers=4, log_every=25):
        """Örneklemdeki bütün çift-seriler için kesitleri hazırlar (önbellekte olanları atlar)."""
        jobs = {}
        for r in records:
            for s in self.wanted_series(r):
                jobs[(r['case_id'], s)] = r
        t0, errors = time.time(), []
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(self.ensure, r, s): (c, s) for (c, s), r in jobs.items()}
            for n, fu in enumerate(as_completed(futs), 1):
                try:
                    fu.result()
                except Exception as e:
                    errors.append((futs[fu], repr(e)[:200]))
                if log_every and n % log_every == 0:
                    print(f'{n}/{len(futs)} çift-seri, {time.time() - t0:.0f} s')
        qcs = [v['qc'] for d in self.PAIR.values() for v in d.values()]
        print(f'{len(jobs)} çift-seri hazır ({sum(q.get("ok", False) for q in qcs)} hizalı), hata {len(errors)}, {time.time() - t0:.0f} s')
        for e in errors[:5]:
            print('  hata', e)
        return errors

    def views(self, r):
        """[(seri, önceki_pngler, güncel_pngler, hizalı_mı)] — prepare() sonrası; boş seriler atlanır."""
        out = []
        for s in self.wanted_series(r):
            al = self.PAIR.get(r['case_id'], {}).get(s) if self.align else None
            if al and al['qc'].get('ok') and al['prior']:
                out.append((s, al['prior'], al['current'], True))
                continue
            pr = self.SL.get(r['images']['prior_archive'], {}).get(s, [])
            cu = self.SL.get(r['images']['current_archive'], {}).get(s, [])
            if pr and cu:
                out.append((s, pr, cu, False))
        return out

    # ---------- 3B modeller için ----------
    def export_study(self, archive, series_prefixes=None):
        """Bir çalışmanın bütün (ya da seçilen sekanslardaki) NIfTI dosyalarını bir klasöre çıkarır; klasör yolunu döner.
        Bir çalışma klasörü bekleyen modeller içindir (ör. tek çalışmadan rapor üretenler). Hizalama yapılmaz."""
        sid = study_id(archive)
        out_dir = f'{self.cache}/studies/{sid}'
        done = f'{out_dir}/.done'
        if os.path.exists(done):
            return out_dir
        os.makedirs(out_dir, exist_ok=True)
        with zipfile.ZipFile(os.path.join(self.data_root, archive)) as zf:
            for s, m in self._members(zf, sid).items():
                if series_prefixes and not any(s.startswith(p) for p in series_prefixes):
                    continue
                with open(f'{out_dir}/{s}' + ('.nii.gz' if m.endswith('.gz') else '.nii'), 'wb') as f:
                    f.write(zf.read(m))
        open(done, 'w').close()
        return out_dir

    def export_pair_volumes(self, r, series, align=None):
        """Önceki ve güncel hacmi NIfTI olarak yazar: (prior_path, current_path, qc).
        align=True: önceki hacim güncel hacmin ızgarasına rijit hizalanmış olarak yazılır (QC geçmezse hizalamasız)."""
        sitk = _sitk()
        align = self.align if align is None else align
        out_dir = f'{self.cache}/volumes/{r["case_id"]}'
        os.makedirs(out_dir, exist_ok=True)
        pp, cp = f'{out_dir}/prior_{series}{"_aligned" if align else ""}.nii.gz', f'{out_dir}/current_{series}.nii.gz'
        qc_path = pp.replace('.nii.gz', '.json')
        if os.path.exists(pp) and os.path.exists(cp):
            return pp, cp, (json.load(open(qc_path)) if os.path.exists(qc_path) else {})
        (preal, pimg), (creal, cimg) = self._load_pair(r, series).values()
        if pimg is None or cimg is None:
            return None, None, dict(ok=False, reason='series missing')
        qc = dict(ok=False, aligned=False, prior_series=preal, current_series=creal)
        if align:
            tx, q = self.rigid_register(cimg, pimg)
            qc.update(q)
            if q['ok']:
                pimg = sitk.Resample(pimg, cimg, tx, sitk.sitkLinear, 0.0)
                qc['aligned'] = True
        sitk.WriteImage(pimg, pp)
        sitk.WriteImage(cimg, cp)
        with open(qc_path, 'w') as f:
            json.dump(qc, f)
        return pp, cp, qc
