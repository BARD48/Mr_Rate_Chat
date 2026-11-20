"""Görüntü hazırlığı: seri eşleme, hizalama, kesitler, hacimler ve ortak önbellek."""

from __future__ import annotations

import json
import os

import nibabel as nib
import numpy as np
import pytest
from _synth import SHIFT_VOX

from mrvqa import MRIPreparer
from mrvqa.imaging import CacheLayout, align_summary, orient, overlay_paths, plane_of, resolve, wanted_series, window


def test_resolve_fallbacks():
    assert resolve('flair-raw-axi', ['flair-raw-axi', 'flair-raw-sag']) == 'flair-raw-axi'
    assert resolve('flair-raw-axi', ['flair-raw-sag', 'flair-raw-cor']) == 'flair-raw-cor'  # alfabetik ilk
    assert resolve('flair-raw-axi', ['flair-raw-sag', 'flair-raw-axi-3']) == 'flair-raw-axi-3'  # aynı düzlem önce
    assert resolve('swi-raw-axi', ['flair-raw-axi']) is None


def test_wanted_series_and_plane():
    assert wanted_series({'images': {'relevant_series': ['a', 'b', 'c']}}, 2) == ['a', 'b']
    assert wanted_series({'sequence_focus': 'multiple'}, 3) == ['flair-raw-axi', 't2w-raw-axi', 't1w-raw-axi']
    assert wanted_series({}, 2) == ['t2w-raw-axi']
    assert plane_of('t1w-raw-sag-2') == 'sag'
    assert plane_of('weird') is None


def test_orient_is_radiological_and_window():
    a = np.arange(12, dtype=float).reshape(3, 4)
    assert orient(a, 0).tolist() == np.rot90(a).tolist()
    assert orient(a, 2).tolist() == np.fliplr(np.rot90(a)).tolist()
    lo, hi = window(np.linspace(-5, 100, 1000).reshape(10, 10, 10))
    assert 0 < lo < hi <= 100
    assert tuple(window(np.zeros((2, 2, 2)))) == (0.0, 1.0)


def test_cache_layout_matches_existing_drive_cache():
    lay = CacheLayout('/c', 5, 384)
    assert lay.tag == 's5_px384'
    assert lay.pair_slices_dir('case') == '/c/slices_aligned_s5_px384/case'
    assert lay.study_slices_dir('S1') == '/c/slices_s5_px384/S1'
    assert lay.study_export_dir('S1') == '/c/studies/S1'
    assert lay.volumes_dir('case') == '/c/volumes/case'
    assert lay.align_log == '/c/align_log.jsonl'


def _record(project, case_prefix, split='test'):
    return next(r for r in project.records[split] if r['case_id'].startswith(case_prefix))


def test_aligned_slices_and_qc(project, fresh_paths):
    prep = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True)
    rec = _record(project, '0_')
    assert prep.prepare([rec], workers=1) == []
    qc = prep.pair_slices[rec['case_id']]['flair-raw-axi']['qc']
    assert qc['ok'], qc
    assert qc['ncc_after'] > qc['ncc_before']
    assert qc['shift_mm'] == pytest.approx(np.linalg.norm(np.array(SHIFT_VOX) * [2, 2, 3]), abs=2.0)
    ((s, pr, cu, aligned),) = prep.views(rec)
    assert (s, aligned, len(pr), len(cu)) == ('flair-raw-axi', True, 3, 3)
    assert all(os.path.exists(p) for p in pr + cu)
    assert align_summary(fresh_paths.cache_dir).startswith('1 çift-seri, QC geçen 100.0%')
    assert len(overlay_paths(fresh_paths.cache_dir)) == 1


def test_qc_failure_and_fallback_series(project, fresh_paths):
    prep = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True)
    far, other_plane = _record(project, '2_'), _record(project, '1_')
    prep.prepare([far, other_plane], workers=2)
    assert prep.pair_slices[far['case_id']]['flair-raw-axi']['qc']['ok'] is False  # 100 mm kayma
    assert prep.views(far)[0][3] is False  # hizalamasız kesitlere düştü
    qc = prep.pair_slices[other_plane['case_id']]['flair-raw-axi']['qc']
    assert qc['prior_series'] == 'flair-raw-cor'  # önceki çalışmada eksenel yok: aynı sekansın alfabetik ilki


def test_unaligned_mode(project, fresh_paths):
    prep = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=False)
    rec = _record(project, '0_')
    prep.prepare([rec], workers=1)
    assert prep.views(rec)[0][3] is False
    assert prep.pair_slices == {}


def test_parallel_series_of_one_pair_keep_manifest_complete(project, fresh_paths):
    """İki seri aynı çiftin manifest'ine paralel yazınca ikisi de kalmalı (eskiden biri kaybolabiliyordu)."""
    prep = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True)
    rec = next(
        r for r in project.records['test'] if r['case_id'].startswith('3_') and r['question_type'] == 'stability'
    )
    assert prep.wanted_series(rec) == ['flair-raw-axi', 't2w-raw-axi']
    prep.prepare([rec], workers=4)
    manifest = os.path.join(prep.layout.pair_slices_dir(rec['case_id']), 'manifest.json')
    assert set(json.load(open(manifest))) == {'flair-raw-axi', 't2w-raw-axi'}
    again = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True)
    again.prepare([rec], workers=1)  # önbellekten
    assert [v[0] for v in again.views(rec)] == ['flair-raw-axi', 't2w-raw-axi']


def test_missing_png_after_disconnect_is_regenerated(project, fresh_paths):
    """Colab kopunca manifest Drive'a yazılıp bazı PNG'ler yazılamayabiliyor; o seri yeniden çıkarılmalı."""
    rec, far = _record(project, '0_'), _record(project, '2_')  # far: QC'den geçmez, hizalamasız kesitlere düşer
    MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True).prepare(
        [rec, far], workers=1
    )
    first = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True)
    first.prepare([rec, far], workers=1)
    aligned_png = first.views(rec)[0][1][-1]
    unaligned_png = first.views(far)[0][2][0]
    os.remove(aligned_png)
    os.remove(unaligned_png)
    again = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, slices_per_series=3, img_size=64, align=True)
    assert again.prepare([rec, far], workers=1) == []
    assert os.path.exists(aligned_png) and os.path.exists(unaligned_png)
    assert all(os.path.exists(p) for r in (rec, far) for v in again.views(r) for p in v[1] + v[2])


def test_export_pair_volumes(project, fresh_paths):
    prep = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir, align=True)
    rec = _record(project, '0_')
    pp, cp, qc = prep.export_pair_volumes(rec, 'flair-raw-axi')
    assert qc['aligned'] and nib.load(pp).shape == nib.load(cp).shape
    assert prep.export_pair_volumes(rec, 'flair-raw-axi') == (pp, cp, qc)  # önbellekten
    assert prep.export_pair_volumes(rec, 'swi-raw-axi') == (None, None, {'ok': False, 'reason': 'series missing'})


def test_export_study_shared_folder_is_completed(project, fresh_paths):
    """Önce süzgeçli (ör. AutoRG), sonra tam (ör. NeuroVFM) dışa aktarım: klasör tamamlanmalı."""
    prep = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir)
    archive = _record(project, '0_')['images']['prior_archive']
    d = prep.export_study(archive, series_prefixes=['t2w'])
    assert sorted(os.listdir(d)) == ['.done', '.prefixes.json', 't2w-raw-axi.nii.gz']
    assert prep.export_study(archive, series_prefixes=['t2w']) == d
    prep.export_study(archive)
    assert sorted(os.listdir(d)) == ['.done', 'flair-raw-axi.nii.gz', 't2w-raw-axi.nii.gz']
    assert os.path.getsize(os.path.join(d, '.done')) == 0  # tam dışa aktarımın işareti eskisi gibi boş


def test_export_study_legacy_marker_is_trusted(project, fresh_paths):
    prep = MRIPreparer(fresh_paths.data_root, fresh_paths.cache_dir)
    archive = _record(project, '0_')['images']['current_archive']
    d = prep.layout.study_export_dir('CURRA00000')
    os.makedirs(d)
    open(os.path.join(d, '.done'), 'w').close()  # eski sürümün boş işareti
    assert prep.export_study(archive) == d
    assert os.listdir(d) == ['.done']
