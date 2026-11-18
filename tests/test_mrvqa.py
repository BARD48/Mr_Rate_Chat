"""mrvqa testleri: gerçek veri olmadan, sentetik soru-cevap kayıtları ve sentetik MR arşivleriyle.
Çalıştırma: python -m unittest discover tests"""
import gzip
import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile

import numpy as np

from mrvqa import data, evaluate, prompts, sampling
from mrvqa.runs import Run

TYPES = ['interval_change', 'lesion_location', 'stability', 'surgical_status', 'differential_reasoning']
LABEL = {'interval_change': 'increased', 'lesion_location': 'left', 'stability': 'stable', 'surgical_status': 'recurrence',
         'differential_reasoning': 'see_answer'}


def fake_records(n_pairs=30, split='test'):
    recs = []
    for i in range(n_pairs):
        cid = f'{i}_PRIOR{i:05d}_CURR{i:05d}'
        for j, t in enumerate(TYPES[: 2 + i % 4]):
            recs.append(dict(qa_id=f'{cid}_q{j + 1:02d}', case_id=cid, patient_uid=str(i), split=split, question_type=t,
                             question='Q?', answer='A.', answer_label=LABEL[t] if i % 3 else 'no', interval_days=100 + i,
                             distractor=(i % 5 == 0), sequence_focus='FLAIR',
                             images=dict(prior_archive=f'b1/PRIOR{i:05d}_mri_only.zip', current_archive=f'b1/CURR{i:05d}_mri_only.zip',
                                         relevant_series=['flair-raw-axi'])))
    return recs


def write_nifti_zip(path, sid, vol, affine):
    import nibabel as nib
    buf = io.BytesIO()
    img = nib.Nifti1Image(vol.astype(np.float32), affine)
    data = gzip.compress(img.to_bytes())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, 'w') as zf:
        zf.writestr(f'{sid}/img/{sid}_flair-raw-axi.nii.gz', data)


def phantom(shift_vox=(0, 0, 0)):
    """Kafa benzeri elipsoid + iç yapı; shift ile önceki çekimde kayık."""
    z, y, x = np.mgrid[0:40, 0:64, 0:64].astype(np.float32)
    cz, cy, cx = 20 + shift_vox[2], 32 + shift_vox[1], 32 + shift_vox[0]
    head = (((x - cx) / 26) ** 2 + ((y - cy) / 22) ** 2 + ((z - cz) / 16) ** 2) < 1
    inner = (((x - cx - 6) / 6) ** 2 + ((y - cy) / 9) ** 2 + ((z - cz) / 6) ** 2) < 1
    vol = head * 100.0 + inner * 150.0 + (np.sin(x / 3) * np.cos(y / 4) * 20) * head
    return np.transpose(vol, (2, 1, 0))   # (x, y, z)


class TestDataSamplingEval(unittest.TestCase):
    def test_sampling_is_deterministic_and_pair_level(self):
        recs = fake_records()
        a = sampling.make_sample(recs, 10, seed=1)
        self.assertEqual(a, sampling.make_sample(recs, 10, seed=1))
        self.assertEqual(len(a), 10)
        sel = sampling.select(recs, a)
        self.assertEqual({r['case_id'] for r in sel}, set(a))
        # bir çiftin bütün soruları gelir
        self.assertEqual(len(sel), sum(1 for r in recs if r['case_id'] in set(a)))

    def test_stratified_covers_rare_types(self):
        recs = fake_records()
        ids = sampling.make_sample(recs, 6, strategy='stratified', seed=3)
        types = {r['question_type'] for r in sampling.select(recs, ids)}
        self.assertTrue({'surgical_status', 'differential_reasoning'} <= types)

    def test_filters(self):
        recs = fake_records()
        ids = sampling.make_sample(recs, 100, distractor=True)
        self.assertTrue(all(int(c.split('_')[0]) % 5 == 0 for c in ids))

    def test_save_load_sample(self):
        with tempfile.TemporaryDirectory() as d:
            p = sampling.save_sample(['a', 'b'], os.path.join(d, 's', 'x'), seed=1, strategy='random')
            self.assertEqual(sampling.load_sample(p), ['a', 'b'])
            self.assertEqual(json.load(open(p[:-4] + '.json'))['n_pairs'], 2)

    def test_score_excludes_open_ended_and_counts_missing(self):
        recs = fake_records()
        perfect = {r['qa_id']: str(r['answer_label']) for r in recs}
        res = evaluate.score(recs, perfect)
        self.assertEqual((res['micro'], res['macro'], res['missing']), (1.0, 1.0, 0))
        self.assertNotIn('differential_reasoning', res['per_type'])
        res = evaluate.score(recs, {})
        self.assertEqual(res['micro'], 0.0)
        self.assertEqual(res['missing'], res['n'])

    def test_model_input_drops_answer_fields(self):
        r = fake_records()[0]
        self.assertFalse(set(data.ANSWER_FIELDS) & set(data.model_input(r)))

    def test_parse_label(self):
        labels = {'resolution': ['partially_resolved', 'persistent', 'resolved']}
        self.assertEqual(prompts.parse_label('Label: persistent\nbecause', 'resolution', labels), 'persistent')
        self.assertEqual(prompts.parse_label('It is partially_resolved now', 'resolution', labels), 'partially_resolved')
        self.assertIsNone(prompts.parse_label('no idea', 'resolution', labels))


class TestRun(unittest.TestCase):
    def test_resume_and_finish(self):
        recs, train = fake_records(), fake_records(split='train')
        with tempfile.TemporaryDirectory() as d:
            run = Run(d, 'dummy', 'baha', 't1', config=dict(x=1))
            for r in recs[:5]:
                run.add(r, 'Label: x', str(r['answer_label']))
            run2 = Run(d, 'dummy', 'baha', 't1')          # "kopma" sonrası
            self.assertTrue(run2.done(recs[0]['qa_id']))
            for r in recs:
                if not run2.done(r['qa_id']):
                    run2.add(r, 'Label: x', str(r['answer_label']))
            m = run2.finish(recs, train)
            self.assertEqual(m['result']['micro'], 1.0)
            self.assertTrue(os.path.exists(os.path.join(run2.dir, 'metrics.json')))


class TestMRIPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.root, cls.cache = os.path.join(cls.tmp, 'data'), os.path.join(cls.tmp, 'cache')
        aff = np.diag([2.0, 2.0, 3.0, 1.0])
        write_nifti_zip(os.path.join(cls.root, 'b1/PRIOR00001_mri_only.zip'), 'PRIOR00001', phantom((4, -3, 1)), aff)
        write_nifti_zip(os.path.join(cls.root, 'b1/CURR00001_mri_only.zip'), 'CURR00001', phantom(), aff)
        cls.rec = [r for r in fake_records() if r['case_id'] == '1_PRIOR00001_CURR00001'][0]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_aligned_and_unaligned_slices_and_volumes(self):
        from mrvqa.mri import MRIPrep
        prep = MRIPrep(self.root, self.cache, slices_per_series=3, img_size=64, align=True)
        errors = prep.prepare([self.rec], workers=1)
        self.assertEqual(errors, [])
        qc = prep.PAIR[self.rec['case_id']]['flair-raw-axi']['qc']
        self.assertTrue(qc['ok'], qc)
        self.assertGreater(qc['ncc_after'], qc['ncc_before'])
        self.assertAlmostEqual(qc['shift_mm'], np.linalg.norm([8, 6, 3]), delta=2.0)
        views = prep.views(self.rec)
        self.assertEqual(len(views), 1)
        s, pr, cu, aligned = views[0]
        self.assertTrue(aligned)
        self.assertEqual((len(pr), len(cu)), (3, 3))
        self.assertTrue(all(os.path.exists(p) for p in pr + cu))
        msgs, imgs = prompts.chat_messages(self.rec, views, {'interval_change': ['increased']})
        self.assertEqual(len(imgs), 6)
        self.assertIn('rigidly aligned', msgs[1]['content'][0]['text'])
        # hizalamasız mod
        prep2 = MRIPrep(self.root, self.cache, slices_per_series=3, img_size=64, align=False)
        prep2.prepare([self.rec], workers=1)
        self.assertFalse(prep2.views(self.rec)[0][3])
        # 3B hacim dışa aktarma
        pp, cp, vqc = prep.export_pair_volumes(self.rec, 'flair-raw-axi')
        self.assertTrue(os.path.exists(pp) and os.path.exists(cp) and vqc['aligned'])
        import nibabel as nib
        self.assertEqual(nib.load(pp).shape, nib.load(cp).shape)
        # kopma sonrası: manifest'te kayıtlı ama Drive'a yazılamamış PNG yeniden üretilir
        os.remove(pr[-1]); os.remove(prep2.views(self.rec)[0][2][0])
        prep3 = MRIPrep(self.root, self.cache, slices_per_series=3, img_size=64, align=True)
        prep3.prepare([self.rec], workers=1)
        self.assertTrue(os.path.exists(pr[-1]))
        prep4 = MRIPrep(self.root, self.cache, slices_per_series=3, img_size=64, align=False)
        prep4.prepare([self.rec], workers=1)
        self.assertTrue(all(os.path.exists(p) for p in prep4.views(self.rec)[0][1] + prep4.views(self.rec)[0][2]))
        # çalışma klasörü dışa aktarma
        d = prep.export_study(self.rec['images']['current_archive'])
        self.assertTrue(os.path.exists(os.path.join(d, 'flair-raw-axi.nii.gz')))


if __name__ == '__main__':
    unittest.main()
