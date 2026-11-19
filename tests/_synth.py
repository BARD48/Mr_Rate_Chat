"""Testler için sentetik veri: gerçek veri olmadan soru-cevap kayıtları, MR zip arşivleri ve örneklem dosyaları.

Hacimler kafa benzeri bir elipsoid + iç yapı + tek taraflı lezyondur; önceki çekim bilinen bir miktar kaydırılır.
"""

from __future__ import annotations

import gzip
import json
import os
import zipfile
from dataclasses import dataclass

import nibabel as nib
import numpy as np

TYPES = ['interval_change', 'lesion_location', 'stability', 'surgical_status', 'differential_reasoning']
LABEL = {
    'interval_change': 'increased',
    'lesion_location': 'left',
    'stability': 'stable',
    'surgical_status': 'recurrence',
    'differential_reasoning': 'see_answer',
}
AFFINE = np.diag([2.0, 2.0, 3.0, 1.0])
SHIFT_VOX = (4, -3, 1)  # önceki çekimin kayması (voksel): 8, 6, 3 mm


def fake_records(n_pairs: int = 30, split: str = 'test', archives: dict | None = None) -> list[dict]:
    """Her çiftte 2-5 soru; her 3 çiftten biri farklı etiketli; her 5 çiftten biri çeldirici."""
    recs = []
    for i in range(n_pairs):
        cid = f'{i}_PRIOR{i:05d}_CURR{i:05d}'
        images = (archives or {}).get(i % 3) or dict(
            prior_archive=f'b1/PRIOR{i:05d}_mri_only.zip', current_archive=f'b1/CURR{i:05d}_mri_only.zip'
        )
        for j, t in enumerate(TYPES[: 2 + i % 4]):
            recs.append(
                dict(
                    qa_id=f'{cid}_q{j + 1:02d}',
                    case_id=cid,
                    patient_uid=f'{split}{i}',
                    split=split,
                    question_type=t,
                    question=f'Q{j}?',
                    answer='A.',
                    answer_label=LABEL[t] if i % 3 else 'no',
                    interval_days=100 + i,
                    distractor=(i % 5 == 0),
                    sequence_focus='FLAIR',
                    evidence=[{'quote': 'x'}],
                    images=dict(images, relevant_series=['flair-raw-axi']),
                    # train kayıtlarının yarısı yeni kurallarla yazılmış ('trainhard'), yarısı dönüştürülmüş
                    **({'derived_from': 'trainhard_api' if i % 2 == 0 else 'converted'} if split == 'train' else {}),
                )
            )
    return recs


def phantom(shift_vox=(0, 0, 0), bright: float = 1.0) -> np.ndarray:
    """(x, y, z) sırasında 64x64x40 hacim."""
    z, y, x = np.mgrid[0:40, 0:64, 0:64].astype(np.float32)
    cz, cy, cx = 20 + shift_vox[2], 32 + shift_vox[1], 32 + shift_vox[0]
    head = (((x - cx) / 26) ** 2 + ((y - cy) / 22) ** 2 + ((z - cz) / 16) ** 2) < 1
    inner = (((x - cx - 6) / 6) ** 2 + ((y - cy) / 9) ** 2 + ((z - cz) / 6) ** 2) < 1
    vol = head * 100.0 + inner * 150.0 + (np.sin(x / 3) * np.cos(y / 4) * 20) * head
    return (np.transpose(vol, (2, 1, 0)) * bright).astype(np.float32)


def write_study(path: str, sid: str, series: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, 'w') as zf:
        for name, (vol, aff) in series.items():
            data = gzip.compress(nib.Nifti1Image(vol, aff).to_bytes(), mtime=0)
            zf.writestr(f'{sid}/img/{sid}_{name}.nii.gz', data)


@dataclass
class SyntheticProject:
    drive: str
    qa_dir: str
    data_root: str
    repo_dir: str
    records: dict[str, list[dict]]

    @property
    def samples_dir(self) -> str:
        return os.path.join(self.repo_dir, 'samples')


def build_project(root: str) -> SyntheticProject:
    """`<root>/drive` (Drive yapısı) ve `<root>/repo/samples` (örneklemler).

    Üç çift türü: 0 = hizalanabilir kayma (flair + t2), 1 = önceki çalışmada yalnız başka düzlem (yedek seri),
    2 = 100 mm kayık (hizalama QC'si geçmez -> hizalamasız kesit).
    """
    drive = os.path.join(root, 'drive')
    qa_dir = os.path.join(drive, 'zorlastirilmis_set_20830')
    data_root = os.path.join(drive, 'data', 'Mr-Rate', 'MR-RATE_Longitudinal_8374')
    far = AFFINE.copy()
    far[:3, 3] = [100.0, 0, 0]
    studies = {
        'PRIORA0000': {'flair-raw-axi': (phantom(SHIFT_VOX), AFFINE), 't2w-raw-axi': (phantom(SHIFT_VOX, 0.7), AFFINE)},
        'CURRA00000': {'flair-raw-axi': (phantom(), AFFINE), 't2w-raw-axi': (phantom(bright=0.7), AFFINE)},
        'PRIORB0001': {'flair-raw-cor': (phantom((1, 1, 0)), AFFINE), 'flair-raw-sag': (phantom((1, 1, 0)), AFFINE)},
        'CURRB00001': {'flair-raw-axi': (phantom(), AFFINE)},
        'PRIORC0002': {'flair-raw-axi': (phantom(), far)},
        'CURRC00002': {'flair-raw-axi': (phantom(), AFFINE)},
    }
    rel = {}
    for sid, series in studies.items():
        rel[sid] = f'mri_sade/batch00/{sid}_mri_only.zip'
        write_study(os.path.join(data_root, rel[sid]), sid, series)
    archives = {
        k: dict(prior_archive=rel[f'PRIOR{c}000{k}'], current_archive=rel[f'CURR{c}0000{k}'])
        for k, c in enumerate('ABC')
    }
    records = {s: fake_records(n, s, archives) for s, n in (('train', 12), ('val', 6), ('test', 9))}
    for s in ('val', 'test'):  # çift 3 (tür 0): stability sorusu iki seri ister
        for r in records[s]:
            if r['case_id'].startswith('3_') and r['question_type'] == 'stability':
                r['images']['relevant_series'] = ['flair-raw-axi', 't2w-raw-axi']
    os.makedirs(qa_dir, exist_ok=True)
    for split, rs in records.items():
        text = ''.join(json.dumps(r) + '\n' for r in rs)
        if split == 'train':
            with open(os.path.join(qa_dir, 'qa_train.jsonl.gz'), 'wb') as f:
                f.write(gzip.compress(text.encode(), mtime=0))
        else:
            with open(os.path.join(qa_dir, f'qa_{split}.jsonl'), 'w', encoding='utf-8') as f:
                f.write(text)
    repo = os.path.join(root, 'repo')
    samples = os.path.join(repo, 'samples')
    os.makedirs(samples, exist_ok=True)
    for name, split, ids in (
        ('test_mini_100', 'test', [0, 1, 2, 4]),
        ('test_pilot_50', 'test', [0, 1]),
        ('val_mini_50', 'val', [0, 1, 2]),
        ('train_pilot_150', 'train', [0, 1, 2, 3]),
    ):
        cases = sorted({r['case_id'] for r in records[split] if int(r['case_id'].split('_')[0]) in ids})
        with open(os.path.join(samples, f'{name}.txt'), 'w') as f:
            f.write('\n'.join(cases) + '\n')
    return SyntheticProject(drive, qa_dir, data_root, repo, records)


class FakeAnswerer:
    """Ortak cevaplayıcının yerine: istemdeki ilk izinli etiketi söyler."""

    model_id = 'fake/answerer'

    def __init__(self, *args, **kwargs) -> None:
        self.prompts: list[str] = []

    def answer(self, prompt: str) -> str:
        self.prompts.append(prompt)
        allowed = prompt.split('Allowed labels: ', 1)[1].split('\n', 1)[0].split(', ')
        return f'Label: {allowed[0]}\nfake'
