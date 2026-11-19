"""Deney kaydı: tahminleri tek tek Drive'a yazar (kopmaya dayanıklı), bitince ölçer ve repo'ya girecek özeti üretir.

Notebook'larda genellikle `Experiment.run(model)` bunu kendisi yönetir. Elle kullanım:

    run = Run(paths.runs_dir, model='medgemma_1_5', owner='ibrahim', name='zeroshot_testmini', config={...})
    for r in records:
        if run.done(r['qa_id']): continue
        raw = predict(r)
        run.add(r, raw, prompts.parse(raw, r['question_type']))
    result = run.finish(gold_records=records, train_records=train)   # metrics.json + özet
"""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

from .data import Record
from .evaluate import baseline, read_predictions, report, score
from .log import get_logger

log = get_logger(__name__)

#: Trainer'ın bir checkpoint'te yazdığı ve kaldığı yerden devam için gereken dosyalar.
CHECKPOINT_FILES = ('trainer_state.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt')


def last_good_checkpoint(run_dir: str, required: Sequence[str] = CHECKPOINT_FILES) -> str | None:
    """`run_dir` içindeki en yeni *tam* `checkpoint-N` klasörü; yoksa None.

    Colab checkpoint yazılırken koparsa son klasör yarım kalabilir (dosya eksik, boş ya da bozuk JSON). Böyle bir
    klasör atlanır ve bir öncekinden devam edilir (`save_total_limit=2` bir öncekini saklar).
    """
    if not os.path.isdir(run_dir):
        return None
    names = [d for d in os.listdir(run_dir) if d.startswith('checkpoint-') and d.split('-', 1)[1].isdigit()]
    for d in sorted(names, key=lambda d: int(d.split('-', 1)[1]), reverse=True):
        p = os.path.join(run_dir, d)
        try:
            if all(os.path.getsize(os.path.join(p, n)) > 0 for n in required):
                with open(os.path.join(p, 'trainer_state.json'), encoding='utf-8') as f:
                    json.load(f)
                return p
        except (OSError, ValueError):
            pass
        log.warning('yarım checkpoint atlandı (kopma sırasında yazılmış olabilir): %s', p)
    return None


class Run:
    """Bir koşunun klasörü: `<runs_dir>/<model>/<sahip>_<koşu>/` (predictions.jsonl, config.json, metrics.json)."""

    def __init__(
        self, runs_dir: str, model: str, owner: str, name: str, config: Mapping[str, Any] | None = None
    ) -> None:
        self.model, self.owner, self.name, self.config = model, owner, name, dict(config or {})
        self.dir = os.path.join(runs_dir, model, f'{owner}_{name}')
        os.makedirs(self.dir, exist_ok=True)
        self.pred_path = os.path.join(self.dir, 'predictions.jsonl')
        self._done = set(read_predictions(self.pred_path)) if os.path.exists(self.pred_path) else set()
        if self._done:
            log.info('%d tahmin zaten kayıtlı, kaldığı yerden devam: %s', len(self._done), self.pred_path)
        with open(os.path.join(self.dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(model=model, owner=owner, name=name, **self.config), f, ensure_ascii=False, indent=1)
            f.write('\n')

    def __repr__(self) -> str:
        return f'Run({self.model}/{self.owner}_{self.name}, {len(self._done)} tahmin)'

    def done(self, qa_id: str) -> bool:
        """Bu soru için tahmin zaten kayıtlı mı?"""
        return qa_id in self._done

    def add(self, record: Record, raw: str | None, pred_label: str | None, **extra: Any) -> None:
        """Bir tahmini hemen diske yazar (Colab koparsa kaybolmaz)."""
        with open(self.pred_path, 'a', encoding='utf-8') as f:
            f.write(
                json.dumps(
                    dict(
                        qa_id=record['qa_id'],
                        question_type=record['question_type'],
                        pred_label=pred_label,
                        raw=raw,
                        **extra,
                    ),
                    ensure_ascii=False,
                )
                + '\n'
            )
            f.flush()
        self._done.add(record['qa_id'])

    def finish(
        self,
        gold_records: Sequence[Record],
        train_records: Sequence[Record],
        sample_name: str | None = None,
        split: str = 'test',
    ) -> dict[str, Any]:
        """Ölçer, tabanla karşılaştırır ve `metrics.json` yazar; metrics sözlüğünü döndürür."""
        res = score(gold_records, read_predictions(self.pred_path))
        base = baseline(gold_records, train_records)
        log.info('%s', report(res, base, f'{self.model} / {self.owner}_{self.name}'))
        metrics = dict(
            model=self.model,
            owner=self.owner,
            run=self.name,
            split=split,
            sample=sample_name,
            date=datetime.date.today().isoformat(),
            config=self.config,
            result=res,
            baseline=dict(micro=base['micro'], macro=base['macro']),
            unparsed_rate=round(
                sum(1 for v in read_predictions(self.pred_path).values() if v is None) / max(len(self._done), 1), 4
            ),
        )
        path = os.path.join(self.dir, 'metrics.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=1)
            f.write('\n')  # dosya sonu satır sonu (pre-commit end-of-file-fixer)
        log.info('\nmetrics.json: %s', path)
        log.info(
            'Repo için: bu dosyayı models/<model>/results/<sahip>_<koşu>/metrics.json olarak ekle '
            '(bkz. docs/DENEY_PROTOKOLU.md).'
        )
        return metrics
