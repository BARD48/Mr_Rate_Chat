"""Deney kaydı: tahminleri tek tek Drive'a yazar (kopmaya dayanıklı), bitince ölçer ve repo'ya girecek özeti üretir.

    run = Run(paths.runs_dir, model='medgemma_1_5', owner='ibrahim', name='zeroshot_testmini', config={...})
    for r in records:
        if run.done(r['qa_id']): continue
        raw = predict(r)
        run.add(r, raw, parse_label(raw, r['question_type'], labels))
    result = run.finish(gold_records=records, train_records=train)   # metrics.json + özet
"""
import datetime
import json
import os

from .evaluate import baseline, read_predictions, report, score


class Run:
    def __init__(self, runs_dir, model, owner, name, config=None):
        self.model, self.owner, self.name, self.config = model, owner, name, dict(config or {})
        self.dir = os.path.join(runs_dir, model, f'{owner}_{name}')
        os.makedirs(self.dir, exist_ok=True)
        self.pred_path = os.path.join(self.dir, 'predictions.jsonl')
        self._done = set(read_predictions(self.pred_path)) if os.path.exists(self.pred_path) else set()
        if self._done:
            print(f'{len(self._done)} tahmin zaten kayıtlı, kaldığı yerden devam: {self.pred_path}')
        with open(os.path.join(self.dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(model=model, owner=owner, name=name, **self.config), f, ensure_ascii=False, indent=1)

    def done(self, qa_id):
        return qa_id in self._done

    def add(self, record, raw, pred_label, **extra):
        with open(self.pred_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(qa_id=record['qa_id'], question_type=record['question_type'], pred_label=pred_label,
                                    raw=raw, **extra), ensure_ascii=False) + '\n')
            f.flush()
        self._done.add(record['qa_id'])

    def finish(self, gold_records, train_records, sample_name=None, split='test'):
        res = score(gold_records, read_predictions(self.pred_path))
        base = baseline(gold_records, train_records)
        print(report(res, base, f'{self.model} / {self.owner}_{self.name}'))
        metrics = dict(model=self.model, owner=self.owner, run=self.name, split=split, sample=sample_name,
                       date=datetime.date.today().isoformat(), config=self.config, result=res,
                       baseline=dict(micro=base['micro'], macro=base['macro']),
                       unparsed_rate=round(sum(1 for v in read_predictions(self.pred_path).values() if v is None)
                                           / max(len(self._done), 1), 4))
        with open(os.path.join(self.dir, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=1)
        print('\nmetrics.json:', os.path.join(self.dir, 'metrics.json'))
        print('Repo için: bu dosyayı models/<model>/results/<sahip>_<koşu>/metrics.json olarak ekle (bkz. docs/DENEY_PROTOKOLU.md).')
        return metrics
