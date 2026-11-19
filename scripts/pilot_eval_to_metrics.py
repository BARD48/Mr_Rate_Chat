"""Qwen pilot notebook'unun (models/qwen3vl_lora/pilot_colab.ipynb) değerlendirme dosyasını repo şemasındaki
metrics.json'a çevirir; ölçü ortak kurala göre yeniden hesaplanır (differential_reasoning hariç, taban = train'in tamamı).

    python scripts/pilot_eval_to_metrics.py <eval_*.jsonl> --qa-dir <qa klasörü> --run zeroshot_testpilot \\
        --sample test_pilot_50 --config '{"model_id": "Qwen/Qwen3-VL-8B-Instruct", "load_in_4bit": true}'

Pilot dosyasının satırları: {qa_id, qtype, gold, pred, majority, raw}. Çıktı:
models/qwen3vl_lora/results/<sahip>_<koşu>/metrics.json
"""

import argparse
import datetime
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mrvqa.data import load_split  # noqa: E402
from mrvqa.evaluate import baseline, report, score  # noqa: E402
from mrvqa.sampling import load_sample, select  # noqa: E402


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('eval_jsonl')
    ap.add_argument('--qa-dir', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--owner', default='baha')
    ap.add_argument('--model', default='qwen3vl_lora')
    ap.add_argument('--split', default='test')
    ap.add_argument('--sample', default='test_pilot_50')
    ap.add_argument('--config', default='{}')
    a = ap.parse_args()

    with open(a.eval_jsonl, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    pred = {r['qa_id']: (str(r['pred']).lower() if r.get('pred') not in (None, '') else None) for r in rows}
    gold = select(load_split(a.qa_dir, a.split), load_sample(os.path.join(ROOT, 'samples', a.sample)))
    missing_in_eval = {r['qa_id'] for r in gold} - set(pred)
    if missing_in_eval:
        print(f'uyarı: örneklemdeki {len(missing_in_eval)} soru değerlendirme dosyasında yok (eksik = yanlış sayılır)')
    res = score(gold, pred)
    base = baseline(gold, load_split(a.qa_dir, 'train'))
    print(report(res, base, f'{a.model} / {a.owner}_{a.run} | {a.sample}'))
    scored = [r for r in rows if r.get('qtype') != 'differential_reasoning']
    metrics = dict(
        model=a.model,
        owner=a.owner,
        run=a.run,
        split=a.split,
        sample=a.sample,
        date=datetime.date.today().isoformat(),
        config=json.loads(a.config),
        result=res,
        baseline=dict(micro=base['micro'], macro=base['macro']),
        unparsed_rate=round(sum(1 for r in scored if r.get('pred') in (None, '')) / max(len(scored), 1), 4),
        source=os.path.basename(a.eval_jsonl),
    )
    out_dir = os.path.join(ROOT, 'models', a.model, 'results', f'{a.owner}_{a.run}')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print('\nyazıldı:', os.path.relpath(os.path.join(out_dir, 'metrics.json'), ROOT))


if __name__ == '__main__':
    main()
