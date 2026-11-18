"""models/*/results/*/metrics.json dosyalarından results/LEADERBOARD.md tablosunu üretir.
Çalıştırma (repo kökünde): python scripts/update_leaderboard.py"""
import glob
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rows = []
    for path in glob.glob(os.path.join(ROOT, 'models', '*', 'results', '*', 'metrics.json')):
        try:
            m = json.load(open(path, encoding='utf-8'))
        except ValueError:
            print('okunamadı:', path)
            continue
        rows.append(dict(model=m.get('model'), owner=m.get('owner'), run=m.get('run'), split=m.get('split'),
                         sample=m.get('sample') or f"{m.get('split')} (tamamı)", date=m.get('date'),
                         n=m['result']['n'], micro=m['result']['micro'], macro=m['result']['macro'],
                         b_micro=m.get('baseline', {}).get('micro'), b_macro=m.get('baseline', {}).get('macro'),
                         unparsed=m.get('unparsed_rate'), path=os.path.relpath(path, ROOT).replace(os.sep, '/')))
    groups = defaultdict(list)
    for r in rows:
        groups[(r['split'], r['sample'])].append(r)
    out = ['# Sonuç Tablosu', '',
           'Bu dosya `python scripts/update_leaderboard.py` ile üretilir; elle düzenleme. Yalnızca **aynı örneklemdeki** sonuçlar birbiriyle karşılaştırılabilir. '
           'Ölçü: kapalı etiket doğruluğu, `differential_reasoning` hariç (bkz. docs/DENEY_PROTOKOLU.md). Taban: her soru türü için train\'deki en sık etiket.', '']
    if not rows:
        out.append('_Henüz sonuç yok. İlk `metrics.json` dosyasını `models/<model>/results/<sahip>_<koşu>/` altına ekle._')
    for (split, sample), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != 'test', str(kv[0][1]))):
        rs.sort(key=lambda r: -r['macro'])
        b = rs[0]
        out += [f'## {sample} ({split}, {b["n"]} soru) · taban mikro {b["b_micro"]} / makro {b["b_macro"]}', '',
                '| # | Model | Sahip | Koşu | Makro | Mikro | Tabanı geçti mi (makro) | Ayrıştırılamayan | Tarih |',
                '|---:|---|---|---|---:|---:|---|---:|---|']
        for i, r in enumerate(rs, 1):
            beat = '✅' if r['b_macro'] is not None and r['macro'] > r['b_macro'] else '—'
            unparsed = '' if r['unparsed'] is None else format(r['unparsed'], '.1%')
            out.append(f"| {i} | {r['model']} | {r['owner']} | [{r['run']}](../{r['path']}) | {r['macro']:.3f} | {r['micro']:.3f} | "
                       f"{beat} | {unparsed} | {r['date']} |")
        out.append('')
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    with open(os.path.join(ROOT, 'results', 'LEADERBOARD.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
    print(f'{len(rows)} sonuç, {len(groups)} örneklem -> results/LEADERBOARD.md')


if __name__ == '__main__':
    main()
