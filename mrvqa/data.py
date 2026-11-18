"""Soru-cevap kayıtlarını okuma ve setten türetilen sabitler (izin verilen etiketler, en sık etiket tabanı)."""
import collections
import gzip
import json
import os

SPLITS = ('train', 'val', 'test')
OPEN_ENDED = {'differential_reasoning'}   # etiketi "see_answer": etiket doğruluğuna katılmaz
# Cevabı içerdiği için modele asla girdi olarak verilmeyecek alanlar
ANSWER_FIELDS = ('answer', 'answer_label', 'answer_label_original', 'evidence', 'audit', 'measurement', 'location')


def load_split(qa_dir, split):
    """qa_<split>.jsonl ya da qa_<split>.jsonl.gz okur."""
    path = os.path.join(qa_dir, f'qa_{split}.jsonl')
    if os.path.exists(path):
        f = open(path, encoding='utf-8')
    elif os.path.exists(path + '.gz'):
        f = gzip.open(path + '.gz', 'rt', encoding='utf-8')
    else:
        raise FileNotFoundError(path + '(.gz)')
    with f:
        return [json.loads(l) for l in f if l.strip()]


def load_all(qa_dir, splits=SPLITS):
    return {s: load_split(qa_dir, s) for s in splits}


def by_case(records):
    d = collections.defaultdict(list)
    for r in records:
        d[r['case_id']].append(r)
    return dict(d)


def allowed_labels(records):
    """Soru türü -> izin verilen etiketler (bütün setten). İstemde ve cevap ayrıştırmada kullanılır."""
    labels = collections.defaultdict(set)
    for r in records:
        labels[r['question_type']].add(str(r['answer_label']))
    return {k: sorted(v) for k, v in labels.items()}


def majority_labels(train_records):
    """Her soru türü için train'deki en sık etiket (taban)."""
    c = collections.defaultdict(collections.Counter)
    for r in train_records:
        c[r['question_type']][str(r['answer_label'])] += 1
    return {q: cnt.most_common(1)[0][0] for q, cnt in c.items()}


def model_input(record):
    """Bir kaydın modele verilebilecek kısmı: cevap içeren alanlar çıkarılmış kopya."""
    return {k: v for k, v in record.items() if k not in ANSWER_FIELDS}
