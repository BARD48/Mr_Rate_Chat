"""Ortak istem metni. Beklenen metinler yeniden yapılandırmadan önceki koddan alındı: istem değişirse sonuçlar
eskilerle karşılaştırılamaz, bu yüzden bu testler bilerek birebir karşılaştırır."""

from __future__ import annotations

import pytest

from mrvqa.prompts import ALIGNED_NOTE, REPORT_INSTRUCTION, SYSTEM, PromptBuilder

LABELS = {'resolution': ['partially_resolved', 'persistent', 'resolved']}
REC = dict(question='Q?', question_type='resolution', interval_days=12, answer_label='persistent', answer='A.')
VIEWS = [('flair-raw-axi', ['p0', 'p1'], ['c0', 'c1'], True), ('t2w-raw-axi', ['p'], ['c'], False)]


def test_system_prompt_is_unchanged():
    assert SYSTEM == (
        "You are a neuroradiologist comparing a patient's prior and current brain or spine MRI studies. "
        "Axial and coronal images follow the radiological convention: the patient's right is on the image left. "
        "Answer from the images. Begin with 'Label: <label>' using one of the allowed labels, "
        'then give one or two sentences of explanation.'
    )
    assert ALIGNED_NOTE == ', rigidly aligned to the current study (same planes)'


def test_chat_messages_exact():
    msgs, images = PromptBuilder(LABELS).chat(REC, VIEWS, with_answer=True)
    img = {'type': 'image'}
    assert images == ['p0', 'p1', 'c0', 'c1', 'p', 'c']
    assert msgs == [
        {'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
        {
            'role': 'user',
            'content': [
                {
                    'type': 'text',
                    'text': 'Prior study (12 days before the current one, rigidly aligned to the current study '
                    '(same planes)), series flair-raw-axi:',
                },
                img,
                img,
                {'type': 'text', 'text': 'Current study, series flair-raw-axi:'},
                img,
                img,
                {'type': 'text', 'text': 'Prior study (12 days before the current one), series t2w-raw-axi:'},
                img,
                {'type': 'text', 'text': 'Current study, series t2w-raw-axi:'},
                img,
                {'type': 'text', 'text': 'Question: Q?\nAllowed labels: partially_resolved, persistent, resolved'},
            ],
        },
        {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Label: persistent\nA.'}]},
    ]


def test_chat_custom_image_item_and_missing_interval():
    rec = {k: v for k, v in REC.items() if k != 'interval_days'}
    msgs, _ = PromptBuilder(LABELS).chat(rec, VIEWS[:1], image_item=lambda p: {'type': 'image', 'path': p})
    content = msgs[1]['content']
    assert content[0]['text'].startswith('Prior study (? days before')
    assert content[1] == {'type': 'image', 'path': 'p0'}
    assert len(msgs) == 2  # with_answer=False: hedef cevap yok


def test_report_answer_exact():
    pb = PromptBuilder(LABELS)
    assert pb.report_answer(REC, 'P', 'C') == (
        "You are a neuroradiologist. Below are machine-generated descriptions of a patient's prior and current "
        'MRI studies (12 days apart). Answer only from these descriptions.\n\n'
        'PRIOR STUDY FINDINGS:\nP\n\nCURRENT STUDY FINDINGS:\nC\n\n'
        'Question: Q?\nAllowed labels: partially_resolved, persistent, resolved\n\n' + REPORT_INSTRUCTION
    )
    interval = pb.report_answer(REC, None, None, interval_text='I')
    assert 'INTERVAL-CHANGE REPORT:\nI' in interval and 'PRIOR STUDY' not in interval


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('Label: persistent\nbecause', 'persistent'),
        ('It is partially_resolved now', 'partially_resolved'),
        ('no idea', None),
        ('', None),
        (None, None),
        ('label: Resolved', 'resolved'),  # 'Label:' büyük harf duyarlı; tutmazsa etiket metinde aranır
        ('Label:stable', 'stable'),  # izinli olmasa da 'Label:' satırı esastır (eski davranış)
        ('resolved and persistent', 'persistent'),  # uzun etiket önce
    ],
)
def test_parse(text, expected):
    assert PromptBuilder(LABELS).parse(text, 'resolution') == expected


def test_question_unknown_type_has_empty_label_list():
    assert PromptBuilder(LABELS).question(dict(question='Q?', question_type='x')) == 'Question: Q?\nAllowed labels: '
