"""Ortak istem ve cevap ayrıştırma. Bütün modeller aynı soruyu, aynı izinli etiket listesiyle görür.

Yeni kod `PromptBuilder` kullanır:

    pb = PromptBuilder(labels)
    msgs, image_paths = pb.chat(record, views)                # 1. yol (görüntü + soru)
    prompt = pb.report_answer(record, prior_text, current_text)  # 2. yol (rapor -> cevap)
    label = pb.parse(raw_answer, record['question_type'])

Eski fonksiyonlar (`chat_messages`, `text_only_prompt`, `question_text`, `parse_label`) aynı metni üretir ama
`DeprecationWarning` verir.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._compat import deprecated
from .data import Record
from .imaging.series import FIVE_SEQUENCES, SEQUENCE_LABEL, key_sequences

SYSTEM = (
    "You are a neuroradiologist comparing a patient's prior and current brain or spine MRI studies. "
    "Axial and coronal images follow the radiological convention: the patient's right is on the image left. "
    "Answer from the images. Begin with 'Label: <label>' using one of the allowed labels, "
    'then give one or two sentences of explanation.'
)
#: `key_sequences=True` iken sistem istemine eklenir.
KEY_SEQUENCE_INSTRUCTION = (
    " After the label line, add a line 'Key sequences: <names>' naming the sequence or sequences needed to answer "
    'this question, chosen from: pre-contrast T1, post-contrast T1, T2, FLAIR, SWI. '
    "Write '(not available)' after a needed sequence that was not provided."
)
#: Hizalı kesitlerde önceki çalışma başlığına eklenen not.
ALIGNED_NOTE = ', rigidly aligned to the current study (same planes)'
REPORT_INSTRUCTION = "Begin with 'Label: <label>' using one of the allowed labels, then one sentence of explanation."

#: `MRIPreparer.views` öğesi: (seri, önceki_png_listesi, güncel_png_listesi, hizalı_mı)
View = tuple[str, list[str], list[str], bool]
ImageItem = Callable[[str], dict[str, Any]]
Messages = list[dict[str, Any]]


def _placeholder_image(path: str) -> dict[str, Any]:
    return {'type': 'image'}


@dataclass
class PromptBuilder:
    """İzinli etiketlere bağlı istem kurucu ve cevap ayrıştırıcı."""

    labels: Mapping[str, Sequence[str]]
    system: str = SYSTEM
    #: Cevapta gereken sekanslar da istenir (beş sekans modu için).
    key_sequences: bool = False

    def key_line(self, record: Record, views: Sequence[View]) -> str:
        """Eğitim hedefindeki 'Key sequences: ...' satırı; kayıtta sekans bilgisi yoksa boş."""
        shown = {v[0] for v in views}
        names = [SEQUENCE_LABEL[s] + ('' if s in shown else ' (not available)') for s in key_sequences(record)]
        return f'Key sequences: {", ".join(names)}\n' if names else ''

    def question(self, record: Record) -> str:
        """Soru ve o soru türünün izinli etiketleri."""
        return (
            f'Question: {record["question"]}\nAllowed labels: {", ".join(self.labels.get(record["question_type"], []))}'
        )

    def chat(
        self,
        record: Record,
        views: Sequence[View],
        with_answer: bool = False,
        image_item: ImageItem = _placeholder_image,
    ) -> tuple[Messages, list[str]]:
        """Hugging Face sohbet biçiminde mesajlar ve görüntü yolları: (messages, image_paths).

        views: `MRIPreparer.views(record)` çıktısı. image_item: modelin istediği görüntü öğesi; ör. MedGemma için
        `lambda p: {'type': 'image', 'image': Image.open(p)}`. with_answer=True yalnızca eğitim içindir
        (hedef cevap eklenir).
        """
        content: list[dict[str, Any]] = []
        images: list[str] = []
        for s, pr, cu, aligned in views:
            note = ALIGNED_NOTE if aligned else ''
            s = SEQUENCE_LABEL.get(s, s)  # beş sekans modunda okunur ad
            content.append(
                {
                    'type': 'text',
                    'text': f'Prior study ({record.get("interval_days", "?")} days before the current one{note}), series {s}:',
                }
            )
            content += [image_item(p) for p in pr]
            images += pr
            content.append({'type': 'text', 'text': f'Current study, series {s}:'})
            content += [image_item(p) for p in cu]
            images += cu
        shown = {v[0] for v in views}
        if shown & set(FIVE_SEQUENCES):  # beş sekans modu: eksik sekansları açıkça söyle
            missing = [SEQUENCE_LABEL[s] for s in FIVE_SEQUENCES if s not in shown]
            if missing:
                content.append({'type': 'text', 'text': f'Not available in one or both studies: {", ".join(missing)}.'})
        content.append({'type': 'text', 'text': self.question(record)})
        msgs: Messages = [
            {
                'role': 'system',
                'content': [
                    {'type': 'text', 'text': self.system + (KEY_SEQUENCE_INSTRUCTION if self.key_sequences else '')}
                ],
            },
            {'role': 'user', 'content': content},
        ]
        if with_answer:
            msgs.append(
                {
                    'role': 'assistant',
                    'content': [
                        {
                            'type': 'text',
                            'text': f'Label: {record["answer_label"]}\n'
                            + (self.key_line(record, views) if self.key_sequences else '')
                            + str(record['answer']),
                        }
                    ],
                }
            )
        return msgs, images

    def report_answer(
        self,
        record: Record,
        prior_text: str | None,
        current_text: str | None = None,
        interval_text: str | None = None,
    ) -> str:
        """2. yol: model çıktısı metin(ler)den soruyu cevaplatacak istem.

        prior_text/current_text: modelin iki çalışma için ürettiği bulgular; interval_text: çift için üretilen
        değişim raporu.
        """
        parts = [
            "You are a neuroradiologist. Below are machine-generated descriptions of a patient's prior and current "
            f'MRI studies ({record.get("interval_days", "?")} days apart). Answer only from these descriptions.'
        ]
        if prior_text is not None:
            parts.append(f'PRIOR STUDY FINDINGS:\n{prior_text}')
        if current_text is not None:
            parts.append(f'CURRENT STUDY FINDINGS:\n{current_text}')
        if interval_text is not None:
            parts.append(f'INTERVAL-CHANGE REPORT:\n{interval_text}')
        parts.append(self.question(record))
        parts.append(REPORT_INSTRUCTION)
        return '\n\n'.join(parts)

    def parse(self, text: str | None, qtype: str) -> str | None:
        """Model cevabından etiketi çıkarır: önce 'Label: x', yoksa izinli etiketlerden metinde geçen ilk etiket."""
        if not text:
            return None
        m = re.search(r'Label:\s*([A-Za-z_\-]+)', text)
        if m:
            return m.group(1).lower()
        low = text.lower()
        # uzun etiket önce (partially_resolved > resolved)
        allowed = sorted(self.labels.get(qtype, []), key=len, reverse=True)
        hits = [lab for lab in allowed if re.search(rf'\b{re.escape(lab.lower())}\b', low)]
        return hits[0] if hits else None


def parse_sequences(text: str | None) -> dict[str, bool] | None:
    """Model cevabındaki 'Key sequences: ...' satırı: {standart sekans: verildi mi}; satır yoksa None.

    'verildi mi' yanlışsa model o sekansı '(not available)' diye işaretlemiştir.
    """
    m = re.search(r'Key sequences?:\s*(.+)', text or '', flags=re.IGNORECASE)
    if not m:
        return None
    out: dict[str, bool] = {}
    for item in m.group(1).lower().split(','):
        name = item.split('(')[0]
        if 'flair' in name:
            std = 'std-flair'
        elif 'swi' in name or 'susceptib' in name:
            std = 'std-swi'
        elif 't2' in name:
            std = 'std-t2'
        elif 't1' in name:
            contrast = 't1c' in name or ('post' in name) or ('contrast' in name and 'pre' not in name)
            std = 'std-t1c' if contrast else 'std-t1pre'
        else:
            continue
        out[std] = 'not available' not in item
    return out


# ---------------------------------------------------------------------------- eski adlar (uyumluluk)
def question_text(r: Record, labels: Mapping[str, Sequence[str]]) -> str:
    """Eski ad: `PromptBuilder(labels).question(r)`."""
    deprecated('prompts.question_text', 'PromptBuilder(labels).question(r)')
    return PromptBuilder(labels).question(r)


def chat_messages(
    r: Record,
    views: Sequence[View],
    labels: Mapping[str, Sequence[str]],
    with_answer: bool = False,
    image_item: ImageItem = _placeholder_image,
) -> tuple[Messages, list[str]]:
    """Eski ad: `PromptBuilder(labels).chat(r, views, ...)`."""
    deprecated('prompts.chat_messages', 'PromptBuilder(labels).chat(r, views)')
    return PromptBuilder(labels).chat(r, views, with_answer=with_answer, image_item=image_item)


def text_only_prompt(
    r: Record,
    labels: Mapping[str, Sequence[str]],
    prior_text: str | None,
    current_text: str | None = None,
    interval_text: str | None = None,
) -> str:
    """Eski ad: `PromptBuilder(labels).report_answer(...)`."""
    deprecated('prompts.text_only_prompt', 'PromptBuilder(labels).report_answer(r, ...)')
    return PromptBuilder(labels).report_answer(r, prior_text, current_text, interval_text)


def parse_label(text: str | None, qtype: str, labels: Mapping[str, Sequence[str]]) -> str | None:
    """Eski ad: `PromptBuilder(labels).parse(text, qtype)`."""
    deprecated('prompts.parse_label', 'PromptBuilder(labels).parse(text, qtype)')
    return PromptBuilder(labels).parse(text, qtype)
