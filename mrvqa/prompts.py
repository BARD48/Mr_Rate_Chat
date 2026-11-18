"""Ortak istem ve cevap ayrıştırma. Bütün modeller aynı soruyu, aynı izinli etiket listesiyle görür."""
import re

from .mri import ALIGNED_NOTE

SYSTEM = ("You are a neuroradiologist comparing a patient's prior and current brain or spine MRI studies. "
          "Axial and coronal images follow the radiological convention: the patient's right is on the image left. "
          "Answer from the images. Begin with 'Label: <label>' using one of the allowed labels, "
          "then give one or two sentences of explanation.")


def question_text(r, labels):
    return f"Question: {r['question']}\nAllowed labels: {', '.join(labels.get(r['question_type'], []))}"


def chat_messages(r, views, labels, with_answer=False, image_item=lambda path: {'type': 'image'}):
    """Hugging Face sohbet biçiminde mesajlar ve görüntü yolları: (messages, image_paths).

    views: MRIPrep.views(r) çıktısı. image_item: modelin istediği görüntü öğesi; ör. MedGemma için
    lambda p: {'type': 'image', 'image': Image.open(p)}. with_answer=True yalnızca eğitim için (hedef cevap eklenir).
    """
    content, images = [], []
    for s, pr, cu, aligned in views:
        note = ALIGNED_NOTE if aligned else ''
        content.append({'type': 'text', 'text': f'Prior study ({r.get("interval_days", "?")} days before the current one{note}), series {s}:'})
        content += [image_item(p) for p in pr]; images += pr
        content.append({'type': 'text', 'text': f'Current study, series {s}:'})
        content += [image_item(p) for p in cu]; images += cu
    content.append({'type': 'text', 'text': question_text(r, labels)})
    msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]}, {'role': 'user', 'content': content}]
    if with_answer:
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': f"Label: {r['answer_label']}\n{r['answer']}"}]})
    return msgs, images


def text_only_prompt(r, labels, prior_text, current_text=None, interval_text=None):
    """Rapor üreten modeller için (2. yol): model çıktısı metin(ler)den soruyu cevaplatacak istem.
    prior_text/current_text: modelin iki çalışma için ürettiği bulgular; interval_text: çift için üretilen değişim raporu."""
    parts = ["You are a neuroradiologist. Below are machine-generated descriptions of a patient's prior and current "
             f"MRI studies ({r.get('interval_days', '?')} days apart). Answer only from these descriptions."]
    if prior_text is not None:
        parts.append(f'PRIOR STUDY FINDINGS:\n{prior_text}')
    if current_text is not None:
        parts.append(f'CURRENT STUDY FINDINGS:\n{current_text}')
    if interval_text is not None:
        parts.append(f'INTERVAL-CHANGE REPORT:\n{interval_text}')
    parts.append(question_text(r, labels))
    parts.append("Begin with 'Label: <label>' using one of the allowed labels, then one sentence of explanation.")
    return '\n\n'.join(parts)


def parse_label(text, qtype, labels):
    """Model cevabından etiketi çıkarır: önce 'Label: x', yoksa izinli etiketlerden metinde geçen ilk etiket."""
    if not text:
        return None
    m = re.search(r'Label:\s*([A-Za-z_\-]+)', text)
    if m:
        return m.group(1).lower()
    low = text.lower()
    allowed = sorted(labels.get(qtype, []), key=len, reverse=True)   # uzun etiket önce (partially_resolved > resolved)
    hits = [l for l in allowed if re.search(rf'\b{re.escape(l.lower())}\b', low)]
    return hits[0] if hits else None
