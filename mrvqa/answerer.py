"""2. yol (rapor üret -> soruyu cevapla) için ortak cevaplayıcı.

Rapor üreten modeller (NeuroVFM-LLM, AutoRG-Brain, BrainDiff, PIRTA...) soruyu doğrudan cevaplamaz; bulgu ya da değişim
raporu yazar. Bu sınıf, o metinlerden soruyu kapalı etiketle cevaplatır. Bütün 2. yol modelleri AYNI cevaplayıcıyı
kullanmalı ki fark cevaplayıcıdan değil, rapor üreten modelden gelsin.

Veri lisansı nedeniyle cevaplayıcı yerel bir açık modeldir (harici API değil).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

DEFAULT_TEXT_MODEL = 'Qwen/Qwen3-8B'


@runtime_checkable
class Answerer(Protocol):
    """Metin istemini cevaplayan her nesne (testlerde sahte cevaplayıcı verilebilir)."""

    model_id: str

    def answer(self, prompt: str) -> str: ...


class TextAnswerer:
    """Yerel Hugging Face metin modeliyle cevaplayıcı (varsayılan Qwen3-8B; 30 GB altı GPU'da 4-bit)."""

    def __init__(
        self, model_id: str = DEFAULT_TEXT_MODEL, load_in_4bit: bool | None = None, max_new_tokens: int = 60
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
        if load_in_4bit is None:
            load_in_4bit = gpu_gb < 30
        q = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
            if load_in_4bit
            else None
        )
        self.tok: Any = AutoTokenizer.from_pretrained(model_id)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map='auto', quantization_config=q
        )
        self.model_id, self.max_new_tokens = model_id, max_new_tokens

    def answer(self, prompt: str) -> str:
        import torch

        msgs = [{'role': 'user', 'content': prompt}]
        try:  # Qwen3: düşünme modunu kapat (kısa, deterministik cevap)
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        with torch.no_grad():
            enc = self.tok(text, return_tensors='pt').to(self.model.device)
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, enc['input_ids'].shape[1] :], skip_special_tokens=True).strip()
