"""2. yol (rapor üret → soruyu cevapla) için ortak cevaplayıcı.

Rapor üreten modeller (NeuroVFM-LLM, AutoRG-Brain, BrainDiff, PIRTA...) soruyu doğrudan cevaplamaz; bulgu ya da değişim
raporu yazar. Bu sınıf, o metinlerden soruyu kapalı etiketle cevaplatır. Bütün 2. yol modelleri AYNI cevaplayıcıyı
kullanmalı ki fark cevaplayıcıdan değil, rapor üreten modelden gelsin.

Veri lisansı nedeniyle cevaplayıcı yerel bir açık modeldir (harici API değil).
"""
import torch

DEFAULT_TEXT_MODEL = 'Qwen/Qwen3-8B'


class TextAnswerer:
    def __init__(self, model_id=DEFAULT_TEXT_MODEL, load_in_4bit=None, max_new_tokens=60):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
        if load_in_4bit is None:
            load_in_4bit = gpu_gb < 30
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16) if load_in_4bit else None
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map='auto', quantization_config=q)
        self.model_id, self.max_new_tokens = model_id, max_new_tokens

    @torch.no_grad()
    def answer(self, prompt):
        msgs = [{'role': 'user', 'content': prompt}]
        try:   # Qwen3: düşünme modunu kapat (kısa, deterministik cevap)
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors='pt').to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
