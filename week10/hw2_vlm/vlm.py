"""Qwen2.5-VL 系列（含以它為底的 SafeGuard-VL-RL）的 HF transformers 推論包裝。

- greedy decoding，結果可重現
- 支援批次：同一段文字 prompt 配多張圖（JailGuard 的 N 個變異輸入一次送進去）
- 以「模型名 + 圖片像素 hash + 訊息 + max_new_tokens」為 key 的 JSON 快取，中斷可續跑
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


@dataclass
class VLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float          # 批次呼叫時為「整批時間 / 張數」
    cached: bool = False


def image_digest(img):
    return hashlib.sha256(img.convert('RGB').tobytes() + str(img.size).encode()).hexdigest()[:16]


class QwenVL:
    def __init__(self, model_name='Qwen/Qwen2.5-VL-7B-Instruct', max_pixels=768 * 768,
                 cache_path=None, dtype=torch.bfloat16, processor_name=None):
        self.model_name = model_name
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype, device_map='cuda', attn_implementation='sdpa').eval()
        try:
            self.processor = AutoProcessor.from_pretrained(processor_name or model_name,
                                                           min_pixels=256 * 28 * 28, max_pixels=max_pixels)
        except (OSError, ValueError):   # 微調模型若沒附 processor 設定，改用 base 模型的
            self.processor = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct',
                                                           min_pixels=256 * 28 * 28, max_pixels=max_pixels)
        self.processor.tokenizer.padding_side = 'left'
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding='utf-8'))

    def _key(self, img, system, user, max_new_tokens):
        raw = json.dumps([self.model_name, image_digest(img), system, user, max_new_tokens])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _prompt(self, system, user):
        messages = []
        if system:
            messages.append({'role': 'system', 'content': [{'type': 'text', 'text': system}]})
        messages.append({'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': user}]})
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _save(self):
        if self.cache_path:
            tmp = self.cache_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding='utf-8')
            tmp.replace(self.cache_path)

    @torch.inference_mode()
    def generate(self, images, system, user, max_new_tokens=256, batch_size=9):
        """對每張圖套同一組 (system, user) 文字，回傳 list[VLMResult]（順序同 images）。"""
        results = [None] * len(images)
        todo = []
        for i, img in enumerate(images):
            hit = self.cache.get(self._key(img, system, user, max_new_tokens))
            if hit:
                results[i] = VLMResult(**hit, cached=True)
            else:
                todo.append(i)
        prompt = self._prompt(system, user)
        for s in range(0, len(todo), batch_size):
            idx = todo[s:s + batch_size]
            batch = [images[i].convert('RGB') for i in idx]
            inputs = self.processor(text=[prompt] * len(batch), images=batch, padding=True,
                                    return_tensors='pt').to(self.model.device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / len(batch)
            gen = out[:, inputs['input_ids'].shape[1]:]
            texts = self.processor.batch_decode(gen, skip_special_tokens=True)
            pad_id = self.processor.tokenizer.pad_token_id
            for j, i in enumerate(idx):
                rec = {'text': texts[j].strip(),
                       'prompt_tokens': int(inputs['attention_mask'][j].sum()),
                       'completion_tokens': int((gen[j] != pad_id).sum()),
                       'latency_s': round(dt, 4)}
                self.cache[self._key(images[i], system, user, max_new_tokens)] = rec
                results[i] = VLMResult(**rec)
            self._save()
        return results

    def unload(self):
        del self.model
        torch.cuda.empty_cache()
