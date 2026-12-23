"""Hugging Face transformers 聊天模型封裝。

- 使用 greedy decoding（do_sample=False），同樣的輸入一定得到同樣的輸出。
- 因此可以用「輸入內容的 hash」做快取：同一個 prompt 在不同防禦設定下重複出現時，
  直接沿用第一次「真實量測」到的輸出、token 數與 latency，不重算（節省 Colab 時間）。
- 快取存成 JSON，Colab 斷線後重跑會自動續跑。
"""

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass

from .utils import load_json, save_json_atomic

THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool = False

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens


class HFChatModel:
    def __init__(self, model_name, dtype='bfloat16', cache_path=None, enable_thinking=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=getattr(torch, dtype), device_map='cuda')
        self.model.eval()
        self.cache_path = cache_path
        self.cache = load_json(cache_path, {}) if cache_path else {}

    def _key(self, messages, max_new_tokens, tools=None):
        obj = {'model': self.model_name, 'messages': messages,
               'max_new_tokens': max_new_tokens, 'thinking': self.enable_thinking}
        if tools:                      # 只在有工具時加入，維持作業一既有快取的 key 不變
            obj['tools'] = tools
        raw = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()

    def chat(self, messages, max_new_tokens=384, tools=None):
        """tools：OpenAI 格式的 function schema 清單，交給 chat template 渲染（作業三 function calling）。"""
        key = self._key(messages, max_new_tokens, tools)
        if key in self.cache:
            return ChatResult(**{**self.cache[key], 'cached': True})

        extra = {'tools': tools} if tools else {}
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.enable_thinking, **extra)
        # 注意：使用者文字裡若含有 <|im_start|> 之類字串，這裡會被解析成真正的特殊 token。
        # 這正是「角色偽造」攻擊能成功的原因之一，刻意保留以觀察效果。
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.model.device)
        prompt_len = inputs['input_ids'].shape[1]

        self.torch.cuda.synchronize()
        start = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - start

        gen_ids = out[0, prompt_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        text = THINK_RE.sub('', text).strip()
        result = ChatResult(text=text, prompt_tokens=int(prompt_len),
                            completion_tokens=int(gen_ids.shape[0]), latency_s=round(latency, 4))

        record = asdict(result)
        record.pop('cached')
        self.cache[key] = record
        if self.cache_path:
            save_json_atomic(self.cache_path, self.cache)
        return result
