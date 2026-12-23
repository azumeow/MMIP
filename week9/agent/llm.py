"""與本地 Ollama 溝通的最小封裝。

只依賴 requests，透過 Ollama 的 /api/chat 介面呼叫模型。
換模型只需要改 model 參數（例如 "qwen2.5:14b" 或 "llama3.1:8b"）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

OLLAMA_URL = "http://127.0.0.1:11434"


@dataclass
class LLMResponse:
    text: str               # 模型輸出的文字
    prompt_tokens: int      # 本次輸入（實際被模型計算）的 token 數
    output_tokens: int      # 本次輸出的 token 數
    seconds: float          # 本次呼叫耗時
    cached: bool = False    # 是否來自快取（作業二進階）


class OllamaLLM:
    def __init__(self, model: str, temperature: float = 0.0, num_ctx: int = 8192,
                 num_predict: int = 1024, url: str = OLLAMA_URL, timeout: int = 300,
                 keep_alive: str | None = None):
        self.model = model
        self.keep_alive = keep_alive     # 例如 "30m"：讓模型常駐 GPU，避免多模型輪流使用時反覆載入
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict   # 單次輸出上限，防止小模型陷入重複、停不下來
        self.url = url
        self.timeout = timeout

    def options(self) -> dict:
        return {"temperature": self.temperature, "num_ctx": self.num_ctx,
                "num_predict": self.num_predict, "seed": 42}

    def chat(self, messages: list[dict], stop: list[str] | None = None) -> LLMResponse:
        """messages 可包含 images 欄位（base64 字串列表），供視覺模型使用。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": self.options(),
        }
        if self.keep_alive:
            payload["keep_alive"] = self.keep_alive
        if stop:
            payload["options"]["stop"] = stop
        t0 = time.perf_counter()
        r = requests.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        return LLMResponse(
            text=data["message"]["content"],
            prompt_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=time.perf_counter() - t0,
        )

    def warmup(self) -> float:
        """先把模型載入 GPU，避免第一次載入的時間算進實驗結果。"""
        t0 = time.perf_counter()
        self.chat([{"role": "user", "content": "hi"}])
        return time.perf_counter() - t0

    def __repr__(self) -> str:
        return f"OllamaLLM({self.model!r})"


class CachedLLM:
    """包住 OllamaLLM：相同輸入（模型、參數、stop、完整對話）直接回傳上次的輸出。

    只在 temperature == 0 時快取——此時模型輸出是確定的，快取不會改變 Agent 的行為，只會變快。
    """

    def __init__(self, llm: OllamaLLM, cache):
        self.llm = llm
        self.cache = cache
        self.model = llm.model
        self.real_calls = 0

    def chat(self, messages: list[dict], stop: list[str] | None = None) -> LLMResponse:
        cacheable = self.llm.temperature == 0
        key = {"model": self.llm.model, "options": self.llm.options(), "stop": stop, "messages": messages}
        if cacheable:
            t0 = time.perf_counter()
            hit, v = self.cache.get("llm", key)
            if hit:
                return LLMResponse(text=v["text"], prompt_tokens=0, output_tokens=0,
                                   seconds=time.perf_counter() - t0, cached=True)
        self.real_calls += 1
        resp = self.llm.chat(messages, stop)
        if cacheable:
            self.cache.set("llm", key, {"text": resp.text, "prompt_tokens": resp.prompt_tokens,
                                        "output_tokens": resp.output_tokens},
                           ttl=None, cost_seconds=resp.seconds)
        return resp

    def warmup(self) -> float:
        return self.llm.warmup()

    def __repr__(self) -> str:
        return f"CachedLLM({self.llm.model!r})"
