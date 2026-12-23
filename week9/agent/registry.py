"""工具（Function）註冊機制。

每個工具都記錄：名稱、用途說明、參數說明，以及實際要執行的 Python 函數。
ReAct 的 system prompt 會用這些資訊自動產生「可用工具清單」，
因此新增工具時只要註冊即可，不必手動改 prompt。
"""
from __future__ import annotations

import json
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

NO_CACHE = None   # Tool.cache_ttl 的預設值：不快取
FOREVER = -1      # 永不過期（結果只取決於輸入，例如影像處理）


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, str]          # 參數名 -> 說明（含型別與是否必填）
    func: Callable[..., Any]
    examples: list[dict] = field(default_factory=list)
    cache_ttl: float | None = NO_CACHE   # 快取存活秒數；None = 不快取，-1 = 永不過期
    file_args: tuple[str, ...] = ()      # 哪些參數是檔案路徑（快取 key 會包含檔案內容指紋）

    def signature(self) -> str:
        params = ", ".join(self.parameters)
        return f"{self.name}({params})"

    def describe(self) -> str:
        lines = [f"- {self.signature()}：{self.description}"]
        for p, desc in self.parameters.items():
            lines.append(f"    · {p}：{desc}")
        if self.examples:
            lines.append(f"    · 範例 Action Input：{json.dumps(self.examples[0], ensure_ascii=False)}")
        return "\n".join(lines)


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None, cache=None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)
        self.cache = cache                 # DiskCache 或 None（作業二進階：快取）
        self.last_cache_hit: bool | None = None
        self.exec_counts: Counter = Counter()   # 工具「真正執行」的次數（快取命中不算）

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def describe_all(self) -> str:
        return "\n".join(t.describe() for t in self._tools.values())

    def subset(self, names: list[str]) -> "ToolRegistry":
        """取出部分工具組成新的 registry（共用同一個快取）。"""
        return ToolRegistry([self._tools[n] for n in names], cache=self.cache)

    # ---- 快取 ----
    def _cache_key(self, tool: Tool, args: dict) -> dict:
        from .cache import file_fingerprint
        key = {"tool": tool.name, "args": args}
        fps = {}
        for a in tool.file_args:
            v = args.get(a)
            if isinstance(v, str):
                fps[a] = file_fingerprint(v)
            elif isinstance(v, list):
                fps[a] = [file_fingerprint(str(x)) for x in v]
        if fps:
            key["files"] = fps
        return key

    @staticmethod
    def _outputs_exist(result: Any) -> bool:
        from .paths import resolve
        if isinstance(result, dict):
            for k in ("output_path", "audio_path"):
                if k in result and not resolve(result[k]).exists():
                    return False
            for item in result.get("images", []) if isinstance(result.get("images"), list) else []:
                if isinstance(item, dict) and "path" in item and not resolve(item["path"]).exists():
                    return False
        return True

    def call(self, name: str, args: dict) -> tuple[bool, Any]:
        """執行工具，回傳 (是否成功, 結果或錯誤訊息)。錯誤會回饋給 LLM，讓它自行修正。"""
        self.last_cache_hit = None
        tool = self.get(name)
        if tool is None:
            return False, f"錯誤：沒有名為 {name!r} 的工具。可用工具：{', '.join(self.names())}"
        if not isinstance(args, dict):
            return False, "錯誤：Action Input 必須是 JSON 物件，例如 {\"city\": \"台南\"}"
        use_cache = self.cache is not None and tool.cache_ttl is not None
        if use_cache:
            key = self._cache_key(tool, args)
            hit, value = self.cache.get(f"tool:{tool.name}", key)
            if hit and self._outputs_exist(value):
                self.last_cache_hit = True
                return True, value
            self.last_cache_hit = False
        try:
            t0 = time.perf_counter()
            self.exec_counts[tool.name] += 1
            result = tool.func(**args)
            if use_cache and not (isinstance(result, dict) and "error" in result):
                self.cache.set(f"tool:{tool.name}", key, result, tool.cache_ttl,
                               cost_seconds=time.perf_counter() - t0)
            return True, result
        except TypeError as e:
            return False, f"錯誤：參數不正確（{e}）。正確格式：{tool.signature()}"
        except Exception as e:  # noqa: BLE001 — 任何錯誤都回饋給 LLM
            return False, f"錯誤：{type(e).__name__}: {e}\n{traceback.format_exc(limit=1)}"

    def __len__(self) -> int:
        return len(self._tools)
