"""作業二進階：快取（Cache）設計。

兩層快取，都存在同一個 SQLite 檔（重開 kernel 也還在）：

1. LLM 回應快取（CachedLLM）
   key = 模型名稱 + 生成參數 + stop + 完整 messages。
   只在 temperature == 0 時啟用：此時同樣的輸入必定得到同樣的輸出，快取不會改變行為。
   因為 key 包含所有 Observation，只要任何一個工具結果改變，後續的 LLM 呼叫就不會誤用舊答案。

2. 工具結果快取（ToolRegistry.cache）
   key = 工具名稱 + 參數 + 「輸入檔案的內容指紋」。
   - 每個工具自訂存活時間（TTL）：天氣 30 分鐘、匯率 1 小時、百科 1 天、影像處理不過期……
   - get_current_time 不快取（快取「現在時間」沒有意義）。
   - 參數裡的圖片 / 音訊檔會算 SHA-1：檔案內容一改，快取自動失效。
   - 若快取結果指向的輸出檔已被刪除，視為未命中並重新計算。
   - 只快取成功的結果，錯誤不快取（下次仍會重試）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .paths import resolve


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def file_fingerprint(path: str) -> str:
    """檔案內容的 SHA-1；資料夾則是底下所有檔案指紋的組合。"""
    p = resolve(path)
    if p.is_dir():
        parts = [f"{f.name}:{file_fingerprint(str(f))}" for f in sorted(p.iterdir()) if f.is_file()]
        return hashlib.sha1("|".join(parts).encode()).hexdigest()
    if p.is_file():
        h = hashlib.sha1()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    return "missing"


class DiskCache:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("""CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY, namespace TEXT, value TEXT,
            created REAL, ttl REAL, cost_seconds REAL)""")
        self._db.commit()
        self.reset_stats()

    # ---- 統計 ----
    def reset_stats(self) -> None:
        self.stats = defaultdict(lambda: {"hit": 0, "miss": 0, "saved_seconds": 0.0})

    def stats_table(self) -> list[dict]:
        return [{"namespace": ns, **v} for ns, v in sorted(self.stats.items())]

    # ---- 讀寫 ----
    @staticmethod
    def make_key(namespace: str, key_obj: Any) -> str:
        return namespace + ":" + hashlib.sha256(_canonical(key_obj).encode()).hexdigest()

    def get(self, namespace: str, key_obj: Any) -> tuple[bool, Any]:
        key = self.make_key(namespace, key_obj)
        with self._lock:
            row = self._db.execute("SELECT value, created, ttl, cost_seconds FROM cache WHERE key=?",
                                   (key,)).fetchone()
        if row is None:
            self.stats[namespace]["miss"] += 1
            return False, None
        value, created, ttl, cost = row
        if ttl is not None and ttl >= 0 and time.time() - created > ttl:
            self.stats[namespace]["miss"] += 1
            return False, None
        self.stats[namespace]["hit"] += 1
        self.stats[namespace]["saved_seconds"] += cost or 0.0
        return True, json.loads(value)

    def set(self, namespace: str, key_obj: Any, value: Any, ttl: float | None,
            cost_seconds: float = 0.0) -> None:
        key = self.make_key(namespace, key_obj)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?)",
                             # 值保留原本的欄位順序（不排序），否則取回後 Observation 文字會不同，連帶讓 LLM 快取失效
                             (key, namespace, json.dumps(value, ensure_ascii=False, default=str),
                              time.time(), ttl, cost_seconds))
            self._db.commit()

    def invalidate(self, namespace: str, key_obj: Any) -> None:
        with self._lock:
            self._db.execute("DELETE FROM cache WHERE key=?", (self.make_key(namespace, key_obj),))
            self._db.commit()

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM cache")
            self._db.commit()
        self.reset_stats()

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def entries_by_namespace(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT namespace, COUNT(*) FROM cache GROUP BY namespace").fetchall()
        return dict(rows)
