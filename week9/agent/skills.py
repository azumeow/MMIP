"""作業三：Agent Skills（與 Claude Code 相同的 SKILL.md 格式），依投影片 p.28–30 的三個載入層級實作。

| 層級 | 內容 | 何時進入 context | 對應 |
|---|---|---|---|
| Level 1 Metadata | SKILL.md frontmatter 的 name + description | 一律放在 system prompt | `SkillLibrary.metadata_prompt()` |
| Level 2 Instructions | SKILL.md 本文 | Agent 判斷相關時才載入 | `load_skill` |
| Level 3 Resources / Code | references/*.md、scripts/*.py | 需要時才讀取，或直接執行 | `read_skill_file`、`run_skill_script` |

run_skill_script 只把腳本的「輸出」放回 Observation，腳本原始碼不進 context（投影片 p.27：exec 不算在 Token 裡）。
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .paths import PROJECT_ROOT
from .registry import Tool


@dataclass
class Skill:
    name: str
    description: str
    root: Path
    body: str = ""

    def files(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")
                      if p.is_file() and p.name != "SKILL.md" and "__pycache__" not in p.parts
                      and p.suffix in (".md", ".py", ".txt", ".json"))


def _parse_skill_md(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    if not m:
        raise ValueError(f"{path} 缺少 YAML frontmatter")
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2).strip()


@dataclass
class SkillLibrary:
    root: Path = PROJECT_ROOT / "skills"
    skills: dict[str, Skill] = field(default_factory=dict)
    loaded: set[str] = field(default_factory=set)        # 本次執行已載入 Level 2 的 Skill
    access_log: list[dict] = field(default_factory=list)  # 每次存取的層級紀錄（供 ReAct 展開分析）

    def __post_init__(self):
        for md in sorted(Path(self.root).glob("*/SKILL.md")):
            meta, body = _parse_skill_md(md)
            self.skills[meta["name"]] = Skill(meta["name"], meta["description"], md.parent, body)

    def reset(self) -> None:
        """每次新的任務開始時呼叫：Level 2 以上的內容要重新載入。"""
        self.loaded.clear()
        self.access_log.clear()

    def names(self) -> list[str]:
        return list(self.skills)

    def metadata_prompt(self) -> str:
        """Level 1：只有名稱與用途描述。"""
        return "\n".join(f"- {s.name}：{s.description}" for s in self.skills.values())

    def _get(self, name: str) -> Skill:
        if name not in self.skills:
            raise KeyError(f"沒有名為 {name!r} 的 Skill。可用 Skill：{self.names()}")
        return self.skills[name]

    # ---- Level 2 ----
    def load_skill(self, name: str) -> dict:
        s = self._get(name)
        self.loaded.add(name)
        self.access_log.append({"skill": name, "level": 2, "what": "SKILL.md"})
        return {"skill": name, "level": "Level 2（Instructions）", "instructions": s.body,
                "available_files": s.files(),
                "note": "若說明中有合適的腳本，用 run_skill_script 執行；需要細節時用 read_skill_file 讀參考文件。"}

    # ---- Level 3 ----
    def read_skill_file(self, name: str, path: str) -> dict:
        s = self._get(name)
        if name not in self.loaded:
            return {"error": f"請先用 load_skill 載入 {name} 的使用說明，再讀取它的檔案。"}
        target = (s.root / path).resolve()
        if s.root.resolve() not in target.parents or not target.is_file():
            return {"error": f"{path} 不是 {name} 的檔案。可用檔案：{s.files()}"}
        self.access_log.append({"skill": name, "level": 3, "what": f"read {path}"})
        return {"skill": name, "level": "Level 3（Resource）", "path": path,
                "content": target.read_text(encoding="utf-8")[:4000]}

    def run_skill_script(self, name: str, script: str, args: str | list = "") -> dict:
        s = self._get(name)
        if name not in self.loaded:
            return {"error": f"請先用 load_skill 閱讀 {name} 的使用說明，確認腳本用法後再執行。"}
        script = script.removeprefix("scripts/")
        path = s.root / "scripts" / script
        if not path.is_file():
            return {"error": f"{name} 沒有腳本 {script}。可用檔案：{s.files()}"}
        argv = shlex.split(args) if isinstance(args, str) else [str(x) for x in args]
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, str(path), *argv], cwd=PROJECT_ROOT,
                           capture_output=True, text=True, timeout=300,
                           env={**os.environ, "PYTHON_COLORS": "0", "NO_COLOR": "1"})  # 錯誤訊息不要 ANSI 色碼
        self.access_log.append({"skill": name, "level": 3, "what": f"run {script}"})
        out = p.stdout.strip()
        try:
            parsed = json.loads(out.splitlines()[-1]) if out else None
        except json.JSONDecodeError:
            parsed = None
        result = {"skill": name, "level": "Level 3（Script，原始碼不進 context）",
                  "command": f"python {name}/scripts/{script} {' '.join(argv)}",
                  "exit_code": p.returncode, "seconds": round(time.perf_counter() - t0, 2),
                  "result": parsed if parsed is not None else out[-1500:]}
        if p.returncode != 0:
            result["stderr"] = p.stderr.strip()[-1500:]
        return result

    def tools(self) -> list[Tool]:
        names = "、".join(self.names())
        return [
            Tool("load_skill",
                 "【Skill Level 2】載入一個 Agent Skill 的完整使用說明（SKILL.md），了解它能做什麼、有哪些腳本與用法。"
                 "使用任何 Skill 前都必須先載入",
                 {"name": f"字串，必填，Skill 名稱（{names}）"},
                 self.load_skill, [{"name": self.names()[0]}]),
            Tool("read_skill_file",
                 "【Skill Level 3】讀取 Skill 的參考文件（例如 references/*.md），需要更多細節時才使用",
                 {"name": "字串，必填，Skill 名稱", "path": "字串，必填，檔案相對路徑，例如 references/modes.md"},
                 self.read_skill_file, [{"name": self.names()[0], "path": "references/xxx.md"}]),
            Tool("run_skill_script",
                 "【Skill Level 3】執行 Skill 提供的腳本（依 SKILL.md 說明的參數），回傳腳本輸出。工作目錄為專案根目錄",
                 {"name": "字串，必填，Skill 名稱", "script": "字串，必填，腳本檔名，例如 scan_document.py",
                  "args": "字串，選填，命令列參數，例如 \"input.jpg --out out.jpg\""},
                 self.run_skill_script, [{"name": self.names()[0], "script": "xxx.py", "args": "in.jpg --out out.jpg"}]),
        ]
