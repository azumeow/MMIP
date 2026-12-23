"""作業三：組裝「11 個 Function ＋ 2 個 Skill ＋ 自行撰寫」的 Agent，並把每一步歸類成決策類別。"""
from __future__ import annotations

import json
import re

from .codeexec import CODE_TOOL, file_info
from .paths import PROJECT_ROOT
from .react import _parse_json_object
from .llm import OllamaLLM
from .prompts import DECISION_RE, hw3
from .react import ReActAgent
from .registry import ToolRegistry
from .skills import SkillLibrary
from .tools_audio import AUDIO_TOOLS
from .tools_general import GENERAL_TOOLS
from .tools_image import FETCH_TOOL, IMAGE_TOOLS

FUNCTIONS = GENERAL_TOOLS + IMAGE_TOOLS + [FETCH_TOOL] + AUDIO_TOOLS
SKILL_TOOL_NAMES = ("load_skill", "read_skill_file", "run_skill_script")
_DEFAULT_SKILLS = SkillLibrary().names()
_SKILL_PURPOSE = {"document-scan": "把一張斜拍的文件照片整理成掃描檔／PDF",
                  "photo-collage": "把多張照片排成一張靜態拼貼圖"}


CATEGORY_OF_SKILL_TOOL = {n: "Skill" for n in SKILL_TOOL_NAMES}


def make_action_check(function_names: list[str], skill_names: list[str], require_skill_before_code: bool = True):
    """執行工具前的檢查（作業三進階：讓每一步都在「Function / Skill / 自行撰寫」之中做出可驗證的選擇）。

    1. Thought 必須宣告「決策：Function／Skill／自行撰寫」，且宣告要與實際呼叫的工具類別一致。
    2. 自行撰寫之前，必須確認每個 Skill 都做不到：用 load_skill 讀過 Skill 的完整說明（Level 2），
       或在 Thought 中逐一點名每個 Skill 並說明為什麼不適用（依 Level 1 描述判斷）。同一任務通過一次後，修正程式碼重試不再檢查。
    不通過時工具不會執行，原因會當作 Observation 退回給 Agent。"""
    def category(action: str) -> str | None:
        if action in SKILL_TOOL_NAMES:
            return "Skill"
        if action == "write_code":
            return "自行撰寫"
        if action in function_names:
            return "Function"
        return None  # 不存在的工具：交給 ToolRegistry 回報錯誤

    def check(steps, action, args, thought):
        cat = category(action)
        if cat is None:
            return None
        dec = parse_decision(thought, function_names, skill_names)
        if dec == "Final Answer":
            return (f"你宣告「決策：Final Answer」卻輸出了 Action {action}。若要結束，請只輸出 Thought 與 Final Answer；"
                    f"若要繼續，請把第一句改成「決策：{cat}。」")
        if dec is None:
            return (f"Thought 缺少決策宣告。請重新輸出這一步，Thought 的第一句必須是「決策：{cat}。」"
                    f"（冒號後直接寫 {cat}），接著說明為什麼選 {cat}、另外兩種為什麼不適合。")
        if dec != cat:
            return f"你宣告「決策：{dec}」，但 {action} 屬於「{cat}」。請讓決策宣告與 Action 一致後重新輸出。"
        if cat == "自行撰寫" and require_skill_before_code:
            loaded = [s for s in steps if s.kind == "action" and s.action == "load_skill" and s.tool_ok]
            named_all = all(n in (thought or "") for n in skill_names)
            # 同一次任務中已經通過檢查、執行過的自行撰寫（例如修正程式碼再試）不必重複說明
            coded = any(s.kind == "action" and s.action == "write_code" for s in steps)
            if not (loaded or named_all or coded):
                purposes = "；".join(f"{n}：{_SKILL_PURPOSE.get(n, '')}" for n in skill_names)
                return ("自行撰寫之前，必須先確認每個 Skill 都做不到。二擇一：\n"
                        f"(1) 在 Thought 中逐一點名每個 Skill（{'、'.join(skill_names)}），說明它為什麼不適用；\n"
                        "(2) 若某個 Skill 的用途和需求有關，先用 load_skill 載入「那一個」Skill 的完整說明再判斷"
                        f"（決策寫「決策：Skill」）。各 Skill 的用途：{purposes}")
        return None
    return check


_PATH_RE = re.compile(r"outputs/[\w./\-]+\.(?:jpg|jpeg|png|gif|pdf|webp)", re.I)

SPEC_PROMPT = """請從使用者的要求中，抽出「輸出檔案」可以量測的規格。只輸出 JSON，不要其他文字。

使用者的要求：
{question}

格式：
{{"files": [{{"path": 指定的輸出路徑或 null, "format": "gif"/"jpg"/"png"/"pdf" 或 null,
             "width": 寬度像素整數或 null, "height": 高度像素整數或 null, "frames": 張數整數或 null,
             "duration_ms": 每張停留毫秒整數或 null, "loop": "infinite"/"once" 或 null}}]}}
規則：沒有提到的項目一律填 null；「0.5 秒」要換成 500；沒有要求輸出檔案時輸出 {{"files": []}}。
path 只能填使用者「明確寫出的完整檔名」（例如 outputs/hw3/a.gif）；只說存到某個資料夾、或沒說檔名時，path 填 null。"""


def compare_spec(spec: dict, files: dict[str, dict]) -> list[str]:
    """程式比對「需求規格」與「量測到的檔案規格」，回傳不符合的項目。"""
    problems = []
    for want in spec.get("files", []):
        path, fmt = want.get("path"), (want.get("format") or "").lower() or None
        if path:
            path = path.lstrip("./")
            if path not in files:
                problems.append(f"找不到指定的輸出檔 {path}（實際產生的檔案：{list(files)}）")
                continue
            got_path = path
        else:
            exts = {"jpg": (".jpg", ".jpeg"), "jpeg": (".jpg", ".jpeg")}.get(fmt, (f".{fmt}",)) if fmt else ()
            cands = [p for p in files if p.lower().endswith(exts)] if exts else []
            if not cands:
                if fmt:
                    problems.append(f"沒有產生 {fmt} 檔案（實際產生的檔案：{list(files)}）")
                continue
            got_path = cands[-1]
        got = files[got_path]
        size = got.get("size")
        if size:
            w, h = map(int, size.split("x"))
            if want.get("width") and abs(w - int(want["width"])) > 1:
                problems.append(f"{got_path} 寬度是 {w}，要求 {want['width']}")
            if want.get("height") and abs(h - int(want["height"])) > 1:
                problems.append(f"{got_path} 高度是 {h}，要求 {want['height']}")
        if want.get("frames") and got.get("frames", 1) != int(want["frames"]):
            problems.append(f"{got_path} 有 {got.get('frames', 1)} 張畫面，要求 {want['frames']} 張")
        if want.get("duration_ms"):
            durs = got.get("duration_ms_each")
            if not durs or any(abs(int(d or 0) - int(want["duration_ms"])) > 20 for d in durs):
                problems.append(f"{got_path} 每張停留 {durs} 毫秒，要求 {want['duration_ms']} 毫秒")
        if want.get("loop") == "infinite" and got.get("frames", 1) > 1 and not str(got.get("loop", "")).startswith("無限"):
            problems.append(f"{got_path} 的循環設定是「{got.get('loop')}」，要求無限循環")
    return problems


def produced_files(steps) -> dict[str, dict]:
    """從整段軌跡的 Observation 中找出產生的檔案（outputs/ 底下且實際存在），並由程式量測其規格。"""
    found = {}
    for s in steps:
        if s.kind != "action" or not s.observation:
            continue
        for path in _PATH_RE.findall(s.observation):
            if path not in found and (PROJECT_ROOT / path).is_file() and "/code/" not in path:
                found[path] = file_info(path)
    return found


_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_DEC_RE = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.])")


def ungrounded_values(steps, answer: str, question: str = "") -> list[str]:
    """回傳最終回答中「沒有出現在任何 Observation」的 HEX 色碼與小數（作業三：防止 Agent 編造計算結果）。
    小數允許四捨五入誤差（相對 1% 或絕對 0.06）。"""
    obs = " ".join(s.observation or "" for s in steps if s.kind == "action")
    obs_hex = {h.lower() for h in _HEX_RE.findall(obs)}
    obs_nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", obs)]
    q_text = question or ""
    bad_hex = [h for h in dict.fromkeys(_HEX_RE.findall(answer or "")) if h.lower() not in obs_hex and h not in q_text]
    bad_num = []
    for x in dict.fromkeys(_DEC_RE.findall(answer or "")):
        v = float(x)
        if x in q_text or x in obs:
            continue
        if not any(abs(v - o) <= max(0.06, 0.01 * abs(v)) or abs(v - 100 * o) <= max(0.06, 0.01 * abs(v)) for o in obs_nums):
            bad_num.append(x)
    out = []
    if bad_hex:
        out.append(f"最終回答中的色碼 {bad_hex} 沒有出現在任何工具的輸出中（可能是推測或編造的），請用程式 print 出實際結果")
    if len(bad_num) >= 2:
        out.append(f"最終回答中的數值 {bad_num[:6]} 沒有出現在任何工具的輸出中（可能是推測或編造的），請用程式 print 出實際結果")
    return out


def make_verifier(agent_ref: list, model: str = "qwen2.5:14b", max_rejections: int = 2):
    """Final Answer 前的驗收：「LLM 抽出需求規格（JSON）→ 程式量測輸出檔 → 程式比對」。
    作業三測試時發現：Agent 拿到 file_info 後仍常自稱「符合要求」（例如寬度 3888 卻說符合 800）；
    而直接請 LLM 比對規格又會誤判（例如把 loop=0 當成不循環）。因此只讓 LLM 做它擅長的「抽取」，比對交給程式。
    不通過時把問題當作 Observation 退回；同一任務最多退回 max_rejections 次，避免無限迴圈。"""
    llm = OllamaLLM(model, num_ctx=24576, num_predict=400, keep_alive="30m")  # 與主模型相同 num_ctx，避免 Ollama 重新載入
    specs: dict[str, dict] = {}
    log: list[dict] = []

    def spec_of(question: str) -> dict:
        if question not in specs:
            resp = llm.chat([{"role": "user", "content": SPEC_PROMPT.format(question=question)}])
            try:
                spec = _parse_json_object(resp.text)
            except (ValueError, json.JSONDecodeError):
                spec = {"files": [], "parse_error": resp.text[:200]}
            for f in spec.get("files", []):   # LLM 會自己編檔名：只保留使用者原文中逐字出現的路徑
                if f.get("path") and f["path"].lstrip("./") not in question:
                    f["path"] = None
                if f.get("format") and f["format"].lower() not in question.lower():   # 格式也只保留使用者明說的
                    f["format"] = None
            specs[question] = spec
        return specs[question]

    def check(steps, answer):
        if sum(s.kind == "final_rejected" for s in steps) >= max_rejections:
            return None
        files = produced_files(steps)
        question = getattr(agent_ref[0], "question", "")
        # (a) Final Answer 提到的輸出檔必須真的存在（作業三測試時，Agent 曾在沒做的情況下宣稱「已存於 …」）
        missing = [p for p in dict.fromkeys(_PATH_RE.findall(answer or "")) if not (PROJECT_ROOT / p).is_file()]
        problems = [f"最終回答提到的 {p} 並不存在（這個任務中實際產生的檔案：{list(files) or '無'}）" for p in missing]
        # (b) 有所本：回答中的色碼與小數必須出現在某個工具的輸出中（或使用者的問題中），否則可能是編造的
        problems += ungrounded_values(steps, answer, question)
        # (c) 需求中可量測的規格
        spec = spec_of(question)
        if spec.get("files"):
            problems += [p for p in compare_spec(spec, files) if not any(m in p for m in missing)]
        if not problems:
            log.append({"question": question, "spec": spec, "files": files, "problems": []})
            return None
        log.append({"question": question, "spec": spec, "files": files, "problems": problems})
        return "驗收未通過（由程式實際檢查）：" + "；".join(problems) + "。請修正後再回答。"
    check.log = log
    check.spec_of = spec_of
    return check


def build_agent(model: str = "qwen2.5:14b", max_steps: int = 24, action_check: bool = True,
                with_skills: bool = True, verifier: bool = True):
    """回傳 (agent, lib, functions)。
    with_skills=False：對照組，決策空間只剩「11 個 Function ＋ 自行撰寫」（用來比較 Skill 帶來的差異）。
    action_check=False：拿掉「決策宣告檢查」與「先讀 Skill 才能自行撰寫」兩個關卡（消融實驗）。
    verifier=False：拿掉 Final Answer 前的驗收員。"""
    lib = SkillLibrary()
    if not with_skills:
        lib.skills.clear()
    functions = ToolRegistry(FUNCTIONS)
    skill_tools = ToolRegistry(lib.tools() if with_skills else [])
    code_tool = ToolRegistry([CODE_TOOL])
    everything = ToolRegistry(FUNCTIONS + (lib.tools() if with_skills else []) + [CODE_TOOL])
    prompt = hw3(functions, lib, skill_tools, code_tool, everything.names())
    llm = OllamaLLM(model, num_ctx=24576, num_predict=2048, keep_alive="30m")
    check = (make_action_check(functions.names(), lib.names(), require_skill_before_code=with_skills)
             if action_check else None)
    ref: list = []
    agent = ReActAgent(llm, everything, prompt, "hw3" if with_skills else "hw3-no-skill",
                       max_steps=max_steps, action_check=check,
                       final_check=make_verifier(ref, model) if verifier else None)
    ref.append(agent)
    return agent, lib, functions


def decision_space(functions: ToolRegistry, lib: SkillLibrary) -> list[str]:
    """作業三進階要證明的決策空間：11 個 Function、2 個 Skill、自行撰寫（以及結束）。"""
    return ([f"Function：{n}" for n in functions.names()] + [f"Skill：{n}" for n in lib.names()]
            + ["自行撰寫程式碼", "Final Answer"])


def classify(step) -> tuple[str, str]:
    """回傳 (實際類別, 實際選項)。"""
    if step.kind in ("final", "final_rejected"):
        return "Final Answer", "Final Answer"
    if step.kind == "action_rejected":
        cat, opt = classify(type("S", (), {"kind": "action", "action": step.action, "action_input": step.action_input})())
        return "被退回", f"（被退回）{opt}"
    a = step.action or ""
    if a in SKILL_TOOL_NAMES:
        name = (step.action_input or {}).get("name", "?") if isinstance(step.action_input, dict) else "?"
        level = {"load_skill": "L2 載入說明", "read_skill_file": "L3 讀參考文件", "run_skill_script": "L3 執行腳本"}[a]
        return "Skill", f"Skill：{name}（{level}）"
    if a == "write_code":
        return "自行撰寫", "自行撰寫程式碼"
    if step.kind == "format_error":
        return "格式錯誤", "—"
    return "Function", f"Function：{a}"


def parse_decision(thought: str, function_names=None, skill_names=None) -> str | None:
    """從 Thought 的「決策：…」子句取出宣告的類別。
    除了類別名稱（Function／Skill／自行撰寫），也接受決策空間中的「選項名稱」：
    例如「決策：使用 get_weather 函數」→ Function、「決策：先用 photo-collage」→ Skill、「決策：write_code」→ 自行撰寫。
    （作業三測試時發現 qwen2.5 常直接寫選項名稱，嚴格只認類別名稱會造成大量無意義的退回。）"""
    m = re.search(r"決策\s*[:：]\s*([^。\n，,；;]{0,40})", thought or "")
    if not m:
        return None
    clause = m.group(1)
    function_names = function_names if function_names is not None else [t.name for t in FUNCTIONS]
    skill_names = skill_names if skill_names is not None else _DEFAULT_SKILLS
    keys = [("Final Answer", "Final Answer"), ("Final", "Final Answer"), ("自行撰寫", "自行撰寫"), ("write_code", "自行撰寫"),
            ("Function", "Function"), ("Skill", "Skill")]
    keys += [(n, "Skill") for n in list(skill_names) + list(SKILL_TOOL_NAMES)] + [(n, "Function") for n in function_names]
    hits = [(clause.lower().find(k.lower()), -len(k), cat) for k, cat in keys if k.lower() in clause.lower()]
    return min(hits)[2] if hits else None


def declared(step) -> str | None:
    """從 Thought 中取出 Agent 自己宣告的決策。"""
    return parse_decision(step.thought)


SKILL_LEVEL = {"load_skill": "L2", "read_skill_file": "L3（參考文件）", "run_skill_script": "L3（腳本）"}


def step_table(result, n_options: int | None = None):
    """把一次執行展開成「每一步的決策」表格（作業三進階：證明每一步都在決策空間中做選擇）。"""
    import pandas as pd
    rows = []
    for s in result.steps:
        cat, opt = classify(s)
        dec = declared(s)
        actual = "Final Answer" if s.kind in ("final", "final_rejected") else cat
        if s.kind == "action_rejected":
            actual = classify(type("S", (), {"kind": "action", "action": s.action, "action_input": s.action_input})())[0]
        obs = (s.observation or "").replace("\n", " ")
        status = {"action": "執行" + ("" if s.tool_ok else "（工具回報錯誤）"), "final": "結束",
                  "action_rejected": "被退回（未執行）", "final_rejected": "被驗收退回",
                  "format_error": "格式錯誤", "llm_error": "LLM 錯誤"}.get(s.kind, s.kind)
        rows.append({"step": s.index, "可選動作數": n_options or len(s.available_actions),
                     "宣告的決策": dec or "（未宣告）", "實際類別": actual, "實際選項": opt.replace("（被退回）", ""),
                     "一致": "✓" if dec == actual else "✗", "狀態": status,
                     "輸入 tokens": s.prompt_tokens, "Observation 摘要": obs[:90] + ("…" if len(obs) > 90 else "")})
    return pd.DataFrame(rows)


def summarize(name: str, result, extra: dict | None = None) -> dict:
    executed = [s for s in result.steps if s.kind == "action"]
    cats = [classify(s)[0] for s in executed]
    return {"任務": name, "完成": result.finished, "步數": len(result.steps),
            "Function": cats.count("Function"), "Skill": cats.count("Skill"), "自行撰寫": cats.count("自行撰寫"),
            "動作被退回": result.rejected_actions, "驗收退回": result.rejected_finals,
            "格式錯誤": result.format_errors, "重新抽樣": sum(s.resampled for s in result.steps),
            "耗時(s)": round(result.seconds, 1), "總 tokens": result.total_tokens, **(extra or {})}
