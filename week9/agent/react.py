"""手寫的 ReAct（Reason + Act）迴圈。

流程（對應課程投影片第 13 頁）：
    while 未達終止條件（Final Answer 或達到 max_steps）：
        1. 觀察目前 state（對話紀錄 + 歷次 Observation）
        2. action = model(state)          → 輸出 Thought + Action / Final Answer
        3. result = tool(action_input)    → 執行工具，得到 Observation
        4. 將 Observation 放回 state，進入下一輪

每一步都會記錄成 Step，方便事後「展開 ReAct 流程」與統計成效。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .llm import OllamaLLM
from .registry import ToolRegistry

STOP_SEQUENCES = ["Observation:", "\nObservation"]
MAX_OBS_CHARS = 2000


@dataclass
class Step:
    index: int
    kind: str                         # "action" | "final" | "format_error" | "final_rejected" | "action_rejected" | "llm_error"
    thought: str = ""
    action: str | None = None
    action_input: dict | str | None = None
    observation: str | None = None
    tool_ok: bool | None = None
    available_actions: list[str] = field(default_factory=list)  # 本步可選擇的動作
    raw: str = ""                     # LLM 原始輸出
    llm_seconds: float = 0.0
    tool_seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    llm_cached: bool = False          # 這一步的 LLM 輸出是否來自快取
    resampled: bool = False           # 是否因「被退回後重複同樣輸出」而提高 temperature 重新抽樣
    tool_cached: bool | None = None   # 這一步的工具結果是否來自快取（None = 該工具不快取）


@dataclass
class RunResult:
    question: str
    model: str
    prompt_style: str
    final_answer: str | None
    steps: list[Step]
    seconds: float

    @property
    def finished(self) -> bool:
        return self.final_answer is not None

    @property
    def tools_used(self) -> list[str]:
        return [s.action for s in self.steps if s.kind == "action" and s.action]

    @property
    def format_errors(self) -> int:
        return sum(s.kind == "format_error" for s in self.steps)

    @property
    def rejected_finals(self) -> int:
        return sum(s.kind == "final_rejected" for s in self.steps)

    @property
    def rejected_actions(self) -> int:
        return sum(s.kind == "action_rejected" for s in self.steps)

    @property
    def tool_errors(self) -> int:
        return sum(s.kind == "action" and s.tool_ok is False for s in self.steps)

    @property
    def total_tokens(self) -> int:
        return sum(s.prompt_tokens + s.output_tokens for s in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.steps)

    @property
    def llm_seconds(self) -> float:
        return sum(s.llm_seconds for s in self.steps)

    @property
    def tool_seconds(self) -> float:
        return sum(s.tool_seconds for s in self.steps)

    @property
    def llm_cache_hits(self) -> int:
        return sum(s.llm_cached for s in self.steps)

    @property
    def tool_cache_hits(self) -> int:
        return sum(bool(s.tool_cached) for s in self.steps)

    def observations_of(self, tool: str) -> list:
        """取出某工具所有成功呼叫的結果（已解析成 Python 物件）。"""
        out = []
        for s in self.steps:
            if s.kind == "action" and s.action == tool and s.tool_ok:
                try:
                    out.append(json.loads(s.observation))
                except (TypeError, json.JSONDecodeError):
                    out.append(s.observation)
        return out


# ---------------------------------------------------------------------------
# 解析 LLM 輸出
# ---------------------------------------------------------------------------
_THOUGHT_RE = re.compile(r"Thought\s*[:：]\s*(.*?)(?=\n\s*(?:Action|Final Answer)\s*[:：]|\Z)", re.S | re.I)
# 工具名稱必須與「Action:」在同一行（[ \t]*）；否則空的「Action: 」會把下一行「Action Input」的 Action 誤當成工具名稱
_ACTION_RE = re.compile(r"Action[ \t]*[:：][ \t]*`*([A-Za-z_][\w]*)`*", re.I)
_INPUT_RE = re.compile(r"Action Input\s*[:：]\s*(.*)", re.S | re.I)
_FINAL_RE = re.compile(r"Final Answer\s*[:：]\s*(.*)", re.S | re.I)


def _parse_json_object(text: str):
    """從文字中取出第一個 JSON 物件（容忍 ```json 區塊與前後多餘文字）。"""
    text = text.strip().strip("`")
    if text.lower().startswith("json"):
        text = text[4:]
    start = text.find("{")
    if start == -1:
        raise ValueError("找不到 JSON 物件")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def parse_output(text: str) -> dict:
    thought_m = _THOUGHT_RE.search(text)
    thought = thought_m.group(1).strip() if thought_m else ""
    action_m = _ACTION_RE.search(text)
    final_m = _FINAL_RE.search(text)

    # 若 Action 與 Final Answer 同時出現，以先出現者為準
    if final_m and (not action_m or final_m.start() < action_m.start()):
        return {"kind": "final", "thought": thought, "answer": final_m.group(1).strip()}
    if action_m:
        input_m = _INPUT_RE.search(text, action_m.end())
        if not input_m:
            return {"kind": "format_error", "thought": thought,
                    "error": "缺少 Action Input。請在 Action 下一行輸出 Action Input: {JSON}"}
        try:
            args = _parse_json_object(input_m.group(1))
        except (ValueError, json.JSONDecodeError) as e:
            return {"kind": "format_error", "thought": thought, "action": action_m.group(1),
                    "error": f"Action Input 不是合法的 JSON（{e}）。請輸出例如 {{\"city\": \"台南\"}}"}
        return {"kind": "action", "thought": thought, "action": action_m.group(1), "args": args}
    return {"kind": "format_error", "thought": thought,
            "error": "沒有偵測到 Action 或 Final Answer。請嚴格依照格式輸出。"}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class ReActAgent:
    def __init__(self, llm: OllamaLLM, tools: ToolRegistry, system_prompt: str,
                 prompt_style: str = "custom", max_steps: int = 8, final_check=None, action_check=None):
        """final_check(steps, answer) -> str | None：
        Agent 想結束時的檢查器；回傳字串代表不通過，該字串會當作 Observation 退回給 Agent 補做。"""
        self.final_check = final_check
        # action_check(steps, action, args, thought) -> str | None：執行工具前的檢查器（作業三用來檢查「決策宣告」）；
        # 回傳字串代表不通過：工具不執行，該字串當作 Observation 退回。
        self.action_check = action_check
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.prompt_style = prompt_style
        self.max_steps = max_steps

    def run(self, question: str, verbose: bool = True, history: list[dict] | None = None) -> RunResult:
        """history：先前幾輪對話（role/content 訊息），讓 Agent 能進行多輪對話（作業二語音對話使用）。"""
        self.question = question          # 讓 final_check 等檢查器知道目前的任務（作業三的驗收員使用）
        messages = [{"role": "system", "content": self.system_prompt},
                    *(history or []),
                    {"role": "user", "content": question}]
        steps: list[Step] = []
        final_answer = None
        t_start = time.perf_counter()

        if verbose:
            print(f"【問題】{question}\n【模型】{self.llm.model}　【Prompt】{self.prompt_style}")

        for i in range(1, self.max_steps + 1):
            try:
                resp = self.llm.chat(messages, stop=STOP_SEQUENCES)
            except Exception as e:  # noqa: BLE001 — 例如逾時；記錄後結束本次執行，不中斷整個實驗
                steps.append(Step(index=i, kind="llm_error", observation=f"LLM 呼叫失敗：{e}",
                                  available_actions=self.tools.names() + ["Final Answer"]))
                if verbose:
                    print(f"\n[LLM 呼叫失敗] {e}")
                break
            raw = resp.text.strip()
            resampled = False
            prev = steps[-1] if steps else None
            if (prev is not None and prev.kind in ("action_rejected", "format_error") and raw == prev.raw
                    and hasattr(self.llm, "temperature")):
                # 重複輸出偵測：被退回後一字不差地重複（temperature 0 時常見）→ 提高 temperature 重新抽樣一次
                old_t = self.llm.temperature
                self.llm.temperature = 0.7
                try:
                    resp2 = self.llm.chat(messages, stop=STOP_SEQUENCES)
                    resp2.seconds += resp.seconds
                    resp, raw, resampled = resp2, resp2.text.strip(), True
                except Exception:  # noqa: BLE001 — 重新抽樣失敗就沿用原輸出
                    pass
                finally:
                    self.llm.temperature = old_t
            parsed = parse_output(raw)
            step = Step(index=i, kind=parsed["kind"], thought=parsed.get("thought", ""),
                        available_actions=self.tools.names() + ["Final Answer"],
                        raw=raw, llm_seconds=resp.seconds,
                        prompt_tokens=resp.prompt_tokens, output_tokens=resp.output_tokens,
                        llm_cached=getattr(resp, "cached", False), resampled=resampled)
            messages.append({"role": "assistant", "content": raw})

            if parsed["kind"] == "final" and self.final_check:
                problem = self.final_check(steps, parsed["answer"])
                if problem:
                    step.kind = "final_rejected"
                    step.observation = f"尚不能結束：{problem}"
                    messages.append({"role": "user", "content": f"Observation: {step.observation}"})
                    steps.append(step)
                    if verbose:
                        print_step(step)
                    continue

            if parsed["kind"] == "final":
                final_answer = parsed["answer"]
                steps.append(step)
                if verbose:
                    print_step(step, final_answer)
                break

            if parsed["kind"] == "action" and self.action_check:
                problem = self.action_check(steps, parsed["action"], parsed["args"], parsed.get("thought", ""))
                if problem:
                    step.kind = "action_rejected"
                    step.action, step.action_input = parsed["action"], parsed["args"]
                    step.observation = f"動作未執行：{problem}"
                    messages.append({"role": "user", "content": f"Observation: {step.observation}"})
                    steps.append(step)
                    if verbose:
                        print_step(step)
                    continue

            if parsed["kind"] == "action":
                step.action, step.action_input = parsed["action"], parsed["args"]
                t0 = time.perf_counter()
                ok, result = self.tools.call(step.action, step.action_input)
                step.tool_seconds = time.perf_counter() - t0
                step.tool_cached = getattr(self.tools, "last_cache_hit", None)
                step.tool_ok = ok and not (isinstance(result, dict) and "error" in result)
                obs = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            else:  # format_error：把錯誤當作 Observation 回饋，讓模型自我修正
                step.action = parsed.get("action")
                obs = f"格式錯誤：{parsed['error']}"

            step.observation = obs[:MAX_OBS_CHARS] + ("…（已截斷）" if len(obs) > MAX_OBS_CHARS else "")
            messages.append({"role": "user", "content": f"Observation: {step.observation}"})
            steps.append(step)
            if verbose:
                print_step(step)

        result = RunResult(question, self.llm.model, self.prompt_style, final_answer, steps,
                           time.perf_counter() - t_start)
        if verbose:
            status = "完成" if result.finished else f"未完成（達到上限 {self.max_steps} 步）"
            cache_note = ""
            if any(s.llm_cached or s.tool_cached is not None for s in steps):
                cache_note = f"｜快取命中 LLM {result.llm_cache_hits}/{len(steps)}、工具 {result.tool_cache_hits}"
            print(f"\n【結果】{status}｜步數 {len(steps)}｜使用工具 {result.tools_used}｜"
                  f"格式錯誤 {result.format_errors}｜耗時 {result.seconds:.1f}s｜token {result.total_tokens}{cache_note}")
        return result


# ---------------------------------------------------------------------------
# 顯示
# ---------------------------------------------------------------------------
def _cache_tag(cached: bool | None) -> str:
    return {True: "，快取命中", False: "，未命中", None: ""}[cached]


def print_step(step: Step, final_answer: str | None = None) -> None:
    llm_tag = ("，快取命中" if step.llm_cached else "") + ("，重複輸出→重新抽樣" if step.resampled else "")
    tool_tag = f"｜工具 {step.tool_seconds:.1f}s{_cache_tag(step.tool_cached)}" if step.kind == "action" else ""
    print(f"\n━━━━━━━━ Step {step.index} ━━━━━━━━  (LLM {step.llm_seconds:.1f}s{llm_tag}{tool_tag})")
    if step.thought:
        print(f"Thought     : {step.thought}")
    if step.kind == "final":
        print(f"Final Answer: {final_answer}")
        return
    if step.kind == "format_error":
        print(f"[格式錯誤] 模型原始輸出：{step.raw[:300]}")
    elif step.kind == "final_rejected":
        print(f"[被退回的 Final Answer] {step.raw.split('Final Answer', 1)[-1][:300]}")
    else:
        if step.kind == "action_rejected":
            print("[被退回的 Action，工具未執行]")
        print(f"Action      : {step.action}")
        print(f"Action Input: {json.dumps(step.action_input, ensure_ascii=False)}")
    obs = step.observation or ""
    print(f"Observation : {obs[:500]}{'…' if len(obs) > 500 else ''}")


def print_trace(result: RunResult) -> None:
    """把一次執行的完整 ReAct 流程印出（含每步可選動作與 token 用量）。"""
    print(f"問題：{result.question}\n模型：{result.model}｜Prompt：{result.prompt_style}\n")
    for s in result.steps:
        print(f"══ Step {s.index} ══  LLM {s.llm_seconds:.2f}s{'（快取）' if s.llm_cached else ''}｜"
              f"工具 {s.tool_seconds:.2f}s{_cache_tag(s.tool_cached)}｜"
              f"輸入 {s.prompt_tokens} tok｜輸出 {s.output_tokens} tok")
        print(f"可選動作：{s.available_actions}")
        print(f"[Thought]     {s.thought or '（未寫出）'}")
        if s.kind == "final":
            print(f"[Final Answer] {result.final_answer}")
        else:
            if s.kind == "format_error":
                print(f"[格式錯誤]    {s.raw[:300]}")
            elif s.kind == "final_rejected":
                print(f"[被退回的 Final Answer] {s.raw.split('Final Answer', 1)[-1][:300]}")
            else:
                if s.kind == "action_rejected":
                    print("[被退回的 Action，工具未執行]")
                print(f"[Action]      {s.action}")
                print(f"[Action Input] {json.dumps(s.action_input, ensure_ascii=False)}")
            print(f"[Observation] {s.observation}")
        print()
