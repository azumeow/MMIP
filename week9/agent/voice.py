"""作業二進階：語音對話（Speech-to-Text → ReAct Agent → Text-to-Speech）。

每一輪：
  1. 使用者的語音檔交給 Agent，Agent 自己呼叫 speech_to_text（第 11 個 Function）聽懂內容
  2. Agent 用其他工具完成要求
  3. Agent 呼叫 text_to_speech（第 10 個 Function）把回覆念出來，再給 Final Answer
多輪對話：每一輪結束後，把「使用者說的話（辨識結果）」與「Agent 的回覆」加入 history，
下一輪 Agent 就能理解「剛剛那張圖」這類指涉。
為了確保流程正確，掛上 Final Answer 檢查器（ReActAgent.final_check）：
這一輪若還沒呼叫 speech_to_text 聽語音、或還沒用 text_to_speech 念出回覆，Final Answer 會被退回。
若仍然沒有念出（例如達到步數上限），外層會補念一次並標記 fallback（如實記錄，不隱藏）。
"""
from __future__ import annotations

from dataclasses import dataclass

from .react import ReActAgent, RunResult
from .tools_audio import text_to_speech


@dataclass
class VoiceTurn:
    user_audio: str
    transcript: str | None
    run: RunResult
    reply_text: str | None
    reply_audio: str | None
    tts_fallback: bool


class VoiceAssistant:
    def __init__(self, agent: ReActAgent):
        self.agent = agent
        agent.final_check = self._check
        self.history: list[dict] = []
        self.turns: list[VoiceTurn] = []

    @staticmethod
    def _check(steps, answer: str) -> str | None:
        done = [s.action for s in steps if s.kind == "action" and s.tool_ok]
        if "speech_to_text" not in done:
            return "這一輪的語音還沒有辨識。請先用 speech_to_text 聽取這一輪的新語音檔，不要沿用上一輪的內容。"
        if "text_to_speech" not in done:
            return "還沒有把回覆念出來。請先用 text_to_speech 念出你的回覆，再輸出 Final Answer。"
        return None

    def turn(self, audio_path: str, verbose: bool = True) -> VoiceTurn:
        msg = f"[新的語音訊息] {audio_path}（內容尚未辨識）"
        run = self.agent.run(msg, verbose=verbose, history=self.history)
        stt = run.observations_of("speech_to_text")
        transcript = stt[0]["text"] if stt and isinstance(stt[0], dict) else None
        tts = [o for o in run.observations_of("text_to_speech") if isinstance(o, dict)]
        reply_audio, fallback = (tts[-1]["audio_path"] if tts else None), False
        if run.final_answer and not tts:
            reply_audio, fallback = text_to_speech(run.final_answer)["audio_path"], True
        files = []
        for s in run.steps:
            if s.kind == "action" and s.tool_ok and s.action not in ("text_to_speech", "speech_to_text"):
                for o in run.observations_of(s.action):
                    if isinstance(o, dict) and "output_path" in o and o["output_path"] not in files:
                        files.append(o["output_path"])
        file_note = f"\n（本輪產生的檔案：{', '.join(files)}）" if files else ""
        # 歷史只保留「使用者說了什麼」與「最後回覆」，不保留中間工具細節（控制 context 長度）
        self.history += [
            {"role": "user", "content": f"[語音訊息] {audio_path}（已辨識：「{transcript or '未辨識'}」）"},
            {"role": "assistant", "content": f"Thought: 我已經完成這一輪的要求{file_note}\nFinal Answer: {run.final_answer}"},
        ]
        t = VoiceTurn(audio_path, transcript, run, run.final_answer, reply_audio, fallback)
        self.turns.append(t)
        return t
