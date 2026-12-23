"""作業二進階：語音 Function（第 10、11 個）。

| #  | 名稱            | 用途                       | 實作（皆在本機執行）                                  |
|----|-----------------|----------------------------|-------------------------------------------------------|
| 10 | text_to_speech  | 把文字念出來，存成 wav     | Kokoro-82M v1.1-zh + sherpa-onnx（CPU）               |
| 11 | speech_to_text  | 把語音轉成繁體中文文字     | faster-whisper large-v3-turbo（GPU）+ OpenCC 簡轉繁   |

TTS 模型的詞典只有中文字（字 → 注音），阿拉伯數字、英文、符號都會被略過，
所以念之前先做「文字正規化」：18.5°C → 十八點五度、40% → 百分之四十、TWD → 新台幣……
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import time
import wave

import numpy as np

from .paths import MODEL_DIR, OUTPUT_DIR, rel, resolve
from .registry import FOREVER, Tool

BREEZE_DIR = MODEL_DIR / "breeze2-vits"
KOKORO_DIR = MODEL_DIR / "kokoro-multi-lang-v1_1"
WHISPER_MODEL = "large-v3-turbo"
TTS_SAMPLE_RATE = 22050

# ---------------------------------------------------------------------------
# 文字正規化（TTS 前處理）
# ---------------------------------------------------------------------------
_DIGITS = "零一二三四五六七八九"
_UNITS = ["", "十", "百", "千"]
_BIG = ["", "萬", "億", "兆"]


def _four(g: int) -> str:
    """1~9999 → 中文（中間的 0 念「零」）。"""
    out, zero = "", False
    for pos in (3, 2, 1, 0):
        d = g // 10 ** pos % 10
        if d == 0:
            zero = zero or bool(out)
        else:
            if zero:
                out += "零"
                zero = False
            out += _DIGITS[d] + _UNITS[pos]
    return out


def _int_to_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "負" + _int_to_zh(-n)
    groups = []
    while n:
        groups.append(n % 10000)
        n //= 10000
    out, need_zero = "", False
    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi]
        if g == 0:
            need_zero = need_zero or bool(out)
            continue
        if out and (need_zero or g < 1000):
            out += "零"
        out += _four(g) + _BIG[gi]
        need_zero = False
    if out.startswith("一十"):
        out = out[1:]                                  # 一十五 → 十五
    return out


def _num_to_zh(s: str) -> str:
    s = s.replace(",", "")
    neg = s.startswith("-")
    s = s.lstrip("-+")
    if "." in s:
        a, b = s.split(".", 1)
        out = _int_to_zh(int(a or 0)) + "點" + "".join(_DIGITS[int(c)] for c in b if c.isdigit())
    else:
        out = _int_to_zh(int(s))
    return ("負" if neg else "") + out


def _digits_to_zh(s: str) -> str:
    return "".join(_DIGITS[int(c)] for c in s)


_CURRENCY = {"TWD": "新台幣", "NTD": "新台幣", "JPY": "日圓", "USD": "美元", "EUR": "歐元",
             "CNY": "人民幣", "KRW": "韓元", "GBP": "英鎊", "HKD": "港幣", "RUB": "盧布"}
_WORDS = {"AI": "人工智慧", "Agent": "代理人", "ReAct": "瑞艾克", "OK": "好", "km": "公里",
          "kg": "公斤", "px": "像素", "MB": "百萬位元組", "TTS": "語音合成", "STT": "語音辨識",
          "wav": "音檔", "jpg": "圖片", "png": "圖片"}
_LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                    ["欸", "逼", "西", "低", "伊", "艾芙", "吉", "欸曲", "愛", "傑", "開", "欸樂", "欸姆",
                     "恩", "歐", "批", "扣", "阿", "欸斯", "踢", "優", "威", "達不溜", "欸克斯", "歪", "賊"]))


def normalize_for_tts(text: str) -> str:
    """把 LLM 的回答轉成「只有中文字與標點」的句子，讓 Breeze2-VITS 能完整念出。"""
    t = text
    t = re.sub(r"[*#`>_|]+", "", t)                                  # Markdown 符號
    t = re.sub(r"^\s*[-•·]\s*", "", t, flags=re.M)                  # 條列符號
    t = re.sub(r"\(?https?://\S+\)?", "", t)                        # 網址
    t = re.sub(r"\S+\.(jpg|jpeg|png|wav|mp3)\b", "檔案", t, flags=re.I)  # 檔名、路徑
    # 日期 2026-12-23 / 2026/12/23
    t = re.sub(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})",
               lambda m: f"{_digits_to_zh(m[1])}年{_int_to_zh(int(m[2]))}月{_int_to_zh(int(m[3]))}日", t)
    t = re.sub(r"(\d{4})年", lambda m: _digits_to_zh(m[1]) + "年", t)
    # 時間 14:30
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b",
               lambda m: f"{_int_to_zh(int(m[1]))}點" + ("" if m[2] == "00" else f"{_int_to_zh(int(m[2]))}分"), t)
    # 解析度 1280x720
    t = re.sub(r"(\d+)\s*[x×]\s*(\d+)", lambda m: f"{_int_to_zh(int(m[1]))}乘{_int_to_zh(int(m[2]))}", t)
    # 範圍 15-20 / 15~20
    t = re.sub(r"(\d+(?:\.\d+)?)\s*[-~～]\s*(\d+(?:\.\d+)?)", r"\1到\2", t)
    # 單位
    t = re.sub(r"(-?\d[\d,]*(?:\.\d+)?)\s*%", lambda m: "百分之" + _num_to_zh(m[1]), t)
    t = re.sub(r"(-?\d[\d,]*(?:\.\d+)?)\s*°\s*C", lambda m: _num_to_zh(m[1]) + "度", t)
    t = re.sub(r"°C?|℃", "度", t)
    for code, zh in _CURRENCY.items():
        t = re.sub(rf"\b{code}\b", zh, t)
    for w, zh in _WORDS.items():
        t = re.sub(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", zh, t)
    # 剩下的數字
    t = re.sub(r"-?\d[\d,]*(?:\.\d+)?", lambda m: _num_to_zh(m[0]), t)
    # 剩下的英文：逐字母念
    t = re.sub(r"[A-Za-z]+", lambda m: "".join(_LETTERS.get(c.upper(), "") for c in m[0]), t)
    # 標點統一（詞典只認得 ，。！？）
    t = re.sub(r"[：:；;、]", "，", t)
    t = re.sub(r"\s*=\s*", "等於", t)
    t = re.sub(r"[()（）\[\]]", "，", t)                              # 括號 → 停頓
    t = re.sub(r"[()（）「」『』\[\]{}\"'“”‘’/\\=+]", " ", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"(?<=[\u4e00-\u9fff，。！？]) | (?=[\u4e00-\u9fff，。！？])", "", t)  # 中文之間不留空白
    t = re.sub(r"([，。！？])[，。！？\s]+", r"\1", t)
    return t.strip(" ，")


# ---------------------------------------------------------------------------
# 10. text_to_speech
# ---------------------------------------------------------------------------
# 聲音設定：(引擎, 講者 ID)。Kokoro v1.1-zh 的 sid 3~57 為中文女聲、58~102 為中文男聲。
TTS_VOICES = {
    "assistant": ("kokoro", 3),    # zf_001：AI 助理的聲音（往返辨識錯誤率最低，見 Notebook §5-1）
    "user": ("kokoro", 70),        # zm_030：模擬「使用者」說話的男聲
    "breeze2": ("breeze2", 0),     # 聯發科 Breeze2-VITS：台灣口音，但發音穩定度較差（保留作比較）
}
_engines: dict = {}
_t2s = None


def _tts_engine(name: str = "kokoro"):
    if name not in _engines:
        import sherpa_onnx
        if name == "kokoro":
            d = KOKORO_DIR
            model = sherpa_onnx.OfflineTtsModelConfig(kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(d / "model.onnx"), voices=str(d / "voices.bin"), tokens=str(d / "tokens.txt"),
                data_dir=str(d / "espeak-ng-data"), dict_dir=str(d / "dict"),
                lexicon=f"{d / 'lexicon-us-en.txt'},{d / 'lexicon-zh.txt'}"), num_threads=4)
        elif name == "breeze2":
            d = BREEZE_DIR
            model = sherpa_onnx.OfflineTtsModelConfig(vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(d / "breeze2-vits.onnx"), lexicon=str(d / "lexicon.txt"),
                tokens=str(d / "tokens.txt")), num_threads=4)
        else:
            raise ValueError(f"未知的 TTS 引擎：{name}")
        _engines[name] = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))
    return _engines[name]


def synthesize(spoken: str, voice: str = "assistant", speed: float = 1.0):
    """回傳 (samples, sample_rate)。Kokoro 的詞典是簡體字，送進去前先繁轉簡（讀音不變）。"""
    global _t2s
    engine, sid = TTS_VOICES[voice]
    text = spoken
    if engine == "kokoro":
        if _t2s is None:
            import opencc
            _t2s = opencc.OpenCC("t2s")
        text = _t2s.convert(spoken)
    audio = _tts_engine(engine).generate(text, sid=sid, speed=float(speed))
    return np.asarray(audio.samples, dtype=np.float32), audio.sample_rate


def _write_wav(path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def text_to_speech(text: str, output_path: str | None = None, speed: float = 1.0,
                   voice: str = "assistant") -> dict:
    """把文字合成為中文語音，存成 wav 檔。"""
    spoken = normalize_for_tts(text)
    if not spoken:
        return {"error": "沒有可以念出的文字"}
    if voice not in TTS_VOICES:
        return {"error": f"voice 只能是 {list(TTS_VOICES)}"}
    t0 = time.perf_counter()
    samples, sr = synthesize(spoken, voice, speed)
    dest = resolve(output_path) if output_path else (
        OUTPUT_DIR / "audio" / f"tts_{voice}_{hashlib.sha1((spoken + str(speed)).encode()).hexdigest()[:10]}.wav")
    _write_wav(dest, samples, sr)
    return {"audio_path": rel(dest), "duration_seconds": round(len(samples) / sr, 2),
            "spoken_text": spoken, "synthesis_seconds": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# 11. speech_to_text
# ---------------------------------------------------------------------------
_asr = None
_cc = None


def _asr_engine():
    global _asr, _cc
    if _asr is None:
        import opencc
        from faster_whisper import WhisperModel
        _asr = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16",
                            download_root=str(MODEL_DIR / "whisper"))
        _cc = opencc.OpenCC("s2twp")                    # 簡體 → 台灣正體（含用語轉換）
    return _asr


def load_audio_16k(path: str) -> np.ndarray:
    """用 ffmpeg 把任何格式的音訊轉成 16 kHz 單聲道 float32（Whisper 的輸入格式）。"""
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(resolve(path)),
                          "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32)


def speech_to_text(audio_path: str) -> dict:
    """把語音檔轉成繁體中文文字（Whisper）。"""
    if not resolve(audio_path).exists():
        return {"error": f"找不到音訊檔：{audio_path}"}
    audio = load_audio_16k(audio_path)
    t0 = time.perf_counter()
    segs, info = _asr_engine().transcribe(audio, language="zh", beam_size=5,
                                          initial_prompt="以下是繁體中文的對話。", vad_filter=True)
    text = _cc.convert("".join(s.text for s in segs).strip())
    return {"text": text, "audio_path": rel(resolve(audio_path)),
            "audio_seconds": round(len(audio) / 16000, 2),
            "asr_seconds": round(time.perf_counter() - t0, 2), "model": f"whisper-{WHISPER_MODEL}"}


AUDIO_TOOLS = [
    Tool("text_to_speech",
         "把文字念出來（台灣口音中文語音合成），存成 wav 音檔並回傳 audio_path。要用語音回覆使用者時使用",
         {"text": "字串，必填，要念出的內容（口語化、不要用條列或 Markdown）",
          "speed": "數字，選填，語速倍率，預設 1.0"},
         text_to_speech, [{"text": "明天台北晴天，最高溫二十度。"}],
         cache_ttl=FOREVER),
    Tool("speech_to_text",
         "把語音檔（wav/mp3 等）轉成繁體中文文字。使用者傳來語音訊息時，先用這個工具聽懂內容",
         {"audio_path": "字串，必填，音訊檔路徑"},
         speech_to_text, [{"audio_path": "data/hw2/voice/q1.wav"}],
         cache_ttl=FOREVER, file_args=("audio_path",)),
]
