"""作業一：5 個通用（非影像）Function。

| # | 名稱               | 用途                         | 資料來源（皆免 API Key）          |
|---|--------------------|------------------------------|-----------------------------------|
| 1 | get_weather        | 查詢城市未來數天天氣預報     | Open-Meteo                        |
| 2 | get_exchange_rate  | 查詢兩種貨幣的即時匯率       | ExchangeRate-API (open.er-api.com) |
| 3 | calculator         | 安全地計算數學算式           | 本地（Python AST，不使用 eval）   |
| 4 | search_wikipedia   | 查詢維基百科條目摘要         | 中文維基百科 API                  |
| 5 | get_current_time   | 取得指定時區的目前日期與時間 | 本地（zoneinfo）                  |
"""
from __future__ import annotations

import ast
import math
import operator
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from .registry import FOREVER, Tool, ToolRegistry

HEADERS = {"User-Agent": "MMIP-HW-Agent/1.0 (educational use)"}
TIMEOUT = 15

# ---------------------------------------------------------------------------
# 1. 天氣
# ---------------------------------------------------------------------------
WEATHER_CODES = {
    0: "晴朗", 1: "大致晴朗", 2: "局部多雲", 3: "陰天",
    45: "有霧", 48: "霧淞",
    51: "毛毛雨（弱）", 53: "毛毛雨", 55: "毛毛雨（強）",
    56: "凍毛毛雨", 57: "凍毛毛雨（強）",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "凍雨", 67: "凍雨（強）",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "陣雨（弱）", 81: "陣雨", 82: "陣雨（強）",
    85: "陣雪", 86: "陣雪（強）",
    95: "雷雨", 96: "雷雨夾冰雹", 99: "強雷雨夾冰雹",
}


# Open-Meteo 的中文地名資料不完整（作業三測試時「基隆」「花蓮」查不到或對應到中國的同名小村落），
# 因此台灣 22 個縣市先換成英文名稱再查詢。
TW_CITY_EN = {"基隆": "Keelung", "台北": "Taipei", "新北": "New Taipei", "桃園": "Taoyuan", "新竹": "Hsinchu",
              "苗栗": "Miaoli", "台中": "Taichung", "彰化": "Changhua", "南投": "Nantou", "雲林": "Douliu",
              "嘉義": "Chiayi", "台南": "Tainan", "高雄": "Kaohsiung", "屏東": "Pingtung", "宜蘭": "Yilan",
              "花蓮": "Hualien", "台東": "Taitung", "澎湖": "Magong", "金門": "Jincheng", "馬祖": "Nangan",
              "連江": "Nangan"}
_RANK = {"PPLC": 0, "PPLA": 1, "PPLA2": 2, "PPLA3": 3, "PPLA4": 4}


def get_weather(city: str, days: int = 3) -> dict:
    """查詢城市未來 days 天（1~7）的天氣預報。"""
    days = max(1, min(int(days), 7))
    # 作業二測試時發現 Open-Meteo 的中文地名比對不穩：「台北」查不到、「台北市」才查得到，
    # 「台南」甚至對應到中國的同名地點。因此依序嘗試多種寫法，並在地名含「台/臺」或屬於台灣縣市時優先選台灣。
    base = city.strip().replace("臺", "台").removesuffix("市").removesuffix("縣")
    variants = ([TW_CITY_EN[base]] if base in TW_CITY_EN else []) + [
        city, city + "市", city.replace("臺", "台"), city.replace("臺", "台") + "市",
        city.replace("台", "臺"), city.replace("台", "臺") + "市"]
    prefer_tw = any(c in city for c in "台臺") or base in TW_CITY_EN
    loc = None
    for name in dict.fromkeys(v for v in variants if not v.endswith("市市")):
        results = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": name, "count": 5, "language": "zh"},
            headers=HEADERS, timeout=TIMEOUT,
        ).json().get("results") or []
        if prefer_tw:
            results = [r for r in results if r.get("country_code") == "TW"]
        if results:
            loc = results[0]
            break
    if loc is None:
        return {"error": f"找不到城市：{city}（可改用英文名稱，例如 Tokyo）"}
    warning = None
    if _RANK.get(loc.get("feature_code"), 9) > 4 and not loc.get("population"):
        warning = (f"只找到一個小地方：{loc.get('name')}（{loc.get('country', '')} {loc.get('admin1', '')}），"
                   "可能不是使用者要的城市；若不是，請改用英文名稱重新查詢")
    fc = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": loc["latitude"], "longitude": loc["longitude"],
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto", "forecast_days": days,
        },
        headers=HEADERS, timeout=TIMEOUT,
    ).json()
    d = fc["daily"]
    forecast = [
        {
            "date": d["time"][i],
            "weather": WEATHER_CODES.get(d["weather_code"][i], f"代碼 {d['weather_code'][i]}"),
            "temp_max_c": d["temperature_2m_max"][i],
            "temp_min_c": d["temperature_2m_min"][i],
            "rain_prob_pct": d["precipitation_probability_max"][i],
        }
        for i in range(len(d["time"]))
    ]
    for i, f in enumerate(forecast):     # 作業二測試時發現模型會把第一天誤當成「明天」，因此明確標示
        f["day"] = ["今天", "明天", "後天"][i] if i < 3 else f"{i} 天後"
    out = {"city": loc["name"], "country": loc.get("country"), "forecast": forecast}
    if loc["name"] != city:
        out["query"] = city
    if warning:
        out["warning"] = warning
    return out


# ---------------------------------------------------------------------------
# 2. 匯率
# ---------------------------------------------------------------------------
def get_exchange_rate(base: str, target: str) -> dict:
    """查詢 1 單位 base 貨幣可兌換多少 target 貨幣（ISO 4217 代碼，如 TWD、JPY、USD）。"""
    base, target = base.strip().upper(), target.strip().upper()
    data = requests.get(f"https://open.er-api.com/v6/latest/{base}", headers=HEADERS, timeout=TIMEOUT).json()
    if data.get("result") != "success":
        return {"error": f"不支援的貨幣代碼：{base}"}
    rate = data["rates"].get(target)
    if rate is None:
        return {"error": f"不支援的貨幣代碼：{target}"}
    return {"base": base, "target": target, "rate": rate,
            "meaning": f"1 {base} = {rate} {target}",
            "last_update": data.get("time_last_update_utc")}


# ---------------------------------------------------------------------------
# 3. 計算機（用 AST 白名單解析，避免 eval 的安全風險）
# ---------------------------------------------------------------------------
_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "round": round, "abs": abs, "floor": math.floor,
          "ceil": math.ceil, "log": math.log, "log10": math.log10, "exp": math.exp,
          "sin": math.sin, "cos": math.cos, "tan": math.tan, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("指數過大")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise ValueError(f"不支援的運算：{ast.dump(node)[:60]}")


def calculator(expression: str) -> dict:
    """計算數學算式，支援 + - * / // % **、括號與 sqrt/round/abs/log 等函數。"""
    expr = str(expression).replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expr)   # 只移除千分位逗號（30,000），保留函數參數的逗號
    result = _eval_node(ast.parse(expr, mode="eval"))
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return {"expression": expr, "result": result}


# ---------------------------------------------------------------------------
# 4. 維基百科
# ---------------------------------------------------------------------------
def search_wikipedia(query: str, lang: str = "zh", max_chars: int = 600) -> dict:
    """搜尋維基百科，回傳最相關條目的標題與摘要（繁體中文）。"""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    headers = {**HEADERS, "Accept-Language": "zh-TW"}
    s = requests.get(api, params={"action": "query", "list": "search", "srsearch": query,
                                  "format": "json", "srlimit": 3},
                     headers=headers, timeout=TIMEOUT).json()
    hits = s.get("query", {}).get("search", [])
    if not hits:
        return {"error": f"維基百科找不到：{query}"}
    title = hits[0]["title"]
    p = requests.get(api, params={"action": "query", "prop": "extracts", "exintro": 1,
                                  "explaintext": 1, "titles": title, "format": "json",
                                  "variant": "zh-tw", "redirects": 1},
                     headers=headers, timeout=TIMEOUT).json()
    page = next(iter(p["query"]["pages"].values()))
    extract = re.sub(r"\s+", " ", page.get("extract", "")).strip()
    return {"title": page.get("title", title),
            "summary": extract[:max_chars] + ("…" if len(extract) > max_chars else ""),
            "other_results": [h["title"] for h in hits[1:]]}


# ---------------------------------------------------------------------------
# 5. 目前時間
# ---------------------------------------------------------------------------
_WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def get_current_time(timezone: str = "Asia/Taipei") -> dict:
    """取得指定 IANA 時區（如 Asia/Taipei、Asia/Tokyo）的目前日期時間。"""
    now = datetime.now(ZoneInfo(timezone))
    return {"timezone": timezone, "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "date": now.strftime("%Y-%m-%d"), "weekday": _WEEKDAYS[now.weekday()],
            "year": now.year}


# ---------------------------------------------------------------------------
# 註冊
# ---------------------------------------------------------------------------
GENERAL_TOOLS = [
    Tool("get_weather", "查詢城市未來數天的天氣預報（天氣狀況、最高/最低溫、降雨機率）",
         {"city": "字串，必填，城市名稱（中英文皆可）",
          "days": "整數，選填，預報天數 1~7（第 1 天是今天，要查明天至少需要 2），預設 3"},
         get_weather, [{"city": "台南", "days": 3}], cache_ttl=30 * 60),
    Tool("get_exchange_rate", "查詢即時匯率：1 單位 base 貨幣可兌換多少 target 貨幣",
         {"base": "字串，必填，原幣別 ISO 代碼（如 TWD）", "target": "字串，必填，目標幣別 ISO 代碼（如 JPY）"},
         get_exchange_rate, [{"base": "TWD", "target": "USD"}], cache_ttl=60 * 60),
    Tool("calculator", "計算數學算式並回傳精確結果（任何數值計算都應使用此工具，不要心算）",
         {"expression": "字串，必填，數學算式，如 \"(3+5)*2\"、\"30000*0.2\""},
         calculator, [{"expression": "1200*0.85"}], cache_ttl=FOREVER),
    Tool("search_wikipedia", "搜尋中文維基百科，取得人物、地點、事件等條目的摘要",
         {"query": "字串，必填，搜尋關鍵字"},
         search_wikipedia, [{"query": "臺南市"}], cache_ttl=24 * 60 * 60),
    Tool("get_current_time", "取得指定時區目前的日期、時間與星期（計算年齡、天數時需要知道今天日期）",
         {"timezone": "字串，選填，IANA 時區名稱，預設 Asia/Taipei"},
         get_current_time, [{"timezone": "Asia/Taipei"}]),
]


# 快取存活時間（作業二進階才會啟用快取；作業一的 registry 沒有掛 cache，不受影響）
#   天氣 30 分鐘、匯率 1 小時、維基 1 天、計算機永久；get_current_time 不快取。


def general_registry() -> ToolRegistry:
    return ToolRegistry(GENERAL_TOOLS)
