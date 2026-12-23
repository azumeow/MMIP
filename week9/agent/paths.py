"""專案路徑：工具收到的相對路徑一律以專案根目錄為基準，回傳給 LLM 的路徑也用相對路徑（較短、好讀）。"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hw2"
DATA_DIR = PROJECT_ROOT / "data" / "hw2"
MODEL_DIR = Path("/root/models")
FONT_PATH = PROJECT_ROOT / "assets" / "fonts" / "NotoSansCJKtc-Regular.otf"


def resolve(path: str | Path) -> Path:
    p = Path(str(path).strip())
    return p if p.is_absolute() else PROJECT_ROOT / p


def rel(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)
