"""引擎共享上海时区（Asia/Shanghai）时间切日、格式化、时长与数量文本解析原语。

单一真值源收口分散在各玩法域与引擎模块中的：
- `SHANGHAI_TZ`、自然日切日/整型日期码/小时键、次日零点计算；
- 面向卡片与事件日志的 `HH:MM` / `HH:MM:SS` / `YYYY/MM/DD HH:MM:SS` / 剩余时长格式化；
- 小时后半小时（`:30~:59`）对齐窗口（复用 `backend.engine.core.time_window`）；
- 中文与冒号格式时长解析、`物品名 xN` / `物品名: N` OCR 数量解析及实时时钟读取。
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
import re
from typing import Any

from backend.engine.core.time_window import (
    SECOND_HALF_HOUR_WINDOW_REASON,
    SHANGHAI_TZ,
    align_to_second_half_hour_ms,
    is_in_second_half_hour,
)
from backend.vision.ports import OcrLine


def live_now_ms(ctx: Any) -> int:
    """读取实时推进的平台时钟毫秒时间戳（避免被中间快照检查点的 `now_ms_override` 冻结）。"""
    ports = getattr(ctx, "ports", None)
    if ports is not None:
        return int(ports.clock.now_ms())
    return int(ctx.now_ms())


def format_shanghai_day(ts_ms: int) -> str:
    """将毫秒时间戳格式化为北京时间自然日 `YYYY-MM-DD`。"""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%Y-%m-%d")


def today_shanghai_str(now_ms: int) -> str:
    """`format_shanghai_day` 的语义别名，返回北京时间 `YYYY-MM-DD`。"""
    return format_shanghai_day(now_ms)


def format_shanghai_day_int(day_str: str) -> int:
    """将 `YYYY-MM-DD` 转为与冷却存储兼容的 `YYYYMMDD` 整型日期码。"""
    digits = "".join(ch for ch in str(day_str or "") if ch.isdigit())
    if len(digits) != 8:
        raise ValueError(f"Invalid Shanghai day string: {day_str!r}")
    return int(digits)


def normalize_shanghai_day_token(raw: Any) -> str | None:
    """将持久化日期标记（整型 `20261220` 或字符串 `'2026-12-20'` / `'20261220'`）统一归一化为 `'YYYY-MM-DD'`。"""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        s = str(raw)
        if len(s) == 8:
            return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
            return cleaned
        if len(cleaned) == 8 and cleaned.isdigit():
            return f"{cleaned[0:4]}-{cleaned[4:6]}-{cleaned[6:8]}"
    return None


def shanghai_hour_key(now_ms: int) -> int:
    """将毫秒时间戳转为北京时间小时整数键（如 `2026122713`）。"""
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    return int(dt.strftime("%Y%m%d%H"))


def next_shanghai_midnight_ms(now_ms: int, *, buffer_ms: int = 0) -> int:
    """计算下一个北京时间 00:00:00（可选叠加正/零毫秒缓冲 `buffer_ms`）的时间戳。"""
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    next_day = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int(next_day.timestamp() * 1000) + int(buffer_ms)


def format_shanghai_hhmm(ts_ms: int | None) -> str:
    """将毫秒时间戳格式化为北京时间 `HH:MM`（缺失或非正数返回 `'--'`）。"""
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M")


def format_shanghai_hhmmss(ts_ms: int | None) -> str:
    """将毫秒时间戳格式化为北京时间 `HH:MM:SS`（缺失或非正数返回 `'--'`）。"""
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def format_shanghai_md_hhmm(ts_ms: int | None) -> str:
    """将毫秒时间戳格式化为北京时间 `MM-DD HH:MM`（缺失或非正数返回 `'--'`）。"""
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%m-%d %H:%M")


def format_shanghai_datetime(ts_ms: int | None) -> str:
    """将毫秒时间戳格式化为北京时间 `YYYY/MM/DD HH:MM:SS`（缺失或非正数返回 `'--'`）。"""
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%Y/%m/%d %H:%M:%S")


def format_duration_hhmmss(remaining_s: int | None) -> str:
    """将正剩余秒数格式化为 `HH:MM:SS`（缺失或 `<= 0` 返回 `'--'`）。"""
    if remaining_s is None or remaining_s <= 0:
        return "--"
    hours, rem = divmod(int(remaining_s), 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def parse_hhmm_to_minutes(token: str, *, allow_24: bool = False) -> int | None:
    """解析 `HH:MM` 时刻字符串为自 00:00 起的分钟数；非法时返回 None。"""
    parts = str(token or "").strip().split(":")
    if len(parts) != 2:
        return None
    if not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    hour = int(parts[0])
    minute = int(parts[1])
    if allow_24 and hour == 24 and minute == 0:
        return 1440
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return hour * 60 + minute
    return None


def parse_duration_seconds_optional(text: str) -> int | None:
    """解析中文或冒号格式时长文本为秒数；未命中任何合法时长片段时返回 None（区分 `00:00` -> `0` 与不可读 -> `None`）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None

    # 优先匹配 HH:MM:SS（兼容全角冒号与实机 OCR 任一冒号丢为空格，如 `00:10 24` / `02 28:20`）
    hms_match = re.search(
        r"(?<!\d)(\d{1,2})(?:\s*[:：]\s*(\d{2})\s*[:：.\s]\s*|\s+(\d{2})\s*[:：]\s*)(\d{2})(?!\d)",
        cleaned,
    )
    if hms_match:
        g1 = int(hms_match.group(1))
        g2 = int(hms_match.group(2) if hms_match.group(2) is not None else hms_match.group(3))
        g3 = int(hms_match.group(4))
        if g2 < 60 and g3 < 60:
            return g1 * 3600 + g2 * 60 + g3

    mmss_match = re.search(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)", cleaned)
    if mmss_match:
        g1 = int(mmss_match.group(1))
        g2 = int(mmss_match.group(2))
        if g2 < 60:
            return g1 * 60 + g2

    total = 0
    matched_any = False
    for hr_m in re.finditer(r"(\d+)\s*(?:小时|时|h)", cleaned, flags=re.IGNORECASE):
        total += int(hr_m.group(1)) * 3600
        matched_any = True
    for min_m in re.finditer(r"(\d+)\s*(?:分钟|分|m(?!s))", cleaned, flags=re.IGNORECASE):
        total += int(min_m.group(1)) * 60
        matched_any = True
    for sec_m in re.finditer(r"(\d+)\s*(?:秒钟|秒|s)", cleaned, flags=re.IGNORECASE):
        total += int(sec_m.group(1))
        matched_any = True
    return total if matched_any else None


def parse_duration_seconds(text: str) -> int:
    """解析中文或冒号格式时长文本为秒数（不可读时回退 0）。"""
    parsed = parse_duration_seconds_optional(text)
    return parsed if parsed is not None else 0


def parse_named_counts(lines: Sequence[OcrLine]) -> dict[str, int]:
    """从 `物品名: 数量`、`物品名 x3` 或 `物品名 14/50` 风格 OCR 行中解析物品数量映射。"""
    result: dict[str, int] = {}
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        mul_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s*[xX×]\s*(\d+)$", txt)
        if mul_m:
            name = mul_m.group(1).strip()
            result[name] = result.get(name, 0) + int(mul_m.group(2))
            continue
        kv_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s*[:：]\s*(\d+)(?:\s*/\s*\d+)?$", txt)
        if kv_m:
            name = kv_m.group(1).strip()
            if name not in ("库存", "空地", "成熟", "需要"):
                result[name] = int(kv_m.group(2))
                continue
        sp_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s+(\d+)\s*/\s*\d+$", txt)
        if sp_m:
            name = sp_m.group(1).strip()
            if name not in ("库存", "需要"):
                result[name] = int(sp_m.group(2))
                continue
    return result


__all__ = [
    "SECOND_HALF_HOUR_WINDOW_REASON",
    "SHANGHAI_TZ",
    "align_to_second_half_hour_ms",
    "format_duration_hhmmss",
    "format_shanghai_datetime",
    "format_shanghai_day",
    "format_shanghai_day_int",
    "format_shanghai_hhmm",
    "format_shanghai_hhmmss",
    "format_shanghai_md_hhmm",
    "is_in_second_half_hour",
    "live_now_ms",
    "next_shanghai_midnight_ms",
    "normalize_shanghai_day_token",
    "parse_duration_seconds",
    "parse_duration_seconds_optional",
    "parse_hhmm_to_minutes",
    "parse_named_counts",
    "shanghai_hour_key",
    "today_shanghai_str",
]
