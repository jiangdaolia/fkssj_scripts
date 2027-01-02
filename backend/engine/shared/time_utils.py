"""引擎共享上海时区（Asia/Shanghai）时间切日、格式化、时长与数量文本解析原语。

单一真值源收口分散在各玩法域与引擎模块中的：
- `SHANGHAI_TZ`、自然日切日/整型日期码/小时键、次日零点计算；
- 面向卡片与事件日志的 `HH:MM` / `HH:MM:SS` / `YYYY/MM/DD HH:MM:SS` / 剩余时长格式化；
- 小时后半小时（`:30~:59`）对齐窗口（复用 `backend.engine.core.time_window`）；
- 中文与冒号格式时长解析、`物品名 xN` / `物品名: N` OCR 数量解析及实时时钟读取。
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
import random
import re
from typing import Any

from backend.engine.core.time_window import (
    SECOND_HALF_HOUR_WINDOW_REASON,
    SHANGHAI_TZ,
    align_to_second_half_hour_ms,
    format_shanghai_datetime as _core_format_shanghai_datetime,
    format_shanghai_day,
    format_shanghai_hhmmss,
    is_in_second_half_hour,
    is_within_hosting_window,
    next_hosting_window_open_ms,
    next_shanghai_midnight_ms,
    parse_hhmm_to_minutes,
)
from backend.vision.ports import OcrLine


def live_now_ms(ctx: Any) -> int:
    """读取实时推进的平台时钟毫秒时间戳（避免被中间快照检查点的 `now_ms_override` 冻结）。"""
    ports = getattr(ctx, "ports", None)
    if ports is not None:
        return int(ports.clock.now_ms())
    return int(ctx.now_ms())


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


def sample_jittered_cooldown_ms(
    rng_or_ctx: Any,
    base_ms: int,
    *,
    jitter_ratio: float = 0.20,
) -> int:
    """按 `base_ms * [1 - jitter_ratio, 1 + jitter_ratio]` 均匀采样抖动冷却毫秒数。"""
    base_i = max(0, int(base_ms))
    ratio = max(0.0, float(jitter_ratio))
    if ratio == 0.0:
        return base_i
    rng = getattr(rng_or_ctx, "rng", rng_or_ctx)
    if rng is None or not callable(getattr(rng, "uniform", None)):
        rng = random
    factor = float(rng.uniform(1.0 - ratio, 1.0 + ratio))
    return int(round(base_i * factor))


def sample_positive_jitter_wake_ms(
    base_ms: int,
    rng_or_ctx: Any = None,
    *,
    min_jitter_ms: int = 0,
    max_jitter_ms: int = 0,
) -> int:
    """在 `base_ms` 之后叠加严格非负 `[min_jitter_ms, max_jitter_ms]` 随机正向抖动唤醒时刻。"""
    base_i = int(base_ms)
    lo = max(0, int(min_jitter_ms))
    hi = max(lo, int(max_jitter_ms))
    if hi == lo:
        return base_i + lo
    rng = getattr(rng_or_ctx, "rng", rng_or_ctx)
    if rng is None or not callable(getattr(rng, "uniform", None)):
        rng = random
    raw = float(rng.uniform(float(lo), float(hi)))
    jitter_ms = max(lo, min(hi, int(round(raw))))
    return base_i + jitter_ms


def format_shanghai_hhmm(ts_ms: int | None) -> str:
    """将毫秒时间戳格式化为北京时间 `HH:MM`（缺失或非正数返回 `'--'`）。"""
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M")


def format_shanghai_md_hhmm(ts_ms: int | None) -> str:
    """将毫秒时间戳格式化为北京时间 `MM-DD HH:MM`（缺失或非正数返回 `'--'`）。"""
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%m-%d %H:%M")


def format_shanghai_datetime(ts_ms: int | None) -> str:
    """将毫秒时间戳格式化为北京时间 `YYYY/MM/DD HH:MM:SS`（缺失或非正数返回 `'--'`）。"""
    return _core_format_shanghai_datetime(ts_ms, zero_text="--")


def format_duration_hhmmss(remaining_s: int | None) -> str:
    """将正剩余秒数格式化为 `HH:MM:SS`（缺失或 `<= 0` 返回 `'--'`）。"""
    if remaining_s is None or remaining_s <= 0:
        return "--"
    hours, rem = divmod(int(remaining_s), 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


_OCR_LETTER_TO_DIGIT = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "Q": "0",
        "D": "0",
        "l": "1",
        "I": "1",
        "|": "1",
        "S": "5",
        "s": "5",
        "B": "8",
    }
)

_HMS_COLON_RE = re.compile(
    r"(?<!\d)(\d{1,3})(?:\s*[:：]\s*(\d{2})\s*[:：.\s]\s*|\s+(\d{2})\s*[:：]\s*)(\d{2})(?!\d)"
)
_HMS_DOT_RE = re.compile(
    r"(?<!\d)(\d{1,3})(?:\s*[:：.]\s*(\d{2})\s*[:：.\s]\s*|\s+(\d{2})\s*[:：.]\s*)(\d{2})(?!\d)"
)
_HMS_OCR_RE = re.compile(
    r"(?<![0-9A-Za-z])([0-9OoQDlI|SsB]{1,3})"
    r"(?:\s*[:：.]\s*([0-9OoQDlI|SsB]{2})\s*[:：.\s]\s*|\s+([0-9OoQDlI|SsB]{2})\s*[:：.]\s*)"
    r"([0-9OoQDlI|SsB]{2})(?![0-9A-Za-z])"
)
_MMSS_COLON_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)")
_MMSS_OCR_RE = re.compile(
    r"(?<![0-9A-Za-z])([0-9OoQDlI|SsB]{1,2})\s*[:：.]\s*([0-9OoQDlI|SsB]{2})(?![0-9A-Za-z])"
)


def parse_duration_seconds_detail(
    text: str | None,
    *,
    allow_days: bool = False,
    allow_mmss: bool = True,
    allow_cn_units: bool = True,
    allow_en_units: bool = True,
    allow_dot_sep: bool = False,
    allow_ocr_letter_digits: bool = False,
    max_hours: int | None = None,
) -> tuple[int | None, bool]:
    """统一解析倒计时/时长文本，返回 `(秒数或 None, 是否包含秒级精度)`。

    - 支持 `HH:MM:SS`（含全角冒号、OCR 丢冒号空格、可选 `.` 误读及 `O/l/I/S/B` 字母容错）；
    - 支持 `MM:SS` 与中文/英文单位（`天`、`小时/时/h`、`分钟/分/m`、`秒钟/秒/s`）；
    - 当仅含天/小时/分钟不含秒时返回 `has_seconds=False`，供排程侧按需补足截断误差。
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return None, True

    hms_pattern = (
        _HMS_OCR_RE
        if allow_ocr_letter_digits
        else (_HMS_DOT_RE if allow_dot_sep else _HMS_COLON_RE)
    )
    hms_match = hms_pattern.search(cleaned)
    if hms_match is not None:
        raw_h = hms_match.group(1)
        raw_m = hms_match.group(2) if hms_match.group(2) is not None else hms_match.group(3)
        raw_s = hms_match.group(4)
        if allow_ocr_letter_digits:
            raw_h = raw_h.translate(_OCR_LETTER_TO_DIGIT)
            raw_m = raw_m.translate(_OCR_LETTER_TO_DIGIT)
            raw_s = raw_s.translate(_OCR_LETTER_TO_DIGIT)
        g1, g2, g3 = int(raw_h), int(raw_m), int(raw_s)
        if g2 < 60 and g3 < 60 and (max_hours is None or g1 <= int(max_hours)):
            return g1 * 3600 + g2 * 60 + g3, True
        return None, True

    if allow_mmss:
        mmss_pattern = _MMSS_OCR_RE if allow_ocr_letter_digits else _MMSS_COLON_RE
        mmss_match = mmss_pattern.search(cleaned)
        if mmss_match is not None:
            raw_m = mmss_match.group(1)
            raw_s = mmss_match.group(2)
            if allow_ocr_letter_digits:
                raw_m = raw_m.translate(_OCR_LETTER_TO_DIGIT)
                raw_s = raw_s.translate(_OCR_LETTER_TO_DIGIT)
            g1, g2 = int(raw_m), int(raw_s)
            if g2 < 60:
                return g1 * 60 + g2, True

    if allow_cn_units or allow_en_units:
        total = 0
        matched_any = False
        has_seconds = False
        if allow_days:
            day_pat = r"(\d+)\s*(?:天|d)" if allow_en_units else r"(\d+)\s*天"
            for day_m in re.finditer(day_pat, cleaned, flags=re.IGNORECASE):
                total += int(day_m.group(1)) * 86400
                matched_any = True
        hr_pat = r"(\d+)\s*(?:小时|小時|时|時|h)" if allow_en_units else r"(\d+)\s*(?:小时|小時|时|時)"
        for hr_m in re.finditer(hr_pat, cleaned, flags=re.IGNORECASE):
            total += int(hr_m.group(1)) * 3600
            matched_any = True
        min_pat = r"(\d+)\s*(?:分钟|分鐘|分|m(?!s))" if allow_en_units else r"(\d+)\s*(?:分钟|分鐘|分)"
        for min_m in re.finditer(min_pat, cleaned, flags=re.IGNORECASE):
            total += int(min_m.group(1)) * 60
            matched_any = True
        sec_pat = r"(\d+)\s*(?:秒钟|秒|s)" if allow_en_units else r"(\d+)\s*(?:秒钟|秒)"
        for sec_m in re.finditer(sec_pat, cleaned, flags=re.IGNORECASE):
            total += int(sec_m.group(1))
            matched_any = True
            has_seconds = True
        if matched_any:
            return total, has_seconds

    return None, True


def parse_duration_seconds_optional(text: str) -> int | None:
    """解析中文或冒号格式时长文本为秒数；未命中任何合法时长片段时返回 None（区分 `00:00` -> `0` 与不可读 -> `None`）。"""
    parsed, _ = parse_duration_seconds_detail(text)
    return parsed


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
    "is_within_hosting_window",
    "live_now_ms",
    "next_hosting_window_open_ms",
    "next_shanghai_midnight_ms",
    "normalize_shanghai_day_token",
    "parse_duration_seconds",
    "parse_duration_seconds_detail",
    "parse_duration_seconds_optional",
    "parse_hhmm_to_minutes",
    "parse_named_counts",
    "sample_jittered_cooldown_ms",
    "sample_positive_jitter_wake_ms",
    "shanghai_hour_key",
    "today_shanghai_str",
]
