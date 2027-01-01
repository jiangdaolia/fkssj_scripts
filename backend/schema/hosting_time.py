"""托管时间窗 1440 位分钟级掩码归一化与时间/有限数值边界校验原语。"""

from __future__ import annotations

import math
import re
from typing import Any

from backend.schema.errors import ConfigValidationError

_HOSTING_SEG_RE = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")
_HHMM_RE = re.compile(r"^(\d{2}):(\d{2})$")


def is_finite_number(val: Any) -> bool:
    """判断值是否为非布尔有限数值。"""
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def parse_hhmm(val: Any, *, allow_24: bool) -> int:
    """解析 HH:mm 时间字符串为当日分钟序号，非法格式或越界抛出 ConfigValidationError。"""
    if not isinstance(val, str):
        raise ConfigValidationError(f"时间格式必须为 HH:mm 字符串: {val!r}")
    m = _HHMM_RE.fullmatch(val)
    if not m:
        raise ConfigValidationError(f"时间格式必须为 HH:mm: {val!r}")
    hh, mm = int(m.group(1)), int(m.group(2))
    if allow_24 and hh == 24 and mm == 0:
        return 1440
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ConfigValidationError(f"时间数值越界: {val!r}")
    return hh * 60 + mm


def normalize_and_validate_hosting_time(raw: Any) -> str:
    """使用 1440 位分钟级掩码校验并归一化 basic.hostingTime（首尾 00:00 相接自动合并、全天归一为空串、0 分钟全空硬拦截）。"""
    if not isinstance(raw, str):
        raise ConfigValidationError("basic.hostingTime 必须为字符串")
    if raw == "":
        return ""
    trimmed = raw.strip()
    if not trimmed:
        raise ConfigValidationError("托管时间窗格式无效（全天请传空字符串）")

    segments = [seg.strip() for seg in trimmed.split(",")]
    if any(not seg for seg in segments):
        raise ConfigValidationError("basic.hostingTime 包含空时间段")

    mask = [False] * 1440
    for seg in segments:
        m = _HOSTING_SEG_RE.fullmatch(seg)
        if not m:
            raise ConfigValidationError(f"托管时间段格式必须为 HH:mm-HH:mm: {seg}")
        sh, sm, eh, em = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if not (0 <= sh <= 23 and 0 <= sm <= 59):
            raise ConfigValidationError(f"托管时间段起点越界: {seg}")
        if not ((0 <= eh <= 23 and 0 <= em <= 59) or (eh == 24 and em == 0)):
            raise ConfigValidationError(f"托管时间段终点越界: {seg}")
        s_min = sh * 60 + sm
        e_min = eh * 60 + em
        if s_min == e_min or (s_min == 0 and e_min == 0):
            raise ConfigValidationError(f"托管时间段起止不可相等: {seg}")
        if s_min < e_min:
            for idx in range(s_min, e_min):
                mask[idx] = True
        else:
            for idx in range(s_min, 1440):
                mask[idx] = True
            for idx in range(0, e_min):
                mask[idx] = True

    active_minutes = sum(1 for bit in mask if bit)
    if active_minutes <= 0:
        raise ConfigValidationError("托管时间窗至少需保留 1 分钟活跃时段，禁止保存 0 分钟空掩码")
    if active_minutes == 1440:
        return ""

    ranges: list[list[int]] = []
    i = 0
    while i < 1440:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < 1440 and mask[i]:
            i += 1
        ranges.append([start, i])

    if len(ranges) >= 2 and ranges[0][0] == 0 and ranges[-1][1] == 1440:
        head = ranges.pop(0)
        ranges[-1][1] = head[1]

    def fmt_min(total: int) -> str:
        return f"{total // 60:02d}:{total % 60:02d}"

    return ",".join(f"{fmt_min(s)}-{fmt_min(e)}" for s, e in ranges)


__all__ = [
    "is_finite_number",
    "normalize_and_validate_hosting_time",
    "parse_hhmm",
]
