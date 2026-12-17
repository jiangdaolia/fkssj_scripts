"""世界舰队 OCR 污噪宽容清洗与兜底解析（Issue #104，纯函数）。

覆盖 Apple Vision 在 `选择舰队` 弹窗 / 世界顶栏上的实录污噪（见 `tests/fixtures/world_radar_probe_ocr_transcripts.json`）：
- 战力：小数点误识为逗号（`234,10万`）、尾部图标字符（`150.16万®`）、前置拳头图标误识为 `12` / `(2`
  并与同行状态粘连（`12150.16万9空闲中`）；
- 汽油：顶栏粗读（`30.38万`）；弹窗底部精确 `余额/耗量` 的斜杠丢失（`309759500`）或误识为 `1`（`3058691500`）。

已知限制：`万` 计战力整数部分按至多 3 位解析（实机战力 `< 1000万`；前置图标噪声据此剥离）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

PETROL_PER_FLEET: int = 500
DEFAULT_MAX_FLEETS: int = 3

_FULLWIDTH = str.maketrans("０１２３４５６７８９，．／：", "0123456789,./:")
_POWER_UNIT_RE = re.compile(r"(?<!\d)(\d+)(?:[.,](\d{1,2}))?\s*(万|亿)")
_PLAIN_INT_RE = re.compile(r"(?<![\d:.,])(\d{1,3}(?:,\d{3})+|\d{4,})(?![\d:])")
_COARSE_WAN_RE = re.compile(r"(\d+)(?:[.,](\d+))?\s*万")
_UNIT_SCALE: dict[str, int] = {"万": 10_000, "亿": 100_000_000}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "").translate(_FULLWIDTH))


def _scaled(int_part: str, frac_part: str | None, scale: int) -> int | None:
    try:
        value = Decimal(f"{int_part}.{frac_part or '0'}") * scale
    except InvalidOperation:
        return None
    return int(value.to_integral_value())


def parse_fleet_power(text: str) -> int | None:
    """解析战力文本为整数（`150.16万` → 1501600）；无可信数值时返回 None。"""
    norm = _normalize(text)
    if not norm:
        return None
    match = _POWER_UNIT_RE.search(norm)
    if match is not None:
        int_part, frac_part, unit = match.group(1), match.group(2), match.group(3)
        if unit == "万" and frac_part is None and len(int_part) in (6, 7) and int_part.startswith("12"):
            # 前置拳头图标误识为 `12` 且丢失两位小数点（如 `1232745万` -> `327.45万`、`125289万` -> `52.89万`）
            stripped = int_part[2:]
            int_part, frac_part = stripped[:-2], stripped[-2:]
        elif unit == "万" and frac_part is None and len(int_part) == 5:
            # 局部裁切仅丢失小数点（游戏以 `万` 计单舰队恒保留两位小数，如 `32745万` -> `327.45万`）
            int_part, frac_part = int_part[:-2], int_part[-2:]
        elif unit == "万" and len(int_part) in (4, 5) and int_part.startswith("12"):
            int_part = int_part[2:]
        elif len(int_part) > 3:
            int_part = int_part[-3:]
        return _scaled(int_part, frac_part, _UNIT_SCALE[unit])
    plain = _PLAIN_INT_RE.search(norm)
    if plain is not None:
        return int(plain.group(1).replace(",", ""))
    return None


def format_power_text(power: int | None) -> str:
    """把整数战力格式化为游戏内展示口径（`1501600` → `150.16万`）；未知返回空串。"""
    if power is None:
        return ""
    if power >= 10_000:
        return f"{Decimal(power) / 10_000:.2f}万"
    return str(power)


def parse_coarse_gasoline(text: str) -> int | None:
    """解析世界顶栏粗粒度汽油（`30.38万` → 303800，`9664` → 9664）；无数值返回 None。"""
    norm = _normalize(text)
    if not norm:
        return None
    match = _COARSE_WAN_RE.search(norm)
    if match is not None:
        return _scaled(match.group(1), match.group(2), 10_000)
    plain = _PLAIN_INT_RE.search(norm)
    if plain is not None:
        return int(plain.group(1).replace(",", ""))
    small = re.search(r"\d+", norm)
    return int(small.group(0)) if small is not None else None


@dataclass(frozen=True)
class GasolineReading:
    """`选择舰队` 弹窗底部精确汽油读数：当前余额与本次出征耗量。"""

    balance: int
    cost: int
    raw_text: str = ""
    slash_recovered: bool = False

    @property
    def affordable(self) -> bool:
        return self.cost > 0 and self.balance >= self.cost


def _within_hint(balance: int, hint: int | None) -> bool:
    if hint is None:
        return True
    tolerance = max(5_000, int(hint * 0.05))
    return abs(balance - int(hint)) <= tolerance


def parse_gasoline_ratio(
    text: str,
    *,
    balance_hint: int | None = None,
    expected_cost: int | None = None,
    petrol_per_fleet: int = PETROL_PER_FLEET,
    max_fleets: int = DEFAULT_MAX_FLEETS,
) -> GasolineReading | None:
    """解析 `余额/耗量`；斜杠丢失或误识为 `1` 时以粗读量级先验 `balance_hint` 唯一消歧，无法消歧一律返回 None。

    斜杠缺失时候选耗量限定为 `petrol_per_fleet × k`（k ∈ [1, max_fleets]）。若同一文本对应多个耗量
    （如 `3058691500` = `305869/500` 或 `305869/1500`），候选含 `expected_cost` 时取之，否则按最大耗量保守取值。
    """
    norm = _normalize(text)
    if not norm:
        return None
    if "/" in norm:
        left, _, right = norm.partition("/")
        left_digits = re.sub(r"\D", "", left)
        right_digits = re.sub(r"\D", "", right)
        if not left_digits or not right_digits:
            return None
        balance, cost = int(left_digits), int(right_digits)
        if cost <= 0 or not _within_hint(balance, balance_hint):
            return None
        return GasolineReading(balance=balance, cost=cost, raw_text=str(text))

    digits = re.sub(r"\D", "", norm)
    if not digits or balance_hint is None:
        return None
    candidates: set[tuple[int, int]] = set()
    for k in range(1, max(1, int(max_fleets)) + 1):
        cost = int(petrol_per_fleet) * k
        suffix = str(cost)
        if not digits.endswith(suffix) or len(digits) <= len(suffix):
            continue
        rest = digits[: -len(suffix)]
        options = [rest]
        if rest.endswith("1") and len(rest) > 1:
            options.append(rest[:-1])  # 斜杠误识为 `1`
        for option in options:
            balance = int(option)
            if _within_hint(balance, balance_hint):
                candidates.add((balance, cost))
    if not candidates:
        return None
    if expected_cost is not None:
        matching = sorted(c for c in candidates if c[1] == int(expected_cost))
        if matching:
            balance, cost = matching[0]
            return GasolineReading(balance=balance, cost=cost, raw_text=str(text), slash_recovered=True)
    balance, cost = max(candidates, key=lambda c: (c[1], -abs(c[0] - int(balance_hint))))
    return GasolineReading(balance=balance, cost=cost, raw_text=str(text), slash_recovered=True)


__all__ = [
    "DEFAULT_MAX_FLEETS",
    "PETROL_PER_FLEET",
    "GasolineReading",
    "format_power_text",
    "parse_coarse_gasoline",
    "parse_fleet_power",
    "parse_gasoline_ratio",
]
