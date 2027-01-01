"""挑战域（竞技场与跨服积分赛）共享挑战券、个人排名、按钮像素与留票配置解析原语（Spec #356 / #369）。

单一真源收敛：
- `parse_challenge_tickets`：统一解析 `cur/cap` 挑战券比例（支持竞技场超上限溢出票与积分赛严格上限校验）；
- `parse_self_rank`：统一解析底部个人栏「我的排名: N」；
- `count_hsv_red_pixels`：统一裁剪参考坐标系按钮 ROI 并按调用方阈值统计激活红色像素；
- `read_battle_keep_tickets`：统一读取 `battle.<sub_key>.keepTickets` 非负整数配置。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from backend.vision.calibration import crop_ref

TICKET_RATIO_RE = re.compile(r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?!\d)")
SELF_RANK_RE = re.compile(r"我的排名\s*[:：]?\s*(\d+)")


def parse_challenge_tickets(
    text: str,
    *,
    allow_overflow: bool = False,
    max_cap: int = 50,
    max_cur: int = 99,
) -> tuple[int, int] | None:
    """解析挑战券比例（如 `1/10`、`0/10`；`allow_overflow=True` 时支持 `12/10` 溢出票）。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    for match in TICKET_RATIO_RE.finditer(cleaned):
        cur, cap = int(match.group(1)), int(match.group(2))
        upper_cur = max_cur if allow_overflow else cap
        if 1 <= cap <= max_cap and 0 <= cur <= upper_cur:
            return cur, cap
    return None


def parse_self_rank(text: str) -> str | None:
    """解析底部个人栏「我的排名: N」数字字符串。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    match = SELF_RANK_RE.search(cleaned)
    return match.group(1) if match else None


def count_hsv_red_pixels(
    frame_bgr: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    h_low_max: int = 12,
    h_high_min: int = 168,
    s_min: int = 80,
    v_min: int = 80,
) -> int:
    """裁剪参考坐标系 ROI 并统计 HSV 激活红色像素数量（空帧/无效裁剪返回 0）。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return 0
    crop = crop_ref(frame_bgr, *roi)
    if crop is None or crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    red = ((h <= h_low_max) | (h >= h_high_min)) & (s >= s_min) & (v >= v_min)
    return int(np.sum(red))


def read_battle_keep_tickets(cfg_source: Any, sub_key: str) -> int:
    """读取 `battle.<sub_key>.keepTickets`（非负整数，非法/布尔/缺省返回 0）。"""
    if hasattr(cfg_source, "get_config_slice"):
        sub_cfg = cfg_source.get_config_slice("battle", sub_key)
    elif isinstance(cfg_source, Mapping):
        battle_cfg = cfg_source.get("battle")
        sub_cfg = battle_cfg.get(sub_key) if isinstance(battle_cfg, Mapping) else None
    else:
        sub_cfg = None
    if not isinstance(sub_cfg, Mapping):
        return 0
    raw = sub_cfg.get("keepTickets", 0)
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


__all__ = [
    "SELF_RANK_RE",
    "TICKET_RATIO_RE",
    "count_hsv_red_pixels",
    "parse_challenge_tickets",
    "parse_self_rank",
    "read_battle_keep_tickets",
]
