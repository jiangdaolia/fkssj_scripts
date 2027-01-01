"""挑战域共享视觉解析与配置原语契约测试（竞技场与积分赛单一实现收口，#369）。"""

from __future__ import annotations

import numpy as np

from backend.engine.modules.battle._challenge_vision import (
    count_hsv_red_pixels,
    parse_challenge_tickets,
    parse_self_rank,
    read_battle_keep_tickets,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W


def test_parse_challenge_tickets_supports_strict_and_overflow_modes() -> None:
    assert parse_challenge_tickets("1/10") == (1, 10)
    assert parse_challenge_tickets("0 / 10") == (0, 10)
    assert parse_challenge_tickets("10/10") == (10, 10)
    assert parse_challenge_tickets("12/10", allow_overflow=False) is None
    assert parse_challenge_tickets("12/10", allow_overflow=True) == (12, 10)
    assert parse_challenge_tickets("累积收益 500/2000") is None
    assert parse_challenge_tickets("") is None


def test_parse_self_rank_handles_colons_commas_and_missing() -> None:
    assert parse_self_rank("我的排名: 58") == "58"
    assert parse_self_rank("我的排名：1,234 积分 900") == "1234"
    assert parse_self_rank("我的排名 10") == "10"
    assert parse_self_rank("未上榜") is None
    assert parse_self_rank("") is None


def test_count_hsv_red_pixels_and_keep_tickets_reader() -> None:
    frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    # BGR 纯红 (0, 0, 230) -> HSV H=0, S=255, V=230
    frame[400:450, 650:750] = (0, 0, 230)
    assert count_hsv_red_pixels(frame, (650, 400, 750, 450)) == 50 * 100
    assert count_hsv_red_pixels(None, (650, 400, 750, 450)) == 0

    cfg = {"battle": {"arena": {"keepTickets": 3}, "league": {"keepTickets": "2"}}}
    assert read_battle_keep_tickets(cfg, "arena") == 3
    assert read_battle_keep_tickets(cfg, "league") == 2
    assert read_battle_keep_tickets({"battle": {"arena": {"keepTickets": True}}}, "arena") == 0
    assert read_battle_keep_tickets({}, "arena") == 0
