"""共享时间窗口对齐与独占时间窗判定工具（Asia/Shanghai）。

统一收口：
- 避开每小时整点（`:00~:29`）万吨货轮抢船与高优刷新高峰，
  将外海漂浮物打捞、激励广告等耗时/非高优任务对齐至每小时后半小时（`:30~:59`）执行；
- 联盟城战每日固定独占时间窗（北京时间 19:58–21:00）纯时间与配置判据，
  供调度内核与城战模块单向复用，避免内核反向导入业务模块。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
SECOND_HALF_HOUR_WINDOW_REASON: str = "second_half_hour_window"

# 联盟城战开放时间窗（北京时间 19:58–21:00 准时结束，避免耽误 21:00 整点抢货轮）
CITY_WAR_WINDOW_START_MIN: int = 19 * 60 + 58
CITY_WAR_WINDOW_END_MIN: int = 21 * 60


def format_shanghai_day(ts_ms: int) -> str:
    """将毫秒时间戳格式化为北京时间自然日 `YYYY-MM-DD`。"""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%Y-%m-%d")


def format_shanghai_hhmmss(
    ts_ms: int | None,
    *,
    zero_text: str | None = "--",
) -> str:
    """将毫秒时间戳格式化为北京时间 `HH:MM:SS`。

    当 `ts_ms` 为 `None` 或（`zero_text` 非 `None` 时）`<= 0` 返回 `zero_text`（默认 `'--'`）；
    若显式传入 `zero_text=None`，非 `None` 时间戳按原始 epoch 格式化。
    """
    if ts_ms is None:
        return "--" if zero_text is None else zero_text
    if zero_text is not None and ts_ms <= 0:
        return zero_text
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def align_to_second_half_hour_ms(ts_ms: int) -> int:
    """将时间戳对齐至 Asia/Shanghai 小时后半小时（:30~:59）；落在前半小时（:00~:29）则顺延至本小时 :30:00，避开整点万吨抢船。"""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    if dt.minute >= 30:
        return int(ts_ms)
    aligned = dt.replace(minute=30, second=0, microsecond=0)
    return int(aligned.timestamp() * 1000)


def is_in_second_half_hour(ts_ms: int) -> bool:
    """判断时间戳是否处于 Asia/Shanghai 小时后半小时（:30~:59）。"""
    return align_to_second_half_hour_ms(ts_ms) <= int(ts_ms)


def resolve_enabled_city_war_fleet_indices(
    city_war_cfg: Mapping[str, Any] | None,
) -> tuple[int, ...]:
    """解析 `world.cityWar.fleets.{0,1,2}.enabled` 启用的舰队槽位索引（升序）。"""
    if not isinstance(city_war_cfg, Mapping):
        return ()
    raw_fleets = city_war_cfg.get("fleets")
    if not isinstance(raw_fleets, Sequence) or isinstance(raw_fleets, (str, bytes)):
        return ()
    indices: list[int] = []
    for idx, item in enumerate(raw_fleets[:3]):
        if isinstance(item, Mapping) and bool(item.get("enabled", False)):
            indices.append(idx)
    return tuple(indices)


def is_within_city_war_window(now_ms: int) -> bool:
    """判断当前北京时间是否处于城战活跃时间窗（19:58:00–20:59:59，21:00 准时结束）。"""
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    minute_of_day = dt.hour * 60 + dt.minute
    return CITY_WAR_WINDOW_START_MIN <= minute_of_day < CITY_WAR_WINDOW_END_MIN


def is_city_war_exclusive_active(
    desired_config: Mapping[str, Any] | None, now_ms: int
) -> bool:
    """城战独占期判据：已开启城战（含在线宝箱或任一舰队）且当前处于城战活跃时间窗（19:58–21:00）。

    城战期间其他一切日常/采集/生产/联盟情报任务全部暂停，21:00:00 准时释放独占权。
    """
    if not isinstance(desired_config, Mapping) or not is_within_city_war_window(now_ms):
        return False
    world = desired_config.get("world")
    cw = world.get("cityWar") if isinstance(world, Mapping) else None
    if not isinstance(cw, Mapping) or not bool(cw.get("enabled", False)):
        return False
    return bool(cw.get("online", False)) or bool(
        resolve_enabled_city_war_fleet_indices(cw)
    )


def current_city_war_window_end_ms(now_ms: int) -> int:
    """返回当前城战独占窗口结束并恢复常态任务的时刻（当日北京时间 21:00:00）。"""
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    end_min = CITY_WAR_WINDOW_END_MIN
    target = dt.replace(
        hour=end_min // 60, minute=end_min % 60, second=0, microsecond=0
    )
    if target <= dt:
        target = target + timedelta(days=1)
    return int(target.timestamp() * 1000)


__all__ = [
    "CITY_WAR_WINDOW_END_MIN",
    "CITY_WAR_WINDOW_START_MIN",
    "SECOND_HALF_HOUR_WINDOW_REASON",
    "SHANGHAI_TZ",
    "align_to_second_half_hour_ms",
    "current_city_war_window_end_ms",
    "format_shanghai_day",
    "format_shanghai_hhmmss",
    "is_city_war_exclusive_active",
    "is_in_second_half_hour",
    "is_within_city_war_window",
    "resolve_enabled_city_war_fleet_indices",
]
