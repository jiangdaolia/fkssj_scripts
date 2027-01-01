"""城战（`cityWar.core`）纯调度与等待时长决策逻辑（无 I/O、无副作用）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from backend.engine.core.time_window import SHANGHAI_TZ
from backend.engine.modules.city_war.vision import (
    CityWarFleetSlot,
    CityWarFleetState,
    CityWarShortcut,
)

# 联盟城战开放时间窗（北京时间 19:58–21:00 准时结束，避免耽误 21:00 整点抢货轮）
CITY_WAR_WINDOW_START_MIN: int = 19 * 60 + 58
CITY_WAR_WINDOW_END_MIN: int = 21 * 60

# 城战开战热身宽限与定时唤醒时间点
CITY_WAR_PRE_OPEN_GRACE_END_MIN: int = 20 * 60 + 2
CITY_WAR_WAKE_HOUR: int = 19
CITY_WAR_WAKE_MINUTE: int = 59
CITY_WAR_WAKE_SECOND: int = 30

# 城战前大世界舰队满血维修窗口（北京时间 19:45:00–19:57:59，每日一次）
CITY_WAR_PREWAR_REPAIR_START_MIN: int = 19 * 60 + 45
CITY_WAR_PREWAR_REPAIR_END_MIN: int = 19 * 60 + 58
CITY_WAR_PREWAR_REPAIR_HOUR: int = 19
CITY_WAR_PREWAR_REPAIR_MINUTE: int = 45


def resolve_enabled_fleet_indices(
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
    return bool(cw.get("online", False)) or bool(resolve_enabled_fleet_indices(cw))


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


def is_city_war_pre_open_grace(now_ms: int) -> bool:
    """判断当前是否处于开战前热身宽限期（北京时间 19:58:00 ~ 20:02:00）。

    19:59:30 提前唤醒进场时城战尚未正式开打，宽限期内禁止因未检测到攻防进行中而提前结束本轮。
    """
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    minute_of_day = dt.hour * 60 + dt.minute
    return CITY_WAR_WINDOW_START_MIN <= minute_of_day < CITY_WAR_PRE_OPEN_GRACE_END_MIN


# 非空闲且非倒计时（如备战中 / 交战中）固定 5 秒轮询间隔
CITY_WAR_POLL_INTERVAL_S: float = 5.0
# 左上第 1 槽快捷入口走视觉兜底（无法读取城池名）时，驻防无果后的重探退避秒数
CITY_WAR_GARRISON_FALLBACK_COOLDOWN_S: float = 15.0
# 倒计时清零后再多等 1 秒确认状态跃迁
CITY_WAR_COUNTDOWN_BUFFER_S: float = 1.0
# 宝箱倒计时到期后再多等 2 秒打开领取
CITY_WAR_CHEST_BUFFER_S: float = 2.0


@dataclass(frozen=True)
class GarrisonDispatchSuppression:
    """驻防舰队已位于当前最高优城池时的防死循环抑制快照。

    - 具名快捷入口（`shortcut_key is not None`）：只要左上第 1 条入口未变化且无新舰队进入驻防或空闲，即抑制重复弹窗；
    - 视觉兜底入口（`shortcut_key is None`）：无法读取城池名，按 `retry_after_ms` 做 15 秒退避冷却重探。
    """

    shortcut_key: tuple[str, str] | None
    shortcut_action: str
    garrisoned_indices: tuple[int, ...]
    retry_after_ms: int | None = None


def build_garrison_suppression(
    shortcut: CityWarShortcut,
    garrisoned_indices: Sequence[int],
    *,
    now_ms: int,
    fallback_cooldown_s: float = CITY_WAR_GARRISON_FALLBACK_COOLDOWN_S,
) -> GarrisonDispatchSuppression:
    """构造驻防无果后的抑制快照（具名入口按入口变化解锁，视觉兜底按退避冷却解锁）。"""
    indices = tuple(sorted({int(i) for i in garrisoned_indices}))
    if shortcut.is_visual_fallback:
        return GarrisonDispatchSuppression(
            shortcut_key=None,
            shortcut_action=shortcut.action,
            garrisoned_indices=indices,
            retry_after_ms=int(now_ms) + int(round(float(fallback_cooldown_s) * 1000.0)),
        )
    return GarrisonDispatchSuppression(
        shortcut_key=(shortcut.action, shortcut.label),
        shortcut_action=shortcut.action,
        garrisoned_indices=indices,
        retry_after_ms=None,
    )


def reconcile_garrison_suppression(
    suppression: GarrisonDispatchSuppression | None,
    *,
    garrisoned_indices: Sequence[int],
    shortcut: CityWarShortcut | None,
    now_ms: int,
) -> tuple[GarrisonDispatchSuppression | None, bool, float | None]:
    """根据当前驻防舰队集合与左上第 1 条快捷入口，裁决是否保持抑制并返回 `(更新后抑制快照, 是否抑制, 视觉兜底剩余冷却秒数)`。

    规则：
    1. 当前无任何驻防舰队 -> 清空抑制；
    2. 有新舰队进入驻防（非原集合子集） -> 立即解除抑制；
    3. 驻防集合单调收缩（部分驻防舰队离队） -> 同步收缩记录集合，避免离队舰队回来时不重触发；
    4. 具名快捷入口变更、或视觉兜底冷却到期/攻防色切换 -> 立即解除抑制。
    """
    if suppression is None:
        return None, False, None
    current = tuple(sorted({int(i) for i in garrisoned_indices}))
    if not current:
        return None, False, None
    if not set(current).issubset(suppression.garrisoned_indices):
        return None, False, None
    narrowed = (
        suppression
        if current == suppression.garrisoned_indices
        else GarrisonDispatchSuppression(
            shortcut_key=suppression.shortcut_key,
            shortcut_action=suppression.shortcut_action,
            garrisoned_indices=current,
            retry_after_ms=suppression.retry_after_ms,
        )
    )
    if shortcut is None:
        return None, False, None
    if narrowed.shortcut_key is not None:
        if (
            not shortcut.is_visual_fallback
            and (shortcut.action, shortcut.label) == narrowed.shortcut_key
        ):
            return narrowed, True, None
        return None, False, None
    if (
        shortcut.is_visual_fallback
        and shortcut.action == narrowed.shortcut_action
        and narrowed.retry_after_ms is not None
        and int(now_ms) < narrowed.retry_after_ms
    ):
        remaining_s = max(0.0, (narrowed.retry_after_ms - int(now_ms)) / 1000.0)
        return narrowed, True, remaining_s
    return None, False, None


def is_within_prewar_repair_window(now_ms: int) -> bool:
    """判断当前北京时间是否处于城战前舰队满血维修窗（19:45:00–19:57:59）。"""
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    minute_of_day = dt.hour * 60 + dt.minute
    return (
        CITY_WAR_PREWAR_REPAIR_START_MIN
        <= minute_of_day
        < CITY_WAR_PREWAR_REPAIR_END_MIN
    )


def next_prewar_repair_window_start_ms(now_ms: int) -> int:
    """计算下一次北京时间 19:45:00 的毫秒时间戳。"""
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    target = dt.replace(
        hour=CITY_WAR_PREWAR_REPAIR_HOUR,
        minute=CITY_WAR_PREWAR_REPAIR_MINUTE,
        second=0,
        microsecond=0,
    )
    if target <= dt:
        target = target + timedelta(days=1)
    return int(target.timestamp() * 1000)


def next_city_war_window_start_ms(now_ms: int) -> int:
    """计算下一次北京时间 19:59:30 的毫秒时间戳。"""
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=SHANGHAI_TZ)
    target = dt.replace(
        hour=CITY_WAR_WAKE_HOUR,
        minute=CITY_WAR_WAKE_MINUTE,
        second=CITY_WAR_WAKE_SECOND,
        microsecond=0,
    )
    if target <= dt:
        target = target + timedelta(days=1)
    return int(target.timestamp() * 1000)


def compute_fleet_wait_s(
    slots: Sequence[CityWarFleetSlot],
    enabled_indices: Sequence[int],
    *,
    poll_interval_s: float = CITY_WAR_POLL_INTERVAL_S,
    countdown_buffer_s: float = CITY_WAR_COUNTDOWN_BUFFER_S,
    suppress_garrison_dispatch: bool = False,
) -> float:
    """按城战盯防规则计算舰队侧下次截帧等待秒数：
    1. 任一启用舰队 `IDLE` -> 0.0（始终立即点击左上第 1 条攻防入口检查耐久/出征）；
    2. 无 `IDLE` 且任一启用舰队 `GARRISONED`：
       - 未抑制 -> 0.0（立即点击左上第 1 条攻防入口尝试转场出征）；
       - 已抑制（确认已驻防在当前最高优城池）-> 固定 `5.0s` 轻轮询（不因其他舰队倒计时长睡，
         以便第一时间捕获左上优先目标切换）；
    3. 无 `IDLE` 无 `GARRISONED` 且存在非倒计时忙碌态（`ACTIVE_BUSY` / `UNKNOWN`）-> 固定 `5.0s` 轮询；
    4. 全部启用舰队均处于 `COUNTDOWN` -> 等待最早倒计时清零（`min(countdown_s) + 1.0s`）。
    """
    enabled_set = set(int(i) for i in enabled_indices)
    relevant = [s for s in slots if not enabled_set or s.index in enabled_set]
    if not relevant:
        return float(poll_interval_s)
    if any(s.state is CityWarFleetState.IDLE for s in relevant):
        return 0.0
    if any(s.state is CityWarFleetState.GARRISONED for s in relevant):
        return float(poll_interval_s) if suppress_garrison_dispatch else 0.0
    if any(s.state is not CityWarFleetState.COUNTDOWN for s in relevant):
        return float(poll_interval_s)
    countdowns = [int(s.countdown_s) for s in relevant if s.countdown_s is not None]
    if not countdowns:
        return float(poll_interval_s)
    return max(1.0, float(min(countdowns)) + float(countdown_buffer_s))


def compute_next_step_wait_s(
    *,
    fleet_wait_s: float | None,
    chest_wait_s: float | None,
    fallback_s: float = CITY_WAR_POLL_INTERVAL_S,
) -> float:
    """多等待源取最小值（CODING_STANDARDS #5），确保更早的宝箱领取或舰队倒计时不被覆盖。"""
    candidates = [float(v) for v in (fleet_wait_s, chest_wait_s) if v is not None]
    if not candidates:
        return float(fallback_s)
    return max(0.0, min(candidates))


__all__ = [
    "CITY_WAR_CHEST_BUFFER_S",
    "CITY_WAR_COUNTDOWN_BUFFER_S",
    "CITY_WAR_GARRISON_FALLBACK_COOLDOWN_S",
    "CITY_WAR_POLL_INTERVAL_S",
    "CITY_WAR_WINDOW_END_MIN",
    "CITY_WAR_WINDOW_START_MIN",
    "GarrisonDispatchSuppression",
    "build_garrison_suppression",
    "compute_fleet_wait_s",
    "compute_next_step_wait_s",
    "current_city_war_window_end_ms",
    "is_city_war_exclusive_active",
    "is_within_city_war_window",
    "next_city_war_window_start_ms",
    "reconcile_garrison_suppression",
    "resolve_enabled_fleet_indices",
]
