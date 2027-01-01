"""每日福利子包共享状态结构、开关解析与输出合并工具（Layer 1）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.pipeline_types import (
    EveningTasksResult,
    FacilityBubbleResult,
    IdleChestResult,
    RedeemCodesResult,
)
from backend.engine.shared.time_utils import SHANGHAI_TZ


def classify_redeem_feedback(
    text: str,
) -> tuple[Literal["redeemed", "skipped_claimed", "skipped_expired", "failed"], bool]:
    """将游戏兑换码实机回执文本归类为四态枚举，并判定是否触发真实域全局过期熔断。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return "failed", False
    if any(kw in cleaned for kw in ("已过期", "过期", "无效", "不存在", "已失效", "错误")):
        return "skipped_expired", True
    if any(kw in cleaned for kw in ("已领取", "已使用", "重复", "领过", "已兑换过")):
        return "skipped_claimed", False
    if any(kw in cleaned for kw in ("兑换成功", "领取成功", "发放至邮箱", "获得奖励", "成功")):
        return "redeemed", False
    return "failed", False


def evening_window_open_ms(now_ms: int, evening_hour: int) -> int:
    """计算指定日期上海时区晚间任务开窗时间戳（毫秒）。"""
    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    target = dt.replace(hour=int(evening_hour), minute=0, second=0, microsecond=0)
    return int(target.timestamp() * 1000)


def is_idle_chest_enabled(cfg_source: Any) -> bool:
    afk_cfg = cfg_source.get_config_slice("battle", "stage", "afk")
    welfare_cfg = cfg_source.get_config_slice("welfare")
    afk_on = isinstance(afk_cfg, Mapping) and bool(afk_cfg.get("enabled", False))
    other_on = isinstance(welfare_cfg, Mapping) and bool(welfare_cfg.get("otherRewards", False))
    return afk_on or other_on


def is_evening_tasks_enabled(cfg_source: Any) -> bool:
    welfare_cfg = cfg_source.get_config_slice("welfare")
    if not isinstance(welfare_cfg, Mapping):
        return False
    return any(
        bool(welfare_cfg.get(k, False))
        for k in ("dailyTask", "dailyActivity", "weeklyActivity", "mainTask")
    )


def is_redeem_codes_enabled(cfg_source: Any) -> bool:
    welfare_cfg = cfg_source.get_config_slice("welfare")
    if not isinstance(welfare_cfg, Mapping):
        return False
    return bool(welfare_cfg.get("redeemCode", True))


def sync_runtime_state(
    ctx: TaskExecutionContext | CycleContext,
    updated: Mapping[str, Any],
) -> None:
    ctx.runtime_state = dict(updated)


def sync_pending_codes(
    ctx: TaskExecutionContext | CycleContext,
    pending: tuple[dict[str, Any], ...],
) -> None:
    ctx.pending_redeem_codes = pending


@dataclass(frozen=True)
class WelfareDailyOutput:
    """每日福利模块单轮执行结果汇总（含挂机宝箱、21:00 晚间任务与兑换码核销）。"""

    day_key: str
    idle_chest: IdleChestResult
    evening_tasks: EveningTasksResult
    redeem_codes: RedeemCodesResult
    facility_bubbles: FacilityBubbleResult | None = None


def merge_welfare_output(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str,
    idle_chest: IdleChestResult | None = None,
    evening_tasks: EveningTasksResult | None = None,
    redeem_codes: RedeemCodesResult | None = None,
) -> WelfareDailyOutput:
    """增量合并三类福利子任务的当轮输出到模块输出槽。"""
    prev = ctx.get_module_output(module_id)
    prev_out = prev if isinstance(prev, WelfareDailyOutput) else None
    merged = WelfareDailyOutput(
        day_key=ctx.day_key,
        idle_chest=(
            idle_chest
            if idle_chest is not None
            else (
                prev_out.idle_chest
                if prev_out is not None
                else IdleChestResult(enabled=is_idle_chest_enabled(ctx))
            )
        ),
        evening_tasks=(
            evening_tasks
            if evening_tasks is not None
            else (
                prev_out.evening_tasks
                if prev_out is not None
                else EveningTasksResult(enabled=is_evening_tasks_enabled(ctx))
            )
        ),
        redeem_codes=(
            redeem_codes
            if redeem_codes is not None
            else (
                prev_out.redeem_codes
                if prev_out is not None
                else RedeemCodesResult(enabled=is_redeem_codes_enabled(ctx))
            )
        ),
    )
    ctx.set_module_output(module_id, merged)
    return merged


__all__ = [
    "WelfareDailyOutput",
    "classify_redeem_feedback",
    "evening_window_open_ms",
    "is_evening_tasks_enabled",
    "is_idle_chest_enabled",
    "is_redeem_codes_enabled",
    "merge_welfare_output",
    "sync_pending_codes",
    "sync_runtime_state",
]
