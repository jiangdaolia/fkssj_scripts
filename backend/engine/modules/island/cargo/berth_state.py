"""贸易港口泊位返航持久化冷却、唤醒钳位与任务描述器纯领域模块（ADR-0022 / ADR-0039）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    FactRequirement,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
)
from backend.engine.pipeline_types import TradeBerthSnapshot

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
_PORT_CALIBRATED_OUTPUT_KEY: str = "_trade_port_baseline_calibrated"
_PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY: str = "_trade_port_baseline_day_key"


def berth_return_cooldown_key(berth_idx: int) -> str:
    return f"berth_{int(berth_idx)}_return_at"


def read_stored_berth_return_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    berth_idx: int,
) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    cooldowns = runtime_state.get("cooldowns")
    if not isinstance(cooldowns, Mapping):
        return None
    raw = cooldowns.get(f"{module_id}:{berth_return_cooldown_key(berth_idx)}")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def make_persist_berth_return_commit(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    berth_idx: int,
    arrival_at_ms: int,
):
    async def _commit() -> None:
        if (
            ctx.sink is not None
            and hasattr(ctx.sink, "update_module_cooldowns")
            and hasattr(ctx, "update_module_cooldowns")
        ):
            await ctx.update_module_cooldowns(
                module_id,
                {berth_return_cooldown_key(berth_idx): int(arrival_at_ms)},
            )

    return _commit


async def clear_stored_berth_return_if_present(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    berth_idx: int,
) -> None:
    if (
        ctx.dry_run
        or ctx.sink is None
        or getattr(ctx.sink, "store", None) is None
        or not hasattr(ctx.sink, "update_module_cooldowns")
        or not hasattr(ctx, "get_module_cooldowns")
    ):
        return
    key = berth_return_cooldown_key(berth_idx)
    if key in ctx.get_module_cooldowns(module_id):
        await ctx.update_module_cooldowns(module_id, {key: None})


def earliest_returning_arrival_ms(
    berths: Mapping[int, TradeBerthSnapshot],
    *,
    now_ms: int,
) -> int | None:
    arrivals = [
        int(b.arrival_at_ms)
        for b in berths.values()
        if b.state == "returning" and b.arrival_at_ms is not None and int(b.arrival_at_ms) > now_ms
    ]
    return min(arrivals) if arrivals else None


def clamp_docked_waiting_schedules_to_return(
    berth_results: Mapping[int, TradeBerthSnapshot],
    berth_drafts: dict[str, TaskExecutionDraft],
    *,
    now_ms: int,
) -> None:
    """若港口存在在途返航货轮，将在港缺货/礼让泊位的定时重检唤醒点钳位为 `min(earliest_return_ms, wake_at_ms)`。"""
    earliest_return_ms = earliest_returning_arrival_ms(berth_results, now_ms=now_ms)
    if earliest_return_ms is None:
        return
    for b_idx, snap in berth_results.items():
        if snap.state != "docked":
            continue
        btid = f"island.cargo:berth_{b_idx}"
        draft = berth_drafts.get(btid)
        if (
            draft is not None
            and draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
            and draft.wake_at_ms is not None
            and draft.wake_at_ms > earliest_return_ms
        ):
            berth_drafts[btid] = replace(draft, wake_at_ms=earliest_return_ms)


def make_cargo_berth_descriptor(berth_idx: int) -> TaskDescriptor:
    return TaskDescriptor(
        task_id=f"island.cargo:berth_{berth_idx}",
        display_name=f"贸易订单·{berth_idx}号泊位",
        group_display_name="贸易订单",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=10 + berth_idx,
        priority_group="island.cargo",
        panel_group="island.cargo",
        finish_scope=FinishScope.CYCLE,
        demand_source="trade",
        establishes_reservation=True,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "cargo"),
            ("island", "cargoDailyLoadLimit"),
            ("island", "trade"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=(
            "island.cargo",
            "island.cargoDailyLoadLimit",
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=False,
                description="软依赖工厂收货与库存快照（未开工厂或单跑不阻塞，由实机面板实时裁决）",
            ),
            FactRequirement(
                fact_key="island.basic:fixed_reduction",
                hard=False,
                description="软依赖当日固定减时校准（用于秒产与长耗时缺口分账，已校准/未注册不阻塞）",
            ),
            FactRequirement(
                fact_key="island.building:collector",
                hard=False,
                description="软依赖资源收集器（若开启则先收取被动原料，关闭/降级不阻塞）",
            ),
        ),
    )


__all__ = [
    "FACT_FACTORY_SNAPSHOT",
    "_PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY",
    "_PORT_CALIBRATED_OUTPUT_KEY",
    "berth_return_cooldown_key",
    "clamp_docked_waiting_schedules_to_return",
    "clear_stored_berth_return_if_present",
    "earliest_returning_arrival_ms",
    "make_cargo_berth_descriptor",
    "make_persist_berth_return_commit",
    "read_stored_berth_return_ms",
]
