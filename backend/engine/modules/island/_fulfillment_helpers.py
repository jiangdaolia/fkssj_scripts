"""消费玩法模块（ADR-0027 / Spec #202）公共辅助原语。

职责：
- 统一解析 `basic.reconnectInterval` 消费重检冷却（1–999 分钟钳位，默认 5 分钟）；
- 基于 `ModuleDemandTable` 活跃视图计算严格更高优先级的按表礼让禁耗品集合；
- 封装消费模块单向写表（`set_consumer_demands`）与清行（`clear_consumer_demands`）原语；
- 提供无预留扣减的实机物理消耗同步原语（`record_consumer_stock_spent`）；
- 共享视觉捕获、安全点击与模态关闭原语统一收敛于 `_vision_helpers.py`，并在此重导出。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.core.demand_table import (
    compute_higher_priority_forbidden_items,
    resolve_active_demand_rows,
    resolve_demand_table,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
    frame_mad,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
    sync_daily_ledger_to_ctx,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG

SHORTAGE_MODAL_CLOSE_EXPECTED_PT: tuple[float, float] = SHORTAGE_MODAL_CLOSE_X_PT
click_point = safe_click

DEFAULT_DEMAND_RECHECK_COOLDOWN_MS: int = 300_000
MIN_DEMAND_RECHECK_COOLDOWN_MS: int = 60_000
MAX_DEMAND_RECHECK_COOLDOWN_MS: int = 59_940_000


def resolve_demand_recheck_cooldown_ms(
    desired_config: Mapping[str, Any] | None,
) -> int:
    """读取 `desired_config["basic"]["reconnectInterval"]`（毫秒）并钳位到 1–999 分钟。

    - 默认值：`300_000` ms（5 分钟）；
    - 合法正数值范围钳位：`[60_000, 59_940_000]` ms（1–999 分钟）；
    - 缺失、布尔、非数值、`<= 0` 或非有限值均安全回退 `300_000` ms。
    """
    if not isinstance(desired_config, Mapping):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    basic = desired_config.get("basic")
    if not isinstance(basic, Mapping):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    raw_ms = basic.get("reconnectInterval")
    if raw_ms is None or isinstance(raw_ms, bool):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    try:
        numeric = float(raw_ms)
    except (TypeError, ValueError):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    if not math.isfinite(numeric) or numeric <= 0.0:
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    ms_int = int(round(numeric))
    return max(MIN_DEMAND_RECHECK_COOLDOWN_MS, min(MAX_DEMAND_RECHECK_COOLDOWN_MS, ms_int))


def build_demand_recheck_waiting_draft(
    ctx: TaskExecutionContext | CycleContext,
    *,
    subject_prefix: str = "",
    yielded: bool = False,
    wrote_demand_table: bool = True,
    wait_summary_template: str | None = None,
    earliest_wake_at_ms: int | None = None,
    claimed_made_progress: bool = False,
    action_evidences: Sequence[ActionEvidence] = (),
    event: TaskEventContribution | None = None,
) -> TaskExecutionDraft:
    """统一构建消费模块缺货/按表礼让后的非持久化 `waiting_schedule` 冷却重检草稿（复用 `basic.reconnectInterval`）。"""
    cooldown_ms = resolve_demand_recheck_cooldown_ms(ctx.desired_config)
    now_ms = live_now_ms(ctx)
    wake_at_ms = now_ms + cooldown_ms
    if earliest_wake_at_ms is not None:
        wake_at_ms = min(int(earliest_wake_at_ms), wake_at_ms)
    cooldown_min = max(1, (cooldown_ms + 59_999) // 60_000)

    if wait_summary_template is not None:
        wait_summary = wait_summary_template.format(cooldown_min=cooldown_min)
    elif yielded:
        wait_summary = f"{subject_prefix}高优需求按表礼让，约 {cooldown_min} 分钟后重检"
    elif wrote_demand_table:
        if subject_prefix:
            wait_summary = f"{subject_prefix}货箱缺货已登记模块需求表，约 {cooldown_min} 分钟后重检"
        else:
            wait_summary = f"物资不足已登记模块需求表，约 {cooldown_min} 分钟后重检"
    else:
        wait_summary = f"{subject_prefix}物资不足（未启用需求写表），约 {cooldown_min} 分钟后重检"

    return TaskExecutionDraft.waiting_schedule(
        wake_at_ms,
        persistent=False,
        wait_summary=wait_summary,
        claimed_made_progress=claimed_made_progress,
        action_evidences=tuple(action_evidences),
        event=event,
    )


def resolve_consumer_demand_priority(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[str, ...] | None:
    """解析消费模块生效的 `demandPriority` 顺位（优先读投影，次读 `desired_config`）。"""
    proj = getattr(ctx, "projection", None)
    if proj is not None:
        fac_pri = getattr(getattr(proj, "factory", None), "active_demand_priority", None)
        if fac_pri:
            return tuple(fac_pri)
        farm_pri = getattr(getattr(proj, "farm", None), "active_demand_priority", None)
        if farm_pri:
            return tuple(farm_pri)
    desired = getattr(ctx, "desired_config", None)
    if isinstance(desired, Mapping):
        island = desired.get("island")
        if isinstance(island, Mapping):
            for sub_key in ("factory", "farm"):
                sub = island.get(sub_key)
                if isinstance(sub, Mapping):
                    raw_pri = sub.get("demandPriority")
                    if isinstance(raw_pri, (list, tuple)) and raw_pri:
                        cleaned = tuple(str(x).strip() for x in raw_pri if str(x).strip())
                        if cleaned:
                            return cleaned
    return None


# 向后兼容旧私有函数名
_resolve_consumer_demand_priority = resolve_consumer_demand_priority


def find_higher_priority_active_demand_sources(
    ctx: TaskExecutionContext | CycleContext,
    *,
    demand_source: str,
    source_id: str | None = None,
) -> tuple[str, ...]:
    """查询 `ModuleDemandTable` 中严格高于 `demand_source` 优先级的活跃需求源标签列表。"""
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return ()
    proj = getattr(ctx, "projection", None)
    degradation = getattr(ctx, "degradation", None)
    demand_priority = resolve_consumer_demand_priority(ctx)
    active_rows = resolve_active_demand_rows(
        ctx,
        demand_priority=demand_priority,
        projection=proj,
        degradation=degradation,
    )
    if not active_rows:
        return ()
    caller_rank = demand_table.rank_for_source(
        demand_source,
        demand_priority=demand_priority,
        projection=proj,
    )
    higher_sources: list[str] = []
    for row in active_rows:
        if source_id is not None and row.source_id == source_id:
            continue
        if row.priority_rank < caller_rank and row.demands:
            label = str(row.demand_source or row.source_id).strip()
            if label and label not in higher_sources:
                higher_sources.append(label)
    return tuple(higher_sources)


def build_modal_table_demands(
    ctx: TaskExecutionContext | CycleContext,
    deficits: Mapping[str, int],
) -> dict[str, int]:
    """将通用「所需产品不足」弹窗净缺口转换为 ADR-0027 模块需求表总需量口径。"""
    stock_map = ctx.ledger.stock if ctx.ledger is not None else {}
    totals: dict[str, int] = {}
    for raw_item, raw_def in deficits.items():
        item = str(raw_item or "").strip()
        deficit_qty = max(0, int(raw_def))
        if not item or deficit_qty <= 0:
            continue
        known_stock = max(0, int(stock_map.get(item, 0) or 0))
        totals[item] = known_stock + deficit_qty if known_stock > 0 else deficit_qty
    return totals


def compute_consumer_forbidden_items(
    ctx: TaskExecutionContext | CycleContext,
    *,
    demand_source: str,
    source_id: str | None = None,
) -> frozenset[str]:
    """基于 `ModuleDemandTable` 活跃视图返回严格高于 `demand_source` 优先级的按表礼让禁耗品集合。

    规则：
    - 仅纳入严格高于调用方在 `demandPriority` 顺位中的有效需求行（自动排除禁用、暂停、降级行）；
    - 递归展开为目标物品自身 + 上游制作材料（含选种厂作物种子）+ 上游农作物；
    - 严格排除 7 类基础原料与受限原种。
    """
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return frozenset()
    proj = getattr(ctx, "projection", None)
    degradation = getattr(ctx, "degradation", None)
    demand_priority = resolve_consumer_demand_priority(ctx)
    active_rows = resolve_active_demand_rows(
        ctx,
        demand_priority=demand_priority,
        projection=proj,
        degradation=degradation,
    )
    if not active_rows:
        return frozenset()
    caller_rank = demand_table.rank_for_source(
        demand_source,
        demand_priority=demand_priority,
        projection=proj,
    )
    recipes = getattr(ctx, "recipes", None) or DEFAULT_RECIPE_CATALOG
    return compute_higher_priority_forbidden_items(
        active_rows,
        caller_rank,
        caller_source_id=source_id,
        recipes=recipes,
    )


def set_consumer_demands(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    demands: Mapping[str, int],
    *,
    demand_source: str,
    module_id: str | None = None,
) -> bool:
    """向 `ModuleDemandTable` 覆盖登记指定消费任务的完整总需量（为空时自动清行）。"""
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return False
    return demand_table.set_demands(
        task_id,
        demands,
        demand_source=demand_source,
        module_id=module_id,
    )


def clear_consumer_demands(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
) -> bool:
    """从 `ModuleDemandTable` 清除指定消费任务的需求行。"""
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return False
    return demand_table.clear_source(task_id)


def record_consumer_stock_spent(
    ctx: TaskExecutionContext | CycleContext,
    demand_source: str,
    item: str,
    qty: int,
) -> int:
    """记录消费任务实际已交付的物理库存消耗（无预留/无自由库存扣减，仅同步实机库存与消费审计槽）。"""
    clean_item = str(item or "").strip()
    need = max(0, int(qty))
    if not clean_item or need <= 0:
        return 0
    if ctx.ledger is not None:
        ctx.ledger.record_stock_delta({clean_item: -need})
    consumed_by_src = ctx.get_output("_consumed_inventory_by_source")
    if not isinstance(consumed_by_src, dict):
        consumed_by_src = {}
        ctx.set_output("_consumed_inventory_by_source", consumed_by_src)
    src_map = consumed_by_src.setdefault(demand_source, {})
    src_map[clean_item] = src_map.get(clean_item, 0) + need
    return need


__all__ = [
    "DEFAULT_DEMAND_RECHECK_COOLDOWN_MS",
    "MAX_DEMAND_RECHECK_COOLDOWN_MS",
    "MIN_DEMAND_RECHECK_COOLDOWN_MS",
    "RED_BACK_PT",
    "SHORTAGE_MODAL_CLOSE_EXPECTED_PT",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "build_demand_recheck_waiting_draft",
    "build_modal_table_demands",
    "capture_frame",
    "clear_consumer_demands",
    "click_point",
    "click_verified_modal_control",
    "compute_consumer_forbidden_items",
    "dismiss_shortage_modal_if_present",
    "find_higher_priority_active_demand_sources",
    "frame_mad",
    "is_clean_hud_frame",
    "match_ui_anchor",
    "ocr_roi",
    "post_click_settle_s",
    "raise_if_interrupted",
    "record_consumer_stock_spent",
    "require_ports",
    "resolve_consumer_demand_priority",
    "resolve_demand_recheck_cooldown_ms",
    "resolve_demand_table",
    "safe_click",
    "set_consumer_demands",
    "sleep_interruptible",
    "sync_daily_ledger_to_ctx",
]
