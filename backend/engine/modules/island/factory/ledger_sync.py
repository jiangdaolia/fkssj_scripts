"""基地生产建筑账本同步、库存归一化、需求解析与唤醒计算（L2，依赖 `layout` / `vision`）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import functools
import random
import re
from typing import Any, Literal

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.demand_table import (
    FARM_DEMAND_SOURCE,
    OrderedDemandRow,
    resolve_active_demand_rows as resolve_active_demand_rows_core,
)
from backend.engine.demand_deduction_planner import PriorityDeductedDemandPlan
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.factory_production_planner import (
    compute_factory_demand_plan,
    resolve_regular_factory_targets,
)
from backend.engine.factory_progress_bridge import (
    invalidate_factory_progress_on_human_yield,
    persist_factory_progress_state,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    compute_queue_next_claim_at_ms,
    demote_permanent_instant_item,
    is_item_instant_under_daily,
    mark_item_daily_non_instant,
    mark_item_permanent_instant,
    reconcile_building_visit_queue_delta,
    record_building_action_mutation,
    update_daily_calibration,
)
from backend.engine.modules.island.factory.layout import (
    DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S,
    DEFAULT_FACTORY_POST_CLICK_SETTLE_S,
    DEFAULT_FACTORY_QUEUE_CAPACITY,
    DEFAULT_INSTANT_PACED_INTERVAL_S,
    DEFAULT_INSTANT_STAY_INTERVAL_S,
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
    FACTORY_DETAIL_ROI,
    FACTORY_QUEUE_ROI,
    _HUMAN_YIELD_SIGNALS,
)
from backend.engine.modules.island.factory.vision import (
    _count_occupied_queue_slots_visual_fac,
    _has_visual_queue_slot_cards_fac,
    parse_named_counts,
)
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FixedReductionCalibration,
)
from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    GATHERABLE_RAW_MATERIALS,
    RecipeNode,
    normalize_factory_to_official,
)
from backend.engine.scheduling_projector import (
    SchedulingProjection,
    project_scheduling_config,
)
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    sleep_preemptible,
    sync_daily_ledger_to_ctx,
)
from backend.vision.pipeline import parse_fraction
from backend.vision.ports import CapturedFrame, OperationInterruptedError


def _post_click_settle_s_fac(ctx: TaskExecutionContext | CycleContext) -> float:
    """工厂专属点击稳定等待：默认收紧至 `DEFAULT_FACTORY_POST_CLICK_SETTLE_S` (0.10s)，离线 0.0 仍保持 0.0。"""
    if hasattr(ctx, "factory_post_click_settle_s"):
        raw_fac = getattr(ctx, "factory_post_click_settle_s")
        if raw_fac is not None:
            return max(0.0, float(raw_fac))
    raw = 0.0
    if hasattr(ctx, "post_click_settle_s"):
        raw = max(0.0, float(getattr(ctx, "post_click_settle_s")))
    else:
        tuning = getattr(ctx, "tuning", None)
        if tuning is not None:
            raw = max(0.0, float(getattr(tuning, "post_click_settle_s", 0.0)))
    if raw <= 0.0:
        return 0.0
    return min(raw, DEFAULT_FACTORY_POST_CLICK_SETTLE_S)


FACTORY_LOOP_DIRECTION_PARAM: str = "island.factory.loop_direction"


def _factory_loop_direction(ctx: TaskExecutionContext | CycleContext) -> str:
    getter = getattr(ctx, "get_module_param", None)
    if callable(getter):
        val = getter(FACTORY_LOOP_DIRECTION_PARAM)
        if val is not None:
            return str(val or "prev")
    if hasattr(ctx, "factory_loop_direction"):
        return str(getattr(ctx, "factory_loop_direction") or "prev")
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return str(getattr(tuning, "factory_loop_direction", "prev") or "prev")
    return "prev"


def _resolve_projection_fac(ctx_or_view: Any) -> Any:
    proj = getattr(ctx_or_view, "projection", None)
    if proj is not None:
        return proj
    cfg = getattr(ctx_or_view, "desired_config", None)
    return project_scheduling_config(cfg or {})


def _resolve_effective_instant_items(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[set[str], set[str], set[str]]:
    """汇总有效秒产品类（兼容软依赖 `island.basic:fixed_reduction` 缺失/降级按默认耗时安全继续）。"""
    predicted: set[str] = set()
    observed: set[str] = set()

    # 1. 读取软依赖 DAILY 事实 island.basic:fixed_reduction（缺失或降级时安全为空，按默认配方耗时运行）
    if getattr(ctx, "fact_store", None) is not None and hasattr(
        ctx.fact_store, "get_value"
    ):
        raw_cal = ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
        if isinstance(raw_cal, FixedReductionCalibration):
            predicted.update(raw_cal.predicted_instant_items)
            observed.update(raw_cal.observed_instant_items)
        elif isinstance(raw_cal, Mapping):
            raw_pred = raw_cal.get("predicted_instant_items") or raw_cal.get(
                "predictedInstantItems"
            )
            if isinstance(raw_pred, (list, tuple, set, frozenset)):
                predicted.update(str(x).strip() for x in raw_pred if str(x).strip())
            raw_obs = raw_cal.get("observed_instant_items") or raw_cal.get(
                "observedInstantItems"
            )
            if isinstance(raw_obs, (list, tuple, set, frozenset)):
                observed.update(str(x).strip() for x in raw_obs if str(x).strip())
            red_secs = int(
                raw_cal.get(
                    "total_fixed_reduction_secs",
                    raw_cal.get("totalFixedReductionSecs", raw_cal.get("seconds", 0)),
                )
                or 0
            )
            if red_secs > 0 and not raw_pred:
                for item_name, node in ctx.recipes.items():
                    base_dur = int(getattr(node, "duration_seconds", 0) or 0)
                    if (
                        node.category == "crafted"
                        and base_dur > 0
                        and max(0, base_dur - red_secs)
                        <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
                    ):
                        predicted.add(item_name)

        raw_snap = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw_snap, Mapping):
            for it in raw_snap.get("observed_instant_items") or ():
                if isinstance(it, str) and it.strip():
                    observed.add(it.strip())

    # 2. 合并当日台账已实测秒产品类
    for it in (ctx.daily_ledger or {}).get("observedInstantItems") or ():
        if isinstance(it, str) and it.strip():
            observed.add(it.strip())

    # 3. 合并共享账本已注册秒产集
    ledger_eff: set[str] = set()
    if ctx.ledger is not None:
        raw_leff = getattr(ctx.ledger, "effective_instant_items", None)
        if raw_leff is None:
            raw_leff = getattr(ctx.ledger, "_effective_instant_items", ())
        for it in raw_leff or ():
            if isinstance(it, str) and it.strip():
                ledger_eff.add(it.strip())

    # 4. 合并三层生命周期账本：永久秒产表恒真秒产；当日非秒产表恒真非秒产（绝不混入）
    effective = predicted | observed | ledger_eff
    state = resolve_factory_progress_state(ctx)
    effective.update(state.permanent.permanent_instant_items)
    effective.difference_update(state.daily.daily_non_instant_items)

    return predicted, observed, effective


def _factory_human_yield_guard(phase_fn):
    """工厂系列任务 enter/execute/withdraw 共享硬中断守卫：捕获人工退让硬中断即原子清零动态账本。"""

    @functools.wraps(phase_fn)
    async def _wrapper(self, ctx, *args, **kwargs):
        try:
            return await phase_fn(self, ctx, *args, **kwargs)
        except OperationInterruptedError as exc:
            if getattr(exc, "signal_kind", "") in _HUMAN_YIELD_SIGNALS:
                invalidate_factory_progress_on_human_yield(ctx)
            raise

    return _wrapper


def _factory_execute_guard(execute_fn):
    """工厂系列任务 execute 共享守卫：解析进度账本 + 同步当日校准 + 人工退让清零动态账本（ADR-0016）。"""

    guarded = _factory_human_yield_guard(execute_fn)

    @functools.wraps(execute_fn)
    async def _wrapper(self, ctx, *, entry, session=None):
        state = resolve_factory_progress_state(ctx)
        _sync_factory_daily_calibration_fac(ctx, state)
        return await guarded(self, ctx, entry=entry, session=session)

    return _wrapper


def _sync_factory_daily_calibration_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
) -> None:
    """将软依赖 DAILY 事实 `island.basic:fixed_reduction` 合并写入共享账本 `state.daily`（每日只读一次）。"""
    if state is None:
        return
    raw_cal: Any = None
    if getattr(ctx, "fact_store", None) is not None and hasattr(
        ctx.fact_store, "get_value"
    ):
        raw_cal = ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
    if raw_cal is None:
        return

    fixed_secs: float | None = None
    speed_ratio: float | None = None
    if isinstance(raw_cal, FixedReductionCalibration):
        fixed_secs = float(raw_cal.total_fixed_reduction_secs)
        speed_ratio = float(raw_cal.speed_bonus_ratio)
    elif isinstance(raw_cal, Mapping):
        red_raw = raw_cal.get("total_fixed_reduction_secs")
        if red_raw is None:
            red_raw = raw_cal.get("totalFixedReductionSecs")
        if red_raw is None:
            red_raw = raw_cal.get("seconds")
        if red_raw is not None:
            try:
                fixed_secs = float(red_raw)
            except (TypeError, ValueError):
                fixed_secs = None
        ratio_raw = raw_cal.get("speed_bonus_ratio")
        if ratio_raw is None:
            ratio_raw = raw_cal.get("speedBonusRatio")
        if ratio_raw is not None:
            try:
                speed_ratio = float(ratio_raw)
            except (TypeError, ValueError):
                speed_ratio = None
    if fixed_secs is None and speed_ratio is None:
        return
    update_daily_calibration(
        state,
        day_key=ctx.day_key,
        fixed_reduction_secs=fixed_secs,
        speed_bonus_ratio=speed_ratio,
    )


def _enrich_instant_items_from_daily_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    effective_instant_items: set[str],
) -> None:
    """按当日静态减时/耗时基线追加判定秒产品类（ADR-0016 当日减时公式）。"""
    for item_name, node in ctx.recipes.items():
        if node.category != "crafted" or item_name in effective_instant_items:
            continue
        if is_item_instant_under_daily(
            item_name,
            state,
            recipes=ctx.recipes,
        ):
            effective_instant_items.add(item_name)


def _instant_stay_interval_s_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> float:
    """当页秒产停留固定 10 秒间隔（实机经 `sleep_interruptible` 保证 50ms 人工退让与外层软抢占响应）。"""
    _ = ctx  # noqa: ARG001 - 保留上下文签名以兼容后续调优覆盖
    return DEFAULT_INSTANT_STAY_INTERVAL_S


def _record_observed_effective_duration_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    item: str,
    duration_s: float,
) -> None:
    """将实机实测有效耗时写入当日校准并原子落盘（0.0 表示确认为秒产）。"""
    if state is None:
        return
    state.daily.observed_effective_durations_s[item] = float(duration_s)
    persist_factory_progress_state(ctx, state)


def _confirm_instant_permanent_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    item: str,
) -> tuple[str, ...]:
    """实机确认秒产后永久收录（对称向上/同厂向短传播）并原子落盘，返回新晋升清单。"""
    if state is None:
        return ()
    newly = mark_item_permanent_instant(state, item, recipes=ctx.recipes)
    persist_factory_progress_state(ctx, state)
    return newly


def _confirm_long_non_instant_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    item: str,
    duration_s: float | None = None,
    *,
    mark_refreshed_today: bool = False,
) -> tuple[str, ...]:
    """实机确认非秒产后按永久秒产防呆降级 + 当日非秒产标记（含向下/同厂向长对称双传播）并原子落盘。"""
    if state is None:
        return ()
    clean_dur = float(duration_s) if duration_s is not None and duration_s > 0 else None
    if item in state.permanent.permanent_instant_items:
        demote_permanent_instant_item(state, item, observed_duration_s=clean_dur)
    newly = mark_item_daily_non_instant(
        state,
        item,
        observed_duration_s=clean_dur,
        recipes=ctx.recipes,
        mark_refreshed_today=mark_refreshed_today,
    )
    persist_factory_progress_state(ctx, state)
    return newly


def _is_live_rhythm_fac(ctx: TaskExecutionContext | CycleContext) -> bool:
    """实机节奏：点击后有真实 settle 且非脚本离线 `_frames` 帧序列窗口。"""
    ports = getattr(ctx, "ports", None)
    return (
        _post_click_settle_s_fac(ctx) > 0.0
        and ports is not None
        and not hasattr(ports.window, "_frames")
    )


def _is_instant_probe_enabled_fac(ctx: TaskExecutionContext | CycleContext) -> bool:
    """3.0s 空槽探边界与非空槽首槽探测开关：真机节奏或显式开启探测时启用。"""
    if bool(getattr(ctx, "instant_probe_enabled", False)):
        return True
    return _is_live_rhythm_fac(ctx)


def _reconcile_queue_delta_and_credit_stock_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    *,
    building: str,
    observed_queue_slots: tuple[str, ...],
    slot1_remaining_s: float | None,
    claimed_finished: bool,
    working_inventory: dict[str, int],
    mark_dirty_on_drift: bool = False,
) -> Any:
    """统一执行队列差值完工结算并将新入库件数同步回写工作库存与共享账本。"""
    reconciliation = reconcile_building_visit_queue_delta(
        state,
        building=building,
        observed_queue_slots=observed_queue_slots,
        slot1_remaining_s=slot1_remaining_s,
        now_ms=ctx.now_ms(),
        claimed_finished=claimed_finished,
        recipes=ctx.recipes,
    )
    if mark_dirty_on_drift and reconciliation.drift_detected:
        state.dynamic.dirty_reason = reconciliation.drift_reason
    for it_name, credited in reconciliation.credited_counts.items():
        if credited > 0:
            working_inventory[it_name] = max(
                0, working_inventory.get(it_name, 0) + credited
            )
            if ctx.ledger is not None:
                ctx.ledger.observe_live_stock(it_name, working_inventory[it_name])
    return reconciliation


def _compute_max_affordable_fac(
    node: RecipeNode,
    stock: Mapping[str, int],
    reserved: Mapping[str, int] | None = None,
) -> int:
    """严格按实测可用原料（扣除预留）计算可生产件数上限，绝不多算触发缺料弹窗。"""
    res_map = reserved or {}
    affordable: int | None = None
    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        avail = max(0, int(stock.get(ing_name, 0)) - int(res_map.get(ing_name, 0)))
        possible = avail // int(req_qty)
        affordable = possible if affordable is None else min(affordable, possible)
    return max(0, affordable if affordable is not None else 0)


def _is_live_instant_batch_enabled_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> bool:
    """批量秒产连点仅在真机非脚本窗口或显式启用批量秒产模式下生效，脚本离线帧序列保持逐次路径。"""
    if bool(getattr(ctx, "instant_batch_craft_enabled", False)):
        return True
    ports = getattr(ctx, "ports", None)
    return ports is not None and not hasattr(ports.window, "_frames")


def _sample_instant_paced_interval_s_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> float:
    """定拍稳点秒产单次点击间隔：真机在 `DEFAULT_INSTANT_PACED_INTERVAL_S` 随机；离线/`jitter_scale==0` 固定中值 0.29s。"""
    low, high = DEFAULT_INSTANT_PACED_INTERVAL_S
    mid = (low + high) / 2.0
    ports = getattr(ctx, "ports", None)
    driver = getattr(ports, "input_driver", None) if ports is not None else None
    cfg = getattr(driver, "config", None)
    jitter_scale = getattr(cfg, "jitter_scale", None)
    if jitter_scale is not None and float(jitter_scale) == 0.0:
        return mid
    if not _is_live_rhythm_fac(ctx):
        return mid
    rng = getattr(driver, "rng", None)
    if rng is not None and hasattr(rng, "uniform"):
        return float(rng.uniform(low, high))
    return random.uniform(low, high)


def _instant_craft_pause_fac(ctx: TaskExecutionContext | CycleContext) -> bool:
    """秒产批量连点节流停顿：优先使用输入驱动 `sleep_instant_craft_interval`，否则 200ms 软抢占可打断等待。

    返回 True 表示命中软抢占。
    """
    ports = require_ports(ctx)  # type: ignore[arg-type]
    driver = getattr(ports, "input_driver", None)
    sleep_fn = getattr(driver, "sleep_instant_craft_interval", None)
    if callable(sleep_fn):
        sleep_fn()
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        return bool(ctx.should_preempt())
    return sleep_preemptible(ctx, 0.20)


def _apply_batch_instant_stock_delta_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    node: RecipeNode,
    official_name: str,
    delta: int,
    *,
    working_inventory: dict[str, int],
    free_slots_by_building: dict[str, int],
    instant_restocked: dict[str, int],
) -> dict[str, int]:
    """按实测批量秒产入库增量 `delta` 精确同步工作库存、共享账本、动态进度账本与空槽（落盘）。

    原料按 `delta * req_qty` 同步扣减，秒产成品按 `delta` 入库；绝不虚构超产或负数。
    """
    step_deltas: dict[str, int] = {node.item: delta}
    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        used = delta * int(req_qty)
        working_inventory[ing_name] = max(0, working_inventory.get(ing_name, 0) - used)
        step_deltas[ing_name] = step_deltas.get(ing_name, 0) - used
        if state is not None:
            state.dynamic.stock[ing_name] = max(
                0, state.dynamic.stock.get(ing_name, 0) - used
            )
    working_inventory[node.item] = working_inventory.get(node.item, 0) + delta
    instant_restocked[node.item] = instant_restocked.get(node.item, 0) + delta
    if ctx.ledger is not None:
        ctx.ledger.record_stock_delta(
            step_deltas,
            free_slots_patch={official_name: DEFAULT_FACTORY_QUEUE_CAPACITY},
            notify_factory_progress=False,
        )
    if state is not None:
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=True,
            now_ms=ctx.now_ms(),
            recipes=ctx.recipes,
            yield_qty=delta,
            observed_queue_slots=(),
            deduct_ingredients=False,
        )
        persist_factory_progress_state(ctx, state)
    free_slots_by_building[official_name] = DEFAULT_FACTORY_QUEUE_CAPACITY
    return step_deltas


def _record_first_pass_building_scan_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    *,
    official_name: str,
    level: int | None,
    bldg_stock: Mapping[str, int],
    bldg_in_progress: Mapping[str, int],
    slot_items: Sequence[str | None] | None,
    slot1_remaining_s: float | None,
    bldg_unlocked: Collection[str],
    working_inventory: Mapping[str, int],
) -> None:
    """首遍印刷体详情卡建账：将本厂库存/在产队列/解锁清单同步写入共享动态账本。"""
    if state is None:
        return

    # 1. 精确库存（含详情卡观测到的农作物原料）
    state.dynamic.stock.update({str(k): max(0, int(v)) for k, v in bldg_stock.items()})
    for item_name, qty in working_inventory.items():
        node = ctx.recipes.get(str(item_name))
        if node is not None and node.category == "crop":
            state.dynamic.stock[str(item_name)] = max(0, int(qty))

    # 2. 6 槽在产队列（非绿格离线回退路径按 bldg_in_progress 展开）
    if slot_items is not None:
        queue_slots = tuple(s for s in slot_items if s is not None)
    else:
        expanded: list[str] = []
        for item_name, qty in bldg_in_progress.items():
            expanded.extend([str(item_name)] * max(0, int(qty)))
        queue_slots = tuple(expanded[:DEFAULT_FACTORY_QUEUE_CAPACITY])

    now_scan_ms = ctx.now_ms()
    next_claim_ms = (
        compute_queue_next_claim_at_ms(
            now_ms=now_scan_ms,
            queue_slots=queue_slots,
            slot1_remaining_s=slot1_remaining_s,
            daily=state.daily,
            permanent_instant_items=state.permanent.permanent_instant_items,
            recipes=ctx.recipes,
        )
        if queue_slots
        else None
    )
    state.dynamic.buildings[official_name] = BuildingQueueState(
        official_name=official_name,
        queue_slots=queue_slots,
        slot1_remaining_s=slot1_remaining_s,
        recorded_at_ms=now_scan_ms,
        queue_capacity=DEFAULT_FACTORY_QUEUE_CAPACITY,
        level=level,
        next_claim_at_ms=next_claim_ms,
    )

    # 3. 当日解锁清单
    if bldg_unlocked:
        state.daily.unlocked_items_by_building[official_name] = tuple(
            sorted(str(x) for x in bldg_unlocked)
        )

    # 4. 首遍 HUD 7 行基础原料（含第 7 行「海藻」）同步落盘到动态库存，避免遗漏底层原料
    for mat_name in GATHERABLE_RAW_MATERIALS:
        qty = working_inventory.get(mat_name)
        if qty is not None:
            state.dynamic.stock[mat_name] = max(0, int(qty))
    hud_stock: dict[str, int] = {}
    _merge_hud_basic_materials_into_inventory_fac(ctx, hud_stock)
    state.dynamic.stock.update(hud_stock)


async def _append_observed_instant_items(
    ctx: TaskExecutionContext | CycleContext,
    items: Sequence[str],
) -> None:
    clean_items = sorted({str(x).strip() for x in items if str(x).strip()})
    if not clean_items:
        return
    if ctx.sink is not None:
        saved_ledger = dict(
            await ctx.sink.append_observed_instant_items(
                ctx.account_id,
                clean_items,
                day_key=ctx.day_key,
                now_ms=live_now_ms(ctx),  # type: ignore[arg-type]
            )
        )
        sync_daily_ledger_to_ctx(ctx, saved_ledger)
    else:
        dl = dict(ctx.daily_ledger or {})
        existing = list(dl.get("observedInstantItems") or ())
        merged = sorted(set(existing) | set(clean_items))
        dl["observedInstantItems"] = merged
        sync_daily_ledger_to_ctx(ctx, dl)


def check_recipe_detail_precondition(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    node: RecipeNode | None = None,
    live_calibrated_items: set[str] | None = None,
    working_stock: dict[str, int] | None = None,
    mandatory_gap_ref: dict[str, int] | None = None,
    working_stock_is_raw: bool = False,
) -> Literal["ok", "stock_cap", "shortage", "already_satisfied"]:
    """排产前详情卡实时 OCR 双重准入校验（ADR-0001 / ADR-0027）：实时覆写实机物理 owned 库存真值，库存达上限、刚性缺口已由实机库存满足或原料不足时绝不盲点生产。"""
    detail_lines = ocr_roi(
        ctx,
        frame,
        FACTORY_DETAIL_ROI,
        roi_name="factory_recipe_detail",  # type: ignore[arg-type]
    )
    if not detail_lines:
        detail_lines = ocr_roi(
            ctx,
            frame,
            FACTORY_DETAIL_ROI,
            roi_name="factory_detail",  # type: ignore[arg-type]
        )
    if not detail_lines:
        return "ok"

    ing_names = {ing for ing, _ in node.ingredients} if node is not None else set()

    for line in detail_lines:
        txt = line.text.strip()
        if not txt:
            continue
        stock_m = re.search(r"库存\s*[:：]?\s*(\d+)\s*/\s*(\d+)", txt)
        if stock_m:
            cur_qty = int(stock_m.group(1))
            cap_qty = int(stock_m.group(2))
            is_stock_capped = cap_qty > 0 and cur_qty >= cap_qty
            should_calibrate = node is not None and (
                live_calibrated_items is None
                or node.item not in live_calibrated_items
                or (working_stock_is_raw and is_stock_capped)
            )
            if should_calibrate and node is not None:
                if live_calibrated_items is not None:
                    live_calibrated_items.add(node.item)
                if working_stock is not None:
                    working_stock[node.item] = max(0, cur_qty)
                if ctx.ledger is not None:
                    ctx.observe_live_stock(node.item, cur_qty)
                if mandatory_gap_ref is not None:

                    live_demands, _, _ = extract_order_demands_and_priorities(
                        ctx,
                        raw_inventory=working_stock,
                    )
                    new_net_gap = max(0, int(live_demands.get(node.item, 0)))
                    mandatory_gap_ref[node.item] = new_net_gap
                    if new_net_gap <= 0:
                        return "already_satisfied"
            if is_stock_capped:
                return "stock_cap"
            continue
        if "已达上限" in txt:
            return "stock_cap"
        frac = parse_fraction(txt)
        if frac is not None:
            owned, need = frac
            is_shortage = need > 0 and owned < need
            if node is not None:
                matched_ing = ""
                for cand_ing in ing_names:
                    if cand_ing in txt:
                        matched_ing = cand_ing
                        break
                if not matched_ing and len(node.ingredients) == 1:
                    matched_ing = node.ingredients[0][0]
                should_calibrate_ing = bool(matched_ing) and (
                    live_calibrated_items is None
                    or matched_ing not in live_calibrated_items
                    or (working_stock_is_raw and is_shortage)
                )
                if should_calibrate_ing:
                    if live_calibrated_items is not None:
                        live_calibrated_items.add(matched_ing)
                    if working_stock is not None:
                        working_stock[matched_ing] = max(0, owned)
                    if ctx.ledger is not None:
                        ctx.observe_live_stock(matched_ing, owned)
            if is_shortage:
                return "shortage"
    return "ok"


def _has_ingredients_fac(
    node: RecipeNode,
    stock: Mapping[str, int],
    reserved: Mapping[str, int] | None = None,
) -> bool:
    res_map = reserved or {}
    for ing_name, req_qty in node.ingredients:
        avail = max(0, int(stock.get(ing_name, 0)) - int(res_map.get(ing_name, 0)))
        if avail < req_qty:
            return False
    return True


def _deduct_ingredients_fac(node: RecipeNode, stock: dict[str, int]) -> None:
    for ing_name, req_qty in node.ingredients:
        stock[ing_name] = max(0, stock.get(ing_name, 0) - req_qty)


def _resolve_factory_snapshots_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, FactoryBuildingSnapshot]:
    """优先从共享事实库 `FACT_FACTORY_SNAPSHOT` 读取工厂快照，回退至 `island.factory:produce` 输出。"""
    if getattr(ctx, "fact_store", None) is not None and hasattr(
        ctx.fact_store, "get_value"
    ):
        raw = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw, Mapping) and isinstance(raw.get("factories"), Mapping):
            return dict(raw["factories"])
    out = ctx.get_module_output("island.factory:produce")
    if isinstance(out, Mapping) and isinstance(out.get("factories"), Mapping):
        return dict(out["factories"])
    return {}


def _resolve_unlocked_items_by_building_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, frozenset[str]]:
    """读取工厂快照采得的已解锁绿格单品集（供选种厂三层规划过滤灰格）。"""
    raw_map: Mapping[str, object] | None = None
    if getattr(ctx, "fact_store", None) is not None and hasattr(
        ctx.fact_store, "get_value"
    ):
        raw = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw, Mapping) and isinstance(
            raw.get("unlocked_items_by_building"), Mapping
        ):
            raw_map = raw["unlocked_items_by_building"]
    if raw_map is None:
        out = ctx.get_module_output("island.factory:produce")
        if isinstance(out, Mapping) and isinstance(
            out.get("unlocked_items_by_building"), Mapping
        ):
            raw_map = out["unlocked_items_by_building"]
    result: dict[str, frozenset[str]] = {}
    if raw_map:
        for bldg, items in raw_map.items():
            official = normalize_factory_to_official(str(bldg))
            if not official:
                continue
            result[official] = frozenset(
                str(x).strip() for x in items if str(x).strip()
            )
    return result


def _extract_gap_maps_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, dict[str, int]],
    dict[str, int],
    dict[str, int],
]:
    """从模块需求表返回 `(instant_gaps_by_bldg, long_gaps_by_bldg, farm_seed_demands, all_long_gaps)`。"""

    rows = resolve_active_demand_rows(ctx)
    if not rows:
        return {}, {}, {}, {}
    stock_map = dict(ctx.ledger.stock) if ctx.ledger is not None else {}
    in_prog_map = dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
    plan = compute_factory_demand_plan(
        rows,
        raw_inventory=stock_map,
        in_progress_by_item=in_prog_map,
        recipes=ctx.recipes,
    )
    _, _, instant_set = _resolve_effective_instant_items(ctx)
    inst_by_bldg: dict[str, dict[str, int]] = {}
    long_by_bldg: dict[str, dict[str, int]] = {}
    all_long_gaps: dict[str, int] = {}
    for bldg, bldg_gaps in plan.crafted_by_building.items():
        for item_name, qty in bldg_gaps.items():
            if int(qty) <= 0:
                continue
            if item_name in instant_set:
                bmap = inst_by_bldg.setdefault(bldg, {})
                bmap[item_name] = bmap.get(item_name, 0) + int(qty)
            else:
                all_long_gaps[item_name] = all_long_gaps.get(item_name, 0) + int(qty)
                bmap = long_by_bldg.setdefault(bldg, {})
                bmap[item_name] = bmap.get(item_name, 0) + int(qty)
    seed_demands = extract_farm_seed_demands(rows, plan, ctx.recipes)
    return inst_by_bldg, long_by_bldg, seed_demands, all_long_gaps


def _observed_queue_occupied_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> int:
    """结合视觉 6 槽像素占用（真机图形队列零文字免 OCR）与文字 OCR（兼容离线测试）返回占用槽数。"""
    visual_count = _count_occupied_queue_slots_visual_fac(frame.frame_bgr)
    if _is_live_rhythm_fac(ctx) and _has_visual_queue_slot_cards_fac(frame.frame_bgr):
        return visual_count
    ocr_count = sum(
        parse_named_counts(
            ocr_roi(ctx, frame, FACTORY_QUEUE_ROI, roi_name="factory_queue")  # type: ignore[arg-type]
        ).values()
    )
    return max(ocr_count, visual_count)


def compute_factory_independent_wake_at_ms(
    *,
    now_ms: int,
    earliest_production_ms: int | None,
    fallback_cooldown_s: float = 300.0,
    factory_min_next_visit_at_ms: int | None = None,
    max_single_check_wait_s: float = DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S,
) -> tuple[int, str]:
    """计算工厂单模块独立下次唤醒时刻：`min(max(全厂最早在产完工, 5 分钟底线), 30 分钟单查上限)`，无在产或已过期回退保底 5 分钟。"""
    now_i = int(now_ms)
    fallback_ms = now_i + int(round(max(1.0, float(fallback_cooldown_s)) * 1000.0))
    max_wait_ms = now_i + int(round(max(1.0, float(max_single_check_wait_s)) * 1000.0))
    if earliest_production_ms is not None and not isinstance(
        earliest_production_ms, bool
    ):
        fac_target_ms = int(earliest_production_ms)
        if factory_min_next_visit_at_ms is not None and not isinstance(
            factory_min_next_visit_at_ms, bool
        ):
            fac_target_ms = max(fac_target_ms, int(factory_min_next_visit_at_ms))
        if fac_target_ms > now_i:
            return min(fac_target_ms, max_wait_ms), "factory_shortest"
    return min(fallback_ms, max_wait_ms), "factory_fallback_5m"


def _get_fresh_factory_snapshot_fac(
    ctx: TaskExecutionContext,
) -> dict[str, Any] | None:
    """仅当共享事实库存在同波次新鲜且非空的 `FACT_FACTORY_SNAPSHOT` 时返回副本（软优化）。"""
    fs = getattr(ctx, "fact_store", None)
    if fs is not None and hasattr(fs, "is_fresh") and hasattr(fs, "get_value"):
        now_ms = ctx.now_ms() if callable(getattr(ctx, "now_ms", None)) else 0
        day_key = str(getattr(ctx, "day_key", "") or "")
        if fs.is_fresh(FACT_FACTORY_SNAPSHOT, now_ms=now_ms, day_key=day_key):
            raw = fs.get_value(FACT_FACTORY_SNAPSHOT)
            if (
                isinstance(raw, Mapping)
                and isinstance(raw.get("factories"), Mapping)
                and raw["factories"]
            ):
                return dict(raw)
    return None


def _merge_hud_basic_materials_into_inventory_fac(
    ctx: TaskExecutionContext,
    working_inventory: dict[str, int],
) -> None:
    """将 `FACT_HUD_BASIC_MATERIALS` 中观测到的 7 类基础原料水位软填入 `working_inventory`（不覆盖已有精确账本值）。"""
    fs = ctx.fact_store
    if fs is None or not hasattr(fs, "get_value"):
        return
    raw_materials = fs.get_value(FACT_HUD_BASIC_MATERIALS)
    if not isinstance(raw_materials, Mapping):
        return
    for raw_name, entry in raw_materials.items():
        mat_name = str(raw_name or "").strip()
        if not mat_name or mat_name in working_inventory:
            continue
        qty: int | None = None
        if isinstance(entry, int) and not isinstance(entry, bool):
            qty = entry
        elif isinstance(entry, Mapping):
            raw_qty = entry.get("owned")
            if raw_qty is None:
                raw_qty = entry.get("current")
            if raw_qty is None and bool(entry.get("is_full") or entry.get("isFull")):
                raw_cap = entry.get("cap")
                if raw_cap is not None:
                    raw_qty = raw_cap
            if raw_qty is not None:
                try:
                    qty = int(raw_qty)
                except (TypeError, ValueError):
                    qty = None
        else:
            raw_qty = getattr(entry, "owned", None)
            if raw_qty is None:
                raw_qty = getattr(entry, "current", None)
            if raw_qty is None and bool(getattr(entry, "is_full", False)):
                raw_cap = getattr(entry, "cap", None)
                if raw_cap is not None:
                    raw_qty = raw_cap
            if raw_qty is not None:
                try:
                    qty = int(raw_qty)
                except (TypeError, ValueError):
                    qty = None
        if qty is not None:
            working_inventory[mat_name] = max(0, int(qty))


def resolve_disabled_regular_factories(
    proj: SchedulingProjection,
    *,
    degradation: Any = None,
) -> tuple[str, ...]:
    """返回配置禁用或会话降级的常规生产建筑官方名集合。"""
    disabled: set[str] = set()
    for policy in proj.factory.buildings:
        if policy.special_mode != "regular":
            continue
        if policy.is_disabled_for_regular_restock or not policy.produce_enabled:
            disabled.add(policy.official_name)
    if degradation is not None:
        for policy in proj.factory.buildings:
            if policy.special_mode == "regular" and degradation.is_building_degraded(
                policy.official_name
            ):
                disabled.add(policy.official_name)
    return tuple(sorted(disabled))


def resolve_schedulable_factory_snapshots(
    stage1_factories: Mapping[str, FactoryBuildingSnapshot],
    *,
    proj: SchedulingProjection,
    degradation: Any = None,
) -> list[FactoryBuildingSnapshot]:
    """单源过滤未降级且允许排产的建筑快照列表（供第 0 步预判与 `FactoryProduceTask.enter` 共用）。"""
    fac_proj = proj.factory
    out: list[FactoryBuildingSnapshot] = []
    for name, snap in stage1_factories.items():
        if degradation is not None and degradation.is_building_degraded(name):
            continue
        policy = fac_proj.get_building(name)
        if policy is None or policy.produce_enabled:
            out.append(snap)
    return out


def resolve_regular_targets_from_projection(
    proj: SchedulingProjection,
    recipes: Mapping[str, RecipeNode],
    *,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    degradation: Any = None,
) -> dict[str, int]:
    """将 `SchedulingProjection` 桥接至 `resolve_regular_factory_targets` 单源计算常规厂目标水位。"""
    if not proj.factory.enabled or not proj.factory.produce_enabled:
        return {}
    disabled = resolve_disabled_regular_factories(proj, degradation=degradation)
    fw_stock = (
        int(proj.factory.fresh_water.effective_stock)
        if proj.factory.fresh_water.enabled
        else 0
    )
    return resolve_regular_factory_targets(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled,
        keep_stock=proj.factory.effective_keep_stock,
        fresh_water_stock=fw_stock,
        stock_cap=proj.native_stock_cap,
    )


def resolve_active_demand_rows(
    ctx: TaskExecutionContext | CycleContext,
    *,
    proj: SchedulingProjection | None = None,
) -> tuple[OrderedDemandRow, ...]:
    """从唯一纯被动 `ModuleDemandTable` 读取按 `demandPriority` 排序的活跃需求行（自动透传暂停与降级过滤）。"""
    eff_proj = proj if proj is not None else _resolve_projection_fac(ctx)
    return resolve_active_demand_rows_core(ctx, projection=eff_proj)


def extract_farm_seed_demands(
    demand_rows: Sequence[OrderedDemandRow],
    demand_plan: PriorityDeductedDemandPlan,
    recipes: Mapping[str, RecipeNode],
) -> dict[str, int]:
    """从模块需求表 `farm` 种子行与高优订单展开的农作物地块需求提取选种厂种子需求映射。"""
    farm_direct: dict[str, int] = {}
    for row in demand_rows:
        if row.demand_source != FARM_DEMAND_SOURCE:
            continue
        for item_name, qty in row.demands.items():
            if int(qty) <= 0:
                continue
            node = recipes.get(item_name)
            if node is not None and node.building_official == "选种厂":
                farm_direct[item_name] = farm_direct.get(item_name, 0) + int(qty)

    merged: dict[str, int] = dict(farm_direct)
    for crop_name, plots_needed in demand_plan.crop_plots_needed.items():
        if int(plots_needed) <= 0:
            continue
        crop_node = recipes.get(crop_name)
        if crop_node is None:
            continue
        for ing_name, req_qty in crop_node.ingredients:
            if req_qty <= 0:
                continue
            ing_node = recipes.get(ing_name)
            if ing_node is not None and ing_node.building_official == "选种厂":
                need_seeds = int(plots_needed) * int(req_qty)
                if need_seeds > merged.get(ing_name, 0):
                    merged[ing_name] = need_seeds
    return merged


def extract_order_demands_and_priorities(
    ctx: TaskExecutionContext | CycleContext,
    *,
    raw_inventory: Mapping[str, int] | None = None,
    in_progress_by_item: Mapping[str, int] | None = None,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """从模块需求表提取 `(order_demands, order_item_priority, farm_seed_demands)`。"""
    rows = (
        tuple(demand_rows)
        if demand_rows is not None
        else resolve_active_demand_rows(ctx)
    )
    if not rows:
        return {}, {}, {}
    stock_map: Mapping[str, int] = (
        raw_inventory
        if raw_inventory is not None
        else (ctx.ledger.stock if ctx.ledger is not None else {})
    )
    in_prog_map: Mapping[str, int] = (
        in_progress_by_item
        if in_progress_by_item is not None
        else (ctx.ledger.in_progress if ctx.ledger is not None else {})
    )
    plan = compute_factory_demand_plan(
        rows,
        raw_inventory=stock_map,
        in_progress_by_item=in_prog_map,
        recipes=ctx.recipes,
    )
    order_demands = dict(plan.crafted_net_demands)
    order_item_priority = dict(plan.item_best_priority_rank)
    farm_seed_demands = extract_farm_seed_demands(rows, plan, ctx.recipes)
    return order_demands, order_item_priority, farm_seed_demands


def compute_earliest_factory_wakeup_ms(
    state: AccountFactoryProgressState,
    *,
    extra_wakeups_ms: Sequence[int | None] = (),
) -> int | None:
    """汇总全厂所有非空队列的 `next_claim_at_ms` 及外部等待源，应用工厂 5 分钟循环底线后严格取 `min(...)`（CODING_STANDARDS #5）。"""
    raw_min_visit = getattr(state.dynamic, "min_next_visit_at_ms", None)
    min_visit_ms = (
        int(raw_min_visit)
        if raw_min_visit is not None and not isinstance(raw_min_visit, bool)
        else None
    )
    candidates: list[int] = []
    for bldg in state.dynamic.buildings.values():
        if bldg.queue_slots and bldg.next_claim_at_ms is not None:
            claim_ms = int(bldg.next_claim_at_ms)
            if min_visit_ms is not None:
                claim_ms = max(claim_ms, min_visit_ms)
            candidates.append(claim_ms)
    for w in extra_wakeups_ms:
        if w is not None:
            candidates.append(int(w))
    return min(candidates) if candidates else None


def sync_free_stock_delta_to_raw(
    before_free: Mapping[str, int],
    after_free: Mapping[str, int],
    raw_inventory: dict[str, int],
    *,
    newly_calibrated_items: Collection[str] = (),
    ledger_stock: Mapping[str, int] | None = None,
) -> None:
    """仅按自由工作库存增量（或详情卡新校真总库存）同步回 `raw_inventory`。

    严禁全表按 `raw[k] = free[k] + reserved[k]` 反写，杜绝把已被空厂秒产合法消耗至低于
    `reserved` 的无关物品虚增回 `reserved`。
    """
    calibrated_set = set(newly_calibrated_items)
    all_keys = set(before_free.keys()) | set(after_free.keys()) | calibrated_set
    for key in all_keys:
        before_v = int(before_free.get(key, 0))
        after_v = int(after_free.get(key, 0))
        delta = after_v - before_v
        if delta != 0:
            raw_inventory[key] = max(0, int(raw_inventory.get(key, 0)) + delta)
        elif (
            key in calibrated_set
            and ledger_stock is not None
            and key in ledger_stock
        ):
            # 若详情卡刚校真了某项总库存（但因 raw <= reserved 导致 free 维持 0），直接同步总库存真值
            raw_inventory[key] = max(0, int(ledger_stock[key]))
