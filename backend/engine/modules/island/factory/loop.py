"""工厂单次 HUD 原子进出执行闭环轻量总编排入口（Spec #179 / Issue #182 / ADR-0024）。

执行顺序（单次工厂面板会话内完成，绝不中途退回 HUD）：
- 第 0 步：0 点击跳过门禁短路（同步发布波次级 `FACT_FACTORY_SNAPSHOT`）；
- 第 1 波（`wave1.py`）：首圈绕环（`< 5s` 判空 + 空厂秒产 OCR 复核 + 选种/兵工厂顺手处理）+ 跨厂秒产收敛；
- 第 2 波（`wave2.py`）：纯内存离线规划（统一 `<= 5m` 封顶 + 按时长从短到长）+ 零回头执行 + 非空不变量闭环；
- 第 4 步（`finalize.py`）：离厂唯一 1 次气泡点击 + 落盘三层账本 + 5 分钟底线 + 全厂最早唤醒 + 发布快照。
"""

from __future__ import annotations

from backend.engine.modules.island.factory.layout import FACT_FACTORY_SNAPSHOT
from backend.engine.modules.island.factory.vision import ordered_recipes_for_building
from backend.engine.modules.island.factory.ledger_sync import (
    _factory_loop_direction,
    _resolve_projection_fac,
    _sync_factory_daily_calibration_fac,
)

from collections.abc import Mapping

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EntryVerificationResult,
    FinishScope,
    TaskExecutionDraft,
)
from backend.engine.factory_progress_bridge import (
    persist_factory_progress_state,
    resolve_factory_progress_state,
)
from backend.engine.modules.island.factory.stock_scan import (
    refresh_building_stock_after_claim,
)
from backend.engine.shared.vision_io import raise_if_interrupted
from backend.engine.modules.island.factory.collect_ops import _FactoryRingNavigator
from backend.engine.modules.island.factory.finalize import (
    finalize_step4,
    handle_step0_short_circuit,
)
from backend.engine.modules.island.factory.instant_ops import (
    _has_unrecoverable_base_shortage,  # noqa: F401 - 供单测兼容引用
)
from backend.engine.modules.island.factory.runtime import UnifiedProduceRuntime
from backend.engine.modules.island.factory.wave1 import (
    run_wave1_ring_and_instant_convergence,
)
from backend.engine.modules.island.factory.wave2 import (
    _ProjectedQueueSnapshot,  # noqa: F401 - 供单测兼容引用
    _collect_short_non_empty_buildings,  # noqa: F401 - 供单测兼容引用
    _project_non_empty_queue_at,  # noqa: F401 - 供单测兼容引用
    run_wave2_offline_plan_and_execute,
)
from backend.vision.ports import CapturedFrame




async def execute_unified_factory_produce(
    ctx: TaskExecutionContext,
    *,
    entry: EntryVerificationResult,
    task_id: str,
) -> TaskExecutionDraft:
    """执行单次 HUD 进出原子工厂闭环（Wave 1 -> 纯内存离线规划 -> Wave 2 -> 收工发布快照）。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    proj = _resolve_projection_fac(ctx)
    state = resolve_factory_progress_state(ctx)
    _sync_factory_daily_calibration_fac(ctx, state)

    ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
    short_circuit_kind = str(ps.get("short_circuit") or "")

    # 第 0 步：0 点击跳过分支（同步发布波次级 FACT_FACTORY_SNAPSHOT）
    if short_circuit_kind in ("progress_skip", "full_slots"):
        return await handle_step0_short_circuit(
            ctx,
            state,
            ps=ps,
            short_circuit_kind=short_circuit_kind,
            task_id=task_id,
        )

    initial_entry_p: tuple[CapturedFrame, str | None, int | None, str] | None = ps.get(
        "initial_entry"
    )
    if initial_entry_p is None:
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="工厂排产未获取到进场面板会话",
        )

    runtime = UnifiedProduceRuntime(ctx, proj=proj, state=state, task_id=task_id)
    snap_fact_val = (
        ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if ctx.fact_store is not None
        else None
    )
    initial_ring_order: tuple[str, ...] = (
        tuple(str(b) for b in snap_fact_val.get("visited_buildings", ()) if b)
        if isinstance(snap_fact_val, Mapping)
        else ()
    )

    def _handle_after_claim(nav: _FactoryRingNavigator) -> None:
        bldg_name = nav.building
        if not bldg_name:
            return
        runtime.any_claimed_freed = True
        runtime.update_building_result(bldg_name, claimed_freed_storage=True)
        bldg_recipes = ordered_recipes_for_building(runtime.ctx.recipes, bldg_name)
        refreshed_frame, refreshed_map, refreshed_cap = (
            refresh_building_stock_after_claim(
                runtime.ctx,
                nav.frame,
                official_name=bldg_name,
                ordered_recipes=bldg_recipes,
                level=nav.level,
                state=runtime.state,
                raw_inventory=runtime.raw_inventory,
                label_prefix="task_produce",
                allow_detail_fallback=False,
            )
        )
        nav.frame = refreshed_frame
        runtime.record_building_stock_snapshot(bldg_name, refreshed_map, refreshed_cap)
        persist_factory_progress_state(runtime.ctx, runtime.state)

    # 离厂单次收气泡与零途经补产契约（ADR-0024）：不注册 on_pass_building
    navigator = _FactoryRingNavigator(
        ctx,
        initial_frame=initial_entry_p[0],
        initial_building=initial_entry_p[1],
        initial_level=initial_entry_p[2],
        initial_raw_title=initial_entry_p[3],
        loop_direction=_factory_loop_direction(ctx),
        proj=proj,
        ring_order=initial_ring_order,
        on_after_claim=_handle_after_claim,
        on_pass_building=None,
    )

    # 第 1 波：首圈全厂巡检（< 5s 判空 + 空厂秒产 OCR 复核 + 选种/兵工厂原地处理）+ 跨厂秒产收敛
    await run_wave1_ring_and_instant_convergence(runtime, navigator)

    # 第 2 波：面板内纯内存离线规划 + 按时长从短到长零回头执行 + 非空不变量闭环
    if not runtime.preempted_now and not runtime.no_change_limit_hit:
        run_wave2_offline_plan_and_execute(runtime, navigator)

    # 第 4 步：离厂唯一 1 次收气泡、落盘三层账本、独立发布波次快照与定点唤醒
    return await finalize_step4(runtime, navigator)
