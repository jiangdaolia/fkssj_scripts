"""ADR-0014 双通道双向依赖内核、统一资源请求插队、作用域前置事实账本与去硬编码调度接入测试（#109）。"""

from __future__ import annotations

import pytest

from backend.engine.core.contracts import (
    BaseGameplayModule,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskRole,
)
from backend.engine.core.ledger import SharedResourceLedger, UnsatisfiableReason
from backend.engine.core.registry import ModuleRegistry
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle


def _build_economy_config() -> dict:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["orderEnabled"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    return cfg


def test_unified_resource_request_queue_priority_inheritance_and_non_reservation_protection() -> None:
    """Slice 1: 非消费角色（产供/自定义）可提交资源请求；优先级继承严格封顶 P1 插队；默认不锁仓绝不阻塞高优订单自由库存；增量回写自动唤醒且 6 类原因码静默收敛。"""

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    class CargoMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易泊位1",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=11,
                    priority_group="island.cargo",
                    demand_source="trade",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                ),
            ),
        )

    class FarmMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.farm", target_card="农田")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:replant",
                    display_name="农田补种",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    supplies_categories=("crop",),
                    leaves_clean_hud=False,
                ),
            ),
        )

    class FactoryMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.factory", target_card="工厂")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=30,
                    supplies_categories=("crafted",),
                    leaves_clean_hud=False,
                ),
            ),
        )

    class CustomUrgentP0Mod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="custom.urgent", target_card="世界")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="custom.urgent:event",
                    display_name="强时效事件备料",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=5,
                    leaves_clean_hud=False,
                ),
            ),
        )

    class CustomLowMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="custom.low", target_card="世界")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="custom.low:sidequest",
                    display_name="低优支线备料",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P2,
                    default_order=1,  # default_order 更小，但无 P1 继承，应被继承至 P1 的农田补种插队
                    leaves_clean_hud=False,
                ),
            ),
        )

    reg = ModuleRegistry([CargoMod(), FarmMod(), FactoryMod(), CustomUrgentP0Mod(), CustomLowMod()])
    cfg = _build_economy_config()
    # 将贸易泊位显式配置为 P0，验证农田补种经其继承的档位仍严格封顶 P1，绝不越过 P0 强时效事件
    cfg["basic"]["taskPriorities"] = {
        "P0": ["island.cargo", "custom.urgent:event"],
        "P1": [],
        "P2": ["custom.low:sidequest", "island.farm:replant", "island.factory:produce"],
        "P3": [],
    }
    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    ledger.set_inventory_snapshot(
        stock={"木板": 2, "玉米种子": 2, "绿洲原种": 2000},
        in_progress={},
    )
    ledger.mark_fresh()

    # 1. P0 消费订单需要 玉米(农田供给) + 木板(高优锁仓)
    ledger.set_task_demands(
        "island.cargo:berth_1",
        {"玉米": 5, "木板": 2},
        require_full_completion=True,
    )
    # 2. P0 自定义强时效任务需要 烤鱼（默认 establishes_reservation=False）
    ledger.submit_resource_request("custom.urgent:event", {"烤鱼": 1})
    # 3. P2 自定义低优任务（default_order=1 更靠前）也索要 玉米种子 与 木板（默认不锁仓）
    ledger.submit_resource_request("custom.low:sidequest", {"玉米种子": 2, "木板": 2})
    # 4. P2 产供任务 island.farm:replant（default_order=20 更靠后）因被 P0 贸易订单的 玉米 缺口驱动，
    #    登记 玉米种子 请求（默认 establishes_reservation=False）
    ledger.submit_resource_request("island.farm:replant", {"玉米种子": 2})

    requests = ledger.active_resource_requests()
    order_ids = [r.task_id for r in requests]
    req_by_id = {r.task_id: r for r in requests}

    # 优先级插队验证：
    # - P0 贸易订单 & P0 强时效事件稳居 P0（农田继承严格封顶 P1，绝不越过 custom.urgent:event）
    # - 农田补种因承接贸易订单玉米缺口继承至 P1，自动插队至 P2 的 custom.low:sidequest 之前
    assert req_by_id["island.cargo:berth_1"].effective_tier is PriorityTier.P0
    assert req_by_id["custom.urgent:event"].effective_tier is PriorityTier.P0
    assert req_by_id["island.farm:replant"].own_tier is PriorityTier.P2
    assert req_by_id["island.farm:replant"].effective_tier is PriorityTier.P1
    assert req_by_id["custom.low:sidequest"].effective_tier is PriorityTier.P2
    assert order_ids.index("custom.urgent:event") < order_ids.index("island.farm:replant")
    assert order_ids.index("island.farm:replant") < order_ids.index("custom.low:sidequest")

    # 预留与自由库存保护验证：
    # - 中游/低优请求默认 establishes_reservation=False，不写入 total_reserved
    # - 高优贸易订单独占锁定 2 块木板，低优请求完全不阻塞高优订单自由库存
    # - 插队后的农田补种优先分得 2 个玉米种子（可直接唤醒），低优支线玉米种子仍未满足
    assert req_by_id["island.farm:replant"].establishes_reservation is False
    assert req_by_id["custom.low:sidequest"].establishes_reservation is False
    assert ledger.gap_plan is not None
    assert ledger.gap_plan.reservations_by_source["island.cargo:berth_1"] == {"木板": 2}
    assert "island.farm:replant" not in ledger.gap_plan.reservations_by_source
    assert "custom.low:sidequest" not in ledger.gap_plan.reservations_by_source
    assert ledger.should_wake_requester("island.farm:replant") is True
    assert ledger.should_wake_requester("custom.low:sidequest") is False

    # 5. 当库存耗尽且上游补产回写增量后，等待中的产供任务自动满足唤醒条件
    ledger.set_inventory_snapshot(stock={"木板": 2, "玉米种子": 0, "绿洲原种": 2000})
    assert ledger.should_wake_requester("island.farm:replant") is False
    assert ledger.gap_plan is not None
    assert ledger.gap_plan.factory_net_gaps.get("玉米种子", 0) >= 2
    assert ledger.requester_unmet_reasons("island.farm:replant") == {"玉米种子": "awaiting_supply"}

    ledger.record_stock_delta({"玉米种子": 2})
    assert ledger.should_wake_requester("island.farm:replant") is True

    # 6. 上游受限原料耗尽（绿洲原种=0）时落入 RESTRICTED_RAW 静默收敛
    ledger.set_inventory_snapshot(stock={"木板": 2, "玉米种子": 0, "绿洲原种": 0})
    assert ledger.requester_unmet_reasons("island.farm:replant") == {
        "玉米种子": UnsatisfiableReason.RESTRICTED_RAW.value
    }
    assert ledger.is_requester_deadlocked_for_wave("island.farm:replant") is True


async def test_fact_store_scopes_builtin_zero_click_hud_provider_and_hard_soft_checks() -> None:
    """Slice 2: FactStore 支持 WAVE/DAILY 作用域精确失效；内置零点击 HUD 提供者复用干净帧产出顶栏与7行原料；硬/软依赖校验符合契约。"""
    import numpy as np

    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.contracts import FactRequirement, FactScope
    from backend.engine.core.fact_store import (
        BUILTIN_HUD_BASELINE_PROVIDER_ID,
        FACT_HUD_BASIC_MATERIALS,
        FACT_HUD_TOP_BAR,
        FactStore,
    )
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    # 1. WAVE vs DAILY 作用域失效语义
    day1_ms = 1_765_800_000_000  # 2025-12-15T20:00:00+08:00
    day2_ms = day1_ms + 5 * 3600 * 1000  # 2025-12-16T01:00:00+08:00 (跨 Asia/Shanghai 00:00)
    store = FactStore.with_builtin_providers(day_key="2025-12-15", epoch="ep-1")
    store.set_fact("island.farm:plots", {"empty": 3}, scope=FactScope.WAVE, observed_at_ms=day1_ms)
    store.set_fact(
        "island.basic:fixed_reduction",
        {"seconds": 120},
        scope=FactScope.DAILY,
        observed_at_ms=day1_ms,
        day_key="2025-12-15",
    )
    assert store.is_fresh("island.farm:plots", now_ms=day1_ms) is True
    assert store.is_fresh("island.basic:fixed_reduction", now_ms=day1_ms) is True

    # 波次休眠/护栏恢复仅清 WAVE，保留同日 DAILY
    removed_wave = store.invalidate_scope(FactScope.WAVE)
    assert "island.farm:plots" in removed_wave
    assert store.is_fresh("island.farm:plots", now_ms=day1_ms) is False
    assert store.is_fresh("island.basic:fixed_reduction", now_ms=day1_ms) is True
    assert store.get_value("island.basic:fixed_reduction") == {"seconds": 120}

    # 跨 Asia/Shanghai 00:00 同步标脏 WAVE 与 DAILY
    store.set_fact("island.farm:plots", {"empty": 2}, scope=FactScope.WAVE, observed_at_ms=day1_ms)
    removed_cross_day = store.invalidate_for_day("2025-12-16")
    assert "island.farm:plots" in removed_cross_day
    assert "island.basic:fixed_reduction" in removed_cross_day
    assert store.is_fresh("island.farm:plots", now_ms=day2_ms) is False
    assert store.is_fresh("island.basic:fixed_reduction", now_ms=day2_ms) is False

    # 即使未显式调用 invalidate_for_day，查询传入次日 now_ms 也绝不把昨日 DAILY 当作新鲜真值
    store.set_fact(
        "island.basic:fixed_reduction",
        {"seconds": 60},
        scope=FactScope.DAILY,
        observed_at_ms=day1_ms,
        day_key="2025-12-15",
    )
    assert store.is_fresh("island.basic:fixed_reduction", now_ms=day2_ms) is False

    # 2. 内置零点击 HUD 提供者：复用入场干净主界面帧产出 hud.top_bar + hud.basic_materials（零点击、零多余截帧）
    tpl_store = VisionTemplateStore()
    clean_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        clean_bgr[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr

    bundle = build_offline_platform_ports(frames=[clean_bgr], template_store=tpl_store)
    bundle.ocr.register(
        None,
        "top_bar",
        [
            OcrLine(text="12.5万", bbox=(20, 10, 80, 30), confidence=0.95),
            OcrLine(text="320", bbox=(120, 10, 160, 30), confidence=0.95),
        ],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine(text="100", bbox=(20, 8, 60, 22), confidence=0.95),
            OcrLine(text="已满仓", bbox=(20, 44, 80, 58), confidence=0.95),
            OcrLine(text="250", bbox=(20, 80, 60, 94), confidence=0.95),
            OcrLine(text="300", bbox=(20, 116, 60, 130), confidence=0.95),
            OcrLine(text="400", bbox=(20, 152, 60, 166), confidence=0.95),
            OcrLine(text="500", bbox=(20, 188, 60, 202), confidence=0.95),
            OcrLine(text="600", bbox=(20, 224, 60, 238), confidence=0.95),
        ],
    )
    entry_frame = bundle.ports.window.capture_frame()
    captures_before = bundle.window.capture_count

    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-hud",
        ports=bundle.ports,
        fact_store=store,
        now_ms=day1_ms,
    )
    mat_rec = await store.ensure_fact(FACT_HUD_BASIC_MATERIALS, ctx, hud_frame=entry_frame)
    assert mat_rec is not None
    assert mat_rec.scope is FactScope.WAVE
    assert mat_rec.producer_task_id == BUILTIN_HUD_BASELINE_PROVIDER_ID
    assert store.is_fresh(FACT_HUD_TOP_BAR, now_ms=day1_ms) is True
    assert store.is_fresh(FACT_HUD_BASIC_MATERIALS, now_ms=day1_ms) is True
    assert len(mat_rec.value) == 7
    # 严格零点击 & 严格复用 entry_frame 未触发多余截帧
    assert bundle.raw_input.clicks == ()
    assert bundle.window.capture_count == captures_before

    # 3. 硬/软依赖校验：提供者不可用时硬依赖阻塞、软依赖不阻塞
    store.invalidate_scope(FactScope.WAVE)
    store.mark_provider_unavailable(BUILTIN_HUD_BASELINE_PROVIDER_ID, reason="provider_disabled")
    hard_check = store.check_requirements((FactRequirement(FACT_HUD_BASIC_MATERIALS, hard=True),))
    assert hard_check.is_hard_blocked is True
    assert FACT_HUD_BASIC_MATERIALS in hard_check.missing_hard_blocked

    soft_check = store.check_requirements((FactRequirement(FACT_HUD_BASIC_MATERIALS, hard=False),))
    assert soft_check.is_hard_blocked is False
    assert soft_check.can_proceed_now is True
    assert FACT_HUD_BASIC_MATERIALS in soft_check.missing_soft


async def test_scheduler_wakes_non_consumer_resource_requester_and_converges_on_deadlock(
    tmp_path,
) -> None:
    """Slice 3: 非消费任务（如农田补种）经统一资源请求进入 waiting_resource，上游工厂回写增量后自动唤醒（零 _scheduler 私调）；上游无进展时静默收敛防死循环。"""
    from backend.engine.core.context import CycleContext
    from backend.engine.core.contracts import (
        TaskExecutionOutcome,
        TaskState,
    )
    from backend.engine.core.scheduler import TaskScheduler
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "slice3.db")
    sink = EngineSink(store)
    cfg = _build_economy_config()
    acc = store.create_account(
        nickname="双向资源唤醒测试",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="slice-3",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )

    trace: list[str] = []

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    def _exec_cargo(ctx: CycleContext) -> TaskExecutionOutcome:
        task_id = "island.cargo:berth_1"
        trace.append(task_id)
        if ctx.ledger.stock.get("玉米", 0) >= 5:
            ctx.ledger.record_stock_delta({"玉米": -5})
            return TaskExecutionOutcome.completed(made_progress=True)
        ctx.ledger.set_task_demands(task_id, {"玉米": 5}, require_full_completion=True)
        return TaskExecutionOutcome.waiting_resource()

    def _exec_farm(ctx: CycleContext) -> TaskExecutionOutcome:
        task_id = "island.farm:replant"
        trace.append(task_id)
        if ctx.ledger.stock.get("玉米种子", 0) < 2:
            # 严禁偷调 ctx.ledger._scheduler，仅声明统一资源请求并转入 waiting_resource
            ctx.ledger.submit_resource_request(task_id, {"玉米种子": 2})
            return TaskExecutionOutcome.waiting_resource(wait_summary="缺玉米种子")
        ctx.ledger.record_stock_delta({"玉米种子": -2, "玉米": 5})
        return TaskExecutionOutcome.completed(made_progress=True)

    factory_can_produce = {"ok": True}

    def _exec_factory(ctx: CycleContext) -> TaskExecutionOutcome:
        task_id = "island.factory:produce"
        trace.append(task_id)
        if factory_can_produce["ok"] and ctx.ledger.gap_plan.factory_net_gaps.get("玉米种子", 0) > 0:
            ctx.ledger.record_stock_delta({"玉米种子": 2})
            return TaskExecutionOutcome.completed(made_progress=True)
        return TaskExecutionOutcome.completed(made_progress=False)

    class CargoMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易泊位1",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=11,
                    priority_group="island.cargo",
                    demand_source="trade",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_cargo,
            ),
        )

    class FarmMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.farm", target_card="农田")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:replant",
                    display_name="农田补种",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    supplies_categories=("crop",),
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_farm,
            ),
        )

    class FactoryMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.factory", target_card="工厂")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=30,
                    supplies_categories=("crafted",),
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_factory,
            ),
        )

    reg = ModuleRegistry([CargoMod(), FarmMod(), FactoryMod()])
    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    ledger.set_inventory_snapshot(stock={"玉米": 0, "玉米种子": 0, "绿洲原种": 2000})
    ledger.mark_fresh()
    now_ms = 1_765_800_000_000
    scheduler = TaskScheduler(registry=reg, ledger=ledger, clock_fn=lambda: now_ms)
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-slice3",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=now_ms,
        ledger=ledger,
    )
    await scheduler.hydrate(ctx)

    # Step 1: berth_1 缺玉米 -> waiting_resource
    r1 = await scheduler.step_once(ctx)
    assert r1 is not None and r1.task_id == "island.cargo:berth_1"
    assert scheduler.get_task_view("island.cargo:berth_1").state is TaskState.WAITING

    # Step 2: farm:replant 缺玉米种子 -> 提交统一资源请求 -> waiting_resource
    r2 = await scheduler.step_once(ctx)
    assert r2 is not None and r2.task_id == "island.farm:replant"
    assert scheduler.get_task_view("island.farm:replant").state is TaskState.WAITING
    assert scheduler.get_task_view("island.farm:replant").reason == "waiting_resource"

    # Step 3: factory:produce 补产 2 玉米种子回写增量 -> 农田自动唤醒为 READY
    r3 = await scheduler.step_once(ctx)
    assert r3 is not None and r3.task_id == "island.factory:produce"
    assert scheduler.get_task_view("island.farm:replant").state is TaskState.READY

    # Step 4-5: farm:replant 补种产玉米 -> berth_1 唤醒履约 -> 队列静止
    rest = await scheduler.drain_until_quiescent(ctx, max_steps=10)
    assert [r.task_id for r in rest] == ["island.farm:replant", "island.cargo:berth_1"]
    assert scheduler.is_quiescent is True
    assert scheduler.get_task_view("island.farm:replant").state is TaskState.FINISHED
    assert scheduler.get_task_view("island.cargo:berth_1").state is TaskState.FINISHED
    assert ledger.has_active_declaration("island.farm:replant") is False

    # Case B: 上游无进展时（factory 返回 made_progress=False）静默收敛不死循环
    factory_can_produce["ok"] = False
    trace.clear()
    scheduler.on_wake_tick(now_ms=now_ms + 600_000, is_regular_wake=True, ctx=ctx)
    ledger.set_inventory_snapshot(stock={"玉米": 0, "玉米种子": 0, "绿洲原种": 2000})
    ledger.mark_fresh()
    records = await scheduler.drain_until_quiescent(ctx, max_steps=20)
    assert len(records) <= 4
    assert scheduler.is_quiescent is True
    farm_view = scheduler.get_task_view("island.farm:replant")
    assert farm_view.state is TaskState.WAITING
    assert farm_view.unmet_reasons.get("玉米种子") == UnsatisfiableReason.NO_PROGRESS.value


async def test_scheduler_fact_gating_hard_soft_degradation_scope_invalidation_and_entry_frame_reuse(
    tmp_path,
) -> None:
    """Slice 4: 调度器按需补齐内置零点击 HUD 事实（复用 entry_gate 干净帧）；提供者关闭或降级时硬依赖安全阻塞、软依赖按保守默认继续；休眠/护栏/跨日自动标脏 WAVE/DAILY。"""
    import numpy as np

    from backend.engine.core.context import CycleContext, TaskExecutionContext
    from backend.engine.core.contracts import (
        ActionEvidence,
        BaseAutonomousTask,
        EntryVerificationResult,
        FactProvision,
        FactRequirement,
        FactScope,
        TaskExecutionDraft,
        TaskState,
    )
    from backend.engine.core.fact_store import (
        FACT_HUD_BASIC_MATERIALS,
        FACT_HUD_TOP_BAR,
        FactStore,
    )
    from backend.engine.core.scheduler import TaskScheduler
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store_db = StateStore(tmp_path / "slice4.db")
    sink = EngineSink(store_db)
    cfg = _build_economy_config()
    acc = store_db.create_account(
        nickname="事实账本门控测试",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="slice-4",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )

    tpl_store = VisionTemplateStore()
    clean_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        clean_bgr[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr

    bundle = build_offline_platform_ports(frames=[clean_bgr], template_store=tpl_store)
    bundle.ocr.register(
        None,
        "top_bar",
        [
            OcrLine(text="5万", bbox=(20, 10, 80, 30), confidence=0.95),
            OcrLine(text="200", bbox=(120, 10, 160, 30), confidence=0.95),
        ],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine(text="100", bbox=(20, 8, 60, 22), confidence=0.95),
            OcrLine(text="200", bbox=(20, 44, 60, 58), confidence=0.95),
            OcrLine(text="300", bbox=(20, 80, 60, 94), confidence=0.95),
            OcrLine(text="400", bbox=(20, 116, 60, 130), confidence=0.95),
            OcrLine(text="500", bbox=(20, 152, 60, 166), confidence=0.95),
            OcrLine(text="600", bbox=(20, 188, 60, 202), confidence=0.95),
            OcrLine(text="700", bbox=(20, 224, 60, 238), confidence=0.95),
        ],
    )

    provider_should_fail = {"fail": False}
    observed_in_downstream: dict[str, object] = {}

    class CalibrationProviderTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.calib:run",
            display_name="每日校准提供者",
            role=TaskRole.BOOTSTRAP,
            default_order=10,
            finish_scope=FinishScope.DAILY,
            provides_facts=(
                FactProvision("custom.calib:reduction", scope=FactScope.DAILY),
            ),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            if provider_should_fail["fail"]:
                raise RuntimeError("calibration ocr boom")
            ctx.fact_store.set_fact(
                "custom.calib:reduction",
                {"seconds": 90},
                scope=FactScope.DAILY,
                producer_task_id=self.descriptor.task_id,
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="calib", delta=90),),
            )

    class HardConsumerTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.hard:run",
            display_name="硬依赖任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P1,
            default_order=10,
            requires_facts=(
                FactRequirement(FACT_HUD_BASIC_MATERIALS, hard=True),
                FactRequirement("custom.calib:reduction", hard=True),
            ),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            observed_in_downstream["hard_hud"] = ctx.fact_store.get_value(FACT_HUD_BASIC_MATERIALS)
            observed_in_downstream["hard_calib"] = ctx.fact_store.get_value("custom.calib:reduction")
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                verified_noop=True,
                verified_noop_reason="hard facts verified",
            )

    class SoftConsumerTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.soft:run",
            display_name="软依赖任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=20,
            requires_facts=(
                FactRequirement("custom.calib:reduction", hard=False),
            ),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            val = ctx.fact_store.get_value("custom.calib:reduction", default={"seconds": 0})
            observed_in_downstream["soft_calib"] = val
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                verified_noop=True,
                verified_noop_reason="soft fallback ok",
            )

    reg = ModuleRegistry()
    reg.register_task_unit(CalibrationProviderTask(), module_id="custom.calib")
    reg.register_task_unit(HardConsumerTask(), module_id="custom.hard")
    reg.register_task_unit(SoftConsumerTask(), module_id="custom.soft")

    now_ms = [1_765_800_000_000]  # 2025-12-15T20:00:00+08:00
    proj = project_scheduling_config(cfg, module_registry=reg)
    fact_store = FactStore.with_builtin_providers(
        day_key="2025-12-15",
        epoch="ep-slice4",
        clock_fn=lambda: now_ms[0],
    )
    scheduler = TaskScheduler(
        registry=reg,
        fact_store=fact_store,
        clock_fn=lambda: now_ms[0],
    )
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-slice4",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        now_ms=now_ms[0],
        clock_fn=lambda: now_ms[0],
        fact_store=fact_store,
    )
    await scheduler.hydrate(ctx)

    # 1. 硬依赖 custom.calib:reduction 未就绪 -> 调度器自动先派发提供者 custom.calib:run
    r1 = await scheduler.step_once(ctx)
    assert r1 is not None and r1.task_id == "custom.calib:run"
    assert fact_store.is_fresh("custom.calib:reduction", now_ms=now_ms[0]) is True

    # 2. 派发 custom.hard:run -> entry_gate 干净帧被内置零点击提供者复用自动补齐 hud.basic_materials + hud.top_bar（零点击）
    r2 = await scheduler.step_once(ctx)
    assert r2 is not None and r2.task_id == "custom.hard:run"
    assert observed_in_downstream["hard_calib"] == {"seconds": 90}
    assert isinstance(observed_in_downstream["hard_hud"], dict)
    assert len(observed_in_downstream["hard_hud"]) == 7
    assert fact_store.is_fresh(FACT_HUD_TOP_BAR, now_ms=now_ms[0]) is True
    assert bundle.raw_input.clicks == ()

    r3 = await scheduler.step_once(ctx)
    assert r3 is not None and r3.task_id == "custom.soft:run"
    assert observed_in_downstream["soft_calib"] == {"seconds": 90}

    # 3. 常规休眠唤醒与护栏恢复：仅标脏 WAVE（hud.*），保留同日 DAILY（custom.calib:reduction）
    scheduler.on_wake_tick(now_ms=now_ms[0] + 600_000, is_regular_wake=True, ctx=ctx)
    assert fact_store.is_fresh(FACT_HUD_BASIC_MATERIALS) is False
    assert fact_store.is_fresh("custom.calib:reduction") is True

    fact_store.set_fact("temp.wave", 1, scope=FactScope.WAVE)
    scheduler.on_guard_recovered(now_ms=now_ms[0] + 700_000, ctx=ctx)
    assert fact_store.is_fresh("temp.wave") is False
    assert fact_store.is_fresh("custom.calib:reduction") is True

    # 4. 跨 Asia/Shanghai 00:00：WAVE 与 DAILY 全部标脏；若提供者本次执行降级，硬依赖安全阻塞，软依赖以保守默认值继续执行！
    now_ms[0] += 5 * 3600 * 1000  # 2025-12-16T01:00:00+08:00
    ctx.day_key = "2025-12-16"
    provider_should_fail["fail"] = True
    observed_in_downstream.clear()
    scheduler.on_wake_tick(now_ms=now_ms[0], is_regular_wake=True, ctx=ctx)
    assert fact_store.is_fresh("custom.calib:reduction", now_ms=now_ms[0]) is False

    records = await scheduler.drain_until_quiescent(ctx, max_steps=10)
    executed_ids = [r.task_id for r in records]
    assert "custom.calib:run" in executed_ids
    assert "custom.hard:run" not in executed_ids  # 硬依赖因提供者降级被安全阻塞，绝不带缺失事实执行
    assert "custom.soft:run" in executed_ids  # 软依赖按保守默认值继续完成
    assert observed_in_downstream["soft_calib"] == {"seconds": 0}
    assert scheduler.get_task_view("custom.calib:run").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("custom.hard:run").state is TaskState.WAITING
    assert scheduler.get_task_view("custom.soft:run").state is TaskState.FINISHED
    assert scheduler.is_quiescent is True


async def test_scheduler_panel_group_merges_ready_siblings_and_judges_independently(
    tmp_path,
) -> None:
    """Slice 5: 显式 panel_group 在调度器完整波次内自动收集全部 READY 兄弟合并进场（排除暂停/等待兄弟），逐任务独立走完三档正交证据裁决并更新各自五态。"""
    import numpy as np

    from backend.engine.core.context import CycleContext, TaskExecutionContext
    from backend.engine.core.contracts import (
        ActionEvidence,
        BaseAutonomousTask,
        DailyExhaustionEvidence,
        EntryVerificationResult,
        TaskExecutionDraft,
        TaskOutcomeStatus,
        TaskState,
        WithdrawReason,
    )
    from backend.engine.core.scheduler import TaskScheduler
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store_db = StateStore(tmp_path / "slice5.db")
    sink = EngineSink(store_db)
    cfg = _build_economy_config()
    acc = store_db.create_account(
        nickname="同面板共享会话测试",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="slice-5",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )

    tpl_store = VisionTemplateStore()
    clean_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        clean_bgr[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    panel_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), (20, 40, 80), dtype=np.uint8)

    # 帧序：entry_gate(clean) -> withdraw 首帧检(panel，触发 withdraw) -> exit_gate(clean)
    bundle = build_offline_platform_ports(
        frames=[clean_bgr, panel_bgr, clean_bgr],
        template_store=tpl_store,
    )

    enter_calls: list[tuple[str, tuple[str, ...]]] = []
    withdraw_calls: list[tuple[str, WithdrawReason]] = []
    berth2_daily_committed = {"committed": False}

    class _BerthTask(BaseAutonomousTask):
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.descriptor = TaskDescriptor(
                task_id=f"island.cargo:berth_{idx}",
                display_name=f"贸易泊位{idx}",
                group_display_name="贸易订单",
                role=TaskRole.CONSUMER,
                default_tier=PriorityTier.P1,
                default_order=10 + idx,
                priority_group=f"island.cargo:berth_{idx}",
                panel_group="island.cargo",
                demand_source="trade",
                establishes_reservation=True,
                leaves_clean_hud=True,
                preemptible=True,
            )

        async def enter(
            self,
            ctx: TaskExecutionContext,
            *,
            session=None,
        ) -> EntryVerificationResult:
            _ = ctx
            enter_calls.append(
                (self.descriptor.task_id, session.all_task_ids if session is not None else ())
            )
            return EntryVerificationResult.ok(target_name="贸易港口", matched_anchors=("cargo_title",))

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = entry
            assert session is not None and session.allow_panel_batch is True
            peer_drafts: dict[str, TaskExecutionDraft] = {}
            if "island.cargo:berth_2" in session.peer_task_ids:
                # 兄弟 2：OCR 空读妄图标 daily，必须被内核独立裁决拦截为 DEGRADED 且不落库
                peer_drafts["island.cargo:berth_2"] = TaskExecutionDraft.completed(
                    finish_scope=FinishScope.DAILY,
                    daily_exhaustion=DailyExhaustionEvidence(
                        kind="ocr_text",
                        ocr_empty=True,
                        verified_on_target=True,
                    ),
                    daily_commit_fn=lambda: berth2_daily_committed.__setitem__("committed", True),
                )
            if "island.cargo:berth_3" in session.peer_task_ids:
                ctx.ledger.set_task_demands(
                    "island.cargo:berth_3", {"木板": 4}, require_full_completion=True
                )
                peer_drafts["island.cargo:berth_3"] = TaskExecutionDraft.waiting_resource(
                    wait_summary="缺木板×4"
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(
                    ActionEvidence(kind="crate_loaded", before=0, after=1, delta=1),
                ),
                peer_drafts=peer_drafts,
            )

        async def withdraw(
            self,
            ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            _ = (ctx, session)
            withdraw_calls.append((self.descriptor.task_id, reason))

    class CargoPanelHost(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (_BerthTask(1), _BerthTask(2), _BerthTask(3), _BerthTask(4))

    reg = ModuleRegistry([CargoPanelHost()])
    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    ledger.set_inventory_snapshot(stock={"木板": 0})
    ledger.mark_fresh()
    now_ms = 1_765_800_000_000
    scheduler = TaskScheduler(registry=reg, ledger=ledger, clock_fn=lambda: now_ms)
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-slice5",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        now_ms=now_ms,
        ledger=ledger,
    )
    await scheduler.hydrate(ctx, paused_targets=("island.cargo:berth_4",))

    rec = await scheduler.step_once(ctx)
    assert rec is not None
    assert rec.task_id == "island.cargo:berth_1"
    assert rec.pipeline_report is not None

    # 1. 合并进场与撤退各仅调用 1 次，且严格排除了已暂停的 berth_4
    assert len(enter_calls) == 1
    assert enter_calls[0] == (
        "island.cargo:berth_1",
        ("island.cargo:berth_1", "island.cargo:berth_2", "island.cargo:berth_3"),
    )
    assert len(withdraw_calls) == 1
    assert withdraw_calls[0] == ("island.cargo:berth_1", WithdrawReason.COMPLETED)
    assert rec.pipeline_report.withdraw_called is True
    assert rec.pipeline_report.exit_gate_fallback_used is False

    # 2. 三个就绪兄弟逐任务独立裁决、五态互不污染
    assert rec.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rec.outcome.made_progress is True
    assert scheduler.get_task_view("island.cargo:berth_1").state is TaskState.FINISHED

    assert rec.outcome.peer_outcomes["island.cargo:berth_2"].status is TaskOutcomeStatus.DEGRADED
    assert rec.pipeline_report.peer_reports["island.cargo:berth_2"].evidence.judge_rejected_daily is True
    assert berth2_daily_committed["committed"] is False
    assert scheduler.get_task_view("island.cargo:berth_2").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("island.cargo:berth_2").reason == "degraded"

    assert rec.outcome.peer_outcomes["island.cargo:berth_3"].status is TaskOutcomeStatus.WAITING_RESOURCE
    assert scheduler.get_task_view("island.cargo:berth_3").state is TaskState.WAITING
    assert scheduler.get_task_view("island.cargo:berth_3").reason == "waiting_resource"

    assert scheduler.get_task_view("island.cargo:berth_4").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("island.cargo:berth_4").reason == "manual_paused"
    assert scheduler.is_quiescent is True


async def test_watched_config_paths_hot_reload_and_standard_has_idle_work_hook(
    tmp_path,
) -> None:
    """Slice 6: 任务自声明 watched_config_paths 精准触发热更新重激活（无关配置不误触发）；静止前兜底通过标准 unit.has_idle_work(ctx) 触发而非反射私有方法。"""
    import copy

    from backend.engine.core.context import CycleContext, TaskExecutionContext
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        EntryVerificationResult,
        TaskExecutionDraft,
        TaskState,
    )
    from backend.engine.core.scheduler import TaskScheduler, detect_changed_task_targets
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    store_db = StateStore(tmp_path / "slice6.db")
    sink = EngineSink(store_db)
    cfg = _build_economy_config()
    cfg["world"] = {
        "intel": {"enabled": True, "minReward": 10},
        "boss": {"enabled": False},
    }
    acc = store_db.create_account(
        nickname="去硬编码扩展测试",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="slice-6",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )

    idle_flag = {"has_work": False}
    idle_ctx_types: list[type] = []

    class CustomIntelTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.intel:scan",
            display_name="自定义情报巡检",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=10,
            watched_config_paths=(
                "world.intel.enabled",
                ("world", "intel", "minReward"),
            ),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                verified_noop=True,
                verified_noop_reason="intel scanned",
            )

    class CustomIdleGatherTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.gather:collect",
            display_name="自定义补采任务",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=20,
            supplies_categories=("gatherable",),
            gather_method="拾荒",
            idle_fill_before_quiescence=True,
            leaves_clean_hud=False,
        )

        def has_idle_work(self, ctx: TaskExecutionContext) -> bool:
            idle_ctx_types.append(type(ctx))
            assert ctx.fact_store is not None
            return bool(idle_flag["has_work"])

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                verified_noop=True,
                verified_noop_reason="gather cycle done",
            )

    reg = ModuleRegistry()
    reg.register_task_unit(CustomIntelTask(), module_id="custom.intel")
    reg.register_task_unit(CustomIdleGatherTask(), module_id="custom.gather")

    now_ms = 1_765_800_000_000
    proj = project_scheduling_config(cfg, module_registry=reg)
    scheduler = TaskScheduler(registry=reg, clock_fn=lambda: now_ms)
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-slice6",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=now_ms,
    )
    await scheduler.hydrate(ctx)
    await scheduler.drain_until_quiescent(ctx)
    assert scheduler.get_task_view("custom.intel:scan").state is TaskState.FINISHED
    assert scheduler.get_task_view("custom.gather:collect").state is TaskState.FINISHED

    # 1. 修改无关配置（world.boss.enabled / island.farm.keepStock）：不误重激活 custom.intel:scan
    cfg_unrelated = copy.deepcopy(cfg)
    cfg_unrelated["world"]["boss"]["enabled"] = True
    cfg_unrelated["island"]["farm"]["keepStock"] = 999
    changed_unrelated = detect_changed_task_targets(cfg, cfg_unrelated, registry=reg)
    assert "custom.intel:scan" not in changed_unrelated
    await scheduler.apply_config_update(
        ctx,
        desired_config=cfg_unrelated,
        projection=project_scheduling_config(cfg_unrelated, module_registry=reg),
    )
    assert scheduler.get_task_view("custom.intel:scan").state is TaskState.FINISHED

    # 2. 修改关注的 world.intel.minReward：无需改动内核硬编码表即可精准重激活 custom.intel:scan
    cfg_watched = copy.deepcopy(cfg_unrelated)
    cfg_watched["world"]["intel"]["minReward"] = 25
    changed_watched = detect_changed_task_targets(cfg_unrelated, cfg_watched, registry=reg)
    assert "custom.intel:scan" in changed_watched
    await scheduler.apply_config_update(
        ctx,
        desired_config=cfg_watched,
        projection=project_scheduling_config(cfg_watched, module_registry=reg),
    )
    assert scheduler.get_task_view("custom.intel:scan").state is TaskState.READY
    assert scheduler.get_task_view("custom.gather:collect").state is TaskState.FINISHED

    # 3. 静止前空闲补满复检：优先调用标准 unit.has_idle_work(ctx)，无需模块私有 _are_managed_materials_full
    rechecked: set[str] = set()
    idle_flag["has_work"] = False
    assert (
        await scheduler.recheck_idle_fill_before_quiescence(
            ctx, rechecked_task_ids=rechecked, now_ms=now_ms
        )
        == []
    )
    assert scheduler.get_task_view("custom.gather:collect").state is TaskState.FINISHED
    assert idle_ctx_types == [TaskExecutionContext]

    idle_flag["has_work"] = True
    reactivated = await scheduler.recheck_idle_fill_before_quiescence(
        ctx, rechecked_task_ids=rechecked, now_ms=now_ms
    )
    assert reactivated == ["custom.gather:collect"]
    assert scheduler.get_task_view("custom.gather:collect").state is TaskState.READY
    assert "custom.gather:collect" in rechecked


async def test_hard_fact_provider_disabled_and_degradation_recovery_plus_core_exports(
    tmp_path,
) -> None:
    """补充验证：前置事实提供者关闭时硬依赖安全阻塞/软依赖放行、解除降级后自动恢复、RealExecutionEngine 绑定 FactStore 与核心门面导出完整。"""
    from backend.engine.core import (
        BUILTIN_HUD_BASELINE_PROVIDER_ID,
        FACT_HUD_BASIC_MATERIALS,
        FACT_HUD_TOP_BAR,
        ActionEvidence,
        BaseAutonomousTask,
        CallableFactProvider,
        CycleContext,
        EligibilityView,
        EntryVerificationResult,
        FactCheckResult,
        FactProvider,
        FactProvision,
        FactRequirement,
        FactScope,
        FactStore,
        HudBaselineFactProvider,
        ResourceRequestView,
        TaskEligibility,
        TaskExecutionContext,
        TaskExecutionDraft,
        TaskScheduler,
        TaskState,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine
    from backend.store.database import StateStore

    assert BUILTIN_HUD_BASELINE_PROVIDER_ID == "builtin.hud_baseline"
    assert FACT_HUD_TOP_BAR == "hud.top_bar"
    assert FACT_HUD_BASIC_MATERIALS == "hud.basic_materials"
    assert isinstance(HudBaselineFactProvider(), FactProvider)
    assert CallableFactProvider is not None
    assert FactCheckResult is not None
    assert ResourceRequestView is not None

    store_db = StateStore(tmp_path / "slice6_extra.db")
    sink = EngineSink(store_db)
    cfg = _build_economy_config()
    acc = store_db.create_account(
        nickname="提供者关闭与恢复测试",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="slice-6b",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )

    provider_enabled = {"on": False}
    provider_fail = {"fail": False}
    hard_ran = {"count": 0}
    soft_vals: list[object] = []

    class ToggleProviderTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.prov:run",
            display_name="可开关事实提供者",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=10,
            provides_facts=(FactProvision("custom.prov:data", scope=FactScope.WAVE),),
            leaves_clean_hud=False,
        )

        def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
            _ = view
            return TaskEligibility.runnable() if provider_enabled["on"] else TaskEligibility.disabled()

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            if provider_fail["fail"]:
                raise RuntimeError("prov transient error")
            ctx.fact_store.set_fact(
                "custom.prov:data",
                {"ready": True},
                scope=FactScope.WAVE,
                producer_task_id=self.descriptor.task_id,
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="prov", delta=1),),
            )

    class HardDownstreamTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.down:hard",
            display_name="硬下游",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P1,
            default_order=10,
            requires_facts=(FactRequirement("custom.prov:data", hard=True),),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            hard_ran["count"] += 1
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                verified_noop=True,
                verified_noop_reason="ok",
            )

    class SoftDownstreamTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.down_soft:soft",
            display_name="软下游",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=20,
            requires_facts=(FactRequirement("custom.prov:data", hard=False),),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            soft_vals.append(ctx.fact_store.get_value("custom.prov:data", default={"ready": False}))
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                verified_noop=True,
                verified_noop_reason="soft ok",
            )

    reg = ModuleRegistry()
    reg.register_task_unit(ToggleProviderTask(), module_id="custom.prov")
    reg.register_task_unit(HardDownstreamTask(), module_id="custom.down")
    reg.register_task_unit(SoftDownstreamTask(), module_id="custom.down_soft")

    now_ms = 1_765_800_000_000
    proj = project_scheduling_config(cfg, module_registry=reg)
    fact_store = FactStore.with_builtin_providers(day_key="2025-12-15", epoch="ep-6b")
    scheduler = TaskScheduler(registry=reg, fact_store=fact_store, clock_fn=lambda: now_ms)
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-6b",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=now_ms,
        fact_store=fact_store,
    )
    await scheduler.hydrate(ctx)

    # 1. 提供者被关闭：硬依赖阻塞（fact_provider_disabled），软依赖按默认继续
    assert scheduler.get_task_view("custom.down:hard").state is TaskState.WAITING
    assert scheduler.get_task_view("custom.down:hard").unmet_reasons == {
        "custom.prov:data": "fact_provider_disabled"
    }
    await scheduler.drain_until_quiescent(ctx)
    assert hard_ran["count"] == 0
    assert soft_vals == [{"ready": False}]

    # 2. 开启提供者但先令其降级 -> 硬依赖阻塞（fact_provider_degraded）；手动解除降级后自动恢复并先跑提供者再跑硬下游
    provider_enabled["on"] = True
    provider_fail["fail"] = True
    await scheduler.refresh_eligibility(ctx)
    assert scheduler.get_task_view("custom.down:hard").state is TaskState.READY
    await scheduler.drain_until_quiescent(ctx)
    assert hard_ran["count"] == 0
    assert scheduler.get_task_view("custom.prov:run").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("custom.down:hard").state is TaskState.WAITING
    assert scheduler.get_task_view("custom.down:hard").unmet_reasons == {
        "custom.prov:data": "fact_provider_degraded"
    }

    provider_fail["fail"] = False
    scheduler.clear_task_degradation("custom.prov:run", ctx=ctx, now_ms=now_ms)
    assert scheduler.get_task_view("custom.down:hard").state is TaskState.READY
    recs = await scheduler.drain_until_quiescent(ctx)
    assert [r.task_id for r in recs] == ["custom.prov:run", "custom.down:hard"]
    assert hard_ran["count"] == 1

    # 3. RealExecutionEngine 启动会话自动装配 FactStore（含内置零点击提供者）
    import numpy as np
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    clean_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        clean_bgr[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    bundle = build_offline_platform_ports(
        frames=[clean_bgr],
        template_store=tpl_store,
        start_wall_ms=now_ms,
    )
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
    )
    await engine.start(acc["id"], cfg, config_revision=1)
    try:
        active_sched = engine.get_task_scheduler(acc["id"])
        assert active_sched is not None
        assert active_sched.fact_store.get_provider_for_fact(FACT_HUD_TOP_BAR) is not None
        assert active_sched.fact_store.get_provider_for_fact(FACT_HUD_BASIC_MATERIALS) is not None
    finally:
        await engine.stop(acc["id"])
