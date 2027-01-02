"""真实执行引擎模块化内核、动态经济投影、扁平任务调度器与复合卡片合成器端到端测试（ADR-0009 / ADR-0012）。"""

from __future__ import annotations

import copy
from typing import Any

from backend.schema.assets import load_static_asset_bundle


def _clone_default_desired_config() -> dict[str, Any]:
    return load_static_asset_bundle().clone_default_desired_config()


def test_recipe_dag_pure_core_and_dynamic_demand_source_projection_zero_ghost_reservation() -> None:
    """Slice 1: 纯配方 DAG 核心与动态消费需求源裁剪投影职责解耦，仅已注册消费模块的 demand_source 参与预留，未注册来源零幽灵预留。"""
    from backend.engine.recipe_dag import (
        DEFAULT_RECIPE_CATALOG,
        compute_topological_net_gaps,
        predict_instant_craft_items,
    )
    from backend.engine.scheduling_projector import project_scheduling_config

    # 1. 纯配方 DAG 核心可独立完成固定减时秒产预判（布匹原始耗时 300s，固定减时 600s -> 命中秒产）
    assert "海藻酒" in DEFAULT_RECIPE_CATALOG
    instant_set = predict_instant_craft_items(fixed_reduction_seconds=600.0)
    assert "布匹" in instant_set

    # 2. 构造仅注册了消费模块 museum ("island.museum") 与自由库存模块 resident ("island.resident")、
    #    以及生产模块 island.factory 的动态需求源场景（故意不注册 trade 与 guild！）
    cfg = _clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = [
        "trade",
        "museum",
        "guild",
        "guildShip",
        "resident",
        "factory",
    ]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["demandPriority"] = list(cfg["island"]["factory"]["demandPriority"])

    cfg["island"]["cargo"] = True
    cfg["island"]["museum"]["enabled"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["merchant"]["enabled"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 0

    before_snapshot = copy.deepcopy(cfg)

    projection = project_scheduling_config(
        cfg,
        capabilities={
            "island.museum": "connected",
            "island.resident": "connected",
            "island.factory": "connected",
            "island.farm": "connected",
        },
        registered_demand_sources={
            "museum": "island.museum",
            "resident": "island.resident",
            "factory": "island.factory",
        },
        native_stock_cap=50,
    )

    assert cfg == before_snapshot
    assert projection.factory.active_demand_priority == ("museum", "resident", "factory")
    assert projection.farm.active_demand_priority == ("museum", "resident", "factory")
    dropped = dict(projection.dropped_demand_sources)
    assert dropped["trade"] == "unimplemented"
    assert dropped["guild"] == "unimplemented"
    assert dropped["guildShip"] == "unimplemented"

    gap_plan = compute_topological_net_gaps(
        projection,
        demands_by_source={
            "trade": {"布匹": 50, "海藻酒": 20},
            "guild": {"布匹": 40},
            "museum": {"布匹": 2, "海藻酒": 2},
            "resident": {"布匹": 3},
        },
        inventory={
            "布匹": 3,
            "海藻酒": 1,
        },
        in_production={},
    )

    assert "trade" not in gap_plan.reservations_by_source
    assert "guild" not in gap_plan.reservations_by_source
    assert gap_plan.skipped_sources["trade"] == "unimplemented"
    assert gap_plan.skipped_sources["guild"] == "unimplemented"
    assert gap_plan.reservations_by_source["museum"] == {"布匹": 2, "海藻酒": 1}
    assert gap_plan.total_reserved == {"布匹": 2, "海藻酒": 1}
    assert gap_plan.resident_consumed_inventory == {"布匹": 1}
    assert gap_plan.factory_net_gaps["海藻酒"] == 1
    assert gap_plan.factory_net_gaps["酒精"] == 1


def test_module_registry_capabilities_and_card_assembler_composite_cards(tmp_path) -> None:
    """Slice 2: 显式 ModuleRegistry 动态能力推导、多对一复合卡片（海兽/联盟）确定性 section 拼接与严禁输出 unimplemented 键。"""
    import importlib

    import pytest

    from backend.engine.capabilities import (
        ALL_CAPABILITY_MODULE_IDS,
        resolve_account_card_capabilities,
    )
    from backend.engine.core import (
        BaseGameplayModule,
        CardAssembler,
        CardContribution,
        CycleContext,
        ModuleDescriptor,
        ModuleRegistry,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore

    for pkg_name in (
        "island",
        "hero",
        "antique",
        "battle",
        "world",
        "guild",
        "activity",
        "welfare",
        "city_war",
    ):
        mod = importlib.import_module(f"backend.engine.modules.{pkg_name}")
        assert mod is not None

    class FakeGuildOrderModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="guild.order",
            domain="guild",
            target_card="联盟",
            demand_source="guild",
            priority=10,
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="联盟",
                sections=[{"id": "guild_order", "title": "联盟募兵", "status": "今日 2/5"}],
                header_stats=[{"label": "今日募兵", "value": "2/5"}],
                kv_list=[{"label": "募兵城市", "value": "推荐城市"}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success",
                    "title": "联盟募兵已同步",
                    "desc": "今日已交 2 单",
                },
            )

    class FakePetCombatModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.pet.combat",
            domain="island",
            target_card="海兽",
            demand_source="petAdvance",
            priority=50,
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海兽",
                sections=[{"id": "pet_combat", "title": "海兽战备室", "status": "出战海兽已就绪"}],
                header_stats=[{"label": "战备槽", "value": "3/3"}],
                tables=[
                    {
                        "id": "pet_combat_table",
                        "label": "战备阵容",
                        "columns": [{"key": "slot", "label": "槽位"}],
                        "rows": [{"slot": "主力 1"}],
                    }
                ],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "info",
                    "title": "海兽战备室巡检完成",
                    "desc": "3 槽满编",
                },
            )

    class FakePetBreedModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.pet.breed",
            domain="island",
            target_card="海兽",
            demand_source="petFeed",
            priority=20,
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海兽",
                sections=[{"id": "pet_breed", "title": "海兽培育室", "status": "培育中 1/1"}],
                header_stats=[{"label": "培育位", "value": "1/1"}],
                tables=[
                    {
                        "id": "pet_breed_table",
                        "label": "培育队列",
                        "columns": [{"key": "species", "label": "海兽"}],
                        "rows": [{"species": "声波海豚"}],
                    }
                ],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success",
                    "title": "海兽培育室收取 1 只",
                    "desc": "已续孵声波海豚",
                },
            )

    class FakeFloaterSubModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.floater",
            capability_id="island.gather",
            domain="island",
            target_card="资源",
            priority=10,
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution.from_card_dict(
                "资源",
                {
                    "updatedAt": ctx.now_ms(),
                    "latest": {
                        "ts": ctx.now_ms(),
                        "status": "info",
                        "title": "外海漂浮物短扫完成",
                        "desc": "打捞 2 个",
                    },
                    "layout": {
                        "schemaVersion": 2,
                        "metrics": [{"legacy": True}],
                        "headerStats": [{"label": "漂浮物", "value": "已打捞 2 个"}],
                    },
                },
            )

    registry = ModuleRegistry([FakeGuildOrderModule(), FakePetCombatModule(), FakeFloaterSubModule()])
    with pytest.raises(ValueError, match="guild.order"):
        registry.register(FakeGuildOrderModule())

    caps_partial = registry.derive_capabilities()
    assert set(caps_partial.keys()) == set(ALL_CAPABILITY_MODULE_IDS)
    assert caps_partial["guild.order"] == "connected"
    assert caps_partial["island.pet.combat"] == "connected"
    assert caps_partial["island.pet.breed"] == "unimplemented"
    assert caps_partial["island.gather"] == "connected"

    card_caps_partial = resolve_account_card_capabilities("wechat_vision", caps_partial)
    assert card_caps_partial["联盟"] == "partial"
    assert card_caps_partial["海兽"] == "partial"
    assert card_caps_partial["世界"] == "unimplemented"

    store = StateStore(tmp_path / "slice2.db")
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="复合卡片测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="comp-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=_clone_default_desired_config(),
        default_card_prefs={},
    )
    cfg = _clone_default_desired_config()
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["pet"]["enabled"] = True
    cfg["island"]["pet"]["advance"] = True
    cfg["island"]["pet"]["feed"] = True

    proj = project_scheduling_config(cfg, module_registry=registry)
    assert "guild" in proj.factory.active_demand_priority
    assert "petAdvance" in proj.factory.active_demand_priority
    assert "petFeed" not in proj.factory.active_demand_priority

    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-slice2",
        config_revision=1,
        projection_version=1,
        run_status="running",
        now_ms=1_700_000_000_000,
        window_title="疯狂水世界",
        desired_config=cfg,
        projection=proj,
        sink=sink,
    )
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards_partial = assembler.assemble_cards(ctx)

    assert set(cards_partial.keys()) == {"联盟", "海兽", "资源"}
    assert "世界" not in cards_partial
    assert "工厂" not in cards_partial
    assert "metrics" not in cards_partial["资源"]["layout"]
    assert [s["id"] for s in cards_partial["联盟"]["layout"]["overview"]["sections"]] == ["guild_order"]
    assert [s["id"] for s in cards_partial["海兽"]["layout"]["overview"]["sections"]] == ["pet_combat"]

    registry.register(FakePetBreedModule())
    caps_full_pet = registry.derive_capabilities()
    card_caps_full_pet = resolve_account_card_capabilities("wechat_vision", caps_full_pet)
    assert card_caps_full_pet["海兽"] == "partial"
    assert card_caps_full_pet["联盟"] == "partial"

    cards_full_pet = assembler.assemble_cards(ctx)
    pet_card = cards_full_pet["海兽"]
    assert [s["id"] for s in pet_card["layout"]["overview"]["sections"]] == [
        "pet_breed",
        "pet_combat",
    ]
    assert [h["label"] for h in pet_card["layout"]["headerStats"]] == ["培育位", "战备槽"]
    assert [t["id"] for t in pet_card["layout"]["tables"]] == ["pet_breed_table", "pet_combat_table"]


async def test_task_scheduler_priority_eligibility_recoverable_degradation_and_fatal_passthrough(
    tmp_path,
) -> None:
    """Slice 3: TaskScheduler 驱动 bootstrap/消费优先级/资格门控、子任务粒可恢复异常降级挂 alert、全局中断与致命异常穿透。"""
    import cv2
    import numpy as np
    import pytest

    from backend.engine.core import (
        BaseGameplayModule,
        CardAssembler,
        CardContribution,
        CycleContext,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        SharedResourceLedger,
        TaskDescriptor,
        TaskEligibility,
        TaskEventContribution,
        TaskExecutionOutcome,
        TaskRole,
        TaskScheduler,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import (
        CircuitBreakerReport,
        CircuitBreakerTrippedError,
        SafetyRuntime,
    )
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.hud_gate import FaultCode
    from backend.vision.ports import ForbiddenClickError
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    clean_hud = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(anchor_name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        clean_hud[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = (
            anchor.image_bgr
        )

    store = StateStore(tmp_path / "slice3.db")
    sink = EngineSink(store)
    cfg = _clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["museum", "resident", "factory"]
    cfg["island"]["museum"]["enabled"] = True
    cfg["island"]["resident"]["enabled"] = True

    acc = store.create_account(
        nickname="扁平调度测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="sched-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    account_id = int(acc["id"])
    store.begin_account_start(account_id)
    await sink.activate_epoch(account_id, "ep-sched-1")

    execution_trace: list[str] = []

    from backend.engine.core import FactProvision, FactRequirement, FactScope
    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    def _exec_stock_seed(ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("island.factory:produce")
        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(stock={"布匹": 3})
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                "island.factory:snapshot",
                {"factories": {}},
                scope=FactScope.WAVE,
                producer_task_id="island.factory:produce",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="工厂", title="工厂原子建账与排产完成", desc="盘点布匹×3"
            ),
        )

    class FakeStockSeedModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.factory",
            target_card="工厂",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    supplies_categories=("crafted",),
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    provides_facts=(FactProvision("island.factory:snapshot", FactScope.WAVE),),
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_stock_seed,
            ),
        )

    def _exec_resident(ctx: CycleContext) -> TaskExecutionOutcome:
        from backend.engine.demand_deduction_planner import compute_higher_priority_forbidden_items

        task_id = "island.resident:deliver"
        execution_trace.append(task_id)
        assert ctx.ledger is not None
        assert ctx.demand_table is not None
        rows = ctx.demand_table.active_rows(projection=ctx.projection, registry=registry)
        caller_rank = ctx.demand_table.rank_for_source("resident", projection=ctx.projection)
        forbidden = compute_higher_priority_forbidden_items(
            rows, caller_rank, caller_source_id=task_id
        )
        # 按表礼让：布匹已被更高顺位的 museum 登记在模块需求表中，居民必须礼让布匹
        if "布匹" in forbidden:
            ctx.set_output("_yielded_items_by_source", {"resident": sorted(forbidden)})
            ctx.demand_table.set_demands(task_id, {"布匹": 3})
            return TaskExecutionOutcome.waiting_schedule(
                ctx.now_ms() + 300_000,
                persistent=False,
                wait_summary="按表礼让布匹并独立冷却",
            )
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class FakeResidentModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.resident",
            target_card="居民需求",
            demand_source="resident",
            establishes_reservation=False,
            priority=1,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.resident:deliver",
                    display_name="居民订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    requires_facts=(FactRequirement("island.factory:snapshot"),),
                    demand_source="resident",
                    establishes_reservation=False,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_resident,
            ),
        )

    def _exec_museum(ctx: CycleContext) -> TaskExecutionOutcome:
        task_id = "island.museum:exhibit"
        execution_trace.append(task_id)
        assert ctx.demand_table is not None
        ctx.demand_table.set_demands(task_id, {"布匹": 2, "海藻酒": 1})
        return TaskExecutionOutcome.waiting_schedule(
            ctx.now_ms() + 300_000,
            persistent=False,
            wait_summary="缺海藻酒×1",
        )

    class FakeMuseumModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.museum",
            target_card="博物馆探宝",
            demand_source="museum",
            establishes_reservation=True,
            priority=99,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.museum:exhibit",
                    display_name="博物馆展品",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    requires_facts=(FactRequirement("island.factory:snapshot"),),
                    demand_source="museum",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_museum,
            ),
        )

    def _exec_arena_should_not_run(_ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("battle.arena:challenge:SHOULD_NOT_RUN")
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.DAILY)

    class FakeSkippedStandaloneModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.arena",
            target_card="竞技场",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.arena:challenge",
                    display_name="竞技场挑战",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.DAILY,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=lambda _v: TaskEligibility.finished_daily("今日免费挑战次数已耗尽"),
                execute_fn=_exec_arena_should_not_run,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="竞技场",
                header_stats=[{"label": "挑战次数", "value": "0/5"}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "info",
                    "title": "竞技场待命",
                    "desc": "今日免费挑战次数已耗尽",
                },
            )

    def _exec_flaky(_ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("activity.seaKing:trade:attempt")
        raise RuntimeError("行情面板局部 OCR 识别为空")

    class FakeFlakyStandaloneModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="activity.seaKing",
            target_card="海商王",
            priority=20,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="activity.seaKing:trade",
                    display_name="海商王贸易",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_flaky,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海商王",
                header_stats=[{"label": "航次", "value": "--"}],
            )

    def _exec_healthy_late(_ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("welfare.daily:idle_chest:done")
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="福利", title="挂机宝箱已领", desc="入账 1 项"
            ),
        )

    class FakeHealthyLateStandaloneModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            priority=30,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:idle_chest",
                    display_name="挂机宝箱",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_healthy_late,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="福利",
                header_stats=[{"label": "挂机宝箱", "value": "已领取"}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success",
                    "title": "福利巡检完成",
                    "desc": "挂机宝箱已领取",
                },
            )

    registry = ModuleRegistry(
        [
            FakeHealthyLateStandaloneModule(),
            FakeResidentModule(),
            FakeFlakyStandaloneModule(),
            FakeMuseumModule(),
            FakeSkippedStandaloneModule(),
            FakeStockSeedModule(),
        ]
    )
    projection = project_scheduling_config(cfg, module_registry=registry)

    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_760_000_000_000,
        repeat_last=True,
    )
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-sched-1",
        sink=sink,
    )
    from backend.engine.core import ModuleDemandTable

    ledger = SharedResourceLedger()
    demand_table = ModuleDemandTable(registry=registry)
    scheduler = TaskScheduler(registry=registry, ledger=ledger, demand_table=demand_table)
    ctx_run = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-sched-1",
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        degradation=safety.degradation,
        registered_module_ids=registry.module_ids,
    )
    ctx_run.ledger = ledger
    ctx_run.demand_table = demand_table

    async def _round_fn(_attempt: int) -> CycleContext:
        await scheduler.hydrate(ctx_run)
        await scheduler.drain_until_quiescent(ctx_run)
        return ctx_run

    outcome = await safety.run_guarded_cycle(_round_fn, desired_config=cfg)
    assert outcome.status == "completed"
    ctx_done: CycleContext = outcome.result

    assert execution_trace == [
        "island.factory:produce",
        "island.museum:exhibit",
        "island.resident:deliver",
        "activity.seaKing:trade:attempt",
        "welfare.daily:idle_chest:done",
    ]
    assert demand_table.get_demands("island.museum:exhibit") == {"布匹": 2, "海藻酒": 1}
    yielded_res = set((ctx_done.get_output("_yielded_items_by_source") or {}).get("resident") or ())
    assert {"布匹", "海藻酒"}.issubset(yielded_res)
    assert demand_table.get_demands("island.resident:deliver") == {"布匹": 3}

    assert safety.degradation.is_task_degraded("activity.seaKing:trade") is True
    assert safety.degradation.is_task_degraded("welfare.daily:idle_chest") is False

    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx_done)
    assert "今日免费挑战次数已耗尽" in cards["竞技场"]["latest"]["title"] or (
        "今日免费挑战次数已耗尽" in cards["竞技场"]["latest"]["desc"]
    )
    assert cards["海商王"]["layout"]["alert"]["type"] == "warning"
    assert "行情面板局部 OCR 识别为空" in cards["海商王"]["layout"]["alert"]["message"]
    assert "alert" not in cards["福利"]["layout"]

    # 致命异常与黑名单异常严禁被调度器吞没（必须穿透）
    def _exec_forbidden(_ctx: CycleContext) -> TaskExecutionOutcome:
        raise ForbiddenClickError(
            zone_name="trial_sweep_diamond_btn",
            x=700.0,
            y=650.0,
            original_x=700.0,
            original_y=650.0,
        )

    class FakeForbiddenClickModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            priority=5,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.DAILY,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_forbidden,
            ),
        )

    fatal_reg = ModuleRegistry([FakeForbiddenClickModule()])
    fatal_ledger = SharedResourceLedger()
    fatal_sched = TaskScheduler(registry=fatal_reg, ledger=fatal_ledger)
    fatal_ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-sched-1",
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        degradation=safety.degradation,
    )
    fatal_ctx.ledger = fatal_ledger

    async def _fatal_round(_attempt: int) -> CycleContext:
        await fatal_sched.hydrate(fatal_ctx)
        await fatal_sched.drain_until_quiescent(fatal_ctx)
        return fatal_ctx

    with pytest.raises(ForbiddenClickError):
        await safety.run_guarded_cycle(_fatal_round, desired_config=cfg)

    def _exec_breaker(_ctx: CycleContext) -> TaskExecutionOutcome:
        raise CircuitBreakerTrippedError(
            CircuitBreakerReport(
                fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                reason="返基地遭遇未知强遮挡弹窗",
                stage="gather_return",
                snapshot_path=None,
                tripped_at_ms=bundle.ports.clock.now_ms(),
            )
        )

    class FakeCircuitBreakerModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.salvage",
            target_card="资源",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.salvage:collect",
                    display_name="拾荒主动补采",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_breaker,
            ),
        )

    cb_reg = ModuleRegistry([FakeCircuitBreakerModule()])
    cb_ledger = SharedResourceLedger()
    cb_sched = TaskScheduler(registry=cb_reg, ledger=cb_ledger)
    cb_ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-sched-1",
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        degradation=safety.degradation,
    )
    cb_ctx.ledger = cb_ledger

    async def _cb_round(_attempt: int) -> CycleContext:
        await cb_sched.hydrate(cb_ctx)
        await cb_sched.drain_until_quiescent(cb_ctx)
        return cb_ctx

    cb_outcome = await safety.run_guarded_cycle(_cb_round, desired_config=cfg)
    assert cb_outcome.status == "circuit_breaker"
    assert cb_outcome.breaker is not None
    assert "未知强遮挡" in cb_outcome.breaker.reason


async def test_real_execution_engine_e2e_custom_module_registry_http_lifecycle_and_cascade_cleanup(
    tmp_path,
) -> None:
    """Slice 4: RealExecutionEngine + FastAPI + StateStore 端到端验证自定义消费模块、复合卡片切换、子任务冷却/降级隔离与跨轮台账/冷却级联清理。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import cv2
    import httpx
    import numpy as np

    from backend.app import create_app
    from backend.engine.core import (
        BaseGameplayModule,
        CardContribution,
        CycleContext,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        TaskDescriptor,
        TaskEligibility,
        TaskEventContribution,
        TaskExecutionOutcome,
        TaskRole,
    )
    from backend.engine.pipeline_types import TopBarObservation
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.store.database import StateStore
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    clean_hud = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(anchor_name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        clean_hud[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = (
            anchor.image_bgr
        )

    sh_tz = ZoneInfo("Asia/Shanghai")
    t0_ms = int(datetime(2026, 5, 10, 14, 0, 0, tzinfo=sh_tz).timestamp() * 1000)
    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    from backend.engine.core import (
        EligibilityView,
        FactProvision,
        FactRequirement,
        FactScope,
    )
    from backend.engine.core.fact_store import FACT_HUD_TOP_BAR
    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    round_events_log: list[str] = []

    def _exec_basic_cal(ctx: CycleContext) -> TaskExecutionOutcome:
        round_events_log.append("island.basic:calibration")
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                FACT_HUD_TOP_BAR,
                TopBarObservation(
                    level=35,
                    power_text="320万",
                    gold_text="800万",
                    diamond_text="1200",
                ),
                scope=FactScope.WAVE,
                producer_task_id="island.basic:calibration",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
            ctx.fact_store.set_fact(
                "island.basic:fixed_reduction",
                True,
                scope=FactScope.WAVE,
                producer_task_id="island.basic:calibration",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="登录与连接",
                status="info",
                title="顶栏属性观测完成",
                desc="Lv.35 · 战力 320万",
            ),
        )

    class FakeBasicCalibrationModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.basic",
            target_card="登录与连接",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.basic:calibration",
                    display_name="顶栏与减时校准",
                    role=TaskRole.BOOTSTRAP,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    provides_facts=(
                        FactProvision("island.basic:fixed_reduction", FactScope.WAVE),
                    ),
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_basic_cal,
            ),
        )

        def build_role_card_contribution(self, ctx: CycleContext) -> dict[str, Any]:
            if ctx.fact_store is None:
                return {}
            top_bar = ctx.fact_store.get_value(FACT_HUD_TOP_BAR)
            if top_bar is None:
                return {}
            out: dict[str, Any] = {}
            if getattr(top_bar, "level", None) is not None:
                out["level"] = int(top_bar.level)
            if getattr(top_bar, "power_text", None):
                out["powerText"] = str(top_bar.power_text)
            if getattr(top_bar, "diamond_text", None):
                out["diamondText"] = str(top_bar.diamond_text)
            if getattr(top_bar, "gold_text", None):
                out["goldText"] = str(top_bar.gold_text)
            return out

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="登录与连接",
                header_stats=[
                    {"label": "运行状态", "value": ctx.run_status},
                    {"label": "已完成轮次", "value": f"{ctx.completed_cycles} 轮"},
                ],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "running" if ctx.run_status == "running" else "waiting",
                    "title": f"引擎状态：{ctx.run_status}",
                    "desc": f"Epoch {ctx.epoch}",
                },
            )

    def _exec_fac_stock(ctx: CycleContext) -> TaskExecutionOutcome:
        round_events_log.append("island.factory:produce")
        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(stock={"布匹": 4, "海藻酒": 1})
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                "island.factory:snapshot",
                {"factories": {}},
                scope=FactScope.WAVE,
                producer_task_id="island.factory:produce",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="工厂",
                status="success",
                title="工厂原子建账与排产完成",
                desc="布匹×4 · 海藻酒×1",
            ),
        )

    class FakeFactoryStockModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.factory",
            target_card="工厂",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    supplies_categories=("crafted",),
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    provides_facts=(FactProvision("island.factory:snapshot", FactScope.WAVE),),
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_fac_stock,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            sea_wine_need = (
                ctx.demand_table.get_demands("island.museum:exhibit").get("海藻酒", 0)
                if ctx.demand_table is not None
                else 0
            )
            return CardContribution(
                card_name="工厂",
                header_stats=[
                    {
                        "label": "生效需求源",
                        "value": ">".join(ctx.effective_demand_priority) or "无",
                    }
                ],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "info",
                    "title": "工厂库存已同步",
                    "desc": f"海藻酒表内需求={sea_wine_need}",
                },
            )

    def _exec_museum_c(ctx: CycleContext) -> TaskExecutionOutcome:
        task_id = "island.museum:exhibit"
        round_events_log.append(task_id)
        assert ctx.get_config_slice("island", "museum", "enabled") is True
        assert ctx.demand_table is not None
        ctx.demand_table.set_demands(task_id, {"布匹": 3, "海藻酒": 2})
        return TaskExecutionOutcome.waiting_schedule(
            ctx.now_ms() + 300_000,
            persistent=False,
            wait_summary="登记布匹×3、海藻酒×2",
            made_progress=True,
            event=TaskEventContribution(
                module="博物馆探宝",
                status="success",
                title="博物馆展品需求已写表",
                desc="写入布匹×3、海藻酒×2",
            ),
        )

    class FakeMuseumConsumerModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.museum",
            target_card="博物馆探宝",
            demand_source="museum",
            establishes_reservation=True,
            priority=20,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.museum:exhibit",
                    display_name="博物馆展品",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    requires_facts=(
                        FactRequirement("island.basic:fixed_reduction"),
                        FactRequirement("island.factory:snapshot"),
                    ),
                    demand_source="museum",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_museum_c,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            demands = (
                ctx.demand_table.get_demands("island.museum:exhibit")
                if ctx.demand_table is not None
                else {}
            )
            return CardContribution(
                card_name="博物馆探宝",
                header_stats=[{"label": "需求布匹", "value": str(demands.get("布匹", 0))}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success",
                    "title": "博物馆需求已登记需求表",
                    "desc": f"需求：{demands}",
                },
            )

    def _exec_resident_c(ctx: CycleContext) -> TaskExecutionOutcome:
        from backend.engine.demand_deduction_planner import compute_higher_priority_forbidden_items

        task_id = "island.resident:deliver"
        round_events_log.append(task_id)
        assert ctx.ledger is not None
        assert ctx.demand_table is not None
        rows = ctx.demand_table.active_rows(projection=ctx.projection, registry=custom_registry)
        caller_rank = ctx.demand_table.rank_for_source("resident", projection=ctx.projection)
        forbidden = compute_higher_priority_forbidden_items(
            rows, caller_rank, caller_source_id=task_id
        )
        # 按表礼让：布匹在更高顺位 museum 需求表中，居民消费未受限的自由物资（例如 1 份普通订单）
        assert "布匹" in forbidden
        ctx.set_output("_consumed_inventory_by_source", {"resident": {"自由订单": 1}})
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE, made_progress=True)

    class FakeResidentConsumerModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.resident",
            target_card="居民需求",
            demand_source="resident",
            establishes_reservation=False,
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.resident:deliver",
                    display_name="居民订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    requires_facts=(
                        FactRequirement("island.basic:fixed_reduction"),
                        FactRequirement("island.factory:snapshot"),
                    ),
                    demand_source="resident",
                    establishes_reservation=False,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_resident_c,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            consumed = (ctx.get_output("_consumed_inventory_by_source") or {}).get("resident", {})
            return CardContribution(
                card_name="居民需求",
                header_stats=[{"label": "自由交付订单", "value": str(consumed.get("自由订单", 0))}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "info",
                    "title": "居民按表礼让履约完成",
                    "desc": f"仅消费自由物资：{consumed}",
                },
            )

    def _elig_trial_cd(view: EligibilityView) -> TaskEligibility:
        mod_cds = (view.runtime_state.get("moduleCooldowns") or {}).get("battle.trial") or {}
        due_at = mod_cds.get("nextDueAt")
        if due_at is not None and int(due_at) > view.now_ms:
            mod_daily = (view.daily_ledger.get("moduleStates") or {}).get("battle.trial") or {}
            sweeps = int(mod_daily.get("sweepsToday", 0))
            reason = f"5h 冷却未到期（今日已扫 {sweeps} 次）"
            return TaskEligibility.waiting_schedule(int(due_at), reason=reason, persistent=True)
        return TaskEligibility.runnable()

    async def _exec_trial_cd(ctx: CycleContext) -> TaskExecutionOutcome:
        round_events_log.append("battle.trial:sweep")
        proxy = ctx.for_module("battle.trial")
        prev = int(proxy.get_daily_state().get("sweepsToday", 0))
        await proxy.update_daily_state({"sweepsToday": prev + 3})
        next_due = ctx.now_ms() + 5 * 3600 * 1000
        await proxy.update_cooldowns({"nextDueAt": next_due})
        return TaskExecutionOutcome.waiting_schedule(
            next_due,
            persistent=True,
            wait_summary="5h 冷却",
            made_progress=True,
            event=TaskEventContribution(
                module="试炼副本",
                status="success",
                title="免费试炼扫荡完成",
                desc="免费扫荡 3 次",
            ),
        )

    class FakeTrialQuotaCooldownModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=_elig_trial_cd,
                execute_fn=_exec_trial_cd,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            proxy = ctx.for_module("battle.trial")
            sweeps = int(proxy.get_daily_state().get("sweepsToday", 0))
            ready, due_at = proxy.is_cooldown_ready("nextDueAt")
            desc = (
                f"5h 冷却未到期（今日已扫 {sweeps} 次）"
                if (not ready and due_at is not None)
                else "零钻石纯免费"
            )
            return CardContribution(
                card_name="试炼副本",
                header_stats=[{"label": "今日扫荡", "value": f"{sweeps} 次"}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success" if sweeps > 0 else "info",
                    "title": f"试炼副本今日累计 {sweeps} 次",
                    "desc": desc,
                },
            )

    def _exec_pet_breed(_ctx: CycleContext) -> TaskExecutionOutcome:
        round_events_log.append("island.pet.breed:hatch")
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class FakePetBreedModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.pet.breed",
            target_card="海兽",
            priority=15,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.pet.breed:hatch",
                    display_name="海兽培育",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=15,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_pet_breed,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海兽",
                sections=[{"id": "pet_breed", "title": "海兽培育室", "status": "孵化中"}],
                header_stats=[{"label": "培育位", "value": "1/1"}],
                latest={"ts": ctx.now_ms(), "status": "info", "title": "海兽培育室已同步", "desc": "孵化中"},
            )

    def _exec_flaky_act(_ctx: CycleContext) -> TaskExecutionOutcome:
        round_events_log.append("activity.general:banner")
        raise ValueError("活动横幅局部 OCR 模糊")

    class FakeFlakyActivityModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="activity.general",
            target_card="活动",
            priority=25,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="activity.general:banner",
                    display_name="活动横幅",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=25,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_flaky_act,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="活动",
                header_stats=[{"label": "活动状态", "value": "巡检中"}],
            )

    def _exec_pet_combat(_ctx: CycleContext) -> TaskExecutionOutcome:
        round_events_log.append("island.pet.combat:ready")
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class FakePetCombatModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.pet.combat",
            target_card="海兽",
            priority=30,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.pet.combat:ready",
                    display_name="海兽战备",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_pet_combat,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海兽",
                sections=[{"id": "pet_combat", "title": "海兽战备室", "status": "满编"}],
                header_stats=[{"label": "战备槽", "value": "3/3"}],
                latest={"ts": ctx.now_ms(), "status": "success", "title": "海兽战备室已同步", "desc": "满编"},
            )

    async def _exec_welfare_tail(ctx: CycleContext) -> TaskExecutionOutcome:
        round_events_log.append("welfare.daily:idle_chest")
        await ctx.update_module_daily_state("welfare.daily", {"chestClaimed": 1})
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class FakeWelfareTailModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            priority=40,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:idle_chest",
                    display_name="福利领奖",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=40,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_welfare_tail,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            cnt = int(ctx.get_module_daily_state("welfare.daily").get("chestClaimed", 0))
            return CardContribution(
                card_name="福利",
                header_stats=[{"label": "今日领奖", "value": f"{cnt} 项"}],
                latest={"ts": ctx.now_ms(), "status": "success", "title": "福利收尾完成", "desc": f"累计 {cnt} 项"},
            )

    db_path = tmp_path / "e2e" / "console.db"
    app = create_app(
        db_path=db_path,
        clock=bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    store: StateStore = app.state.store
    sink: EngineSink = app.state.sink

    custom_registry = ModuleRegistry(
        [
            FakeBasicCalibrationModule(),
            FakeFactoryStockModule(),
            FakeMuseumConsumerModule(),
            FakeResidentConsumerModule(),
            FakeTrialQuotaCooldownModule(),
            FakePetBreedModule(),
            FakeFlakyActivityModule(),
            FakeWelfareTailModule(),
        ]
    )
    real_engine = RealExecutionEngine(
        sink,
        module_registry=custom_registry,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            quiescent_cooldown_min_s=240.0,
            quiescent_cooldown_max_s=300.0,
            startup_delay_s=0.0,
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模块化端到端号",
                        "channel": "微信小游戏",
                        "serverName": "S88",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])

            caps_resp_1 = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            assert caps_resp_1["modules"]["island.museum"] == "connected"
            assert caps_resp_1["modules"]["island.cargo"] == "unimplemented"
            assert caps_resp_1["demandSources"]["museum"] == "connected"
            assert caps_resp_1["demandSources"]["trade"] == "unimplemented"
            assert caps_resp_1["logCards"]["海兽"] == "partial"
            assert caps_resp_1["logCards"]["博物馆探宝"] == "partial"
            assert caps_resp_1["logCards"]["贸易港口"] == "unimplemented"

            real_engine.register_module(FakePetCombatModule())
            caps_resp_2 = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            assert caps_resp_2["logCards"]["海兽"] == "partial"

            cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]["desiredConfig"]
            cfg["basic"]["hostingTime"] = "00:00-24:00"
            cfg["island"]["cargo"] = True
            cfg["guild"]["enabled"] = True
            cfg["guild"]["order"] = True
            cfg["island"]["museum"]["enabled"] = True
            cfg["island"]["resident"]["enabled"] = True
            cfg["island"]["factory"]["enabled"] = True
            cfg["island"]["factory"]["produce"] = True
            cfg["island"]["factory"]["demandProduce"] = True
            cfg["island"]["factory"]["demandPriority"] = [
                "trade",
                "museum",
                "guild",
                "resident",
                "weekOrder",
                "factory",
            ]
            save_res = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg, "note": "启用动态消费模块"},
            )
            assert save_res.status_code == 200

            start_res = await client.post(f"/api/game-accounts/{aid}/start", json={})
            assert start_res.status_code == 200

            proj = real_engine.get_scheduling_projection(aid)
            assert proj is not None
            assert proj.factory.active_demand_priority == ("museum", "resident", "factory")

            cp1_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert "海兽" in cp1_state["modules"]
            assert [
                s["id"] for s in cp1_state["modules"]["海兽"]["layout"]["overview"]["sections"]
            ] == ["pet_breed", "pet_combat"]
            assert "贸易港口" not in cp1_state["modules"]
            assert "联盟" not in cp1_state["modules"]
            assert "世界" not in cp1_state["modules"]

            step1 = await real_engine.step_duty_cycle(aid)
            assert step1 == "cycled"
            assert round_events_log == [
                "island.basic:calibration",
                "island.factory:produce",
                "island.museum:exhibit",
                "island.resident:deliver",
                "battle.trial:sweep",
                "island.pet.breed:hatch",
                "activity.general:banner",
                "island.pet.combat:ready",
                "welfare.daily:idle_chest",
            ]

            r1_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert r1_state["runStatus"] == "cooling"
            assert r1_state["roleCard"]["level"] == 35
            assert r1_state["roleCard"]["powerText"] == "320万"
            assert r1_state["modules"]["博物馆探宝"]["layout"]["headerStats"][0]["value"] == "3"
            assert r1_state["modules"]["居民需求"]["layout"]["headerStats"][0]["value"] == "1"
            assert r1_state["modules"]["活动"]["layout"]["alert"]["type"] == "warning"
            assert "活动横幅局部 OCR 模糊" in r1_state["modules"]["活动"]["layout"]["alert"]["message"]
            assert r1_state["modules"]["福利"]["layout"]["headerStats"][0]["value"] == "1 项"

            assert store.get_module_daily_state(aid, "battle.trial", now_ms=bundle.ports.clock.now_ms()) == {
                "sweepsToday": 3
            }
            persisted_cd = store.get_module_cooldowns(aid, "battle.trial")
            assert persisted_cd["nextDueAt"] == bundle.ports.clock.now_ms() + 5 * 3600 * 1000

            round_events_log.clear()
            bundle.clock.advance(600.0)
            step2 = await real_engine.step_duty_cycle(aid)
            assert step2 == "cycled"
            assert "battle.trial:sweep" not in round_events_log
            assert "activity.general:banner" not in round_events_log
            assert "welfare.daily:idle_chest" in round_events_log

            r2_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            trial_latest = r2_state["modules"]["试炼副本"]["latest"]
            assert "5h 冷却未到期（今日已扫 3 次）" in (
                f"{trial_latest.get('title', '')} {trial_latest.get('desc', '')}"
            )
            assert r2_state["modules"]["活动"]["layout"]["alert"]["type"] == "warning"

            stop_res = await client.post(f"/api/game-accounts/{aid}/stop", json={})
            assert stop_res.status_code == 200
            del_res = await client.delete(f"/api/game-accounts/{aid}")
            assert del_res.status_code == 200

            with store.connection() as conn:
                daily_cnt = conn.execute(
                    "SELECT COUNT(*) FROM real_engine_daily_ledgers WHERE account_id = ?",
                    (aid,),
                ).fetchone()[0]
                rt_cnt = conn.execute(
                    "SELECT COUNT(*) FROM real_engine_runtime_state WHERE account_id = ?",
                    (aid,),
                ).fetchone()[0]
            assert daily_cnt == 0
            assert rt_cnt == 0


async def test_modular_engine_task_events_and_global_fatal_circuit_breaker_e2e(
    tmp_path,
) -> None:
    """Slice 5: 验证扁平调度单次实效任务独立发射至多 1 条任务事件，且全局致命故障穿透 TaskScheduler 触发原子安全熔断停机。"""
    import cv2
    import httpx
    import numpy as np

    from backend.app import create_app
    from backend.engine.core import (
        BaseGameplayModule,
        CardContribution,
        CycleContext,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        TaskDescriptor,
        TaskEventContribution,
        TaskExecutionOutcome,
        TaskRole,
    )
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.engine.safety_runtime import CircuitBreakerTrippedError
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.hud_gate import FaultCode
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    clean_hud = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(anchor_name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        clean_hud[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = (
            anchor.image_bgr
        )

    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    trip_fatal = {"active": False}

    async def _exec_standalone_a(ctx: CycleContext) -> TaskExecutionOutcome:
        if trip_fatal["active"] and ctx.safety is not None:
            breaker = await ctx.safety.trigger_circuit_breaker(
                fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                reason="检测到强制版本升级阻断弹窗",
                stage="task_exec",
            )
            raise CircuitBreakerTrippedError(breaker)
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="试炼副本",
                status="success",
                title="试炼扫荡完成",
                desc="免费扫荡 5 次",
            ),
        )

    class FakeStandaloneA(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_standalone_a,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="试炼副本",
                latest={"ts": ctx.now_ms(), "status": "success", "title": "试炼已同步", "desc": ""},
            )

    def _exec_standalone_b(_ctx: CycleContext) -> TaskExecutionOutcome:
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="福利",
                status="success",
                title="福利领取完成",
                desc="收取挂机宝箱",
            ),
        )

    class FakeStandaloneB(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            priority=20,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:idle_chest",
                    display_name="挂机宝箱",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_standalone_b,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="福利",
                latest={"ts": ctx.now_ms(), "status": "success", "title": "福利已同步", "desc": ""},
            )

    db_path = tmp_path / "fatal_e2e" / "console.db"
    app = create_app(
        db_path=db_path,
        clock=bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        module_registry=ModuleRegistry([FakeStandaloneA(), FakeStandaloneB()]),
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            quiescent_cooldown_min_s=60.0,
            quiescent_cooldown_max_s=60.0,
            startup_delay_s=0.0,
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "事件与熔断验证号",
                        "channel": "微信小游戏",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])

            await client.post(f"/api/game-accounts/{aid}/start", json={})
            assert await real_engine.step_duty_cycle(aid) == "cycled"

            hist = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")
            ).json()["data"]["events"]
            trial_evs = [ev for ev in hist if ev.get("module") == "试炼副本" and "免费扫荡 5 次" in ev.get("desc", "")]
            welfare_evs = [ev for ev in hist if ev.get("module") == "福利" and "收取挂机宝箱" in ev.get("desc", "")]
            assert len(trial_evs) == 1
            assert len(welfare_evs) == 1

            trip_fatal["active"] = True
            bundle.clock.advance(120.0)
            assert await real_engine.step_duty_cycle(aid) == "circuit_breaker"

            acc_after = (await client.get("/api/game-accounts")).json()["data"][0]
            assert acc_after["isStarted"] is False
            state_after = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert state_after["runStatus"] == "error"


async def test_module_execution_and_card_projection_degradation_log_warning_with_traceback_without_circuit_breaker(
    tmp_path,
    caplog,
) -> None:
    """单任务执行异常与卡片投影异常触发局部降级时必须记录 WARNING 日志与堆栈，且不触发全局安全熔断。"""
    import logging

    import pytest

    from backend.engine.core import (
        BaseGameplayModule,
        CardAssembler,
        CardContribution,
        CycleContext,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        SharedResourceLedger,
        TaskDescriptor,
        TaskExecutionOutcome,
        TaskRole,
        TaskScheduler,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.ports import ForbiddenClickError
    from backend.vision.testing import build_offline_platform_ports

    store = StateStore(tmp_path / "degrade_logs.db")
    sink = EngineSink(store)
    cfg = _clone_default_desired_config()
    acc = store.create_account(
        nickname="局部降级日志验证号",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="deg-log-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    account_id = int(acc["id"])
    store.begin_account_start(account_id)
    await sink.activate_epoch(account_id, "ep-deg-log-1")

    import cv2
    import numpy as np
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.templates import VisionTemplateStore

    tpl_store = VisionTemplateStore()
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    clean_hud = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(anchor_name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        clean_hud[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = (
            anchor.image_bgr
        )

    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    safety = SafetyRuntime(
        ports=bundle.ports,
        sink=sink,
        account_id=account_id,
        epoch="ep-deg-log-1",
    )

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    executed: list[str] = []

    def _exec_exploding(_ctx: CycleContext) -> TaskExecutionOutcome:
        raise RuntimeError("模拟单模块执行期 OCR 解析崩溃")

    class ExplodingExecModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="activity.general",
            target_card="活动",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="activity.general:banner",
                    display_name="活动横幅",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_exploding,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution | None:
            _ = ctx
            return None

    def _exec_card_boom(_ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("battle.trial")
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class ExplodingCardModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            priority=20,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_card_boom,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution | None:
            _ = ctx
            raise ValueError("模拟单模块卡片投影字段缺失")

    def _exec_healthy_sib(_ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("welfare.daily")
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class HealthySiblingModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            priority=30,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:idle_chest",
                    display_name="挂机宝箱",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_healthy_sib,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="福利",
                latest={"ts": ctx.now_ms(), "status": "success", "title": "福利正常", "desc": ""},
            )

    registry = ModuleRegistry(
        [ExplodingExecModule(), ExplodingCardModule(), HealthySiblingModule()]
    )
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger()
    scheduler = TaskScheduler(registry=registry, ledger=ledger)
    assembler = CardAssembler(registry)
    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-deg-log-1",
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        degradation=safety.degradation,
        registered_module_ids=registry.module_ids,
    )
    ctx.ledger = ledger

    with caplog.at_level(logging.WARNING):
        caplog.clear()
        await scheduler.hydrate(ctx)
        await scheduler.drain_until_quiescent(ctx)
        cards = assembler.assemble_cards(ctx)

    assert executed == ["battle.trial", "welfare.daily"]
    assert safety.degradation.is_task_degraded("activity.general:banner") is True
    assert safety.degradation.is_module_degraded("battle.trial") is True
    assert safety.degradation.is_task_degraded("welfare.daily:idle_chest") is False
    assert store.get_account(account_id)["isStarted"] is True
    assert "福利" in cards
    assert cards["活动"]["layout"]["alert"]["type"] == "warning"
    assert cards["试炼副本"]["layout"]["alert"]["type"] == "warning"

    sched_warnings = [
        r
        for r in caplog.records
        if r.name in ("backend.engine.core.scheduler", "backend.engine.core.executor")
        and r.levelno == logging.WARNING
    ]
    assert len(sched_warnings) == 1
    assert "activity.general:banner" in sched_warnings[0].getMessage()
    assert sched_warnings[0].exc_info is not None
    assert sched_warnings[0].exc_info[0] is RuntimeError
    assert "模拟单模块执行期 OCR 解析崩溃" in str(sched_warnings[0].exc_info[1])

    card_warnings = [
        r
        for r in caplog.records
        if r.name == "backend.engine.core.card_assembler" and r.levelno == logging.WARNING
    ]
    assert len(card_warnings) == 1
    assert "battle.trial" in card_warnings[0].getMessage()
    assert "试炼副本" in card_warnings[0].getMessage()
    assert card_warnings[0].exc_info is not None
    assert card_warnings[0].exc_info[0] is ValueError
    assert "模拟单模块卡片投影字段缺失" in str(card_warnings[0].exc_info[1])

    class FatalCardModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.basic",
            target_card="登录与连接",
            priority=5,
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            _ = ctx
            raise ForbiddenClickError(
                zone_name="store_right_strip",
                x=850.0,
                y=500.0,
                original_x=850.0,
                original_y=500.0,
            )

    fatal_registry = ModuleRegistry([FatalCardModule()])
    fatal_assembler = CardAssembler(fatal_registry)
    with pytest.raises(ForbiddenClickError):
        fatal_assembler.assemble_cards(ctx)
