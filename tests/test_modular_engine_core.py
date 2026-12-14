"""真实执行引擎模块化内核、动态经济投影、阶段编排器与复合卡片合成器端到端测试（Ticket #48）。"""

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

    # 用户把 trade、museum、guild、guildShip、resident 的网页开关全部打开
    cfg["island"]["cargo"] = True
    cfg["island"]["museum"]["enabled"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["merchant"]["enabled"] = True
    cfg["island"]["resident"]["enabled"] = True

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

    # 只读不变量：原始配置完全不被篡改
    assert cfg == before_snapshot

    # 动态裁剪：即使网页开启了 trade / guild / guildShip，因未在当前注册表中注册消费模块，一律按 unimplemented 剔除
    assert projection.factory.active_demand_priority == ("museum", "resident", "factory")
    assert projection.farm.active_demand_priority == ("museum", "resident", "factory")
    dropped = dict(projection.dropped_demand_sources)
    assert dropped["trade"] == "unimplemented"
    assert dropped["guild"] == "unimplemented"
    assert dropped["guildShip"] == "unimplemented"

    # 3. 动态高优预留与零幽灵预留：
    #    - 未注册的 trade / guild 即使传入高额需求，绝不产生任何幽灵库存预留；
    #    - 新注册的消费模块 museum 自动建立高优库存预留（锁定 3 匹布匹中的 2 匹 + 1 瓶海藻酒），
    #      低优 resident 仅能消费剩余 1 匹自由库存布匹；
    #    - museum 缺口的 1 瓶海藻酒（需 2 - 预留 1，无在产）沿四层 DAG 准确向下拆解。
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
        StageSlot,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore

    # 1. 九大玩法域目录包均可无冲突独立导入，供下游 #49/#50/#51 并行落位模块文件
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
            stage_slots=(StageSlot.FULFILLMENT, StageSlot.BACKTRACK),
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
            stage_slots=(StageSlot.PERIPHERAL,),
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
            stage_slots=(StageSlot.PERIPHERAL,),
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
        """共享父能力 ID island.gather 的独立收尾子任务：不污染 56 项规范能力键集合。"""

        descriptor = ModuleDescriptor(
            module_id="island.floater",
            capability_id="island.gather",
            domain="island",
            target_card="资源",
            stage_slots=(StageSlot.PERIPHERAL,),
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
                        "metrics": [{"legacy": True}],  # 废弃字段，必须被合成器剔除
                        "headerStats": [{"label": "漂浮物", "value": "已打捞 2 个"}],
                    },
                },
            )

    # 故意先注册 pet.combat、暂不注册 pet.breed，验证海兽卡片为 partial，且重复注册同 module_id 报错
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
    assert "petFeed" not in proj.factory.active_demand_priority  # pet.breed 尚未注册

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

    # 严格仅输出 connected / partial 卡片，严禁任何 unimplemented 卡片键，且自动剥离废弃 layout.metrics
    assert set(cards_partial.keys()) == {"联盟", "海兽", "资源"}
    assert "世界" not in cards_partial
    assert "工厂" not in cards_partial
    assert "metrics" not in cards_partial["资源"]["layout"]
    assert [s["id"] for s in cards_partial["联盟"]["layout"]["overview"]["sections"]] == ["guild_order"]
    assert [s["id"] for s in cards_partial["海兽"]["layout"]["overview"]["sections"]] == ["pet_combat"]

    # 动态追加注册 FakePetBreedModule（注意注册顺序在 pet.combat 之后！）
    # 验证：1) 海兽卡片能力自动从 partial 升格为 connected；
    #       2) CardAssembler 按规范复合顺序确定性拼接 sections：pet_breed 在前，pet_combat 在后！
    registry.register(FakePetBreedModule())
    caps_full_pet = registry.derive_capabilities()
    card_caps_full_pet = resolve_account_card_capabilities("wechat_vision", caps_full_pet)
    assert card_caps_full_pet["海兽"] == "connected"
    assert card_caps_full_pet["联盟"] == "partial"

    cards_full_pet = assembler.assemble_cards(ctx)
    pet_card = cards_full_pet["海兽"]
    assert [s["id"] for s in pet_card["layout"]["overview"]["sections"]] == [
        "pet_breed",
        "pet_combat",
    ]
    assert [h["label"] for h in pet_card["layout"]["headerStats"]] == ["培育位", "战备槽"]
    assert [t["id"] for t in pet_card["layout"]["tables"]] == ["pet_breed_table", "pet_combat_table"]


async def test_cycle_orchestrator_priority_skip_reason_recoverable_degradation_and_fatal_passthrough(
    tmp_path,
) -> None:
    """Slice 3: CycleOrchestrator 驱动经济槽位与外围 priority + should_run 门控、单模块可恢复异常局部降级挂 alert、全局中断与致命异常穿透。"""
    import cv2
    import numpy as np
    import pytest

    from backend.engine.core import (
        BaseGameplayModule,
        CardAssembler,
        CardContribution,
        CycleContext,
        CycleOrchestrator,
        ModuleDescriptor,
        ModuleRegistry,
        StageModuleOutcome,
        StageSlot,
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
    # 用户将 museum 排在 resident 前面
    cfg["island"]["factory"]["demandPriority"] = ["museum", "resident", "factory"]
    cfg["island"]["museum"]["enabled"] = True
    cfg["island"]["resident"]["enabled"] = True

    acc = store.create_account(
        nickname="编排器测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="orch-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    account_id = int(acc["id"])
    store.begin_account_start(account_id)
    await sink.activate_epoch(account_id, "ep-orch-1")

    execution_trace: list[str] = []
    checkpoint_trace: list[str] = []

    class FakeStockSeedModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.factory",
            target_card="工厂",
            stage_slots=(StageSlot.OBSERVATION,),
            priority=10,
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            execution_trace.append(f"{stage.value}:island.factory")
            ctx.stock["布匹"] = 3
            return StageModuleOutcome(
                event={"module": "工厂", "title": "一趟收货完成", "desc": "盘点布匹×3"}
            )

    class FakeResidentModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.resident",
            target_card="居民需求",
            stage_slots=(StageSlot.FULFILLMENT,),
            demand_source="resident",
            establishes_reservation=False,
            priority=1,  # 即使静态 priority 更小，FULFILLMENT 槽位也严格按用户 effective_demand_priority 排在 museum 后！
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            execution_trace.append(f"{stage.value}:island.resident")
            ctx.submit_gross_demands("resident", {"布匹": 3})
            return None

    class FakeMuseumModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.museum",
            target_card="博物馆探宝",
            stage_slots=(StageSlot.FULFILLMENT,),
            demand_source="museum",
            establishes_reservation=True,
            priority=99,
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            execution_trace.append(f"{stage.value}:island.museum")
            ctx.submit_gross_demands("museum", {"布匹": 2, "海藻酒": 1})
            return None

    class FakeSkippedPeripheralModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.arena",
            target_card="竞技场",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=10,
        )

        def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
            _ = ctx
            return False, "今日免费挑战次数已耗尽"

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            execution_trace.append("stage6:battle.arena:SHOULD_NOT_RUN")
            return None

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="竞技场",
                header_stats=[{"label": "挑战次数", "value": "0/5"}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "info",
                    "title": "竞技场待命",
                    "desc": "常规信息",
                },
            )

    class FakeFlakyPeripheralModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="activity.seaKing",
            target_card="海商王",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=20,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            execution_trace.append("stage6:activity.seaKing:attempt")
            raise RuntimeError("行情面板局部 OCR 识别为空")

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海商王",
                header_stats=[{"label": "航次", "value": "--"}],
            )

    class FakeHealthyLatePeripheralModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=30,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            execution_trace.append("stage6:welfare.daily:done")
            return StageModuleOutcome(
                event={"module": "福利", "title": "挂机宝箱已领", "desc": "入账 1 项"}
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
            FakeHealthyLatePeripheralModule(),
            FakeResidentModule(),
            FakeFlakyPeripheralModule(),
            FakeMuseumModule(),
            FakeSkippedPeripheralModule(),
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
        epoch="ep-orch-1",
        sink=sink,
    )
    orchestrator = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
    )

    outcome = await orchestrator.run_guarded_cycle(
        desired_config=cfg,
        on_stage1_completed=lambda _ctx: checkpoint_trace.append("cp2_stage1"),
        on_stage5_completed=lambda _ctx: checkpoint_trace.append("cp3_stage5"),
    )

    assert outcome.status == "completed"
    ctx_done: CycleContext = outcome.result
    assert checkpoint_trace == ["cp2_stage1", "cp3_stage5"]

    # 验证执行顺序：
    # 1) stage1 先跑 island.factory；
    # 2) stage2 严格按用户 effective_demand_priority 先 museum 后 resident；
    # 3) stage6 跳过 battle.arena，activity.seaKing 抛可恢复异常后不中断，继续执行 priority=30 的 welfare.daily！
    assert execution_trace == [
        "stage1:island.factory",
        "stage2:island.museum",
        "stage2:island.resident",
        "stage6:activity.seaKing:attempt",
        "stage6:welfare.daily:done",
    ]
    assert ctx_done.reservations_by_source["museum"] == {"布匹": 2}
    assert ctx_done.consumed_inventory_by_source["resident"] == {"布匹": 1}
    assert ctx_done.gap_plan is not None
    assert ctx_done.gap_plan.factory_net_gaps["海藻酒"] == 1

    # 验证单模块局部降级按 module_id 隔离，未触发全局安全熔断
    assert safety.degradation.is_module_degraded("activity.seaKing") is True
    assert safety.degradation.is_module_degraded("welfare.daily") is False

    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx_done)

    # 跳过原因自动投影到卡片 latest
    assert "今日免费挑战次数已耗尽" in cards["竞技场"]["latest"]["title"] or (
        "今日免费挑战次数已耗尽" in cards["竞技场"]["latest"]["desc"]
    )
    # 降级模块自动挂载 layout.alert，健康模块无 alert
    assert cards["海商王"]["layout"]["alert"]["type"] == "warning"
    assert "activity.seaKing" in cards["海商王"]["layout"]["alert"]["message"]
    assert "行情面板局部 OCR 识别为空" in cards["海商王"]["layout"]["alert"]["message"]
    assert "alert" not in cards["福利"]["layout"]

    # 验证致命异常与黑名单异常严禁被编排器吞没（必须穿透）
    class FakeForbiddenClickModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=5,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            raise ForbiddenClickError(
                zone_name="trial_sweep_diamond_btn",
                x=700.0,
                y=650.0,
                original_x=700.0,
                original_y=650.0,
            )

    fatal_orch = CycleOrchestrator(
        registry=ModuleRegistry([FakeForbiddenClickModule()]),
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
    )
    with pytest.raises(ForbiddenClickError):
        await fatal_orch.run_guarded_cycle(desired_config=cfg)

    class FakeCircuitBreakerModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather",
            target_card="资源",
            stage_slots=(StageSlot.GATHER,),
            priority=10,
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            _ = (stage, ctx)
            raise CircuitBreakerTrippedError(
                CircuitBreakerReport(
                    fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                    reason="阶段 3 返基地遭遇未知强遮挡弹窗",
                    stage="stage3",
                    snapshot_path=None,
                    tripped_at_ms=bundle.ports.clock.now_ms(),
                )
            )

    cb_orch = CycleOrchestrator(
        registry=ModuleRegistry([FakeCircuitBreakerModule()]),
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
    )
    cb_outcome = await cb_orch.run_guarded_cycle(desired_config=cfg)
    assert cb_outcome.status == "circuit_breaker"
    assert cb_outcome.breaker is not None
    assert "未知强遮挡" in cb_outcome.breaker.reason


async def test_real_execution_engine_e2e_custom_module_registry_http_lifecycle_and_cascade_cleanup(
    tmp_path,
) -> None:
    """Slice 4: RealExecutionEngine + FastAPI + StateStore 最高接缝端到端验证自定义消费模块、复合卡片切换、跳过原因 latest 投影、单模块降级隔离与跨轮台账/冷却级联清理。"""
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
        ModuleDescriptor,
        ModuleRegistry,
        StageModuleOutcome,
        StageSlot,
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

    round_events_log: list[str] = []

    class FakeBasicCalibrationModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.basic",
            target_card="登录与连接",
            stage_slots=(StageSlot.CALIBRATION,),
            priority=10,
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            round_events_log.append(f"{stage.value}:island.basic")
            ctx.top_bar = TopBarObservation(
                level=35,
                power_text="320万",
                gold_text="800万",
                diamond_text="1200",
            )
            return StageModuleOutcome(
                event={
                    "module": "登录与连接",
                    "status": "info",
                    "title": "顶栏属性观测完成",
                    "desc": "Lv.35 · 战力 320万",
                }
            )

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

    class FakeFactoryStockModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.factory",
            target_card="工厂",
            stage_slots=(StageSlot.OBSERVATION,),
            priority=10,
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            round_events_log.append(f"{stage.value}:island.factory")
            ctx.stock["布匹"] = 4
            ctx.stock["海藻酒"] = 1
            return StageModuleOutcome(
                busy_work=True,
                event={
                    "module": "工厂",
                    "status": "success",
                    "title": "一趟库存建账完成",
                    "desc": "布匹×4 · 海藻酒×1",
                },
            )

        def build_card(self, ctx: CycleContext) -> CardContribution:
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
                    "desc": f"海藻酒净缺口={ctx.gap_plan.factory_net_gaps.get('海藻酒', 0) if ctx.gap_plan else 0}",
                },
            )

    class FakeMuseumConsumerModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.museum",
            target_card="博物馆探宝",
            stage_slots=(StageSlot.FULFILLMENT,),
            demand_source="museum",
            establishes_reservation=True,
            priority=20,
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            round_events_log.append(f"{stage.value}:island.museum")
            assert ctx.get_config_slice("island", "museum", "enabled") is True
            ctx.submit_gross_demands("museum", {"布匹": 3, "海藻酒": 2})
            return StageModuleOutcome(
                event={
                    "module": "博物馆探宝",
                    "status": "success",
                    "title": "博物馆展品需求预留完成",
                    "desc": "锁定布匹×3、海藻酒×1",
                }
            )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            reserved = ctx.reservations_by_source.get("museum", {})
            return CardContribution(
                card_name="博物馆探宝",
                header_stats=[{"label": "预留布匹", "value": str(reserved.get("布匹", 0))}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success",
                    "title": "博物馆需求已锁定库存预留",
                    "desc": f"预留：{reserved}",
                },
            )

    class FakeResidentConsumerModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.resident",
            target_card="居民需求",
            stage_slots=(StageSlot.FULFILLMENT,),
            demand_source="resident",
            establishes_reservation=False,
            priority=10,
        )

        async def execute_stage(
            self, stage: StageSlot, ctx: CycleContext
        ) -> StageModuleOutcome | None:
            round_events_log.append(f"{stage.value}:island.resident")
            ctx.submit_gross_demands("resident", {"布匹": 3})
            return None

        def build_card(self, ctx: CycleContext) -> CardContribution:
            consumed = ctx.consumed_inventory_by_source.get("resident", {})
            return CardContribution(
                card_name="居民需求",
                header_stats=[{"label": "自由交付布匹", "value": str(consumed.get("布匹", 0))}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "info",
                    "title": "居民自由库存履约完成",
                    "desc": f"仅消费自由库存：{consumed}",
                },
            )

    class FakeTrialQuotaCooldownModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=10,
        )

        def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
            proxy = ctx.for_module("battle.trial")
            ready, due_at = proxy.is_cooldown_ready("nextDueAt")
            if not ready and due_at is not None:
                sweeps = int(proxy.get_daily_state().get("sweepsToday", 0))
                return False, f"5h 冷却未到期（今日已扫 {sweeps} 次）"
            return True, ""

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            round_events_log.append("stage6:battle.trial")
            proxy = ctx.for_module("battle.trial")
            prev = int(proxy.get_daily_state().get("sweepsToday", 0))
            await proxy.update_daily_state({"sweepsToday": prev + 3})
            await proxy.update_cooldowns({"nextDueAt": ctx.now_ms() + 5 * 3600 * 1000})
            return StageModuleOutcome(
                event={
                    "module": "试炼副本",
                    "status": "success",
                    "title": "免费试炼扫荡完成",
                    "desc": "免费扫荡 3 次",
                }
            )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            sweeps = int(ctx.for_module("battle.trial").get_daily_state().get("sweepsToday", 0))
            return CardContribution(
                card_name="试炼副本",
                header_stats=[{"label": "今日扫荡", "value": f"{sweeps} 次"}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success" if sweeps > 0 else "info",
                    "title": f"试炼副本今日累计 {sweeps} 次",
                    "desc": "零钻石纯免费",
                },
            )

    class FakePetBreedModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.pet.breed",
            target_card="海兽",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=15,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            round_events_log.append("stage6:island.pet.breed")
            return None

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海兽",
                sections=[{"id": "pet_breed", "title": "海兽培育室", "status": "孵化中"}],
                header_stats=[{"label": "培育位", "value": "1/1"}],
                latest={"ts": ctx.now_ms(), "status": "info", "title": "海兽培育室已同步", "desc": "孵化中"},
            )

    class FakeFlakyActivityModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="activity.general",
            target_card="活动",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=25,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            round_events_log.append("stage6:activity.general")
            raise ValueError("活动横幅局部 OCR 模糊")

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="活动",
                header_stats=[{"label": "活动状态", "value": "巡检中"}],
            )

    class FakePetCombatModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.pet.combat",
            target_card="海兽",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=30,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            round_events_log.append("stage6:island.pet.combat")
            return None

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="海兽",
                sections=[{"id": "pet_combat", "title": "海兽战备室", "status": "满编"}],
                header_stats=[{"label": "战备槽", "value": "3/3"}],
                latest={"ts": ctx.now_ms(), "status": "success", "title": "海兽战备室已同步", "desc": "满编"},
            )

    class FakeWelfareTailModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=40,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            round_events_log.append("stage6:welfare.daily")
            await ctx.update_module_daily_state("welfare.daily", {"chestClaimed": 1})
            return None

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

    # 初始仅注册海兽的 1 个子模块（pet.breed），验证 /capabilities 自动推导为 partial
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
            busy_cooldown_min_s=240.0,
            busy_cooldown_max_s=300.0,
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

            # 1. 验证 HTTP /capabilities 自动由 ModuleRegistry 动态推导（海兽仅 1 子模块 -> partial；未注册 trade/guild -> unimplemented）
            caps_resp_1 = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            assert caps_resp_1["modules"]["island.museum"] == "connected"
            assert caps_resp_1["modules"]["island.cargo"] == "unimplemented"
            assert caps_resp_1["demandSources"]["museum"] == "connected"
            assert caps_resp_1["demandSources"]["trade"] == "unimplemented"
            assert caps_resp_1["logCards"]["海兽"] == "partial"
            assert caps_resp_1["logCards"]["博物馆探宝"] == "connected"
            assert caps_resp_1["logCards"]["贸易港口"] == "unimplemented"

            # 动态追加注册海兽第 2 个子模块（pet.combat），验证 /capabilities 自动切换为 connected
            real_engine.register_module(FakePetCombatModule())
            caps_resp_2 = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            assert caps_resp_2["logCards"]["海兽"] == "connected"

            # 2. 更新角色期望配置：故意将未注册的 trade / guild 与已注册的 museum / resident 同时开启并排入优先级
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
                "factory",
            ]
            save_res = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg, "note": "启用动态消费模块"},
            )
            assert save_res.status_code == 200

            # 3. 启动引擎（检查点 1）：验证排产投影仅保留 museum > resident > factory，且初始快照零 unimplemented 键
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

            # 4. 第 1 轮完整周期巡检（覆盖检查点 2、3、4）
            step1 = await real_engine.step_duty_cycle(aid)
            assert step1 == "cycled"
            assert round_events_log == [
                "stage0:island.basic",
                "stage1:island.factory",
                "stage2:island.museum",
                "stage2:island.resident",
                "stage6:battle.trial",
                "stage6:island.pet.breed",
                "stage6:activity.general",
                "stage6:island.pet.combat",
                "stage6:welfare.daily",
            ]

            r1_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert r1_state["runStatus"] == "cooling"
            assert r1_state["roleCard"]["level"] == 35
            assert r1_state["roleCard"]["powerText"] == "320万"
            # museum 锁定 3 匹布匹，resident 仅消费剩余 1 匹自由布匹（未注册 trade/guild 零幽灵预留）
            assert r1_state["modules"]["博物馆探宝"]["layout"]["headerStats"][0]["value"] == "3"
            assert r1_state["modules"]["居民需求"]["layout"]["headerStats"][0]["value"] == "1"
            # activity.general 抛可恢复异常仅局部降级并挂 alert，同轮后续 pet.combat 与 welfare.daily 正常完成且未熔断
            assert r1_state["modules"]["活动"]["layout"]["alert"]["type"] == "warning"
            assert "activity.general" in r1_state["modules"]["活动"]["layout"]["alert"]["message"]
            assert r1_state["modules"]["福利"]["layout"]["headerStats"][0]["value"] == "1 项"

            # 验证 module_states_json 与 cooldowns_json 已持久化落库
            assert store.get_module_daily_state(aid, "battle.trial", now_ms=bundle.ports.clock.now_ms()) == {
                "sweepsToday": 3
            }
            persisted_cd = store.get_module_cooldowns(aid, "battle.trial")
            assert persisted_cd["nextDueAt"] == bundle.ports.clock.now_ms() + 5 * 3600 * 1000

            # 5. 推进虚拟时钟 10 分钟（跨过 4~5 分钟引擎轮间冷却，但仍在 battle.trial 5h 模块冷却内）执行第 2 轮巡检
            round_events_log.clear()
            bundle.clock.advance(600.0)
            step2 = await real_engine.step_duty_cycle(aid)
            assert step2 == "cycled"
            # battle.trial 被 should_run 冷却门控跳过，activity.general 因当前会话已局部降级亦被跳过
            assert "stage6:battle.trial" not in round_events_log
            assert "stage6:activity.general" not in round_events_log
            assert "stage6:welfare.daily" in round_events_log

            r2_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            trial_latest = r2_state["modules"]["试炼副本"]["latest"]
            assert "5h 冷却未到期（今日已扫 3 次）" in (
                f"{trial_latest.get('title', '')} {trial_latest.get('desc', '')}"
            )
            assert r2_state["modules"]["活动"]["layout"]["alert"]["type"] == "warning"

            # 6. 停止并删除角色：验证 module_states_json 与 cooldowns_json 随角色外键级联清理零残留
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


async def test_modular_engine_stage_event_aggregation_and_global_fatal_circuit_breaker_e2e(
    tmp_path,
) -> None:
    """Slice 5: 验证同阶段多模块事件严格收敛为至多 1 条业务聚合事件，且全局致命故障穿透编排器触发原子安全熔断停机。"""
    import cv2
    import httpx
    import numpy as np

    from backend.app import create_app
    from backend.engine.core import (
        BaseGameplayModule,
        CardContribution,
        CycleContext,
        ModuleDescriptor,
        ModuleRegistry,
        StageModuleOutcome,
        StageSlot,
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

    trip_fatal = {"active": False}

    class FakePeripheralA(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=10,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            if trip_fatal["active"] and ctx.safety is not None:
                breaker = await ctx.safety.trigger_circuit_breaker(
                    fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                    reason="检测到强制版本升级阻断弹窗",
                    stage="stage6",
                )
                raise CircuitBreakerTrippedError(breaker)
            return StageModuleOutcome(
                event={
                    "module": "试炼副本",
                    "status": "success",
                    "title": "试炼扫荡完成",
                    "desc": "免费扫荡 5 次",
                }
            )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="试炼副本",
                latest={"ts": ctx.now_ms(), "status": "success", "title": "试炼已同步", "desc": ""},
            )

    class FakePeripheralB(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=20,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            return StageModuleOutcome(
                event={
                    "module": "福利",
                    "status": "success",
                    "title": "福利领取完成",
                    "desc": "收取挂机宝箱",
                }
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
        module_registry=ModuleRegistry([FakePeripheralA(), FakePeripheralB()]),
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            calm_cooldown_min_s=60.0,
            calm_cooldown_max_s=60.0,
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
                        "nickname": "聚合与熔断验证号",
                        "channel": "微信小游戏",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])

            await client.post(f"/api/game-accounts/{aid}/start", json={})
            assert await real_engine.step_duty_cycle(aid) == "cycled"

            # 同处 stage6 的两个模块均上报了事件，必须严格聚合为单条 stage6 业务事件
            hist = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")
            ).json()["data"]["events"]
            stage6_events = [
                ev
                for ev in hist
                if (ev.get("meta") or {}).get("stage") == "stage6"
            ]
            assert len(stage6_events) == 1
            assert "免费扫荡 5 次" in stage6_events[0]["desc"]
            assert "收取挂机宝箱" in stage6_events[0]["desc"]
            assert stage6_events[0]["module"] in {"试炼副本", "福利"}

            # 第 2 轮触发全局致命阻断故障：必须穿透 CycleOrchestrator 触发安全熔断（isStarted=False, runStatus="error"）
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
    """PR #53 审查修复：单模块执行异常与卡片投影异常触发局部降级时必须记录 WARNING 日志与堆栈，且不触发全局安全熔断。"""
    import logging

    import pytest

    from backend.engine.core import (
        BaseGameplayModule,
        CardAssembler,
        CardContribution,
        CycleContext,
        CycleOrchestrator,
        ModuleDescriptor,
        ModuleRegistry,
        StageModuleOutcome,
        StageSlot,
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

    bundle = build_offline_platform_ports(
        frames=[],
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
    )
    safety = SafetyRuntime(
        ports=bundle.ports,
        sink=sink,
        account_id=account_id,
        epoch="ep-deg-log-1",
    )

    executed: list[str] = []

    class ExplodingExecModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="activity.general",
            target_card="活动",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=10,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            raise RuntimeError("模拟单模块执行期 OCR 解析崩溃")

        def build_card(self, ctx: CycleContext) -> CardContribution | None:
            _ = ctx
            return None

    class ExplodingCardModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="battle.trial",
            target_card="试炼副本",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=20,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            executed.append("battle.trial")
            return None

        def build_card(self, ctx: CycleContext) -> CardContribution | None:
            _ = ctx
            raise ValueError("模拟单模块卡片投影字段缺失")

    class HealthySiblingModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="welfare.daily",
            target_card="福利",
            stage_slots=(StageSlot.PERIPHERAL,),
            priority=30,
        )

        async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
            _ = ctx
            executed.append("welfare.daily")
            return None

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="福利",
                latest={"ts": ctx.now_ms(), "status": "success", "title": "福利正常", "desc": ""},
            )

    registry = ModuleRegistry(
        [ExplodingExecModule(), ExplodingCardModule(), HealthySiblingModule()]
    )
    projection = project_scheduling_config(cfg, module_registry=registry)
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
    )
    assembler = CardAssembler(registry)

    with caplog.at_level(logging.WARNING):
        caplog.clear()
        ctx = await orch.run_cycle_on_clean_hud(desired_config=cfg)
        cards = assembler.assemble_cards(ctx)

    # 1. 同轮后续模块正常运行、未触发全局熔断
    assert executed == ["battle.trial", "welfare.daily"]
    assert safety.degradation.is_module_degraded("activity.general") is True
    assert safety.degradation.is_module_degraded("battle.trial") is True
    assert safety.degradation.is_module_degraded("welfare.daily") is False
    assert store.get_account(account_id)["isStarted"] is True
    assert "福利" in cards
    assert cards["活动"]["layout"]["alert"]["type"] == "warning"
    assert cards["试炼副本"]["layout"]["alert"]["type"] == "warning"

    # 2. CycleOrchestrator 执行期局部降级记录 WARNING + module_id + stage + 完整堆栈
    orch_warnings = [
        r
        for r in caplog.records
        if r.name == "backend.engine.core.orchestrator" and r.levelno == logging.WARNING
    ]
    assert len(orch_warnings) == 1
    assert "activity.general" in orch_warnings[0].getMessage()
    assert StageSlot.PERIPHERAL.value in orch_warnings[0].getMessage()
    assert orch_warnings[0].exc_info is not None
    assert orch_warnings[0].exc_info[0] is RuntimeError
    assert "模拟单模块执行期 OCR 解析崩溃" in str(orch_warnings[0].exc_info[1])

    # 3. CardAssembler 卡片投影局部降级记录 WARNING + module_id + card_name + 完整堆栈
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

    # 4. 致命穿透异常依然原样穿透（不降级、不吞没）
    class FatalCardModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.basic",
            target_card="登录与连接",
            stage_slots=(StageSlot.PERIPHERAL,),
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
