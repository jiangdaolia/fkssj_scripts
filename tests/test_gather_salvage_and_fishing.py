"""Ticket #63 TDD 离线回放与契约测试：拾荒（island.gather.salvage）与钓鱼（island.gather.fishing）一等模块。

测试接缝：
- 接缝 1：TaskScheduler + SharedResourceLedger + PlatformPorts 离线六端口回放 + SafetyRuntime + StateStore / EngineSink；
- 接缝 2：自定义 ModuleRegistry（单模块 / 双模块 / 联合漂浮物）+ CardAssembler「资源」复合卡片与阶段事件聚合；
- 接缝 3：RecordingInputDriver 全链路零付费硬黑名单与零 Out-of-scope（升级 / 图鉴 / 前往升级）触碰校验。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    TaskExecutionOutcome,
    TaskRole,
    TaskScheduler,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.island.gather.materials import (
    LIVE_BASIC_MATERIAL_ORDER,
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    get_basic_material_statuses,
    set_basic_material_statuses,
)
from tests.helpers.autonomous_stubs import DemandSeedModule, FunctionTaskUnit
from backend.engine.pipeline_types import BasicMaterialStatus
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


# Out-of-scope / 禁止误触矩形（来源实机探查 #57 / #58）
OUT_OF_SCOPE_RECTS: dict[str, tuple[int, int, int, int]] = {
    "facility_left_upgrade": (324, 940, 435, 1090),
    "salvage_bottom_upgrade": (560, 1445, 690, 1589),
    "fishing_bottom_upgrade": (433, 1459, 552, 1590),
    "fishing_bottom_codex": (587, 1459, 706, 1590),
    "storage_go_upgrade": (535, 1397, 670, 1457),
}


def _assert_no_forbidden_or_out_of_scope_clicks(
    bundle: Any,
    tpl_store: VisionTemplateStore,
) -> None:
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
    for act in bundle.raw_input.clicks:
        assert act.x is not None and act.y is not None
        for rect_name, (x1, y1, x2, y2) in OUT_OF_SCOPE_RECTS.items():
            # 全屏「恭喜获得」结算层安全空白点 (560, 1545) 仅在退出后结算遮罩上点击，不处于子场景底部按钮层
            if (
                rect_name == "salvage_bottom_upgrade"
                and "dismiss_settlement" in act.label
                and (round(act.x, 1), round(act.y, 1)) == (560.0, 1545.0)
            ):
                continue
            assert not (x1 <= act.x <= x2 and y1 <= act.y <= y2), (
                f"点击 ({act.x}, {act.y}) label={act.label!r} 误触 Out-of-scope 区域 {rect_name}"
            )


def _create_account_and_sink(tmp_path: Path, name: str = "gather63.db") -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / name)
    acc = store.create_account(
        nickname="拾荒钓鱼测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="acc-gather-63",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


# ---------------------------------------------------------------------------
# Slice 1: CardAssembler 复合网格按 id 去重 + island.gather.* 主卡推断与活跃卡兼容
# ---------------------------------------------------------------------------


def test_card_assembler_deduplicates_composite_grid_items_and_resolves_gather_submodules(
    tmp_path: Path,
) -> None:
    """自定义注册表装配多个 island.gather.* 子模块时，主卡自动推断为「资源」且复合 grid.items 按 id 零重复。"""
    _, sink, account_id = _create_account_and_sink(tmp_path, "slice1_card.db")

    class _StubGatherA(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.salvage",
            domain="island",
            priority=10,
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="资源",
                module_id=self.descriptor.module_id,
                header_stats=[
                    *build_resource_card_base_header_stats(ctx),
                    {"label": "拾荒", "value": "已完成"},
                ],
                kv_list=[
                    {"label": "本轮主动补采场景", "value": "拾荒"},
                    {"label": "拾荒补采", "value": "木材+40"},
                ],
                grid=build_basic_material_grid(get_basic_material_statuses(ctx)),
                latest={"ts": ctx.now_ms(), "status": "success", "title": "拾荒完成", "desc": "木材+40"},
            )

    class _StubGatherB(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.fishing",
            domain="island",
            priority=20,
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="资源",
                module_id=self.descriptor.module_id,
                header_stats=[
                    *build_resource_card_base_header_stats(ctx),
                    {"label": "钓鱼", "value": "已完成"},
                ],
                kv_list=[
                    {"label": "本轮主动补采场景", "value": "拾荒、钓鱼"},
                    {"label": "钓鱼补采", "value": "鱼+80"},
                ],
                grid=build_basic_material_grid(get_basic_material_statuses(ctx)),
                latest={"ts": ctx.now_ms(), "status": "success", "title": "钓鱼完成", "desc": "鱼+80"},
            )

    mod_a = _StubGatherA()
    mod_b = _StubGatherB()
    assert mod_a.descriptor.target_card == "资源"
    assert mod_b.descriptor.target_card == "资源"

    reg = ModuleRegistry([mod_a, mod_b])
    proj = project_scheduling_config({}, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-slice1",
        config_revision=1,
        projection_version=1,
        run_status="running",
        now_ms=1_700_000_000_000,
        window_title="疯狂水世界",
        desired_config={},
        projection=proj,
        sink=sink,
        registered_module_ids=frozenset(reg.module_ids),
    )
    set_basic_material_statuses(
        ctx,
        {
            mat: BasicMaterialStatus(
                material=mat,
                scene="钓鱼" if mat == "鱼" else ("拾荒" if mat in ("木材", "塑料", "碎布") else "潜水"),
                owned=100,
                cap=500,
                ratio=0.2,
                is_full=False,
            )
            for mat in LIVE_BASIC_MATERIAL_ORDER
        },
    )

    assembler = CardAssembler(reg, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    assert "资源" in cards
    layout = cards["资源"]["layout"]
    grid_ids = [item["id"] for item in layout["grid"]["items"]]
    assert len(grid_ids) == len(LIVE_BASIC_MATERIAL_ORDER) == 7
    assert len(set(grid_ids)) == 7
    header_labels = [h["label"] for h in layout["headerStats"]]
    assert header_labels.count("战力") == 1
    assert "拾荒" in header_labels and "钓鱼" in header_labels


# ---------------------------------------------------------------------------
# 离线帧合成与通用编排辅助
# ---------------------------------------------------------------------------


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_blank_frame(color: tuple[int, int, int] = (52, 48, 72)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)


def _make_subscene_frame_with_gear(
    store: VisionTemplateStore,
    *,
    gear_value: int,
    bg_color: tuple[int, int, int] = (72, 95, 118),
) -> np.ndarray:
    from backend.engine.modules.island.gather.subscene import GATHER_AUTO_GEAR_ROI

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    frame[gy1:gy2, gx1:gx2] = int(gear_value)
    return frame


async def _run_stage3_with_modules(
    *,
    modules: list[BaseGameplayModule],
    bundle: Any,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    desired_config: dict[str, Any],
    stock: dict[str, int] | None = None,
    gatherable_net_gaps: dict[str, int] | None = None,
    gather_poll_interval_s: float = 60.0,
    gather_max_dwell_s: float = 300.0,
) -> tuple[CycleContext, ModuleRegistry]:
    effective_modules = list(modules)
    if gatherable_net_gaps:
        effective_modules.append(DemandSeedModule())
    registry = ModuleRegistry(effective_modules)
    projection = project_scheduling_config(desired_config, module_registry=registry)
    from backend.engine.core.demand_table import ModuleDemandTable

    ledger = SharedResourceLedger()
    demand_table = ModuleDemandTable(registry=registry, epoch=safety.epoch)
    scheduler = TaskScheduler(registry=registry, ledger=ledger, demand_table=demand_table)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=desired_config,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        registered_module_ids=frozenset(registry.module_ids),
        module_params={"island.gather.poll_interval_s": gather_poll_interval_s, "island.gather.max_dwell_s": gather_max_dwell_s},
    )
    ctx.ledger = ledger
    ctx.demand_table = demand_table
    await ctx.hydrate_persisted_state()
    if stock:
        ledger.set_inventory_snapshot(stock=dict(stock))
    if gatherable_net_gaps:
        demand_table.set_demands(
            "test.demand_seed:consumer",
            dict(gatherable_net_gaps),
            demand_source="trade",
        )
    await scheduler.hydrate(ctx)
    steps = await scheduler.drain_until_quiescent(ctx)
    ctx.set_module_output("_test_scheduler_steps", steps)
    return ctx, registry


# ---------------------------------------------------------------------------
# Slice 2: IslandSalvageModule 门控、4 步导航、正交验真、记忆态防反关停、60s 胶囊/返航/达标/300s 撤回
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_salvage_switch_disabled_zero_capture_and_full_or_healthy_skip(
    tmp_path: Path,
) -> None:
    """拾荒开关关闭时零截屏零点击跳过 switch_disabled；全满或达标无缺口时懒加载共享水位后零点击跳过。"""
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.pipeline_types import GatherSceneRun

    _, sink, account_id = _create_account_and_sink(tmp_path, "salvage_gate.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)

    # 1. 开关关闭 -> 零截屏、零点击、记录 switch_disabled
    bundle_off = build_offline_platform_ports(
        frames=[("hud_never_read", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    safety_off = SafetyRuntime(ports=bundle_off.ports, account_id=account_id, epoch="ep-s-off", sink=sink)
    ctx_off, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule()],
        bundle=bundle_off,
        safety=safety_off,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": False}},
    )
    assert bundle_off.window.capture_count == 0
    assert len(bundle_off.raw_input.clicks) == 0
    assert "island.gather.salvage:collect" not in ctx_off.executed_tasks

    # 2. 开关开启但木材/塑料/碎布全部满仓 -> 仅采样 1 帧水位、零点击跳过 warehouse_full
    bundle_full = build_offline_platform_ports(
        frames=[("hud_full", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle_full.ocr.register(
        "hud_full",
        "basic_materials_bar",
        [
            OcrLine("鱼: 100/500", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 200/500", 0.99),
            OcrLine("玻璃: 200/500", 0.99),
            OcrLine("海藻: 200/500", 0.99),
        ],
    )
    safety_full = SafetyRuntime(ports=bundle_full.ports, account_id=account_id, epoch="ep-s-full", sink=sink)
    ctx_full, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule()],
        bundle=bundle_full,
        safety=safety_full,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
        gatherable_net_gaps={"木材": 50},
    )
    # 六阶段门禁：entry_gate(1) + withdraw 首帧检查(1) + exit_gate(1) = 3 次零点击门禁截帧
    assert bundle_full.window.capture_count == 3
    assert len(bundle_full.raw_input.clicks) == 0
    run_full = ctx_full.get_module_output("island.gather.salvage")
    assert isinstance(run_full, GatherSceneRun)
    assert run_full.skipped_reason == "warehouse_full"


@pytest.mark.asyncio
async def test_salvage_full_lifecycle_row3_nav_memory_auto_60s_capsules_settlement_and_real_diff(
    tmp_path: Path,
) -> None:
    """拾荒完整闭环：第 3 行木材 4 步导航 -> 拾荒收正交验真 -> 记忆态不反关停 -> 60s 三胶囊全满 -> 红返回 + 艺术字误识结算层关闭 -> 真实差额回写。"""
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import (
        CENTERED_FACILITY_PT,
        GATHER_AUTO_TOGGLE_PT,
        GATHER_SETTLEMENT_DISMISS_PT,
        GATHER_SUBSCENE_RED_BACK_PT,
        GO_GET_FIRST_ROW_PT,
        SALVAGE_NAV_SPEC,
    )
    from backend.engine.pipeline_types import GatherSceneRun

    _, sink, account_id = _create_account_and_sink(tmp_path, "salvage_happy.db")
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_storage = _make_blank_frame((52, 48, 72))
    f_go_get = _make_blank_frame((56, 54, 78))
    f_centered = _make_clean_hud_frame(tpl_store)
    f_spin_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=40)
    f_spin_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=110)  # MAD = 70 >= 3.0
    f_poll_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=75)
    f_poll_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=95)
    f_settlement = _make_blank_frame((38, 38, 48))

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_storage),
            ("go_get", f_go_get),
            ("centered", f_centered),
            ("salvage_entry_1", f_spin_1),
            ("salvage_entry_2", f_spin_2),
            ("salvage_poll_1", f_poll_1),
            ("salvage_poll_2", f_poll_2),
            ("salvage_before_wd", f_poll_2),
            ("salvage_wd_cur", f_poll_2),
            ("salvage_settlement", f_settlement),
            ("hud_after_return", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )

    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 450/500", 0.99),
            OcrLine("塑料: 300/500", 0.99),
            OcrLine("木材: 200/500", 0.99),
            OcrLine("碎布: 350/500", 0.99),
            OcrLine("废金属: 450/500", 0.99),
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 450/500", 0.99),
        ],
    )
    bundle.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    # 正交进场锚点：兼容艺术字/近形字「拾荒收狭」
    bundle.ocr.register("salvage_entry_1", "salvage_header", [OcrLine("拾荒收狭", 0.92)])
    # Poll 1：尚未达标也未全满（左木材 cx=310, 中塑料 cx=480, 右碎布 cx=650）
    bundle.ocr.register(
        "salvage_poll_1",
        "salvage_capsules",
        [
            OcrLine("40", 0.98, bbox=(290, 355, 330, 385)),
            OcrLine("30", 0.98, bbox=(460, 355, 500, 385)),
            OcrLine("20", 0.98, bbox=(630, 355, 670, 385)),
        ],
    )
    # Poll 2：顶部三胶囊全满仓
    bundle.ocr.register(
        "salvage_poll_2",
        "salvage_capsules",
        [
            OcrLine("已满仓", 0.99, bbox=(280, 355, 340, 385)),
            OcrLine("已满仓", 0.99, bbox=(450, 355, 510, 385)),
            OcrLine("已满仓", 0.99, bbox=(620, 355, 680, 385)),
        ],
    )
    # 退出后弹出不会自动消散的「恭喜获得」结算层（模拟艺术字近形误识 + 底部点击空白区域关闭）
    bundle.ocr.register("salvage_settlement", "modal_header", [OcrLine("茄喜获得", 0.72)])
    bundle.ocr.register("salvage_settlement", "modal_footer", [OcrLine("点击空白区域关闭", 0.96)])
    # 返回干净 HUD 零点击复采真实库存（多趟自动入库后三项均已满仓 500/500）
    bundle.ocr.register(
        "hud_after_return",
        "basic_materials_bar",
        [
            OcrLine("鱼: 450/500", 0.99),
            OcrLine("塑料: 500/500", 0.99),
            OcrLine("木材: 500/500", 0.99),
            OcrLine("碎布: 500/500", 0.99),
            OcrLine("废金属: 450/500", 0.99),
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 450/500", 0.99),
        ],
    )

    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s-happy", sink=sink)
    t0 = bundle.clock.monotonic()
    ctx, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0)],
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )

    run = ctx.get_module_output("island.gather.salvage")
    assert isinstance(run, GatherSceneRun)
    assert run.entered is True
    assert run.auto_enabled is True
    assert run.stop_reason == "full"
    assert run.polls_executed == 2
    # 真实差额回写（而非单趟胶囊数 40/30/20）
    assert run.gained == {"木材": 300, "塑料": 200, "碎布": 150}
    assert ctx.get_output("island.gather:_gained_materials") == {"木材": 300, "塑料": 200, "碎布": 150}
    statuses = get_basic_material_statuses(ctx)
    assert statuses["木材"].owned == 500
    assert statuses["木材"].is_full is True
    assert ctx.ledger is not None
    assert ctx.ledger.stock["木材"] == 500
    assert ctx.get_output("island.gather:_scenes_entered") == ("拾荒",)

    # 校验虚拟时钟推进（0.25s MAD + 2 * 60s = 120.25s）
    assert (bundle.clock.monotonic() - t0) == pytest.approx(120.25, abs=0.2)

    # 校验 4 步导航 + 零反关停自动 + 左下红返回 + 关闭结算层
    pts = [(round(c.x, 1), round(c.y, 1)) for c in bundle.raw_input.clicks]
    assert pts == [
        (95.0, 340.0),
        SALVAGE_NAV_SPEC.storage_get_pt,     # (720.0, 724.0) 第 3 行木材
        GO_GET_FIRST_ROW_PT,                 # (715.0, 768.0)
        CENTERED_FACILITY_PT,                # (447.0, 865.0)
        SALVAGE_NAV_SPEC.facility_action_pt, # (525.0, 1010.0)
        GATHER_SUBSCENE_RED_BACK_PT,         # (65.0, 1515.0)
        GATHER_SETTLEMENT_DISMISS_PT,        # (560.0, 1545.0)
    ]
    assert GATHER_AUTO_TOGGLE_PT not in pts
    _assert_no_forbidden_or_out_of_scope_clicks(bundle, tpl_store)


@pytest.mark.asyncio
async def test_salvage_stops_on_center_return_prompt_target_met_and_300s_max_dwell(
    tmp_path: Path,
) -> None:
    """拾荒支持底部 升级+自动（无图鉴）正交验真，以及中部 返航/全部满仓、可见增量明确达标、300s 驻留上限三类终止路径。"""
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.pipeline_types import GatherSceneRun

    _, sink, account_id = _create_account_and_sink(tmp_path, "salvage_stops.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_blank_frame()
    f_spin_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=35)
    f_spin_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=115)
    f_poll = _make_subscene_frame_with_gear(tpl_store, gear_value=80)

    # --- A: 底部 升级+自动（无图鉴）验真 + 中部「返航 (全部满仓)」终止 ---
    b_ret = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_spin_1),
            ("entry_2", f_spin_2),
            ("poll_1", f_poll),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_ret.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [OcrLine("木材: 200/500", 0.99), OcrLine("塑料: 450/500", 0.99), OcrLine("碎布: 450/500", 0.99)],
    )
    b_ret.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_ret.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    # 顶部无标题，依靠底部 升级+自动（且无图鉴）正交通过
    b_ret.ocr.register("entry_1", "salvage_bottom", [OcrLine("升级", 0.99), OcrLine("自动", 0.99)])
    b_ret.ocr.register("poll_1", "salvage_center", [OcrLine("返航", 0.99), OcrLine("(全部满仓)", 0.98)])
    b_ret.ocr.register(
        "hud_back",
        "basic_materials_bar",
        [OcrLine("木材: 500/500", 0.99), OcrLine("塑料: 500/500", 0.99), OcrLine("碎布: 500/500", 0.99)],
    )
    s_ret = SafetyRuntime(ports=b_ret.ports, account_id=account_id, epoch="ep-s-ret", sink=sink)
    ctx_ret, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0)],
        bundle=b_ret,
        safety=s_ret,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
    )
    run_ret = ctx_ret.get_module_output("island.gather.salvage")
    assert isinstance(run_ret, GatherSceneRun)
    assert run_ret.stop_reason == "full"
    assert run_ret.polls_executed == 1
    _assert_no_forbidden_or_out_of_scope_clicks(b_ret, tpl_store)

    # --- B: 可见增量叠加进场前库存预计全满 -> projected_all_full ---
    b_tgt = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_spin_1),
            ("entry_2", f_spin_2),
            ("poll_1", f_poll),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_tgt.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [OcrLine("木材: 350/500", 0.99), OcrLine("塑料: 450/500", 0.99), OcrLine("碎布: 450/500", 0.99)],
    )
    b_tgt.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_tgt.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_tgt.ocr.register("entry_1", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    # 单趟统一补满：木材 350+150=500, 塑料 450+50=500, 碎布 450+50=500 -> full
    b_tgt.ocr.register(
        "poll_1",
        "salvage_capsules",
        [
            OcrLine("150", 0.99, bbox=(300, 355, 340, 385)),
            OcrLine("50", 0.99, bbox=(470, 355, 510, 385)),
            OcrLine("50", 0.99, bbox=(640, 355, 670, 385)),
        ],
    )
    b_tgt.ocr.register(
        "hud_back",
        "basic_materials_bar",
        [OcrLine("木材: 500/500 已满仓", 0.99), OcrLine("塑料: 500/500 已满仓", 0.99), OcrLine("碎布: 500/500 已满仓", 0.99)],
    )
    s_tgt = SafetyRuntime(ports=b_tgt.ports, account_id=account_id, epoch="ep-s-tgt", sink=sink)
    ctx_tgt, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0)],
        bundle=b_tgt,
        safety=s_tgt,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
        gatherable_net_gaps={"木材": 60},
    )
    run_tgt = ctx_tgt.get_module_output("island.gather.salvage")
    assert isinstance(run_tgt, GatherSceneRun)
    assert run_tgt.stop_reason == "full"
    assert run_tgt.gained == {"木材": 150, "塑料": 50, "碎布": 50}
    _assert_no_forbidden_or_out_of_scope_clicks(b_tgt, tpl_store)

    # --- C: 达到 300s 驻留上限正常撤回不降级 ---
    b_max = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_spin_1),
            ("entry_2", f_spin_2),
            ("poll_1", f_poll),
            ("poll_2", f_poll),
            ("poll_3", f_poll),
            ("poll_4", f_poll),
            ("poll_5", f_poll),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_max.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [OcrLine("木材: 100/500", 0.99), OcrLine("塑料: 100/500", 0.99), OcrLine("碎布: 100/500", 0.99)],
    )
    b_max.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_max.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_max.ocr.register("entry_1", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    b_max.ocr.register(
        "hud_back",
        "basic_materials_bar",
        [OcrLine("木材: 260/500", 0.99), OcrLine("塑料: 240/500", 0.99), OcrLine("碎布: 210/500", 0.99)],
    )
    s_max = SafetyRuntime(ports=b_max.ports, account_id=account_id, epoch="ep-s-max", sink=sink)
    ctx_max, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0)],
        bundle=b_max,
        safety=s_max,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )
    run_max = ctx_max.get_module_output("island.gather.salvage")
    assert isinstance(run_max, GatherSceneRun)
    assert run_max.stop_reason == "max_dwell_reached"
    assert run_max.polls_executed == 5
    assert s_max.degradation.is_task_degraded("island.gather.salvage:collect") is False
    assert run_max.gained == {"木材": 160, "塑料": 140, "碎布": 110}
    _assert_no_forbidden_or_out_of_scope_clicks(b_max, tpl_store)


# ---------------------------------------------------------------------------
# Slice 3: 拾荒第 0 秒满仓短路、正交排斥钓鱼界面、局部降级 vs 全局安全熔断
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_salvage_t0_full_short_circuit_and_fault_isolation_boundaries(
    tmp_path: Path,
) -> None:
    """拾荒第 0 秒满仓秒退；误入含图鉴界面/无内置自动退回干净 HUD 仅局部降级；无法退回干净 HUD 穿透全局熔断。"""
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import GATHER_AUTO_TOGGLE_PT
    from backend.engine.pipeline_types import GatherSceneRun

    _, sink, account_id = _create_account_and_sink(tmp_path, "salvage_faults.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_blank_frame()
    f_static = _make_subscene_frame_with_gear(tpl_store, gear_value=50)

    # --- 1. 第 0 秒三胶囊全满短路秒退（零 250ms 齿轮采样、零自动点击、零 60s 轮询）---
    b_t0 = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_full", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_t0.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [OcrLine("木材: 200/500", 0.99), OcrLine("塑料: 450/500", 0.99), OcrLine("碎布: 450/500", 0.99)],
    )
    b_t0.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_t0.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_t0.ocr.register("entry_full", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    b_t0.ocr.register(
        "entry_full",
        "salvage_capsules",
        [
            OcrLine("已满仓", 0.99, bbox=(280, 355, 340, 385)),
            OcrLine("已满仓", 0.99, bbox=(450, 355, 510, 385)),
            OcrLine("已满仓", 0.99, bbox=(620, 355, 680, 385)),
        ],
    )
    b_t0.ocr.register(
        "hud_back",
        "basic_materials_bar",
        [OcrLine("木材: 500/500", 0.99), OcrLine("塑料: 500/500", 0.99), OcrLine("碎布: 500/500", 0.99)],
    )
    s_t0 = SafetyRuntime(ports=b_t0.ports, account_id=account_id, epoch="ep-s-t0", sink=sink)
    t0 = b_t0.clock.monotonic()
    ctx_t0, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0)],
        bundle=b_t0,
        safety=s_t0,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
    )
    run_t0 = ctx_t0.get_module_output("island.gather.salvage")
    assert isinstance(run_t0, GatherSceneRun)
    assert run_t0.stop_reason == "full"
    assert run_t0.polls_executed == 0
    assert (b_t0.clock.monotonic() - t0) < 1.0
    assert all((round(c.x, 1), round(c.y, 1)) != GATHER_AUTO_TOGGLE_PT for c in b_t0.raw_input.clicks)
    _assert_no_forbidden_or_out_of_scope_clicks(b_t0, tpl_store)

    # --- 2. 正交排斥含「图鉴」界面（非拾荒）-> 退回干净 HUD 仅拾荒局部降级，不影响同轮后续模块 ---
    peer_ran = {"ok": False}

    async def _peer_exec(_ctx: Any) -> TaskExecutionOutcome:
        peer_ran["ok"] = True
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _PeerMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.peer_probe",
            target_card="资源",
            domain="island",
            priority=25,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.peer_probe:collect",
                    display_name="同组探针",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=250,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_peer_exec,
            ),
        )

    b_wrong = build_offline_platform_ports(
        frames=[
            ("hud_peer_in", f_hud),
            ("hud_peer_out", f_hud),
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("wrong_fishing_screen", f_static),
            ("recovered_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_wrong.ocr.register("hud_init", "basic_materials_bar", [OcrLine("木材: 100/500", 0.99)])
    b_wrong.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_wrong.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    # 底部有「图鉴」+「升级」+「自动」且无顶部「拾荒收」-> 拾荒正交校验必须拒绝！
    b_wrong.ocr.register(
        "wrong_fishing_screen",
        "salvage_bottom",
        [OcrLine("升级", 0.99), OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)],
    )
    s_wrong = SafetyRuntime(ports=b_wrong.ports, account_id=account_id, epoch="ep-s-wrong", sink=sink)
    await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0), _PeerMod()],
        bundle=b_wrong,
        safety=s_wrong,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
    )
    assert s_wrong.degradation.is_task_degraded("island.gather.salvage:collect") is True
    assert peer_ran["ok"] is True

    # --- 3. 账号未解锁内置自动（单次点击后复测仍 MAD < 3.0）-> 安全退回干净 HUD 后仅拾荒局部降级 ---
    b_noauto = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck_1", f_static),
            ("recheck_2", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_noauto.ocr.register("hud_init", "basic_materials_bar", [OcrLine("木材: 100/500", 0.99)])
    b_noauto.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_noauto.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_noauto.ocr.register("entry_1", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    b_noauto.ocr.register("hud_back", "basic_materials_bar", [OcrLine("木材: 100/500", 0.99)])
    s_noauto = SafetyRuntime(ports=b_noauto.ports, account_id=account_id, epoch="ep-s-noauto", sink=sink)
    await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0)],
        bundle=b_noauto,
        safety=s_noauto,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
    )
    assert s_noauto.degradation.is_task_degraded("island.gather.salvage:collect") is True
    auto_clicks = [
        c for c in b_noauto.raw_input.clicks if (round(c.x, 1), round(c.y, 1)) == GATHER_AUTO_TOGGLE_PT
    ]
    assert len(auto_clicks) == 1

    # --- 4. 退出后无法退回干净 HUD -> 原样穿透 CircuitBreakerTrippedError 全局安全熔断 ---
    b_cb = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_full", f_static),
            ("unknown_stuck_1", f_blank),
            ("unknown_stuck_2", f_blank),
            ("unknown_stuck_3", f_blank),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_cb.ocr.register("hud_init", "basic_materials_bar", [OcrLine("木材: 100/500", 0.99)])
    b_cb.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_cb.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_cb.ocr.register("entry_full", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    b_cb.ocr.register("entry_full", "salvage_center", [OcrLine("返航", 0.99)])
    s_cb = SafetyRuntime(ports=b_cb.ports, account_id=account_id, epoch="ep-s-cb", sink=sink)
    with pytest.raises(CircuitBreakerTrippedError):
        await _run_stage3_with_modules(
            modules=[IslandSalvageModule(exit_settle_s=0.0)],
            bundle=b_cb,
            safety=s_cb,
            sink=sink,
            account_id=account_id,
            desired_config={"gather": {"salvage": True}},
        )


# ---------------------------------------------------------------------------
# Slice 4: IslandFishingModule 门控、第 1 行鱼 4 步导航、图鉴+自动验真、纯数字 ROI、齿轮停转+常驻甩杆、1 步直退
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fishing_switch_disabled_zero_capture_and_full_or_healthy_skip(
    tmp_path: Path,
) -> None:
    """钓鱼开关关闭零截屏跳过 switch_disabled；鱼满仓或达标无缺口零点击跳过。"""
    from backend.engine.modules.island.gather.fishing import IslandFishingModule
    from backend.engine.pipeline_types import GatherSceneRun

    _, sink, account_id = _create_account_and_sink(tmp_path, "fishing_gate.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)

    # 1. 开关关闭 -> 零截屏、零点击
    b_off = build_offline_platform_ports(
        frames=[("hud_unused", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    s_off = SafetyRuntime(ports=b_off.ports, account_id=account_id, epoch="ep-f-off", sink=sink)
    ctx_off, _ = await _run_stage3_with_modules(
        modules=[IslandFishingModule()],
        bundle=b_off,
        safety=s_off,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": False}},
    )
    assert b_off.window.capture_count == 0
    assert len(b_off.raw_input.clicks) == 0
    assert "island.gather.fishing:collect" not in ctx_off.executed_tasks

    # 2. 鱼已满仓 -> 仅采 1 帧水位、零点击跳过 warehouse_full
    b_full = build_offline_platform_ports(
        frames=[("hud_full", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    b_full.ocr.register("hud_full", "basic_materials_bar", [OcrLine("鱼: 500/500 已满仓", 0.99)])
    s_full = SafetyRuntime(ports=b_full.ports, account_id=account_id, epoch="ep-f-full", sink=sink)
    ctx_full, _ = await _run_stage3_with_modules(
        modules=[IslandFishingModule()],
        bundle=b_full,
        safety=s_full,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
        gatherable_net_gaps={"鱼": 30},
    )
    # 六阶段门禁：entry_gate(1) + withdraw 首帧检查(1) + exit_gate(1) = 3 次零点击门禁截帧
    assert b_full.window.capture_count == 3
    assert len(b_full.raw_input.clicks) == 0
    run_full = ctx_full.get_module_output("island.gather.fishing")
    assert isinstance(run_full, GatherSceneRun)
    assert run_full.skipped_reason == "warehouse_full"


@pytest.mark.asyncio
async def test_fishing_row1_nav_codex_auto_verify_pure_digit_roi_gear_stop_cast_and_1step_exit(
    tmp_path: Path,
) -> None:
    """钓鱼闭环：第 1 行鱼 4 步导航 -> 右下 图鉴+自动 同框验真 -> 自动静止单次点开 -> 左上纯数字 ROI -> 瞬时甩杆不误停 -> 齿轮停转+常驻甩杆撤回 -> 1 步红返回直达干净 HUD + 真实差额回写。"""
    from backend.engine.modules.island.gather.fishing import (
        FISHING_CAST_BTN_ROI,
        FISHING_FISH_COUNT_ROI,
        IslandFishingModule,
    )
    from backend.engine.modules.island.gather.subscene import (
        CENTERED_FACILITY_PT,
        FISHING_NAV_SPEC,
        GATHER_AUTO_TOGGLE_PT,
        GATHER_SETTLEMENT_DISMISS_PT,
        GATHER_SUBSCENE_RED_BACK_PT,
        GO_GET_FIRST_ROW_PT,
    )
    from backend.engine.pipeline_types import GatherSceneRun

    _, sink, account_id = _create_account_and_sink(tmp_path, "fishing_happy.db")
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_blank_frame()
    f_static_a = _make_subscene_frame_with_gear(tpl_store, gear_value=50)
    f_static_b = _make_subscene_frame_with_gear(tpl_store, gear_value=50)   # MAD = 0 < 3.0
    f_spin_a = _make_subscene_frame_with_gear(tpl_store, gear_value=50)
    f_spin_b = _make_subscene_frame_with_gear(tpl_store, gear_value=130)   # MAD = 80 >= 3.0
    f_poll1_a = _make_subscene_frame_with_gear(tpl_store, gear_value=60)
    f_poll1_b = _make_subscene_frame_with_gear(tpl_store, gear_value=120)  # 齿轮仍在转 (MAD=60 >= 1.5)，瞬时甩杆不应误停
    f_poll2_a = _make_subscene_frame_with_gear(tpl_store, gear_value=70)
    f_poll2_b = _make_subscene_frame_with_gear(tpl_store, gear_value=70)   # 齿轮停转 (MAD=0 < 1.5) + 常驻甩杆 -> full!

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("fish_entry_1", f_static_a),
            ("fish_entry_2", f_static_b),
            ("fish_recheck_1", f_spin_a),
            ("fish_recheck_2", f_spin_b),
            ("fish_poll_1", f_poll1_a),
            ("fish_poll_1_mad", f_poll1_b),
            ("fish_poll_2", f_poll2_a),
            ("fish_poll_2_mad", f_poll2_b),
            ("fish_before_wd", f_poll2_b),
            ("fish_wd_cur", f_poll2_b),
            ("hud_direct_return", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )

    bundle.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 1000/3800", 0.99)])
    bundle.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    # 正交进场验真：顶部无标题，底部同框命中「图鉴」+「自动」
    bundle.ocr.register(
        "fish_entry_1",
        "fishing_bottom",
        [OcrLine("升级", 0.99), OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)],
    )
    # 进场自动处于上次满仓关停的静止态（画面中央有手动「甩杆」），单次点自动后应启动而不误判满仓
    bundle.ocr.register("fish_entry_1", "fishing_cast_btn", [OcrLine("甩杆", 0.99)])
    # Poll 1：纯数字区返回带噪点「•644」，两竿间隙闪现「甩杆」但齿轮仍在旋转（MAD=60 >= 1.5）-> 继续等待
    bundle.ocr.register("fish_poll_1", "fishing_fish_count", [OcrLine("•644", 0.95)])
    bundle.ocr.register("fish_poll_1", "fishing_cast_btn", [OcrLine("甩杆", 0.99)])
    bundle.ocr.register("fish_poll_1_mad", "fishing_cast_btn", [])
    # Poll 2：累计 2780（含被动产出 20 已满 3800），齿轮停转 (MAD=0 < 1.5) 且中央常驻「甩杆」-> full 撤回！
    bundle.ocr.register("fish_poll_2", "fishing_fish_count", [OcrLine("2780", 0.99)])
    bundle.ocr.register("fish_poll_2", "fishing_cast_btn", [OcrLine("甩杆", 0.99)])
    bundle.ocr.register("fish_poll_2_mad", "fishing_cast_btn", [OcrLine("甩杆", 0.99)])
    # 1 步红返回直达基地干净 HUD（无结算层）
    bundle.ocr.register("hud_direct_return", "basic_materials_bar", [OcrLine("鱼: 3800/3800", 0.99)])

    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-f-happy", sink=sink)
    ctx, _ = await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )

    run = ctx.get_module_output("island.gather.fishing")
    assert isinstance(run, GatherSceneRun)
    assert run.entered is True
    assert run.auto_enabled is True
    assert run.stop_reason == "full"
    assert run.polls_executed == 2
    # 真实差额回写（3800 - 1000 = 2800，涵盖被动产出 + 钓获）
    assert run.gained == {"鱼": 2800}
    statuses = get_basic_material_statuses(ctx)
    assert statuses["鱼"].owned == 3800
    assert statuses["鱼"].is_full is True
    assert ctx.ledger is not None
    assert ctx.ledger.stock["鱼"] == 3800
    assert safety.degradation.is_task_degraded("island.gather.fishing:collect") is False

    # 校验左上角纯数字 ROI (88, 132, 205, 182) 与中央甩杆 ROI (340, 1200, 540, 1315) 被严格使用
    count_rois = [roi for (_fid, rname, roi) in bundle.ocr.calls if rname == "fishing_fish_count"]
    cast_rois = [roi for (_fid, rname, roi) in bundle.ocr.calls if rname == "fishing_cast_btn"]
    assert FISHING_FISH_COUNT_ROI == (88, 132, 205, 182)
    assert FISHING_CAST_BTN_ROI == (340, 1200, 540, 1315)
    assert FISHING_FISH_COUNT_ROI in count_rois
    assert FISHING_CAST_BTN_ROI in cast_rois

    # 校验 4 步导航（第 1 行鱼）+ 精确 1 次开启自动 + 1 步红返回直退（无结算层点击）
    pts = [(round(c.x, 1), round(c.y, 1)) for c in bundle.raw_input.clicks]
    assert pts == [
        (95.0, 340.0),
        FISHING_NAV_SPEC.storage_get_pt,     # (720.0, 444.0) 第 1 行鱼
        GO_GET_FIRST_ROW_PT,                 # (715.0, 768.0)
        CENTERED_FACILITY_PT,                # (447.0, 865.0)
        FISHING_NAV_SPEC.facility_action_pt, # (520.0, 1008.0)
        GATHER_AUTO_TOGGLE_PT,               # (792.0, 1495.0) 单次点开自动
        GATHER_SUBSCENE_RED_BACK_PT,         # (65.0, 1515.0) 1 步直退
    ]
    assert GATHER_SETTLEMENT_DISMISS_PT not in pts
    _assert_no_forbidden_or_out_of_scope_clicks(bundle, tpl_store)


@pytest.mark.asyncio
async def test_fishing_stops_on_projected_full_target_met_and_300s_max_dwell(
    tmp_path: Path,
) -> None:
    """钓鱼支持预计满仓、达标（>=80% 且补齐缺口）以及 300s 驻留上限正常撤回。"""
    from backend.engine.modules.island.gather.fishing import IslandFishingModule
    from backend.engine.pipeline_types import GatherSceneRun

    _, sink, account_id = _create_account_and_sink(tmp_path, "fishing_stops.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_blank_frame()
    f_spin_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=40)
    f_spin_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=120)
    f_poll = _make_subscene_frame_with_gear(tpl_store, gear_value=80)

    # --- A: 扁平调度单趟统一补满（before=350/500；Poll 1 累计 150 -> 500/500 full）---
    b_tgt = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_spin_1),
            ("entry_2", f_spin_2),
            ("poll_1", f_poll),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_tgt.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 350/500", 0.99)])
    b_tgt.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_tgt.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_tgt.ocr.register("entry_1", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)])
    b_tgt.ocr.register("poll_1", "fishing_fish_count", [OcrLine("150", 0.99)])
    b_tgt.ocr.register("hud_back", "basic_materials_bar", [OcrLine("鱼: 500/500 已满仓", 0.99)])
    s_tgt = SafetyRuntime(ports=b_tgt.ports, account_id=account_id, epoch="ep-f-tgt", sink=sink)
    ctx_tgt, _ = await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_tgt,
        safety=s_tgt,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
        gatherable_net_gaps={"鱼": 60},
    )
    run_tgt = ctx_tgt.get_module_output("island.gather.fishing")
    assert isinstance(run_tgt, GatherSceneRun)
    assert run_tgt.stop_reason == "full"
    assert run_tgt.gained == {"鱼": 150}

    # --- B: 预计满仓（before=400/500；Poll 1 累计 100 -> 500/500）---
    b_pfull = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_spin_1),
            ("entry_2", f_spin_2),
            ("poll_1", f_poll),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_pfull.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 400/500", 0.99)])
    b_pfull.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_pfull.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_pfull.ocr.register("entry_1", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)])
    b_pfull.ocr.register("poll_1", "fishing_fish_count", [OcrLine("100", 0.99)])
    b_pfull.ocr.register("hud_back", "basic_materials_bar", [OcrLine("鱼: 500/500", 0.99)])
    s_pfull = SafetyRuntime(ports=b_pfull.ports, account_id=account_id, epoch="ep-f-pfull", sink=sink)
    ctx_pfull, _ = await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_pfull,
        safety=s_pfull,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
        gatherable_net_gaps={"鱼": 200},
    )
    run_pfull = ctx_pfull.get_module_output("island.gather.fishing")
    assert isinstance(run_pfull, GatherSceneRun)
    assert run_pfull.stop_reason == "full"
    assert run_pfull.gained == {"鱼": 100}

    # --- C: 300s 驻留上限正常撤回不降级 ---
    b_max = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_spin_1),
            ("entry_2", f_spin_2),
            ("poll_1", f_poll),
            ("poll_2", f_poll),
            ("poll_3", f_poll),
            ("poll_4", f_poll),
            ("poll_5", f_poll),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_max.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 100/3800", 0.99)])
    b_max.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_max.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_max.ocr.register("entry_1", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)])
    b_max.ocr.register("hud_back", "basic_materials_bar", [OcrLine("鱼: 900/3800", 0.99)])
    s_max = SafetyRuntime(ports=b_max.ports, account_id=account_id, epoch="ep-f-max", sink=sink)
    ctx_max, _ = await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_max,
        safety=s_max,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )
    run_max = ctx_max.get_module_output("island.gather.fishing")
    assert isinstance(run_max, GatherSceneRun)
    assert run_max.stop_reason == "max_dwell_reached"
    assert run_max.polls_executed == 5
    assert s_max.degradation.is_task_degraded("island.gather.fishing:collect") is False
    assert run_max.gained == {"鱼": 800}


# ---------------------------------------------------------------------------
# Slice 5: 钓鱼进场瞬间满仓不误降级、鱼头噪点屏蔽、正交排斥拾荒界面、无自动局部降级与返基地熔断
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fishing_instant_full_no_degradation_noise_filtering_and_fault_boundaries(
    tmp_path: Path,
) -> None:
    """钓鱼进场单次点自动后仍 MAD<3.0 且中央常驻甩杆 -> 正常 full 撤回不降级；无甩杆则局部降级；误入无图鉴界面局部降级；返基地门禁失败穿透全局熔断。"""
    from backend.engine.modules.island.gather.fishing import (
        IslandFishingModule,
        parse_fishing_fish_count,
    )
    from backend.engine.modules.island.gather.subscene import GATHER_AUTO_TOGGLE_PT
    from backend.engine.pipeline_types import GatherSceneRun

    # 0. 纯数字解析器屏蔽鱼头图标误识噪点 ('1◎' / 'TO') 并清洗合法数字噪点 ('•644' / '+128')
    assert parse_fishing_fish_count([OcrLine("1◎", 0.8), OcrLine("TO", 0.8)]) == (None, False)
    assert parse_fishing_fish_count([OcrLine("1◎", 0.8), OcrLine("•644", 0.96)]) == (644, False)
    assert parse_fishing_fish_count([OcrLine("+128", 0.95)]) == (128, False)

    _, sink, account_id = _create_account_and_sink(tmp_path, "fishing_faults.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_blank_frame()
    f_static = _make_subscene_frame_with_gear(tpl_store, gear_value=55)

    # --- 1. 进场瞬间被动产出满仓：单次点击自动复测仍 MAD < 3.0 且中央常驻「甩杆」-> stop_reason="full" 且不降级 ---
    b_inst = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck_1", f_static),
            ("recheck_2", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_inst.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 3796/3800", 0.99)])
    b_inst.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_inst.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_inst.ocr.register("entry_1", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)])
    b_inst.ocr.register("recheck_2", "fishing_cast_btn", [OcrLine("甩杆", 0.99)])
    b_inst.ocr.register("hud_back", "basic_materials_bar", [OcrLine("鱼: 3800/3800", 0.99)])
    s_inst = SafetyRuntime(ports=b_inst.ports, account_id=account_id, epoch="ep-f-inst", sink=sink)
    ctx_inst, _ = await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_inst,
        safety=s_inst,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
        gatherable_net_gaps={"鱼": 10},
    )
    run_inst = ctx_inst.get_module_output("island.gather.fishing")
    assert isinstance(run_inst, GatherSceneRun)
    assert run_inst.entered is True
    assert run_inst.stop_reason == "full"
    assert run_inst.polls_executed == 0
    assert run_inst.gained == {"鱼": 4}
    assert s_inst.degradation.is_task_degraded("island.gather.fishing:collect") is False
    auto_clicks = [
        c for c in b_inst.raw_input.clicks if (round(c.x, 1), round(c.y, 1)) == GATHER_AUTO_TOGGLE_PT
    ]
    assert len(auto_clicks) == 1
    _assert_no_forbidden_or_out_of_scope_clicks(b_inst, tpl_store)

    # --- 2. 复测仍 MAD < 3.0 且中央无「甩杆」（未解锁内置自动）-> 退回干净 HUD 仅钓鱼局部降级 ---
    b_noauto = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck_1", f_static),
            ("recheck_2", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_noauto.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 100/3800", 0.99)])
    b_noauto.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_noauto.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_noauto.ocr.register("entry_1", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)])
    b_noauto.ocr.register("hud_back", "basic_materials_bar", [OcrLine("鱼: 100/3800", 0.99)])
    s_noauto = SafetyRuntime(ports=b_noauto.ports, account_id=account_id, epoch="ep-f-noauto", sink=sink)
    await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_noauto,
        safety=s_noauto,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
    )
    assert s_noauto.degradation.is_task_degraded("island.gather.fishing:collect") is True

    # --- 3. 误入无「图鉴」界面（如拾荒）-> 正交拒绝，退回干净 HUD 局部降级 ---
    b_wrong = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("wrong_salvage_screen", f_static),
            ("recovered_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_wrong.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 100/3800", 0.99)])
    b_wrong.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_wrong.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_wrong.ocr.register("wrong_salvage_screen", "fishing_bottom", [OcrLine("升级", 0.99), OcrLine("自动", 0.99)])
    s_wrong = SafetyRuntime(ports=b_wrong.ports, account_id=account_id, epoch="ep-f-wrong", sink=sink)
    await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_wrong,
        safety=s_wrong,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": True}},
    )
    assert s_wrong.degradation.is_task_degraded("island.gather.fishing:collect") is True

    # --- 4. 退出后无法回到干净 HUD -> 原样穿透 CircuitBreakerTrippedError ---
    b_cb = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck_1", f_static),
            ("recheck_2", f_static),
            ("stuck_1", f_blank),
            ("stuck_2", f_blank),
            ("stuck_3", f_blank),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_cb.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 3796/3800", 0.99)])
    b_cb.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    b_cb.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    b_cb.ocr.register("entry_1", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)])
    b_cb.ocr.register("recheck_2", "fishing_cast_btn", [OcrLine("甩杆", 0.99)])
    s_cb = SafetyRuntime(ports=b_cb.ports, account_id=account_id, epoch="ep-f-cb", sink=sink)
    with pytest.raises(CircuitBreakerTrippedError):
        await _run_stage3_with_modules(
            modules=[IslandFishingModule(exit_settle_s=0.0)],
            bundle=b_cb,
            safety=s_cb,
            sink=sink,
            account_id=account_id,
            desired_config={"gather": {"fishing": True}},
            gatherable_net_gaps={"鱼": 10},
        )


# ---------------------------------------------------------------------------
# Slice 6: 单独 / 组合注册表「资源」复合卡片零重复、阶段事件聚合、局部降级告警与全链路黑名单校验
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_salvage_and_fishing_combined_priority_card_dedup_stage_event_and_degradation_alert(
    tmp_path: Path,
) -> None:
    """拾荒(10) + 钓鱼(20) 组合注册时按优先级顺序执行、共享水位零重采、复合「资源」卡片零重复且阶段事件与局部降级告警准确。"""
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.island.gather.fishing import IslandFishingModule
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule

    _, sink, account_id = _create_account_and_sink(tmp_path, "combined_cards.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_blank_frame()
    f_spin_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=45)
    f_spin_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=125)
    f_poll = _make_subscene_frame_with_gear(tpl_store, gear_value=85)

    # --- A. 故意倒序注册 [Fishing, Salvage, Floater]：验证 stage3 严格按 priority=10 -> 20 执行 ---
    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            # 拾荒流程
            ("s_storage", f_blank),
            ("s_go_get", f_blank),
            ("s_centered", f_hud),
            ("s_entry_1", f_spin_1),
            ("s_entry_2", f_spin_2),
            ("s_poll_1", f_poll),
            ("s_before_wd", f_poll),
            ("s_wd_cur", f_poll),
            ("hud_after_salvage_back", f_hud),
            ("hud_after_salvage", f_hud),
            # 钓鱼流程（entry_gate 校验干净 HUD，复用 FactStore 共享水位）
            ("hud_before_fishing", f_hud),
            ("f_storage", f_blank),
            ("f_go_get", f_blank),
            ("f_centered", f_hud),
            ("f_entry_1", f_spin_1),
            ("f_entry_2", f_spin_2),
            ("f_poll_1", f_poll),
            ("f_before_wd", f_poll),
            ("f_wd_cur", f_poll),
            ("hud_after_fishing_back", f_hud),
            ("hud_after_fishing", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 200/500", 0.99),
            OcrLine("塑料: 450/500", 0.99),
            OcrLine("木材: 200/500", 0.99),
            OcrLine("碎布: 450/500", 0.99),
            OcrLine("废金属: 450/500", 0.99),
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 450/500", 0.99),
        ],
    )
    for fid in ("s_storage", "f_storage"):
        bundle.ocr.register(fid, "resource_storage_title", [OcrLine("资源储量", 0.99)])
    for fid in ("s_go_get", "f_go_get"):
        bundle.ocr.register(fid, "go_get_modal_title", [OcrLine("获取途径", 0.99)])

    bundle.ocr.register("s_entry_1", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    bundle.ocr.register("s_poll_1", "salvage_center", [OcrLine("返航", 0.99)])
    bundle.ocr.register(
        "hud_after_salvage",
        "basic_materials_bar",
        [
            OcrLine("鱼: 200/500", 0.99),
            OcrLine("塑料: 500/500", 0.99),
            OcrLine("木材: 500/500", 0.99),
            OcrLine("碎布: 500/500", 0.99),
            OcrLine("废金属: 450/500", 0.99),
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 450/500", 0.99),
        ],
    )
    bundle.ocr.register("f_entry_1", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)])
    bundle.ocr.register("f_poll_1", "fishing_fish_count", [OcrLine("300", 0.99)])
    bundle.ocr.register(
        "hud_after_fishing",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500", 0.99),
            OcrLine("塑料: 500/500", 0.99),
            OcrLine("木材: 500/500", 0.99),
            OcrLine("碎布: 500/500", 0.99),
            OcrLine("废金属: 450/500", 0.99),
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 450/500", 0.99),
        ],
    )

    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-comb-1", sink=sink)
    ctx, reg = await _run_stage3_with_modules(
        modules=[
            IslandFishingModule(exit_settle_s=0.0),
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFloaterModule(),
        ],
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True, "fishing": True, "floater": False}},
    )

    assert ctx.executed_modules == ["island.gather.salvage", "island.gather.fishing"]
    assert ctx.get_output("island.gather:_scenes_entered") == ("拾荒", "钓鱼")
    assert ctx.get_output("island.gather:_gained_materials") == {"木材": 300, "塑料": 50, "碎布": 50, "鱼": 300}

    assembler = CardAssembler(reg, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    assert "资源" in cards
    layout = cards["资源"]["layout"]
    assert "metrics" not in layout

    header_labels = [h["label"] for h in layout["headerStats"]]
    assert len(header_labels) == len(set(header_labels))
    for expected_label in ("战力", "金币", "钻石", "收集器", "拾荒", "钓鱼", "漂浮物"):
        assert header_labels.count(expected_label) == 1

    kv_labels = [k["label"] for k in layout["kvList"]]
    assert len(kv_labels) == len(set(kv_labels))
    assert "拾荒补采" in kv_labels
    assert "钓鱼补采" in kv_labels

    grid_ids = [item["id"] for item in layout["grid"]["items"]]
    assert len(grid_ids) == 7
    assert len(set(grid_ids)) == 7

    steps = ctx.get_module_output("_test_scheduler_steps") or []
    task_events = [st.emitted_event for st in steps if st.emitted_event is not None]
    assert len(task_events) == 2
    by_scene_ev = {ev["meta"]["scene"]: ev for ev in task_events}
    assert by_scene_ev["拾荒"]["module"] == "资源"
    assert by_scene_ev["拾荒"]["meta"]["salvageGained"] == {"木材": 300, "塑料": 50, "碎布": 50}
    assert by_scene_ev["钓鱼"]["module"] == "资源"
    assert by_scene_ev["钓鱼"]["meta"]["fishingGained"] == {"鱼": 300}
    assert by_scene_ev["钓鱼"]["meta"]["scenesEntered"] == ["拾荒", "钓鱼"]
    assert by_scene_ev["钓鱼"]["meta"]["gained"] == {"木材": 300, "塑料": 50, "碎布": 50, "鱼": 300}
    _assert_no_forbidden_or_out_of_scope_clicks(bundle, tpl_store)

    # --- B. 单模块单独装配 + 局部降级告警与跳过原因展示 ---
    b_deg = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("missing_storage", f_blank),
            ("recovered_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_deg.ocr.register("hud_init", "basic_materials_bar", [OcrLine("木材: 100/500", 0.99)])
    s_deg = SafetyRuntime(ports=b_deg.ports, account_id=account_id, epoch="ep-comb-deg", sink=sink)
    ctx_deg, reg_deg = await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0), IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_deg,
        safety=s_deg,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True, "fishing": False}},
    )
    cards_deg = CardAssembler(reg_deg, engine_type="wechat_vision").assemble_cards(ctx_deg)
    res_deg = cards_deg["资源"]
    assert res_deg["layout"]["alert"]["type"] == "warning"
    hdr_map = {h["label"]: h["value"] for h in res_deg["layout"]["headerStats"]}
    assert hdr_map["拾荒"] == "局部降级"
    assert hdr_map["钓鱼"] == "已跳过(switch_disabled)"
    assert len(res_deg["layout"]["grid"]["items"]) == 7

    # --- C. 单模块独立装配（仅钓鱼）：同样产出完整「资源」卡片与跳过原因 ---
    b_solo = build_offline_platform_ports(frames=[("hud_unused", f_hud)], template_store=tpl_store, jitter_scale=0.0)
    s_solo = SafetyRuntime(ports=b_solo.ports, account_id=account_id, epoch="ep-solo-fish", sink=sink)
    ctx_solo, reg_solo = await _run_stage3_with_modules(
        modules=[IslandFishingModule(exit_settle_s=0.0)],
        bundle=b_solo,
        safety=s_solo,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"fishing": False}},
    )
    cards_solo = CardAssembler(reg_solo, engine_type="wechat_vision").assemble_cards(ctx_solo)
    assert "资源" in cards_solo
    assert "switch_disabled" in cards_solo["资源"]["latest"]["title"]


@pytest.mark.asyncio
async def test_salvage_withdraw_retries_settlement_dismiss_when_first_tap_is_swallowed(
    tmp_path: Path,
) -> None:
    """实机回归：结算层动画吞掉首击空白区域时，withdraw 应自动补点直至回到干净 HUD，不触发内核降级。"""
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import (
        GATHER_SETTLEMENT_DISMISS_PT,
        GATHER_SUBSCENE_RED_BACK_PT,
        MAX_GATHER_SETTLEMENT_DISMISS_CLICKS,
        _poll_and_dismiss_gather_settlement,
    )
    from backend.engine.shared.vision_io import safe_click

    _, sink, account_id = _create_account_and_sink(tmp_path, "salvage_double_tap.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_storage = _make_blank_frame((52, 48, 72))
    f_go_get = _make_blank_frame((56, 54, 78))
    f_centered = _make_clean_hud_frame(tpl_store)
    f_spin_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=40)
    f_spin_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=110)
    f_poll_full = _make_subscene_frame_with_gear(tpl_store, gear_value=90)
    f_settlement = _make_blank_frame((38, 38, 48))

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_storage),
            ("go_get", f_go_get),
            ("centered", f_centered),
            ("salvage_entry_1", f_spin_1),
            ("salvage_entry_2", f_spin_2),
            ("salvage_poll_1", f_poll_full),
            ("salvage_before_wd", f_poll_full),
            ("salvage_wd_cur", f_poll_full),
            ("salvage_settlement_1", f_settlement),
            ("salvage_settlement_2", f_settlement),
            ("hud_after_return", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500", 0.99),
            OcrLine("塑料: 400/500", 0.99),
            OcrLine("木材: 200/500", 0.99),
            OcrLine("碎布: 500/500", 0.99),
            OcrLine("废金属: 500/500", 0.99),
            OcrLine("玻璃: 500/500", 0.99),
            OcrLine("海藻: 500/500", 0.99),
        ],
    )
    bundle.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle.ocr.register("salvage_entry_1", "salvage_header", [OcrLine("拾荒收获", 0.96)])
    bundle.ocr.register(
        "salvage_poll_1",
        "salvage_capsules",
        [
            OcrLine("已满仓", 0.99, bbox=(280, 355, 340, 385)),
            OcrLine("已满仓", 0.99, bbox=(450, 355, 510, 385)),
            OcrLine("已满仓", 0.99, bbox=(620, 355, 680, 385)),
        ],
    )
    for fid in ("salvage_settlement_1", "salvage_settlement_2"):
        bundle.ocr.register(fid, "modal_header", [OcrLine("恭喜获得", 0.96)])
        bundle.ocr.register(fid, "modal_footer", [OcrLine("点击空白区域关闭", 0.98)])
    bundle.ocr.register(
        "hud_after_return",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500", 0.99),
            OcrLine("塑料: 500/500", 0.99),
            OcrLine("木材: 500/500", 0.99),
            OcrLine("碎布: 500/500", 0.99),
            OcrLine("废金属: 500/500", 0.99),
            OcrLine("玻璃: 500/500", 0.99),
            OcrLine("海藻: 500/500", 0.99),
        ],
    )

    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s-double-tap", sink=sink)
    ctx, _ = await _run_stage3_with_modules(
        modules=[IslandSalvageModule(exit_settle_s=0.0)],
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config={"gather": {"salvage": True}},
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )

    steps = ctx.get_module_output("_test_scheduler_steps") or []
    assert len(steps) == 1
    assert steps[0].outcome.status.value == "completed"
    assert steps[0].reason_after != "degraded"
    assert steps[0].state_after.value != "suspended"

    pts = [(round(c.x, 1), round(c.y, 1)) for c in bundle.raw_input.clicks]
    assert pts[-3:] == [
        GATHER_SUBSCENE_RED_BACK_PT,
        GATHER_SETTLEMENT_DISMISS_PT,
        GATHER_SETTLEMENT_DISMISS_PT,
    ]
    _assert_no_forbidden_or_out_of_scope_clicks(bundle, tpl_store)

    # 边界保护：若结算层一直卡住无法关闭，补点次数受 MAX_GATHER_SETTLEMENT_DISMISS_CLICKS 硬上限约束
    b_stuck = build_offline_platform_ports(
        frames=[("stuck_settlement", f_settlement)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    b_stuck.ocr.register("stuck_settlement", "modal_footer", [OcrLine("点击空白区域", 0.98)])
    ctx_stuck = CycleContext(
        account_id=account_id,
        epoch="ep-s-stuck",
        day_key="2026-12-19",
        desired_config={},
        projection=project_scheduling_config({}),
        sink=sink,
        ports=b_stuck.ports,
        post_click_settle_s=0.0,
    )
    _, dismissed = _poll_and_dismiss_gather_settlement(
        ctx_stuck,
        config_key="salvage",
        click_fn=safe_click,
        exit_settle_s=0.0,
    )
    assert dismissed is True
    assert len(b_stuck.raw_input.clicks) == MAX_GATHER_SETTLEMENT_DISMISS_CLICKS
