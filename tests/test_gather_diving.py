"""Ticket #64 TDD 离线回放与契约测试：独立「潜水」主动补采一等模块（island.gather.diving）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core import (
    BaseGameplayModule,
    CardAssembler,
    CycleContext,
    CycleOrchestrator,
    ModuleDescriptor,
    ModuleRegistry,
    StageSlot,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.modules.island.gather.diving import (
    DIVING_CAPSULE_ROI,
    DIVING_CENTER_RETURN_ROI,
    DIVING_TOP_ANCHOR_ROI,
    DIVING_TRANSITION_RETRY_WAIT_S,
    IslandDivingModule,
    parse_diving_capsules,
    parse_diving_top_anchor,
)
from backend.engine.modules.island.gather.subscene import (
    CENTERED_FACILITY_PT,
    DIVING_NAV_SPEC,
    GATHER_AUTO_GEAR_ROI,
    GATHER_AUTO_TOGGLE_PT,
    GATHER_SETTLEMENT_DISMISS_PT,
    GATHER_SUBSCENE_RED_BACK_PT,
    GO_GET_FIRST_ROW_PT,
)
from backend.engine.pipeline_types import GatherSceneRun
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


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


def _make_subscene_frame(
    color: tuple[int, int, int] = (75, 58, 42),
    *,
    gear_val: int = 120,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    frame[gy1:gy2, gx1:gx2] = (gear_val, gear_val, gear_val)
    return frame


def _create_account(tmp_path: Path, db_name: str = "diving_test.db") -> tuple[StateStore, EngineSink, int]:
    store_db = StateStore(tmp_path / db_name)
    acc = store_db.create_account(
        nickname="潜水测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code=f"diving-{db_name}",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store_db, EngineSink(store_db), int(acc["id"])


class _BasicCapStub(BaseGameplayModule):
    """仅用于在 #65 更新 capabilities.json 前激活「资源」卡片别名；不向「资源」贡献任何卡片内容。"""

    descriptor = ModuleDescriptor(
        module_id="island.basic",
        domain="island",
        target_card="登录与连接",
        stage_slots=(),
        priority=10,
    )


def _make_ctx(
    *,
    acc_id: int,
    epoch: str,
    cfg: dict[str, Any],
    reg: ModuleRegistry,
    bundle: Any,
    safety: SafetyRuntime,
    sink: EngineSink,
    gatherable_net_gaps: dict[str, int] | None = None,
    gather_poll_interval_s: float = 60.0,
    gather_max_dwell_s: float = 300.0,
) -> CycleContext:
    return CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key="2026-12-15",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        post_click_settle_s=0.0,
        gatherable_net_gaps=dict(gatherable_net_gaps or {}),
        gather_poll_interval_s=gather_poll_interval_s,
        gather_max_dwell_s=gather_max_dwell_s,
    )


def _register_diving_nav_ocr(
    ocr: Any,
    *,
    storage_fid: str = "f_storage",
    go_get_fid: str = "f_go_get",
) -> None:
    ocr.register(storage_fid, "resource_storage_title", [OcrLine("资源储量", 0.99)])
    ocr.register(go_get_fid, "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    ocr.register(go_get_fid, "go_get_btn", [OcrLine("前往", 0.99)])


# ---------------------------------------------------------------------------
# Slice 1: 开关零截屏门控、水位跳过判定、固定第 6 行玻璃 4 步零冲突导航与正交进场锚点
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diving_switch_disabled_skips_with_zero_captures_and_zero_clicks(
    tmp_path: Path,
) -> None:
    """gather.diving 关闭时零截屏、零点击跳过，输出 switch_disabled。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice1_disabled.db")
    bundle = build_offline_platform_ports(
        frames=[("hud_0", _make_clean_hud_frame(tpl_store))],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    mod = IslandDivingModule(exit_settle_s=0.01)
    assert mod.descriptor.module_id == "island.gather.diving"
    assert mod.descriptor.effective_capability_id == "island.gather.diving"
    assert mod.descriptor.target_card == "资源"
    assert mod.descriptor.stage_slots == (StageSlot.GATHER,)
    assert mod.descriptor.priority == 30

    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": False}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s1-off", sink=sink)
    ctx = _make_ctx(
        acc_id=acc_id,
        epoch="ep-s1-off",
        cfg=cfg,
        reg=reg,
        bundle=bundle,
        safety=safety,
        sink=sink,
    )
    orch = CycleOrchestrator(
        registry=reg,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=ctx.projection,
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx)

    assert bundle.window.capture_count == 0
    assert len(bundle.raw_input.clicks) == 0
    assert "island.gather.diving" in ctx.skipped_modules
    assert "island.gather.diving" not in ctx.executed_modules
    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.skipped_reason == "switch_disabled"
    assert out.triggered is False
    assert out.entered is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bar_lines", "expected_skip"),
    [
        (
            [
                OcrLine("鱼: 3800/3800", 0.99),
                OcrLine("塑料: 3800/3800", 0.99),
                OcrLine("木材: 3800/3800", 0.99),
                OcrLine("碎布: 3800/3800", 0.99),
                OcrLine("废金属: 3800/3800", 0.99),
                OcrLine("玻璃: 3800/3800", 0.99),
                OcrLine("海藻: 3800/3800", 0.99),
            ],
            "warehouse_full",
        ),
        (
            [
                OcrLine("鱼: 3200/3800", 0.99),
                OcrLine("塑料: 3200/3800", 0.99),
                OcrLine("木材: 3200/3800", 0.99),
                OcrLine("碎布: 3200/3800", 0.99),
                OcrLine("废金属: 3200/3800", 0.99),  # 84.2% >= 80%
                OcrLine("玻璃: 3400/3800", 0.99),    # 89.5% >= 80%
                OcrLine("海藻: 3100/3800", 0.99),    # 81.6% >= 80%
            ],
            "above_threshold_and_no_gap",
        ),
    ],
)
async def test_diving_skips_when_full_or_above_80pct_with_no_gap(
    tmp_path: Path,
    bar_lines: list[OcrLine],
    expected_skip: str,
) -> None:
    """深海三料全满仓或均 >= 80% 且无需求缺口时，仅采样一次共享水位并零点击跳过。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, f"slice1_{expected_skip}.db")
    bundle = build_offline_platform_ports(
        frames=[("hud_0", _make_clean_hud_frame(tpl_store))],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register("hud_0", "basic_materials_bar", bar_lines)

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s1-skip", sink=sink)
    ctx = _make_ctx(
        acc_id=acc_id,
        epoch="ep-s1-skip",
        cfg=cfg,
        reg=reg,
        bundle=bundle,
        safety=safety,
        sink=sink,
    )
    orch = CycleOrchestrator(
        registry=reg,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=ctx.projection,
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx)

    assert bundle.window.capture_count == 1
    assert len(bundle.raw_input.clicks) == 0
    assert "island.gather.diving" in ctx.skipped_modules
    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.skipped_reason == expected_skip


@pytest.mark.asyncio
@pytest.mark.parametrize("gap_material", ["废金属", "玻璃", "海藻"])
async def test_diving_always_uses_row6_glass_entry_and_right_action_button_zero_forbidden(
    tmp_path: Path,
    gap_material: str,
) -> None:
    """无论缺口来自废金属、玻璃还是海藻，一律固定点击第 6 行玻璃 (718, 1144) 与右圆钮打捞 (523, 1005)，零触碰全部付费黑名单与左圆钮升级。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, f"slice1_nav_{gap_material}.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry_full", f_entry),
            ("f_post_back_clean", f_hud),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    # 三种深海原料均 >= 80%，仅通过 gap_material 注入需求缺口触发潜水
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3600/3800", 0.99),
            OcrLine("塑料: 3600/3800", 0.99),
            OcrLine("木材: 3600/3800", 0.99),
            OcrLine("碎布: 3600/3800", 0.99),
            OcrLine("废金属: 3500/3800", 0.99),
            OcrLine("玻璃: 3500/3800", 0.99),
            OcrLine("海藻: 3500/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    # 进场首帧带近形误识标题「氧気剩余」+ 倒计时 + 三胶囊均满仓触发第 0 秒秒退
    bundle.ocr.register(
        "f_entry_full",
        "diving_top_anchor",
        [OcrLine("氧気剩余", 0.91), OcrLine("00:03:20", 0.99)],
    )
    bundle.ocr.register(
        "f_entry_full",
        "diving_capsules",
        [
            OcrLine("已满仓", 0.98, bbox=(250, 400, 315, 440)),
            OcrLine("。已满仓", 0.95, bbox=(455, 400, 520, 440)),
            OcrLine(",已满仓", 0.96, bbox=(625, 400, 700, 440)),
        ],
    )
    bundle.ocr.register(
        "f_return_hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3600/3800", 0.99),
            OcrLine("塑料: 3600/3800", 0.99),
            OcrLine("木材: 3600/3800", 0.99),
            OcrLine("碎布: 3600/3800", 0.99),
            OcrLine("废金属: 3500/3800", 0.99),
            OcrLine("玻璃: 3500/3800", 0.99),
            OcrLine("海藻: 3500/3800", 0.99),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s1-nav", sink=sink)
    ctx = _make_ctx(
        acc_id=acc_id,
        epoch="ep-s1-nav",
        cfg=cfg,
        reg=reg,
        bundle=bundle,
        safety=safety,
        sink=sink,
        gatherable_net_gaps={gap_material: 120},
    )
    orch = CycleOrchestrator(
        registry=reg,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=ctx.projection,
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx)

    click_coords = [(c.x, c.y) for c in bundle.raw_input.clicks]
    # 4 步确定性导航 + 左下红返回（绝不触碰左圆钮升级 (386, 1006) 或第 5/7 行）
    assert click_coords[:5] == [
        (95.0, 340.0),
        DIVING_NAV_SPEC.storage_get_pt,       # (718.0, 1144.0) 第 6 行玻璃
        GO_GET_FIRST_ROW_PT,                  # (715.0, 768.0)
        CENTERED_FACILITY_PT,                 # (447.0, 865.0)
        DIVING_NAV_SPEC.facility_action_pt,   # (523.0, 1005.0) 右圆钮打捞
    ]
    assert click_coords[-1] == GATHER_SUBSCENE_RED_BACK_PT
    # 严禁触碰左圆钮升级 (331..441, 951..1061)
    assert all(not (331.0 <= x <= 441.0 and 951.0 <= y <= 1061.0) for x, y in click_coords)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.entered is True
    assert out.stop_reason == "full"
    assert out.polls_executed == 0
    assert ctx.gather_scenes_entered == ("潜水",)


# ---------------------------------------------------------------------------
# Slice 2: 第 0 秒 250 ms MAD 记忆态防反关停、静止态单次开启、无内置自动单模块局部降级
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diving_250ms_mad_memory_on_does_not_click_auto_toggle(
    tmp_path: Path,
) -> None:
    """记忆态自动已开启（250 ms MAD >= 3.0）时严禁盲点 (792, 1495) 反关停，正常进入 60s 轮询。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice2_mem_on.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_spin = _make_subscene_frame((70, 88, 110), gear_val=130)  # MAD = 30.0 >= 3.0
    f_poll_full = _make_subscene_frame((70, 88, 110), gear_val=160)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_entry),
            ("f_spin", f_spin),
            ("f_poll_full", f_poll_full),
            ("f_post_back_clean", f_hud),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 2000/3800", 0.99),
            OcrLine("玻璃: 1200/3800", 0.99),
            OcrLine("海藻: 2500/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    bundle.ocr.register("f_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    bundle.ocr.register(
        "f_entry",
        "diving_capsules",
        [
            OcrLine("0", 0.98, bbox=(270, 405, 295, 435)),
            OcrLine("0", 0.98, bbox=(470, 405, 495, 435)),
            OcrLine("0", 0.98, bbox=(650, 405, 675, 435)),
        ],
    )
    bundle.ocr.register("f_poll_full", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:02:20", 0.99)])
    bundle.ocr.register(
        "f_poll_full",
        "diving_capsules",
        [
            OcrLine("已满仓", 0.98, bbox=(250, 400, 315, 440)),
            OcrLine("已满仓", 0.98, bbox=(455, 400, 520, 440)),
            OcrLine("已满仓", 0.98, bbox=(625, 400, 700, 440)),
        ],
    )
    bundle.ocr.register(
        "f_return_hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s2-mem", sink=sink)
    ctx = _make_ctx(acc_id=acc_id, epoch="ep-s2-mem", cfg=cfg, reg=reg, bundle=bundle, safety=safety, sink=sink)
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx)

    click_coords = [(c.x, c.y) for c in bundle.raw_input.clicks]
    assert GATHER_AUTO_TOGGLE_PT not in click_coords
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.auto_enabled is True
    assert out.stop_reason == "full"
    assert out.polls_executed == 1
    assert ctx.gained_materials == {"废金属": 1800, "玻璃": 2600, "海藻": 1300}


@pytest.mark.asyncio
async def test_diving_250ms_mad_static_off_clicks_auto_once_and_no_auto_degrades_locally(
    tmp_path: Path,
) -> None:
    """静止态点击 (792, 1495) 一次启动旋转；若复测仍 MAD < 3.0，退回干净 HUD 后仅本模块局部降级不触发熔断。"""
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))

    # --- 子场景 A：静止态点击 1 次后旋转启动 ---
    _, sink_a, acc_a = _create_account(tmp_path, "slice2_click_once.db")
    f_static = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_after_click_1 = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_after_click_2 = _make_subscene_frame((70, 88, 110), gear_val=125)  # MAD = 25.0 >= 3.0
    bundle_a = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_static),
            ("f_static_2", f_static),
            ("f_recheck_1", f_after_click_1),
            ("f_recheck_2", f_after_click_2),
            ("f_poll_full", f_after_click_2),
            ("f_post_back_clean", f_hud),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle_a.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 1000/3800", 0.99),
            OcrLine("玻璃: 1000/3800", 0.99),
            OcrLine("海藻: 1000/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle_a.ocr)
    bundle_a.ocr.register("f_entry", "diving_top_anchor", [OcrLine("00:03:20", 0.99)])
    bundle_a.ocr.register("f_poll_full", "diving_top_anchor", [OcrLine("00:02:20", 0.99)])
    bundle_a.ocr.register(
        "f_poll_full",
        "diving_capsules",
        [
            OcrLine("已满仓", 0.98, bbox=(250, 400, 315, 440)),
            OcrLine("已满仓", 0.98, bbox=(455, 400, 520, 440)),
            OcrLine("已满仓", 0.98, bbox=(625, 400, 700, 440)),
        ],
    )
    bundle_a.ocr.register(
        "f_return_hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )

    mod_a = IslandDivingModule(exit_settle_s=0.01)
    reg_a = ModuleRegistry([mod_a])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety_a = SafetyRuntime(ports=bundle_a.ports, account_id=acc_a, epoch="ep-s2-a", sink=sink_a)
    ctx_a = _make_ctx(acc_id=acc_a, epoch="ep-s2-a", cfg=cfg, reg=reg_a, bundle=bundle_a, safety=safety_a, sink=sink_a)
    orch_a = CycleOrchestrator(
        registry=reg_a, ports=bundle_a.ports, safety=safety_a, sink=sink_a, account_id=acc_a, projection=ctx_a.projection
    )
    await orch_a.run_stage_slot(StageSlot.GATHER, ctx_a)

    auto_clicks_a = [c for c in bundle_a.raw_input.clicks if (c.x, c.y) == GATHER_AUTO_TOGGLE_PT]
    assert len(auto_clicks_a) == 1
    assert safety_a.degradation.is_module_degraded("island.gather.diving") is False
    bundle_a.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # --- 子场景 B：点击 1 次后复测仍静止（无内置自动）-> 退回干净 HUD 后仅局部降级 ---
    _, sink_b, acc_b = _create_account(tmp_path, "slice2_no_auto.db")
    bundle_b = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_static),
            ("f_static_2", f_static),
            ("f_recheck_1", f_static),
            ("f_recheck_2", f_static),
            ("f_post_back_clean", f_hud),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle_b.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 1000/3800", 0.99),
            OcrLine("玻璃: 1000/3800", 0.99),
            OcrLine("海藻: 1000/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle_b.ocr)
    bundle_b.ocr.register("f_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    bundle_b.ocr.register("f_return_hud", "basic_materials_bar", [OcrLine("废金属: 1000/3800", 0.99)])

    mod_b = IslandDivingModule(exit_settle_s=0.01)
    reg_b = ModuleRegistry([mod_b])
    safety_b = SafetyRuntime(ports=bundle_b.ports, account_id=acc_b, epoch="ep-s2-b", sink=sink_b)
    ctx_b = _make_ctx(acc_id=acc_b, epoch="ep-s2-b", cfg=cfg, reg=reg_b, bundle=bundle_b, safety=safety_b, sink=sink_b)
    orch_b = CycleOrchestrator(
        registry=reg_b, ports=bundle_b.ports, safety=safety_b, sink=sink_b, account_id=acc_b, projection=ctx_b.projection
    )
    await orch_b.run_stage_slot(StageSlot.GATHER, ctx_b)

    assert safety_b.degradation.is_module_degraded("island.gather.diving") is True
    assert safety_b.degradation.build_module_alert("资源") is not None
    # 退出时走了左下红返回且零黑名单命中
    assert any((c.x, c.y) == GATHER_SUBSCENE_RED_BACK_PT for c in bundle_b.raw_input.clicks)
    bundle_b.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


# ---------------------------------------------------------------------------
# Slice 3: 真实三胶囊顺序（左废金属 / 中海藻 / 右玻璃）、全满仓主动撤回与 2 步结算差额回写
# ---------------------------------------------------------------------------


def test_parse_diving_capsules_uses_real_left_mid_right_order_and_noise_tolerance() -> None:
    """三枚无字胶囊严格按真实左中右分区（左废金属 cx<375 / 中海藻 375..570 / 右玻璃 cx>570）解析并容忍前导噪点。"""
    # 实机常见：废金属(左)满仓带句号噪点、海藻(中)纯数字带圆点噪点、玻璃(右)纯数字
    snap_partial = parse_diving_capsules(
        [
            OcrLine("。已满仓", 0.94, bbox=(245, 400, 316, 442)),   # cx=280.5 < 375 -> 废金属
            OcrLine("•325", 0.92, bbox=(470, 400, 490, 442)),      # cx=480.0 in [375,570] -> 海藻
            OcrLine("1416", 0.99, bbox=(625, 400, 698, 442)),      # cx=661.5 > 570 -> 玻璃
        ]
    )
    assert snap_partial.full_materials == frozenset({"废金属"})
    assert snap_partial.values == {"海藻": 325, "玻璃": 1416}
    assert snap_partial.all_full is False

    # 中胶囊(海藻)满仓、左(废金属)与右(玻璃)仍为数值 -> 确认中间不是玻璃
    snap_mid_only = parse_diving_capsules(
        [
            OcrLine("512", 0.98, bbox=(260, 400, 310, 440)),       # 废金属
            OcrLine(",已满仓", 0.91, bbox=(450, 400, 525, 440)),   # 海藻
            OcrLine("880", 0.99, bbox=(630, 400, 695, 440)),       # 玻璃
        ]
    )
    assert snap_mid_only.full_materials == frozenset({"海藻"})
    assert snap_mid_only.values == {"废金属": 512, "玻璃": 880}
    assert snap_mid_only.all_full is False

    # 三枚全含「满仓」子串（含气泡前导噪点）
    snap_all_full = parse_diving_capsules(
        [
            OcrLine("。已满仓", 0.93, bbox=(243, 398, 316, 442)),
            OcrLine("已满仓", 0.99, bbox=(455, 398, 520, 442)),
            OcrLine("·满仓", 0.89, bbox=(628, 398, 696, 442)),
        ]
    )
    assert snap_all_full.full_materials == frozenset({"废金属", "海藻", "玻璃"})
    assert snap_all_full.all_full is True


@pytest.mark.asyncio
async def test_diving_active_full_exit_2step_settlement_and_zero_click_real_delta_writeback(
    tmp_path: Path,
) -> None:
    """仅 2/3 胶囊满仓时继续轮询，三胶囊全满（含噪点）立即主动撤回（不空潜超时），2 步关闭恭喜获得并零点击复采真实库存差额。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice3_full_2step.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_spin = _make_subscene_frame((70, 88, 110), gear_val=135)
    f_poll_1 = _make_subscene_frame((70, 88, 110), gear_val=155)
    f_poll_2 = _make_subscene_frame((70, 88, 110), gear_val=175)
    f_settlement = _make_subscene_frame((45, 45, 55), gear_val=45)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_entry),
            ("f_spin", f_spin),
            ("f_poll_1", f_poll_1),
            ("f_poll_2", f_poll_2),
            ("f_settlement", f_settlement),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3628/3800", 0.99),
            OcrLine("玻璃: 42/3800", 0.99),
            OcrLine("海藻: 3252/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    bundle.ocr.register("f_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    # 第 1 次 60s 轮询：废金属与海藻满仓、玻璃仍为 1416 -> 不应提前退出
    bundle.ocr.register("f_poll_1", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:02:20", 0.99)])
    bundle.ocr.register(
        "f_poll_1",
        "diving_capsules",
        [
            OcrLine("。已满仓", 0.95, bbox=(250, 400, 315, 440)),
            OcrLine("已满仓", 0.98, bbox=(455, 400, 520, 440)),
            OcrLine("1416", 0.99, bbox=(628, 400, 695, 440)),
        ],
    )
    # 第 2 次 60s 轮询：三胶囊均满仓 -> 立即主动撤回（总耗时约 120s，远低于 300s 上限）
    bundle.ocr.register("f_poll_2", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:01:20", 0.99)])
    bundle.ocr.register(
        "f_poll_2",
        "diving_capsules",
        [
            OcrLine("。已满仓", 0.95, bbox=(250, 400, 315, 440)),
            OcrLine(",已满仓", 0.94, bbox=(455, 400, 520, 440)),
            OcrLine("已满仓", 0.99, bbox=(628, 400, 695, 440)),
        ],
    )
    # 退出点击红返回后弹出艺术字误识「恭喜获2」+ 底部「点击空白区域关闭」
    bundle.ocr.register("f_settlement", "modal_header", [OcrLine("恭喜获2", 0.78)])
    bundle.ocr.register("f_settlement", "modal_footer", [OcrLine("点击空白区域关闭", 0.97)])
    # 返回基地干净 HUD 复采 7 行真实库存（全部涨至 3800）
    bundle.ocr.register(
        "f_return_hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s3-full", sink=sink)
    ctx = _make_ctx(acc_id=acc_id, epoch="ep-s3-full", cfg=cfg, reg=reg, bundle=bundle, safety=safety, sink=sink)
    # 预置玻璃库存预留 200，验证差额回写维持 stock = free_inventory + reserved_inventory 不变量
    ctx.reserved_inventory["玻璃"] = 200
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )
    t_start = bundle.clock.monotonic()
    await orch.run_stage_slot(StageSlot.GATHER, ctx)
    elapsed_s = bundle.clock.monotonic() - t_start

    # 2 次 60s 轮询即主动撤回，远未空潜至 300s
    assert 120.0 <= elapsed_s < 150.0
    click_coords = [(c.x, c.y) for c in bundle.raw_input.clicks]
    assert click_coords[-2:] == [GATHER_SUBSCENE_RED_BACK_PT, GATHER_SETTLEMENT_DISMISS_PT]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.stop_reason == "full"
    assert out.polls_executed == 2
    assert out.gained == {"废金属": 172, "玻璃": 3758, "海藻": 548}
    assert ctx.stock["玻璃"] == 3800
    assert ctx.free_inventory["玻璃"] == 3600
    assert ctx.all_raw_full is True


# ---------------------------------------------------------------------------
# Slice 4: 水底开箱/过场幕布 2.5s 复拍容忍、氧气归零（00:00:00 / 中央返回）与 300s 驻留上限
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diving_tolerates_underwater_curtain_with_2_5s_retry_and_exits_on_o2_zero(
    tmp_path: Path,
) -> None:
    """60s 轮询恰逢水底开箱/过场幕布时等待 2.5s 复拍 1 帧继续轮询（零点击藏品宝箱），氧气归零 00:00:00 经红返回安全撤回。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice4_curtain_o2.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_spin = _make_subscene_frame((70, 88, 110), gear_val=130)
    f_curtain = _make_subscene_frame((18, 18, 22), gear_val=18)  # 水底开箱/GAMEROCK 暗幕
    f_trip2 = _make_subscene_frame((70, 88, 110), gear_val=160)
    f_o2_zero = _make_subscene_frame((70, 88, 110), gear_val=160)
    f_settlement = _make_subscene_frame((45, 45, 55), gear_val=45)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_entry),
            ("f_spin", f_spin),
            ("f_poll1_curtain", f_curtain),
            ("f_poll1_retry_trip2", f_trip2),
            ("f_poll2_o2_zero", f_o2_zero),
            ("f_settlement", f_settlement),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 2000/3800", 0.99),
            OcrLine("玻璃: 500/3800", 0.99),
            OcrLine("海藻: 1800/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    bundle.ocr.register("f_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    # f_poll1_curtain 顶部锚点空（模拟 GAMEROCK / 藏品宝箱过场），2.5s 后复拍 f_poll1_retry_trip2 氧气重置回满
    bundle.ocr.register("f_poll1_curtain", "diving_top_anchor", [OcrLine("GAMEROCK", 0.85)])
    bundle.ocr.register("f_poll1_retry_trip2", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:19", 0.99)])
    bundle.ocr.register(
        "f_poll1_retry_trip2",
        "diving_capsules",
        [
            OcrLine("120", 0.99, bbox=(260, 405, 310, 438)),
            OcrLine("80", 0.99, bbox=(468, 405, 505, 438)),
            OcrLine("210", 0.99, bbox=(640, 405, 690, 438)),
        ],
    )
    # 第 2 次 60s 轮询氧气归零 00:00:00
    bundle.ocr.register("f_poll2_o2_zero", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:00:00", 0.99)])
    bundle.ocr.register(
        "f_poll2_o2_zero",
        "diving_capsules",
        [
            OcrLine("600", 0.99, bbox=(260, 405, 310, 438)),
            OcrLine("400", 0.99, bbox=(468, 405, 505, 438)),
            OcrLine("1416", 0.99, bbox=(630, 405, 695, 438)),
        ],
    )
    bundle.ocr.register("f_settlement", "modal_header", [OcrLine("茄喜获得", 0.72)])
    bundle.ocr.register("f_settlement", "modal_footer", [OcrLine("点击任意区域关闭", 0.98)])
    bundle.ocr.register(
        "f_return_hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 2600/3800", 0.99),
            OcrLine("玻璃: 1916/3800", 0.99),
            OcrLine("海藻: 2200/3800", 0.99),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s4-curtain", sink=sink)
    ctx = _make_ctx(acc_id=acc_id, epoch="ep-s4-curtain", cfg=cfg, reg=reg, bundle=bundle, safety=safety, sink=sink)
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )
    t0 = bundle.clock.monotonic()
    await orch.run_stage_slot(StageSlot.GATHER, ctx)
    elapsed_s = bundle.clock.monotonic() - t0

    # 2 次 60s 轮询 + 1 次 2.5s 过场复拍等待 + 0.25s MAD 采样 >= 122.75s
    assert elapsed_s >= 120.0 + DIVING_TRANSITION_RETRY_WAIT_S
    click_coords = [(c.x, c.y) for c in bundle.raw_input.clicks]
    # 全程零点击水底藏品宝箱气泡 (500..685, 920..1110)（注意右圆钮打捞 (523, 1005) 仅在导航进场步发生 1 次）
    post_nav_clicks = click_coords[5:]
    assert post_nav_clicks == [GATHER_SUBSCENE_RED_BACK_PT, GATHER_SETTLEMENT_DISMISS_PT]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.stop_reason == "oxygen_depleted"
    assert out.polls_executed == 2
    assert out.gained == {"废金属": 600, "玻璃": 1416, "海藻": 400}
    assert safety.degradation.is_module_degraded("island.gather.diving") is False


@pytest.mark.asyncio
async def test_diving_exits_on_center_return_with_hidden_auto_and_1step_direct_hud_return(
    tmp_path: Path,
) -> None:
    """右下自动隐去且中央出现「返回」判定氧气归零，一律走左下红返回（绝不点中央返回大圆钮），0 收获时 1 步直退干净 HUD。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice4_center_return.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_spin = _make_subscene_frame((70, 88, 110), gear_val=140)
    f_center_ret = _make_subscene_frame((70, 88, 110), gear_val=140)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_entry),
            ("f_spin", f_spin),
            ("f_poll_center_ret", f_center_ret),
            ("f_return_hud", f_hud),
            ("f_return_hud_gate", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 2000/3800", 0.99),
            OcrLine("玻璃: 2000/3800", 0.99),
            OcrLine("海藻: 2000/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    bundle.ocr.register("f_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    # 模拟倒计时未识出 00:00:00，但中央出现「返回」且右下「自动」已隐去
    bundle.ocr.register("f_poll_center_ret", "diving_top_anchor", [OcrLine("氧气剩余", 0.95)])
    bundle.ocr.register("f_poll_center_ret", "diving_center_return", [OcrLine("返回", 0.99)])
    bundle.ocr.register("f_poll_center_ret", "diving_auto_btn", [])
    bundle.ocr.register(
        "f_return_hud_gate",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 2000/3800", 0.99),
            OcrLine("玻璃: 2000/3800", 0.99),
            OcrLine("海藻: 2000/3800", 0.99),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s4-ret", sink=sink)
    ctx = _make_ctx(acc_id=acc_id, epoch="ep-s4-ret", cfg=cfg, reg=reg, bundle=bundle, safety=safety, sink=sink)
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx)

    click_coords = [(c.x, c.y) for c in bundle.raw_input.clicks]
    # 1 步直退：仅点左下红返回，未点结算层 (560, 1545)，绝不点中央返回 (320..565, 1140..1380)
    assert click_coords[5:] == [GATHER_SUBSCENE_RED_BACK_PT]
    cx1, cy1, cx2, cy2 = DIVING_CENTER_RETURN_ROI
    assert all(not (cx1 <= x <= cx2 and cy1 <= y <= cy2) for x, y in click_coords)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.stop_reason == "oxygen_depleted"
    assert out.gained == {}


@pytest.mark.asyncio
async def test_diving_stops_cleanly_at_300s_max_dwell_without_degradation(
    tmp_path: Path,
) -> None:
    """达到 300 秒驻留上限后正常以 max_dwell_reached 安全撤回（零真实等待，不触发局部降级）。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice4_300s.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_spin = _make_subscene_frame((70, 88, 110), gear_val=130)
    f_diving = _make_subscene_frame((70, 88, 110), gear_val=160)
    f_settlement = _make_subscene_frame((45, 45, 55), gear_val=45)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_entry),
            ("f_spin", f_spin),
            ("f_poll_1", f_diving),
            ("f_poll_2", f_diving),
            ("f_poll_3", f_diving),
            ("f_poll_4", f_diving),
            ("f_poll_5", f_diving),
            ("f_settlement", f_settlement),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 500/3800", 0.99),
            OcrLine("玻璃: 500/3800", 0.99),
            OcrLine("海藻: 500/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    bundle.ocr.register("f_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    for idx in range(1, 6):
        fid = f"f_poll_{idx}"
        bundle.ocr.register(fid, "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:02:10", 0.99)])
        bundle.ocr.register(
            fid,
            "diving_capsules",
            [
                OcrLine(str(idx * 100), 0.99, bbox=(260, 405, 310, 438)),
                OcrLine(str(idx * 90), 0.99, bbox=(468, 405, 510, 438)),
                OcrLine(str(idx * 110), 0.99, bbox=(640, 405, 690, 438)),
            ],
        )
    bundle.ocr.register("f_settlement", "modal_header", [OcrLine("恭喜获得", 0.99)])
    bundle.ocr.register("f_settlement", "modal_footer", [OcrLine("点击空白区域关闭", 0.99)])
    bundle.ocr.register(
        "f_return_hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 1400/3800", 0.99),
            OcrLine("玻璃: 1650/3800", 0.99),
            OcrLine("海藻: 1350/3800", 0.99),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s4-300s", sink=sink)
    ctx = _make_ctx(
        acc_id=acc_id,
        epoch="ep-s4-300s",
        cfg=cfg,
        reg=reg,
        bundle=bundle,
        safety=safety,
        sink=sink,
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )
    t0 = bundle.clock.monotonic()
    await orch.run_stage_slot(StageSlot.GATHER, ctx)
    elapsed_s = bundle.clock.monotonic() - t0

    assert elapsed_s >= 300.0
    assert safety.degradation.is_module_degraded("island.gather.diving") is False
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    out = ctx.get_module_output("island.gather.diving")
    assert isinstance(out, GatherSceneRun)
    assert out.stop_reason == "max_dwell_reached"
    assert out.polls_executed == 5
    assert out.gained == {"废金属": 900, "玻璃": 1150, "海藻": 850}


# ---------------------------------------------------------------------------
# Slice 5: 故障隔离边界（局部降级 vs 全局安全熔断）与自定义注册表「资源」卡片/事件装配
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diving_nav_anchor_missing_recovers_to_clean_hud_and_degrades_only_diving(
    tmp_path: Path,
) -> None:
    """导航进场未命中正交锚点但成功退回干净 HUD：仅局部降级 island.gather.diving，不阻断同轮其他模块。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice5_nav_degrade.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))

    # 点击右圆钮后画面仍停留在干净 HUD（假阳性进场）-> 必须判定进场失败并仅局部降级潜水模块
    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_still_hud", f_hud),
            ("f_recover_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 1000/3800", 0.99),
            OcrLine("玻璃: 1000/3800", 0.99),
            OcrLine("海藻: 1000/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)

    sibling_ran = {"count": 0}

    class _SiblingStage3Module(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="test.sibling_after_diving",
            capability_id="",
            domain="island",
            target_card="",
            stage_slots=(StageSlot.GATHER,),
            priority=40,
        )

        async def run(self, ctx: CycleContext) -> None:
            _ = ctx
            sibling_ran["count"] += 1

    diving_mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([_BasicCapStub(), diving_mod, _SiblingStage3Module()])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s5-deg", sink=sink)
    ctx = _make_ctx(acc_id=acc_id, epoch="ep-s5-deg", cfg=cfg, reg=reg, bundle=bundle, safety=safety, sink=sink)
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx)

    assert safety.degradation.is_module_degraded("island.gather.diving") is True
    assert sibling_ran["count"] == 1
    assert ctx.gather_scenes_entered == ()

    cards = CardAssembler(reg, engine_type="wechat_vision").assemble_cards(ctx)
    assert "资源" in cards
    res_card = cards["资源"]
    assert res_card["latest"]["status"] == "warning"
    assert "alert" in res_card["layout"]
    assert res_card["layout"]["alert"]["type"] == "warning"


@pytest.mark.asyncio
async def test_diving_return_hud_gate_failure_propagates_global_circuit_breaker(
    tmp_path: Path,
) -> None:
    """退出子场景后返基地干净 HUD 门禁失败时，原样穿透 CircuitBreakerTrippedError 全局安全熔断。"""
    tpl_store = VisionTemplateStore()
    store_db, sink, acc_id = _create_account(tmp_path, "slice5_breaker.db")
    store_db.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, "ep-s5-brk")

    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_unknown_block = _make_subscene_frame((25, 25, 30), gear_val=25)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry_full", f_entry),
            ("f_unknown_block", f_unknown_block),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 1000/3800", 0.99),
            OcrLine("玻璃: 1000/3800", 0.99),
            OcrLine("海藻: 1000/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    bundle.ocr.register("f_entry_full", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    bundle.ocr.register(
        "f_entry_full",
        "diving_capsules",
        [
            OcrLine("已满仓", 0.99, bbox=(250, 400, 315, 440)),
            OcrLine("已满仓", 0.99, bbox=(455, 400, 520, 440)),
            OcrLine("已满仓", 0.99, bbox=(625, 400, 700, 440)),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s5-brk", sink=sink)
    ctx = _make_ctx(acc_id=acc_id, epoch="ep-s5-brk", cfg=cfg, reg=reg, bundle=bundle, safety=safety, sink=sink)
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )

    with pytest.raises(CircuitBreakerTrippedError):
        await orch.run_stage_slot(StageSlot.GATHER, ctx)


@pytest.mark.asyncio
async def test_diving_standalone_custom_registry_resource_card_and_stage_event(
    tmp_path: Path,
) -> None:
    """在自定义注册表中装配 island.gather.diving 时，「资源」卡片与阶段 3 事件准确输出（覆盖补采完成与跳过原因）。"""
    tpl_store = VisionTemplateStore()
    _, sink, acc_id = _create_account(tmp_path, "slice5_card.db")
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_subscene_frame((60, 62, 70))
    f_entry = _make_subscene_frame((70, 88, 110), gear_val=100)
    f_spin = _make_subscene_frame((70, 88, 110), gear_val=135)
    f_poll_full = _make_subscene_frame((70, 88, 110), gear_val=165)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_sample", f_hud),
            ("f_storage", f_modal),
            ("f_go_get", f_modal),
            ("f_centered", f_hud),
            ("f_entry", f_entry),
            ("f_spin", f_spin),
            ("f_poll_full", f_poll_full),
            ("f_post_back_clean", f_hud),
            ("f_return_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_sample",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3000/3800", 0.99),
            OcrLine("玻璃: 2000/3800", 0.99),
            OcrLine("海藻: 3100/3800", 0.99),
        ],
    )
    _register_diving_nav_ocr(bundle.ocr)
    bundle.ocr.register("f_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:03:20", 0.99)])
    bundle.ocr.register("f_poll_full", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:02:20", 0.99)])
    bundle.ocr.register(
        "f_poll_full",
        "diving_capsules",
        [
            OcrLine("已满仓", 0.99, bbox=(250, 400, 315, 440)),
            OcrLine("已满仓", 0.99, bbox=(455, 400, 520, 440)),
            OcrLine("已满仓", 0.99, bbox=(625, 400, 700, 440)),
        ],
    )
    bundle.ocr.register(
        "f_return_hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )

    mod = IslandDivingModule(exit_settle_s=0.01)
    # 纯单独注册时验证动态能力声明为自身一等键 island.gather.diving
    solo_caps = ModuleRegistry([mod]).derive_capabilities()
    assert solo_caps["island.gather.diving"] == "connected"

    # 注册表仅由 island.gather.diving 贡献「资源」卡片
    reg = ModuleRegistry([_BasicCapStub(), mod])
    cfg: dict[str, Any] = {"gather": {"diving": True}}
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s5-card", sink=sink)
    ctx = _make_ctx(acc_id=acc_id, epoch="ep-s5-card", cfg=cfg, reg=reg, bundle=bundle, safety=safety, sink=sink)
    orch = CycleOrchestrator(
        registry=reg, ports=bundle.ports, safety=safety, sink=sink, account_id=acc_id, projection=ctx.projection
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx)

    contrib = mod.build_card(ctx)
    assert contrib.card_name == "资源"
    assert contrib.module_id == "island.gather.diving"

    assembler = CardAssembler(reg, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    assert "资源" in cards
    res_card = cards["资源"]
    assert res_card["latest"]["status"] == "success"
    assert "潜水" in res_card["latest"]["title"]
    assert "玻璃+1800" in res_card["latest"]["desc"]
    header_map = {h["label"]: h["value"] for h in res_card["layout"]["headerStats"]}
    assert header_map["潜水"] == "满仓撤回"
    kv_map = {k["label"]: k["value"] for k in res_card["layout"]["kvList"]}
    assert "潜水补采" in kv_map and "玻璃+1800" in kv_map["潜水补采"]
    assert len(res_card["layout"]["grid"]["items"]) == 7

    ev3 = assembler.build_stage_event(StageSlot.GATHER, ctx)
    assert ev3 is not None
    assert ev3["module"] == "资源"
    assert "潜水" in ev3["title"]
    assert ev3["meta"]["stopReason"] == "full"
    assert ev3["meta"]["divingStopReason"] == "full"
    assert ev3["meta"]["gained"] == {"废金属": 800, "玻璃": 1800, "海藻": 700}
    assert ev3["meta"]["divingGained"] == {"废金属": 800, "玻璃": 1800, "海藻": 700}

    # 验证关闭开关跳过时的卡片跳过原因展示
    ctx_skip = _make_ctx(
        acc_id=acc_id,
        epoch="ep-s5-card-skip",
        cfg={"gather": {"diving": False}},
        reg=reg,
        bundle=bundle,
        safety=safety,
        sink=sink,
    )
    await orch.run_stage_slot(StageSlot.GATHER, ctx_skip)
    assert ctx_skip.skipped_modules["island.gather.diving"] == "switch_disabled"
    cards_skip = assembler.assemble_cards(ctx_skip)
    res_skip = cards_skip["资源"]
    assert "switch_disabled" in res_skip["latest"]["title"]
    assert "开关未开启" in res_skip["latest"]["desc"]
