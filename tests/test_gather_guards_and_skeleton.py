"""Ticket #62 TDD 离线回放与契约测试：付费黑名单扩容、HUD 门禁 P1b、共享基础原料水位与子场景通用骨架。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from backend.vision.calibration import (
    DEFAULT_CALIBRATION,
    DIRECT_PAID_FORBIDDEN_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    check_forbidden_click,
)
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT, HudGate
from backend.vision.ports import ForbiddenClickError, OcrLine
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


def _make_blank_frame(color: tuple[int, int, int] = (52, 48, 72)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Slice 1: 付费硬黑名单扩容 + 干净 HUD 门禁 P1b 结算遮罩关键词补强
# ---------------------------------------------------------------------------


def test_resource_storage_fill_all_forbidden_zone_expanded_and_unexemptable() -> None:
    """资源储量底部「一键补满」硬黑名单须覆盖 (655, 1390)-(820, 1462) 并对全区域零豁免拦截。"""
    store = VisionTemplateStore()

    for cal in (DEFAULT_CALIBRATION, store.calibration):
        zone = next(z for z in cal.forbidden_zones if z.name == "resource_storage_fill_all")
        assert (zone.x1, zone.y1, zone.x2, zone.y2) == (655, 1390, 820, 1462)

    assert "resource_storage_fill_all" in DIRECT_PAID_FORBIDDEN_ZONES

    # 覆盖原区域外、扩容后新增边界的多个实测坐标（左扩至 655、上扩至 1390、右扩至 820、下扩至 1462）
    expanded_points = [
        (655.0, 1390.0),
        (660.0, 1425.0),
        (740.0, 1455.0),
        (820.0, 1462.0),
    ]
    for px, py in expanded_points:
        assert (
            check_forbidden_click(
                px,
                py,
                exempt_zones=("right_shop_and_packs_col", "resource_storage_fill_all"),
            )
            == "resource_storage_fill_all"
        )
        assert (
            store.calibration.check_forbidden_click(
                px,
                py,
                exempt_zones=("right_shop_and_packs_col", "resource_storage_fill_all"),
            )
            == "resource_storage_fill_all"
        )

    # 通过离线 HumanizedInputDriver 端到端断言抛 ForbiddenClickError
    bundle = build_offline_platform_ports(
        frames=[("f0", _make_blank_frame())],
        template_store=store,
        jitter_scale=0.0,
    )
    with pytest.raises(ForbiddenClickError) as exc_info:
        bundle.humanized_input.click(660.0, 1458.0, label="attempt_expanded_fill_all")
    assert exc_info.value.zone_name == "resource_storage_fill_all"


@pytest.mark.parametrize(
    ("header_ocr", "footer_ocr"),
    [
        ("恭喜获2", "点击空白区域关闭"),
        ("茄喜获得", "点击任意区域关闭"),
    ],
)
def test_hud_gate_p1b_dismisses_settlement_overlay_when_art_font_misread(
    header_ocr: str,
    footer_ocr: str,
) -> None:
    """结算层艺术字被 OCR 误识但底部含「点击空白区域」/「点击任意区域」时，P1b 须点击 (560, 1545) 自动关闭而不触发熔断。"""
    store = VisionTemplateStore()
    f_settlement = _make_blank_frame((60, 58, 76))
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("f_settlement", f_settlement), ("f_settlement", f_settlement), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("f_settlement", "modal_header", [OcrLine(header_ocr, 0.72)])
    bundle.ocr.register("f_settlement", "modal_footer", [OcrLine(footer_ocr, 0.96)])

    # 仅在点击安全空白后结算遮罩才消散（模拟实机不会自动消散的「恭喜获得」结算层）
    dismissed = {"ok": False}
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _dyn_capture():
        base = orig_capture()
        if dismissed["ok"]:
            return type(base)(
                frame_bgr=f_clean,
                timestamp_s=base.timestamp_s,
                frame_id="f_clean",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return type(base)(
            frame_bgr=f_settlement,
            timestamp_s=base.timestamp_s,
            frame_id="f_settlement",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _dyn_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if abs(x - CONGRATS_SAFE_BLANK_PT[0]) <= 10.0 and abs(y - CONGRATS_SAFE_BLANK_PT[1]) <= 10.0:
            dismissed["ok"] = True

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _dyn_click  # type: ignore[method-assign]

    res = HudGate(bundle.ports).ensure_clean_hud()
    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert res.steps_taken == 1
    assert len(bundle.raw_input.clicks) == 1
    click = bundle.raw_input.clicks[0]
    assert (click.x, click.y) == pytest.approx(CONGRATS_SAFE_BLANK_PT)
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


# ---------------------------------------------------------------------------
# Slice 2: 调度器配置 gather_poll_interval_s / gather_max_dwell_s 透传至 CycleContext
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_config_gather_poll_and_dwell_defaults_and_passthrough(
    tmp_path,
) -> None:
    """RealSchedulerConfig / ExecutionTuningConfig / CycleContext 默认 10s 轮询 / 300s 驻留，并经 RealExecutionEngine -> TaskScheduler 透传至上下文。"""
    from backend.engine.core import (
        DEFAULT_GATHER_POLL_INTERVAL_S,
        BaseGameplayModule,
        CycleContext,
        ExecutionTuningConfig,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionOutcome,
        TaskRole,
    )
    from tests.helpers.autonomous_stubs import FunctionTaskUnit
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.store.database import StateStore

    assert DEFAULT_GATHER_POLL_INTERVAL_S == pytest.approx(10.0)

    default_cfg = RealSchedulerConfig()
    assert default_cfg.gather_poll_interval_s == pytest.approx(DEFAULT_GATHER_POLL_INTERVAL_S)
    assert default_cfg.gather_max_dwell_s == pytest.approx(300.0)

    default_tuning = ExecutionTuningConfig()
    assert default_tuning.gather_poll_interval_s == pytest.approx(DEFAULT_GATHER_POLL_INTERVAL_S)
    assert default_tuning.gather_max_dwell_s == pytest.approx(300.0)

    observed: list[tuple[float, float]] = []

    async def _probe_exec(ctx: Any) -> TaskExecutionOutcome:
        observed.append((ctx.tuning.gather_poll_interval_s, ctx.tuning.gather_max_dwell_s))
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _ProbeGatherModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.salvage",
            capability_id="island.gather",
            domain="island",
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
                execute_fn=_probe_exec,
            ),
        )

    store_db = StateStore(tmp_path / "sched_cfg.db")
    from backend.engine.scheduling_projector import project_scheduling_config

    default_ctx = CycleContext(
        account_id=1,
        epoch="e1",
        day_key="2026-12-17",
        desired_config={},
        projection=project_scheduling_config({}),
        sink=EngineSink(store_db),
    )
    assert default_ctx.gather_poll_interval_s == pytest.approx(10.0)
    assert default_ctx.gather_max_dwell_s == pytest.approx(300.0)
    acc = store_db.create_account(
        nickname="调度配置测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="sched-cfg-62",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store_db)
    tpl_store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[("hud", _make_clean_hud_frame(tpl_store))],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    engine = RealExecutionEngine(
        sink=sink,
        module_registry=ModuleRegistry([_ProbeGatherModule()]),
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            gather_poll_interval_s=45.0,
            gather_max_dwell_s=180.0,
            startup_delay_s=0.0,
            resume_delay_s=0.0,
        ),
    )
    await engine.start(int(acc["id"]), desired_config={}, config_revision=1)
    try:
        outcome = await engine.step_duty_cycle(int(acc["id"]))
        assert outcome == "cycled"
        assert observed == [(45.0, 180.0)]
    finally:
        await engine.stop(int(acc["id"]))


# ---------------------------------------------------------------------------
# Slice 3: 共享基础原料水位、三项实机防误判、epoch 缓存与零点击差额复采
# ---------------------------------------------------------------------------


def _paint_material_bar_strip(
    frame: np.ndarray,
    *,
    bar_roi: tuple[int, int, int, int],
    line_bbox: tuple[int, int, int, int],
    bgr_color: tuple[int, int, int],
) -> None:
    rx1, ry1, _rx2, _ry2 = bar_roi
    by2 = line_bbox[3]
    frame[ry1 + by2 + 1 : ry1 + by2 + 7, rx1 : rx1 + 76] = bgr_color


def test_basic_material_three_empirical_anti_misread_rules() -> None:
    """锁定三项实机防误判：cap>0 唯一判满屏蔽透色、未知 cap 收紧真红阈值、清洗首尾噪点并过滤干扰行。"""
    from backend.engine.modules.island.gather.materials import (
        LIVE_BASIC_MATERIAL_ORDER,
        RAW_MATERIAL_BAR_ROI,
        parse_basic_material_bar,
    )

    store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(store)

    # 7 行实机纯数字（带首尾 OCR 噪点）+ 夹杂 + / 小时 / : 干扰行
    noisy_lines = [
        OcrLine("+400/小时", 0.95, bbox=(10, 0, 80, 12)),
        OcrLine("•462", 0.96, bbox=(14, 8, 60, 26)),        # 0: 鱼 (低库存，画强烈红/橙色背景)
        OcrLine("$293", 0.95, bbox=(14, 48, 62, 66)),       # 1: 塑料 (低库存，橙色遮阳棚背景 RGB=235,160,50)
        OcrLine("3800°", 0.98, bbox=(14, 88, 62, 106)),     # 2: 木材 (真满仓红条 RGB=225,40,35)
        OcrLine("00:12:30", 0.92, bbox=(12, 110, 80, 122)),  # 干扰行：含 :
        OcrLine("~1200", 0.97, bbox=(14, 128, 62, 145)),    # 3: 碎布 (黄色竹棚背景 RGB=220,185,70)
        OcrLine("·2400", 0.97, bbox=(14, 167, 62, 188)),    # 4: 废金属
        OcrLine("#3500", 0.97, bbox=(14, 205, 62, 225)),    # 5: 玻璃
        OcrLine("*3600!", 0.97, bbox=(14, 247, 62, 263)),   # 6: 海藻
        OcrLine("+180", 0.90, bbox=(14, 270, 62, 282)),     # 干扰行：含 +
    ]

    # 在第 0 行(鱼)画强烈真红条 BGR=(35, 40, 225)，第 1 行(塑料)画橙色遮阳棚 BGR=(50, 160, 235)
    # 第 2 行(木材)画真红条 BGR=(35, 40, 225)，第 3 行(碎布)画黄色竹棚 BGR=(70, 185, 220)
    _paint_material_bar_strip(hud_frame, bar_roi=RAW_MATERIAL_BAR_ROI, line_bbox=(14, 8, 60, 26), bgr_color=(35, 40, 225))
    _paint_material_bar_strip(hud_frame, bar_roi=RAW_MATERIAL_BAR_ROI, line_bbox=(14, 48, 62, 66), bgr_color=(50, 160, 235))
    _paint_material_bar_strip(hud_frame, bar_roi=RAW_MATERIAL_BAR_ROI, line_bbox=(14, 88, 62, 106), bgr_color=(35, 40, 225))
    _paint_material_bar_strip(hud_frame, bar_roi=RAW_MATERIAL_BAR_ROI, line_bbox=(14, 128, 62, 145), bgr_color=(70, 185, 220))

    # 场景 A：未知 cap 兜底 -> 仅真满仓红条触发 is_full=True，橙/黄遮阳棚竹棚背景绝不误触发！
    parsed_no_cap = parse_basic_material_bar(noisy_lines, frame_bgr=hud_frame)
    assert tuple(parsed_no_cap.keys()) == LIVE_BASIC_MATERIAL_ORDER
    assert parsed_no_cap["鱼"].owned == 462 and parsed_no_cap["鱼"].is_full is True
    assert parsed_no_cap["塑料"].owned == 293 and parsed_no_cap["塑料"].is_full is False
    assert parsed_no_cap["木材"].owned == 3800 and parsed_no_cap["木材"].is_full is True
    assert parsed_no_cap["碎布"].owned == 1200 and parsed_no_cap["碎布"].is_full is False
    assert parsed_no_cap["废金属"].owned == 2400
    assert parsed_no_cap["玻璃"].owned == 3500
    assert parsed_no_cap["海藻"].owned == 3600

    # 场景 B：已知精确上限 cap=3800 -> 即使第 0 行(鱼=462)下方是强烈红条，cap>0 时严格且唯一由 owned>=cap 判满！
    caps = {m: 3800 for m in LIVE_BASIC_MATERIAL_ORDER}
    parsed_with_cap = parse_basic_material_bar(
        noisy_lines,
        frame_bgr=hud_frame,
        cached_caps=caps,
    )
    assert parsed_with_cap["鱼"].owned == 462
    assert parsed_with_cap["鱼"].cap == 3800
    assert parsed_with_cap["鱼"].is_full is False
    assert parsed_with_cap["塑料"].is_full is False
    assert parsed_with_cap["木材"].is_full is True

    # 场景 C：带中文名同行 owned/cap 且背景有真红条 -> 仍严格由 owned >= cap 决定
    named_lines = [OcrLine("鱼: 462/3800", 0.99, bbox=(14, 8, 60, 26))]
    parsed_named = parse_basic_material_bar(named_lines, frame_bgr=hud_frame)
    assert parsed_named["鱼"].is_full is False


@pytest.mark.asyncio
async def test_shared_material_lazy_load_epoch_cap_cache_and_zero_click_return_refresh(
    tmp_path,
) -> None:
    """共享基础原料水位须同轮幂等仅采 1 次、同 epoch 跨轮复用上限、新 epoch 失效重测，且返基地零点击复采真实差额回写。"""
    from backend.engine.core import CycleContext, ModuleRegistry, SharedResourceLedger
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.gather.materials import (
        LIVE_BASIC_MATERIAL_ORDER,
        build_basic_material_grid,
        ensure_basic_material_statuses,
        refresh_basic_material_statuses_after_return,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore

    store_db = StateStore(tmp_path / "shared_mat.db")
    acc = store_db.create_account(
        nickname="共享水位测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="mat-cache-62",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store_db)
    account_id = int(acc["id"])
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = _make_blank_frame((52, 48, 72))

    ui_state = {"modal": False, "cap": 3800, "wood": 1000, "fish": 462}
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click
    orig_verified = bundle.raw_input.record_verified_click

    def _dyn_capture():
        base = orig_capture()
        if ui_state["modal"]:
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id="resource_storage_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _dyn_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            ui_state["modal"] = True

    def _dyn_verified(x: float, y: float, *, proof, label: str = "") -> None:
        orig_verified(x, y, proof=proof, label=label)
        if "close_resource_storage" in label:
            ui_state["modal"] = False

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _dyn_click  # type: ignore[method-assign]
    bundle.raw_input.record_verified_click = _dyn_verified  # type: ignore[method-assign]

    def _ocr_resolver(_roi, _fid, roi_name, _bbox):
        if roi_name == "basic_materials_bar":
            return [
                OcrLine(f"•{ui_state['fish']}", 0.99, bbox=(14, 8, 60, 26)),
                OcrLine("2000", 0.99, bbox=(14, 48, 62, 66)),
                OcrLine(f"${ui_state['wood']}", 0.99, bbox=(14, 88, 62, 106)),
                OcrLine("3000", 0.99, bbox=(14, 128, 62, 145)),
                OcrLine("3100", 0.99, bbox=(14, 167, 62, 188)),
                OcrLine("3200", 0.99, bbox=(14, 205, 62, 225)),
                OcrLine("3300", 0.99, bbox=(14, 247, 62, 263)),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "resource_storage_list":
            cap = ui_state["cap"]
            modal_vals = {
                "鱼": ui_state["fish"],
                "塑料": 2000,
                "木材": ui_state["wood"],
                "碎布": 3000,
                "废金属": 3100,
                "玻璃": 3200,
                "海藻": 3300,
            }
            return [
                OcrLine(
                    f"{mat} {modal_vals[mat]}/{cap}",
                    0.99,
                    bbox=(20, 20 + idx * 140, 580, 50 + idx * 140),
                )
                for idx, mat in enumerate(LIVE_BASIC_MATERIAL_ORDER)
            ]
        return []

    bundle.ocr._resolver = _ocr_resolver

    projection = project_scheduling_config({}, module_registry=ModuleRegistry())
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-1", sink=sink)

    from tests.helpers.autonomous_stubs import DemandSeedModule

    def _make_ctx() -> CycleContext:
        seed_mod = DemandSeedModule()
        seed_reg = ModuleRegistry([seed_mod])
        ctx = CycleContext(
            account_id=account_id,
            epoch=safety.epoch,
            day_key=format_shanghai_day(bundle.clock.now_ms()),
            desired_config={},
            projection=projection,
            sink=sink,
            ports=bundle.ports,
            safety=safety,
        )
        ledger = SharedResourceLedger(
            registry=seed_reg,
            projection=projection,
            desired_config={},
            degradation=safety.degradation,
        )
        ledger.set_inventory_snapshot(stock={"木材": 1000})
        seed_mod.seed(ledger, {"木材": 200}, hold_reservation=True)
        ctx.ledger = ledger
        return ctx

    # 第 1 轮：首次调用探测资源储量上限 cap=3800；同轮第二次调用幂等零截屏零 OCR！
    ctx1 = _make_ctx()
    st1 = ensure_basic_material_statuses(ctx1)
    assert st1["木材"].owned == 1000 and st1["木材"].cap == 3800
    assert ctx1.ledger is not None
    assert ctx1.ledger.stock["木材"] == 1000
    assert ctx1.ledger.stock["木材"] - ctx1.ledger.gap_plan.total_reserved.get("木材", 0) == 800  # 1000 - 200 reserved
    captures_after_first = bundle.window.capture_count
    ocr_calls_after_first = len(bundle.ocr.calls)
    clicks_after_first = len(bundle.raw_input.clicks)

    st1_again = ensure_basic_material_statuses(ctx1)
    assert st1_again == st1
    assert bundle.window.capture_count == captures_after_first
    assert len(bundle.ocr.calls) == ocr_calls_after_first
    assert len(bundle.raw_input.clicks) == clicks_after_first

    # 「资源」卡片基础水位 3 列网格构建 helper（带缺口 150 展示）
    st1_with_gap = dict(st1)
    st1_with_gap["木材"] = type(st1["木材"])(
        material=st1["木材"].material,
        scene=st1["木材"].scene,
        owned=st1["木材"].owned,
        cap=st1["木材"].cap,
        ratio=st1["木材"].ratio,
        is_full=st1["木材"].is_full,
        gap_demand=150,
    )
    grid = build_basic_material_grid(st1_with_gap)
    assert grid is not None
    assert grid["columns"] == 3
    assert len(grid["items"]) == 7
    wood_item = next(it for it in grid["items"] if it["id"] == "raw_木材")
    assert wood_item["value"] == "1000/3800"
    assert wood_item["badge"] == "缺口 150"
    assert wood_item["progress"] == {"current": 1000, "total": 3800, "label": "原料仓"}

    # 返基地干净 HUD 后零点击复用干净帧重采 7 行真实库存并按 入库后 - 进场前 回写
    ui_state["wood"] = 1450
    before_clicks = len(bundle.raw_input.clicks)
    before_captures = bundle.window.capture_count
    clean_frame = bundle.window._coerce(("clean_after_return", f_hud), 99)
    updated_st, gained = refresh_basic_material_statuses_after_return(
        ctx1,
        clean_frame,
        target_materials=("木材", "塑料", "碎布"),
    )
    assert len(bundle.raw_input.clicks) == before_clicks
    assert bundle.window.capture_count == before_captures
    assert gained == {"木材": 450}
    assert updated_st["木材"].owned == 1450
    assert updated_st["木材"].gap_demand == 0
    assert ctx1.ledger.stock["木材"] == 1450
    assert ctx1.ledger.stock["木材"] - ctx1.ledger.gap_plan.total_reserved.get("木材", 0) == 1250  # 1450 - 200 reserved
    assert ctx1.get_output("island.gather:_gained_materials")["木材"] == 450

    # 第 2 轮（同 epoch="ep-1"，新 CycleContext）：命中会话级上限缓存，零点击打开资源储量！
    ctx2 = _make_ctx()
    clicks_before_r2 = len(bundle.raw_input.clicks)
    st2 = ensure_basic_material_statuses(ctx2)
    assert len(bundle.raw_input.clicks) == clicks_before_r2
    assert st2["木材"].cap == 3800

    # 新会话 epoch="ep-2"：上限缓存自动失效，重新打开「资源储量」读取新上限 4200！
    ui_state["cap"] = 4200
    safety.reset_for_epoch("ep-2")
    ctx3 = _make_ctx()
    clicks_before_r3 = len(bundle.raw_input.clicks)
    st3 = ensure_basic_material_statuses(ctx3)
    assert len(bundle.raw_input.clicks) > clicks_before_r3
    assert st3["木材"].cap == 4200
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


# ---------------------------------------------------------------------------
# Slice 4: 通用子场景骨架离线回放（4 步导航/白手豁免/双帧 MAD/60s 轮询/50ms 中断/300s 上限/降级 vs 熔断）
# ---------------------------------------------------------------------------


def _make_subscene_frame_with_gear(
    store: VisionTemplateStore,
    *,
    gear_value: int,
    bg_color: tuple[int, int, int] = (70, 95, 120),
    gear_roi: tuple[int, int, int, int] = (730, 1455, 850, 1545),
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    gx1, gy1, gx2, gy2 = gear_roi
    frame[gy1:gy2, gx1:gx2] = (gear_value, gear_value, gear_value)
    return frame


def test_subscene_static_coordinates_never_hit_forbidden_zones() -> None:
    """子场景通用骨架与三场景标准导航坐标必须 100% 避开全部 10 类付费硬黑名单。"""
    from backend.engine.modules.island.gather.subscene import (
        CENTERED_FACILITY_PT,
        DIVING_NAV_SPEC,
        FISHING_NAV_SPEC,
        GATHER_AUTO_TOGGLE_PT,
        GATHER_SETTLEMENT_DISMISS_PT,
        GATHER_SUBSCENE_RED_BACK_PT,
        GO_GET_FIRST_ROW_PT,
        SALVAGE_NAV_SPEC,
    )

    store = VisionTemplateStore()
    points = [
        ("GO_GET_FIRST_ROW_PT", GO_GET_FIRST_ROW_PT),
        ("CENTERED_FACILITY_PT", CENTERED_FACILITY_PT),
        ("GATHER_AUTO_TOGGLE_PT", GATHER_AUTO_TOGGLE_PT),
        ("GATHER_SUBSCENE_RED_BACK_PT", GATHER_SUBSCENE_RED_BACK_PT),
        ("GATHER_SETTLEMENT_DISMISS_PT", GATHER_SETTLEMENT_DISMISS_PT),
        ("SALVAGE_STORAGE_GET", SALVAGE_NAV_SPEC.storage_get_pt),
        ("SALVAGE_ACTION_BTN", SALVAGE_NAV_SPEC.facility_action_pt),
        ("FISHING_STORAGE_GET", FISHING_NAV_SPEC.storage_get_pt),
        ("FISHING_ACTION_BTN", FISHING_NAV_SPEC.facility_action_pt),
        ("DIVING_STORAGE_GET", DIVING_NAV_SPEC.storage_get_pt),
        ("DIVING_ACTION_BTN", DIVING_NAV_SPEC.facility_action_pt),
    ]
    for name, (px, py) in points:
        assert store.calibration.check_forbidden_click(px, py) is None, f"{name} ({px},{py}) 命中黑名单"


@pytest.mark.asyncio
async def test_subscene_4step_nav_white_hand_exempt_memory_mad_and_real_delta_refresh(
    tmp_path,
) -> None:
    """4 步确定性导航（含白手豁免）、MAD>=3.0 记忆态不反关停、60s 轮询满仓、左下红返回+结算层关闭+干净 HUD 零点击差额回写。"""
    from backend.engine.core import CycleContext, ModuleRegistry, SharedResourceLedger
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.gather.materials import (
        LIVE_BASIC_MATERIAL_ORDER,
        RESOURCE_STORAGE_OPEN_PT,
        ensure_basic_material_statuses,
        get_basic_material_statuses,
    )
    from backend.engine.modules.island.gather.subscene import (
        CENTERED_FACILITY_PT,
        GATHER_AUTO_TOGGLE_PT,
        GATHER_SETTLEMENT_DISMISS_PT,
        GATHER_SUBSCENE_RED_BACK_PT,
        GO_GET_FIRST_ROW_PT,
        SALVAGE_NAV_SPEC,
        GatherPollDecision,
        run_gather_subscene,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore

    store_db = StateStore(tmp_path / "subscene_happy.db")
    acc = store_db.create_account(
        nickname="子场景骨架号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="subscene-happy-62",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store_db)
    account_id = int(acc["id"])
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_storage = _make_blank_frame((52, 48, 72))
    f_go_get = _make_blank_frame((56, 54, 78))
    f_centered_hand = _make_clean_hud_frame(tpl_store)
    f_entry_g1 = _make_subscene_frame_with_gear(tpl_store, gear_value=40)
    f_entry_g2 = _make_subscene_frame_with_gear(tpl_store, gear_value=140)  # MAD = 100 >= 3.0 (记忆态已开启)
    f_poll_full = _make_subscene_frame_with_gear(tpl_store, gear_value=80)
    f_settlement = _make_blank_frame((60, 58, 76))

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage_modal", f_storage),
            ("go_get_modal", f_go_get),
            ("centered_white_hand", f_centered_hand),
            ("entry_gear_1", f_entry_g1),
            ("entry_gear_2", f_entry_g2),
            ("poll_1_full", f_poll_full),
            ("settlement_overlay", f_settlement),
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
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 2000/3800", 0.99),
            OcrLine("木材: 1000/3800", 0.99),
            OcrLine("碎布: 2500/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )
    bundle.ocr.register("storage_modal", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("go_get_modal", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle.ocr.register("go_get_modal", "go_get_btn", [OcrLine("前往", 0.99)])
    # Step 3 居中后出现白色引导手 -> 在 in_go_get_context=True 下必须豁免，绝不触发 FORCED_TUTORIAL_GUIDE
    bundle.ocr.register("centered_white_hand", "tutorial_guide", [OcrLine("白色引导手指 点击这里", 0.98)])
    # 结算层艺术字误识，底部含「点击空白区域关闭」
    bundle.ocr.register("settlement_overlay", "modal_header", [OcrLine("恭喜获2", 0.70)])
    bundle.ocr.register("settlement_overlay", "modal_footer", [OcrLine("点击空白区域关闭", 0.97)])
    # 退回基地干净 HUD 零点击复采：木材 1000 -> 3800 (+2800)，塑料 2000 -> 3200 (+1200)
    bundle.ocr.register(
        "hud_after_return",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3200/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 2500/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )

    projection = project_scheduling_config({}, module_registry=ModuleRegistry())
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-sub-1", sink=sink)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config={},
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )
    from tests.helpers.autonomous_stubs import DemandSeedModule

    seed_mod = DemandSeedModule()
    ledger = SharedResourceLedger(
        registry=ModuleRegistry([seed_mod]),
        projection=projection,
        desired_config={},
        degradation=safety.degradation,
    )
    seed_mod.seed(ledger, {"木材": 300}, hold_reservation=True)
    ctx.ledger = ledger
    ensure_basic_material_statuses(ctx)
    assert get_basic_material_statuses(ctx)["木材"].owned == 1000

    t0 = bundle.clock.monotonic()
    exec_res = await run_gather_subscene(
        ctx,
        SALVAGE_NAV_SPEC,
        verify_entry=lambda _c, frame: frame.frame_id.startswith("entry_"),
        poll_evaluator=lambda _c, frame, _n: GatherPollDecision(
            should_stop=(frame.frame_id == "poll_1_full"),
            stop_reason="full",
        ),
        exit_settle_s=0.0,
    )

    # 验证运行结论与零点击真实差额回写
    assert exec_res.run.entered is True
    assert exec_res.run.auto_enabled is True
    assert exec_res.auto_outcome is not None
    assert exec_res.auto_outcome.clicked is False  # MAD >= 3.0 记忆态禁止盲点反关停！
    assert exec_res.run.stop_reason == "full"
    assert exec_res.run.polls_executed == 1
    assert exec_res.settlement_dismissed is True
    assert exec_res.real_gained == {"木材": 2800, "塑料": 1200}
    cur_statuses = get_basic_material_statuses(ctx)
    assert cur_statuses["木材"].owned == 3800
    assert cur_statuses["木材"].is_full is True
    assert ctx.ledger.stock["木材"] == 3800
    assert ctx.ledger.stock["木材"] - ctx.ledger.gap_plan.total_reserved.get("木材", 0) == 3500  # 3800 - 300 reserved
    assert ctx.get_output("island.gather:_gained_materials")["木材"] == 2800

    # 虚拟时钟推进约 0.25s (双帧齿轮) + 60.0s (一次低频轮询)，零真实等待
    assert (bundle.clock.monotonic() - t0) == pytest.approx(60.25, abs=0.2)

    # 验证点击序列：4 步导航 -> 无自动点击 -> 左下红返回 (65, 1515) -> 结算层安全空白 (560, 1545)
    coords = [(round(c.x, 1), round(c.y, 1)) for c in bundle.raw_input.clicks]
    assert coords == [
        RESOURCE_STORAGE_OPEN_PT,
        SALVAGE_NAV_SPEC.storage_get_pt,
        GO_GET_FIRST_ROW_PT,
        CENTERED_FACILITY_PT,
        SALVAGE_NAV_SPEC.facility_action_pt,
        GATHER_SUBSCENE_RED_BACK_PT,
        GATHER_SETTLEMENT_DISMISS_PT,
    ]
    assert GATHER_AUTO_TOGGLE_PT not in coords
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
    assert tuple(cur_statuses.keys()) == LIVE_BASIC_MATERIAL_ORDER


@pytest.mark.asyncio
async def test_subscene_static_gear_single_click_enable_max_dwell_300s_and_50ms_interrupt(
    tmp_path,
) -> None:
    """MAD<3.0 仅单次点击开启自动并复测；每 60s 截帧直至 300s 上限正常撤回；等待期间 50ms 级响应人工中断。"""
    from backend.engine.core import CycleContext, ModuleRegistry
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.gather.materials import ensure_basic_material_statuses
    from backend.engine.modules.island.gather.subscene import (
        FISHING_NAV_SPEC,
        GATHER_AUTO_TOGGLE_PT,
        GatherPollDecision,
        run_gather_subscene,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.ports import OperationInterruptedError

    store_db = StateStore(tmp_path / "subscene_dwell.db")
    acc = store_db.create_account(
        nickname="驻留与中断测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="subscene-dwell-62",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store_db)
    account_id = int(acc["id"])
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_storage = _make_blank_frame((52, 48, 72))
    f_go_get = _make_blank_frame((56, 54, 78))
    f_centered = _make_clean_hud_frame(tpl_store)
    f_static_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=50)
    f_static_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=50)  # MAD = 0 < 3.0
    f_spin_1 = _make_subscene_frame_with_gear(tpl_store, gear_value=50)
    f_spin_2 = _make_subscene_frame_with_gear(tpl_store, gear_value=120)   # MAD = 70 >= 3.0
    f_poll = _make_subscene_frame_with_gear(tpl_store, gear_value=90)

    # --- 子场景 A：MAD < 3.0 单次点击开启 + 60s 低频轮询 5 次达 300s 驻留上限正常撤回 ---
    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage_modal", f_storage),
            ("go_get_modal", f_go_get),
            ("centered", f_centered),
            ("entry_static_1", f_static_1),
            ("entry_static_2", f_static_2),
            ("recheck_spin_1", f_spin_1),
            ("recheck_spin_2", f_spin_2),
            ("poll_1", f_poll),
            ("poll_2", f_poll),
            ("poll_3", f_poll),
            ("poll_4", f_poll),
            ("poll_5", f_poll),
            ("hud_after_back", f_hud),
            ("hud_after_gate", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [OcrLine("鱼: 100/500", 0.99)],
    )
    bundle.ocr.register("storage_modal", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("go_get_modal", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle.ocr.register("hud_after_back", "basic_materials_bar", [OcrLine("鱼: 260/500", 0.99)])
    bundle.ocr.register("hud_after_gate", "basic_materials_bar", [OcrLine("鱼: 260/500", 0.99)])

    projection = project_scheduling_config({}, module_registry=ModuleRegistry())
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-dwell-1", sink=sink)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config={},
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )
    ensure_basic_material_statuses(ctx)

    t0 = bundle.clock.monotonic()
    res = await run_gather_subscene(
        ctx,
        FISHING_NAV_SPEC,
        verify_entry=lambda _c, f: f.frame_id == "entry_static_1",
        poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=False),
        exit_settle_s=0.0,
    )
    assert res.run.stop_reason == "max_dwell_reached"
    assert res.run.polls_executed == 5
    assert res.auto_outcome is not None and res.auto_outcome.clicked is True
    assert res.real_gained == {"鱼": 160}
    # 精确仅点击一次自动按钮
    auto_clicks = [
        c for c in bundle.raw_input.clicks
        if (round(c.x, 1), round(c.y, 1)) == GATHER_AUTO_TOGGLE_PT
    ]
    assert len(auto_clicks) == 1
    # 0.25s 初测 + 0.25s 复测 + 300.0s 驻留 = 300.5s
    assert (bundle.clock.monotonic() - t0) == pytest.approx(300.5, abs=0.2)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # --- 子场景 B：60s 等待期间注入人工键鼠事件 -> 50ms 切片内立即抛 OperationInterruptedError ---
    bundle_int = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage_modal", f_storage),
            ("go_get_modal", f_go_get),
            ("centered", f_centered),
            ("entry_spin_1", f_spin_1),
            ("entry_spin_2", f_spin_2),
            ("poll_never_reached", f_poll),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle_int.ocr.register("hud_init", "basic_materials_bar", [OcrLine("鱼: 100/500", 0.99)])
    bundle_int.ocr.register("storage_modal", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle_int.ocr.register("go_get_modal", "go_get_modal_title", [OcrLine("获取途径", 0.99)])

    safety_int = SafetyRuntime(
        ports=bundle_int.ports, account_id=account_id, epoch="ep-int-1", sink=sink
    )
    ctx_int = CycleContext(
        account_id=account_id,
        epoch=safety_int.epoch,
        day_key=format_shanghai_day(bundle_int.clock.now_ms()),
        desired_config={},
        projection=projection,
        sink=sink,
        ports=bundle_int.ports,
        safety=safety_int,
        post_click_settle_s=0.0,
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )
    ensure_basic_material_statuses(ctx_int)

    # 进入 60s 轮询睡眠 0.15s 后（即总时钟约 0.40s）触发人工键鼠中断
    injected = {"done": False}

    def _inject_human_input(clk) -> None:
        if not injected["done"] and clk.monotonic() >= 0.40:
            injected["done"] = True
            bundle_int.activity_monitor.trigger_interrupt("human_input", detail="mouse moved")

    bundle_int.clock.set_slice_hook(_inject_human_input)

    with pytest.raises(OperationInterruptedError) as int_exc:
        await run_gather_subscene(
            ctx_int,
            FISHING_NAV_SPEC,
            verify_entry=lambda _c, f: f.frame_id == "entry_spin_1",
            poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=False),
            exit_settle_s=0.0,
        )
    assert int_exc.value.signal_kind == "human_input"
    # 50ms 切片精度内立即中断，绝不卡死整分钟！
    assert bundle_int.clock.monotonic() <= 0.50


@pytest.mark.asyncio
async def test_subscene_fault_isolation_degradation_vs_full_shortcut_vs_circuit_breaker(
    tmp_path,
) -> None:
    """验证标准故障边界：导航丢失/无内置自动退回干净 HUD 局部降级；钓鱼进场即满仓不误降级；返基地门禁失败穿透全局安全熔断。"""
    from backend.engine.core import (
        BaseGameplayModule,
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
    from backend.engine.modules.island.gather.subscene import (
        FISHING_NAV_SPEC,
        SALVAGE_NAV_SPEC,
        GatherPollDecision,
        run_gather_subscene,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore

    store_db = StateStore(tmp_path / "subscene_faults.db")
    acc = store_db.create_account(
        nickname="故障隔离测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="subscene-faults-62",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store_db)
    account_id = int(acc["id"])
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_blank_frame((52, 48, 72))
    f_static = _make_subscene_frame_with_gear(tpl_store, gear_value=50)

    async def _run_guarded_scheduler(reg: ModuleRegistry, bundle_obj, safety_obj):
        proj = project_scheduling_config({}, module_registry=reg)
        ledger = SharedResourceLedger(
            registry=reg, projection=proj, desired_config={}, degradation=safety_obj.degradation
        )
        sched = TaskScheduler(registry=reg, ledger=ledger)
        ctx = CycleContext.for_snapshot(
            account_id=account_id,
            epoch=safety_obj.epoch,
            desired_config={},
            projection=proj,
            sink=sink,
            ports=bundle_obj.ports,
            safety=safety_obj,
            degradation=safety_obj.degradation,
            registered_module_ids=reg.module_ids,
        )
        ctx.ledger = ledger
        ctx.post_click_settle_s = 0.0

        async def _round(_attempt: int) -> CycleContext:
            await sched.hydrate(ctx)
            await sched.drain_until_quiescent(ctx)
            return ctx

        return await safety_obj.run_guarded_cycle(_round, desired_config={})

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    # --- 用例 1：导航中途丢失锚点但成功退回干净 HUD -> 单任务局部降级，同轮后续模块正常执行 ---
    peer_ran = {"called": False}

    async def _degrading_salvage_exec(ctx: Any) -> TaskExecutionOutcome:
        await run_gather_subscene(
            ctx,
            SALVAGE_NAV_SPEC,
            verify_entry=lambda _c, _f: True,
            poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=True, stop_reason="full"),
            exit_settle_s=0.0,
        )
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _DegradingSalvageMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.salvage",
            capability_id="island.gather",
            domain="island",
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
                execute_fn=_degrading_salvage_exec,
            ),
        )

    async def _healthy_peer_exec(_ctx: Any) -> TaskExecutionOutcome:
        peer_ran["called"] = True
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _HealthyPeerMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.fishing",
            capability_id="island.gather",
            domain="island",
            target_card="资源",
            priority=20,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.fishing:collect",
                    display_name="钓鱼主动补采",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_healthy_peer_exec,
            ),
        )

    bundle1 = build_offline_platform_ports(
        frames=[
            ("hud_gate_start", f_hud),
            ("hud_entry_salvage", f_hud),
            ("missing_storage_title", f_blank),
            ("recovered_clean_hud", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    reg1 = ModuleRegistry([_DegradingSalvageMod(), _HealthyPeerMod()])
    safety1 = SafetyRuntime(ports=bundle1.ports, account_id=account_id, epoch="ep-deg-1", sink=sink)
    out1 = await _run_guarded_scheduler(reg1, bundle1, safety1)
    assert out1.status == "completed"
    assert safety1.degradation.is_task_degraded("island.gather.salvage:collect") is True
    assert safety1.degradation.is_task_degraded("island.gather.fishing:collect") is False
    assert peer_ran["called"] is True

    # --- 用例 2：单次点击自动复测仍 MAD<3.0，但命中 post_retry_full_check（如钓鱼常驻甩杆）-> 正常满仓不降级 ---
    async def _fishing_instant_full_exec(ctx: Any) -> TaskExecutionOutcome:
        res = await run_gather_subscene(
            ctx,
            FISHING_NAV_SPEC,
            verify_entry=lambda _c, f: f.frame_id == "fish_entry_1",
            poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=False),
            post_retry_full_check=lambda _c, _f: "full",
            exit_settle_s=0.0,
        )
        ctx.set_module_output("fish_res", res)
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _FishingInstantFullMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.fishing",
            capability_id="island.gather",
            domain="island",
            target_card="资源",
            priority=20,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.fishing:collect",
                    display_name="钓鱼主动补采",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_fishing_instant_full_exec,
            ),
        )

    bundle2 = build_offline_platform_ports(
        frames=[
            ("hud_start", f_hud),
            ("hud_entry_fish", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("fish_entry_1", f_static),
            ("fish_entry_2", f_static),
            ("fish_recheck_1", f_static),
            ("fish_recheck_2", f_static),
            ("hud_after_back", f_hud),
            ("hud_after_gate", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle2.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle2.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    reg2 = ModuleRegistry([_FishingInstantFullMod()])
    safety2 = SafetyRuntime(ports=bundle2.ports, account_id=account_id, epoch="ep-fish-full", sink=sink)
    out2 = await _run_guarded_scheduler(reg2, bundle2, safety2)
    assert out2.status == "completed"
    assert safety2.degradation.is_task_degraded("island.gather.fishing:collect") is False
    fish_res = out2.result.get_module_output("fish_res")
    assert fish_res.run.stop_reason == "full"
    assert fish_res.run.polls_executed == 0

    # --- 用例 3：无内置自动（复测 MAD<3.0 且无满仓信号），退回干净 HUD -> 仅单任务局部降级 ---
    async def _no_auto_exec(ctx: Any) -> TaskExecutionOutcome:
        await run_gather_subscene(
            ctx,
            SALVAGE_NAV_SPEC,
            verify_entry=lambda _c, f: f.frame_id == "entry_1",
            poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=False),
            exit_settle_s=0.0,
        )
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _NoAutoUnlockMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.gather.salvage",
            capability_id="island.gather",
            domain="island",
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
                execute_fn=_no_auto_exec,
            ),
        )

    bundle3 = build_offline_platform_ports(
        frames=[
            ("hud_start", f_hud),
            ("hud_entry_noauto", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck_1", f_static),
            ("recheck_2", f_static),
            ("hud_back", f_hud),
            ("hud_gate", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle3.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle3.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    reg3 = ModuleRegistry([_NoAutoUnlockMod()])
    safety3 = SafetyRuntime(ports=bundle3.ports, account_id=account_id, epoch="ep-no-auto", sink=sink)
    out3 = await _run_guarded_scheduler(reg3, bundle3, safety3)
    assert out3.status == "completed"
    assert safety3.degradation.is_task_degraded("island.gather.salvage:collect") is True

    # --- 用例 4：无法退回干净 HUD（遇到未知模态框）-> 原样穿透 CircuitBreakerTrippedError 全局安全熔断 ---
    bundle4 = build_offline_platform_ports(
        frames=[
            ("hud_start", f_hud),
            ("missing_storage", f_blank),
            ("unknown_blocking_1", f_blank),
            ("unknown_blocking_2", f_blank),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    reg4 = ModuleRegistry([_DegradingSalvageMod()])
    proj4 = project_scheduling_config({}, module_registry=reg4)
    safety4 = SafetyRuntime(ports=bundle4.ports, account_id=account_id, epoch="ep-cb-1", sink=sink)
    out4 = await _run_guarded_scheduler(reg4, bundle4, safety4)
    assert out4.status == "circuit_breaker"
    assert out4.breaker is not None
    # 直接验证单步 TaskScheduler.drain_until_quiescent 原样穿透 CircuitBreakerTrippedError
    bundle5 = build_offline_platform_ports(
        frames=[
            ("missing_storage", f_blank),
            ("unknown_blocking_1", f_blank),
            ("unknown_blocking_2", f_blank),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    safety5 = SafetyRuntime(ports=bundle5.ports, account_id=account_id, epoch="ep-cb-2", sink=sink)
    ledger5 = SharedResourceLedger(
        registry=reg4, projection=proj4, desired_config={}, degradation=safety5.degradation
    )
    sched5 = TaskScheduler(registry=reg4, ledger=ledger5)
    ctx5 = CycleContext(
        account_id=account_id,
        epoch=safety5.epoch,
        day_key="2025-12-13",
        desired_config={},
        projection=proj4,
        sink=sink,
        ports=bundle5.ports,
        safety=safety5,
        post_click_settle_s=0.0,
    )
    ctx5.ledger = ledger5
    await sched5.hydrate(ctx5)
    with pytest.raises(CircuitBreakerTrippedError):
        await sched5.drain_until_quiescent(ctx5)

    # --- 用例 5：第 0 秒满仓短路秒退（零齿轮采样、零自动点击、零 60s 轮询）与退出门禁失败穿透熔断 ---
    bundle6 = build_offline_platform_ports(
        frames=[
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_instant_full", f_static),
            ("unknown_after_exit_1", f_blank),
            ("unknown_after_exit_2", f_blank),
            ("unknown_after_exit_3", f_blank),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle6.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle6.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    safety6 = SafetyRuntime(ports=bundle6.ports, account_id=account_id, epoch="ep-exit-cb", sink=sink)
    ctx6 = CycleContext(
        account_id=account_id,
        epoch=safety6.epoch,
        day_key="2025-12-13",
        desired_config={},
        projection=proj4,
        sink=sink,
        ports=bundle6.ports,
        safety=safety6,
        post_click_settle_s=0.0,
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
    )
    t_before = bundle6.clock.monotonic()
    with pytest.raises(CircuitBreakerTrippedError):
        await run_gather_subscene(
            ctx6,
            SALVAGE_NAV_SPEC,
            verify_entry=lambda _c, f: f.frame_id == "entry_instant_full",
            initial_full_check=lambda _c, _f: "full",
            poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=False),
            exit_settle_s=0.0,
        )
    # 满仓短路绝不进入 60s 轮询，仅发生门禁防抖短时推进
    assert (bundle6.clock.monotonic() - t_before) < 5.0


def test_active_gather_three_modules_share_unified_contract_and_defaults(tmp_path) -> None:
    """拾荒/钓鱼/潜水三主动补采模块共享统一基类契约：默认 exit_settle_s、英文跳过码与一致的卡片 kvList/headerStats 结构。"""
    from backend.engine.core import CycleContext, ModuleRegistry
    from backend.engine.modules.island.gather import (
        IslandDivingModule,
        IslandFishingModule,
        IslandSalvageModule,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore

    store_db = StateStore(tmp_path / "unified_gather_contract.db")
    acc = store_db.create_account(
        nickname="三采集统一契约号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="gather-unified-contract",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store_db)
    mods = [IslandSalvageModule(), IslandFishingModule(), IslandDivingModule()]

    # 1. 三模块默认 exit_settle_s 一致，且共享统一 execute_task 入口
    assert len({m.exit_settle_s for m in mods}) == 1
    assert mods[0].exit_settle_s == pytest.approx(0.5)

    # 2. 关闭开关时三模块均返回统一英文跳过码 switch_disabled，且 build_card 输出一致的 kvList 键集
    from backend.engine.core import EligibilityView, TaskEligibilityStatus

    reg = ModuleRegistry(mods)
    cfg = {"gather": {"salvage": False, "fishing": False, "diving": False}}
    ctx = CycleContext(
        account_id=int(acc["id"]),
        epoch="ep-unified-1",
        day_key="2025-12-13",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=sink,
    )
    elig_view = EligibilityView.from_context(ctx)
    for mod, scene in zip(mods, ("拾荒", "钓鱼", "潜水")):
        unit = mod.task_units()[0]
        elig = unit.evaluate_eligibility(elig_view)
        assert elig.status is TaskEligibilityStatus.DISABLED
        assert elig.reason == "switch_disabled"
        ctx.skipped_modules[mod.descriptor.module_id] = elig.reason
        card = mod.build_card(ctx)
        assert card is not None
        kv_labels = [k["label"] for k in card.kv_list]
        assert kv_labels == ["库存上限基准", "淡水优先补仓水位", "本轮主动补采场景", f"{scene}补采"]
        header_labels = [h["label"] for h in card.header_stats]
        assert header_labels == ["战力", "金币", "钻石", "收集器", scene]
        assert card.latest is not None
        assert "switch_disabled" in card.latest["title"]
        assert "开关未开启" in card.latest["desc"]
