"""Issue #54 实机视觉感知与交互偏差修复 TDD 回归测试（纯合成确定性离线帧，零真机隐私截图）。

覆盖 5 大公共接缝：
1. WindowGeometry 未截帧（w_px=0, h_px=0）防零像素坐标塌缩 + MacOSInputDriver.mouse_down 按压前短 settle；
2. island.basic 顶栏无汉字纯数字坐标分区解析（等级/居民/金币/钻石）+ 卡片与角色卡回填展示（零点击顶栏）；
3. island.gather 实机 7 行固定顺序 + 下方红条满仓检测 + 每会话首次安全打开「资源储量」缓存上限与 VerifiedAnchorProof 关闭 + 底部「一键补满」付费硬黑名单防护；
4. island.farm 实机收割/种植提示语、真实镰刀中心 (480, 1440) 双路径 Z 字全覆盖收割、左上角农作物栏、选种厂种子单一真值源与退出先验 clean_hud + 上方安全空白 (447, 320)；
5. island.factory 默认左侧 `<` 箭头安全闭环、首击收气泡自动补点与备选入口、三处 ROI 修正、全量绿格详情卡建账、11+ 级按需上滑第 3 行与同面板去绿底 6 槽自匹配。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backend.vision.calibration import REF_SIDEBAR_W, REF_TITLE_H, REF_WIN_H, REF_WIN_W
from backend.vision.macos.input_driver import MacOSInputDriver
from backend.vision.ports import WindowGeometry
from backend.vision.testing import VirtualClock


def test_window_geometry_prevents_zero_pixel_collapse_before_first_capture() -> None:
    """locate_window() 首次截帧前 w_px=0, h_px=0 时，canvas_roi_px 与 ref_px_to_screen_pt 必须按 w_pt*scale_x / h_pt*scale_y 零塌缩兜底。"""
    collapsed_unmeasured = WindowGeometry(
        window_id=501,
        pid=9901,
        owner="WeChat",
        title="疯狂水世界",
        x_pt=120.0,
        y_pt=80.0,
        w_pt=447.0,
        h_pt=837.0,
        w_px=0,
        h_px=0,
        sidebar_expanded=False,
    )
    assert collapsed_unmeasured.canvas_roi_px() == (0, REF_TITLE_H, REF_WIN_W, REF_WIN_H)
    # 画布中心 (447, 881) -> (120 + 223.5, 80 + 440.5) = (343.5, 520.5)，绝不塌缩到左上角 (120, 80)
    assert collapsed_unmeasured.ref_px_to_screen_pt(447.0, 881.0) == pytest.approx((343.5, 520.5))
    # 镰刀中心 (447, 1440) -> (120 + 223.5, 80 + 720.0) = (343.5, 800.0)
    assert collapsed_unmeasured.ref_px_to_screen_pt(447.0, 1440.0) == pytest.approx((343.5, 800.0))

    expanded_unmeasured = WindowGeometry(
        window_id=502,
        pid=9901,
        owner="WeChat",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=861.0,
        h_pt=837.0,
        w_px=0,
        h_px=0,
        sidebar_expanded=False,  # 即便未标 sidebar_expanded，宽比自动识别右侧 9:16 画布
    )
    assert expanded_unmeasured.canvas_roi_px() == (
        REF_SIDEBAR_W,
        REF_TITLE_H,
        REF_WIN_W + REF_SIDEBAR_W,
        REF_WIN_H,
    )
    assert expanded_unmeasured.ref_px_to_screen_pt(447.0, 881.0) == pytest.approx((737.5, 490.5))


def test_macos_input_driver_mouse_down_settles_between_move_and_press() -> None:
    """MacOSInputDriver.mouse_down 在 MouseMoved 与 LeftMouseDown 之间必须等待 click_settle_s，防止 macOS 吞掉拖拽首帧按压。"""
    events_with_time: list[tuple[int, float, tuple[float, float]]] = []
    clock = VirtualClock(start_monotonic_s=1.0)

    fake_quartz = SimpleNamespace(
        kCGHIDEventTap=0,
        kCGMouseButtonLeft=0,
        kCGEventLeftMouseDown=1,
        kCGEventLeftMouseUp=2,
        kCGEventMouseMoved=5,
        kCGEventLeftMouseDragged=6,
        kCGEventSourceUserData=42,
        CGMainDisplayID=lambda: 1,
        CGPointMake=lambda x, y: (float(x), float(y)),
        CGEventCreateMouseEvent=lambda _src, ev_type, pt, _btn: {"type": ev_type, "pt": pt},
        CGEventSetIntegerValueField=lambda ev, k, v: ev.__setitem__(k, v),
        CGEventPost=lambda _tap, ev: events_with_time.append((ev["type"], clock.monotonic(), ev["pt"])),
    )

    geom = WindowGeometry(
        window_id=503,
        pid=9902,
        owner="WeChat",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=60.0,
        w_pt=447.0,
        h_pt=837.0,
        w_px=0,
        h_px=0,
    )
    driver = MacOSInputDriver(
        geometry_provider=lambda: geom,
        clock=clock,
        frameworks={"Quartz": fake_quartz},
        click_settle_s=0.02,
    )
    driver.mouse_down(447.0, 1440.0)

    assert len(events_with_time) == 2
    move_ev, down_ev = events_with_time
    assert move_ev[0] == fake_quartz.kCGEventMouseMoved
    assert down_ev[0] == fake_quartz.kCGEventLeftMouseDown
    assert move_ev[2] == pytest.approx((323.5, 780.0))
    assert down_ev[2] == pytest.approx((323.5, 780.0))
    assert (down_ev[1] - move_ev[1]) == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# Slice 2: 顶栏无汉字坐标分区解析 + 居民展示 & 7 行基础原料红条 + 资源储量弹窗缓存
# ---------------------------------------------------------------------------


def _paste_ui_anchor(frame, store, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1, y1 = cx - tw // 2, cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_synthetic_frame(store) -> "np.ndarray":
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (175, 140, 88), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_ui_anchor(frame, store, name)
    return frame


def _make_modal_synthetic_frame() -> "np.ndarray":
    return np.full((REF_WIN_H, REF_WIN_W, 3), (52, 48, 72), dtype=np.uint8)


def test_top_bar_spatial_bbox_parsing_residents_and_card_backfill(tmp_path) -> None:
    """island.basic 保持既有中文关键词 100% 兼容，同时支持实机无汉字顶栏按 bbox 分区识别等级/居民/金币/钻石并回填卡片与角色卡。"""
    from backend.engine.core import CardAssembler, CycleContext, ModuleRegistry
    from backend.engine.modules.island.basic import IslandBasicModule, parse_top_bar_lines
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.ports import OcrLine

    # 1. 原有中文关键词格式 100% 兼容
    legacy_obs = parse_top_bar_lines(
        [
            OcrLine("LV.33", 0.99),
            OcrLine("战力: 256.4万", 0.99),
            OcrLine("金币: 88.5万", 0.99),
            OcrLine("钻石: 12050", 0.99),
        ]
    )
    assert legacy_obs.level == 33
    assert legacy_obs.power_text == "256.4万"
    assert legacy_obs.gold_text == "88.5万"
    assert legacy_obs.diamond_text == "12050"
    assert legacy_obs.residents_text == ""

    # 2. 实机无汉字顶栏（相对 TOP_BAR_ROI=(0,88,894,235) 的局部 bbox）
    live_obs = parse_top_bar_lines(
        [
            OcrLine("25", 0.55, bbox=(140, 18, 186, 52)),
            OcrLine("217/240", 0.99, bbox=(412, 25, 504, 50)),
            OcrLine("22.26万", 0.99, bbox=(186, 93, 280, 121)),
            OcrLine("33255", 0.99, bbox=(352, 93, 428, 121)),
        ]
    )
    assert live_obs.level == 25
    assert live_obs.residents_text == "217/240"
    assert live_obs.gold_text == "22.26万"
    assert live_obs.diamond_text == "33255"
    assert live_obs.power_text == ""

    # 3. 卡片与角色卡回填展示（含居民 217/240，不伪造战力）
    store = StateStore(tmp_path / "top_bar_live.db")
    acc = store.create_account(
        nickname="实机顶栏测试号",
        channel="wechat",
        server_name="S25",
        server_no="25",
        account_code="live-tb",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store)
    reg = ModuleRegistry([IslandBasicModule()])
    proj = project_scheduling_config({}, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-tb",
        desired_config={},
        projection=proj,
        sink=sink,
        now_ms=1_765_600_000_000,
        registered_module_ids=reg.module_ids,
    )
    from backend.engine.core import FactScope, FactStore
    from backend.engine.core.fact_store import FACT_HUD_TOP_BAR

    ctx.fact_store = FactStore()
    ctx.fact_store.set_fact(
        FACT_HUD_TOP_BAR,
        live_obs,
        scope=FactScope.WAVE,
        producer_task_id="test.seed",
        observed_at_ms=ctx.now_ms(),
        day_key=ctx.day_key,
    )
    assembler = CardAssembler(reg)
    cards = assembler.assemble_cards(ctx)
    login_card = cards["登录与连接"]["layout"]
    header_by_label = {item["label"]: item["value"] for item in login_card["headerStats"]}
    kv_by_label = {item["label"]: item["value"] for item in login_card["kvList"]}
    assert login_card["headerStats"][0]["label"] == "运行状态"
    assert header_by_label["居民"] == "217/240"
    assert "25" in str(header_by_label.get("等级", kv_by_label.get("角色等级", "")))
    assert "22.26万" in str(header_by_label.get("金币", kv_by_label.get("金币", "")))
    assert "33255" in str(header_by_label.get("钻石", kv_by_label.get("钻石", "")))

    role_card = assembler.build_role_card(ctx, account_row=acc)
    assert role_card["level"] == 25
    assert role_card["goldText"] == "22.26万"
    assert role_card["diamondText"] == "33255"
    assert role_card["powerText"] == "--"


@pytest.mark.asyncio
async def test_basic_materials_7_row_order_red_bar_full_session_storage_modal_cache_and_fill_all_forbidden(
    tmp_path,
) -> None:
    """island.gather 按实机 7 行固定顺序映射纯数字 + 红条判满 + 首轮安全打开「资源储量」缓存上限并关闭 ×，且底部「一键补满」受付费硬黑名单零豁免拦截。"""

    from backend.engine.core import (
        CycleContext,
        ModuleRegistry,
        SharedResourceLedger,
        TaskScheduler,
    )
    from backend.engine.modules.island.gather import (
        RAW_MATERIAL_BAR_ROI,
        IslandDivingModule,
        IslandFishingModule,
        IslandSalvageModule,
        parse_basic_material_bar,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.calibration import DIRECT_PAID_FORBIDDEN_ZONES
    from backend.vision.ports import ForbiddenClickError, OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()

    # 1. 「资源储量」底部「一键补满」按钮区域 (747, 1425) 必须属于绝对不可豁免的付费硬黑名单
    assert "resource_storage_fill_all" in DIRECT_PAID_FORBIDDEN_ZONES
    assert tpl_store.calibration.check_forbidden_click(
        747.0, 1425.0, exempt_zones=("right_shop_and_packs_col", "resource_storage_fill_all")
    ) == "resource_storage_fill_all"

    # 2. 合成主界面帧：第 1 行(鱼)与第 3 行(木材)数字下方画满仓红条 (R>170, R-G>50, R-B>50)，其余画未满白条
    hud_frame = _make_clean_hud_synthetic_frame(tpl_store)
    rx1, ry1, _rx2, _ry2 = RAW_MATERIAL_BAR_ROI
    pure_digit_lines = [
        OcrLine("3800", 0.99, bbox=(14, 8, 60, 26)),     # 0: 鱼 (红条满仓)
        OcrLine("2778", 0.99, bbox=(14, 48, 62, 66)),    # 1: 塑料 (2778/3800 = 73.1% < 80%)
        OcrLine("3800", 0.99, bbox=(14, 88, 62, 106)),   # 2: 木材 (红条满仓)
        OcrLine("3300", 0.99, bbox=(14, 128, 62, 145)),  # 3: 碎布 (3300/3800 = 86.8% >= 80%)
        OcrLine("3450", 0.99, bbox=(14, 167, 62, 188)),  # 4: 废金属 (>= 80%)
        OcrLine("3500", 0.99, bbox=(14, 205, 62, 225)),  # 5: 玻璃 (>= 80%)
        OcrLine("3600", 0.99, bbox=(14, 247, 62, 263)),  # 6: 海藻 (>= 80%)
    ]
    for idx, line in enumerate(pure_digit_lines):
        by2 = line.bbox[3]
        bar_color_bgr = (35, 40, 225) if idx in (0, 2) else (235, 235, 235)
        hud_frame[ry1 + by2 + 2 : ry1 + by2 + 6, rx1 : rx1 + 72] = bar_color_bgr

    parsed_direct = parse_basic_material_bar(pure_digit_lines, frame_bgr=hud_frame)
    assert list(parsed_direct.keys())[:7] == ["鱼", "塑料", "木材", "碎布", "废金属", "玻璃", "海藻"]
    assert parsed_direct["鱼"].owned == 3800 and parsed_direct["鱼"].is_full is True
    assert parsed_direct["塑料"].owned == 2778 and parsed_direct["塑料"].is_full is False
    assert parsed_direct["木材"].owned == 3800 and parsed_direct["木材"].is_full is True
    assert parsed_direct["碎布"].owned == 2273 if False else parsed_direct["碎布"].owned == 3300

    # 3. 会话首轮打开「资源储量」弹窗读 3800 上限并缓存，关闭右上角 × (805, 298)；次轮零点击复用缓存！
    storage_modal = _make_modal_synthetic_frame()
    ui_state = {"modal": False}

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        if ui_state["modal"]:
            return type(base)(
                frame_bgr=storage_modal,
                timestamp_s=base.timestamp_s,
                frame_id="resource_storage_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click
    orig_verified = bundle.raw_input.record_verified_click

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            ui_state["modal"] = True

    def _track_verified(x: float, y: float, *, proof, label: str = "") -> None:
        orig_verified(x, y, proof=proof, label=label)
        if "close_resource_storage" in label:
            ui_state["modal"] = False

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]
    bundle.raw_input.record_verified_click = _track_verified  # type: ignore[method-assign]

    # 故意验证尝试直接点击「一键补满」会被硬黑名单拦截
    with pytest.raises(ForbiddenClickError) as exc_info:
        bundle.humanized_input.click(747.0, 1425.0, label="attempt_fill_all")
    assert exc_info.value.zone_name == "resource_storage_fill_all"

    def _ocr_resolver(_roi_bgr, _fid, roi_name, _bbox):
        if roi_name == "basic_materials_bar":
            return list(pure_digit_lines)
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "resource_storage_list":
            return [
                OcrLine("鱼", 0.99, bbox=(22, 19, 50, 47)),
                OcrLine("3800/3800", 0.99, bbox=(434, 19, 600, 47)),
                OcrLine("+400/小时", 0.95, bbox=(434, 77, 598, 111)),
                OcrLine("塑料", 0.99, bbox=(22, 159, 84, 191)),
                OcrLine("2778/3800", 0.99, bbox=(432, 159, 600, 187)),
                OcrLine("木材", 0.99, bbox=(22, 299, 82, 331)),
                OcrLine("3800/3800", 0.99, bbox=(434, 299, 600, 327)),
                OcrLine("碎布", 0.99, bbox=(22, 439, 82, 471)),
                OcrLine("3300/3800", 0.99, bbox=(432, 439, 600, 469)),
                OcrLine("废金属", 0.99, bbox=(22, 579, 114, 611)),
                OcrLine("3450/3800", 0.99, bbox=(434, 579, 600, 607)),
                OcrLine("玻璃", 0.99, bbox=(20, 719, 84, 751)),
                OcrLine("3500/3800", 0.99, bbox=(430, 719, 600, 751)),
                OcrLine("海藻", 0.99, bbox=(22, 859, 84, 891)),
                OcrLine("3600/3800", 0.99, bbox=(430, 859, 600, 891)),
            ]
        return []

    bundle.ocr._resolver = _ocr_resolver

    db = StateStore(tmp_path / "gather_modal_cache.db")
    acc = db.create_account(
        nickname="原料缓存号",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="raw-cache",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(db)
    account_id = int(acc["id"])
    reg = ModuleRegistry(
        [
            IslandSalvageModule(exit_settle_s=0.01),
            IslandFishingModule(exit_settle_s=0.01),
            IslandDivingModule(exit_settle_s=0.01),
        ]
    )
    # 拾荒/潜水关闭（避免进场），钓鱼开启且满仓（3800/3800）以触发首轮共享水位探测与上限缓存
    cfg = {"gather": {"salvage": False, "fishing": True, "diving": False}}
    proj = project_scheduling_config(cfg, module_registry=reg)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-raw-1", sink=sink)

    async def _run_raw_round() -> Any:
        ledger = SharedResourceLedger(
            registry=reg, projection=proj, desired_config=cfg, degradation=safety.degradation
        )
        sched = TaskScheduler(registry=reg, ledger=ledger)
        ctx = CycleContext.for_snapshot(
            account_id=account_id,
            epoch=safety.epoch,
            desired_config=cfg,
            projection=proj,
            sink=sink,
            ports=bundle.ports,
            safety=safety,
            degradation=safety.degradation,
            registered_module_ids=reg.module_ids,
        )
        ctx.ledger = ledger

        async def _body(_attempt: int) -> CycleContext:
            await sched.hydrate(ctx)
            await sched.drain_until_quiescent(ctx)
            return ctx

        return await safety.run_guarded_cycle(_body, desired_config=cfg)

    # 第 1 轮：未缓存 -> 打开「资源储量」读取 cap=3800 -> VerifiedAnchorProof 关闭右上角 × (805, 298)
    from backend.engine.modules.island.gather.materials import get_basic_material_statuses

    out1 = await _run_raw_round()
    assert out1.status == "completed"
    ctx1 = out1.result
    st1 = get_basic_material_statuses(ctx1)
    assert st1["塑料"].cap == 3800
    assert st1["塑料"].owned == 2778
    assert st1["塑料"].ratio == pytest.approx(2778 / 3800)
    by_scene1 = {r.scene: r for r in (ctx1.get_output("island.gather:_scene_runs") or ())}
    assert "拾荒" not in by_scene1
    assert "潜水" not in by_scene1
    assert by_scene1["钓鱼"].entered is False and by_scene1["钓鱼"].skipped_reason == "warehouse_full"

    r1_labels = [c.label for c in bundle.raw_input.clicks]
    assert any("open_resource_storage" in lbl for lbl in r1_labels)
    assert any("close_resource_storage" in lbl for lbl in r1_labels)
    assert ui_state["modal"] is False

    # 第 2 轮（同会话 epoch="ep-raw-1"）：命中上限缓存 -> 零点击完成精确水位计算！
    clicks_before_r2 = len(bundle.raw_input.clicks)
    out2 = await _run_raw_round()
    assert out2.status == "completed"
    ctx2 = out2.result
    assert len(bundle.raw_input.clicks) == clicks_before_r2
    st2 = get_basic_material_statuses(ctx2)
    assert st2["塑料"].cap == 3800
    assert st2["塑料"].ratio == pytest.approx(2778 / 3800)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


# ---------------------------------------------------------------------------
# Slice 3: 农田实机提示语、真镰刀双轮 Z 字收割、左上角作物栏、种子单一真值源与安全空白退出
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_farm_live_prompts_sickle_z_sweep_topleft_crops_seed_ssot_and_safe_blank_exit(
    tmp_path,
) -> None:
    """island.farm 识别实机收割/种植提示语，从 (447,1440) 执行双轮 Z 字收割、读左上角作物栏、以 ctx.stock 为种子唯一真值源，且退出先验 clean_hud 并改点 (447,320)。"""
    import numpy as np

    from backend.engine.core import CycleContext, ModuleRegistry
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island._vision_helpers import RED_BACK_PT
    from backend.engine.modules.island.farm import (
        FARM_SAFE_DISMISS_PT,
        FARM_SICKLE_DRAG_START_PT,
        FARM_TOPLEFT_CROP_BAR_ROI,
        IslandFarmModule,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    assert FARM_SICKLE_DRAG_START_PT == (480.0, 1440.0)
    assert FARM_SAFE_DISMISS_PT == (447.0, 320.0)
    assert FARM_TOPLEFT_CROP_BAR_ROI == (40, 225, 160, 520)

    tpl_store = VisionTemplateStore()
    clean_hud = _make_clean_hud_synthetic_frame(tpl_store)
    # 真机农田面板：非 clean_hud，且底部无 red_back_btn！
    live_farm_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (110, 130, 95), dtype=np.uint8)

    db = StateStore(tmp_path / "farm_live.db")
    acc = db.create_account(
        nickname="实机农田号",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="farm-live",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(db)
    account_id = int(acc["id"])
    await sink.upsert_farm_plots(
        account_id,
        {
            0: {"plotIndex": 0, "crop": "番茄", "plantedAt": 1_765_590_000_000},
            1: {"plotIndex": 1, "crop": "番茄", "plantedAt": 1_765_591_000_000},
            2: {"plotIndex": 2, "crop": "番茄", "plantedAt": 1_765_592_000_000},
        },
        now_ms=1_765_592_000_000,
    )

    # 模拟：打开农田 -> 首轮 Z 字收割后边角仍有残留熟地 -> 第 2 轮 Z 字补扫后游戏自动退回主界面 clean_hud！
    # 阶段 4 再次打开农田补种 -> 只种 2 块（还有 1 块空地未满，仍停在农田面板） -> 点上方安全空白 (447, 320) 关闭！
    state = {"panel": "hud", "sickle_sweeps": 0, "replant_seeds": 2}
    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        if state["panel"] == "farm":
            return type(base)(
                frame_bgr=live_farm_frame,
                timestamp_s=base.timestamp_s,
                frame_id=f"live_farm_sweep_{state['sickle_sweeps']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click
    orig_up = bundle.raw_input.mouse_up
    orig_drag = bundle.ports.input_driver.drag

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if label in ("task:open_farm", "task:farm:open"):
            state["panel"] = "farm"
        elif label in ("task:close_farm", "task:farm:close"):
            state["panel"] = "hud"

    def _track_mouse_up(x: float, y: float) -> None:
        orig_up(x, y)
        if state["panel"] == "farm" and state["sickle_sweeps"] < 2:
            state["sickle_sweeps"] += 1
            if state["sickle_sweeps"] >= 2:
                # 第 2 轮镰刀收割扫完最后一块边角熟地，游戏自动收起面板退回干净主界面！
                state["panel"] = "hud"

    def _track_drag(sx: float, sy: float, ex: float, ey: float, **kwargs) -> None:
        orig_drag(sx, sy, ex, ey, **kwargs)
        if "farm_plant:" in str(kwargs.get("label") or "") and state["replant_seeds"] > 0:
            state["replant_seeds"] -= 1

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]
    bundle.raw_input.mouse_up = _track_mouse_up  # type: ignore[method-assign]
    bundle.ports.input_driver.drag = _track_drag  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr, _fid, roi_name, _bbox):
        if roi_name == "farm_prompt":
            if state["sickle_sweeps"] < 2:
                return [OcrLine("收割:拖动镰刀到选中的农田", 0.99)]
            return [OcrLine("种植:拖动种子到选中的农田", 0.99)]
        if roi_name == "farm_seed_stock" and state["sickle_sweeps"] >= 2:
            return [OcrLine(f"小麦种子: {state['replant_seeds']}", 0.99)]
        if roi_name == "farm_crop_bar":
            return [
                OcrLine("103", 0.99, bbox=(19, 17, 56, 35)),
                OcrLine("240", 0.99, bbox=(18, 56, 56, 74)),
                OcrLine("118", 0.99, bbox=(20, 96, 56, 114)),
                OcrLine("4", 0.99, bbox=(30, 136, 46, 153)),
            ]
        return []

    bundle.ocr._resolver = _ocr_resolver

    cfg = {
        "island": {
            "farm": {
                "enabled": True,
                "harvest": True,
                "plantingEnabled": True,
                "plantMode": "custom",
                "seedFactory": True,
                "cropSettings": [
                    {"itemId": "小麦", "priority": 1, "stock": 150},
                ],
            },
            "factory": {"enabled": False},
        }
    }
    farm_mod = IslandFarmModule()
    reg = ModuleRegistry([farm_mod])
    proj = project_scheduling_config(cfg, module_registry=reg)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-farm-live", sink=sink)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        registered_module_ids=frozenset(reg.module_ids),
    )
    from backend.engine.core import FactScope, FactStore, SharedResourceLedger
    from backend.engine.modules.island.farm import FACT_FARM_PLOTS
    from tests.helpers.autonomous_stubs import run_module_task_unit

    ledger = SharedResourceLedger(
        registry=reg, projection=proj, desired_config=cfg, degradation=safety.degradation
    )
    ctx.ledger = ledger
    ctx.fact_store = FactStore()
    await ctx.hydrate_persisted_state()

    # --- 农田收割：双轮镰刀 Z 字全覆盖收割 + 左上角作物库存 + 已自动回主界面零额外点击退出 ---
    await run_module_task_unit(farm_mod, "island.farm:harvest", ctx)
    assert state["sickle_sweeps"] == 2
    farm_harvest = ctx.fact_store.get_value(FACT_FARM_PLOTS)
    assert farm_harvest is not None and farm_harvest.degraded is False
    assert farm_harvest.harvested_plots == 3
    assert farm_harvest.crop_stock == {"小麦": 103, "玉米": 240, "土豆": 118, "番茄": 4}
    assert ctx.ledger.stock["小麦"] == 103 and ctx.ledger.stock["番茄"] == 4

    # 验证农田居中平移 (260, 1020) 与双轮镰刀按压起点 (480, 1440)，且执行了覆盖左中到右上的多点 Z 字移动
    downs_s1 = [a for a in bundle.raw_input.actions if a.kind == "mouse_down"]
    moves_s1 = [a for a in bundle.raw_input.actions if a.kind == "mouse_move"]
    assert len(downs_s1) == 3
    assert (downs_s1[0].x, downs_s1[0].y) == pytest.approx((260.0, 1020.0))
    assert (downs_s1[1].x, downs_s1[1].y) == pytest.approx((480.0, 1440.0))
    assert (downs_s1[2].x, downs_s1[2].y) == pytest.approx((480.0, 1440.0))
    assert min(m.x for m in moves_s1) <= 120.0
    assert max(m.x for m in moves_s1) >= 600.0
    assert min(m.y for m in moves_s1) <= 760.0
    # 已自动退回 clean_hud -> 绝未点击关闭农田，更绝未盲点左下 RED_BACK_PT
    s1_click_labels = [c.label for c in bundle.raw_input.clicks]
    assert "task:close_farm" not in s1_click_labels
    for c in bundle.raw_input.clicks:
        if c.label != "stage1:equip_reset_back":
            assert (c.x, c.y) != pytest.approx(RED_BACK_PT)

    # --- 阶段 4：选种厂写入 ledger.stock 的精确种子库存为唯一真值源（即使 farm_harvest.seed_stock 有旧脏值 99）---
    dirty_harvest = type(farm_harvest)(
        enabled=True,
        harvested_plots=farm_harvest.harvested_plots,
        empty_plots=farm_harvest.empty_plots,
        crop_stock=farm_harvest.crop_stock,
        seed_stock={"小麦种子": 99},  # 模拟过时角标脏值，必须被 ledger.stock 精确值 2 覆盖！
        growing_crop_yield_from_ledger=farm_harvest.growing_crop_yield_from_ledger,
        degraded=False,
    )
    ctx.fact_store.set_fact(
        FACT_FARM_PLOTS,
        dirty_harvest,
        scope=FactScope.WAVE,
        producer_task_id="island.farm:harvest",
        observed_at_ms=ctx.now_ms(),
        day_key=ctx.day_key,
    )
    ctx.ledger.observe_live_stock("小麦种子", 2)

    await run_module_task_unit(farm_mod, "island.farm:replant", ctx)
    farm_replant = ctx.get_output("island.farm:replant")
    assert farm_replant is not None
    # 3 块空地但选种厂真值只有 2 袋小麦种子 -> 严格只种 2 块！
    assert farm_replant.planted_by_crop == {"小麦": 2}
    assert ctx.ledger.stock["小麦种子"] == 0

    # 未种满最后 1 块空地，面板仍未自动退回 clean_hud -> 点击上方安全空白 (447, 320) 关闭，绝不点 RED_BACK_PT
    close_clicks = [c for c in bundle.raw_input.clicks if c.label == "task:farm:close"]
    assert len(close_clicks) == 1
    assert (close_clicks[0].x, close_clicks[0].y) == pytest.approx(FARM_SAFE_DISMISS_PT)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


# ---------------------------------------------------------------------------
# Slice 4: 生产建筑左侧 < 安全闭环、气泡补点/备选入口、全量绿格详情卡建账、11+级上滑与同面板 6 槽自匹配
# ---------------------------------------------------------------------------


def _draw_distinct_synthetic_icon(canvas_bgr, slot_idx: int) -> None:
    """在纯合成配方格或队列槽中心绘制完全无个人信息的确定性彩色几何特征图案。"""
    import cv2

    h, w = canvas_bgr.shape[:2]
    cx, cy = w // 2, h // 2
    palette = [
        (30, 60, 220),
        (220, 140, 30),
        (40, 175, 235),
        (190, 45, 195),
        (45, 200, 195),
        (215, 70, 65),
        (80, 90, 210),
        (160, 120, 40),
        (60, 40, 170),
        (200, 170, 60),
        (135, 55, 225),
    ]
    col1 = palette[slot_idx % len(palette)]
    col2 = (25, 25, 30)  # 深描边模拟卡通图标轮廓
    r = max(10, min(w, h) // 4)

    shape_kind = slot_idx % 4
    if shape_kind == 0:
        cv2.circle(canvas_bgr, (cx, cy), r, col1, -1)
        cv2.circle(canvas_bgr, (cx, cy), r, col2, 3)
        cv2.line(canvas_bgr, (cx - r // 2, cy), (cx + r // 2, cy), (245, 240, 220), 3)
    elif shape_kind == 1:
        cv2.rectangle(canvas_bgr, (cx - r, cy - r // 2), (cx + r, cy + r // 2), col1, -1)
        cv2.rectangle(canvas_bgr, (cx - r, cy - r // 2), (cx + r, cy + r // 2), col2, 3)
    elif shape_kind == 2:
        pts = [
            (cx, cy - r),
            (cx + r, cy + r),
            (cx - r, cy + r),
        ]
        import numpy as np

        arr = np.array(pts, dtype=np.int32)
        cv2.fillPoly(canvas_bgr, [arr], col1)
        cv2.polylines(canvas_bgr, [arr], True, col2, 3)
    else:
        import numpy as np

        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        arr = np.array(pts, dtype=np.int32)
        cv2.fillPoly(canvas_bgr, [arr], col1)
        cv2.polylines(canvas_bgr, [arr], True, col2, 3)


@pytest.mark.asyncio
async def test_factory_prev_arrow_default_bubble_retry_green_grid_ledger_row3_scroll_and_6_slot_self_match(
    tmp_path,
) -> None:
    """island.factory 默认走左 < 箭头闭环，支持首击收气泡补点/备选入口、修正三处 ROI、逐绿格读详情卡建账、11+级滚第3行与同面板去绿底 6 槽自匹配。"""
    import cv2
    import numpy as np

    from backend.engine.core import CycleContext, ModuleRegistry
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.factory import (
        FACTORY_CLAIMABLE_ROI,
        FACTORY_DETAIL_ROI,
        FACTORY_PREV_ARROW_PT,
        FACTORY_SLOT1_COUNTDOWN_ROI,
        IslandFactoryModule,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    assert FACTORY_PREV_ARROW_PT == (42.0, 395.0)
    assert FACTORY_CLAIMABLE_ROI == (620, 560, 840, 690)
    assert FACTORY_SLOT1_COUNTDOWN_ROI == (40, 895, 160, 945)
    assert FACTORY_DETAIL_ROI == (220, 1260, 500, 1440)

    tpl_store = VisionTemplateStore()
    clean_hud = _make_clean_hud_synthetic_frame(tpl_store)

    col_x1s = [82, 234, 386, 538, 690]
    col_x2s = [205, 355, 506, 657, 808]
    row_y1s = [956, 1104]
    row_y2s = [1086, 1234]
    queue_xs = [46, 184, 322, 460, 598, 736]

    def _build_synthetic_seed_factory_frame(
        *, scrolled: bool, empty_queue: bool = False
    ) -> np.ndarray:
        frame = np.full((REF_WIN_H, REF_WIN_W, 3), (75, 40, 35), dtype=np.uint8)
        _paste_ui_anchor(frame, tpl_store, "red_back_btn")
        # 6 个队列槽（浅灰蓝底色）：阶段 1 前 3 槽在产 [番茄种子, 土豆种子, 土豆种子]；阶段 4 队列已到期清空
        queued_slots = [None] * 6 if empty_queue else [3, 2, 2, None, None, None]
        for q_i, sx in enumerate(queue_xs):
            slot_box = np.full((104, 108, 3), (238, 230, 228), dtype=np.uint8)
            if queued_slots[q_i] is not None:
                # 从无绿底合成图标缩放到 ~0.88x 贴入队列槽
                tmp_icon = np.full((98, 95, 3), (238, 230, 228), dtype=np.uint8)
                _draw_distinct_synthetic_icon(tmp_icon, int(queued_slots[q_i]))
                scaled = cv2.resize(tmp_icon, (84, 86), interpolation=cv2.INTER_AREA)
                slot_box[9 : 9 + 86, 12 : 12 + 84] = scaled
            frame[798:902, sx : sx + 108] = slot_box

        # 2x5 配方区：未滚动时显示 slot 0..9（全绿已解锁）；上滑后第 1 行是 slot 5..9，第 2 行是 slot 10..12（仅 slot 10 花菜种子已解锁变绿，11/12 灰锁）
        for r in range(2):
            for c in range(5):
                recipe_idx = (5 + r * 5 + c) if scrolled else (r * 5 + c)
                x1, x2 = col_x1s[c], col_x2s[c]
                y1, y2 = row_y1s[r], row_y2s[r]
                if recipe_idx > 12:
                    continue
                unlocked = recipe_idx <= 10
                bg_bgr = (125, 225, 135) if unlocked else (175, 175, 175)  # HSV green vs gray
                cell = np.full((y2 - y1, x2 - x1, 3), bg_bgr, dtype=np.uint8)
                _draw_distinct_synthetic_icon(cell[14:-16, 14:-14], recipe_idx)
                if unlocked:
                    # 右下角叠加白色角标模拟库存数字干扰
                    cv2.putText(
                        cell,
                        str(recipe_idx + 1),
                        (cell.shape[1] - 32, cell.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (250, 250, 250),
                        2,
                    )
                frame[y1:y2, x1:x2] = cell
        return frame

    seed_panel_top = _build_synthetic_seed_factory_frame(scrolled=False)
    seed_panel_scrolled = _build_synthetic_seed_factory_frame(scrolled=True)
    seed_panel_top_empty = _build_synthetic_seed_factory_frame(
        scrolled=False, empty_queue=True
    )
    seed_panel_scrolled_empty = _build_synthetic_seed_factory_frame(
        scrolled=True, empty_queue=True
    )

    # 模拟：
    # - 阶段 1 首击金属厂 (680,1220) 第 1 下收气泡停在主界面（标题为空），第 2 下仍空 -> 自动切选种厂备选入口成功进入「选种厂 11级」；
    # - 点左侧 < 箭头闭环回到「选种厂 11级」；
    # - 阶段 4 首击金属厂第 1 下收气泡，补点第 2 下进入「选种厂 11级」，排产第 11 格（花菜种子，index=10）时先上滑再点第 2 行第 1 列！
    ui = {
        "in_panel": False,
        "scrolled": False,
        "start_clicks_s1": 0,
        "start_clicks_s4": 0,
        "phase": "s1",
        "active_slot": 0,
        "s4_selected_slots": [],
    }
    expected_stocks_by_slot = {i: (i + 2) for i in range(11)}  # slot 0..10 库存分别为 2..12

    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        if not ui["in_panel"]:
            return base
        if ui["phase"] == "s4":
            panel_img = (
                seed_panel_scrolled_empty if ui["scrolled"] else seed_panel_top_empty
            )
        else:
            panel_img = seed_panel_scrolled if ui["scrolled"] else seed_panel_top
        return type(base)(
            frame_bgr=panel_img,
            timestamp_s=base.timestamp_s,
            frame_id=f"seed_fac_{'scr' if ui['scrolled'] else 'top'}_{ui['active_slot']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click
    orig_up = bundle.raw_input.mouse_up
    drag_start = {"y": 0.0}
    orig_down = bundle.raw_input.mouse_down

    def _track_down(x: float, y: float) -> None:
        orig_down(x, y)
        drag_start["y"] = y

    def _track_up(x: float, y: float) -> None:
        orig_up(x, y)
        if ui["in_panel"] and (drag_start["y"] - y) >= 120.0:
            ui["scrolled"] = True
        elif ui["in_panel"] and (y - drag_start["y"]) >= 120.0:
            ui["scrolled"] = False

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            if ui["phase"] == "s1":
                ui["start_clicks_s1"] += 1
                # 模拟金属厂两次点击均未打开，直到触发备选入口才进入面板
            else:
                ui["start_clicks_s4"] += 1
                if ui["start_clicks_s4"] >= 2:
                    # 排产首击收掉气泡，补点第 2 下成功进入面板！
                    ui["in_panel"] = True
                    ui["scrolled"] = False
                    ui["active_slot"] = 0
        elif "fallback" in label and ui["phase"] == "s1":
            ui["in_panel"] = True
            ui["scrolled"] = False
            ui["active_slot"] = 0
        elif "close_factory_panel" in label:
            ui["in_panel"] = False
            ui["scrolled"] = False
        elif 950 <= y <= 1240:
            # 命中 2x5 配方格点击 -> 计算对应配方槽位
            col_idx = min(range(5), key=lambda ci: abs(x - (col_x1s[ci] + col_x2s[ci]) / 2.0))
            row_idx = 0 if y < 1095 else 1
            ui["active_slot"] = (5 + row_idx * 5 + col_idx) if ui["scrolled"] else (row_idx * 5 + col_idx)
            if ui["phase"] == "s4":
                ui["s4_selected_slots"].append((ui["active_slot"], bool(ui["scrolled"])))

    bundle.raw_input.mouse_down = _track_down  # type: ignore[method-assign]
    bundle.raw_input.mouse_up = _track_up  # type: ignore[method-assign]
    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr, _fid, roi_name, _bbox):
        if not ui["in_panel"]:
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 11级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            qty = expected_stocks_by_slot.get(ui["active_slot"], 0)
            # 故意返回生僻/错别字品名，验证建账严格以 recipes.yaml 解锁槽位官方中文名为准！
            return [OcrLine("错字麻袋名", 0.70), OcrLine(f"库存: {qty}/50", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("11分27秒", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    db = StateStore(tmp_path / "factory_live.db")
    acc = db.create_account(
        nickname="实机工厂号",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="fac-live",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(db)
    account_id = int(acc["id"])
    cfg = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "seedRestock": False,
            },
            "farm": {"enabled": True, "seedFactory": True},
        }
    }
    fac_mod = IslandFactoryModule()
    from backend.engine.core import FactStore, SharedResourceLedger
    from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT
    from tests.helpers.autonomous_stubs import DemandSeedModule, run_module_task_unit

    seed_mod = DemandSeedModule()
    reg = ModuleRegistry([fac_mod, seed_mod])
    proj = project_scheduling_config(cfg, module_registry=reg)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-fac-live", sink=sink)
    ledger = SharedResourceLedger(
        registry=reg, projection=proj, desired_config=cfg, degradation=safety.degradation
    )
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        registered_module_ids=frozenset(reg.module_ids),
        ledger=ledger,
        fact_store=FactStore(),
    )
    assert ctx.factory_loop_direction == "prev"
    await ctx.hydrate_persisted_state()

    # --- 第 1 趟（单原子工厂建账）：首击补点+备选入口、左箭头闭环、11 个绿格(含上滑第3行)逐格建账、6 槽去绿底自匹配 ---
    await run_module_task_unit(fac_mod, "island.factory:produce", ctx)

    snap_payload = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT) or {}
    factories = snap_payload.get("factories") or {}
    assert "选种厂" in factories
    seed_snap = factories["选种厂"]
    assert seed_snap.level == 11
    # 1. 同面板去绿底 6 槽自匹配：番茄种子 x1 + 土豆种子 x2 = 3 槽占用，剩余 3 空槽
    assert seed_snap.in_progress == {"番茄种子": 1, "土豆种子": 2}
    assert seed_snap.queue_occupied == 3
    assert seed_snap.free_slots == 3
    # 2. 全量 11 个绿格（含上滑第 3 行 slot 11 花菜种子）全部按 recipes.yaml 官方中文名准确建账！
    assert seed_snap.stock["小麦种子"] == 2
    assert seed_snap.stock["番茄种子"] == 5
    assert seed_snap.stock["茄子种子"] == 11  # 第 10 格 (index=9)
    assert seed_snap.stock["花菜种子"] == 12  # 第 11 格 (index=10, 第 3 行上滑读出！)
    assert "错字麻袋名" not in seed_snap.stock
    assert "可可豆种子" not in seed_snap.stock  # 第 12 格灰色未解锁

    # 3. 闭环默认全程走左侧 < 箭头，零点击右侧 > 箭头
    s1_labels = [c.label for c in bundle.raw_input.clicks]
    assert any("factory_prev_arrow" in lbl for lbl in s1_labels)
    assert not any("factory_next_arrow" in lbl for lbl in s1_labels)

    # --- 第 2 趟（含刚性种子缺口）：推进时钟待第 1 趟队列到期清空（新一波刷新波次快照） -> 首击收气泡自动补点第 2 下进入面板 + 排产 slot 11 (花菜种子) 先上滑再点选生产 ---
    bundle.clock.advance(7200.0)
    ctx.fact_store.invalidate_fact(FACT_FACTORY_SNAPSHOT)
    ctx.set_module_output("island.factory:produce", None)
    ui["phase"] = "s4"
    ledger.observe_live_stock("绿洲原种", 50_000)
    seed_mod.seed(ledger, {"花菜种子": seed_snap.stock["花菜种子"] + 1})

    await run_module_task_unit(fac_mod, "island.factory:produce", ctx)
    assert ui["start_clicks_s4"] == 2
    produce_out = ctx.get_output("island.factory:produce") or {}
    assert produce_out["buildings"]["选种厂"].long_mandatory_queued == {"花菜种子": 1}
    # 验证排产花菜种子 (slot index=10, 即第 11 格) 时已先执行上滑 (scrolled=True) 再精准点击第 3 行第 1 列
    assert (10, True) in ui["s4_selected_slots"]
    assert any(a.kind == "mouse_down" and a.y == pytest.approx(1180.0) for a in bundle.raw_input.actions)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
