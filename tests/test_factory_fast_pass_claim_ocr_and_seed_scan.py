"""专项回归测试：点击防膨胀实时收口、路过空厂补秒产、每次收取后该厂库存 OCR 刷新、选种厂一屏 OCR 与不足 5 分钟尾轮补产。"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
)
from backend.engine.modules.island import factory as fac
from backend.engine.modules.island.factory import collect_ops as fac_collect_ops
from backend.engine.modules.island.factory.collect_ops import _FactoryRingNavigator
from backend.engine.modules.island.factory.loop import (
    _collect_short_non_empty_buildings,
)
from backend.engine.modules.island.factory.runtime import UnifiedProduceRuntime
from backend.engine.modules.island.factory.stock_scan import (
    refresh_building_stock_after_claim,
    scan_factory_green_cells_with_badge_digits,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.factory_badge_digits import BadgeDigitReadResult
from backend.vision.macos.activity_monitor import MacOSHumanActivityMonitor
from backend.vision.macos.runtime import SystemRuntimeClock
from backend.vision.ports import CapturedFrame, OcrLine, WindowGeometry
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _make_green_cells_frame(cells: list[tuple[int, int]]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 50, 58), dtype=np.uint8)
    for r, c in cells:
        x1 = fac.FACTORY_RECIPE_COL_X1S[c]
        x2 = fac.FACTORY_RECIPE_COL_X2S[c]
        y1 = fac.FACTORY_RECIPE_ROW_Y1S[r]
        y2 = fac.FACTORY_RECIPE_ROW_Y2S[r]
        # 涂上高饱和绿色背景（BGR），确保 detect_unlocked_green_recipe_cells 稳定命中
        frame[y1:y2, x1:x2] = (55, 195, 70)
    return frame


def test_instant_paced_interval_preserved_and_real_clock_no_drift() -> None:
    """验证 ADR-0026 秒产节拍 (0.22, 0.36)、满槽喘息 5.0s、工厂切厂 0.10s / 离厂收气泡 0.18s 契约及墙钟防膨胀。"""
    assert fac.DEFAULT_FACTORY_POST_CLICK_SETTLE_S == pytest.approx(0.10)
    assert fac.DEFAULT_FACTORY_CLAIM_BUBBLE_SETTLE_S == pytest.approx(0.18)
    assert fac.DEFAULT_INSTANT_PACED_INTERVAL_S == (0.22, 0.36)
    assert fac.DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S == 5.0

    clock = SystemRuntimeClock()
    checks = {"n": 0}

    def _slow_check() -> str | None:
        checks["n"] += 1
        time.sleep(0.025)
        return None

    t0 = time.monotonic()
    clock.sleep_interruptible(0.20, interrupt_check=_slow_check, slice_s=0.05)
    elapsed = time.monotonic() - t0
    assert checks["n"] >= 2
    # 若旧版 remaining -= dt 未扣减 interrupt_check 耗时，5 次检查会把 0.20s 膨胀到 0.325s+；
    # 墙钟截止收口后应紧贴 0.20s（放宽到 0.27s 容忍 CI 抖动）
    assert 0.18 <= elapsed <= 0.27


def test_factory_pacing_settle_tightened_without_affecting_non_factory_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """工厂默认切厂/选格收紧至 0.10s、离厂收气泡收紧至 0.18s、jitter_scale=0 确定性中值 0.29s，非工厂默认保持 0.20s。"""
    from backend.engine.shared import vision_io
    from backend.engine.modules.island.factory import collect_ops as collect_instant_ops
    from backend.engine.real_engine import RealSchedulerConfig
    from backend.vision.humanized_input import HumanizedInputConfig

    # 非工厂全局默认值保持 0.20s 不受影响
    assert RealSchedulerConfig().post_click_settle_s == pytest.approx(0.20)
    proj = project_scheduling_config({})
    default_ctx = CycleContext(
        account_id=1,
        epoch="ep_pacing",
        day_key="2026-12-20",
        desired_config={},
        projection=proj,
        sink=None,
    )
    assert default_ctx.post_click_settle_s == pytest.approx(0.20)
    assert vision_io.post_click_settle_s(default_ctx) == pytest.approx(0.20)

    # 工厂上下文默认 0.20s 自动收紧至 0.10s；离线 0.0 仍保持 0.0
    assert fac._post_click_settle_s_fac(default_ctx) == pytest.approx(0.10)
    offline_ctx = CycleContext(
        account_id=1,
        epoch="ep_pacing",
        day_key="2026-12-20",
        desired_config={},
        projection=proj,
        sink=None,
        post_click_settle_s=0.0,
    )
    assert fac._post_click_settle_s_fac(offline_ctx) == 0.0
    smaller_ctx = CycleContext(
        account_id=1,
        epoch="ep_pacing",
        day_key="2026-12-20",
        desired_config={},
        projection=proj,
        sink=None,
        post_click_settle_s=0.06,
    )
    assert fac._post_click_settle_s_fac(smaller_ctx) == pytest.approx(0.06)

    # 离厂收气泡在真机节奏下传 0.18s，离线节奏下保持 0.0s
    recorded_settles: list[float | None] = []

    def _fake_claim_once(
        _ctx: Any,
        frame: CapturedFrame,
        *,
        anchor_label: str,
        settle_s: float | None = None,
    ) -> tuple[CapturedFrame, bool]:
        _ = anchor_label
        recorded_settles.append(settle_s)
        return frame, True

    monkeypatch.setattr(collect_instant_ops, "claim_visible_bubble_once", _fake_claim_once)
    live_ctx = SimpleNamespace(
        post_click_settle_s=0.20,
        ports=SimpleNamespace(
            window=SimpleNamespace(),
            input_driver=SimpleNamespace(config=HumanizedInputConfig(jitter_scale=0.0)),
        ),
    )
    frame = CapturedFrame(
        frame_bgr=np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id="f_leave",
    )
    fac._claim_visible_bubble_before_leave_fac(
        live_ctx,  # type: ignore[arg-type]
        frame,
        official_name="金属厂",
    )
    assert recorded_settles == [pytest.approx(0.18)]

    # jitter_scale=0 离线确定性直通返回新区间中值 0.29s
    assert fac._sample_instant_paced_interval_s_fac(live_ctx) == pytest.approx(0.29)  # type: ignore[arg-type]

    # 离线模式（post_click_settle_s=0.0）收气泡仍为 0.0s
    recorded_settles.clear()
    fac._claim_visible_bubble_before_leave_fac(
        offline_ctx,
        frame,
        official_name="金属厂",
    )
    assert recorded_settles == [0.0]


def test_safety_check_interrupt_deduplicates_locate_window() -> None:
    """SafetyRuntime.check_interrupt 配合 MacOSHumanActivityMonitor 单次仅采样 1 次 window_locator（不再重复 6 次）。"""
    locate_calls = {"n": 0}
    geom = WindowGeometry(
        window_id=101,
        pid=202,
        owner="WeChat",
        title="疯狂水世界",
        x_pt=0.0,
        y_pt=0.0,
        w_pt=500.0,
        h_pt=900.0,
    )

    def _locate() -> WindowGeometry:
        locate_calls["n"] += 1
        return geom

    fake_quartz = SimpleNamespace(
        CGSessionCopyCurrentDictionary=lambda: {
            "CGSSessionScreenIsLocked": False,
            "kCGSessionOnConsoleKey": True,
        }
    )
    clock = SystemRuntimeClock()
    monitor = MacOSHumanActivityMonitor(
        window_locator=_locate,
        clock=clock,
        frameworks={"Quartz": fake_quartz},
        frontmost_probe=lambda: ("WeChat", 202),
    )
    bundle = build_offline_platform_ports(frames=[], start_wall_ms=1_766_000_000_000)
    ports = SimpleNamespace(
        window=SimpleNamespace(locate_window=_locate),
        input_driver=bundle.ports.input_driver,
        activity_monitor=monitor,
        overlay_bar=bundle.ports.overlay_bar,
        vision=bundle.ports.vision,
        notifier=bundle.ports.notifier,
        clock=clock,
    )
    safety = SafetyRuntime(account_id=1, epoch="ep_dedup", ports=ports)  # type: ignore[arg-type]
    assert safety.check_interrupt() is None
    assert locate_calls["n"] == 1


def test_refresh_building_stock_after_claim_updates_all_green_cells_and_detail() -> None:
    """每次点击收取后立即通过一屏字模 + 详情卡 OCR 更新该厂全部绿格库存至 raw_inventory 与账本。"""
    img = _make_green_cells_frame([(0, 0), (0, 1), (0, 2)])
    tpl_store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[("fac", img)],
        template_store=tpl_store,
        start_wall_ms=1_766_000_000_000,
    )
    bundle.ocr._resolver = lambda roi, fid, roi_name, bbox: (
        [OcrLine("粗纸", 0.99), OcrLine("库存: 42/50", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail")
        else []
    )
    proj = project_scheduling_config({})
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_claim_ocr",
        desired_config={},
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=1_766_000_000_000,
        daily_ledger={},
        runtime_state={},
        ports=bundle.ports,
    ).to_task_context(module_id="island.factory")

    ordered = fac.ordered_recipes_for_building(ctx.recipes, "材料厂")
    state = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(day_key="2026-12-19"),
        dynamic=FactoryDynamicProgress(),
    )
    raw_inv: dict[str, int] = {}
    bldg_stock: dict[str, int] = {}

    def _fake_badge_reader(_bgr: Any, _cells: Any, **_kw: Any) -> dict[tuple[int, int], BadgeDigitReadResult]:
        return {
            (0, 0): BadgeDigitReadResult(value=48, confidence=0.98, margin=0.2, reason="ok", digits=("4", "8")),
            (0, 1): BadgeDigitReadResult(value=35, confidence=0.97, margin=0.2, reason="ok", digits=("3", "5")),
            (0, 2): BadgeDigitReadResult(value=41, confidence=0.96, margin=0.2, reason="ok", digits=("4", "1")),
        }

    frame = CapturedFrame(
        frame_bgr=img,
        timestamp_s=1.0,
        frame_id="post_claim_1",
    )
    _out_frame, refreshed, cap = refresh_building_stock_after_claim(
        ctx,
        frame,
        official_name="材料厂",
        ordered_recipes=ordered,
        level=8,
        state=state,
        raw_inventory=raw_inv,
        label_prefix="test",
        bldg_stock=bldg_stock,
        badge_reader=_fake_badge_reader,
        allow_detail_fallback=False,
    )

    assert cap == 50
    assert raw_inv[ordered[0].item] == 48
    assert raw_inv[ordered[1].item] == 35
    # 详情卡 OCR 进一步同步当前选中项「粗纸」为 42
    assert raw_inv["粗纸"] == 42
    assert state.dynamic.stock[ordered[0].item] == 48
    assert state.dynamic.stock["粗纸"] == 42
    assert bldg_stock["粗纸"] == 42
    # 零额外点击
    assert len(bundle.raw_input.clicks) == 0


def test_navigator_triggers_on_pass_building_and_on_after_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """切厂 navigate_to 路过中间厂时逐一触发 on_pass_building，收取气泡后触发 on_after_claim。"""
    ring = ["金属厂", "切鱼厂", "材料厂", "建材厂"]
    idx = {"i": 0}
    dummy_frame = CapturedFrame(
        frame_bgr=np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id="f0",
    )
    ctx = SimpleNamespace(
        should_preempt=lambda: False,
        safety=None,
    )
    proj = project_scheduling_config({})

    passed: list[str] = []
    claimed: list[str] = []

    def _fake_step_once(
        self: _FactoryRingNavigator,
        *,
        stage_prefix: str = "task_produce",
        claim_before_leave: bool = True,
        direction: str | None = None,
    ) -> bool:
        _ = (stage_prefix, claim_before_leave, direction)
        idx["i"] = (idx["i"] + 1) % len(ring)
        self.building = ring[idx["i"]]
        self.frame = dummy_frame
        return True

    claimed_frame = CapturedFrame(
        frame_bgr=np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8),
        timestamp_s=2.0,
        frame_id="f_claimed",
    )
    monkeypatch.setattr(_FactoryRingNavigator, "step_once", _fake_step_once)
    monkeypatch.setattr(
        fac_collect_ops,
        "_claim_visible_bubble_before_leave_fac",
        lambda *_args, **_kw: claimed_frame,
    )

    nav = _FactoryRingNavigator(
        ctx,  # type: ignore[arg-type]
        initial_frame=dummy_frame,
        initial_building="金属厂",
        initial_level=10,
        initial_raw_title="金属厂 10级",
        loop_direction="prev",
        proj=proj,
        ring_order=ring,
        on_after_claim=lambda n: claimed.append(str(n.building)),
        on_pass_building=lambda n: passed.append(str(n.building)),
    )

    assert nav.claim_visible_bubble() is True
    assert claimed == ["金属厂"]

    assert nav.navigate_to("建材厂") is True
    assert nav.building == "建材厂"
    # 中间路过的「切鱼厂」「材料厂」均触发 on_pass_building，目标厂「建材厂」本身不重复触发
    assert passed == ["切鱼厂", "材料厂"]


@pytest.mark.asyncio
async def test_seed_factory_scan_uses_single_screen_badge_ocr_zero_slot_clicks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """选种厂查库存采用一屏字模/OCR 一次性读取全部种子库存、绿洲原种与上限，零逐格点击。"""
    img = _make_green_cells_frame([(0, 0), (0, 1), (0, 2)])
    tpl_store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[("seed_fac", img)],
        template_store=tpl_store,
        start_wall_ms=1_766_000_000_000,
    )
    ordered_seeds = fac.ordered_recipes_for_building(
        DEFAULT_RECIPE_CATALOG, "选种厂"
    )
    first_req = next(q for name, q in ordered_seeds[0].ingredients if name == "绿洲原种")
    bundle.ocr._resolver = lambda roi, fid, roi_name, bbox: (
        [OcrLine("小麦种子", 0.99), OcrLine("库存: 18/50", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail")
        else [OcrLine(f"1200/{first_req}", 0.99)]
        if roi_name == "factory_recipe_ingredients"
        else []
    )

    def _fake_badge_reader(_bgr: Any, _cells: Any, **_kw: Any) -> dict[tuple[int, int], BadgeDigitReadResult]:
        return {
            (0, 0): BadgeDigitReadResult(value=18, confidence=0.99, margin=0.2, reason="ok", digits=("1", "8")),
            (0, 1): BadgeDigitReadResult(value=24, confidence=0.98, margin=0.2, reason="ok", digits=("2", "4")),
            (0, 2): BadgeDigitReadResult(value=9, confidence=0.97, margin=0.2, reason="ok", digits=("9",)),
        }

    monkeypatch.setattr(
        "backend.engine.modules.island.factory.stock_scan.read_factory_badge_stocks",
        _fake_badge_reader,
    )

    proj = project_scheduling_config({})
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_seed_ocr",
        desired_config={},
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=1_766_000_000_000,
        daily_ledger={},
        runtime_state={},
        ports=bundle.ports,
    ).to_task_context(module_id="island.farm")

    frame = CapturedFrame(
        frame_bgr=img,
        timestamp_s=1.0,
        frame_id="sf1",
    )
    ordered = fac.ordered_recipes_for_building(ctx.recipes, "选种厂")
    green_cells = fac.detect_unlocked_green_recipe_cells(img)
    state = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(day_key="2026-12-19"),
        dynamic=FactoryDynamicProgress(),
    )
    raw_inventory: dict[str, int] = {}
    scan = scan_factory_green_cells_with_badge_digits(
        ctx,
        frame,
        official_name="选种厂",
        ordered_recipes=ordered,
        green_cells=green_cells,
        level=5,
        state=state,
        raw_inventory=raw_inventory,
        label_prefix="test_seed_scan",
    )
    assert scan.bldg_stock[ordered[0].item] == 18
    assert scan.bldg_stock[ordered[1].item] == 24
    assert scan.bldg_stock[ordered[2].item] == 9
    assert scan.bldg_stock_cap == 50
    assert scan.oasis_seed_observed == 1200
    assert len(bundle.raw_input.clicks) == 0


def test_collect_short_non_empty_buildings_strictly_under_300s_and_supports_exclusions() -> None:
    """整队总生产时间严格 < 5 分钟（不含正好 300s 与 > 300s）的非空厂才纳入补产，且可排除已穷尽厂防死循环。"""
    now_ms = 1_766_000_000_000
    desired = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "cycleMinutes": 5,
            }
        }
    }
    proj = project_scheduling_config(desired)
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_short5",
        desired_config=desired,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_ms,
    ).to_task_context(module_id="island.factory")
    state = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(
            day_key="2026-12-19",
            observed_effective_durations_s={"鱼油胶囊": 600.0, "吊床": 240.0, "电线": 400.0},
        ),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            buildings={
                "药品厂": BuildingQueueState(
                    official_name="药品厂",
                    queue_slots=("鱼油胶囊",),
                    slot1_remaining_s=240.0,
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + 240_000,
                ),
                "家具作坊": BuildingQueueState(
                    official_name="家具作坊",
                    queue_slots=("吊床",),
                    slot1_remaining_s=300.0,
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + 300_000,
                ),
                "建材厂": BuildingQueueState(
                    official_name="建材厂",
                    queue_slots=("电线",),
                    slot1_remaining_s=360.0,
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + 360_000,
                ),
            },
        ),
    )
    rt = UnifiedProduceRuntime(ctx, proj=proj, state=state, task_id="island.factory:produce")
    rt.visited_order = ["药品厂", "家具作坊", "建材厂"]
    rt.non_empty_buildings = {"药品厂", "家具作坊", "建材厂"}

    short_list = _collect_short_non_empty_buildings(rt)
    assert short_list == ["药品厂"]
    assert _collect_short_non_empty_buildings(rt, exclude_buildings={"药品厂"}) == []


def test_parse_factory_title_tolerates_floating_toast_prefix_noise() -> None:
    """实机浮窗收获提示重叠工厂标题区时（如 `粗纸 x1 家具作坊 4级`、`日海藻汁X7 建材/3级`），仍能稳健识别常驻工厂名与等级。"""
    assert fac.parse_factory_title([OcrLine("可深几ス 玩具厂3级", 0.9)])[:2] == ("玩具厂", 3)
    assert fac.parse_factory_title([OcrLine("粗纸 x1 家具作坊 4级", 0.9)])[:2] == ("家具作坊", 4)
    assert fac.parse_factory_title([OcrLine("日海藻汁X7 建材/3级", 0.9)])[:2] == ("建材厂", 3)
