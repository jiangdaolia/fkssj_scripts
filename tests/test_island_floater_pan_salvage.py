"""子工单 #230 引擎层测试：零缩放环海平移巡航、微平移避黑名单与四态打捞闭环（ADR-0033）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    EntryVerificationResult,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.assembly import build_default_fact_store
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.floater.geometry import (
    PATROL_EDGE_MAD_THRESHOLD,
    PATROL_MAX_ROWS,
    PATROL_STEP_H_PX,
    PATROL_STEP_V_PX,
    SAFE_CENTER_PT,
    SAFE_DRAG_X_MAX,
    SAFE_DRAG_X_MIN,
    SAFE_DRAG_Y_MAX,
    SAFE_DRAG_Y_MIN,
    compute_micro_pan_drag,
    compute_playfield_mad,
    is_playfield_stationary,
    needs_micro_pan_for_target,
)
from backend.engine.modules.island._supply_helpers import _STAGE1_CAMERA_RESET_KEY
from backend.engine.modules.island.floater import FLOATER_COOLDOWN_MS, IslandFloaterModule
from backend.engine.pipeline_types import BasicMaterialStatus
from backend.engine.protocol import EngineSink
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.rewarded_ad import RewardedAdResult, RewardedAdStatus
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame, synthesize_non_hud_frame

_T0_MS = 1_765_605_600_000 + 35 * 60 * 1000  # 2025-12-13 14:35:00+08:00（后半小时窗口内）


def _draw_floater(
    frame: np.ndarray,
    cx: int,
    cy: int,
    *,
    body_bgr: tuple[int, int, int] = (40, 210, 240),
) -> None:
    cv2.ellipse(frame, (cx, cy + 4), (34, 24), 0, 0, 360, (245, 240, 230), 2)
    cv2.ellipse(frame, (cx, cy), (24, 18), 0, 0, 360, body_bgr, -1)
    cv2.ellipse(frame, (cx, cy), (24, 18), 0, 0, 360, (35, 35, 45), 3)


def _draw_green_check(frame: np.ndarray, cx: int, cy: int) -> None:
    cv2.circle(frame, (cx, cy), 18, (40, 225, 110), -1)
    cv2.circle(frame, (cx, cy), 18, (30, 50, 35), 2)
    cv2.line(frame, (cx - 8, cy), (cx - 2, cy + 6), (250, 250, 250), 3)
    cv2.line(frame, (cx - 2, cy + 6), (cx + 9, cy - 6), (250, 250, 250), 3)


def _draw_buoy_salvage_btn(frame: np.ndarray, bx: int, by: int) -> None:
    cv2.circle(frame, (bx, by), 50, (92, 62, 42), -1)
    cv2.circle(frame, (bx, by), 50, (28, 22, 18), 3)
    cv2.ellipse(frame, (bx, by - 6), (22, 18), -20, 0, 360, (128, 178, 232), -1)
    cv2.ellipse(frame, (bx, by - 6), (22, 18), -20, 0, 360, (30, 30, 35), 2)


def _make_clean_sea_hud(tpl_store: VisionTemplateStore, *, tint_shift: int = 0) -> np.ndarray:
    """构造干净基地 HUD + 纯蓝海水底图（保留全部四锚点）。"""
    hsv_px = np.uint8([[[106, 130, max(145, min(205, 186 + tint_shift))]]])
    bgr_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)[0, 0]
    sea_bgr = (int(bgr_px[0]), int(bgr_px[1]), int(bgr_px[2]))
    return synthesize_clean_hud_frame(tpl_store, bg_color_bgr=sea_bgr)


class _VirtualPanSeaWorld:
    """可控虚拟基地海面模拟器：支持装备厂复位、拖拽平移、边界碰撞、浮标两段点、微平移与弹窗状态。"""

    def __init__(
        self,
        tpl_store: VisionTemplateStore,
        *,
        world_objects: list[dict[str, Any]],
        bounds_x: tuple[float, float] = (-500.0, 500.0),
        bounds_y: tuple[float, float] = (-700.0, 700.0),
    ) -> None:
        self.tpl_store = tpl_store
        self.world_objects = world_objects
        self.bounds_x = bounds_x
        self.bounds_y = bounds_y
        self.cam_x = 0.0
        self.cam_y = 0.0
        self.overlay_mode: str | None = None  # None | "equip" | "ad_modal" | "paid_modal" | "congrats"
        self.active_buoy_obj: dict[str, Any] | None = None
        self.frame_seq = 0
        self.click_log: list[tuple[float, float, str]] = []
        self.drag_log: list[tuple[float, float, float, float, str]] = []
        self.scroll_called = False

    def render(self) -> CapturedFrame:
        self.frame_seq += 1
        if self.overlay_mode in ("equip", "seabeast"):
            img = synthesize_non_hud_frame(self.tpl_store, with_red_back=True, bg_color_bgr=(60, 72, 92))
            return CapturedFrame(frame_bgr=img, timestamp_s=float(self.frame_seq), frame_id=f"v_{self.overlay_mode}_{self.frame_seq}")
        if self.overlay_mode in ("ad_modal", "paid_modal", "congrats"):
            img = synthesize_non_hud_frame(self.tpl_store, with_red_back=False, bg_color_bgr=(50, 56, 70))
            return CapturedFrame(frame_bgr=img, timestamp_s=float(self.frame_seq), frame_id=f"v_{self.overlay_mode}_{self.frame_seq}")

        # 渲染连续非周期水下冷蓝光影底图（完全在 sea 范围 H=106,S=120,V∈[132,188]，平移必变、撞墙 MAD==0）
        img = _make_clean_sea_hud(self.tpl_store)
        yy, xx = np.mgrid[240:1450:4, 140:750:4].astype(np.float32)
        wx_grid = xx + float(self.cam_x)
        wy_grid = yy + float(self.cam_y)
        wave = (
            np.sin(wx_grid / 115.0) * np.cos(wy_grid / 130.0)
            + 0.5 * np.sin((wx_grid + wy_grid) / 95.0)
        )
        v_small = np.clip(158.0 + 26.0 * wave, 128.0, 192.0).astype(np.uint8)
        hsv_small = np.empty((v_small.shape[0], v_small.shape[1], 3), dtype=np.uint8)
        hsv_small[:, :, 0] = 106
        hsv_small[:, :, 1] = 122
        hsv_small[:, :, 2] = v_small
        bgr_patch = cv2.resize(
            cv2.cvtColor(hsv_small, cv2.COLOR_HSV2BGR),
            (750 - 140, 1450 - 240),
            interpolation=cv2.INTER_LINEAR,
        )
        img[240:1450, 140:750] = bgr_patch

        for obj in self.world_objects:
            sx = int(round(obj["wx"] - self.cam_x))
            sy = int(round(obj["wy"] - self.cam_y))
            if not (40 <= sx <= REF_WIN_W - 40 and 250 <= sy <= 1430):
                continue
            _draw_floater(img, sx, sy, body_bgr=obj.get("bgr", (40, 210, 240)))
            if obj.get("checked"):
                _draw_green_check(img, sx, sy - 42)
            if self.active_buoy_obj is obj:
                _draw_buoy_salvage_btn(img, sx + 10, sy + 68)

        return CapturedFrame(frame_bgr=img, timestamp_s=float(self.frame_seq), frame_id=f"v_sea_{self.frame_seq}")

    def handle_click(self, x: float, y: float, label: str = "") -> None:
        self.click_log.append((x, y, label))
        if self.overlay_mode in ("equip", "seabeast"):
            if x <= 140 and y >= 1450:
                self.overlay_mode = None
            return
        if self.overlay_mode in ("ad_modal", "paid_modal", "congrats"):
            if self.overlay_mode == "ad_modal" and "trigger_rewarded_ad" in label:
                self.overlay_mode = None
            elif self.overlay_mode == "congrats" or "retreat" in label or "dismiss" in label:
                self.overlay_mode = None
            return

        # 装备厂快捷栏归位
        if abs(x - 65.0) <= 30.0 and abs(y - 895.0) <= 30.0:
            self.cam_x = 0.0
            self.cam_y = 0.0
            self.active_buoy_obj = None
            self.overlay_mode = "equip"
            return

        # 若当前浮标 `👋 打捞` 圆钮打开，判断是否命中圆钮
        if self.active_buoy_obj is not None:
            bx = self.active_buoy_obj["wx"] - self.cam_x + 10.0
            by = self.active_buoy_obj["wy"] - self.cam_y + 68.0
            if (x - bx) ** 2 + (y - by) ** 2 <= 65.0**2:
                self.active_buoy_obj["checked"] = True
                self.active_buoy_obj = None
                return
            self.active_buoy_obj = None

        for obj in self.world_objects:
            if obj.get("checked"):
                continue
            sx = obj["wx"] - self.cam_x
            sy = obj["wy"] - self.cam_y
            if (x - sx) ** 2 + (y - sy) ** 2 <= 48.0**2:
                kind = obj["kind"]
                if kind == "normal":
                    obj["checked"] = True
                elif kind == "buoy":
                    self.active_buoy_obj = obj
                elif kind == "ad_floater":
                    obj["checked"] = True
                    self.overlay_mode = "ad_modal"
                elif kind == "paid_trap":
                    self.overlay_mode = "paid_modal"
                elif kind == "seabeast":
                    obj["clicks"] = int(obj.get("clicks", 0)) + 1
                    self.overlay_mode = "seabeast"
                return

    def handle_drag(self, x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        self.drag_log.append((x1, y1, x2, y2, label))
        self.active_buoy_obj = None
        # 手指拖 (x2-x1, y2-y1) -> 镜头移动 -(x2-x1, y2-y1)
        nx = self.cam_x - (x2 - x1)
        ny = self.cam_y - (y2 - y1)
        self.cam_x = max(self.bounds_x[0], min(self.bounds_x[1], nx))
        self.cam_y = max(self.bounds_y[0], min(self.bounds_y[1], ny))


def _build_ctx_with_world(
    tmp_path: Path,
    world: _VirtualPanSeaWorld,
    *,
    desired_config: dict[str, Any] | None = None,
) -> tuple[TaskExecutionContext, Any, StateStore]:
    store = StateStore(tmp_path / "floater_test.db")
    assets = load_static_asset_bundle()
    cfg = desired_config or {"gather": {"floater": True, "floaterCollectWhenFull": False}}
    acc = store.create_account(
        nickname="漂浮物测号",
        channel="微信",
        server_name="1服",
        server_no="1",
        account_code="flt-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    acc_id = int(acc["id"])
    store.begin_account_start(acc_id)
    sink = EngineSink(store)
    mod = IslandFloaterModule()
    reg = ModuleRegistry([mod])
    proj = project_scheduling_config(cfg, module_registry=reg)

    bundle = build_offline_platform_ports(
        frames=[("init", world.render().frame_bgr)],
        template_store=world.tpl_store,
        jitter_scale=0.0,
        start_wall_ms=_T0_MS,
        repeat_last=True,
    )
    bundle.window.supports_sea_patrol = True  # type: ignore[attr-defined]
    bundle.window.capture_frame = world.render  # type: ignore[method-assign]
    bundle.window.next_stream_frame = lambda timeout_s=1.0: world.render()  # type: ignore[method-assign]

    orig_click = bundle.raw_input.click
    orig_drag = bundle.ports.input_driver.drag

    def _sim_click(x: float, y: float, **kw: Any) -> None:
        orig_click(x, y, **kw)
        world.handle_click(x, y, label=str(kw.get("label", "")))

    def _sim_drag(x1: float, y1: float, x2: float, y2: float, **kw: Any) -> None:
        orig_drag(x1, y1, x2, y2, **kw)
        world.handle_drag(x1, y1, x2, y2, label=str(kw.get("label", "")))

    bundle.raw_input.click = _sim_click  # type: ignore[method-assign]
    bundle.ports.input_driver.drag = _sim_drag  # type: ignore[method-assign]

    def _ocr_resolver(frame_id: str, roi_name: str, _roi: tuple[int, int, int, int]) -> list[OcrLine]:
        if roi_name == "floater_buoy_salvage_btn" and world.active_buoy_obj is not None:
            return [OcrLine("打捞", 0.99, (20, 40, 80, 68))]
        if roi_name == "floater_overlay_body":
            if world.overlay_mode == "ad_modal":
                return [OcrLine("观看广告", 0.99, (250, 400, 470, 460))]
            if world.overlay_mode == "paid_modal":
                return [OcrLine("建筑皮肤", 0.99, (250, 20, 450, 60)), OcrLine("购买钻石", 0.99, (260, 500, 460, 560))]
            if world.overlay_mode == "congrats":
                return [OcrLine("恭喜获得", 0.99, (250, 80, 460, 140))]
            if world.overlay_mode == "seabeast":
                return [OcrLine("海兽培育", 0.99, (250, 80, 460, 140))]
        return []

    bundle.ocr._resolver = lambda _roi_bgr, frame_id, roi_name, roi_bbox: _ocr_resolver(
        str(frame_id or ""), str(roi_name or ""), roi_bbox
    )

    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-flt-pan", sink=sink)
    ledger = SharedResourceLedger()
    fact_store = build_default_fact_store(
        day_key="2026-12-20",
        epoch="ep-flt-pan",
        clock_fn=bundle.clock.now_ms,
    )
    ctx = TaskExecutionContext.standalone(
        account_id=acc_id,
        epoch="ep-flt-pan",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        fact_store=fact_store,
        ledger=ledger,
        daily_ledger={},
        runtime_state={},
        clock_fn=bundle.clock.now_ms,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-flt-pan", exempt_wave_budget=True)},
    )
    return ctx, bundle, store


def test_micro_pan_helpers_enforce_forbidden_and_buoy_button_margin() -> None:
    """命中付费黑名单或浮标下方按钮贴底的目标须触发微平移，拖拽向量严格落在安全拖拽盒内。"""
    assert needs_micro_pan_for_target(447.0, 720.0, forbidden_zone=None) is False
    assert needs_micro_pan_for_target(440.0, 1270.0, forbidden_zone="shortage_modal_buy_diamond") is True
    # 自身未命中黑名单，但下方 +72px 落入 shortage_modal_buy_diamond (y=1215..1350) -> 也须微平移
    assert needs_micro_pan_for_target(440.0, 1170.0, forbidden_zone=None) is True

    drag = compute_micro_pan_drag(440.0, 1270.0)
    assert drag is not None
    x1, y1, x2, y2 = drag
    assert SAFE_DRAG_X_MIN <= x1 <= SAFE_DRAG_X_MAX and SAFE_DRAG_X_MIN <= x2 <= SAFE_DRAG_X_MAX
    assert SAFE_DRAG_Y_MIN <= y1 <= SAFE_DRAG_Y_MAX and SAFE_DRAG_Y_MIN <= y2 <= SAFE_DRAG_Y_MAX
    # 单轴正交拖拽防贴墙跨轴截断耦合：垂直优先时 x1 == x2 且手指向上拖 (y2 < y1)
    assert x1 == x2 and y2 < y1
    assert compute_micro_pan_drag(SAFE_CENTER_PT[0], SAFE_CENTER_PT[1]) is None

    # 安全拖拽盒边界严格与全部 10 类付费硬黑名单零交集
    from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES

    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        x_overlap = not (SAFE_DRAG_X_MAX < zone.x1 or SAFE_DRAG_X_MIN > zone.x2)
        y_overlap = not (SAFE_DRAG_Y_MAX < zone.y1 or SAFE_DRAG_Y_MIN > zone.y2)
        assert not (x_overlap and y_overlap), f"SAFE_DRAG box overlaps forbidden zone {zone.name}"


def test_unconditional_15m_eligibility_ignores_full_warehouse() -> None:
    """ADR-0033：基础原料全满仓时，只要开启开关且 15 分钟冷却到期，资格评估仍返回 RUNNABLE。"""
    unit = IslandFloaterModule().task_units()[0]
    full_statuses = {
        m: BasicMaterialStatus(material=m, scene="salvage", owned=4200, cap=4200, is_full=True)
        for m in ("鱼", "塑料", "木材", "碎布", "废金属", "玻璃", "海藻")
    }
    fs = build_default_fact_store(day_key="2026-12-20", epoch="ep-1", clock_fn=lambda: _T0_MS)
    fs.set_fact(FACT_HUD_BASIC_MATERIALS, full_statuses)

    fact_rec = fs.get_fact(FACT_HUD_BASIC_MATERIALS)
    assert fact_rec is not None
    facts_map = {FACT_HUD_BASIC_MATERIALS: fact_rec}

    view = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=_T0_MS,
        desired_config={"gather": {"floater": True, "floaterCollectWhenFull": False}},
        runtime_state={},
        facts=facts_map,
    )
    assert unit.evaluate_eligibility(view).status is TaskEligibilityStatus.RUNNABLE

    # 15 分钟冷却期内依然 WAITING_SCHEDULE
    view_cd = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=_T0_MS,
        desired_config={"gather": {"floater": True, "floaterCollectWhenFull": False}},
        runtime_state={"floaterNextDueAt": _T0_MS + FLOATER_COOLDOWN_MS},
        facts=facts_map,
    )
    assert unit.evaluate_eligibility(view_cd).status is TaskEligibilityStatus.WAITING_SCHEDULE

    # 记住上次完成时间 floaterLastScannedAt：即使旧记录残留 1h 的 floaterNextDueAt，仍严格按 上次+3h 计算下次时间
    last_done_ms = _T0_MS - 60 * 60 * 1000  # 1 小时前完成（13:35，后半小时内）
    view_from_last = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=_T0_MS,
        desired_config={"gather": {"floater": True, "floaterCollectWhenFull": False}},
        runtime_state={
            "floaterLastScannedAt": last_done_ms,
            "floaterNextDueAt": last_done_ms + 60 * 60 * 1000,  # 旧 1h 时间已过期
        },
        facts=facts_map,
    )
    elig_last = unit.evaluate_eligibility(view_from_last)
    assert elig_last.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_last.persistent_schedule is True
    assert elig_last.wake_at_ms == last_done_ms + FLOATER_COOLDOWN_MS

    # 前半小时（:00~:29）顺延至本小时 :30:00，避开整点万吨抢船
    first_half_ms = 1_765_605_600_000 + 15 * 60 * 1000  # 14:15:00
    expected_half_ms = 1_765_605_600_000 + 30 * 60 * 1000  # 14:30:00
    view_first_half = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=first_half_ms,
        desired_config={"gather": {"floater": True, "floaterCollectWhenFull": False}},
        runtime_state={},
        facts=facts_map,
    )
    elig_fh = unit.evaluate_eligibility(view_first_half)
    assert elig_fh.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_fh.reason == "second_half_hour_window"
    assert elig_fh.persistent_schedule is True
    assert elig_fh.wake_at_ms == expected_half_ms

    # 若上次完成落在前半小时（如手动触发于 14:15），+3h 落在 17:15 -> 自动对齐至 17:30:00
    view_last_fh = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=first_half_ms + 2 * 60 * 60 * 1000,  # 16:15
        desired_config={"gather": {"floater": True, "floaterCollectWhenFull": False}},
        runtime_state={"floaterLastScannedAt": first_half_ms},
        facts=facts_map,
    )
    elig_last_fh = unit.evaluate_eligibility(view_last_fh)
    assert elig_last_fh.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_last_fh.wake_at_ms == expected_half_ms + FLOATER_COOLDOWN_MS


@pytest.mark.asyncio
async def test_full_pan_patrol_salvages_normal_buoy_forbidden_micro_pan_and_ad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """端到端离线虚拟海域验证：西北角归位、左上到右下小步幅S型全覆盖（含中腹内湾与四角）、微平移避黑名单回正、浮标两段点与激励广告。"""
    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(
        tpl_store,
        world_objects=[
            # 1. 西北角（左上角）普通漂浮物
            {"wx": -20.0, "wy": 120.0, "kind": "normal", "bgr": (40, 215, 240)},
            # 2. 东北角（右上角）白杆球形浮标 -> 首次点弹 👋 打捞，二次点圆钮后冒绿勾 ✔
            {"wx": 920.0, "wy": 140.0, "kind": "buoy", "bgr": (235, 235, 245)},
            # 3. 地图正中腹内湾普通漂浮物（旧版空心环海会漏扫，S型全覆盖必扫到）
            {"wx": 440.0, "wy": 700.0, "kind": "normal", "bgr": (45, 130, 210)},
            # 4. 初始落入 shortage_modal_buy_diamond 投影区的漂浮物 -> 必须先微平移入中心点击并自动回正！
            {"wx": 445.0, "wy": 1275.0, "kind": "normal", "bgr": (50, 80, 225)},
            # 5. 西南侧激励广告特殊漂浮物 -> 弹出看广告弹窗，经 RewardedAdPlayerService 看完自动领奖
            {"wx": -40.0, "wy": 1250.0, "kind": "ad_floater", "bgr": (60, 190, 250)},
            # 6. 东南角（右下角）普通漂浮物
            {"wx": 930.0, "wy": 1310.0, "kind": "normal", "bgr": (220, 120, 40)},
        ],
        bounds_x=(-500.0, 500.0),
        bounds_y=(-600.0, 600.0),
    )
    ctx, bundle, store = _build_ctx_with_world(tmp_path, world)

    ad_watch_calls: list[str] = []

    def _fake_watch_ad(self: Any, *, settlement_mode: str = "modal", **_kw: Any) -> RewardedAdResult:
        ad_watch_calls.append(settlement_mode)
        world.overlay_mode = None
        return RewardedAdResult(
            status=RewardedAdStatus.REWARDED_COMPLETED,
            ad_duration_s=15.0,
            settlement_dismissed=True,
            close_clicks=1,
            detail="ok",
        )

    monkeypatch.setattr(
        "backend.vision.rewarded_ad.RewardedAdPlayerService.watch_rewarded_ad",
        _fake_watch_ad,
    )

    unit = IslandFloaterModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(
            verified=True, target_name="island.floater:scan", skipped_in_place=True
        ),
    )

    assert draft.claimed_made_progress is True
    assert draft.wake_at_ms is not None and draft.wake_at_ms >= _T0_MS + FLOATER_COOLDOWN_MS
    assert len(ad_watch_calls) == 1
    assert all(obj.get("checked") is True for obj in world.world_objects)

    # 校验 S 型拓扑：先归位西北角 -> 多行东/西往复 + 向下换行 -> 严守小步幅上限与微平移回正
    labels = [d[4] for d in world.drag_log]
    assert any("patrol_home_north_" in lbl for lbl in labels)
    assert any("patrol_home_west_" in lbl for lbl in labels)
    assert any("patrol_r0_east_" in lbl for lbl in labels)
    assert any("patrol_r1_west_" in lbl for lbl in labels)
    assert any("_down_" in lbl for lbl in labels)
    assert any("micro_pan_to_safe_center" in lbl for lbl in labels)
    assert any("micro_pan_restore_" in lbl for lbl in labels)
    assert not any(315.0 <= x <= 585.0 and 1215.0 <= y <= 1350.0 for x, y, _ in world.click_log)

    # 所有 S 型巡航单步拖拽幅度均不超过小步幅阈值（防止跳过四边 HUD 图标遮挡区）
    for x1, y1, x2, y2, lbl in world.drag_log:
        if "patrol_r" in lbl and ("_east_" in lbl or "_west_" in lbl):
            assert abs(x2 - x1) <= PATROL_STEP_H_PX + 1e-6
            assert abs(y2 - y1) <= 1e-6
        elif "patrol_r" in lbl and "_down_" in lbl:
            assert abs(y2 - y1) <= PATROL_STEP_V_PX + 1e-6
            assert abs(x2 - x1) <= 1e-6

    # 事件元数据须包含 S 型行数统计（>= 3 行覆盖全高）
    assert draft.event is not None
    assert int(draft.event.meta.get("rowsSwept", 0)) >= 3

    # 校验正交证据涵盖普通、浮标两段点与激励广告三类
    kinds = {ev.kind for ev in draft.action_evidences}
    assert "floater_collected" in kinds
    assert "floater_buoy_salvaged" in kinds
    assert "floater_ad_claimed" in kinds

    # 离场必停流且清空 stage1 视口复位缓存标记
    assert bundle.window.is_streaming() is False
    assert ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False
    rt = store.get_real_engine_runtime_state(ctx.account_id)
    assert rt["floaterNextDueAt"] == draft.wake_at_ms


def test_playfield_mad_suppresses_small_wave_shimmer_and_detects_real_pan() -> None:
    """低通高斯平滑后，静止海面细浪闪烁保持在撞边阈值以下，真实平移显著高于阈值。"""
    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(
        tpl_store,
        world_objects=[],
        bounds_x=(-500.0, 500.0),
        bounds_y=(-500.0, 500.0),
    )
    frame_a = world.render().frame_bgr
    # 模拟静止撞墙帧上的随机细白海浪闪烁（若干 18x3 白色短横线）
    frame_shimmer = frame_a.copy()
    for lx, ly in ((220, 420), (360, 560), (540, 700), (410, 920), (620, 1140), (280, 1220)):
        cv2.line(frame_shimmer, (lx, ly), (lx + 18, ly), (240, 240, 240), 2)
    assert compute_playfield_mad(frame_a, frame_shimmer) < PATROL_EDGE_MAD_THRESHOLD

    # 模拟真实单步水平平移 280px
    world.handle_drag(590.0, 820.0, 310.0, 820.0, label="test_pan")
    frame_moved = world.render().frame_bgr
    assert compute_playfield_mad(frame_a, frame_moved) >= PATROL_EDGE_MAD_THRESHOLD

    # 异常极小帧不抛 cv2.error，安全返回 0.0
    tiny = np.zeros((100, 100, 3), dtype=np.uint8)
    assert compute_playfield_mad(tiny, tiny) == 0.0

    # Issue #249：静止画面叠加全局云影亮度漂移（+10灰度）与顶部系统跑马灯横幅（y=300..400），
    # 去跑马灯去均值 MAD + 零位移相关系数仍须稳定判为静止（不空拉十余次）
    frame_cloud_marquee = np.clip(frame_a.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    cv2.rectangle(frame_cloud_marquee, (150, 300), (740, 405), (45, 35, 25), -1)
    stationary_cloud, zm_mad_cloud, corr_cloud = is_playfield_stationary(frame_a, frame_cloud_marquee)
    assert stationary_cloud is True
    assert zm_mad_cloud < PATROL_EDGE_MAD_THRESHOLD
    assert corr_cloud >= 0.70

    # 真实单步 280px 平移必须判为非静止
    stationary_moved, zm_mad_moved, _corr_moved = is_playfield_stationary(frame_a, frame_moved)
    assert stationary_moved is False
    assert zm_mad_moved >= PATROL_EDGE_MAD_THRESHOLD


def test_seabeast_pen_hole_fill_excludes_interior_creature_keeps_exterior_floater() -> None:
    """Issue #249：闭合海兽培育池围栏内部空洞自动填充；且顶/右/底实心 HUD + 左侧岛岸闭合时绝不误填东岸开阔海面。"""
    from backend.vision.floater_vision import detect_full_sea_floaters

    tpl_store = VisionTemplateStore()
    img = _make_clean_sea_hud(tpl_store)
    # 构造位于无 HUD 作业区内且宽>340、高>340 的闭合矩形围栏（模拟海兽培育池），内部保留纯蓝海水并放入鲜橙海兽
    cv2.rectangle(img, (260, 530), (660, 930), (40, 175, 235), 24)
    _draw_floater(img, 460, 730, body_bgr=(35, 130, 240))
    # 围栏外部开阔海面放置 1 个真实漂浮物
    _draw_floater(img, 460, 1120, body_bgr=(40, 215, 240))

    dets, _ = detect_full_sea_floaters(img, include_forbidden_candidates=True)
    assert len(dets) == 1
    assert abs(dets[0].cx - 460) <= 25 and abs(dets[0].cy - 1120) <= 25

    # P0 回归：顶/右/底实心 HUD 条 + 左侧基地岛屿海岸线围合整片东岸开阔海面 -> 东岸开阔海面漂浮物须 100% 检出
    east_coast = _make_clean_sea_hud(tpl_store)
    cv2.rectangle(east_coast, (0, 0), (894, 240), (65, 75, 95), -1)  # 顶 HUD
    cv2.rectangle(east_coast, (755, 210), (894, 1674), (65, 75, 95), -1)  # 右商城列 HUD
    cv2.rectangle(east_coast, (0, 1465), (894, 1674), (65, 75, 95), -1)  # 底导航 HUD
    cv2.rectangle(east_coast, (0, 220), (260, 1480), (75, 110, 145), -1)  # 左侧基地岛屿海岸线
    _draw_floater(east_coast, 460, 760, body_bgr=(40, 215, 240))
    _draw_floater(east_coast, 560, 1020, body_bgr=(50, 90, 230))
    east_dets, _ = detect_full_sea_floaters(east_coast, include_forbidden_candidates=True)
    assert len(east_dets) == 2


@pytest.mark.asyncio
async def test_rejected_seabeast_never_reclicked_across_overlapping_serpentine_rows(
    tmp_path: Path,
) -> None:
    """Issue #249：误触海兽弹出红返回面板后记入本轮跨视口去重记忆，后续重叠行/列不再重复点击海兽。"""
    from backend.engine.modules.island.floater.geometry import (
        RejectedNonFloaterMemory as _RejectedNonFloaterMemory,
    )
    from backend.engine.modules.island.floater.overlay import (
        handle_non_hud_overlay_after_click as _handle_non_hud_overlay_after_click,
    )
    from backend.vision.ports import FloaterDetection

    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(
        tpl_store,
        world_objects=[
            # 位于地图中部的海兽目标（将被多个重叠 S 行与相邻列反复经过）
            {"wx": 440.0, "wy": 720.0, "kind": "seabeast", "bgr": (65, 95, 235)},
            # 同海域另放 1 个真实普通漂浮物，确保海兽去重不会误伤远端真目标
            {"wx": 780.0, "wy": 1060.0, "kind": "normal", "bgr": (40, 215, 240)},
        ],
        bounds_x=(-300.0, 300.0),
        bounds_y=(-400.0, 400.0),
    )
    ctx, bundle, _store = _build_ctx_with_world(tmp_path, world)
    unit = IslandFloaterModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(
            verified=True, target_name="island.floater:scan", skipped_in_place=True
        ),
    )
    assert draft.claimed_made_progress is True
    # 真实漂浮物必被打捞，海兽在多行高重叠 S 型巡航中恰被首次误触 1 次后即全程去重
    assert world.world_objects[1].get("checked") is True
    assert int(world.world_objects[0].get("clicks", 0)) == 1
    red_back_clicks = [c for c in world.click_log if "retreat_red_back" in c[2]]
    assert len(red_back_clicks) == 1

    # 单元测试 _RejectedNonFloaterMemory：世界坐标微漂移（radius < dist <= 360）仍由同色 BGR 模板命中，
    # 而近距异色真实漂浮物绝不被误杀
    mem = _RejectedNonFloaterMemory(drag_gain=1.0)
    f_mem = _make_clean_sea_hud(tpl_store)
    _draw_floater(f_mem, 300, 620, body_bgr=(65, 95, 235))
    _draw_floater(f_mem, 520, 620, body_bgr=(65, 95, 235))  # 同色同形漂移 220px
    _draw_floater(f_mem, 520, 820, body_bgr=(40, 215, 240))  # 异色真漂浮物相距 297px
    det_orig = FloaterDetection(
        cx=300, cy=620, bbox=(270, 595, 330, 645), area=1500, score=0.9, ripple_ratio=0.1, sat_p90=160.0
    )
    det_same_drifted = FloaterDetection(
        cx=520, cy=620, bbox=(490, 595, 550, 645), area=1500, score=0.9, ripple_ratio=0.1, sat_p90=160.0
    )
    det_diff_color = FloaterDetection(
        cx=520, cy=820, bbox=(490, 795, 550, 845), area=1500, score=0.9, ripple_ratio=0.1, sat_p90=160.0
    )
    mem.record_rejected(f_mem, det_orig, radius_px=95.0)
    assert mem.matches(f_mem, det_same_drifted) is True
    assert mem.matches(f_mem, det_diff_color) is False

    # P1 回归：「恭喜获得」结算窗包含“海兽经验”时仍必须归类为 reward 而非误拒为 dismissed_seabeast
    world.overlay_mode = "congrats"
    bundle.ocr._resolver = lambda _bgr, _fid, roi_name, _roi: (
        [OcrLine("恭喜获得", 0.99, (250, 80, 460, 140)), OcrLine("海兽经验x100", 0.99, (250, 180, 460, 230))]
        if roi_name == "floater_overlay_body"
        else []
    )
    kind_r, ev_r, _final_r = _handle_non_hud_overlay_after_click(
        ctx,
        world.render(),
        click_pt=(440.0, 700.0),
        settle_s=0.0,
    )
    assert kind_r == "reward" and ev_r is not None and ev_r.kind == "floater_reward_claimed"


@pytest.mark.asyncio
async def test_wall_micro_pan_prevents_south_oscillation_and_salvages_corner_safe_target(
    tmp_path: Path,
) -> None:
    """PR #241 双轴审查回归：
    1. 贴北墙非禁区角落目标在微平移撞墙后不跳过，安全直点打捞且不引入北墙南偏；
    2. 贴南墙且落入付费黑名单投影区的目标微平移撞墙后不累加伪垂直回正，绝不触发南墙多行振荡。
    """
    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(
        tpl_store,
        world_objects=[
            # 贴北墙非禁区目标：cam_y=-200 时 sy=255（<= _SAFE_TOP_LIMIT_Y=260，会先试向北微平移并撞北墙）
            {"wx": 450.0, "wy": 55.0, "kind": "normal", "bgr": (40, 215, 240)},
            # 贴南墙付费黑名单目标：cam_y=+200 时 sy=1275（且 bounds_x=(-40,40) 下全程落入 shortage_modal_buy_diamond x∈[315,585]）
            {"wx": 450.0, "wy": 1475.0, "kind": "normal", "bgr": (50, 80, 225)},
        ],
        bounds_x=(-40.0, 40.0),
        bounds_y=(-200.0, 200.0),
    )
    ctx, _bundle, _store = _build_ctx_with_world(tmp_path, world)
    unit = IslandFloaterModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(
            verified=True, target_name="island.floater:scan", skipped_in_place=True
        ),
    )
    # 1. 北墙贴边非禁区目标必须安全直点打捞成功；南墙付费黑名单目标绝不被裸点
    assert world.world_objects[0].get("checked") is True
    assert world.world_objects[1].get("checked") is not True
    assert not any(315.0 <= x <= 585.0 and 1215.0 <= y <= 1350.0 for x, y, _ in world.click_log)

    # 2. 南墙撞墙后绝不反向回正拉离南墙引发振荡：总行数远小于 PATROL_MAX_ROWS
    assert draft.event is not None
    rows_swept = int(draft.event.meta.get("rowsSwept", 0))
    assert 2 <= rows_swept < PATROL_MAX_ROWS
    assert not any("micro_pan_restore_y_" in d[4] for d in world.drag_log)


@pytest.mark.asyncio
async def test_homing_abort_never_reports_verified_noop_or_writes_cooldown(
    tmp_path: Path,
) -> None:
    """PR #241 双轴审查回归：Phase 1 归位阶段采帧中断或退回失败时，0 视口扫描严禁误报 no_floater_detected 或写入 15m 冷却。"""
    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(
        tpl_store,
        world_objects=[],
        bounds_x=(-300.0, 300.0),
        bounds_y=(-300.0, 300.0),
    )
    ctx, bundle, store = _build_ctx_with_world(tmp_path, world)

    # 装备厂复位 + 初始 anchor_frame 正常，进入 Phase 1 home_north 首次采帧即抛出异常
    call_count = {"n": 0}
    orig_render = world.render

    def _fail_in_homing() -> CapturedFrame:
        call_count["n"] += 1
        # reset_stage1_equip_camera 需 2 帧 + anchor_frame 1 帧，第 4 帧进入 home_north 时失帧
        if call_count["n"] >= 4:
            raise RuntimeError("capture_lost_during_homing")
        return orig_render()

    bundle.window.capture_frame = _fail_in_homing  # type: ignore[method-assign]

    unit = IslandFloaterModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(
            verified=True, target_name="island.floater:scan", skipped_in_place=True
        ),
    )
    assert draft.verified_noop is False
    assert draft.unmet_goal_without_progress is True
    assert draft.wake_at_ms is None
    res = ctx.get_module_output("island.floater")
    assert res is not None and res.skipped_reason == "frame_capture_lost"
    rt = store.get_real_engine_runtime_state(ctx.account_id)
    assert rt.get("floaterNextDueAt") is None


@pytest.mark.asyncio
async def test_preempt_during_homing_exits_cleanly_and_invalidates_camera(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #241 双轴审查回归：Phase 1 归位途中触发软抢占应立即退出、停流并清理视口复位标记。"""
    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(
        tpl_store,
        world_objects=[],
        bounds_x=(-500.0, 500.0),
        bounds_y=(-500.0, 500.0),
    )
    ctx, bundle, _store = _build_ctx_with_world(tmp_path, world)
    monkeypatch.setattr(ctx, "should_preempt", lambda: len(world.drag_log) >= 1)

    unit = IslandFloaterModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(
            verified=True, target_name="island.floater:scan", skipped_in_place=True
        ),
    )
    assert draft.status is TaskOutcomeStatus.PREEMPTED
    assert len(world.drag_log) == 1
    assert bundle.window.is_streaming() is False
    assert ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False


@pytest.mark.asyncio
async def test_paid_hazard_popup_aborts_safely_and_zero_frames_never_reports_noop(
    tmp_path: Path,
) -> None:
    """误触含付费/皮肤弹窗时严禁点业务按钮并安全退回；0 帧采集严禁误报 verified_noop=True。"""
    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(
        tpl_store,
        world_objects=[
            {"wx": 430.0, "wy": 700.0, "kind": "paid_trap", "bgr": (60, 140, 230)},
        ],
        bounds_x=(-50.0, 50.0),
        bounds_y=(-50.0, 50.0),
    )
    ctx, _bundle, _store = _build_ctx_with_world(tmp_path, world)
    unit = IslandFloaterModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(
            verified=True, target_name="island.floater:scan", skipped_in_place=True
        ),
    )
    assert world.overlay_mode is None  # 已安全关闭退回干净 HUD
    assert draft.claimed_made_progress is False
    assert draft.unmet_goal_without_progress is True

    # 0 帧场景（流和 capture_frame 均返回 None）绝不能误报 verified_noop=no_floater_detected
    sub_dir = tmp_path / "zero_frames"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ctx0, bundle0, _ = _build_ctx_with_world(sub_dir, world)
    bundle0.window.supports_sea_patrol = False  # type: ignore[attr-defined]
    bundle0.window.next_stream_frame = lambda timeout_s=1.0: None  # type: ignore[method-assign]
    bundle0.window.capture_frame = lambda: (_ for _ in ()).throw(RuntimeError("capture_failed"))  # type: ignore[method-assign]
    draft0 = await unit.execute(
        ctx0,
        entry=EntryVerificationResult(
            verified=True, target_name="island.floater:scan", skipped_in_place=True
        ),
    )
    assert draft0.verified_noop is False
    assert draft0.unmet_goal_without_progress is True
    res0 = ctx0.get_module_output("island.floater")
    assert res0 is not None and res0.skipped_reason == "no_frames_captured"


def test_console_default_single_module_loop_allows_floater_and_resolves_wakeup(
    tmp_path: Path,
) -> None:
    """控制台默认单模块独立循环放行 `island.floater` 并按 `gather.floater` 与 1h 冷却汇聚最短唤醒。"""
    from backend.app import create_app
    from backend.engine.core.contracts import (
        CycleLoopPolicy,
        WakeupCandidate,
        WakeupQueryView,
        select_earliest_wakeup,
    )
    from backend.engine.core.loop_policy import (
        FLOATER_ALLOWED_MODULE_IDS,
    )
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig

    assert FLOATER_ALLOWED_MODULE_IDS == ("island.floater",)

    # 1. 声明式默认装配自动放行 island.floater；显式排除集可屏蔽 island.floater
    with_floater_cfg = RealSchedulerConfig.for_single_module_loop()
    assert with_floater_cfg.cycle_loop_policy is not None
    assert with_floater_cfg.cycle_loop_policy.is_module_allowed("island.floater") is True
    assert with_floater_cfg.cycle_loop_policy.is_task_allowed(
        "island.floater", "island.floater:scan"
    )

    excluded_cfg = RealSchedulerConfig.for_single_module_loop(
        excluded_module_ids=("island.floater",)
    )
    assert excluded_cfg.cycle_loop_policy is not None
    assert excluded_cfg.cycle_loop_policy.is_module_allowed("island.floater") is False

    # 2. create_app() 控制台默认主引擎放行 island.floater
    app = create_app(db_path=tmp_path / "floater_console.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None
    assert policy.is_module_allowed("island.floater") is True
    assert policy.is_task_allowed("island.floater", "island.floater:scan") is True

    # 3. 唤醒解析遵循 gather.floater 开关门控：优先依据持久化的 floaterLastScannedAt + 3h 计算，缺失时再回退 floaterNextDueAt
    assert FLOATER_COOLDOWN_MS == 3 * 60 * 60 * 1000
    now_ms = 1_781_600_000_000
    floater_due = now_ms + 5 * 60_000
    cfg_on = {"gather": {"floater": True}}
    cfg_off = {"gather": {"floater": False}}

    floater_mod = IslandFloaterModule()
    shortest_policy = CycleLoopPolicy(use_shortest_production_wakeup=True)
    cand_next = floater_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            desired_config=cfg_on,
            runtime_state={"floaterNextDueAt": floater_due},
            cycle_loop_policy=shortest_policy,
        )
    )
    assert cand_next is not None and cand_next.wake_at_ms == floater_due
    last_scanned_ms = now_ms - 5 * 60_000
    cand_last = floater_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            desired_config=cfg_on,
            runtime_state={
                "floaterLastScannedAt": last_scanned_ms,
                # 即使旧记录里残留 1h 周期写下的 floaterNextDueAt，也必须以 floaterLastScannedAt + 3h 为准
                "floaterNextDueAt": last_scanned_ms + 60 * 60_000,
            },
            cycle_loop_policy=shortest_policy,
        )
    )
    assert cand_last is not None and cand_last.wake_at_ms == last_scanned_ms + FLOATER_COOLDOWN_MS
    assert (
        floater_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                desired_config=cfg_off,
                runtime_state={"floaterNextDueAt": floater_due},
                cycle_loop_policy=shortest_policy,
            )
        )
        is None
    )

    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=now_ms + 30 * 60_000, source="factory_shortest"),
            cand_next,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == floater_due
    assert winner.source == "floater_due"


def test_open_seabeast_berth_ropes_upgrade_pin_and_center_toast_excluded() -> None:
    """实机事故回归：开放式黄黑斜条纹海兽/舰队泊位、海兽蓝色升级气泡及中屏奖励提示条均零误检，且保留外海真漂浮物。"""
    from backend.vision.floater_vision import detect_full_sea_floaters

    tpl_store = VisionTemplateStore()

    # 1. 开放式双黄黑斜条纹警戒绳泊位（东南端向开阔海面开口，无法靠闭合空洞填充）+ 泊位内海兽 + 远海真漂浮物
    img_berth = _make_clean_sea_hud(tpl_store)

    def _draw_yb_rope(im: np.ndarray, p1: tuple[int, int], p2: tuple[int, int]) -> None:
        # 交替绘制亮黄 (BGR: 35, 225, 245) 与实机深靛蓝 (BGR: 126, 70, 78) 警戒绳段 + 亮黄圆柱浮标桩
        steps = 10
        for i in range(steps):
            t0 = i / steps
            t1 = (i + 1) / steps
            q0 = (int(p1[0] + (p2[0] - p1[0]) * t0), int(p1[1] + (p2[1] - p1[1]) * t0))
            q1 = (int(p1[0] + (p2[0] - p1[0]) * t1), int(p1[1] + (p2[1] - p1[1]) * t1))
            color = (35, 225, 245) if i % 2 == 0 else (126, 70, 78)
            cv2.line(im, q0, q1, color, 16)
        cv2.circle(im, p1, 14, (35, 225, 245), -1)
        cv2.circle(im, p2, 14, (35, 225, 245), -1)

    _draw_yb_rope(img_berth, (220, 420), (500, 560))
    _draw_yb_rope(img_berth, (180, 660), (460, 800))
    # 泊位内的海兽锚/触手本体与舰队木筏（不应被检出）
    _draw_floater(img_berth, 340, 580, body_bgr=(90, 120, 210))
    # 远离泊位走廊的东南外海真实漂浮物（必须保持 100% 检出）
    _draw_floater(img_berth, 540, 1220, body_bgr=(40, 215, 240))

    dets_berth, _ = detect_full_sea_floaters(img_berth, include_forbidden_candidates=True)
    assert len(dets_berth) == 1
    assert abs(dets_berth[0].cx - 540) <= 25 and abs(dets_berth[0].cy - 1220) <= 25

    # 2. 海兽上方天蓝色升级水滴气泡（含白色曲箭头）-> 屏蔽其正下方海兽本体，保留远处真漂浮物
    img_pin = _make_clean_sea_hud(tpl_store)
    cv2.circle(img_pin, (260, 620), 34, (245, 175, 45), -1)
    cv2.rectangle(img_pin, (246, 602), (274, 636), (250, 250, 250), -1)
    _draw_floater(img_pin, 270, 725, body_bgr=(110, 130, 210))  # 气泡正下方海兽本体
    _draw_floater(img_pin, 560, 1180, body_bgr=(40, 215, 240))  # 远处真漂浮物

    dets_pin, _ = detect_full_sea_floaters(img_pin, include_forbidden_candidates=True)
    assert len(dets_pin) == 1
    assert abs(dets_pin[0].cx - 560) <= 25 and abs(dets_pin[0].cy - 1180) <= 25

    # 3. 屏幕中央深蓝灰半透明奖励提示条（如「塑料 x1」，y=695..750）-> 零误检提示条内图标/文字，保留提示条外漂浮物
    img_toast = _make_clean_sea_hud(tpl_store)
    cv2.rectangle(img_toast, (175, 696), (719, 750), (92, 65, 38), -1)
    cv2.rectangle(img_toast, (366, 704), (398, 742), (235, 195, 65), -1)
    cv2.putText(img_toast, "PLASTIC x1", (410, 735), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2)
    _draw_floater(img_toast, 510, 1120, body_bgr=(40, 215, 240))

    dets_toast, _ = detect_full_sea_floaters(img_toast, include_forbidden_candidates=True)
    assert len(dets_toast) == 1
    assert abs(dets_toast[0].cx - 510) <= 25 and abs(dets_toast[0].cy - 1120) <= 25


def test_floater_retreat_closes_trade_close_x_and_dedups_drifted_seabeast_or_fleet(
    tmp_path: Path,
) -> None:
    """实机事故回归：撤退必须验签关闭 `trade_close_x`；远征舰队面板按大半径去重，跨行 450px 漂移模板仍能命中海兽。"""
    from backend.engine.modules.island.floater.geometry import (
        RejectedNonFloaterMemory as _RejectedNonFloaterMemory,
    )
    from backend.engine.modules.island.floater.overlay import (
        handle_non_hud_overlay_after_click as _handle_non_hud_overlay_after_click,
        safe_retreat_to_clean_hud as _safe_retreat_to_clean_hud,
    )
    from backend.vision.ports import FloaterDetection

    tpl_store = VisionTemplateStore()
    world = _VirtualPanSeaWorld(tpl_store, world_objects=[])
    ctx, bundle, _store = _build_ctx_with_world(tmp_path, world)

    # 1. 误触弹出带 trade_close_x (831, 255) 的非 HUD 面板 -> _safe_retreat_to_clean_hud 必须 1 步验签关闭回干净 HUD
    trade_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(50, 56, 70))
    tpl_trade_x = tpl_store.get_ui_anchor("trade_close_x")
    assert tpl_trade_x is not None
    tx1, ty1 = 831 - tpl_trade_x.image_bgr.shape[1] // 2, 255 - tpl_trade_x.image_bgr.shape[0] // 2
    th, tw = tpl_trade_x.image_bgr.shape[:2]
    trade_modal[ty1 : ty1 + th, tx1 : tx1 + tw] = tpl_trade_x.image_bgr
    clean_after = _make_clean_sea_hud(tpl_store)

    closed_flag = [False]
    orig_click = world.handle_click

    def _handle_trade_click(x: float, y: float, label: str = "") -> None:
        orig_click(x, y, label)
        if abs(x - 831.0) <= 30.0 and abs(y - 255.0) <= 30.0:
            closed_flag[0] = True

    world.handle_click = _handle_trade_click  # type: ignore[method-assign]
    bundle.window.capture_frame = lambda: CapturedFrame(  # type: ignore[method-assign]
        frame_bgr=clean_after if closed_flag[0] else trade_modal,
        timestamp_s=1.0,
        frame_id="trade_after" if closed_flag[0] else "trade_modal",
    )

    ok_retreat, final_f = _safe_retreat_to_clean_hud(
        ctx,
        CapturedFrame(frame_bgr=trade_modal, timestamp_s=0.0, frame_id="trade_modal_0"),
        settle_s=0.0,
    )
    assert ok_retreat is True
    assert closed_flag[0] is True
    assert final_f.frame_id == "trade_after"

    # 2. 误触远征舰队面板 -> 识别为 dismissed_seabeast（享有大半径去重记忆）
    bundle.ocr._resolver = lambda _bgr, _fid, roi_name, _roi: (
        [OcrLine("远征舰队一", 0.99, (450, 120, 620, 160)), OcrLine("编组", 0.99, (380, 420, 480, 470))]
        if roi_name == "floater_overlay_body"
        else []
    )
    kind_fleet, ev_fleet, _ = _handle_non_hud_overlay_after_click(
        ctx,
        CapturedFrame(frame_bgr=trade_modal, timestamp_s=0.0, frame_id="fleet_modal"),
        click_pt=(246.0, 1147.0),
        settle_s=0.0,
    )
    assert kind_fleet == "dismissed_seabeast" and ev_fleet is None

    # 3. 跨 S 行累计漂移 450px 时，外观模板双校验仍能命中并拦截同一海兽复点
    mem = _RejectedNonFloaterMemory(drag_gain=1.0)
    f_mem = _make_clean_sea_hud(tpl_store)
    _draw_floater(f_mem, 240, 560, body_bgr=(65, 95, 235))
    _draw_floater(f_mem, 690, 560, body_bgr=(65, 95, 235))  # 跨行累计漂移 450px 的同一海兽外观
    det_orig = FloaterDetection(
        cx=240, cy=560, bbox=(210, 535, 270, 585), area=1500, score=0.9, ripple_ratio=0.1, sat_p90=160.0
    )
    det_drifted_450 = FloaterDetection(
        cx=690, cy=560, bbox=(660, 535, 720, 585), area=1500, score=0.9, ripple_ratio=0.1, sat_p90=160.0
    )
    mem.record_rejected(f_mem, det_orig, radius_px=180.0)
    assert mem.matches(f_mem, det_drifted_450) is True
