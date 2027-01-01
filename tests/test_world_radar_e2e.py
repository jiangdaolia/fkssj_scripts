"""联盟情报（`world.radar`）离线端到端回放与 41 帧实机夹具闭环测试（Issue #105）。

全量覆盖验收标准：
1. 非战斗 4 类（收集资源 / 城市三圆环探查 / 打捞宝箱 / 占领宝藏）与严格优先级（类序 + 同类橙→紫→蓝）；
2. 战斗类（击退海盗多队联合出征不动驻防队、路易斯的行踪未标定召回安全降级）；
3. 未知图标底卡 OCR 兜底（识别 `救海兽` 继续执行；完全陌生标题自动保存 1 份脱敏截图留证、同周期不重复点）；
4. 救援难民（亮绿白名单直判派兵 + 零触碰物品图标；非亮绿跳过 + 30 分钟防重入冷却与解除条件）；
5. 30 级 + 月卡纯自动领奖模式（6 子开关全关仅收割绿勾、0 派兵）；
6. 有界领奖循环（3 轮上限 / 20 枚上限让权、同坐标连续 2 次绿勾未消保护）；
7. 三类不破休眠 `WAITING_SCHEDULE`（在途 +15s / 全清 persistent / 缺油 +30min）与两种零硬编码提前唤醒；
8. 三级故障隔离（单钉跳过 / `DEGRADED` / 高危 `购买 💎` 付费子卡穿透安全熔断）；
9. 诚实快照（零无效切屏、仅实访弹窗回填观测）与单条 `"世界"` 汇总事件（0 变更不刷流水）；
10. 本地 41 帧实机脱敏夹具端到端闭环回放（CI 无 `data/` 时仅跳过本节，本机必须 0 skipped）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    ModuleRegistry,
    StandaloneTaskRunner,
    TaskExecutionContext,
    TaskOutcomeStatus,
    TaskScheduler,
    TaskState,
    WaitingReason,
)
from backend.engine.shared.world_fleet.layout import (
    FLEET_SELECT_SAFE_CLOSE_PT,
    RADAR_CLAIM_BADGE_ROI,
    RADAR_RED_BACK_PT,
    RADAR_SHORTCUT_PT,
    fleet_select_checkbox_pt,
    fleet_select_row_top,
)
from backend.engine.modules.world.radar import (
    GASOLINE_SHORTAGE_WAKE_MS,
    MARCH_WAKE_BUFFER_S,
    MAX_CLAIMS_PER_RUN,
    MAX_CLAIM_ROUNDS,
    WORLD_RADAR_MODULE_ID,
    WORLD_RADAR_TASK_ID,
    WorldRadarModule,
    WorldRadarOutput,
)
from backend.engine.modules.world.radar.vision import (
    ICON_BITMAPS,
    RADAR_REWARD_DISMISS_PT,
    RadarPinState,
    RadarQuality,
)
from backend.engine.modules.world.radar.wait import (
    RADAR_REFRESH_JITTER_MAX_MS,
    RADAR_REFRESH_JITTER_MIN_MS,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.artifacts import JsonlContextClickAuditLog, SanitizedSnapshotStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from backend.vision.world_safety import (
    RADAR_BOTTOM_CARD_COLLAPSE_PT,
    WORLD_POPUP_SCAN_ROI,
)
from tests.helpers.world_radar_fixtures import (
    load_world_radar_frames,
    register_recorded_ocr,
    requires_world_radar_fixtures,
)
from tests.helpers.world_safety_frames import (
    BLUE_BUTTON_BGR,
    hsv_to_bgr,
    make_clean_hud_frame,
    make_radar_map_frame,
    make_world_map_idle_frame,
    make_world_popup_frame,
    ocr_line,
)

STORE = VisionTemplateStore()


@dataclass
class SimPin:
    x: int
    y: int
    quality: RadarQuality
    icon_key: str  # "box"/"flag"/"horn"/"heart"/"swords"/"tools"/"unknown"
    state: RadarPinState
    bottom_title: str
    cta_word: str = "打捞"
    popup_style: str = "blue_button"  # "blue_button" | "city_ring" | "refugee" | "paid_hazard"
    recommended_power_text: str = ""
    refugee_slot_colors: tuple[tuple[int, int, int], ...] = ()
    claim_stuck: bool = False
    fail_open_card: bool = False
    turn_reward_on_select: bool = False
    refill_on_claim: list["SimPin"] = field(default_factory=list)


@dataclass
class SimFleet:
    name: str
    power_text: str
    state: str  # "空闲中" | "驻防中" | "00:16"
    checked: bool = False


class _RadarWorldSimulator:
    """确定性全链路离机模拟器：驱动 HUD ↔ 海图 ↔ 底卡 ↔ 大地图弹窗 ↔ 选队弹窗 ↔ 领奖遮罩。"""

    def __init__(
        self,
        *,
        pins: Sequence[SimPin],
        fleets: Sequence[SimFleet],
        gasoline: int = 300_000,
        refresh_text: str = "下次刷新时间 00:40:00",
        progress: int = 28,
        progress_max: int = 50,
        reward_header_text: str = "恭喜获锝",
        reward_show_footer: bool = True,
        reward_dismiss_taps: int = 1,
        reward_draw_cards: bool = False,
    ) -> None:
        self.pins: list[SimPin] = list(pins)
        self.fleets: list[SimFleet] = list(fleets)
        self.gasoline = int(gasoline)
        self.refresh_text = refresh_text
        self.refresh_at_ms: int | None = None
        self._clock: Any = None
        self.progress = int(progress)
        self.progress_max = int(progress_max)
        self.reward_header_text = reward_header_text
        self.reward_show_footer = reward_show_footer
        self.reward_dismiss_taps = max(1, int(reward_dismiss_taps))
        self.reward_draw_cards = bool(reward_draw_cards)
        self._reward_taps_left = 0

        self.screen = "hud"
        self.selected_pin: SimPin | None = None
        self.active_popup_pin: SimPin | None = None
        self.dispatch_order: list[str] = []
        self.claim_order: list[str] = []
        self.unknown_clicks: list[str] = []
        self.frame_seq = 0

        self._clean_hud = make_clean_hud_frame(STORE)
        self._world_idle = make_world_map_idle_frame(STORE)
        self._reward_overlay = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 52, 48), dtype=np.uint8)
        if reward_draw_cards:
            # 模拟实机「恭喜获得」4 张蓝/紫奖励物品卡片（易被 detect_radar_pins 误检为 selected 图钉）
            for card_x, col in (
                (80, hsv_to_bgr(111, 180, 190)),
                (265, hsv_to_bgr(135, 160, 210)),
                (476, hsv_to_bgr(135, 160, 210)),
                (687, hsv_to_bgr(135, 160, 210)),
            ):
                cv2.rectangle(self._reward_overlay, (card_x, 500), (card_x + 150, 652), col, thickness=-1)

    def _draw_pin(self, frame: np.ndarray, pin: SimPin, *, selected: bool = False) -> None:
        if selected:
            cv2.circle(frame, (pin.x, pin.y), 59, hsv_to_bgr(111, 172, 150), thickness=-1)
            return
        hsv_map = {
            RadarQuality.BLUE: (111, 168 if pin.state is not RadarPinState.IN_PROGRESS else 135, 172),
            RadarQuality.PURPLE: (130, 155 if pin.state is not RadarPinState.IN_PROGRESS else 128, 170),
            RadarQuality.ORANGE: (17, 196 if pin.state is not RadarPinState.IN_PROGRESS else 150, 180),
        }
        pts = np.array(
            [
                [pin.x - 32, pin.y - 34],
                [pin.x + 32, pin.y - 34],
                [pin.x + 41, pin.y + 8],
                [pin.x, pin.y + 44],
                [pin.x - 41, pin.y + 8],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [pts], hsv_to_bgr(*hsv_map[pin.quality]))
        iv = 200 if pin.state is RadarPinState.IN_PROGRESS else 255
        if pin.icon_key in ICON_BITMAPS:
            scaled = cv2.resize((ICON_BITMAPS[pin.icon_key].astype(np.uint8) * 255), (36, 36), interpolation=cv2.INTER_NEAREST)
            roi = frame[pin.y - 22 : pin.y + 14, pin.x - 18 : pin.x + 18]
            roi[scaled > 0] = (iv, iv, iv)
        else:
            cv2.circle(frame, (pin.x, pin.y - 4), 14, (iv, iv, iv), thickness=3)
            cv2.line(frame, (pin.x - 14, pin.y - 4), (pin.x + 14, pin.y - 4), (iv, iv, iv), thickness=3)
        if pin.state is RadarPinState.CLAIMABLE:
            bx, by = pin.x + 35, pin.y - 43
            cv2.circle(frame, (bx, by), 18, (255, 255, 255), thickness=-1)
            cv2.line(frame, (bx - 8, by), (bx - 2, by + 7), (40, 210, 50), thickness=5)
            cv2.line(frame, (bx - 2, by + 7), (bx + 9, by - 7), (40, 210, 50), thickness=5)

    def render_frame(self) -> tuple[str, np.ndarray]:
        self.frame_seq += 1
        seq = self.frame_seq
        if self.screen == "hud":
            return f"hud_{seq}", self._clean_hud.copy()
        if self.screen == "world":
            return f"world_{seq}", self._world_idle.copy()
        if self.screen == "reward":
            return f"reward_{seq}", self._reward_overlay.copy()
        if self.screen == "radar":
            has_card = self.selected_pin is not None
            frame = make_radar_map_frame(STORE, red_back=not has_card, bottom_card=has_card)
            for p in self.pins:
                self._draw_pin(frame, p, selected=(p is self.selected_pin))
            return f"radar_{seq}", frame
        if self.screen == "popup":
            assert self.active_popup_pin is not None
            pin = self.active_popup_pin
            if pin.popup_style == "paid_hazard":
                img = make_world_popup_frame(
                    card=(125, 200, 770, 960),
                    button=None,
                    buy_button=(180, 740, 400, 820),
                )
            elif pin.popup_style == "city_ring":
                img = make_world_popup_frame(card=(125, 320, 770, 960), button=None)
            elif pin.popup_style == "refugee":
                img = make_world_popup_frame(
                    card=(125, 200, 770, 960),
                    button=(318, 860, 570, 935),
                    button_bgr=BLUE_BUTTON_BGR,
                )
                for idx, bgr in enumerate(pin.refugee_slot_colors):
                    x1, x2 = ((315, 440), (455, 580), (595, 720))[idx]
                    cv2.rectangle(img, (x1 + 12, 370), (x2 - 12, 462), (90, 120, 150), thickness=-1)
                    cv2.rectangle(img, (x1 + 52, 482), (x1 + 72, 508), bgr, thickness=-1)
            else:
                img = make_world_popup_frame(
                    card=(125, 380, 770, 920),
                    button=(318, 770, 570, 862),
                    button_bgr=BLUE_BUTTON_BGR,
                )
            return f"popup_{seq}", img
        if self.screen == "fleet_select":
            img = np.full((REF_WIN_H, REF_WIN_W, 3), (235, 205, 205), dtype=np.uint8)
            for idx, fl in enumerate(self.fleets):
                top = fleet_select_row_top(idx)
                if fl.state == "空闲中":
                    if fl.checked:
                        cv2.rectangle(img, (42, top + 12), (78, top + 48), (60, 200, 60), thickness=-1)
                    else:
                        cv2.rectangle(img, (40, top + 10), (84, top + 54), (30, 30, 30), thickness=4)
            return f"fleet_select_{seq}", img
        return f"unknown_{seq}", np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)

    def _current_refresh_text(self) -> str:
        if not self.refresh_text:
            return ""
        if self.refresh_at_ms is not None and self._clock is not None:
            rem_s = max(0, int((self.refresh_at_ms - self._clock.now_ms()) // 1000))
            h, rem = divmod(rem_s, 3600)
            m, s = divmod(rem, 60)
            return f"下次刷新时间 {h:02d}:{m:02d}:{s:02d}"
        return self.refresh_text

    def ocr(self, _roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if self.screen == "radar":
            if roi_name == "radar_title":
                return [OcrLine("联盟情报7级", 0.99, (4, 4, 220, 50))]
            if roi_name == "radar_level_progress":
                return [OcrLine(f"{self.progress}/{self.progress_max}", 0.99, (150, 8, 240, 38))]
            ref_txt = self._current_refresh_text()
            if roi_name == "radar_refresh_top" and self.pins and ref_txt:
                return [OcrLine(ref_txt, 0.99, (4, 4, 300, 36))]
            if roi_name == "radar_refresh_center" and (not self.pins) and ref_txt:
                return [OcrLine(ref_txt, 0.99, (40, 25, 420, 65))]
            if roi_name == "radar_bottom_card" and self.selected_pin is not None:
                lines = [
                    OcrLine(self.selected_pin.bottom_title, 0.99, (360, 25, 560, 75)),
                    OcrLine("奖励一览", 0.99, (360, 95, 490, 128)),
                ]
                if self.selected_pin.state is RadarPinState.IN_PROGRESS:
                    lines.append(OcrLine("进行中...", 0.99, (700, 25, 830, 65)))
                return lines
            return []
        if self.screen == "reward":
            if roi_name == "world_popup_scan":
                out: list[OcrLine] = []
                if self.reward_header_text:
                    out.append(OcrLine(self.reward_header_text, 0.3, (184, 79, 538, 181)))
                if self.reward_draw_cards and self.reward_header_text:
                    # 模拟实机「恭喜获得」奖励列表中含「钻石 45」卡片（坐标在中上部，距底部关闭点 700px+）
                    out.append(OcrLine("钻石", 1.0, (226, 496, 278, 522)))
                    out.append(OcrLine("45", 1.0, (286, 434, 328, 468)))
                return out
            if roi_name == "modal_footer":
                if self.reward_show_footer or self._reward_taps_left <= 1:
                    return [OcrLine("点击空白区域关闭", 0.99, (150, 80, 370, 110))]
                return []
            return []
        if self.screen == "world":
            return self._world_bar_ocr(roi_name)
        if self.screen == "popup":
            if roi_name in ("world_gasoline", "world_fleet_bar"):
                return self._world_bar_ocr(roi_name)
            if roi_name == "world_popup_scan" and self.active_popup_pin is not None:
                pin = self.active_popup_pin
                if pin.popup_style == "paid_hazard":
                    return [
                        ocr_line("电线", WORLD_POPUP_SCAN_ROI, (250, 480, 340, 520)),
                        ocr_line("购买 240💎", WORLD_POPUP_SCAN_ROI, (210, 760, 370, 800)),
                    ]
                if pin.popup_style == "city_ring":
                    return [
                        ocr_line("城市:要塞G4", WORLD_POPUP_SCAN_ROI, (330, 340, 560, 380)),
                        ocr_line("守军", WORLD_POPUP_SCAN_ROI, (284, 1068, 348, 1104)),
                        ocr_line("宣战", WORLD_POPUP_SCAN_ROI, (404, 1068, 480, 1104)),
                        ocr_line("探查", WORLD_POPUP_SCAN_ROI, (538, 1068, 612, 1104)),
                    ]
                if pin.popup_style == "refugee":
                    return [
                        ocr_line("解救难民", WORLD_POPUP_SCAN_ROI, (150, 221, 294, 263)),
                        ocr_line("解救需求", WORLD_POPUP_SCAN_ROI, (150, 306, 252, 334)),
                        ocr_line("解救", WORLD_POPUP_SCAN_ROI, (396, 875, 494, 920)),
                    ]
                out = [
                    ocr_line(pin.bottom_title, WORLD_POPUP_SCAN_ROI, (150, 410, 340, 450)),
                    ocr_line(pin.cta_word, WORLD_POPUP_SCAN_ROI, (396, 795, 494, 840)),
                ]
                if pin.recommended_power_text:
                    out.append(ocr_line(f"推荐战力:{pin.recommended_power_text}", WORLD_POPUP_SCAN_ROI, (330, 700, 560, 740)))
                return out
            return []
        if self.screen == "fleet_select":
            if roi_name == "world_gasoline":
                return self._world_bar_ocr(roi_name)
            if roi_name == "world_popup_scan":
                lines: list[OcrLine] = [OcrLine("选择舰队", 1.0, (264, 156, 448, 208))]
                for idx, fl in enumerate(self.fleets):
                    dy = 260 * idx
                    lines.append(OcrLine(fl.name, 1.0, (160, 276 + dy, 272, 314 + dy)))
                    lines.append(OcrLine(f"{fl.power_text} {fl.state}", 0.9, (306, 271 + dy, 644, 331 + dy)))
                checked_cnt = sum(1 for fl in self.fleets if fl.checked and fl.state == "空闲中")
                cost = 500 * checked_cnt
                lines.append(OcrLine(f"{self.gasoline}/{cost}", 0.99, (474, 1054, 628, 1090)))
                lines.append(OcrLine("舰队详情", 1.0, (98, 1112, 284, 1166)))
                lines.append(OcrLine("出征", 0.99, (486, 1112, 580, 1164)))
                return lines
            return []
        return []

    def _world_bar_ocr(self, roi_name: str | None) -> list[OcrLine]:
        if roi_name == "world_gasoline":
            if self.gasoline >= 10_000:
                txt = f"{self.gasoline / 10_000:.2f}万"
            else:
                txt = str(self.gasoline)
            return [OcrLine(txt, 0.99, (4, 2, 90, 26))]
        if roi_name == "world_fleet_bar":
            lines = [OcrLine("我的舰队", 0.99, (10, 10, 90, 35))]
            for idx, fl in enumerate(self.fleets):
                cx = int(130 + 120 * idx)
                lines.append(OcrLine(fl.state, 0.99, (cx - 35, 80, cx + 35, 110)))
            return lines
        return []

    def on_click(self, x: float, y: float, label: str) -> None:
        if self.screen == "hud":
            if abs(x - RADAR_SHORTCUT_PT[0]) <= 30 and abs(y - RADAR_SHORTCUT_PT[1]) <= 30:
                self.screen = "radar"
                self.selected_pin = None
            return
        if self.screen == "world":
            if abs(x - RADAR_SHORTCUT_PT[0]) <= 30 and abs(y - RADAR_SHORTCUT_PT[1]) <= 30:
                self.screen = "radar"
                self.selected_pin = None
            elif x >= 740 and y >= 1630:
                self.screen = "hud"
            return
        if self.screen == "reward":
            if abs(x - RADAR_REWARD_DISMISS_PT[0]) <= 150 and abs(y - RADAR_REWARD_DISMISS_PT[1]) <= 150:
                self._reward_taps_left = max(0, self._reward_taps_left - 1)
                if self._reward_taps_left == 0:
                    self.screen = "radar"
            return
        if self.screen == "radar":
            if self.selected_pin is not None:
                if abs(x - self.selected_pin.x) <= 55 and abs(y - self.selected_pin.y) <= 55:
                    self.active_popup_pin = self.selected_pin
                    self.selected_pin = None
                    self.screen = "popup"
                    return
                if abs(x - RADAR_BOTTOM_CARD_COLLAPSE_PT[0]) <= 80 and abs(y - RADAR_BOTTOM_CARD_COLLAPSE_PT[1]) <= 80:
                    self.selected_pin = None
                    return
            if abs(x - RADAR_RED_BACK_PT[0]) <= 35 and abs(y - RADAR_RED_BACK_PT[1]) <= 35:
                self.screen = "hud"
                self.selected_pin = None
                return
            for p in list(self.pins):
                if abs(x - p.x) <= 45 and abs(y - p.y) <= 45:
                    if p.state is RadarPinState.CLAIMABLE:
                        if not p.claim_stuck:
                            self.pins.remove(p)
                            self.progress += 1
                            self.claim_order.append(p.bottom_title)
                            for npin in p.refill_on_claim:
                                self.pins.append(npin)
                            self.screen = "reward"
                            self._reward_taps_left = self.reward_dismiss_taps
                        return
                    if p.icon_key == "unknown":
                        self.unknown_clicks.append(p.bottom_title)
                    if p.turn_reward_on_select:
                        self.pins.remove(p)
                        self.progress += 1
                        self.claim_order.append(p.bottom_title)
                        self.screen = "reward"
                        self._reward_taps_left = self.reward_dismiss_taps
                        return
                    if p.fail_open_card:
                        return
                    self.selected_pin = p
                    return
            return
        if self.screen == "popup":
            assert self.active_popup_pin is not None
            if "world_radar:cta:" in label:
                # 打开选队弹窗：默认勾选第一支空闲舰队
                for fl in self.fleets:
                    fl.checked = False
                for fl in self.fleets:
                    if fl.state == "空闲中":
                        fl.checked = True
                        break
                self.screen = "fleet_select"
                return
            if "dismiss_" in label or x < 260:
                self.active_popup_pin = None
                self.screen = "world"
                return
            return
        if self.screen == "fleet_select":
            if abs(x - FLEET_SELECT_SAFE_CLOSE_PT[0]) <= 40 and abs(y - FLEET_SELECT_SAFE_CLOSE_PT[1]) <= 40:
                self.screen = "world"
                self.active_popup_pin = None
                return
            for idx, fl in enumerate(self.fleets):
                cx, cy = fleet_select_checkbox_pt(idx)
                if abs(x - cx) <= 30 and abs(y - cy) <= 30 and fl.state == "空闲中":
                    fl.checked = not fl.checked
                    return
            if 550 <= x <= 700 and 1270 <= y <= 1370:
                checked = [fl for fl in self.fleets if fl.checked and fl.state == "空闲中"]
                cost = 500 * len(checked)
                if checked and self.gasoline >= cost:
                    self.gasoline -= cost
                    for fl in checked:
                        fl.state = "00:16"
                        fl.checked = False
                    if self.active_popup_pin is not None:
                        self.active_popup_pin.state = RadarPinState.IN_PROGRESS
                        self.dispatch_order.append(
                            f"{self.active_popup_pin.bottom_title}({self.active_popup_pin.quality.value},k={len(checked)})"
                        )
                    self.active_popup_pin = None
                    self.screen = "world"
                return


def _mount_sim(
    tmp_path: Path,
    sim: _RadarWorldSimulator,
    *,
    radar_cfg: Mapping[str, Any] | None = None,
    power_margin_pct: int = 115,
    start_wall_ms: int = 1_765_872_000_000,
    module: WorldRadarModule | None = None,
) -> tuple[WorldRadarModule, StandaloneTaskRunner, TaskExecutionContext, Any, SanitizedSnapshotStore]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["world"]["radar"]["enabled"] = True
    if radar_cfg is not None:
        cfg["world"]["radar"].update(dict(radar_cfg))
    cfg["world"]["fleet"]["powerMarginPct"] = int(power_margin_pct)

    mod = module if module is not None else WorldRadarModule()
    reg = ModuleRegistry([mod])
    audit_path = tmp_path / "context_clicks.jsonl"
    bundle = build_offline_platform_ports(
        frames=[("hud_0", sim._clean_hud)],
        template_store=STORE,
        jitter_scale=0.0,
        start_wall_ms=start_wall_ms,
        context_audit_sink=JsonlContextClickAuditLog(audit_path),
    )
    sim._clock = bundle.clock
    if sim.refresh_text:
        from backend.engine.modules.world.radar.vision import parse_refresh_countdown_s

        init_cd = parse_refresh_countdown_s(sim.refresh_text)
        if init_cd is not None:
            sim.refresh_at_ms = start_wall_ms + init_cd * 1000

    orig_cap = bundle.window.capture_frame
    orig_clk = bundle.raw_input.click

    def _cap():
        base = orig_cap()
        fid, img = sim.render_frame()
        return type(base)(
            frame_bgr=img,
            timestamp_s=bundle.clock.now_ms() / 1000.0,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        sim.on_click(x, y, label)

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.raw_input.click = _clk  # type: ignore[method-assign]
    bundle.ocr._resolver = sim.ocr

    snap_store = SanitizedSnapshotStore(artifacts_root=tmp_path / "artifacts", clock=bundle.clock)
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=1,
        epoch="e2e-radar",
        account_name="联盟情报E2E",
        snapshot_store=snap_store,
    )
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="e2e-radar",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        ports=bundle.ports,
        safety=safety,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )
    runner = StandaloneTaskRunner(registry=reg)
    return mod, runner, ctx, bundle, snap_store


# ---------------------------------------------------------------------------
# 1. 非战斗 4 类（含城市三圆环探查）+ 严格类序/品质序 + 战斗多队联出 + 路易斯未标定降级
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_priority_non_combat_city_ring_pirate_multi_fleet_and_louis_degrade(tmp_path: Path) -> None:
    """全量优先级顺序：路易斯(未标定安全跳过) -> 击退海盗(多队联出) -> 收集资源 -> 探查敌城(三圆环) -> 其它(橙→蓝)。"""
    sim = _RadarWorldSimulator(
        pins=[
            # 未知图标 -> 底卡 OCR 识别为 `路易斯的行踪`（最高优先级，仅空闲队不够时未标定降级跳过，不动驻防队）
            SimPin(295, 668, RadarQuality.ORANGE, "unknown", RadarPinState.IDLE, "路易斯的行踪", cta_word="攻击", recommended_power_text="500万"),
            # 击退海盗：推荐战力 280万 × 115% = 322万 -> 单队 150万/234万 不够，必须两队联合出征（耗油 1000）
            SimPin(422, 810, RadarQuality.BLUE, "swords", RadarPinState.IDLE, "击退海盗", cta_word="攻击", recommended_power_text="280万"),
            # 收集资源（征收科技点）
            SimPin(668, 810, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
            # 探查敌城（城市三圆环 `探查`）
            SimPin(422, 955, RadarQuality.PURPLE, "horn", RadarPinState.IDLE, "探查敌城", cta_word="探查", popup_style="city_ring"),
            # 其它事件：蓝箱 + 橙旗（同类内橙优先于蓝）
            SimPin(545, 1098, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
            SimPin(668, 955, RadarQuality.ORANGE, "flag", RadarPinState.IDLE, "占领宝藏", cta_word="占领"),
        ],
        fleets=[
            SimFleet("舰队一", "150.16万", "空闲中"),
            SimFleet("舰队二", "234.10万", "空闲中"),
            SimFleet("舰队三", "180.00万", "驻防中"),  # 挖矿/驻防队，严禁触碰
        ],
        gasoline=300_000,
    )
    mod, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    # 先跑海盗（用两队联出）+ 路易斯（跳过不动驻防队）-> 派完两队后无空闲队即优雅停止
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert rep.pipeline_report is not None
    pipe = rep.pipeline_report
    assert pipe.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert pipe.outcome.persistent_schedule is False
    assert pipe.outcome.made_progress is True
    assert sim.dispatch_order == ["击退海盗(blue,k=2)"]
    # 路易斯跳过原因含未标定降级，且驻防舰队三保持驻防中未被召回
    out = ctx.get_module_output(WORLD_RADAR_MODULE_ID)
    assert isinstance(out, WorldRadarOutput)
    assert any("路易斯" in note and "未标定" in note for note in out.skipped_notes)
    assert sim.fleets[2].state == "驻防中"
    # 单条汇总事件投射到 "世界"
    assert pipe.outcome.event is not None
    assert pipe.outcome.event.module == "世界"
    # 验证诚实观测：路易斯与海盗实际进弹窗有 requiredPower，其余未进弹窗图钉为 None
    by_title = {it["title"]: it for it in out.radar_items}
    assert by_title["击退海盗"]["requiredPower"] == 2_800_000
    collect_item = by_title.get("征收科技点") or by_title["收集资源"]
    assert collect_item["requiredPower"] is None

    # 3 支空闲队跑非战斗 4 类：严格按 征收科技点 -> 探查敌城(城市三圆环) -> 占领宝藏(橙) -> (无空闲停止)，释放后再派 打捞宝箱(蓝)
    sim2 = _RadarWorldSimulator(
        pins=[
            SimPin(545, 1098, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
            SimPin(668, 955, RadarQuality.ORANGE, "flag", RadarPinState.IDLE, "占领宝藏", cta_word="占领"),
            SimPin(422, 955, RadarQuality.PURPLE, "horn", RadarPinState.IDLE, "探查敌城", cta_word="探查", popup_style="city_ring"),
            SimPin(668, 810, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
        ],
        fleets=[
            SimFleet("舰队一", "150.00万", "空闲中"),
            SimFleet("舰队二", "200.00万", "空闲中"),
            SimFleet("舰队三", "120.00万", "空闲中"),
        ],
    )
    _, runner2, ctx2, bundle2, _ = _mount_sim(tmp_path / "nc", sim2)
    rep2 = await runner2.run_task(WORLD_RADAR_TASK_ID, ctx2)
    assert rep2.ok is True
    assert sim2.dispatch_order == [
        "征收科技点(orange,k=1)",
        "探查敌城(purple,k=1)",
        "占领宝藏(orange,k=1)",
    ]
    # 1 支舰队归来后继续派发剩余蓝色打捞宝箱
    sim2.fleets[2].state = "空闲中"
    rep2b = await runner2.run_task(WORLD_RADAR_TASK_ID, ctx2)
    assert rep2b.ok is True
    assert sim2.dispatch_order == [
        "征收科技点(orange,k=1)",
        "探查敌城(purple,k=1)",
        "占领宝藏(orange,k=1)",
        "打捞宝箱(blue,k=1)",
    ]
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)
    bundle2.raw_input.assert_no_forbidden_clicks(STORE.calibration)


# ---------------------------------------------------------------------------
# 2. 未知图标底卡 OCR 兜底（救海兽执行 + 完全陌生标题留证跳过且同周期不重点击）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_unknown_icon_fallback_executes_known_and_snapshots_unfamiliar_once(tmp_path: Path) -> None:
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(422, 810, RadarQuality.PURPLE, "unknown", RadarPinState.IDLE, "救海兽", cta_word="解救"),
            SimPin(668, 810, RadarQuality.BLUE, "unknown", RadarPinState.IDLE, "深渊神秘商队", cta_word="打捞"),
        ],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
    )
    mod, runner, ctx, bundle, snap_store = _mount_sim(tmp_path, sim)
    rep1 = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep1.ok is True
    assert sim.dispatch_order == ["救海兽(purple,k=1)"]
    assert sim.unknown_clicks.count("深渊神秘商队") == 1
    saved_pngs = list(snap_store.snapshots_root.rglob("*.png"))
    assert len(saved_pngs) == 1  # 自动落盘 1 份脱敏现场截图留证

    # 同刷新周期第二次进入：绝不重复点击已留证跳过的陌生标题图钉
    rep2 = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep2.ok is True
    assert sim.unknown_clicks.count("深渊神秘商队") == 1


# ---------------------------------------------------------------------------
# 3. 救援难民：正向亮绿派兵 / 非亮绿跳过 + 30 分钟冷却 / 零触碰物品图标
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_refugee_bright_green_dispatches_and_non_green_skips_with_30min_cooldown(tmp_path: Path) -> None:
    green = hsv_to_bgr(58, 220, 220)
    red = hsv_to_bgr(4, 220, 220)
    start_ms = 1_765_872_000_000

    # 场景 A：全槽亮绿 -> 派兵，且严禁点击物品图标区 (315..580 × 370..465)
    sim_ok = _RadarWorldSimulator(
        pins=[
            SimPin(
                792, 520, RadarQuality.ORANGE, "heart", RadarPinState.IDLE,
                "解救难民", cta_word="解救", popup_style="refugee",
                refugee_slot_colors=(green, green),
            )
        ],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
    )
    _, runner_ok, ctx_ok, bundle_ok, _ = _mount_sim(
        tmp_path / "ref_ok", sim_ok, radar_cfg={"refugee": True}, start_wall_ms=start_ms
    )
    rep_ok = await runner_ok.run_task(WORLD_RADAR_TASK_ID, ctx_ok)
    assert rep_ok.ok is True
    assert sim_ok.dispatch_order == ["解救难民(orange,k=1)"]
    # 严禁任何点击落入难民物品图标区
    for clk in bundle_ok.raw_input.clicks:
        assert not (315 <= clk.x <= 585 and 365 <= clk.y <= 470), f"严禁点击难民物品图标: {clk}"
    bundle_ok.raw_input.assert_no_forbidden_clicks(STORE.calibration)

    # 场景 B：第 2 槽红字非亮绿 -> 安全跳过、不点解救、施加 30 分钟防重入冷却
    sim_bad = _RadarWorldSimulator(
        pins=[
            SimPin(
                792, 520, RadarQuality.BLUE, "heart", RadarPinState.IDLE,
                "解救难民", cta_word="解救", popup_style="refugee",
                refugee_slot_colors=(green, red),
            )
        ],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
    )
    mod_bad, runner_bad, ctx_bad, bundle_bad, _ = _mount_sim(
        tmp_path / "ref_bad", sim_bad, radar_cfg={"refugee": True}, start_wall_ms=start_ms
    )
    rep1 = await runner_bad.run_task(WORLD_RADAR_TASK_ID, ctx_bad)
    assert rep1.ok is True
    assert sim_bad.dispatch_order == []
    clicks_after_r1 = len(bundle_bad.raw_input.clicks)

    # 10 分钟后（仍在 30 分钟冷却内且同刷新周期）：再运行不再选中该难民图钉
    bundle_bad.clock.advance(10 * 60)
    rep2 = await runner_bad.run_task(WORLD_RADAR_TASK_ID, ctx_bad)
    assert rep2.ok is True
    new_labels = [c.label for c in bundle_bad.raw_input.clicks[clicks_after_r1:]]
    assert not any("select_pin" in lb for lb in new_labels)

    # 超过 30 分钟后冷却到期：恢复复检
    bundle_bad.clock.advance(25 * 60)
    clicks_before_r3 = len(bundle_bad.raw_input.clicks)
    rep3 = await runner_bad.run_task(WORLD_RADAR_TASK_ID, ctx_bad)
    assert rep3.ok is True
    r3_labels = [c.label for c in bundle_bad.raw_input.clicks[clicks_before_r3:]]
    assert any("select_pin" in lb for lb in r3_labels)


# ---------------------------------------------------------------------------
# 4. 30 级 + 月卡纯自动领奖模式 & 领奖 3 轮/20 枚上限与同坐标连续 2 次未消保护
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_pure_claim_mode_claims_only_and_dispatches_zero(tmp_path: Path) -> None:
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(545, 1085, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, "打捞宝箱"),
            SimPin(422, 810, RadarQuality.ORANGE, "swords", RadarPinState.IDLE, "击退海盗", cta_word="攻击"),
            SimPin(668, 810, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
        ],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
    )
    _, runner, ctx, bundle, _ = _mount_sim(
        tmp_path,
        sim,
        radar_cfg={
            "enabled": True,
            "pirate": False,
            "collectRes": False,
            "citySpy": False,
            "other": False,
            "fixed": False,
            "refugee": False,
        },
    )
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert sim.claim_order == ["打捞宝箱"]
    assert sim.dispatch_order == []
    assert not any("select_pin" in c.label for c in bundle.raw_input.clicks)


@pytest.mark.asyncio
async def test_e2e_claim_loop_enforces_3_rounds_20_cap_and_same_coord_no_change_guard(tmp_path: Path) -> None:
    # A. 连续补刷超 3 轮：最多连扫 3 轮后带着 made_progress=True 规范撤退让权
    p4 = SimPin(422, 810, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, "补刷4")
    p3 = SimPin(545, 955, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, "补刷3", refill_on_claim=[p4])
    p2 = SimPin(668, 810, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, "补刷2", refill_on_claim=[p3])
    p1 = SimPin(545, 1085, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, "初始1", refill_on_claim=[p2])
    sim_rounds = _RadarWorldSimulator(pins=[p1], fleets=[])
    _, runner_r, ctx_r, _, _ = _mount_sim(tmp_path / "rounds", sim_rounds)
    rep_r = await runner_r.run_task(WORLD_RADAR_TASK_ID, ctx_r)
    assert rep_r.ok is True and rep_r.pipeline_report is not None
    assert len(sim_rounds.claim_order) == MAX_CLAIM_ROUNDS
    assert rep_r.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_r.pipeline_report.outcome.made_progress is True
    assert len(sim_rounds.pins) == 1  # 第 4 枚留待下一轮

    # B. 单轮超 20 枚硬上限：链式补刷 22 枚，在同轮超过 20 枚即截断让权
    # 用 8 个槽位每轮 8 枚 × 3 轮 = 24 枚，测试在第 20 枚精准停手！
    coords = [(295, 668), (422, 810), (668, 810), (422, 955), (545, 955), (668, 955), (545, 1098), (792, 520)]
    wave3 = [SimPin(x, y, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, f"w3_{i}") for i, (x, y) in enumerate(coords)]
    wave2 = [
        SimPin(x, y, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, f"w2_{i}", refill_on_claim=[wave3[i]])
        for i, (x, y) in enumerate(coords)
    ]
    wave1 = [
        SimPin(x, y, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, f"w1_{i}", refill_on_claim=[wave2[i]])
        for i, (x, y) in enumerate(coords)
    ]
    sim_cap = _RadarWorldSimulator(pins=wave1, fleets=[])
    _, runner_c, ctx_c, _, _ = _mount_sim(tmp_path / "cap20", sim_cap)
    rep_c = await runner_c.run_task(WORLD_RADAR_TASK_ID, ctx_c)
    assert rep_c.ok is True and rep_c.pipeline_report is not None
    assert len(sim_cap.claim_order) == MAX_CLAIMS_PER_RUN
    assert rep_c.pipeline_report.outcome.made_progress is True

    # C. 同坐标连续 2 次点击绿勾未消：递增 no_change_attempts、告警跳过、严禁虚报 made_progress=True
    sim_stuck = _RadarWorldSimulator(
        pins=[SimPin(545, 1085, RadarQuality.BLUE, "box", RadarPinState.CLAIMABLE, "卡死箱", claim_stuck=True)],
        fleets=[],
    )
    _, runner_s, ctx_s, _, _ = _mount_sim(tmp_path / "stuck", sim_stuck)
    rep_s = await runner_s.run_task(WORLD_RADAR_TASK_ID, ctx_s)
    assert rep_s.pipeline_report is not None
    assert rep_s.pipeline_report.outcome.made_progress is False
    assert rep_s.pipeline_report.evidence.no_change_attempts == 2
    assert rep_s.pipeline_report.evidence.unmet_goal_without_progress is True


# ---------------------------------------------------------------------------
# 5. 三类 WAITING_SCHEDULE 分流、两种零硬编码提前唤醒与高危 `购买 💎` 熔断
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_three_waiting_schedules_and_two_zero_hardcode_early_wakeups(tmp_path: Path) -> None:
    start_ms = 1_765_872_000_000

    # 分流 A：0 图钉清空态 -> persistent=True, wake_at_ms = nextRefreshAt + 正向随机抖动（绝不早于刷新时间）；0 变更不发流水事件
    sim_empty = _RadarWorldSimulator(pins=[], fleets=[], refresh_text="下次刷新时间 00:05:58")
    _, runner_e, ctx_e, _, _ = _mount_sim(tmp_path / "empty", sim_empty, start_wall_ms=start_ms)
    rep_e = await runner_e.run_task(WORLD_RADAR_TASK_ID, ctx_e)
    assert rep_e.ok is True and rep_e.pipeline_report is not None
    out_e = rep_e.pipeline_report.outcome
    assert out_e.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out_e.persistent_schedule is True
    assert out_e.wake_at_ms is not None
    base_refresh_ms = start_ms + (5 * 60 + 58) * 1000
    assert base_refresh_ms + RADAR_REFRESH_JITTER_MIN_MS - 1_000 <= out_e.wake_at_ms <= base_refresh_ms + RADAR_REFRESH_JITTER_MAX_MS + 1_000
    assert out_e.wake_at_ms >= base_refresh_ms
    assert out_e.event is None  # 0 变更不刷流水

    # 分流 B：汽油 < 500 中止派兵 -> persistent=False, wake_at_ms = min(now + 30min, nextRefreshAt)
    sim_low_gas = _RadarWorldSimulator(
        pins=[SimPin(545, 1098, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞")],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
        gasoline=320,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner_g, ctx_g, _, _ = _mount_sim(tmp_path / "low_gas", sim_low_gas, start_wall_ms=start_ms)
    rep_g = await runner_g.run_task(WORLD_RADAR_TASK_ID, ctx_g)
    assert rep_g.ok is True and rep_g.pipeline_report is not None
    out_g = rep_g.pipeline_report.outcome
    assert out_g.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out_g.persistent_schedule is False
    assert out_g.wake_at_ms is not None
    assert abs(out_g.wake_at_ms - (start_ms + GASOLINE_SHORTAGE_WAKE_MS)) <= 5_000

    # 分流 C：新派在途行军 `00:16` -> persistent=False, wake_at_ms = min(now + 16s + 15s, nextRefreshAt)
    sim_march = _RadarWorldSimulator(
        pins=[SimPin(545, 1098, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞")],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner_m, ctx_m, _, _ = _mount_sim(tmp_path / "march", sim_march, start_wall_ms=start_ms)
    rep_m = await runner_m.run_task(WORLD_RADAR_TASK_ID, ctx_m)
    assert rep_m.ok is True and rep_m.pipeline_report is not None
    out_m = rep_m.pipeline_report.outcome
    assert out_m.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out_m.persistent_schedule is False
    assert out_m.wake_at_ms is not None
    assert abs(out_m.wake_at_ms - (start_ms + (16 + MARCH_WAKE_BUFFER_S) * 1000)) <= 5_000

    # 调度器零硬编码提前唤醒：① 配置热更 ② 干净 HUD 绿勾探针
    mod = WorldRadarModule()
    reg = ModuleRegistry([mod])
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["world"]["radar"]["enabled"] = True
    state_store = StateStore(tmp_path / "sched.db")
    acc = state_store.create_account(
        nickname="联盟情报唤醒测试号",
        channel="wechat_mini",
        server_name="测试区",
        server_no="S1",
        account_code="RADAR-WAKE-1",
        sort_order=1,
        engine_binding={"type": "wechat_vision", "windowTitle": "test"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(state_store)
    sim_empty2 = _RadarWorldSimulator(pins=[], fleets=[], refresh_text="下次刷新时间 01:00:00")
    _, _, task_ctx, bundle_s, _ = _mount_sim(tmp_path / "sched_sim", sim_empty2, start_wall_ms=start_ms, module=mod)
    cyc = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-radar-wake",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=sink,
        ports=bundle_s.ports,
        safety=task_ctx.safety,
        now_ms=start_ms,
        clock_fn=lambda: int(bundle_s.clock.now_ms()),
    )
    sched = TaskScheduler(registry=reg, clock_fn=lambda: int(bundle_s.clock.now_ms()))
    await sched.refresh_eligibility(cyc)
    await sched.step_once(cyc)
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.WAITING
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).reason == WaitingReason.WAITING_SCHEDULE.value
    assert sched.earliest_p0_schedule_wake_ms(now_ms=start_ms) is None  # P2 不打破休眠

    # 唤醒 ①：热更 world.fleet.powerMarginPct -> 立即转回 READY
    cfg2 = load_static_asset_bundle().clone_default_desired_config()
    cfg2["world"]["radar"]["enabled"] = True
    cfg2["world"]["fleet"]["powerMarginPct"] = 120
    await sched.apply_config_update(cyc, desired_config=cfg2)
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.READY

    # 再次进入 WAITING_SCHEDULE -> 唤醒 ②：干净 HUD 左下出现绿勾角标 -> 零硬编码提前唤醒
    await sched.step_once(cyc)
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.WAITING
    lit_hud = make_clean_hud_frame(STORE)
    x1, y1, x2, y2 = RADAR_CLAIM_BADGE_ROI
    cv2.circle(lit_hud, ((x1 + x2) // 2, (y1 + y2) // 2), 15, (60, 200, 60), thickness=-1)
    woken = sched.wake_scheduled_tasks_from_clean_hud(
        cyc,
        CapturedFrame(frame_bgr=lit_hud, timestamp_s=start_ms / 1000.0, frame_id="hud_green_badge"),
        now_ms=start_ms,
    )
    assert woken == [WORLD_RADAR_TASK_ID]
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.READY


@pytest.mark.asyncio
async def test_e2e_paid_diamond_subcard_trips_circuit_breaker_with_zero_blind_clicks(tmp_path: Path) -> None:
    """三级故障隔离（Level 3）：目标弹窗出现高危 `购买 💎` 子卡，绝不盲点退出，直接穿透安全熔断。"""
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(
                792, 520, RadarQuality.BLUE, "heart", RadarPinState.IDLE,
                "解救难民", cta_word="解救", popup_style="paid_hazard",
            )
        ],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim, radar_cfg={"refugee": True})
    with pytest.raises(CircuitBreakerTrippedError, match="高危付费子卡") as exc_info:
        await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    from backend.vision.hud_gate import FaultCode

    assert exc_info.value.breaker is not None
    assert exc_info.value.breaker.fault_code is FaultCode.PAID_HAZARD_SUBCARD
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_select_pin_without_bottom_card_open_skips_without_unknown_blacklist_or_blind_collapse(
    tmp_path: Path,
) -> None:
    """点击未知/已知图钉未展开底卡时安全跳过，严禁误记陌生标题留证、拉黑槽位或盲点 (150, 350) 收底卡。"""
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(
                280,
                520,
                RadarQuality.BLUE,
                "unknown",
                RadarPinState.IDLE,
                "路易斯的行踪",
                cta_word="攻击",
                recommended_power_text="100万",
                fail_open_card=True,
            ),
            SimPin(520, 620, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞物资", fail_open_card=True),
        ],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
    )
    module, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim, radar_cfg={"louis": True, "salvage": True})
    res = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert res.ok is True and res.pipeline_report is not None
    assert res.pipeline_report.outcome.status in (TaskOutcomeStatus.WAITING_SCHEDULE, TaskOutcomeStatus.COMPLETED)
    # 严禁落盘假陌生标题留证、严禁在底卡未展开时盲点 (150, 350) 收底卡
    assert not list(tmp_path.rglob("*radar_unknown_title*"))
    assert all((c.x, c.y) != RADAR_BOTTOM_CARD_COLLAPSE_PT for c in bundle.raw_input.clicks)
    # 行为验证未被整周期拉黑：恢复底卡展开后再跑一轮，原未知槽位可正常展开并派发
    for pin in sim.pins:
        pin.fail_open_card = False
    res2 = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert res2.ok is True and sim.dispatch_order == ["路易斯的行踪(blue,k=1)"]
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_select_pin_popping_congrats_overlay_dismisses_and_records_claim_without_unknown_skip(
    tmp_path: Path,
) -> None:
    """点击未知/已知空闲图钉恰好弹出 `恭喜获得` 遮罩时，按领奖收罩处理，绝不误记陌生标题或盲点收底卡，且后续图钉继续派发。"""
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(
                280,
                520,
                RadarQuality.BLUE,
                "unknown",
                RadarPinState.IDLE,
                "路易斯的行踪",
                turn_reward_on_select=True,
            ),
            SimPin(
                380,
                560,
                RadarQuality.BLUE,
                "box",
                RadarPinState.IDLE,
                "紧急打捞",
                turn_reward_on_select=True,
            ),
            SimPin(520, 620, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞物资", cta_word="打捞"),
        ],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim, radar_cfg={"louis": True, "salvage": True})
    res = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert res.ok is True and res.pipeline_report is not None
    assert res.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert sim.claim_order == ["路易斯的行踪", "紧急打捞"]
    assert sim.dispatch_order == ["打捞物资(blue,k=1)"]
    assert not list(tmp_path.rglob("*radar_unknown_title*"))
    # 仅关闭领奖遮罩点安全空白，未因未展开底卡盲点 (150, 350)
    assert any((c.x, c.y) == RADAR_REWARD_DISMISS_PT for c in bundle.raw_input.clicks)
    assert all((c.x, c.y) != RADAR_BOTTOM_CARD_COLLAPSE_PT for c in bundle.raw_input.clicks)
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_new_march_followed_by_gasoline_exhausted_keeps_earlier_march_wake_time(
    tmp_path: Path,
) -> None:
    """先成功派兵进入在途行军、后续图钉因汽油 < 500 触发缺油中止时，须保留更早的行军完成+15s 领奖唤醒时机。"""
    start_ms = 1_765_872_000_000
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(320, 540, RadarQuality.ORANGE, "box", RadarPinState.IDLE, "打捞物资一", cta_word="打捞"),
            SimPin(545, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞物资二", cta_word="打捞"),
        ],
        fleets=[
            SimFleet("舰队一", "150.00万", "空闲中"),
            SimFleet("舰队二", "150.00万", "空闲中"),
        ],
        gasoline=600,  # 第 1 枚耗 500 剩 100，第 2 枚触发 gasoline_exhausted
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim, start_wall_ms=start_ms)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert len(sim.dispatch_order) == 1
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.persistent_schedule is False
    assert out.wake_at_ms is not None
    # 应取更早的行军完成 + 15s（约 start_ms + 31s），绝不退回 now + 30min
    assert out.wake_at_ms < start_ms + 60_000
    assert abs(out.wake_at_ms - (start_ms + (16 + 15) * 1000)) <= 10_000
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


# ---------------------------------------------------------------------------
# 6. 本地 41 帧实机脱敏夹具端到端闭环回放（CI 无 data/ 时跳过，本机必须 0 skipped）
# ---------------------------------------------------------------------------


@requires_world_radar_fixtures
@pytest.mark.asyncio
async def test_41_fixture_frames_full_e2e_claim_and_repel_pirates_dispatch_loop(tmp_path: Path) -> None:
    """基于真实 41 帧 PNG 夹具与 Apple Vision 转录：基地进海图 -> 领奖(17->18->19) -> 选海盗(17p) -> 大地图弹窗(20) -> 选队出征(21->13) -> 回海图 -> 规范撤退回基地。"""
    all_frames = load_world_radar_frames()
    seq_state = {"cur": "01_base_clean_hud"}
    audit_path = tmp_path / "fixture_e2e_audit.jsonl"

    bundle = build_offline_platform_ports(
        frames=[("01_base_clean_hud", all_frames["01_base_clean_hud"])],
        template_store=STORE,
        jitter_scale=0.0,
        context_audit_sink=JsonlContextClickAuditLog(audit_path),
    )
    register_recorded_ocr(bundle.ocr)

    orig_cap = bundle.window.capture_frame
    orig_clk = bundle.raw_input.click

    def _cap():
        base = orig_cap()
        fid = seq_state["cur"]
        return type(base)(
            frame_bgr=all_frames[fid].copy(),
            timestamp_s=bundle.clock.now_ms() / 1000.0,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        cur = seq_state["cur"]
        if cur == "01_base_clean_hud" and "open_radar_shortcut" in label:
            seq_state["cur"] = "17_radar_pin_claimable_badge"
        elif cur == "17_radar_pin_claimable_badge" and "world_radar:claim:" in label:
            seq_state["cur"] = "18_radar_claim_reward_overlay"
        elif cur == "18_radar_claim_reward_overlay" and "dismiss_reward_overlay" in label:
            seq_state["cur"] = "16_radar_midnight_refresh_8pins_new_types"
        elif cur == "16_radar_midnight_refresh_8pins_new_types" and "select_pin" in label:
            seq_state["cur"] = "17_radar_pin_repel_pirates_selected"
        elif cur == "17_radar_pin_repel_pirates_selected" and "world_radar:go:" in label:
            seq_state["cur"] = "20_radar_repel_pirates_world_popup"
        elif cur == "20_radar_repel_pirates_world_popup" and "world_radar:cta:攻击" in label:
            seq_state["cur"] = "21_radar_repel_pirates_fleet_select"
        elif cur == "21_radar_repel_pirates_fleet_select" and "world_fleet:depart" in label:
            seq_state["cur"] = "13_world_marching_fleet_bar"
        elif cur == "13_world_marching_fleet_bar" and "reopen_radar_shortcut" in label:
            seq_state["cur"] = "15_radar_empty_zero_pins_center_timer"
        elif cur == "15_radar_empty_zero_pins_center_timer" and "withdraw:red_back" in label:
            seq_state["cur"] = "01_base_clean_hud"

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.raw_input.click = _clk  # type: ignore[method-assign]

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["world"]["radar"].update(
        {
            "enabled": True,
            "pirate": True,
            "collectRes": False,
            "citySpy": False,
            "other": False,
            "fixed": False,
            "refugee": False,
        }
    )
    mod = WorldRadarModule()
    reg = ModuleRegistry([mod])
    safety = SafetyRuntime(ports=bundle.ports, account_id=1, epoch="fixture-e2e", account_name="实机41帧回放")
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="fixture-e2e",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        ports=bundle.ports,
        safety=safety,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )
    runner = StandaloneTaskRunner(registry=reg)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert rep.pipeline_report is not None
    pipe = rep.pipeline_report
    assert pipe.outcome.made_progress is True
    assert pipe.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert pipe.outcome.persistent_schedule is False
    kinds = [ev.kind for ev in pipe.evidence.action_evidences]
    assert "world_radar_claim" in kinds
    assert "world_fleet_dispatch" in kinds
    assert seq_state["cur"] == "01_base_clean_hud"
    assert audit_path.is_file() and len(audit_path.read_text(encoding="utf-8").splitlines()) >= 4
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_claim_multi_tap_garbled_reward_overlay_with_cards_claims_all_and_continues_dispatch(
    tmp_path: Path,
) -> None:
    """实机事故回归：点第 1 个绿勾弹出 `茄喜获得`（无底部关闭文字 + 4 张奖励卡 + 需点 3 下关闭），
    须完整关闭遮罩、继续领取第 2 个绿勾并派兵，绝不将奖励卡误扫为海图提前 completed 退出。"""
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(300, 650, RadarQuality.ORANGE, "tools", RadarPinState.CLAIMABLE, "征收科技点", "征收"),
            SimPin(674, 938, RadarQuality.BLUE, "swords", RadarPinState.CLAIMABLE, "击退海盗", "攻击", "29.90万"),
            SimPin(548, 937, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收种子", "征收"),
        ],
        fleets=[SimFleet("舰队一", "327.45万", "空闲中", checked=True)],
        progress=37,
        reward_header_text="茄喜获得",
        reward_show_footer=False,
        reward_dismiss_taps=3,
        reward_draw_cards=True,
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert sim.claim_order == ["征收科技点", "击退海盗"]
    assert sim.progress == 39
    assert sim.dispatch_order == ["征收种子(orange,k=1)"]
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_claim_unrecognized_non_radar_overlay_never_pollutes_scan_or_exits_early(
    tmp_path: Path,
) -> None:
    """实机事故兜底：即使领奖遮罩标题 OCR 完全丢失（非海图态），也须安全点空白收罩回海图，绝不误扫遮罩提前完结。"""
    sim = _RadarWorldSimulator(
        pins=[
            SimPin(300, 650, RadarQuality.ORANGE, "tools", RadarPinState.CLAIMABLE, "征收科技点", "征收"),
            SimPin(674, 938, RadarQuality.BLUE, "swords", RadarPinState.CLAIMABLE, "击退海盗", "攻击", "29.90万"),
        ],
        fleets=[SimFleet("舰队一", "327.45万", "空闲中", checked=True)],
        progress=37,
        reward_header_text="",
        reward_show_footer=False,
        reward_dismiss_taps=2,
        reward_draw_cards=True,
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert sim.claim_order == ["征收科技点", "击退海盗"]
    assert sim.progress == 39
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_siren_dolphin_rescue_dispatches_via_other_switch_and_rescue_cta(tmp_path: Path) -> None:
    """实机回归：警报灯「救助海豚」属于 `world.radar.other`（救海兽），点击大地图 `救助` 按钮派最弱空闲队。"""
    sim = _RadarWorldSimulator(
        pins=[SimPin(547, 508, RadarQuality.BLUE, "siren", RadarPinState.IDLE, "救助海豚", "救助")],
        fleets=[
            SimFleet("舰队一", "327.45万", "空闲中", checked=True),
            SimFleet("舰队二", "152.89万", "空闲中", checked=False),
        ],
        progress=45,
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert sim.dispatch_order == ["救助海豚(blue,k=1)"]
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_expired_early_march_does_not_discard_active_march_timer_and_claims_tail_rewards(
    tmp_path: Path,
) -> None:
    """实机回归：多队派兵期间，第 1 队短行军(9s)先完成并变为可领奖绿勾且早先记录的完成时间已过期时，
    1) 派兵结束后须在同次会话内顺手收割新出现的绿勾；
    2) 结算唤醒时刻须采用仍在途舰队的真实未来倒计时（00:07 + buffer），绝不因早期时间戳过期回退到 75s。"""

    class _TimedRadarSim(_RadarWorldSimulator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._dispatch_seq = 0
            self._first_pin: SimPin | None = None

        def on_click(self, x: float, y: float, label: str) -> None:
            was_fs = self.screen == "fleet_select"
            active_pin = self.active_popup_pin
            prev_dispatches = len(self.dispatch_order)
            super().on_click(x, y, label)
            if was_fs and len(self.dispatch_order) > prev_dispatches:
                self._dispatch_seq += 1
                if self._dispatch_seq == 1:
                    self._first_pin = active_pin
                    # 第 1 队：短行军 00:09
                    for fl in self.fleets:
                        if fl.state == "00:16":
                            fl.state = "00:09"
                elif self._dispatch_seq == 2:
                    # 模拟两笔派兵间经过 25 秒：第 1 队已完成变绿勾且已返程空闲，第 2 队新派 00:07
                    if self._clock is not None:
                        self._clock.advance(25.0)
                    for fl in self.fleets:
                        if fl.state == "00:09":
                            fl.state = "空闲中"
                        elif fl.state == "00:16":
                            fl.state = "00:07"
                    if self._first_pin is not None:
                        self._first_pin.state = RadarPinState.CLAIMABLE

    start_ms = 1_765_872_000_000
    sim = _TimedRadarSim(
        pins=[
            SimPin(320, 540, RadarQuality.ORANGE, "swords", RadarPinState.IDLE, "击退海盗", cta_word="攻击", recommended_power_text="29.90万"),
            SimPin(545, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
        ],
        fleets=[
            SimFleet("舰队一", "182.61万", "空闲中"),
            SimFleet("舰队二", "146.38万", "空闲中"),
        ],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim, start_wall_ms=start_ms)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    # 第 1 队在派兵期间已完成，应在同次会话尾轮顺手领奖
    assert sim.claim_order == ["击退海盗"]
    assert len(sim.dispatch_order) == 2
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.wake_at_ms is not None
    end_ms = bundle.clock.now_ms()
    wake_delta_s = (out.wake_at_ms - end_ms) / 1000.0
    # 仍在途第 2 队为 00:07，海图短等 7s+宽限后唤醒等待仍紧贴真实倒计时残余，绝不退回 75s
    assert 0.5 <= wake_delta_s <= (7 + MARCH_WAKE_BUFFER_S + 3), f"wake_delta_s={wake_delta_s}"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_garrisoned_in_progress_fallback_uses_realistic_short_estimate(tmp_path: Path) -> None:
    """实机回归：当在途舰队已到达进入 `驻防中`（无 MM:SS 倒计时）时，兜底唤醒等待应贴合实机短耗时（<= 35s，而非 75s）。"""

    class _GarrisonedSim(_RadarWorldSimulator):
        def on_click(self, x: float, y: float, label: str) -> None:
            was_fs = self.screen == "fleet_select"
            prev_dispatches = len(self.dispatch_order)
            super().on_click(x, y, label)
            if was_fs and len(self.dispatch_order) > prev_dispatches:
                for fl in self.fleets:
                    if fl.state == "00:16":
                        fl.state = "驻防中"

    start_ms = 1_765_872_000_000
    sim = _GarrisonedSim(
        pins=[SimPin(545, 760, RadarQuality.PURPLE, "flag", RadarPinState.IDLE, "占领宝藏", cta_word="占领")],
        fleets=[SimFleet("舰队一", "182.61万", "空闲中")],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim, start_wall_ms=start_ms)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.wake_at_ms is not None
    wake_delta_s = (out.wake_at_ms - bundle.clock.now_ms()) / 1000.0
    assert 10.0 <= wake_delta_s <= 35.0, f"wake_delta_s={wake_delta_s}"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_multi_wave_dispatch_till_all_fleets_busy_claim_refill_and_continue(tmp_path: Path) -> None:
    """实机交互闭环：持续派兵直到 3 船全忙；若回海图时已有任务完成亮绿勾，
    自动领奖（刷出储存池新任务）且在空闲船可用时继续派兵，直至全部清完或三船全忙无绿勾。"""

    class _MultiWaveSim(_RadarWorldSimulator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._wave1_pins: list[SimPin] = []

        def on_click(self, x: float, y: float, label: str) -> None:
            was_fs = self.screen == "fleet_select"
            active_pin = self.active_popup_pin
            prev_dispatches = len(self.dispatch_order)
            super().on_click(x, y, label)
            if was_fs and len(self.dispatch_order) > prev_dispatches and active_pin is not None:
                self._wave1_pins.append(active_pin)
                # 第 3 队刚派出（3 船全忙瞬间），第 1 队恰好完成变绿勾且返程空闲
                if len(self.dispatch_order) == 3:
                    self._wave1_pins[0].state = RadarPinState.CLAIMABLE
                    self.fleets[2].state = "空闲中"

    refill_pin = SimPin(680, 520, RadarQuality.ORANGE, "box", RadarPinState.IDLE, "储存池橙箱", cta_word="打捞")
    sim = _MultiWaveSim(
        pins=[
            SimPin(
                180, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE,
                "征收科技点", cta_word="征收", refill_on_claim=(refill_pin,),
            ),
            SimPin(420, 660, RadarQuality.PURPLE, "flag", RadarPinState.IDLE, "占领宝藏", cta_word="占领"),
            SimPin(545, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
        ],
        fleets=[
            SimFleet("舰队一", "200.00万", "空闲中"),
            SimFleet("舰队二", "180.00万", "空闲中"),
            SimFleet("舰队三", "150.00万", "空闲中"),
        ],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    # 第 1 波派满 3 船 -> 领走已完成的「征收科技点」并补出「储存池橙箱」 -> 第 2 波用刚空闲的船继续派「储存池橙箱」
    assert sim.claim_order == ["征收科技点"]
    assert sim.dispatch_order == [
        "征收科技点(orange,k=1)",
        "占领宝藏(purple,k=1)",
        "打捞宝箱(blue,k=1)",
        "储存池橙箱(orange,k=1)",
    ]
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_unnavigable_go_button_skips_cleanly_without_repeating_across_waves(tmp_path: Path) -> None:
    """实机回归：若某枚图钉点击「前往」后游戏仍停留在海图底卡展开态（目标不可跳转），
    须收起底卡、给出明确跳过诊断并在后续波次剪枝，绝不重复空点同一个死图钉。"""

    class _DeadGoSim(_RadarWorldSimulator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.dead_go_clicks = 0

        def on_click(self, x: float, y: float, label: str) -> None:
            if "world_radar:go:" in label and self.selected_pin is not None and self.selected_pin.bottom_title == "死城探查":
                self.dead_go_clicks += 1
                # 模拟游戏客户端对「前往」无响应，保持海图底卡展开态
                return
            was_fs = self.screen == "fleet_select"
            active_pin = self.active_popup_pin
            prev_dispatches = len(self.dispatch_order)
            super().on_click(x, y, label)
            if was_fs and len(self.dispatch_order) > prev_dispatches and active_pin is not None:
                # 另一枚正常任务完成后触发第 2 波，检验死图钉不会被重复空点
                active_pin.state = RadarPinState.CLAIMABLE
                for fl in self.fleets:
                    fl.state = "空闲中"

    sim = _DeadGoSim(
        pins=[
            SimPin(300, 940, RadarQuality.BLUE, "horn", RadarPinState.IDLE, "死城探查", cta_word="探查", popup_style="city_ring"),
            SimPin(545, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
        ],
        fleets=[SimFleet("舰队一", "180.00万", "空闲中")],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert sim.dead_go_clicks == 1
    assert sim.dispatch_order == ["打捞宝箱(blue,k=1)"]
    assert sim.claim_order == ["打捞宝箱"]
    out = ctx.get_module_output(WORLD_RADAR_MODULE_ID)
    assert isinstance(out, WorldRadarOutput)
    assert any("探查" in note and "停留在海图" in note for note in out.skipped_notes)
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_delayed_go_transition_from_radar_bottom_card_retries_settle_and_dispatches(
    tmp_path: Path,
) -> None:
    """实机竞态回归：点「前往」后游戏切图慢半拍，首帧仍为 `radar_bottom_card`，
    稳态重抓后再切到世界目标弹窗时，须正常派兵而绝不误判为死图钉。"""

    class _DelayedGoSim(_RadarWorldSimulator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._pending_popup_renders = 0
            self._delayed_pin: SimPin | None = None

        def on_click(self, x: float, y: float, label: str) -> None:
            if "world_radar:go:" in label and self.selected_pin is not None:
                self._delayed_pin = self.selected_pin
                self._pending_popup_renders = 1  # 首帧保持 radar_bottom_card，第 2 帧切入 popup
                return
            super().on_click(x, y, label)

        def render_frame(self) -> tuple[str, np.ndarray]:
            if self._delayed_pin is not None:
                if self._pending_popup_renders > 0:
                    self._pending_popup_renders -= 1
                else:
                    self.active_popup_pin = self._delayed_pin
                    self.selected_pin = None
                    self._delayed_pin = None
                    self.screen = "popup"
            return super().render_frame()

    sim = _DelayedGoSim(
        pins=[SimPin(545, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞")],
        fleets=[SimFleet("舰队一", "180.00万", "空闲中")],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    from dataclasses import replace

    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    # 模拟真机非零稳态等待（FakeClock 瞬时推进）
    ctx.tuning = replace(ctx.tuning, post_click_settle_s=0.05)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    assert sim.dispatch_order == ["打捞宝箱(blue,k=1)"]
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_collapse_bottom_card_after_late_world_transition_recovers_without_zero_pin_exit(
    tmp_path: Path,
) -> None:
    """实机竞态回归：若点「前往」后一直滞留海图直到点 `collapse_bottom_card` 瞬间才切到大地图弹窗，
    收底卡后须验真仍在海图；发现已切出大地图时须先切回海图再扫，绝不误扫大地图为 0 图钉提前退出。"""

    class _VeryLateGoSim(_RadarWorldSimulator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._late_pin: SimPin | None = None

        def on_click(self, x: float, y: float, label: str) -> None:
            if "world_radar:go:" in label and self.selected_pin is not None and self.selected_pin.bottom_title == "探查敌城":
                self._late_pin = self.selected_pin
                return
            if label == "world_radar:collapse_bottom_card" and self._late_pin is not None:
                # 就在收底卡瞬间，游戏延迟完成了向世界大地图弹窗的切换
                self.active_popup_pin = self._late_pin
                self.selected_pin = None
                self._late_pin = None
                self.screen = "popup"
                return
            super().on_click(x, y, label)

    sim = _VeryLateGoSim(
        pins=[
            SimPin(300, 940, RadarQuality.BLUE, "horn", RadarPinState.IDLE, "探查敌城", cta_word="探查", popup_style="city_ring"),
            SimPin(545, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
        ],
        fleets=[SimFleet("舰队一", "180.00万", "空闲中")],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True
    # 绝不能因为第 1 枚竞态就把大地图误扫成 0 图钉提前退出，第 2 枚「打捞宝箱」必须正常派出
    assert sim.dispatch_order == ["打捞宝箱(blue,k=1)"]
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


def test_radar_bottom_card_collapse_point_is_outside_world_minimap_and_forbidden_zones() -> None:
    """实机事故回归：收海图底卡安全点绝不可落入世界大地图左上角小地图（x∈[0,260]×y∈[160,410]）或任何付费禁区。"""
    cx, cy = RADAR_BOTTOM_CARD_COLLAPSE_PT
    in_minimap = (0.0 <= cx <= 260.0) and (160.0 <= cy <= 410.0)
    assert not in_minimap, f"RADAR_BOTTOM_CARD_COLLAPSE_PT={RADAR_BOTTOM_CARD_COLLAPSE_PT} 落入世界小地图区域"
    assert STORE.calibration.check_forbidden_click(cx, cy) is None
