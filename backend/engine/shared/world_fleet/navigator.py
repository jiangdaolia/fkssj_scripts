"""世界共享导航器 `WorldNavigator`（Issue #104 / ADR-0013 / ADR-0014）。

1. `enter_radar_map`：从基地干净主界面（或世界大地图）单击左下快捷入口 `(65, 1255)` 一步直达全屏羊皮卷海图，
   并以视觉管线同帧多锚点正向验真（非基地 clean_hud + 非缺货弹窗 + 顶栏 `联盟情报 N级` +
   红返回 / 底卡 / 刷新倒计时强锚点），产出可直接作为 `enter()` 返回值的 `EntryVerificationResult`；
2. `select_pin`：凭 `radar_fullscreen_map` 单帧单次强上下文证明点击海图图钉展开底卡；
3. `withdraw`：按 ADR-0014 撤退四规则幂等规范撤退——首帧 `check_clean_hud` 零点击短路 → 自内向外分层收起
   二级弹窗 / 底卡 → 红返回 → 若落回世界大地图再点右下切基地安全区（`y >= 1630`）；全程 50ms 外层硬中断切片，
   硬中断原地零额外点击穿透；遇高危 `购买 💎` 子卡或未识别界面立即停手，交内核 `exit_gate` 强验真兜底；
4. `has_radar_claim_badge`：基地 / 世界左下快捷入口绿勾角标单向只读探针（有绿勾 ⇒ 必有待领奖；无绿勾不反推）。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.core.context import TaskExecutionContext
from backend.engine.shared.vision_io import (
    WORLD_POST_CLICK_SETTLE_SCALE,
    capture_frame,
    crop_roi,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_lines_abs,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click_pt,
    sleep_interruptible,
)
from backend.engine.shared.world_fleet.layout import (
    RADAR_CLAIM_BADGE_ROI,
    RADAR_RED_BACK_PT,
    RADAR_SHORTCUT_PT,
    WORLD_RETURN_TO_BASE_MIN_Y,
    WORLD_RETURN_TO_BASE_PT,
)
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import RADAR_TITLE_ROI, RadarMapVerification

RADAR_TARGET_NAME = "联盟情报海图"
WORLD_MAP_TARGET_NAME = "世界大地图"
RadarOrigin = Literal["base", "world", "radar"]

# 绿勾角标像素判别（实测：亮绿勾≈ 517 px；无角标基地 / 世界入口≈ 5 px）
_BADGE_GREEN_HSV = ((35, 100, 120), (85, 255, 255))
_BADGE_GREEN_MIN_PX = 250
_ENTRY_POLLS = 4
_ENTRY_MAX_ATTEMPTS = 2
_MAX_RETREAT_STEPS = 8
_MAX_ATTEMPTS_PER_ACTION = 2

assert WORLD_RETURN_TO_BASE_PT[1] >= WORLD_RETURN_TO_BASE_MIN_Y


@dataclass(frozen=True)
class RadarEntry:
    """进海图结果：`result` 可直接作为 `WorldRadarTask.enter()` 返回值；附入口帧与验真明细供 execute 复用。"""

    result: EntryVerificationResult
    origin: RadarOrigin | None = None
    frame: CapturedFrame | None = None
    verification: RadarMapVerification | None = None

    @property
    def level(self) -> int | None:
        return self.verification.level if self.verification is not None else None


@dataclass(frozen=True)
class WorldMapEntry:
    """进入世界大地图结果：`result` 可直接作为任务 `enter()` 返回值。"""

    result: EntryVerificationResult
    frame: CapturedFrame | None = None
    already_in_world: bool = False


@dataclass(frozen=True)
class PinSelection:
    selected: bool
    bottom_card_open: bool = False
    frame: CapturedFrame | None = None
    reason: str = ""


@dataclass(frozen=True)
class WithdrawReport:
    """规范撤退结论：`clean=False` 时附原因，最终干净 HUD 强验真与兜底由内核 `exit_gate` 负责。"""

    clean: bool
    clicks: tuple[str, ...] = ()
    reason: str = ""
    last_frame_id: str = ""
    steps: tuple[str, ...] = field(default_factory=tuple)


class WorldNavigator:
    """世界玩法共享导航器（无状态，可被各世界玩法任务复用）。"""

    # ------------------------------------------------------------------
    # 只读探针
    # ------------------------------------------------------------------

    @staticmethod
    def has_radar_claim_badge(frame: CapturedFrame | np.ndarray) -> bool:
        """左下快捷入口 `(95, 1222)` 绿勾角标探针（纯像素、零点击、单向：无绿勾不代表无可派任务）。"""
        img = frame.frame_bgr if isinstance(frame, CapturedFrame) else frame
        patch = crop_roi(img, RADAR_CLAIM_BADGE_ROI)
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(_BADGE_GREEN_HSV[0]), np.array(_BADGE_GREEN_HSV[1]))
        return int(cv2.countNonZero(mask)) >= _BADGE_GREEN_MIN_PX

    @staticmethod
    def _verify_radar(ctx: TaskExecutionContext, frame: CapturedFrame) -> RadarMapVerification | None:
        world_safety = getattr(require_ports(ctx).vision, "world_safety", None)
        verifier = getattr(world_safety, "verify_radar_fullscreen_map", None)
        if not callable(verifier):
            return None
        return verifier(frame.frame_bgr, frame_id=frame.frame_id)

    @staticmethod
    def _classify_overlay(ctx: TaskExecutionContext, frame: CapturedFrame) -> Any:
        world_safety = getattr(require_ports(ctx).vision, "world_safety", None)
        classifier = getattr(world_safety, "classify_world_overlay", None)
        if not callable(classifier):
            return None
        return classifier(frame.frame_bgr, frame_id=frame.frame_id)

    def is_world_map(self, ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
        """世界大地图（无浮层）：命中右下回基地锚点且非基地 clean_hud、非海图、无世界浮层。"""
        if is_clean_hud_frame(ctx, frame) or not match_ui_anchor(ctx, frame, "hud_return_to_base"):
            return False
        radar = self._verify_radar(ctx, frame)
        if radar is not None and radar.verified:
            return False
        return self._classify_overlay(ctx, frame) is None

    # ------------------------------------------------------------------
    # 一步进海图 + 正交进场验真
    # ------------------------------------------------------------------

    def _entry_ok(
        self, ctx: TaskExecutionContext, frame: CapturedFrame, verification: RadarMapVerification, origin: RadarOrigin
    ) -> RadarEntry:
        title = " ".join(
            ln.compact for ln in ocr_lines_abs(ctx, frame, RADAR_TITLE_ROI, roi_name="radar_title") if ln.compact
        )
        result = EntryVerificationResult.ok(
            RADAR_TARGET_NAME,
            matched_anchors=tuple(verification.anchor_scores),
            ocr_summary=title,
            frame_id=frame.frame_id,
            meta={
                "origin": origin,
                "level": verification.level,
                "anchorScores": dict(verification.anchor_scores),
                "bottomCardOpen": verification.bottom_card_open,
            },
        )
        return RadarEntry(result=result, origin=origin, frame=frame, verification=verification)

    def enter_radar_map(self, ctx: TaskExecutionContext) -> RadarEntry:
        """从基地干净主界面（或世界大地图）单击 `(65, 1255)` 一步直达全屏海图并正交验真。"""
        first = capture_frame(ctx)
        radar = self._verify_radar(ctx, first)
        if radar is not None and radar.verified:
            return self._entry_ok(ctx, first, radar, "radar")
        origin: RadarOrigin
        if is_clean_hud_frame(ctx, first):
            origin = "base"
        elif self.is_world_map(ctx, first):
            origin = "world"
        else:
            return RadarEntry(
                result=EntryVerificationResult.failed(
                    "未处于基地干净主界面或世界大地图，拒绝盲点联盟情报入口",
                    target_name=RADAR_TARGET_NAME,
                    frame_id=first.frame_id,
                ),
                frame=first,
            )
        last: CapturedFrame = first
        last_verification: RadarMapVerification | None = None
        attempts = 0
        for attempt in range(_ENTRY_MAX_ATTEMPTS):
            if attempt > 0:
                # 仅当仍停留在基地干净 HUD（或原世界大地图入口）时才允许第 2 次重试，绝不盲点未识别界面
                still_at_origin = (origin == "base" and is_clean_hud_frame(ctx, last)) or (
                    origin == "world" and self.is_world_map(ctx, last)
                )
                if not still_at_origin:
                    break
                sleep_interruptible(ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE))
            attempts += 1
            base_settle = post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
            # 真机首次点开全屏海图时图钉存在淡入动画；按提速 2x 首拍 0.35s + 多拍快轮询兼顾响应与稳定
            open_settle = max(base_settle, 0.35) if base_settle > 0.0 else 0.0
            safe_click_pt(ctx, RADAR_SHORTCUT_PT, label="world_nav:open_radar_shortcut", settle_s=open_settle)
            for poll in range(_ENTRY_POLLS):
                if poll:
                    sleep_interruptible(ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE))
                last = capture_frame(ctx)
                last_verification = self._verify_radar(ctx, last)
                if last_verification is not None and last_verification.verified:
                    return self._entry_ok(ctx, last, last_verification, origin)
        reasons = ",".join(last_verification.reasons) if last_verification is not None else "verifier_unavailable"
        return RadarEntry(
            result=EntryVerificationResult.failed(
                f"点击联盟情报入口后未验明全屏海图（{reasons}）",
                target_name=RADAR_TARGET_NAME,
                frame_id=last.frame_id,
                meta={"origin": origin, "attempts": attempts},
            ),
            origin=origin,
            frame=last,
            verification=last_verification,
        )

    def enter_world_map(self, ctx: TaskExecutionContext) -> WorldMapEntry:
        """从基地干净主界面点击右下安全区（`y >= 1630`）切至世界大地图并正交验真。"""
        first = capture_frame(ctx)
        if self.is_world_map(ctx, first):
            return WorldMapEntry(
                result=EntryVerificationResult.ok(
                    WORLD_MAP_TARGET_NAME,
                    matched_anchors=("hud_return_to_base",),
                    frame_id=first.frame_id,
                    meta={"alreadyInWorld": True},
                ),
                frame=first,
                already_in_world=True,
            )
        if not is_clean_hud_frame(ctx, first):
            return WorldMapEntry(
                result=EntryVerificationResult.failed(
                    "未处于基地干净主界面或世界大地图，拒绝盲点世界切换入口",
                    target_name=WORLD_MAP_TARGET_NAME,
                    frame_id=first.frame_id,
                ),
                frame=first,
            )
        last: CapturedFrame = first
        attempts = 0
        for attempt in range(_ENTRY_MAX_ATTEMPTS):
            if attempt > 0:
                if not is_clean_hud_frame(ctx, last):
                    break
                sleep_interruptible(ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE))
            attempts += 1
            base_settle = post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
            open_settle = max(base_settle, 0.40) if base_settle > 0.0 else 0.0
            safe_click_pt(ctx, WORLD_RETURN_TO_BASE_PT, label="world_nav:enter_world_map", settle_s=open_settle)
            for poll in range(max(_ENTRY_POLLS, 6)):
                if poll:
                    sleep_interruptible(ctx, max(post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE), 0.20) if base_settle > 0.0 else 0.0)
                last = capture_frame(ctx)
                if self.is_world_map(ctx, last):
                    return WorldMapEntry(
                        result=EntryVerificationResult.ok(
                            WORLD_MAP_TARGET_NAME,
                            matched_anchors=("hud_return_to_base",),
                            frame_id=last.frame_id,
                            meta={"attempts": attempts, "alreadyInWorld": False},
                        ),
                        frame=last,
                        already_in_world=False,
                    )
        return WorldMapEntry(
            result=EntryVerificationResult.failed(
                "点击世界切换入口后未验明世界大地图",
                target_name=WORLD_MAP_TARGET_NAME,
                frame_id=last.frame_id,
                meta={"attempts": attempts},
            ),
            frame=last,
        )

    # ------------------------------------------------------------------
    # 海图图钉选中（强上下文证明）
    # ------------------------------------------------------------------

    def select_pin(
        self, ctx: TaskExecutionContext, pin: tuple[float, float], *, frame: CapturedFrame | None = None
    ) -> PinSelection:
        """凭当前实时帧签发的 `radar_fullscreen_map` 证明单次点击图钉，并复核底卡是否展开。"""
        frm = frame if frame is not None else capture_frame(ctx)
        ports = require_ports(ctx)
        world_safety = getattr(ports.vision, "world_safety", None)
        issuer = getattr(world_safety, "issue_radar_fullscreen_map_proof", None)
        clicker = getattr(ports.input_driver, "click_with_context_proof", None)
        if not callable(issuer) or not callable(clicker):
            return PinSelection(selected=False, frame=frm, reason="视觉管线或输入驱动不支持强上下文证明点击")
        proof = issuer(frm.frame_bgr, frame_id=frm.frame_id, target=(float(pin[0]), float(pin[1])))
        if proof is None:
            return PinSelection(selected=False, frame=frm, reason="当前帧未能签发全屏海图强上下文证明")
        raise_if_interrupted(ctx)
        clicker(proof, label=f"world_nav:select_pin:{int(pin[0])},{int(pin[1])}")
        sleep_interruptible(ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE))
        after = capture_frame(ctx)
        verification = self._verify_radar(ctx, after)
        opened = bool(verification is not None and verification.verified and verification.bottom_card_open)
        return PinSelection(
            selected=True,
            bottom_card_open=opened,
            frame=after,
            reason="" if opened else "点击图钉后未观测到展开底卡",
        )

    # ------------------------------------------------------------------
    # 幂等规范撤退
    # ------------------------------------------------------------------

    def _next_retreat(
        self, ctx: TaskExecutionContext, frame: CapturedFrame
    ) -> tuple[str, tuple[float, float]] | str:
        """返回 (动作键, 点击点)；无安全动作时返回停手原因字符串。"""
        overlay = self._classify_overlay(ctx, frame)
        if overlay is not None:
            if overlay.kind == "paid_hazard_subcard" or overlay.dismiss_pt is None:
                return f"检出高危付费子卡（{overlay.detail}），绝不盲点关闭，交由 exit_gate 兜底"
            return (str(overlay.kind), (float(overlay.dismiss_pt[0]), float(overlay.dismiss_pt[1])))
        radar = self._verify_radar(ctx, frame)
        if (radar is not None and radar.verified) or match_ui_anchor(ctx, frame, "red_back_btn"):
            return ("red_back", RADAR_RED_BACK_PT)
        if match_ui_anchor(ctx, frame, "hud_return_to_base"):
            return ("world_to_base", WORLD_RETURN_TO_BASE_PT)
        return "未识别界面，停止撤退交由 exit_gate 强验真兜底"

    def withdraw(self, ctx: TaskExecutionContext, *, max_steps: int = _MAX_RETREAT_STEPS) -> WithdrawReport:
        """幂等规范撤退；外层硬中断（`OperationInterruptedError`）原样穿透且绝不追加点击。"""
        clicks: list[str] = []
        steps: list[str] = []
        attempts: Counter[str] = Counter()
        frame_id = ""
        for _ in range(max(1, int(max_steps))):
            frame = capture_frame(ctx)
            frame_id = frame.frame_id
            if is_clean_hud_frame(ctx, frame):
                return WithdrawReport(
                    clean=True, clicks=tuple(clicks), last_frame_id=frame_id, steps=tuple(steps)
                )
            action = self._next_retreat(ctx, frame)
            if isinstance(action, str):
                return WithdrawReport(
                    clean=False, clicks=tuple(clicks), reason=action, last_frame_id=frame_id, steps=tuple(steps)
                )
            key, pt = action
            if attempts[key] >= _MAX_ATTEMPTS_PER_ACTION:
                return WithdrawReport(
                    clean=False,
                    clicks=tuple(clicks),
                    reason=f"撤退动作 {key} 重复无效，交由 exit_gate 兜底",
                    last_frame_id=frame_id,
                    steps=tuple(steps),
                )
            attempts[key] += 1
            label = f"world_nav:withdraw:{key}"
            clicked_verified = False
            if key == "city_war_modal":
                ports = require_ports(ctx)
                issuer = getattr(ports.vision, "issue_modal_control_proof", None)
                click_verified = getattr(ports.input_driver, "click_verified_anchor", None)
                if callable(issuer) and callable(click_verified):
                    proof = issuer(
                        frame.frame_bgr,
                        frame_id=frame.frame_id,
                        anchor_name="modal_close_x",
                        expected_pt=pt,
                        panel_verified=True,
                    )
                    if proof is not None:
                        raise_if_interrupted(ctx)
                        click_verified(proof, label=label)
                        sleep_interruptible(ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE))
                        clicked_verified = True
            if not clicked_verified:
                safe_click_pt(ctx, pt, label=label, settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
            clicks.append(label)
            steps.append(f"{frame_id}->{key}")
            if key == "world_to_base" and post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE) > 0.0:
                # 实机世界大地图切回主城基地过场动画约 0.8~1.5s，缩短步长加快命中同时保持总等待窗口
                for _ in range(6):
                    probe = capture_frame(ctx)
                    if is_clean_hud_frame(ctx, probe):
                        return WithdrawReport(
                            clean=True,
                            clicks=tuple(clicks),
                            last_frame_id=probe.frame_id,
                            steps=tuple(steps),
                        )
                    sleep_interruptible(ctx, max(post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE), 0.20))
        return WithdrawReport(
            clean=False,
            clicks=tuple(clicks),
            reason=f"撤退超过 {max_steps} 步仍未回到干净 HUD",
            last_frame_id=frame_id,
            steps=tuple(steps),
        )


__all__ = [
    "PinSelection",
    "RadarEntry",
    "RadarOrigin",
    "WithdrawReport",
    "WorldMapEntry",
    "WorldNavigator",
]
