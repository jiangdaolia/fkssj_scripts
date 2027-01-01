"""干净 HUD 四锚点门禁、P0–P3 严格白名单消解与强制引导/未知遮挡零盲点熔断（ADR-0005 / ADR-0006）。

绝不导入任何 PyObjC / macOS 框架；全部识别与输入通过 PlatformPorts 六端口注入。
核心安全不变量：
1. 未通过干净 HUD 四锚点 + 无红返回 + 无缺货模态门禁前，绝不放行任何业务阶段任务；
2. 非 前往获取 上下文检出 NPC 对白或白色引导手指，零点击立即要求触发安全熔断；
3. P0（所需产品不足）-> P1（祝贺遮罩 / 离线收益 / 明确安全 ✕）-> P2（无 ✕ 跨天海报 今日不再弹出 + 左侧暗区）
   -> P3（红返回 / 回基地）严格按优先级消解；
4. 单次门禁封顶 6 步、连续 2 步画面无变化或防抖复检后仍未命中白名单的未知遮挡，零盲点试探点击并触发安全熔断；
5. （ADR-0013）在 P1a/P1b/P2/P2b 安全清场之后、P3 之前消解 5 类已实证零付费世界/海图浮层（海图底卡 / [i] 规则卡 / 大地图目标弹窗 /
   选择舰队左上安全外区 / 远征舰队详情下方暗区）；检出真实世界卡片内的 `购买` + 钻石/直购双特征高危付费子卡则零点击安全熔断。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

if TYPE_CHECKING:
    from backend.vision.rewarded_ad import RewardedAdPlayerService

from backend.vision.artifacts import RollingJsonlTrajectoryLogger
from backend.vision.calibration import REF_TITLE_H, VerifiedAnchorProof
from backend.vision.choice_event import detect_resident_choice_event
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.primitives import has_red_back_btn, sleep_clock_interruptible
from backend.vision.ports import (
    CapturedFrame,
    HudAnchorCheckResult,
    InterruptCheck,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)
from backend.vision.world_safety import WorldOverlayClassification

# 标准 894×1674 基准坐标系下的弹窗与引导识别 ROI
NPC_DIALOGUE_ROI: tuple[int, int, int, int] = (70, 1180, 825, 1490)
TUTORIAL_GUIDE_ROI: tuple[int, int, int, int] = (120, 480, 775, 1180)
MODAL_HEADER_ROI: tuple[int, int, int, int] = (180, 260, 720, 560)
MODAL_UPPER_HEADER_ROI: tuple[int, int, int, int] = (80, 180, 814, 420)
POSTER_BANNER_ROI: tuple[int, int, int, int] = (150, 260, 860, 580)
POSTER_LOWER_NOTE_ROI: tuple[int, int, int, int] = (150, 1200, 760, 1420)
MODAL_FOOTER_ROI: tuple[int, int, int, int] = (180, 1440, 720, 1650)
BATTLE_TIMER_ROI: tuple[int, int, int, int] = (340, 390, 555, 460)
BATTLE_CONTROLS_ROI: tuple[int, int, int, int] = (20, 1400, 880, 1605)
BATTLE_SKIP_FALLBACK_PT: tuple[float, float] = (640.0, 1515.0)
BATTLE_TIMER_RE = re.compile(r"\b0[0-5]:[0-5]\d\b")
BATTLE_CONTROL_KEYWORDS: tuple[str, ...] = ("倍速", "跳过", "可跳过战斗")
CROSS_DAY_CHECKBOX_ROI: tuple[int, int, int, int] = (220, 1550, 660, 1660)
MID_BANNER_CHECKBOX_ROI: tuple[int, int, int, int] = (220, 1050, 680, 1180)
MID_BANNER_CLOSE_X_ROI: tuple[int, int, int, int] = (810, 610, 888, 705)
MID_BANNER_CLOSE_X_FALLBACK: tuple[float, float] = (864.0, 663.0)
PROMO_CLOSE_X_ROI: tuple[int, int, int, int] = (745, 155, 865, 580)
PROMO_MODAL_TITLE_ROI: tuple[int, int, int, int] = (100, 260, 760, 720)
POSTER_BOTTOM_DIM_STRIP_ROI: tuple[int, int, int, int] = (120, 1600, 780, 1665)
POSTER_BOTTOM_DIM_MAX_MEAN_GRAY: float = 45.0
DIMMED_OVERLAY_MID_ROI: tuple[int, int, int, int] = (120, 400, 774, 1350)
DIMMED_OVERLAY_LEFT_EDGE_ROI: tuple[int, int, int, int] = (0, 400, 20, 1350)
DIMMED_OVERLAY_RIGHT_EDGE_ROI: tuple[int, int, int, int] = (874, 400, 894, 1350)

# 经实证与 9 类付费硬黑名单核验的默认白名单安全点击点（全部避开 8 类直接付费区）
SHORTAGE_CLOSE_X_FALLBACK: tuple[float, float] = (782.0, 425.0)
CONGRATS_SAFE_BLANK_PT: tuple[float, float] = (560.0, 1545.0)
CROSS_DAY_CHECKBOX_PT: tuple[float, float] = (339.0, 1632.0)
CROSS_DAY_LEFT_DIM_PT: tuple[float, float] = (180.0, 1490.0)
POSTER_BOTTOM_DIM_PT: tuple[float, float] = (560.0, 1635.0)
RED_BACK_FALLBACK_PT: tuple[float, float] = (75.0, 1565.0)
RETURN_TO_BASE_FALLBACK_PT: tuple[float, float] = (795.0, 1630.0)

NPC_DIALOGUE_KEYWORDS: tuple[str, ...] = (
    "指挥官",
    "点击建造",
    "解锁新建筑",
    "升级引导",
    "新手引导",
    "剧情对话",
    "NPC对白",
    "继续对话",
)

TUTORIAL_FINGER_KEYWORDS: tuple[str, ...] = (
    "白色引导手指",
    "引导手指",
    "白手指",
    "新手引导",
    "升级引导",
    "点击这里",
    "点击建造",
)

CONGRATS_OVERLAY_KEYWORDS: tuple[str, ...] = (
    "恭喜获得",
    "获得奖励",
    "恭喜升级",
    "锻造等级提升",
    "等级提升",
    "等級提升",
    "点击空白区域",
    "点击任意区域",
    "点击空白处",
    "点击任意位置",
    "点击屏幕继续",
    "离线收益",
    "挂机收益",
)

CROSS_DAY_NO_POPUP_KEYWORDS: tuple[str, ...] = (
    "今日不再弹出",
    "今日内不再弹出",
    "不再弹出",
    "今日不再提示",
)

PROMO_POSTER_KEYWORDS: tuple[str, ...] = (
    "首充送",
    "首充礼包",
    "首充豪礼",
    "限时礼包",
    "超值礼包",
    "特惠礼包",
    "每日特惠",
    "累充",
    "活动海报",
)

PROMO_MODAL_CLOSE_X_KEYWORDS: tuple[str, ...] = (
    "后消失",
    "后礼包消失",
    "助力礼包",
    "成长助力",
    "可购买次数",
    *PROMO_POSTER_KEYWORDS,
)

ACTIVITY_COUNTDOWN_POSTER_KEYWORDS: tuple[str, ...] = (
    "活动结束倒计时",
    "活动倒计时",
)

SAFE_CLOSE_X_ANCHOR_NAMES: tuple[str, ...] = (
    "hangup_close_x",
    "trade_close_x",
    "modal_close_x",
)


class FaultCode(str, Enum):
    """安全熔断与局部降级标准错误码。"""

    UNKNOWN_BLOCKING_MODAL = "UNKNOWN_BLOCKING_MODAL"
    HUD_GATE_MAX_STEPS_EXCEEDED = "HUD_GATE_MAX_STEPS_EXCEEDED"
    HUD_GATE_NO_FRAME_CHANGE = "HUD_GATE_NO_FRAME_CHANGE"
    FORCED_TUTORIAL_GUIDE = "FORCED_TUTORIAL_GUIDE"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    WINDOW_LOST_TIMEOUT = "WINDOW_LOST_TIMEOUT"
    WINDOW_FOREGROUND_FAILED = "WINDOW_FOREGROUND_FAILED"
    WINDOW_GEOMETRY_INVALID = "WINDOW_GEOMETRY_INVALID"
    RECONNECT_EXHAUSTED = "RECONNECT_EXHAUSTED"
    BUILDING_LOCATION_DEGRADED = "BUILDING_LOCATION_DEGRADED"
    PAID_HAZARD_SUBCARD = "PAID_HAZARD_SUBCARD"
    AD_EXTERNAL_JUMP = "AD_EXTERNAL_JUMP"
    FORBIDDEN_CLICK_BLOCKED = "FORBIDDEN_CLICK_BLOCKED"


@dataclass(frozen=True)
class HudGateConfig:
    """干净 HUD 门禁与分级消解参数（封顶 6 步、连续 2 步无变化熔断）。"""

    max_steps: int = 6
    max_unchanged_steps: int = 2
    debounce_delay_s: float = 0.35
    post_click_settle_s: float = 0.30
    sub_click_delay_s: float = 0.12
    frame_diff_threshold: float = 1.5
    wait_slice_s: float = 0.05
    battle_wait_timeout_s: float = 30.0
    battle_poll_interval_s: float = 1.0
    battle_skip_max_clicks: int = 3

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.max_unchanged_steps < 1:
            raise ValueError(
                f"max_unchanged_steps must be >= 1, got {self.max_unchanged_steps}"
            )
        if self.battle_wait_timeout_s < 0.0:
            raise ValueError(
                f"battle_wait_timeout_s must be >= 0, got {self.battle_wait_timeout_s}"
            )
        if self.battle_poll_interval_s <= 0.0:
            raise ValueError(
                f"battle_poll_interval_s must be > 0, got {self.battle_poll_interval_s}"
            )
        if self.battle_skip_max_clicks < 0:
            raise ValueError(
                f"battle_skip_max_clicks must be >= 0, got {self.battle_skip_max_clicks}"
            )


@dataclass(frozen=True)
class GateResolutionAction:
    """单步 P0–P3 白名单消解审计记录。"""

    step: int
    priority: Literal["P0", "P1", "P2", "P3"]
    action: str
    coords: tuple[tuple[float, float], ...]
    frame_id: str
    detail: str = ""


class _PaidHazardDetected(Exception):
    """内部信号：当前帧检出高危 `购买 💎` 付费子卡，立即零点击安全熔断。"""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True)
class HudGateResult:
    """干净 HUD 门禁执行结果。"""

    passed: bool
    steps_taken: int
    actions: tuple[GateResolutionAction, ...] = ()
    requires_circuit_breaker: bool = False
    fault_code: FaultCode | None = None
    reason: str = ""
    last_frame: CapturedFrame | None = None
    hud_check: HudAnchorCheckResult | None = None
    recovery_kind: str = ""


def compute_canvas_frame_mad(
    prev_frame_ref: np.ndarray, curr_frame_ref: np.ndarray
) -> float:
    """计算两帧基准 9:16 游戏画布区（去除顶栏）的平均绝对像素差，用于判断点击后画面是否变化。"""
    if prev_frame_ref.shape != curr_frame_ref.shape:
        return 255.0
    prev_canvas = prev_frame_ref[REF_TITLE_H:, :].astype(np.int16)
    curr_canvas = curr_frame_ref[REF_TITLE_H:, :].astype(np.int16)
    if prev_canvas.size == 0:
        return 0.0
    return float(np.mean(np.abs(prev_canvas - curr_canvas)))


class HudGate:
    """基地干净 HUD 四锚点门禁与 P0–P3 严格白名单消解器（含 5 类世界/海图零付费浮层确定性清场）。"""

    def __init__(
        self,
        ports: PlatformPorts,
        *,
        config: HudGateConfig | None = None,
        interrupt_check: InterruptCheck | None = None,
        trajectory_logger: RollingJsonlTrajectoryLogger | None = None,
        rewarded_ad_player: RewardedAdPlayerService | None = None,
    ) -> None:
        self.ports = ports
        self.config = HudGateConfig() if config is None else config
        self._explicit_interrupt_check = interrupt_check
        self._trajectory = trajectory_logger
        self._rewarded_ad_player = rewarded_ad_player

    def _get_rewarded_ad_player(self) -> RewardedAdPlayerService:
        if self._rewarded_ad_player is None:
            from backend.vision.rewarded_ad import RewardedAdPlayerService

            self._rewarded_ad_player = RewardedAdPlayerService(self.ports)
        return self._rewarded_ad_player

    # ------------------------------------------------------------------
    # Interrupt & Input helpers
    # ------------------------------------------------------------------

    def _check_interrupt(self) -> str | None:
        if self._explicit_interrupt_check is not None:
            reason = self._explicit_interrupt_check()
            if reason is not None:
                return reason
        monitor = self.ports.activity_monitor
        if monitor.is_emergency_stopped():
            return "emergency_stop"
        ev = monitor.poll_interrupt()
        if ev is not None:
            return ev.kind
        return None

    def _raise_if_interrupted(self) -> None:
        reason = self._check_interrupt()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    def _sleep_interruptible(self, duration_s: float) -> None:
        sleep_clock_interruptible(
            self.ports.clock,
            duration_s,
            interrupt_check=self._check_interrupt,
            slice_s=self.config.wait_slice_s,
        )

    def _click_safe(self, x: float, y: float, *, label: str) -> None:
        self._raise_if_interrupted()
        self.ports.input_driver.click(x, y, label=label)

    def _click_verified_proof(
        self,
        proof: VerifiedAnchorProof,
        *,
        label: str,
    ) -> None:
        self._raise_if_interrupted()
        driver = self.ports.input_driver
        if isinstance(driver, HumanizedInputDriver):
            driver.click_verified_anchor(proof, label=label)
        else:
            record_verified = getattr(driver, "record_verified_click", None)
            if callable(record_verified):
                record_verified(proof.x, proof.y, proof=proof, label=label)
            else:
                driver.click(
                    proof.x,
                    proof.y,
                    label=f"verified_anchor:{proof.anchor_name}:{proof.frame_id}|{label}",
                )

    def _issue_modal_proof(
        self,
        frame: CapturedFrame,
        *,
        anchor_name: str,
        expected_pt: tuple[float, float] | None = None,
        panel_verified: bool = False,
    ) -> VerifiedAnchorProof | None:
        issuer = getattr(self.ports.vision, "issue_modal_control_proof", None)
        if callable(issuer):
            return issuer(
                frame.frame_bgr,
                frame_id=frame.frame_id,
                anchor_name=anchor_name,
                expected_pt=expected_pt,
                panel_verified=panel_verified,
            )
        return None

    @staticmethod
    def _locate_mid_banner_close_x(frame_bgr: np.ndarray) -> tuple[float, float]:
        """定位居中活动横幅弹窗右上角白色圆形 ✕ 中心；未检出足够高亮白像素时回退标定坐标。"""
        x1, y1, x2, y2 = MID_BANNER_CLOSE_X_ROI
        h, w = frame_bgr.shape[:2]
        cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
        cx2, cy2 = max(cx1, min(w, x2)), max(cy1, min(h, y2))
        if cx2 > cx1 and cy2 > cy1 and frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
            roi = frame_bgr[cy1:cy2, cx1:cx2]
            white_mask = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
            ys, xs = np.where(white_mask)
            if len(xs) >= 300:
                cx = float(cx1 + xs.mean())
                cy = float(cy1 + ys.mean())
                # 严守 8 类直接付费红线：避开 trial_sweep_diamond_btn (x2=855 + 8px 边距)
                if cx < 864.0 and float(cx1 + xs.max()) >= 864.0:
                    cx = 864.0
                return (cx, cy)
        return MID_BANNER_CLOSE_X_FALLBACK

    @staticmethod
    def _locate_promo_modal_close_x(frame_bgr: np.ndarray) -> tuple[float, float] | None:
        """基于几何 X 形状在弹窗右上角定位白色关闭 ✕ 中心（不依赖具体弹窗底图模板）。"""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return None
        x1, y1, x2, y2 = PROMO_CLOSE_X_ROI
        h, w = frame_bgr.shape[:2]
        cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
        cx2, cy2 = max(cx1, min(w, x2)), max(cy1, min(h, y2))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        roi = frame_bgr[cy1:cy2, cx1:cx2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 210)).astype(np.uint8)
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        best_score = -1.0
        best_pt: tuple[float, float] | None = None
        for i in range(1, n_labels):
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if not (28 <= bw <= 65 and 28 <= bh <= 65 and 500 <= area <= 2600):
                continue
            aspect = bw / max(1, bh)
            if not (0.8 <= aspect <= 1.25):
                continue
            comp = (labels[by : by + bh, bx : bx + bw] == i).astype(np.float32)
            grid = cv2.resize(comp, (5, 5), interpolation=cv2.INTER_AREA)
            diag_score = float(
                (grid[0, 0] + grid[0, 4] + grid[4, 0] + grid[4, 4] + grid[2, 2]) / 5.0
            )
            card_score = float((grid[0, 2] + grid[4, 2] + grid[2, 0] + grid[2, 4]) / 4.0)
            score = diag_score - card_score
            if diag_score >= 0.55 and card_score <= 0.15 and score >= 0.45 and score > best_score:
                best_score = score
                best_pt = (float(cx1 + centroids[i][0]), float(cy1 + centroids[i][1]))
        return best_pt

    @staticmethod
    def _is_bottom_margin_dimmed(frame_bgr: np.ndarray) -> bool:
        """核验底部遮罩外缘暗区（y=1600..1665）处于低亮度昏暗状态，排斥普通亮色页面误判。"""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return False
        x1, y1, x2, y2 = POSTER_BOTTOM_DIM_STRIP_ROI
        h, w = frame_bgr.shape[:2]
        cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
        cx2, cy2 = max(cx1, min(w, x2)), max(cy1, min(h, y2))
        if cx2 <= cx1 or cy2 <= cy1:
            return False
        gray = cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) <= POSTER_BOTTOM_DIM_MAX_MEAN_GRAY

    @staticmethod
    def _measure_dimmed_overlay_structure(
        frame_bgr: np.ndarray,
    ) -> tuple[float, float, float, float, float] | None:
        """量化评估暗化遮罩弹窗/全屏海报的边缘暗区与中央卡片亮度/纹理对比结构。"""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return None
        h, w = frame_bgr.shape[:2]
        if h < POSTER_BOTTOM_DIM_STRIP_ROI[3] or w < DIMMED_OVERLAY_RIGHT_EDGE_ROI[2]:
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        bx1, by1, bx2, by2 = POSTER_BOTTOM_DIM_STRIP_ROI
        mx1, my1, mx2, my2 = DIMMED_OVERLAY_MID_ROI
        lx1, ly1, lx2, ly2 = DIMMED_OVERLAY_LEFT_EDGE_ROI
        rx1, ry1, rx2, ry2 = DIMMED_OVERLAY_RIGHT_EDGE_ROI
        bot = gray[by1:by2, bx1:bx2]
        mid = gray[my1:my2, mx1:mx2]
        left_edge = gray[ly1:ly2, lx1:lx2]
        right_edge = gray[ry1:ry2, rx1:rx2]
        bot_mean = float(bot.mean())
        bot_p90 = float(np.percentile(bot, 90))
        edges_mean = float((left_edge.mean() + right_edge.mean()) / 2.0)
        mid_mean = float(mid.mean())
        mid_std = float(mid.std())
        return (bot_mean, bot_p90, edges_mean, mid_mean, mid_std)

    @classmethod
    def _has_dimmed_modal_frame(cls, frame_bgr: np.ndarray) -> bool:
        """判定是否具备「暗化遮罩边缘 + 有内容中央弹窗卡片」结构（排斥黑屏、纯色帧与亮色常驻页）。"""
        metrics = cls._measure_dimmed_overlay_structure(frame_bgr)
        if metrics is None:
            return False
        bot_mean, bot_p90, edges_mean, mid_mean, mid_std = metrics
        return (
            bot_mean <= 42.0
            and bot_p90 <= 55.0
            and edges_mean <= 45.0
            and mid_mean >= 60.0
            and mid_std >= 22.0
        )

    @classmethod
    def _has_dimmed_poster_backdrop(cls, frame_bgr: np.ndarray) -> bool:
        """更严格的「无 ✕ 全屏暗边遮罩海报」结构判据：底部与左右边强暗化 + 中央丰富海报纹理。"""
        metrics = cls._measure_dimmed_overlay_structure(frame_bgr)
        if metrics is None:
            return False
        bot_mean, bot_p90, edges_mean, mid_mean, mid_std = metrics
        return (
            bot_mean <= 28.0
            and bot_p90 <= 38.0
            and edges_mean <= 38.0
            and mid_mean >= 75.0
            and mid_std >= 30.0
        )

    def _safe_ocr_text(
        self,
        frame: CapturedFrame,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str,
    ) -> tuple[str, list[OcrLine]]:
        try:
            lines = self.ports.vision.ocr_roi(
                frame.frame_bgr,
                roi,
                frame_id=frame.frame_id,
                roi_name=roi_name,
            )
        except RuntimeError:
            return "", []
        return "".join(line.text for line in lines), lines

    def _safe_match_anchor(self, frame: CapturedFrame, anchor_name: str):
        try:
            return self.ports.vision.match_ui_anchor(frame.frame_bgr, anchor_name)
        except KeyError:
            return None

    def _classify_world_overlay(
        self, frame: CapturedFrame
    ) -> WorldOverlayClassification | None:
        world_safety = getattr(self.ports.vision, "world_safety", None)
        classifier = getattr(world_safety, "classify_world_overlay", None)
        if not callable(classifier):
            return None
        return classifier(frame.frame_bgr, frame_id=frame.frame_id)

    def _paid_hazard_breaker(
        self,
        *,
        frame: CapturedFrame,
        actions: list[GateResolutionAction],
        detail: str,
        account_id: int | None,
        epoch: str,
        stage: str,
    ) -> HudGateResult:
        reason = f"检出高危付费子卡（{detail}），严禁走普通大地图弹窗退路，零点击触发安全熔断"
        self._log_trajectory(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action="paid_hazard_subcard",
            outcome="circuit_breaker",
            detail=reason,
            meta={"frameId": frame.frame_id, "steps": len(actions)},
        )
        return HudGateResult(
            passed=False,
            steps_taken=len(actions),
            actions=tuple(actions),
            requires_circuit_breaker=True,
            fault_code=FaultCode.PAID_HAZARD_SUBCARD,
            reason=reason,
            last_frame=frame,
        )

    def _ad_external_jump_breaker(
        self,
        *,
        frame: CapturedFrame,
        actions: list[GateResolutionAction],
        reason: str,
        account_id: int | None,
        epoch: str,
        stage: str,
        hud_check: HudAnchorCheckResult | None = None,
    ) -> HudGateResult:
        self._log_trajectory(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action="ad_external_jump",
            outcome="circuit_breaker",
            detail=reason,
            meta={"frameId": frame.frame_id, "steps": len(actions)},
        )
        return HudGateResult(
            passed=False,
            steps_taken=len(actions),
            actions=tuple(actions),
            requires_circuit_breaker=True,
            fault_code=FaultCode.AD_EXTERNAL_JUMP,
            reason=reason,
            last_frame=frame,
            hud_check=hud_check,
        )

    def _log_trajectory(
        self,
        *,
        account_id: int | None,
        epoch: str,
        stage: str,
        action: str,
        outcome: str,
        detail: str = "",
        meta: dict | None = None,
    ) -> None:
        if self._trajectory is None or account_id is None:
            return
        self._trajectory.record_step(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action=action,
            outcome=outcome,
            detail=detail,
            meta=meta,
        )

    # ------------------------------------------------------------------
    # Classifiers (Forced Tutorial & P0-P3 Whitelist)
    # ------------------------------------------------------------------

    def detect_forced_tutorial(
        self,
        frame: CapturedFrame,
        *,
        in_go_get_context: bool = False,
    ) -> str | None:
        """非 前往获取 上下文中检测升级强制引导（NPC 对白框或白色引导手指）；命中返回原因文案。"""
        if in_go_get_context:
            return None

        # 1. 可选白手指模板匹配（如本机覆盖库或种子库提供了 white_guide_finger）
        finger_match = self._safe_match_anchor(frame, "white_guide_finger")
        if finger_match is not None and finger_match.matched:
            return f"检测到白色引导手指模板（score={finger_match.score:.2f}）"

        # 2. 底部 NPC 对白框 OCR 检测
        npc_text, _ = self._safe_ocr_text(
            frame, NPC_DIALOGUE_ROI, roi_name="npc_dialogue"
        )
        if npc_text:
            for kw in NPC_DIALOGUE_KEYWORDS:
                if kw in npc_text:
                    return f"检测到升级强制引导 NPC 对白（命中关键词：{kw}）"

        # 3. 画面中部白色引导手指/新手引导 OCR 检测
        guide_text, _ = self._safe_ocr_text(
            frame, TUTORIAL_GUIDE_ROI, roi_name="tutorial_guide"
        )
        if guide_text:
            for kw in TUTORIAL_FINGER_KEYWORDS:
                if kw in guide_text:
                    return f"检测到升级强制引导提示/白手指（命中关键词：{kw}）"

        return None

    def _detect_active_battle(
        self,
        frame: CapturedFrame,
    ) -> tuple[bool, tuple[float, float] | None, str]:
        """正交双锚点判定当前帧是否处于战斗进行中（底栏 `倍速/跳过/可跳过战斗` + 顶部 `00:00..05:59` 倒计时）。"""
        ctrl_text, ctrl_lines = self._safe_ocr_text(
            frame, BATTLE_CONTROLS_ROI, roi_name="battle_controls"
        )
        if not ctrl_text or not any(kw in ctrl_text for kw in BATTLE_CONTROL_KEYWORDS):
            return (False, None, "")
        timer_text, _ = self._safe_ocr_text(frame, BATTLE_TIMER_ROI, roi_name="battle_timer")
        m_timer = BATTLE_TIMER_RE.search(timer_text)
        if m_timer is None:
            return (False, None, "")

        skip_pt: tuple[float, float] | None = None
        rx1, ry1, _, _ = BATTLE_CONTROLS_ROI
        for line in ctrl_lines:
            compact = re.sub(r"\s+", "", str(line.text or ""))
            if compact != "跳过":
                continue
            bx1, by1, bx2, by2 = line.bbox
            if (bx1, by1, bx2, by2) == (0, 0, 0, 0):
                skip_pt = BATTLE_SKIP_FALLBACK_PT
                break
            cx = float(rx1 + (bx1 + bx2) / 2.0)
            cy = float(ry1 + (by1 + by2) / 2.0)
            if 540.0 <= cx <= 720.0 and 1420.0 <= cy <= 1605.0:
                # 「跳过」文字位于方形跳过按钮下半沿，向上偏移 ~35px 落在图标中央（严格避开左右付费禁区）
                skip_pt = (cx, max(1470.0, min(1535.0, cy - 35.0)))
                break
        return (True, skip_pt, f"timer={m_timer.group(0)}, ctrl={ctrl_text!r}")

    def _classify_p0_to_p3(
        self,
        frame: CapturedFrame,
    ) -> (
        tuple[
            Literal["P0", "P1", "P2", "P3"],
            str,
            str,
            tuple[tuple[float, float, VerifiedAnchorProof | None], ...],
        ]
        | None
    ):
        """按 P0 -> P1 -> P2 -> P3 严格白名单顺序分类当前遮挡并返回待执行点击计划。

        返回 `(priority, action_name, detail, click_plan)`，
        其中 `click_plan` 元素为 `(x, y, VerifiedAnchorProof | None)`；未命中任何白名单则返回 None。
        """
        vision = self.ports.vision

        # P0: 所需产品不足缺货钻石弹窗 -> 仅点击右上角安全 ✕，绝不触碰 购买 💎
        try:
            shortage_triggered, shortage_text = vision.detect_shortage_modal(
                frame.frame_bgr, frame_id=frame.frame_id
            )
        except RuntimeError:
            shortage_triggered, shortage_text = False, ""
        if shortage_triggered:
            proof = self._issue_modal_proof(
                frame,
                anchor_name="shortage_modal_close_x",
                expected_pt=SHORTAGE_CLOSE_X_FALLBACK,
                panel_verified=True,
            )
            if proof is not None:
                return (
                    "P0",
                    "dismiss_shortage_modal",
                    f"关闭所需产品不足模态框（OCR={shortage_text!r}）",
                    ((proof.x, proof.y, proof),),
                )

        # P1a: 明确安全 ✕ 模态弹窗（挂机奖励/离线收益/贸易港口/标准模态关闭按钮）
        for anchor_name in SAFE_CLOSE_X_ANCHOR_NAMES:
            proof = self._issue_modal_proof(
                frame,
                anchor_name=anchor_name,
                expected_pt=None,
                panel_verified=False,
            )
            if proof is not None:
                return (
                    "P1",
                    f"dismiss_safe_close_x:{anchor_name}",
                    f"点击白名单安全关闭按钮 {anchor_name} (score={proof.score:.2f})",
                    ((proof.x, proof.y, proof),),
                )

        # P1b: 祝贺遮罩 / 离线收益无 ✕ 奖励浮层（点击底部安全空白处关闭）
        header_text, _ = self._safe_ocr_text(
            frame, MODAL_HEADER_ROI, roi_name="modal_header"
        )
        footer_text, _ = self._safe_ocr_text(
            frame, MODAL_FOOTER_ROI, roi_name="modal_footer"
        )
        combined_modal_text = f"{header_text} {footer_text}"
        for kw in CONGRATS_OVERLAY_KEYWORDS:
            if kw in combined_modal_text:
                return (
                    "P1",
                    "dismiss_congrats_overlay",
                    f"点击底部安全空白关闭祝贺/收益遮罩（命中：{kw}）",
                    ((CONGRATS_SAFE_BLANK_PT[0], CONGRATS_SAFE_BLANK_PT[1], None),),
                )

        # P1b-upper: 兼容顶部偏高的全屏升级/突破祝贺标题（如「锻造等级提升」位于 y=210..345）
        upper_header_text, _ = self._safe_ocr_text(
            frame, MODAL_UPPER_HEADER_ROI, roi_name="modal_upper_header"
        )
        for kw in CONGRATS_OVERLAY_KEYWORDS:
            if kw in upper_header_text:
                return (
                    "P1",
                    "dismiss_congrats_overlay",
                    f"点击底部安全空白关闭高标题祝贺/升级遮罩（命中：{kw}）",
                    ((CONGRATS_SAFE_BLANK_PT[0], CONGRATS_SAFE_BLANK_PT[1], None),),
                )

        # P2: 无 ✕ 跨天活动海报 -> 优先勾选 今日不再弹出（避开 factory_auto_produce_vip 红线），再点击左侧暗区收起
        cross_day_text, cross_day_lines = self._safe_ocr_text(
            frame, CROSS_DAY_CHECKBOX_ROI, roi_name="cross_day_checkbox"
        )
        cross_day_combined = f"{cross_day_text} {footer_text}"
        if any(kw in cross_day_combined for kw in CROSS_DAY_NO_POPUP_KEYWORDS):
            cb_x, cb_y = CROSS_DAY_CHECKBOX_PT
            for line in cross_day_lines:
                if any(kw in line.text for kw in CROSS_DAY_NO_POPUP_KEYWORDS):
                    bx1, by1, bx2, by2 = line.bbox
                    if bx2 > bx1 and by2 > by1:
                        cand_x = float(CROSS_DAY_CHECKBOX_ROI[0] + bx1 + 12)
                        cand_y = float(CROSS_DAY_CHECKBOX_ROI[1] + (by1 + by2) / 2.0)
                        # 严守 8 类直接付费红线：确保绝不落入 factory_auto_produce_vip (240..480, 1515..1620)
                        if 232.0 <= cand_x <= 488.0 and 1507.0 <= cand_y <= 1628.0:
                            cand_y = 1632.0
                        cb_x, cb_y = cand_x, cand_y
                        break
            return (
                "P2",
                "dismiss_cross_day_poster",
                "勾选 今日不再弹出 并点击左侧暗区收起无 ✕ 跨天活动海报",
                (
                    (cb_x, cb_y, None),
                    (CROSS_DAY_LEFT_DIM_PT[0], CROSS_DAY_LEFT_DIM_PT[1], None),
                ),
            )

        # P2b: 无 ✕ 且无「今日不再弹出」的首充/限时礼包推广海报 -> 经 OCR 正向识别后仅点击安全边缘暗区关闭
        poster_banner_text, _ = self._safe_ocr_text(
            frame, POSTER_BANNER_ROI, roi_name="poster_banner"
        )
        poster_lower_text, _ = self._safe_ocr_text(
            frame, POSTER_LOWER_NOTE_ROI, roi_name="poster_lower_note"
        )
        promo_combined = f"{header_text} {poster_banner_text} {poster_lower_text}"
        for kw in PROMO_POSTER_KEYWORDS:
            if kw in promo_combined:
                return (
                    "P2",
                    "dismiss_promo_poster_dim_margin",
                    f"点击安全边缘暗区收起推广/首充海报（命中：{kw}）",
                    ((CROSS_DAY_LEFT_DIM_PT[0], CROSS_DAY_LEFT_DIM_PT[1], None),),
                )

        # P2c: 居中活动横幅弹窗（下方中部带「今日内不再弹出」且右上角带白色圆形 ✕）
        mid_banner_text, _ = self._safe_ocr_text(
            frame, MID_BANNER_CHECKBOX_ROI, roi_name="mid_banner_checkbox"
        )
        if any(kw in mid_banner_text for kw in CROSS_DAY_NO_POPUP_KEYWORDS):
            close_pt = self._locate_mid_banner_close_x(frame.frame_bgr)
            proof = self._issue_modal_proof(
                frame,
                anchor_name="modal_close_x",
                expected_pt=close_pt,
                panel_verified=True,
            )
            if proof is not None:
                return (
                    "P2",
                    "dismiss_mid_activity_banner",
                    f"点击居中活动横幅弹窗右上角白色 ✕ 关闭（OCR={mid_banner_text!r}）",
                    ((proof.x, proof.y, proof),),
                )

        # P1w: 已实证零付费世界/海图浮层（海图底卡 / [i] 规则卡 / 大地图目标弹窗 / 选择舰队 / 远征舰队详情）；
        # 置于 P1a/P1b/P2/P2b 之后、P3a 之前，绝不劫持既有安全清场；高危 `购买 💎` 子卡零点击安全熔断
        world_overlay = self._classify_world_overlay(frame)
        if world_overlay is not None:
            if (
                world_overlay.kind == "paid_hazard_subcard"
                or world_overlay.dismiss_pt is None
            ):
                raise _PaidHazardDetected(world_overlay.detail or world_overlay.kind)
            wx, wy = world_overlay.dismiss_pt
            proof: VerifiedAnchorProof | None = None
            if world_overlay.kind == "city_war_modal":
                proof = self._issue_modal_proof(
                    frame,
                    anchor_name="modal_close_x",
                    expected_pt=(float(wx), float(wy)),
                    panel_verified=True,
                )
            return (
                "P1",
                f"dismiss_world_overlay:{world_overlay.kind}",
                world_overlay.detail,
                ((float(wx), float(wy), proof),),
            )

        # P2d: 右上角带几何白 ✕ 的限时礼包/促销弹窗（如「决战山巅」「成长助力礼包」）；
        # 置于 P1w 之后以严守 CODING_STANDARDS #6（绝不抢占 paid_hazard_subcard 熔断），
        # 且须同时满足几何白 ✕ 正向定位 + 礼包/倒计时 OCR 关键词，经 modal_close_x 证明点击白 ✕
        promo_x_pt = self._locate_promo_modal_close_x(frame.frame_bgr)
        if promo_x_pt is not None:
            promo_modal_kw = next(
                (kw for kw in PROMO_MODAL_CLOSE_X_KEYWORDS if kw in promo_combined),
                None,
            )
            if promo_modal_kw is None:
                promo_title_text, _ = self._safe_ocr_text(
                    frame, PROMO_MODAL_TITLE_ROI, roi_name="promo_modal_title"
                )
                promo_modal_kw = next(
                    (kw for kw in PROMO_MODAL_CLOSE_X_KEYWORDS if kw in promo_title_text),
                    None,
                )
            if promo_modal_kw is not None:
                proof = self._issue_modal_proof(
                    frame,
                    anchor_name="modal_close_x",
                    expected_pt=promo_x_pt,
                    panel_verified=True,
                )
                if proof is not None:
                    return (
                        "P2",
                        "dismiss_promo_modal_close_x",
                        f"点击限时礼包弹窗右上角几何白 ✕ 关闭（命中：{promo_modal_kw}）",
                        ((proof.x, proof.y, proof),),
                    )

        # P2e: 全屏无 ✕、无「今日不再弹出」的活动倒计时开屏海报（如跨天零点「活动结束倒计时」海报）；
        # 须同时满足顶栏倒计时关键词 + 底部遮罩暗区昏暗正交双特征，点击零黑名单底部暗区收起
        countdown_combined = f"{header_text} {poster_banner_text}"
        countdown_kw = next(
            (kw for kw in ACTIVITY_COUNTDOWN_POSTER_KEYWORDS if kw in countdown_combined),
            None,
        )
        if countdown_kw is not None and self._is_bottom_margin_dimmed(frame.frame_bgr):
            return (
                "P2",
                "dismiss_activity_countdown_poster",
                f"点击底部安全暗区收起全屏活动倒计时海报（命中：{countdown_kw}）",
                ((POSTER_BOTTOM_DIM_PT[0], POSTER_BOTTOM_DIM_PT[1], None),),
            )

        # P2f: 基地居民二选一随机事件弹窗（如「偶遇幸存者」「发现海上资源补给」「居民想要离开」等）；
        # 严守 CODING_STANDARDS #6：置于 P0–P2e 与 P1w(paid_hazard_subcard) 之后、P3 之前，
        # 先过双羊皮纸卡 + 中央暗缝 + 左右双蓝钮正交视觉门禁，再过零付费/零广告 OCR 红线校验后安全二选一。
        choice_event = detect_resident_choice_event(
            frame.frame_bgr,
            lambda img, roi, roi_name: vision.ocr_roi(
                img,
                roi,
                frame_id=frame.frame_id,
                roi_name=roi_name,
            ),
        )
        if choice_event is not None:
            return (
                "P2",
                "resolve_resident_choice_event",
                choice_event.detail,
                ((choice_event.click_pt[0], choice_event.click_pt[1], None),),
            )

        # P3a: 左下角红色返回箭头按钮（退出子面板）
        red_match = self._safe_match_anchor(frame, "red_back_btn")
        if (red_match is not None and red_match.matched) or has_red_back_btn(
            frame.frame_bgr
        ):
            if red_match is not None and red_match.matched:
                rx, ry = float(red_match.center[0]), float(red_match.center[1])
            else:
                rx, ry = RED_BACK_FALLBACK_PT
            return (
                "P3",
                "click_red_back_btn",
                "点击左下角红返回按钮退出当前子面板",
                ((rx, ry, None),),
            )

        # P3b: 世界大地图底部右下角回基地按钮（点击底栏安全区 y >= 1630，严避 resident_active_refresh 730..845, 1515..1615）
        base_match = self._safe_match_anchor(frame, "hud_return_to_base")
        if base_match is not None and base_match.matched:
            bx = float(base_match.center[0])
            by = max(float(base_match.center[1]), RETURN_TO_BASE_FALLBACK_PT[1])
            return (
                "P3",
                "click_return_to_base",
                f"点击世界大地图回基地按钮 (score={base_match.score:.2f})",
                ((bx, by, None),),
            )

        # P3c: 通用「暗化遮罩 + 右上角几何白 ✕」弹窗兜底（不依赖活动文案关键词，
        # 位于 P0–P2e / P1w(paid_hazard_subcard) / P3a / P3b 之后，绝不劫持付费熔断与常规返回）
        if promo_x_pt is not None and self._has_dimmed_modal_frame(frame.frame_bgr):
            proof = self._issue_modal_proof(
                frame,
                anchor_name="modal_close_x",
                expected_pt=promo_x_pt,
                panel_verified=True,
            )
            if proof is not None:
                return (
                    "P3",
                    "dismiss_generic_dimmed_modal_close_x",
                    "检测到暗化遮罩弹窗右上角几何白 ✕，通用安全关闭",
                    ((proof.x, proof.y, proof),),
                )

        # P3d: 通用「全屏暗边遮罩海报（无 ✕）」底部安全暗区兜底（仅点零黑名单 (560, 1635)，
        # 若点击无效则由既有 max_unchanged_steps=2 自动安全熔断，绝不碰海报正文任何按钮）
        if promo_x_pt is None and self._has_dimmed_poster_backdrop(frame.frame_bgr):
            return (
                "P3",
                "dismiss_generic_dimmed_poster_margin",
                "检测到全屏暗边遮罩海报（无 ✕），点击底部安全暗区尝试收起",
                ((POSTER_BOTTOM_DIM_PT[0], POSTER_BOTTOM_DIM_PT[1], None),),
            )

        return None

    # ------------------------------------------------------------------
    # Public Gate Entrypoint
    # ------------------------------------------------------------------

    def ensure_clean_hud(
        self,
        *,
        in_go_get_context: bool = False,
        account_id: int | None = None,
        epoch: str = "",
        stage: str = "hud_gate",
        initial_frame: CapturedFrame | None = None,
    ) -> HudGateResult:
        """校验并收敛至基地干净 HUD（四锚点命中且无红返回）；任一不可恢复场景零盲点返回安全熔断结论。"""
        from backend.vision.rewarded_ad import AdExternalJumpError

        actions: list[GateResolutionAction] = []
        consecutive_unchanged = 0
        prev_frame: CapturedFrame | None = None
        pending_frame: CapturedFrame | None = initial_frame
        normal_steps = 0
        residual_ad_attempts = 0
        max_residual_ad_attempts = 2
        battle_waited_s = 0.0
        battle_skip_clicks = 0

        while True:
            self._raise_if_interrupted()
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                frame = self.ports.window.capture_frame()

            # 1. 非 前往获取 上下文先查升级强制引导（NPC 对白 / 白手指）-> 零点击立即熔断
            #    若画面携带微信激励广告正交双胶囊顶栏，则属于试玩广告而非游戏升级引导，交由残留广告收敛处理
            #    （同帧缓存 ad_sig，避免重复调用两次 probe_frame）
            ad_player = self._get_rewarded_ad_player()
            ad_sig = None
            tutorial_reason = self.detect_forced_tutorial(
                frame, in_go_get_context=in_go_get_context
            )
            if tutorial_reason is not None:
                ad_sig = ad_player.probe_frame(frame, include_settlement=False)
                if not ad_sig.has_ad_chrome and not ad_sig.retention_modal_detected:
                    self._log_trajectory(
                        account_id=account_id,
                        epoch=epoch,
                        stage=stage,
                        action="forced_tutorial_detected",
                        outcome="circuit_breaker",
                        detail=tutorial_reason,
                        meta={"frameId": frame.frame_id},
                    )
                    return HudGateResult(
                        passed=False,
                        steps_taken=len(actions),
                        actions=tuple(actions),
                        requires_circuit_breaker=True,
                        fault_code=FaultCode.FORCED_TUTORIAL_GUIDE,
                        reason=tutorial_reason,
                        last_frame=frame,
                    )

            # 2. 若已执行过上一步普通点击，校验画面是否发生变化（连续 2 步无变化立即熔断）
            if prev_frame is not None:
                mad = compute_canvas_frame_mad(prev_frame.frame_bgr, frame.frame_bgr)
                if mad < self.config.frame_diff_threshold:
                    consecutive_unchanged += 1
                else:
                    consecutive_unchanged = 0
                if consecutive_unchanged >= self.config.max_unchanged_steps:
                    reason = (
                        f"干净 HUD 门禁连续 {consecutive_unchanged} 步点击后画面无变化"
                        f"（MAD={mad:.2f}），疑似界面卡死或透明模态拦截"
                    )
                    self._log_trajectory(
                        account_id=account_id,
                        epoch=epoch,
                        stage=stage,
                        action="no_frame_change_abort",
                        outcome="circuit_breaker",
                        detail=reason,
                        meta={"mad": round(mad, 3), "steps": len(actions)},
                    )
                    return HudGateResult(
                        passed=False,
                        steps_taken=len(actions),
                        actions=tuple(actions),
                        requires_circuit_breaker=True,
                        fault_code=FaultCode.HUD_GATE_NO_FRAME_CHANGE,
                        reason=reason,
                        last_frame=frame,
                    )

            # 3. 校验干净 HUD 四锚点 + 无红返回 + 无 P0 缺货模态
            hud_check = self.ports.vision.check_clean_hud(frame.frame_bgr)
            try:
                shortage_now, _ = self.ports.vision.detect_shortage_modal(
                    frame.frame_bgr, frame_id=frame.frame_id
                )
            except RuntimeError:
                shortage_now = False

            if hud_check.is_clean_hud and not shortage_now:
                self._log_trajectory(
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    action="clean_hud_verified",
                    outcome="passed",
                    detail=f"四锚点命中且无红返回（共消解 {len(actions)} 步）",
                    meta={"steps": len(actions), "frameId": frame.frame_id},
                )
                return HudGateResult(
                    passed=True,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=False,
                    fault_code=None,
                    reason="",
                    last_frame=frame,
                    hud_check=hud_check,
                )

            # 3b. 独立原子残留广告收敛委托（P0 缺货模态绝不被抢占；同帧复用 ad_sig 避免重复探测；不消耗 max_unchanged_steps=2）
            if not shortage_now:
                if ad_sig is None:
                    ad_sig = ad_player.probe_frame(frame, include_settlement=False)
                if ad_sig.has_ad_chrome or ad_sig.retention_modal_detected:
                    residual_ad_attempts += 1
                    try:
                        conv = ad_player.converge_residual_ad(
                            frame,
                            initial_signal=ad_sig,
                            interrupt_check=self._explicit_interrupt_check,
                        )
                    except AdExternalJumpError as jump_err:
                        return self._ad_external_jump_breaker(
                            frame=frame,
                            actions=actions,
                            reason=str(jump_err),
                            account_id=account_id,
                            epoch=epoch,
                            stage=stage,
                            hud_check=hud_check,
                        )

                    record = GateResolutionAction(
                        step=len(actions) + 1,
                        priority="P1",
                        action=conv.action_name,
                        coords=conv.coords,
                        frame_id=frame.frame_id,
                        detail=conv.detail,
                    )
                    actions.append(record)
                    self._log_trajectory(
                        account_id=account_id,
                        epoch=epoch,
                        stage=stage,
                        action=f"AD:{conv.action_name}",
                        outcome="converged" if conv.converged else "circuit_breaker",
                        detail=conv.detail,
                        meta={
                            "step": record.step,
                            "coords": list(conv.coords),
                            "frameId": frame.frame_id,
                            "closeClicks": conv.close_clicks,
                        },
                    )
                    if (
                        not conv.converged
                        or residual_ad_attempts > max_residual_ad_attempts
                    ):
                        return HudGateResult(
                            passed=False,
                            steps_taken=len(actions),
                            actions=tuple(actions),
                            requires_circuit_breaker=True,
                            fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                            reason=conv.detail or "残留激励广告未能安全收敛退出",
                            last_frame=conv.last_frame or frame,
                            hud_check=hud_check,
                        )
                    # 独立原子委托不消耗普通连续无变化预算；仅当收敛内部已捕获点击后的新帧时直接交由下轮 P1b/P3 收口
                    prev_frame = None
                    consecutive_unchanged = 0
                    if conv.reuse_last_frame and conv.last_frame is not None:
                        pending_frame = conv.last_frame
                    continue

            # 3c. 独立原子战斗进行中收敛（检测到顶部倒计时 + 底栏倍速/跳过时，可跳过则安全点击跳过，否则限时静默等待）
            if not shortage_now:
                in_battle, skip_pt, battle_detail = self._detect_active_battle(frame)
                if in_battle:
                    if (
                        skip_pt is not None
                        and battle_skip_clicks < self.config.battle_skip_max_clicks
                    ):
                        self._click_safe(skip_pt[0], skip_pt[1], label="hud_gate:battle_skip")
                        battle_skip_clicks += 1
                        record = GateResolutionAction(
                            step=len(actions) + 1,
                            priority="P1",
                            action="battle_skip",
                            coords=(skip_pt,),
                            frame_id=frame.frame_id,
                            detail=f"检测到战斗进行中且已解锁跳过，安全点击跳过（{battle_detail}）",
                        )
                        actions.append(record)
                        self._log_trajectory(
                            account_id=account_id,
                            epoch=epoch,
                            stage=stage,
                            action="BATTLE:click_skip",
                            outcome="clicked",
                            detail=record.detail,
                            meta={
                                "step": record.step,
                                "coords": [list(skip_pt)],
                                "frameId": frame.frame_id,
                                "skipClicks": battle_skip_clicks,
                            },
                        )
                        self._sleep_interruptible(self.config.post_click_settle_s)
                        prev_frame = None
                        consecutive_unchanged = 0
                        continue
                    if battle_waited_s + 1e-6 < self.config.battle_wait_timeout_s:
                        step_wait = min(
                            self.config.battle_poll_interval_s,
                            max(0.05, self.config.battle_wait_timeout_s - battle_waited_s),
                        )
                        self._log_trajectory(
                            account_id=account_id,
                            epoch=epoch,
                            stage=stage,
                            action="BATTLE:wait_finish",
                            outcome="waiting",
                            detail=f"检测到战斗进行中（{battle_detail}），静默等待 {step_wait:.1f}s",
                            meta={
                                "waitedSec": round(battle_waited_s, 2),
                                "frameId": frame.frame_id,
                            },
                        )
                        self._sleep_interruptible(step_wait)
                        battle_waited_s += step_wait
                        prev_frame = None
                        consecutive_unchanged = 0
                        continue

            # 4. 达到 6 步消解上限仍未回到干净 HUD -> 严禁第 7 次点击，立即触发安全熔断
            if normal_steps >= self.config.max_steps:
                reason = (
                    f"干净 HUD 门禁已达最大消解上限（{self.config.max_steps} 步）"
                    f"仍未回到基地主界面（缺失锚点：{', '.join(hud_check.missing_anchors) or '红返回存在'}）"
                )
                self._log_trajectory(
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    action="max_steps_exceeded",
                    outcome="circuit_breaker",
                    detail=reason,
                    meta={
                        "steps": len(actions),
                        "missingAnchors": list(hud_check.missing_anchors),
                    },
                )
                return HudGateResult(
                    passed=False,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=True,
                    fault_code=FaultCode.HUD_GATE_MAX_STEPS_EXCEEDED,
                    reason=reason,
                    last_frame=frame,
                    hud_check=hud_check,
                )

            # 5. 按 P0–P3 严格白名单分类当前遮挡
            try:
                plan = self._classify_p0_to_p3(frame)
            except _PaidHazardDetected as hazard:
                return self._paid_hazard_breaker(
                    frame=frame,
                    actions=actions,
                    detail=hazard.detail,
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                )
            if plan is None:
                # 未知遮挡：先等待防抖再抓一帧复检，复检仍未知则零盲点试探直接触发安全熔断
                self._sleep_interruptible(self.config.debounce_delay_s)
                recheck_frame = self.ports.window.capture_frame()

                recheck_ad_sig = None
                tutorial_recheck = self.detect_forced_tutorial(
                    recheck_frame, in_go_get_context=in_go_get_context
                )
                if tutorial_recheck is not None:
                    recheck_ad_sig = ad_player.probe_frame(
                        recheck_frame, include_settlement=False
                    )
                    if (
                        not recheck_ad_sig.has_ad_chrome
                        and not recheck_ad_sig.retention_modal_detected
                    ):
                        return HudGateResult(
                            passed=False,
                            steps_taken=len(actions),
                            actions=tuple(actions),
                            requires_circuit_breaker=True,
                            fault_code=FaultCode.FORCED_TUTORIAL_GUIDE,
                            reason=tutorial_recheck,
                            last_frame=recheck_frame,
                        )

                recheck_hud = self.ports.vision.check_clean_hud(recheck_frame.frame_bgr)
                try:
                    recheck_shortage, _ = self.ports.vision.detect_shortage_modal(
                        recheck_frame.frame_bgr, frame_id=recheck_frame.frame_id
                    )
                except RuntimeError:
                    recheck_shortage = False

                if recheck_hud.is_clean_hud and not recheck_shortage:
                    return HudGateResult(
                        passed=True,
                        steps_taken=len(actions),
                        actions=tuple(actions),
                        requires_circuit_breaker=False,
                        last_frame=recheck_frame,
                        hud_check=recheck_hud,
                    )

                frame = recheck_frame
                hud_check = recheck_hud
                try:
                    plan = self._classify_p0_to_p3(frame)
                except _PaidHazardDetected as hazard:
                    return self._paid_hazard_breaker(
                        frame=frame,
                        actions=actions,
                        detail=hazard.detail,
                        account_id=account_id,
                        epoch=epoch,
                        stage=stage,
                    )
                if plan is None:
                    # 仅在 P0–P3 全部未命中后复核未知非微信广告落地页 / H5 / 小程序外跳（严守防劫持顺序）
                    landing_reason = ad_player.detect_unknown_ad_landing_page(
                        frame,
                        signal=recheck_ad_sig,
                    )
                    if landing_reason is not None:
                        return self._ad_external_jump_breaker(
                            frame=frame,
                            actions=actions,
                            reason=landing_reason,
                            account_id=account_id,
                            epoch=epoch,
                            stage=stage,
                            hud_check=hud_check,
                        )
                    reason = (
                        "防抖复检后仍检测到未命中 P0–P3 白名单的未知遮挡，"
                        "严格执行零盲点原则并触发安全熔断"
                    )
                    self._log_trajectory(
                        account_id=account_id,
                        epoch=epoch,
                        stage=stage,
                        action="unknown_blocking_modal",
                        outcome="circuit_breaker",
                        detail=reason,
                        meta={
                            "frameId": frame.frame_id,
                            "missingAnchors": list(hud_check.missing_anchors),
                        },
                    )
                    return HudGateResult(
                        passed=False,
                        steps_taken=len(actions),
                        actions=tuple(actions),
                        requires_circuit_breaker=True,
                        fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                        reason=reason,
                        last_frame=frame,
                        hud_check=hud_check,
                    )

            priority, action_name, detail, click_plan = plan
            executed_coords: list[tuple[float, float]] = []
            for sub_idx, (tx, ty, verified_proof) in enumerate(click_plan):
                if sub_idx > 0:
                    self._sleep_interruptible(self.config.sub_click_delay_s)
                if verified_proof is not None:
                    self._click_verified_proof(
                        verified_proof,
                        label=f"{priority.lower()}:{action_name}",
                    )
                else:
                    self._click_safe(tx, ty, label=f"{priority.lower()}:{action_name}")
                executed_coords.append((tx, ty))

            normal_steps += 1
            record = GateResolutionAction(
                step=len(actions) + 1,
                priority=priority,
                action=action_name,
                coords=tuple(executed_coords),
                frame_id=frame.frame_id,
                detail=detail,
            )
            actions.append(record)
            self._log_trajectory(
                account_id=account_id,
                epoch=epoch,
                stage=stage,
                action=f"{priority}:{action_name}",
                outcome="clicked",
                detail=detail,
                meta={
                    "step": record.step,
                    "coords": executed_coords,
                    "frameId": frame.frame_id,
                },
            )

            prev_frame = frame
            self._sleep_interruptible(self.config.post_click_settle_s)

        # 防御性兜底（正常循环在 step_idx == max_steps 已返回）
        return HudGateResult(
            passed=False,
            steps_taken=len(actions),
            actions=tuple(actions),
            requires_circuit_breaker=True,
            fault_code=FaultCode.HUD_GATE_MAX_STEPS_EXCEEDED,
            reason="干净 HUD 门禁超过最大步数上限",
            last_frame=prev_frame,
        )
