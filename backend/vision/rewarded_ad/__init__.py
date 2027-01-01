"""视觉安全层共享激励广告播放器子包（ADR-0023 / Issue #174）。

按职责拆分为：
- `models.py`：ROI/安全点/围栏常量、6 态结果枚举、值对象、配置与外跳熔断异常；
- `vision.py`：HSV 白字掩码、双胶囊双通道 OCR 信号解析与三区域正向点击围栏硬校验；
- `player.py`：`RewardedAdPlayerService` 核心状态机与共享结算/挽留安全动作；
- `residual.py`：`HudGate` 外硬中断恢复态独立原子残留广告收敛实现。

通过本 `__init__.py` 原样 re-export 全部公开与测试符号，保持 `from backend.vision.rewarded_ad import ...` 100% 向后兼容。
"""

from __future__ import annotations

from backend.vision.ports import FaultCode
from backend.vision.primitives import CONGRATS_SAFE_BLANK_PT
from backend.vision.rewarded_ad.models import (
    AD_CLOSE_FENCE_RECT,
    AD_MAX_SAFE_RADIUS_PX,
    AD_MODAL_ROI,
    DEFAULT_CLOSE_FALLBACK_PT,
    LANDING_PAGE_SCAN_ROI,
    LEFT_PILL_RELAXED_ROI,
    LEFT_PILL_ROI,
    RETENTION_ABORT_FALLBACK_PT,
    RETENTION_BUTTON_FENCE_RECT,
    RETENTION_CONTINUE_FALLBACK_PT,
    REWARDED_AD_OCR_SPECS,
    RIGHT_PILL_ROI,
    SETTLEMENT_BLANK_FENCE_RADIUS_PX,
    SETTLEMENT_FOOTER_ROI,
    SETTLEMENT_HEADER_ROI,
    WHITE_TEXT_MAX_S,
    WHITE_TEXT_MIN_V,
    AdClickZone,
    AdExternalJumpError,
    AdFrameSignal,
    ExtraWindowsProbe,
    FrontmostAppProbe,
    HumanIdleProbe,
    OcrHit,
    ResidualAdConvergenceResult,
    RewardedAdConfig,
    RewardedAdResult,
    RewardedAdStatus,
    SettlementMode,
    _ExternalJumpBreak,
)
from backend.vision.rewarded_ad.player import RewardedAdPlayerService
from backend.vision.rewarded_ad.residual import converge_residual_ad_for_player
from backend.vision.rewarded_ad.stepper import (
    RewardedAdWatchStepper,
    WatchSessionState,
    WatchStage,
)
from backend.vision.rewarded_ad.vision import (
    analyze_ad_frame_signal,
    build_white_text_mask_bgr,
    detect_unknown_ad_landing_page_for_ports,
    probe_ad_frame,
    run_roi_ocr,
    validate_ad_click_target,
)

__all__ = [
    "AD_CLOSE_FENCE_RECT",
    "AD_MAX_SAFE_RADIUS_PX",
    "AD_MODAL_ROI",
    "AdClickZone",
    "AdExternalJumpError",
    "AdFrameSignal",
    "CONGRATS_SAFE_BLANK_PT",
    "DEFAULT_CLOSE_FALLBACK_PT",
    "ExtraWindowsProbe",
    "FaultCode",
    "FrontmostAppProbe",
    "HumanIdleProbe",
    "LANDING_PAGE_SCAN_ROI",
    "LEFT_PILL_RELAXED_ROI",
    "LEFT_PILL_ROI",
    "OcrHit",
    "RETENTION_ABORT_FALLBACK_PT",
    "RETENTION_BUTTON_FENCE_RECT",
    "RETENTION_CONTINUE_FALLBACK_PT",
    "REWARDED_AD_OCR_SPECS",
    "RIGHT_PILL_ROI",
    "ResidualAdConvergenceResult",
    "RewardedAdConfig",
    "RewardedAdPlayerService",
    "RewardedAdResult",
    "RewardedAdStatus",
    "RewardedAdWatchStepper",
    "SETTLEMENT_BLANK_FENCE_RADIUS_PX",
    "SETTLEMENT_FOOTER_ROI",
    "SETTLEMENT_HEADER_ROI",
    "SettlementMode",
    "WHITE_TEXT_MAX_S",
    "WHITE_TEXT_MIN_V",
    "WatchSessionState",
    "WatchStage",
    "_ExternalJumpBreak",
    "analyze_ad_frame_signal",
    "build_white_text_mask_bgr",
    "converge_residual_ad_for_player",
    "detect_unknown_ad_landing_page_for_ports",
    "probe_ad_frame",
    "run_roi_ocr",
    "validate_ad_click_target",
]
