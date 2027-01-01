"""世界大地图跨玩法共享领奖遮罩识别原语（供联盟情报与联盟城战共同复用）。"""

from __future__ import annotations

from backend.engine.core.context import TaskExecutionContext
from backend.engine.shared.vision_io import ocr_lines_abs
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI


def is_reward_overlay(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    """识别领奖 `恭喜获得` 结算遮罩（兼容 Apple Vision `恭喜获锝`/`茄喜获得`/`茄喜获误` 与底部 `点击空白区域关闭`）。"""
    scan_lines = ocr_lines_abs(
        ctx, frame, WORLD_POPUP_SCAN_ROI, roi_name="world_popup_scan"
    )
    for ln in scan_lines:
        compact = ln.compact
        if "恭喜获" in compact or "恭喜获得" in compact or "喜获得" in compact:
            return True
        if "喜获" in compact and ln.center[1] < 460.0:
            return True
    footer_lines = ocr_lines_abs(
        ctx, frame, (180, 1440, 720, 1650), roi_name="modal_footer"
    )
    return any(
        kw in ln.compact
        for ln in footer_lines
        for kw in ("点击空白区域", "空白区域关闭", "空白区域继续", "点击任意")
    )


__all__ = ["is_reward_overlay"]
