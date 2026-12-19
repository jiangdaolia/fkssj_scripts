"""工厂详情卡真值同步与可领取气泡单次验签点击共享原语（ADR-0024）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island._factory_stock_scan import (
    read_detail_card_snapshot,
    sync_detail_card_truth,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
)
from backend.vision.ports import CapturedFrame


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def claim_visible_bubble_once(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    anchor_label: str,
    settle_s: float | None = None,
) -> tuple[CapturedFrame, bool]:
    """检测工厂面板「可领取」气泡并执行单次验签点击；严格校验点击返回值，拒签绝不误报。"""
    fac = _fac_module()
    claim_text = "".join(
        line.text
        for line in ocr_roi(
            ctx,
            frame,
            fac.FACTORY_CLAIMABLE_ROI,
            roi_name="factory_claimable",  # type: ignore[arg-type]
        )
    )
    if ("可领取" not in claim_text) and ("领取" not in claim_text):
        return frame, False
    clicked = fac._click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_claimable",
        expected_pt=fac.FACTORY_CLAIMABLE_PT,
        panel_verified=True,
        label=anchor_label,
        safe_radius_px=4.0,
        settle_s=settle_s,
    )
    if not clicked:
        return frame, False
    return capture_frame(ctx), True  # type: ignore[arg-type]


__all__ = [
    "claim_visible_bubble_once",
    "read_detail_card_snapshot",
    "sync_detail_card_truth",
]
