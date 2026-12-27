"""大世界舰队普通汽油满血维修共享视觉执行模块（供城战前维修与货轮后维修复用）。

实机标定（894×1674，夹具 `data/runtime-artifacts/fixtures/fleet_repair_live/`）：
- 大世界左下角三支舰队肖像：`(65, 1365)` / `(195, 1365)` / `(314, 1365)`；
- 点肖像后地图居中出现「查看」圆钮：`(447, 955)`；
- 舰队详情弹窗内出现普通汽油「维修」蓝钮（实机 bbox `x=[323..570], y=[1207..1296]`）时，
  点击上沿安全点 `(446, 1210)`（严格 `< shortage_modal_buy_diamond y1=1215`，零命中黑名单、零钻石加速）；
- 复采帧核验出现「正在维修中」/「停止维修」作为正交证据，随后点击左侧空白 `(25, 800)` 关闭详情。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.world import _io
from backend.vision.ports import CapturedFrame

# 实机标定坐标（894×1674 基准坐标系，全部零命中黑名单）
WORLD_FLEET_PORTRAIT_PTS: tuple[tuple[float, float], ...] = (
    (65.0, 1365.0),
    (195.0, 1365.0),
    (314.0, 1365.0),
)
WORLD_FLEET_VIEW_BTN_PT: tuple[float, float] = (447.0, 955.0)
FLEET_DETAIL_OCR_ROI: tuple[int, int, int, int] = (200, 410, 740, 1320)
FLEET_DETAIL_AFTER_OCR_ROI: tuple[int, int, int, int] = (200, 900, 740, 1320)
# 蓝色「维修」按钮上沿安全点（bbox y=[1207..1296]，严格避开 shortage_modal_buy_diamond y1=1215）
FLEET_DETAIL_REPAIR_SAFE_PT: tuple[float, float] = (446.0, 1210.0)
FLEET_DETAIL_SAFE_DISMISS_PT: tuple[float, float] = (25.0, 800.0)


@dataclass(frozen=True)
class WorldFleetRepairBatchResult:
    """大世界舰队批量普通汽油维修执行结果。"""

    repaired_fleets: tuple[int, ...] = ()
    full_fleets: tuple[int, ...] = ()
    evidences: tuple[ActionEvidence, ...] = ()
    preempted: bool = False


def repair_world_fleets_on_map(
    ctx: TaskExecutionContext,
    fleet_indices: Sequence[int],
    *,
    label_prefix: str,
    evidence_kind: str,
    evidence_summary_prefix: str,
) -> WorldFleetRepairBatchResult:
    """在大世界主图依次点选指定空闲舰队肖像并触发普通汽油满血维修（绝不耗钻加速）。"""
    repaired_fleets: list[int] = []
    full_fleets: list[int] = []
    evidences: list[ActionEvidence] = []

    for idx in fleet_indices:
        _io.raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return WorldFleetRepairBatchResult(
                repaired_fleets=tuple(repaired_fleets),
                full_fleets=tuple(full_fleets),
                evidences=tuple(evidences),
                preempted=True,
            )
        if idx < 0 or idx >= len(WORLD_FLEET_PORTRAIT_PTS):
            continue

        _io.click(
            ctx,
            WORLD_FLEET_PORTRAIT_PTS[idx],
            label=f"{label_prefix}:select_fleet_{idx + 1}",
        )
        _io.click(
            ctx,
            WORLD_FLEET_VIEW_BTN_PT,
            label=f"{label_prefix}:view_fleet_{idx + 1}",
        )
        detail_frame = _io.capture(ctx)
        lines = _io.ocr_lines(
            ctx,
            detail_frame,
            FLEET_DETAIL_OCR_ROI,
            roi_name=f"{label_prefix}_fleet_{idx + 1}_detail",
        )
        texts = [ln.compact for ln in lines]
        has_detail = any("耐久度" in t for t in texts)
        has_repair_btn = any(t == "维修" for t in texts)
        already_repairing = any("正在维修" in t or "加速" in t for t in texts)

        if has_detail and has_repair_btn and not already_repairing:
            _io.click(
                ctx,
                FLEET_DETAIL_REPAIR_SAFE_PT,
                label=f"{label_prefix}:repair_fleet_{idx + 1}",
            )
            after_frame = _io.capture(ctx)
            after_lines = _io.ocr_lines(
                ctx,
                after_frame,
                FLEET_DETAIL_AFTER_OCR_ROI,
                roi_name=f"{label_prefix}_fleet_{idx + 1}_after",
            )
            after_texts = [ln.compact for ln in after_lines]
            verified_repairing = any(
                "正在维修" in t or "停止维修" in t or "亭止维修" in t
                for t in after_texts
            )
            if verified_repairing:
                repaired_fleets.append(idx + 1)
                evidences.append(
                    ActionEvidence(
                        kind=evidence_kind,
                        summary=f"{evidence_summary_prefix}启动舰队 {idx + 1} 普通汽油满血维修",
                        before="damaged_idle",
                        after="repairing",
                        verified=True,
                        frame_id=after_frame.frame_id,
                    )
                )
        elif has_detail:
            full_fleets.append(idx + 1)

        if has_detail:
            _io.click(
                ctx,
                FLEET_DETAIL_SAFE_DISMISS_PT,
                label=f"{label_prefix}:close_fleet_{idx + 1}",
            )

    return WorldFleetRepairBatchResult(
        repaired_fleets=tuple(repaired_fleets),
        full_fleets=tuple(full_fleets),
        evidences=tuple(evidences),
        preempted=False,
    )


def close_world_fleet_detail_if_open(
    ctx: TaskExecutionContext,
    *,
    label: str,
    roi_name: str,
) -> None:
    """撤退辅助：若大世界舰队详情弹窗仍开启，点击左侧安全空白区关闭。"""
    cur: CapturedFrame = _io.capture(ctx)
    lines = _io.ocr_lines(ctx, cur, FLEET_DETAIL_OCR_ROI, roi_name=roi_name)
    if any("耐久度" in ln.compact for ln in lines):
        _io.click(ctx, FLEET_DETAIL_SAFE_DISMISS_PT, label=label)


__all__ = [
    "FLEET_DETAIL_AFTER_OCR_ROI",
    "FLEET_DETAIL_OCR_ROI",
    "FLEET_DETAIL_REPAIR_SAFE_PT",
    "FLEET_DETAIL_SAFE_DISMISS_PT",
    "WORLD_FLEET_PORTRAIT_PTS",
    "WORLD_FLEET_VIEW_BTN_PT",
    "WorldFleetRepairBatchResult",
    "close_world_fleet_detail_if_open",
    "repair_world_fleets_on_map",
]
