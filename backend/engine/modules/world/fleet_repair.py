"""大世界舰队普通汽油满血维修共享视觉执行模块（供城战前维修与货轮后维修复用）。

实机标定（894×1674，夹具 `data/runtime-artifacts/fixtures/fleet_repair_live/`）：
- 大世界左下角三支舰队肖像：`(65, 1365)` / `(195, 1365)` / `(314, 1365)`；
- 点肖像后地图居中出现「查看」圆钮：`(447, 955)`；
- 舰队详情弹窗内出现普通汽油「维修」蓝钮（实机 bbox `x=[323..570], y=[1207..1296]`）时，
  点击上沿安全点 `(446, 1211)` 并收紧 `safe_radius_px=2.0`（落点严格锁在 `y∈[1209..1213]`，零命中黑名单、零钻石加速）；
- 复采帧核验出现「正在维修中」/「停止维修」作为正交证据，随后点击左侧空白 `(25, 800)` 关闭详情。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.world import _io
from backend.engine.modules.world.fleet_service import WorldFleetService
from backend.engine.modules.world.fleet_solver import FleetState
from backend.engine.modules.world.treasure_loot_vision import (
    FLEET_MAX_DURABILITY_MAX,
    FLEET_MAX_DURABILITY_MIN,
)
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
# 蓝色「维修」按钮上沿安全点（实测蓝钮实心区 y=[1207..1297]，下方 shortage_modal_buy_diamond y1=1215；
# 配合 safe_radius_px=2.0 将抖动落点严格锁在 y=[1209..1213]，100% 必中蓝钮且数学隔离禁区）
FLEET_DETAIL_REPAIR_SAFE_PT: tuple[float, float] = (446.0, 1211.0)
FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX: float = 2.0
FLEET_DETAIL_REPAIR_POST_SETTLE_S: float = 0.35
FLEET_DETAIL_SAFE_DISMISS_PT: tuple[float, float] = (25.0, 800.0)


_DURABILITY_FRACTION_RE = re.compile(r"耐久度\s*[:：]?\s*(\d+)\s*/\s*(\d+)")


@dataclass(frozen=True)
class WorldFleetRepairBatchResult:
    """大世界舰队批量普通汽油维修执行结果。"""

    repaired_fleets: tuple[int, ...] = ()
    full_fleets: tuple[int, ...] = ()
    evidences: tuple[ActionEvidence, ...] = ()
    preempted: bool = False
    observed_max_durabilities: Mapping[int, int] = field(default_factory=dict)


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
    observed_max_durabilities: dict[int, int] = {}

    for idx in fleet_indices:
        _io.raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return WorldFleetRepairBatchResult(
                repaired_fleets=tuple(repaired_fleets),
                full_fleets=tuple(full_fleets),
                evidences=tuple(evidences),
                preempted=True,
                observed_max_durabilities=observed_max_durabilities,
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
        for t in texts:
            m_dur = _DURABILITY_FRACTION_RE.search(t)
            if m_dur is not None:
                max_val = int(m_dur.group(2))
                if FLEET_MAX_DURABILITY_MIN <= max_val <= FLEET_MAX_DURABILITY_MAX:
                    observed_max_durabilities[idx] = max_val
                break
        has_repair_btn = any(t == "维修" for t in texts)
        already_repairing = any("正在维修" in t or "加速" in t for t in texts)

        if has_detail and has_repair_btn and not already_repairing:
            base_settle = _io.settle_s(ctx)
            repair_settle = (
                max(FLEET_DETAIL_REPAIR_POST_SETTLE_S, base_settle)
                if base_settle > 0.0
                else 0.0
            )
            _io.click(
                ctx,
                FLEET_DETAIL_REPAIR_SAFE_PT,
                label=f"{label_prefix}:repair_fleet_{idx + 1}",
                safe_radius_px=FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX,
                settle=repair_settle,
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
        observed_max_durabilities=observed_max_durabilities,
    )


def read_busy_fleet_countdowns(
    fleet_service: WorldFleetService,
    ctx: TaskExecutionContext,
    fleet_indices: Sequence[int],
    *,
    frame: CapturedFrame | None = None,
    include_garrisoned: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """零弹窗读取大世界左下角「我的舰队」栏，返回指定槽位中忙碌（行军/可选驻防交战）舰队索引及有效剩余倒计时（秒）。"""
    try:
        status = fleet_service.read_world_status(ctx, frame)
    except FATAL_PASSTHROUGH_EXCEPTIONS:
        raise
    except RuntimeError:
        return (), ()
    if status is None or not status.slots:
        return (), ()
    slot_by_idx = {slot.index: slot for slot in status.slots}
    busy_states = (
        (FleetState.MARCHING, FleetState.GARRISONED)
        if include_garrisoned
        else (FleetState.MARCHING,)
    )
    busy_indices: list[int] = []
    remaining_secs: list[int] = []
    for idx in fleet_indices:
        slot = slot_by_idx.get(idx)
        if slot is not None and slot.state in busy_states:
            busy_indices.append(idx)
            if slot.march_remaining_s is not None and slot.march_remaining_s > 0:
                remaining_secs.append(int(slot.march_remaining_s))
    return tuple(busy_indices), tuple(remaining_secs)


read_marching_fleet_countdowns = read_busy_fleet_countdowns


async def persist_world_module_cooldowns(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    updates: Mapping[str, int],
    runtime_extras: Mapping[str, Any] | None = None,
) -> None:
    """共享冷却持久化：原子写入 EngineSink 并同步刷新当前与 legacy runtime_state 镜像。"""
    normalized = {str(k): int(v) for k, v in updates.items()}
    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(module_id, normalized)
    updated_rt = dict(ctx.runtime_state)
    merged_cds = dict(updated_rt.get("cooldowns") or {})
    for k, v in normalized.items():
        merged_cds[f"{module_id}:{k}"] = v
    updated_rt["cooldowns"] = merged_cds
    if runtime_extras:
        for ek, ev in runtime_extras.items():
            updated_rt[str(ek)] = ev
    ctx.runtime_state = updated_rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)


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
    "FLEET_DETAIL_REPAIR_POST_SETTLE_S",
    "FLEET_DETAIL_REPAIR_SAFE_PT",
    "FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX",
    "FLEET_DETAIL_SAFE_DISMISS_PT",
    "WORLD_FLEET_PORTRAIT_PTS",
    "WORLD_FLEET_VIEW_BTN_PT",
    "WorldFleetRepairBatchResult",
    "close_world_fleet_detail_if_open",
    "persist_world_module_cooldowns",
    "read_busy_fleet_countdowns",
    "read_marching_fleet_countdowns",
    "repair_world_fleets_on_map",
]
