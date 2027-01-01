"""大世界舰队普通汽油满血维修共享视觉执行模块（供城战前维修与货轮后维修复用）。

实机标定（894×1674，夹具 `data/runtime-artifacts/fixtures/fleet_repair_live/`）：
- 大世界左下角三支舰队肖像：`(65, 1365)` / `(195, 1365)` / `(314, 1365)`；
- 点肖像后地图居中出现「查看」圆钮：`(447, 955)`；
- 舰队详情弹窗内出现普通汽油「维修」蓝钮（实机 bbox `x=[323..570], y=[1207..1296]`）时，
  点击上沿安全点 `(446, 1211)` 并收紧 `safe_radius_px=2.0`（落点严格锁在 `y∈[1209..1213]`，零命中黑名单、零钻石加速）；
- 多队连续维修时，优先从编号最大的目标舰队点开一次详情，复用弹窗左侧零黑名单 `<` 切换箭头
  `(24, 296)`（实机 bbox `x=[9..40], y=[253..339]`）倒序连续左切 `3 → 2 → 1` 并经标题 OCR 验真，
  全程免去反复关窗重开肖像/查看（左切未命中时自动回退至肖像点开兜底）；
- 复采帧核验出现「正在维修中」/「停止维修」作为正交证据，全部处理完成后点击左侧空白 `(25, 800)` 统一关闭详情。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.shared.vision_io import (
    WORLD_POST_CLICK_SETTLE_SCALE,
    capture_frame,
    ocr_lines_abs,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click_pt,
    sleep_interruptible,
    sync_runtime_state_to_ctx,
)
from backend.engine.shared.world_fleet.fleet_service import CheckboxState, WorldFleetService
from backend.engine.shared.world_fleet.fleet_solver import FleetState
from backend.engine.shared.world_fleet.fleet_state import FleetSelectSnapshot
from backend.engine.shared.world_fleet.layout import (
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
# 首次点左下舰队肖像会触发大地图镜头平移至舰队驻地（实测 ~0.4~0.6s），须等镜头稳定弹出「查看」圆钮后再点
FLEET_PORTRAIT_PAN_SETTLE_S: float = 0.65
FLEET_DETAIL_ARROW_SETTLE_S: float = 0.35
# 详情弹窗左侧 `<` 上一舰队切换箭头（实机 detail_fleet2/3.png 标定 bbox x=[9..40], y=[253..339]，零命中全部黑名单）
FLEET_DETAIL_PREV_FLEET_PT: tuple[float, float] = (24.0, 296.0)
FLEET_DETAIL_SAFE_DISMISS_PT: tuple[float, float] = (25.0, 800.0)


_DURABILITY_FRACTION_RE = re.compile(r"耐久度\s*[:：]?\s*(\d+)\s*/\s*(\d+)")
_FLEET_DETAIL_TITLE_RE = re.compile(r"远征舰队([一二三123])")
_FLEET_TITLE_CHAR_TO_IDX: dict[str, int] = {
    "一": 0,
    "1": 0,
    "二": 1,
    "2": 1,
    "三": 2,
    "3": 2,
}


def _parse_fleet_detail_index(texts: Sequence[str]) -> int | None:
    for t in texts:
        m = _FLEET_DETAIL_TITLE_RE.search(t)
        if m is not None:
            return _FLEET_TITLE_CHAR_TO_IDX.get(m.group(1))
    return None


def _read_fleet_detail_state(
    ctx: TaskExecutionContext,
    *,
    label_prefix: str,
    tag: str,
) -> tuple[list[str], bool, int | None]:
    detail_frame = capture_frame(ctx)
    lines = ocr_lines_abs(
        ctx,
        detail_frame,
        FLEET_DETAIL_OCR_ROI,
        roi_name=f"{label_prefix}_{tag}_detail",
    )
    texts = [ln.compact for ln in lines]
    has_detail = any("耐久度" in t for t in texts)
    detail_idx = _parse_fleet_detail_index(texts) if has_detail else None
    return texts, has_detail, detail_idx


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
    """在大世界主图依次检修指定空闲舰队并触发普通汽油满血维修（多队优先倒序复用左侧 `<` 箭头连切，绝不耗钻加速）。"""
    repaired_fleets: list[int] = []
    full_fleets: list[int] = []
    evidences: list[ActionEvidence] = []
    observed_max_durabilities: dict[int, int] = {}

    valid_unique: list[int] = []
    for raw_idx in fleet_indices:
        idx = int(raw_idx)
        if 0 <= idx < len(WORLD_FLEET_PORTRAIT_PTS) and idx not in valid_unique:
            valid_unique.append(idx)
    # 多队时按降序（如 3->2->1）处理，从而只需点开一次详情并全程复用零黑名单左侧 `<` 箭头切换
    ordered_targets = sorted(valid_unique, reverse=True)

    detail_open = False
    current_detail_idx: int | None = None

    for idx in ordered_targets:
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return WorldFleetRepairBatchResult(
                repaired_fleets=tuple(sorted(repaired_fleets)),
                full_fleets=tuple(sorted(full_fleets)),
                evidences=tuple(evidences),
                preempted=True,
                observed_max_durabilities=observed_max_durabilities,
            )

        texts: list[str] = []
        has_detail = False
        observed_idx: int | None = None

        # 1. 若已在更大编号舰队详情内，优先点左侧零黑名单 `<` 箭头连续左切至目标舰队（有界最多步数 = 差值）
        base_settle = post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
        pan_settle = (
            max(FLEET_PORTRAIT_PAN_SETTLE_S, base_settle) if base_settle > 0.0 else 0.0
        )
        arrow_settle = (
            max(FLEET_DETAIL_ARROW_SETTLE_S, base_settle) if base_settle > 0.0 else 0.0
        )
        if (
            detail_open
            and current_detail_idx is not None
            and current_detail_idx > idx
        ):
            max_steps = current_detail_idx - idx
            for step in range(max_steps):
                raise_if_interrupted(ctx)
                safe_click_pt(
                    ctx,
                    FLEET_DETAIL_PREV_FLEET_PT,
                    label=f"{label_prefix}:prev_fleet_{step + 1}_to_{idx + 1}",
                    settle_s=arrow_settle,
                )
                texts, has_detail, observed_idx = _read_fleet_detail_state(
                    ctx,
                    label_prefix=label_prefix,
                    tag=f"fleet_{idx + 1}_prev_{step + 1}",
                )
                if not has_detail:
                    detail_open = False
                    current_detail_idx = None
                    break
                if observed_idx is None or observed_idx >= current_detail_idx:
                    # 箭头点击未切动标题 -> 回退肖像兜底
                    break
                current_detail_idx = observed_idx
                if observed_idx <= idx:
                    break

        # 2. 若未借箭头精准切到目标舰队，则先关旧弹窗（如有）再通过大地图肖像 +「查看」兜底打开
        if not (has_detail and observed_idx == idx):
            if detail_open:
                safe_click_pt(
                    ctx,
                    FLEET_DETAIL_SAFE_DISMISS_PT,
                    label=f"{label_prefix}:close_fleet_before_{idx + 1}",
                    settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
                )
                detail_open = False
                current_detail_idx = None
            safe_click_pt(
                ctx,
                WORLD_FLEET_PORTRAIT_PTS[idx],
                label=f"{label_prefix}:select_fleet_{idx + 1}",
                settle_s=pan_settle,
            )
            safe_click_pt(
                ctx,
                WORLD_FLEET_VIEW_BTN_PT,
                label=f"{label_prefix}:view_fleet_{idx + 1}",
                settle_s=arrow_settle,
            )
            texts, has_detail, observed_idx = _read_fleet_detail_state(
                ctx,
                label_prefix=label_prefix,
                tag=f"fleet_{idx + 1}",
            )
            if not has_detail and base_settle > 0.0:
                # 首次大地图镜头长距离平移偏慢时，多等 0.4s 补点一次「查看」圆钮
                sleep_interruptible(ctx, 0.4)
                safe_click_pt(
                    ctx,
                    WORLD_FLEET_VIEW_BTN_PT,
                    label=f"{label_prefix}:view_fleet_{idx + 1}_retry",
                    settle_s=arrow_settle,
                )
                texts, has_detail, observed_idx = _read_fleet_detail_state(
                    ctx,
                    label_prefix=label_prefix,
                    tag=f"fleet_{idx + 1}_retry",
                )
            detail_open = has_detail
            current_detail_idx = observed_idx

        # 若标题明示为另一支非目标舰队（如地图漂移点错肖像），严禁误修目标外舰队
        if has_detail and observed_idx is not None and observed_idx != idx:
            continue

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
            base_settle = post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
            repair_settle = (
                max(FLEET_DETAIL_REPAIR_POST_SETTLE_S, base_settle)
                if base_settle > 0.0
                else 0.0
            )
            safe_click_pt(
                ctx,
                FLEET_DETAIL_REPAIR_SAFE_PT,
                label=f"{label_prefix}:repair_fleet_{idx + 1}",
                safe_radius_px=FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX,
                settle_s=repair_settle,
            )
            after_frame = capture_frame(ctx)
            after_lines = ocr_lines_abs(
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

    if detail_open:
        safe_click_pt(
            ctx,
            FLEET_DETAIL_SAFE_DISMISS_PT,
            label=f"{label_prefix}:close_fleet_detail",
            settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
        )

    return WorldFleetRepairBatchResult(
        repaired_fleets=tuple(sorted(repaired_fleets)),
        full_fleets=tuple(sorted(full_fleets)),
        evidences=tuple(evidences),
        preempted=False,
        observed_max_durabilities=observed_max_durabilities,
    )


@dataclass(frozen=True)
class FleetSelectInlineRepairResult:
    """`选择舰队` 弹窗内原地点击右侧免费「维修」按钮的执行结果。"""

    repaired_indices: tuple[int, ...] = ()
    failed_indices: tuple[int, ...] = ()
    latest_frame: CapturedFrame | None = None
    latest_snapshot: FleetSelectSnapshot | None = None
    min_repair_remaining_s: int | None = None
    evidences: tuple[ActionEvidence, ...] = ()


def _republish_fleet_select_layer_a_hazards(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> None:
    ports = getattr(ctx, "ports", None)
    world_safety = getattr(ports.vision, "world_safety", None) if ports is not None else None
    detector = (
        getattr(world_safety, "detect_layer_a_hazards", None)
        if world_safety is not None
        else None
    )
    if callable(detector):
        try:
            detector(frame.frame_bgr, frame_id=frame.frame_id)
        except RuntimeError:
            pass


def repair_fleets_in_select_modal(
    ctx: TaskExecutionContext,
    fleet_service: WorldFleetService,
    *,
    frame: CapturedFrame,
    snapshot: FleetSelectSnapshot,
    fleet_indices: Sequence[int],
    label_prefix: str,
    evidence_kind: str,
    evidence_summary_prefix: str,
    require_low_durability_text: bool = False,
    settle_s: float = 0.0,
) -> FleetSelectInlineRepairResult:
    """在 `选择舰队` 弹窗内对指定空闲低耐久舰队逐行通过 `world_fleet_free_repair` 强上下文证明点击右侧蓝色「维修」按钮。

    安全与正交验真契约：
    - 每行点修前均经 `issue_fleet_free_repair_proof` 同帧验明空闲无倒计时 + 蓝色「维修」钮，绝不碰 `>>` 加速或付费项；
    - 每次点击后立刻复采帧并重刷 Layer A 禁区锁住新出现的 `>>` 加速按钮；
    - 复读选队快照正交核验该行已离开 `IDLE`（或隐藏复选框）才计入 `repaired_indices`，否则归入 `failed_indices` 交由外层大世界维修兜底。
    """
    unique_targets: list[int] = []
    for raw_idx in fleet_indices:
        idx = int(raw_idx)
        if 0 <= idx < len(WORLD_FLEET_PORTRAIT_PTS) and idx not in unique_targets:
            unique_targets.append(idx)
    ordered_targets = sorted(unique_targets)
    if not ordered_targets:
        return FleetSelectInlineRepairResult(
            latest_frame=frame,
            latest_snapshot=snapshot,
        )

    ports = getattr(ctx, "ports", None)
    world_safety = getattr(ports.vision, "world_safety", None) if ports is not None else None
    issuer = (
        getattr(world_safety, "issue_fleet_free_repair_proof", None)
        if world_safety is not None
        else None
    )
    clicker = (
        getattr(ports.input_driver, "click_with_context_proof", None)
        if ports is not None
        else None
    )
    if not callable(issuer) or not callable(clicker):
        return FleetSelectInlineRepairResult(
            failed_indices=tuple(ordered_targets),
            latest_frame=frame,
            latest_snapshot=snapshot,
        )

    repaired_indices: list[int] = []
    failed_indices: list[int] = []
    evidences: list[ActionEvidence] = []
    repair_remaining_secs: list[int] = []
    cur_frame = frame
    cur_snapshot: FleetSelectSnapshot | None = snapshot
    repair_settle = (
        max(FLEET_DETAIL_REPAIR_POST_SETTLE_S, settle_s) if settle_s > 0.0 else 0.0
    )

    for pos, idx in enumerate(ordered_targets):
        raise_if_interrupted(ctx)
        if cur_snapshot is None or not cur_snapshot.rows:
            failed_indices.extend(ordered_targets[pos:])
            break

        try:
            proof = issuer(
                cur_frame.frame_bgr,
                frame_id=cur_frame.frame_id,
                row_index=idx,
                require_low_durability_text=require_low_durability_text,
            )
        except TypeError:
            proof = issuer(
                cur_frame.frame_bgr,
                frame_id=cur_frame.frame_id,
                row_index=idx,
            )
        if proof is None:
            failed_indices.append(idx)
            continue

        clicker(proof, label=f"{label_prefix}:inline_repair_fleet_{idx + 1}")
        if repair_settle > 0.0:
            sleep_interruptible(ctx, repair_settle)

        cur_frame = capture_frame(ctx)
        _republish_fleet_select_layer_a_hazards(ctx, cur_frame)
        next_snapshot = fleet_service.read_fleet_select(ctx, cur_frame)
        if next_snapshot is None or not next_snapshot.rows:
            cur_snapshot = next_snapshot
            failed_indices.extend(ordered_targets[pos:])
            break

        cur_snapshot = next_snapshot
        row_after = next((r for r in cur_snapshot.rows if r.index == idx), None)
        started_repair = row_after is not None and (
            row_after.state is not FleetState.IDLE
            or row_after.checkbox is CheckboxState.HIDDEN
        )
        if started_repair and row_after is not None:
            repaired_indices.append(idx)
            if (
                row_after.march_remaining_s is not None
                and row_after.march_remaining_s > 0
            ):
                repair_remaining_secs.append(int(row_after.march_remaining_s))
            evidences.append(
                ActionEvidence(
                    kind=evidence_kind,
                    summary=f"{evidence_summary_prefix}在选队弹窗启动舰队 {idx + 1} 普通维修",
                    before="damaged_idle",
                    after="repairing",
                    verified=True,
                    frame_id=cur_frame.frame_id,
                )
            )
        else:
            failed_indices.append(idx)

    return FleetSelectInlineRepairResult(
        repaired_indices=tuple(repaired_indices),
        failed_indices=tuple(failed_indices),
        latest_frame=cur_frame,
        latest_snapshot=cur_snapshot,
        min_repair_remaining_s=(
            min(repair_remaining_secs) if repair_remaining_secs else None
        ),
        evidences=tuple(evidences),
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
    sync_runtime_state_to_ctx(ctx, updated_rt)


def close_world_fleet_detail_if_open(
    ctx: TaskExecutionContext,
    *,
    label: str,
    roi_name: str,
) -> None:
    """撤退辅助：若大世界舰队详情弹窗仍开启，点击左侧安全空白区关闭。"""
    cur: CapturedFrame = capture_frame(ctx)
    lines = ocr_lines_abs(ctx, cur, FLEET_DETAIL_OCR_ROI, roi_name=roi_name)
    if any("耐久度" in ln.compact for ln in lines):
        safe_click_pt(ctx, FLEET_DETAIL_SAFE_DISMISS_PT, label=label, settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)


__all__ = [
    "FLEET_DETAIL_AFTER_OCR_ROI",
    "FLEET_DETAIL_ARROW_SETTLE_S",
    "FLEET_DETAIL_OCR_ROI",
    "FLEET_DETAIL_PREV_FLEET_PT",
    "FLEET_DETAIL_REPAIR_POST_SETTLE_S",
    "FLEET_DETAIL_REPAIR_SAFE_PT",
    "FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX",
    "FLEET_DETAIL_SAFE_DISMISS_PT",
    "FLEET_PORTRAIT_PAN_SETTLE_S",
    "FleetSelectInlineRepairResult",
    "WORLD_FLEET_PORTRAIT_PTS",
    "WORLD_FLEET_VIEW_BTN_PT",
    "WorldFleetRepairBatchResult",
    "close_world_fleet_detail_if_open",
    "persist_world_module_cooldowns",
    "read_busy_fleet_countdowns",
    "read_marching_fleet_countdowns",
    "repair_fleets_in_select_modal",
    "repair_world_fleets_on_map",
]
