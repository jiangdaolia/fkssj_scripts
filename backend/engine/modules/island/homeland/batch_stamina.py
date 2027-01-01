"""家园工坊批处理工坊体力 OCR 核验、2x 放大补读与保留线复检（`island.homeland.batch_stamina`）。"""

from __future__ import annotations

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island.homeland.batch_state import (
    BatchRunState,
    HomelandBatchTimings,
)
from backend.engine.modules.island.homeland.safety import make_ctx_ocr_fn
from backend.engine.modules.island.homeland.vision import (
    WORKSHOP_STAMINA_ROI,
    parse_stamina_from_ocr_lines,
    read_coins,
    read_stamina,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
    sleep_preemptible,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame

STAMINA_IDLE_MAX_EXPECTED_DROP: int = 5
STAMINA_BURST_DROP_TOLERANCE: int = 3
STAMINA_UPSCALE_MIN_STD: float = 3.0
MAX_STAMINA_RESERVE_RECHECKS: int = 2


def is_suspicious_stamina_drop(
    observed: int | None,
    baseline: int | None,
    *,
    max_expected_drop: int,
) -> bool:
    """判定工坊体力单帧读数是否相对基线发生物理不可能的异常暴跌（如将 44 漏位读成 4）。"""
    if observed is None or baseline is None:
        return False
    return (baseline - observed) > max(0, int(max_expected_drop))


def reconcile_stamina_1x_2x(
    val_1x: int | None,
    val_2x: int | None,
    *,
    baseline: int | None,
    max_expected_drop: int,
) -> int | None:
    """融合 1x 原图与 2x 双三次放大体力 OCR 读数，优先恢复 1x 漏位丢字。"""
    if val_2x is None:
        return val_1x
    if val_1x is None or val_1x == val_2x:
        return val_2x
    if baseline is not None:
        lo = max(0, baseline - max(0, int(max_expected_drop)))
        hi = baseline + 2
        ok_1x = lo <= val_1x <= hi
        ok_2x = lo <= val_2x <= hi
        if ok_2x and not ok_1x:
            return val_2x
        if ok_1x and not ok_2x:
            return val_1x
    s1, s2 = str(val_1x), str(val_2x)
    if val_2x > val_1x and s1 in s2:
        return val_2x
    return val_2x


def read_stamina_with_2x_fallback(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    val_1x: int | None,
    baseline: int | None,
    max_expected_drop: int,
    reserve: int = 0,
) -> int | None:
    """对非纯色真实帧在漏读、触及保留线或异常暴跌时追加 2x 放大 OCR 补读。"""
    needs_upscale = (
        val_1x is None
        or val_1x <= reserve
        or is_suspicious_stamina_drop(
            val_1x, baseline, max_expected_drop=max_expected_drop
        )
    )
    if not needs_upscale:
        return val_1x
    patch = crop_ref(frame.frame_bgr, *WORKSHOP_STAMINA_ROI)
    if patch.size == 0 or float(np.std(patch)) < STAMINA_UPSCALE_MIN_STD:
        return val_1x
    lines_2x = ocr_roi(
        ctx,
        frame,
        WORKSHOP_STAMINA_ROI,
        roi_name="homeland_stamina_2x",
        scale=2.0,
    )
    val_2x = parse_stamina_from_ocr_lines(lines_2x)
    return reconcile_stamina_1x_2x(
        val_1x,
        val_2x,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
    )


def retry_stamina_ocr_once(
    ctx: TaskExecutionContext,
    state: BatchRunState,
    *,
    timings: HomelandBatchTimings,
    also_read_coins: bool = False,
    baseline: int | None = None,
    max_expected_drop: int = STAMINA_IDLE_MAX_EXPECTED_DROP,
    reserve: int = 0,
    commit_state: bool = True,
) -> tuple[int | None, int | None, CapturedFrame | None, bool]:
    """工坊体力 OCR 瞬时漏读或异常暴跌时等待后重新截帧再 OCR 一遍（非纯色帧附带 2x 放大补读）。

    返回 `(retry_stamina, retry_coins, retry_frame, preempted)`。
    """
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return None, None, None, True
    if sleep_preemptible(ctx, timings.stamina_retry_delay_s):
        return None, None, None, True

    retry_frame = capture_frame(ctx)
    retry_ocr = make_ctx_ocr_fn(ctx, retry_frame)
    retry_1x = read_stamina(retry_frame.frame_bgr, ocr_roi_fn=retry_ocr)
    retry_stamina = read_stamina_with_2x_fallback(
        ctx,
        retry_frame,
        val_1x=retry_1x,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
        reserve=reserve,
    )
    retry_coins = (
        read_coins(retry_frame.frame_bgr, ocr_roi_fn=retry_ocr)
        if also_read_coins
        else None
    )
    if commit_state and retry_stamina is not None:
        state.latest_stamina = retry_stamina
        state.cur_frame = retry_frame
    if retry_coins is not None:
        state.latest_coins = retry_coins
    return retry_stamina, retry_coins, retry_frame, False


def confirm_stamina_reading(
    ctx: TaskExecutionContext,
    state: BatchRunState,
    *,
    frame: CapturedFrame,
    raw_stamina: int | None,
    baseline: int | None,
    max_expected_drop: int,
    reserve: int,
    timings: HomelandBatchTimings,
    also_read_coins: bool = False,
    allow_retry: bool = True,
    fallback_on_unconfirmed_drop: int | None = None,
) -> tuple[int | None, int | None, CapturedFrame, bool]:
    """核验顶部工坊体力读数：2x 放大补读 + 漏读/物理异常暴跌时重截帧复核。

    返回 `(verified_stamina, retry_coins, verified_frame, preempted)`。
    """
    val = read_stamina_with_2x_fallback(
        ctx,
        frame,
        val_1x=raw_stamina,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
        reserve=reserve,
    )
    is_drop = is_suspicious_stamina_drop(
        val, baseline, max_expected_drop=max_expected_drop
    )
    if not allow_retry or (val is not None and not is_drop):
        return val, None, frame, False

    retry_stamina, retry_coins, retry_frame, retry_preempted = retry_stamina_ocr_once(
        ctx,
        state,
        timings=timings,
        also_read_coins=also_read_coins,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
        reserve=reserve,
        commit_state=False,
    )
    if retry_preempted:
        return val, None, frame, True

    if val is None:
        if retry_stamina is not None and retry_frame is not None:
            state.latest_stamina = retry_stamina
            state.cur_frame = retry_frame
            return retry_stamina, retry_coins, retry_frame, False
        return None, retry_coins, frame, False

    # 首帧触发了物理不可能的异常暴跌（如 45 -> 4）：
    # 1) 重截帧恢复至合理范围 -> 采信重截帧；
    # 2) 两帧独立截帧读数一致（<= 2 误差，如人工退让期间手动消耗了体力）-> 采信真实新值；
    # 3) 重截帧仍漏读或与首帧矛盾 -> 拒收单帧暴跌脏值，回退安全基线。
    if retry_stamina is not None and retry_frame is not None:
        retry_is_drop = is_suspicious_stamina_drop(
            retry_stamina, baseline, max_expected_drop=max_expected_drop
        )
        if not retry_is_drop or abs(retry_stamina - val) <= 2:
            state.latest_stamina = retry_stamina
            state.cur_frame = retry_frame
            return retry_stamina, retry_coins, retry_frame, False
    safe_fallback = (
        fallback_on_unconfirmed_drop
        if fallback_on_unconfirmed_drop is not None
        else baseline
    )
    return safe_fallback, retry_coins, frame, False


def recheck_stamina_before_reserve_exit(
    ctx: TaskExecutionContext,
    state: BatchRunState,
    *,
    reserve: int,
    timings: HomelandBatchTimings,
) -> tuple[bool, bool]:
    """触发 stamina_reserved 提前收尾前强制重截帧 + 2x 放大复核。

    返回 `(should_continue_loop, preempted)`。
    """
    if (
        state.stamina_exhausted
        or state.stamina_reserve_recheck_frame_id == state.cur_frame.frame_id
        or state.stamina_reserve_recheck_count >= MAX_STAMINA_RESERVE_RECHECKS
    ):
        return False, False

    recheck_stamina, _, recheck_frame, recheck_preempted = retry_stamina_ocr_once(
        ctx,
        state,
        timings=timings,
        baseline=state.latest_stamina,
        max_expected_drop=STAMINA_IDLE_MAX_EXPECTED_DROP,
        reserve=reserve,
        commit_state=False,
    )
    if recheck_preempted:
        return False, True

    state.stamina_reserve_recheck_count += 1
    if recheck_frame is not None:
        state.cur_frame = recheck_frame
    state.stamina_reserve_recheck_frame_id = state.cur_frame.frame_id
    if recheck_stamina is not None:
        state.latest_stamina = recheck_stamina
        if recheck_stamina > reserve:
            return True, False
    return False, False


__all__ = [
    "MAX_STAMINA_RESERVE_RECHECKS",
    "STAMINA_BURST_DROP_TOLERANCE",
    "STAMINA_IDLE_MAX_EXPECTED_DROP",
    "STAMINA_UPSCALE_MIN_STD",
    "confirm_stamina_reading",
    "is_suspicious_stamina_drop",
    "read_stamina_with_2x_fallback",
    "recheck_stamina_before_reserve_exit",
    "reconcile_stamina_1x_2x",
    "retry_stamina_ocr_once",
]
