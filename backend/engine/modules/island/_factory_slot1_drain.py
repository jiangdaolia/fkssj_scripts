"""非空生产队列队首 5.0s 递归放行与判类独立子模块（ADR-0016）。

职责边界：
- 仅处理进厂巡检时队列非空（`initial_queue_occupied > 0`）的队首观察、递归放行与秒产/非秒产判类；
- 严格基于真实时钟（`clock.monotonic()`）与睡眠累计双口径受 `5.0s` 上限约束，避免真机截帧/OCR 耗时拖长轮询；
- 严禁依赖界面「可领取」气泡参与业务判类，且保持 50ms 软抢占与人工退让硬中断；
- Phase 1（原第 1 槽）绝不自判秒产，Phase 1 / Phase 2 停满 5s 未出队且未减槽均统一确认非秒产（含已知永久秒产自愈降级）。
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from backend.engine.factory_progress_ledger import needs_instant_probe
from backend.engine.modules.island._vision_helpers import sleep_preemptible
from backend.engine.recipe_dag import DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
from backend.vision.ports import CapturedFrame

DEFAULT_SLOT1_NON_INSTANT_PROBE_S: float = 5.0
DEFAULT_SLOT1_PROBE_POLL_S: float = 0.5


@dataclass(frozen=True)
class Slot1Observation:
    """单帧工厂队列观测快照（收敛原 5 元组 Data Clump）。"""

    slot1_item: str | None
    queue_occupied: int
    slot_items: list[str | None] | None
    bldg_in_progress: dict[str, int]
    slot1_remaining_s: float | None


@dataclass(frozen=True)
class Slot1DrainResult:
    """非空队列队首 5s 递归放行与判类结果。"""

    slot1_blocked: bool
    preempted: bool
    queue_changed: bool
    slot1_item: str
    queue_occupied: int
    slot_items: list[str | None] | None
    bldg_in_progress: dict[str, int]
    slot1_remaining_s: float | None
    latest_frame: CapturedFrame


def classify_slot1_probe_result(
    *,
    before_slot1_item: str,
    before_queue_count: int,
    after_slot1_item: str | None,
    after_queue_count: int,
    after_cd1: float | None = None,
) -> Literal["skip", "non_instant"]:
    """队列非空第 1 槽停等探测纯判类：仅在确证非秒产时返回 `non_instant`，绝不判秒产。

    - 严禁使用「可领取」气泡参与任何判类；
    - 队列总数减少（`after_queue_count < before_queue_count`）一律 `skip`
      （防止 `[淡水, 淡水] -> [淡水]` 前个秒产走掉、后个同名顶上误判）；
    - 超时后第 1 槽仍是同一个物品，或无法重匹配但第 1 槽仍有 `> 5s` 倒计时且队列数未减 → `non_instant`；
    - 其余情形（消失/换人/未知）→ `skip`。
    """
    if not before_slot1_item or before_queue_count <= 0:
        return "skip"
    if after_queue_count < before_queue_count:
        return "skip"
    if after_slot1_item == before_slot1_item:
        return "non_instant"
    if (
        after_slot1_item is None
        and after_cd1 is not None
        and after_cd1 > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    ):
        return "non_instant"
    return "skip"


def _read_monotonic_s(ctx: Any) -> float | None:
    ports = getattr(ctx, "ports", None)
    clock = getattr(ports, "clock", None) if ports is not None else None
    mono_fn = getattr(clock, "monotonic", None)
    if callable(mono_fn):
        try:
            return float(mono_fn())
        except Exception:
            return None
    return None


def probe_and_drain_non_empty_slot1(
    ctx: Any,
    state: Any,
    *,
    frame: CapturedFrame,
    initial_observation: Slot1Observation,
    effective_instant_items: set[str],
    prior_observed: Collection[str],
    newly_observed_instant: set[str],
    observe_frame: Callable[[CapturedFrame], Slot1Observation],
    capture_next_frame: Callable[[], CapturedFrame],
    confirm_instant_permanent: Callable[[str], Sequence[str]],
    confirm_long_non_instant: Callable[[str, float | None], Sequence[str]],
    queue_capacity: int = 6,
    probe_timeout_s: float = DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    poll_interval_s: float = DEFAULT_SLOT1_PROBE_POLL_S,
) -> Slot1DrainResult:
    """执行非空队列队首 5.0s 递归放行与判类状态机。"""
    cur_slot1 = initial_observation.slot1_item or ""
    cur_occ = min(queue_capacity, max(0, int(initial_observation.queue_occupied)))
    cur_slots = (
        list(initial_observation.slot_items)
        if initial_observation.slot_items is not None
        else None
    )
    cur_in_prog = dict(initial_observation.bldg_in_progress)
    cur_cd1 = initial_observation.slot1_remaining_s
    cur_frame = frame
    initial_slot1_item = cur_slot1
    queue_changed = False

    if cur_occ <= 0:
        return Slot1DrainResult(
            slot1_blocked=False,
            preempted=False,
            queue_changed=False,
            slot1_item="",
            queue_occupied=0,
            slot_items=cur_slots,
            bldg_in_progress=cur_in_prog,
            slot1_remaining_s=cur_cd1,
            latest_frame=cur_frame,
        )

    def _confirm_stayed_non_instant(
        expected_slot1: str,
        expected_occ: int,
        after_obs: Slot1Observation,
    ) -> None:
        """统一处理 Phase 1 / Phase 2 停满 5s 仍未出队未减槽的非秒产确证（含已知永久秒产自愈降级）。"""
        if not expected_slot1:
            return
        classification = classify_slot1_probe_result(
            before_slot1_item=expected_slot1,
            before_queue_count=expected_occ,
            after_slot1_item=after_obs.slot1_item,
            after_queue_count=after_obs.queue_occupied,
            after_cd1=after_obs.slot1_remaining_s,
        )
        if classification == "non_instant":
            after_cd1 = after_obs.slot1_remaining_s
            confirm_long_non_instant(
                expected_slot1,
                after_cd1
                if after_cd1 is not None
                and after_cd1 > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
                else None,
            )
            effective_instant_items.discard(expected_slot1)

    def _wait_for_dequeue(
        expected_slot1: str,
        expected_occ: int,
        base_frame: CapturedFrame,
        base_obs: Slot1Observation,
    ) -> tuple[
        Literal["dequeued", "stayed", "preempted"],
        Slot1Observation,
        CapturedFrame,
    ]:
        timeout = max(0.0, float(probe_timeout_s))
        step_poll = max(0.1, float(poll_interval_s))
        start_mono = _read_monotonic_s(ctx)
        slept_acc = 0.0
        last_obs = base_obs
        latest_f = base_frame
        while True:
            now_mono = _read_monotonic_s(ctx) if start_mono is not None else None
            real_elapsed = (
                max(0.0, now_mono - start_mono)
                if (start_mono is not None and now_mono is not None)
                else 0.0
            )
            effective_elapsed = max(real_elapsed, slept_acc)
            remaining_s = timeout - effective_elapsed
            if remaining_s <= 1e-6:
                break
            step_s = min(step_poll, remaining_s)
            if sleep_preemptible(ctx, step_s):
                return "preempted", last_obs, latest_f
            slept_acc += step_s
            poll_frame = capture_next_frame()
            latest_f = poll_frame
            obs = observe_frame(poll_frame)
            last_obs = obs
            dequeued = (
                obs.queue_occupied == 0
                or obs.queue_occupied < expected_occ
                or (
                    obs.slot1_item is not None
                    and bool(expected_slot1)
                    and obs.slot1_item != expected_slot1
                )
            )
            if dequeued:
                return "dequeued", obs, poll_frame
        return "stayed", last_obs, latest_f

    # Phase 1：原第 1 槽检查
    if cur_slot1 and cur_slot1 in state.daily.daily_non_instant_items:
        return Slot1DrainResult(
            slot1_blocked=True,
            preempted=False,
            queue_changed=False,
            slot1_item=cur_slot1,
            queue_occupied=cur_occ,
            slot_items=cur_slots,
            bldg_in_progress=cur_in_prog,
            slot1_remaining_s=cur_cd1,
            latest_frame=cur_frame,
        )

    orig_base = Slot1Observation(
        slot1_item=cur_slot1 or None,
        queue_occupied=cur_occ,
        slot_items=cur_slots,
        bldg_in_progress=cur_in_prog,
        slot1_remaining_s=cur_cd1,
    )
    orig_status, orig_obs, orig_frame = _wait_for_dequeue(
        cur_slot1, cur_occ, cur_frame, orig_base
    )
    cur_frame = orig_frame
    if orig_status == "preempted":
        return Slot1DrainResult(
            slot1_blocked=True,
            preempted=True,
            queue_changed=queue_changed,
            slot1_item=cur_slot1,
            queue_occupied=cur_occ,
            slot_items=cur_slots,
            bldg_in_progress=cur_in_prog,
            slot1_remaining_s=cur_cd1,
            latest_frame=cur_frame,
        )
    if orig_status == "stayed":
        _confirm_stayed_non_instant(cur_slot1, cur_occ, orig_obs)
        final_slot1 = (
            orig_obs.slot1_item if orig_obs.slot1_item is not None else cur_slot1
        )
        return Slot1DrainResult(
            slot1_blocked=True,
            preempted=False,
            queue_changed=(
                orig_obs.queue_occupied != cur_occ
                or (final_slot1 != initial_slot1_item)
            ),
            slot1_item=final_slot1,
            queue_occupied=orig_obs.queue_occupied,
            slot_items=orig_obs.slot_items,
            bldg_in_progress=orig_obs.bldg_in_progress,
            slot1_remaining_s=orig_obs.slot1_remaining_s,
            latest_frame=cur_frame,
        )

    # 原第 1 槽已出队（绝不对原第 1 槽自判秒产）-> 更新队列状态并进入 Phase 2（新顶上槽循环）
    queue_changed = True
    cur_slot1 = orig_obs.slot1_item or ""
    cur_occ = orig_obs.queue_occupied
    cur_slots = orig_obs.slot_items
    cur_in_prog = orig_obs.bldg_in_progress
    cur_cd1 = orig_obs.slot1_remaining_s

    # Phase 2：新顶上槽循环（从零开始计时，安全上限 queue_capacity 轮）
    for _ in range(queue_capacity):
        if cur_occ <= 0:
            return Slot1DrainResult(
                slot1_blocked=False,
                preempted=False,
                queue_changed=True,
                slot1_item="",
                queue_occupied=0,
                slot_items=cur_slots,
                bldg_in_progress={},
                slot1_remaining_s=None,
                latest_frame=cur_frame,
            )

        if cur_slot1 and cur_slot1 in state.daily.daily_non_instant_items:
            return Slot1DrainResult(
                slot1_blocked=True,
                preempted=False,
                queue_changed=True,
                slot1_item=cur_slot1,
                queue_occupied=cur_occ,
                slot_items=cur_slots,
                bldg_in_progress=cur_in_prog,
                slot1_remaining_s=cur_cd1,
                latest_frame=cur_frame,
            )

        is_known_instant = bool(cur_slot1) and (
            cur_slot1 in state.permanent.permanent_instant_items
            or cur_slot1 in effective_instant_items
        )
        is_unknown = (
            bool(cur_slot1)
            and not is_known_instant
            and needs_instant_probe(state, cur_slot1)
        )

        next_base = Slot1Observation(
            slot1_item=cur_slot1 or None,
            queue_occupied=cur_occ,
            slot_items=cur_slots,
            bldg_in_progress=cur_in_prog,
            slot1_remaining_s=cur_cd1,
        )
        next_status, next_obs, next_frame = _wait_for_dequeue(
            cur_slot1, cur_occ, cur_frame, next_base
        )
        cur_frame = next_frame
        if next_status == "preempted":
            return Slot1DrainResult(
                slot1_blocked=True,
                preempted=True,
                queue_changed=True,
                slot1_item=cur_slot1,
                queue_occupied=cur_occ,
                slot_items=cur_slots,
                bldg_in_progress=cur_in_prog,
                slot1_remaining_s=cur_cd1,
                latest_frame=cur_frame,
            )
        if next_status == "dequeued":
            if is_unknown:
                # 新顶上未知槽在 5.0s 内出队 -> 货真价实确认为永久秒产（+ 向上/同厂向短对称传播）
                promoted = confirm_instant_permanent(cur_slot1)
                effective_instant_items.add(cur_slot1)
                effective_instant_items.update(state.permanent.permanent_instant_items)
                if promoted:
                    effective_instant_items.update(promoted)
                if cur_slot1 not in prior_observed:
                    newly_observed_instant.add(cur_slot1)
            cur_slot1 = next_obs.slot1_item or ""
            cur_occ = next_obs.queue_occupied
            cur_slots = next_obs.slot_items
            cur_in_prog = next_obs.bldg_in_progress
            cur_cd1 = next_obs.slot1_remaining_s
            continue

        # 新顶上槽 5.0s 后仍未出队且未减槽 -> 统一确认为当日非秒产（含已知永久秒产自愈降级），立刻停等阻塞
        _confirm_stayed_non_instant(cur_slot1, cur_occ, next_obs)
        final_slot1 = (
            next_obs.slot1_item if next_obs.slot1_item is not None else cur_slot1
        )
        return Slot1DrainResult(
            slot1_blocked=True,
            preempted=False,
            queue_changed=True,
            slot1_item=final_slot1,
            queue_occupied=next_obs.queue_occupied,
            slot_items=next_obs.slot_items,
            bldg_in_progress=next_obs.bldg_in_progress,
            slot1_remaining_s=next_obs.slot1_remaining_s,
            latest_frame=cur_frame,
        )

    return Slot1DrainResult(
        slot1_blocked=(cur_occ > 0),
        preempted=False,
        queue_changed=True,
        slot1_item=cur_slot1,
        queue_occupied=cur_occ,
        slot_items=cur_slots,
        bldg_in_progress=cur_in_prog,
        slot1_remaining_s=cur_cd1,
        latest_frame=cur_frame,
    )


__all__ = [
    "DEFAULT_SLOT1_NON_INSTANT_PROBE_S",
    "DEFAULT_SLOT1_PROBE_POLL_S",
    "Slot1DrainResult",
    "Slot1Observation",
    "classify_slot1_probe_result",
    "probe_and_drain_non_empty_slot1",
]
