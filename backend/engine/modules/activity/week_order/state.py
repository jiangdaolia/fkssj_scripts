"""不差钱商人运行态、冷却读写、事件构造与执行状态载体（Layer 2）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence, TaskEventContribution
from backend.engine.shared.module_state import (
    extract_positive_int,
    persist_module_cooldowns,
    read_module_cooldown_ms,
)
from backend.engine.shared.vision_io import post_click_settle_s
from backend.vision.ports import CapturedFrame

from .layout import (
    ACTIVITY_CARD_NAME,
    WEEK_ORDER_COOLDOWN_KEY,
    WEEK_ORDER_COOLDOWN_KIND_KEY,
    WEEK_ORDER_MODULE_ID,
    WEEK_ORDER_RUNTIME_SNAPSHOT_KEY,
    WeekOrderPanelSnapshot,
    WeekOrderRunResult,
)


@dataclass
class WeekOrderDeliveryState:
    """单次进入不差钱商人面板的交付循环可变状态。"""

    module_id: str
    task_id: str
    current_frame: CapturedFrame
    snap: WeekOrderPanelSnapshot
    submit_wait_s: float
    submitted_count: int = 0
    grand_prize_claimed_now: bool = False
    action_evidences: list[ActionEvidence] = field(default_factory=list)
    no_change_retries: int = 0
    last_remaining_seconds: int | None = None
    last_remaining_text: str = ""

    def sync_remaining(self, snap: WeekOrderPanelSnapshot) -> None:
        if snap.remaining_seconds is not None:
            self.last_remaining_seconds = snap.remaining_seconds
        if snap.remaining_text:
            self.last_remaining_text = snap.remaining_text


def read_week_order_stored_cooldown(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = WEEK_ORDER_MODULE_ID,
    module_cooldowns: Mapping[str, int] | None = None,
) -> tuple[int | None, int | None]:
    """从持久化 runtime_state 读取 `(next_due_at_ms, cooldown_kind_code)`。

    同时兼容 `runtime_state["cooldowns"]["activity.weekOrder:..."]` 与
    `runtime_state["moduleCooldowns"]["activity.weekOrder"][...]`。
    """
    due_ms: int | None = None
    kind_code: int | None = None

    if isinstance(module_cooldowns, Mapping):
        due_ms = extract_positive_int(module_cooldowns.get(WEEK_ORDER_COOLDOWN_KEY))
        kind_code = extract_positive_int(module_cooldowns.get(WEEK_ORDER_COOLDOWN_KIND_KEY))

    if due_ms is None:
        due_ms = read_module_cooldown_ms(runtime_state, module_id, WEEK_ORDER_COOLDOWN_KEY)
    if kind_code is None:
        kind_code = read_module_cooldown_ms(runtime_state, module_id, WEEK_ORDER_COOLDOWN_KIND_KEY)

    return due_ms, kind_code


def should_preempt(ctx: TaskExecutionContext) -> bool:
    checker = getattr(ctx, "should_preempt", None)
    if callable(checker):
        return bool(checker())
    return False


def submit_settle_s(ctx: TaskExecutionContext) -> float:
    wait_s = post_click_settle_s(ctx)
    return max(0.8, wait_s) if wait_s > 0.0 else wait_s


def save_runtime_snapshot(
    ctx: TaskExecutionContext,
    result: WeekOrderRunResult,
) -> None:
    updated_rt = dict(ctx.runtime_state)
    updated_rt[WEEK_ORDER_RUNTIME_SNAPSHOT_KEY] = result.to_snapshot_dict()
    ctx.runtime_state = updated_rt


async def persist_week_order_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    cooldown_kind_code: int,
    result: WeekOrderRunResult,
) -> None:
    """持久化写入冷却到期时间与休眠类型，并同步更新 runtime_state 与快照。"""
    await persist_module_cooldowns(
        ctx,
        module_id,
        {
            WEEK_ORDER_COOLDOWN_KEY: int(next_due_at_ms),
            WEEK_ORDER_COOLDOWN_KIND_KEY: int(cooldown_kind_code),
        },
        runtime_extras={WEEK_ORDER_RUNTIME_SNAPSHOT_KEY: result.to_snapshot_dict()},
    )


def build_progress_event(
    *,
    submitted_count: int,
    grand_prize_claimed_now: bool,
    orders_done: int | None,
    orders_total: int | None,
) -> TaskEventContribution | None:
    """构造单次巡检交付/领奖的用户可见进展事件。"""
    if submitted_count <= 0 and not grand_prize_claimed_now:
        return None
    progress_str = (
        f"{orders_done}/{orders_total}"
        if (orders_done is not None and orders_total is not None)
        else ""
    )
    parts: list[str] = []
    if submitted_count > 0:
        parts.append(f"交付 {submitted_count} 单")
    if grand_prize_claimed_now:
        parts.append("领取中心大奖")
    action_summary = "并".join(parts)
    title = (
        f"不差钱商人：{action_summary}（{progress_str}）"
        if progress_str
        else f"不差钱商人：{action_summary}"
    )
    return TaskEventContribution(
        module=ACTIVITY_CARD_NAME,
        title=title,
        status="success",
        desc=title,
    )


__all__ = [
    "WeekOrderDeliveryState",
    "build_progress_event",
    "persist_week_order_cooldown",
    "read_week_order_stored_cooldown",
    "save_runtime_snapshot",
    "should_preempt",
    "submit_settle_s",
]
