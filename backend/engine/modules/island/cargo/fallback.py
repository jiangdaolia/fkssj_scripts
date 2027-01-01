"""贸易港口高优按表礼让单箱安全回退装货路径（ADR-0022 / ADR-0027）。

当 `ModuleDemandTable` 中存在严格高于 `"trade"` 优先级的有效需求行（禁耗品集合非空）时，
禁止贸然点击一键「全部交货」消耗高优模块所需物资（含配方上游制作材料与农作物，排除 7 类基础原料）；
自动退回标准化大绿勾双判 + 单箱详情卡逐箱核验，跳过命中禁耗品的货箱，并将未装缺货或礼让箱的
完整总需量写入 `ModuleDemandTable` 后按 `basic.reconnectInterval` 挂入独立定时冷却。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from .vision import (
    TRADE_CRATE_CARD_DISMISS_PT,
    TRADE_CRATE_DETAIL_ROI,
    TRADE_CRATE_LOAD_BTN_PT,
    TRADE_CRATE_XS,
    _parse_trade_crate_card,
    _save_unknown_item_crop_best_effort,
    is_trade_crate_checked,
)
from backend.engine.shared.fulfillment import (
    build_demand_recheck_waiting_draft,
    clear_consumer_demands,
    record_consumer_stock_spent,
    set_consumer_demands,
)
from backend.engine.shared.modals import dismiss_shortage_modal_if_present
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    frame_mad as _frame_mad,
    post_click_settle_s as _settle_s,
    safe_click,
)
from backend.engine.pipeline_types import TradeBerthSnapshot, TradeCrateSnapshot
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame


async def execute_single_crate_fallback(
    ctx: TaskExecutionContext,
    *,
    berth_idx: int,
    berth_tid: str,
    spec: tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]],
    port_frame: CapturedFrame,
    panel_state: dict[str, Any],
    before_checked: set[int],
    urgency_secs: int,
    daily_limit: int,
    daily_loads_used: int,
    prior_evidences: list[ActionEvidence],
    claimed_reward_now: bool,
    forbidden_items: frozenset[str] = frozenset(),
    increment_daily_batch_load: Callable[[TaskExecutionContext, int], Awaitable[int]],
    read_departed_return_countdown: Callable[
        [
            TaskExecutionContext,
            CapturedFrame,
            tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]],
            dict[str, Any],
        ],
        tuple[int, CapturedFrame],
    ],
    module_id: str = "island.cargo",
) -> tuple[TradeBerthSnapshot, TaskExecutionDraft, int, int, int, int, bool, CapturedFrame]:
    """高优按表礼让回退路径：标准化大绿勾判已装 + 逐箱详情卡直读 `owned/need` 跳过禁耗品安全单箱装货。

    返回 `(berth_snap, draft, crates_loaded, batch_loads_delta, daily_loads_used, shortage_dismissed, preempted_now, latest_frame)`。
    """
    _ = urgency_secs
    icon_cy = spec[1]
    click_y = spec[2]
    wait_s = _settle_s(ctx)
    shortage_dismissed = 0
    latest_frame = port_frame
    crate_snaps: list[TradeCrateSnapshot] = []
    berth_evidences = list(prior_evidences)
    loaded_in_berth = 0
    no_change_in_berth = 0
    still_unloaded_needs: dict[str, int] = {}
    yielded_any = False
    preempted_now = False
    berth_preempted_midway = False

    unloaded_indices = [c_idx for c_idx in range(4) if c_idx not in before_checked]
    for c_idx in sorted(before_checked):
        crate_snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="loaded"))
    remaining_missing = len(unloaded_indices)

    if daily_limit > 0 and daily_loads_used >= daily_limit:
        clear_consumer_demands(ctx, berth_tid)
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=remaining_missing,
            crates=tuple(sorted(crate_snaps, key=lambda c: c.crate_index)),
            claimed_reward=claimed_reward_now,
        )
        draft = TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=claimed_reward_now,
            action_evidences=tuple(berth_evidences),
            verified_noop=not claimed_reward_now,
            verified_noop_reason=(
                f"{berth_idx}号泊位今日贸易装货已达上限({daily_loads_used}/{daily_limit})"
                if not claimed_reward_now
                else ""
            ),
        )
        return snap, draft, 0, 0, daily_loads_used, 0, False, latest_frame

    for pos_idx, c_idx in enumerate(unloaded_indices):
        cx = TRADE_CRATE_XS[c_idx]
        safe_click(
            ctx,
            float(cx),
            click_y,
            label=f"task:trade:open_crate_b{berth_idx}_c{c_idx}",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        panel_state["card_open"] = True
        card_frame = capture_frame(ctx)
        if dismiss_shortage_modal_if_present(
            ctx, card_frame, label="task:trade:shortage_modal_close"
        ):
            panel_state["card_open"] = False
            shortage_dismissed += 1
            crate_snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="shortage"))
            continue

        item_name, owned, need = _parse_trade_crate_card(ctx, card_frame)
        valid_name = item_name in DEFAULT_RECIPE_CATALOG
        if not valid_name and item_name:
            _save_unknown_item_crop_best_effort(
                card_frame.frame_bgr,
                TRADE_CRATE_DETAIL_ROI,
                tag=f"trade_crate_b{berth_idx}_c{c_idx}",
            )
        if valid_name and owned is not None:
            ctx.observe_live_stock(item_name, owned)

        yielded_by_higher_priority = valid_name and item_name in forbidden_items
        if yielded_by_higher_priority:
            yielded_any = True
        can_load = (
            valid_name
            and not yielded_by_higher_priority
            and owned is not None
            and need is not None
            and need > 0
            and owned >= need
        )

        if can_load:
            assert need is not None
            safe_click(
                ctx,
                TRADE_CRATE_LOAD_BTN_PT[0],
                TRADE_CRATE_LOAD_BTN_PT[1],
                label=f"task:trade:load_crate_b{berth_idx}_c{c_idx}",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )
            post_frame = capture_frame(ctx)
            panel_state["latest_port_frame"] = post_frame
            latest_frame = post_frame
            if dismiss_shortage_modal_if_present(
                ctx, post_frame, label="task:trade:shortage_modal_close"
            ):
                panel_state["card_open"] = False
                shortage_dismissed += 1
                still_unloaded_needs[item_name] = still_unloaded_needs.get(item_name, 0) + need
                crate_snaps.append(
                    TradeCrateSnapshot(
                        crate_index=c_idx,
                        state="shortage",
                        item_name=item_name,
                        owned=owned,
                        need=need,
                        loaded_now=False,
                    )
                )
                continue

            after_icon_roi = crop_ref(
                post_frame.frame_bgr,
                cx - 42,
                icon_cy - 42,
                cx + 42,
                icon_cy + 42,
            )
            checked_now = is_trade_crate_checked(after_icon_roi)
            card_to_port_mad = _frame_mad(card_frame.frame_bgr, post_frame.frame_bgr)
            load_verified = bool(checked_now or card_to_port_mad >= 3.0)

            if not load_verified:
                no_change_in_berth += 1
                safe_click(
                    ctx,
                    TRADE_CRATE_CARD_DISMISS_PT[0],
                    TRADE_CRATE_CARD_DISMISS_PT[1],
                    label=f"task:trade:dismiss_crate_nochange_b{berth_idx}_c{c_idx}",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                panel_state["card_open"] = False
                crate_snaps.append(
                    TradeCrateSnapshot(
                        crate_index=c_idx,
                        state="shortage",
                        item_name=item_name,
                        owned=owned,
                        need=need,
                        loaded_now=False,
                    )
                )
                continue

            panel_state["card_open"] = False
            record_consumer_stock_spent(ctx, "trade", item_name, need)
            loaded_in_berth += 1
            remaining_missing = max(0, remaining_missing - 1)
            berth_evidences.append(
                ActionEvidence(
                    kind="trade_crate_loaded",
                    summary=f"{berth_idx}号泊位单箱装货 {item_name}×{need}",
                    before={"owned": owned},
                    after={"owned": max(0, owned - need), "checked": checked_now},
                    delta=1,
                    verified=True,
                    frame_id=post_frame.frame_id,
                )
            )
            crate_snaps.append(
                TradeCrateSnapshot(
                    crate_index=c_idx,
                    state="loaded",
                    item_name=item_name,
                    owned=owned,
                    need=need,
                    loaded_now=True,
                )
            )
            if ctx.should_preempt():
                preempted_now = True
                if pos_idx < len(unloaded_indices) - 1:
                    berth_preempted_midway = True
                break
        else:
            safe_click(
                ctx,
                TRADE_CRATE_CARD_DISMISS_PT[0],
                TRADE_CRATE_CARD_DISMISS_PT[1],
                label=f"task:trade:dismiss_crate_b{berth_idx}_c{c_idx}",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )
            panel_state["card_open"] = False
            if valid_name and need is not None and need > 0:
                still_unloaded_needs[item_name] = still_unloaded_needs.get(item_name, 0) + need
            crate_snaps.append(
                TradeCrateSnapshot(
                    crate_index=c_idx,
                    state="shortage",
                    item_name=item_name if valid_name else "",
                    owned=owned,
                    need=need,
                    loaded_now=False,
                )
            )
            if ctx.should_preempt():
                preempted_now = True
                if pos_idx < len(unloaded_indices) - 1:
                    berth_preempted_midway = True
                break

    batch_loads_delta = 0
    if loaded_in_berth > 0:
        daily_loads_used = await increment_daily_batch_load(ctx, daily_loads_used)
        batch_loads_delta = 1

    crate_snaps.sort(key=lambda c: c.crate_index)
    ship_departed_berth = bool(len(unloaded_indices) > 0 and remaining_missing == 0)
    arr_ms: int | None = None
    rem_secs = 0
    if ship_departed_berth:
        rem_secs, latest_frame = read_departed_return_countdown(
            ctx, latest_frame, spec, panel_state
        )
        if rem_secs > 0:
            arr_ms = live_now_ms(ctx) + rem_secs * 1000

    berth_event = (
        TaskEventContribution(
            module="贸易港口",
            title="贸易订单港口巡检与装船",
            desc=(
                f"{berth_idx}号泊位单箱安全装船 {loaded_in_berth} 箱"
                + ("（发船 1 艘）" if ship_departed_berth else "")
            ),
            status="success",
            meta={
                "berthIndex": berth_idx,
                "tradeCratesLoaded": loaded_in_berth,
                "tradeBatchLoads": batch_loads_delta,
                "tradeBerthsDeparted": [berth_idx] if ship_departed_berth else [],
            },
        )
        if loaded_in_berth > 0
        else None
    )

    snap = TradeBerthSnapshot(
        berth_index=berth_idx,
        state="returning" if (ship_departed_berth and arr_ms is not None) else "docked",
        missing_crates=remaining_missing,
        crates=tuple(crate_snaps),
        loaded_count=loaded_in_berth,
        claimed_reward=claimed_reward_now,
        ship_departed=ship_departed_berth,
        arrival_at_ms=arr_ms,
    )

    made_any = loaded_in_berth > 0 or claimed_reward_now
    if berth_preempted_midway:
        draft = TaskExecutionDraft.preempted(
            claimed_made_progress=made_any,
            action_evidences=tuple(berth_evidences),
            resume_context={"berth_index": berth_idx},
            event=berth_event,
        )
        return (
            snap,
            draft,
            loaded_in_berth,
            batch_loads_delta,
            daily_loads_used,
            shortage_dismissed,
            preempted_now,
            latest_frame,
        )

    if remaining_missing == 0:
        clear_consumer_demands(ctx, berth_tid)
        if ship_departed_berth and arr_ms is not None:
            async def _commit_return_arrival(
                _ctx: TaskExecutionContext = ctx,
                _mod_id: str = module_id,
                _b_idx: int = berth_idx,
                _arr_ms: int = arr_ms,
            ) -> None:
                if (
                    _ctx.sink is not None
                    and hasattr(_ctx.sink, "update_module_cooldowns")
                    and hasattr(_ctx, "update_module_cooldowns")
                ):
                    await _ctx.update_module_cooldowns(
                        _mod_id,
                        {f"berth_{int(_b_idx)}_return_at": int(_arr_ms)},
                    )

            draft = TaskExecutionDraft.waiting_schedule(
                arr_ms,
                persistent=True,
                wait_summary=f"货船发船返航途中（剩余约 {max(1, (rem_secs + 59) // 60)} 分钟）",
                claimed_made_progress=True,
                action_evidences=tuple(berth_evidences),
                event=berth_event,
                daily_commit_fn=_commit_return_arrival,
            )
        else:
            draft = TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=made_any,
                action_evidences=tuple(berth_evidences),
                verified_noop=(not made_any and no_change_in_berth == 0),
                verified_noop_reason=(
                    f"{berth_idx}号泊位货箱已满无需装货"
                    if (not made_any and no_change_in_berth == 0)
                    else ""
                ),
                event=berth_event,
            )
    elif still_unloaded_needs and (daily_limit == 0 or daily_loads_used < daily_limit):
        set_consumer_demands(
            ctx,
            berth_tid,
            still_unloaded_needs,
            demand_source="trade",
        )
        draft = build_demand_recheck_waiting_draft(
            ctx,
            subject_prefix=f"{berth_idx}号泊位",
            yielded=yielded_any,
            wrote_demand_table=True,
            claimed_made_progress=made_any,
            action_evidences=berth_evidences,
            event=berth_event,
        )
    else:
        clear_consumer_demands(ctx, berth_tid)
        draft = TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_any,
            action_evidences=tuple(berth_evidences),
            verified_noop=(not made_any and no_change_in_berth == 0),
            verified_noop_reason=(
                f"{berth_idx}号泊位当前无可执行装货"
                if (not made_any and no_change_in_berth == 0)
                else ""
            ),
            unmet_goal_without_progress=(not made_any and no_change_in_berth > 0),
            no_change_attempts=no_change_in_berth,
            event=berth_event,
        )

    return (
        snap,
        draft,
        loaded_in_berth,
        batch_loads_delta,
        daily_loads_used,
        shortage_dismissed,
        preempted_now,
        latest_frame,
    )
