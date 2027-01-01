"""贸易港口两段式「全部交货」与发船落稳重扫执行器（ADR-0022 / ADR-0039）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.pipeline_types import TradeBerthSnapshot
from backend.engine.shared.fulfillment import (
    build_demand_recheck_waiting_draft,
    build_modal_table_demands,
    clear_consumer_demands,
    record_consumer_stock_spent,
    set_consumer_demands,
)
from backend.engine.shared.modals import (
    close_shortage_modal_verified,
    read_shortage_modal_deficits,
)
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    post_click_settle_s as _settle_s,
    safe_click,
    sleep_interruptible,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.vision.ports import CapturedFrame

from .berth_state import make_persist_berth_return_commit
from .vision import (
    _classify_berth_state,
    _is_shortage_modal_open,
    _load_all_settle_s,
    _ship_depart_settle_s,
    count_checked_crates,
)


async def increment_daily_batch_load(
    ctx: TaskExecutionContext,
    daily_loads_used: int,
) -> int:
    next_used = daily_loads_used + 1
    if ctx.sink is not None:
        updated_ledger = await ctx.sink.update_daily_ledger(
            ctx.account_id,
            cargo_loads_delta=1,
            now_ms=live_now_ms(ctx),
        )
        _sync_daily_ledger(ctx, updated_ledger)
        return max(next_used, int(ctx.daily_ledger.get("cargoLoadsCompleted", 0) or 0))
    updated_mem = dict(ctx.daily_ledger)
    updated_mem["cargoLoadsCompleted"] = next_used
    _sync_daily_ledger(ctx, updated_mem)
    return next_used


def consume_known_demands_on_depart(
    ctx: TaskExecutionContext,
    berth_tid: str,
    prev_known_demands: Mapping[str, int],
) -> None:
    """若本泊位上轮已在模块需求表登记已知物资需求（补齐凑满回来发船），同步扣减物理库存与工厂进度账本；未知秒装不标脏。"""
    _ = berth_tid
    if not prev_known_demands:
        return
    for item_name, qty in prev_known_demands.items():
        if item_name and int(qty) > 0:
            record_consumer_stock_spent(ctx, "trade", item_name, int(qty))


def read_departed_return_countdown(
    ctx: TaskExecutionContext,
    current_frame: CapturedFrame,
    spec: tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]],
    panel_state: dict[str, Any],
) -> tuple[int, CapturedFrame]:
    """4 箱满载发船后，等起航动画落稳（>=2.0s）并原地重扫该泊位正中 `返回时间：HH:MM:SS`。"""
    state_now, _txt, rem_secs = _classify_berth_state(ctx, current_frame, spec)
    if state_now == "returning" and rem_secs > 0:
        return rem_secs, current_frame
    depart_s = _ship_depart_settle_s(ctx)
    if depart_s > 0.0:
        sleep_interruptible(ctx, depart_s)
    after_depart = capture_frame(ctx)
    panel_state["latest_port_frame"] = after_depart
    state_after, _txt2, rem_secs2 = _classify_berth_state(ctx, after_depart, spec)
    if state_after == "returning" and rem_secs2 > 0:
        return rem_secs2, after_depart
    return 0, after_depart


async def execute_two_phase_load_all(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    berth_idx: int,
    berth_tid: str,
    spec: tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]],
    port_frame: CapturedFrame,
    panel_state: dict[str, Any],
    before_checked: set[int],
    urgency_secs: int,
    daily_limit: int,
    daily_loads_used: int,
    prev_known_demands: Mapping[str, int],
    prior_evidences: list[ActionEvidence],
    claimed_reward_now: bool,
    whole_ship_expected_depart: bool = False,
) -> tuple[TradeBerthSnapshot, TaskExecutionDraft, int, int, int, int, CapturedFrame]:
    """主路径：两段式「全部交货」（1 键装船 + 「所需产品不足」一屏净缺口读报，ADR-0022）。

    返回 `(berth_snap, draft, crates_loaded, batch_loads_delta, daily_loads_used, shortage_dismissed, latest_frame)`。
    """
    _ = urgency_secs
    icon_cy = spec[1]
    action_pt = spec[5]
    load_wait_s = _load_all_settle_s(ctx)
    shortage_dismissed = 0
    evidences = list(prior_evidences)
    latest_frame = port_frame

    # 每日装货上限门控：达上限后不再装货并清空模块需求表（已执行的免费收货证据仍保留）
    if daily_limit > 0 and daily_loads_used >= daily_limit:
        clear_consumer_demands(ctx, berth_tid)
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=max(0, 4 - len(before_checked)),
            claimed_reward=claimed_reward_now,
        )
        draft = TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=claimed_reward_now,
            action_evidences=tuple(evidences),
            verified_noop=not claimed_reward_now,
            verified_noop_reason=(
                f"{berth_idx}号泊位今日贸易装货已达上限({daily_loads_used}/{daily_limit})"
                if not claimed_reward_now
                else ""
            ),
        )
        return snap, draft, 0, 0, daily_loads_used, 0, latest_frame

    def _parse_and_close_shortage(
        modal_frame: CapturedFrame, phase_tag: str
    ) -> tuple[dict[str, int], list[str], CapturedFrame]:
        nonlocal shortage_dismissed
        deficits, invalid_rows = read_shortage_modal_deficits(
            ctx,
            modal_frame,
            roi_name=f"trade_shortage_list_b{berth_idx}_{phase_tag}",
            save_crop_tag=f"trade_shortage_b{berth_idx}",
        )
        closed = close_shortage_modal_verified(
            ctx,
            modal_frame,
            label=f"task:trade:shortage_close_b{berth_idx}_{phase_tag}",
        )
        if closed:
            shortage_dismissed += 1
        after_close = capture_frame(ctx)
        panel_state["latest_port_frame"] = after_close
        return deficits, invalid_rows, after_close

    # 第 1 次点击「全部交货」
    safe_click(
        ctx,
        action_pt[0],
        action_pt[1],
        label=f"task:trade:load_all_b{berth_idx}",
        safe_radius_px=6.0,
        settle_s=load_wait_s,
    )
    post_frame = capture_frame(ctx)
    panel_state["latest_port_frame"] = post_frame
    latest_frame = post_frame

    # 分支 A：直接弹出「所需产品不足」→ 原本 0 箱可装，一屏读取全部净缺额并按过渡口径写表
    if _is_shortage_modal_open(ctx, post_frame):
        deficits, invalid_rows, latest_frame = _parse_and_close_shortage(post_frame, "p1")
        remaining_missing = max(0, 4 - len(before_checked))
        if deficits:
            table_demands = build_modal_table_demands(ctx, deficits)
            set_consumer_demands(
                ctx,
                berth_tid,
                table_demands,
                demand_source="trade",
            )
            snap = TradeBerthSnapshot(
                berth_index=berth_idx,
                state="docked",
                missing_crates=remaining_missing,
                claimed_reward=claimed_reward_now,
                net_deficits=dict(deficits),
            )
            draft = build_demand_recheck_waiting_draft(
                ctx,
                subject_prefix=f"{berth_idx}号泊位",
                wrote_demand_table=True,
                claimed_made_progress=claimed_reward_now,
                action_evidences=evidences,
            )
            return snap, draft, 0, 0, daily_loads_used, shortage_dismissed, latest_frame

        clear_consumer_demands(ctx, berth_tid)
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=remaining_missing,
            claimed_reward=claimed_reward_now,
        )
        err_msg = (
            f"{berth_idx}号泊位「所需产品不足」弹窗未解析出有效官方物品名"
            + (f"（异常行：{', '.join(invalid_rows[:3])}）" if invalid_rows else "")
        )
        return (
            snap,
            TaskExecutionDraft.degraded(err_msg),
            0,
            0,
            daily_loads_used,
            shortage_dismissed,
            latest_frame,
        )

    # 检测点击后泊位是否已跃迁发船（严守正交证据：绝不因 OCR 抖动 `unknown` 误判满载发船）
    post_state, _post_text, _post_rem = _classify_berth_state(ctx, post_frame, spec)
    after_checked = count_checked_crates(post_frame.frame_bgr, icon_cy)

    def _build_departed_result(
        loaded_cnt: int,
        rem_secs_val: int,
        final_frame: CapturedFrame,
        dep_event: TaskEventContribution,
    ) -> tuple[TradeBerthSnapshot, TaskExecutionDraft, int, int, int, int, CapturedFrame]:
        cur_ts = live_now_ms(ctx)
        arr_ms = (cur_ts + rem_secs_val * 1000) if rem_secs_val > 0 else None
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="returning" if arr_ms is not None else "docked",
            missing_crates=0,
            loaded_count=loaded_cnt,
            claimed_reward=claimed_reward_now,
            ship_departed=True,
            arrival_at_ms=arr_ms,
        )
        if arr_ms is not None:
            draft = TaskExecutionDraft.waiting_schedule(
                arr_ms,
                persistent=True,
                wait_summary=f"货船发船返航途中（剩余约 {max(1, (rem_secs_val + 59) // 60)} 分钟）",
                claimed_made_progress=True,
                action_evidences=tuple(evidences),
                event=dep_event,
                daily_commit_fn=make_persist_berth_return_commit(
                    ctx,
                    module_id=module_id,
                    berth_idx=berth_idx,
                    arrival_at_ms=arr_ms,
                ),
            )
        else:
            draft = TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=tuple(evidences),
                event=dep_event,
            )
        return snap, draft, loaded_cnt, 1, daily_loads_used, shortage_dismissed, final_frame

    departed_confirmed = post_state == "returning" or len(after_checked) >= 4
    depart_rem_secs = 0
    if not departed_confirmed and (
        post_state == "unknown"
        or (whole_ship_expected_depart and _ship_depart_settle_s(ctx) > 0.0)
    ):
        # OCR 抖动得到 unknown，或方案 B 全齐发船尚在 4 箱逐一打勾起航动画中：
        # 等待起航动画落稳后原地重扫复核是否已进入返航倒计时或 4 箱全绿勾
        probe_rem, probe_frame = read_departed_return_countdown(
            ctx, post_frame, spec, panel_state
        )
        probe_checked = count_checked_crates(probe_frame.frame_bgr, icon_cy)
        if probe_rem > 0 or len(probe_checked) >= 4:
            departed_confirmed = True
            depart_rem_secs = probe_rem
            latest_frame = probe_frame
            after_checked = probe_checked

    if departed_confirmed:
        # 分支 B：4 箱全齐发船！等待动画落稳并原地重扫返航倒计时
        loaded_crates = max(1, 4 - len(before_checked))
        daily_loads_used = await increment_daily_batch_load(ctx, daily_loads_used)
        consume_known_demands_on_depart(ctx, berth_tid, prev_known_demands)
        clear_consumer_demands(ctx, berth_tid)
        if depart_rem_secs > 0:
            rem_secs = depart_rem_secs
        else:
            rem_secs, latest_frame = read_departed_return_countdown(
                ctx, latest_frame, spec, panel_state
            )
        evidences.append(
            ActionEvidence(
                kind="trade_batch_departed",
                summary=f"{berth_idx}号泊位全部交货装满发船（{loaded_crates}箱）",
                before={"checked": len(before_checked), "state": "docked"},
                after={"state": "returning" if rem_secs > 0 else "departed", "rem_secs": rem_secs},
                delta=loaded_crates,
                verified=True,
                frame_id=latest_frame.frame_id,
            )
        )
        dep_event = TaskEventContribution(
            module="贸易港口",
            title="贸易订单港口巡检与装船",
            desc=(
                f"{berth_idx}号泊位批量装船 {loaded_crates} 箱并满载发船"
                + (f"（返航约 {max(1, (rem_secs + 59) // 60)} 分钟）" if rem_secs > 0 else "")
            ),
            status="success",
            meta={
                "berthIndex": berth_idx,
                "tradeCratesLoaded": loaded_crates,
                "tradeBatchLoads": 1,
                "tradeBerthsDeparted": [berth_idx],
            },
        )
        return _build_departed_result(loaded_crates, rem_secs, latest_frame, dep_event)

    # 分支 C：仍停留在 `docked`（或非发船未知态）→ 严格用大绿勾数量新增作为装货正交证据
    newly_loaded = len(after_checked - before_checked)
    if newly_loaded <= 0:
        # 点击「全部交货」既未弹缺货窗、也未发船、也无新增绿勾：严禁记装货/虚报进展！
        clear_consumer_demands(ctx, berth_tid)
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=max(0, 4 - len(after_checked)),
            claimed_reward=claimed_reward_now,
        )
        draft = TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=claimed_reward_now,
            action_evidences=tuple(evidences),
            unmet_goal_without_progress=not claimed_reward_now,
            no_change_attempts=1,
        )
        return snap, draft, 0, 0, daily_loads_used, shortage_dismissed, latest_frame

    # 确认局部批量装船成功！
    daily_loads_used = await increment_daily_batch_load(ctx, daily_loads_used)
    remaining_missing = max(0, 4 - len(after_checked))
    evidences.append(
        ActionEvidence(
            kind="trade_batch_loaded",
            summary=f"{berth_idx}号泊位全部交货局部装船 {newly_loaded} 箱",
            before={"checked": sorted(before_checked)},
            after={"checked": sorted(after_checked)},
            delta=newly_loaded,
            verified=True,
            frame_id=post_frame.frame_id,
        )
    )
    load_event = TaskEventContribution(
        module="贸易港口",
        title="贸易订单港口巡检与装船",
        desc=f"{berth_idx}号泊位批量装船 {newly_loaded} 箱（仍缺 {remaining_missing} 箱）",
        status="success",
        meta={
            "berthIndex": berth_idx,
            "tradeCratesLoaded": newly_loaded,
            "tradeBatchLoads": 1,
            "tradeBerthsDeparted": [],
        },
    )

    # 若装完本批恰好触达每日装货上限，不再探测缺口上报生产
    if daily_limit > 0 and daily_loads_used >= daily_limit:
        clear_consumer_demands(ctx, berth_tid)
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=remaining_missing,
            loaded_count=newly_loaded,
            claimed_reward=claimed_reward_now,
        )
        draft = TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=tuple(evidences),
            event=load_event,
        )
        return snap, draft, newly_loaded, 1, daily_loads_used, shortage_dismissed, latest_frame

    # 补点第 2 次「全部交货」前检查跨档软抢占安全检查点（保住已装船增量进展）
    if ctx.should_preempt():
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=remaining_missing,
            loaded_count=newly_loaded,
            claimed_reward=claimed_reward_now,
        )
        draft = TaskExecutionDraft.preempted(
            claimed_made_progress=True,
            action_evidences=tuple(evidences),
            resume_context={"berth_index": berth_idx},
            event=load_event,
        )
        return snap, draft, newly_loaded, 1, daily_loads_used, shortage_dismissed, latest_frame

    # 补点第 2 次「全部交货」弹出「所需产品不足」一屏读取剩余全部净缺口
    safe_click(
        ctx,
        action_pt[0],
        action_pt[1],
        label=f"task:trade:probe_shortage_b{berth_idx}",
        safe_radius_px=6.0,
        settle_s=_settle_s(ctx),
    )
    modal_frame = capture_frame(ctx)
    panel_state["latest_port_frame"] = modal_frame
    latest_frame = modal_frame

    deficits: dict[str, int] = {}
    if _is_shortage_modal_open(ctx, modal_frame):
        deficits, _invalid_rows, latest_frame = _parse_and_close_shortage(modal_frame, "p2")

    # 决策 5：局部装船若装走了本泊位既有已知需求品（新缺额中已清零），同步扣减物理库存与工厂进度账本
    if prev_known_demands:
        for item_name, prev_qty in prev_known_demands.items():
            if int(prev_qty) > 0 and item_name not in deficits:
                record_consumer_stock_spent(ctx, "trade", item_name, int(prev_qty))

    if deficits:
        table_demands = build_modal_table_demands(ctx, deficits)
        set_consumer_demands(
            ctx,
            berth_tid,
            table_demands,
            demand_source="trade",
        )
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=remaining_missing,
            loaded_count=newly_loaded,
            claimed_reward=claimed_reward_now,
            net_deficits=dict(deficits),
        )
        draft = build_demand_recheck_waiting_draft(
            ctx,
            wait_summary_template=f"{berth_idx}号泊位局部装船后仍缺货，约 {{cooldown_min}} 分钟后重检",
            claimed_made_progress=True,
            action_evidences=evidences,
            event=load_event,
        )
        return snap, draft, newly_loaded, 1, daily_loads_used, shortage_dismissed, latest_frame

    clear_consumer_demands(ctx, berth_tid)
    snap = TradeBerthSnapshot(
        berth_index=berth_idx,
        state="docked",
        missing_crates=remaining_missing,
        loaded_count=newly_loaded,
        claimed_reward=claimed_reward_now,
    )
    draft = TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=True,
        action_evidences=tuple(evidences),
        event=load_event,
    )
    return snap, draft, newly_loaded, 1, daily_loads_used, shortage_dismissed, latest_frame


__all__ = [
    "consume_known_demands_on_depart",
    "execute_two_phase_load_all",
    "increment_daily_batch_load",
    "read_departed_return_countdown",
]
