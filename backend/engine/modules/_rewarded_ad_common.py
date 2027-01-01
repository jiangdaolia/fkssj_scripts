"""5 个激励广告独立自治任务群共享辅助模块（ADR-0023 / CODING_STANDARDS #3 & #5）。

统一收口：
1. `is_still_in_rewarded_ad(ctx, frame)`：撤退前广告顶栏/原生挽留弹窗零点击探测，严禁在广告正文 `y >= 220` 盲点红返回；
2. `evaluate_rewarded_ad_eligibility(view, ...)`：对广告池冷却、单任务 15m 冷却与模块冷却等多等待源严格取 `min(...)`；
3. `resolve_ad_player_outcome` / `build_non_success_ad_draft`：播放器 6 态结果裁决与账本三层异常更新去重；
4. `sync_module_daily_state_mem`：无持久化 sink 时的内存态当日台账同步；
5. `build_guarded_rewarded_ad_card`：全部 5 个广告模块一致的「福利」卡片投影守卫（未启用无状态时返回 `None`，零污染既有测试）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    CardContribution,
    EligibilityView,
    FinishScope,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.core.time_window import (
    SECOND_HALF_HOUR_WINDOW_REASON,
    align_to_second_half_hour_ms,
)
from backend.engine.rewarded_ad_ledger import (
    AD_EXHAUSTED_RECHECK_COOLDOWN_KEY,
    AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
    AD_EXHAUSTED_RECHECK_REASON,
    AD_UNAVAILABLE_TASK_COOLDOWN_MS,
    AdOutcomeDecision,
    RewardedAdSessionLedger,
    _format_shanghai_hhmm,
    build_rewarded_ad_card_contribution,
    extract_rewarded_ad_config,
)
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    AdExternalJumpError,
    RewardedAdPlayerService,
    RewardedAdResult,
    RewardedAdStatus,
)


def is_still_in_rewarded_ad(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> bool:
    """撤退前零点击探针：判断当前帧是否仍处于激励广告顶栏或原生挽留弹窗。

    一旦检出，调用方 `withdraw()` 必须零点击立即返回，将残留广告收敛权交给 `exit_gate` 的 `HudGate`。
    """
    if ctx.ports is None:
        return False
    sig = RewardedAdPlayerService(ctx.ports).probe_frame(frame, include_settlement=False)
    return bool(sig.has_ad_chrome or sig.retention_modal_detected)


def sync_module_daily_state_mem(
    ctx: TaskExecutionContext,
    module_id: str,
    patch: Mapping[str, Any],
) -> None:
    """无数据库 sink 场景下同步模块当日台账到内存上下文及兼容旧周期上下文。"""
    updated = dict(ctx.daily_ledger)
    mod_states = dict(updated.get("moduleStates") or {})
    cur = dict(mod_states.get(module_id) or {})
    cur.update(dict(patch))
    mod_states[module_id] = cur
    updated["moduleStates"] = mod_states
    ctx.daily_ledger = updated
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.daily_ledger = dict(updated)


def read_rewarded_ad_module_daily_state(
    daily_ledger: Mapping[str, Any] | None,
    module_id: str,
) -> dict[str, Any]:
    """只读读取 `daily_ledger['moduleStates'][module_id]`。"""
    if not isinstance(daily_ledger, Mapping):
        return {}
    mod_states = daily_ledger.get("moduleStates")
    if not isinstance(mod_states, Mapping):
        return {}
    raw = mod_states.get(module_id)
    return dict(raw) if isinstance(raw, Mapping) else {}


def compute_ad_recheck_due_at_ms(now_ms: int) -> int:
    """计算激励广告 12 小时复检到期时间戳，并对齐至 Asia/Shanghai 小时后半小时（:30~:59）。"""
    return align_to_second_half_hour_ms(int(now_ms) + AD_EXHAUSTED_RECHECK_COOLDOWN_MS)


def read_ad_recheck_due_at_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    """只读读取激励广告模块的 12 小时周期复检到期时间戳（`cooldowns_json` 持久化，并对齐至后半小时）。"""
    if not isinstance(runtime_state, Mapping):
        return None
    raw: Any = None
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        raw = cooldowns.get(f"{module_id}:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}")
    if raw is None:
        mod_cds = runtime_state.get("moduleCooldowns")
        if isinstance(mod_cds, Mapping):
            mod_map = mod_cds.get(module_id)
            if isinstance(mod_map, Mapping):
                raw = mod_map.get(AD_EXHAUSTED_RECHECK_COOLDOWN_KEY)
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return align_to_second_half_hour_ms(val) if val > 0 else None


async def persist_ad_recheck_due_at_ms(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
) -> None:
    """将激励广告下次 12 小时复检时间戳（对齐至后半小时）持久化写入 `real_engine_runtime_state.cooldowns_json` 并同步内存。"""
    aligned_due = align_to_second_half_hour_ms(int(next_due_at_ms))
    namespaced_key = f"{module_id}:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = aligned_due
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns
    ctx.runtime_state = updated_rt
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {AD_EXHAUSTED_RECHECK_COOLDOWN_KEY: aligned_due},
            )


def evaluate_rewarded_ad_eligibility(
    view: EligibilityView,
    *,
    task_id: str,
    module_id: str,
    respect_recheck_cooldown: bool = True,
) -> TaskEligibility:
    """合并激励广告 12 小时复检冷却、账本等待源、模块冷却与后半小时窗口门控（:30~:59）。"""
    if respect_recheck_cooldown:
        recheck_due = read_ad_recheck_due_at_ms(view.runtime_state, module_id)
        if recheck_due is not None and int(view.now_ms) < recheck_due:
            return TaskEligibility.waiting_schedule(
                recheck_due,
                reason=AD_EXHAUSTED_RECHECK_REASON,
                persistent=True,
            )

    wait_candidates: list[tuple[int, str, bool]] = []
    ad_ledger = getattr(view, "rewarded_ad_ledger", None)
    if isinstance(ad_ledger, RewardedAdSessionLedger):
        if ad_ledger.is_wave_budget_exhausted(view.desired_config):
            return TaskEligibility.finished_cycle("wave_ad_budget_exhausted")
        ledger_elig = ad_ledger.check_task_eligibility(
            task_id,
            now_ms=view.now_ms,
            desired_config=view.desired_config,
        )
        if ledger_elig is not None:
            if ledger_elig.wake_at_ms is not None:
                wait_candidates.append(
                    (
                        align_to_second_half_hour_ms(int(ledger_elig.wake_at_ms)),
                        ledger_elig.reason,
                        ledger_elig.persistent_schedule,
                    )
                )
            else:
                return ledger_elig

    ready_mod_cd, mod_due_ms = view.is_cooldown_ready(module_id)
    if not ready_mod_cd and mod_due_ms is not None:
        wait_candidates.append(
            (align_to_second_half_hour_ms(int(mod_due_ms)), "module_cooldown_active", False)
        )

    if wait_candidates:
        earliest_ms, earliest_reason, persistent = min(wait_candidates, key=lambda x: x[0])
        return TaskEligibility.waiting_schedule(
            earliest_ms,
            reason=earliest_reason,
            persistent=persistent,
        )

    # 仅在每小时后半小时（Asia/Shanghai :30~:59）执行，前半小时顺延至本小时 :30:00 避开整点万吨抢船
    window_start = align_to_second_half_hour_ms(view.now_ms)
    if int(view.now_ms) < window_start:
        return TaskEligibility.waiting_schedule(
            window_start,
            reason=SECOND_HALF_HOUR_WINDOW_REASON,
            persistent=True,
        )

    return TaskEligibility.runnable()


def build_second_half_hour_wait_draft(
    ctx: TaskExecutionContext,
    *,
    claimed_made_progress: bool = False,
    action_evidences: Sequence[ActionEvidence] = (),
    event: TaskEventContribution | None = None,
) -> TaskExecutionDraft | None:
    """执行期拉起广告前复核后半小时窗口：非手动触发且落入前半小时（:00~:29）时停止新开广告并顺延至本小时 :30:00。"""
    if getattr(ctx, "is_manual_trigger", False):
        return None
    now_ms = int(ctx.now_ms())
    window_start = align_to_second_half_hour_ms(now_ms)
    if now_ms >= window_start:
        return None
    return TaskExecutionDraft.waiting_schedule(
        window_start,
        persistent=True,
        wait_summary=f"避开前半小时抢船，下次 {_format_shanghai_hhmm(window_start)}",
        claimed_made_progress=claimed_made_progress,
        action_evidences=tuple(action_evidences),
        event=event,
    )


def resolve_ad_player_outcome(
    ctx: TaskExecutionContext,
    *,
    task_id: str,
    ad_result: RewardedAdResult,
    external_jump_fallback_detail: str,
) -> tuple[AdOutcomeDecision | None, int]:
    """统一处理播放器 6 态返回：外跳零点击直抛 `AdExternalJumpError`，其余写入账本并返回裁决。"""
    now_ms = ctx.now_ms()
    raw_ledger = getattr(ctx, "rewarded_ad_ledger", None)
    ledger = raw_ledger if isinstance(raw_ledger, RewardedAdSessionLedger) else None

    if ad_result.status is RewardedAdStatus.EXTERNAL_JUMP_DETECTED:
        if ledger is not None:
            ledger.record_outcome(
                task_id,
                ad_result.status,
                now_ms=now_ms,
                desired_config=ctx.desired_config,
            )
        raise AdExternalJumpError(ad_result.detail or external_jump_fallback_detail)

    decision = (
        ledger.record_outcome(
            task_id,
            ad_result.status,
            now_ms=now_ms,
            desired_config=ctx.desired_config,
        )
        if ledger is not None
        else None
    )
    return decision, now_ms


def build_non_success_ad_draft(
    ad_result: RewardedAdResult,
    *,
    decision: AdOutcomeDecision | None,
    now_ms: int,
    timeout_fallback_reason: str,
    claimed_made_progress: bool = False,
    action_evidences: Sequence[ActionEvidence] = (),
    no_change_attempts: int = 0,
    event_builder: Callable[[str], TaskEventContribution | None] | None = None,
) -> TaskExecutionDraft:
    """统一将非成功播放器状态（`AD_UNAVAILABLE` / `FAILED_TIMEOUT` / `ABORTED_EARLY`）映射为任务草稿。"""
    evidences_tuple = tuple(action_evidences)

    def _ev(suffix: str) -> TaskEventContribution | None:
        return event_builder(suffix) if event_builder is not None else None

    if ad_result.status is RewardedAdStatus.AD_UNAVAILABLE:
        if decision is not None and decision.should_degrade:
            return TaskExecutionDraft.degraded(
                decision.degrade_reason or ad_result.detail or "激励广告连续无可用降级",
                claimed_made_progress=claimed_made_progress,
                action_evidences=evidences_tuple,
                event=_ev("连败降级"),
            )
        wake_ms = align_to_second_half_hour_ms(
            decision.effective_wake_at_ms
            if (decision is not None and decision.effective_wake_at_ms is not None)
            else now_ms + AD_UNAVAILABLE_TASK_COOLDOWN_MS
        )
        return TaskExecutionDraft.waiting_schedule(
            wake_ms,
            persistent=False,
            wait_summary=ad_result.detail or "暂无可用激励广告，退避等待",
            claimed_made_progress=claimed_made_progress,
            action_evidences=evidences_tuple,
            event=_ev("暂无广告退避"),
        )

    if ad_result.status is RewardedAdStatus.FAILED_TIMEOUT:
        is_load_timeout = "广告加载超时" in str(ad_result.detail or "")
        if is_load_timeout and decision is not None and not decision.should_degrade:
            wake_ms = align_to_second_half_hour_ms(
                decision.effective_wake_at_ms
                if decision.effective_wake_at_ms is not None
                else now_ms + AD_UNAVAILABLE_TASK_COOLDOWN_MS
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=False,
                wait_summary=f"{ad_result.detail}（已退避 15 分钟自动复试）",
                claimed_made_progress=claimed_made_progress,
                action_evidences=evidences_tuple,
                event=_ev("广告加载超时退避"),
            )
        return TaskExecutionDraft.degraded(
            ad_result.detail or timeout_fallback_reason,
            claimed_made_progress=claimed_made_progress,
            action_evidences=evidences_tuple,
            event=_ev("广告超时降级"),
        )

    # ABORTED_EARLY 或其他非成功态
    if decision is not None and decision.should_degrade:
        return TaskExecutionDraft.degraded(
            decision.degrade_reason or "激励广告连续提前中止转降级",
            claimed_made_progress=claimed_made_progress,
            action_evidences=evidences_tuple,
            event=_ev("连败降级"),
        )
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=claimed_made_progress,
        action_evidences=evidences_tuple,
        unmet_goal_without_progress=not claimed_made_progress,
        no_change_attempts=max(1, no_change_attempts),
        event=_ev("提前中止"),
    )


def build_guarded_rewarded_ad_card(
    ctx: CycleContext,
    *,
    module_id: str,
    task_id: str,
) -> CardContribution | None:
    """统一「福利」卡片投影守卫：未开启且无账本/台账/输出/降级记录时返回 `None`，零污染既有无广告测试。"""
    ad_cfg = extract_rewarded_ad_config(ctx.desired_config)
    has_state = bool(read_rewarded_ad_module_daily_state(ctx.daily_ledger, module_id))
    has_output = ctx.get_module_output(module_id) is not None
    degradation = getattr(ctx, "degradation", None)
    has_degradation = bool(
        degradation is not None
        and (
            (hasattr(degradation, "is_task_degraded") and degradation.is_task_degraded(task_id))
            or (
                hasattr(degradation, "is_module_degraded")
                and degradation.is_module_degraded(module_id)
            )
        )
    )
    if not (
        bool(ad_cfg.get("enabled", False))
        or getattr(ctx, "rewarded_ad_ledger", None) is not None
        or has_state
        or has_output
        or has_degradation
    ):
        return None
    return build_rewarded_ad_card_contribution(ctx, module_id=module_id)


__all__ = [
    "AD_EXHAUSTED_RECHECK_COOLDOWN_KEY",
    "AD_EXHAUSTED_RECHECK_COOLDOWN_MS",
    "AD_EXHAUSTED_RECHECK_REASON",
    "SECOND_HALF_HOUR_WINDOW_REASON",
    "align_to_second_half_hour_ms",
    "build_guarded_rewarded_ad_card",
    "build_non_success_ad_draft",
    "build_second_half_hour_wait_draft",
    "compute_ad_recheck_due_at_ms",
    "evaluate_rewarded_ad_eligibility",
    "is_still_in_rewarded_ad",
    "persist_ad_recheck_due_at_ms",
    "read_ad_recheck_due_at_ms",
    "read_rewarded_ad_module_daily_state",
    "resolve_ad_player_outcome",
    "sync_module_daily_state_mem",
]
