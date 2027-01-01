"""装备厂自动领取与自动打造模块（`island.equip`）。

职责边界（核心闭环）：
- 注册薄宿主 `IslandEquipModule(module_id="island.equip", target_card="装备厂")`，
  暴露一等自治任务单元 `island.equip:forge`（`P3` / `CYCLE` / `preemptible=True` / `leaves_clean_hud=True`）；
- 冷却门禁：从 `runtime_state["cooldowns"]["island.equip:forge_next_due_at"]` 读取下次唤醒时间戳，
  未到期返回 `waiting_schedule(persistent=True)` 零点击跳过；
- 到期流程：
  1. 干净主界面检测左侧快捷栏装备厂完工绿勾；若已完工且 `collect=False` 则零点击退避，不越权领取；
  2. 点击左侧快捷栏 `EQUIP_SHORTCUT_PT (65, 895)`，如弹出「恭喜获得」自动消解计为领取成功并再次点开装备厂面板；
  3. 面板验真后：
     - 若处于「锻造中」，读取实测剩余倒计时并持久化精确完工唤醒时间（绝不点击「加速」）；
     - 若处于「空闲」且 `make=True`，扫描三类页签及候选品质库存，按 `makeTypes`（空=三类轮流）与
       `makeQualities`（空=蓝→紫→橙→红低品质优先）选出首个可打造项，按 `universal` 精确同步
       「快速兑换」勾选态，点击安全右半区 `EQUIP_START_FORGE_SAFE_PT (525, 1575)` 开始锻造，
       复核进入锻造态并按实测剩余倒计时排程下次唤醒；
- 严守零付费红线：绝不点击「加速」、「自动锻造」、兑换按钮或任何付费硬黑名单区域。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.shared.navigation import (
    dismiss_and_withdraw_to_clean_hud,
    has_red_back_button,
)
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    format_weekly_score_display,
    get_equip_quality_score,
    read_module_cooldown_ms,
    record_weekly_estimated_score,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)
from backend.engine.modules.island._equip_card import (
    EQUIP_CARD_NAME,
    EQUIP_RUNTIME_SNAPSHOT_KEY,
    build_equip_card,
)
from backend.engine.modules.island._wakeup_helpers import (
    resolve_module_cooldown_due_ms,
)
from backend.engine.modules.island._equip_vision import (
    EQUIP_COOLDOWN_KEY,
    EQUIP_DEFAULT_RETRY_COOLDOWN_S,
    EQUIP_FORGE_FINISH_BUFFER_MS,
    EQUIP_FORGING_UNKNOWN_TIMER_COOLDOWN_S,
    EQUIP_QUALITY_BY_CODE,
    EQUIP_REWARD_DISMISS_PT,
    EQUIP_SHORTCUT_PT,
    EQUIP_START_FORGE_SAFE_PT,
    EQUIP_TYPE_TAB_MAP,
    EQUIP_TYPES,
    EQUIP_UNIVERSAL_CHECKBOX_PT,
    EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY,
    EquipForgeResult,
    EquipMaterialSlot,
    EquipPanelObservation,
    choose_equip_forge_candidate,
    has_equip_shortcut_ready_badge,
    is_equip_level_up_overlay,
    is_universal_checkbox_checked,
    normalize_equip_qualities,
    normalize_equip_types,
    observe_equip_panel,
    parse_equip_countdown_s,
    resolve_card_center,
    resolve_ordered_equip_qualities,
    resolve_rotated_equip_types,
    sync_universal_for_quality,
    update_slots_from_obs,
)
from backend.engine.modules.island._supply_helpers import _STAGE1_CAMERA_RESET_KEY
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
    sync_runtime_state_to_ctx,
)
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT
from backend.vision.ports import CapturedFrame

EQUIP_MODULE_ID = "island.equip"
EQUIP_FORGE_TASK_ID = "island.equip:forge"
_EQUIP_OUTPUT_KEY = "island.equip:forge"
_ENTRY_COLLECT_BLOCKED_KEY = "island.equip:_collect_blocked"
_ENTRY_WEEKLY_SUPPRESSED_KEY = "island.equip:_weekly_suppressed"
_ENTRY_COLLECTED_COUNT_KEY = "island.equip:_collected_count"
_ENTRY_OBS_KEY = "island.equip:_entry_obs"
_MAX_RECENT_OPS = 10


def _equip_cfg_slice(cfg_source: Any) -> Mapping[str, Any]:
    raw = cfg_source.get_config_slice("island", "equip")
    return raw if isinstance(raw, Mapping) else {}


def is_equip_enabled(cfg_source: Any) -> bool:
    cfg = _equip_cfg_slice(cfg_source)
    if not bool(cfg.get("enabled", False)):
        return False
    return bool(cfg.get("collect", True)) or bool(cfg.get("make", False))


def _read_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None, module_id: str
) -> int | None:
    return read_module_cooldown_ms(runtime_state, module_id, EQUIP_COOLDOWN_KEY)


def _read_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None, module_id: str
) -> int | None:
    from_cd = read_module_cooldown_ms(
        runtime_state, module_id, EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY
    )
    if from_cd is not None:
        return from_cd
    snap = _read_snapshot_dict(runtime_state)
    raw = snap.get("weeklyGatingAlignedDueAt")
    if not isinstance(raw, bool) and raw is not None:
        try:
            val = int(raw)
            return val if val > 0 else None
        except (TypeError, ValueError):
            return None
    return None


def _read_snapshot_dict(runtime_state: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(runtime_state, Mapping):
        return {}
    raw = runtime_state.get(EQUIP_RUNTIME_SNAPSHOT_KEY)
    return dict(raw) if isinstance(raw, Mapping) else {}


async def _persist_equip_state(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    now_ms: int,
    snapshot_payload: Mapping[str, Any],
    weekly_aligned_due_at: int | None = None,
) -> None:
    """将装备厂下次完工/复检冷却持久化写入 `real_engine_runtime_state.cooldowns_json`，并更新内存与当日轮换快照。"""
    snap_dict = dict(snapshot_payload)
    snap_dict["weeklyGatingAlignedDueAt"] = (
        int(weekly_aligned_due_at) if weekly_aligned_due_at is not None else None
    )

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {
                    EQUIP_COOLDOWN_KEY: int(next_due_at_ms),
                    EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY: (
                        int(weekly_aligned_due_at)
                        if weekly_aligned_due_at is not None
                        else None
                    ),
                },
            )

    namespaced_key = f"{module_id}:{EQUIP_COOLDOWN_KEY}"
    aligned_key = f"{module_id}:{EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = int(next_due_at_ms)
    if weekly_aligned_due_at is not None:
        cooldowns[aligned_key] = int(weekly_aligned_due_at)
    else:
        cooldowns.pop(aligned_key, None)
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns
    updated_rt[EQUIP_RUNTIME_SNAPSHOT_KEY] = snap_dict
    sync_runtime_state_to_ctx(ctx, updated_rt)

    if ctx.sink is not None and hasattr(ctx.sink, "update_module_daily_state"):
        await ctx.sink.update_module_daily_state(
            ctx.account_id,
            module_id,
            {
                "lastForgedType": snap_dict.get("lastForgedType"),
                "activeForgingType": snap_dict.get("activeForgingType"),
                "activeForgingQuality": snap_dict.get("activeForgingQuality"),
                "activeForgingScored": bool(snap_dict.get("activeForgingScored", False)),
            },
            now_ms=now_ms,
        )


def _finish_or_wait_draft(
    *,
    collected_count: int,
    next_due_ms: int,
    wait_summary: str,
    noop_reason: str,
    collect_summary: str | None = None,
) -> TaskExecutionDraft:
    if collected_count > 0:
        summary = collect_summary or f"领取完工装备 {collected_count} 件"
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="equip_collect",
                    summary=summary,
                    delta=collected_count,
                    verified=True,
                ),
            ),
            event=TaskEventContribution(
                module=EQUIP_CARD_NAME,
                title="装备厂领取完工装备",
                desc=summary,
                status="success",
                meta={"collectedCount": collected_count},
            ),
        )
    return TaskExecutionDraft.waiting_schedule(
        next_due_ms,
        persistent=True,
        wait_summary=wait_summary,
        verified_noop=True,
        verified_noop_reason=noop_reason,
    )


class IslandEquipForgeTask(BaseAutonomousTask):
    """装备厂自动领取与自动打造一等自治任务单元（`island.equip:forge`）。"""

    descriptor = TaskDescriptor(
        task_id=EQUIP_FORGE_TASK_ID,
        display_name="装备厂自动锻造",
        group_display_name="装备厂",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=59,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "equip", "enabled"),
            ("island", "equip", "collect"),
            ("island", "equip", "make"),
            ("island", "equip", "makeTypes"),
            ("island", "equip", "makeQualities"),
            ("island", "equip", "universal"),
            ("basic", "reconnectInterval"),
            *weekly_watched_config_paths("equipment"),
        ),
        implemented_config_paths=(
            "island.equip.enabled",
            "island.equip.collect",
            "island.equip.make",
            "island.equip.makeTypes",
            "island.equip.makeQualities",
            "island.equip.universal",
            *weekly_implemented_config_paths("equipment"),
        ),
    )

    def __init__(self, *, module_id: str = EQUIP_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_equip_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        weekly_decision = evaluate_weekly_gating(
            "equipment", now_ms=view.now_ms, view=view
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            assert weekly_decision.wake_at_ms is not None
            return TaskEligibility.waiting_schedule(
                weekly_decision.wake_at_ms,
                reason=weekly_decision.reason,
                persistent=True,
            )

        next_due = _read_stored_next_due_ms(view.runtime_state, self._module_id)
        aligned_due = _read_weekly_aligned_due_ms(view.runtime_state, self._module_id)
        # 若此前持久化冷却仅为周活动门控对齐，关闭周活动或已进入活动窗口后不再错误阻塞
        if next_due is not None and aligned_due is not None and next_due == aligned_due:
            next_due = None

        if next_due is not None and view.now_ms < next_due:
            effective_due, _ = align_due_with_weekly_window(next_due, weekly_decision)
            return TaskEligibility.waiting_schedule(
                effective_due,
                reason="equip_forge_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed(self._module_id, self.descriptor.task_id):
            return None
        if not is_equip_enabled(view):
            return None

        weekly_decision = evaluate_weekly_gating(
            "equipment",
            now_ms=int(view.now_ms),
            desired_config=view.desired_config,
            view=view,
            ctx=view.ctx,
            daily_ledger=view.daily_ledger,
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            if (
                weekly_decision.wake_at_ms is not None
                and int(weekly_decision.wake_at_ms) > int(view.now_ms)
            ):
                return WakeupCandidate(
                    wake_at_ms=int(weekly_decision.wake_at_ms),
                    source="equip_due",
                    reason=weekly_decision.reason or "周活动装备锻造窗口唤醒",
                    module_id=self._module_id,
                    task_id=self.descriptor.task_id,
                )
            return None

        raw_due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key=_EQUIP_OUTPUT_KEY,
            cooldown_key=EQUIP_COOLDOWN_KEY,
            filter_future=True,
        )
        if raw_due is None:
            return None

        aligned_due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key="",
            cooldown_key=EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY,
            filter_future=False,
        )
        if aligned_due is not None and raw_due == aligned_due:
            return None

        effective_due = raw_due
        if (
            weekly_decision.gating_active
            and weekly_decision.window_end_ms is not None
            and weekly_decision.next_window_start_ms is not None
            and raw_due >= int(weekly_decision.window_end_ms)
        ):
            effective_due = int(weekly_decision.next_window_start_ms)

        if effective_due <= int(view.now_ms):
            return None
        return WakeupCandidate(
            wake_at_ms=effective_due,
            source="equip_due",
            reason="装备厂锻造冷却到期唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        cfg = _equip_cfg_slice(ctx)
        allow_collect = bool(cfg.get("collect", True))
        ctx.set_module_output(_ENTRY_COLLECT_BLOCKED_KEY, False)
        ctx.set_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY, None)
        ctx.set_module_output(_ENTRY_COLLECTED_COUNT_KEY, 0)
        ctx.set_module_output(_ENTRY_OBS_KEY, None)

        # 周活动门控二次兜底：非周五/窗外/达标后严格零点击抑制，不领也不造
        weekly_decision = evaluate_weekly_gating(
            "equipment", now_ms=live_now_ms(ctx), ctx=ctx
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            ctx.set_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY, weekly_decision)
            return EntryVerificationResult.ok(
                target_name="equip_weekly_suppressed",
                meta={"reason": weekly_decision.reason},
            )

        wait_s = post_click_settle_s(ctx)
        hud_frame = capture_frame(ctx)
        if is_clean_hud_frame(ctx, hud_frame):
            if (
                has_equip_shortcut_ready_badge(hud_frame.frame_bgr)
                and not allow_collect
            ):
                ctx.set_module_output(_ENTRY_COLLECT_BLOCKED_KEY, True)
                return EntryVerificationResult.ok(
                    target_name="equip_ready_but_collect_disabled",
                )

        # 点击左侧快捷栏装备厂入口（若已完工，首击先弹「恭喜获得」并领取，消解后再进面板）
        collected_count = 0
        obs: EquipPanelObservation | None = None
        panel_frame: CapturedFrame = hud_frame
        safe_click(
            ctx,
            EQUIP_SHORTCUT_PT[0],
            EQUIP_SHORTCUT_PT[1],
            label="equip:open_shortcut",
            settle_s=max(1.2, wait_s) if wait_s > 0.0 else wait_s,
        )
        for attempt in range(4):
            raise_if_interrupted(ctx)
            panel_frame = capture_frame(ctx)
            obs = observe_equip_panel(ctx, panel_frame)
            if obs.is_equip_panel:
                ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)
                ctx.set_module_output(_ENTRY_COLLECTED_COUNT_KEY, collected_count)
                ctx.set_module_output(_ENTRY_OBS_KEY, obs)
                return EntryVerificationResult.ok(
                    target_name="装备厂",
                    matched_anchors=("equip_panel",),
                    meta={
                        "state": obs.state,
                        "collectedCount": collected_count,
                    },
                )
            if is_clean_hud_frame(ctx, panel_frame):
                # 首次点击被未聚焦窗口吞掉，或收完装备关闭「恭喜获得」后退回主城：补点一次快捷栏
                safe_click(
                    ctx,
                    EQUIP_SHORTCUT_PT[0],
                    EQUIP_SHORTCUT_PT[1],
                    label=f"equip:open_shortcut_retry_{attempt + 1}",
                    settle_s=max(1.2, wait_s) if wait_s > 0.0 else wait_s,
                )
                continue
            if not has_red_back_button(ctx, panel_frame):
                if is_equip_level_up_overlay(ctx, panel_frame):
                    # 领奖/进场恰逢「锻造等级提升」全屏升级遮罩：点击底部安全空白收起，不重复计件
                    safe_click(
                        ctx,
                        CONGRATS_SAFE_BLANK_PT[0],
                        CONGRATS_SAFE_BLANK_PT[1],
                        label=f"equip:dismiss_level_up_enter_{attempt + 1}",
                        settle_s=max(0.8, wait_s) if wait_s > 0.0 else wait_s,
                    )
                    continue
                # 无红返回键且非干净主界面：极大概率是完工领奖「恭喜获得」遮罩
                collected_count += 1
                safe_click(
                    ctx,
                    EQUIP_REWARD_DISMISS_PT[0],
                    EQUIP_REWARD_DISMISS_PT[1],
                    label=f"equip:dismiss_reward_{attempt + 1}",
                    settle_s=max(0.8, wait_s) if wait_s > 0.0 else wait_s,
                )
                continue
            # 误入其他带红返回键的界面：先退回再重试
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"equip:unexpected_panel_back_{attempt + 1}",
                settle_s=max(0.6, wait_s) if wait_s > 0.0 else wait_s,
            )

        return EntryVerificationResult.failed(
            "equip_panel_not_verified",
            target_name="装备厂",
            meta={"collectedCount": collected_count},
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        now_ms = live_now_ms(ctx)
        cfg = _equip_cfg_slice(ctx)
        allow_make = bool(cfg.get("make", False))
        allow_universal = bool(cfg.get("universal", False))
        make_types = normalize_equip_types(
            cfg.get("makeTypes") if isinstance(cfg.get("makeTypes"), list) else ()
        )
        make_qualities = normalize_equip_qualities(
            cfg.get("makeQualities")
            if isinstance(cfg.get("makeQualities"), list)
            else ()
        )

        prev_snap = _read_snapshot_dict(ctx.runtime_state)
        equip_daily: Mapping[str, Any] = {}
        if hasattr(ctx, "get_module_daily_state"):
            try:
                raw_daily = ctx.get_module_daily_state(self._module_id)
                if isinstance(raw_daily, Mapping):
                    equip_daily = raw_daily
            except Exception:
                equip_daily = {}
        last_forged_type = (
            str(prev_snap.get("lastForgedType") or "").strip()
            or str(equip_daily.get("lastForgedType") or "").strip()
            or None
        )
        recent_ops: list[dict[str, Any]] = (
            list(prev_snap.get("recentOps"))
            if isinstance(prev_snap.get("recentOps"), list)
            else []
        )

        weekly_decision = ctx.get_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY)
        if not isinstance(weekly_decision, WeeklyGatingDecision):
            weekly_decision = evaluate_weekly_gating(
                "equipment", now_ms=now_ms, ctx=ctx
            )

        # Case 0: 周活动「活动日门控」抑制态（非周五 / 窗外 / 估算积分达标）-> 零点击休眠并持久化对齐下个周五起点
        if (
            weekly_decision.gating_active
            and weekly_decision.suppressed
            and weekly_decision.wake_at_ms is not None
        ):
            aligned_due = int(weekly_decision.wake_at_ms)
            result = EquipForgeResult(
                verified=True,
                panel_state=str(prev_snap.get("panelState") or "idle"),
                next_due_at_ms=aligned_due,
                active_forging_type=prev_snap.get("activeForgingType"),
                active_forging_quality=prev_snap.get("activeForgingQuality"),
                forge_level=prev_snap.get("forgeLevel"),
                forge_exp_current=prev_snap.get("forgeExpCurrent"),
                forge_exp_total=prev_snap.get("forgeExpTotal"),
                gold=prev_snap.get("gold"),
                skipped_reason=weekly_decision.summary,
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
                weekly_suppressed=True,
                weekly_summary=weekly_decision.summary,
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await _persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=aligned_due,
                now_ms=now_ms,
                snapshot_payload={
                    **prev_snap,
                    "recentOps": recent_ops[:_MAX_RECENT_OPS],
                },
                weekly_aligned_due_at=aligned_due,
            )
            return TaskExecutionDraft.waiting_schedule(
                aligned_due,
                persistent=True,
                wait_summary=weekly_decision.summary,
                verified_noop=True,
                verified_noop_reason=weekly_decision.reason,
            )

        # Case A: 完工但关闭自动领取 -> 零点击退避 30 分钟
        if bool(ctx.get_module_output(_ENTRY_COLLECT_BLOCKED_KEY, False)):
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + EQUIP_DEFAULT_RETRY_COOLDOWN_S * 1000,
                weekly_decision,
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="blocked",
                next_due_at_ms=next_due,
                skipped_reason="装备已完工，因未开启自动领取暂不收取",
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await _persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due,
                now_ms=now_ms,
                snapshot_payload={
                    **prev_snap,
                    "panelState": "blocked",
                    "recentOps": recent_ops[:_MAX_RECENT_OPS],
                },
                weekly_aligned_due_at=aligned_due,
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary="装备已完工，因未开启自动领取暂不收取",
                verified_noop=True,
                verified_noop_reason="collect_disabled_with_ready_badge",
            )

        collected_count = int(ctx.get_module_output(_ENTRY_COLLECTED_COUNT_KEY, 0) or 0)
        obs = ctx.get_module_output(_ENTRY_OBS_KEY)
        if not isinstance(obs, EquipPanelObservation) or not obs.is_equip_panel:
            frame = capture_frame(ctx)
            obs = observe_equip_panel(ctx, frame)
        if not obs.is_equip_panel:
            result = EquipForgeResult(
                verified=False,
                panel_state="unknown",
                collected_count=collected_count,
                skipped_reason="装备厂面板未通过验真",
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            return TaskExecutionDraft.degraded("装备厂面板未通过验真")

        weekly_score_delta = 0
        prev_active_quality = (
            str(prev_snap.get("activeForgingQuality") or "").strip()
            or str(equip_daily.get("activeForgingQuality") or "").strip()
            or None
        )
        prev_active_scored = bool(
            prev_snap.get(
                "activeForgingScored",
                equip_daily.get("activeForgingScored", False),
            )
        )

        if collected_count > 0:
            collect_score_added = 0
            if (
                weekly_decision.gating_active
                and not weekly_decision.suppressed
                and prev_active_quality is not None
                and not prev_active_scored
            ):
                collect_score_added = get_equip_quality_score(prev_active_quality)
                if collect_score_added > 0:
                    await record_weekly_estimated_score(
                        ctx,
                        "equipment",
                        delta=collect_score_added,
                        now_ms=now_ms,
                        category=f"collect_{prev_active_quality}",
                        count=collected_count,
                    )
                    weekly_score_delta += collect_score_added
                    weekly_decision = evaluate_weekly_gating(
                        "equipment", now_ms=now_ms, ctx=ctx
                    )
            score_note = (
                f"（+{collect_score_added} 估算积分）" if collect_score_added > 0 else ""
            )
            recent_ops.insert(
                0,
                {
                    "time": format_shanghai_hhmmss(now_ms),
                    "title": "领取完工装备",
                    "gains": f"{collected_count} 件{score_note}",
                },
            )

        # 恢复历史材料快照并在本轮用实测值覆盖
        slots: dict[tuple[str, str], EquipMaterialSlot] = {}
        detail_verified_keys: set[tuple[str, str]] = set()
        raw_prev_slots = prev_snap.get("materialSlots")
        if isinstance(raw_prev_slots, list):
            for item in raw_prev_slots:
                if isinstance(item, Mapping):
                    parsed = EquipMaterialSlot.from_dict(item)
                    if parsed is not None:
                        slots[(parsed.equip_type, parsed.quality_code)] = parsed

        update_slots_from_obs(
            slots,
            obs,
            tab_type=obs.active_type or "枪械",
            detail_verified_keys=detail_verified_keys,
        )
        if obs.active_quality is not None and obs.universal_stock is not None:
            sync_universal_for_quality(
                slots,
                quality_code=obs.active_quality,
                universal_stock=obs.universal_stock,
            )

        # Case B: 当前正在锻造中 -> 读取实测剩余倒计时，直接精确排程（绝不点「加速」）
        # 若恰好踩在 00:00:00 临界点或倒计时瞬态未读出，实机原地短等 1.5s 复拍一次；
        # 复拍仍为锻造中且无有效倒计时时采用 15s 短冷却复检，绝不直接退避 30 分钟。
        if obs.state == "forging" and (obs.remaining_s is None or obs.remaining_s <= 0):
            if post_click_settle_s(ctx) > 0.0:
                sleep_interruptible(ctx, 1.5)
                recheck_obs = observe_equip_panel(ctx, capture_frame(ctx))
                if recheck_obs.is_equip_panel:
                    obs = recheck_obs
                    update_slots_from_obs(
                        slots,
                        obs,
                        tab_type=obs.active_type or "枪械",
                        detail_verified_keys=detail_verified_keys,
                    )

        if obs.state == "forging":
            rem_s = obs.remaining_s
            wait_ms = (
                int(rem_s) * 1000 + EQUIP_FORGE_FINISH_BUFFER_MS
                if (rem_s is not None and rem_s > 0)
                else EQUIP_FORGING_UNKNOWN_TIMER_COOLDOWN_S * 1000
            )
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + wait_ms, weekly_decision
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="forging",
                collected_count=collected_count,
                active_forging_type=obs.active_type,
                active_forging_quality=obs.active_quality,
                remaining_s=rem_s,
                next_due_at_ms=next_due,
                forge_level=obs.forge_level,
                forge_exp_current=obs.forge_exp_current,
                forge_exp_total=obs.forge_exp_total,
                gold=obs.gold,
                material_slots=dict(slots),
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=bool(weekly_decision.suppressed),
                weekly_summary=(
                    weekly_decision.summary if weekly_decision.gating_active else ""
                ),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await _persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due,
                now_ms=now_ms,
                snapshot_payload=self._build_snapshot_payload(
                    result=result,
                    slots=slots,
                    last_forged_type=last_forged_type,
                    recent_ops=recent_ops,
                    active_forging_scored=prev_active_scored,
                ),
                weekly_aligned_due_at=aligned_due,
            )
            return _finish_or_wait_draft(
                collected_count=collected_count,
                next_due_ms=next_due,
                wait_summary="equip_forging_in_progress",
                noop_reason="forging_in_progress",
            )

        # Case B2: 领取预造装备后估算积分已达标 -> 立即切回抑制态，不再开造新装备
        if (
            weekly_decision.gating_active
            and weekly_decision.suppressed
            and weekly_decision.wake_at_ms is not None
        ):
            aligned_due = int(weekly_decision.wake_at_ms)
            result = EquipForgeResult(
                verified=True,
                panel_state="idle",
                collected_count=collected_count,
                next_due_at_ms=aligned_due,
                forge_level=obs.forge_level,
                forge_exp_current=obs.forge_exp_current,
                forge_exp_total=obs.forge_exp_total,
                gold=obs.gold,
                material_slots=dict(slots),
                skipped_reason=weekly_decision.summary,
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=True,
                weekly_summary=weekly_decision.summary,
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await _persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=aligned_due,
                now_ms=now_ms,
                snapshot_payload=self._build_snapshot_payload(
                    result=result,
                    slots=slots,
                    last_forged_type=last_forged_type,
                    recent_ops=recent_ops,
                    active_forging_scored=False,
                ),
                weekly_aligned_due_at=aligned_due,
            )
            return _finish_or_wait_draft(
                collected_count=collected_count,
                next_due_ms=aligned_due,
                wait_summary=weekly_decision.summary,
                noop_reason=weekly_decision.reason,
                collect_summary=f"领取完工装备 {collected_count} 件并达成周活动估算积分目标",
            )

        # Case C: 空闲但未开启自动打造
        if not allow_make:
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + EQUIP_DEFAULT_RETRY_COOLDOWN_S * 1000, weekly_decision
            )
            reason_msg = (
                "已领取完工装备，自动打造未开启"
                if collected_count > 0
                else "装备厂空闲，自动打造未开启"
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="idle",
                collected_count=collected_count,
                next_due_at_ms=next_due,
                forge_level=obs.forge_level,
                forge_exp_current=obs.forge_exp_current,
                forge_exp_total=obs.forge_exp_total,
                gold=obs.gold,
                material_slots=dict(slots),
                skipped_reason=reason_msg,
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=bool(weekly_decision.suppressed),
                weekly_summary=(
                    weekly_decision.summary if weekly_decision.gating_active else ""
                ),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await _persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due,
                now_ms=now_ms,
                snapshot_payload=self._build_snapshot_payload(
                    result=result,
                    slots=slots,
                    last_forged_type=last_forged_type,
                    recent_ops=recent_ops,
                    active_forging_scored=False,
                ),
                weekly_aligned_due_at=aligned_due,
            )
            return _finish_or_wait_draft(
                collected_count=collected_count,
                next_due_ms=next_due,
                wait_summary=reason_msg,
                noop_reason="make_disabled",
            )

        # Case D: 空闲且开启自动打造 -> 扫描三类页签 & 候选品质，选出最优可打造项
        wait_s = post_click_settle_s(ctx)
        current_obs = obs
        current_tab = obs.active_type or "枪械"
        gold = obs.gold
        ordered_types = resolve_rotated_equip_types(
            make_types, last_forged_type=last_forged_type
        )
        quality_order_override = (
            weekly_decision.quality_order_override
            if weekly_decision.gating_active and not weekly_decision.suppressed
            else None
        )
        ordered_qualities = resolve_ordered_equip_qualities(
            make_qualities,
            quality_order=quality_order_override or "asc",
        )

        # 依次扫描需要查看的类型页签（当前已打开的页签零点击直接读取）
        scan_tabs: list[str] = [current_tab]
        for et in ordered_types:
            if et not in scan_tabs:
                scan_tabs.append(et)
        # 顺带补扫其余页签以便材料矩阵完整展示（最多多点 2 次页签）
        for et in EQUIP_TYPES:
            if et not in scan_tabs:
                scan_tabs.append(et)

        universal_by_quality: dict[str, int] = {}
        if current_obs.active_quality and current_obs.universal_stock is not None:
            universal_by_quality[current_obs.active_quality] = (
                current_obs.universal_stock
            )

        for tab_name in scan_tabs:
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return TaskExecutionDraft.preempted(
                    resume_context={"stage": "tab_scan", "tab": tab_name}
                )
            if tab_name != current_tab:
                tx, ty = EQUIP_TYPE_TAB_MAP[tab_name]
                safe_click(
                    ctx,
                    tx,
                    ty,
                    label=f"equip:tab_{tab_name}",
                    settle_s=max(0.5, wait_s) if wait_s > 0.0 else wait_s,
                )
                tab_frame = capture_frame(ctx)
                tab_obs = observe_equip_panel(ctx, tab_frame)
                if not tab_obs.is_equip_panel:
                    continue
                current_obs = tab_obs
                current_tab = tab_obs.active_type or tab_name
                if tab_obs.gold is not None:
                    gold = tab_obs.gold
                update_slots_from_obs(
                    slots,
                    tab_obs,
                    tab_type=current_tab,
                    detail_verified_keys=detail_verified_keys,
                )
                if tab_obs.active_quality and tab_obs.universal_stock is not None:
                    universal_by_quality[tab_obs.active_quality] = (
                        tab_obs.universal_stock
                    )
                    sync_universal_for_quality(
                        slots,
                        quality_code=tab_obs.active_quality,
                        universal_stock=tab_obs.universal_stock,
                    )

            # 对于该页签下需要考察的品质档，若卡面未读出清晰专属库存或开启万能图纸但该档万能库存未知，则点卡读取清晰详情栏
            if tab_name in ordered_types:
                for q_code in ordered_qualities:
                    raise_if_interrupted(ctx)
                    if ctx.should_preempt():
                        return TaskExecutionDraft.preempted(
                            resume_context={
                                "stage": "quality_scan",
                                "tab": tab_name,
                                "quality": q_code,
                            }
                        )
                    slot = slots.get((tab_name, q_code))
                    if slot is not None and not slot.unlocked:
                        continue
                    need_detail = (
                        slot is None
                        or slot.material_stock is None
                        or (
                            allow_universal
                            and slot.material_stock < slot.material_need
                            and q_code not in universal_by_quality
                        )
                    )
                    if not need_detail:
                        continue
                    if (
                        current_obs.active_type == tab_name
                        and current_obs.active_quality == q_code
                    ):
                        continue
                    center = resolve_card_center(current_obs.card_fractions, q_code)
                    if center is None:
                        continue
                    safe_click(
                        ctx,
                        center[0],
                        center[1],
                        label=f"equip:card_{tab_name}_{q_code}",
                        settle_s=max(0.45, wait_s) if wait_s > 0.0 else wait_s,
                    )
                    q_frame = capture_frame(ctx)
                    q_obs = observe_equip_panel(ctx, q_frame)
                    if not q_obs.is_equip_panel:
                        continue
                    current_obs = q_obs
                    if q_obs.gold is not None:
                        gold = q_obs.gold
                    update_slots_from_obs(
                        slots,
                        q_obs,
                        tab_type=tab_name,
                        detail_verified_keys=detail_verified_keys,
                    )
                    if q_obs.active_quality and q_obs.universal_stock is not None:
                        universal_by_quality[q_obs.active_quality] = (
                            q_obs.universal_stock
                        )
                        sync_universal_for_quality(
                            slots,
                            quality_code=q_obs.active_quality,
                            universal_stock=q_obs.universal_stock,
                        )

        for q_code, u_stock in universal_by_quality.items():
            sync_universal_for_quality(
                slots, quality_code=q_code, universal_stock=u_stock
            )

        candidate = choose_equip_forge_candidate(
            slots,
            make_types=make_types,
            make_qualities=make_qualities,
            allow_universal=allow_universal,
            gold=gold,
            last_forged_type=last_forged_type,
            quality_order=quality_order_override,
        )

        # 无可打造项：持久化 30 分钟复检冷却（周活动越窗则直接对齐下周五起点）
        if candidate is None:
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + EQUIP_DEFAULT_RETRY_COOLDOWN_S * 1000, weekly_decision
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="idle",
                collected_count=collected_count,
                next_due_at_ms=next_due,
                forge_level=current_obs.forge_level,
                forge_exp_current=current_obs.forge_exp_current,
                forge_exp_total=current_obs.forge_exp_total,
                gold=gold,
                material_slots=dict(slots),
                skipped_reason="所选装备的打造材料或金币不足",
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=bool(weekly_decision.suppressed),
                weekly_summary=(
                    weekly_decision.summary if weekly_decision.gating_active else ""
                ),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await _persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due,
                now_ms=now_ms,
                snapshot_payload=self._build_snapshot_payload(
                    result=result,
                    slots=slots,
                    last_forged_type=last_forged_type,
                    recent_ops=recent_ops,
                    active_forging_scored=False,
                ),
                weekly_aligned_due_at=aligned_due,
            )
            return _finish_or_wait_draft(
                collected_count=collected_count,
                next_due_ms=next_due,
                wait_summary="所选装备的打造材料或金币不足",
                noop_reason="materials_or_gold_insufficient",
            )

        # 导航至选中的目标页签与品质卡
        if current_tab != candidate.equip_type:
            tx, ty = EQUIP_TYPE_TAB_MAP[candidate.equip_type]
            safe_click(
                ctx,
                tx,
                ty,
                label=f"equip:select_tab_{candidate.equip_type}",
                settle_s=max(0.5, wait_s) if wait_s > 0.0 else wait_s,
            )
            nav_frame = capture_frame(ctx)
            current_obs = observe_equip_panel(ctx, nav_frame)
            current_tab = current_obs.active_type or candidate.equip_type

        if current_obs.active_quality != candidate.quality_code:
            center = resolve_card_center(
                current_obs.card_fractions, candidate.quality_code
            )
            if center is not None:
                safe_click(
                    ctx,
                    center[0],
                    center[1],
                    label=f"equip:select_card_{candidate.equip_type}_{candidate.quality_code}",
                    settle_s=max(0.5, wait_s) if wait_s > 0.0 else wait_s,
                )
                nav_frame = capture_frame(ctx)
                current_obs = observe_equip_panel(ctx, nav_frame)

        # 二次安全核验：确保停在目标类型与品质且仍为空闲态
        if (
            not current_obs.is_equip_panel
            or current_obs.state != "idle"
            or current_obs.active_type != candidate.equip_type
            or current_obs.active_quality != candidate.quality_code
        ):
            result = EquipForgeResult(
                verified=False,
                panel_state=current_obs.state,
                collected_count=collected_count,
                forge_level=current_obs.forge_level,
                forge_exp_current=current_obs.forge_exp_current,
                forge_exp_total=current_obs.forge_exp_total,
                gold=gold,
                material_slots=dict(slots),
                skipped_reason="切换目标品质后未能通过开造前核验",
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            return TaskExecutionDraft.degraded("切换目标品质后未能通过开造前核验")

        # 精确同步「快速兑换」万能图纸勾选态（禁止在 universal=False 时误消耗万能图纸）
        desired_checked = bool(candidate.needs_universal and allow_universal)
        if current_obs.universal_checked != desired_checked:
            safe_click(
                ctx,
                EQUIP_UNIVERSAL_CHECKBOX_PT[0],
                EQUIP_UNIVERSAL_CHECKBOX_PT[1],
                label=(
                    "equip:enable_universal_exchange"
                    if desired_checked
                    else "equip:disable_universal_exchange"
                ),
                settle_s=max(0.45, wait_s) if wait_s > 0.0 else wait_s,
            )
            chk_frame = capture_frame(ctx)
            if is_universal_checkbox_checked(chk_frame.frame_bgr) != desired_checked:
                result = EquipForgeResult(
                    verified=False,
                    panel_state="idle",
                    collected_count=collected_count,
                    forge_level=current_obs.forge_level,
                    forge_exp_current=current_obs.forge_exp_current,
                    forge_exp_total=current_obs.forge_exp_total,
                    gold=gold,
                    material_slots=dict(slots),
                    skipped_reason="快速兑换勾选态同步未生效，终止开造防误耗万能图纸",
                    recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
                )
                ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
                return TaskExecutionDraft.degraded(
                    "快速兑换勾选态同步未生效，终止开造防误耗万能图纸"
                )

        # 安全点击「开始锻造」右半区 (525, 1575)
        pre_level = current_obs.forge_level
        pre_exp = current_obs.forge_exp_current
        safe_click(
            ctx,
            EQUIP_START_FORGE_SAFE_PT[0],
            EQUIP_START_FORGE_SAFE_PT[1],
            label=f"equip:start_forge_{candidate.equip_type}_{candidate.quality_code}",
            settle_s=max(1.2, wait_s) if wait_s > 0.0 else wait_s,
        )
        after_frame = capture_frame(ctx)
        after_obs = observe_equip_panel(ctx, after_frame)
        level_up_detected = False
        for lv_attempt in range(3):
            if after_obs.is_equip_panel:
                break
            if not is_equip_level_up_overlay(ctx, after_frame):
                break
            level_up_detected = True
            raise_if_interrupted(ctx)
            # 开造加经验触发「锻造等级提升」全屏遮罩时，动画淡入约 1.2–1.8s，
            # 首轮稍等落稳后点击底部安全空白 CONGRATS_SAFE_BLANK_PT (560, 1545) 收起并复拍装备厂面板
            if lv_attempt == 0 and wait_s > 0.0:
                sleep_interruptible(ctx, min(0.8, max(0.4, wait_s)))
            safe_click(
                ctx,
                CONGRATS_SAFE_BLANK_PT[0],
                CONGRATS_SAFE_BLANK_PT[1],
                label=f"equip:dismiss_level_up_{lv_attempt + 1}",
                settle_s=max(0.8, wait_s) if wait_s > 0.0 else wait_s,
            )
            after_frame = capture_frame(ctx)
            after_obs = observe_equip_panel(ctx, after_frame)

        forge_confirmed = bool(
            after_obs.is_equip_panel
            and (
                after_obs.state == "forging"
                or level_up_detected
                or (
                    pre_level is not None
                    and after_obs.forge_level is not None
                    and after_obs.forge_level > pre_level
                )
                or (
                    pre_exp is not None
                    and after_obs.forge_exp_current is not None
                    and after_obs.forge_exp_current > pre_exp
                )
            )
        )
        if not forge_confirmed:
            result = EquipForgeResult(
                verified=False,
                panel_state=after_obs.state,
                collected_count=collected_count,
                forge_level=after_obs.forge_level or current_obs.forge_level,
                forge_exp_current=after_obs.forge_exp_current
                or current_obs.forge_exp_current,
                forge_exp_total=after_obs.forge_exp_total
                or current_obs.forge_exp_total,
                gold=after_obs.gold if after_obs.gold is not None else gold,
                material_slots=dict(slots),
                skipped_reason="点击开始锻造后未检测到进入锻造状态",
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            return TaskExecutionDraft.degraded("点击开始锻造后未检测到进入锻造状态")

        # 按实测剩余倒计时计算精确完工唤醒时刻，并在周五窗口内累加当日估算积分台账
        fallback_dur_s = (
            parse_equip_countdown_s(candidate.duration_text)
            or EQUIP_QUALITY_BY_CODE[candidate.quality_code].default_duration_s
        )
        rem_s = (
            after_obs.remaining_s
            if (after_obs.remaining_s is not None and after_obs.remaining_s > 0)
            else fallback_dur_s
        )
        raw_next_due = now_ms + int(rem_s) * 1000 + EQUIP_FORGE_FINISH_BUFFER_MS

        forge_score_added = 0
        active_forging_scored = False
        if weekly_decision.gating_active and not weekly_decision.suppressed:
            forge_score_added = get_equip_quality_score(candidate.quality_code)
            if forge_score_added > 0:
                await record_weekly_estimated_score(
                    ctx,
                    "equipment",
                    delta=forge_score_added,
                    now_ms=now_ms,
                    category=f"forge_{candidate.quality_code}",
                    count=1,
                )
                weekly_score_delta += forge_score_added
                active_forging_scored = True
                weekly_decision = evaluate_weekly_gating(
                    "equipment", now_ms=now_ms, ctx=ctx
                )

        next_due, aligned_due = align_due_with_weekly_window(
            raw_next_due, weekly_decision
        )

        q_label = EQUIP_QUALITY_BY_CODE[candidate.quality_code].label
        univ_tag = "+万能" if desired_checked else ""
        score_tag = (
            f" · +{forge_score_added} 估算积分" if forge_score_added > 0 else ""
        )
        recent_ops.insert(
            0,
            {
                "time": format_shanghai_hhmmss(now_ms),
                "title": f"开始锻造 {q_label}{candidate.equip_type}{univ_tag}",
                "gains": f"剩余 {rem_s // 60} 分 {rem_s % 60} 秒{score_tag}",
            },
        )

        # 顺手扣减内存快照中的已消耗库存，便于卡片即时刷新
        used_key = (candidate.equip_type, candidate.quality_code)
        used_slot = slots.get(used_key)
        if used_slot is not None and used_slot.material_stock is not None:
            ded_used = min(used_slot.material_stock, candidate.material_need)
            univ_used = (
                max(0, candidate.material_need - ded_used) if desired_checked else 0
            )
            new_univ = (
                max(0, (used_slot.universal_stock or 0) - univ_used)
                if used_slot.universal_stock is not None
                else None
            )
            slots[used_key] = EquipMaterialSlot(
                equip_type=used_slot.equip_type,
                quality_code=used_slot.quality_code,
                material_name=used_slot.material_name,
                material_stock=max(0, used_slot.material_stock - ded_used),
                material_need=used_slot.material_need,
                universal_stock=new_univ,
                gold_cost=used_slot.gold_cost,
                duration_text=used_slot.duration_text,
                unlocked=used_slot.unlocked,
                unlock_text=used_slot.unlock_text,
                card_center=used_slot.card_center,
            )

        result = EquipForgeResult(
            verified=True,
            panel_state="forging",
            collected_count=collected_count,
            forged_count=1,
            forged_type=candidate.equip_type,
            forged_quality=candidate.quality_code,
            used_universal=desired_checked,
            active_forging_type=candidate.equip_type,
            active_forging_quality=candidate.quality_code,
            remaining_s=rem_s,
            next_due_at_ms=next_due,
            forge_level=after_obs.forge_level or current_obs.forge_level,
            forge_exp_current=after_obs.forge_exp_current
            or current_obs.forge_exp_current,
            forge_exp_total=after_obs.forge_exp_total or current_obs.forge_exp_total,
            gold=after_obs.gold if after_obs.gold is not None else gold,
            material_slots=dict(slots),
            recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
            weekly_score_delta=weekly_score_delta,
            weekly_suppressed=bool(weekly_decision.suppressed),
            weekly_summary=(
                weekly_decision.summary if weekly_decision.gating_active else ""
            ),
        )
        ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
        await _persist_equip_state(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=next_due,
            now_ms=now_ms,
            snapshot_payload=self._build_snapshot_payload(
                result=result,
                slots=slots,
                last_forged_type=candidate.equip_type,
                recent_ops=recent_ops,
                active_forging_scored=active_forging_scored,
            ),
            weekly_aligned_due_at=aligned_due,
        )
        forge_title = (
            f"领取 {collected_count} 件并开始锻造 {q_label}{candidate.equip_type}{univ_tag}"
            if collected_count > 0
            else f"开始锻造 {q_label}{candidate.equip_type}{univ_tag}"
        )
        forge_desc = (
            f"{forge_title} · 预计 {format_shanghai_hhmmss(next_due)} 完工"
            f"（约 {rem_s // 60} 分 {rem_s % 60} 秒{score_tag}）"
        )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="equip_forge",
                    summary=forge_title,
                    delta=collected_count + 1,
                    verified=True,
                ),
            ),
            event=TaskEventContribution(
                module=EQUIP_CARD_NAME,
                title=forge_title,
                desc=forge_desc,
                status="success",
                meta={
                    "collectedCount": collected_count,
                    "forgedType": candidate.equip_type,
                    "forgedQuality": candidate.quality_code,
                    "usedUniversal": desired_checked,
                    "remainingSecs": rem_s,
                    "nextDueAtMs": next_due,
                },
            ),
        )

    @staticmethod
    def _build_snapshot_payload(
        *,
        result: EquipForgeResult,
        slots: Mapping[tuple[str, str], EquipMaterialSlot],
        last_forged_type: str | None,
        recent_ops: list[dict[str, Any]],
        active_forging_scored: bool = False,
    ) -> dict[str, Any]:
        return {
            "panelState": result.panel_state,
            "forgeLevel": result.forge_level,
            "forgeExpCurrent": result.forge_exp_current,
            "forgeExpTotal": result.forge_exp_total,
            "gold": result.gold,
            "lastForgedType": last_forged_type,
            "activeForgingType": result.active_forging_type,
            "activeForgingQuality": result.active_forging_quality,
            "activeForgingScored": bool(active_forging_scored),
            "materialSlots": [slot.to_dict() for slot in slots.values()],
            "recentOps": recent_ops[:_MAX_RECENT_OPS],
        }

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        wait_s = post_click_settle_s(ctx)
        dismiss_and_withdraw_to_clean_hud(
            ctx,
            label_prefix="equip:withdraw",
            dismiss_pt=CONGRATS_SAFE_BLANK_PT,
            max_steps=6,
            safe_radius_px=None,
            settle_s=max(0.6, wait_s) if wait_s > 0.0 else wait_s,
            back_label_suffix="red_back",
            dismiss_label_suffix="dismiss",
            step_index_base=1,
            verify_final_frame=False,
        )

    def build_event(
        self,
        ctx: TaskExecutionContext,
        outcome: Any,
    ) -> TaskEventContribution | None:
        _ = outcome
        result = ctx.get_module_output(_EQUIP_OUTPUT_KEY)
        if not isinstance(result, EquipForgeResult):
            return None
        if not result.verified:
            return TaskEventContribution(
                module=EQUIP_CARD_NAME,
                title="装备厂巡检异常",
                status="warning",
                desc=result.skipped_reason or "装备厂界面验真失败",
            )
        if result.forged_count > 0:
            q_label = (
                EQUIP_QUALITY_BY_CODE[result.forged_quality].label
                if result.forged_quality in EQUIP_QUALITY_BY_CODE
                else ""
            )
            univ_tag = "（万能图纸补齐）" if result.used_universal else ""
            collect_tag = (
                f"领取 {result.collected_count} 件并"
                if result.collected_count > 0
                else ""
            )
            rem_desc = (
                f"预计 {result.remaining_s // 60} 分 {result.remaining_s % 60} 秒后完工"
                if (result.remaining_s is not None and result.remaining_s > 0)
                else "已按倒计时排程"
            )
            weekly_decision = evaluate_weekly_gating(
                "equipment", now_ms=live_now_ms(ctx), ctx=ctx
            )
            if weekly_decision.gating_active:
                score_text = format_weekly_score_display(weekly_decision)
                rem_desc = f"{rem_desc} · 周活动 {score_text}"
            return TaskEventContribution(
                module=EQUIP_CARD_NAME,
                title=f"装备厂：{collect_tag}开始锻造 {q_label}{result.forged_type or ''}{univ_tag}",
                status="success",
                desc=rem_desc,
                meta={
                    "collectedCount": result.collected_count,
                    "forgedType": result.forged_type,
                    "forgedQuality": result.forged_quality,
                    "usedUniversal": result.used_universal,
                    "remainingSeconds": result.remaining_s,
                    "weeklyScoreDelta": result.weekly_score_delta,
                    "weeklyScoreSource": weekly_decision.score_source,
                },
            )
        if result.collected_count > 0:
            return TaskEventContribution(
                module=EQUIP_CARD_NAME,
                title=f"装备厂：已领取完工装备 {result.collected_count} 件",
                status="success",
                desc=result.skipped_reason or "本轮领取完成",
            )
        return TaskEventContribution(
            module=EQUIP_CARD_NAME,
            title="装备厂巡检完成",
            status="info",
            desc=result.skipped_reason or "当前锻造进行中，已按倒计时排程",
        )


class IslandEquipModule(BaseGameplayModule):
    """装备厂自动领取与自动打造玩法模块薄宿主（`island.equip`）。"""

    descriptor = ModuleDescriptor(
        module_id=EQUIP_MODULE_ID,
        target_card=EQUIP_CARD_NAME,
        domain="island",
        priority=59,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._forge_task = IslandEquipForgeTask(module_id=EQUIP_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._forge_task,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        result = ctx.get_module_output(_EQUIP_OUTPUT_KEY)
        typed_result = result if isinstance(result, EquipForgeResult) else None
        return build_equip_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=typed_result,
            enabled=is_equip_enabled(ctx),
            now_ms=live_now_ms(ctx),
        )


__all__ = [
    "EQUIP_FORGE_TASK_ID",
    "EQUIP_MODULE_ID",
    "IslandEquipForgeTask",
    "IslandEquipModule",
    "is_equip_enabled",
]
