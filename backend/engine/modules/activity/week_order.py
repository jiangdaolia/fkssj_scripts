"""不差钱商人自治消费模块 `activity.weekOrder`（#312 / #314）。

职责：
- 暴露模块宿主 `ActivityWeekOrderModule(module_id="activity.weekOrder", target_card="活动",
  demand_source="weekOrder", establishes_reservation=False)`；
- 暴露一等自治任务 `ActivityWeekOrderDeliverTask(task_id="activity.weekOrder:deliver",
  role=TaskRole.CONSUMER, default_tier=PriorityTier.P1, finish_scope=FinishScope.CYCLE,
  preemptible=True, leaves_clean_hud=True, implemented_config_paths=("world.weekOrder.enabled",))`；
- 严守零钻石/零付费红线：绝不声明或执行 `world.weekOrder.buyMissing` / `world.weekOrder.speedUp`，
  绝不点击任何钻石购买按钮；
- 基地右侧活动栏安全进场（不切世界大地图）：进入前先核验干净 HUD/有效右侧栏能力，优先直检当前帧，未命中则经
  `verify_world_right_col_scroll` + `drag_with_context_proof` 以安全步长（<=260px，最多 7 次）有界上滑查找（命中禁区带 `zone_rejected` 时自动小步微滑 140px 移出复检；连续两帧右侧栏 MAD 极小表明触底即提前终止），命中后经 `verify_activity_week_order_entry` + `click_with_context_proof` 安全进场并正交验真面板；非干净主界面或滚动验真失败直接返回进场失败（绝不误判非活动期）；仅确认处于干净主界面且完整触底仍未命中时，按实际 `scrolled_steps` 完整回滑还原右侧栏（触顶早停）、清需求表并进入 6 小时持久化休眠（零降级）；
- 主执行闭环：
  1. 自动勾选「跳过动画」`(675, 1572)`；
  2. 32/32 外圈完成分支：未领中心大奖时点击 `(447, 795)` 并消解「恭喜获得」，确认完成后清需求表并持久化休眠至本轮结束（+5 分钟缓冲，无倒计时兜底 12 小时）；
  3. 全绿可交分支：严格高优按表礼让（策略 A，存在严格更高优先级活跃需求行时保守礼让不提交，复用 `basic.reconnectInterval` 非持久化重检）；无高优冲突时点击安全点 `(525, 1572)` 交单、消解「恭喜获得」、以进度 `orders_done` 递增作为正交证据连续交单，并在安全检查点支持软抢占；
  4. 缺料单分支：点击安全点 `(525, 1572)` 零消耗唤起通用「所需产品不足」弹窗，按 179 官方词典解析 `<物品名>还需: <净缺口>` 并经 `VerifiedAnchorProof` 安全关闭，按 ADR-0027 总需量口径覆盖写入 `ModuleDemandTable(demand_source="weekOrder")`，进入非持久化定时重检；解析失败留证并局部降级；
- 规范撤退：自内向外幂等关闭缺货弹窗 / 「恭喜获得」遮罩 → 点击左下红返回 `RED_BACK_PT (60, 1565)` 回干净基地 HUD。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.activity._week_order_card import (
    ACTIVITY_CARD_NAME,
    WEEK_ORDER_COMPLETED_BUFFER_MS,
    WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS,
    WEEK_ORDER_COOLDOWN_KEY,
    WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
    WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
    WEEK_ORDER_COOLDOWN_KIND_KEY,
    WEEK_ORDER_INACTIVE_SLEEP_MS,
    WEEK_ORDER_MODULE_ID,
    WEEK_ORDER_RUNTIME_SNAPSHOT_KEY,
    WEEK_ORDER_TASK_ID,
    WeekOrderRunResult,
    build_week_order_card,
    read_week_order_stored_cooldown,
)
from backend.engine.modules.activity._week_order_vision import (
    WEEK_ORDER_GRAND_PRIZE_PT,
    WEEK_ORDER_SKIP_ANIM_PT,
    WEEK_ORDER_SLOTS_DIAGNOSTIC_ROI,
    WEEK_ORDER_SUBMIT_BTN_PT,
    WEEK_ORDER_TOTAL_ORDERS_DEFAULT,
    WeekOrderPanelSnapshot,
    observe_week_order_panel,
)
from backend.engine.modules.island._fulfillment_helpers import (
    RED_BACK_PT,
    build_demand_recheck_waiting_draft,
    build_modal_table_demands,
    clear_consumer_demands,
    find_higher_priority_active_demand_sources,
    set_consumer_demands,
)
from backend.engine.modules.island._shortage_modal import (
    SHORTAGE_LIST_ROI,
    close_shortage_modal_verified,
    dismiss_congrats_modal_if_present,
    is_congrats_modal,
    is_shortage_modal_open,
    read_shortage_modal_deficits,
    save_unknown_item_crop_best_effort,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    dismiss_shortage_modal_if_present,
    is_clean_hud_frame as _is_clean_hud,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
MAX_RIGHT_COL_SCROLLS: int = 7
MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT: int = 32
MAX_WEEK_ORDER_LOOP_ITERATIONS: int = 38
_RIGHT_COL_DIFF_ROI: tuple[int, int, int, int] = (770, 350, 888, 1070)
_RIGHT_COL_BOTTOM_MAD_THRESHOLD: float = 1.5
_RIGHT_COL_SCROLL_START_Y: float = 980.0
_RIGHT_COL_SCROLL_END_Y: float = 720.0
_RIGHT_COL_NUDGE_START_Y: float = 900.0
_RIGHT_COL_NUDGE_END_Y: float = 760.0
_RIGHT_COL_SCROLL_DURATION_S: float = 0.45
_RIGHT_COL_SCROLL_MAX_BEND_PX: float = 6.0
_ENTRY_DIAG_HARD_FAIL_REASONS: frozenset[str] = frozenset(
    {
        "empty_frame",
        "shortage_modal",
        "bottom_nav_missing",
        "ocr_unavailable",
        "template_missing",
        "roi_too_small",
    }
)


def is_week_order_enabled(cfg_or_ctx: Any) -> bool:
    """读取 `desired_config["world"]["weekOrder"]["enabled"]`（严禁受 `buyMissing`/`speedUp` 影响）。"""
    if isinstance(cfg_or_ctx, Mapping):
        world = cfg_or_ctx.get("world")
    else:
        desired = getattr(cfg_or_ctx, "desired_config", None)
        if isinstance(desired, Mapping):
            world = desired.get("world")
        elif hasattr(cfg_or_ctx, "get_config_slice"):
            world = cfg_or_ctx.get_config_slice("world")
        else:
            world = None
    if not isinstance(world, Mapping):
        return False
    week_order = world.get("weekOrder")
    if not isinstance(week_order, Mapping):
        return False
    return bool(week_order.get("enabled", False))


def _right_col_mad(prev_bgr: Any, cur_bgr: Any) -> float:
    """计算相邻两帧基地右侧活动栏区域的平均绝对像素差（MAD），用于判别滚到底部提前收敛。"""
    if prev_bgr is None or cur_bgr is None:
        return 0.0
    prev_arr = np.asarray(prev_bgr)
    cur_arr = np.asarray(cur_bgr)
    if prev_arr.ndim < 2 or prev_arr.shape != cur_arr.shape:
        return 0.0
    h, w = prev_arr.shape[:2]
    x1, y1, x2, y2 = _RIGHT_COL_DIFF_ROI
    ix1, iy1 = max(0, min(w, x1)), max(0, min(h, y1))
    ix2, iy2 = max(ix1, min(w, x2)), max(iy1, min(h, y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    diff = np.abs(
        cur_arr[iy1:iy2, ix1:ix2].astype(np.float32)
        - prev_arr[iy1:iy2, ix1:ix2].astype(np.float32)
    )
    return float(diff.mean())


def _should_preempt(ctx: TaskExecutionContext) -> bool:
    checker = getattr(ctx, "should_preempt", None)
    if callable(checker):
        return bool(checker())
    return False


def _save_runtime_snapshot(
    ctx: TaskExecutionContext,
    result: WeekOrderRunResult,
) -> None:
    updated_rt = dict(ctx.runtime_state)
    updated_rt[WEEK_ORDER_RUNTIME_SNAPSHOT_KEY] = result.to_snapshot_dict()
    ctx.runtime_state = updated_rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)


async def _persist_week_order_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    cooldown_kind_code: int,
    result: WeekOrderRunResult,
) -> None:
    """持久化写入冷却到期时间与休眠类型，并同步更新当前及 legacy runtime_state。"""
    patch: dict[str, int] = {
        WEEK_ORDER_COOLDOWN_KEY: int(next_due_at_ms),
        WEEK_ORDER_COOLDOWN_KIND_KEY: int(cooldown_kind_code),
    }
    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(module_id, patch)

    updated_rt = dict(ctx.runtime_state)
    merged_cds = dict(updated_rt.get("cooldowns") or {})
    merged_cds[f"{module_id}:{WEEK_ORDER_COOLDOWN_KEY}"] = int(next_due_at_ms)
    merged_cds[f"{module_id}:{WEEK_ORDER_COOLDOWN_KIND_KEY}"] = int(cooldown_kind_code)
    updated_rt["cooldowns"] = merged_cds

    raw_mod_cds = dict(updated_rt.get("moduleCooldowns") or {})
    mod_entry = dict(raw_mod_cds.get(module_id) or {})
    mod_entry[WEEK_ORDER_COOLDOWN_KEY] = int(next_due_at_ms)
    mod_entry[WEEK_ORDER_COOLDOWN_KIND_KEY] = int(cooldown_kind_code)
    raw_mod_cds[module_id] = mod_entry
    updated_rt["moduleCooldowns"] = raw_mod_cds

    updated_rt[WEEK_ORDER_RUNTIME_SNAPSHOT_KEY] = result.to_snapshot_dict()
    ctx.runtime_state = updated_rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)


def _submit_settle_s(ctx: TaskExecutionContext) -> float:
    wait_s = _settle_s(ctx)
    return max(0.8, wait_s) if wait_s > 0.0 else wait_s


def _dismiss_week_order_congrats_if_needed(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    label_prefix: str,
) -> tuple[bool, CapturedFrame]:
    """若当前帧为「恭喜获得」或脱离主面板遮罩态，经安全空白位消解并返回稳定帧。"""
    if is_congrats_modal(
        ctx,
        frame,
        title_roi_name="week_order_congrats_title",
        hint_roi_name="week_order_congrats_hint",
    ):
        return dismiss_congrats_modal_if_present(
            ctx,
            frame,
            return_anchor_name="red_back_btn",
            label_prefix=label_prefix,
            title_roi_name="week_order_congrats_title",
            hint_roi_name="week_order_congrats_hint",
        )
    snap = observe_week_order_panel(ctx, frame)
    if snap.is_panel or _is_clean_hud(ctx, frame):
        return False, frame
    return dismiss_congrats_modal_if_present(
        ctx,
        frame,
        return_anchor_name="red_back_btn",
        label_prefix=label_prefix,
        title_roi_name="week_order_congrats_title",
        hint_roi_name="week_order_congrats_hint",
    )


def _build_progress_event(
    *,
    submitted_count: int,
    grand_prize_claimed_now: bool,
    orders_done: int | None,
    orders_total: int | None,
) -> TaskEventContribution | None:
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


class ActivityWeekOrderDeliverTask(BaseAutonomousTask):
    """不差钱商人全绿连续交单、缺料写表与 32/32 领奖一等自治任务单元（#314）。"""

    descriptor = TaskDescriptor(
        task_id=WEEK_ORDER_TASK_ID,
        display_name="不差钱商人",
        group_display_name="不差钱商人",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=40,
        finish_scope=FinishScope.CYCLE,
        demand_source="weekOrder",
        establishes_reservation=False,
        is_demand_enabled=is_week_order_enabled,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("world", "weekOrder", "enabled"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=("world.weekOrder.enabled",),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=False,
                description="软依赖工厂库存快照（用于缺料净缺口转总需量口径，关闭/单跑不阻塞）",
            ),
        ),
    )

    def __init__(self, *, module_id: str = WEEK_ORDER_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_week_order_enabled(view.desired_config):
            return TaskEligibility.disabled("网页配置开关未开启")

        next_due_ms, kind_code = read_week_order_stored_cooldown(
            view.runtime_state,
            module_id=self._module_id,
            module_cooldowns=view.get_module_cooldowns(self._module_id),
        )
        if next_due_ms is not None and view.now_ms < next_due_ms:
            if kind_code == WEEK_ORDER_COOLDOWN_KIND_INACTIVE:
                reason = "当前不在不差钱商人活动期，6 小时休眠冷却中"
            elif kind_code == WEEK_ORDER_COOLDOWN_KIND_COMPLETED:
                reason = "本轮不差钱商人已完成 32/32 并领完中心大奖，长休眠冷却中"
            else:
                reason = "不差钱商人冷却中"
            return TaskEligibility.waiting_schedule(
                next_due_ms,
                reason=reason,
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        ports = getattr(ctx, "ports", None)
        if ports is None:
            return EntryVerificationResult.failed(
                "ports_unavailable",
                target_name="不差钱商人",
            )

        wait_s = _settle_s(ctx)
        scroll_settle_s = max(0.6, wait_s) if wait_s > 0.0 else wait_s

        frame = capture_frame(ctx)
        direct_snap = observe_week_order_panel(ctx, frame)
        if direct_snap.is_panel:
            return EntryVerificationResult.ok(
                target_name="不差钱商人",
                matched_anchors=("week_order_panel",),
                ocr_summary=f"{direct_snap.title_text} {direct_snap.progress_text}".strip(),
                frame_id=frame.frame_id,
                panel_session={
                    "panel_frame": frame,
                    "panel_snap": direct_snap,
                    "event_inactive": False,
                    "scrolled_steps": 0,
                },
            )

        entry_verifier = getattr(ports.vision, "verify_activity_week_order_entry", None)
        scroll_verifier = getattr(ports.vision, "verify_world_right_col_scroll", None)
        diag_getter = getattr(
            ports.vision, "get_last_week_order_entry_diagnostics", None
        )
        clicker = getattr(ports.input_driver, "click_with_context_proof", None)
        dragger = getattr(ports.input_driver, "drag_with_context_proof", None)

        if (
            not callable(entry_verifier)
            or not callable(scroll_verifier)
            or not callable(dragger)
        ):
            return EntryVerificationResult.failed(
                "右侧活动栏入口验真或滚动能力缺失，无法确认活动状态",
                target_name="不差钱商人",
                frame_id=frame.frame_id,
            )

        def _read_entry_diag_reason() -> str:
            if not callable(diag_getter):
                return ""
            diag = diag_getter()
            if isinstance(diag, Mapping):
                return str(diag.get("reason") or "").strip()
            return ""

        def _open_verified_entry(
            entry_proof: Any,
            *,
            label_suffix: str,
            cur_scrolled_steps: int,
        ) -> EntryVerificationResult:
            if not callable(clicker):
                return EntryVerificationResult.failed(
                    "context_proof_clicker_unavailable",
                    target_name="不差钱商人",
                    frame_id=frame.frame_id,
                )
            clicker(
                entry_proof,
                label=f"activity.weekOrder:open_entry_{label_suffix}",
            )
            if scroll_settle_s > 0.0:
                ports.clock.sleep_interruptible(scroll_settle_s)
            post_frame = capture_frame(ctx)
            panel_snap = observe_week_order_panel(ctx, post_frame)
            if not panel_snap.is_panel and scroll_settle_s > 0.0:
                ports.clock.sleep_interruptible(0.4)
                post_frame = capture_frame(ctx)
                panel_snap = observe_week_order_panel(ctx, post_frame)
            if panel_snap.is_panel:
                return EntryVerificationResult.ok(
                    target_name="不差钱商人",
                    matched_anchors=("activity_week_order_entry",),
                    ocr_summary=f"{panel_snap.title_text} {panel_snap.progress_text}".strip(),
                    frame_id=post_frame.frame_id,
                    panel_session={
                        "panel_frame": post_frame,
                        "panel_snap": panel_snap,
                        "event_inactive": False,
                        "scrolled_steps": cur_scrolled_steps,
                    },
                )
            return EntryVerificationResult.failed(
                "点击「不差钱商人」入口后未能正交验真面板",
                target_name="不差钱商人",
                frame_id=post_frame.frame_id,
            )

        # 首帧准入校验：必须处于干净 HUD 或有效右侧活动栏上下文，严禁在弹窗/异常界面下误判非活动期
        prefetched_scroll_proof: Any = None
        if not _is_clean_hud(ctx, frame):
            prefetched_scroll_proof = scroll_verifier(
                frame.frame_bgr,
                start_y=_RIGHT_COL_SCROLL_START_Y,
                end_y=_RIGHT_COL_SCROLL_END_Y,
                frame_id=frame.frame_id or "week_order_preflight_scroll",
            )
            if prefetched_scroll_proof is None:
                return EntryVerificationResult.failed(
                    "当前非干净主界面且右侧活动栏滚动验真失败，禁止误判非活动期",
                    target_name="不差钱商人",
                    frame_id=frame.frame_id,
                )

        prev_bgr: Any = None
        scrolled_steps = 0
        confirmed_bottom = False
        completed_all_scrolls = False

        for scroll_step in range(MAX_RIGHT_COL_SCROLLS + 1):
            raise_if_interrupted(ctx)
            entry_proof = entry_verifier(
                frame.frame_bgr,
                frame_id=frame.frame_id or f"week_order_entry_{scroll_step}",
            )
            if entry_proof is not None:
                return _open_verified_entry(
                    entry_proof,
                    label_suffix=str(scroll_step + 1),
                    cur_scrolled_steps=scrolled_steps,
                )

            diag_reason = _read_entry_diag_reason()
            if diag_reason in _ENTRY_DIAG_HARD_FAIL_REASONS:
                return EntryVerificationResult.failed(
                    f"右侧活动栏入口验真前置门禁失败（{diag_reason}）",
                    target_name="不差钱商人",
                    frame_id=frame.frame_id,
                )

            # 图标已命中但中心恰好落在 trial_sweep_diamond_btn (y∈[595,705]) 禁区带 -> 小步微滑移出后复检
            if diag_reason == "zone_rejected":
                prefetched_scroll_proof = None
                for nudge_idx, (ny_start, ny_end) in enumerate(
                    (
                        (_RIGHT_COL_NUDGE_START_Y, _RIGHT_COL_NUDGE_END_Y),
                        (_RIGHT_COL_NUDGE_END_Y, _RIGHT_COL_NUDGE_START_Y),
                    )
                ):
                    nudge_proof = scroll_verifier(
                        frame.frame_bgr,
                        start_y=ny_start,
                        end_y=ny_end,
                        frame_id=frame.frame_id
                        or f"week_order_nudge_{scroll_step}_{nudge_idx}",
                    )
                    if nudge_proof is None:
                        return EntryVerificationResult.failed(
                            "禁区带微滑时右侧活动栏滚动验真失败",
                            target_name="不差钱商人",
                            frame_id=frame.frame_id,
                        )
                    before_nudge_bgr = frame.frame_bgr
                    dragger(
                        nudge_proof,
                        duration_s=_RIGHT_COL_SCROLL_DURATION_S,
                        max_bend_px=_RIGHT_COL_SCROLL_MAX_BEND_PX,
                        label=f"activity.weekOrder:nudge_right_col_{scroll_step + 1}_{nudge_idx + 1}",
                    )
                    scrolled_steps += 1
                    if scroll_settle_s > 0.0:
                        ports.clock.sleep_interruptible(scroll_settle_s)
                    frame = capture_frame(ctx)
                    nudge_entry_proof = entry_verifier(
                        frame.frame_bgr,
                        frame_id=frame.frame_id
                        or f"week_order_entry_nudge_{scroll_step}_{nudge_idx}",
                    )
                    if nudge_entry_proof is not None:
                        return _open_verified_entry(
                            nudge_entry_proof,
                            label_suffix=f"nudge_{scroll_step + 1}_{nudge_idx + 1}",
                            cur_scrolled_steps=scrolled_steps,
                        )
                    nudge_reason = _read_entry_diag_reason()
                    if nudge_reason in _ENTRY_DIAG_HARD_FAIL_REASONS:
                        return EntryVerificationResult.failed(
                            f"微滑后右侧活动栏入口验真前置门禁失败（{nudge_reason}）",
                            target_name="不差钱商人",
                            frame_id=frame.frame_id,
                        )
                    # 若首次向上微滑已经移动了列表（非触底顶死）或不再是 zone_rejected，结束微滑复检
                    if (
                        nudge_reason != "zone_rejected"
                        or _right_col_mad(before_nudge_bgr, frame.frame_bgr)
                        >= _RIGHT_COL_BOTTOM_MAD_THRESHOLD
                    ):
                        break

            # 在判定触底或执行下一步滚动前，再次验明当前帧仍处于有效主界面/右侧栏上下文
            scroll_proof = prefetched_scroll_proof
            prefetched_scroll_proof = None
            if scroll_proof is None:
                scroll_proof = scroll_verifier(
                    frame.frame_bgr,
                    start_y=_RIGHT_COL_SCROLL_START_Y,
                    end_y=_RIGHT_COL_SCROLL_END_Y,
                    frame_id=frame.frame_id or f"week_order_scroll_{scroll_step}",
                )
            if scroll_proof is None:
                return EntryVerificationResult.failed(
                    "右侧活动栏滚动上下文验真失败（当前非干净主界面或存在阻挡弹窗）",
                    target_name="不差钱商人",
                    frame_id=frame.frame_id,
                )

            if prev_bgr is not None:
                mad = _right_col_mad(prev_bgr, frame.frame_bgr)
                if mad < _RIGHT_COL_BOTTOM_MAD_THRESHOLD:
                    confirmed_bottom = True
                    break

            if scroll_step >= MAX_RIGHT_COL_SCROLLS:
                completed_all_scrolls = True
                break

            prev_bgr = frame.frame_bgr
            dragger(
                scroll_proof,
                duration_s=_RIGHT_COL_SCROLL_DURATION_S,
                max_bend_px=_RIGHT_COL_SCROLL_MAX_BEND_PX,
                label=f"activity.weekOrder:scroll_right_col_{scroll_step + 1}",
            )
            scrolled_steps += 1
            if scroll_settle_s > 0.0:
                ports.clock.sleep_interruptible(scroll_settle_s)
            frame = capture_frame(ctx)

        if not (confirmed_bottom or completed_all_scrolls):
            return EntryVerificationResult.failed(
                "右侧活动栏未能完成完整触底验真，禁止归类为非活动期",
                target_name="不差钱商人",
                frame_id=frame.frame_id,
            )

        # 已确认处于干净主界面且完整上滑触底未找到入口 -> 判定当前不在活动期：
        # 按实际 scrolled_steps 完整回滑还原右侧栏（触顶时提前终止），再由 execute 落盘 6 小时休眠且零降级
        if scrolled_steps > 0:
            restore_swipes = scrolled_steps
            cur_restore_frame = frame
            for r_idx in range(restore_swipes):
                raise_if_interrupted(ctx)
                down_proof = scroll_verifier(
                    cur_restore_frame.frame_bgr,
                    start_y=_RIGHT_COL_SCROLL_END_Y,
                    end_y=_RIGHT_COL_SCROLL_START_Y,
                    frame_id=cur_restore_frame.frame_id or f"week_order_restore_{r_idx}",
                )
                if down_proof is None:
                    break
                dragger(
                    down_proof,
                    duration_s=_RIGHT_COL_SCROLL_DURATION_S,
                    max_bend_px=_RIGHT_COL_SCROLL_MAX_BEND_PX,
                    label=f"activity.weekOrder:restore_right_col_{r_idx + 1}",
                )
                if scroll_settle_s > 0.0:
                    ports.clock.sleep_interruptible(scroll_settle_s)
                if r_idx + 1 < restore_swipes:
                    next_restore_frame = capture_frame(ctx)
                    if (
                        _right_col_mad(
                            cur_restore_frame.frame_bgr,
                            next_restore_frame.frame_bgr,
                        )
                        < _RIGHT_COL_BOTTOM_MAD_THRESHOLD
                    ):
                        break
                    cur_restore_frame = next_restore_frame

        return EntryVerificationResult.ok(
            target_name="不差钱商人(未开放)",
            ocr_summary="not_in_activity_period",
            frame_id=frame.frame_id,
            panel_session={
                "event_inactive": True,
                "scrolled_steps": scrolled_steps,
            },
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
        task_id = self.descriptor.task_id
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}

        # 分支 0：基地右侧栏查无入口 -> 当前不在活动期，清空需求表并持久化 6 小时休眠（零降级）
        if bool(ps.get("event_inactive")):
            now_ms = live_now_ms(ctx)
            wake_at_ms = now_ms + WEEK_ORDER_INACTIVE_SLEEP_MS
            clear_consumer_demands(ctx, task_id)
            inactive_res = WeekOrderRunResult(
                enabled=True,
                verified=True,
                event_open=False,
                cooldown_kind="inactive",
                next_due_at_ms=wake_at_ms,
                skipped_reason="当前不在不差钱商人活动期，6 小时后复检",
            )
            ctx.set_module_output(self._module_id, inactive_res)
            await _persist_week_order_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=wake_at_ms,
                cooldown_kind_code=WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
                result=inactive_res,
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms,
                persistent=True,
                wait_summary="当前不在「不差钱商人」活动期，6 小时后复检",
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="week_order_event_inactive",
            )

        wait_s = _settle_s(ctx)
        submit_wait_s = _submit_settle_s(ctx)

        current_frame: CapturedFrame = (
            ps["panel_frame"]
            if isinstance(ps.get("panel_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        snap: WeekOrderPanelSnapshot = (
            ps["panel_snap"]
            if isinstance(ps.get("panel_snap"), WeekOrderPanelSnapshot)
            else observe_week_order_panel(ctx, current_frame)
        )
        if not snap.is_panel:
            err_res = WeekOrderRunResult(
                enabled=True,
                verified=False,
                event_open=True,
                error_reason="未检测到「不差钱商人」主面板",
            )
            ctx.set_module_output(self._module_id, err_res)
            return TaskExecutionDraft.degraded(reason="未检测到「不差钱商人」主面板")

        # 进场后自动勾选「跳过动画」以加快连续交单收敛
        if not snap.skip_animation_checked:
            safe_click(
                ctx,
                WEEK_ORDER_SKIP_ANIM_PT[0],
                WEEK_ORDER_SKIP_ANIM_PT[1],
                label="task:weekOrder:enable_skip_anim",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )
            current_frame = capture_frame(ctx)
            snap = observe_week_order_panel(ctx, current_frame)
            if not snap.is_panel:
                err_res = WeekOrderRunResult(
                    enabled=True,
                    verified=False,
                    event_open=True,
                    error_reason="勾选「跳过动画」后丢失「不差钱商人」主面板",
                )
                ctx.set_module_output(self._module_id, err_res)
                return TaskExecutionDraft.degraded(
                    reason="勾选「跳过动画」后丢失「不差钱商人」主面板"
                )

        submitted_count = 0
        grand_prize_claimed_now = False
        action_evidences: list[ActionEvidence] = []
        no_change_retries = 0
        last_remaining_seconds: int | None = snap.remaining_seconds
        last_remaining_text: str = snap.remaining_text

        def _handle_shortage_modal(
            modal_frame: CapturedFrame,
            cur_snap: WeekOrderPanelSnapshot,
        ) -> TaskExecutionDraft:
            deficits, invalid_rows = read_shortage_modal_deficits(
                ctx,
                modal_frame,
                roi_name="week_order_shortage",
                save_crop_tag="week_order_shortage_unknown",
            )
            if not close_shortage_modal_verified(
                ctx,
                modal_frame,
                label="task:weekOrder:close_shortage_modal",
            ):
                dismiss_shortage_modal_if_present(
                    ctx,
                    modal_frame,
                    label="task:weekOrder:close_shortage_modal_fallback",
                )

            if not deficits:
                save_unknown_item_crop_best_effort(
                    modal_frame.frame_bgr,
                    SHORTAGE_LIST_ROI,
                    tag="week_order_shortage_empty",
                )
                reason = (
                    f"「所需产品不足」弹窗 179 词典解析失败（invalid={invalid_rows}）"
                    if invalid_rows
                    else "「所需产品不足」弹窗未解析出任何有效缺口物品"
                )
                err_res = WeekOrderRunResult(
                    enabled=True,
                    verified=True,
                    event_open=True,
                    orders_done=cur_snap.orders_done,
                    orders_total=cur_snap.orders_total,
                    remaining_seconds=last_remaining_seconds,
                    remaining_text=last_remaining_text,
                    submitted_count=submitted_count,
                    grand_prize_claimed=cur_snap.grand_prize_claimed,
                    grand_prize_claimed_now=grand_prize_claimed_now,
                    skip_animation_checked=cur_snap.skip_animation_checked,
                    error_reason=reason,
                )
                ctx.set_module_output(self._module_id, err_res)
                _save_runtime_snapshot(ctx, err_res)
                return TaskExecutionDraft.degraded(
                    reason=reason,
                    claimed_made_progress=bool(action_evidences),
                    action_evidences=tuple(action_evidences),
                    event=_build_progress_event(
                        submitted_count=submitted_count,
                        grand_prize_claimed_now=grand_prize_claimed_now,
                        orders_done=cur_snap.orders_done,
                        orders_total=cur_snap.orders_total,
                    ),
                )

            table_demands = build_modal_table_demands(ctx, deficits)
            set_consumer_demands(
                ctx,
                task_id,
                table_demands,
                demand_source="weekOrder",
                module_id=self._module_id,
            )
            waiting_draft = build_demand_recheck_waiting_draft(
                ctx,
                subject_prefix="不差钱商人",
                yielded=False,
                wrote_demand_table=True,
                wait_summary_template="不差钱商人缺料已登记模块需求表，约 {cooldown_min} 分钟后重检",
                claimed_made_progress=bool(action_evidences),
                action_evidences=tuple(action_evidences),
                event=_build_progress_event(
                    submitted_count=submitted_count,
                    grand_prize_claimed_now=grand_prize_claimed_now,
                    orders_done=cur_snap.orders_done,
                    orders_total=cur_snap.orders_total,
                ),
            )
            res = WeekOrderRunResult(
                enabled=True,
                verified=True,
                event_open=True,
                orders_done=cur_snap.orders_done,
                orders_total=cur_snap.orders_total,
                remaining_seconds=last_remaining_seconds,
                remaining_text=last_remaining_text,
                submitted_count=submitted_count,
                grand_prize_claimed=cur_snap.grand_prize_claimed,
                grand_prize_claimed_now=grand_prize_claimed_now,
                skip_animation_checked=cur_snap.skip_animation_checked,
                missing_deficits=dict(deficits),
                table_demands=dict(table_demands),
                cooldown_kind="recheck",
                next_due_at_ms=waiting_draft.wake_at_ms,
                skipped_reason=waiting_draft.wait_summary,
            )
            ctx.set_module_output(self._module_id, res)
            _save_runtime_snapshot(ctx, res)
            return waiting_draft

        for _loop_idx in range(MAX_WEEK_ORDER_LOOP_ITERATIONS):
            raise_if_interrupted(ctx)
            if snap.remaining_seconds is not None:
                last_remaining_seconds = snap.remaining_seconds
            if snap.remaining_text:
                last_remaining_text = snap.remaining_text

            # --------------------------------------------------------------
            # 分支 1：外圈订单已全部完成（如 32/32）-> 领取中心大奖 + 持久化长休眠
            # --------------------------------------------------------------
            if snap.is_all_orders_done:
                if not snap.grand_prize_claimed:
                    for claim_attempt in range(2):
                        raise_if_interrupted(ctx)
                        safe_click(
                            ctx,
                            WEEK_ORDER_GRAND_PRIZE_PT[0],
                            WEEK_ORDER_GRAND_PRIZE_PT[1],
                            label=(
                                "task:weekOrder:claim_grand_prize"
                                if claim_attempt == 0
                                else "task:weekOrder:claim_grand_prize_retry"
                            ),
                            safe_radius_px=8.0,
                            settle_s=submit_wait_s,
                        )
                        after_gp_frame = capture_frame(ctx)
                        dismissed, settled_frame = _dismiss_week_order_congrats_if_needed(
                            ctx,
                            after_gp_frame,
                            label_prefix=f"task:weekOrder:dismiss_grand_prize_congrats_{claim_attempt + 1}",
                        )
                        after_gp_snap = observe_week_order_panel(ctx, settled_frame)
                        if after_gp_snap.is_panel:
                            current_frame = settled_frame
                            snap = after_gp_snap
                            if snap.remaining_seconds is not None:
                                last_remaining_seconds = snap.remaining_seconds
                            if snap.remaining_text:
                                last_remaining_text = snap.remaining_text
                            if snap.grand_prize_claimed:
                                grand_prize_claimed_now = True
                                action_evidences.append(
                                    ActionEvidence(
                                        kind="week_order_grand_prize_claimed",
                                        summary=(
                                            f"不差钱商人领取中心大奖"
                                            f"（{snap.orders_done}/{snap.orders_total}）"
                                        ),
                                        before="unclaimed",
                                        after="claimed",
                                        delta=1,
                                        verified=True,
                                        frame_id=settled_frame.frame_id,
                                    )
                                )
                                break
                            if dismissed:
                                continue

                if not snap.grand_prize_claimed:
                    reason = "外圈订单已完成但点击中心大奖后未能验真已领取状态"
                    err_res = WeekOrderRunResult(
                        enabled=True,
                        verified=True,
                        event_open=True,
                        orders_done=snap.orders_done,
                        orders_total=snap.orders_total,
                        remaining_seconds=last_remaining_seconds,
                        remaining_text=last_remaining_text,
                        submitted_count=submitted_count,
                        grand_prize_claimed=False,
                        grand_prize_claimable=True,
                        skip_animation_checked=snap.skip_animation_checked,
                        error_reason=reason,
                    )
                    ctx.set_module_output(self._module_id, err_res)
                    _save_runtime_snapshot(ctx, err_res)
                    return TaskExecutionDraft.degraded(
                        reason=reason,
                        claimed_made_progress=bool(action_evidences),
                        action_evidences=tuple(action_evidences),
                        event=_build_progress_event(
                            submitted_count=submitted_count,
                            grand_prize_claimed_now=grand_prize_claimed_now,
                            orders_done=snap.orders_done,
                            orders_total=snap.orders_total,
                        ),
                    )

                # 外圈 + 中心大奖均已确认完成：清需求表 + 持久化长休眠
                clear_consumer_demands(ctx, task_id)
                now_ms = live_now_ms(ctx)
                if last_remaining_seconds is not None and last_remaining_seconds > 0:
                    wake_at_ms = (
                        now_ms
                        + int(last_remaining_seconds) * 1000
                        + WEEK_ORDER_COMPLETED_BUFFER_MS
                    )
                    wait_summary = (
                        f"不差钱商人本轮已完成（{snap.orders_done}/{snap.orders_total}），"
                        "中心大奖已领取，休眠至本轮活动结束"
                    )
                else:
                    wake_at_ms = now_ms + WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS
                    wait_summary = (
                        f"不差钱商人本轮已完成（{snap.orders_done}/{snap.orders_total}），"
                        "中心大奖已领取，休眠 12 小时兜底复检"
                    )

                done_res = WeekOrderRunResult(
                    enabled=True,
                    verified=True,
                    event_open=True,
                    orders_done=snap.orders_done,
                    orders_total=snap.orders_total,
                    remaining_seconds=last_remaining_seconds,
                    remaining_text=last_remaining_text,
                    submitted_count=submitted_count,
                    grand_prize_claimed=True,
                    grand_prize_claimed_now=grand_prize_claimed_now,
                    grand_prize_claimable=False,
                    skip_animation_checked=snap.skip_animation_checked,
                    cooldown_kind="completed",
                    next_due_at_ms=wake_at_ms,
                    skipped_reason=wait_summary,
                )
                ctx.set_module_output(self._module_id, done_res)
                await _persist_week_order_cooldown(
                    ctx,
                    module_id=self._module_id,
                    next_due_at_ms=wake_at_ms,
                    cooldown_kind_code=WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
                    result=done_res,
                )
                return TaskExecutionDraft.waiting_schedule(
                    wake_at_ms,
                    persistent=True,
                    wait_summary=wait_summary,
                    claimed_made_progress=bool(action_evidences),
                    action_evidences=tuple(action_evidences),
                    verified_noop=(not action_evidences),
                    verified_noop_reason=(
                        "week_order_all_completed" if not action_evidences else ""
                    ),
                    event=_build_progress_event(
                        submitted_count=submitted_count,
                        grand_prize_claimed_now=grand_prize_claimed_now,
                        orders_done=snap.orders_done,
                        orders_total=snap.orders_total,
                    ),
                )

            # --------------------------------------------------------------
            # 分支 2：全绿可交订单（无缺料槽位）
            # --------------------------------------------------------------
            if snap.all_slots_sufficient and not snap.missing_slot_indices:
                # 策略 A 严格高优按表礼让：存在任何严格高于 weekOrder 优先级的活跃需求行则保守不交
                higher_sources = find_higher_priority_active_demand_sources(
                    ctx,
                    demand_source="weekOrder",
                    source_id=task_id,
                )
                if higher_sources:
                    clear_consumer_demands(ctx, task_id)
                    waiting_draft = build_demand_recheck_waiting_draft(
                        ctx,
                        subject_prefix="不差钱商人",
                        yielded=True,
                        wrote_demand_table=False,
                        claimed_made_progress=bool(action_evidences),
                        action_evidences=tuple(action_evidences),
                        event=_build_progress_event(
                            submitted_count=submitted_count,
                            grand_prize_claimed_now=grand_prize_claimed_now,
                            orders_done=snap.orders_done,
                            orders_total=snap.orders_total,
                        ),
                    )
                    yield_res = WeekOrderRunResult(
                        enabled=True,
                        verified=True,
                        event_open=True,
                        orders_done=snap.orders_done,
                        orders_total=snap.orders_total,
                        remaining_seconds=last_remaining_seconds,
                        remaining_text=last_remaining_text,
                        submitted_count=submitted_count,
                        grand_prize_claimed=snap.grand_prize_claimed,
                        grand_prize_claimed_now=grand_prize_claimed_now,
                        skip_animation_checked=snap.skip_animation_checked,
                        yielded_to_higher_priority=True,
                        yielding_sources=higher_sources,
                        cooldown_kind="recheck",
                        next_due_at_ms=waiting_draft.wake_at_ms,
                        skipped_reason=waiting_draft.wait_summary,
                    )
                    ctx.set_module_output(self._module_id, yield_res)
                    _save_runtime_snapshot(ctx, yield_res)
                    return waiting_draft

                if submitted_count >= MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT:
                    break

                prev_done = snap.orders_done
                prev_total = snap.orders_total or WEEK_ORDER_TOTAL_ORDERS_DEFAULT
                safe_click(
                    ctx,
                    WEEK_ORDER_SUBMIT_BTN_PT[0],
                    WEEK_ORDER_SUBMIT_BTN_PT[1],
                    label=f"task:weekOrder:submit_{submitted_count + 1}",
                    safe_radius_px=6.0,
                    settle_s=submit_wait_s,
                )
                after_click = capture_frame(ctx)

                # 防状态竞态：若意外弹出通用「所需产品不足」弹窗，无缝转入缺料解析分支
                if is_shortage_modal_open(ctx, after_click):
                    return _handle_shortage_modal(after_click, snap)

                _dismissed, settled = _dismiss_week_order_congrats_if_needed(
                    ctx,
                    after_click,
                    label_prefix=f"task:weekOrder:dismiss_congrats_{submitted_count + 1}",
                )
                if is_shortage_modal_open(ctx, settled):
                    return _handle_shortage_modal(settled, snap)

                new_snap = observe_week_order_panel(ctx, settled)
                # 兼容短动画延迟弹出「恭喜获得」：若首拍回到主面板但进度尚未刷新且存在实机等待预算，二次复拍一次
                if (
                    new_snap.is_panel
                    and prev_done is not None
                    and new_snap.orders_done == prev_done
                    and submit_wait_s > 0.0
                    and ctx.ports is not None
                ):
                    ctx.ports.clock.sleep_interruptible(0.6)
                    retry_frame = capture_frame(ctx)
                    if is_shortage_modal_open(ctx, retry_frame):
                        return _handle_shortage_modal(retry_frame, snap)
                    _d2, settled = _dismiss_week_order_congrats_if_needed(
                        ctx,
                        retry_frame,
                        label_prefix=f"task:weekOrder:dismiss_congrats_late_{submitted_count + 1}",
                    )
                    new_snap = observe_week_order_panel(ctx, settled)

                if not new_snap.is_panel:
                    reason = "点击「全部交货」后未能返回「不差钱商人」主面板"
                    err_res = WeekOrderRunResult(
                        enabled=True,
                        verified=False,
                        event_open=True,
                        orders_done=prev_done,
                        orders_total=prev_total,
                        remaining_seconds=last_remaining_seconds,
                        remaining_text=last_remaining_text,
                        submitted_count=submitted_count,
                        error_reason=reason,
                    )
                    ctx.set_module_output(self._module_id, err_res)
                    _save_runtime_snapshot(ctx, err_res)
                    return TaskExecutionDraft.degraded(
                        reason=reason,
                        claimed_made_progress=bool(action_evidences),
                        action_evidences=tuple(action_evidences),
                        event=_build_progress_event(
                            submitted_count=submitted_count,
                            grand_prize_claimed_now=grand_prize_claimed_now,
                            orders_done=prev_done,
                            orders_total=prev_total,
                        ),
                    )

                progress_advanced = (
                    prev_done is not None
                    and new_snap.orders_done is not None
                    and new_snap.orders_done > prev_done
                )
                if progress_advanced:
                    assert prev_done is not None and new_snap.orders_done is not None
                    delta = int(new_snap.orders_done - prev_done)
                    submitted_count += delta
                    no_change_retries = 0
                    clear_consumer_demands(ctx, task_id)
                    action_evidences.append(
                        ActionEvidence(
                            kind="week_order_submitted",
                            summary=(
                                f"不差钱商人交付订单"
                                f"（{prev_done} -> {new_snap.orders_done}/"
                                f"{new_snap.orders_total or prev_total}）"
                            ),
                            before=prev_done,
                            after=new_snap.orders_done,
                            delta=delta,
                            verified=True,
                            frame_id=settled.frame_id,
                        )
                    )
                    current_frame = settled
                    snap = new_snap

                    if _should_preempt(ctx):
                        preempt_res = WeekOrderRunResult(
                            enabled=True,
                            verified=True,
                            event_open=True,
                            orders_done=snap.orders_done,
                            orders_total=snap.orders_total,
                            remaining_seconds=last_remaining_seconds,
                            remaining_text=last_remaining_text,
                            submitted_count=submitted_count,
                            grand_prize_claimed=snap.grand_prize_claimed,
                            grand_prize_claimed_now=grand_prize_claimed_now,
                            skip_animation_checked=snap.skip_animation_checked,
                            preempted=True,
                            skipped_reason="preempted",
                        )
                        ctx.set_module_output(self._module_id, preempt_res)
                        _save_runtime_snapshot(ctx, preempt_res)
                        return TaskExecutionDraft.preempted(
                            claimed_made_progress=bool(action_evidences),
                            action_evidences=tuple(action_evidences),
                            event=_build_progress_event(
                                submitted_count=submitted_count,
                                grand_prize_claimed_now=grand_prize_claimed_now,
                                orders_done=snap.orders_done,
                                orders_total=snap.orders_total,
                            ),
                        )
                    continue

                # 进度未递增且未弹缺货弹窗 -> 保守重试最多 1 次，仍无进展则降级留证防死循环
                if no_change_retries < 1:
                    no_change_retries += 1
                    current_frame = settled
                    snap = new_snap
                    continue

                reason = "点击「全部交货」后进度未递增且未弹出「所需产品不足」弹窗"
                err_res = WeekOrderRunResult(
                    enabled=True,
                    verified=True,
                    event_open=True,
                    orders_done=new_snap.orders_done,
                    orders_total=new_snap.orders_total,
                    remaining_seconds=last_remaining_seconds,
                    remaining_text=last_remaining_text,
                    submitted_count=submitted_count,
                    grand_prize_claimed=new_snap.grand_prize_claimed,
                    grand_prize_claimed_now=grand_prize_claimed_now,
                    skip_animation_checked=new_snap.skip_animation_checked,
                    error_reason=reason,
                )
                ctx.set_module_output(self._module_id, err_res)
                _save_runtime_snapshot(ctx, err_res)
                return TaskExecutionDraft.degraded(
                    reason=reason,
                    claimed_made_progress=bool(action_evidences),
                    action_evidences=tuple(action_evidences),
                    event=_build_progress_event(
                        submitted_count=submitted_count,
                        grand_prize_claimed_now=grand_prize_claimed_now,
                        orders_done=new_snap.orders_done,
                        orders_total=new_snap.orders_total,
                    ),
                )

            # --------------------------------------------------------------
            # 分支 3：缺料订单 -> 零消耗点击「全部交货」唤起通用缺货弹窗解析写表
            # （遵守 CODING_STANDARDS 规则 1：首帧未打开须过渡态复拍并当步重试 1 次，严禁首帧未验真即降级留证）
            # --------------------------------------------------------------
            if snap.missing_slot_indices:
                prev_done = snap.orders_done
                last_modal_frame = current_frame
                recovered_to_panel = False

                for open_attempt in range(2):
                    raise_if_interrupted(ctx)
                    safe_click(
                        ctx,
                        WEEK_ORDER_SUBMIT_BTN_PT[0],
                        WEEK_ORDER_SUBMIT_BTN_PT[1],
                        label=(
                            "task:weekOrder:open_shortage_modal"
                            if open_attempt == 0
                            else "task:weekOrder:open_shortage_modal_retry"
                        ),
                        safe_radius_px=6.0,
                        settle_s=submit_wait_s,
                    )
                    for probe_idx in range(2):
                        if probe_idx == 1 and submit_wait_s > 0.0 and ctx.ports is not None:
                            ctx.ports.clock.sleep_interruptible(0.5)
                        modal_frame = capture_frame(ctx)
                        last_modal_frame = modal_frame

                        if is_shortage_modal_open(ctx, modal_frame):
                            return _handle_shortage_modal(modal_frame, snap)

                        # 极低概率竞态：点击瞬间恰好够交并弹出了「恭喜获得」
                        if is_congrats_modal(
                            ctx,
                            modal_frame,
                            title_roi_name="week_order_congrats_title",
                            hint_roi_name="week_order_congrats_hint",
                        ):
                            _d, settled = _dismiss_week_order_congrats_if_needed(
                                ctx,
                                modal_frame,
                                label_prefix=(
                                    f"task:weekOrder:dismiss_unexpected_congrats_{open_attempt + 1}"
                                ),
                            )
                            re_snap = observe_week_order_panel(ctx, settled)
                            if (
                                re_snap.is_panel
                                and prev_done is not None
                                and re_snap.orders_done is not None
                                and re_snap.orders_done > prev_done
                            ):
                                delta = int(re_snap.orders_done - prev_done)
                                submitted_count += delta
                                clear_consumer_demands(ctx, task_id)
                                action_evidences.append(
                                    ActionEvidence(
                                        kind="week_order_submitted",
                                        summary=(
                                            f"不差钱商人交付订单"
                                            f"（{prev_done} -> {re_snap.orders_done}/"
                                            f"{re_snap.orders_total or WEEK_ORDER_TOTAL_ORDERS_DEFAULT}）"
                                        ),
                                        before=prev_done,
                                        after=re_snap.orders_done,
                                        delta=delta,
                                        verified=True,
                                        frame_id=settled.frame_id,
                                    )
                                )
                                current_frame = settled
                                snap = re_snap
                                recovered_to_panel = True
                                break
                            if re_snap.is_panel:
                                current_frame = settled
                                snap = re_snap
                                if (
                                    re_snap.is_all_orders_done
                                    or (
                                        re_snap.all_slots_sufficient
                                        and not re_snap.missing_slot_indices
                                    )
                                ):
                                    recovered_to_panel = True
                                    break

                        # 复拍核验：若面板已推进进度、变为全绿可交或外圈全部完成，则直接切回正常主循环流转
                        re_snap = observe_week_order_panel(ctx, modal_frame)
                        if re_snap.is_panel:
                            if (
                                prev_done is not None
                                and re_snap.orders_done is not None
                                and re_snap.orders_done > prev_done
                            ):
                                delta = int(re_snap.orders_done - prev_done)
                                submitted_count += delta
                                clear_consumer_demands(ctx, task_id)
                                action_evidences.append(
                                    ActionEvidence(
                                        kind="week_order_submitted",
                                        summary=(
                                            f"不差钱商人交付订单"
                                            f"（{prev_done} -> {re_snap.orders_done}/"
                                            f"{re_snap.orders_total or WEEK_ORDER_TOTAL_ORDERS_DEFAULT}）"
                                        ),
                                        before=prev_done,
                                        after=re_snap.orders_done,
                                        delta=delta,
                                        verified=True,
                                        frame_id=modal_frame.frame_id,
                                    )
                                )
                                current_frame = modal_frame
                                snap = re_snap
                                recovered_to_panel = True
                                break
                            if re_snap.is_all_orders_done or (
                                re_snap.all_slots_sufficient
                                and not re_snap.missing_slot_indices
                            ):
                                current_frame = modal_frame
                                snap = re_snap
                                recovered_to_panel = True
                                break

                    if recovered_to_panel:
                        break

                if recovered_to_panel:
                    continue

                save_unknown_item_crop_best_effort(
                    last_modal_frame.frame_bgr,
                    SHORTAGE_LIST_ROI,
                    tag="week_order_shortage_not_opened",
                )
                reason = "缺料单点击「全部交货」后未弹出「所需产品不足」弹窗"
                err_res = WeekOrderRunResult(
                    enabled=True,
                    verified=True,
                    event_open=True,
                    orders_done=snap.orders_done,
                    orders_total=snap.orders_total,
                    remaining_seconds=last_remaining_seconds,
                    remaining_text=last_remaining_text,
                    submitted_count=submitted_count,
                    grand_prize_claimed=snap.grand_prize_claimed,
                    grand_prize_claimed_now=grand_prize_claimed_now,
                    skip_animation_checked=snap.skip_animation_checked,
                    error_reason=reason,
                )
                ctx.set_module_output(self._module_id, err_res)
                _save_runtime_snapshot(ctx, err_res)
                return TaskExecutionDraft.degraded(
                    reason=reason,
                    claimed_made_progress=bool(action_evidences),
                    action_evidences=tuple(action_evidences),
                    event=_build_progress_event(
                        submitted_count=submitted_count,
                        grand_prize_claimed_now=grand_prize_claimed_now,
                        orders_done=snap.orders_done,
                        orders_total=snap.orders_total,
                    ),
                )

            # 既未达 32/32，又无有效活跃槽位 -> 面板状态异常降级留证（裁图覆盖底部 5 槽与按钮区）
            save_unknown_item_crop_best_effort(
                current_frame.frame_bgr,
                WEEK_ORDER_SLOTS_DIAGNOSTIC_ROI,
                tag="week_order_no_active_slots",
            )
            reason = "未识别到有效的「不差钱商人」订单槽位状态"
            err_res = WeekOrderRunResult(
                enabled=True,
                verified=True,
                event_open=True,
                orders_done=snap.orders_done,
                orders_total=snap.orders_total,
                remaining_seconds=last_remaining_seconds,
                remaining_text=last_remaining_text,
                submitted_count=submitted_count,
                error_reason=reason,
            )
            ctx.set_module_output(self._module_id, err_res)
            _save_runtime_snapshot(ctx, err_res)
            return TaskExecutionDraft.degraded(
                reason=reason,
                claimed_made_progress=bool(action_evidences),
                action_evidences=tuple(action_evidences),
            )

        # 达单次进场有界提交上限正常收敛
        cycle_res = WeekOrderRunResult(
            enabled=True,
            verified=True,
            event_open=True,
            orders_done=snap.orders_done,
            orders_total=snap.orders_total,
            remaining_seconds=last_remaining_seconds,
            remaining_text=last_remaining_text,
            submitted_count=submitted_count,
            grand_prize_claimed=snap.grand_prize_claimed,
            grand_prize_claimed_now=grand_prize_claimed_now,
            skip_animation_checked=snap.skip_animation_checked,
        )
        ctx.set_module_output(self._module_id, cycle_res)
        _save_runtime_snapshot(ctx, cycle_res)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=bool(action_evidences),
            action_evidences=tuple(action_evidences),
            verified_noop=(not action_evidences),
            verified_noop_reason="week_order_cycle_capped" if not action_evidences else "",
            event=_build_progress_event(
                submitted_count=submitted_count,
                grand_prize_claimed_now=grand_prize_claimed_now,
                orders_done=snap.orders_done,
                orders_total=snap.orders_total,
            ),
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        wait_s = _settle_s(ctx)
        # 自内向外幂等撤退：缺货弹窗 → 恭喜获得遮罩 → 左下红返回 RED_BACK_PT 回干净基地 HUD
        for step_idx in range(6):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            if is_shortage_modal_open(ctx, frame):
                if not close_shortage_modal_verified(
                    ctx,
                    frame,
                    label=f"task:weekOrder:withdraw_shortage_{step_idx}",
                ):
                    dismiss_shortage_modal_if_present(
                        ctx,
                        frame,
                        label=f"task:weekOrder:withdraw_shortage_fallback_{step_idx}",
                    )
                continue
            if is_congrats_modal(
                ctx,
                frame,
                title_roi_name="week_order_withdraw_congrats_title",
                hint_roi_name="week_order_withdraw_congrats_hint",
            ):
                dismiss_congrats_modal_if_present(
                    ctx,
                    frame,
                    return_anchor_name="red_back_btn",
                    label_prefix=f"task:weekOrder:withdraw_congrats_{step_idx}",
                    title_roi_name="week_order_withdraw_congrats_title",
                    hint_roi_name="week_order_withdraw_congrats_hint",
                )
                continue
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=(
                    "task:weekOrder:withdraw_back"
                    if step_idx == 0
                    else f"task:weekOrder:withdraw_back_{step_idx}"
                ),
                settle_s=wait_s,
            )


class ActivityWeekOrderModule(BaseGameplayModule):
    """不差钱商人消费履约薄宿主模块（`activity.weekOrder`）。"""

    descriptor = ModuleDescriptor(
        module_id=WEEK_ORDER_MODULE_ID,
        domain="activity",
        target_card=ACTIVITY_CARD_NAME,
        priority=40,
        demand_source="weekOrder",
        establishes_reservation=False,
        is_demand_enabled=is_week_order_enabled,
        implemented_config_paths=("world.weekOrder.enabled",),
    )
    tasks = (ActivityWeekOrderDeliverTask.descriptor,)

    def __init__(self) -> None:
        self._deliver_unit = ActivityWeekOrderDeliverTask(
            module_id=self.descriptor.module_id
        )

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._deliver_unit,)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        enabled = is_week_order_enabled(ctx.desired_config)
        result: WeekOrderRunResult | None = ctx.get_module_output(
            self.descriptor.module_id
        )
        return build_week_order_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=result,
            enabled=enabled,
            now_ms=now_ms,
        )


__all__ = [
    "ACTIVITY_CARD_NAME",
    "ActivityWeekOrderDeliverTask",
    "ActivityWeekOrderModule",
    "FACT_FACTORY_SNAPSHOT",
    "MAX_RIGHT_COL_SCROLLS",
    "MAX_WEEK_ORDER_LOOP_ITERATIONS",
    "MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT",
    "WEEK_ORDER_COMPLETED_BUFFER_MS",
    "WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS",
    "WEEK_ORDER_COOLDOWN_KEY",
    "WEEK_ORDER_COOLDOWN_KIND_COMPLETED",
    "WEEK_ORDER_COOLDOWN_KIND_INACTIVE",
    "WEEK_ORDER_COOLDOWN_KIND_KEY",
    "WEEK_ORDER_INACTIVE_SLEEP_MS",
    "WEEK_ORDER_MODULE_ID",
    "WEEK_ORDER_RUNTIME_SNAPSHOT_KEY",
    "WEEK_ORDER_TASK_ID",
    "WeekOrderRunResult",
    "is_week_order_enabled",
]
