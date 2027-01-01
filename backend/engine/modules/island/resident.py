"""居民订单玩法模块 `island.resident`（ADR-0006 / ADR-0007 / ADR-0013 / ADR-0027 / ADR-0038）。

职责：
- 暴露一等自治任务单元 `island.resident:deliver`（`demand_source="resident"`, `establishes_reservation=False`,
  `preemptible=True`, `finish_scope=FinishScope.DAILY`, `island.factory:snapshot` 软依赖支持独立单跑）；
- 四槽提交与免费刷新闭环：直接从居民订单单行分数区读取每项 `<拥有>/<需求>`，满足每项
  `owned - need >= stockThreshold`（默认 10；设为 0 时够交即提交）、未命中过滤规则且未触碰
  `ModuleDemandTable` 更高优先级禁耗品时点击绿色「满足TA」交付；任一项 `< stockThreshold`
  （含物理缺货与蓝按钮「获取物品」）、命中过滤或高优礼让时，经 `resident_free_refresh` 强上下文证明
  单次放行执行单槽免费刷新，彻底不再点击「获取物品」弹窗也不向模块需求表写入排产需求；
- 退出前 4 槽最小冷却扫描与持久化唤醒：本轮无可继续提交/刷新的槽位时，退出前逐一扫描全部 4 槽读取
  冷却倒计时，计算 `min_cooldown_ms + 10_000` 持久化写入会话冷却并返回 `WAITING_SCHEDULE`；
  若 4 槽倒计时均不可读则安全回退默认重检间隔（默认 5 分钟），不触发安全熔断；
- 开启 `orderReward` 时自动检测顶部 `? Take Away` 外卖袋亮红可领态，领奖后安全关闭「恭喜获得」；
- 自报「居民需求」原生 `CardContribution`（每槽写入实测真实 `refreshAt`，严禁伪造）。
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
    DailyExhaustionEvidence,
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
from backend.engine.modules.island._fulfillment_helpers import (
    RED_BACK_PT,
    clear_consumer_demands,
    compute_consumer_forbidden_items,
    record_consumer_stock_spent,
    resolve_demand_recheck_cooldown_ms,
)
from backend.engine.modules.island._resident_card import (
    RESIDENT_COOLDOWN_KEY,
    RESIDENT_DELIVER_TASK_ID,
    RESIDENT_MODULE_ID,
    build_resident_card,
    clear_resident_persisted_cooldown,
    is_resident_final_reward_pending,
    persist_resident_cooldown,
    read_resident_stored_next_due_ms,
    set_resident_runtime_progress_meta,
)
from backend.engine.modules.island._resident_item_learner import (
    dismiss_resident_item_popup,
    is_resident_item_popup_open,
    learn_unknown_resident_items,
)
from backend.engine.modules.island._resident_vision import (
    RESIDENT_COOLDOWN_WAKE_BUFFER_MS,
    RESIDENT_FRACTION_ROW_ROI,
    RESIDENT_HEADER_ROI,
    RESIDENT_ICON_CY,
    RESIDENT_ITEM_XS_BY_COUNT,
    RESIDENT_MILESTONE_BAG_PT,
    RESIDENT_MILESTONE_BAG_ROI,
    RESIDENT_PLAZA_TITLE_ROI,
    RESIDENT_PROGRESS_TITLE_ROI,
    RESIDENT_SHORTCUT_PT,
    RESIDENT_SLOT_COUNT_ROI,
    RESIDENT_SUBMIT_BTN_PT,
    RESIDENT_SUBMIT_BTN_ROI,
    RESIDENT_TAB_PTS,
    ResidentOrderSnapshot,
    detect_resident_cooldown_slot,
    is_milestone_bag_claimable,
    parse_resident_progress_fraction,
    read_resident_cooldown_remaining_s,
    read_resident_order_snapshot,
    resident_submit_settle_s,
)
from backend.engine.modules.island._shortage_modal import (
    dismiss_congrats_modal_if_present,
    is_shortage_modal_open,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    dismiss_shortage_modal_if_present,
    frame_mad as _frame_mad,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.engine.pipeline_types import (
    ResidentFulfillmentResult,
    ResidentOrderRecord,
)
from backend.engine.scheduling_projector import (
    DEFAULT_RESIDENT_NATIVE_DAILY_CAP,
    resolve_effective_resident_daily_cap,
)
from backend.vision.calibration import ContextProofRejectedError
from backend.vision.ports import CapturedFrame

DEFAULT_RESIDENT_DAILY_CAP = DEFAULT_RESIDENT_NATIVE_DAILY_CAP
DEFAULT_RESIDENT_STOCK_THRESHOLD = 10
MAX_RESIDENT_RESCAN_PER_TAB = 40
MAX_RESIDENT_SUBMISSIONS_PER_VISIT = 80
MAX_RESIDENT_LOOP_ITERATIONS = 160
MAX_MILESTONE_CLAIMS_PER_CHECK = 6
FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"

_FREE_REFRESHABLE_REASONS: frozenset[str] = frozenset(
    {
        "below_stock_threshold",
        "shortage",
        "blocked_material",
        "skip_crop_order",
        "skip_metal_order",
        "priority_yield",
        "unidentified_item_filter_guard",
        "unknown_item_learn_failed",
    }
)


def _dismiss_shortage_modal(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "task:resident:shortage_modal_close",
) -> bool:
    return dismiss_shortage_modal_if_present(ctx, frame, label=label)


def _resolve_resident_settings(view_or_ctx: Any) -> dict[str, Any]:
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and getattr(proj, "resident", None) is not None:
        rc = proj.resident
        configured_cap = max(0, int(rc.daily_cap))
        return {
            "enabled": bool(rc.enabled),
            "order_reward": bool(rc.order_reward),
            "daily_cap": configured_cap,
            "effective_daily_cap": resolve_effective_resident_daily_cap(configured_cap),
            "stock_threshold": max(0, int(rc.stock_threshold)),
            "blocked_materials": frozenset(rc.blocked_materials),
            "skip_crop_orders": bool(rc.skip_crop_orders),
            "skip_metal_orders": bool(rc.skip_metal_orders),
            "skip_production_required_orders": bool(rc.skip_production_required_orders),
        }
    raw = view_or_ctx.get_config_slice("island", "resident")
    if not isinstance(raw, Mapping):
        return {
            "enabled": False,
            "order_reward": True,
            "daily_cap": 0,
            "effective_daily_cap": DEFAULT_RESIDENT_DAILY_CAP,
            "stock_threshold": DEFAULT_RESIDENT_STOCK_THRESHOLD,
            "blocked_materials": frozenset(),
            "skip_crop_orders": False,
            "skip_metal_orders": False,
            "skip_production_required_orders": False,
        }
    try:
        raw_cap = max(0, int(raw.get("dailyCap", 0) or 0))
    except (TypeError, ValueError):
        raw_cap = 0
    try:
        raw_thresh = raw.get("stockThreshold", DEFAULT_RESIDENT_STOCK_THRESHOLD)
        threshold = max(
            0, int(raw_thresh if raw_thresh is not None else DEFAULT_RESIDENT_STOCK_THRESHOLD)
        )
    except (TypeError, ValueError):
        threshold = DEFAULT_RESIDENT_STOCK_THRESHOLD
    blocked_raw = raw.get("blockedMaterials") or ()
    blocked = frozenset(str(x).strip() for x in blocked_raw if str(x).strip())
    return {
        "enabled": bool(raw.get("enabled", False)),
        "order_reward": bool(raw.get("orderReward", True)),
        "daily_cap": raw_cap,
        "effective_daily_cap": resolve_effective_resident_daily_cap(raw_cap),
        "stock_threshold": threshold,
        "blocked_materials": blocked,
        "skip_crop_orders": bool(raw.get("skipCropOrders", False)),
        "skip_metal_orders": bool(raw.get("skipMetalOrders", False)),
        "skip_production_required_orders": bool(raw.get("skipProductionRequiredOrders", False)),
    }


def _match_item_filter(
    ctx: TaskExecutionContext | CycleContext,
    item_name: str,
    res_cfg: Mapping[str, Any],
) -> str:
    """检查单个已知物品是否命中居民订单过滤策略（屏蔽材料 / 跳过农作物 / 跳过金属厂）。"""
    if not item_name:
        return ""
    if item_name in res_cfg["blocked_materials"]:
        return "blocked_material"
    node = ctx.recipes.get(item_name)
    if res_cfg["skip_crop_orders"] and node is not None and node.category == "crop":
        return "skip_crop_order"
    if (
        res_cfg["skip_metal_orders"]
        and node is not None
        and node.building_official == "金属厂"
    ):
        return "skip_metal_order"
    return ""


def _read_resident_order_items(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> tuple[list[tuple[str | None, int | None, int | None, bool]], bool]:
    """兼容旧调用签名：返回 `(items, green_btn)`。"""
    snap = read_resident_order_snapshot(ctx, frame)
    return list(snap.items), snap.green_btn


def _evaluate_order_snapshot(
    ctx: TaskExecutionContext | CycleContext,
    snap: ResidentOrderSnapshot,
    res_cfg: Mapping[str, Any],
    *,
    forbidden_items: frozenset[str],
) -> tuple[bool, str, bool, dict[str, int]]:
    """纯规则评估当前居民订单快照（ADR-0038）。

    返回 `(can_submit, skip_reason, has_physical_shortage, known_item_needs)`：
    - 槽位已处于刷新冷却态 -> `refresh_cooldown`（严禁点击任何按钮）；
    - 命中过滤策略（屏蔽/农作物/金属厂）-> 触发单槽免费刷新；
    - 任一已识别物品命中高优按表礼让禁耗集 -> `priority_yield`（礼让不消耗，触发单槽免费刷新）；
    - 任一项物理缺货（红字 / `owned < need` / 蓝按钮）-> `shortage`（触发单槽免费刷新，不写需求表）；
    - 物理齐备时逐项核验 `owned - need >= stock_threshold`（默认 10；0 等价于够交即提交）；
      任一项 `< stock_threshold` 判 `below_stock_threshold` 并触发单槽免费刷新。
    """
    if snap.in_cooldown:
        return False, "refresh_cooldown", False, {}

    has_item_guard_rules = bool(
        res_cfg["blocked_materials"]
        or res_cfg["skip_crop_orders"]
        or res_cfg["skip_metal_orders"]
        or forbidden_items
    )
    items = snap.items
    for item_name, _owned, _need, _red in items:
        if not item_name:
            if has_item_guard_rules:
                return False, "unidentified_item_filter_guard", False, {}
            continue
        f_reason = _match_item_filter(ctx, item_name, res_cfg)
        if f_reason:
            return False, f_reason, False, {}

    if not items:
        if snap.blue_btn:
            return False, "shortage", True, {}
        return False, "unparsed_order", False, {}

    known_needs: dict[str, int] = {}
    all_parsed = True
    has_physical_shortage = False
    for item_name, owned, need, red in items:
        if owned is None or need is None or need <= 0:
            all_parsed = False
            continue
        if item_name:
            known_needs[item_name] = known_needs.get(item_name, 0) + need
        if red or owned < need:
            has_physical_shortage = True

    if any(item_name in forbidden_items for item_name in known_needs):
        return False, "priority_yield", has_physical_shortage, known_needs

    if not all_parsed:
        if snap.blue_btn or has_physical_shortage:
            return False, "shortage", True, known_needs
        return False, "unparsed_order", False, known_needs

    if has_physical_shortage or not snap.green_btn:
        return False, "shortage", True, known_needs

    threshold = max(0, int(res_cfg["stock_threshold"]))
    for item_name, owned, need, _red in items:
        assert owned is not None and need is not None
        qty = known_needs[item_name] if item_name else need
        if owned - qty < threshold:
            return False, "below_stock_threshold", False, known_needs

    return True, "", False, known_needs


async def _calibrate_daily_ledger_from_progress(
    ctx: TaskExecutionContext,
    *,
    progress: tuple[int, int] | None,
    completed_today: int,
    latest_progress: tuple[int, int] | None,
) -> tuple[int, tuple[int, int] | None]:
    """用顶部多阶段进度 `(X, M)` 向上校准本地每日台账至 `max(completed_today, X)`。"""
    if progress is None:
        return completed_today, latest_progress
    panel_x, panel_m = int(progress[0]), int(progress[1])
    next_progress = (panel_x, panel_m)
    if panel_x > completed_today:
        if ctx.sink is not None:
            updated_ledger = await ctx.sink.update_daily_ledger(
                ctx.account_id,
                resident_orders_completed=panel_x,
                now_ms=live_now_ms(ctx),
            )
            _sync_daily_ledger(ctx, updated_ledger)
            completed_today = max(
                panel_x,
                int(updated_ledger.get("residentOrdersCompleted", panel_x) or panel_x),
            )
        else:
            updated_dl = dict(ctx.daily_ledger)
            updated_dl["residentOrdersCompleted"] = panel_x
            _sync_daily_ledger(ctx, updated_dl)
            completed_today = panel_x
    return completed_today, next_progress


async def _claim_ready_milestone_bags(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    enabled: bool,
    label_suffix: str,
    completed_today: int,
    latest_progress: tuple[int, int] | None,
    action_evidences: list[ActionEvidence],
) -> tuple[int, CapturedFrame, int, tuple[int, int] | None]:
    """开启 `orderReward` 且顶部外卖袋呈亮红可领态时有界连领全部就绪阶段奖励并幂等关闭「恭喜获得」。"""
    if not enabled:
        return 0, frame, completed_today, latest_progress

    claimed_total = 0
    wait_s = _settle_s(ctx)
    cur_frame = frame
    cur_completed = completed_today
    cur_progress = latest_progress

    for claim_idx in range(MAX_MILESTONE_CLAIMS_PER_CHECK):
        raise_if_interrupted(ctx)
        if not is_milestone_bag_claimable(cur_frame.frame_bgr):
            break
        before_frame = cur_frame
        before_progress = cur_progress
        suffix = label_suffix if claim_idx == 0 else f"{label_suffix}_{claim_idx}"
        safe_click(
            ctx,
            RESIDENT_MILESTONE_BAG_PT[0],
            RESIDENT_MILESTONE_BAG_PT[1],
            label=f"task:resident:claim_milestone_{suffix}",
            safe_radius_px=6.0,
            settle_s=wait_s,
        )
        after_claim = capture_frame(ctx)
        dismissed, settled = dismiss_congrats_modal_if_present(
            ctx,
            after_claim,
            return_anchor_name="red_back_btn",
            label_prefix=f"task:resident:dismiss_milestone_congrats_{suffix}",
            title_roi_name="resident_congrats_title",
            hint_roi_name="resident_congrats_hint",
        )
        post_progress = parse_resident_progress_fraction(ctx, settled)
        cur_completed, cur_progress = await _calibrate_daily_ledger_from_progress(
            ctx,
            progress=post_progress,
            completed_today=cur_completed,
            latest_progress=cur_progress,
        )
        still_red = is_milestone_bag_claimable(settled.frame_bgr)
        prog_changed = post_progress is not None and post_progress != before_progress
        mad = _frame_mad(before_frame.frame_bgr, settled.frame_bgr)
        cur_frame = settled

        if dismissed or not still_red or prog_changed or mad >= 3.0:
            claimed_total += 1
            before_label = (
                f"{before_progress[0]}/{before_progress[1]}" if before_progress is not None else "unknown"
            )
            after_label = (
                f"{cur_progress[0]}/{cur_progress[1]}" if cur_progress is not None else "unknown"
            )
            action_evidences.append(
                ActionEvidence(
                    kind="resident_milestone_claimed",
                    summary=f"领取居民订单阶段里程碑外卖袋（{before_label} -> {after_label}）",
                    before=before_progress,
                    after=cur_progress,
                    delta=1,
                    verified=True,
                    frame_id=settled.frame_id,
                )
            )
        else:
            break

    return claimed_total, cur_frame, cur_completed, cur_progress


def _select_resident_tab(
    ctx: TaskExecutionContext,
    tab_idx: int,
    *,
    label_prefix: str,
    wait_s: float,
) -> CapturedFrame:
    """共享切签 helper：点击目标居民槽位头像并采集切签后帧。"""
    tx, ty = RESIDENT_TAB_PTS[tab_idx]
    safe_click(
        ctx,
        tx,
        ty,
        label=f"{label_prefix}_{tab_idx}",
        safe_radius_px=6.0,
        settle_s=wait_s,
    )
    return capture_frame(ctx)


def _try_free_refresh_current_slot(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    tab_idx: int,
    wait_s: float,
) -> tuple[bool, CapturedFrame | None, str]:
    """通过 `resident_free_refresh` 强上下文证明单次安全执行单槽免费刷新。"""
    ports = require_ports(ctx)
    verifier = getattr(ports.vision, "verify_resident_free_refresh", None)
    clicker = getattr(ports.input_driver, "click_with_context_proof", None)
    if not callable(verifier) or not callable(clicker):
        return False, None, "context_proof_unavailable"

    proof = verifier(frame.frame_bgr, frame_id=frame.frame_id)
    if proof is None:
        return False, None, "free_refresh_proof_rejected"

    try:
        clicker(proof, label=f"task:resident:free_refresh_tab_{tab_idx}")
    except ContextProofRejectedError:
        return False, None, "context_proof_rejected"

    if wait_s > 0.0:
        ports.clock.sleep_interruptible(wait_s)
    next_frame = capture_frame(ctx)
    return True, next_frame, "ok"


def _scan_all_slots_cooldown_before_exit(
    ctx: TaskExecutionContext,
    *,
    cur_tab: int,
    current_frame: CapturedFrame,
    cached_snap: ResidentOrderSnapshot | None,
    wait_s: float,
    tab_final_records: dict[int, ResidentOrderRecord],
) -> tuple[int, dict[int, int], bool]:
    """退出居民广场前逐一扫描全部 4 槽读取冷却倒计时，计算 `min_cooldown + 10s` 或安全兜底间隔。"""
    ordered_tabs = [cur_tab] + [t for t in range(4) if t != cur_tab]
    slot_refresh_at_ms: dict[int, int] = {}
    active_tab = cur_tab
    frame_in_hand = current_frame
    snap_in_hand = cached_snap

    for tab_idx in ordered_tabs:
        raise_if_interrupted(ctx)
        if tab_idx != active_tab:
            frame_in_hand = _select_resident_tab(
                ctx,
                tab_idx,
                label_prefix="task:resident:scan_cooldown_tab",
                wait_s=wait_s,
            )
            active_tab = tab_idx
            snap_in_hand = None

        scan_ts = live_now_ms(ctx)
        rem_s: int | None = None
        in_cd = False
        if snap_in_hand is not None and snap_in_hand.in_cooldown:
            in_cd = True
            rem_s = snap_in_hand.cooldown_remaining_s
        else:
            in_cd, rem_s = detect_resident_cooldown_slot(ctx, frame_in_hand)
            if not in_cd:
                # 若视觉未命中橙黄按钮，再尝试读取冷却倒计时区（防遮挡或淡出帧）
                rem_s = read_resident_cooldown_remaining_s(ctx, frame_in_hand)
                in_cd = rem_s is not None

        if rem_s is not None and rem_s >= 0:
            refresh_at = scan_ts + int(rem_s) * 1000
            slot_refresh_at_ms[tab_idx] = refresh_at
            tab_final_records[tab_idx] = ResidentOrderRecord(
                slot_index=tab_idx,
                items=(),
                submitted=False,
                skipped_reason="refresh_cooldown",
                state="cooldown",
                refresh_at_ms=refresh_at,
            )
        elif in_cd:
            tab_final_records[tab_idx] = ResidentOrderRecord(
                slot_index=tab_idx,
                items=(),
                submitted=False,
                skipped_reason="refresh_cooldown_unreadable",
                state="cooldown",
                refresh_at_ms=None,
            )

    now_after_scan = live_now_ms(ctx)
    if slot_refresh_at_ms:
        wake_at_ms = min(slot_refresh_at_ms.values()) + RESIDENT_COOLDOWN_WAKE_BUFFER_MS
        return wake_at_ms, slot_refresh_at_ms, False

    fallback_ms = resolve_demand_recheck_cooldown_ms(ctx.desired_config)
    return now_after_scan + fallback_ms, slot_refresh_at_ms, True


class IslandResidentDeliverTask(BaseAutonomousTask):
    """居民订单四槽免费刷新与最小冷却持久化唤醒一等自治任务单元（ADR-0038）。"""

    descriptor = TaskDescriptor(
        task_id=RESIDENT_DELIVER_TASK_ID,
        display_name="居民订单",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=30,
        finish_scope=FinishScope.DAILY,
        demand_source="resident",
        establishes_reservation=False,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("island", "resident"), ("basic", "reconnectInterval")),
        implemented_config_paths=(
            "island.resident.enabled",
            "island.resident.skipCropOrders",
            "island.resident.skipProductionRequiredOrders",
            "island.resident.skipMetalOrders",
            "island.resident.stockThreshold",
            "island.resident.blockedMaterials",
            "island.resident.dailyCap",
            "island.resident.orderReward",
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=False,
                description="软依赖工厂库存快照（开启工厂时先对齐库存，关闭/单跑不阻塞）",
            ),
            FactRequirement(
                fact_key="island.basic:fixed_reduction",
                hard=False,
                description="软依赖当日固定减时校准（已校准/未注册不阻塞）",
            ),
            FactRequirement(
                fact_key="island.building:collector",
                hard=False,
                description="软依赖资源收集器（若开启则先收取被动原料，关闭/降级不阻塞）",
            ),
        ),
    )

    def __init__(self, *, module_id: str = RESIDENT_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        res_cfg = _resolve_resident_settings(view)
        if not res_cfg["enabled"]:
            return TaskEligibility.disabled("网页配置开关未开启")
        completed_today = int(view.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        effective_daily_cap = res_cfg["effective_daily_cap"]
        final_reward_pending = is_resident_final_reward_pending(
            view.runtime_state,
            day_key=view.day_key,
            order_reward_enabled=res_cfg["order_reward"],
        )
        if completed_today >= effective_daily_cap and not final_reward_pending:
            return TaskEligibility.finished_daily(
                f"今日居民订单已达上限（{completed_today}/{effective_daily_cap}）"
            )
        next_due = read_resident_stored_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="居民订单槽位刷新冷却中",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def on_config_changed(self, ctx: CycleContext) -> None:
        """配置热更命中居民订单参数时主动穿透并清除持久化冷却。"""
        await clear_resident_persisted_cooldown(ctx, module_id=self._module_id)

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)
        plaza_frame: CapturedFrame | None = None
        for attempt in range(2):
            safe_click(
                ctx,
                RESIDENT_SHORTCUT_PT[0],
                RESIDENT_SHORTCUT_PT[1],
                label=(
                    "task:resident:open_plaza"
                    if attempt == 0
                    else "task:resident:open_plaza_retry"
                ),
                settle_s=wait_s,
            )
            plaza_frame = capture_frame(ctx)
            if not _is_clean_hud(ctx, plaza_frame):
                break
            if wait_s <= 0.0:
                break

        assert plaza_frame is not None
        if _is_clean_hud(ctx, plaza_frame):
            return EntryVerificationResult.failed(
                "居民广场面板未打开（点击入口后仍停留在主界面）",
                target_name="居民广场",
                frame_id=plaza_frame.frame_id,
            )

        matched_anchors: list[str] = []
        if _match_anchor(ctx, plaza_frame, "red_back_btn"):
            matched_anchors.append("red_back_btn")

        title_lines = ocr_roi(
            ctx, plaza_frame, RESIDENT_PROGRESS_TITLE_ROI, roi_name="resident_plaza_title"
        )
        header_lines = ocr_roi(
            ctx, plaza_frame, RESIDENT_HEADER_ROI, roi_name="resident_order_header"
        )
        title_text = " ".join(
            line.text.strip()
            for line in (*title_lines, *header_lines)
            if line.text.strip()
        )
        title_matched = any(kw in title_text for kw in ("居民", "订单", "广场", "需求", "满足"))

        probed_snap = read_resident_order_snapshot(ctx, plaza_frame)
        has_order_signal = bool(
            probed_snap.green_btn
            or probed_snap.blue_btn
            or probed_snap.in_cooldown
            or any(
                (name is not None or owned is not None or need is not None)
                for name, owned, need, _ in probed_snap.items
            )
        )

        if not matched_anchors and not title_matched and not has_order_signal:
            return EntryVerificationResult.failed(
                "未检测到居民广场返回锚点、标题或订单槽位，正交进场验真失败",
                target_name="居民广场",
                ocr_summary=title_text,
                frame_id=plaza_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="居民广场",
            matched_anchors=tuple(matched_anchors),
            ocr_summary=title_text or f"order_items={len(probed_snap.items)}",
            frame_id=plaza_frame.frame_id,
            panel_session={
                "plaza_frame": plaza_frame,
                "probed_snap": probed_snap,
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
        wait_s = _settle_s(ctx)
        submit_wait_s = resident_submit_settle_s(ctx)
        res_cfg = _resolve_resident_settings(ctx)

        now_ms = live_now_ms(ctx)
        if ctx.sink is not None:
            persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
            _sync_daily_ledger(ctx, persisted_ledger)
        completed_today = int(ctx.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        configured_daily_cap = res_cfg["daily_cap"]
        effective_daily_cap = res_cfg["effective_daily_cap"]
        is_custom_lower_cap = 0 < configured_daily_cap < DEFAULT_RESIDENT_DAILY_CAP

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        current_frame: CapturedFrame = (
            ps["plaza_frame"]
            if isinstance(ps.get("plaza_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        cached_snap: ResidentOrderSnapshot | None = (
            ps["probed_snap"]
            if isinstance(ps.get("probed_snap"), ResidentOrderSnapshot)
            else None
        )

        action_evidences: list[ActionEvidence] = []
        milestones_claimed = 0
        latest_progress: tuple[int, int] | None = None

        init_progress = (
            cached_snap.progress
            if cached_snap is not None and cached_snap.progress is not None
            else parse_resident_progress_fraction(ctx, current_frame)
        )
        completed_today, latest_progress = await _calibrate_daily_ledger_from_progress(
            ctx,
            progress=init_progress,
            completed_today=completed_today,
            latest_progress=latest_progress,
        )

        claimed_init, current_frame, completed_today, latest_progress = (
            await _claim_ready_milestone_bags(
                ctx,
                current_frame,
                enabled=res_cfg["order_reward"],
                label_suffix="enter",
                completed_today=completed_today,
                latest_progress=latest_progress,
                action_evidences=action_evidences,
            )
        )
        if claimed_init > 0:
            milestones_claimed += claimed_init
            cached_snap = None

        prev_res: ResidentFulfillmentResult | None = ctx.get_module_output(self._module_id)
        consumed_inventory: dict[str, int] = (
            dict(prev_res.consumed_inventory) if prev_res is not None else {}
        )
        prev_milestones_wave = prev_res.milestones_claimed if prev_res is not None else 0

        if completed_today >= effective_daily_cap:
            clear_consumer_demands(ctx, task_id)
            final_reward_pending = bool(
                not is_custom_lower_cap
                and res_cfg["order_reward"]
                and is_milestone_bag_claimable(current_frame.frame_bgr)
            )
            if not final_reward_pending:
                await clear_resident_persisted_cooldown(
                    ctx,
                    module_id=self._module_id,
                    keep_stage_progress=latest_progress,
                )
                ctx.set_module_output(
                    self._module_id,
                    ResidentFulfillmentResult(
                        enabled=True,
                        submitted_count=prev_res.submitted_count if prev_res is not None else 0,
                        orders_completed_today=completed_today,
                        daily_cap=effective_daily_cap,
                        consumed_inventory=consumed_inventory,
                        unmet_demands={},
                        refreshed_count=prev_res.refreshed_count if prev_res is not None else 0,
                        stage_progress=latest_progress,
                        milestones_claimed=prev_milestones_wave + milestones_claimed,
                    ),
                )
                obs_text = (
                    f"今日满足需求 {latest_progress[0]}/{latest_progress[1]}（已达上限 {completed_today}/{effective_daily_cap}）"
                    if latest_progress is not None
                    else f"今日居民订单已达上限 {completed_today}/{effective_daily_cap}"
                )
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.DAILY,
                    claimed_made_progress=(milestones_claimed > 0),
                    action_evidences=tuple(action_evidences),
                    verified_noop=(milestones_claimed == 0),
                    verified_noop_reason=(
                        f"今日居民订单已达上限（{completed_today}/{effective_daily_cap}）"
                        if milestones_claimed == 0
                        else ""
                    ),
                    daily_exhaustion=DailyExhaustionEvidence(
                        kind="resident_daily_cap_reached",
                        observed_text=obs_text,
                        current_count=completed_today,
                        daily_cap=effective_daily_cap,
                        verified_on_target=True,
                        source="ui" if latest_progress is not None else "daily_ledger",
                    ),
                )

            set_resident_runtime_progress_meta(
                ctx,
                stage_progress=latest_progress,
                final_reward_pending_day=ctx.day_key,
            )
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    submitted_count=prev_res.submitted_count if prev_res is not None else 0,
                    orders_completed_today=completed_today,
                    daily_cap=effective_daily_cap,
                    consumed_inventory=consumed_inventory,
                    unmet_demands={},
                    refreshed_count=prev_res.refreshed_count if prev_res is not None else 0,
                    stage_progress=latest_progress,
                    milestones_claimed=prev_milestones_wave + milestones_claimed,
                ),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=(milestones_claimed > 0),
                action_evidences=tuple(action_evidences),
                verified_noop=False,
                unmet_goal_without_progress=(milestones_claimed == 0),
                no_change_attempts=1 if milestones_claimed == 0 else 0,
            )

        forbidden_items = compute_consumer_forbidden_items(
            ctx,
            demand_source="resident",
            source_id=task_id,
        )

        submitted_this_visit = 0
        refreshed_this_visit = 0
        submitted_records: list[ResidentOrderRecord] = []
        refreshed_records: list[ResidentOrderRecord] = []
        tab_final_records: dict[int, ResidentOrderRecord] = {}
        shortage_dismissed = 0
        preempted_now = False
        no_change_attempts = 0

        # ------------------------------------------------------------------
        # 四槽脏集闭环：满足 >= stockThreshold 且未过滤/礼让即提交，否则单槽免费刷新；
        # 持续巡检直至 4 槽全部进入冷却（或达上限 / 软抢占）
        # ------------------------------------------------------------------
        dirty_tabs: set[int] = {0, 1, 2, 3}
        initial_active = (
            cached_snap.active_tab
            if cached_snap is not None and cached_snap.active_tab is not None
            else 0
        )
        cur_tab: int = initial_active
        last_tab_idx = cur_tab
        tab_switched_needed = False

        for _loop_iter in range(MAX_RESIDENT_LOOP_ITERATIONS):
            raise_if_interrupted(ctx)
            if (
                not dirty_tabs
                or preempted_now
                or completed_today >= effective_daily_cap
                or submitted_this_visit >= MAX_RESIDENT_SUBMISSIONS_PER_VISIT
            ):
                break

            if cur_tab not in dirty_tabs:
                cur_tab = min(dirty_tabs)
                tab_switched_needed = True

            if tab_switched_needed:
                current_frame = _select_resident_tab(
                    ctx,
                    cur_tab,
                    label_prefix="task:resident:select_tab",
                    wait_s=wait_s,
                )
                cached_snap = None
                tab_switched_needed = False

            last_tab_idx = cur_tab
            if _dismiss_shortage_modal(ctx, current_frame):
                shortage_dismissed += 1
                current_frame = capture_frame(ctx)
                cached_snap = None

            if cached_snap is not None:
                snap = cached_snap
                cached_snap = None
            else:
                snap = read_resident_order_snapshot(ctx, current_frame)

            completed_today, latest_progress = await _calibrate_daily_ledger_from_progress(
                ctx,
                progress=snap.progress,
                completed_today=completed_today,
                latest_progress=latest_progress,
            )

            if res_cfg["order_reward"] and is_milestone_bag_claimable(current_frame.frame_bgr):
                claimed_loop, current_frame, completed_today, latest_progress = (
                    await _claim_ready_milestone_bags(
                        ctx,
                        current_frame,
                        enabled=res_cfg["order_reward"],
                        label_suffix=f"loop_{_loop_iter}",
                        completed_today=completed_today,
                        latest_progress=latest_progress,
                        action_evidences=action_evidences,
                    )
                )
                if claimed_loop > 0:
                    milestones_claimed += claimed_loop
                    snap = read_resident_order_snapshot(ctx, current_frame)
                    completed_today, latest_progress = (
                        await _calibrate_daily_ledger_from_progress(
                            ctx,
                            progress=snap.progress,
                            completed_today=completed_today,
                            latest_progress=latest_progress,
                        )
                    )

            if completed_today >= effective_daily_cap:
                cached_snap = snap
                break

            if snap.active_tab is not None and snap.active_tab != cur_tab:
                if snap.active_tab in dirty_tabs:
                    cur_tab = snap.active_tab
                    last_tab_idx = cur_tab
                else:
                    tab_switched_needed = True
                    continue

            if snap.in_cooldown:
                dirty_tabs.discard(cur_tab)
                ts_now = live_now_ms(ctx)
                ref_at = (
                    ts_now + int(snap.cooldown_remaining_s) * 1000
                    if snap.cooldown_remaining_s is not None
                    else None
                )
                tab_final_records[cur_tab] = ResidentOrderRecord(
                    slot_index=cur_tab,
                    items=(),
                    submitted=False,
                    skipped_reason="refresh_cooldown",
                    state="cooldown",
                    refresh_at_ms=ref_at,
                )
                cached_snap = snap
                continue

            learn_outcome = learn_unknown_resident_items(
                ctx,
                current_frame,
                snap,
                tab_idx=cur_tab,
                wait_s=wait_s,
            )
            snap = learn_outcome.snapshot
            current_frame = learn_outcome.frame

            for item_name, owned, _need, _red in snap.items:
                if item_name and owned is not None:
                    ctx.observe_live_stock(item_name, owned)

            compact_items = tuple(
                (name, owned or 0, need or 0) for name, owned, need, _ in snap.items
            )
            if learn_outcome.failed_slots:
                can_submit = False
                skip_reason = "unknown_item_learn_failed"
                known_needs: dict[str, int] = {}
            else:
                can_submit, skip_reason, _has_physical_shortage, known_needs = (
                    _evaluate_order_snapshot(
                        ctx, snap, res_cfg, forbidden_items=forbidden_items
                    )
                )

            if not can_submit:
                dirty_tabs.discard(cur_tab)
                if skip_reason in _FREE_REFRESHABLE_REASONS:
                    before_sig = snap.signature()
                    before_frame = current_frame
                    ok_ref, next_frame, _ref_status = _try_free_refresh_current_slot(
                        ctx,
                        current_frame,
                        tab_idx=cur_tab,
                        wait_s=wait_s,
                    )
                    if ok_ref and next_frame is not None:
                        after_snap = read_resident_order_snapshot(ctx, next_frame)
                        completed_today, latest_progress = (
                            await _calibrate_daily_ledger_from_progress(
                                ctx,
                                progress=after_snap.progress,
                                completed_today=completed_today,
                                latest_progress=latest_progress,
                            )
                        )
                        after_sig = after_snap.signature()
                        ref_mad = _frame_mad(before_frame.frame_bgr, next_frame.frame_bgr)
                        if after_sig != before_sig or after_snap.in_cooldown or ref_mad >= 3.0:
                            refreshed_this_visit += 1
                            action_evidences.append(
                                ActionEvidence(
                                    kind="resident_order_free_refreshed",
                                    summary=f"居民广场页签 #{cur_tab} 免费刷新（原因：{skip_reason}）",
                                    before=before_sig,
                                    after=after_sig,
                                    delta=1,
                                    verified=True,
                                    frame_id=next_frame.frame_id,
                                )
                            )
                            refreshed_records.append(
                                ResidentOrderRecord(
                                    slot_index=cur_tab,
                                    items=compact_items,
                                    submitted=False,
                                    skipped_reason=skip_reason,
                                    state="refreshed",
                                )
                            )
                        else:
                            no_change_attempts += 1
                            tab_final_records[cur_tab] = ResidentOrderRecord(
                                slot_index=cur_tab,
                                items=compact_items,
                                submitted=False,
                                skipped_reason=f"{skip_reason}_refresh_no_transition",
                                state="skipped",
                            )
                        current_frame = next_frame
                        cached_snap = after_snap
                        if after_snap.active_tab is not None and after_snap.active_tab != cur_tab:
                            if after_snap.active_tab in dirty_tabs:
                                cur_tab = after_snap.active_tab
                            else:
                                tab_switched_needed = True
                        if ctx.should_preempt():
                            preempted_now = True
                            break
                        continue

                tab_final_records[cur_tab] = ResidentOrderRecord(
                    slot_index=cur_tab,
                    items=compact_items,
                    submitted=False,
                    skipped_reason=skip_reason,
                    state="skipped",
                )
                continue

            before_sig = snap.signature()
            before_frame = current_frame
            safe_click(
                ctx,
                RESIDENT_SUBMIT_BTN_PT[0],
                RESIDENT_SUBMIT_BTN_PT[1],
                label=f"task:resident:submit_tab_{cur_tab}",
                safe_radius_px=6.0,
                settle_s=submit_wait_s,
            )
            next_frame = capture_frame(ctx)

            if is_shortage_modal_open(ctx, next_frame):
                # 防御性兜底：若意外弹出缺货弹窗，安全关闭后直接转为免费刷新而非写需求表
                shortage_dismissed += 1
                _dismiss_shortage_modal(
                    ctx, next_frame, label=f"task:resident:shortage_close_t{cur_tab}"
                )
                current_frame = capture_frame(ctx)
                cached_snap = None
                dirty_tabs.discard(cur_tab)
                ok_ref, ref_frame, _ = _try_free_refresh_current_slot(
                    ctx, current_frame, tab_idx=cur_tab, wait_s=wait_s
                )
                if ok_ref and ref_frame is not None:
                    refreshed_this_visit += 1
                    refreshed_records.append(
                        ResidentOrderRecord(
                            slot_index=cur_tab,
                            items=compact_items,
                            submitted=False,
                            skipped_reason="shortage_modal_triggered",
                            state="refreshed",
                        )
                    )
                    current_frame = ref_frame
                    cached_snap = read_resident_order_snapshot(ctx, ref_frame)
                else:
                    tab_final_records[cur_tab] = ResidentOrderRecord(
                        slot_index=cur_tab,
                        items=compact_items,
                        submitted=False,
                        skipped_reason="shortage_modal_triggered",
                        state="skipped",
                    )
                continue

            after_snap = read_resident_order_snapshot(ctx, next_frame)
            after_sig = after_snap.signature()
            deliver_mad = _frame_mad(before_frame.frame_bgr, next_frame.frame_bgr)
            progress_advanced = bool(
                snap.progress is not None
                and after_snap.progress is not None
                and after_snap.progress[0] > snap.progress[0]
            )
            transition_verified = bool(
                after_sig != before_sig or deliver_mad >= 3.0 or progress_advanced
            )

            if not transition_verified:
                no_change_attempts += 1
                dirty_tabs.discard(cur_tab)
                tab_final_records[cur_tab] = ResidentOrderRecord(
                    slot_index=cur_tab,
                    items=compact_items,
                    submitted=False,
                    skipped_reason="submit_no_state_transition",
                    state="skipped",
                )
                current_frame = next_frame
                cached_snap = after_snap
                continue

            for item_name, qty in known_needs.items():
                actual = record_consumer_stock_spent(
                    ctx,
                    "resident",
                    item_name,
                    qty,
                )
                if actual > 0:
                    consumed_inventory[item_name] = (
                        consumed_inventory.get(item_name, 0) + actual
                    )

            submitted_this_visit += 1
            completed_today += 1
            if ctx.sink is not None:
                updated_ledger = await ctx.sink.update_daily_ledger(
                    ctx.account_id,
                    resident_orders_delta=1,
                    now_ms=live_now_ms(ctx),
                )
                _sync_daily_ledger(ctx, updated_ledger)
            else:
                updated_dl = dict(ctx.daily_ledger)
                updated_dl["residentOrdersCompleted"] = completed_today
                _sync_daily_ledger(ctx, updated_dl)

            completed_today, latest_progress = await _calibrate_daily_ledger_from_progress(
                ctx,
                progress=after_snap.progress,
                completed_today=completed_today,
                latest_progress=latest_progress,
            )

            cap_label = f"{completed_today}/{effective_daily_cap}"
            action_evidences.append(
                ActionEvidence(
                    kind="resident_order_delivered",
                    summary=f"居民广场页签 #{cur_tab} 交付订单（{cap_label}）",
                    before=before_sig,
                    after=after_sig,
                    delta=1,
                    verified=True,
                    frame_id=next_frame.frame_id,
                )
            )
            submitted_records.append(
                ResidentOrderRecord(
                    slot_index=cur_tab,
                    items=compact_items,
                    submitted=True,
                    skipped_reason="",
                    state="submitted",
                )
            )

            tab_final_records.pop(cur_tab, None)
            dirty_tabs.add(cur_tab)

            claimed_mid, next_frame, completed_today, latest_progress = (
                await _claim_ready_milestone_bags(
                    ctx,
                    next_frame,
                    enabled=res_cfg["order_reward"],
                    label_suffix=f"after_{submitted_this_visit}",
                    completed_today=completed_today,
                    latest_progress=latest_progress,
                    action_evidences=action_evidences,
                )
            )
            if claimed_mid > 0:
                milestones_claimed += claimed_mid
                after_snap = read_resident_order_snapshot(ctx, next_frame)
                completed_today, latest_progress = await _calibrate_daily_ledger_from_progress(
                    ctx,
                    progress=after_snap.progress,
                    completed_today=completed_today,
                    latest_progress=latest_progress,
                )

            current_frame = next_frame
            cached_snap = after_snap
            if completed_today >= effective_daily_cap:
                break
            if ctx.should_preempt():
                preempted_now = True
                break

            if after_snap.active_tab is not None and after_snap.active_tab != cur_tab:
                if after_snap.active_tab in dirty_tabs:
                    cur_tab = after_snap.active_tab
                else:
                    tab_switched_needed = True

        # 居民订单彻底不再向模块需求表写排产需求，退出/达上限时同步清空自身残留需求行
        clear_consumer_demands(ctx, task_id)

        daily_cap_reached = completed_today >= effective_daily_cap
        if (
            daily_cap_reached
            and not preempted_now
            and res_cfg["order_reward"]
            and is_milestone_bag_claimable(current_frame.frame_bgr)
        ):
            claimed_final, current_frame, completed_today, latest_progress = (
                await _claim_ready_milestone_bags(
                    ctx,
                    current_frame,
                    enabled=res_cfg["order_reward"],
                    label_suffix="before_daily_finish",
                    completed_today=completed_today,
                    latest_progress=latest_progress,
                    action_evidences=action_evidences,
                )
            )
            if claimed_final > 0:
                milestones_claimed += claimed_final
                cached_snap = None

        made_progress = (
            submitted_this_visit > 0
            or refreshed_this_visit > 0
            or milestones_claimed > 0
        )
        cap_desc = f"{completed_today}/{effective_daily_cap}"
        milestone_suffix = (
            f"，领取里程碑外卖袋 {milestones_claimed} 次" if milestones_claimed > 0 else ""
        )
        refresh_suffix = (
            f"，免费刷新 {refreshed_this_visit} 次" if refreshed_this_visit > 0 else ""
        )
        stage_suffix = (
            f"，阶段 {latest_progress[0]}/{latest_progress[1]}"
            if latest_progress is not None
            else ""
        )
        task_event = (
            TaskEventContribution(
                module="居民需求",
                title="居民订单巡检完成",
                desc=(
                    f"居民订单交付 {submitted_this_visit} 单（今日累计 {cap_desc}{stage_suffix}）"
                    f"{refresh_suffix}{milestone_suffix}"
                ),
                status="success",
                meta={
                    "residentSubmitted": submitted_this_visit,
                    "residentRefreshed": refreshed_this_visit,
                    "residentCompletedToday": completed_today,
                    "residentMilestonesClaimed": milestones_claimed,
                    "residentStageProgress": (
                        list(latest_progress) if latest_progress is not None else None
                    ),
                },
            )
            if made_progress
            else None
        )

        total_submitted_wave = (
            (prev_res.submitted_count if prev_res is not None else 0) + submitted_this_visit
        )
        total_refreshed_wave = (
            (prev_res.refreshed_count if prev_res is not None else 0) + refreshed_this_visit
        )
        total_milestones_wave = prev_milestones_wave + milestones_claimed

        if preempted_now:
            all_records = (
                list(submitted_records)
                + list(refreshed_records)
                + [tab_final_records[t] for t in sorted(tab_final_records)]
            )
            set_resident_runtime_progress_meta(ctx, stage_progress=latest_progress)
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    submitted_count=total_submitted_wave,
                    orders_completed_today=completed_today,
                    daily_cap=effective_daily_cap,
                    consumed_inventory=consumed_inventory,
                    unmet_demands={},
                    records=tuple(all_records),
                    shortage_modal_dismissed=shortage_dismissed,
                    refreshed_count=total_refreshed_wave,
                    stage_progress=latest_progress,
                    milestones_claimed=total_milestones_wave,
                ),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                resume_context={
                    "last_tab_idx": last_tab_idx,
                    "completed_today": completed_today,
                },
                event=task_event,
            )

        if daily_cap_reached:
            final_reward_pending = bool(
                not is_custom_lower_cap
                and res_cfg["order_reward"]
                and is_milestone_bag_claimable(current_frame.frame_bgr)
            )
            all_records = (
                list(submitted_records)
                + list(refreshed_records)
                + [tab_final_records[t] for t in sorted(tab_final_records)]
            )
            if not final_reward_pending:
                await clear_resident_persisted_cooldown(
                    ctx,
                    module_id=self._module_id,
                    keep_stage_progress=latest_progress,
                )
                ctx.set_module_output(
                    self._module_id,
                    ResidentFulfillmentResult(
                        enabled=True,
                        submitted_count=total_submitted_wave,
                        orders_completed_today=completed_today,
                        daily_cap=effective_daily_cap,
                        consumed_inventory=consumed_inventory,
                        unmet_demands={},
                        records=tuple(all_records),
                        shortage_modal_dismissed=shortage_dismissed,
                        refreshed_count=total_refreshed_wave,
                        stage_progress=latest_progress,
                        milestones_claimed=total_milestones_wave,
                    ),
                )
                obs_text = (
                    f"今日满足需求 {latest_progress[0]}/{latest_progress[1]}（已满 {completed_today}/{effective_daily_cap}）"
                    if latest_progress is not None
                    else f"今日居民订单已满 {completed_today}/{effective_daily_cap}"
                )
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.DAILY,
                    claimed_made_progress=made_progress,
                    action_evidences=tuple(action_evidences),
                    verified_noop=(not made_progress),
                    verified_noop_reason=(
                        obs_text if not made_progress else ""
                    ),
                    daily_exhaustion=DailyExhaustionEvidence(
                        kind="resident_daily_cap_reached",
                        observed_text=obs_text,
                        current_count=completed_today,
                        daily_cap=effective_daily_cap,
                        verified_on_target=entry.verified,
                        source="ui",
                    ),
                    event=task_event,
                )

            set_resident_runtime_progress_meta(
                ctx,
                stage_progress=latest_progress,
                final_reward_pending_day=ctx.day_key,
            )
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    submitted_count=total_submitted_wave,
                    orders_completed_today=completed_today,
                    daily_cap=effective_daily_cap,
                    consumed_inventory=consumed_inventory,
                    unmet_demands={},
                    records=tuple(all_records),
                    shortage_modal_dismissed=shortage_dismissed,
                    refreshed_count=total_refreshed_wave,
                    stage_progress=latest_progress,
                    milestones_claimed=total_milestones_wave,
                ),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                verified_noop=False,
                unmet_goal_without_progress=(not made_progress),
                no_change_attempts=max(no_change_attempts, 1) if not made_progress else 0,
                event=task_event,
            )

        if not made_progress and no_change_attempts > 0:
            all_records = (
                list(submitted_records)
                + list(refreshed_records)
                + [tab_final_records[t] for t in sorted(tab_final_records)]
            )
            set_resident_runtime_progress_meta(ctx, stage_progress=latest_progress)
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    submitted_count=total_submitted_wave,
                    orders_completed_today=completed_today,
                    daily_cap=effective_daily_cap,
                    consumed_inventory=consumed_inventory,
                    unmet_demands={},
                    records=tuple(all_records),
                    shortage_modal_dismissed=shortage_dismissed,
                    refreshed_count=total_refreshed_wave,
                    stage_progress=latest_progress,
                    milestones_claimed=total_milestones_wave,
                ),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                action_evidences=tuple(action_evidences),
                verified_noop=False,
                unmet_goal_without_progress=True,
                no_change_attempts=no_change_attempts,
                no_change_limit_hit=(no_change_attempts >= 3),
                event=task_event,
            )

        # 退出前全量巡检 4 槽冷却倒计时并持久化最小冷却 + 10s 定时唤醒
        wake_at_ms, slot_refresh_at_ms, fallback_used = _scan_all_slots_cooldown_before_exit(
            ctx,
            cur_tab=cur_tab,
            current_frame=current_frame,
            cached_snap=cached_snap,
            wait_s=wait_s,
            tab_final_records=tab_final_records,
        )
        await persist_resident_cooldown(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=wake_at_ms,
            now_ms=live_now_ms(ctx),
            slot_refresh_at_ms=slot_refresh_at_ms,
            stage_progress=latest_progress,
        )

        # 卡片保留已交付记录 + 4 槽最终状态（含真实冷却 refreshAt；未落入冷却态者保留已刷新记录）
        final_slot_indices = set(tab_final_records.keys())
        all_records = (
            list(submitted_records)
            + [r for r in refreshed_records if r.slot_index not in final_slot_indices]
            + [tab_final_records[t] for t in sorted(tab_final_records)]
        )
        ctx.set_module_output(
            self._module_id,
            ResidentFulfillmentResult(
                enabled=True,
                submitted_count=total_submitted_wave,
                orders_completed_today=completed_today,
                daily_cap=effective_daily_cap,
                consumed_inventory=consumed_inventory,
                unmet_demands={},
                records=tuple(all_records),
                shortage_modal_dismissed=shortage_dismissed,
                refreshed_count=total_refreshed_wave,
                next_due_at_ms=wake_at_ms,
                slot_refresh_at_ms=dict(slot_refresh_at_ms),
                wake_fallback_used=fallback_used,
                stage_progress=latest_progress,
                milestones_claimed=total_milestones_wave,
            ),
        )

        wait_summary = (
            "4 槽冷却倒计时暂不可读，已安全回退默认重检间隔"
            if fallback_used
            else "4 槽均在冷却中，已按最短冷却 + 10 秒排程唤醒"
        )
        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms,
            persistent=True,
            wait_summary=wait_summary,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress and no_change_attempts == 0),
            verified_noop_reason=wait_summary if (not made_progress and no_change_attempts == 0) else "",
            event=task_event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        if ctx.ports is None:
            return
        wait_s = _settle_s(ctx)
        for step_idx in range(3):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            if is_resident_item_popup_open(frame.frame_bgr):
                dismiss_resident_item_popup(
                    ctx,
                    frame,
                    label_prefix=f"task:resident:withdraw_item_popup_{step_idx}",
                    wait_s=wait_s,
                )
                continue
            if _dismiss_shortage_modal(
                ctx, frame, label=f"task:resident:withdraw_shortage_{step_idx}"
            ):
                continue
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=(
                    f"task:resident:close_plaza_{step_idx}"
                    if step_idx > 0
                    else "task:resident:close_plaza"
                ),
                settle_s=wait_s,
            )


class IslandResidentModule(BaseGameplayModule):
    """居民订单四槽免费刷新与最小冷却唤醒薄宿主模块（ADR-0038）。"""

    descriptor = ModuleDescriptor(
        module_id=RESIDENT_MODULE_ID,
        domain="island",
        target_card="居民需求",
        priority=30,
        demand_source="resident",
        establishes_reservation=False,
    )
    tasks = (IslandResidentDeliverTask.descriptor,)

    def __init__(self) -> None:
        self._deliver_unit = IslandResidentDeliverTask(module_id=self.descriptor.module_id)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._deliver_unit,)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return build_resident_card(ctx, module_id=self.descriptor.module_id)


__all__ = [
    "DEFAULT_RESIDENT_DAILY_CAP",
    "DEFAULT_RESIDENT_STOCK_THRESHOLD",
    "FACT_FACTORY_SNAPSHOT",
    "IslandResidentDeliverTask",
    "IslandResidentModule",
    "MAX_RESIDENT_LOOP_ITERATIONS",
    "MAX_RESIDENT_RESCAN_PER_TAB",
    "MAX_RESIDENT_SUBMISSIONS_PER_VISIT",
    "RESIDENT_COOLDOWN_KEY",
    "RESIDENT_FRACTION_ROW_ROI",
    "RESIDENT_HEADER_ROI",
    "RESIDENT_ICON_CY",
    "RESIDENT_ITEM_XS_BY_COUNT",
    "RESIDENT_MILESTONE_BAG_PT",
    "RESIDENT_MILESTONE_BAG_ROI",
    "RESIDENT_PLAZA_TITLE_ROI",
    "RESIDENT_PROGRESS_TITLE_ROI",
    "RESIDENT_SHORTCUT_PT",
    "RESIDENT_SLOT_COUNT_ROI",
    "RESIDENT_SUBMIT_BTN_PT",
    "RESIDENT_SUBMIT_BTN_ROI",
    "RESIDENT_TAB_PTS",
]
