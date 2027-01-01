"""居民订单玩法模块 `island.resident`（ADR-0006 / ADR-0007 / ADR-0013 / ADR-0027 / ADR-0038）。

职责：
- 暴露一等自治任务单元 `island.resident:deliver`（`demand_source="resident"`, `establishes_reservation=False`,
  `preemptible=True`, `finish_scope=FinishScope.DAILY`, `island.factory:snapshot` 软依赖支持独立单跑）；
- 四槽提交与免费刷新闭环：直接从居民订单单行分数区读取每项 `<拥有>/<需求>`；过滤规则照常生效，
  非秒产物资（非秒产制作材料/农作物/基础原料/未知物品）须满足每项 `owned - need >= stockThreshold`
  （默认 10；设为 0 时够交即提交）且未触碰 `ModuleDemandTable` 更高优先级禁耗品，任一项不满足即经
  `resident_free_refresh` 强上下文证明单次放行执行单槽免费刷新；秒产物资豁免留底阈值与高优礼让，
  物理够交即点击绿色「满足TA」交付，若仅秒产物理不够则保留不刷（`waiting_instant`），彻底不点
  「获取物品」弹窗也不向模块需求表写入排产需求；
- 退出前多等待源取最小 `min(...)` 持久化唤醒：本轮无可继续提交/刷新的槽位时，退出前跳过
  `waiting_instant` 槽位并扫描其余槽位冷却倒计时，汇总 `min(min_cooldown_ms + 10_000, now_ms + 15min)`
  持久化写入会话冷却并返回 `WAITING_SCHEDULE`；若既无冷却倒计时又无待秒产槽位则回退默认重检间隔（5 分钟）；
- 开启 `orderReward` 时自动检测顶部 `? Take Away` 外卖袋亮红可领态，领奖后安全关闭「恭喜获得」；
- 自报「居民需求」原生 `CardContribution`（冷却槽写入实测真实 `refreshAt`，待秒产槽展示「待秒产补满」且 `refreshAt=None`，严禁伪造）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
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
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.factory_progress_bridge import (
    resolve_effective_crafted_instant_items,
)
from backend.engine.shared.fulfillment import (
    clear_consumer_demands,
    compute_consumer_forbidden_items,
)
from backend.engine.modules.island._wakeup_helpers import (
    resolve_module_cooldown_due_ms,
)
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.engine.modules.island._resident_card import (
    RESIDENT_COOLDOWN_KEY,
    RESIDENT_DELIVER_TASK_ID,
    RESIDENT_MODULE_ID,
    RESIDENT_RUNTIME_SNAPSHOT_KEY,
    build_resident_card,
    clear_resident_persisted_cooldown,
    is_resident_final_reward_pending,
    persist_resident_cooldown,
    persist_resident_final_reward_pending_day,
    read_resident_stored_next_due_ms,
    set_resident_runtime_progress_meta,
)
from backend.engine.modules.island._resident_item_learner import (
    dismiss_resident_item_popup,
    is_resident_item_popup_open,
)
from backend.engine.modules.island._resident_loop import (
    MAX_RESIDENT_LOOP_ITERATIONS,
    MAX_RESIDENT_SUBMISSIONS_PER_VISIT,
    ResidentVisitSession,
    run_resident_slot_loop,
)
from backend.engine.modules.island._resident_ops import (
    MAX_MILESTONE_CLAIMS_PER_CHECK,
    RESIDENT_INSTANT_SHORTAGE_RECHECK_MS,
    calibrate_daily_ledger_from_progress,
    claim_ready_milestone_bags,
    scan_all_slots_cooldown_before_exit,
)
from backend.engine.modules.island._resident_vision import (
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
    is_milestone_bag_claimable,
    parse_resident_progress_fraction,
    read_resident_order_snapshot,
    resident_submit_settle_s,
)
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.modals import dismiss_shortage_modal_if_present
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.engine.pipeline_types import ResidentFulfillmentResult
from backend.engine.recipe_dag import is_crop_derivative_item
from backend.engine.scheduling_projector import (
    DEFAULT_RESIDENT_NATIVE_DAILY_CAP,
    ResidentOrderProjection,
    resolve_effective_resident_daily_cap,
)
from backend.vision.ports import CapturedFrame

DEFAULT_RESIDENT_DAILY_CAP = DEFAULT_RESIDENT_NATIVE_DAILY_CAP
DEFAULT_RESIDENT_STOCK_THRESHOLD = 10
FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"


def _resolve_resident_settings(view_or_ctx: Any) -> ResidentOrderProjection:
    """从 `EligibilityView` / `CycleContext` / `TaskExecutionContext` 直接解析强类型 `ResidentOrderProjection`。"""
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and isinstance(getattr(proj, "resident", None), ResidentOrderProjection):
        rc: ResidentOrderProjection = proj.resident
        configured_cap = max(0, int(rc.daily_cap))
        return ResidentOrderProjection(
            enabled=bool(rc.enabled),
            order_reward=bool(rc.order_reward),
            daily_cap=configured_cap,
            stock_threshold=max(0, int(rc.stock_threshold)),
            skip_crop_orders=bool(rc.skip_crop_orders),
            skip_seed_products=bool(rc.skip_seed_products),
            skip_metal_orders=bool(rc.skip_metal_orders),
            skip_production_required_orders=bool(rc.skip_production_required_orders),
            blocked_materials=tuple(rc.blocked_materials),
            effective_daily_cap=resolve_effective_resident_daily_cap(configured_cap),
        )
    raw = view_or_ctx.get_config_slice("island", "resident")
    if not isinstance(raw, Mapping):
        return ResidentOrderProjection(
            enabled=False,
            order_reward=True,
            daily_cap=0,
            stock_threshold=DEFAULT_RESIDENT_STOCK_THRESHOLD,
            skip_crop_orders=False,
            skip_seed_products=False,
            skip_metal_orders=False,
            skip_production_required_orders=False,
            blocked_materials=(),
            effective_daily_cap=DEFAULT_RESIDENT_DAILY_CAP,
        )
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
    blocked = tuple(str(x).strip() for x in blocked_raw if str(x).strip())
    return ResidentOrderProjection(
        enabled=bool(raw.get("enabled", False)),
        order_reward=bool(raw.get("orderReward", True)),
        daily_cap=raw_cap,
        stock_threshold=threshold,
        skip_crop_orders=bool(raw.get("skipCropOrders", False)),
        skip_seed_products=bool(raw.get("skipSeedProducts", False)),
        skip_metal_orders=bool(raw.get("skipMetalOrders", False)),
        skip_production_required_orders=bool(raw.get("skipProductionRequiredOrders", False)),
        blocked_materials=blocked,
        effective_daily_cap=resolve_effective_resident_daily_cap(raw_cap),
    )


def _match_item_filter(
    ctx: TaskExecutionContext | CycleContext,
    item_name: str,
    res_cfg: ResidentOrderProjection,
) -> str:
    """检查单个已知物品是否命中居民订单过滤策略（屏蔽材料 / 跳过农作物 / 跳过农产品衍生物 / 跳过金属厂）。"""
    if not item_name:
        return ""
    if item_name in res_cfg.blocked_materials:
        return "blocked_material"
    node = ctx.recipes.get(item_name)
    if res_cfg.skip_crop_orders and node is not None and node.category == "crop":
        return "skip_crop_order"
    if res_cfg.skip_seed_products and is_crop_derivative_item(ctx.recipes, item_name):
        return "skip_seed_product"
    if (
        res_cfg.skip_metal_orders
        and node is not None
        and node.building_official == "金属厂"
    ):
        return "skip_metal_order"
    return ""


def _evaluate_order_snapshot(
    ctx: TaskExecutionContext | CycleContext,
    snap: ResidentOrderSnapshot,
    res_cfg: ResidentOrderProjection,
    *,
    forbidden_items: frozenset[str],
    instant_items: frozenset[str] | None = None,
) -> tuple[bool, str, bool, dict[str, int]]:
    """纯规则评估当前居民订单快照（ADR-0038：秒产豁免留底与礼让，仅缺秒产保留不刷）。

    返回 `(can_submit, skip_reason, has_physical_shortage, known_item_needs)`：
    - 槽位已处于刷新冷却态 -> `refresh_cooldown`（严禁点击任何按钮）；
    - 命中过滤策略（屏蔽/农作物/农产品衍生物/金属厂）-> 触发单槽免费刷新（秒产亦受过滤约束）；
    - 任一非秒产物资命中高优按表礼让禁耗集 -> `priority_yield`（秒产物资豁免礼让，触发单槽免费刷新）；
    - 任一非秒产物资（非秒产制作材料/农作物/基础原料/未知物品）物理缺货或提交后剩余
      `< stock_threshold`（默认 10；0 等价于够交即提交）-> 立即触发单槽免费刷新（不写需求表）；
    - 在所有非秒产项均满足上述条件的前提下：
      - 若所有秒产项物理够交且主按钮绿色 -> 豁免 `stock_threshold` 与高优礼让，立即提交；
      - 若仅有秒产项物理不够（`owned < need` / 红字 / 蓝按钮）-> `instant_shortage_wait`
        （严禁免费刷新、不写需求表，保留订单等待空厂秒产补满并在 15 分钟后重检）。
    """
    if snap.in_cooldown:
        return False, "refresh_cooldown", False, {}

    effective_instant = (
        resolve_effective_crafted_instant_items(ctx)
        if instant_items is None
        else instant_items
    )
    recipes = ctx.recipes

    def _is_crafted_instant(name: str | None) -> bool:
        if not name or name not in effective_instant:
            return False
        node = recipes.get(name)
        return node is not None and node.category == "crafted"

    has_item_guard_rules = bool(
        res_cfg.blocked_materials
        or res_cfg.skip_crop_orders
        or res_cfg.skip_seed_products
        or res_cfg.skip_metal_orders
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
    has_non_instant_red = False
    has_instant_red = False
    has_any_instant = False
    for item_name, owned, need, red in items:
        is_inst = _is_crafted_instant(item_name)
        if is_inst:
            has_any_instant = True
        if red:
            if is_inst:
                has_instant_red = True
            else:
                has_non_instant_red = True
        if owned is None or need is None or need <= 0:
            all_parsed = False
            continue
        if item_name:
            known_needs[item_name] = known_needs.get(item_name, 0) + need

    has_non_instant_shortage = has_non_instant_red
    has_instant_shortage = has_instant_red
    for item_name, owned, need, red in items:
        if owned is None or need is None or need <= 0:
            continue
        qty = known_needs[item_name] if item_name else need
        if red or owned < qty:
            if _is_crafted_instant(item_name):
                has_instant_shortage = True
            else:
                has_non_instant_shortage = True
    has_physical_shortage = has_non_instant_shortage or has_instant_shortage

    if any(
        item_name and item_name in forbidden_items and not _is_crafted_instant(item_name)
        for item_name, _owned, _need, _red in items
    ):
        return False, "priority_yield", has_physical_shortage, known_needs

    if not all_parsed:
        if snap.blue_btn or has_physical_shortage:
            return False, "shortage", True, known_needs
        return False, "unparsed_order", False, known_needs

    if has_non_instant_shortage:
        return False, "shortage", True, known_needs

    threshold = max(0, int(res_cfg.stock_threshold))
    for item_name, owned, need, _red in items:
        if _is_crafted_instant(item_name):
            continue
        assert owned is not None and need is not None
        qty = known_needs[item_name] if item_name else need
        if owned - qty < threshold:
            return False, "below_stock_threshold", has_physical_shortage, known_needs

    if has_instant_shortage:
        return False, "instant_shortage_wait", True, known_needs
    if not snap.green_btn:
        if has_any_instant:
            return False, "instant_shortage_wait", True, known_needs
        return False, "shortage", True, known_needs

    return True, "", False, known_needs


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
            "island.resident.skipSeedProducts",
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

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed(self._module_id, self.descriptor.task_id):
            return None
        res_cfg = view.get_config_slice("island", "resident")
        if not (isinstance(res_cfg, Mapping) and bool(res_cfg.get("enabled", False))):
            return None
        try:
            daily_cap = max(0, int(res_cfg.get("dailyCap", 0) or 0))
        except (TypeError, ValueError):
            daily_cap = 0
        effective_daily_cap = resolve_effective_resident_daily_cap(daily_cap)
        completed = int(view.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        if completed >= effective_daily_cap:
            return None
        due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key=self._module_id,
            cooldown_key=RESIDENT_COOLDOWN_KEY,
            filter_future=True,
        )
        if due is None:
            return None
        return WakeupCandidate(
            wake_at_ms=due,
            source="resident_due",
            reason="居民订单刷新冷却到期唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        res_cfg = _resolve_resident_settings(view)
        if not res_cfg.enabled:
            return TaskEligibility.disabled("网页配置开关未开启")
        completed_today = int(view.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        effective_daily_cap = res_cfg.effective_daily_cap
        final_reward_pending = is_resident_final_reward_pending(
            view.runtime_state,
            day_key=view.day_key,
            order_reward_enabled=res_cfg.order_reward,
            module_id=self._module_id,
        )
        if completed_today >= effective_daily_cap and not final_reward_pending:
            return TaskEligibility.finished_daily(
                f"今日居民订单已达上限（{completed_today}/{effective_daily_cap}）"
            )
        next_due = read_resident_stored_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            raw_snap = (
                view.runtime_state.get(RESIDENT_RUNTIME_SNAPSHOT_KEY)
                if isinstance(view.runtime_state, Mapping)
                else None
            )
            has_waiting_inst = bool(
                isinstance(raw_snap, Mapping) and raw_snap.get("waitingInstantSlots")
            )
            has_cd_slots = bool(
                isinstance(raw_snap, Mapping) and raw_snap.get("slotRefreshAt")
            )
            if has_waiting_inst and not has_cd_slots:
                wait_reason = "居民订单待秒产补满重检中"
            elif has_waiting_inst and has_cd_slots:
                wait_reason = "居民订单冷却与待秒产补满重检中"
            else:
                wait_reason = "居民订单槽位刷新冷却中"
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=wait_reason,
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def on_config_changed(self, ctx: CycleContext) -> None:
        """配置热更命中居民订单参数时仅清理持久化刷新冷却，绝不抹除 `finalRewardPendingDay`。"""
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

    async def _finalize_daily_cap_outcome(
        self,
        ctx: TaskExecutionContext,
        st: ResidentVisitSession,
        *,
        verified_on_target: bool,
        include_records: bool,
        task_event: TaskEventContribution | None,
    ) -> TaskExecutionDraft:
        """统一收口达当日上限（含终奖待领持久化与终奖领完 `FINISHED_DAILY` 完结）。"""
        records = st.collect_records() if include_records else ()
        final_reward_pending = bool(
            not st.is_custom_lower_cap
            and st.res_cfg.order_reward
            and is_milestone_bag_claimable(st.current_frame.frame_bgr)
        )
        if not final_reward_pending:
            await clear_resident_persisted_cooldown(
                ctx,
                module_id=self._module_id,
                keep_stage_progress=st.latest_progress,
                clear_final_reward_pending=True,
            )
            ctx.set_module_output(self._module_id, st.build_result(records=records))
            obs_text = (
                f"今日满足需求 {st.latest_progress[0]}/{st.latest_progress[1]}"
                f"（已满 {st.completed_today}/{st.effective_daily_cap}）"
                if st.latest_progress is not None
                else f"今日居民订单已满 {st.completed_today}/{st.effective_daily_cap}"
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=st.made_progress,
                action_evidences=tuple(st.action_evidences),
                verified_noop=(not st.made_progress),
                verified_noop_reason=obs_text if not st.made_progress else "",
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="resident_daily_cap_reached",
                    observed_text=obs_text,
                    current_count=st.completed_today,
                    daily_cap=st.effective_daily_cap,
                    verified_on_target=verified_on_target,
                    source=(
                        "ui"
                        if (include_records or st.latest_progress is not None)
                        else "daily_ledger"
                    ),
                ),
                event=task_event,
            )

        await persist_resident_final_reward_pending_day(
            ctx,
            day_key=ctx.day_key,
            module_id=self._module_id,
            stage_progress=st.latest_progress,
        )
        ctx.set_module_output(self._module_id, st.build_result(records=records))
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=st.made_progress,
            action_evidences=tuple(st.action_evidences),
            verified_noop=False,
            unmet_goal_without_progress=(not st.made_progress),
            no_change_attempts=max(st.no_change_attempts, 1) if not st.made_progress else 0,
            event=task_event,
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
        res_cfg = _resolve_resident_settings(ctx)

        now_ms = live_now_ms(ctx)
        if ctx.sink is not None:
            persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
            _sync_daily_ledger(ctx, persisted_ledger)
        completed_today = int(ctx.daily_ledger.get("residentOrdersCompleted", 0) or 0)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        init_frame: CapturedFrame = (
            ps["plaza_frame"]
            if isinstance(ps.get("plaza_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        init_snap: ResidentOrderSnapshot | None = (
            ps["probed_snap"]
            if isinstance(ps.get("probed_snap"), ResidentOrderSnapshot)
            else None
        )
        prev_res: ResidentFulfillmentResult | None = ctx.get_module_output(self._module_id)
        initial_active = (
            int(init_snap.active_tab)
            if init_snap is not None and init_snap.active_tab is not None
            else 0
        )

        st = ResidentVisitSession(
            res_cfg=res_cfg,
            is_custom_lower_cap=0 < res_cfg.daily_cap < DEFAULT_RESIDENT_DAILY_CAP,
            wait_s=_settle_s(ctx),
            submit_wait_s=resident_submit_settle_s(ctx),
            completed_today=completed_today,
            current_frame=init_frame,
            cached_snap=init_snap,
            prev_submitted_wave=prev_res.submitted_count if prev_res is not None else 0,
            prev_refreshed_wave=prev_res.refreshed_count if prev_res is not None else 0,
            prev_milestones_wave=prev_res.milestones_claimed if prev_res is not None else 0,
            consumed_inventory=dict(prev_res.consumed_inventory) if prev_res is not None else {},
            cur_tab=initial_active,
            last_tab_idx=initial_active,
        )

        init_progress = (
            init_snap.progress
            if init_snap is not None and init_snap.progress is not None
            else parse_resident_progress_fraction(ctx, st.current_frame)
        )
        st.completed_today, st.latest_progress = await calibrate_daily_ledger_from_progress(
            ctx,
            progress=init_progress,
            completed_today=st.completed_today,
            latest_progress=st.latest_progress,
        )

        claimed_init, st.current_frame, st.completed_today, st.latest_progress = (
            await claim_ready_milestone_bags(
                ctx,
                st.current_frame,
                enabled=res_cfg.order_reward,
                label_suffix="enter",
                completed_today=st.completed_today,
                latest_progress=st.latest_progress,
                action_evidences=st.action_evidences,
            )
        )
        if claimed_init > 0:
            st.milestones_claimed += claimed_init
            st.cached_snap = None

        if st.daily_cap_satisfied():
            clear_consumer_demands(ctx, task_id)
            return await self._finalize_daily_cap_outcome(
                ctx,
                st,
                verified_on_target=True,
                include_records=False,
                task_event=None,
            )

        forbidden_items = compute_consumer_forbidden_items(
            ctx,
            demand_source="resident",
            source_id=task_id,
        )
        instant_items = resolve_effective_crafted_instant_items(ctx)
        await run_resident_slot_loop(
            ctx,
            st,
            forbidden_items=forbidden_items,
            evaluate_order_fn=lambda c, s, cfg, forb: _evaluate_order_snapshot(
                c, s, cfg, forbidden_items=forb, instant_items=instant_items
            ),
        )

        # 居民订单彻底不再向模块需求表写排产需求，退出/达上限时同步清空自身残留需求行
        clear_consumer_demands(ctx, task_id)

        daily_cap_reached = st.daily_cap_satisfied()
        if (
            daily_cap_reached
            and not st.preempted_now
            and not st.popup_stuck_abort
            and res_cfg.order_reward
            and is_milestone_bag_claimable(st.current_frame.frame_bgr)
        ):
            claimed_final, st.current_frame, st.completed_today, st.latest_progress = (
                await claim_ready_milestone_bags(
                    ctx,
                    st.current_frame,
                    enabled=res_cfg.order_reward,
                    label_suffix="before_daily_finish",
                    completed_today=st.completed_today,
                    latest_progress=st.latest_progress,
                    action_evidences=st.action_evidences,
                )
            )
            if claimed_final > 0:
                st.milestones_claimed += claimed_final
                st.cached_snap = None

        task_event = st.build_task_event()

        if st.preempted_now:
            set_resident_runtime_progress_meta(ctx, stage_progress=st.latest_progress)
            ctx.set_module_output(
                self._module_id,
                st.build_result(records=st.collect_records()),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=st.made_progress,
                action_evidences=tuple(st.action_evidences),
                resume_context={
                    "last_tab_idx": st.last_tab_idx,
                    "completed_today": st.completed_today,
                },
                event=task_event,
            )

        if daily_cap_reached:
            return await self._finalize_daily_cap_outcome(
                ctx,
                st,
                verified_on_target=entry.verified,
                include_records=True,
                task_event=task_event,
            )

        if st.popup_stuck_abort or (not st.made_progress and st.no_change_attempts > 0):
            set_resident_runtime_progress_meta(ctx, stage_progress=st.latest_progress)
            ctx.set_module_output(
                self._module_id,
                st.build_result(records=st.collect_records()),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=st.made_progress,
                action_evidences=tuple(st.action_evidences),
                verified_noop=False,
                unmet_goal_without_progress=(not st.made_progress),
                no_change_attempts=st.no_change_attempts,
                no_change_limit_hit=(st.no_change_attempts >= 3),
                event=task_event,
            )

        # 退出前巡检非待秒产槽位冷却倒计时，与 15 分钟秒产重检多等待源取 min(...) 并持久化唤醒
        wake_at_ms, slot_refresh_at_ms, fallback_used = scan_all_slots_cooldown_before_exit(
            ctx,
            cur_tab=st.cur_tab,
            current_frame=st.current_frame,
            cached_snap=st.cached_snap,
            wait_s=st.wait_s,
            tab_final_records=st.tab_final_records,
            unavailable_tabs=st.unavailable_tabs,
        )
        waiting_instant_slots = sorted(
            tab_idx
            for tab_idx, rec in st.tab_final_records.items()
            if rec.state == "waiting_instant"
        )
        await persist_resident_cooldown(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=wake_at_ms,
            slot_refresh_at_ms=slot_refresh_at_ms,
            waiting_instant_slots=waiting_instant_slots,
            stage_progress=st.latest_progress,
        )
        ctx.set_module_output(
            self._module_id,
            st.build_result(
                records=st.collect_records(exclude_refreshed_in_final=True),
                next_due_at_ms=wake_at_ms,
                slot_refresh_at_ms=slot_refresh_at_ms,
                wake_fallback_used=fallback_used,
            ),
        )
        if fallback_used:
            wait_summary = "4 槽冷却倒计时暂不可读，已安全回退默认重检间隔"
        elif waiting_instant_slots and slot_refresh_at_ms:
            wait_summary = "含待秒产补满与刷新冷却槽位，已按最早唤醒时间排程重检"
        elif waiting_instant_slots:
            wait_summary = "槽位仅缺秒产物资已保留不刷，已排程 15 分钟后重检"
        else:
            wait_summary = "4 槽均在冷却中，已按最短冷却 + 10 秒排程唤醒"
        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms,
            persistent=True,
            wait_summary=wait_summary,
            claimed_made_progress=st.made_progress,
            action_evidences=tuple(st.action_evidences),
            verified_noop=(not st.made_progress and st.no_change_attempts == 0),
            verified_noop_reason=(
                wait_summary if (not st.made_progress and st.no_change_attempts == 0) else ""
            ),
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
            if dismiss_shortage_modal_if_present(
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
    "MAX_MILESTONE_CLAIMS_PER_CHECK",
    "MAX_RESIDENT_LOOP_ITERATIONS",
    "MAX_RESIDENT_SUBMISSIONS_PER_VISIT",
    "RESIDENT_COOLDOWN_KEY",
    "RESIDENT_FRACTION_ROW_ROI",
    "RESIDENT_HEADER_ROI",
    "RESIDENT_ICON_CY",
    "RESIDENT_INSTANT_SHORTAGE_RECHECK_MS",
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
    "resolve_effective_crafted_instant_items",
]
