"""居民订单玩法模块 `island.resident`（ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014 / ADR-0027 / ADR-0031）。

职责：
- 暴露一等自治任务单元 `island.resident:deliver`（`demand_source="resident"`, `establishes_reservation=False`,
  `preemptible=True`, `finish_scope=FinishScope.DAILY`, `island.factory:snapshot` 软依赖支持独立单跑）；
- 阶段 1（提交闭环）：直接从居民订单单行分数区读取每项 `<拥有>/<需求>`，严格遵循「提交后剩余严格大于
  `stockThreshold`（默认 10）且不触碰 `ModuleDemandTable` 更高优先级禁耗品」才点击绿色「满足TA」；
  提交后按 4 页签 `dirty_tabs` 状态机追踪刷新与自动切签，持续巡检直至 4 个居民订单全部无法提交
  （或达 `dailyCap` / 软抢占）才停止；
- 阶段 2（所缺写表）：仅对最终 4 单中物理缺货的订单（红字 / 蓝按钮「获取物品」）点击「获取物品」打开
  「所需产品不足」弹窗，一屏按 179 词典解析 `<物品名>还需: <净缺口>` 并经 `VerifiedAnchorProof`
  安全关闭，按 ADR-0027 总需量口径单向写入 `ModuleDemandTable` 并复用 `basic.reconnectInterval`
  进入非持久化 `waiting_schedule` 独立重检；够交但提交后剩余 `<= stockThreshold` 的订单留待手动提交，
  绝不点物品图标也不写表触发排产；
- 开启 `orderReward` 时自动检测顶部 `? Take Away` 外卖袋红感叹号可领态，领奖后安全关闭「恭喜获得」；
- 自报「居民需求」原生 `CardContribution`（严禁伪造 `refreshAt`）。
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
    build_demand_recheck_waiting_draft,
    clear_consumer_demands,
    compute_consumer_forbidden_items,
    record_consumer_stock_spent,
    set_consumer_demands,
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
    read_resident_order_snapshot,
    resident_submit_settle_s,
)
from backend.engine.modules.island._shortage_modal import (
    SHORTAGE_LIST_ROI,
    close_shortage_modal_verified,
    dismiss_congrats_modal_if_present,
    is_shortage_modal_open,
    parse_shortage_modal_deficits,
    save_unknown_item_crop_best_effort,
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
    safe_click,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.engine.pipeline_types import (
    ResidentFulfillmentResult,
    ResidentOrderRecord,
)
from backend.vision.ports import CapturedFrame

DEFAULT_RESIDENT_DAILY_CAP = 40
DEFAULT_RESIDENT_STOCK_THRESHOLD = 10
MAX_RESIDENT_RESCAN_PER_TAB = 40
MAX_RESIDENT_SUBMISSIONS_PER_VISIT = 80
MAX_RESIDENT_LOOP_ITERATIONS = 160
FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"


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
        return {
            "enabled": bool(rc.enabled),
            "order_reward": bool(rc.order_reward),
            "daily_cap": max(0, int(rc.daily_cap)),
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
            "order_reward": False,
            "daily_cap": 0,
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
        "order_reward": bool(raw.get("orderReward", False)),
        "daily_cap": raw_cap,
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


def _build_resident_modal_table_demands(
    ctx: TaskExecutionContext | CycleContext,
    deficits: Mapping[str, int],
) -> dict[str, int]:
    """居民「所需产品不足」弹窗净缺口转 ADR-0027 模块需求表总需量口径（与贸易港口一致）。"""
    stock_map = ctx.ledger.stock if ctx.ledger is not None else {}
    totals: dict[str, int] = {}
    for raw_item, raw_def in deficits.items():
        item = str(raw_item or "").strip()
        deficit_qty = max(0, int(raw_def))
        if not item or deficit_qty <= 0:
            continue
        known_stock = max(0, int(stock_map.get(item, 0) or 0))
        totals[item] = known_stock + deficit_qty if known_stock > 0 else deficit_qty
    return totals


def _evaluate_order_snapshot(
    ctx: TaskExecutionContext | CycleContext,
    snap: ResidentOrderSnapshot,
    res_cfg: Mapping[str, Any],
    *,
    forbidden_items: frozenset[str],
) -> tuple[bool, str, bool, dict[str, int]]:
    """纯规则评估当前居民订单快照。

    返回 `(can_submit, skip_reason, has_physical_shortage, known_item_needs)`：
    - 命中过滤策略（屏蔽/农作物/金属厂）直接跳过且绝不写需求表；
    - 任一已识别物品命中高优按表礼让禁耗集 -> `priority_yield`（礼让不消耗，写总需量待高优清空后接续）；
    - 任一项存在红字或 `owned < need`，或按钮非绿（如蓝按钮「获取物品」）判物理缺货；
    - 物理齐备时逐项核验 `owned - need > stock_threshold`（`stock_threshold > 0` 严格大于；`0` 为 `owned >= need`）；
      未达标者判 `below_stock_threshold`，留待手动提交且不写需求表。
    """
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
        if threshold > 0:
            if owned - qty <= threshold:
                return False, "below_stock_threshold", False, known_needs
        else:
            if owned < qty:
                return False, "shortage", True, known_needs

    return True, "", False, known_needs


def _claim_milestone_bag_if_ready(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    enabled: bool,
    label_suffix: str,
) -> tuple[bool, CapturedFrame]:
    """开启 `orderReward` 且顶部外卖袋呈红感叹号可领态时免费领奖并安全关闭「恭喜获得」。"""
    if not enabled or not is_milestone_bag_claimable(frame.frame_bgr):
        return False, frame
    wait_s = _settle_s(ctx)
    safe_click(
        ctx,
        RESIDENT_MILESTONE_BAG_PT[0],
        RESIDENT_MILESTONE_BAG_PT[1],
        label=f"task:resident:claim_milestone_{label_suffix}",
        safe_radius_px=6.0,
        settle_s=wait_s,
    )
    after_claim = capture_frame(ctx)
    _dismissed, settled = dismiss_congrats_modal_if_present(
        ctx,
        after_claim,
        return_anchor_name="red_back_btn",
        label_prefix=f"task:resident:dismiss_milestone_congrats_{label_suffix}",
        title_roi_name="resident_congrats_title",
        hint_roi_name="resident_congrats_hint",
    )
    return True, settled


class IslandResidentDeliverTask(BaseAutonomousTask):
    """居民订单提交后剩余保护阈值连交与缺货写表一等自治任务单元（ADR-0027 / ADR-0031）。"""

    descriptor = TaskDescriptor(
        task_id="island.resident:deliver",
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

    def __init__(self, *, module_id: str = "island.resident") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        res_cfg = _resolve_resident_settings(view)
        if not res_cfg["enabled"]:
            return TaskEligibility.disabled("网页配置开关未开启")
        completed_today = int(view.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        if res_cfg["daily_cap"] > 0 and completed_today >= res_cfg["daily_cap"]:
            return TaskEligibility.finished_daily("今日居民订单已达上限")
        return TaskEligibility.runnable()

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
        daily_cap = res_cfg["daily_cap"]

        if daily_cap > 0 and completed_today >= daily_cap:
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    orders_completed_today=completed_today,
                    daily_cap=daily_cap,
                ),
            )
            clear_consumer_demands(ctx, task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="今日居民订单台账已达上限",
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="resident_daily_cap_reached",
                    current_count=completed_today,
                    daily_cap=daily_cap,
                    verified_on_target=True,
                    source="daily_ledger",
                ),
            )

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

        milestones_claimed = 0
        claimed_init, current_frame = _claim_milestone_bag_if_ready(
            ctx,
            current_frame,
            enabled=res_cfg["order_reward"],
            label_suffix="enter",
        )
        if claimed_init:
            milestones_claimed += 1
            cached_snap = None

        forbidden_items = compute_consumer_forbidden_items(
            ctx,
            demand_source="resident",
            source_id=task_id,
        )

        submitted_this_visit = 0
        prev_res: ResidentFulfillmentResult | None = ctx.get_module_output(self._module_id)
        consumed_inventory: dict[str, int] = (
            dict(prev_res.consumed_inventory) if prev_res is not None else {}
        )
        submitted_records: list[ResidentOrderRecord] = []
        tab_final_records: dict[int, ResidentOrderRecord] = {}
        tab_final_short_snaps: dict[int, ResidentOrderSnapshot] = {}
        yielded_demands: dict[str, int] = {}
        yielded_any = False
        action_evidences: list[ActionEvidence] = []
        shortage_dismissed = 0
        shortage_modal_deficits: dict[str, int] = {}
        shortage_modal_gross_fallback: dict[str, int] = {}
        preempted_now = False
        no_change_attempts = 0

        # ------------------------------------------------------------------
        # 阶段 1：4 页签脏集刷新闭环 —— 每次提交后跟踪刷新与自动切签，
        #         直到 4 个居民订单全部确认无法提交才停止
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
                or (daily_cap > 0 and completed_today >= daily_cap)
                or submitted_this_visit >= MAX_RESIDENT_SUBMISSIONS_PER_VISIT
            ):
                break

            if cur_tab not in dirty_tabs:
                cur_tab = min(dirty_tabs)
                tab_switched_needed = True

            if tab_switched_needed:
                tx, ty = RESIDENT_TAB_PTS[cur_tab]
                safe_click(
                    ctx,
                    tx,
                    ty,
                    label=f"task:resident:select_tab_{cur_tab}",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                current_frame = capture_frame(ctx)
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

            if snap.active_tab is not None and snap.active_tab != cur_tab:
                if snap.active_tab in dirty_tabs:
                    cur_tab = snap.active_tab
                    last_tab_idx = cur_tab
                else:
                    tab_switched_needed = True
                    continue

            for item_name, owned, _need, _red in snap.items:
                if item_name and owned is not None:
                    ctx.observe_live_stock(item_name, owned)

            compact_items = tuple(
                (name, owned or 0, need or 0) for name, owned, need, _ in snap.items
            )
            can_submit, skip_reason, has_physical_shortage, known_needs = (
                _evaluate_order_snapshot(
                    ctx, snap, res_cfg, forbidden_items=forbidden_items
                )
            )

            if not can_submit:
                dirty_tabs.discard(cur_tab)
                tab_final_records[cur_tab] = ResidentOrderRecord(
                    slot_index=cur_tab,
                    items=compact_items,
                    submitted=False,
                    skipped_reason=skip_reason,
                )
                if skip_reason == "priority_yield":
                    yielded_any = True
                    for it, qty in known_needs.items():
                        yielded_demands[it] = yielded_demands.get(it, 0) + qty
                    tab_final_short_snaps.pop(cur_tab, None)
                elif has_physical_shortage:
                    tab_final_short_snaps[cur_tab] = snap
                else:
                    tab_final_short_snaps.pop(cur_tab, None)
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
                shortage_dismissed += 1
                m_lines = ocr_roi(
                    ctx,
                    next_frame,
                    SHORTAGE_LIST_ROI,
                    roi_name=f"resident_unexpected_shortage_t{cur_tab}",
                )
                parsed_deficits, _invalid = parse_shortage_modal_deficits(m_lines)
                if not close_shortage_modal_verified(
                    ctx, next_frame, label=f"task:resident:shortage_close_t{cur_tab}"
                ):
                    _dismiss_shortage_modal(
                        ctx, next_frame, label=f"task:resident:shortage_close_t{cur_tab}"
                    )
                if parsed_deficits:
                    for it, qty in parsed_deficits.items():
                        if not _match_item_filter(ctx, it, res_cfg):
                            shortage_modal_deficits[it] = shortage_modal_deficits.get(it, 0) + qty
                else:
                    for it, qty in known_needs.items():
                        shortage_modal_gross_fallback[it] = (
                            shortage_modal_gross_fallback.get(it, 0) + qty
                        )
                dirty_tabs.discard(cur_tab)
                tab_final_short_snaps.pop(cur_tab, None)
                tab_final_records[cur_tab] = ResidentOrderRecord(
                    slot_index=cur_tab,
                    items=compact_items,
                    submitted=False,
                    skipped_reason="shortage_modal_triggered",
                )
                cached_snap = None
                continue

            after_snap = read_resident_order_snapshot(ctx, next_frame)
            after_sig = after_snap.signature()
            deliver_mad = _frame_mad(before_frame.frame_bgr, next_frame.frame_bgr)
            transition_verified = bool(after_sig != before_sig or deliver_mad >= 3.0)

            if not transition_verified:
                no_change_attempts += 1
                dirty_tabs.discard(cur_tab)
                tab_final_short_snaps.pop(cur_tab, None)
                tab_final_records[cur_tab] = ResidentOrderRecord(
                    slot_index=cur_tab,
                    items=compact_items,
                    submitted=False,
                    skipped_reason="submit_no_state_transition",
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

            cap_label = f"{completed_today}/{daily_cap}" if daily_cap > 0 else str(completed_today)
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
                )
            )

            tab_final_records.pop(cur_tab, None)
            tab_final_short_snaps.pop(cur_tab, None)
            dirty_tabs.add(cur_tab)

            claimed_mid, next_frame = _claim_milestone_bag_if_ready(
                ctx,
                next_frame,
                enabled=res_cfg["order_reward"],
                label_suffix=f"after_{submitted_this_visit}",
            )
            if claimed_mid:
                milestones_claimed += 1
                after_snap = read_resident_order_snapshot(ctx, next_frame)

            if daily_cap > 0 and completed_today >= daily_cap:
                break
            if ctx.should_preempt():
                preempted_now = True
                break

            current_frame = next_frame
            cached_snap = after_snap
            if after_snap.active_tab is not None and after_snap.active_tab != cur_tab:
                if after_snap.active_tab in dirty_tabs:
                    cur_tab = after_snap.active_tab
                else:
                    tab_switched_needed = True

        # ------------------------------------------------------------------
        # 阶段 2：对最终 4 个不可提交订单中的物理缺货单，逐一经蓝色「获取物品」
        #         读取「所需产品不足」官方 179 词典精确净缺口并写入模块需求表
        # ------------------------------------------------------------------
        physical_net_deficits: dict[str, int] = dict(shortage_modal_deficits)
        direct_total_demands: dict[str, int] = dict(yielded_demands)
        for it, qty in shortage_modal_gross_fallback.items():
            direct_total_demands[it] = direct_total_demands.get(it, 0) + qty

        daily_cap_reached = daily_cap > 0 and completed_today >= daily_cap

        if (
            not preempted_now
            and not daily_cap_reached
            and not res_cfg["skip_production_required_orders"]
            and tab_final_short_snaps
        ):
            ordered_short_tabs = (
                ([cur_tab] if cur_tab in tab_final_short_snaps else [])
                + [t for t in sorted(tab_final_short_snaps) if t != cur_tab]
            )
            for tab_idx in ordered_short_tabs:
                raise_if_interrupted(ctx)
                tab_snap = tab_final_short_snaps[tab_idx]
                should_probe_modal = bool(
                    tab_snap.blue_btn
                    or any(
                        name is None and (red or owned is None or need is None or owned < need)
                        for name, owned, need, red in tab_snap.items
                    )
                )
                probed_ok = False
                if should_probe_modal:
                    if cur_tab != tab_idx:
                        tx, ty = RESIDENT_TAB_PTS[tab_idx]
                        safe_click(
                            ctx,
                            tx,
                            ty,
                            label=f"task:resident:select_shortage_tab_{tab_idx}",
                            safe_radius_px=6.0,
                            settle_s=wait_s,
                        )
                        cur_tab = tab_idx
                    safe_click(
                        ctx,
                        RESIDENT_SUBMIT_BTN_PT[0],
                        RESIDENT_SUBMIT_BTN_PT[1],
                        label=f"task:resident:probe_shortage_tab_{tab_idx}",
                        safe_radius_px=6.0,
                        settle_s=wait_s,
                    )
                    modal_frame = capture_frame(ctx)
                    if is_shortage_modal_open(ctx, modal_frame):
                        probed_ok = True
                        m_lines = ocr_roi(
                            ctx,
                            modal_frame,
                            SHORTAGE_LIST_ROI,
                            roi_name=f"resident_shortage_list_t{tab_idx}",
                        )
                        deficits_map, invalid_entries = parse_shortage_modal_deficits(m_lines)
                        if invalid_entries:
                            save_unknown_item_crop_best_effort(
                                modal_frame.frame_bgr,
                                SHORTAGE_LIST_ROI,
                                tag=f"resident_shortage_t{tab_idx}",
                            )
                        if not close_shortage_modal_verified(
                            ctx,
                            modal_frame,
                            label=f"task:resident:shortage_close_t{tab_idx}",
                        ):
                            _dismiss_shortage_modal(
                                ctx,
                                modal_frame,
                                label=f"task:resident:shortage_close_t{tab_idx}",
                            )
                        filter_hit = ""
                        for item_name in deficits_map:
                            filter_hit = _match_item_filter(ctx, item_name, res_cfg)
                            if filter_hit:
                                break
                        if filter_hit:
                            tab_final_records[tab_idx] = ResidentOrderRecord(
                                slot_index=tab_idx,
                                items=tuple((k, 0, v) for k, v in deficits_map.items()),
                                submitted=False,
                                skipped_reason=filter_hit,
                            )
                        elif deficits_map:
                            for item_name, qty in deficits_map.items():
                                physical_net_deficits[item_name] = (
                                    physical_net_deficits.get(item_name, 0) + qty
                                )
                            tab_final_records[tab_idx] = ResidentOrderRecord(
                                slot_index=tab_idx,
                                items=tuple((k, 0, v) for k, v in deficits_map.items()),
                                submitted=False,
                                skipped_reason="shortage",
                            )

                if not probed_ok:
                    # 兼容离线单测：图标已模板识别且未模拟「获取物品」弹窗时直接按总需量写表
                    for item_name, owned, need, red in tab_snap.items:
                        if not item_name or need is None or need <= 0:
                            continue
                        if not red and owned is not None and owned >= need:
                            continue
                        if _match_item_filter(ctx, item_name, res_cfg):
                            continue
                        direct_total_demands[item_name] = (
                            direct_total_demands.get(item_name, 0) + need
                        )

        table_demands = _build_resident_modal_table_demands(ctx, physical_net_deficits)
        for it, qty in direct_total_demands.items():
            table_demands[it] = table_demands.get(it, 0) + qty

        all_records = list(submitted_records) + [
            tab_final_records[t] for t in sorted(tab_final_records)
        ]
        made_progress = submitted_this_visit > 0 or milestones_claimed > 0
        cap_desc = f"{completed_today}/{daily_cap}" if daily_cap > 0 else str(completed_today)
        milestone_suffix = (
            f"，领取里程碑外卖袋 {milestones_claimed} 次" if milestones_claimed > 0 else ""
        )
        task_event = (
            TaskEventContribution(
                module="居民需求",
                title="居民订单交付完成",
                desc=f"居民订单交付 {submitted_this_visit} 单（今日累计 {cap_desc}）{milestone_suffix}",
                status="success",
                meta={
                    "residentSubmitted": submitted_this_visit,
                    "residentCompletedToday": completed_today,
                    "residentMilestonesClaimed": milestones_claimed,
                },
            )
            if made_progress
            else None
        )

        total_submitted_wave = (
            (prev_res.submitted_count if prev_res is not None else 0) + submitted_this_visit
        )

        if preempted_now:
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    submitted_count=total_submitted_wave,
                    orders_completed_today=completed_today,
                    daily_cap=daily_cap,
                    consumed_inventory=consumed_inventory,
                    unmet_demands=dict(table_demands),
                    records=tuple(all_records),
                    shortage_modal_dismissed=shortage_dismissed,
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
            clear_consumer_demands(ctx, task_id)
        elif table_demands:
            if res_cfg["skip_production_required_orders"]:
                clear_consumer_demands(ctx, task_id)
            else:
                set_consumer_demands(
                    ctx,
                    task_id,
                    table_demands,
                    demand_source="resident",
                )
        else:
            clear_consumer_demands(ctx, task_id)

        ctx.set_module_output(
            self._module_id,
            ResidentFulfillmentResult(
                enabled=True,
                submitted_count=total_submitted_wave,
                orders_completed_today=completed_today,
                daily_cap=daily_cap,
                consumed_inventory=consumed_inventory,
                unmet_demands=dict(table_demands),
                records=tuple(all_records),
                shortage_modal_dismissed=shortage_dismissed,
            ),
        )

        if daily_cap_reached:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="resident_daily_cap_reached",
                    observed_text=f"今日居民订单已满 {completed_today}/{daily_cap}",
                    current_count=completed_today,
                    daily_cap=daily_cap,
                    verified_on_target=entry.verified,
                    source="ui",
                ),
                event=task_event,
            )

        if table_demands or yielded_any or tab_final_short_snaps:
            return build_demand_recheck_waiting_draft(
                ctx,
                yielded=yielded_any,
                wrote_demand_table=bool(
                    table_demands and not res_cfg["skip_production_required_orders"]
                ),
                claimed_made_progress=made_progress,
                action_evidences=action_evidences,
                event=task_event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress and no_change_attempts == 0),
            verified_noop_reason=(
                "4 个居民订单均无法提交（已过滤或低于提交后保留阈值）且无物理缺货待产"
                if (not made_progress and no_change_attempts == 0)
                else ""
            ),
            unmet_goal_without_progress=(not made_progress and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 3),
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
    """居民订单提交后剩余保护阈值连交与模块需求表写表薄宿主模块（ADR-0027 / ADR-0031）。"""

    descriptor = ModuleDescriptor(
        module_id="island.resident",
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
        now_ms = ctx.now_ms()
        res_cfg = ctx.projection.resident
        res: ResidentFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)

        submitted_now = res.submitted_count if res is not None else 0
        today_done = (
            res.orders_completed_today
            if res is not None
            else int(ctx.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        )
        daily_cap = res.daily_cap if res is not None else max(0, int(res_cfg.daily_cap))

        orders_payload: list[dict[str, Any]] = []
        if res is not None:
            for rec in res.records:
                orders_payload.append(
                    {
                        "id": f"res_slot_{rec.slot_index}",
                        "state": "ready" if rec.submitted else "waiting",
                        "stateName": "本轮已交付" if rec.submitted else "留待手动/待补产",
                        "ready": bool(rec.submitted),
                        "reason": (
                            "已按提交后剩余保护阈值交付（未触碰高优禁耗品）"
                            if rec.submitted
                            else (rec.skipped_reason or "留待手动提交")
                        ),
                        "exp": 0,
                        "gold": 0,
                        "requirements": [
                            {"name": name or "未知物资", "count": int(need)}
                            for name, _owned, need in rec.items
                        ],
                        "refreshAt": None,
                    }
                )

        unmet_text = (
            "、".join(f"{k}×{v}" for k, v in (res.unmet_demands if res else {}).items())
            or "无"
        )
        thresh = max(0, int(res_cfg.stock_threshold))
        threshold_text = f"提交后剩余 > {thresh}" if thresh > 0 else "不限保留余量"
        strategy_text = (
            f"{threshold_text}；仅用自由库存不写需求表"
            if res_cfg.skip_production_required_orders
            else f"{threshold_text}；物理缺货自动写入模块需求表"
        )
        kv_list = [
            {"label": "库存保护策略", "value": strategy_text},
            {"label": "待产缺口物资", "value": unmet_text},
        ]

        return CardContribution(
            card_name="居民需求",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": (
                    "success"
                    if submitted_now > 0
                    else ("running" if res_cfg.enabled else "waiting")
                ),
                "title": (
                    f"本轮交付居民订单 {submitted_now} 单（今日累计 {today_done} 单）"
                    if res is not None
                    else ("居民订单已接入" if res_cfg.enabled else "居民订单未开启")
                ),
                "desc": strategy_text,
            },
            header_stats=[
                {
                    "label": "今日已交",
                    "value": f"{today_done}/{daily_cap}" if daily_cap > 0 else str(today_done),
                    "color": "green" if today_done > 0 else "blue",
                },
                {"label": "本轮交付", "value": f"{submitted_now} 单"},
                {
                    "label": "保留阈值",
                    "value": f">{thresh}" if thresh > 0 else "不限",
                },
            ],
            overview={
                "schemaVersion": 1,
                "kind": "resident",
                "serverTime": now_ms // 1000,
                "orders": orders_payload,
            },
            kv_list=kv_list,
        )


__all__ = [
    "DEFAULT_RESIDENT_DAILY_CAP",
    "DEFAULT_RESIDENT_STOCK_THRESHOLD",
    "FACT_FACTORY_SNAPSHOT",
    "IslandResidentDeliverTask",
    "IslandResidentModule",
    "MAX_RESIDENT_LOOP_ITERATIONS",
    "MAX_RESIDENT_RESCAN_PER_TAB",
    "MAX_RESIDENT_SUBMISSIONS_PER_VISIT",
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
