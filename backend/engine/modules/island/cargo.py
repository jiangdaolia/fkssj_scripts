"""贸易订单玩法模块 `island.cargo`（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014）。

职责：
- 声明 3 个独立一等自治任务单元 `island.cargo:berth_1..3`（`demand_source="trade"`, `establishes_reservation=True`,
  `panel_group="island.cargo"`, `preemptible=True`, `requires_facts=("island.factory:snapshot",)`）；
- 完整调度波次中经 `TaskPipelineExecutor` 传入的 `PanelBatchSession` 合并进港并逐泊位独立走完三档正交证据裁决；
  单任务独立运行模式下严格仅操作目标单泊位，绝不越权触碰兄弟泊位；
- 港口面板标题/锚点正交进场验真、装货/收货前后状态跃迁证据、自内向外幂等规范撤退（缺货弹窗→货箱子卡→港口面板）；
- 自报「贸易港口」原生 `CardContribution`（严禁伪造船期 `arrivalAt`）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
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
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.island._fulfillment_helpers import (
    available_stock_for_task,
    sync_context_from_shared_ledger,
)
from backend.engine.modules.island._supply_helpers import (
    live_now_ms,
    parse_duration_seconds,
)
from backend.engine.modules.island._vision_helpers import (
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)
from backend.engine.pipeline_types import (
    TradeBerthSnapshot,
    TradeCrateSnapshot,
    TradeFulfillmentResult,
)
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import green_pixel_ratio, parse_fraction
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 贸易港口专属 ROI 与点击坐标（基准 894×1674，100% 规避 10 类付费硬黑名单）
# ---------------------------------------------------------------------------

TRADE_PORT_SHORTCUT_PT: tuple[float, float] = (65.0, 1010.0)
TRADE_CLOSE_X_PT: tuple[float, float] = (830.0, 255.0)
TRADE_PORT_TITLE_ROI: tuple[int, int, int, int] = (220, 195, 680, 290)
# 装货按钮取上半区 y=1185，与 shortage_modal_buy_diamond (y1=1215) 保持 30px 净空
TRADE_CRATE_LOAD_BTN_PT: tuple[float, float] = (454.0, 1185.0)
TRADE_CRATE_CARD_DISMISS_PT: tuple[float, float] = (447.0, 350.0)
TRADE_CRATE_DETAIL_ROI: tuple[int, int, int, int] = (290, 510, 740, 690)
TRADE_CRATE_XS: tuple[int, int, int, int] = (240, 378, 515, 653)
# (berth_idx, icon_cy, click_y, num_y1, num_y2, claim_pt, btn_roi)
# 泊位 3 货箱点击 y=1200（箱体上半部），严格避开 shortage_modal_buy_diamond (y1=1215)；
# 泊位 3 收货按钮点击 x=640（按钮左半安全区），严格避开扩容后的 resource_storage_fill_all (x1=655)
TRADE_BERTH_SPECS: tuple[
    tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]], ...
] = (
    (1, 412, 412.0, 455, 492, (645.0, 634.0), (590, 598, 810, 670)),
    (2, 823, 823.0, 866, 903, (700.0, 1045.0), (590, 1009, 810, 1081)),
    (3, 1234, 1200.0, 1277, 1314, (640.0, 1456.0), (590, 1420, 810, 1492)),
)

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"


def _settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.post_click_settle_s))
    return max(0.0, float(getattr(ctx, "post_click_settle_s", 0.0)))


def _ship_depart_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.ship_depart_settle_s))
    return max(0.0, float(getattr(ctx, "ship_depart_settle_s", 0.0)))


def _legacy_ctx(ctx: TaskExecutionContext | CycleContext) -> CycleContext | None:
    if hasattr(ctx, "as_legacy_cycle_context"):
        return ctx.as_legacy_cycle_context()
    if isinstance(ctx, CycleContext):
        return ctx
    return None


def _sync_ledger_if_legacy(ctx: TaskExecutionContext | CycleContext) -> None:
    leg = _legacy_ctx(ctx)
    if leg is not None:
        sync_context_from_shared_ledger(leg)


def _sync_daily_ledger(ctx: TaskExecutionContext | CycleContext, updated: Mapping[str, Any]) -> None:
    ctx.daily_ledger = dict(updated)
    leg = _legacy_ctx(ctx)
    if leg is not None:
        leg.daily_ledger = dict(updated)


def _frame_mad(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 255.0
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def _is_clean_hud(ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame) -> bool:
    ports = require_ports(ctx)
    try:
        return bool(ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud)
    except RuntimeError:
        return False


def _match_anchor(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame, anchor_name: str
) -> bool:
    ports = require_ports(ctx)
    match_fn = getattr(ports.vision, "match_ui_anchor", None)
    if not callable(match_fn):
        return False
    try:
        res = match_fn(frame.frame_bgr, anchor_name)
    except (RuntimeError, KeyError):
        return False
    return bool(res is not None and getattr(res, "matched", False))


def _dismiss_shortage_modal(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "task:trade:shortage_modal_close",
) -> bool:
    ports = require_ports(ctx)
    try:
        triggered, _ = ports.vision.detect_shortage_modal(
            frame.frame_bgr, frame_id=frame.frame_id
        )
    except RuntimeError:
        triggered = False
    if not triggered:
        return False
    return click_verified_modal_control(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
        settle_s=_settle_s(ctx),
    )


def _is_trade_enabled(view_or_ctx: Any) -> bool:
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and getattr(proj, "trade", None) is not None:
        return bool(proj.trade.enabled)
    raw_island = view_or_ctx.get_config_slice("island")
    if isinstance(raw_island, Mapping):
        if "cargo" in raw_island:
            return bool(raw_island.get("cargo"))
        trade_sub = raw_island.get("trade")
        if isinstance(trade_sub, Mapping) and "enabled" in trade_sub:
            return bool(trade_sub.get("enabled"))
    return False


def _resolve_daily_load_limit(ctx: TaskExecutionContext | CycleContext) -> int:
    proj = getattr(ctx, "projection", None)
    if proj is not None and getattr(proj, "trade", None) is not None:
        return max(0, int(proj.trade.daily_load_limit))
    raw_island = ctx.get_config_slice("island")
    if isinstance(raw_island, Mapping):
        val = raw_island.get("cargoDailyLoadLimit", 0)
        try:
            return max(0, int(val or 0))
        except (TypeError, ValueError):
            return 0
    return 0


def _consume_trade_stock(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    item_name: str,
    need: int,
) -> int:
    clean_item = str(item_name or "").strip()
    qty = max(0, int(need))
    if not clean_item or qty <= 0:
        return 0
    ledger = getattr(ctx, "ledger", None)
    if ledger is None:
        return 0
    avail = available_stock_for_task(ctx, task_id, "trade", clean_item)
    consumed = min(avail, qty)
    if consumed > 0:
        ledger.record_stock_delta({clean_item: -consumed})
        consumed_by_src = ctx.get_output("_consumed_inventory_by_source")
        if not isinstance(consumed_by_src, dict):
            consumed_by_src = {}
            ctx.set_output("_consumed_inventory_by_source", consumed_by_src)
        src_map = consumed_by_src.setdefault("trade", {})
        src_map[clean_item] = src_map.get(clean_item, 0) + consumed
    return consumed


def _parse_trade_crate_card(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> tuple[str, int | None, int | None]:
    lines = ocr_roi(ctx, frame, TRADE_CRATE_DETAIL_ROI, roi_name="trade_crate_detail")
    item_name = ""
    owned: int | None = None
    need: int | None = None
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        frac = parse_fraction(txt)
        if frac is not None:
            owned, need = frac
        elif not item_name and "需要" not in txt:
            item_name = txt
    return item_name, owned, need


def _parse_berth_idx(task_id: str) -> int:
    try:
        idx = int(str(task_id).rsplit("_", 1)[-1])
    except ValueError as exc:
        raise ValueError(f"非法贸易泊位 task_id: {task_id!r}") from exc
    if idx not in (1, 2, 3):
        raise ValueError(f"非法贸易泊位编号: {idx!r}")
    return idx


def _make_cargo_berth_descriptor(berth_idx: int) -> TaskDescriptor:
    return TaskDescriptor(
        task_id=f"island.cargo:berth_{berth_idx}",
        display_name=f"贸易订单·{berth_idx}号泊位",
        group_display_name="贸易订单",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=10 + berth_idx,
        priority_group="island.cargo",
        panel_group="island.cargo",
        finish_scope=FinishScope.CYCLE,
        demand_source="trade",
        establishes_reservation=True,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "cargo"),
            ("island", "cargoDailyLoadLimit"),
            ("island", "trade"),
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=True,
                description="需要工厂收货与库存快照建立履约账本",
            ),
            FactRequirement(
                fact_key="island.farm:plots",
                hard=False,
                description="软依赖农田收割（若开启则先收割作物入库，关闭/降级不阻塞）",
            ),
            FactRequirement(
                fact_key="island.basic:fixed_reduction",
                hard=False,
                description="软依赖当日固定减时校准（用于秒产与长耗时缺口分账，已校准/未注册不阻塞）",
            ),
            FactRequirement(
                fact_key="island.building:collector",
                hard=False,
                description="软依赖资源收集器（若开启则先收取被动原料，关闭/降级不阻塞）",
            ),
        ),
    )


class IslandCargoBerthTask(BaseAutonomousTask):
    """贸易港口单泊位一等自治任务单元（支持 `panel_group='island.cargo'` 合并进港与单跑严格隔离）。"""

    def __init__(self, berth_index: int, *, module_id: str = "island.cargo") -> None:
        if berth_index not in (1, 2, 3):
            raise ValueError(f"berth_index 必须为 1..3，实际={berth_index!r}")
        self.berth_index = int(berth_index)
        self._module_id = module_id
        self.descriptor = _make_cargo_berth_descriptor(self.berth_index)

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_trade_enabled(view):
            return TaskEligibility.disabled("网页配置开关未开启")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)
        safe_click(
            ctx,
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="task:trade:open_port",
            settle_s=wait_s,
        )
        port_frame = capture_frame(ctx)

        if _is_clean_hud(ctx, port_frame):
            return EntryVerificationResult.failed(
                "贸易港口面板未打开（点击入口后仍停留在主界面）",
                target_name="贸易港口",
                frame_id=port_frame.frame_id,
            )

        matched_anchors: list[str] = []
        if _match_anchor(ctx, port_frame, "trade_close_x"):
            matched_anchors.append("trade_close_x")

        title_lines = ocr_roi(ctx, port_frame, TRADE_PORT_TITLE_ROI, roi_name="trade_port_title")
        title_text = " ".join(line.text.strip() for line in title_lines if line.text.strip())
        title_matched = any(kw in title_text for kw in ("贸易", "港口", "订单", "货轮", "船"))

        # 正交复核目标泊位按钮 OCR
        target_spec = next(s for s in TRADE_BERTH_SPECS if s[0] == self.berth_index)
        probe_lines = ocr_roi(
            ctx, port_frame, target_spec[6], roi_name=f"trade_berth_{self.berth_index}_btn"
        )
        probe_text = " ".join(line.text.strip() for line in probe_lines if line.text.strip())
        btn_matched = any(kw in probe_text for kw in ("交货", "收货", "返回", ":"))

        if not matched_anchors and not title_matched and not btn_matched:
            return EntryVerificationResult.failed(
                "未命中贸易港口关闭锚点、标题或有效泊位按钮，目标界面正交验真失败",
                target_name="贸易港口",
                ocr_summary=title_text or probe_text,
                frame_id=port_frame.frame_id,
            )

        panel_state: dict[str, Any] = {
            "port_frame": port_frame,
            "latest_port_frame": port_frame,
            "card_open": False,
            "probed_btn_text": {self.berth_index: probe_text} if probe_text else {},
        }
        if session is not None and hasattr(session, "shared_state"):
            session.shared_state.update(panel_state)

        return EntryVerificationResult.ok(
            target_name="贸易港口",
            matched_anchors=tuple(matched_anchors),
            ocr_summary=title_text or probe_text,
            frame_id=port_frame.frame_id,
            panel_session=panel_state,
        )

    def _resolve_target_berth_indices(self, session: Any) -> set[int]:
        """严格遵循 PanelBatchSession：单跑模式只操作自身单泊位，绝不触碰兄弟泊位。"""
        if (
            session is not None
            and getattr(session, "allow_panel_batch", False)
            and getattr(session, "all_task_ids", None)
        ):
            allowed: set[int] = set()
            for tid in session.all_task_ids:
                try:
                    allowed.add(_parse_berth_idx(tid))
                except ValueError:
                    continue
            if allowed:
                return allowed
        return {self.berth_index}

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)
        depart_s = _ship_depart_settle_s(ctx)
        _sync_ledger_if_legacy(ctx)

        daily_limit = _resolve_daily_load_limit(ctx)
        now_ms = live_now_ms(ctx)
        if ctx.sink is not None:
            persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
            _sync_daily_ledger(ctx, persisted_ledger)
        daily_loads_used = int(ctx.daily_ledger.get("cargoLoadsCompleted", 0) or 0)

        target_berths = self._resolve_target_berth_indices(session)
        panel_state: dict[str, Any] = (
            session.shared_state
            if (session is not None and isinstance(getattr(session, "shared_state", None), dict))
            else (dict(entry.panel_session) if isinstance(entry.panel_session, Mapping) else {})
        )
        port_frame: CapturedFrame = (
            panel_state["port_frame"]
            if isinstance(panel_state.get("port_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        probed_btn_cache: dict[int, str] = dict(panel_state.get("probed_btn_text") or {})
        shortage_dismissed = 1 if _dismiss_shortage_modal(ctx, port_frame) else 0

        prev_trade: TradeFulfillmentResult | None = ctx.get_module_output(self._module_id)
        prev_berths: dict[int, TradeBerthSnapshot] = (
            {b.berth_index: b for b in prev_trade.berths} if prev_trade is not None else {}
        )

        docked_candidates: list[tuple[int, int, int, float, list[tuple[int, int, str, float]]]] = []
        berth_results: dict[int, TradeBerthSnapshot] = dict(prev_berths)
        berth_drafts: dict[str, TaskExecutionDraft] = {}
        crates_loaded_this_visit = 0
        claimed_any = False
        departed_berths_now: list[int] = []
        preempted_now = False

        # Step 1: 严格仅巡检 target_berths（单跑下仅 1 个泊位；波次合并下为所有 READY 泊位）
        for berth_idx, icon_cy, click_y, ny1, ny2, claim_pt, btn_roi in TRADE_BERTH_SPECS:
            if berth_idx not in target_berths:
                continue
            berth_tid = f"island.cargo:berth_{berth_idx}"
            try:
                if berth_idx in probed_btn_cache and probed_btn_cache[berth_idx]:
                    btn_text = probed_btn_cache[berth_idx]
                else:
                    btn_lines = ocr_roi(
                        ctx, port_frame, btn_roi, roi_name=f"trade_berth_{berth_idx}_btn"
                    )
                    btn_text = "".join(line.text for line in btn_lines)

                is_returning = ("返回" in btn_text) or (
                    ":" in btn_text and "交货" not in btn_text and "收货" not in btn_text
                )
                if is_returning:
                    rem_secs = parse_duration_seconds(btn_text)
                    cur_ts = live_now_ms(ctx)
                    arr_ms = (cur_ts + rem_secs * 1000) if rem_secs > 0 else None
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="returning",
                        arrival_at_ms=arr_ms,
                    )
                    if rem_secs > 0 and arr_ms is not None:
                        berth_drafts[berth_tid] = TaskExecutionDraft.waiting_schedule(
                            arr_ms,
                            persistent=False,
                            wait_summary=f"货船返航途中（剩余约 {max(1, (rem_secs + 59) // 60)} 分钟）",
                            claimed_made_progress=False,
                        )
                    else:
                        berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=False,
                            verified_noop=True,
                            verified_noop_reason=f"{berth_idx}号泊位货船返航中（无具体倒计时）",
                        )
                    continue

                if "收货" in btn_text:
                    before_btn_crop = crop_ref(port_frame.frame_bgr, *btn_roi)
                    safe_click(
                        ctx,
                        claim_pt[0],
                        claim_pt[1],
                        label=f"task:trade:claim_berth_{berth_idx}",
                        safe_radius_px=6.0,
                        settle_s=wait_s,
                    )
                    post_claim = capture_frame(ctx)
                    panel_state["latest_port_frame"] = post_claim
                    after_btn_lines = ocr_roi(
                        ctx, post_claim, btn_roi, roi_name=f"trade_berth_{berth_idx}_btn"
                    )
                    after_btn_text = "".join(line.text for line in after_btn_lines)
                    after_btn_crop = crop_ref(post_claim.frame_bgr, *btn_roi)
                    btn_mad = _frame_mad(before_btn_crop, after_btn_crop)
                    claim_verified = bool(
                        ("收货" not in after_btn_text) or btn_mad >= 3.0
                    )
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="claim",
                        claimed_reward=claim_verified,
                    )
                    if ctx.ledger is not None:
                        ctx.ledger.revoke_task_demands(berth_tid)
                    if claim_verified:
                        claimed_any = True
                        berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=True,
                            action_evidences=(
                                ActionEvidence(
                                    kind="trade_berth_claim",
                                    summary=f"{berth_idx}号泊位收货领奖成功",
                                    before=btn_text,
                                    after=after_btn_text or f"mad={btn_mad:.1f}",
                                    delta=1,
                                    verified=True,
                                    frame_id=post_claim.frame_id,
                                ),
                            ),
                        )
                    else:
                        berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=False,
                            unmet_goal_without_progress=True,
                            no_change_attempts=1,
                        )
                    if ctx.should_preempt():
                        preempted_now = True
                        break
                    continue

                parsed_urgency = parse_duration_seconds(btn_text)
                urgency_secs = parsed_urgency if parsed_urgency > 0 else 999_999_999

                crate_states: list[tuple[int, int, str, float]] = []
                missing = 0
                for c_idx, cx in enumerate(TRADE_CRATE_XS):
                    icon_roi = crop_ref(
                        port_frame.frame_bgr, cx - 42, icon_cy - 42, cx + 42, icon_cy + 42
                    )
                    num_roi = crop_ref(port_frame.frame_bgr, cx - 40, ny1, cx + 40, ny2)
                    icon_green = green_pixel_ratio(icon_roi)
                    if icon_green > 0.14:
                        st = "loaded"
                    elif green_pixel_ratio(num_roi) > 0.015:
                        st = "ready"
                        missing += 1
                    else:
                        st = "shortage"
                        missing += 1
                    crate_states.append((c_idx, cx, st, icon_green))
                docked_candidates.append(
                    (missing, urgency_secs, berth_idx, click_y, crate_states)
                )
            except FATAL_PASSTHROUGH_EXCEPTIONS:
                raise
            except Exception as exc:
                if ctx.ledger is not None:
                    ctx.ledger.revoke_task_demands(berth_tid)
                berth_drafts[berth_tid] = TaskExecutionDraft.degraded(
                    str(exc) or type(exc).__name__
                )

        # 三船同档按「少缺箱优先 -> 剩余时间更紧迫 -> 泊位号升序」排序处理与分配预留
        docked_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        if not preempted_now:
            for missing_initial, urgency_secs, berth_idx, click_y, crate_states in docked_candidates:
                berth_tid = f"island.cargo:berth_{berth_idx}"
                icon_cy = next(s[1] for s in TRADE_BERTH_SPECS if s[0] == berth_idx)
                crate_snaps: list[TradeCrateSnapshot] = []
                berth_evidences: list[ActionEvidence] = []
                loaded_in_berth = 0
                no_change_in_berth = 0
                remaining_missing = missing_initial
                still_unloaded_needs: dict[str, int] = {}
                card_open = False
                berth_preempted_midway = False

                try:
                    unloaded = [c for c in crate_states if c[2] != "loaded"]
                    unloaded.sort(key=lambda c: (0 if c[2] == "ready" else 1, c[0]))

                    for c_idx, _cx, st, _g in crate_states:
                        if st == "loaded":
                            crate_snaps.append(
                                TradeCrateSnapshot(crate_index=c_idx, state="loaded")
                            )

                    for pos_idx, (c_idx, cx, _st, before_icon_green) in enumerate(unloaded):
                        safe_click(
                            ctx,
                            float(cx),
                            click_y,
                            label=f"task:trade:open_crate_b{berth_idx}_c{c_idx}",
                            safe_radius_px=4.0,
                            settle_s=wait_s,
                        )
                        card_open = True
                        panel_state["card_open"] = True
                        card_frame = capture_frame(ctx)
                        if _dismiss_shortage_modal(ctx, card_frame):
                            card_open = False
                            panel_state["card_open"] = False
                            shortage_dismissed += 1
                            ctx.report_shortage_modal(task_id=berth_tid)
                            crate_snaps.append(
                                TradeCrateSnapshot(crate_index=c_idx, state="shortage")
                            )
                            continue

                        item_name, owned, need = _parse_trade_crate_card(ctx, card_frame)
                        if item_name and owned is not None:
                            ctx.observe_live_stock(item_name, owned)
                            _sync_ledger_if_legacy(ctx)

                        avail = (
                            available_stock_for_task(ctx, berth_tid, "trade", item_name)
                            if item_name
                            else 0
                        )
                        can_load = (
                            bool(item_name)
                            and owned is not None
                            and need is not None
                            and need > 0
                            and owned >= need
                            and avail >= need
                            and (daily_limit == 0 or daily_loads_used < daily_limit)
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
                            if _dismiss_shortage_modal(ctx, post_frame):
                                card_open = False
                                panel_state["card_open"] = False
                                shortage_dismissed += 1
                                ctx.report_shortage_modal(item_name, task_id=berth_tid)
                                still_unloaded_needs[item_name] = (
                                    still_unloaded_needs.get(item_name, 0) + need
                                )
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

                            # 正交装货状态跃迁证据：绿勾像素上升 或 货箱子卡关闭（画面相对 card_frame 显著变化）
                            after_icon_roi = crop_ref(
                                post_frame.frame_bgr,
                                cx - 42,
                                icon_cy - 42,
                                cx + 42,
                                icon_cy + 42,
                            )
                            after_icon_green = green_pixel_ratio(after_icon_roi)
                            green_increased = (
                                after_icon_green > 0.14
                                and after_icon_green > before_icon_green + 0.03
                            )
                            card_to_port_mad = _frame_mad(card_frame.frame_bgr, post_frame.frame_bgr)
                            load_verified = bool(green_increased or card_to_port_mad >= 3.0)

                            if not load_verified:
                                # 点击装货后毫无变化：严禁扣库存/写台账/置 made_progress=True！
                                no_change_in_berth += 1
                                safe_click(
                                    ctx,
                                    TRADE_CRATE_CARD_DISMISS_PT[0],
                                    TRADE_CRATE_CARD_DISMISS_PT[1],
                                    label=f"task:trade:dismiss_crate_nochange_b{berth_idx}_c{c_idx}",
                                    safe_radius_px=6.0,
                                    settle_s=wait_s,
                                )
                                card_open = False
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

                            card_open = False
                            panel_state["card_open"] = False
                            _consume_trade_stock(ctx, berth_tid, item_name, need)
                            crates_loaded_this_visit += 1
                            daily_loads_used += 1
                            loaded_in_berth += 1
                            remaining_missing = max(0, remaining_missing - 1)
                            if ctx.sink is not None:
                                updated_ledger = await ctx.sink.update_daily_ledger(
                                    ctx.account_id,
                                    cargo_loads_delta=1,
                                    now_ms=live_now_ms(ctx),
                                )
                                _sync_daily_ledger(ctx, updated_ledger)
                            else:
                                updated_mem = dict(ctx.daily_ledger)
                                updated_mem["cargoLoadsCompleted"] = daily_loads_used
                                _sync_daily_ledger(ctx, updated_mem)
                            berth_evidences.append(
                                ActionEvidence(
                                    kind="trade_crate_loaded",
                                    summary=f"{berth_idx}号泊位装货 {item_name}×{need}",
                                    before={"owned": owned, "green": round(before_icon_green, 3)},
                                    after={
                                        "owned": max(0, owned - need),
                                        "green": round(after_icon_green, 3),
                                    },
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
                            if remaining_missing == 0:
                                departed_berths_now.append(berth_idx)
                                if depart_s > 0.0:
                                    sleep_interruptible(ctx, depart_s)

                            if ctx.should_preempt():
                                preempted_now = True
                                if pos_idx < len(unloaded) - 1:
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
                            card_open = False
                            panel_state["card_open"] = False
                            if item_name and need is not None and need > 0:
                                still_unloaded_needs[item_name] = (
                                    still_unloaded_needs.get(item_name, 0) + need
                                )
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
                            if ctx.should_preempt():
                                preempted_now = True
                                if pos_idx < len(unloaded) - 1:
                                    berth_preempted_midway = True
                                break

                    crate_snaps.sort(key=lambda c: c.crate_index)
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="docked",
                        missing_crates=remaining_missing,
                        crates=tuple(crate_snaps),
                        loaded_count=loaded_in_berth,
                        ship_departed=(missing_initial > 0 and remaining_missing == 0),
                    )

                    if berth_preempted_midway:
                        berth_drafts[berth_tid] = TaskExecutionDraft.preempted(
                            claimed_made_progress=(loaded_in_berth > 0),
                            action_evidences=tuple(berth_evidences),
                            resume_context={"berth_index": berth_idx},
                        )
                        break

                    if remaining_missing == 0:
                        if ctx.ledger is not None:
                            ctx.ledger.revoke_task_demands(berth_tid)
                        berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=(loaded_in_berth > 0),
                            action_evidences=tuple(berth_evidences),
                            verified_noop=(loaded_in_berth == 0 and no_change_in_berth == 0),
                            verified_noop_reason=(
                                f"{berth_idx}号泊位货箱已满无需装货"
                                if (loaded_in_berth == 0 and no_change_in_berth == 0)
                                else ""
                            ),
                        )
                    elif (
                        still_unloaded_needs
                        and (daily_limit == 0 or daily_loads_used < daily_limit)
                        and ctx.ledger is not None
                    ):
                        ctx.ledger.set_task_demands(
                            berth_tid,
                            still_unloaded_needs,
                            establishes_reservation=True,
                            require_full_completion=True,
                            reservation_rank_key=(
                                remaining_missing,
                                urgency_secs,
                                berth_idx,
                            ),
                        )
                        berth_drafts[berth_tid] = TaskExecutionDraft.waiting_resource(
                            claimed_made_progress=(loaded_in_berth > 0),
                            action_evidences=tuple(berth_evidences),
                            unmet_goal_without_progress=(
                                loaded_in_berth == 0 and no_change_in_berth > 0
                            ),
                            no_change_attempts=no_change_in_berth,
                        )
                    else:
                        if ctx.ledger is not None:
                            ctx.ledger.revoke_task_demands(berth_tid)
                        berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=(loaded_in_berth > 0),
                            action_evidences=tuple(berth_evidences),
                            verified_noop=(loaded_in_berth == 0 and no_change_in_berth == 0),
                            verified_noop_reason=(
                                f"{berth_idx}号泊位当前无可执行装货"
                                if (loaded_in_berth == 0 and no_change_in_berth == 0)
                                else ""
                            ),
                            unmet_goal_without_progress=(
                                loaded_in_berth == 0 and no_change_in_berth > 0
                            ),
                            no_change_attempts=no_change_in_berth,
                        )

                    if preempted_now:
                        break
                except FATAL_PASSTHROUGH_EXCEPTIONS:
                    raise
                except Exception as exc:
                    if card_open:
                        safe_click(
                            ctx,
                            TRADE_CRATE_CARD_DISMISS_PT[0],
                            TRADE_CRATE_CARD_DISMISS_PT[1],
                            label=f"task:trade:dismiss_crate_on_error_b{berth_idx}",
                            safe_radius_px=6.0,
                            settle_s=wait_s,
                        )
                        panel_state["card_open"] = False
                    if ctx.ledger is not None:
                        ctx.ledger.revoke_task_demands(berth_tid)
                    berth_drafts[berth_tid] = TaskExecutionDraft.degraded(
                        str(exc) or type(exc).__name__
                    )

        _sync_ledger_if_legacy(ctx)
        agg_reserved: dict[str, int] = {}
        agg_unmet: dict[str, int] = {}
        if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
            plan = ctx.ledger.gap_plan
            for idx in (1, 2, 3):
                btid = f"island.cargo:berth_{idx}"
                for it, q in plan.reservations_by_source.get(btid, {}).items():
                    agg_reserved[it] = agg_reserved.get(it, 0) + int(q)
                for it, q in plan.unmet_by_source.get(btid, {}).items():
                    agg_unmet[it] = agg_unmet.get(it, 0) + int(q)

        prev_loaded = prev_trade.crates_loaded_now if prev_trade is not None else 0
        ordered_berths = tuple(
            berth_results[idx] for idx in sorted(berth_results.keys())
        )
        ctx.set_module_output(
            self._module_id,
            TradeFulfillmentResult(
                enabled=True,
                berths=ordered_berths,
                crates_loaded_now=prev_loaded + crates_loaded_this_visit,
                daily_loads_used=daily_loads_used,
                daily_load_limit=daily_limit,
                unmet_demands=agg_unmet,
                reserved_inventory=agg_reserved,
                shortage_modal_dismissed=shortage_dismissed,
            ),
        )

        made_any_progress = (crates_loaded_this_visit > 0) or claimed_any
        task_event = (
            TaskEventContribution(
                module="贸易港口",
                title="贸易订单港口巡检与装船",
                desc=(
                    f"贸易装船 {crates_loaded_this_visit} 箱"
                    + (f"（发船 {len(departed_berths_now)} 艘）" if departed_berths_now else "")
                ),
                status="success",
                meta={
                    "tradeCratesLoaded": crates_loaded_this_visit,
                    "tradeBerthsDeparted": list(departed_berths_now),
                },
            )
            if made_any_progress
            else None
        )

        primary_tid = self.descriptor.task_id
        peer_drafts = {tid: d for tid, d in berth_drafts.items() if tid != primary_tid}
        primary = berth_drafts.get(primary_tid)
        if primary is None:
            if preempted_now:
                return TaskExecutionDraft.preempted(
                    claimed_made_progress=False,
                    event=task_event,
                    peer_drafts=peer_drafts,
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="主泊位本轮无动作",
                event=task_event,
                peer_drafts=peer_drafts,
            )

        return TaskExecutionDraft(
            status=primary.status,
            finish_scope=primary.finish_scope,
            claimed_made_progress=primary.claimed_made_progress,
            action_evidences=primary.action_evidences,
            daily_exhaustion=primary.daily_exhaustion,
            verified_noop=primary.verified_noop,
            verified_noop_reason=primary.verified_noop_reason,
            unmet_goal_without_progress=primary.unmet_goal_without_progress,
            no_change_attempts=primary.no_change_attempts,
            no_change_limit_hit=primary.no_change_limit_hit,
            wake_at_ms=primary.wake_at_ms,
            persistent_schedule=primary.persistent_schedule,
            wait_summary=primary.wait_summary,
            error_reason=primary.error_reason,
            event=task_event,
            resume_context=dict(primary.resume_context),
            peer_drafts=peer_drafts,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = reason
        if ctx.ports is None:
            return
        wait_s = _settle_s(ctx)
        panel_state: dict[str, Any] = (
            session.shared_state
            if (session is not None and isinstance(getattr(session, "shared_state", None), dict))
            else {}
        )
        for step_idx in range(4):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            # 1. 优先消解缺货弹窗
            if _dismiss_shortage_modal(ctx, frame, label=f"task:trade:withdraw_shortage_{step_idx}"):
                continue
            # 2. 若货箱子卡打开，先关闭子卡
            if panel_state.get("card_open"):
                safe_click(
                    ctx,
                    TRADE_CRATE_CARD_DISMISS_PT[0],
                    TRADE_CRATE_CARD_DISMISS_PT[1],
                    label=f"task:trade:withdraw_dismiss_card_{step_idx}",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                panel_state["card_open"] = False
                continue
            # 3. 实时帧签发 trade_close_x 关闭港口面板
            closed = click_verified_modal_control(
                ctx,
                frame,
                anchor_name="trade_close_x",
                expected_pt=TRADE_CLOSE_X_PT,
                panel_verified=True,
                label=(
                    f"task:trade:close_port_{step_idx}"
                    if step_idx > 0
                    else "task:trade:close_port"
                ),
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            if closed:
                continue
            # 4. 兜底轻点货箱子卡关闭位再重试
            safe_click(
                ctx,
                TRADE_CRATE_CARD_DISMISS_PT[0],
                TRADE_CRATE_CARD_DISMISS_PT[1],
                label=f"task:trade:withdraw_dismiss_fallback_{step_idx}",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )


class IslandCargoModule(BaseGameplayModule):
    """贸易港口三泊位货轮订单消费履约薄宿主模块。"""

    descriptor = ModuleDescriptor(
        module_id="island.cargo",
        domain="island",
        target_card="贸易港口",
        priority=10,
        demand_source="trade",
        establishes_reservation=True,
    )
    tasks = tuple(_make_cargo_berth_descriptor(idx) for idx in (1, 2, 3))

    def __init__(self) -> None:
        self._units: tuple[IslandCargoBerthTask, ...] = tuple(
            IslandCargoBerthTask(idx, module_id=self.descriptor.module_id) for idx in (1, 2, 3)
        )
        self._units_by_id: dict[str, IslandCargoBerthTask] = {
            u.descriptor.task_id: u for u in self._units
        }

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self._units

    def on_guard_recovered(
        self,
        ctx: CycleContext,
        *,
        clear_ephemeral_schedules: bool = False,
    ) -> None:
        """人工中断恢复时清除贸易港口卡片上下文中的单船内存返航倒计时。"""
        if not clear_ephemeral_schedules:
            return
        prev_trade = ctx.get_module_output(self.descriptor.module_id)
        if not isinstance(prev_trade, TradeFulfillmentResult) or not prev_trade.berths:
            return
        from dataclasses import replace

        cleaned_berths = tuple(
            replace(b, arrival_at_ms=None) if b.arrival_at_ms is not None else b
            for b in prev_trade.berths
        )
        ctx.set_module_output(
            self.descriptor.module_id,
            replace(prev_trade, berths=cleaned_berths),
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        trade: TradeFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)

        total_loaded = trade.crates_loaded_now if trade is not None else 0
        daily_limit = ctx.projection.trade.daily_load_limit
        daily_used = int(ctx.daily_ledger.get("cargoLoadsCompleted", 0) or 0)
        if trade is not None:
            daily_used = max(daily_used, trade.daily_loads_used)

        ships_payload: list[dict[str, Any]] = []
        if trade is not None:
            for berth in trade.berths:
                departed = bool(berth.ship_departed)
                if departed:
                    state_name = "本轮已装满发船"
                elif berth.state == "returning":
                    state_name = "返航途中"
                elif berth.state == "claim":
                    state_name = "待领取航行奖励"
                else:
                    state_name = f"在港装船（缺 {berth.missing_crates} 箱）"
                ships_payload.append(
                    {
                        "id": f"berth_{berth.berth_index}",
                        "state": "departed" if departed else berth.state,
                        "stateName": state_name,
                        "arrivalAt": None if departed else berth.arrival_at_ms,
                        "products": [
                            {
                                "name": c.item_name or f"货箱#{c.crate_index}",
                                "count": int(c.need or 0),
                            }
                            for c in berth.crates
                            if c.item_name
                        ],
                    }
                )

        live_reserved = dict(trade.reserved_inventory) if trade is not None else {}
        live_unmet = dict(trade.unmet_demands) if trade is not None else {}
        if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
            plan = ctx.ledger.gap_plan
            live_reserved = {}
            live_unmet = {}
            for idx in (1, 2, 3):
                btid = f"island.cargo:berth_{idx}"
                for it, q in plan.reservations_by_source.get(btid, {}).items():
                    live_reserved[it] = live_reserved.get(it, 0) + int(q)
                for it, q in plan.unmet_by_source.get(btid, {}).items():
                    live_unmet[it] = live_unmet.get(it, 0) + int(q)

        reserved_text = "、".join(f"{k}×{v}" for k, v in live_reserved.items()) or "无"
        unmet_text = "、".join(f"{k}×{v}" for k, v in live_unmet.items()) or "无"
        kv_list = [
            {
                "label": "每日装货上限",
                "value": (
                    f"{daily_used}/{daily_limit}"
                    if daily_limit > 0
                    else f"{daily_used} 次（不限）"
                ),
            },
            {"label": "当前库存预留", "value": reserved_text},
            {"label": "待补产货箱缺口", "value": unmet_text},
        ]

        departed_any = trade is not None and any(b.ship_departed for b in trade.berths)
        return CardContribution(
            card_name="贸易港口",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": (
                    "success"
                    if total_loaded > 0
                    else ("running" if ctx.projection.trade.enabled else "waiting")
                ),
                "title": (
                    f"贸易港口本轮装船 {total_loaded} 箱（今日累计 {daily_used} 次）"
                    if trade is not None
                    else ("贸易订单已接入" if ctx.projection.trade.enabled else "贸易订单未开启")
                ),
                "desc": (
                    f"已锁定库存预留：{reserved_text} · 缺口：{unmet_text}"
                    if trade is not None
                    else (
                        f"每日装货上限：{daily_limit} 次"
                        if daily_limit > 0
                        else "每日装货上限：不限"
                    )
                ),
            },
            header_stats=[
                {
                    "label": "今日装货",
                    "value": f"{daily_used}/{daily_limit}" if daily_limit > 0 else f"{daily_used} 次",
                    "color": "green" if total_loaded > 0 else "blue",
                },
                {"label": "本轮装船", "value": f"{total_loaded} 箱"},
                {
                    "label": "回头交单",
                    "value": "已发船" if departed_any else "未触发",
                },
            ],
            overview={
                "schemaVersion": 1,
                "kind": "cargo",
                "serverTime": now_ms // 1000,
                "ships": ships_payload,
            },
            kv_list=kv_list,
        )


__all__ = [
    "FACT_FACTORY_SNAPSHOT",
    "IslandCargoBerthTask",
    "IslandCargoModule",
    "TRADE_BERTH_SPECS",
    "TRADE_CLOSE_X_PT",
    "TRADE_CRATE_CARD_DISMISS_PT",
    "TRADE_CRATE_DETAIL_ROI",
    "TRADE_CRATE_LOAD_BTN_PT",
    "TRADE_CRATE_XS",
    "TRADE_PORT_SHORTCUT_PT",
    "TRADE_PORT_TITLE_ROI",
]
