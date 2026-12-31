"""贸易订单玩法模块 `island.cargo`（ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014 / ADR-0022 / ADR-0027）。

职责：
- 声明 3 个独立一等自治任务单元 `island.cargo:berth_1..3`（`demand_source="trade"`, `establishes_reservation=True`,
  `panel_group="island.cargo"`, `preemptible=True`；全部前置事实均为软依赖，支持未开工厂独立单跑）；
- 稳态下借助干净 HUD 左侧 `GO!` 快捷图标亮绿勾 `✔` 零点击短路（冷启动首轮与人工退让恢复后必进港全量建账）；
- 泊位四态整行 OCR 识别（返航居中倒计时 / 待收货 / 在港待装 / 未解锁静默跳过），收货经安全空白点关闭「恭喜获得」并原地接管新船；
- 默认主路径（贸易排最高优或无严格更高优有效需求行）走「两段式全部交货」（1 键批量装船 + 剩余缺货箱触发「所需产品不足」
  一屏读取 179 项官方词典净缺额并按过渡口径写入 `ModuleDemandTable`，发船后原地重读返航倒计时挂入 `waiting_schedule`）；
- 当 `ModuleDemandTable` 存在严格高于 `"trade"` 优先级的有效需求行（禁耗品集合非空）时，自动回退为标准化大绿勾双判 +
  单箱详情卡核验并跳过高优禁耗品，将未装缺货或礼让箱的完整总需量写入 `ModuleDemandTable`；
- 缺货或礼让退出挂入非持久化 `waiting_schedule`（复用 `basic.reconnectInterval`，存在在途返航船时取
  `min(earliest_return_ms, now_ms + cooldown_ms)`；仅在途返航无待装缺货时仍严格按返航倒计时唤醒）；
- 未知秒装货箱不标脏清空工厂进度账本动态层（协同 ADR-0016 / ADR-0020）；已知需求品凑齐装船时同步物理库存与工厂进度账本。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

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
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.island._cargo_card import (
    aggregate_cargo_ledger_totals,
    build_trade_port_card,
)
from backend.engine.modules.island._cargo_fallback import execute_single_crate_fallback
from backend.engine.modules.island._cargo_whole_ship import (
    evaluate_whole_ship_pre_submit,
    has_pending_transient_unresolved_retry,
)
from backend.engine.modules.island._cargo_vision import (
    TRADE_BERTH_BAND_ROIS,
    TRADE_BERTH_SPECS,
    TRADE_CLOSE_X_PT,
    TRADE_CONGRATS_DISMISS_PT,
    TRADE_CONGRATS_HINT_ROI,
    TRADE_CONGRATS_TITLE_ROI,
    TRADE_CRATE_CARD_DISMISS_PT,
    TRADE_CRATE_DETAIL_ROI,
    TRADE_CRATE_LOAD_BTN_PT,
    TRADE_CRATE_XS,
    TRADE_PORT_GO_BADGE_GREEN_THRESHOLD,
    TRADE_PORT_GO_BADGE_ROI,
    TRADE_PORT_SHORTCUT_PT,
    TRADE_PORT_TITLE_ROI,
    TRADE_SHORTAGE_LIST_ROI,
    _classify_berth_state,
    _close_shortage_modal_verified,
    _dismiss_congrats_modal_if_present,
    _dismiss_shortage_modal,
    _is_congrats_modal,
    _is_shortage_modal_open,
    _is_trade_enabled,
    _load_all_settle_s,
    _parse_berth_idx,
    _resolve_daily_load_limit,
    _ship_depart_settle_s,
    count_checked_crates,
    has_trade_port_go_badge,
    is_trade_crate_checked,
    parse_shortage_modal_deficits,
)
from backend.engine.modules.island._shortage_modal import read_shortage_modal_deficits
from backend.engine.modules.island._fulfillment_helpers import (
    build_demand_recheck_waiting_draft,
    clear_consumer_demands,
    compute_consumer_forbidden_items,
    record_consumer_stock_spent,
    resolve_demand_recheck_cooldown_ms,
    resolve_demand_table,
    set_consumer_demands,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    click_verified_modal_control,
    frame_mad as _frame_mad,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.engine.pipeline_types import (
    TradeBerthSnapshot,
    TradeFulfillmentResult,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
_PORT_CALIBRATED_OUTPUT_KEY: str = "_trade_port_baseline_calibrated"
_PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY: str = "_trade_port_baseline_day_key"


def _berth_return_cooldown_key(berth_idx: int) -> str:
    return f"berth_{int(berth_idx)}_return_at"


def _read_stored_berth_return_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    berth_idx: int,
) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    cooldowns = runtime_state.get("cooldowns")
    if not isinstance(cooldowns, Mapping):
        return None
    raw = cooldowns.get(f"{module_id}:{_berth_return_cooldown_key(berth_idx)}")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _make_persist_berth_return_commit(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    berth_idx: int,
    arrival_at_ms: int,
):
    async def _commit() -> None:
        if (
            ctx.sink is not None
            and hasattr(ctx.sink, "update_module_cooldowns")
            and hasattr(ctx, "update_module_cooldowns")
        ):
            await ctx.update_module_cooldowns(
                module_id,
                {_berth_return_cooldown_key(berth_idx): int(arrival_at_ms)},
            )

    return _commit


async def _clear_stored_berth_return_if_present(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    berth_idx: int,
) -> None:
    if (
        ctx.dry_run
        or ctx.sink is None
        or getattr(ctx.sink, "store", None) is None
        or not hasattr(ctx.sink, "update_module_cooldowns")
        or not hasattr(ctx, "get_module_cooldowns")
    ):
        return
    key = _berth_return_cooldown_key(berth_idx)
    if key in ctx.get_module_cooldowns(module_id):
        await ctx.update_module_cooldowns(module_id, {key: None})


def _build_trade_modal_table_demands(
    ctx: TaskExecutionContext,
    deficits: Mapping[str, int],
) -> dict[str, int]:
    """贸易一键装货缺货弹窗过渡口径：已知物理库存时按 `stock + deficit` 折算总需量，未知则写 `deficit`。"""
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


def _earliest_returning_arrival_ms(
    berths: Mapping[int, TradeBerthSnapshot],
    *,
    now_ms: int,
) -> int | None:
    arrivals = [
        int(b.arrival_at_ms)
        for b in berths.values()
        if b.state == "returning" and b.arrival_at_ms is not None and int(b.arrival_at_ms) > now_ms
    ]
    return min(arrivals) if arrivals else None


def _clamp_docked_waiting_schedules_to_return(
    berth_results: Mapping[int, TradeBerthSnapshot],
    berth_drafts: dict[str, TaskExecutionDraft],
    *,
    now_ms: int,
) -> None:
    """若港口存在在途返航货轮，将在港缺货/礼让泊位的定时重检唤醒点钳位为 `min(earliest_return_ms, wake_at_ms)`。"""
    earliest_return_ms = _earliest_returning_arrival_ms(berth_results, now_ms=now_ms)
    if earliest_return_ms is None:
        return
    for b_idx, snap in berth_results.items():
        if snap.state != "docked":
            continue
        btid = f"island.cargo:berth_{b_idx}"
        draft = berth_drafts.get(btid)
        if (
            draft is not None
            and draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
            and draft.wake_at_ms is not None
            and draft.wake_at_ms > earliest_return_ms
        ):
            berth_drafts[btid] = replace(draft, wake_at_ms=earliest_return_ms)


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
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=(
            "island.cargo",
            "island.cargoDailyLoadLimit",
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=False,
                description="软依赖工厂收货与库存快照（未开工厂或单跑不阻塞，由实机面板实时裁决）",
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
        stored_return_ms = _read_stored_berth_return_ms(
            view.runtime_state,
            self._module_id,
            self.berth_index,
        )
        if stored_return_ms is not None and view.now_ms < stored_return_ms:
            return TaskEligibility.waiting_schedule(
                stored_return_ms,
                reason="cargo_berth_returning",
                persistent=True,
            )
        return TaskEligibility.runnable()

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

    def _can_zero_click_short_circuit(
        self,
        ctx: TaskExecutionContext,
        *,
        target_berths: set[int],
        hud_frame: CapturedFrame | None,
    ) -> tuple[bool, str]:
        """稳态下根据主界面 `GO!` 绿勾判断是否可直接 0 点击短路跳过进港（ADR-0022）。"""
        if hud_frame is None or not bool(ctx.get_output(_PORT_CALIBRATED_OUTPUT_KEY)):
            return False, ""
        current_day_key = str(getattr(ctx, "day_key", "") or "").strip()
        calibrated_day_key = str(
            ctx.get_output(_PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY) or ""
        ).strip()
        if current_day_key and calibrated_day_key and calibrated_day_key != current_day_key:
            return False, ""
        prev_trade: TradeFulfillmentResult | None = ctx.get_module_output(self._module_id)
        if prev_trade is None or not prev_trade.berths:
            return False, ""
        prev_by_idx = {b.berth_index: b for b in prev_trade.berths}
        now_ms = live_now_ms(ctx)

        demand_table = resolve_demand_table(ctx)
        if (
            demand_table is not None
            and current_day_key
            and demand_table.day_key
            and demand_table.day_key != current_day_key
        ):
            return False, ""
        stock_map = ctx.ledger.stock if ctx.ledger is not None else {}
        for idx in target_berths:
            berth = prev_by_idx.get(idx)
            if berth is None:
                return False, ""
            if berth.state == "claim":
                return False, ""
            if berth.state == "returning":
                if berth.arrival_at_ms is None or now_ms >= berth.arrival_at_ms:
                    return False, ""
            elif berth.state == "docked":
                btid = f"island.cargo:berth_{idx}"
                if has_pending_transient_unresolved_retry(ctx, btid):
                    # 上轮因瞬态特效遮挡暂未读清而挂短冷却：必须强制进港重检，绝不 0 点击短路
                    return False, ""
                recorded_demands = (
                    demand_table.get_demands(btid) if demand_table is not None else {}
                )
                if berth.net_deficits and (demand_table is None or not recorded_demands):
                    # 缓存记录该泊位此前缺货，但需求表已被跨 0 点/暂停/降级清空：强制进港实机重建需求表
                    return False, ""
                if recorded_demands:
                    forbidden_items = compute_consumer_forbidden_items(
                        ctx,
                        demand_source="trade",
                        source_id=btid,
                    )
                    if any(
                        int(stock_map.get(it, 0) or 0) >= int(qty)
                        and it not in forbidden_items
                        for it, qty in recorded_demands.items()
                    ):
                        return False, ""

        if has_trade_port_go_badge(hud_frame.frame_bgr):
            return False, ""

        return True, "主界面 GO! 快捷图标无亮绿勾且已知泊位无到期返航，0 点击短路"

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        raise_if_interrupted(ctx)
        target_berths = self._resolve_target_berth_indices(session)
        hud_frame: CapturedFrame | None = None
        if session is not None and isinstance(getattr(session, "shared_state", None), dict):
            cand = session.shared_state.get("entry_clean_frame")
            if isinstance(cand, CapturedFrame):
                hud_frame = cand

        should_skip, skip_reason = self._can_zero_click_short_circuit(
            ctx, target_berths=target_berths, hud_frame=hud_frame
        )
        if should_skip:
            panel_state: dict[str, Any] = {
                "short_circuited": True,
                "short_circuit_reason": skip_reason,
                "card_open": False,
            }
            if session is not None and hasattr(session, "shared_state"):
                session.shared_state.update(panel_state)
            return EntryVerificationResult.ok(
                target_name="贸易港口",
                matched_anchors=("go_badge_absent_noop",),
                ocr_summary=skip_reason,
                frame_id=hud_frame.frame_id if hud_frame is not None else "",
                panel_session=panel_state,
            )

        wait_s = _settle_s(ctx)
        open_settle_s = max(wait_s, 0.75) if wait_s > 0.0 else 0.0
        port_frame: CapturedFrame | None = None
        # 实机上若窗口刚失焦或镜头不在码头，首次点击 GO! 可能仅激活窗口或平移镜头；
        # 仍停留在干净主界面时当步安全重试 1 次（总计最多 2 次）。
        for attempt in range(2):
            raise_if_interrupted(ctx)
            safe_click(
                ctx,
                TRADE_PORT_SHORTCUT_PT[0],
                TRADE_PORT_SHORTCUT_PT[1],
                label="task:trade:open_port" if attempt == 0 else "task:trade:open_port_retry",
                safe_radius_px=4.0,
                settle_s=open_settle_s,
            )
            port_frame = capture_frame(ctx)
            if not _is_clean_hud(ctx, port_frame):
                break

        assert port_frame is not None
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

        # 正交复核目标泊位整行与按钮 OCR（覆盖居中返航倒计时与右下操作按钮）
        target_spec = next(s for s in TRADE_BERTH_SPECS if s[0] == self.berth_index)
        probe_btn_lines = ocr_roi(
            ctx, port_frame, target_spec[6], roi_name=f"trade_berth_{self.berth_index}_btn"
        )
        probe_btn_text = " ".join(line.text.strip() for line in probe_btn_lines if line.text.strip())
        probe_band_lines = ocr_roi(
            ctx,
            port_frame,
            TRADE_BERTH_BAND_ROIS[self.berth_index],
            roi_name=f"trade_berth_{self.berth_index}_band",
        )
        probe_band_text = " ".join(
            line.text.strip() for line in probe_band_lines if line.text.strip()
        )
        probe_combined = f"{probe_btn_text} {probe_band_text}".strip()
        btn_matched = any(kw in probe_combined for kw in ("交货", "收货", "返回", ":", "解锁"))

        if not matched_anchors and not title_matched and not btn_matched:
            return EntryVerificationResult.failed(
                "未命中贸易港口关闭锚点、标题或有效泊位特征，目标界面正交验真失败",
                target_name="贸易港口",
                ocr_summary=title_text or probe_combined,
                frame_id=port_frame.frame_id,
            )

        panel_state = {
            "short_circuited": False,
            "port_frame": port_frame,
            "latest_port_frame": port_frame,
            "card_open": False,
            "probed_btn_text": {self.berth_index: probe_btn_text} if probe_btn_text else {},
        }
        if session is not None and hasattr(session, "shared_state"):
            session.shared_state.update(panel_state)

        return EntryVerificationResult.ok(
            target_name="贸易港口",
            matched_anchors=tuple(matched_anchors),
            ocr_summary=title_text or probe_combined,
            frame_id=port_frame.frame_id,
            panel_session=panel_state,
        )

    async def _increment_daily_batch_load(
        self,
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

    def _consume_known_demands_on_depart(
        self,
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

    def _read_departed_return_countdown(
        self,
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

    async def _execute_two_phase_load_all(
        self,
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
        prev_known_demands: Mapping[str, int],
        prior_evidences: list[ActionEvidence],
        claimed_reward_now: bool,
        whole_ship_expected_depart: bool = False,
    ) -> tuple[TradeBerthSnapshot, TaskExecutionDraft, int, int, int, int, CapturedFrame]:
        """主路径：两段式「全部交货」（1 键装船 + 「所需产品不足」一屏净缺口读报，ADR-0022）。

        返回 `(berth_snap, draft, crates_loaded, batch_loads_delta, daily_loads_used, shortage_dismissed, latest_frame)`。
        """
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

        def _parse_and_close_shortage(modal_frame: CapturedFrame, phase_tag: str) -> tuple[dict[str, int], list[str], CapturedFrame]:
            nonlocal shortage_dismissed
            deficits, invalid_rows = read_shortage_modal_deficits(
                ctx,
                modal_frame,
                roi_name=f"trade_shortage_list_b{berth_idx}_{phase_tag}",
                save_crop_tag=f"trade_shortage_b{berth_idx}",
            )
            closed = _close_shortage_modal_verified(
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
                table_demands = _build_trade_modal_table_demands(ctx, deficits)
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
            return snap, TaskExecutionDraft.degraded(err_msg), 0, 0, daily_loads_used, shortage_dismissed, latest_frame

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
                    daily_commit_fn=_make_persist_berth_return_commit(
                        ctx,
                        module_id=self._module_id,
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
            probe_rem, probe_frame = self._read_departed_return_countdown(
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
            daily_loads_used = await self._increment_daily_batch_load(ctx, daily_loads_used)
            self._consume_known_demands_on_depart(ctx, berth_tid, prev_known_demands)
            clear_consumer_demands(ctx, berth_tid)
            if depart_rem_secs > 0:
                rem_secs = depart_rem_secs
            else:
                rem_secs, latest_frame = self._read_departed_return_countdown(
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
        daily_loads_used = await self._increment_daily_batch_load(ctx, daily_loads_used)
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
            table_demands = _build_trade_modal_table_demands(ctx, deficits)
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

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)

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

        # 稳态零点击短路：延续已知返航倒计时，并在冷却重检时保留在港缺货泊位的模块需求表记录与独立冷却
        if panel_state.get("short_circuited"):
            skip_reason = str(
                panel_state.get("short_circuit_reason") or "主界面 GO! 无绿勾，0 点击短路"
            )
            prev_trade: TradeFulfillmentResult | None = ctx.get_module_output(self._module_id)
            prev_by_idx = (
                {b.berth_index: b for b in prev_trade.berths} if prev_trade is not None else {}
            )
            demand_table = resolve_demand_table(ctx)
            cooldown_ms = resolve_demand_recheck_cooldown_ms(ctx.desired_config)
            earliest_ret = _earliest_returning_arrival_ms(prev_by_idx, now_ms=now_ms)
            peer_drafts: dict[str, TaskExecutionDraft] = {}
            primary_draft: TaskExecutionDraft | None = None
            for idx in sorted(target_berths):
                btid = f"island.cargo:berth_{idx}"
                prev_b = prev_by_idx.get(idx)
                if prev_b is not None and prev_b.state == "returning" and prev_b.arrival_at_ms is not None:
                    d = TaskExecutionDraft.waiting_schedule(
                        prev_b.arrival_at_ms,
                        persistent=True,
                        wait_summary=skip_reason,
                        claimed_made_progress=False,
                    )
                elif (
                    prev_b is not None
                    and prev_b.state == "docked"
                    and demand_table is not None
                    and demand_table.has_source(btid)
                    and (daily_limit == 0 or daily_loads_used < daily_limit)
                ):
                    wake_ms = now_ms + cooldown_ms
                    if earliest_ret is not None:
                        wake_ms = min(earliest_ret, wake_ms)
                    d = TaskExecutionDraft.waiting_schedule(
                        wake_ms,
                        persistent=False,
                        wait_summary=skip_reason,
                        claimed_made_progress=False,
                    )
                else:
                    d = TaskExecutionDraft.completed(
                        finish_scope=FinishScope.CYCLE,
                        claimed_made_progress=False,
                        verified_noop=True,
                        verified_noop_reason=skip_reason,
                    )
                if btid == self.descriptor.task_id:
                    primary_draft = d
                else:
                    peer_drafts[btid] = d
            assert primary_draft is not None
            return TaskExecutionDraft(
                status=primary_draft.status,
                finish_scope=primary_draft.finish_scope,
                claimed_made_progress=False,
                verified_noop=primary_draft.verified_noop,
                verified_noop_reason=primary_draft.verified_noop_reason,
                wake_at_ms=primary_draft.wake_at_ms,
                persistent_schedule=primary_draft.persistent_schedule,
                wait_summary=primary_draft.wait_summary,
                peer_drafts=peer_drafts,
            )

        port_frame: CapturedFrame = (
            panel_state["port_frame"]
            if isinstance(panel_state.get("port_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        probed_btn_cache: dict[int, str] = dict(panel_state.get("probed_btn_text") or {})
        shortage_dismissed = 1 if _dismiss_shortage_modal(ctx, port_frame) else 0

        prev_trade = ctx.get_module_output(self._module_id)
        prev_berths: dict[int, TradeBerthSnapshot] = (
            {b.berth_index: b for b in prev_trade.berths} if prev_trade is not None else {}
        )

        # (missing_count, urgency_secs, berth_idx, spec, checked_set, prior_evidences, claimed_now)
        docked_candidates: list[
            tuple[
                int,
                int,
                int,
                tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]],
                set[int],
                list[ActionEvidence],
                bool,
            ]
        ] = []
        berth_results: dict[int, TradeBerthSnapshot] = dict(prev_berths)
        berth_drafts: dict[str, TaskExecutionDraft] = {}
        crates_loaded_this_visit = 0
        batch_loads_this_visit = 0
        preempted_now = False

        # Step 1: 严格仅巡检 target_berths（优先收货领奖并原地接管新船，返航挂起，未解锁静默跳过）
        for spec in TRADE_BERTH_SPECS:
            berth_idx, icon_cy, _click_y, _ny1, _ny2, action_pt, btn_roi = spec
            if berth_idx not in target_berths:
                continue
            berth_tid = f"island.cargo:berth_{berth_idx}"
            try:
                cached_btn = probed_btn_cache.get(berth_idx, "")
                state, combined_text, rem_or_urg = _classify_berth_state(
                    ctx, port_frame, spec, cached_btn_text=cached_btn
                )
                if state == "unknown" and wait_s > 0.0:
                    # 进港或兄弟泊位动画过渡态偶发 OCR 抖动得到 unknown 时，落稳重拍 1 帧复核，避免误降级
                    sleep_interruptible(ctx, max(wait_s, 0.65))
                    retry_port = capture_frame(ctx)
                    panel_state["latest_port_frame"] = retry_port
                    port_frame = retry_port
                    state, combined_text, rem_or_urg = _classify_berth_state(
                        ctx, port_frame, spec
                    )

                if state == "returning":
                    cur_ts = live_now_ms(ctx)
                    arr_ms = (cur_ts + rem_or_urg * 1000) if rem_or_urg > 0 else None
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="returning",
                        arrival_at_ms=arr_ms,
                    )
                    clear_consumer_demands(ctx, berth_tid)
                    if rem_or_urg > 0 and arr_ms is not None:
                        berth_drafts[berth_tid] = TaskExecutionDraft.waiting_schedule(
                            arr_ms,
                            persistent=True,
                            wait_summary=f"货船返航途中（剩余约 {max(1, (rem_or_urg + 59) // 60)} 分钟）",
                            claimed_made_progress=False,
                            daily_commit_fn=_make_persist_berth_return_commit(
                                ctx,
                                module_id=self._module_id,
                                berth_idx=berth_idx,
                                arrival_at_ms=arr_ms,
                            ),
                        )
                    else:
                        berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=False,
                            verified_noop=True,
                            verified_noop_reason=f"{berth_idx}号泊位货船返航中（无具体倒计时）",
                        )
                    continue

                if state == "locked":
                    clear_consumer_demands(ctx, berth_tid)
                    await _clear_stored_berth_return_if_present(
                        ctx,
                        module_id=self._module_id,
                        berth_idx=berth_idx,
                    )
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="locked",
                    )
                    berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                        finish_scope=FinishScope.CYCLE,
                        claimed_made_progress=False,
                        verified_noop=True,
                        verified_noop_reason=f"{berth_idx}号泊位尚未解锁，静默跳过",
                    )
                    continue

                if state == "claim":
                    await _clear_stored_berth_return_if_present(
                        ctx,
                        module_id=self._module_id,
                        berth_idx=berth_idx,
                    )
                    before_btn_crop = crop_ref(port_frame.frame_bgr, *btn_roi)
                    safe_click(
                        ctx,
                        action_pt[0],
                        action_pt[1],
                        label=f"task:trade:claim_berth_{berth_idx}",
                        safe_radius_px=6.0,
                        settle_s=wait_s,
                    )
                    post_claim_raw = capture_frame(ctx)
                    congrats_dismissed, post_claim = _dismiss_congrats_modal_if_present(
                        ctx,
                        post_claim_raw,
                        label_prefix=f"task:trade:dismiss_congrats_b{berth_idx}",
                    )
                    # 实机收货关闭「恭喜获得」后，领奖道具飞动与新船滑入特效仍可持续 ~0.5–0.8s，
                    # 若立即拿首帧做方案 B 识图易被飞动图标遮挡胶囊数字（2026-12-31 18:28 事故）；
                    # 等待动画落稳后重拍一帧再接管新船（离线测试 wait_s==0 不等待、不额外耗帧）。
                    if wait_s > 0.0:
                        sleep_interruptible(ctx, max(wait_s, 0.85))
                        post_claim = capture_frame(ctx)
                    panel_state["latest_port_frame"] = post_claim
                    port_frame = post_claim

                    after_state, after_text, after_urg = _classify_berth_state(
                        ctx, post_claim, spec
                    )
                    if after_state == "unknown" and wait_s > 0.0:
                        sleep_interruptible(ctx, max(wait_s, 0.65))
                        post_claim = capture_frame(ctx)
                        panel_state["latest_port_frame"] = post_claim
                        port_frame = post_claim
                        after_state, after_text, after_urg = _classify_berth_state(
                            ctx, post_claim, spec
                        )
                    after_btn_crop = crop_ref(post_claim.frame_bgr, *btn_roi)
                    btn_mad = _frame_mad(before_btn_crop, after_btn_crop)
                    claim_verified = bool(
                        congrats_dismissed or after_state != "claim" or btn_mad >= 3.0
                    )
                    clear_consumer_demands(ctx, berth_tid)

                    if not claim_verified:
                        berth_results[berth_idx] = TradeBerthSnapshot(
                            berth_index=berth_idx,
                            state="claim",
                            claimed_reward=False,
                        )
                        berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=False,
                            unmet_goal_without_progress=True,
                            no_change_attempts=1,
                        )
                        continue

                    claim_ev = ActionEvidence(
                        kind="trade_berth_claim",
                        summary=f"{berth_idx}号泊位收货领奖成功",
                        before=combined_text or "收货",
                        after=after_text or f"mad={btn_mad:.1f}",
                        delta=1,
                        verified=True,
                        frame_id=post_claim.frame_id,
                    )

                    # 原地立即接管刚停入的新空船（除非触发软抢占或未识别为 docked）
                    if not ctx.should_preempt() and after_state == "docked":
                        new_checked = count_checked_crates(post_claim.frame_bgr, icon_cy)
                        new_missing = max(0, 4 - len(new_checked))
                        urgency_val = after_urg if after_urg > 0 else 999_999_999
                        docked_candidates.append(
                            (
                                new_missing,
                                urgency_val,
                                berth_idx,
                                spec,
                                new_checked,
                                [claim_ev],
                                True,
                            )
                        )
                        continue

                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="claim",
                        claimed_reward=True,
                    )
                    berth_drafts[berth_tid] = TaskExecutionDraft.completed(
                        finish_scope=FinishScope.CYCLE,
                        claimed_made_progress=True,
                        action_evidences=(claim_ev,),
                        event=TaskEventContribution(
                            module="贸易港口",
                            title="贸易订单港口返航领奖",
                            desc=f"{berth_idx}号泊位领取返航奖励",
                            status="success",
                            meta={"berthIndex": berth_idx, "tradeClaimed": True},
                        ),
                    )
                    if ctx.should_preempt():
                        preempted_now = True
                        break
                    continue

                if state == "docked":
                    await _clear_stored_berth_return_if_present(
                        ctx,
                        module_id=self._module_id,
                        berth_idx=berth_idx,
                    )
                    checked_set = count_checked_crates(port_frame.frame_bgr, icon_cy)
                    missing = max(0, 4 - len(checked_set))
                    urgency_val = rem_or_urg if rem_or_urg > 0 else 999_999_999
                    docked_candidates.append(
                        (missing, urgency_val, berth_idx, spec, checked_set, [], False)
                    )
                    continue

                # unknown 状态：严禁盲点，单泊位局部降级
                clear_consumer_demands(ctx, berth_tid)
                berth_drafts[berth_tid] = TaskExecutionDraft.degraded(
                    f"{berth_idx}号泊位状态无法归类（OCR={combined_text!r}）"
                )
            except FATAL_PASSTHROUGH_EXCEPTIONS:
                raise
            except Exception as exc:
                clear_consumer_demands(ctx, berth_tid)
                berth_drafts[berth_tid] = TaskExecutionDraft.degraded(
                    str(exc) or type(exc).__name__
                )

        # 三船同档按「少缺箱优先 -> 剩余时间更紧迫 -> 泊位号升序」排序处理
        docked_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        demand_table = resolve_demand_table(ctx)
        if not preempted_now:
            for (
                _missing_initial,
                urgency_secs,
                berth_idx,
                spec,
                before_checked,
                prior_evidences,
                claimed_now,
            ) in docked_candidates:
                berth_tid = f"island.cargo:berth_{berth_idx}"
                try:
                    # 兄弟泊位收货/发船可能已刷新 port_frame，进入本泊位前实时合并最新大绿勾集合
                    before_checked = set(before_checked) | count_checked_crates(
                        port_frame.frame_bgr, spec[1]
                    )
                    prev_known_demands = (
                        demand_table.get_demands(berth_tid) if demand_table is not None else {}
                    )
                    whole_ship = evaluate_whole_ship_pre_submit(
                        ctx,
                        berth_idx=berth_idx,
                        berth_tid=berth_tid,
                        spec=spec,
                        port_frame=port_frame,
                        panel_state=panel_state,
                        before_checked=before_checked,
                        daily_limit=daily_limit,
                        daily_loads_used=daily_loads_used,
                        prior_evidences=prior_evidences,
                        claimed_reward_now=claimed_now,
                    )
                    port_frame = whole_ship.latest_frame
                    shortage_dismissed += whole_ship.shortage_dismissed

                    if whole_ship.handled and not whole_ship.can_submit_whole_ship:
                        assert whole_ship.snapshot is not None and whole_ship.draft is not None
                        berth_results[berth_idx] = whole_ship.snapshot
                        berth_drafts[berth_tid] = whole_ship.draft
                        if ctx.should_preempt():
                            preempted_now = True
                            break
                        continue

                    if whole_ship.handled and whole_ship.can_submit_whole_ship:
                        (
                            snap,
                            draft,
                            loaded_now,
                            batch_delta,
                            daily_loads_used,
                            s_dismissed,
                            port_frame,
                        ) = await self._execute_two_phase_load_all(
                            ctx,
                            berth_idx=berth_idx,
                            berth_tid=berth_tid,
                            spec=spec,
                            port_frame=port_frame,
                            panel_state=panel_state,
                            before_checked=before_checked,
                            urgency_secs=urgency_secs,
                            daily_limit=daily_limit,
                            daily_loads_used=daily_loads_used,
                            prev_known_demands=whole_ship.ship_needs or prev_known_demands,
                            prior_evidences=prior_evidences,
                            claimed_reward_now=claimed_now,
                            whole_ship_expected_depart=True,
                        )
                        berth_results[berth_idx] = snap
                        berth_drafts[berth_tid] = draft
                        crates_loaded_this_visit += loaded_now
                        batch_loads_this_visit += batch_delta
                        shortage_dismissed += s_dismissed
                        if ctx.should_preempt():
                            preempted_now = True
                            break
                        continue

                    forbidden_items = compute_consumer_forbidden_items(
                        ctx,
                        demand_source="trade",
                        source_id=berth_tid,
                    )
                    use_single_crate_fallback = bool(forbidden_items)

                    if use_single_crate_fallback:
                        (
                            snap,
                            draft,
                            loaded_now,
                            batch_delta,
                            daily_loads_used,
                            s_dismissed,
                            berth_preempted,
                            port_frame,
                        ) = await execute_single_crate_fallback(
                            ctx,
                            berth_idx=berth_idx,
                            berth_tid=berth_tid,
                            spec=spec,
                            port_frame=port_frame,
                            panel_state=panel_state,
                            before_checked=before_checked,
                            urgency_secs=urgency_secs,
                            daily_limit=daily_limit,
                            daily_loads_used=daily_loads_used,
                            prior_evidences=prior_evidences,
                            claimed_reward_now=claimed_now,
                            forbidden_items=forbidden_items,
                            increment_daily_batch_load=self._increment_daily_batch_load,
                            read_departed_return_countdown=self._read_departed_return_countdown,
                            module_id=self._module_id,
                        )
                        berth_results[berth_idx] = snap
                        berth_drafts[berth_tid] = draft
                        crates_loaded_this_visit += loaded_now
                        batch_loads_this_visit += batch_delta
                        shortage_dismissed += s_dismissed
                        if berth_preempted or ctx.should_preempt():
                            preempted_now = True
                            break
                    else:
                        (
                            snap,
                            draft,
                            loaded_now,
                            batch_delta,
                            daily_loads_used,
                            s_dismissed,
                            port_frame,
                        ) = await self._execute_two_phase_load_all(
                            ctx,
                            berth_idx=berth_idx,
                            berth_tid=berth_tid,
                            spec=spec,
                            port_frame=port_frame,
                            panel_state=panel_state,
                            before_checked=before_checked,
                            urgency_secs=urgency_secs,
                            daily_limit=daily_limit,
                            daily_loads_used=daily_loads_used,
                            prev_known_demands=prev_known_demands,
                            prior_evidences=prior_evidences,
                            claimed_reward_now=claimed_now,
                        )
                        berth_results[berth_idx] = snap
                        berth_drafts[berth_tid] = draft
                        crates_loaded_this_visit += loaded_now
                        batch_loads_this_visit += batch_delta
                        shortage_dismissed += s_dismissed
                        if ctx.should_preempt():
                            preempted_now = True
                            break
                except FATAL_PASSTHROUGH_EXCEPTIONS:
                    raise
                except Exception as exc:
                    if panel_state.get("card_open"):
                        safe_click(
                            ctx,
                            TRADE_CRATE_CARD_DISMISS_PT[0],
                            TRADE_CRATE_CARD_DISMISS_PT[1],
                            label=f"task:trade:dismiss_crate_on_error_b{berth_idx}",
                            safe_radius_px=6.0,
                            settle_s=wait_s,
                        )
                        panel_state["card_open"] = False
                    clear_consumer_demands(ctx, berth_tid)
                    berth_drafts[berth_tid] = TaskExecutionDraft.degraded(
                        str(exc) or type(exc).__name__
                    )

        _clamp_docked_waiting_schedules_to_return(
            berth_results,
            berth_drafts,
            now_ms=live_now_ms(ctx),
        )

        agg_reserved, agg_unmet = aggregate_cargo_ledger_totals(
            ctx.ledger,
            demand_table=demand_table,
        )

        prev_loaded = prev_trade.crates_loaded_now if prev_trade is not None else 0
        prev_batches = prev_trade.batch_loads_now if prev_trade is not None else 0
        ordered_berths = tuple(berth_results[idx] for idx in sorted(berth_results.keys()))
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
                batch_loads_now=prev_batches + batch_loads_this_visit,
            ),
        )
        # 仅当目标泊位全部建账完毕（无抢占中断）后才置位稳态零点击短路基线标记与当日键
        if not preempted_now and all(idx in berth_results for idx in target_berths):
            ctx.set_output(_PORT_CALIBRATED_OUTPUT_KEY, True)
            ctx.set_output(
                _PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY,
                str(getattr(ctx, "day_key", "") or "").strip(),
            )

        primary_tid = self.descriptor.task_id
        peer_drafts = {tid: d for tid, d in berth_drafts.items() if tid != primary_tid}
        primary = berth_drafts.get(primary_tid)
        if primary is None:
            if preempted_now:
                return TaskExecutionDraft.preempted(
                    claimed_made_progress=False,
                    event=None,
                    peer_drafts=peer_drafts,
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="主泊位本轮无动作",
                event=None,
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
            event=primary.event,
            daily_commit_fn=primary.daily_commit_fn,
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
        if panel_state.get("short_circuited"):
            return
        for step_idx in range(5):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            # 1. 优先消解「恭喜获得」领奖遮罩
            if _is_congrats_modal(ctx, frame):
                safe_click(
                    ctx,
                    TRADE_CONGRATS_DISMISS_PT[0],
                    TRADE_CONGRATS_DISMISS_PT[1],
                    label=f"task:trade:withdraw_congrats_{step_idx}",
                    safe_radius_px=8.0,
                    settle_s=wait_s,
                )
                continue
            # 2. 消解「所需产品不足」弹窗
            if _dismiss_shortage_modal(
                ctx, frame, label=f"task:trade:withdraw_shortage_{step_idx}"
            ):
                continue
            # 3. 若货箱子卡打开，先关闭子卡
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
            # 4. 实时帧验签 trade_close_x 关闭贸易港口面板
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
            # 5. 兜底轻点安全空白区尝试收起残余子卡或领奖遮罩
            safe_click(
                ctx,
                TRADE_CONGRATS_DISMISS_PT[0],
                TRADE_CONGRATS_DISMISS_PT[1],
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
        """人工中断恢复时仅清除稳态短路基线标记，严格保留已出发货船的持久化返航倒计时。"""
        if not clear_ephemeral_schedules:
            return
        ctx.set_output(_PORT_CALIBRATED_OUTPUT_KEY, False)
        ctx.set_output(_PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY, "")

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return build_trade_port_card(ctx, module_id=self.descriptor.module_id)


__all__ = [
    "FACT_FACTORY_SNAPSHOT",
    "IslandCargoBerthTask",
    "IslandCargoModule",
    "TRADE_BERTH_BAND_ROIS",
    "TRADE_BERTH_SPECS",
    "TRADE_CLOSE_X_PT",
    "TRADE_CONGRATS_DISMISS_PT",
    "TRADE_CONGRATS_HINT_ROI",
    "TRADE_CONGRATS_TITLE_ROI",
    "TRADE_CRATE_CARD_DISMISS_PT",
    "TRADE_CRATE_DETAIL_ROI",
    "TRADE_CRATE_LOAD_BTN_PT",
    "TRADE_CRATE_XS",
    "TRADE_PORT_GO_BADGE_GREEN_THRESHOLD",
    "TRADE_PORT_GO_BADGE_ROI",
    "TRADE_PORT_SHORTCUT_PT",
    "TRADE_PORT_TITLE_ROI",
    "TRADE_SHORTAGE_LIST_ROI",
    "count_checked_crates",
    "has_trade_port_go_badge",
    "is_trade_crate_checked",
    "parse_shortage_modal_deficits",
]
