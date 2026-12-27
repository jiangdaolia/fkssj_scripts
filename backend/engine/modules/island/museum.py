"""博物馆探宝 4 小时循环英雄派遣模块（`island.museum`，ADR-0009 / ADR-0012 / ADR-0014）。

职责边界（当前聚焦 4 小时循环核心闭环）：
- 注册薄宿主 `IslandMuseumModule(module_id="island.museum", target_card="博物馆探宝")`，
  暴露一等自治任务单元 `island.museum:explore`（`P3` / `CYCLE` / `preemptible=True` / `leaves_clean_hud=True`）；
- 冷却门禁：从 `runtime_state["cooldowns"]["island.museum:explore_next_due_at"]` 读取下次到期时间，
  未到期返回 `waiting_schedule(persistent=True)` 零点击跳过；
- 到期进馆流程：复归基地中心视口 → 向南偏东平移两次使博物馆居中安全区 → 进馆验真 → 进入「寻宝」大地图验真；
- 单轮动作：① 收一遍已完成的探宝队伍并消解「恭喜获得」；② 为空闲队伍打开已解锁地图重新委派空闲英雄出发；
  ③ 采集所有在途队伍最短剩余时间（无精确倒计时时按 4 小时整周期兜底）并持久化写入下一次唤醒冷却；
- 严守零付费红线：绝不点击「加速」按钮、解锁锁位、钻石补料或 10 类高危付费硬黑名单。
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
    WithdrawReason,
)
from backend.engine.modules.island._museum_card import (
    MUSEUM_CARD_NAME,
    build_museum_card,
)
from backend.engine.modules.island._fulfillment_helpers import (
    clear_consumer_demands,
    set_consumer_demands,
)
from backend.engine.modules.island._shortage_modal import (
    SHORTAGE_LIST_ROI,
    close_shortage_modal_verified,
    parse_shortage_modal_deficits,
)
from backend.engine.modules.island._museum_vision import (
    MUSEUM_BUILDING_FALLBACK_PTS,
    MUSEUM_COMPLETE_CLAIM_BTN_PT,
    MUSEUM_COOLDOWN_KEY,
    MUSEUM_DETAIL_PRIMARY_BTN_PT,
    MUSEUM_DISPATCH_AUTO_FILL_PT,
    MUSEUM_DISPATCH_CONFIRM_PT,
    MUSEUM_DURATION_RADIO_PTS,
    MUSEUM_FACTOR_HOURS,
    MUSEUM_FORM_TEAM_BTN_PT,
    MUSEUM_FORM_TEAM_START_BTN_ROI,
    MUSEUM_FORM_TEAM_SUPPLIES_ROI,
    MUSEUM_FORM_TEAM_TITLE_ROI,
    MUSEUM_HALL_EXPLORE_BTN_PT,
    MUSEUM_MAP_DETAIL_ACTION_ROI,
    MUSEUM_MAP_DETAIL_TITLE_ROI,
    MUSEUM_START_EXPLORE_BTN_PT,
    MuseumExploreResult,
    MuseumMapNodeState,
    MuseumTeamSlotState,
    clamp_safe_lower_button_point,
    click_museum_red_back,
    compute_next_museum_due_ms,
    dismiss_museum_modal_if_open,
    find_ocr_button_center,
    is_congrats_overlay_frame,
    is_explore_complete_overlay_frame,
    is_museum_explore_panel_frame,
    is_museum_hall_frame,
    locate_museum_building_click_point,
    museum_cycle_ms_for_factor,
    normalize_museum_factor,
    observe_form_team_selected_factor,
    observe_map_nodes,
    observe_team_slots,
    pan_to_museum_building,
    parse_countdown_seconds,
    parse_form_team_supplies_sufficient,
    read_museum_retry_interval_ms,
)
from backend.engine.modules.island._supply_helpers import (
    live_now_ms,
    reset_stage1_equip_camera,
)
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    frame_mad,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame

MUSEUM_MODULE_ID = "island.museum"
MUSEUM_EXPLORE_TASK_ID = "island.museum:explore"
_MUSEUM_OUTPUT_KEY = "island.museum:explore"

_CLAIM_BTN_KEYWORDS: tuple[str, ...] = ("领取奖励", "领取", "领奖", "结算")
_FORM_TEAM_BTN_KEYWORDS: tuple[str, ...] = ("组建小队", "组队")
_AUTO_FILL_BTN_KEYWORDS: tuple[str, ...] = (
    "一键派遣",
    "一键上阵",
    "一键选择",
    "一键",
    "自动选择",
    "推荐",
)
_START_DISPATCH_BTN_KEYWORDS: tuple[str, ...] = (
    "开始探险",
    "开始探索",
    "派遣",
    "委派",
    "出发",
    "探索",
)
_FORBIDDEN_ACTION_KEYWORDS: tuple[str, ...] = (
    "加速",
    "购买",
    "钻石",
    "充值",
    "解锁",
    "VIP",
)
_SHORTAGE_MODAL_KEYWORDS: tuple[str, ...] = ("不足", "所需产品不足", "缺少", "材料不足")
_EXPLORING_STATUS_KEYWORDS: tuple[str, ...] = ("英雄探索中", "探索中", "探险中")
_MAD_CHANGE_THRESHOLD = 2.0


def _is_museum_explore_enabled(cfg_source: Any) -> bool:
    museum_cfg = cfg_source.get_config_slice("island", "museum")
    return isinstance(museum_cfg, Mapping) and bool(museum_cfg.get("enabled", False))


def _preferred_map_names(cfg_source: Any) -> tuple[str, ...]:
    museum_cfg = cfg_source.get_config_slice("island", "museum")
    if not isinstance(museum_cfg, Mapping):
        return ()
    raw = museum_cfg.get("maps")
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(item).strip() for item in raw if str(item).strip())


def _configured_explore_factor(cfg_source: Any) -> int:
    museum_cfg = cfg_source.get_config_slice("island", "museum")
    if not isinstance(museum_cfg, Mapping):
        return 1
    return normalize_museum_factor(museum_cfg.get("factor", 1))


def _read_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None, module_id: str
) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    cooldowns = runtime_state.get("cooldowns")
    if not isinstance(cooldowns, Mapping):
        return None
    raw = cooldowns.get(f"{module_id}:{MUSEUM_COOLDOWN_KEY}")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


async def _persist_museum_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    now_ms: int,
) -> None:
    """将下次 4 小时/返航到期时间戳持久化写入 `real_engine_runtime_state.cooldowns_json`。"""
    namespaced_key = f"{module_id}:{MUSEUM_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = int(next_due_at_ms)
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns
    ctx.runtime_state = updated_rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {MUSEUM_COOLDOWN_KEY: int(next_due_at_ms)},
            )


def _build_museum_modal_table_demands(
    ctx: TaskExecutionContext,
    deficits: Mapping[str, int],
) -> dict[str, int]:
    """博物馆「所需产品不足」缺货弹窗过渡口径：已知物理库存时按 `stock + deficit` 折算总需量，未知则写 `deficit`。"""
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


def _extract_min_remaining_s(
    teams: tuple[MuseumTeamSlotState, ...],
    maps: tuple[MuseumMapNodeState, ...],
    extra_remaining_s: list[int],
) -> int | None:
    candidates: list[int] = [int(v) for v in extra_remaining_s if int(v) > 0]
    for slot in teams:
        if slot.remaining_s is not None and slot.remaining_s > 0:
            candidates.append(int(slot.remaining_s))
    for node in maps:
        if node.remaining_s is not None and node.remaining_s > 0:
            candidates.append(int(node.remaining_s))
    return min(candidates) if candidates else None


class IslandMuseumExploreTask(BaseAutonomousTask):
    """博物馆探宝 4 小时循环一等自治任务单元（收一遍 + 重新委派英雄 + 4h 冷却落盘）。"""

    descriptor = TaskDescriptor(
        task_id=MUSEUM_EXPLORE_TASK_ID,
        display_name="博物馆探宝派遣",
        group_display_name="博物馆探宝",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=55,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "museum", "enabled"),
            ("island", "museum", "factor"),
            ("island", "museum", "maps"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=(
            "island.museum.enabled",
            "island.museum.factor",
            "island.museum.maps",
        ),
    )

    def __init__(self, *, module_id: str = MUSEUM_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_museum_explore_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = _read_stored_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="museum_explore_cooldown",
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
        wait_s = post_click_settle_s(ctx)

        # 1–3. 复归装备厂标准视口（与家园工坊居民需求入口严格隔离）→ 东南平移定位博物馆 → 点建筑进展厅
        # 实机若遇拖移惯性漂移或误触气泡，先清理异常面板并在首轮未进馆时自动重新复位重拖 1 次。
        hall_frame: CapturedFrame | None = None
        hall_verified = False
        hall_text = ""
        max_pan_rounds = 2 if wait_s > 0.0 else 1
        for pan_round in range(max_pan_rounds):
            raise_if_interrupted(ctx)
            reset_stage1_equip_camera(
                ctx,
                click_fn=safe_click,
                base_settle=wait_s,
            )
            map_frame = pan_to_museum_building(ctx, settle_s=wait_s)
            building_pt = locate_museum_building_click_point(ctx, map_frame)

            candidate_pts: list[tuple[float, float]] = [building_pt]
            for fb_pt in MUSEUM_BUILDING_FALLBACK_PTS:
                if all(
                    abs(fb_pt[0] - ex[0]) > 14.0 or abs(fb_pt[1] - ex[1]) > 14.0
                    for ex in candidate_pts
                ):
                    candidate_pts.append(fb_pt)

            for attempt, click_pt in enumerate(candidate_pts):
                raise_if_interrupted(ctx)
                safe_click(
                    ctx,
                    click_pt[0],
                    click_pt[1],
                    label=(
                        "museum:open_building"
                        if (pan_round == 0 and attempt == 0)
                        else f"museum:open_building_retry_{pan_round}_{attempt}"
                    ),
                    safe_radius_px=8.0,
                    settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
                )
                hall_frame = capture_frame(ctx)
                hall_verified, hall_text = is_museum_hall_frame(ctx, hall_frame)
                if hall_verified:
                    break
                # 若已直达探险寻宝面板，直接短路
                direct_ok, direct_text = is_museum_explore_panel_frame(ctx, hall_frame)
                if direct_ok:
                    return EntryVerificationResult.ok(
                        target_name="博物馆探险寻宝",
                        ocr_summary=direct_text,
                        frame_id=hall_frame.frame_id,
                        panel_session={"explore_frame": hall_frame},
                    )
                # 误触其他无关面板/浮层时先安全退回基地，再试下一个备选点
                if wait_s > 0.0 and not is_clean_hud_frame(ctx, hall_frame):
                    ports = ctx.ports
                    has_red_back = False
                    if ports is not None:
                        try:
                            has_red_back = bool(
                                ports.vision.check_clean_hud(
                                    hall_frame.frame_bgr
                                ).has_red_back_button
                            )
                        except RuntimeError:
                            has_red_back = False
                    if has_red_back:
                        click_museum_red_back(
                            ctx,
                            label=f"museum:recover_misclick_back_{pan_round}_{attempt}",
                            settle_s=max(0.55, wait_s),
                        )
                    else:
                        dismiss_museum_modal_if_open(
                            ctx,
                            label=f"museum:recover_misclick_dismiss_{pan_round}_{attempt}",
                            settle_s=max(0.45, wait_s),
                        )
            if hall_verified:
                break

        if not hall_verified or hall_frame is None:
            return EntryVerificationResult.failed(
                f"未进入博物馆展厅界面（OCR={hall_text!r}）",
                target_name="博物馆展厅",
                ocr_summary=hall_text,
                frame_id=hall_frame.frame_id if hall_frame is not None else "",
            )

        # 4. 点击展厅右下「寻宝」按钮并正交验真进入「探险寻宝」大地图
        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            MUSEUM_HALL_EXPLORE_BTN_PT[0],
            MUSEUM_HALL_EXPLORE_BTN_PT[1],
            label="museum:open_explore_panel",
            safe_radius_px=6.0,
            settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
        )
        explore_frame = capture_frame(ctx)
        explore_ok, explore_text = is_museum_explore_panel_frame(ctx, explore_frame)
        if not explore_ok:
            return EntryVerificationResult.failed(
                f"未通过探险寻宝主面板正交验真（OCR={explore_text!r}）",
                target_name="博物馆探险寻宝",
                ocr_summary=explore_text,
                frame_id=explore_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="博物馆探险寻宝",
            ocr_summary=explore_text,
            frame_id=explore_frame.frame_id,
            panel_session={"explore_frame": explore_frame},
        )

    def _try_claim_single_target(
        self,
        ctx: TaskExecutionContext,
        *,
        target_pt: tuple[float, float],
        label_prefix: str,
        wait_s: float,
    ) -> tuple[bool, ActionEvidence | None, CapturedFrame]:
        """点击单个待领奖槽位或地图，等待「探险完成!」动画播完点击安全下半部「领取奖励」并消解恭喜获得层。"""
        before_frame = capture_frame(ctx)
        safe_click(
            ctx,
            target_pt[0],
            target_pt[1],
            label=f"{label_prefix}:open_claim",
            safe_radius_px=6.0,
            settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
        )
        after_open = capture_frame(ctx)

        # 情况 1：直接弹出「恭喜获得」结算层（离线夹具或直领态）
        congrats_ok, congrats_text = is_congrats_overlay_frame(ctx, after_open)
        if congrats_ok:
            after_dismiss = dismiss_museum_modal_if_open(
                ctx,
                label=f"{label_prefix}:dismiss_congrats",
                settle_s=max(0.5, wait_s) if wait_s > 0.0 else 0.0,
            )
            ev = ActionEvidence(
                kind="museum_claim_direct",
                summary=f"直领探宝奖励并关闭结算层 ({congrats_text[:40]})",
                before="claimable",
                after="claimed",
                delta=1,
                frame_id=after_open.frame_id,
            )
            return True, ev, after_dismiss

        # 情况 2：实机标准路径——弹出「探险完成!」进度动画层，轮询等待蓝色「领取奖励」按钮浮现
        in_complete, claim_ready, complete_text = is_explore_complete_overlay_frame(
            ctx, after_open
        )
        if in_complete and not claim_ready and wait_s > 0.0:
            for _poll in range(5):
                raise_if_interrupted(ctx)
                sleep_interruptible(ctx, 0.5)
                after_open = capture_frame(ctx)
                in_complete, claim_ready, complete_text = (
                    is_explore_complete_overlay_frame(ctx, after_open)
                )
                if claim_ready:
                    break

        if in_complete and claim_ready:
            # 严格点击「领取奖励」按钮安全下半部 (447, 1372)，避开 shortage_modal_buy_diamond (y2=1350)
            safe_click(
                ctx,
                MUSEUM_COMPLETE_CLAIM_BTN_PT[0],
                MUSEUM_COMPLETE_CLAIM_BTN_PT[1],
                label=f"{label_prefix}:click_complete_claim_btn",
                safe_radius_px=4.0,
                settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
            )
            after_claim = capture_frame(ctx)
            congrats_ok2, congrats_text2 = is_congrats_overlay_frame(ctx, after_claim)
            if congrats_ok2:
                after_claim = dismiss_museum_modal_if_open(
                    ctx,
                    label=f"{label_prefix}:dismiss_congrats",
                    settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
                )
            ev = ActionEvidence(
                kind="museum_claim_complete_overlay",
                summary=f"探险完成领奖 ({(congrats_text2 or complete_text)[:40]})",
                before="claimable",
                after="claimed",
                delta=1,
                frame_id=after_claim.frame_id,
            )
            return True, ev, after_claim

        # 情况 3：兜底——打开了地图详情弹窗，识别底部免费「领取/领奖」按钮（严禁点击加速/购买）
        action_lines = ocr_roi(
            ctx,
            after_open,
            MUSEUM_MAP_DETAIL_ACTION_ROI,
            roi_name="museum_claim_action",
        )
        action_text = " ".join(
            line.text.strip() for line in action_lines if line.text.strip()
        )
        raw_claim_pt = find_ocr_button_center(
            action_lines,
            MUSEUM_MAP_DETAIL_ACTION_ROI,
            _CLAIM_BTN_KEYWORDS,
            exclude_keywords=_FORBIDDEN_ACTION_KEYWORDS,
        )
        if raw_claim_pt is None:
            still_on_map, _ = is_museum_explore_panel_frame(ctx, after_open)
            if not still_on_map:
                after_open = dismiss_museum_modal_if_open(
                    ctx,
                    label=f"{label_prefix}:close_non_claimable_modal",
                    settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
                )
            return False, None, after_open

        claim_pt = clamp_safe_lower_button_point(
            raw_claim_pt, MUSEUM_COMPLETE_CLAIM_BTN_PT
        )
        safe_click(
            ctx,
            claim_pt[0],
            claim_pt[1],
            label=f"{label_prefix}:click_claim_btn",
            safe_radius_px=4.0,
            settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
        )
        after_claim = capture_frame(ctx)
        congrats_ok3, congrats_text3 = is_congrats_overlay_frame(ctx, after_claim)
        claim_mad = frame_mad(after_open.frame_bgr, after_claim.frame_bgr)
        if congrats_ok3:
            after_claim = dismiss_museum_modal_if_open(
                ctx,
                label=f"{label_prefix}:dismiss_congrats",
                settle_s=max(0.5, wait_s) if wait_s > 0.0 else 0.0,
            )
        on_map, _ = is_museum_explore_panel_frame(ctx, after_claim)
        if not on_map:
            after_claim = dismiss_museum_modal_if_open(
                ctx,
                label=f"{label_prefix}:close_after_claim",
                settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
            )
        if (
            congrats_ok3
            or claim_mad >= _MAD_CHANGE_THRESHOLD
            or frame_mad(before_frame.frame_bgr, after_claim.frame_bgr)
            >= _MAD_CHANGE_THRESHOLD
        ):
            ev = ActionEvidence(
                kind="museum_claim_modal",
                summary=f"详情弹窗领取探宝奖励 ({(congrats_text3 or action_text)[:40]})",
                before="claimable",
                after="claimed",
                delta=1,
                frame_id=after_claim.frame_id,
            )
            return True, ev, after_claim
        return False, None, after_claim

    def _click_form_team_duration_option(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        *,
        factor: int,
        label: str,
        wait_s: float,
    ) -> bool:
        """安全点击「组建小队」时长单选圆钮（1倍直点；2/3倍落于 Layer C 禁区，须经强上下文证明点击）。"""
        eff = normalize_museum_factor(factor)
        if eff == 1:
            pt = MUSEUM_DURATION_RADIO_PTS[1]
            safe_click(
                ctx,
                pt[0],
                pt[1],
                label=label,
                safe_radius_px=4.0,
                settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
            )
            return True
        ports = ctx.ports
        if ports is None:
            return False
        issuer = getattr(ports.vision, "issue_museum_form_team_duration_proof", None)
        clicker = getattr(ports.input_driver, "click_with_context_proof", None)
        if not callable(issuer) or not callable(clicker):
            return False
        proof = issuer(frame.frame_bgr, frame_id=frame.frame_id, factor=eff)
        if proof is None:
            return False
        raise_if_interrupted(ctx)
        clicker(proof, safe_radius_px=4.0, label=label)
        sleep_interruptible(ctx, max(0.45, wait_s) if wait_s > 0.0 else 0.0)
        return True

    def _select_form_team_duration(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        *,
        target_factor: int,
        map_index: int,
        wait_s: float,
    ) -> tuple[int, CapturedFrame, str]:
        """在「组建小队」弹窗按目标倍数切换 4/8/12 小时，未解锁时逐档回落至当前最高可用倍数。"""
        desired = normalize_museum_factor(target_factor)
        cur_frame = frame
        cur_selected = observe_form_team_selected_factor(cur_frame)
        was_colored = cur_selected is not None

        if desired == 1:
            if cur_selected in (None, 1):
                return 1, cur_frame, ""
            clicked = self._click_form_team_duration_option(
                ctx,
                cur_frame,
                factor=1,
                label=f"museum:map_{map_index}_select_4h",
                wait_s=wait_s,
            )
            if not clicked:
                return cur_selected, cur_frame, "duration_select_failed_4h"
            cur_frame = capture_frame(ctx)
            observed = observe_form_team_selected_factor(cur_frame)
            return (observed if observed in (1, 2, 3) else 1), cur_frame, ""

        if cur_selected == desired:
            return desired, cur_frame, ""

        proof_missing = False
        for cand in range(desired, 1, -1):
            if cur_selected == cand:
                note = "" if cand == desired else f"factor_fallback_{desired}_to_{cand}"
                return cand, cur_frame, note
            raise_if_interrupted(ctx)
            hours = MUSEUM_FACTOR_HOURS[cand]
            clicked = self._click_form_team_duration_option(
                ctx,
                cur_frame,
                factor=cand,
                label=f"museum:map_{map_index}_select_{hours}h",
                wait_s=wait_s,
            )
            if not clicked:
                proof_missing = True
                continue
            cur_frame = capture_frame(ctx)
            observed = observe_form_team_selected_factor(cur_frame)
            if observed == cand or (observed is None and not was_colored):
                note = "" if cand == desired else f"factor_fallback_{desired}_to_{cand}"
                return cand, cur_frame, note
            if observed in (1, 2, 3):
                cur_selected = observed

        fallback = cur_selected if cur_selected in (1, 2, 3) else 1
        if fallback == desired:
            return fallback, cur_frame, ""
        if proof_missing:
            return (
                fallback,
                cur_frame,
                f"factor_proof_unavailable_{desired}_to_{fallback}",
            )
        return fallback, cur_frame, f"factor_fallback_{desired}_to_{fallback}"

    def _try_dispatch_on_map(
        self,
        ctx: TaskExecutionContext,
        *,
        map_node: MuseumMapNodeState,
        target_factor: int = 1,
        wait_s: float,
        collected_deficits: dict[str, int] | None = None,
    ) -> tuple[bool, int | None, ActionEvidence | None, CapturedFrame, str, int]:
        """打开目标已解锁地图，经「组建小队」→ 选择探宝时长 → 缺料预检 →「开始探险」委派空闲英雄出发。"""
        desired_factor = normalize_museum_factor(target_factor)
        effective_factor = 1
        duration_note = ""
        safe_click(
            ctx,
            map_node.center_pt[0],
            map_node.center_pt[1],
            label=f"museum:open_map_{map_node.map_index}",
            safe_radius_px=6.0,
            settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
        )
        detail_frame = capture_frame(ctx)
        title_lines = ocr_roi(
            ctx,
            detail_frame,
            MUSEUM_MAP_DETAIL_TITLE_ROI,
            roi_name="museum_map_detail_title",
        )
        action_lines = ocr_roi(
            ctx,
            detail_frame,
            MUSEUM_MAP_DETAIL_ACTION_ROI,
            roi_name="museum_map_detail_action",
        )
        title_text = " ".join(
            line.text.strip() for line in title_lines if line.text.strip()
        )
        action_text = " ".join(
            line.text.strip() for line in action_lines if line.text.strip()
        )

        # 若该地图当前其实正在探索中：记录真实倒计时并安全关闭，绝不点击「加速」
        existing_rem = parse_countdown_seconds(action_text)
        if (existing_rem is not None and existing_rem > 0) or any(
            kw in action_text for kw in _EXPLORING_STATUS_KEYWORDS
        ):
            after_close = dismiss_museum_modal_if_open(
                ctx,
                label=f"museum:close_exploring_map_{map_node.map_index}",
                settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
            )
            return (
                False,
                existing_rem,
                None,
                after_close,
                "map_already_exploring",
                effective_factor,
            )

        # 实机二段式路径：若地图详情底部为「组建小队」，先点安全下半部进入组队确认弹窗
        raw_form_pt = find_ocr_button_center(
            action_lines,
            MUSEUM_MAP_DETAIL_ACTION_ROI,
            _FORM_TEAM_BTN_KEYWORDS,
            exclude_keywords=_FORBIDDEN_ACTION_KEYWORDS,
        )
        in_form_team = False
        if raw_form_pt is not None:
            raise_if_interrupted(ctx)
            form_pt = clamp_safe_lower_button_point(
                raw_form_pt, MUSEUM_FORM_TEAM_BTN_PT
            )
            safe_click(
                ctx,
                form_pt[0],
                form_pt[1],
                label=f"museum:map_{map_node.map_index}_form_team",
                safe_radius_px=4.0,
                settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
            )
            detail_frame = capture_frame(ctx)
            in_form_team = True
            # 先按目标倍数切换 4/8/12 小时（未解锁时自动回落至最高可用档位），再按最终倍数核验探险物资
            effective_factor, detail_frame, duration_note = (
                self._select_form_team_duration(
                    ctx,
                    detail_frame,
                    target_factor=desired_factor,
                    map_index=map_node.map_index,
                    wait_s=wait_s,
                )
            )
            # 组建小队弹窗：只读校验探险物资 `拥有量/需求量`，若任一物资不足直接安全关闭跳过
            supply_lines = ocr_roi(
                ctx,
                detail_frame,
                MUSEUM_FORM_TEAM_SUPPLIES_ROI,
                roi_name="museum_form_team_supplies",
            )
            supply_text = " ".join(
                line.text.strip() for line in supply_lines if line.text.strip()
            )
            supplies_ok, shortage_desc = parse_form_team_supplies_sufficient(
                supply_text
            )
            if not supplies_ok:
                # 物资不足时，先安全点一次「开始探险」下半部触发「所需产品不足」弹窗，
                # 复用 179 项词典一屏读取具体缺口物品名写入共享模块需求表，再安全关闭弹窗
                if collected_deficits is not None:
                    safe_click(
                        ctx,
                        MUSEUM_START_EXPLORE_BTN_PT[0],
                        MUSEUM_START_EXPLORE_BTN_PT[1],
                        label=f"museum:probe_supply_shortage_{map_node.map_index}",
                        safe_radius_px=4.0,
                        settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
                    )
                    probe_frame = capture_frame(ctx)
                    shortage_lines = ocr_roi(
                        ctx,
                        probe_frame,
                        SHORTAGE_LIST_ROI,
                        roi_name="shortage_modal_list",
                    )
                    parsed_deficits, _invalid = parse_shortage_modal_deficits(
                        shortage_lines
                    )
                    if parsed_deficits:
                        for item_name, qty in parsed_deficits.items():
                            collected_deficits[item_name] = (
                                collected_deficits.get(item_name, 0) + qty
                            )
                        close_shortage_modal_verified(
                            ctx,
                            probe_frame,
                            label=f"museum:close_shortage_modal_{map_node.map_index}",
                        )
                after_close = dismiss_museum_modal_if_open(
                    ctx,
                    label=f"museum:close_supply_shortage_{map_node.map_index}",
                    settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
                )
                return (
                    False,
                    None,
                    None,
                    after_close,
                    f"supply_shortage({shortage_desc})",
                    effective_factor,
                )

            action_lines = ocr_roi(
                ctx,
                detail_frame,
                MUSEUM_FORM_TEAM_START_BTN_ROI,
                roi_name="museum_form_team_start_btn",
            )
            action_text = " ".join(
                line.text.strip() for line in action_lines if line.text.strip()
            )
            if not action_text:
                # 回退扫描全动作区
                action_lines = ocr_roi(
                    ctx,
                    detail_frame,
                    MUSEUM_MAP_DETAIL_ACTION_ROI,
                    roi_name="museum_map_detail_action",
                )
                action_text = " ".join(
                    line.text.strip() for line in action_lines if line.text.strip()
                )
        else:
            # 兼容直派或带「一键派遣」按钮的界面形态
            auto_pt = find_ocr_button_center(
                action_lines,
                MUSEUM_MAP_DETAIL_ACTION_ROI,
                _AUTO_FILL_BTN_KEYWORDS,
                exclude_keywords=_FORBIDDEN_ACTION_KEYWORDS,
            )
            if auto_pt is not None:
                raise_if_interrupted(ctx)
                safe_click(
                    ctx,
                    auto_pt[0],
                    auto_pt[1],
                    label=f"museum:map_{map_node.map_index}_auto_fill_heroes",
                    safe_radius_px=6.0,
                    settle_s=max(0.5, wait_s) if wait_s > 0.0 else 0.0,
                )
                detail_frame = capture_frame(ctx)
                action_lines = ocr_roi(
                    ctx,
                    detail_frame,
                    MUSEUM_MAP_DETAIL_ACTION_ROI,
                    roi_name="museum_map_detail_action",
                )
                action_text = " ".join(
                    line.text.strip() for line in action_lines if line.text.strip()
                )

        # 识别并点击黄色「开始探险」按钮安全下半部 (447, 1378)，严禁命中加速/钻石
        search_roi = (
            MUSEUM_FORM_TEAM_START_BTN_ROI
            if in_form_team
            else MUSEUM_MAP_DETAIL_ACTION_ROI
        )
        raw_dispatch_pt = find_ocr_button_center(
            action_lines,
            search_roi,
            _START_DISPATCH_BTN_KEYWORDS,
            exclude_keywords=_FORBIDDEN_ACTION_KEYWORDS,
        )
        if raw_dispatch_pt is None and in_form_team:
            # 若顶部确认在「组建小队」页且无禁用词，允许使用实机标定安全下半部兜底
            ft_lines = ocr_roi(
                ctx,
                detail_frame,
                MUSEUM_FORM_TEAM_TITLE_ROI,
                roi_name="museum_form_team_title",
            )
            ft_text = " ".join(
                line.text.strip() for line in ft_lines if line.text.strip()
            )
            if "组建小队" in ft_text:
                raw_dispatch_pt = MUSEUM_START_EXPLORE_BTN_PT

        if raw_dispatch_pt is None:
            after_close = dismiss_museum_modal_if_open(
                ctx,
                label=f"museum:close_no_dispatch_btn_{map_node.map_index}",
                settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
            )
            return (
                False,
                None,
                None,
                after_close,
                "no_dispatch_button",
                effective_factor,
            )

        dispatch_pt = clamp_safe_lower_button_point(
            raw_dispatch_pt, MUSEUM_START_EXPLORE_BTN_PT
        )
        raise_if_interrupted(ctx)
        before_dispatch_frame = detail_frame
        safe_click(
            ctx,
            dispatch_pt[0],
            dispatch_pt[1],
            label=f"museum:map_{map_node.map_index}_confirm_dispatch",
            safe_radius_px=4.0,
            settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
        )
        after_dispatch = capture_frame(ctx)

        # 检查是否弹出缺料提示（绝不点钻石补齐，安全关闭并跳过该图）
        after_lines = ocr_roi(
            ctx,
            after_dispatch,
            MUSEUM_MAP_DETAIL_ACTION_ROI,
            roi_name="museum_after_dispatch",
        )
        after_text = " ".join(
            line.text.strip() for line in after_lines if line.text.strip()
        )
        if any(kw in after_text for kw in _SHORTAGE_MODAL_KEYWORDS):
            if collected_deficits is not None:
                shortage_lines = ocr_roi(
                    ctx,
                    after_dispatch,
                    SHORTAGE_LIST_ROI,
                    roi_name="shortage_modal_list",
                )
                parsed_deficits, _invalid = parse_shortage_modal_deficits(
                    shortage_lines
                )
                for item_name, qty in parsed_deficits.items():
                    collected_deficits[item_name] = (
                        collected_deficits.get(item_name, 0) + qty
                    )
                if parsed_deficits:
                    close_shortage_modal_verified(
                        ctx,
                        after_dispatch,
                        label=f"museum:close_shortage_modal_{map_node.map_index}",
                    )
            after_close = dismiss_museum_modal_if_open(
                ctx,
                label=f"museum:dismiss_shortage_{map_node.map_index}",
                settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
            )
            on_map, _ = is_museum_explore_panel_frame(ctx, after_close)
            if not on_map:
                after_close = dismiss_museum_modal_if_open(
                    ctx,
                    label=f"museum:close_detail_after_shortage_{map_node.map_index}",
                    settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
                )
            return False, None, None, after_close, "shortage_skipped", effective_factor

        new_rem = parse_countdown_seconds(after_text)
        now_exploring = (new_rem is not None and new_rem > 0) or any(
            kw in after_text for kw in _EXPLORING_STATUS_KEYWORDS
        )
        mad_changed = (
            frame_mad(before_dispatch_frame.frame_bgr, after_dispatch.frame_bgr)
            >= _MAD_CHANGE_THRESHOLD
        )
        returned_to_map, _ = is_museum_explore_panel_frame(ctx, after_dispatch)

        final_frame = after_dispatch
        if not returned_to_map:
            final_frame = dismiss_museum_modal_if_open(
                ctx,
                label=f"museum:close_after_dispatch_{map_node.map_index}",
                settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
            )

        if now_exploring or returned_to_map or mad_changed:
            hours_tag = MUSEUM_FACTOR_HOURS[effective_factor]
            ev = ActionEvidence(
                kind="museum_hero_dispatched",
                summary=f"委派探宝小队前往 {title_text or map_node.name}（{hours_tag}小时）",
                before="idle",
                after=f"exploring({new_rem}s)"
                if new_rem
                else f"exploring({hours_tag}h)",
                delta=1,
                frame_id=after_dispatch.frame_id,
            )
            return (
                True,
                new_rem,
                ev,
                final_frame,
                duration_note or "dispatched",
                effective_factor,
            )

        return False, None, None, final_frame, "dispatch_no_change", effective_factor

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = post_click_settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["explore_frame"]
            if isinstance(ps.get("explore_frame"), CapturedFrame)
            else capture_frame(ctx)
        )

        preferred_maps = _preferred_map_names(ctx)
        target_factor = _configured_explore_factor(ctx)
        effective_factor = target_factor
        dispatched_factors: list[int] = []
        teams = observe_team_slots(ctx, cur_frame)
        maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        claimed_count = 0
        dispatched_count = 0
        has_unmet_order = False
        preempted = False
        action_evidences: list[ActionEvidence] = []
        extra_remaining_s: list[int] = []
        notes: list[str] = []

        # 阶段 1a：先收左下探险小队托盘识别出的所有待领奖槽位
        slot_claim_targets: list[tuple[tuple[float, float], str]] = [
            (slot.center_pt, f"museum:slot_{slot.slot_index}")
            for slot in teams
            if slot.status == "claimable"
        ]
        slot_claimed = 0
        for pt, prefix in slot_claim_targets:
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                notes.append("preempted_during_claim")
                break
            ok, ev, cur_frame = self._try_claim_single_target(
                ctx, target_pt=pt, label_prefix=prefix, wait_s=wait_s
            )
            if ok and ev is not None:
                claimed_count += 1
                slot_claimed += 1
                action_evidences.append(ev)

        if slot_claimed > 0 and not preempted:
            teams = observe_team_slots(ctx, cur_frame)
            maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        # 阶段 1b：正交补扫大地图节点可领奖绿勾（多队完成且某槽 OCR 漏识时绝不短路漏领）
        map_claimed = 0
        if not preempted:
            map_claim_targets: list[tuple[tuple[float, float], str]] = [
                (node.center_pt, f"museum:map_{node.map_index}")
                for node in maps
                if node.claimable
            ]
            for pt, prefix in map_claim_targets:
                raise_if_interrupted(ctx)
                if ctx.should_preempt():
                    preempted = True
                    notes.append("preempted_during_claim")
                    break
                ok, ev, cur_frame = self._try_claim_single_target(
                    ctx, target_pt=pt, label_prefix=prefix, wait_s=wait_s
                )
                if ok and ev is not None:
                    claimed_count += 1
                    map_claimed += 1
                    action_evidences.append(ev)

        if map_claimed > 0 and not preempted:
            teams = observe_team_slots(ctx, cur_frame)
            maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        # 阶段 2：仅为明确识别为空闲（`idle`）的探险小队重新委派英雄出发，严禁对未知/锁定槽位盲探地图
        museum_deficits: dict[str, int] = {}
        if not preempted:
            idle_slots = [s for s in teams if s.status == "idle"]
            candidate_maps = [m for m in maps if m.unlocked and not m.exploring]
            dispatch_budget = len(idle_slots)

            for map_node in candidate_maps:
                if dispatch_budget <= 0:
                    break
                raise_if_interrupted(ctx)
                if ctx.should_preempt():
                    preempted = True
                    notes.append("preempted_during_dispatch")
                    break
                ok, rem_s, ev, cur_frame, reason, used_factor = (
                    self._try_dispatch_on_map(
                        ctx,
                        map_node=map_node,
                        target_factor=target_factor,
                        wait_s=wait_s,
                        collected_deficits=museum_deficits,
                    )
                )
                if rem_s is not None and rem_s > 0:
                    extra_remaining_s.append(rem_s)
                if ok and ev is not None:
                    dispatched_count += 1
                    dispatch_budget -= 1
                    dispatched_factors.append(used_factor)
                    action_evidences.append(ev)
                    if reason and reason != "dispatched":
                        notes.append(f"map_{map_node.map_index}:{reason}")
                elif reason:
                    if (
                        reason.startswith("supply_shortage")
                        or reason == "shortage_skipped"
                    ):
                        has_unmet_order = True
                    notes.append(f"map_{map_node.map_index}:{reason}")

        if dispatched_factors:
            effective_factor = min(dispatched_factors)

        # 同步共享模块需求表（`demand_source="museum"`）：缺料写表驱动工厂/农田按 `demandPriority` 优先供货，无缺料清行
        if museum_deficits:
            table_demands = _build_museum_modal_table_demands(ctx, museum_deficits)
            set_consumer_demands(
                ctx,
                self.descriptor.task_id,
                table_demands,
                demand_source="museum",
            )
            notes.append(
                "demands="
                + ",".join(f"{k}x{v}" for k, v in sorted(museum_deficits.items()))
            )
        elif not has_unmet_order:
            clear_consumer_demands(ctx, self.descriptor.task_id)

        if preempted:
            made_progress = (claimed_count > 0) or (dispatched_count > 0)
            ctx.set_module_output(
                _MUSEUM_OUTPUT_KEY,
                MuseumExploreResult(
                    enabled=True,
                    verified=True,
                    claimed_count=claimed_count,
                    dispatched_count=dispatched_count,
                    teams=teams,
                    maps=maps,
                    skipped_reason="preempted",
                    target_factor=target_factor,
                    effective_factor=effective_factor,
                    notes=tuple(notes),
                ),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
            )

        # 阶段 3：复读最新队伍与地图倒计时，持久化下次 4h / 最短返航唤醒时间
        if dispatched_count > 0 or claimed_count > 0:
            teams = observe_team_slots(ctx, cur_frame)
            maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        exploring_count = sum(1 for s in teams if s.status == "exploring")
        if exploring_count == 0:
            exploring_count = sum(1 for m in maps if m.exploring)
        claimable_count = sum(1 for s in teams if s.status == "claimable")
        if claimable_count == 0:
            claimable_count = sum(1 for m in maps if m.claimable)
        idle_count = sum(1 for s in teams if s.status == "idle")
        unknown_count = sum(1 for s in teams if s.status == "unknown")
        min_rem_s = _extract_min_remaining_s(teams, maps, extra_remaining_s)

        made_progress = (claimed_count > 0) or (dispatched_count > 0)
        slots_unrecognized = (
            not made_progress
            and not has_unmet_order
            and claimable_count == 0
            and exploring_count == 0
            and idle_count == 0
            and unknown_count > 0
        )

        now_ms = live_now_ms(ctx)
        retry_interval_ms = read_museum_retry_interval_ms(ctx)
        retry_minutes = max(1, round(retry_interval_ms / 60_000))
        cycle_ms = museum_cycle_ms_for_factor(effective_factor)
        cycle_hours = MUSEUM_FACTOR_HOURS[effective_factor]
        next_due_ms: int | None = None
        if (
            has_unmet_order
            or slots_unrecognized
            or dispatched_count > 0
            or exploring_count > 0
            or min_rem_s is not None
        ):
            next_due_ms = compute_next_museum_due_ms(
                now_ms,
                min_remaining_s=min_rem_s,
                dispatched_count=dispatched_count,
                use_short_retry=(has_unmet_order or slots_unrecognized),
                retry_interval_ms=retry_interval_ms,
                cycle_ms=cycle_ms,
            )
            await _persist_museum_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due_ms,
                now_ms=now_ms,
            )

        effective_wait_minutes = (
            max(1, round((next_due_ms - now_ms) / 60_000))
            if (next_due_ms is not None and next_due_ms > now_ms)
            else retry_minutes
        )
        truncated_by_return = bool(
            next_due_ms is not None and next_due_ms < now_ms + retry_interval_ms
        )

        result = MuseumExploreResult(
            enabled=True,
            verified=True,
            claimed_count=claimed_count,
            dispatched_count=dispatched_count,
            exploring_count=exploring_count,
            idle_count=idle_count,
            min_remaining_s=min_rem_s,
            next_due_at_ms=next_due_ms,
            teams=teams,
            maps=maps,
            has_unmet_order=has_unmet_order,
            slots_unrecognized=slots_unrecognized,
            skipped_reason=(
                ""
                if made_progress
                else (
                    "unmet_order_retry"
                    if has_unmet_order
                    else (
                        "slots_unrecognized_retry"
                        if slots_unrecognized
                        else (
                            "all_teams_exploring"
                            if exploring_count > 0
                            else (notes[0] if notes else "no_actionable_team")
                        )
                    )
                )
            ),
            target_factor=target_factor,
            effective_factor=effective_factor,
            notes=tuple(notes),
        )
        ctx.set_module_output(_MUSEUM_OUTPUT_KEY, result)

        event: TaskEventContribution | None = None
        fallback_cycle_s = cycle_hours * 3600
        if made_progress:
            if has_unmet_order:
                event_desc = (
                    f"仍有探宝物资不足，按最早返航将于约 {effective_wait_minutes} 分钟后再次唤醒检查"
                    if truncated_by_return
                    else f"仍有探宝物资不足，将于 {effective_wait_minutes} 分钟后再次唤醒检查"
                )
            else:
                event_desc = f"探索中 {exploring_count} 队（{cycle_hours}小时档），将在约 {max(1, (min_rem_s or fallback_cycle_s) // 60)} 分钟后再次巡检"
            event = TaskEventContribution(
                module=MUSEUM_CARD_NAME,
                title=f"博物馆探宝：领奖 {claimed_count} 队，委派 {dispatched_count} 队",
                desc=event_desc,
                status="success",
                meta={
                    "claimedCount": claimed_count,
                    "dispatchedCount": dispatched_count,
                    "exploringCount": exploring_count,
                    "hasUnmetOrder": has_unmet_order,
                    "targetFactor": target_factor,
                    "effectiveFactor": effective_factor,
                    **({"notes": list(notes)} if notes else {}),
                },
            )
        elif slots_unrecognized:
            event = TaskEventContribution(
                module=MUSEUM_CARD_NAME,
                title="博物馆探宝：槽位状态未识别，待重检",
                desc=f"探险寻宝面板已验真但未识别出有效小队状态，将于 {effective_wait_minutes} 分钟后重试",
                status="warning",
                meta={
                    "unknownSlots": unknown_count,
                    "retryIntervalMs": retry_interval_ms,
                },
            )

        if (
            (made_progress or has_unmet_order or slots_unrecognized)
            and next_due_ms is not None
            and next_due_ms > now_ms
        ):
            if has_unmet_order:
                wait_summary = (
                    f"探宝订单物资不足，按最早返航将于约 {effective_wait_minutes} 分钟后重试"
                    if truncated_by_return
                    else f"探宝订单物资不足，将于 {effective_wait_minutes} 分钟后重试"
                )
            elif slots_unrecognized:
                wait_summary = (
                    f"探险小队槽位状态未识别，将于 {effective_wait_minutes} 分钟后重试"
                )
            elif exploring_count > 0:
                wait_summary = f"探索中 {exploring_count} 队，预计约 {max(1, (min_rem_s or fallback_cycle_s) // 60)} 分钟后返航"
            else:
                wait_summary = f"等待下一轮 {cycle_hours} 小时探宝巡检"
            return TaskExecutionDraft.waiting_schedule(
                int(next_due_ms),
                persistent=True,
                wait_summary=wait_summary,
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                event=event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress),
            verified_noop_reason=(
                f"探宝订单物资不足，已设定 {effective_wait_minutes} 分钟后再次唤醒"
                if (not made_progress and has_unmet_order)
                else (
                    "探宝队伍均在探索中，已按实测倒计时刷新冷却"
                    if (not made_progress and exploring_count > 0)
                    else (
                        "博物馆探宝界面已验真，当前无待领奖或可派遣队伍"
                        if not made_progress
                        else ""
                    )
                )
            ),
            event=event,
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
        wait_s = post_click_settle_s(ctx)
        for step_idx in range(5):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if is_clean_hud_frame(ctx, frame):
                return
            try:
                hud = ctx.ports.vision.check_clean_hud(frame.frame_bgr)
                has_red_back = bool(hud.has_red_back_button)
            except RuntimeError:
                has_red_back = False

            # 若位于恭喜获得浮层或地图详情弹窗（或无红返回），先点安全空白区收起弹窗
            congrats_ok, _ = is_congrats_overlay_frame(ctx, frame)
            if congrats_ok or not has_red_back:
                dismiss_museum_modal_if_open(
                    ctx,
                    label=f"museum:withdraw_dismiss_{step_idx}",
                    settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
                )
                continue

            # 若位于探险寻宝或博物馆展厅（存在红返回），逐层点击左下角红色返回箭头
            click_museum_red_back(
                ctx,
                label=f"museum:withdraw_red_back_{step_idx}",
                settle_s=max(0.55, wait_s) if wait_s > 0.0 else 0.0,
            )


class IslandMuseumModule(BaseGameplayModule):
    """博物馆探宝玩法模块薄宿主（`island.museum`，一等注册 + 「博物馆探宝」卡片投影）。"""

    descriptor = ModuleDescriptor(
        module_id=MUSEUM_MODULE_ID,
        target_card=MUSEUM_CARD_NAME,
        domain="island",
        priority=55,
        demand_source="museum",
        establishes_reservation=True,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._explore_task = IslandMuseumExploreTask(module_id=MUSEUM_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._explore_task,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        raw_out = ctx.get_module_output(_MUSEUM_OUTPUT_KEY)
        result = raw_out if isinstance(raw_out, MuseumExploreResult) else None
        enabled = _is_museum_explore_enabled(ctx)
        return build_museum_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=result,
            enabled=enabled,
            now_ms=ctx.now_ms(),
        )


__all__ = [
    "IslandMuseumExploreTask",
    "IslandMuseumModule",
    "MUSEUM_DETAIL_PRIMARY_BTN_PT",
    "MUSEUM_DISPATCH_AUTO_FILL_PT",
    "MUSEUM_DISPATCH_CONFIRM_PT",
    "MUSEUM_EXPLORE_TASK_ID",
    "MUSEUM_MODULE_ID",
]
