"""基地生产建筑单次排产、原地批量秒产与槽1探查排空（L6）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import math
from typing import Any, Literal

import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.factory_progress_bridge import (
    persist_factory_progress_state,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    apply_detail_card_truth_sync,
    needs_instant_probe,
    record_building_action_mutation,
    sanitize_factory_countdown_seconds,
)
from backend.engine.modules.island.factory.collect_ops import claim_visible_bubble_once
from backend.engine.modules.island.factory.layout import (
    DEFAULT_FACTORY_CLAIM_BUBBLE_SETTLE_S,
    DEFAULT_FACTORY_QUEUE_CAPACITY,
    DEFAULT_INSTANT_ANIMATION_PROBE_S,
    DEFAULT_INSTANT_PACED_CHECK_EVERY,
    DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S,
    DEFAULT_INSTANT_PACED_QUEUE_BREATHER_SLOTS,
    DEFAULT_INSTANT_VERIFY_MAX_ROUNDS,
    FACTORY_CLAIMABLE_PT,
    FACTORY_CLAIMABLE_ROI,
    FACTORY_DETAIL_ROI,
    FACTORY_INGREDIENTS_ROI,
    FACTORY_PRODUCE_BTN_PT,
    FACTORY_QUEUE_ROI,
    FACTORY_SLOT1_COUNTDOWN_ROI,
    FACTORY_TOAST_ROI,
)
from backend.engine.modules.island.factory.ledger_sync import (
    apply_batch_instant_stock_delta_fac,
    compute_max_affordable_fac,
    confirm_instant_permanent_fac,
    confirm_long_non_instant_fac,
    is_instant_probe_enabled_fac,
    is_live_rhythm_fac,
    observed_queue_occupied_fac,
    post_click_settle_s_fac,
    sample_instant_paced_interval_s_fac,
    check_recipe_detail_precondition,
)
from backend.engine.modules.island.factory.navigation import (
    click_verified_fac,
    dismiss_shortage_modal_fac,
    safe_click_fac,
    select_recipe_slot_fac,
)
from backend.engine.modules.island.factory.slot1_drain import (
    DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    DEFAULT_SLOT1_PROBE_POLL_S,
    Slot1DrainResult as _Slot1DrainResult,
    Slot1Observation,
    probe_and_drain_non_empty_slot1,
)
from backend.engine.modules.island.factory.stock_scan import (
    read_detail_card_snapshot,
    refresh_building_stock_after_claim,
    sync_detail_card_truth,
)
from backend.engine.modules.island.factory.vision import (
    count_occupied_queue_slots_visual_fac,
    extract_detail_fingerprint_fac,
    has_visual_queue_slot_cards_fac,
    read_produce_button_duration_seconds_fac,
    slot1_upper_icon_crop_fac,
    count_visual_occupied_queue_slots,
    identify_queue_slots_self_referenced,
    ordered_recipes_for_building,
    parse_detail_stock_quantity,
    parse_recipe_ingredient_stocks,
    prepare_queue_slot_templates,
)
from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    RecipeNode,
)
from backend.engine.shared.time_utils import (
    parse_duration_seconds,
    parse_duration_seconds_optional,
    parse_named_counts,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    frame_mad,
    ocr_roi,
    pause_instant_craft,
    raise_if_interrupted,
    sleep_interruptible,
    sleep_preemptible,
)
from backend.vision.ports import CapturedFrame


def probe_and_drain_non_empty_slot1_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    *,
    frame: CapturedFrame,
    templates: Sequence[tuple[str, np.ndarray, np.ndarray]],
    initial_slot1_item: str,
    initial_queue_occupied: int,
    initial_slot_items: list[str | None] | None,
    initial_bldg_in_progress: Mapping[str, int],
    initial_slot1_remaining_s: float | None,
    effective_instant_items: set[str],
    prior_observed: Collection[str],
    newly_observed_instant: set[str],
    probe_timeout_s: float = DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    poll_interval_s: float = DEFAULT_SLOT1_PROBE_POLL_S,
) -> _Slot1DrainResult:
    """薄适配封装：桥接视觉观测与独立子模块 `_factory_slot1_drain.probe_and_drain_non_empty_slot1`。"""
    prepared_templates = prepare_queue_slot_templates(templates) if templates else None
    init_obs = Slot1Observation(
        slot1_item=initial_slot1_item or None,
        queue_occupied=initial_queue_occupied,
        slot_items=list(initial_slot_items) if initial_slot_items is not None else None,
        bldg_in_progress=dict(initial_bldg_in_progress),
        slot1_remaining_s=initial_slot1_remaining_s,
    )
    poll_cache: dict[str, Any] = {
        "obs": init_obs,
        "slot1_crop": slot1_upper_icon_crop_fac(frame.frame_bgr),
    }

    def _observe(obs_frame: CapturedFrame) -> Slot1Observation:
        prev_obs: Slot1Observation = poll_cache["obs"]
        cur_crop = slot1_upper_icon_crop_fac(obs_frame.frame_bgr)
        has_visual_cards = has_visual_queue_slot_cards_fac(obs_frame.frame_bgr)
        if (
            templates
            and has_visual_cards
            and prev_obs.slot1_item
            and prev_obs.queue_occupied > 0
            and cur_crop is not None
            and poll_cache["slot1_crop"] is not None
        ):
            vis_occ = count_occupied_queue_slots_visual_fac(obs_frame.frame_bgr)
            if (
                vis_occ == prev_obs.queue_occupied
                and frame_mad(cur_crop, poll_cache["slot1_crop"]) < 4.0
            ):
                return prev_obs

        obs_slot1: str | None = None
        obs_slots: list[str | None] | None = None
        obs_map: dict[str, int] = {}
        matched_cnt = 0
        if templates:
            obs_slots = identify_queue_slots_self_referenced(
                obs_frame.frame_bgr,
                templates,
                prepared_templates=prepared_templates,
            )
            obs_slot1 = obs_slots[0] if obs_slots else None
            for s_it in obs_slots:
                if s_it is not None:
                    obs_map[s_it] = obs_map.get(s_it, 0) + 1
                    matched_cnt += 1
        else:
            obs_map = parse_named_counts(
                ocr_roi(
                    ctx,
                    obs_frame,
                    FACTORY_QUEUE_ROI,
                    roi_name="factory_queue",  # type: ignore[arg-type]
                )
            )
            obs_slot1 = next(iter(obs_map.keys()), None)
            matched_cnt = sum(obs_map.values())
        occ = min(
            DEFAULT_FACTORY_QUEUE_CAPACITY,
            max(matched_cnt, observed_queue_occupied_fac(ctx, obs_frame)),
        )
        # 仅当队首变更/未知或尚无倒计时记录时才读第 1 槽倒计时 OCR，避免 5s 轮询重复 OCR
        need_cd_ocr = occ > 0 and (
            obs_slot1 is None
            or obs_slot1 != prev_obs.slot1_item
            or occ != prev_obs.queue_occupied
            or prev_obs.slot1_remaining_s is None
        )
        if need_cd_ocr:
            cd_text = " ".join(
                line.text.strip()
                for line in ocr_roi(
                    ctx,
                    obs_frame,
                    FACTORY_SLOT1_COUNTDOWN_ROI,
                    roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
                )
            )
            cd_raw = parse_duration_seconds_optional(cd_text)

            cd1 = sanitize_factory_countdown_seconds(cd_raw)
        elif occ <= 0:
            cd1 = None
        else:
            cd1 = prev_obs.slot1_remaining_s
        out_obs = Slot1Observation(
            slot1_item=obs_slot1,
            queue_occupied=occ,
            slot_items=obs_slots,
            bldg_in_progress=obs_map,
            slot1_remaining_s=cd1,
        )
        poll_cache["obs"] = out_obs
        poll_cache["slot1_crop"] = cur_crop
        return out_obs

    def _capture_next() -> CapturedFrame:
        return capture_frame(ctx)  # type: ignore[arg-type]

    return probe_and_drain_non_empty_slot1(
        ctx,
        state,
        frame=frame,
        initial_observation=init_obs,
        effective_instant_items=effective_instant_items,
        prior_observed=prior_observed,
        newly_observed_instant=newly_observed_instant,
        observe_frame=_observe,
        capture_next_frame=_capture_next,
        confirm_instant_permanent=lambda item: confirm_instant_permanent_fac(
            ctx, state, item
        ),
        confirm_long_non_instant=lambda item, dur_s: confirm_long_non_instant_fac(
            ctx, state, item, dur_s
        ),
        queue_capacity=DEFAULT_FACTORY_QUEUE_CAPACITY,
        probe_timeout_s=probe_timeout_s,
        poll_interval_s=poll_interval_s,
    )


def _preflight_detail_gate_and_sync(
    ctx: TaskExecutionContext | CycleContext,
    prog_state: Any,
    detail_frame: CapturedFrame,
    *,
    node: RecipeNode,
    live_calibrated_items: set[str] | None,
    working_stock: dict[str, int] | None,
    mandatory_gap_ref: dict[str, int] | None,
    working_stock_is_raw: bool,
) -> tuple[
    Literal["shortage", "already_satisfied", "stock_cap"] | None,
    int | None,
    tuple[tuple[int, int], ...],
]:
    """点击生产前的详情卡双重准入、ADR-0016 零额外点击校真与前后变化指纹提取。"""
    if not is_live_rhythm_fac(ctx) and dismiss_shortage_modal_fac(
        ctx, detail_frame, label="stage3_6_shortage_modal_close"
    ):
        return "shortage", None, ()
    detail_gate = check_recipe_detail_precondition(
        ctx,
        detail_frame,
        node=node,
        live_calibrated_items=live_calibrated_items,
        working_stock=working_stock,
        mandatory_gap_ref=mandatory_gap_ref,
        working_stock_is_raw=working_stock_is_raw,
    )
    if detail_gate in ("already_satisfied", "stock_cap", "shortage"):
        return detail_gate, None, ()

    if prog_state.dynamic.calibrated and node is not None:
        detail_lines = ocr_roi(
            ctx,
            detail_frame,
            FACTORY_DETAIL_ROI,
            roi_name="factory_recipe_detail",  # type: ignore[arg-type]
        )
        observed_stock = parse_detail_stock_quantity(detail_lines)
        observed_ings = parse_recipe_ingredient_stocks(
            ocr_roi(
                ctx,
                detail_frame,
                FACTORY_INGREDIENTS_ROI,
                roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
            ),
            node,
        )
        if observed_stock is not None:
            sync_result = apply_detail_card_truth_sync(
                prog_state,
                item=node.item,
                observed_stock=observed_stock,
                observed_ingredients=observed_ings or None,
            )
            if sync_result.drift_detected:
                prog_state.dynamic.dirty_reason = "detail_card_stock_drift"
                persist_factory_progress_state(ctx, prog_state)

    pre_detail_qty, pre_detail_fracs = extract_detail_fingerprint_fac(ctx, detail_frame)
    return None, pre_detail_qty, pre_detail_fracs


def _finalize_instant_crafted_once(
    ctx: TaskExecutionContext | CycleContext,
    prog_state: Any,
    *,
    official_name: str,
    node: RecipeNode,
    frame: CapturedFrame,
    claim_bubble_on_instant: bool,
    has_claimable_ui: bool,
    before_text: str,
    after_text: str,
) -> tuple[Literal["crafted_instant"], bool, ActionEvidence]:
    """确认秒产永久收录、按需收起可领取气泡并记录动态账本增量。"""
    if claim_bubble_on_instant and has_claimable_ui:
        click_verified_fac(
            ctx,
            frame,
            anchor_name="factory_claimable",
            expected_pt=FACTORY_CLAIMABLE_PT,
            panel_verified=True,
            label=f"stage4:instant_claim:{official_name}:{node.item}",
            safe_radius_px=4.0,
            settle_s=0.0,
        )
    produced = max(1, node.yield_per_batch)
    confirm_instant_permanent_fac(ctx, prog_state, node.item)
    record_building_action_mutation(
        prog_state,
        building=official_name,
        item=node.item,
        is_instant=True,
        now_ms=ctx.now_ms(),
        recipes=ctx.recipes,
        yield_qty=produced,
    )
    persist_factory_progress_state(ctx, prog_state)
    return (
        "crafted_instant",
        True,
        ActionEvidence(
            kind="factory_instant_crafted",
            summary=f"{official_name} 秒产瞬领 {node.item}×{produced}",
            before=before_text or "idle",
            after=after_text or "claimed",
            delta=produced,
            frame_id=frame.frame_id,
        ),
    )


def _probe_empty_slot1_after_click(
    ctx: TaskExecutionContext | CycleContext,
    prog_state: Any,
    *,
    official_name: str,
    node: RecipeNode,
    slot1_text: str,
    rem_secs: int,
    post_queue_count: int,
    pre_detail_qty: int | None,
    claim_bubble_on_instant: bool,
) -> tuple[
    tuple[Literal["crafted_instant", "shortage", "preempted"], bool, ActionEvidence | None]
    | None,
    int,
    bool,
]:
    """空槽 3.0s 探测：经 50ms 可打断等待复核第 1 槽，判定秒产永久晋升或当日非秒产。"""
    if sleep_preemptible(ctx, DEFAULT_INSTANT_ANIMATION_PROBE_S):
        return ("preempted", False, None), rem_secs, False
    probe_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if dismiss_shortage_modal_fac(
        ctx, probe_frame, label="stage3_6_shortage_modal_close"
    ):
        return ("shortage", False, None), rem_secs, False
    probe_claim_text = "".join(
        line.text
        for line in ocr_roi(
            ctx,
            probe_frame,
            FACTORY_CLAIMABLE_ROI,
            roi_name="factory_claimable",  # type: ignore[arg-type]
        )
    )
    probe_slot1_text = " ".join(
        line.text.strip()
        for line in ocr_roi(
            ctx,
            probe_frame,
            FACTORY_SLOT1_COUNTDOWN_ROI,
            roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
        )
    )
    raw_probe_rem = parse_duration_seconds(probe_slot1_text) if probe_slot1_text else 0
    clean_probe_rem = sanitize_factory_countdown_seconds(
        raw_probe_rem if raw_probe_rem > 0 else None,
        recipe_duration_s=node.duration_seconds,
    )
    probe_rem_secs = int(clean_probe_rem) if clean_probe_rem is not None else 0
    probe_queue_count = observed_queue_occupied_fac(ctx, probe_frame)
    probe_detail_qty, _probe_detail_fracs = extract_detail_fingerprint_fac(
        ctx, probe_frame
    )
    effective_post_queue_count = max(post_queue_count, 1 if rem_secs > 0 else 0)
    effective_probe_queue_count = max(
        probe_queue_count, 1 if probe_rem_secs > 0 else 0
    )

    probe_queue_emptied = effective_probe_queue_count == 0 or (
        effective_post_queue_count > 0
        and effective_probe_queue_count < effective_post_queue_count
    )
    probe_stock_increased = (
        probe_detail_qty is not None
        and pre_detail_qty is not None
        and probe_detail_qty > pre_detail_qty
    )
    probe_is_short = 0 < probe_rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    probe_has_claimable_ui = ("可领取" in probe_claim_text) or (
        "领取" in probe_claim_text
    )

    if probe_queue_emptied or probe_stock_increased or probe_is_short:
        if probe_is_short and not probe_has_claimable_ui:
            sleep_interruptible(ctx, float(probe_rem_secs))  # type: ignore[arg-type]
        res = _finalize_instant_crafted_once(
            ctx,
            prog_state,
            official_name=official_name,
            node=node,
            frame=probe_frame,
            claim_bubble_on_instant=claim_bubble_on_instant,
            has_claimable_ui=probe_has_claimable_ui,
            before_text=slot1_text,
            after_text=probe_claim_text or probe_slot1_text,
        )
        return res, rem_secs, False

    if effective_probe_queue_count > 0:
        confirm_long_non_instant_fac(
            ctx,
            prog_state,
            node.item,
            float(probe_rem_secs)
            if probe_rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
            else None,
        )
        if probe_rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS:
            return None, probe_rem_secs, True

    return None, rem_secs, False


def try_click_produce_once_fac(
    ctx: TaskExecutionContext | CycleContext,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    is_instant_mode: bool,
    ordered_recipes: Sequence[RecipeNode] | None = None,
    scroll_state: dict[str, bool] | None = None,
    live_calibrated_items: set[str] | None = None,
    working_stock: dict[str, int] | None = None,
    mandatory_gap_ref: dict[str, int] | None = None,
    working_stock_is_raw: bool = False,
    already_selected: bool = False,
    claim_bubble_on_instant: bool = True,
) -> tuple[
    Literal[
        "crafted_instant",
        "queued_long",
        "queue_full",
        "stock_cap",
        "shortage",
        "already_satisfied",
        "no_change",
        "preempted",
    ],
    bool,
    ActionEvidence | None,
]:
    """单次安全排产（含正交实效校验）：选配方 -> 详情卡双重准入 -> 点击生产 -> 以倒计时/气泡/队列/详情变化正交核验入队或秒产。"""
    select_recipe_slot_fac(
        ctx,
        official_name=official_name,
        node=node,
        slot_fallback_idx=slot_fallback_idx,
        is_instant_mode=is_instant_mode,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
    )
    detail_frame = capture_frame(ctx)  # type: ignore[arg-type]
    prog_state = resolve_factory_progress_state(ctx)
    pre_visual_slots = count_visual_occupied_queue_slots(detail_frame.frame_bgr)
    pre_queue_count = observed_queue_occupied_fac(ctx, detail_frame)
    skip_repeat_detail_ocr = (
        already_selected
        and not is_instant_mode
        and pre_queue_count > 0
        and is_live_rhythm_fac(ctx)
        and has_visual_queue_slot_cards_fac(detail_frame.frame_bgr)
    )
    if skip_repeat_detail_ocr:
        pre_detail_qty: int | None = None
        pre_detail_fracs: tuple[tuple[int, int], ...] = ()
    else:
        gate_stop, pre_detail_qty, pre_detail_fracs = _preflight_detail_gate_and_sync(
            ctx,
            prog_state,
            detail_frame,
            node=node,
            live_calibrated_items=live_calibrated_items,
            working_stock=working_stock,
            mandatory_gap_ref=mandatory_gap_ref,
            working_stock_is_raw=working_stock_is_raw,
        )
        if gate_stop is not None:
            return gate_stop, False, None

    safe_click_fac(
        ctx,
        FACTORY_PRODUCE_BTN_PT[0],
        FACTORY_PRODUCE_BTN_PT[1],
        label=f"stage4:produce:{official_name}:{node.item}",
        safe_radius_px=6.0,
        settle_s=0.0,
    )
    if is_instant_mode:
        pause_instant_craft(ctx)  # type: ignore[arg-type]
    else:
        safe_settle = post_click_settle_s_fac(ctx)
        if safe_settle > 0.0:
            sleep_interruptible(ctx, safe_settle)  # type: ignore[arg-type]

    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if (
        pre_queue_count > 0
        and not is_instant_mode
        and is_live_rhythm_fac(ctx)
        and has_visual_queue_slot_cards_fac(post_frame.frame_bgr)
    ):
        fast_post_q = count_occupied_queue_slots_visual_fac(post_frame.frame_bgr)
        if fast_post_q > pre_queue_count:
            produced = max(1, node.yield_per_batch)
            record_building_action_mutation(
                prog_state,
                building=official_name,
                item=node.item,
                is_instant=False,
                now_ms=ctx.now_ms(),
                slot1_remaining_s=None,
                recipes=ctx.recipes,
                ingredients=dict(node.ingredients),
            )
            persist_factory_progress_state(ctx, prog_state)
            return (
                "queued_long",
                False,
                ActionEvidence(
                    kind="factory_long_queued",
                    summary=f"{official_name} 长耗时入队 {node.item}×{produced}",
                    before=pre_queue_count,
                    after=fast_post_q,
                    delta=produced,
                    frame_id=post_frame.frame_id,
                ),
            )

    if dismiss_shortage_modal_fac(
        ctx, post_frame, label="stage3_6_shortage_modal_close"
    ):
        return "shortage", False, None

    toast_lines = ocr_roi(
        ctx,
        post_frame,
        FACTORY_TOAST_ROI,
        roi_name="factory_toast",  # type: ignore[arg-type]
    )
    toast_text = "".join(line.text for line in toast_lines)
    if "队列已满" in toast_text:
        return "queue_full", False, None
    if "库存已达上限" in toast_text or "已达上限" in toast_text:
        return "stock_cap", False, None

    claim_lines = ocr_roi(
        ctx,
        post_frame,
        FACTORY_CLAIMABLE_ROI,
        roi_name="factory_claimable",  # type: ignore[arg-type]
    )
    claim_text = "".join(line.text for line in claim_lines)
    slot1_lines = ocr_roi(
        ctx,
        post_frame,
        FACTORY_SLOT1_COUNTDOWN_ROI,
        roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
    )
    slot1_text = " ".join(line.text.strip() for line in slot1_lines)
    raw_rem_secs = parse_duration_seconds(slot1_text) if slot1_text else 0
    clean_rem_secs = sanitize_factory_countdown_seconds(
        raw_rem_secs if raw_rem_secs > 0 else None,
        recipe_duration_s=node.duration_seconds,
    )
    rem_secs = int(clean_rem_secs) if clean_rem_secs is not None else 0

    post_queue_count = observed_queue_occupied_fac(ctx, post_frame)
    post_detail_qty, post_detail_fracs = extract_detail_fingerprint_fac(ctx, post_frame)
    queue_increased = post_queue_count > pre_queue_count
    post_stock_increased = (
        pre_detail_qty is not None
        and post_detail_qty is not None
        and post_detail_qty > pre_detail_qty
    )
    has_claimable_ui = ("可领取" in claim_text) or ("领取" in claim_text)
    is_short_countdown = 0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    has_long_countdown = rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS

    if pre_queue_count == 0 and (post_stock_increased or is_short_countdown):
        if is_short_countdown and not post_stock_increased:
            sleep_interruptible(ctx, float(rem_secs))  # type: ignore[arg-type]
            if getattr(ctx, "ports", None) is not None:
                for _ in range(6):
                    drain_f = capture_frame(ctx)  # type: ignore[arg-type]
                    if observed_queue_occupied_fac(ctx, drain_f) <= 0:
                        break
                    if sleep_preemptible(ctx, 0.2):
                        break
        return _finalize_instant_crafted_once(
            ctx,
            prog_state,
            official_name=official_name,
            node=node,
            frame=post_frame,
            claim_bubble_on_instant=claim_bubble_on_instant,
            has_claimable_ui=has_claimable_ui,
            before_text=slot1_text,
            after_text=claim_text or slot1_text,
        )

    detail_changed = (
        pre_detail_qty is not None
        and post_detail_qty is not None
        and post_detail_qty != pre_detail_qty
    ) or (
        bool(pre_detail_fracs)
        and bool(post_detail_fracs)
        and post_detail_fracs != pre_detail_fracs
    )

    if pre_queue_count == 0 and (
        has_long_countdown or queue_increased or detail_changed
    ):
        should_probe = (
            needs_instant_probe(prog_state, node.item)
            or node.item in prog_state.permanent.permanent_instant_items
        )
        if is_instant_probe_enabled_fac(ctx) and should_probe:
            probe_early, rem_secs, probe_long = _probe_empty_slot1_after_click(
                ctx,
                prog_state,
                official_name=official_name,
                node=node,
                slot1_text=slot1_text,
                rem_secs=rem_secs,
                post_queue_count=post_queue_count,
                pre_detail_qty=pre_detail_qty,
                claim_bubble_on_instant=claim_bubble_on_instant,
            )
            if probe_early is not None:
                return probe_early
            if probe_long:
                has_long_countdown = True

    post_visual_slots = count_visual_occupied_queue_slots(post_frame.frame_bgr)
    if post_visual_slots > pre_visual_slots:
        queue_increased = True

    if has_long_countdown or queue_increased or detail_changed:
        produced = max(1, node.yield_per_batch)
        if not is_instant_mode:
            record_building_action_mutation(
                prog_state,
                building=official_name,
                item=node.item,
                is_instant=False,
                now_ms=ctx.now_ms(),
                slot1_remaining_s=float(rem_secs) if rem_secs > 0 else None,
                recipes=ctx.recipes,
                ingredients=dict(node.ingredients),
            )
            persist_factory_progress_state(ctx, prog_state)
        return (
            "queued_long",
            False,
            ActionEvidence(
                kind="factory_long_queued",
                summary=f"{official_name} 长耗时入队 {node.item}×{produced}",
                before=pre_queue_count,
                after=slot1_text or post_queue_count,
                delta=produced,
                frame_id=post_frame.frame_id,
            ),
        )

    return "no_change", False, None


def _update_observed_stock_cap(
    observed_stock_cap_ref: list[int | None] | None,
    obs_cap: int | None,
) -> None:
    if observed_stock_cap_ref is not None and obs_cap is not None:
        if observed_stock_cap_ref[0] is None or obs_cap > observed_stock_cap_ref[0]:
            observed_stock_cap_ref[0] = obs_cap


def _preflight_batch_instant_entry(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState | None,
    *,
    official_name: str,
    node: RecipeNode,
    cap: int,
    target_need: int,
    act_idx: int,
    already_selected: bool,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    working_inventory: dict[str, int],
    free_slots_by_building: dict[str, int],
    slot1_blocked_buildings: set[str],
    live_calibrated_items: set[str],
    fill_to_cap: bool,
    observed_stock_cap_ref: list[int | None] | None,
    verified_detail_items: set[str] | None,
) -> tuple[
    tuple[int, str, CapturedFrame | None, bool] | None,
    CapturedFrame,
    int | None,
    int,
    int,
    bool,
]:
    """批量秒产前检：选格、详情门禁、动工前跨槽防误杀与目标水位 `desired_stock` 计算。"""
    select_recipe_slot_fac(
        ctx,
        official_name=official_name,
        node=node,
        slot_fallback_idx=act_idx,
        is_instant_mode=True,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
    )
    detail_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if dismiss_shortage_modal_fac(
        ctx, detail_frame, label="stage3_6_shortage_modal_close"
    ):
        return (0, "shortage", detail_frame, False), detail_frame, None, 0, 0, False
    gate = check_recipe_detail_precondition(
        ctx,
        detail_frame,
        node=node,
        live_calibrated_items=live_calibrated_items,
        working_stock=working_inventory,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )
    if (
        state is not None
        and node.duration_seconds is None
        and node.item not in state.daily.base_durations_s
    ):
        raw_dur_pre = read_produce_button_duration_seconds_fac(ctx, detail_frame)
        if raw_dur_pre is not None and raw_dur_pre > 0:
            state.daily.base_durations_s[node.item] = raw_dur_pre

    if gate in ("already_satisfied", "stock_cap", "shortage"):
        obs_s_early, obs_ings_early, obs_cap_early = read_detail_card_snapshot(
            ctx, detail_frame, node
        )
        sync_detail_card_truth(
            ctx,
            state,
            node,
            obs_stock=obs_s_early,
            obs_ings=obs_ings_early,
            raw_inventory=working_inventory,
        )
        _update_observed_stock_cap(observed_stock_cap_ref, obs_cap_early)
        if verified_detail_items is not None and obs_s_early is not None:
            verified_detail_items.add(node.item)
        return (0, gate, detail_frame, False), detail_frame, None, 0, 0, False

    pre_queue_occ = observed_queue_occupied_fac(ctx, detail_frame)
    pre_queue_was_empty = pre_queue_occ == 0
    pre_slot1_item: str | None = None
    if not pre_queue_was_empty:
        pre_q_map = parse_named_counts(
            ocr_roi(
                ctx,
                detail_frame,
                FACTORY_QUEUE_ROI,
                roi_name="factory_queue",  # type: ignore[arg-type]
            )
        )
        pre_slot1_item = next(iter(pre_q_map.keys()), None)
        if pre_slot1_item is None and state is not None:
            bq_pre = state.dynamic.buildings.get(official_name)
            if bq_pre is not None and bq_pre.queue_slots:
                pre_slot1_item = bq_pre.queue_slots[0]
        if pre_slot1_item != node.item:
            slot1_blocked_buildings.add(official_name)
            free_slots_by_building[official_name] = max(
                0, DEFAULT_FACTORY_QUEUE_CAPACITY - pre_queue_occ
            )
            return (0, "slot1_blocked", detail_frame, False), detail_frame, None, 0, 0, False
    allow_self_heal_demote = pre_queue_was_empty or (pre_slot1_item == node.item)

    stock_before, observed_ings_before, obs_cap_before = read_detail_card_snapshot(
        ctx, detail_frame, node
    )
    sync_detail_card_truth(
        ctx,
        state,
        node,
        obs_stock=stock_before,
        obs_ings=observed_ings_before,
        raw_inventory=working_inventory,
    )
    _update_observed_stock_cap(observed_stock_cap_ref, obs_cap_before)
    if verified_detail_items is not None and stock_before is not None:
        verified_detail_items.add(node.item)

    eff_stock_before = (
        max(0, stock_before)
        if stock_before is not None
        else working_inventory.get(node.item, 0)
    )
    cap_need = max(0, cap - eff_stock_before)
    need = cap_need if fill_to_cap else min(max(0, target_need), cap_need)
    if need <= 0:
        return (
            (
                0,
                ("stock_cap" if eff_stock_before >= cap else "already_satisfied"),
                detail_frame,
                False,
            ),
            detail_frame,
            stock_before,
            eff_stock_before,
            eff_stock_before,
            allow_self_heal_demote,
        )
    desired_stock = min(cap, eff_stock_before + need)
    return None, detail_frame, stock_before, eff_stock_before, desired_stock, allow_self_heal_demote


def _run_paced_click_round(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState | None,
    *,
    official_name: str,
    node: RecipeNode,
    total_clicks: int,
    cur_stock: int,
    eff_stock_before: int,
    desired_stock: int,
    total_delta: int,
    allow_self_heal_demote: bool,
    latest_frame: CapturedFrame,
    effective_instant_items: set[str],
    slot1_blocked_buildings: set[str],
    free_slots_by_building: dict[str, int],
) -> tuple[int, CapturedFrame, dict[str, Any]]:
    """执行单轮定拍稳点（每 6 下 0 点击复核、占槽 >=5 喘息 5s、自愈降级与跨槽阻塞检测）。"""
    sent_clicks = 0
    last_checked_stock = cur_stock
    flags: dict[str, Any] = {
        "soft_preempted": False,
        "stopped_by_shortage": False,
        "stopped_by_stall": False,
        "demoted_long": False,
        "demoted_delta": 0,
        "cross_slot_blocked": False,
        "cross_slot_delta": 0,
    }

    for _ in range(total_clicks):
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if ctx.should_preempt():
            flags["soft_preempted"] = True
            break
        safe_click_fac(
            ctx,
            FACTORY_PRODUCE_BTN_PT[0],
            FACTORY_PRODUCE_BTN_PT[1],
            label=f"stage4:produce:{official_name}:{node.item}",
            safe_radius_px=6.0,
            settle_s=0.0,
        )
        sent_clicks += 1

        interval_s = sample_instant_paced_interval_s_fac(ctx)
        if sleep_preemptible(ctx, interval_s):
            flags["soft_preempted"] = True
            break

        if (
            sent_clicks % DEFAULT_INSTANT_PACED_CHECK_EVERY == 0
            and sent_clicks < total_clicks
        ):
            mid_frame = capture_frame(ctx)  # type: ignore[arg-type]
            latest_frame = mid_frame
            if dismiss_shortage_modal_fac(
                ctx, mid_frame, label="stage3_6_shortage_modal_close"
            ):
                flags["stopped_by_shortage"] = True
                break
            mid_lines = ocr_roi(
                ctx,
                mid_frame,
                FACTORY_DETAIL_ROI,
                roi_name="factory_recipe_detail",  # type: ignore[arg-type]
            )
            if not mid_lines:
                mid_lines = ocr_roi(
                    ctx,
                    mid_frame,
                    FACTORY_DETAIL_ROI,
                    roi_name="factory_detail",  # type: ignore[arg-type]
                )
            mid_stock = parse_detail_stock_quantity(mid_lines)
            if mid_stock is not None:
                if mid_stock >= desired_stock:
                    last_checked_stock = mid_stock
                    break
                if mid_stock <= last_checked_stock:
                    mid_slot1_text = " ".join(
                        line.text.strip()
                        for line in ocr_roi(
                            ctx,
                            mid_frame,
                            FACTORY_SLOT1_COUNTDOWN_ROI,
                            roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
                        )
                    )
                    raw_mid_rem = (
                        parse_duration_seconds(mid_slot1_text) if mid_slot1_text else 0
                    )
                    clean_mid_rem = sanitize_factory_countdown_seconds(
                        raw_mid_rem if raw_mid_rem > 0 else None,
                    )
                    mid_rem_secs = int(clean_mid_rem) if clean_mid_rem is not None else 0
                    if mid_rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS:
                        mid_q_map = parse_named_counts(
                            ocr_roi(
                                ctx,
                                mid_frame,
                                FACTORY_QUEUE_ROI,
                                roi_name="factory_queue",  # type: ignore[arg-type]
                            )
                        )
                        mid_slot1_item = next(iter(mid_q_map.keys()), None)
                        slot1_confirmed_other = (
                            mid_slot1_item is not None and mid_slot1_item != node.item
                        )
                        if allow_self_heal_demote and not slot1_confirmed_other:
                            if state is not None:
                                confirm_long_non_instant_fac(
                                    ctx, state, node.item, float(mid_rem_secs)
                                )
                            effective_instant_items.discard(node.item)
                            slot1_blocked_buildings.add(official_name)
                            flags["demoted_long"] = True
                            flags["demoted_delta"] = max(
                                0, (mid_stock - eff_stock_before) - total_delta
                            )
                            obs_occ = observed_queue_occupied_fac(ctx, mid_frame)
                            est_occ = max(
                                obs_occ,
                                min(DEFAULT_FACTORY_QUEUE_CAPACITY, sent_clicks),
                            )
                            free_slots_by_building[official_name] = max(
                                0, DEFAULT_FACTORY_QUEUE_CAPACITY - est_occ
                            )
                            break
                        slot1_blocked_buildings.add(official_name)
                        obs_occ = observed_queue_occupied_fac(ctx, mid_frame)
                        free_slots_by_building[official_name] = max(
                            0,
                            DEFAULT_FACTORY_QUEUE_CAPACITY - max(obs_occ, 1),
                        )
                        flags["cross_slot_blocked"] = True
                        flags["cross_slot_delta"] = max(
                            0, (mid_stock - eff_stock_before) - total_delta
                        )
                        break
                    flags["stopped_by_stall"] = True
                    break
                last_checked_stock = mid_stock
            if (
                observed_queue_occupied_fac(ctx, mid_frame)
                >= DEFAULT_INSTANT_PACED_QUEUE_BREATHER_SLOTS
            ):
                if sleep_preemptible(ctx, DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S):
                    flags["soft_preempted"] = True
                    break

    return sent_clicks, latest_frame, flags


def _drain_and_verify_batch_round(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState | None,
    *,
    official_name: str,
    node: RecipeNode,
    cur_stock: int,
    desired_stock: int,
    sent_clicks: int,
    total_sent_clicks: int,
    total_delta: int,
    yield_per: int,
    stock_before: int | None,
    claim_bubble: bool,
    claim_settle_s: float,
    label_prefix: str,
    soft_preempted: bool,
    working_inventory: dict[str, int],
    free_slots_by_building: dict[str, int],
    instant_restocked: dict[str, int],
    observed_stock_cap_ref: list[int | None] | None,
    verified_detail_items: set[str] | None,
) -> tuple[CapturedFrame, int | None, int, bool]:
    """等队尾出队、按需收气泡（含晚落地二次补领）并回写详情卡真值，返回 `(latest_frame, stock_after, round_delta, soft_preempted)`。"""
    claim_check_frame = capture_frame(ctx)  # type: ignore[arg-type]
    dismiss_shortage_modal_fac(ctx, claim_check_frame)
    for _drain_wait in range(35):
        if soft_preempted:
            break
        if observed_queue_occupied_fac(ctx, claim_check_frame) <= 0:
            break
        if sleep_preemptible(ctx, 0.4):
            soft_preempted = True
            break
        claim_check_frame = capture_frame(ctx)  # type: ignore[arg-type]

    claim_label = f"{label_prefix}:batch_instant_claim:{official_name}:{node.item}"
    if claim_bubble:
        after_frame, claimed_once = claim_visible_bubble_once(
            ctx,
            claim_check_frame,
            anchor_label=claim_label,
            settle_s=claim_settle_s,
        )
    else:
        after_frame = claim_check_frame
        claimed_once = False
    latest_frame = after_frame
    stock_after, obs_ings_first, obs_cap_after = read_detail_card_snapshot(
        ctx, after_frame, node
    )
    obs_ings_merged: dict[str, int] = dict(obs_ings_first)

    claimed_any_this_round = bool(claimed_once)
    round_expected_stock = min(desired_stock, cur_stock + sent_clicks * yield_per)
    if (
        claim_bubble
        and not soft_preempted
        and stock_after is not None
        and stock_after < round_expected_stock
    ):
        recheck_input = after_frame
        if not claimed_once:
            if claim_settle_s > 0 and sleep_preemptible(ctx, claim_settle_s):
                soft_preempted = True
            if not soft_preempted:
                recheck_input = capture_frame(ctx)  # type: ignore[arg-type]
                latest_frame = recheck_input
        if not soft_preempted:
            recheck_frame, claimed_again = claim_visible_bubble_once(
                ctx,
                recheck_input,
                anchor_label=claim_label,
                settle_s=claim_settle_s,
            )
            if claimed_again:
                claimed_any_this_round = True
                latest_frame = recheck_frame
                stock_recheck, obs_ings_recheck, obs_cap_recheck = (
                    read_detail_card_snapshot(ctx, recheck_frame, node)
                )
                if stock_recheck is not None:
                    stock_after = stock_recheck
                obs_ings_merged.update(obs_ings_recheck)
                if obs_cap_recheck is not None:
                    obs_cap_after = obs_cap_recheck

    _update_observed_stock_cap(observed_stock_cap_ref, obs_cap_after)
    if stock_after is not None and verified_detail_items is not None:
        verified_detail_items.add(node.item)

    round_delta = 0
    if stock_before is not None and stock_after is not None:
        overall_delta = max(
            0, min(total_sent_clicks * yield_per, stock_after - stock_before)
        )
        round_delta = max(0, overall_delta - total_delta)

    if round_delta > 0:
        apply_batch_instant_stock_delta_fac(
            ctx,
            state,
            node,
            official_name,
            round_delta,
            working_inventory=working_inventory,
            free_slots_by_building=free_slots_by_building,
            instant_restocked=instant_restocked,
        )

    sync_detail_card_truth(
        ctx,
        state,
        node,
        obs_stock=stock_after,
        obs_ings=obs_ings_merged,
        raw_inventory=working_inventory,
    )
    if claimed_any_this_round and state is not None:
        latest_frame, _refreshed_after_claim, post_cap = (
            refresh_building_stock_after_claim(
                ctx,
                latest_frame,
                official_name=official_name,
                ordered_recipes=ordered_recipes_for_building(
                    ctx.recipes, official_name
                ),
                level=None,
                state=state,
                raw_inventory=working_inventory,
                label_prefix=label_prefix,
                pre_inspected_items=(node.item,),
                allow_detail_fallback=False,
            )
        )
        _update_observed_stock_cap(observed_stock_cap_ref, post_cap)
    if (round_delta > 0 or claimed_any_this_round) and state is not None:
        persist_factory_progress_state(ctx, state)

    return latest_frame, stock_after, round_delta, soft_preempted


def batch_instant_craft_in_place_fac(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState | None,
    *,
    official_name: str,
    node: RecipeNode,
    cap: int,
    target_need: int,
    act_idx: int,
    already_selected: bool,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    total_locked: Mapping[str, int],
    working_inventory: dict[str, int],
    free_slots_by_building: dict[str, int],
    slot1_blocked_buildings: set[str],
    live_calibrated_items: set[str],
    instant_restocked: dict[str, int],
    action_evidences: list[ActionEvidence],
    effective_instant_items: set[str],
    prior_observed: Collection[str],
    newly_observed_instant: set[str],
    fill_to_cap: bool = False,
    observed_stock_cap_ref: list[int | None] | None = None,
    verified_detail_items: set[str] | None = None,
    label_prefix: str = "task_produce",
    claim_bubble: bool = True,
    max_verify_rounds: int | None = None,
) -> tuple[int, str, CapturedFrame | None, bool]:
    """全工厂单源定拍稳点秒产补满（供 `collect` / `produce` 共用）。

    1 次选格 + 算准总次数 + 0.22s~0.36s 稳点 + 每 6 下 0 点击复核（占槽 ≥5 自动喘息 5.0s；
    0 增长且第 1 槽长倒计时自动自愈降级）+ 等队尾出队收气泡 + 印刷体 OCR 复核完工
    （晚落地气泡二次补领、吞点差 1~2 件有界补点复核，最多 3 轮且 0 增长即止）。

    返回 `(实际入库件数, outcome, latest_frame, preempted)`。
    """
    if official_name in slot1_blocked_buildings:
        return 0, "slot1_blocked", None, False

    (
        early_ret,
        detail_frame,
        stock_before,
        eff_stock_before,
        desired_stock,
        allow_self_heal_demote,
    ) = _preflight_batch_instant_entry(
        ctx,
        state,
        official_name=official_name,
        node=node,
        cap=cap,
        target_need=target_need,
        act_idx=act_idx,
        already_selected=already_selected,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        working_inventory=working_inventory,
        free_slots_by_building=free_slots_by_building,
        slot1_blocked_buildings=slot1_blocked_buildings,
        live_calibrated_items=live_calibrated_items,
        fill_to_cap=fill_to_cap,
        observed_stock_cap_ref=observed_stock_cap_ref,
        verified_detail_items=verified_detail_items,
    )
    if early_ret is not None:
        return early_ret

    yield_per = max(1, node.yield_per_batch)
    base_settle = post_click_settle_s_fac(ctx)
    claim_settle_s = (
        max(DEFAULT_FACTORY_CLAIM_BUBBLE_SETTLE_S, base_settle)
        if is_live_rhythm_fac(ctx)
        else 0.0
    )

    total_sent_clicks = 0
    total_delta = 0
    cur_stock = eff_stock_before
    last_stock_after: int | None = stock_before
    soft_preempted = False
    stopped_by_shortage = False
    stopped_by_stall = False
    latest_frame: CapturedFrame = detail_frame

    verify_rounds_limit = (
        max(1, int(max_verify_rounds))
        if max_verify_rounds is not None
        else DEFAULT_INSTANT_VERIFY_MAX_ROUNDS
    )
    for verify_round in range(verify_rounds_limit):
        round_need = max(0, desired_stock - cur_stock)
        if round_need <= 0:
            break
        max_affordable = compute_max_affordable_fac(
            node, working_inventory, total_locked
        )
        clicks_for_need = (
            round_need if yield_per == 1 else math.ceil(round_need / yield_per)
        )
        total_clicks = min(clicks_for_need, max_affordable)
        if total_clicks <= 0:
            if verify_round == 0:
                return 0, "shortage", latest_frame, False
            stopped_by_shortage = True
            break

        sent_clicks, latest_frame, flags = _run_paced_click_round(
            ctx,
            state,
            official_name=official_name,
            node=node,
            total_clicks=total_clicks,
            cur_stock=cur_stock,
            eff_stock_before=eff_stock_before,
            desired_stock=desired_stock,
            total_delta=total_delta,
            allow_self_heal_demote=allow_self_heal_demote,
            latest_frame=latest_frame,
            effective_instant_items=effective_instant_items,
            slot1_blocked_buildings=slot1_blocked_buildings,
            free_slots_by_building=free_slots_by_building,
        )
        total_sent_clicks += sent_clicks
        soft_preempted = soft_preempted or bool(flags["soft_preempted"])
        stopped_by_shortage = stopped_by_shortage or bool(flags["stopped_by_shortage"])
        stopped_by_stall = stopped_by_stall or bool(flags["stopped_by_stall"])

        if flags["demoted_long"]:
            demoted_delta = int(flags["demoted_delta"])
            if demoted_delta > 0:
                apply_batch_instant_stock_delta_fac(
                    ctx,
                    state,
                    node,
                    official_name,
                    demoted_delta,
                    working_inventory=working_inventory,
                    free_slots_by_building=free_slots_by_building,
                    instant_restocked=instant_restocked,
                )
                total_delta += demoted_delta
            return total_delta, "demoted_long", latest_frame, False

        if flags["cross_slot_blocked"]:
            cross_slot_delta = int(flags["cross_slot_delta"])
            if cross_slot_delta > 0:
                apply_batch_instant_stock_delta_fac(
                    ctx,
                    state,
                    node,
                    official_name,
                    cross_slot_delta,
                    working_inventory=working_inventory,
                    free_slots_by_building=free_slots_by_building,
                    instant_restocked=instant_restocked,
                )
                total_delta += cross_slot_delta
            return (
                total_delta,
                ("stalled" if total_delta > 0 else "no_change"),
                latest_frame,
                False,
            )

        if soft_preempted and sent_clicks <= 0:
            break

        latest_frame, stock_after, round_delta, soft_preempted = (
            _drain_and_verify_batch_round(
                ctx,
                state,
                official_name=official_name,
                node=node,
                cur_stock=cur_stock,
                desired_stock=desired_stock,
                sent_clicks=sent_clicks,
                total_sent_clicks=total_sent_clicks,
                total_delta=total_delta,
                yield_per=yield_per,
                stock_before=stock_before,
                claim_bubble=claim_bubble,
                claim_settle_s=claim_settle_s,
                label_prefix=label_prefix,
                soft_preempted=soft_preempted,
                working_inventory=working_inventory,
                free_slots_by_building=free_slots_by_building,
                instant_restocked=instant_restocked,
                observed_stock_cap_ref=observed_stock_cap_ref,
                verified_detail_items=verified_detail_items,
            )
        )
        if stock_after is not None:
            last_stock_after = stock_after
        total_delta += round_delta
        cur_stock = (
            max(0, stock_after)
            if stock_after is not None
            else (cur_stock + round_delta)
        )

        if (
            soft_preempted
            or stopped_by_shortage
            or stopped_by_stall
            or stock_after is None
            or stock_after >= desired_stock
            or round_delta <= 0
            or observed_queue_occupied_fac(ctx, latest_frame) > 0
        ):
            break

    if total_delta > 0:
        action_evidences.append(
            ActionEvidence(
                kind="factory_instant_crafted",
                summary=f"{official_name} 批量秒产瞬领 {node.item}×{total_delta}",
                before=stock_before if stock_before is not None else "idle",
                after=last_stock_after if last_stock_after is not None else "claimed",
                delta=total_delta,
                frame_id=latest_frame.frame_id,
            )
        )
        if node.item not in effective_instant_items or node.item not in prior_observed:
            effective_instant_items.add(node.item)
            newly_observed_instant.add(node.item)
        if state is not None:
            promoted = confirm_instant_permanent_fac(ctx, state, node.item)
            if promoted:
                effective_instant_items.update(promoted)

    if soft_preempted:
        return total_delta, "preempted", latest_frame, True
    if stopped_by_shortage:
        return total_delta, "shortage", latest_frame, False
    if stopped_by_stall:
        return (
            total_delta,
            ("stalled" if total_delta > 0 else "no_change"),
            latest_frame,
            False,
        )
    if total_delta <= 0:
        return 0, "no_change", latest_frame, False
    return total_delta, "crafted_instant", latest_frame, False
