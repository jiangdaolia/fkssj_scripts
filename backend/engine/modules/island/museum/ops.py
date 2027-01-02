"""博物馆探宝领奖、时长选择、地图派遣与冷却持久化操作原语。"""

from __future__ import annotations

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island.museum.nav import dismiss_museum_modal_if_open
from backend.engine.modules.island.museum.safety import MuseumSafetyVerifier
from backend.engine.modules.island.museum.vision import (
    MUSEUM_COMPLETE_CLAIM_BTN_PT,
    MUSEUM_COOLDOWN_KEY,
    MUSEUM_DURATION_RADIO_PTS,
    MUSEUM_FACTOR_HOURS,
    MUSEUM_FORM_TEAM_BTN_PT,
    MUSEUM_FORM_TEAM_START_BTN_ROI,
    MUSEUM_FORM_TEAM_SUPPLIES_ROI,
    MUSEUM_FORM_TEAM_TITLE_ROI,
    MUSEUM_MAP_DETAIL_ACTION_ROI,
    MUSEUM_MAP_DETAIL_TITLE_ROI,
    MUSEUM_START_EXPLORE_BTN_PT,
    MuseumMapNodeState,
    clamp_safe_lower_button_point,
    find_ocr_button_center,
    is_congrats_overlay_frame,
    is_explore_complete_overlay_frame,
    is_museum_explore_panel_frame,
    normalize_museum_factor,
    observe_form_team_selected_factor,
    parse_countdown_seconds,
    parse_form_team_supplies_sufficient,
)
from backend.engine.shared.modals import (
    close_shortage_modal_verified,
    read_shortage_modal_deficits,
)
from backend.engine.shared.module_state import persist_module_cooldowns
from backend.engine.shared.vision_io import (
    capture_frame,
    frame_mad,
    ocr_roi,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame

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


async def persist_museum_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    now_ms: int,
) -> None:
    """将下次 4 小时/返航到期时间戳持久化写入 `real_engine_runtime_state.cooldowns_json`。"""
    _ = now_ms
    await persist_module_cooldowns(
        ctx,
        module_id,
        {MUSEUM_COOLDOWN_KEY: int(next_due_at_ms)},
    )


def try_claim_single_target(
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

    claim_pt = clamp_safe_lower_button_point(raw_claim_pt, MUSEUM_COMPLETE_CLAIM_BTN_PT)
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


def click_form_team_duration_option(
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
    clicker = getattr(ports.input_driver, "click_with_context_proof", None)
    if not callable(clicker):
        return False
    museum_safety = getattr(ports.vision, "museum_safety", None)
    issuer = getattr(museum_safety, "issue_form_team_duration_proof", None)
    if not callable(issuer):
        if not callable(getattr(ports.vision, "issue_strong_context_proof", None)):
            return False
        issuer = MuseumSafetyVerifier(ports.vision).issue_form_team_duration_proof
    proof = issuer(frame.frame_bgr, frame_id=frame.frame_id, factor=eff)
    if proof is None:
        return False
    raise_if_interrupted(ctx)
    clicker(proof, safe_radius_px=4.0, label=label)
    sleep_interruptible(ctx, max(0.45, wait_s) if wait_s > 0.0 else 0.0)
    return True


def select_form_team_duration(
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
        clicked = click_form_team_duration_option(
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
        clicked = click_form_team_duration_option(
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


def try_dispatch_on_map(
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
    title_text = " ".join(line.text.strip() for line in title_lines if line.text.strip())
    action_text = " ".join(
        line.text.strip() for line in action_lines if line.text.strip()
    )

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

    raw_form_pt = find_ocr_button_center(
        action_lines,
        MUSEUM_MAP_DETAIL_ACTION_ROI,
        _FORM_TEAM_BTN_KEYWORDS,
        exclude_keywords=_FORBIDDEN_ACTION_KEYWORDS,
    )
    in_form_team = False
    if raw_form_pt is not None:
        raise_if_interrupted(ctx)
        form_pt = clamp_safe_lower_button_point(raw_form_pt, MUSEUM_FORM_TEAM_BTN_PT)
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
        effective_factor, detail_frame, duration_note = select_form_team_duration(
            ctx,
            detail_frame,
            target_factor=desired_factor,
            map_index=map_node.map_index,
            wait_s=wait_s,
        )
        supply_lines = ocr_roi(
            ctx,
            detail_frame,
            MUSEUM_FORM_TEAM_SUPPLIES_ROI,
            roi_name="museum_form_team_supplies",
        )
        supply_text = " ".join(
            line.text.strip() for line in supply_lines if line.text.strip()
        )
        supplies_ok, shortage_desc = parse_form_team_supplies_sufficient(supply_text)
        if not supplies_ok:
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
                parsed_deficits, _invalid = read_shortage_modal_deficits(
                    ctx,
                    probe_frame,
                    roi_name="shortage_modal_list",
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

    search_roi = (
        MUSEUM_FORM_TEAM_START_BTN_ROI if in_form_team else MUSEUM_MAP_DETAIL_ACTION_ROI
    )
    raw_dispatch_pt = find_ocr_button_center(
        action_lines,
        search_roi,
        _START_DISPATCH_BTN_KEYWORDS,
        exclude_keywords=_FORBIDDEN_ACTION_KEYWORDS,
    )
    if raw_dispatch_pt is None and in_form_team:
        ft_lines = ocr_roi(
            ctx,
            detail_frame,
            MUSEUM_FORM_TEAM_TITLE_ROI,
            roi_name="museum_form_team_title",
        )
        ft_text = " ".join(line.text.strip() for line in ft_lines if line.text.strip())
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
            parsed_deficits, _invalid = read_shortage_modal_deficits(
                ctx,
                after_dispatch,
                roi_name="shortage_modal_list",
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
            after=f"exploring({new_rem}s)" if new_rem else f"exploring({hours_tag}h)",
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


__all__ = [
    "click_form_team_duration_option",
    "persist_museum_cooldown",
    "select_form_team_duration",
    "try_claim_single_target",
    "try_dispatch_on_map",
]
