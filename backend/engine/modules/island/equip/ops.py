"""装备厂面板扫描、选卡导航、万能图纸复选框同步与开造确认操作原语。"""

from __future__ import annotations

from dataclasses import dataclass

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult, TaskExecutionDraft
from backend.engine.modules.island._supply_helpers import _STAGE1_CAMERA_RESET_KEY
from backend.engine.modules.island.equip.vision import (
    EQUIP_REWARD_DISMISS_PT,
    EQUIP_SHORTCUT_PT,
    EQUIP_START_FORGE_SAFE_PT,
    EQUIP_TYPE_TAB_MAP,
    EQUIP_TYPES,
    EQUIP_UNIVERSAL_CHECKBOX_PT,
    EquipForgeCandidate,
    EquipMaterialSlot,
    EquipPanelObservation,
    has_equip_shortcut_ready_badge,
    is_equip_level_up_overlay,
    is_universal_checkbox_checked,
    observe_equip_panel,
    resolve_card_center,
    update_slots_from_obs,
)
from backend.engine.shared.matrix_panel import sync_universal_for_quality
from backend.engine.shared.navigation import has_red_back_button
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT
from backend.vision.ports import CapturedFrame


@dataclass(frozen=True)
class EquipScanOutcome:
    """材料矩阵巡检结果（若发生软抢占则携带 `preempt_draft`）。"""

    current_obs: EquipPanelObservation
    current_tab: str
    gold: int | None
    preempt_draft: TaskExecutionDraft | None = None


def scan_equip_material_matrix(
    ctx: TaskExecutionContext,
    *,
    obs: EquipPanelObservation,
    slots: dict[tuple[str, str], EquipMaterialSlot],
    detail_verified_keys: set[tuple[str, str]],
    ordered_types: tuple[str, ...],
    ordered_qualities: tuple[str, ...],
    allow_universal: bool,
    wait_s: float,
) -> EquipScanOutcome:
    """按需扫描三类页签与候选品质详情栏，更新 `slots` 并同步各品质万能图纸库存。"""
    current_obs = obs
    current_tab = obs.active_type or "枪械"
    gold = obs.gold

    scan_tabs: list[str] = [current_tab]
    for et in ordered_types:
        if et not in scan_tabs:
            scan_tabs.append(et)
    for et in EQUIP_TYPES:
        if et not in scan_tabs:
            scan_tabs.append(et)

    universal_by_quality: dict[str, int] = {}
    if current_obs.active_quality and current_obs.universal_stock is not None:
        universal_by_quality[current_obs.active_quality] = current_obs.universal_stock

    for tab_name in scan_tabs:
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return EquipScanOutcome(
                current_obs=current_obs,
                current_tab=current_tab,
                gold=gold,
                preempt_draft=TaskExecutionDraft.preempted(
                    resume_context={"stage": "tab_scan", "tab": tab_name}
                ),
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
                universal_by_quality[tab_obs.active_quality] = tab_obs.universal_stock
                sync_universal_for_quality(
                    slots,
                    quality_code=tab_obs.active_quality,
                    universal_stock=tab_obs.universal_stock,
                )

        if tab_name in ordered_types:
            for q_code in ordered_qualities:
                raise_if_interrupted(ctx)
                if ctx.should_preempt():
                    return EquipScanOutcome(
                        current_obs=current_obs,
                        current_tab=current_tab,
                        gold=gold,
                        preempt_draft=TaskExecutionDraft.preempted(
                            resume_context={
                                "stage": "quality_scan",
                                "tab": tab_name,
                                "quality": q_code,
                            }
                        ),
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
                    universal_by_quality[q_obs.active_quality] = q_obs.universal_stock
                    sync_universal_for_quality(
                        slots,
                        quality_code=q_obs.active_quality,
                        universal_stock=q_obs.universal_stock,
                    )

    for q_code, u_stock in universal_by_quality.items():
        sync_universal_for_quality(
            slots, quality_code=q_code, universal_stock=u_stock
        )
    return EquipScanOutcome(current_obs=current_obs, current_tab=current_tab, gold=gold)


def navigate_and_verify_forge_target(
    ctx: TaskExecutionContext,
    *,
    current_obs: EquipPanelObservation,
    current_tab: str,
    candidate: EquipForgeCandidate,
    wait_s: float,
) -> tuple[EquipPanelObservation, bool]:
    """切换至目标类型页签与品质卡，并执行开造前空闲/一致性二次核验。"""
    obs = current_obs
    tab = current_tab
    if tab != candidate.equip_type:
        tx, ty = EQUIP_TYPE_TAB_MAP[candidate.equip_type]
        safe_click(
            ctx,
            tx,
            ty,
            label=f"equip:select_tab_{candidate.equip_type}",
            settle_s=max(0.5, wait_s) if wait_s > 0.0 else wait_s,
        )
        nav_frame = capture_frame(ctx)
        obs = observe_equip_panel(ctx, nav_frame)
        tab = obs.active_type or candidate.equip_type

    if obs.active_quality != candidate.quality_code:
        center = resolve_card_center(obs.card_fractions, candidate.quality_code)
        if center is not None:
            safe_click(
                ctx,
                center[0],
                center[1],
                label=f"equip:select_card_{candidate.equip_type}_{candidate.quality_code}",
                settle_s=max(0.5, wait_s) if wait_s > 0.0 else wait_s,
            )
            nav_frame = capture_frame(ctx)
            obs = observe_equip_panel(ctx, nav_frame)

    verified = bool(
        obs.is_equip_panel
        and obs.state == "idle"
        and obs.active_type == candidate.equip_type
        and obs.active_quality == candidate.quality_code
    )
    return obs, verified


def sync_equip_universal_checkbox(
    ctx: TaskExecutionContext,
    *,
    current_obs: EquipPanelObservation,
    desired_checked: bool,
    wait_s: float,
) -> bool:
    """精确同步「快速兑换」万能图纸复选框，返回是否核验生效。"""
    if current_obs.universal_checked == desired_checked:
        return True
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
    return is_universal_checkbox_checked(chk_frame.frame_bgr) == desired_checked


def start_forge_and_confirm(
    ctx: TaskExecutionContext,
    *,
    current_obs: EquipPanelObservation,
    candidate: EquipForgeCandidate,
    wait_s: float,
) -> tuple[EquipPanelObservation, bool]:
    """点击安全右半区「开始锻造」，处理可能的升级祝贺遮罩并核验进入锻造态。"""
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
    return after_obs, forge_confirmed


def open_and_verify_equip_panel(
    ctx: TaskExecutionContext,
    *,
    allow_collect: bool,
    wait_s: float,
    entry_collect_blocked_key: str,
    entry_collected_count_key: str,
    entry_obs_key: str,
) -> EntryVerificationResult:
    """从干净主界面点击左侧快捷栏进入装备厂，自动消解领奖/升级浮层并完成面板验真。"""
    hud_frame = capture_frame(ctx)
    if is_clean_hud_frame(ctx, hud_frame):
        if has_equip_shortcut_ready_badge(hud_frame.frame_bgr) and not allow_collect:
            ctx.set_module_output(entry_collect_blocked_key, True)
            return EntryVerificationResult.ok(
                target_name="equip_ready_but_collect_disabled",
            )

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
            ctx.set_module_output(entry_collected_count_key, collected_count)
            ctx.set_module_output(entry_obs_key, obs)
            return EntryVerificationResult.ok(
                target_name="装备厂",
                matched_anchors=("equip_panel",),
                meta={"state": obs.state, "collectedCount": collected_count},
            )
        if is_clean_hud_frame(ctx, panel_frame):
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
                safe_click(
                    ctx,
                    CONGRATS_SAFE_BLANK_PT[0],
                    CONGRATS_SAFE_BLANK_PT[1],
                    label=f"equip:dismiss_level_up_enter_{attempt + 1}",
                    settle_s=max(0.8, wait_s) if wait_s > 0.0 else wait_s,
                )
                continue
            collected_count += 1
            safe_click(
                ctx,
                EQUIP_REWARD_DISMISS_PT[0],
                EQUIP_REWARD_DISMISS_PT[1],
                label=f"equip:dismiss_reward_{attempt + 1}",
                settle_s=max(0.8, wait_s) if wait_s > 0.0 else wait_s,
            )
            continue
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


__all__ = [
    "EquipScanOutcome",
    "navigate_and_verify_forge_target",
    "open_and_verify_equip_panel",
    "scan_equip_material_matrix",
    "start_forge_and_confirm",
    "sync_equip_universal_checkbox",
]
