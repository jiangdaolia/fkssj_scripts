"""海兽培育室面板交互原语：领取成熟海兽、扫描基因矩阵、切换品种/品质与同步快速兑换复选框。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island.pet_breed.state import (
    format_op_time,
    update_gene_slots_from_obs,
)
from backend.engine.shared.matrix_panel import sync_universal_for_quality
from backend.engine.modules.island.pet_breed.vision import (
    PET_CLAIM_CARD_SAFE_PT,
    PET_CONGRATS_FOOTER_ROI,
    PET_CONGRATS_ROI,
    PET_DEFAULT_SPECIES_TABS,
    PET_QUALITY_BY_CODE,
    PET_REWARD_DISMISS_PT,
    PET_UNIVERSAL_CHECKBOX_PT,
    PetBreedPanelObservation,
    PetGeneStockSlot,
    is_pet_congrats_modal,
    is_pet_universal_checkbox_checked,
    observe_pet_breed_panel,
    resolve_pet_card_center,
)
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

ObservePetFn = Callable[[TaskExecutionContext, CapturedFrame], PetBreedPanelObservation]
CheckCongratsFn = Callable[[TaskExecutionContext, CapturedFrame], bool]


def check_congrats_overlay(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    top_lines = ocr_roi(ctx, frame, PET_CONGRATS_ROI, roi_name="pet_breed_congrats_top")
    if is_pet_congrats_modal(top_lines):
        return True
    foot_lines = ocr_roi(
        ctx, frame, PET_CONGRATS_FOOTER_ROI, roi_name="pet_breed_congrats_footer"
    )
    return is_pet_congrats_modal(foot_lines)


def extract_congrats_pet_qualities(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> list[str]:
    """从「恭喜获得」结算浮层提取海兽品质标签（当历史待领记录为空时的视觉兜底）。"""
    top_lines = ocr_roi(ctx, frame, PET_CONGRATS_ROI, roi_name="pet_breed_congrats_top")
    joined = " ".join(str(line.text or "") for line in top_lines)
    qualities: list[str] = []
    for code, spec in PET_QUALITY_BY_CODE.items():
        if spec.label in joined:
            qualities.append(code)
    return qualities


def ingest_obs_gene_slots(
    gene_slots: dict[tuple[str, str], PetGeneStockSlot],
    obs: PetBreedPanelObservation,
    *,
    tab_species: str | None,
) -> None:
    update_gene_slots_from_obs(gene_slots, obs, tab_species=tab_species)
    if obs.active_quality and obs.universal_stock is not None:
        sync_universal_for_quality(
            gene_slots,
            quality_code=obs.active_quality,
            universal_stock=obs.universal_stock,
        )


def claim_ready_pets(
    ctx: TaskExecutionContext,
    *,
    obs: PetBreedPanelObservation,
    max_rounds: int,
    settle: float,
    recent_ops: list[dict[str, Any]],
    observe_fn: ObservePetFn = observe_pet_breed_panel,
    check_congrats_fn: CheckCongratsFn = check_congrats_overlay,
) -> tuple[PetBreedPanelObservation, int, list[str]]:
    """点击顶部右侧「可领取」卡片并消解「恭喜获得」，返回 `(latest_obs, claimed_count, detected_qualities)`。"""
    claimed_count = 0
    detected_qualities: list[str] = []
    for claim_round in range(max_rounds):
        if not obs.has_claimable:
            break
        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            PET_CLAIM_CARD_SAFE_PT[0],
            PET_CLAIM_CARD_SAFE_PT[1],
            label=f"pet_breed:claim_ready_pets_{claim_round + 1}",
            settle_s=settle,
        )
        post_claim_frame = capture_frame(ctx)
        saw_congrats = check_congrats_fn(ctx, post_claim_frame)
        if saw_congrats:
            detected_qualities.extend(
                extract_congrats_pet_qualities(ctx, post_claim_frame)
            )
            safe_click(
                ctx,
                PET_REWARD_DISMISS_PT[0],
                PET_REWARD_DISMISS_PT[1],
                label=f"pet_breed:dismiss_claim_congrats_{claim_round + 1}",
                settle_s=settle,
            )
            post_claim_frame = capture_frame(ctx)
        obs_after_claim = observe_fn(ctx, post_claim_frame)
        if not obs_after_claim.is_pet_breed_panel:
            break
        if saw_congrats or not obs_after_claim.has_claimable:
            claimed_count += 1
            recent_ops.insert(
                0,
                {
                    "time": format_op_time(live_now_ms(ctx)),
                    "action": "领取成熟海兽",
                    "detail": "已领出成熟海兽",
                },
            )
            obs = obs_after_claim
        else:
            obs = obs_after_claim
            break
    return obs, claimed_count, detected_qualities


def scan_gene_matrix(
    ctx: TaskExecutionContext,
    *,
    obs: PetBreedPanelObservation,
    gene_slots: dict[tuple[str, str], PetGeneStockSlot],
    species_order: tuple[str, ...],
    qualities: tuple[str, ...],
    allow_universal: bool,
    settle: float,
    observe_fn: ObservePetFn = observe_pet_breed_panel,
) -> PetBreedPanelObservation:
    """按需扫描候选品种 × 允许品质的基因库存与万能图纸。"""
    ingest_obs_gene_slots(gene_slots, obs, tab_species=obs.active_species)

    for sp in species_order:
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return obs
        if all(
            (sp, q) in gene_slots
            and gene_slots[(sp, q)].material_stock is not None
            and (not allow_universal or gene_slots[(sp, q)].universal_stock is not None)
            for q in qualities
        ):
            continue

        tab_pt = obs.visible_species_tabs.get(sp) or PET_DEFAULT_SPECIES_TABS.get(sp)
        if tab_pt is None:
            continue
        if obs.active_species != sp:
            safe_click(
                ctx,
                tab_pt[0],
                tab_pt[1],
                label=f"pet_breed:scan_species_{sp}",
                settle_s=settle,
            )
            obs = observe_fn(ctx, capture_frame(ctx))
            if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                return obs
            ingest_obs_gene_slots(gene_slots, obs, tab_species=sp)

        for q in qualities:
            slot = gene_slots.get((sp, q))
            need_detail = (
                slot is None
                or slot.material_stock is None
                or (allow_universal and slot.universal_stock is None)
            )
            if not need_detail:
                continue
            if obs.active_quality != q:
                card_pt = resolve_pet_card_center(q, obs.card_fractions)
                safe_click(
                    ctx,
                    card_pt[0],
                    card_pt[1],
                    label=f"pet_breed:scan_quality_{sp}_{q}",
                    settle_s=settle,
                )
                obs = observe_fn(ctx, capture_frame(ctx))
                if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                    return obs
                ingest_obs_gene_slots(gene_slots, obs, tab_species=sp)
    return obs


def select_species_and_quality(
    ctx: TaskExecutionContext,
    *,
    obs: PetBreedPanelObservation,
    species: str,
    quality_code: str,
    settle: float,
    observe_fn: ObservePetFn = observe_pet_breed_panel,
) -> PetBreedPanelObservation:
    if obs.active_species != species:
        tab_pt = obs.visible_species_tabs.get(species) or PET_DEFAULT_SPECIES_TABS.get(
            species
        )
        if tab_pt is not None:
            safe_click(
                ctx,
                tab_pt[0],
                tab_pt[1],
                label=f"pet_breed:select_species_{species}",
                settle_s=settle,
            )
            obs = observe_fn(ctx, capture_frame(ctx))
    if (
        obs.is_pet_breed_panel
        and obs.view_mode == "empty_slot"
        and obs.active_quality != quality_code
    ):
        card_pt = resolve_pet_card_center(quality_code, obs.card_fractions)
        safe_click(
            ctx,
            card_pt[0],
            card_pt[1],
            label=f"pet_breed:select_quality_{quality_code}",
            settle_s=settle,
        )
        obs = observe_fn(ctx, capture_frame(ctx))
    return obs


def sync_universal_checkbox(
    ctx: TaskExecutionContext,
    *,
    obs: PetBreedPanelObservation,
    want_checked: bool,
    settle: float,
    observe_fn: ObservePetFn = observe_pet_breed_panel,
) -> PetBreedPanelObservation:
    if obs.universal_checked == want_checked:
        return obs
    safe_click(
        ctx,
        PET_UNIVERSAL_CHECKBOX_PT[0],
        PET_UNIVERSAL_CHECKBOX_PT[1],
        label=f"pet_breed:toggle_universal_{int(want_checked)}",
        settle_s=settle,
    )
    frame = capture_frame(ctx)
    next_obs = observe_fn(ctx, frame)
    if next_obs.is_pet_breed_panel:
        return next_obs
    checked_now = is_pet_universal_checkbox_checked(frame.frame_bgr)
    return PetBreedPanelObservation(**{**obs.__dict__, "universal_checked": checked_now})


__all__ = [
    "check_congrats_overlay",
    "claim_ready_pets",
    "extract_congrats_pet_qualities",
    "ingest_obs_gene_slots",
    "scan_gene_matrix",
    "select_species_and_quality",
    "sync_universal_checkbox",
]
