"""海兽培育室持久化状态、每日养一只台账恢复、周活动门控唤醒与基因库存合入辅助模块。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island.pet_breed.vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_FINISH_BUFFER_MS,
    PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
    PET_QUALITY_BY_CODE,
    PET_QUALITY_SPECS,
    PetBreedPanelObservation,
    PetGeneStockSlot,
    default_pet_gene_name,
    resolve_pet_card_center,
)
from backend.engine.shared.matrix_panel import compute_deducted_stock
from backend.engine.shared.module_state import (
    persist_module_cooldowns,
    persist_module_daily_state,
    read_module_cooldown_ms,
    read_module_daily_state,
)
from backend.engine.shared.time_utils import (
    format_shanghai_hhmmss as format_op_time,
    next_shanghai_midnight_ms as _shared_next_shanghai_midnight_ms,
    today_shanghai_str,
)
from backend.engine.shared.weekly_policy import WeeklyGatingDecision

PET_BREED_RUNTIME_SNAPSHOT_KEY = "petBreedSnapshot"


def next_shanghai_midnight_ms(now_ms: int) -> int:
    return _shared_next_shanghai_midnight_ms(now_ms, buffer_ms=5_000)


def read_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    return read_module_cooldown_ms(runtime_state, module_id, PET_BREED_COOLDOWN_KEY)


def read_snapshot_dict(runtime_state: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(runtime_state, Mapping):
        return {}
    raw = runtime_state.get(PET_BREED_RUNTIME_SNAPSHOT_KEY)
    return dict(raw) if isinstance(raw, Mapping) else {}


def read_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    from_cd = read_module_cooldown_ms(
        runtime_state, module_id, PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY
    )
    if from_cd is not None:
        return from_cd
    snap = read_snapshot_dict(runtime_state)
    raw = snap.get("weeklyGatingAlignedDueAt")
    if not isinstance(raw, bool) and raw is not None:
        try:
            val = int(raw)
            return val if val > 0 else None
        except (TypeError, ValueError):
            return None
    return None


def read_daily_state_dict(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    *,
    day_key: str | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> dict[str, Any]:
    """按优先级从 `daily_ledger`（SQLite 持久化真值）与 `runtime_state` 读取海兽培育室当日状态。"""
    return dict(
        read_module_daily_state(
            module_id,
            day_key=str(day_key or ""),
            daily_ledger=daily_ledger,
            view=view,
            ctx=ctx,
            runtime_state=runtime_state,
            allow_store_fallback=bool(day_key),
        )
    )


def is_pet_daily_breed_done_today(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    now_ms: int,
    *,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> bool:
    """判定指定 `Asia/Shanghai` 自然日是否已完成「每日养一只」（优先读取 SQLite 持久化台账，兼容内存快照）。"""
    today = today_shanghai_str(now_ms)
    daily_state = read_daily_state_dict(
        runtime_state,
        module_id,
        day_key=today,
        daily_ledger=daily_ledger,
        view=view,
        ctx=ctx,
    )
    if daily_state.get("dailyBreedDate") == today and bool(
        daily_state.get("dailyBreedDone")
    ):
        return True
    if isinstance(runtime_state, Mapping):
        ds = runtime_state.get("daily_state")
        if isinstance(ds, Mapping):
            mod_ds = ds.get(module_id)
            if (
                isinstance(mod_ds, Mapping)
                and mod_ds.get("dailyBreedDate") == today
                and bool(mod_ds.get("dailyBreedDone"))
            ):
                return True
    snap = read_snapshot_dict(runtime_state)
    return snap.get("dailyBreedDate") == today and bool(snap.get("dailyBreedDone"))


def compute_pet_weekly_suppressed_wake_ms(
    *,
    now_ms: int,
    weekly_decision: WeeklyGatingDecision,
    daily_breed_enabled: bool,
) -> int:
    """计算海兽培育室处于活动日抑制态且当日无待执行每日养一只时的精准唤醒时刻（多等待源取 min）。"""
    candidates: list[int] = []
    if weekly_decision.wake_at_ms is not None and int(weekly_decision.wake_at_ms) > int(
        now_ms
    ):
        candidates.append(int(weekly_decision.wake_at_ms))
    if daily_breed_enabled:
        midnight_ms = next_shanghai_midnight_ms(now_ms)
        if midnight_ms > int(now_ms):
            candidates.append(midnight_ms)
    if candidates:
        return min(candidates)
    if weekly_decision.wake_at_ms is not None:
        return int(weekly_decision.wake_at_ms)
    return next_shanghai_midnight_ms(now_ms)


def compute_pet_post_window_wake_ms(
    *,
    now_ms: int,
    weekly_decision: WeeklyGatingDecision,
    daily_breed_enabled: bool,
) -> int | None:
    """当周二窗口内估算冷却越过当日 `timeRange.end` 时，取次日每日养一只与下周二窗口起点的最小值。"""
    candidates: list[int] = []
    if (
        weekly_decision.next_window_start_ms is not None
        and int(weekly_decision.next_window_start_ms) > int(now_ms)
    ):
        candidates.append(int(weekly_decision.next_window_start_ms))
    if daily_breed_enabled:
        midnight_ms = next_shanghai_midnight_ms(now_ms)
        if midnight_ms > int(now_ms):
            candidates.append(midnight_ms)
    return min(candidates) if candidates else None


def read_pending_claim_pets(
    snap: Mapping[str, Any] | None,
    daily_state: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """读取尚未领出的海兽培育记录列表（兼容 `pendingClaimPets` 与简化 `pendingClaimQualities`）。"""
    out: list[dict[str, Any]] = []
    sources: tuple[Mapping[str, Any] | None, ...] = (snap, daily_state)
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        raw_list = src.get("pendingClaimPets")
        if isinstance(raw_list, list) and raw_list:
            for item in raw_list:
                if not isinstance(item, Mapping):
                    continue
                q_code = str(item.get("qualityCode") or "").strip().upper()
                if q_code not in PET_QUALITY_BY_CODE:
                    continue
                entry: dict[str, Any] = {
                    "species": str(item.get("species") or "").strip(),
                    "qualityCode": q_code,
                    "bredDate": str(item.get("bredDate") or "").strip(),
                    "scoredOnBreed": bool(item.get("scoredOnBreed", False)),
                }
                raw_fin = item.get("finishAtMs")
                if (
                    isinstance(raw_fin, (int, float))
                    and not isinstance(raw_fin, bool)
                    and int(raw_fin) > 0
                ):
                    entry["finishAtMs"] = int(raw_fin)
                out.append(entry)
            if out:
                return out
        raw_quals = src.get("pendingClaimQualities")
        if isinstance(raw_quals, list) and raw_quals:
            for q_raw in raw_quals:
                q_code = str(q_raw or "").strip().upper()
                if q_code in PET_QUALITY_BY_CODE:
                    out.append(
                        {
                            "species": "",
                            "qualityCode": q_code,
                            "bredDate": "",
                            "scoredOnBreed": False,
                        }
                    )
            if out:
                return out
    return out


def pop_claimed_pending_pets(
    pending_pets: list[dict[str, Any]],
    *,
    remaining_breeding_slots: int,
    claimed_count: int,
    now_ms: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """根据领取后剩余培育中槽位数与预计完工时间，从待领队列中拆分出本轮已领出的海兽记录。"""
    if not pending_pets or claimed_count <= 0:
        return [], list(pending_pets)

    claimed: list[dict[str, Any]] = []
    still_pending: list[dict[str, Any]] = []
    for entry in pending_pets:
        fin_ms = entry.get("finishAtMs")
        if isinstance(fin_ms, int) and fin_ms <= int(now_ms):
            claimed.append(entry)
        else:
            still_pending.append(entry)

    safe_breeding = max(0, int(remaining_breeding_slots))
    while len(still_pending) > safe_breeding:
        claimed.append(still_pending.pop(0))

    if not claimed and still_pending:
        claimed.append(still_pending.pop(0))

    return claimed, still_pending


async def persist_pet_breed_state(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    now_ms: int,
    snapshot_payload: Mapping[str, Any],
    daily_breed_done: bool,
    last_bred_species: str | None,
    weekly_aligned_due_at: int | None = None,
    weekly_aligned_mode: str | None = None,
) -> None:
    """持久化海兽培育室冷却时间戳、`dailyBreed` 当日计数与轮换游标。"""
    had_aligned_before = read_weekly_aligned_due_ms(ctx.runtime_state, module_id) is not None

    snap_dict = dict(snapshot_payload)
    if weekly_aligned_due_at is not None:
        snap_dict["weeklyGatingAlignedDueAt"] = int(weekly_aligned_due_at)
        snap_dict["weeklyAlignedMode"] = str(weekly_aligned_mode or "")
    else:
        snap_dict.pop("weeklyGatingAlignedDueAt", None)
        snap_dict.pop("weeklyAlignedMode", None)

    today = today_shanghai_str(now_ms)
    daily_payload: dict[str, Any] = {
        "dailyBreedDate": today
        if daily_breed_done
        else snap_dict.get("dailyBreedDate", ""),
        "dailyBreedDone": bool(daily_breed_done),
        "lastBredSpecies": last_bred_species,
    }
    if isinstance(snap_dict.get("pendingClaimPets"), list):
        daily_payload["pendingClaimPets"] = list(snap_dict["pendingClaimPets"])
    daily_state_all = dict(ctx.runtime_state.get("daily_state") or {})
    daily_state_all[module_id] = dict(daily_payload)

    cooldown_patch: dict[str, int | None] = {
        PET_BREED_COOLDOWN_KEY: int(next_due_at_ms),
    }
    if weekly_aligned_due_at is not None:
        cooldown_patch[PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY] = int(
            weekly_aligned_due_at
        )
    elif had_aligned_before:
        cooldown_patch[PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY] = None

    await persist_module_cooldowns(
        ctx,
        module_id,
        cooldown_patch,
        runtime_extras={
            "daily_state": daily_state_all,
            PET_BREED_RUNTIME_SNAPSHOT_KEY: snap_dict,
        },
    )
    if ctx.sink is not None and hasattr(ctx.sink, "update_module_daily_state"):
        await persist_module_daily_state(
            ctx,
            module_id,
            daily_payload,
            day_key=today,
            now_ms=now_ms,
        )


def update_gene_slots_from_obs(
    gene_slots: dict[tuple[str, str], PetGeneStockSlot],
    obs: PetBreedPanelObservation,
    *,
    tab_species: str | None,
) -> None:
    """将当前帧卡面与详情观测合入海兽基因库存矩阵（详情栏优先覆盖卡面数字）。"""
    effective_species = obs.active_species or tab_species
    if not effective_species:
        return

    if obs.card_fractions:
        for spec in PET_QUALITY_SPECS:
            if spec.code not in obs.card_fractions:
                continue
            card_stock, card_need, card_center = obs.card_fractions[spec.code]
            key = (effective_species, spec.code)
            existing = gene_slots.get(key)
            gene_slots[key] = PetGeneStockSlot(
                species=effective_species,
                quality_code=spec.code,
                material_name=(
                    existing.material_name
                    if (existing and existing.material_name)
                    else default_pet_gene_name(effective_species, spec.code)
                ),
                material_stock=(
                    existing.material_stock
                    if (existing and existing.material_stock is not None)
                    else card_stock
                ),
                material_need=card_need or spec.material_need,
                universal_stock=(
                    existing.universal_stock if existing is not None else None
                ),
                gold_cost=(
                    existing.gold_cost if existing is not None else spec.gold_cost
                ),
                duration_text=(
                    existing.duration_text
                    if existing is not None
                    else spec.default_duration_text
                ),
                card_center=card_center,
            )

    if obs.active_quality in PET_QUALITY_BY_CODE:
        q_code = obs.active_quality
        spec = PET_QUALITY_BY_CODE[q_code]
        key = (effective_species, q_code)
        existing = gene_slots.get(key)
        gene_slots[key] = PetGeneStockSlot(
            species=effective_species,
            quality_code=q_code,
            material_name=obs.material_name
            or (
                existing.material_name
                if existing
                else default_pet_gene_name(effective_species, q_code)
            ),
            material_stock=(
                obs.dedicated_stock
                if obs.dedicated_stock is not None
                else (existing.material_stock if existing else None)
            ),
            material_need=obs.material_need or spec.material_need,
            universal_stock=(
                obs.universal_stock
                if obs.universal_stock is not None
                else (existing.universal_stock if existing else None)
            ),
            gold_cost=obs.gold_cost or spec.gold_cost,
            duration_text=obs.duration_text or spec.default_duration_text,
            card_center=resolve_pet_card_center(q_code, obs.card_fractions),
        )


def sync_universal_for_quality(
    gene_slots: dict[tuple[str, str], PetGeneStockSlot],
    *,
    quality_code: str,
    universal_stock: int | None,
) -> None:
    """同品质万能海兽图纸跨品种共享，读取一次后同步补齐。"""
    if universal_stock is None:
        return
    for key, slot in list(gene_slots.items()):
        if key[1] == quality_code and slot.universal_stock is None:
            gene_slots[key] = PetGeneStockSlot(
                species=slot.species,
                quality_code=slot.quality_code,
                material_name=slot.material_name,
                material_stock=slot.material_stock,
                material_need=slot.material_need,
                universal_stock=universal_stock,
                gold_cost=slot.gold_cost,
                duration_text=slot.duration_text,
                card_center=slot.card_center,
            )


def deduct_gene_slot_after_breed(
    gene_slots: dict[tuple[str, str], PetGeneStockSlot],
    *,
    species: str,
    quality_code: str,
    need: int,
    used_universal: bool,
) -> None:
    """开育成功后同步扣减内存基因矩阵及同品质跨品种共享的万能图纸库存。"""
    key = (species, quality_code)
    slot = gene_slots.get(key)
    if slot is None or slot.material_stock is None:
        return
    new_stock, new_univ = compute_deducted_stock(
        material_stock=slot.material_stock,
        material_need=need,
        universal_stock=slot.universal_stock,
        used_universal=used_universal,
    )
    gene_slots[key] = PetGeneStockSlot(
        species=slot.species,
        quality_code=slot.quality_code,
        material_name=slot.material_name,
        material_stock=new_stock,
        material_need=slot.material_need,
        universal_stock=new_univ,
        gold_cost=slot.gold_cost,
        duration_text=slot.duration_text,
        card_center=slot.card_center,
    )
    if used_universal and new_univ is not None:
        for k, s in list(gene_slots.items()):
            if k[1] == quality_code and k != key:
                gene_slots[k] = PetGeneStockSlot(
                    species=s.species,
                    quality_code=s.quality_code,
                    material_name=s.material_name,
                    material_stock=s.material_stock,
                    material_need=s.material_need,
                    universal_stock=new_univ,
                    gold_cost=s.gold_cost,
                    duration_text=s.duration_text,
                    card_center=s.card_center,
                )


def compute_pet_finish_schedule(
    *,
    finish_now_ms: int,
    obs: PetBreedPanelObservation,
    weekly_decision: WeeklyGatingDecision,
    allow_claim: bool,
    allow_breed: bool,
    daily_breed_enabled: bool,
    daily_breed_done: bool,
    skip_step2_after_claim_brake: bool,
    retry_s: int,
) -> tuple[int, int | None, str | None]:
    """计算精确冷却唤醒点（严格对所有有效独立等待源取 min(...)）。"""
    is_suppressed_now = weekly_decision.gating_active and weekly_decision.suppressed
    need_daily_after = daily_breed_enabled and not daily_breed_done
    retry_due_ms = finish_now_ms + retry_s * 1000
    shortest_s = obs.shortest_breeding_remaining_s

    if is_suppressed_now:
        suppressed_base_wake = compute_pet_weekly_suppressed_wake_ms(
            now_ms=finish_now_ms,
            weekly_decision=weekly_decision,
            daily_breed_enabled=daily_breed_enabled,
        )
        if (
            not need_daily_after
            or skip_step2_after_claim_brake
            or weekly_decision.phase == "score_reached"
        ):
            return suppressed_base_wake, suppressed_base_wake, "suppressed_idle"
        wake_candidates: list[int] = [suppressed_base_wake]
        if obs.empty_slot_indices:
            wake_candidates.append(retry_due_ms)
        next_due = min(wake_candidates)
        return next_due, next_due, "suppressed_daily_wait"

    wake_candidates = []
    if shortest_s is not None and shortest_s > 0:
        wake_candidates.append(
            finish_now_ms + shortest_s * 1000 + PET_BREED_FINISH_BUFFER_MS
        )

    has_pending_empty_work = bool(obs.empty_slot_indices) and (
        allow_breed or need_daily_after
    )
    has_pending_claim = allow_claim and obs.has_claimable
    if has_pending_empty_work or has_pending_claim:
        wake_candidates.append(retry_due_ms)

    if (
        bool(obs.empty_slot_indices)
        and daily_breed_enabled
        and daily_breed_done
        and not allow_breed
    ):
        wake_candidates.append(next_shanghai_midnight_ms(finish_now_ms))

    raw_next_due_ms = min(wake_candidates) if wake_candidates else retry_due_ms
    next_due_ms = raw_next_due_ms
    weekly_aligned_due_at: int | None = None
    weekly_aligned_mode: str | None = None
    if (
        weekly_decision.gating_active
        and not need_daily_after
        and weekly_decision.window_end_ms is not None
        and raw_next_due_ms >= int(weekly_decision.window_end_ms)
    ):
        post_wake = compute_pet_post_window_wake_ms(
            now_ms=finish_now_ms,
            weekly_decision=weekly_decision,
            daily_breed_enabled=daily_breed_enabled,
        )
        if post_wake is not None:
            next_due_ms = post_wake
            weekly_aligned_due_at = next_due_ms
            weekly_aligned_mode = "window_end"
    return next_due_ms, weekly_aligned_due_at, weekly_aligned_mode


__all__ = [
    "PET_BREED_RUNTIME_SNAPSHOT_KEY",
    "compute_pet_finish_schedule",
    "compute_pet_post_window_wake_ms",
    "compute_pet_weekly_suppressed_wake_ms",
    "deduct_gene_slot_after_breed",
    "format_op_time",
    "is_pet_daily_breed_done_today",
    "next_shanghai_midnight_ms",
    "persist_pet_breed_state",
    "pop_claimed_pending_pets",
    "read_daily_state_dict",
    "read_pending_claim_pets",
    "read_snapshot_dict",
    "read_stored_next_due_ms",
    "read_weekly_aligned_due_ms",
    "sync_universal_for_quality",
    "today_shanghai_str",
    "update_gene_slots_from_obs",
]
