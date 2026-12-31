"""海兽培育室持久化状态、每日养一只台账恢复、周活动门控唤醒与基因库存合入辅助模块。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import (
    WeeklyGatingDecision,
    read_module_cooldown_ms,
)
from backend.engine.modules.island._pet_breed_vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
    PET_QUALITY_BY_CODE,
    PET_QUALITY_SPECS,
    PetBreedPanelObservation,
    PetGeneStockSlot,
    default_pet_gene_name,
    resolve_pet_card_center,
)

PET_BREED_RUNTIME_SNAPSHOT_KEY = "petBreedSnapshot"


def today_shanghai_str(now_ms: int) -> str:
    return datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")


def next_shanghai_midnight_ms(now_ms: int) -> int:
    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    next_day = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int(next_day.timestamp() * 1000) + 5_000


def format_op_time(now_ms: int) -> str:
    return datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%H:%M:%S")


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
    if isinstance(daily_ledger, Mapping):
        ledger_day = str(daily_ledger.get("dayKey") or "").strip()
        if not day_key or not ledger_day or ledger_day == day_key:
            mod_states = daily_ledger.get("moduleStates")
            if isinstance(mod_states, Mapping):
                mod_ds = mod_states.get(module_id)
                if isinstance(mod_ds, Mapping) and mod_ds:
                    return dict(mod_ds)

    if view is not None:
        view_day = str(getattr(view, "day_key", "") or "").strip()
        if not day_key or not view_day or view_day == day_key:
            getter = getattr(view, "get_module_daily_state", None)
            if callable(getter):
                mod_ds = getter(module_id)
                if isinstance(mod_ds, Mapping) and mod_ds:
                    return dict(mod_ds)
        v_ledger = getattr(view, "daily_ledger", None)
        if isinstance(v_ledger, Mapping):
            ledger_day = str(v_ledger.get("dayKey") or "").strip()
            if not day_key or not ledger_day or ledger_day == day_key:
                mod_states = v_ledger.get("moduleStates")
                if isinstance(mod_states, Mapping):
                    mod_ds = mod_states.get(module_id)
                    if isinstance(mod_ds, Mapping) and mod_ds:
                        return dict(mod_ds)

    if ctx is not None:
        c_ledger = getattr(ctx, "daily_ledger", None)
        if isinstance(c_ledger, Mapping):
            ledger_day = str(c_ledger.get("dayKey") or "").strip()
            if not day_key or ledger_day == day_key:
                mod_states = c_ledger.get("moduleStates")
                if isinstance(mod_states, Mapping):
                    mod_ds = mod_states.get(module_id)
                    if isinstance(mod_ds, Mapping) and mod_ds:
                        return dict(mod_ds)
        sink = getattr(ctx, "sink", None)
        store = getattr(sink, "store", None) if sink is not None else None
        if store is not None and hasattr(store, "get_module_daily_state") and day_key:
            try:
                raw = store.get_module_daily_state(
                    int(getattr(ctx, "account_id", 0)),
                    module_id,
                    day_key=day_key,
                )
                if isinstance(raw, Mapping) and raw:
                    return dict(raw)
            except Exception:
                pass
        if isinstance(c_ledger, Mapping) and not str(c_ledger.get("dayKey") or "").strip():
            mod_states = c_ledger.get("moduleStates")
            if isinstance(mod_states, Mapping):
                mod_ds = mod_states.get(module_id)
                if isinstance(mod_ds, Mapping) and mod_ds:
                    return dict(mod_ds)

    if isinstance(runtime_state, Mapping):
        ds = runtime_state.get("daily_state")
        if isinstance(ds, Mapping):
            mod_ds = ds.get(module_id)
            if isinstance(mod_ds, Mapping) and mod_ds:
                return dict(mod_ds)
    return {}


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
                if isinstance(raw_fin, (int, float)) and not isinstance(raw_fin, bool) and int(raw_fin) > 0:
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

    # 若无 finishAtMs 或仍多于当前剩余培育中槽位数，按 FIFO 弹出最早开育的已完工记录
    safe_breeding = max(0, int(remaining_breeding_slots))
    while len(still_pending) > safe_breeding:
        claimed.append(still_pending.pop(0))

    # 明确发生了领取但队列里所有项都未标完工：至少领出最早的 1 条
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
    namespaced_key = f"{module_id}:{PET_BREED_COOLDOWN_KEY}"
    aligned_key = f"{module_id}:{PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY}"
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

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(module_id, cooldown_patch)
    if ctx.sink is not None and hasattr(ctx.sink, "update_module_daily_state"):
        await ctx.sink.update_module_daily_state(
            ctx.account_id,
            module_id,
            daily_payload,
            now_ms=now_ms,
        )
        if hasattr(ctx.sink, "get_daily_ledger"):
            refreshed_ledger = await ctx.sink.get_daily_ledger(
                ctx.account_id,
                day_key=today,
                now_ms=now_ms,
            )
            ctx.day_key = today
            ctx.daily_ledger = refreshed_ledger
            legacy_for_ledger = (
                ctx.as_legacy_cycle_context()
                if hasattr(ctx, "as_legacy_cycle_context")
                else None
            )
            if legacy_for_ledger is not None:
                legacy_for_ledger.day_key = today
                legacy_for_ledger.daily_ledger = dict(refreshed_ledger)
        else:
            ledger = dict(getattr(ctx, "daily_ledger", None) or {})
            ledger["dayKey"] = today
            mod_states = dict(ledger.get("moduleStates") or {})
            mod_states[module_id] = dict(daily_payload)
            ledger["moduleStates"] = mod_states
            ctx.daily_ledger = ledger

    updated_rt = dict(ctx.runtime_state)
    merged_cooldowns = dict(updated_rt.get("cooldowns") or {})
    merged_cooldowns[namespaced_key] = int(next_due_at_ms)
    if weekly_aligned_due_at is not None:
        merged_cooldowns[aligned_key] = int(weekly_aligned_due_at)
    else:
        merged_cooldowns.pop(aligned_key, None)
    updated_rt["cooldowns"] = merged_cooldowns
    updated_rt["daily_state"] = daily_state_all
    updated_rt[PET_BREED_RUNTIME_SNAPSHOT_KEY] = snap_dict
    ctx.runtime_state = updated_rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)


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


__all__ = [
    "PET_BREED_RUNTIME_SNAPSHOT_KEY",
    "compute_pet_post_window_wake_ms",
    "compute_pet_weekly_suppressed_wake_ms",
    "format_op_time",
    "is_pet_daily_breed_done_today",
    "next_shanghai_midnight_ms",
    "persist_pet_breed_state",
    "read_daily_state_dict",
    "read_snapshot_dict",
    "read_stored_next_due_ms",
    "read_weekly_aligned_due_ms",
    "sync_universal_for_quality",
    "today_shanghai_str",
    "update_gene_slots_from_obs",
]
