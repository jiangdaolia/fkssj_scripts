"""装备厂配置解析、冷却/快照持久化、内存库存扣减与执行草案构造辅助。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.modules.island.equip.vision import (
    EQUIP_COOLDOWN_KEY,
    EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY,
    EquipForgeResult,
    EquipMaterialSlot,
)
from backend.engine.shared.matrix_panel import compute_deducted_stock
from backend.engine.shared.module_state import (
    persist_module_cooldowns,
    persist_module_daily_state,
    read_module_cooldown_ms,
)

EQUIP_CARD_NAME = "装备厂"
EQUIP_RUNTIME_SNAPSHOT_KEY = "equipFactorySnapshot"
MAX_RECENT_OPS = 10


def equip_cfg_slice(cfg_source: Any) -> Mapping[str, Any]:
    raw = cfg_source.get_config_slice("island", "equip")
    return raw if isinstance(raw, Mapping) else {}


def is_equip_enabled(cfg_source: Any) -> bool:
    cfg = equip_cfg_slice(cfg_source)
    if not bool(cfg.get("enabled", False)):
        return False
    return bool(cfg.get("collect", True)) or bool(cfg.get("make", False))


def read_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    return read_module_cooldown_ms(runtime_state, module_id, EQUIP_COOLDOWN_KEY)


def read_snapshot_dict(runtime_state: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(runtime_state, Mapping):
        return {}
    raw = runtime_state.get(EQUIP_RUNTIME_SNAPSHOT_KEY)
    return dict(raw) if isinstance(raw, Mapping) else {}


def read_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    from_cd = read_module_cooldown_ms(
        runtime_state, module_id, EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY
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


def build_equip_snapshot_payload(
    *,
    result: EquipForgeResult,
    slots: Mapping[tuple[str, str], EquipMaterialSlot],
    last_forged_type: str | None,
    recent_ops: list[dict[str, Any]],
    active_forging_scored: bool = False,
) -> dict[str, Any]:
    return {
        "panelState": result.panel_state,
        "forgeLevel": result.forge_level,
        "forgeExpCurrent": result.forge_exp_current,
        "forgeExpTotal": result.forge_exp_total,
        "gold": result.gold,
        "lastForgedType": last_forged_type,
        "activeForgingType": result.active_forging_type,
        "activeForgingQuality": result.active_forging_quality,
        "activeForgingScored": bool(active_forging_scored),
        "materialSlots": [slot.to_dict() for slot in slots.values()],
        "recentOps": recent_ops[:MAX_RECENT_OPS],
    }


def deduct_forged_slot_stock(
    slots: dict[tuple[str, str], EquipMaterialSlot],
    *,
    equip_type: str,
    quality_code: str,
    material_need: int,
    used_universal: bool,
) -> None:
    """锻造启动后同步扣减内存快照中的对应槽位库存，便于卡片即时刷新。"""
    used_key = (equip_type, quality_code)
    used_slot = slots.get(used_key)
    if used_slot is None or used_slot.material_stock is None:
        return
    new_stock, new_univ = compute_deducted_stock(
        material_stock=used_slot.material_stock,
        material_need=material_need,
        universal_stock=used_slot.universal_stock,
        used_universal=used_universal,
    )
    slots[used_key] = EquipMaterialSlot(
        equip_type=used_slot.equip_type,
        quality_code=used_slot.quality_code,
        material_name=used_slot.material_name,
        material_stock=new_stock,
        material_need=used_slot.material_need,
        universal_stock=new_univ,
        gold_cost=used_slot.gold_cost,
        duration_text=used_slot.duration_text,
        unlocked=used_slot.unlocked,
        unlock_text=used_slot.unlock_text,
        card_center=used_slot.card_center,
    )


async def persist_equip_state(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    now_ms: int,
    snapshot_payload: Mapping[str, Any],
    weekly_aligned_due_at: int | None = None,
) -> None:
    """将装备厂下次完工/复检冷却持久化写入 `real_engine_runtime_state.cooldowns_json`，并更新内存与当日轮换快照。"""
    snap_dict = dict(snapshot_payload)
    snap_dict["weeklyGatingAlignedDueAt"] = (
        int(weekly_aligned_due_at) if weekly_aligned_due_at is not None else None
    )

    await persist_module_cooldowns(
        ctx,
        module_id,
        {
            EQUIP_COOLDOWN_KEY: int(next_due_at_ms),
            EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY: (
                int(weekly_aligned_due_at)
                if weekly_aligned_due_at is not None
                else None
            ),
        },
        runtime_extras={EQUIP_RUNTIME_SNAPSHOT_KEY: snap_dict},
    )

    if ctx.sink is not None and hasattr(ctx.sink, "update_module_daily_state"):
        await persist_module_daily_state(
            ctx,
            module_id,
            {
                "lastForgedType": snap_dict.get("lastForgedType"),
                "activeForgingType": snap_dict.get("activeForgingType"),
                "activeForgingQuality": snap_dict.get("activeForgingQuality"),
                "activeForgingScored": bool(
                    snap_dict.get("activeForgingScored", False)
                ),
            },
            now_ms=now_ms,
        )


def finish_or_wait_draft(
    *,
    collected_count: int,
    next_due_ms: int,
    wait_summary: str,
    noop_reason: str,
    collect_summary: str | None = None,
) -> TaskExecutionDraft:
    if collected_count > 0:
        summary = collect_summary or f"领取完工装备 {collected_count} 件"
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="equip_collect",
                    summary=summary,
                    delta=collected_count,
                    verified=True,
                ),
            ),
            event=TaskEventContribution(
                module=EQUIP_CARD_NAME,
                title="装备厂领取完工装备",
                desc=summary,
                status="success",
                meta={"collectedCount": collected_count},
            ),
        )
    return TaskExecutionDraft.waiting_schedule(
        next_due_ms,
        persistent=True,
        wait_summary=wait_summary,
        verified_noop=True,
        verified_noop_reason=noop_reason,
    )


__all__ = [
    "EQUIP_CARD_NAME",
    "EQUIP_RUNTIME_SNAPSHOT_KEY",
    "MAX_RECENT_OPS",
    "build_equip_snapshot_payload",
    "deduct_forged_slot_stock",
    "equip_cfg_slice",
    "finish_or_wait_draft",
    "is_equip_enabled",
    "persist_equip_state",
    "read_snapshot_dict",
    "read_stored_next_due_ms",
    "read_weekly_aligned_due_ms",
]
