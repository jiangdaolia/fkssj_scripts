"""「海兽」日志模块卡片构建器（一期海兽培育室投影）。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import (
    evaluate_weekly_gating,
    format_shanghai_window_label,
    format_weekly_score_display,
)
from backend.engine.modules.island._pet_breed_state import (
    PET_BREED_RUNTIME_SNAPSHOT_KEY,
    compute_pet_weekly_suppressed_wake_ms,
    is_pet_daily_breed_done_today,
)
from backend.engine.modules.island._pet_breed_vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_QUALITY_BY_CODE,
    PET_QUALITY_SPECS,
    PET_SPECIES_ALL,
    PetBreedResult,
    PetBreedSlotState,
    PetGeneStockSlot,
    default_pet_gene_name,
    normalize_pet_species_list,
    resolve_allowed_pet_qualities,
)

PET_CARD_NAME = "海兽"


def _format_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def _format_remaining(remaining_s: int | None) -> str:
    if remaining_s is None or remaining_s <= 0:
        return "--"
    h = remaining_s // 3600
    m = (remaining_s % 3600) // 60
    s = remaining_s % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _restore_cached_snapshot(
    ctx: CycleContext,
) -> tuple[dict[tuple[str, str], PetGeneStockSlot], dict[str, Any]]:
    raw = ctx.runtime_state.get(PET_BREED_RUNTIME_SNAPSHOT_KEY)
    if not isinstance(raw, Mapping):
        return {}, {}
    slots: dict[tuple[str, str], PetGeneStockSlot] = {}
    raw_slots = raw.get("geneSlots")
    if isinstance(raw_slots, list):
        for item in raw_slots:
            if not isinstance(item, Mapping):
                continue
            parsed = PetGeneStockSlot.from_dict(item)
            if parsed is not None:
                slots[(parsed.species, parsed.quality_code)] = parsed
    return slots, dict(raw)


def _build_gene_matrix_rows(
    *,
    gene_slots: Mapping[tuple[str, str], PetGeneStockSlot],
    gold: int | None,
    selected_species: tuple[str, ...],
    allowed_qualities: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    species_scope = selected_species or PET_SPECIES_ALL[:4]
    for species in species_scope:
        for spec in PET_QUALITY_SPECS:
            slot = gene_slots.get((species, spec.code))
            if slot is None and spec.code == "RED":
                continue
            mat_name = (
                slot.material_name
                if (slot is not None and slot.material_name)
                else default_pet_gene_name(species, spec.code)
            )
            stock = slot.material_stock if slot is not None else None
            need = slot.material_need if slot is not None else spec.material_need
            gold_cost = slot.gold_cost if slot is not None else spec.gold_cost
            dur_text = (
                slot.duration_text
                if (slot is not None and slot.duration_text)
                else spec.default_duration_text
            )
            universal = (
                slot.universal_stock
                if (slot is not None and slot.universal_stock is not None)
                else 0
            )
            stock_str = str(stock) if stock is not None else "--"
            gold_str = str(gold) if gold is not None else "--"
            is_selected = (species in selected_species) and (spec.code in allowed_qualities)
            rows.append(
                {
                    "type": species,
                    "quality": spec.label,
                    "color": spec.color,
                    "materials": f"{mat_name} {stock_str}/{need}、金币 {gold_str}/{gold_cost}",
                    "time": dur_text,
                    "universal": universal,
                    "materialStock": stock if stock is not None else 0,
                    "materialNeed": need,
                    "selected": is_selected,
                    "unlocked": True,
                    "unlockText": "",
                }
            )
    return rows


def build_pet_breed_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: PetBreedResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """生成「海兽」监控卡片（含培育槽状态、最短倒计时、每日养一只状态、基因矩阵与最近操作）。"""
    pet_cfg = ctx.get_config_slice("island", "pet")
    cfg_map = pet_cfg if isinstance(pet_cfg, Mapping) else {}
    selected_species = normalize_pet_species_list(
        cfg_map.get("breedSpecies") if isinstance(cfg_map.get("breedSpecies"), list) else ()
    )
    allowed_qualities = resolve_allowed_pet_qualities(cfg_map.get("breedMinQuality"))
    daily_breed_enabled = bool(cfg_map.get("dailyBreed", False))

    cached_genes, cached_meta = _restore_cached_snapshot(ctx)
    gene_slots: dict[tuple[str, str], PetGeneStockSlot] = dict(cached_genes)
    if result is not None and result.gene_slots:
        gene_slots.update(result.gene_slots)

    cooldowns = ctx.runtime_state.get("cooldowns")
    stored_due_raw = (
        cooldowns.get(f"{module_id}:{PET_BREED_COOLDOWN_KEY}")
        if isinstance(cooldowns, Mapping)
        else None
    )
    stored_due_ms = (
        int(stored_due_raw)
        if isinstance(stored_due_raw, (int, float)) and not isinstance(stored_due_raw, bool)
        else None
    )
    next_due_ms = (
        result.next_due_at_ms
        if (result is not None and result.next_due_at_ms is not None)
        else stored_due_ms
    )

    breed_level = (
        result.breed_level
        if (result is not None and result.breed_level is not None)
        else cached_meta.get("breedLevel")
    )
    exp_cur = (
        result.breed_exp_current
        if (result is not None and result.breed_exp_current is not None)
        else cached_meta.get("breedExpCurrent")
    )
    exp_total = (
        result.breed_exp_total
        if (result is not None and result.breed_exp_total is not None)
        else cached_meta.get("breedExpTotal")
    )
    gold = (
        result.gold
        if (result is not None and result.gold is not None)
        else cached_meta.get("gold")
    )
    daily_done = (
        result.daily_breed_done
        if result is not None
        else is_pet_daily_breed_done_today(
            ctx.runtime_state,
            module_id,
            now_ms,
            daily_ledger=getattr(ctx, "daily_ledger", None),
            ctx=ctx,
        )
    )

    weekly_decision = evaluate_weekly_gating("pet", now_ms=now_ms, ctx=ctx)
    is_weekly_suppressed = bool(
        enabled and weekly_decision.gating_active and weekly_decision.suppressed
    )
    if is_weekly_suppressed and (not daily_breed_enabled or daily_done):
        next_due_ms = compute_pet_weekly_suppressed_wake_ms(
            now_ms=now_ms,
            weekly_decision=weekly_decision,
            daily_breed_enabled=daily_breed_enabled,
        )

    raw_slots: tuple[PetBreedSlotState, ...] = ()
    if result is not None and result.slots:
        raw_slots = result.slots
    elif isinstance(cached_meta.get("breedSlots"), list):
        restored: list[PetBreedSlotState] = []
        for s in cached_meta["breedSlots"]:
            if isinstance(s, Mapping):
                restored.append(
                    PetBreedSlotState(
                        slot_index=int(s.get("slotIndex", len(restored) + 1)),
                        state=str(s.get("state", "unknown")),
                        remaining_s=s.get("remainingS"),
                    )
                )
        raw_slots = tuple(restored)

    breeding_cnt = sum(1 for s in raw_slots if s.state == "breeding")
    empty_cnt = sum(1 for s in raw_slots if s.state == "empty")
    unlocked_cnt = sum(1 for s in raw_slots if s.state in ("breeding", "empty"))

    rem_s: int | None = None
    if result is not None and result.shortest_remaining_s is not None:
        rem_s = result.shortest_remaining_s
    elif next_due_ms is not None and next_due_ms > now_ms:
        rem_s = max(0, int((next_due_ms - now_ms) // 1000))

    recent_ops = (
        list(result.recent_ops)
        if (result is not None and result.recent_ops)
        else (
            list(cached_meta.get("recentOps", []))
            if isinstance(cached_meta.get("recentOps"), list)
            else []
        )
    )

    if not enabled:
        status = "idle"
        title = "海兽培育室未启用"
        summary = "可在「基地 › 海兽培育室」开启总开关与自动领取/培育"
    elif result is not None and not result.verified:
        status = "warning"
        title = "海兽培育室巡检异常"
        summary = result.skipped_reason or "界面验真失败，已安全退回主界面"
    elif result is not None and (result.claimed_count > 0 or result.bred_count > 0):
        status = "ok"
        title = "海兽培育室巡检完成"
        summary = result.skipped_reason or f"领取 {result.claimed_count} 次，新开培育 {result.bred_count} 只"
        if weekly_decision.gating_active and "积分" not in summary:
            summary = f"{summary} · 周活动 {format_weekly_score_display(weekly_decision)}"
    elif is_weekly_suppressed:
        if weekly_decision.phase == "score_reached":
            status = "ok"
            title = "周活动已达标，海兽培育室已切回抑制态"
        else:
            status = "info"
            title = f"活动日门控抑制中（下次：{format_shanghai_window_label(next_due_ms)}）"
        summary = weekly_decision.summary
    elif breeding_cnt > 0:
        status = "ok"
        title = f"培育中（{breeding_cnt}/{max(1, unlocked_cnt)} 槽）"
        summary = f"最早成熟倒计时 {_format_remaining(rem_s)}，预计 {_format_hhmmss(next_due_ms)} 唤醒领取"
    else:
        status = "info"
        title = "海兽培育室待命中"
        summary = (
            result.skipped_reason
            if (result is not None and result.skipped_reason)
            else f"下次复检 {_format_hhmmss(next_due_ms)}"
        )

    slot_summary = (
        f"培育 {breeding_cnt} / 空闲 {empty_cnt}"
        if unlocked_cnt > 0
        else "--"
    )
    lv_text = (
        f"Lv.{breed_level} ({exp_cur}/{exp_total})"
        if (breed_level is not None and exp_cur is not None and exp_total is not None)
        else (f"Lv.{breed_level}" if breed_level is not None else "--")
    )
    daily_text = (
        ("已完成" if daily_done else "待执行")
        if daily_breed_enabled
        else "未开启"
    )

    stats: list[dict[str, Any]] = [
        {"label": "培育槽位", "value": slot_summary},
        {
            "label": "下次窗口" if is_weekly_suppressed else "最早成熟",
            "value": (
                format_shanghai_window_label(next_due_ms)
                if is_weekly_suppressed
                else _format_hhmmss(next_due_ms)
            ),
        },
        {"label": "培育等级", "value": lv_text},
        {"label": "每日养一只", "value": daily_text},
    ]
    if enabled and weekly_decision.gating_active:
        gating_label = (
            "周活动已达标"
            if weekly_decision.phase == "score_reached"
            else ("活动日抑制中" if is_weekly_suppressed else "周二放行中")
        )
        stats.append(
            {
                "label": "活动日门控",
                "value": gating_label,
                "color": (
                    "green"
                    if weekly_decision.phase == "score_reached"
                    else ("amber" if is_weekly_suppressed else "blue")
                ),
            }
        )
        score_label_title = (
            "周活动面板积分"
            if weekly_decision.score_source == "panel_truth"
            else "周活动估算积分"
        )
        score_value = (
            f"{weekly_decision.effective_score}/{weekly_decision.target_score}"
            if weekly_decision.target_score is not None
            else str(weekly_decision.effective_score)
        )
        stats.append(
            {
                "label": score_label_title,
                "value": score_value,
                "color": "green" if weekly_decision.score_reached else "blue",
            }
        )

    details: list[dict[str, Any]] = []
    if enabled and weekly_decision.gating_active:
        details.append({"label": "活动日门控", "value": weekly_decision.summary})
        details.append(
            {
                "label": "周活动积分",
                "value": format_weekly_score_display(weekly_decision),
            }
        )
        if is_weekly_suppressed and next_due_ms is not None:
            details.append(
                {
                    "label": "下次窗口",
                    "value": format_shanghai_window_label(next_due_ms),
                }
            )
    if raw_slots:
        slot_desc_parts = []
        for s in raw_slots:
            if s.state == "breeding":
                slot_desc_parts.append(f"槽{s.slot_index}: 培育中({_format_remaining(s.remaining_s)})")
            elif s.state == "empty":
                slot_desc_parts.append(f"槽{s.slot_index}: 空闲")
            elif s.state == "locked":
                slot_desc_parts.append(f"槽{s.slot_index}: 未解锁")
            else:
                slot_desc_parts.append(f"槽{s.slot_index}: 未知")
        details.append({"label": "槽位明细", "value": " · ".join(slot_desc_parts)})

    if result is not None and result.bred_entries:
        bred_desc = "、".join(
            f"{PET_QUALITY_BY_CODE[e['qualityCode']].label if e.get('qualityCode') in PET_QUALITY_BY_CODE else ''}{e.get('species', '')}"
            for e in result.bred_entries
        )
        details.append({"label": "本轮新培育", "value": bred_desc})

    slot_grid_items: list[dict[str, Any]] = []
    for s in raw_slots:
        if s.state == "breeding":
            slot_grid_items.append(
                {
                    "title": f"槽位 {s.slot_index}",
                    "subtitle": f"培育中 · {_format_remaining(s.remaining_s)}",
                    "status": "running",
                }
            )
        elif s.state == "empty":
            slot_grid_items.append(
                {
                    "title": f"槽位 {s.slot_index}",
                    "subtitle": "空闲待培育",
                    "status": "idle",
                }
            )
        elif s.state == "locked":
            slot_grid_items.append(
                {
                    "title": f"槽位 {s.slot_index}",
                    "subtitle": "未解锁",
                    "status": "muted",
                }
            )

    matrix_rows = _build_gene_matrix_rows(
        gene_slots=gene_slots,
        gold=gold if isinstance(gold, int) else None,
        selected_species=selected_species,
        allowed_qualities=allowed_qualities,
    )

    tables: list[dict[str, Any]] = []
    if matrix_rows:
        tables.append(
            {
                "title": "海兽基因材料矩阵",
                "kind": "materialMatrix",
                "rows": matrix_rows,
            }
        )
    if recent_ops:
        tables.append(
            {
                "title": "最近操作",
                "rows": recent_ops[:10],
            }
        )

    return CardContribution(
        card_name=PET_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": status,
            "title": title,
            "desc": summary,
        },
        header_stats=stats,
        kv_list=details,
        grid=(
            {
                "label": "培育槽位",
                "columns": max(1, len(slot_grid_items)),
                "items": slot_grid_items,
            }
            if slot_grid_items
            else None
        ),
        tables=tables,
        meta={
            "nextDueAtMs": next_due_ms,
            "dailyBreedDone": daily_done,
            "weeklyGatingActive": weekly_decision.gating_active,
            "weeklyPhase": weekly_decision.phase,
            "weeklyScore": weekly_decision.effective_score,
            "weeklyScoreSource": weekly_decision.score_source,
            "weeklyTargetScore": weekly_decision.target_score,
        },
    )
