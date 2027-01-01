"""「海兽」日志模块卡片构建器（一期海兽培育室投影）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import CardContribution, TaskEventContribution
from backend.engine.modules.island.pet_breed.state import (
    PET_BREED_RUNTIME_SNAPSHOT_KEY,
    compute_pet_weekly_suppressed_wake_ms,
    is_pet_daily_breed_done_today,
)
from backend.engine.modules.island.pet_breed.vision import (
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
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.matrix_panel import (
    append_matrix_card_tables,
    build_material_matrix_rows,
    build_weekly_gating_kv_items,
    build_weekly_gating_score_stat,
    restore_cached_matrix_slots,
)
from backend.engine.shared.module_state import read_module_cooldown_ms
from backend.engine.shared.time_utils import (
    format_duration_hhmmss,
    format_shanghai_hhmmss,
    live_now_ms,
)
from backend.engine.shared.weekly_policy import (
    evaluate_weekly_gating,
    format_shanghai_window_label,
    format_weekly_score_display,
)

PET_CARD_NAME = "海兽"

_PET_MATRIX_TABLE_META: dict[str, Any] = {
    "title": "海兽基因材料矩阵",
    "kind": "materialMatrix",
}
_PET_RECENT_OPS_META: dict[str, Any] = {"title": "最近操作"}


def _parse_cached_pet_slot(
    item: Mapping[str, Any],
) -> tuple[tuple[str, str], PetGeneStockSlot] | None:
    parsed = PetGeneStockSlot.from_dict(item)
    if parsed is None:
        return None
    return (parsed.species, parsed.quality_code), parsed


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

    cached_genes, cached_meta = restore_cached_matrix_slots(
        ctx.runtime_state,
        snapshot_key=PET_BREED_RUNTIME_SNAPSHOT_KEY,
        slots_field="geneSlots",
        parse_slot=_parse_cached_pet_slot,
    )
    gene_slots: dict[tuple[str, str], PetGeneStockSlot] = dict(cached_genes)
    if result is not None and result.gene_slots:
        gene_slots.update(result.gene_slots)

    stored_due_ms = read_module_cooldown_ms(
        ctx.runtime_state, module_id, PET_BREED_COOLDOWN_KEY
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
        summary = f"最早成熟倒计时 {format_duration_hhmmss(rem_s)}，预计 {format_shanghai_hhmmss(next_due_ms)} 唤醒领取"
    else:
        status = "info"
        title = "海兽培育室待命中"
        summary = (
            result.skipped_reason
            if (result is not None and result.skipped_reason)
            else f"下次复检 {format_shanghai_hhmmss(next_due_ms)}"
        )

    slot_summary = f"培育 {breeding_cnt} / 空闲 {empty_cnt}" if unlocked_cnt > 0 else "--"
    lv_text = (
        f"Lv.{breed_level} ({exp_cur}/{exp_total})"
        if (breed_level is not None and exp_cur is not None and exp_total is not None)
        else (f"Lv.{breed_level}" if breed_level is not None else "--")
    )
    daily_text = ("已完成" if daily_done else "待执行") if daily_breed_enabled else "未开启"

    stats: list[dict[str, Any]] = [
        {"label": "培育槽位", "value": slot_summary},
        {
            "label": "下次窗口" if is_weekly_suppressed else "最早成熟",
            "value": (
                format_shanghai_window_label(next_due_ms)
                if is_weekly_suppressed
                else format_shanghai_hhmmss(next_due_ms)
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
        stats.append(build_weekly_gating_score_stat(weekly_decision))

    details: list[dict[str, Any]] = []
    if enabled and weekly_decision.gating_active:
        details.extend(build_weekly_gating_kv_items(weekly_decision))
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
                slot_desc_parts.append(
                    f"槽{s.slot_index}: 培育中({format_duration_hhmmss(s.remaining_s)})"
                )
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
                    "subtitle": f"培育中 · {format_duration_hhmmss(s.remaining_s)}",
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

    species_scope = selected_species or PET_SPECIES_ALL[:4]
    matrix_rows = build_material_matrix_rows(
        categories=species_scope,
        quality_specs=PET_QUALITY_SPECS,
        slots=gene_slots,
        gold=gold if isinstance(gold, int) else None,
        default_name_fn=default_pet_gene_name,
        is_selected_fn=lambda sp, q: (sp in selected_species) and (q in allowed_qualities),
        skip_missing_qualities=frozenset({"RED"}),
    )

    builder = (
        CardBuilder(PET_CARD_NAME, module_id=module_id, updated_at=now_ms)
        .latest(status, title, summary)
        .set_header_stats(stats)
        .set_kv_list(details)
        .set_grid(
            {
                "label": "培育槽位",
                "columns": max(1, len(slot_grid_items)),
                "items": slot_grid_items,
            }
            if slot_grid_items
            else None
        )
        .update_meta(
            {
                "nextDueAtMs": next_due_ms,
                "dailyBreedDone": daily_done,
                "weeklyGatingActive": weekly_decision.gating_active,
                "weeklyPhase": weekly_decision.phase,
                "weeklyScore": weekly_decision.effective_score,
                "weeklyScoreSource": weekly_decision.score_source,
                "weeklyTargetScore": weekly_decision.target_score,
            }
        )
    )
    append_matrix_card_tables(
        builder,
        matrix_rows=matrix_rows,
        recent_ops=recent_ops,
        matrix_table_meta=_PET_MATRIX_TABLE_META,
        recent_ops_meta=_PET_RECENT_OPS_META,
        include_empty_matrix=False,
        include_empty_recent_ops=False,
    )
    return builder.build()


def build_pet_breed_event(
    ctx: TaskExecutionContext,
    result: PetBreedResult | None,
) -> TaskEventContribution | None:
    """根据本轮海兽培育执行结果构造面向事件流的 `TaskEventContribution`。"""
    if not isinstance(result, PetBreedResult):
        return None
    if not result.verified:
        return TaskEventContribution(
            module=PET_CARD_NAME,
            title="海兽培育室巡检异常",
            status="warning",
            desc=result.skipped_reason or "海兽培育室界面验真失败",
        )
    if result.bred_count > 0:
        names = "、".join(
            f"{PET_QUALITY_BY_CODE[e['qualityCode']].label if e.get('qualityCode') in PET_QUALITY_BY_CODE else ''}{e.get('species', '')}"
            for e in result.bred_entries
        )
        claim_tag = (
            f"领取 {result.claimed_count} 次并" if result.claimed_count > 0 else ""
        )
        daily_tag = "（含每日养一只）" if result.daily_breed_triggered else ""
        rem_desc = (
            f"最早约 {result.shortest_remaining_s // 60} 分 {result.shortest_remaining_s % 60} 秒后成熟"
            if (
                result.shortest_remaining_s is not None
                and result.shortest_remaining_s > 0
            )
            else "已按倒计时排程"
        )
        weekly_decision = evaluate_weekly_gating("pet", now_ms=live_now_ms(ctx), ctx=ctx)
        if weekly_decision.gating_active:
            score_text = format_weekly_score_display(weekly_decision)
            rem_desc = f"{rem_desc} · 周活动 {score_text}"
        return TaskEventContribution(
            module=PET_CARD_NAME,
            title=f"海兽培育室：{claim_tag}开始培育 {names}{daily_tag}",
            status="success",
            desc=rem_desc,
            meta={
                "claimedCount": result.claimed_count,
                "bredCount": result.bred_count,
                "dailyBreedTriggered": result.daily_breed_triggered,
                "shortestRemainingSeconds": result.shortest_remaining_s,
                "weeklyScoreDelta": result.weekly_score_delta,
                "weeklyScoreSource": weekly_decision.score_source,
            },
        )
    if result.claimed_count > 0:
        return TaskEventContribution(
            module=PET_CARD_NAME,
            title=f"海兽培育室：已领取成熟海兽（{result.claimed_count} 次）",
            status="success",
            desc=result.skipped_reason or "本轮领取完成",
        )
    return TaskEventContribution(
        module=PET_CARD_NAME,
        title="海兽培育室巡检完成",
        status="info",
        desc=result.skipped_reason or "当前培育进行中，已按最短倒计时排程",
    )


__all__ = [
    "PET_CARD_NAME",
    "build_pet_breed_card",
    "build_pet_breed_event",
]
