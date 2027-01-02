"""「装备厂」日志模块卡片构建器（严格遵循 `evt-state.sanitized.json` 与 `EventMaterialMatrix` 契约）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import CardContribution, TaskEventContribution
from backend.engine.modules.island.equip.state import (
    EQUIP_CARD_NAME,
    EQUIP_RUNTIME_SNAPSHOT_KEY,
)
from backend.engine.modules.island.equip.vision import (
    EQUIP_COOLDOWN_KEY,
    EQUIP_QUALITY_BY_CODE,
    EQUIP_QUALITY_SPECS,
    EQUIP_TYPES,
    EquipForgeResult,
    EquipMaterialSlot,
    default_material_name,
    normalize_equip_qualities,
    normalize_equip_types,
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
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.weekly_policy import (
    evaluate_weekly_gating,
    format_shanghai_window_label,
    format_weekly_score_display,
)

_EQUIP_MATRIX_TABLE_META: dict[str, Any] = {
    "label": "锻造材料",
    "kind": "material-matrix",
    "columns": [
        {"key": "type", "label": "类型"},
        {"key": "quality", "label": "品质", "colorKey": "color"},
        {"key": "materials", "label": "库存/需要"},
        {"key": "time", "label": "耗时"},
        {"key": "universal", "label": "万能碎片库存"},
    ],
}

_EQUIP_RECENT_OPS_META: dict[str, Any] = {
    "label": "最近操作",
    "columns": [
        {"key": "time", "label": "时间"},
        {"key": "title", "label": "操作"},
        {"key": "gains", "label": "收获"},
    ],
}


def _parse_cached_equip_slot(
    item: Mapping[str, Any],
) -> tuple[tuple[str, str], EquipMaterialSlot] | None:
    parsed = EquipMaterialSlot.from_dict(item)
    if parsed is None:
        return None
    return (parsed.equip_type, parsed.quality_code), parsed


def build_equip_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: EquipForgeResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """生成「装备厂」监控卡片（含锻造等级/经验、打造队列倒计时、12 格材料矩阵与最近操作）。"""
    equip_cfg = ctx.get_config_slice("island", "equip")
    cfg_map = equip_cfg if isinstance(equip_cfg, Mapping) else {}
    selected_types = normalize_equip_types(
        cfg_map.get("makeTypes") if isinstance(cfg_map.get("makeTypes"), list) else ()
    )
    selected_qualities = normalize_equip_qualities(
        cfg_map.get("makeQualities")
        if isinstance(cfg_map.get("makeQualities"), list)
        else ()
    )

    cached_slots, cached_meta = restore_cached_matrix_slots(
        ctx.runtime_state,
        snapshot_key=EQUIP_RUNTIME_SNAPSHOT_KEY,
        slots_field="materialSlots",
        parse_slot=_parse_cached_equip_slot,
    )
    slots: dict[tuple[str, str], EquipMaterialSlot] = dict(cached_slots)
    if result is not None and result.material_slots:
        slots.update(result.material_slots)

    stored_due_ms = read_module_cooldown_ms(ctx.runtime_state, module_id, EQUIP_COOLDOWN_KEY)
    next_due_ms = (
        result.next_due_at_ms
        if (result is not None and result.next_due_at_ms is not None)
        else stored_due_ms
    )

    forge_level = (
        result.forge_level
        if (result is not None and result.forge_level is not None)
        else cached_meta.get("forgeLevel")
    )
    exp_cur = (
        result.forge_exp_current
        if (result is not None and result.forge_exp_current is not None)
        else cached_meta.get("forgeExpCurrent")
    )
    exp_tot = (
        result.forge_exp_total
        if (result is not None and result.forge_exp_total is not None)
        else cached_meta.get("forgeExpTotal")
    )
    gold = (
        result.gold
        if (result is not None and result.gold is not None)
        else cached_meta.get("gold")
    )
    recent_ops_raw = (
        list(result.recent_ops)
        if (result is not None and result.recent_ops)
        else (
            list(cached_meta.get("recentOps"))
            if isinstance(cached_meta.get("recentOps"), list)
            else []
        )
    )

    if not enabled:
        return (
            CardBuilder(EQUIP_CARD_NAME, module_id=module_id, updated_at=now_ms)
            .latest(
                "waiting",
                "装备厂自动打造未开启",
                "可在「基地 → 装备厂」启用自动领取与自动打造",
            )
            .add_header_stat("状态", "已关闭", color="gray")
            .add_kv("总开关", "关闭")
            .build()
        )

    weekly_decision = evaluate_weekly_gating("equipment", now_ms=now_ms, ctx=ctx)
    if (
        weekly_decision.gating_active
        and weekly_decision.suppressed
        and weekly_decision.wake_at_ms is not None
    ):
        next_due_ms = int(weekly_decision.wake_at_ms)

    in_cooldown = next_due_ms is not None and now_ms < next_due_ms
    panel_state = (
        result.panel_state
        if result is not None
        else str(cached_meta.get("panelState") or ("forging" if in_cooldown else "idle"))
    )
    active_type = (
        result.active_forging_type
        if (result is not None and result.active_forging_type)
        else (
            result.forged_type
            if (result is not None and result.forged_type)
            else cached_meta.get("activeForgingType")
        )
    )
    active_quality = (
        result.active_forging_quality
        if (result is not None and result.active_forging_quality)
        else (
            result.forged_quality
            if (result is not None and result.forged_quality)
            else cached_meta.get("activeForgingQuality")
        )
    )

    is_weekly_suppressed = bool(
        weekly_decision.gating_active and weekly_decision.suppressed
    )
    is_forging = (
        panel_state == "forging" and in_cooldown and not is_weekly_suppressed
    )
    if is_weekly_suppressed:
        status_label = (
            "周活动已达标" if weekly_decision.phase == "score_reached" else "活动日抑制中"
        )
    else:
        status_label = "锻造中" if is_forging else "空闲"

    header_stats: list[dict[str, Any]] = []
    if forge_level is not None:
        header_stats.append({"label": "锻造等级", "value": forge_level, "color": "blue"})
    if exp_cur is not None:
        header_stats.append({"label": "锻造经验", "value": exp_cur, "color": "blue"})
    header_stats.append(
        {
            "label": "状态",
            "value": status_label,
            "color": (
                "green"
                if (is_forging or weekly_decision.phase == "score_reached")
                else ("amber" if is_weekly_suppressed else "blue")
            ),
        }
    )
    if weekly_decision.gating_active:
        header_stats.append(build_weekly_gating_score_stat(weekly_decision))

    if is_weekly_suppressed:
        queue_item: dict[str, Any] = {
            "id": "1装备厂",
            "title": (
                "周活动已达标（抑制中）"
                if weekly_decision.phase == "score_reached"
                else "活动日门控抑制中"
            ),
            "status": "taken",
            "countdown": next_due_ms,
            "subtitle": f"下次窗口 {format_shanghai_window_label(next_due_ms)}",
        }
    elif is_forging:
        q_label = (
            EQUIP_QUALITY_BY_CODE[active_quality].label
            if active_quality in EQUIP_QUALITY_BY_CODE
            else ""
        )
        queue_item = {
            "id": "1装备厂",
            "title": f"{q_label}{active_type or '装备'}锻造中",
            "status": "busy",
            "countdown": next_due_ms,
            "subtitle": f"预计 {format_shanghai_hhmmss(next_due_ms)} 完工",
        }
    else:
        queue_item = {
            "id": "1装备厂",
            "title": "空闲",
            "status": "taken",
            "countdown": None,
            "subtitle": (
                f"下次检查 {format_shanghai_hhmmss(next_due_ms)}"
                if in_cooldown
                else "可安排打造"
            ),
        }

    kv_list: list[dict[str, Any]] = []
    if forge_level is not None and exp_cur is not None and exp_tot:
        kv_list.append(
            {
                "label": f"锻造经验 Lv.{forge_level}",
                "value": f"{int(exp_cur)}/{int(exp_tot)}",
            }
        )
    if weekly_decision.gating_active:
        kv_list.extend(build_weekly_gating_kv_items(weekly_decision))
    if next_due_ms is not None and in_cooldown:
        kv_list.append(
            {
                "label": "下次窗口" if is_weekly_suppressed else "下次检查",
                "value": (
                    format_shanghai_window_label(next_due_ms)
                    if is_weekly_suppressed
                    else format_shanghai_hhmmss(next_due_ms)
                ),
            }
        )

    matrix_rows = build_material_matrix_rows(
        categories=EQUIP_TYPES,
        quality_specs=EQUIP_QUALITY_SPECS,
        slots=slots,
        gold=gold if isinstance(gold, int) else None,
        default_name_fn=default_material_name,
        is_selected_fn=lambda et, q: (
            (not selected_types or et in selected_types)
            and (not selected_qualities or q in selected_qualities)
        ),
        default_unlock_fn=lambda q: (q != "RED", "S2解锁" if q == "RED" else ""),
    )

    if result is None:
        if is_weekly_suppressed:
            latest_status = (
                "success" if weekly_decision.phase == "score_reached" else "waiting"
            )
            latest_title = (
                "周活动已达标，装备厂已切回抑制态"
                if weekly_decision.phase == "score_reached"
                else f"活动日门控抑制中（下次：{format_shanghai_window_label(next_due_ms)}）"
            )
            latest_desc = weekly_decision.summary
        else:
            latest_status = "waiting" if in_cooldown else "info"
            latest_title = (
                f"锻造中，预计 {format_shanghai_hhmmss(next_due_ms)} 完工"
                if is_forging
                else (
                    f"等待复检（{format_shanghai_hhmmss(next_due_ms)}）"
                    if in_cooldown
                    else "等待本轮进入装备厂巡检"
                )
            )
            latest_desc = "按配置自动领取完工装备并安排下一件锻造"
    elif not result.verified:
        latest_status = "warning"
        latest_title = "装备厂界面未通过验真"
        latest_desc = result.skipped_reason or "进场验真失败，已安全退回干净主界面"
    elif result.forged_count > 0:
        q_label = (
            EQUIP_QUALITY_BY_CODE[result.forged_quality].label
            if result.forged_quality in EQUIP_QUALITY_BY_CODE
            else ""
        )
        latest_status = "success"
        parts: list[str] = []
        if result.collected_count > 0:
            parts.append(f"领取 {result.collected_count} 件")
        univ_note = "（含万能图纸）" if result.used_universal else ""
        parts.append(f"开始锻造 {q_label}{result.forged_type or ''}{univ_note}")
        latest_title = "装备厂：" + "，".join(parts)
        latest_desc = (
            f"预计 {format_shanghai_hhmmss(next_due_ms)} 完工"
            if next_due_ms
            else "锻造已启动"
        )
    elif result.collected_count > 0:
        latest_status = "success"
        latest_title = f"装备厂：已领取完工装备 {result.collected_count} 件"
        latest_desc = result.skipped_reason or (
            f"下次检查 {format_shanghai_hhmmss(next_due_ms)}" if next_due_ms else "本轮已完成"
        )
    elif is_forging:
        latest_status = "info"
        latest_title = f"装备厂锻造进行中（预计 {format_shanghai_hhmmss(next_due_ms)} 完工）"
        latest_desc = "已按实测剩余倒计时排程，完工后自动领取并续造"
    else:
        latest_status = "info"
        latest_title = "当前状态"
        latest_desc = result.skipped_reason or "所选装备的打造材料或金币不足"

    builder = (
        CardBuilder(EQUIP_CARD_NAME, module_id=module_id, updated_at=now_ms)
        .latest(latest_status, latest_title, latest_desc)
        .set_header_stats(header_stats)
        .set_kv_list(kv_list)
        .set_grid(
            {
                "label": "打造队列",
                "columns": 1,
                "items": [queue_item],
            }
        )
    )
    append_matrix_card_tables(
        builder,
        matrix_rows=matrix_rows,
        recent_ops=recent_ops_raw,
        matrix_table_meta=_EQUIP_MATRIX_TABLE_META,
        recent_ops_meta=_EQUIP_RECENT_OPS_META,
    )
    return builder.build()


def build_equip_event(
    ctx: TaskExecutionContext,
    result: EquipForgeResult | None,
) -> TaskEventContribution | None:
    """根据本轮装备厂执行结果构造面向事件流的 `TaskEventContribution`。"""
    if not isinstance(result, EquipForgeResult):
        return None
    if not result.verified:
        return TaskEventContribution(
            module=EQUIP_CARD_NAME,
            title="装备厂巡检异常",
            status="warning",
            desc=result.skipped_reason or "装备厂界面验真失败",
        )
    if result.forged_count > 0:
        q_label = (
            EQUIP_QUALITY_BY_CODE[result.forged_quality].label
            if result.forged_quality in EQUIP_QUALITY_BY_CODE
            else ""
        )
        univ_tag = "（万能图纸补齐）" if result.used_universal else ""
        collect_tag = (
            f"领取 {result.collected_count} 件并" if result.collected_count > 0 else ""
        )
        rem_desc = (
            f"预计 {result.remaining_s // 60} 分 {result.remaining_s % 60} 秒后完工"
            if (result.remaining_s is not None and result.remaining_s > 0)
            else "已按倒计时排程"
        )
        weekly_decision = evaluate_weekly_gating(
            "equipment", now_ms=live_now_ms(ctx), ctx=ctx
        )
        if weekly_decision.gating_active:
            score_text = format_weekly_score_display(weekly_decision)
            rem_desc = f"{rem_desc} · 周活动 {score_text}"
        return TaskEventContribution(
            module=EQUIP_CARD_NAME,
            title=f"装备厂：{collect_tag}开始锻造 {q_label}{result.forged_type or ''}{univ_tag}",
            status="success",
            desc=rem_desc,
            meta={
                "collectedCount": result.collected_count,
                "forgedType": result.forged_type,
                "forgedQuality": result.forged_quality,
                "usedUniversal": result.used_universal,
                "remainingSeconds": result.remaining_s,
                "weeklyScoreDelta": result.weekly_score_delta,
                "weeklyScoreSource": weekly_decision.score_source,
            },
        )
    if result.collected_count > 0:
        return TaskEventContribution(
            module=EQUIP_CARD_NAME,
            title=f"装备厂：已领取完工装备 {result.collected_count} 件",
            status="success",
            desc=result.skipped_reason or "本轮领取完成",
        )
    return TaskEventContribution(
        module=EQUIP_CARD_NAME,
        title="装备厂巡检完成",
        status="info",
        desc=result.skipped_reason or "当前锻造进行中，已按倒计时排程",
    )


__all__ = [
    "EQUIP_CARD_NAME",
    "EQUIP_RUNTIME_SNAPSHOT_KEY",
    "build_equip_card",
    "build_equip_event",
]
