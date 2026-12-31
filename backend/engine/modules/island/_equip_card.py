"""「装备厂」日志模块卡片构建器（严格遵循 `evt-state.sanitized.json` 与 `EventMaterialMatrix` 契约）。"""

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
from backend.engine.modules.island._equip_vision import (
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

EQUIP_CARD_NAME = "装备厂"
EQUIP_RUNTIME_SNAPSHOT_KEY = "equipFactorySnapshot"


def _format_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def _build_material_matrix_rows(
    *,
    slots: Mapping[tuple[str, str], EquipMaterialSlot],
    gold: int | None,
    selected_types: tuple[str, ...],
    selected_qualities: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for equip_type in EQUIP_TYPES:
        for spec in EQUIP_QUALITY_SPECS:
            slot = slots.get((equip_type, spec.code))
            mat_name = (
                slot.material_name
                if (slot is not None and slot.material_name)
                else default_material_name(equip_type, spec.code)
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
            unlocked = slot.unlocked if slot is not None else (spec.code != "RED")
            unlock_text = (
                slot.unlock_text
                if slot is not None
                else ("S2解锁" if spec.code == "RED" else "")
            )
            stock_str = str(stock) if stock is not None else "--"
            gold_str = str(gold) if gold is not None else "--"
            is_selected = (not selected_types or equip_type in selected_types) and (
                not selected_qualities or spec.code in selected_qualities
            )
            rows.append(
                {
                    "type": equip_type,
                    "quality": spec.label,
                    "color": spec.color,
                    "materials": f"{mat_name} {stock_str}/{need}、金币 {gold_str}/{gold_cost}",
                    "time": dur_text,
                    "universal": universal,
                    "materialStock": stock if stock is not None else 0,
                    "materialNeed": need,
                    "selected": is_selected,
                    "unlocked": unlocked,
                    "unlockText": unlock_text,
                }
            )
    return rows


def _restore_cached_snapshot(
    ctx: CycleContext,
) -> tuple[dict[tuple[str, str], EquipMaterialSlot], dict[str, Any]]:
    raw = ctx.runtime_state.get(EQUIP_RUNTIME_SNAPSHOT_KEY)
    if not isinstance(raw, Mapping):
        return {}, {}
    slots: dict[tuple[str, str], EquipMaterialSlot] = {}
    raw_slots = raw.get("materialSlots")
    if isinstance(raw_slots, list):
        for item in raw_slots:
            if not isinstance(item, Mapping):
                continue
            parsed = EquipMaterialSlot.from_dict(item)
            if parsed is not None:
                slots[(parsed.equip_type, parsed.quality_code)] = parsed
    return slots, dict(raw)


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

    cached_slots, cached_meta = _restore_cached_snapshot(ctx)
    slots: dict[tuple[str, str], EquipMaterialSlot] = dict(cached_slots)
    if result is not None and result.material_slots:
        slots.update(result.material_slots)

    cooldowns = ctx.runtime_state.get("cooldowns")
    stored_due_raw = (
        cooldowns.get(f"{module_id}:{EQUIP_COOLDOWN_KEY}")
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
        return CardContribution(
            card_name=EQUIP_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": "装备厂自动打造未开启",
                "desc": "可在「基地 → 装备厂」启用自动领取与自动打造",
            },
            header_stats=[
                {"label": "状态", "value": "已关闭", "color": "gray"},
            ],
            kv_list=[
                {"label": "总开关", "value": "关闭"},
            ],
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
        header_stats.append(
            {
                "label": score_label_title,
                "value": score_value,
                "color": "green" if weekly_decision.score_reached else "blue",
            }
        )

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
        forging_title = f"{q_label}{active_type or '装备'}锻造中"
        queue_item = {
            "id": "1装备厂",
            "title": forging_title,
            "status": "busy",
            "countdown": next_due_ms,
            "subtitle": f"预计 {_format_hhmmss(next_due_ms)} 完工",
        }
    else:
        queue_item = {
            "id": "1装备厂",
            "title": "空闲",
            "status": "taken",
            "countdown": None,
            "subtitle": (
                f"下次检查 {_format_hhmmss(next_due_ms)}"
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
        kv_list.append({"label": "活动日门控", "value": weekly_decision.summary})
        kv_list.append(
            {
                "label": "周活动积分",
                "value": format_weekly_score_display(weekly_decision),
            }
        )
    if next_due_ms is not None and in_cooldown:
        kv_list.append(
            {
                "label": "下次窗口" if is_weekly_suppressed else "下次检查",
                "value": (
                    format_shanghai_window_label(next_due_ms)
                    if is_weekly_suppressed
                    else _format_hhmmss(next_due_ms)
                ),
            }
        )

    matrix_rows = _build_material_matrix_rows(
        slots=slots,
        gold=gold if isinstance(gold, int) else None,
        selected_types=selected_types,
        selected_qualities=selected_qualities,
    )
    tables: list[dict[str, Any]] = [
        {
            "label": "锻造材料",
            "kind": "material-matrix",
            "columns": [
                {"key": "type", "label": "类型"},
                {"key": "quality", "label": "品质", "colorKey": "color"},
                {"key": "materials", "label": "库存/需要"},
                {"key": "time", "label": "耗时"},
                {"key": "universal", "label": "万能碎片库存"},
            ],
            "rows": matrix_rows,
        },
        {
            "label": "最近操作",
            "columns": [
                {"key": "time", "label": "时间"},
                {"key": "title", "label": "操作"},
                {"key": "gains", "label": "收获"},
            ],
            "rows": recent_ops_raw[:10],
        },
    ]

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
                f"锻造中，预计 {_format_hhmmss(next_due_ms)} 完工"
                if is_forging
                else (
                    f"等待复检（{_format_hhmmss(next_due_ms)}）"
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
            f"预计 {_format_hhmmss(next_due_ms)} 完工"
            if next_due_ms
            else "锻造已启动"
        )
    elif result.collected_count > 0:
        latest_status = "success"
        latest_title = f"装备厂：已领取完工装备 {result.collected_count} 件"
        latest_desc = result.skipped_reason or (
            f"下次检查 {_format_hhmmss(next_due_ms)}" if next_due_ms else "本轮已完成"
        )
    elif is_forging:
        latest_status = "info"
        latest_title = f"装备厂锻造进行中（预计 {_format_hhmmss(next_due_ms)} 完工）"
        latest_desc = "已按实测剩余倒计时排程，完工后自动领取并续造"
    else:
        latest_status = "info"
        latest_title = "当前状态"
        latest_desc = result.skipped_reason or "所选装备的打造材料或金币不足"

    return CardContribution(
        card_name=EQUIP_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": latest_status,
            "title": latest_title,
            "desc": latest_desc,
        },
        header_stats=header_stats,
        kv_list=kv_list,
        grid={
            "label": "打造队列",
            "columns": 1,
            "items": [queue_item],
        },
        tables=tables,
    )


__all__ = [
    "EQUIP_CARD_NAME",
    "EQUIP_RUNTIME_SNAPSHOT_KEY",
    "build_equip_card",
]
