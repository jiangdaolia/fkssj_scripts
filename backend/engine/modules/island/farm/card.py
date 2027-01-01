"""农田模块状态卡片投影构建器（Layer 7）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.pipeline_types import FarmHarvestSnapshot, FarmReplantResult
from backend.engine.recipe_dag import (
    DEFAULT_CROP_YIELD_PER_PLOT,
    DEFAULT_NATIVE_STOCK_CAP,
)
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.time_utils import format_shanghai_datetime

from .layout import (
    FACT_FARM_PLOTS,
    _SEED_MODE_LABELS,
    _STRATEGY_LABELS,
)
from .vision import judge_crop_full


def _build_crop_grid_items(
    *,
    s1_farm: FarmHarvestSnapshot | None,
    s4_farm: FarmReplantResult | None,
    runtime_state: Mapping[str, Any] | None,
    ledger_stock: Mapping[str, Any],
    crop_full_flags: Mapping[str, bool],
    full_crops_all: set[str],
    eff_crop_cap: int,
) -> list[dict[str, Any]]:
    grid_items: list[dict[str, Any]] = []
    if s1_farm is not None:
        for crop_name, qty in s1_farm.crop_stock.items():
            seed_key = f"{crop_name}种子"
            seed_qty = (
                ledger_stock[seed_key]
                if seed_key in ledger_stock
                else s1_farm.seed_stock.get(seed_key)
            )
            is_red_full = bool(crop_full_flags.get(crop_name, False))
            is_cap_full = crop_name in full_crops_all or judge_crop_full(
                crop_name,
                crop_owned=int(qty),
                red_bar_full=is_red_full,
                crop_cap=eff_crop_cap,
            )
            if is_cap_full:
                full_crops_all.add(crop_name)
            val_text = f"作物库存 {qty}" + (
                f" · 种子 {seed_qty}" if seed_qty is not None else ""
            )
            item_obj: dict[str, Any] = {
                "id": f"crop_{crop_name}",
                "label": crop_name,
                "value": val_text,
            }
            planted_cnt = (
                s4_farm.planted_by_crop.get(crop_name, 0)
                if s4_farm is not None
                else 0
            )
            if planted_cnt > 0 and is_cap_full:
                item_obj["badge"] = f"本轮种 {planted_cnt} 块 · 已满仓"
            elif planted_cnt > 0:
                item_obj["badge"] = f"本轮种 {planted_cnt} 块"
            elif is_red_full:
                item_obj["badge"] = "红条满仓"
            elif is_cap_full:
                item_obj["badge"] = "已满仓"
            if is_cap_full:
                item_obj["fullFlag"] = True
                item_obj["redBarFull"] = is_red_full
            grid_items.append(item_obj)

    if (
        not grid_items
        and runtime_state
        and isinstance(runtime_state.get("farmPlots"), Mapping)
    ):
        for plot_id, info in list(runtime_state["farmPlots"].items())[:9]:
            if isinstance(info, Mapping):
                crop_label = str(info.get("crop", "") or "").strip() or "未知作物"
                grid_items.append(
                    {
                        "id": f"plot_{plot_id}",
                        "label": f"{plot_id}号耕地 · {crop_label}",
                        "value": "台账记录生长中",
                    }
                )
    return grid_items


def _build_farm_plot_table_rows(
    *,
    runtime_state: Mapping[str, Any] | None,
    s4_farm: FarmReplantResult | None,
) -> list[dict[str, Any]]:
    merged_plots: dict[str, dict[str, Any]] = {}
    if runtime_state and isinstance(runtime_state.get("farmPlots"), Mapping):
        for pid, info in runtime_state["farmPlots"].items():
            if isinstance(info, Mapping):
                crop_txt = str(info.get("crop", "") or "").strip() or "未知作物"
                merged_plots[str(pid)] = {
                    "crop": crop_txt,
                    "plantedAt": info.get("plantedAt") or info.get("planted_at_ms"),
                    "status": "台账生长中",
                }
    if s4_farm is not None:
        if s4_farm.persisted_farm_plots:
            for pid, info in s4_farm.persisted_farm_plots.items():
                if isinstance(info, Mapping) and str(pid) not in merged_plots:
                    crop_txt = str(info.get("crop", "") or "").strip() or "未知作物"
                    merged_plots[str(pid)] = {
                        "crop": crop_txt,
                        "plantedAt": info.get("plantedAt") or info.get("planted_at_ms"),
                        "status": "台账生长中",
                    }
        for rec in s4_farm.planted_records:
            merged_plots[str(rec.plot_index)] = {
                "crop": rec.crop,
                "plantedAt": rec.planted_at_ms,
                "status": "本轮新种",
            }

    def _plot_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
        try:
            return (0, f"{int(item[0]):04d}")
        except ValueError:
            return (1, item[0])

    farm_plot_rows: list[dict[str, Any]] = []
    for pid, pinfo in sorted(merged_plots.items(), key=_plot_sort_key):
        raw_ts = pinfo.get("plantedAt")
        ts_text = (
            format_shanghai_datetime(int(raw_ts))
            if isinstance(raw_ts, (int, float)) and raw_ts > 0
            else "--"
        )
        farm_plot_rows.append(
            {
                "plot": f"{pid}号耕地",
                "crop": pinfo["crop"],
                "plantedAt": ts_text,
                "status": pinfo["status"],
            }
        )
    return farm_plot_rows


def build_farm_card(
    ctx: CycleContext,
    *,
    module_id: str = "island.farm",
) -> CardContribution:
    """构建「农田」状态卡片（含满仓/红条标记、本轮收割/混种明细与播种地块台账表）。"""
    now_ms = ctx.now_ms()
    projection = ctx.projection
    s1_farm = (
        ctx.fact_store.get_value(FACT_FARM_PLOTS)
        if getattr(ctx, "fact_store", None) is not None
        else None
    ) or ctx.get_module_output("island.farm:harvest")
    if not isinstance(s1_farm, FarmHarvestSnapshot):
        s1_farm = None
    s4_farm = ctx.get_module_output("island.farm:replant")
    if not isinstance(s4_farm, FarmReplantResult):
        s4_farm = None
    runtime_state = ctx.runtime_state

    harvested = s1_farm.harvested_plots if s1_farm is not None else 0
    planted = len(s4_farm.planted_records) if s4_farm is not None else 0
    if s4_farm is not None and s4_farm.available_empty_plots > 0:
        empty_after = max(0, s4_farm.available_empty_plots - planted)
    elif s1_farm is not None:
        empty_after = max(
            0, (s1_farm.empty_plots + s1_farm.harvested_plots) - planted
        )
    else:
        empty_after = 0

    yield_per_plot = max(
        1, int(projection.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
    )
    eff_crop_cap = (
        s4_farm.dynamic_crop_cap
        if (s4_farm is not None and s4_farm.dynamic_crop_cap > 0)
        else max(1, int(projection.native_stock_cap or DEFAULT_NATIVE_STOCK_CAP))
        * yield_per_plot
    )
    crop_full_flags: dict[str, bool] = (
        dict(s1_farm.crop_full_flags) if s1_farm is not None else {}
    )
    full_crops_all: set[str] = {k for k, v in crop_full_flags.items() if v}
    if s4_farm is not None:
        full_crops_all.update(s4_farm.full_crops)

    ledger_stock = (
        getattr(ctx.ledger, "stock", {})
        if getattr(ctx, "ledger", None) is not None
        else {}
    )
    grid_items = _build_crop_grid_items(
        s1_farm=s1_farm,
        s4_farm=s4_farm,
        runtime_state=runtime_state,
        ledger_stock=ledger_stock,
        crop_full_flags=crop_full_flags,
        full_crops_all=full_crops_all,
        eff_crop_cap=eff_crop_cap,
    )

    seed_mode_key = s4_farm.seed_factory_mode if s4_farm is not None else ""
    seed_mode_label = _SEED_MODE_LABELS.get(
        seed_mode_key,
        "开启" if projection.farm.use_seed_factory_on_shortage else "关闭",
    )
    strategy_label = (
        _STRATEGY_LABELS.get(s4_farm.replant_strategy, s4_farm.replant_strategy)
        if (s4_farm is not None and s4_farm.replant_strategy)
        else "待巡检"
    )
    kv_list: list[dict[str, Any]] = [
        {"label": "种植模式", "value": projection.farm.plant_mode},
        {
            "label": "自动收割",
            "value": "开启" if projection.farm.harvest_enabled else "关闭",
        },
        {
            "label": "缺种借用选种厂",
            "value": "开启" if projection.farm.use_seed_factory_on_shortage else "关闭",
        },
        {
            "label": "本轮收割 / 补种",
            "value": f"收割 {harvested} 块 · 补种 {planted} 块",
        },
        {"label": "选种厂协同模式", "value": seed_mode_label},
        {"label": "播种策略", "value": strategy_label},
        {
            "label": "动态满仓上限",
            "value": f"{eff_crop_cap} 份/品种"
            + (f"（满仓停种 {len(full_crops_all)} 种）" if full_crops_all else ""),
        },
    ]
    if s4_farm is not None and s4_farm.planted_by_crop:
        kv_list.append(
            {
                "label": "本轮混种明细",
                "value": "、".join(
                    f"{c}×{n}块" for c, n in s4_farm.planted_by_crop.items()
                ),
            }
        )
    if full_crops_all:
        kv_list.append(
            {
                "label": "满仓停种作物",
                "value": "、".join(sorted(full_crops_all)),
            }
        )

    farm_plot_rows = _build_farm_plot_table_rows(
        runtime_state=runtime_state,
        s4_farm=s4_farm,
    )
    farm_tables: list[dict[str, Any]] = [
        {
            "id": "farm_planted_plots",
            "label": "播种地块台账表",
            "title": "播种地块台账表",
            "columns": [
                {"key": "plot", "label": "地块"},
                {"key": "crop", "label": "作物"},
                {"key": "plantedAt", "label": "播种时间"},
                {"key": "status", "label": "状态"},
            ],
            "rows": farm_plot_rows,
        }
    ]
    header_stats: list[dict[str, Any]] = [
        {"label": "种植模式", "value": projection.farm.plant_mode},
        {
            "label": "本轮收割",
            "value": f"{harvested} 块",
            "color": "green" if harvested > 0 else "blue",
        },
        {"label": "本轮补种", "value": f"{planted} 块"},
        {"label": "空余耕地", "value": f"{empty_after} 块"},
    ]

    has_inspected = s1_farm is not None or s4_farm is not None
    latest_status = (
        "success"
        if (harvested > 0 or planted > 0)
        else ("running" if projection.farm.enabled else "waiting")
    )
    return (
        CardBuilder("农田", module_id=module_id, updated_at=now_ms)
        .set_header_stats(header_stats)
        .set_kv_list(kv_list)
        .set_grid({"columns": 3, "items": grid_items} if grid_items else None)
        .set_tables(farm_tables)
        .update_meta(
            {
                "schedulingProjection": ctx.projection_summary["farm"],
                "cropFullFlags": crop_full_flags,
                "fullCrops": sorted(full_crops_all),
                "dynamicCropCap": eff_crop_cap,
                "replantStrategy": s4_farm.replant_strategy if s4_farm is not None else "",
                "seedFactoryMode": seed_mode_key,
                "plantedByCrop": (
                    dict(s4_farm.planted_by_crop) if s4_farm is not None else {}
                ),
            }
        )
        .latest(
            latest_status,
            (
                f"农田巡检完成（收割 {harvested} 块 · 补种 {planted} 块）"
                if has_inspected
                else f"农田种植模式：{projection.farm.plant_mode}"
            ),
            (
                f"{seed_mode_label} · {strategy_label}"
                if has_inspected
                else (
                    "允许缺种借用选种厂"
                    if projection.farm.use_seed_factory_on_shortage
                    else "不借用选种厂"
                )
            ),
        )
        .build()
    )


__all__ = [
    "build_farm_card",
]
