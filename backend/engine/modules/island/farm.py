"""基地农作物收割与三模式补种模块（`island.farm`）。

独立职责（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）：
1. 阶段 1（`StageSlot.OBSERVATION`，`priority=10`）：读取 SQLite 持久化播种地块台账（单块 5 份，
   冷启动未知云朵保守按 0 计），执行镰刀拖拽成熟收割并读取作物/作物种子库存写入 `CycleContext`；
   面板空识别时按当前会话局部降级农田而不触发全局熔断。
2. 阶段 4（`StageSlot.PRODUCTION`，`priority=10`）：释放已收割最旧地块台账后，按 `demand / custom / automatic`
   三模式执行贝塞尔拖拽补种（严禁触碰 `farm_auto_plant_vip`），同步更新 `CycleContext.stock/in_progress` 并落盘台账。
3. 卡片投影（「农田」）：原生投射种植状态、作物/种子网格及 `farm_planted_plots` 播种地块台账表。
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    ModuleDescriptor,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
)
from backend.engine.mock_engine import format_shanghai_datetime
from backend.engine.modules.island._supply_helpers import (
    RED_BACK_PT,
    capture_frame,
    dismiss_shortage_modal_if_present,
    ensure_stage1_camera_reset,
    extract_free_working_stock,
    live_now_ms,
    ocr_roi,
    parse_named_counts,
    raise_if_interrupted,
    safe_click,
    safe_drag,
    sync_working_stock_to_context,
)
from backend.engine.pipeline_types import (
    FarmHarvestSnapshot,
    FarmPlantingRecord,
    FarmReplantResult,
)
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    DEFAULT_CROP_YIELD_PER_PLOT,
)

# 基准 894×1674 坐标系 ROI 与安全交互点（零触碰 farm_auto_plant_vip 等 9 类付费硬黑名单）
FARM_ENTRY_PT: tuple[float, float] = (250.0, 1180.0)
FARM_SICKLE_DRAG_START_PT: tuple[float, float] = (120.0, 1340.0)
FARM_SICKLE_DRAG_END_PT: tuple[float, float] = (380.0, 1120.0)

FARM_HEADER_ROI: tuple[int, int, int, int] = (120, 720, 760, 810)
FARM_STOCK_ROI: tuple[int, int, int, int] = (80, 1160, 720, 1290)
FARM_SEED_STOCK_ROI: tuple[int, int, int, int] = (80, 1290, 720, 1430)

FARM_SEED_BAG_PTS: dict[str, tuple[float, float]] = {
    "小麦": (96.0, 1365.0),
    "玉米": (200.0, 1365.0),
    "土豆": (304.0, 1365.0),
    "番茄": (408.0, 1365.0),
    "胡萝卜": (512.0, 1365.0),
    "卷心菜": (616.0, 1365.0),
    "大豆": (96.0, 1455.0),
    "南瓜": (200.0, 1455.0),
    "辣椒": (304.0, 1455.0),
    "茄子": (408.0, 1455.0),
    "花菜": (512.0, 1455.0),
    "可可豆": (616.0, 1455.0),
    "橡胶": (96.0, 1545.0),
}

FARM_PLOT_TARGET_PTS: tuple[tuple[float, float], ...] = (
    (150.0, 1080.0),
    (230.0, 1080.0),
    (310.0, 1080.0),
    (390.0, 1080.0),
    (150.0, 1140.0),
    (230.0, 1140.0),
    (310.0, 1140.0),
    (390.0, 1140.0),
    (190.0, 1040.0),
    (270.0, 1040.0),
    (350.0, 1040.0),
    (430.0, 1040.0),
)


class IslandFarmModule(BaseGameplayModule):
    """农作物收割、三模式贝塞尔补种与本地播种地块台账维护模块（`island.farm` -> 「农田」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.farm",
        target_card="农田",
        domain="island",
        stage_slots=(StageSlot.OBSERVATION, StageSlot.PRODUCTION),
        priority=10,
    )

    async def _run_stage1_harvest(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        ensure_stage1_camera_reset(ctx)

        runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
        ctx.runtime_state = dict(runtime_state)
        farm_plots = runtime_state.get("farmPlots") or {}
        yield_per_plot = max(
            1, int(ctx.projection.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )

        # 仅已知作物台账按单块 5 份累加在田预估；冷启动或未知云朵（空 crop）严格保守按 0 计
        growing_yield: dict[str, int] = {}
        if isinstance(farm_plots, Mapping):
            for entry in farm_plots.values():
                if not isinstance(entry, Mapping):
                    continue
                crop_name = str(entry.get("crop", "") or "").strip()
                if crop_name:
                    growing_yield[crop_name] = (
                        growing_yield.get(crop_name, 0) + yield_per_plot
                    )

        for crop_name, qty in growing_yield.items():
            ctx.in_progress[crop_name] = ctx.in_progress.get(crop_name, 0) + qty

        if not ctx.projection.farm.enabled:
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=False,
                growing_crop_yield_from_ledger=growing_yield,
            )
            return None

        if ctx.degradation.is_building_degraded("农田"):
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            return None

        safe_click(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="stage1:open_farm")
        farm_frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, farm_frame)

        header_lines = ocr_roi(ctx, farm_frame, FARM_HEADER_ROI, roi_name="farm_header")
        crop_lines = ocr_roi(ctx, farm_frame, FARM_STOCK_ROI, roi_name="farm_stock")
        seed_lines = ocr_roi(
            ctx, farm_frame, FARM_SEED_STOCK_ROI, roi_name="farm_seed_stock"
        )

        if not header_lines and not crop_lines and not seed_lines:
            if ctx.safety is not None:
                await ctx.safety.report_building_degraded(
                    "农田",
                    module_card="农田",
                    reason="点击农田锚点后未识别到农田面板或作物库存，已当前 epoch 局部降级跳过",
                    stage="stage1_farm",
                    frame_bgr=farm_frame.frame_bgr,
                )
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            return None

        header_text = " ".join(line.text.strip() for line in header_lines)
        empty_m = re.search(r"空地\s*[:：]?\s*(\d+)", header_text)
        mature_m = re.search(r"成熟\s*[:：]?\s*(\d+)", header_text)
        empty_plots = int(empty_m.group(1)) if empty_m else 0
        mature_plots = int(mature_m.group(1)) if mature_m else 0

        harvested = 0
        if ctx.projection.farm.harvest_enabled and mature_plots > 0:
            safe_drag(
                ctx,
                FARM_SICKLE_DRAG_START_PT[0],
                FARM_SICKLE_DRAG_START_PT[1],
                FARM_SICKLE_DRAG_END_PT[0],
                FARM_SICKLE_DRAG_END_PT[1],
                label="stage1:farm_harvest_sickle",
            )
            harvested = mature_plots

        crop_stock = parse_named_counts(crop_lines)
        seed_stock = parse_named_counts(seed_lines)
        safe_click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage1:close_farm")

        ctx.stock.update(crop_stock)
        ctx.stock.update(seed_stock)
        ctx.farm_harvest = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=harvested,
            empty_plots=empty_plots,
            crop_stock=crop_stock,
            seed_stock=seed_stock,
            growing_crop_yield_from_ledger=growing_yield,
            degraded=False,
        )

        if harvested <= 0:
            return None
        return StageModuleOutcome(
            event=StageEventContribution(
                module="农田",
                status="success",
                title="阶段 1 收货建账完成",
                desc=f"农田收割 {harvested} 块",
                meta={"harvestedPlots": harvested},
                priority=20,
            ),
            busy_work=False,
        )

    async def _run_stage4_replant(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        farm_cfg = ctx.projection.farm
        stage1_farm = ctx.farm_harvest or FarmHarvestSnapshot(enabled=farm_cfg.enabled)

        if not farm_cfg.enabled or not farm_cfg.planting_enabled:
            ctx.farm_replant = FarmReplantResult(
                enabled=farm_cfg.enabled,
                plant_mode=farm_cfg.plant_mode,
                skipped_reason="planting_disabled",
            )
            return None

        if stage1_farm.degraded or ctx.degradation.is_building_degraded("农田"):
            ctx.farm_replant = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                degraded=True,
                skipped_reason="farm_degraded",
            )
            return None

        available_empty = max(
            0, int(stage1_farm.empty_plots) + int(stage1_farm.harvested_plots)
        )
        if available_empty <= 0:
            ctx.farm_replant = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=0,
                skipped_reason="no_empty_plots",
            )
            return None

        working_stock = extract_free_working_stock(ctx)
        working_in_progress = dict(ctx.in_progress)

        runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
        ctx.runtime_state = dict(runtime_state)
        existing_plots_raw = dict(runtime_state.get("farmPlots") or {})

        # 阶段 1 收割了 harvested_plots 块成熟地块：按最旧播种时间移除对应台账条目以释放地块编号
        removed_plot_ids: list[int] = []
        if stage1_farm.harvested_plots > 0 and existing_plots_raw:
            sorted_existing = sorted(
                existing_plots_raw.values(),
                key=lambda item: (
                    int(item.get("plantedAt") or 0),
                    int(item.get("plotIndex", 0)),
                ),
            )
            for entry in sorted_existing[: stage1_farm.harvested_plots]:
                pidx = int(entry.get("plotIndex", 0))
                removed_plot_ids.append(pidx)
                existing_plots_raw.pop(str(pidx), None)

        yield_per_plot = max(
            1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )

        seed_stock: dict[str, int] = dict(stage1_farm.seed_stock)
        for crop_name in CANONICAL_CROP_ORDER:
            s_name = f"{crop_name}种子"
            if s_name in working_stock:
                seed_stock[s_name] = max(seed_stock.get(s_name, 0), working_stock[s_name])

        crop_stock: dict[str, int] = dict(stage1_farm.crop_stock)
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name in working_stock:
                crop_stock[crop_name] = max(0, int(working_stock[crop_name]))

        growing_yield: dict[str, int] = {}
        for entry in existing_plots_raw.values():
            if not isinstance(entry, Mapping):
                continue
            c_name = str(entry.get("crop", "") or "").strip()
            if c_name:
                growing_yield[c_name] = growing_yield.get(c_name, 0) + yield_per_plot

        plant_plan: list[tuple[str, str]] = []
        temp_seeds = dict(seed_stock)
        remaining_empty = available_empty

        priority_order = [t.item_id for t in farm_cfg.crop_targets]
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name not in priority_order:
                priority_order.append(crop_name)

        if farm_cfg.plant_mode == "demand":
            gaps = ctx.farm_crop_gaps
            ordered_crops = [c for c in priority_order if c in gaps] + [
                c for c in gaps if c not in priority_order
            ]
            for crop_name in ordered_crops:
                if remaining_empty <= 0:
                    break
                gap = gaps[crop_name]
                seed_item = gap.seed_item or f"{crop_name}种子"
                can_plant = min(
                    remaining_empty,
                    gap.plots_needed,
                    max(0, temp_seeds.get(seed_item, 0)),
                )
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        elif farm_cfg.plant_mode == "custom":
            for target in farm_cfg.active_crop_targets:
                if remaining_empty <= 0:
                    break
                crop_name = target.item_id
                seed_item = target.seed_item or f"{crop_name}种子"
                cur_total = crop_stock.get(crop_name, 0) + growing_yield.get(crop_name, 0)
                gap_qty = max(0, target.stock - cur_total)
                if gap_qty <= 0:
                    continue
                plots_needed = math.ceil(gap_qty / yield_per_plot)
                can_plant = min(
                    remaining_empty,
                    plots_needed,
                    max(0, temp_seeds.get(seed_item, 0)),
                )
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        else:
            # automatic 模式：绝不点击 farm_auto_plant_vip，按当前总库存（现货+在田）最低优先顺序补种
            projected_totals = {
                c: crop_stock.get(c, 0) + growing_yield.get(c, 0)
                for c in priority_order
            }
            while remaining_empty > 0:
                candidates = [
                    c for c in priority_order if temp_seeds.get(f"{c}种子", 0) > 0
                ]
                if not candidates:
                    break
                candidates.sort(
                    key=lambda c: (projected_totals.get(c, 0), priority_order.index(c))
                )
                chosen = candidates[0]
                seed_item = f"{chosen}种子"
                plant_plan.append((chosen, seed_item))
                temp_seeds[seed_item] -= 1
                projected_totals[chosen] = projected_totals.get(chosen, 0) + yield_per_plot
                remaining_empty -= 1

        if not plant_plan:
            if removed_plot_ids:
                saved_rt = await ctx.sink.upsert_farm_plots(
                    ctx.account_id,
                    {},
                    remove_plots=removed_plot_ids,
                    now_ms=live_now_ms(ctx),
                )
                ctx.runtime_state = dict(saved_rt)
            ctx.farm_replant = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=available_empty,
                skipped_reason="no_seed_or_demand_to_plant",
                persisted_farm_plots=existing_plots_raw,
            )
            return None

        safe_click(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="stage4:farm:open")
        farm_frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, farm_frame)

        occupied_indices = {
            int(k) for k in existing_plots_raw.keys() if str(k).isdigit()
        }
        planted_records: list[FarmPlantingRecord] = []
        planted_by_crop: dict[str, int] = {}
        new_plot_entries: dict[int, dict[str, Any]] = {}

        next_plot_candidate = 0
        for crop_name, seed_item in plant_plan:
            while next_plot_candidate in occupied_indices:
                next_plot_candidate += 1
            plot_idx = next_plot_candidate
            occupied_indices.add(plot_idx)

            bag_pt = FARM_SEED_BAG_PTS.get(crop_name, FARM_SEED_BAG_PTS["小麦"])
            plot_pt = FARM_PLOT_TARGET_PTS[plot_idx % len(FARM_PLOT_TARGET_PTS)]
            safe_drag(
                ctx,
                bag_pt[0],
                bag_pt[1],
                plot_pt[0],
                plot_pt[1],
                label=f"stage4:farm_plant:{crop_name}:plot_{plot_idx}",
            )
            ts_ms = live_now_ms(ctx)

            working_stock[seed_item] = max(0, working_stock.get(seed_item, 0) - 1)
            working_in_progress[crop_name] = (
                working_in_progress.get(crop_name, 0) + yield_per_plot
            )
            planted_by_crop[crop_name] = planted_by_crop.get(crop_name, 0) + 1
            planted_records.append(
                FarmPlantingRecord(
                    plot_index=plot_idx,
                    crop=crop_name,
                    seed_item=seed_item,
                    planted_at_ms=ts_ms,
                )
            )
            new_plot_entries[plot_idx] = {
                "plotIndex": plot_idx,
                "crop": crop_name,
                "plantedAt": ts_ms,
            }

        safe_click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage4:farm:close")

        saved_state = await ctx.sink.upsert_farm_plots(
            ctx.account_id,
            new_plot_entries,
            remove_plots=removed_plot_ids if removed_plot_ids else None,
            now_ms=live_now_ms(ctx),
        )
        ctx.runtime_state = dict(saved_state)
        sync_working_stock_to_context(ctx, working_stock)
        ctx.in_progress = working_in_progress

        ctx.farm_replant = FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=available_empty,
            planted_records=tuple(planted_records),
            planted_by_crop=planted_by_crop,
            persisted_farm_plots=dict(saved_state.get("farmPlots") or {}),
        )
        return StageModuleOutcome(
            event=StageEventContribution(
                module="农田",
                status="success",
                title="阶段 4 农田补种与工厂排产完成",
                desc=f"农田补种 {len(planted_records)} 块",
                meta={"plantedPlots": len(planted_records)},
                priority=20,
            ),
            busy_work=True,
        )

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage == StageSlot.OBSERVATION:
            return await self._run_stage1_harvest(ctx)
        if stage == StageSlot.PRODUCTION:
            return await self._run_stage4_replant(ctx)
        return None

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        projection = ctx.projection
        s1_farm = ctx.farm_harvest
        s4_farm = ctx.farm_replant
        runtime_state = ctx.runtime_state

        harvested = s1_farm.harvested_plots if s1_farm is not None else 0
        planted = len(s4_farm.planted_records) if s4_farm is not None else 0
        empty_after = max(
            0, (s1_farm.empty_plots if s1_farm is not None else 0) - planted
        )

        grid_items: list[dict[str, Any]] = []
        if s1_farm is not None:
            for crop_name, qty in s1_farm.crop_stock.items():
                seed_qty = s1_farm.seed_stock.get(f"{crop_name}种子")
                val_text = f"作物库存 {qty}" + (
                    f" · 种子 {seed_qty}" if seed_qty is not None else ""
                )
                item_obj: dict[str, Any] = {
                    "id": f"crop_{crop_name}",
                    "label": crop_name,
                    "value": val_text,
                }
                if s4_farm is not None and s4_farm.planted_by_crop.get(crop_name, 0) > 0:
                    item_obj["badge"] = f"本轮种 {s4_farm.planted_by_crop[crop_name]} 块"
                grid_items.append(item_obj)

        if not grid_items and runtime_state and isinstance(runtime_state.get("farmPlots"), Mapping):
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
        ]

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
        return CardContribution(
            card_name="农田",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            kv_list=kv_list,
            grid={"columns": 3, "items": grid_items} if grid_items else None,
            tables=farm_tables,
            meta={"schedulingProjection": ctx.projection_summary["farm"]},
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": (
                    f"农田巡检完成（收割 {harvested} 块 · 补种 {planted} 块）"
                    if has_inspected
                    else f"农田种植模式：{projection.farm.plant_mode}"
                ),
                "desc": (
                    "允许缺种借用选种厂"
                    if projection.farm.use_seed_factory_on_shortage
                    else "不借用选种厂"
                ),
            },
        )


__all__ = [
    "FARM_ENTRY_PT",
    "FARM_HEADER_ROI",
    "FARM_PLOT_TARGET_PTS",
    "FARM_SEED_BAG_PTS",
    "FARM_SEED_STOCK_ROI",
    "FARM_SICKLE_DRAG_END_PT",
    "FARM_SICKLE_DRAG_START_PT",
    "FARM_STOCK_ROI",
    "IslandFarmModule",
]
