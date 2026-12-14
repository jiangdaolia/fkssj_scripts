"""基地七类基础原料水位采样与主动自动补采模块（`island.gather`）。

独立职责（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）：
1. 阶段 3（`StageSlot.GATHER`，`priority=10`）：只读 OCR 基地主界面 7 行基础原料水位条，结合阶段 2
   `gatherable_net_gaps` 按 `< 80%` 或存在净缺口触发拾荒 / 钓鱼 / 潜水子场景内置自动补采（全满仓零点击跳过；
   潜水氧气耗尽、满仓或达标立即安全撤回），同步更新 `CycleContext` 原料水位与自由/物理库存；
   退出子场景返回基地后强制执行 `SafetyRuntime.resolve_connectivity_and_hud` 门禁核验，失败时原样抛出
   `CircuitBreakerTrippedError` 穿透中止后续阶段。
2. 卡片投影（「资源」）：聚合顶栏战力/金币/钻石、海湾资源收集器结果、外海漂浮物短扫结果与 7 类基础原料仓进度网格。
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any, Literal

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    ModuleDescriptor,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    extract_free_working_stock,
    format_shanghai_hhmmss,
    ocr_roi,
    parse_duration_seconds,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
    sync_working_stock_to_context,
)
from backend.engine.pipeline_types import (
    BasicMaterialStatus,
    FloaterScanResult,
    GatherSceneRun,
    Stage3Result,
)
from backend.engine.recipe_dag import GATHERABLE_RAW_MATERIALS
from backend.engine.safety_runtime import CircuitBreakerTrippedError
from backend.vision.pipeline import blue_pixel_ratio
from backend.vision.ports import OcrLine

# 基准 894×1674 坐标系 ROI 与安全交互点
# GATHER_AUTO_BTN_PT y=1500 严格夹在 right_shop_and_packs_col (y2=1465) 与 resident_active_refresh (y1=1515) 之间
RAW_MATERIAL_BAR_ROI: tuple[int, int, int, int] = (40, 235, 340, 520)
GATHER_AUTO_BTN_ROI: tuple[int, int, int, int] = (740, 1475, 855, 1550)
GATHER_STATUS_ROI: tuple[int, int, int, int] = (120, 160, 740, 360)

GATHER_AUTO_BTN_PT: tuple[float, float] = (795.0, 1500.0)
GATHER_SUBSCENE_BACK_PT: tuple[float, float] = (75.0, 1525.0)
GATHER_ENTER_MODAL_BTN_PT: tuple[float, float] = (447.0, 1020.0)

GATHER_SCENE_SPECS: tuple[
    tuple[Literal["拾荒", "钓鱼", "潜水"], str, tuple[str, ...], tuple[float, float]],
    ...,
] = (
    ("拾荒", "salvage", ("木材", "塑料", "碎布"), (560.0, 1080.0)),
    ("钓鱼", "fishing", ("鱼",), (520.0, 1140.0)),
    ("潜水", "diving", ("废金属", "玻璃", "海藻"), (620.0, 1120.0)),
)

GATHER_WATERMARK_THRESHOLD = 0.80


def parse_basic_material_bar(
    lines: list[OcrLine],
    *,
    fallback_stock: Mapping[str, int] | None = None,
    gatherable_gaps: Mapping[str, int] | None = None,
) -> dict[str, BasicMaterialStatus]:
    """解析主界面 7 行基础原料水位 OCR（支持 `木材: 300/500`、`鱼 75%`、`木材 已满仓` 等格式）。"""
    stock_fb = fallback_stock or {}
    gaps = gatherable_gaps or {}
    parsed: dict[str, BasicMaterialStatus] = {}

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        for mat_name, scene in GATHERABLE_RAW_MATERIALS.items():
            if mat_name not in txt:
                continue
            is_full = ("已满仓" in txt) or ("满仓" in txt)
            owned: int | None = None
            cap: int | None = None
            ratio: float | None = None

            frac_m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
            if frac_m:
                owned = int(frac_m.group(1))
                cap = int(frac_m.group(2))
                if cap > 0:
                    ratio = min(1.0, owned / cap)
                    if owned >= cap:
                        is_full = True
            else:
                pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", txt)
                if pct_m:
                    ratio = max(0.0, min(1.0, float(pct_m.group(1)) / 100.0))
                    if ratio >= 1.0:
                        is_full = True

            if is_full and ratio is None:
                ratio = 1.0
            if owned is None and mat_name in stock_fb:
                owned = max(0, int(stock_fb[mat_name]))

            parsed[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned,
                cap=cap,
                ratio=ratio,
                is_full=is_full,
                gap_demand=max(0, int(gaps.get(mat_name, 0))),
            )

    for mat_name, scene in GATHERABLE_RAW_MATERIALS.items():
        if mat_name not in parsed:
            owned_fb = (
                max(0, int(stock_fb[mat_name])) if mat_name in stock_fb else None
            )
            parsed[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned_fb,
                cap=None,
                ratio=None,
                is_full=False,
                gap_demand=max(0, int(gaps.get(mat_name, 0))),
            )

    return parsed


def parse_gather_subscene_status(
    lines: list[OcrLine],
    materials: tuple[str, ...],
) -> tuple[dict[str, int], set[str], int | None]:
    """解析拾荒/钓鱼/潜水子场景顶部采集增量、单项满仓标记及潜水氧气剩余秒数。"""
    gained: dict[str, int] = {}
    full_materials: set[str] = set()
    oxygen_secs: int | None = None

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if "氧气" in txt:
            if "耗尽" in txt or "已空" in txt or "00:00:00" in txt:
                oxygen_secs = 0
            else:
                oxygen_secs = parse_duration_seconds(txt)

        for mat in materials:
            if mat not in txt:
                continue
            if "已满仓" in txt or "满仓" in txt:
                full_materials.add(mat)
            m = re.search(
                rf"{re.escape(mat)}\s*(?:[:：+xX×]|\s)\s*\+?(\d+)", txt
            )
            if m:
                gained[mat] = max(gained.get(mat, 0), int(m.group(1)))

    return gained, full_materials, oxygen_secs


class IslandGatherModule(BaseGameplayModule):
    """七类基础原料水位采样与拾荒/钓鱼/潜水内置自动补采模块（`island.gather` -> 「资源」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.gather",
        target_card="资源",
        domain="island",
        stage_slots=(StageSlot.GATHER,),
        priority=10,
    )

    def __init__(
        self,
        *,
        watermark_threshold: float = GATHER_WATERMARK_THRESHOLD,
        max_polls_per_scene: int = 8,
        poll_interval_s: float = 1.0,
        exit_settle_s: float = 1.3,
    ) -> None:
        self.watermark_threshold = float(watermark_threshold)
        self.max_polls_per_scene = max(1, int(max_polls_per_scene))
        self.poll_interval_s = max(0.0, float(poll_interval_s))
        self.exit_settle_s = max(0.0, float(exit_settle_s))

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage != StageSlot.GATHER:
            return None

        raise_if_interrupted(ctx)
        raw_gather_cfg = ctx.desired_config.get("gather")
        gather_cfg = raw_gather_cfg if isinstance(raw_gather_cfg, Mapping) else None

        working_stock = extract_free_working_stock(ctx)
        physical_fallback = dict(ctx.stock)
        for k, v in working_stock.items():
            physical_fallback.setdefault(
                k, v + max(0, int(ctx.reserved_inventory.get(k, 0)))
            )

        hud_frame = capture_frame(ctx)
        bar_lines = ocr_roi(
            ctx, hud_frame, RAW_MATERIAL_BAR_ROI, roi_name="basic_materials_bar"
        )
        statuses = parse_basic_material_bar(
            bar_lines,
            fallback_stock=physical_fallback,
            gatherable_gaps=ctx.gatherable_net_gaps,
        )
        for mat_name, st in statuses.items():
            if st.owned is not None:
                rsv = max(0, int(ctx.reserved_inventory.get(mat_name, 0)))
                working_stock[mat_name] = max(0, int(st.owned) - rsv)

        all_full = bool(statuses) and all(st.is_full for st in statuses.values())
        if all_full:
            skipped_runs = tuple(
                GatherSceneRun(
                    scene=scene,
                    config_key=cfg_key,
                    materials=mats,
                    triggered=False,
                    entered=False,
                    skipped_reason="warehouse_full",
                )
                for scene, cfg_key, mats, _entry_pt in GATHER_SCENE_SPECS
            )
            sync_working_stock_to_context(ctx, working_stock)
            ctx.material_statuses = statuses
            ctx.gather_scene_runs = skipped_runs
            ctx.gather_scenes_entered = ()
            ctx.gained_materials = {}
            ctx.all_raw_full = True
            ctx.set_module_output(
                self.descriptor.module_id,
                Stage3Result(
                    material_statuses=statuses,
                    scene_runs=skipped_runs,
                    scenes_entered=(),
                    gained_materials={},
                    updated_stock=dict(working_stock),
                    all_full_skipped=True,
                ),
            )
            return None

        scene_runs: list[GatherSceneRun] = []
        scenes_entered: list[str] = []
        total_gained: dict[str, int] = {}

        for scene, cfg_key, mats, entry_pt in GATHER_SCENE_SPECS:
            raise_if_interrupted(ctx)
            scene_enabled = (
                True if gather_cfg is None else bool(gather_cfg.get(cfg_key, False))
            )
            mat_statuses = [statuses[m] for m in mats]

            if all(st.is_full for st in mat_statuses):
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=False,
                        entered=False,
                        skipped_reason="warehouse_full",
                    )
                )
                continue

            needs_gather = any(
                (not st.is_full)
                and (
                    (st.ratio is not None and st.ratio < self.watermark_threshold)
                    or st.gap_demand > 0
                )
                for st in mat_statuses
            )
            if not needs_gather:
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=False,
                        entered=False,
                        skipped_reason="above_threshold_and_no_gap",
                    )
                )
                continue

            if not scene_enabled:
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=True,
                        entered=False,
                        skipped_reason="switch_disabled",
                    )
                )
                continue

            safe_click(
                ctx,
                entry_pt[0],
                entry_pt[1],
                label=f"stage3:open_facility:{cfg_key}",
                safe_radius_px=6.0,
            )
            safe_click(
                ctx,
                GATHER_ENTER_MODAL_BTN_PT[0],
                GATHER_ENTER_MODAL_BTN_PT[1],
                label=f"stage3:enter_scene:{cfg_key}",
                safe_radius_px=6.0,
            )
            init_frame = capture_frame(ctx)
            auto_lines = ocr_roi(
                ctx, init_frame, GATHER_AUTO_BTN_ROI, roi_name="gather_auto_btn"
            )
            auto_text = "".join(line.text for line in auto_lines)
            auto_already_on = ("已开启" in auto_text) or (
                blue_pixel_ratio(
                    init_frame.frame_bgr[
                        GATHER_AUTO_BTN_ROI[1] : GATHER_AUTO_BTN_ROI[3],
                        GATHER_AUTO_BTN_ROI[0] : GATHER_AUTO_BTN_ROI[2],
                    ]
                )
                > 0.25
            )
            auto_enabled = auto_already_on
            if not auto_already_on:
                safe_click(
                    ctx,
                    GATHER_AUTO_BTN_PT[0],
                    GATHER_AUTO_BTN_PT[1],
                    label=f"stage3:enable_auto:{cfg_key}",
                    safe_radius_px=6.0,
                )
                auto_enabled = True

            scene_gained: dict[str, int] = {}
            scene_full_mats: set[str] = {
                st.material for st in mat_statuses if st.is_full
            }
            stop_reason = "max_polls_reached"
            polls_executed = 0

            for _poll in range(self.max_polls_per_scene):
                sleep_interruptible(ctx, self.poll_interval_s)
                poll_frame = capture_frame(ctx)
                polls_executed += 1
                status_lines = ocr_roi(
                    ctx,
                    poll_frame,
                    GATHER_STATUS_ROI,
                    roi_name=f"gather_{cfg_key}_status",
                )
                poll_gained, poll_full, oxygen_secs = parse_gather_subscene_status(
                    status_lines, mats
                )
                for m_name, qty in poll_gained.items():
                    scene_gained[m_name] = max(scene_gained.get(m_name, 0), qty)
                scene_full_mats.update(poll_full)

                if scene == "潜水" and oxygen_secs is not None and oxygen_secs <= 0:
                    stop_reason = "oxygen_depleted"
                    break

                all_scene_full = True
                all_targets_met = True
                for st in mat_statuses:
                    gained_m = scene_gained.get(st.material, 0)
                    rsv_m = max(0, int(ctx.reserved_inventory.get(st.material, 0)))
                    base_owned = (
                        st.owned
                        if st.owned is not None
                        else working_stock.get(st.material, 0) + rsv_m
                    )
                    projected = base_owned + gained_m
                    is_mat_full = (st.material in scene_full_mats) or (
                        st.cap is not None and st.cap > 0 and projected >= st.cap
                    )
                    if is_mat_full:
                        scene_full_mats.add(st.material)
                    else:
                        all_scene_full = False

                    watermark_ok = True
                    if st.cap is not None and st.cap > 0:
                        watermark_ok = (projected / st.cap) >= self.watermark_threshold
                    gap_ok = gained_m >= st.gap_demand if st.gap_demand > 0 else True
                    if not (is_mat_full or (watermark_ok and gap_ok)):
                        all_targets_met = False

                if all_scene_full:
                    stop_reason = "full"
                    break
                if all_targets_met:
                    stop_reason = "target_met"
                    break

            safe_click(
                ctx,
                GATHER_SUBSCENE_BACK_PT[0],
                GATHER_SUBSCENE_BACK_PT[1],
                label=f"stage3:exit_scene:{cfg_key}",
                safe_radius_px=6.0,
                settle_s=self.exit_settle_s,
            )

            hud_ok = True
            breaker = None
            if ctx.verify_hud_on_gather_return and ctx.safety is not None:
                hud_ok, breaker = await ctx.safety.resolve_connectivity_and_hud(
                    desired_config=ctx.desired_config,
                    stage=f"stage3_return_{cfg_key}",
                )
            if not hud_ok:
                scenes_entered.append(scene)
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=True,
                        entered=True,
                        auto_enabled=auto_enabled,
                        stop_reason=stop_reason,
                        polls_executed=polls_executed,
                        gained=scene_gained,
                        hud_gate_passed_on_return=False,
                    )
                )
                sync_working_stock_to_context(ctx, working_stock)
                ctx.material_statuses = statuses
                ctx.gather_scene_runs = tuple(scene_runs)
                ctx.gather_scenes_entered = tuple(scenes_entered)
                ctx.gained_materials = total_gained
                ctx.set_module_output(
                    self.descriptor.module_id,
                    Stage3Result(
                        material_statuses=statuses,
                        scene_runs=tuple(scene_runs),
                        scenes_entered=tuple(scenes_entered),
                        gained_materials=total_gained,
                        updated_stock=dict(working_stock),
                        all_full_skipped=False,
                        hud_gate_passed=False,
                        circuit_breaker=breaker,
                    ),
                )
                raise CircuitBreakerTrippedError(
                    breaker,
                    "阶段 3 返基地干净 HUD 门禁触发安全熔断，立即中止阶段 4–6",
                )

            for st in mat_statuses:
                gained_m = scene_gained.get(st.material, 0)
                if gained_m > 0:
                    total_gained[st.material] = (
                        total_gained.get(st.material, 0) + gained_m
                    )
                rsv_m = max(0, int(ctx.reserved_inventory.get(st.material, 0)))
                base_owned = (
                    st.owned
                    if st.owned is not None
                    else working_stock.get(st.material, 0) + rsv_m
                )
                new_owned = base_owned + gained_m
                if st.cap is not None and st.cap > 0:
                    new_owned = min(st.cap, new_owned)
                    new_ratio = min(1.0, new_owned / st.cap)
                else:
                    new_ratio = (
                        1.0 if st.material in scene_full_mats else st.ratio
                    )
                working_stock[st.material] = max(0, new_owned - rsv_m)
                statuses[st.material] = BasicMaterialStatus(
                    material=st.material,
                    scene=st.scene,
                    owned=new_owned,
                    cap=st.cap,
                    ratio=new_ratio,
                    is_full=(st.material in scene_full_mats)
                    or (
                        st.cap is not None
                        and st.cap > 0
                        and new_owned >= st.cap
                    ),
                    gap_demand=max(0, st.gap_demand - gained_m),
                )

            scenes_entered.append(scene)
            scene_runs.append(
                GatherSceneRun(
                    scene=scene,
                    config_key=cfg_key,
                    materials=mats,
                    triggered=True,
                    entered=True,
                    auto_enabled=auto_enabled,
                    stop_reason=stop_reason,
                    polls_executed=polls_executed,
                    gained=scene_gained,
                    hud_gate_passed_on_return=hud_ok,
                )
            )

        sync_working_stock_to_context(ctx, working_stock)
        ctx.material_statuses = statuses
        ctx.gather_scene_runs = tuple(scene_runs)
        ctx.gather_scenes_entered = tuple(scenes_entered)
        ctx.gained_materials = total_gained
        ctx.all_raw_full = bool(statuses) and all(
            st.is_full for st in statuses.values()
        )
        ctx.set_module_output(
            self.descriptor.module_id,
            Stage3Result(
                material_statuses=statuses,
                scene_runs=tuple(scene_runs),
                scenes_entered=tuple(scenes_entered),
                gained_materials=total_gained,
                updated_stock=dict(working_stock),
                all_full_skipped=False,
            ),
        )

        if not scenes_entered:
            return None

        gained_desc = (
            "、".join(f"{k}+{v}" for k, v in total_gained.items() if v > 0)
            or "已按自动模式完成补采"
        )
        return StageModuleOutcome(
            event=StageEventContribution(
                module="资源",
                status="success",
                title=f"阶段 3 基础原料补采完成（{'、'.join(scenes_entered)}）",
                desc=f"补采成果：{gained_desc}",
                meta={
                    "scenesEntered": list(scenes_entered),
                    "gained": dict(total_gained),
                },
                priority=10,
            ),
            busy_work=True,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        projection = ctx.projection
        tb = ctx.top_bar
        collector = ctx.collector

        floater = ctx.floater_result
        if floater is None:
            candidate = ctx.get_module_output("island.floater")
            if isinstance(candidate, FloaterScanResult):
                floater = candidate

        raw_s3 = ctx.get_module_output(self.descriptor.module_id)
        s3 = raw_s3 if isinstance(raw_s3, Stage3Result) else None

        collector_label = "待巡检"
        if collector is not None:
            if collector.claimed:
                collector_label = "已收取"
            elif collector.degraded:
                collector_label = "局部降级"
            else:
                collector_label = "无待收气泡"

        floater_label = "待短扫"
        if floater is not None:
            if floater.scanned:
                floater_label = f"已打捞 {floater.floaters_clicked} 个"
            elif floater.skipped_reason:
                floater_label = f"已跳过({floater.skipped_reason})"

        floater_module_active = (
            "island.floater" in ctx.registered_module_ids
            or "island.floater" in ctx.module_outputs
            or "island.floater" in ctx.executed_modules
            or "island.floater" in ctx.skipped_modules
        )

        header_stats: list[dict[str, Any]] = [
            {
                "label": "战力",
                "value": (tb.power_text if tb and tb.power_text else "--"),
                "color": "blue",
            },
            {
                "label": "金币",
                "value": (tb.gold_text if tb and tb.gold_text else "--"),
            },
            {
                "label": "钻石",
                "value": (tb.diamond_text if tb and tb.diamond_text else "--"),
                "color": "blue",
            },
            {"label": "收集器", "value": collector_label},
        ]
        if not floater_module_active:
            header_stats.append({"label": "漂浮物", "value": floater_label})

        grid_items: list[dict[str, Any]] = []
        for mat_name, st in ctx.material_statuses.items():
            item: dict[str, Any] = {
                "id": f"raw_{mat_name}",
                "label": f"{mat_name} ({st.scene})",
                "value": (
                    f"{st.owned}/{st.cap}"
                    if (st.owned is not None and st.cap is not None)
                    else ("已满仓" if st.is_full else "待采样")
                ),
            }
            if st.is_full:
                item["badge"] = "已满仓"
            elif st.gap_demand > 0:
                item["badge"] = f"缺口 {st.gap_demand}"
            if st.owned is not None and st.cap is not None and st.cap > 0:
                item["progress"] = {
                    "current": st.owned,
                    "total": st.cap,
                    "label": "原料仓",
                }
            grid_items.append(item)

        all_full_skipped = (
            s3.all_full_skipped
            if s3 is not None
            else (ctx.all_raw_full and not ctx.gather_scenes_entered)
        )
        if ctx.gather_scenes_entered:
            scenes_text = "、".join(ctx.gather_scenes_entered)
            gained_text = (
                "、".join(
                    f"{k}+{v}" for k, v in ctx.gained_materials.items() if v > 0
                )
                or "已执行自动采集"
            )
            latest_title = f"基础原料主动补采完成（{scenes_text}）"
            latest_desc = f"采集入库：{gained_text}"
            latest_status = "success"
        elif all_full_skipped:
            latest_title = "七类基础原料已满仓，跳过主动补采"
            latest_desc = f"资源收集器：{collector_label} · 外海漂浮物：{floater_label}"
            latest_status = "info"
        elif collector is not None:
            latest_title = f"海湾资源收集器状态：{collector_label}"
            latest_desc = "已同步一趟收货建账，等待阶段 3 原料水位采样"
            latest_status = "info"
        else:
            latest_title = "等待实机采集同步"
            latest_desc = "已接入基础原料主动补采、海湾资源收集器与外海漂浮物子模块"
            latest_status = "info"

        kv_list: list[dict[str, Any]] = [
            {"label": "库存上限基准", "value": str(projection.native_stock_cap)},
            {
                "label": "淡水优先补仓水位",
                "value": str(projection.factory.fresh_water.effective_stock),
            },
            {
                "label": "本轮主动补采场景",
                "value": (
                    "、".join(ctx.gather_scenes_entered)
                    if ctx.gather_scenes_entered
                    else "未触发"
                ),
            },
        ]
        if not floater_module_active:
            kv_list.append(
                {
                    "label": "外海漂浮物冷却",
                    "value": (
                        f"下次短扫 {format_shanghai_hhmmss(floater.next_due_at_ms)}"
                        if (floater and floater.next_due_at_ms)
                        else floater_label
                    ),
                }
            )

        return CardContribution(
            card_name="资源",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            kv_list=kv_list,
            grid={"columns": 3, "items": grid_items} if grid_items else None,
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
        )


__all__ = [
    "GATHER_AUTO_BTN_PT",
    "GATHER_AUTO_BTN_ROI",
    "GATHER_ENTER_MODAL_BTN_PT",
    "GATHER_SCENE_SPECS",
    "GATHER_STATUS_ROI",
    "GATHER_SUBSCENE_BACK_PT",
    "GATHER_WATERMARK_THRESHOLD",
    "IslandGatherModule",
    "RAW_MATERIAL_BAR_ROI",
    "parse_basic_material_bar",
    "parse_gather_subscene_status",
]
