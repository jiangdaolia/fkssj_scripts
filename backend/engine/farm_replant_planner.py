"""农田三模式精准混种与同种 Z 字全扫纯领域规划器（ADR-0017 / 工单 #128）。

职责边界：
- 零截帧、零点击、零平台端口依赖的确定性纯算账模块，供 `island.farm:replant`
  与离线单元测试同源复用；
- 统一三模式（`demand` / `custom` / `automatic`）补种规划：
  1. 全部三模式一律先播刚性外部消费请求缺口（`farm_crop_gaps`，按最高消费来源顺位排序）；
  2. 剩余空地按模式规则分配：
     - `demand`：仅播刚性外部请求，无请求绝不囤货；
     - `custom`：按 `cropSettings` 顺序与目标水位补种（水位留空或达到动态上限按动态满仓上限计）；
     - `automatic`：将全部已解锁未满仓**农作物**按当前存量（库存 + 本地台账在田生长块数 × 5）
       由低到高均衡种至动态满仓上限；
- 双判满仓停种 + 在田生长抵扣：
  任意模式下，单品满足「库存 + 本地台账在田生长块数 × 5 ≥ 动态满仓上限（选种厂实测种子上限 × 5）」
  或「`crop_full_flags[crop]` 左上角红条满仓」任一条件即立即停种该品种（冷启动无台账保守按 0 计）；
- 部分缺种容错：单品缺种时登记 `missing_seeds` 供选种厂补产，并继续把剩余空地分配给手头已有种子的未满仓品种；
- 执行策略自动切换：
  - 当全部剩余空地（`>= 2` 块）恰好都要播同一种作物且待播块数覆盖全部剩余空地时，切换至 `single_crop_z_sweep`；
  - 否则（多品种混种、少量补差或仅剩 1 块空地）走 `mixed_per_plot` 逐块精准拖拽。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    CropNetGap,
    DEFAULT_CROP_YIELD_PER_PLOT,
    DEFAULT_NATIVE_STOCK_CAP,
    strip_seed_suffix,
)

if TYPE_CHECKING:
    from backend.engine.scheduling_projector import SchedulingProjection

ReplantStrategy = Literal["none", "mixed_per_plot", "single_crop_z_sweep"]


def compute_dynamic_crop_caps(
    seed_stock_cap: int | None,
    *,
    yield_per_plot: int = DEFAULT_CROP_YIELD_PER_PLOT,
    default_seed_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
    crops: Sequence[str] = CANONICAL_CROP_ORDER,
) -> dict[str, int]:
    """按「选种厂实时读取的种子库存上限 × 单块产出」推导各品种农作物动态满仓上限。

    `seed_stock_cap` 缺省（None / 非正）时保守回退至 `default_seed_stock_cap × yield_per_plot`
    （当前 50 × 5 = 250），随建筑升级动态跟随。
    """
    live_cap = int(seed_stock_cap) if seed_stock_cap is not None else 0
    base_cap = max(1, live_cap) if live_cap > 0 else max(1, int(default_seed_stock_cap))
    per_plot = max(1, int(yield_per_plot))
    return {str(crop): base_cap * per_plot for crop in crops}


def judge_crop_full(
    crop_name: str,
    *,
    crop_owned: int,
    red_bar_full: bool | Mapping[str, bool] | None = None,
    crop_cap: int | None = None,
    seed_stock_cap: int | None = None,
    yield_per_plot: int = DEFAULT_CROP_YIELD_PER_PLOT,
    default_seed_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
) -> bool:
    """双判满仓信号：红条命中 或 库存量 >= 动态上限，任一命中即判定该作物已满仓。

    `red_bar_full` 可为该作物布尔判定，也可为 `detect_topleft_crop_bar_full_crops` 的输出映射；
    `crop_cap` 优先于按 `seed_stock_cap` 动态推导；两者均缺省时回退 `50 × yield_per_plot`。
    """
    if isinstance(red_bar_full, Mapping):
        if bool(red_bar_full.get(crop_name, False)):
            return True
    elif bool(red_bar_full):
        return True

    effective_cap: int
    if crop_cap is not None:
        effective_cap = max(1, int(crop_cap))
    else:
        caps = compute_dynamic_crop_caps(
            seed_stock_cap,
            yield_per_plot=yield_per_plot,
            default_seed_stock_cap=default_seed_stock_cap,
            crops=(crop_name,),
        )
        effective_cap = caps[crop_name]
    return max(0, int(crop_owned)) >= effective_cap


@dataclass(frozen=True)
class FarmReplantPlan:
    """农田单轮补种确定性规划结果。"""

    plant_mode: str
    available_empty_plots: int
    dynamic_crop_cap: int
    strategy: ReplantStrategy = "none"
    plant_sequence: tuple[tuple[str, str], ...] = ()
    missing_seeds: dict[str, int] = field(default_factory=dict)
    rigid_missing_seeds: dict[str, int] = field(default_factory=dict)
    idle_missing_seeds: dict[str, int] = field(default_factory=dict)
    full_crops: tuple[str, ...] = ()
    all_targets_full: bool = False

    @property
    def planned_by_crop(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for crop_name, _ in self.plant_sequence:
            counts[crop_name] = counts.get(crop_name, 0) + 1
        return counts


def plan_farm_replant(
    projection: "SchedulingProjection",
    *,
    available_empty_plots: int,
    crop_stock: Mapping[str, int] | None = None,
    raw_crop_stock: Mapping[str, int] | None = None,
    seed_stock: Mapping[str, int] | None = None,
    growing_yield_by_crop: Mapping[str, int] | None = None,
    rigid_farm_crop_gaps: Mapping[str, CropNetGap] | None = None,
    item_best_source_rank: Mapping[str, int] | None = None,
    crop_full_flags: Mapping[str, bool] | None = None,
    seed_stock_cap: int | None = None,
    unlocked_seeds: Collection[str] | None = None,
) -> FarmReplantPlan:
    """生成农田三模式补种计划、缺种清单与精准混种/同种 Z 字全扫执行策略。"""
    farm_cfg = projection.farm
    avail_empty = max(0, int(available_empty_plots))
    yield_per_plot = max(
        1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
    )
    caps_map = compute_dynamic_crop_caps(
        seed_stock_cap,
        yield_per_plot=yield_per_plot,
        default_seed_stock_cap=max(
            1, int(projection.native_stock_cap or DEFAULT_NATIVE_STOCK_CAP)
        ),
    )
    dynamic_cap = next(iter(caps_map.values()), DEFAULT_NATIVE_STOCK_CAP * yield_per_plot)

    free_crops = {
        str(k).strip(): max(0, int(v)) for k, v in (crop_stock or {}).items() if str(k).strip()
    }
    physical_crops = (
        {
            str(k).strip(): max(0, int(v))
            for k, v in raw_crop_stock.items()
            if str(k).strip()
        }
        if raw_crop_stock is not None
        else dict(free_crops)
    )
    temp_seeds = {
        str(k).strip(): max(0, int(v)) for k, v in (seed_stock or {}).items() if str(k).strip()
    }
    growing_yield = {
        str(k).strip(): max(0, int(v))
        for k, v in (growing_yield_by_crop or {}).items()
        if str(k).strip()
    }
    red_flags = {
        str(k).strip(): bool(v)
        for k, v in (crop_full_flags or {}).items()
        if str(k).strip()
    }
    rank_lookup = {
        str(k).strip(): int(v)
        for k, v in (item_best_source_rank or {}).items()
        if str(k).strip()
    }
    rigid_gaps = {
        str(k).strip(): gap
        for k, gap in (rigid_farm_crop_gaps or {}).items()
        if str(k).strip() and gap.plots_needed > 0
    }

    priority_order: list[str] = [t.item_id for t in farm_cfg.crop_targets]
    for crop_name in CANONICAL_CROP_ORDER:
        if crop_name not in priority_order:
            priority_order.append(crop_name)

    planned_yield: dict[str, int] = {}
    full_crops_seen: list[str] = []

    def _record_full(crop_name: str) -> None:
        if crop_name not in full_crops_seen:
            full_crops_seen.append(crop_name)

    def _physical_total(crop_name: str) -> int:
        return (
            physical_crops.get(crop_name, 0)
            + growing_yield.get(crop_name, 0)
            + planned_yield.get(crop_name, 0)
        )

    def _effective_total(crop_name: str) -> int:
        return (
            free_crops.get(crop_name, 0)
            + growing_yield.get(crop_name, 0)
            + planned_yield.get(crop_name, 0)
        )

    def _is_full(crop_name: str) -> bool:
        cap = caps_map.get(crop_name, dynamic_cap)
        full = judge_crop_full(
            crop_name,
            crop_owned=_physical_total(crop_name),
            red_bar_full=red_flags,
            crop_cap=cap,
        )
        if full:
            _record_full(crop_name)
        return full

    def _plots_until_full(crop_name: str) -> int:
        if _is_full(crop_name):
            return 0
        cap = caps_map.get(crop_name, dynamic_cap)
        headroom = max(0, cap - _physical_total(crop_name))
        if headroom <= 0:
            _record_full(crop_name)
            return 0
        return max(1, math.ceil(headroom / yield_per_plot))

    # 预先采集已命中的满仓品种供卡片与诊断展示
    for c_name in priority_order:
        _is_full(c_name)

    if avail_empty <= 0:
        return FarmReplantPlan(
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=0,
            dynamic_crop_cap=dynamic_cap,
            strategy="none",
            plant_sequence=(),
            missing_seeds={},
            full_crops=tuple(full_crops_seen),
            all_targets_full=False,
        )

    plant_sequence: list[tuple[str, str]] = []
    missing_seeds: dict[str, int] = {}
    rigid_missing_seeds: dict[str, int] = {}
    idle_missing_seeds: dict[str, int] = {}
    remaining_empty = avail_empty

    def _record_missing_seed(seed_item: str, qty: int, *, is_rigid: bool) -> None:
        if qty <= 0:
            return
        missing_seeds[seed_item] = missing_seeds.get(seed_item, 0) + qty
        bucket = rigid_missing_seeds if is_rigid else idle_missing_seeds
        bucket[seed_item] = bucket.get(seed_item, 0) + qty

    def _allocate_crop_plots(
        crop_name: str,
        seed_item: str,
        desired_plots: int,
        *,
        is_rigid: bool,
    ) -> int:
        nonlocal remaining_empty
        if desired_plots <= 0 or remaining_empty <= 0:
            return 0
        max_before_full = _plots_until_full(crop_name)
        bounded_desired = min(desired_plots, max_before_full, remaining_empty)
        if bounded_desired <= 0:
            return 0
        have_seeds = max(0, temp_seeds.get(seed_item, 0))
        can_plant = min(bounded_desired, have_seeds)
        planted_now = 0
        for _ in range(can_plant):
            if _is_full(crop_name):
                break
            plant_sequence.append((crop_name, seed_item))
            temp_seeds[seed_item] = max(0, temp_seeds.get(seed_item, 0) - 1)
            planned_yield[crop_name] = planned_yield.get(crop_name, 0) + yield_per_plot
            remaining_empty -= 1
            planted_now += 1
            _is_full(crop_name)
        # 仅统计因手头种子不足导致的真缺种（空地已被前序作物占满绝不误报）
        short_plots = max(0, bounded_desired - have_seeds)
        if short_plots > 0 and not _is_full(crop_name):
            _record_missing_seed(seed_item, short_plots, is_rigid=is_rigid)
        return planted_now

    # ------------------------------------------------------------------
    # Phase 1（三模式统一）：先播全部刚性外部消费请求缺口（按来源优先级排序）
    # ------------------------------------------------------------------
    if rigid_gaps:
        ordered_rigid = sorted(
            rigid_gaps.keys(),
            key=lambda c: (
                rank_lookup.get(c, 999_999),
                priority_order.index(c) if c in priority_order else 999,
                c,
            ),
        )
        for crop_name in ordered_rigid:
            gap = rigid_gaps[crop_name]
            seed_item = gap.seed_item or f"{crop_name}种子"
            _allocate_crop_plots(
                crop_name,
                seed_item,
                max(0, int(gap.plots_needed)),
                is_rigid=True,
            )

    # ------------------------------------------------------------------
    # Phase 2（剩余空地）：按三模式规则补种
    # ------------------------------------------------------------------
    all_targets_full = False

    if farm_cfg.plant_mode == "demand":
        if not rigid_gaps:
            all_targets_full = False
        elif all(_is_full(c) for c in rigid_gaps):
            all_targets_full = True

    elif farm_cfg.plant_mode == "custom":
        unlocked_crop_filter: set[str] | None = (
            {strip_seed_suffix(s) for s in unlocked_seeds if str(s).strip()}
            if unlocked_seeds
            else None
        )
        effective_targets = [
            t
            for t in farm_cfg.active_crop_targets
            if unlocked_crop_filter is None or t.item_id in unlocked_crop_filter
        ]
        has_any_target = bool(effective_targets)
        any_target_unfull = False
        for target in effective_targets:
            crop_name = target.item_id
            seed_item = target.seed_item or f"{crop_name}种子"
            if _is_full(crop_name):
                continue
            cap = caps_map.get(crop_name, dynamic_cap)
            target_stock = target.resolve_target_stock(cap)
            cur_total = _effective_total(crop_name)
            gap_qty = max(0, target_stock - cur_total)
            if gap_qty <= 0:
                continue
            any_target_unfull = True
            plots_needed = math.ceil(gap_qty / yield_per_plot)
            _allocate_crop_plots(crop_name, seed_item, plots_needed, is_rigid=False)
        all_targets_full = has_any_target and not any_target_unfull and not plant_sequence

    else:  # automatic
        if unlocked_seeds:
            unlocked_crops_set = {
                strip_seed_suffix(s) for s in unlocked_seeds if str(s).strip()
            } | {
                c for c in priority_order if temp_seeds.get(f"{c}种子", 0) > 0
            }
            candidate_crops = [c for c in priority_order if c in unlocked_crops_set]
        else:
            known_crops = (
                set(free_crops.keys())
                | set(physical_crops.keys())
                | {strip_seed_suffix(s) for s, q in temp_seeds.items() if q > 0}
                | set(growing_yield.keys())
            )
            candidate_crops = (
                [c for c in priority_order if c in known_crops]
                if known_crops
                else list(priority_order)
            )

        # 均衡种至满仓：先用现有种子把剩余空地按总存量由低到高逐块分配，避开已满仓品种
        while remaining_empty > 0:
            seedable = [
                c
                for c in candidate_crops
                if (not _is_full(c)) and temp_seeds.get(f"{c}种子", 0) > 0
            ]
            if not seedable:
                break
            seedable.sort(
                key=lambda c: (_effective_total(c), priority_order.index(c))
            )
            chosen = seedable[0]
            seed_item = f"{chosen}种子"
            plant_sequence.append((chosen, seed_item))
            temp_seeds[seed_item] -= 1
            planned_yield[chosen] = planned_yield.get(chosen, 0) + yield_per_plot
            remaining_empty -= 1
            _is_full(chosen)

        # 统计仍未满仓但缺种的已解锁作物，供选种厂按第二层农田喂田顺位回填（绝不升格为刚性需求）
        unfull_after = [c for c in candidate_crops if not _is_full(c)]
        if remaining_empty > 0 and unfull_after:
            unfull_after.sort(
                key=lambda c: (_effective_total(c), priority_order.index(c))
            )
            sim_rem = remaining_empty
            sim_yield: dict[str, int] = {}
            while sim_rem > 0:
                progressed = False
                unfull_after.sort(
                    key=lambda c: (
                        _effective_total(c) + sim_yield.get(c, 0),
                        priority_order.index(c),
                    )
                )
                for crop_name in unfull_after:
                    if sim_rem <= 0:
                        break
                    cap = caps_map.get(crop_name, dynamic_cap)
                    if judge_crop_full(
                        crop_name,
                        crop_owned=_physical_total(crop_name) + sim_yield.get(crop_name, 0),
                        red_bar_full=red_flags,
                        crop_cap=cap,
                    ):
                        continue
                    seed_item = f"{crop_name}种子"
                    if temp_seeds.get(seed_item, 0) > 0:
                        continue
                    _record_missing_seed(seed_item, 1, is_rigid=False)
                    sim_yield[crop_name] = sim_yield.get(crop_name, 0) + yield_per_plot
                    sim_rem -= 1
                    progressed = True
                if not progressed:
                    break

        all_targets_full = bool(candidate_crops) and not unfull_after and not plant_sequence

    distinct_crops = {c for c, _ in plant_sequence}
    if not plant_sequence:
        strategy: ReplantStrategy = "none"
    elif (
        len(distinct_crops) == 1
        and len(plant_sequence) == avail_empty
        and avail_empty >= 2
    ):
        strategy = "single_crop_z_sweep"
    else:
        strategy = "mixed_per_plot"

    return FarmReplantPlan(
        plant_mode=farm_cfg.plant_mode,
        available_empty_plots=avail_empty,
        dynamic_crop_cap=dynamic_cap,
        strategy=strategy,
        plant_sequence=tuple(plant_sequence),
        missing_seeds=missing_seeds,
        rigid_missing_seeds=rigid_missing_seeds,
        idle_missing_seeds=idle_missing_seeds,
        full_crops=tuple(full_crops_seen),
        all_targets_full=all_targets_full,
    )


__all__ = [
    "FarmReplantPlan",
    "ReplantStrategy",
    "compute_dynamic_crop_caps",
    "judge_crop_full",
    "plan_farm_replant",
]
