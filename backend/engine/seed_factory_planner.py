"""选种厂三层产能分配纯领域规划器（ADR-0016 / 工单 #127）。

职责边界：
- 零截帧、零点击、零 capabilities 静态表依赖的确定性纯算账模块，供 `island.factory:produce`
  选种厂排产分支、单座选种厂直连原语（`backend.engine.modules.island._seed_factory`）与
  `#128` 农田独立单跑 100% 同源复用。
- 针对选种厂空闲队列槽（至多 `DEFAULT_SEED_FACTORY_QUEUE_CAPACITY = 6` 槽）生成有序排产清单：
    第一层（刚性请求）：外部消费请求经四层 DAG 拆解后急缺的**作物种子**，按最高消费来源顺位排序；
    第二层（农田喂田）：`idle_farm_crop_gaps` 中尚有未达标**农作物**待播、且手头可用**作物种子**
      不足以覆盖待播块数的品种，按**农作物**总存量（库存 + 在田生长）从低到高均衡补齐；
    第三层（全品类种子囤满）：其余已解锁**作物种子**按当前总存量（库存 + 在产）从低到高轮流补满
      至目标水位或游戏原生**库存上限**。
- 双态原种保护：选种厂移出 `disabledFactories` 时以 `min(keepStock, stockCap)` 全品类补满；
  留禁时严格保护**绿洲原种**，仅在开启缺种借用或逐种 `seedRestock` / `seedStock` 水位时按配置排产。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Collection, Literal, Mapping

from backend.engine.recipe_dag import (
    CANONICAL_SEED_ITEMS,
    CropNetGap,
    DEFAULT_NATIVE_STOCK_CAP,
)

if TYPE_CHECKING:
    from backend.engine.scheduling_projector import SchedulingProjection

DEFAULT_SEED_FACTORY_QUEUE_CAPACITY = 6

SeedFactoryTier = Literal["rigid", "farm_feed", "full_restock"]

_TIER_LABELS: dict[SeedFactoryTier, str] = {
    "rigid": "刚性请求",
    "farm_feed": "农田喂田",
    "full_restock": "全品类满仓",
}


def _strip_seed_suffix(seed: str) -> str:
    """将 `X种子` 归一为农作物名 `X`（13 种规范作物均不以「种子」结尾）。"""
    cleaned = str(seed or "").strip()
    if cleaned.endswith("种子") and len(cleaned) > 2:
        return cleaned[: -len("种子")]
    return cleaned


@dataclass(frozen=True)
class SeedFactoryPlanEntry:
    """单条选种厂三层排产候选。"""

    seed: str
    quantity: int
    tier: SeedFactoryTier
    reason: str = ""

    @property
    def tier_label(self) -> str:
        return _TIER_LABELS[self.tier]

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "quantity": self.quantity,
            "tier": self.tier,
            "tierLabel": self.tier_label,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SeedFactoryPlan:
    """选种厂三层排产完整有序计划。"""

    entries: tuple[SeedFactoryPlanEntry, ...] = ()
    mode: Literal["dual_track_protected", "regular_restock"] = "dual_track_protected"
    target_cap: int = DEFAULT_NATIVE_STOCK_CAP

    @property
    def total_quantity(self) -> int:
        return sum(e.quantity for e in self.entries)

    def quantities_by_seed(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for entry in self.entries:
            out[entry.seed] = out.get(entry.seed, 0) + entry.quantity
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "targetCap": self.target_cap,
            "totalQuantity": self.total_quantity,
            "entries": [e.to_dict() for e in self.entries],
        }


def plan_seed_factory_three_tier(
    projection: "SchedulingProjection",
    *,
    seed_inventory: Mapping[str, int] | None = None,
    seed_in_production: Mapping[str, int] | None = None,
    rigid_farm_seed_demands: Mapping[str, int] | None = None,
    rigid_factory_seed_gaps: Mapping[str, int] | None = None,
    idle_farm_crop_gaps: Mapping[str, CropNetGap] | None = None,
    crop_stock_total: Mapping[str, int] | None = None,
    unlocked_seeds: Collection[str] | None = None,
    stock_cap: int | None = None,
    item_best_source_rank: Mapping[str, int] | None = None,
    max_queue_slots: int = DEFAULT_SEED_FACTORY_QUEUE_CAPACITY,
) -> SeedFactoryPlan:
    """按三层优先级生成选种厂空闲队列槽（至多 `max_queue_slots` 槽）的有序排产清单。"""
    sf = projection.factory.seed_factory
    inv = {str(k).strip(): max(0, int(v)) for k, v in (seed_inventory or {}).items()}
    in_prod = {
        str(k).strip(): max(0, int(v)) for k, v in (seed_in_production or {}).items()
    }
    farm_demands = {
        str(k).strip(): max(0, int(v))
        for k, v in (rigid_farm_seed_demands or {}).items()
        if max(0, int(v)) > 0
    }
    factory_gaps = {
        str(k).strip(): max(0, int(v))
        for k, v in (rigid_factory_seed_gaps or {}).items()
        if max(0, int(v)) > 0
    }
    idle_gaps = {
        str(k).strip(): gap
        for k, gap in (idle_farm_crop_gaps or {}).items()
        if gap.plots_needed > 0 and str(gap.seed_item or "").strip()
    }
    crop_total = {
        str(k).strip(): max(0, int(v)) for k, v in (crop_stock_total or {}).items()
    }
    unlocked: tuple[str, ...] = tuple(
        str(s).strip()
        for s in (unlocked_seeds if unlocked_seeds is not None else CANONICAL_SEED_ITEMS)
        if str(s).strip()
    )
    unlocked_set = frozenset(unlocked)
    cap = max(1, int(stock_cap if stock_cap is not None else projection.native_stock_cap))
    max_slots = max(0, int(max_queue_slots))
    rank_lookup = {
        str(k).strip(): int(v) for k, v in (item_best_source_rank or {}).items()
    }

    planned: dict[str, int] = {}
    total_planned = 0
    entry_order: list[tuple[str, SeedFactoryTier]] = []
    entry_quantity: dict[tuple[str, SeedFactoryTier], int] = {}
    entry_reason: dict[tuple[str, SeedFactoryTier], str] = {}

    def _current_total(seed: str) -> int:
        return inv.get(seed, 0) + in_prod.get(seed, 0) + planned.get(seed, 0)

    def _slots_left() -> int:
        return max(0, max_slots - total_planned)

    def _add(seed: str, quantity: int, tier: SeedFactoryTier, reason: str) -> None:
        nonlocal total_planned
        if quantity <= 0:
            return
        quantity = min(quantity, _slots_left())
        if quantity <= 0:
            return
        key = (seed, tier)
        if key not in entry_quantity:
            entry_order.append(key)
            entry_reason[key] = reason
        entry_quantity[key] = entry_quantity.get(key, 0) + quantity
        planned[seed] = planned.get(seed, 0) + quantity
        total_planned += quantity

    # 缺种借用或常规补满开启时才允许把农田刚性缺口折算为选种厂排产需求（保护绿洲原种）
    seed_on_demand_enabled = (
        sf.farm_on_demand_seed_enabled or sf.regular_cap_restock_enabled
    )

    # 第一层（刚性请求）：外部消费请求刚性缺口种子，按最高消费来源顺位排序
    if seed_on_demand_enabled:
        rigid_seeds = set(farm_demands.keys()) | set(factory_gaps.keys())
        rigid_demand = {
            seed: max(farm_demands.get(seed, 0), factory_gaps.get(seed, 0))
            for seed in rigid_seeds
            if max(farm_demands.get(seed, 0), factory_gaps.get(seed, 0)) > 0
        }
        ordered_rigid = sorted(
            rigid_demand.keys(),
            key=lambda s: (
                rank_lookup.get(s, rank_lookup.get(_strip_seed_suffix(s), 999_999)),
                s,
            ),
        )
        for seed in ordered_rigid:
            if _slots_left() <= 0:
                break
            if seed not in unlocked_set:
                continue
            cur = _current_total(seed)
            if cur >= cap:
                continue
            need = min(rigid_demand[seed], cap - cur, _slots_left())
            if need > 0:
                _add(seed, need, "rigid", "外部消费请求刚性缺口种子")

    # 第二层（农田喂田）：空闲水位/满仓缺口中缺种待播的品种，按农作物总存量从低到高均衡补齐
    if seed_on_demand_enabled and idle_gaps and _slots_left() > 0:
        candidates = sorted(
            (
                gap
                for gap in idle_gaps.values()
                if gap.seed_item in unlocked_set
            ),
            key=lambda gap: (crop_total.get(gap.crop, 0), gap.crop),
        )
        # 均衡补齐：按农作物总存量从低到高轮流为每个缺种品种入队 1 颗，直至覆盖待播块数或空槽耗尽
        while _slots_left() > 0:
            made_progress = False
            for gap in candidates:
                if _slots_left() <= 0:
                    break
                seed = gap.seed_item
                cur = _current_total(seed)
                if cur >= cap:
                    continue
                available = inv.get(seed, 0) + in_prod.get(seed, 0) + planned.get(
                    seed, 0
                )
                if available >= gap.plots_needed:
                    continue
                _add(seed, 1, "farm_feed", "农田喂田缺种补齐")
                made_progress = True
            if not made_progress:
                break

    # 第三层（全品类种子囤满）：其余已解锁种子按总存量从低到高轮流补满至目标水位/库存上限
    if _slots_left() > 0:
        seed_target_map = sf.seed_stock_target_map

        def _tier3_target(seed: str) -> int:
            if sf.mode == "regular_restock":
                if not sf.regular_cap_restock_enabled:
                    return 0
                configured_keep = max(
                    sf.effective_regular_keep_stock,
                    int(projection.factory.configured_keep_stock),
                )
                return min(max(0, configured_keep), cap)
            target = 0
            if sf.per_seed_restock_enabled:
                target = max(target, min(seed_target_map.get(seed, 0), cap))
            if sf.farm_on_demand_seed_enabled and seed in farm_demands:
                target = max(
                    target,
                    min(cap, max(0, farm_demands.get(seed, 0)) + sf.seed_stock_min),
                )
            return target

        fill_candidates = sorted(
            (
                seed
                for seed in unlocked
                if _tier3_target(seed) > 0 and _current_total(seed) < _tier3_target(seed)
            ),
            key=lambda seed: (
                inv.get(seed, 0) + in_prod.get(seed, 0),
                CANONICAL_SEED_ITEMS.index(seed) if seed in CANONICAL_SEED_ITEMS else 999,
            ),
        )
        while _slots_left() > 0:
            made_progress = False
            for seed in fill_candidates:
                if _slots_left() <= 0:
                    break
                cur = _current_total(seed)
                target = _tier3_target(seed)
                if cur >= target or cur >= cap:
                    continue
                _add(seed, 1, "full_restock", "全品类种子均衡囤满")
                made_progress = True
            if not made_progress:
                break

    entries = tuple(
        SeedFactoryPlanEntry(
            seed=seed,
            quantity=entry_quantity[key],
            tier=tier,
            reason=entry_reason[key],
        )
        for key in entry_order
        for seed, tier in (key,)
    )
    return SeedFactoryPlan(
        entries=entries,
        mode=sf.mode,
        target_cap=cap,
    )


__all__ = [
    "DEFAULT_SEED_FACTORY_QUEUE_CAPACITY",
    "SeedFactoryPlan",
    "SeedFactoryPlanEntry",
    "SeedFactoryTier",
    "plan_seed_factory_three_tier",
]
