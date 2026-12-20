"""轻量会话内物理库存与观测存储 `SharedResourceLedger`（ADR-0027）。

职责严格收敛为纯被动的会话内物理观测状态：
- 维护实测物理库存 `stock`、在产/在田计数 `in_progress`、各生产建筑空槽 `free_slots_by_building`、
  选种厂动态种子上限 `seed_stock_cap`、实测生效秒产集合 `effective_instant_items`，以及满仓/库存上限标记；
- 通过 `bind_factory_progress_consumer` 在跨模块物理消耗（`record_stock_delta` / `apply_external_consumption` /
  `set_inventory_snapshot`）时同步扣减工厂进度账本动态层；
- 严禁持有调度器引用、模块需求表镜像、数字库存预留、四层 DAG 净缺口、跨模块优先级继承或阻塞重唤钩子。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG, RecipeNode


class SharedResourceLedger:
    """单角色会话内轻量物理库存 / 在产 / 空槽 / 种子上限 / 秒产观测存储（零跨模块需求联动）。"""

    def __init__(
        self,
        *,
        recipes: Mapping[str, RecipeNode] | None = None,
    ) -> None:
        self._recipes: Mapping[str, RecipeNode] = (
            DEFAULT_RECIPE_CATALOG if recipes is None else recipes
        )
        self._factory_progress_consumer: Callable[[Mapping[str, int]], None] | None = None

        self._stock: dict[str, int] = {}
        self._in_progress: dict[str, int] = {}
        self._free_slots_by_building: dict[str, int] = {}
        self._seed_stock_cap: int | None = None
        self._effective_instant_items: set[str] = set()
        self._raw_full_items: set[str] = set()
        self._stock_capped_items: set[str] = set()

    @property
    def stock(self) -> dict[str, int]:
        return dict(self._stock)

    @property
    def in_progress(self) -> dict[str, int]:
        return dict(self._in_progress)

    @property
    def free_slots_by_building(self) -> dict[str, int]:
        return dict(self._free_slots_by_building)

    @property
    def seed_stock_cap(self) -> int | None:
        return self._seed_stock_cap

    @property
    def effective_instant_items(self) -> frozenset[str]:
        return frozenset(self._effective_instant_items)

    @property
    def raw_full_items(self) -> frozenset[str]:
        return frozenset(self._raw_full_items)

    @property
    def stock_capped_items(self) -> frozenset[str]:
        return frozenset(self._stock_capped_items)

    def bind_factory_progress_consumer(
        self,
        consumer: Callable[[Mapping[str, int]], None] | None,
    ) -> None:
        """绑定工厂进度账本库存扣减同步回调（ADR-0016 跨模块物理消耗同步）。"""
        self._factory_progress_consumer = consumer

    def apply_external_consumption(self, consumed_items: Mapping[str, int]) -> None:
        """通知工厂进度账本同步扣减外部模块消费掉的物理库存。"""
        if self._factory_progress_consumer is None:
            return
        cleaned = {
            str(k).strip(): int(v)
            for k, v in consumed_items.items()
            if str(k).strip() and int(v) > 0
        }
        if not cleaned:
            return
        self._factory_progress_consumer(cleaned)

    def set_seed_stock_cap(self, seed_stock_cap: int | None) -> int | None:
        """记录选种厂实测动态种子库存上限。"""
        normalized = (
            max(1, int(seed_stock_cap))
            if (seed_stock_cap is not None and int(seed_stock_cap) > 0)
            else None
        )
        self._seed_stock_cap = normalized
        return self._seed_stock_cap

    def set_inventory_snapshot(
        self,
        *,
        stock: Mapping[str, int] | None = None,
        in_progress: Mapping[str, int] | None = None,
        free_slots_by_building: Mapping[str, int] | None = None,
        effective_instant_items: Iterable[str] | None = None,
        raw_full_items: Iterable[str] | None = None,
        stock_capped_items: Iterable[str] | None = None,
        seed_stock_cap: int | None = None,
        notify_factory_progress: bool = True,
    ) -> None:
        """覆写会话内物理库存、在产、空槽、秒产与满仓观测快照。"""
        if stock is not None:
            cleaned_stock = {
                str(k).strip(): max(0, int(v)) for k, v in stock.items() if str(k).strip()
            }
            consumed: dict[str, int] = {}
            for item, new_val in cleaned_stock.items():
                old_val = self._stock.get(item)
                if old_val is not None and new_val < old_val:
                    consumed[item] = old_val - new_val
            self._stock = cleaned_stock
            if notify_factory_progress:
                self.apply_external_consumption(consumed)
        if in_progress is not None:
            self._in_progress = {
                str(k).strip(): max(0, int(v)) for k, v in in_progress.items() if str(k).strip()
            }
        if free_slots_by_building is not None:
            self._free_slots_by_building = {
                str(k).strip(): max(0, int(v))
                for k, v in free_slots_by_building.items()
                if str(k).strip()
            }
        if effective_instant_items is not None:
            self._effective_instant_items = {
                str(x).strip() for x in effective_instant_items if str(x).strip()
            }
        if raw_full_items is not None:
            self._raw_full_items = {str(x).strip() for x in raw_full_items if str(x).strip()}
        if stock_capped_items is not None:
            self._stock_capped_items = {
                str(x).strip() for x in stock_capped_items if str(x).strip()
            }
        if seed_stock_cap is not None and int(seed_stock_cap) > 0:
            self._seed_stock_cap = max(1, int(seed_stock_cap))

    def is_raw_item_full(self, item: str) -> bool:
        return str(item or "").strip() in self._raw_full_items

    def is_stock_capped(self, item: str) -> bool:
        return str(item or "").strip() in self._stock_capped_items

    def observe_live_stock(self, item: str, owned_qty: int) -> bool:
        """实机界面 OCR 读到最新物理库存真值时覆写存储（零跨模块联动）。"""
        clean_item = str(item or "").strip()
        if not clean_item:
            return False
        new_val = max(0, int(owned_qty))
        prev_val = self._stock.get(clean_item)
        if prev_val == new_val:
            return False
        self._stock[clean_item] = new_val
        node = self._recipes.get(clean_item)
        if node is not None and node.stock_cap > 0 and new_val < node.stock_cap:
            self._stock_capped_items.discard(clean_item)
        if prev_val is not None and new_val < prev_val:
            self._raw_full_items.discard(clean_item)
        return True

    def record_stock_delta(
        self,
        deltas: Mapping[str, int],
        *,
        in_progress_deltas: Mapping[str, int] | None = None,
        free_slots_patch: Mapping[str, int] | None = None,
        notify_factory_progress: bool = True,
    ) -> None:
        """模块完成生产/种植/补采/交付后增量回写物理库存与在产（同步外部消耗至工厂进度账本）。"""
        consumed_items: dict[str, int] = {}
        for raw_item, raw_delta in deltas.items():
            item = str(raw_item or "").strip()
            if not item:
                continue
            delta = int(raw_delta)
            new_qty = max(0, self._stock.get(item, 0) + delta)
            self._stock[item] = new_qty
            if delta < 0:
                consumed_items[item] = consumed_items.get(item, 0) + (-delta)
                self._raw_full_items.discard(item)
                node = self._recipes.get(item)
                if node is not None and node.stock_cap > 0 and new_qty < node.stock_cap:
                    self._stock_capped_items.discard(item)
        if notify_factory_progress:
            self.apply_external_consumption(consumed_items)
        if in_progress_deltas:
            for raw_item, raw_delta in in_progress_deltas.items():
                item = str(raw_item or "").strip()
                if not item:
                    continue
                delta = int(raw_delta)
                new_ip = max(0, self._in_progress.get(item, 0) + delta)
                self._in_progress[item] = new_ip
        if free_slots_patch:
            for bldg, slots in free_slots_patch.items():
                clean_bldg = str(bldg or "").strip()
                if clean_bldg:
                    self._free_slots_by_building[clean_bldg] = max(0, int(slots))

    def mark_stock_capped(self, item: str, *, is_raw_full: bool = False) -> None:
        clean_item = str(item or "").strip()
        if not clean_item:
            return
        if is_raw_full:
            self._raw_full_items.add(clean_item)
        else:
            self._stock_capped_items.add(clean_item)


__all__ = [
    "SharedResourceLedger",
]
