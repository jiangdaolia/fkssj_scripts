"""工厂进度账本校准判别、单件耗时计算与秒产/非秒产双传播（L1，依赖 `models` 与 `recipe_dag`）。"""

from __future__ import annotations

from typing import Collection, Mapping

from backend.engine.factory_progress_ledger.models import (
    AccountFactoryProgressState,
    FactoryDailyCalibration,
)
from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    normalize_factory_to_official,
)


def is_single_unlocked_item_building(
    building: str,
    *,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> bool:
    """判断生产建筑是否已明确实测为「仅解锁 1 个常驻制作产品」。

    仅当 `unlocked_items_by_building` 显式收录了该建筑（支持官方名与短名）且其下合法 `crafted`
    产品去重后恰为 1 个时返回 `True`；未知解锁状态或解锁 >= 2 个产品时返回 `False`。
    """
    norm_bldg = normalize_factory_to_official(str(building))
    if not norm_bldg or not unlocked_items_by_building:
        return False
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    matched_items: set[str] | None = None
    for raw_bldg, items in unlocked_items_by_building.items():
        if normalize_factory_to_official(str(raw_bldg)) != norm_bldg:
            continue
        if matched_items is None:
            matched_items = set()
        for raw_item in items:
            item_name = str(raw_item).strip()
            if not item_name:
                continue
            node = catalog.get(item_name)
            if (
                node is not None
                and node.category == "crafted"
                and normalize_factory_to_official(node.building_official) == norm_bldg
            ):
                matched_items.add(item_name)
    if matched_items is None or len(matched_items) != 1:
        return False
    only_item = next(iter(matched_items))
    only_node = catalog.get(only_item)
    if (
        only_node is not None
        and only_node.unlock_level is not None
        and int(only_node.unlock_level) > 1
    ):
        return False
    return True


def is_terminal_factory_building(
    building: str,
    *,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> bool:
    """判断生产建筑在当前已解锁配方 DAG 中是否为「无下游工厂」。"""
    norm_bldg = normalize_factory_to_official(str(building))
    if not norm_bldg or not unlocked_items_by_building:
        return False
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG

    unlocked_by_official: dict[str, set[str]] = {}
    for raw_bldg, items in unlocked_items_by_building.items():
        ob = normalize_factory_to_official(str(raw_bldg))
        if not ob:
            continue
        bucket = unlocked_by_official.setdefault(ob, set())
        for raw_item in items:
            item_name = str(raw_item).strip()
            if not item_name:
                continue
            node = catalog.get(item_name)
            if (
                node is not None
                and node.category == "crafted"
                and normalize_factory_to_official(node.building_official) == ob
            ):
                bucket.add(item_name)

    bldg_items = unlocked_by_official.get(norm_bldg)
    if not bldg_items:
        return False

    # 若配方表中该建筑存在 1 级产品，但解锁集未包含任何 1 级产品（局部漏扫子集），保守视为有下游。
    has_level1_in_catalog = any(
        node.category == "crafted"
        and normalize_factory_to_official(node.building_official) == norm_bldg
        and node.unlock_level == 1
        for node in catalog.values()
    )
    if has_level1_in_catalog and not any(
        catalog[it].unlock_level == 1 for it in bldg_items
    ):
        return False

    all_unlocked_crafted: set[str] = set()
    for items_set in unlocked_by_official.values():
        all_unlocked_crafted.update(items_set)

    for node in catalog.values():
        if not node.ingredients:
            continue
        if not any(ing in bldg_items for ing, qty in node.ingredients if qty > 0):
            continue
        if node.category == "crop":
            if not unlocked_by_official.get("选种厂") or all(
                ing in all_unlocked_crafted
                for ing, qty in node.ingredients
                if qty > 0
            ):
                return False
            continue
        if node.category == "crafted":
            dst_bldg = normalize_factory_to_official(node.building_official)
            dst_unlocked = unlocked_by_official.get(dst_bldg) if dst_bldg else None
            if not dst_unlocked:
                return False
            if node.item in dst_unlocked:
                return False
    return True


def compute_effective_item_duration_s(
    item: str,
    daily: FactoryDailyCalibration,
    *,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> float | None:
    observed = daily.observed_effective_durations_s.get(item)
    if observed is not None and observed >= 0:
        return float(observed)
    node = (recipes if recipes is not None else DEFAULT_RECIPE_CATALOG).get(item)
    base = (
        node.duration_seconds
        if node and node.duration_seconds is not None
        else daily.base_durations_s.get(item)
    )
    if base is None:
        return None
    return max(
        0.0,
        float(base) / (1 + max(0.0, daily.speed_bonus_ratio))
        - max(0.0, daily.fixed_reduction_secs),
    )


def resolve_base_duration_s(
    item: str,
    daily: FactoryDailyCalibration,
    recipes: Mapping[str, RecipeNode] | None,
) -> float | None:
    """解析单品的原始耗时（优先配方 `duration_seconds`，否则当日实测基线）。"""
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    node = catalog.get(item)
    if node is not None and node.duration_seconds is not None:
        return float(node.duration_seconds)
    value = daily.base_durations_s.get(item)
    return float(value) if value is not None else None


def _same_building_crafted_items(
    item: str,
    recipes: Mapping[str, RecipeNode] | None,
) -> tuple[str, ...]:
    """返回与 `item` 同属一座生产建筑的其余 crafted 物品（稳定排序）。"""
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    node = catalog.get(item)
    if node is None or node.category != "crafted" or not node.building_official:
        return ()
    building = node.building_official
    return tuple(
        sorted(
            other
            for other, other_node in catalog.items()
            if other != item
            and other_node.category == "crafted"
            and other_node.building_official == building
        )
    )


def mark_item_permanent_instant(
    state: AccountFactoryProgressState,
    item: str,
    *,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> tuple[str, ...]:
    """将 `item` 收录为永久秒产，并执行对称向上/向短递归传播（严格排除 `crop` 农作物）。"""
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    root_node = catalog.get(item)
    if root_node is not None and root_node.category == "crop":
        return ()

    before = set(state.permanent.permanent_instant_items)
    queue: list[str] = [item]
    visited: set[str] = {item}

    while queue:
        cur = queue.pop(0)
        cur_node = catalog.get(cur)
        if cur_node is not None and cur_node.category == "crop":
            continue
        state.permanent.permanent_instant_items.add(cur)
        state.daily.daily_non_instant_items.discard(cur)
        state.daily.observed_effective_durations_s[cur] = 0.0
        state.daily.duration_refreshed_day_by_item.pop(cur, None)

        base_cur = resolve_base_duration_s(cur, state.daily, catalog)
        if base_cur is not None:
            for other in _same_building_crafted_items(cur, catalog):
                if other in visited:
                    continue
                base_other = resolve_base_duration_s(other, state.daily, catalog)
                if base_other is None or base_other > base_cur:
                    continue
                visited.add(other)
                queue.append(other)

        if cur_node is not None and cur_node.category == "crafted":
            for ing_name, req_qty in cur_node.ingredients:
                if req_qty <= 0 or ing_name in visited:
                    continue
                ing_node = catalog.get(ing_name)
                if ing_node is None or ing_node.category != "crafted":
                    continue
                base_ing = resolve_base_duration_s(ing_name, state.daily, catalog)
                if (
                    base_cur is not None
                    and base_ing is not None
                    and base_ing > base_cur
                ):
                    continue
                visited.add(ing_name)
                queue.append(ing_name)

    return tuple(sorted(state.permanent.permanent_instant_items - before))


def demote_permanent_instant_item(
    state: AccountFactoryProgressState,
    item: str,
    *,
    observed_duration_s: float | None = None,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> None:
    """防呆降级：仅单点把误判秒产从永久秒产表移回当日非秒产表，绝不误伤其他品。"""
    _ = recipes
    state.permanent.permanent_instant_items.discard(item)
    state.daily.daily_non_instant_items.add(item)
    if observed_duration_s is not None and observed_duration_s > 0:
        state.daily.observed_effective_durations_s[item] = float(observed_duration_s)
    else:
        state.daily.observed_effective_durations_s.pop(item, None)


def mark_item_daily_non_instant(
    state: AccountFactoryProgressState,
    item: str,
    *,
    observed_duration_s: float | None = None,
    recipes: Mapping[str, RecipeNode] | None = None,
    mark_refreshed_today: bool = False,
) -> tuple[str, ...]:
    """将 `item` 标记为当日非秒产，并执行对称向下/向长递归传播（严格排除 `crop` 农作物）。"""
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    root_node = catalog.get(item)
    if root_node is not None and root_node.category == "crop":
        return ()

    before = set(state.daily.daily_non_instant_items)
    if observed_duration_s is not None and observed_duration_s > 0:
        state.daily.observed_effective_durations_s[item] = float(observed_duration_s)
    if mark_refreshed_today:
        state.daily.duration_refreshed_day_by_item[item] = state.daily.day_key

    downstream_crafted: dict[str, list[str]] = {}
    for cand_name, cand_node in catalog.items():
        if cand_node.category != "crafted":
            continue
        for ing_name, req_qty in cand_node.ingredients:
            if req_qty > 0:
                downstream_crafted.setdefault(ing_name, []).append(cand_name)

    queue: list[str] = [item]
    visited: set[str] = {item}

    while queue:
        cur = queue.pop(0)
        cur_node = catalog.get(cur)
        if cur_node is not None and cur_node.category == "crop":
            continue
        if cur != item and cur in state.permanent.permanent_instant_items:
            continue
        state.daily.daily_non_instant_items.add(cur)

        base_cur = resolve_base_duration_s(cur, state.daily, catalog)
        if base_cur is not None:
            for other in _same_building_crafted_items(cur, catalog):
                if other in visited or other in state.permanent.permanent_instant_items:
                    continue
                base_other = resolve_base_duration_s(other, state.daily, catalog)
                if base_other is None or base_other < base_cur:
                    continue
                visited.add(other)
                queue.append(other)

        if cur_node is None or cur_node.category == "crafted":
            for down_name in downstream_crafted.get(cur, ()):
                if (
                    down_name in visited
                    or down_name in state.permanent.permanent_instant_items
                ):
                    continue
                down_node = catalog.get(down_name)
                if down_node is None or down_node.category != "crafted":
                    continue
                visited.add(down_name)
                queue.append(down_name)

    return tuple(sorted(state.daily.daily_non_instant_items - before))


def needs_instant_probe(state: AccountFactoryProgressState, item: str) -> bool:
    """当且仅当该品既非已知永久秒产、也非当日已知非秒产时才需要 3.0s 探测。"""
    return (
        item not in state.permanent.permanent_instant_items
        and item not in state.daily.daily_non_instant_items
    )


def mark_item_slot1_duration_refreshed(
    state: AccountFactoryProgressState,
    item: str,
) -> None:
    """标记单品今日已在空厂第 1 槽完成实测耗时刷新（同一自然日内不再重复 5 秒探测）。"""
    clean = str(item or "").strip()
    if clean:
        state.daily.duration_refreshed_day_by_item[clean] = state.daily.day_key


def needs_daily_slot1_duration_refresh(
    state: AccountFactoryProgressState,
    item: str,
) -> bool:
    """判断单品在空厂第 1 槽排非秒产时是否需要 5 秒实测探测并刷新耗时/非秒产表。"""
    clean = str(item or "").strip()
    if not clean or clean in state.permanent.permanent_instant_items:
        return False
    obs = state.daily.observed_effective_durations_s.get(clean)
    if obs is None or float(obs) <= 0.0:
        return True
    return state.daily.duration_refreshed_day_by_item.get(clean) != state.daily.day_key


def _same_building_monotonic_instant(
    item: str,
    daily: FactoryDailyCalibration,
    permanent_instant_items: set[str],
    recipes: Mapping[str, RecipeNode] | None,
) -> bool | None:
    """同厂原始耗时单调推导：更长永久秒产 ⇒ 更短必秒产；更短当日非秒产 ⇒ 更长必非秒产。"""
    base_item = resolve_base_duration_s(item, daily, recipes)
    if base_item is None:
        return None
    for other in _same_building_crafted_items(item, recipes):
        base_other = resolve_base_duration_s(other, daily, recipes)
        if base_other is None:
            continue
        if other in permanent_instant_items and base_other >= base_item:
            return True
        if other in daily.daily_non_instant_items and base_other <= base_item:
            return False
    return None


def is_item_instant_under_daily(
    item: str,
    daily_or_state: FactoryDailyCalibration | AccountFactoryProgressState,
    *,
    permanent_instant_items=None,
    observed_instant_items=None,
    recipes=None,
    threshold_s: float = DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
) -> bool:
    if isinstance(daily_or_state, AccountFactoryProgressState):
        state = daily_or_state
        daily = state.daily
        permanent = set(state.permanent.permanent_instant_items)
    else:
        daily = daily_or_state
        permanent = set(permanent_instant_items or ())
    if item in permanent:
        return True
    if item in daily.daily_non_instant_items:
        return False
    monotonic = _same_building_monotonic_instant(item, daily, permanent, recipes)
    if monotonic is True:
        return True
    if monotonic is False:
        return False
    if observed_instant_items and item in observed_instant_items:
        return True
    duration = compute_effective_item_duration_s(item, daily, recipes=recipes)
    return duration is not None and duration <= threshold_s


__all__ = [
    "compute_effective_item_duration_s",
    "demote_permanent_instant_item",
    "is_item_instant_under_daily",
    "is_single_unlocked_item_building",
    "is_terminal_factory_building",
    "mark_item_daily_non_instant",
    "mark_item_permanent_instant",
    "mark_item_slot1_duration_refreshed",
    "needs_daily_slot1_duration_refresh",
    "needs_instant_probe",
    "resolve_base_duration_s",
]
