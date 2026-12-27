"""纯领域工厂进度账本与按账号原子存储。"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Collection, Literal, Mapping, Sequence

from backend.engine.core.demand_table import (
    HigherPriorityForbiddenCache,
    OrderedDemandRow,
    compute_factory_deducted_demands,
)
from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    normalize_factory_to_official,
)


DEFAULT_FACTORY_CYCLE_MINUTES: int = 15
MIN_FACTORY_CYCLE_MINUTES: int = 5
MAX_FACTORY_CYCLE_MINUTES: int = 60
DEFAULT_MIN_BATCH_DURATION_S: float = float(DEFAULT_FACTORY_CYCLE_MINUTES * 60)
DEFAULT_ENTRY_EMPTY_THRESHOLD_S: float = 5.0
DEFAULT_MISSING_COUNTDOWN_FALLBACK_S: float = 300.0
DEFAULT_NON_INSTANT_REFRESH_DAYS: int = 7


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
    """判断生产建筑在当前已解锁配方 DAG 中是否为「无下游工厂」。

    判定规则：
    - 仅当 `unlocked_items_by_building` 非空且显式收录了目标建筑（支持官方名与短名），
      且该建筑下至少有 1 个合法已解锁 `crafted` 物品时才返回 `True` 候选；否则保守返回 `False`。
    - 遍历 `recipes` 中所有消耗目标建筑任意已解锁 `crafted` 物品的潜在下游配方：
      - 若下游为 `crop`（农田作物）：只要对应种子全部已解锁或选种厂未收录，即视为存在下游返回 `False`；
      - 若下游为 `crafted`：若下游建筑未显式收录于 `unlocked_items_by_building`（未知其解锁状态）
        或该下游物品已在其已解锁集合中，即视为存在下游返回 `False`。
    - 仅当全图无下游边，或全部潜在下游建筑均已显式收录且对应下游配方均未解锁时返回 `True`。
    """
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


FACTORY_MAX_VALID_COUNTDOWN_S: float = 12 * 3600.0
FACTORY_COUNTDOWN_RECIPE_TOLERANCE_S: float = 60.0
FACTORY_COUNTDOWN_MIN_RECIPE_CAP_S: float = 1800.0


def sanitize_factory_countdown_seconds(
    raw_s: float | int | None,
    *,
    recipe_duration_s: float | int | None = None,
    max_abs_s: float = FACTORY_MAX_VALID_COUNTDOWN_S,
) -> float | None:
    """过滤工厂第 1 槽倒计时 OCR 异常超大误读（超出 12h 绝对上限或配方合理上限时丢弃为 None）。"""
    if raw_s is None or isinstance(raw_s, bool):
        return None
    val = float(raw_s)
    if val < 0.0 or val > float(max_abs_s):
        return None
    if recipe_duration_s is not None and not isinstance(recipe_duration_s, bool):
        base_s = float(recipe_duration_s)
        if base_s > 0.0:
            recipe_cap = min(
                float(max_abs_s),
                max(
                    FACTORY_COUNTDOWN_MIN_RECIPE_CAP_S,
                    base_s * 1.25 + FACTORY_COUNTDOWN_RECIPE_TOLERANCE_S,
                ),
            )
            if val > recipe_cap:
                return None
    return val


def clamp_factory_cycle_minutes(
    raw: Any,
    *,
    default: int = DEFAULT_FACTORY_CYCLE_MINUTES,
) -> int:
    """将工厂循环周期（分钟）安全解析并钳位至 `[5, 60]`，非法值回退默认 15 分钟。"""
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError):
        return default
    return max(MIN_FACTORY_CYCLE_MINUTES, min(MAX_FACTORY_CYCLE_MINUTES, val))


EntryQueueStatus = Literal["empty", "non_empty", "fallback_probe_5s"]


class _UnsetType:
    """区分可选参数未传入与显式传入 `None` 的哨兵类型。"""


_UNSET = _UnsetType()


@dataclass
class FactoryPermanentCalibration:
    """永久秒产表（层 1）：按 `account_id` 永久落盘，跨日 `00:00` 与人工退让均不清零。"""

    permanent_instant_items: set[str] = field(default_factory=set)


@dataclass
class FactoryDailyCalibration:
    day_key: str
    fixed_reduction_secs: float = 0.0
    speed_bonus_ratio: float = 0.0
    reduction_calibrated: bool = False
    base_durations_s: dict[str, float] = field(default_factory=dict)
    observed_effective_durations_s: dict[str, float] = field(default_factory=dict)
    unlocked_items_by_building: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # 非秒产表（默认每 7 天自动刷新一次，且支持主动手动刷新；人工退让与 7 天内跨日完整保留）
    daily_non_instant_items: set[str] = field(default_factory=set)
    # 非秒产与实测耗时校准锚点日（YYYY-MM-DD）；缺失或为空时默认回填为 day_key
    non_instant_calibrated_day_key: str = ""
    # 每日空厂第 1 槽非秒产耗时实测刷新记录（item -> YYYY-MM-DD）；
    # 仅记录被实际探测过的单品，跨自然日自动清空，保证每品每天最多实测刷新一次。
    duration_refreshed_day_by_item: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        anchor = str(self.non_instant_calibrated_day_key or "").strip()
        self.non_instant_calibrated_day_key = anchor if anchor else self.day_key


@dataclass
class BuildingQueueState:
    official_name: str
    queue_slots: tuple[str, ...]
    slot1_remaining_s: float | None = None
    recorded_at_ms: int = 0
    queue_capacity: int = 6
    level: int | None = None
    next_claim_at_ms: int | None = None


@dataclass
class FactoryDynamicProgress:
    calibrated: bool = False
    stock: dict[str, int] = field(default_factory=dict)
    buildings: dict[str, BuildingQueueState] = field(default_factory=dict)
    last_full_calibration_ms: int = 0
    dirty_reason: str | None = None
    # 工厂循环最低 5 分钟冷却下界（仅工厂完整结束一轮后写入；人工退让/重启/跨日自动清零）
    min_next_visit_at_ms: int | None = None


@dataclass
class AccountFactoryProgressState:
    account_id: int
    daily: FactoryDailyCalibration
    dynamic: FactoryDynamicProgress
    schema_version: int = 1
    permanent: FactoryPermanentCalibration = field(
        default_factory=FactoryPermanentCalibration
    )


@dataclass(frozen=True)
class BuildingProgressProjection:
    official_name: str
    predicted_completed: dict[str, int]
    predicted_remaining_slots: tuple[str, ...]
    predicted_free_slots: int
    next_completion_ms: int | None
    slot1_is_instant: bool
    has_pending_completion: bool
    # 是否有预期完工可收、存在空槽可继续排产，或第 1 槽为秒产（对标 Issue #134 契约）
    has_actionable_work: bool = False


@dataclass(frozen=True)
class FactoryVisitSkipDecision:
    should_skip: bool
    reason: str
    next_wakeup_ms: int | None
    buildings_needing_visit: tuple[str, ...]
    projections: dict[str, BuildingProgressProjection]


@dataclass(frozen=True)
class QueueDeltaReconciliation:
    building: str
    completed_counts: dict[str, int]
    credited_counts: dict[str, int]
    drift_detected: bool
    drift_reason: str | None


@dataclass(frozen=True)
class EntryQueueClassification:
    """进厂首帧截图整队剩余时间 < 5 秒判空分类结果。"""

    classification: EntryQueueStatus
    known_total_remaining_s: float
    has_unknown_slot: bool
    reason: str


@dataclass(frozen=True)
class DetailTruthSyncResult:
    item: str
    previous_stock: int | None
    observed_stock: int
    drift_detected: bool
    drift_delta: int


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


def _base_duration_of(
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
    """将 `item` 收录为永久秒产，并执行对称向上/向短递归传播（严格排除 `crop` 农作物）。

    写入 `observed_effective_durations_s[cur] = 0.0` 并从当日非秒产表移除；
    自动递归收录：
    1. 同厂内所有「原始耗时 ≤ base(cur)」且双方原始耗时均已知的 `crafted` 制作材料；
    2. 上游所有 `crafted` 制作原料（排除 `crop` 农作物；若双方原始耗时均已知则满足 `≤ base(cur)`）。
    """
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

        base_cur = _base_duration_of(cur, state.daily, catalog)
        if base_cur is not None:
            for other in _same_building_crafted_items(cur, catalog):
                if other in visited:
                    continue
                base_other = _base_duration_of(other, state.daily, catalog)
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
                base_ing = _base_duration_of(ing_name, state.daily, catalog)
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
    _ = recipes  # 单点降级不做同厂传播，保留签名以对齐调用方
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
    """将 `item` 标记为当日非秒产，并执行对称向下/向长递归传播（严格排除 `crop` 农作物）。

    自动递归收录（跳过已在永久秒产表中的项）：
    1. 同厂内所有「原始耗时 ≥ base(cur)」的 `crafted` 制作材料；
    2. 下游所有以 `cur` 为原料的 `crafted` 制作材料（既不从 `crop` 发起，也不纳入 `crop`）。
    当 `mark_refreshed_today=True` 时，仅记录被实测单品 `item` 本身已完成今日第 1 槽耗时刷新。
    """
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

        base_cur = _base_duration_of(cur, state.daily, catalog)
        if base_cur is not None:
            for other in _same_building_crafted_items(cur, catalog):
                if other in visited or other in state.permanent.permanent_instant_items:
                    continue
                base_other = _base_duration_of(other, state.daily, catalog)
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
    """判断单品在空厂第 1 槽排非秒产时是否需要 5 秒实测探测并刷新耗时/非秒产表。

    - 已知永久秒产不走非秒产探测（返回 False）；
    - 无实测正耗时或今日尚未通过空厂第 1 槽实测刷新过（含跨自然日首次），返回 True；
    - 当日已完成一次第 1 槽实测刷新且存在正耗时，当日内返回 False（每天每品只刷新一次）。
    """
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
    base_item = _base_duration_of(item, daily, recipes)
    if base_item is None:
        return None
    for other in _same_building_crafted_items(item, recipes):
        base_other = _base_duration_of(other, daily, recipes)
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


def project_building_progress(
    bldg_state: BuildingQueueState,
    daily: FactoryDailyCalibration,
    *,
    now_ms: int,
    recipes=None,
    observed_instant_items=None,
    permanent_instant_items=None,
) -> BuildingProgressProjection:
    slots = bldg_state.queue_slots
    elapsed = max(0.0, (now_ms - bldg_state.recorded_at_ms) / 1000)
    completed: dict[str, int] = {}
    remaining: list[str] = []
    next_ms = None
    for index, item in enumerate(slots):
        duration = (
            bldg_state.slot1_remaining_s
            if index == 0 and bldg_state.slot1_remaining_s is not None
            else compute_effective_item_duration_s(item, daily, recipes=recipes)
        )
        if duration is None:
            remaining.extend(slots[index:])
            break
        duration = max(0.0, duration)
        if duration <= elapsed:
            completed[item] = completed.get(item, 0) + 1
            elapsed -= duration
        else:
            remaining.extend(slots[index:])
            next_ms = now_ms + int((duration - elapsed) * 1000)
            break
    remaining = tuple(remaining)
    free = max(0, bldg_state.queue_capacity - len(remaining))
    return BuildingProgressProjection(
        bldg_state.official_name,
        completed,
        remaining,
        free,
        next_ms,
        bool(
            slots
            and is_item_instant_under_daily(
                slots[0],
                daily,
                permanent_instant_items=permanent_instant_items,
                observed_instant_items=observed_instant_items,
                recipes=recipes,
            )
        ),
        bool(completed),
        bool(completed) or bool(remaining) or free > 0,
    )


def project_all_factories(
    state,
    *,
    now_ms: int,
    recipes=None,
    observed_instant_items=None,
) -> dict[str, BuildingProgressProjection]:
    """为全部已记录建筑推导进度投影（对标 Issue #134 契约 `project_all_factories`）。"""
    permanent = set(
        getattr(getattr(state, "permanent", None), "permanent_instant_items", ())
    )
    return {
        building: project_building_progress(
            bldg,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent_instant_items=permanent,
        )
        for building, bldg in state.dynamic.buildings.items()
    }


def is_slot1_blocked_by_non_instant(
    queue_slots: Sequence[str] | None,
    *,
    slot1_is_instant: bool,
) -> bool:
    """统一队首阻塞判定口径：队列非空且当前第 1 槽非秒产即为队首阻塞。"""
    return bool(queue_slots) and not slot1_is_instant


def derive_slot1_blocked_buildings(
    state: AccountFactoryProgressState | None,
    *,
    factories: Mapping[str, Any] | None = None,
    effective_instant_items: Collection[str] = (),
) -> set[str]:
    """根据动态进度账本与建筑快照统一推导当前处于队首阻塞状态的生产建筑集合。"""
    instant_all: set[str] = set(effective_instant_items)
    if state is not None and getattr(state, "permanent", None) is not None:
        instant_all.update(state.permanent.permanent_instant_items)
    dyn_buildings = (
        state.dynamic.buildings
        if state is not None and getattr(state, "dynamic", None) is not None
        else {}
    )
    fac_map = factories or {}
    blocked: set[str] = set()
    for bldg_name in set(fac_map.keys()) | set(dyn_buildings.keys()):
        bq = dyn_buildings.get(bldg_name)
        if bq is not None and bq.queue_slots:
            if is_slot1_blocked_by_non_instant(
                bq.queue_slots,
                slot1_is_instant=(bq.queue_slots[0] in instant_all),
            ):
                blocked.add(bldg_name)
            continue
        snap = fac_map.get(bldg_name)
        if snap is not None and getattr(snap, "queue_occupied", 0) > 0:
            in_prog = getattr(snap, "in_progress", None) or {}
            first_item = next(iter(in_prog.keys()), "")
            if is_slot1_blocked_by_non_instant(
                (first_item or "__occupied__",),
                slot1_is_instant=(bool(first_item) and first_item in instant_all),
            ):
                blocked.add(bldg_name)
    return blocked


def decay_slot1_remaining_s(
    bldg_state: BuildingQueueState | None,
    now_ms: int,
) -> float | None:
    """按当前时间戳扣减记录时刻以来的流逝秒数，返回第 1 槽剩余秒数下界（>= 0）。"""
    if bldg_state is None or bldg_state.slot1_remaining_s is None:
        return None
    elapsed_s = max(0.0, (int(now_ms) - int(bldg_state.recorded_at_ms)) / 1000.0)
    return max(0.0, float(bldg_state.slot1_remaining_s) - elapsed_s)


def _is_known_zero_second_instant_slot(
    item: str | None,
    *,
    daily: FactoryDailyCalibration,
    permanent_set: set[str],
) -> bool:
    if not item:
        return False
    if item in permanent_set:
        return True
    observed = daily.observed_effective_durations_s.get(item)
    return observed is not None and float(observed) == 0.0


def classify_entry_queue_snapshot(
    *,
    queue_occupied: int,
    queue_slots: Sequence[str | None],
    slot1_remaining_s: float | None,
    daily: FactoryDailyCalibration,
    permanent_instant_items: Collection[str] = (),
    empty_threshold_s: float = DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
) -> EntryQueueClassification:
    """进厂首帧截图 `< 5 秒` 判空纯函数原语。

    真值表：
    - 队列占用为 0 且无非空槽名 -> `empty`（`0.0s`）；
    - 第 1 槽倒计时不可读（`None` 或 `< 0`）：
      - 若全部占用槽均已知为永久秒产或当日实测 `0.0s` 秒产 -> `empty`（`0.0s`）；
      - 若后续已知槽耗时之和已达阈值（`>= empty_threshold_s`）-> 整队剩余下界已达阈值，直接判 `non_empty`（0 等待）；
      - 否则 -> `fallback_probe_5s`（需 5 秒兜底复截）；
    - 第 1 槽倒计时可读（`>= 0`）：
      - 累加 `slot1_remaining_s` 与第 2..N 槽的已知正耗时（永久/0s 秒产记 `0.0`，未识别名或未实测槽标 `has_unknown_slot=True`）；
      - 已知总剩余 `>= empty_threshold_s`（即使含未知后槽，已知下界已达阈值）-> `non_empty`（0 等待）；
      - 已知总剩余 `< empty_threshold_s` 且无未知后槽 -> `empty`；
      - 已知总剩余 `< empty_threshold_s` 且含未知后槽 -> `fallback_probe_5s`。
    """
    threshold_s = max(0.0, float(empty_threshold_s))
    occ = max(0, int(queue_occupied))
    permanent_set = {
        str(name).strip() for name in permanent_instant_items if str(name).strip()
    }
    normalized_slots: list[str | None] = [
        (str(slot).strip() if slot is not None and str(slot).strip() else None)
        for slot in queue_slots
    ]
    non_empty_indices = [
        idx for idx, name in enumerate(normalized_slots) if name is not None
    ]
    if occ <= 0 and not non_empty_indices:
        return EntryQueueClassification(
            classification="empty",
            known_total_remaining_s=0.0,
            has_unknown_slot=False,
            reason="zero_occupied",
        )

    eff_occ = max(occ, (non_empty_indices[-1] + 1) if non_empty_indices else 0)
    active_slots: list[str | None] = [
        normalized_slots[idx] if idx < len(normalized_slots) else None
        for idx in range(eff_occ)
    ]

    if slot1_remaining_s is None or float(slot1_remaining_s) < 0.0:
        all_known_instant = bool(active_slots) and all(
            _is_known_zero_second_instant_slot(
                slot_name, daily=daily, permanent_set=permanent_set
            )
            for slot_name in active_slots
        )
        if all_known_instant and 0.0 < threshold_s:
            return EntryQueueClassification(
                classification="empty",
                known_total_remaining_s=0.0,
                has_unknown_slot=False,
                reason="all_known_instant_slots",
            )
        known_tail_s = 0.0
        for slot_name in active_slots[1:]:
            if slot_name is None:
                continue
            observed = daily.observed_effective_durations_s.get(slot_name)
            if observed is not None and float(observed) > 0.0:
                known_tail_s += float(observed)
        if known_tail_s >= threshold_s:
            return EntryQueueClassification(
                classification="non_empty",
                known_total_remaining_s=known_tail_s,
                has_unknown_slot=True,
                reason="known_tail_at_or_over_5s",
            )
        return EntryQueueClassification(
            classification="fallback_probe_5s",
            known_total_remaining_s=max(0.0, known_tail_s),
            has_unknown_slot=True,
            reason="unreadable_slot1_countdown",
        )

    known_total_s = max(0.0, float(slot1_remaining_s))
    has_unknown_slot = False
    for slot_name in active_slots[1:]:
        if _is_known_zero_second_instant_slot(
            slot_name, daily=daily, permanent_set=permanent_set
        ):
            continue
        if slot_name is not None:
            observed = daily.observed_effective_durations_s.get(slot_name)
            if observed is not None and float(observed) > 0.0:
                known_total_s += float(observed)
                continue
        has_unknown_slot = True

    if known_total_s >= threshold_s:
        return EntryQueueClassification(
            classification="non_empty",
            known_total_remaining_s=known_total_s,
            has_unknown_slot=has_unknown_slot,
            reason="total_at_or_over_5s",
        )
    if not has_unknown_slot:
        return EntryQueueClassification(
            classification="empty",
            known_total_remaining_s=known_total_s,
            has_unknown_slot=False,
            reason="total_under_5s",
        )
    return EntryQueueClassification(
        classification="fallback_probe_5s",
        known_total_remaining_s=known_total_s,
        has_unknown_slot=True,
        reason="unknown_trailing_slot_under_5s",
    )


def estimate_queue_known_remaining_s(
    *,
    queue_slots: Sequence[str],
    slot1_remaining_s: float | None,
    daily: FactoryDailyCalibration,
    permanent_instant_items: Collection[str] = (),
    recipes: Mapping[str, RecipeNode] | None = None,
    min_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
    missing_countdown_fallback_s: float = DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
) -> tuple[float, bool]:
    """估算整个队列所有已知槽的剩余总耗时（秒）及是否包含耗时未知槽。

    返回 `(known_remaining_s, has_unknown_slot)`：
    - 队列为空 → `(0.0, False)`；
    - 完整扫描整条队列（不在 `> 5 分钟` 处截断，也不在未知槽处截断）：
      - 第 1 槽：优先使用合法 `slot1_remaining_s`（`>= 0`）；缺失时依次查永久秒产（`0.0`）、
        当日实测有效耗时、配方原始耗时，仍未知则以 `missing_countdown_fallback_s`（默认 300s）兜底；
      - 第 2~6 槽：
        - 永久秒产或当日已测 `0.0s` 秒产 → 耗时 `0.0`，继续累加后续槽；
        - 当日实测正耗时（`daily.observed_effective_durations_s`）→ 累加至整队总耗时；
        - 耗时未知项（未实测有效耗时）→ 标记 `has_unknown_slot=True` 并跳过该槽，继续累加后续所有已知槽。
    """
    _ = min_batch_seconds
    if not queue_slots:
        return 0.0, False

    permanent_set = set(permanent_instant_items)
    first_item = queue_slots[0]
    has_unknown_slot = False
    if slot1_remaining_s is not None and slot1_remaining_s >= 0:
        acc_s = float(slot1_remaining_s)
    elif first_item in permanent_set:
        acc_s = 0.0
    else:
        obs_first = daily.observed_effective_durations_s.get(first_item)
        if obs_first is not None and obs_first >= 0:
            acc_s = float(obs_first)
        else:
            eff_s = compute_effective_item_duration_s(
                first_item, daily, recipes=recipes
            )
            if eff_s is not None and eff_s >= 0:
                acc_s = float(eff_s)
            else:
                base_s = _base_duration_of(first_item, daily, recipes)
                if base_s is not None and base_s >= 0:
                    acc_s = float(base_s)
                else:
                    acc_s = max(0.0, float(missing_countdown_fallback_s))
                    has_unknown_slot = True

    for item in queue_slots[1:]:
        observed = daily.observed_effective_durations_s.get(item)
        if item in permanent_set or (observed is not None and observed == 0.0):
            continue
        if observed is not None and observed > 0.0:
            acc_s += float(observed)
            continue
        has_unknown_slot = True

    return max(0.0, acc_s), has_unknown_slot


def compute_queue_next_claim_at_ms(
    *,
    now_ms: int,
    queue_slots: Sequence[str],
    slot1_remaining_s: float | None,
    daily: FactoryDailyCalibration,
    permanent_instant_items: Collection[str] = (),
    recipes: Mapping[str, RecipeNode] | None = None,
    min_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
    missing_countdown_fallback_s: float = DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
) -> int | None:
    """根据当前队列槽位、第 1 槽倒计时与当日已知单件耗时推算下次领取时间戳（毫秒）。"""
    if not queue_slots:
        return None
    acc_s, _ = estimate_queue_known_remaining_s(
        queue_slots=queue_slots,
        slot1_remaining_s=slot1_remaining_s,
        daily=daily,
        permanent_instant_items=permanent_instant_items,
        recipes=recipes,
        min_batch_seconds=min_batch_seconds,
        missing_countdown_fallback_s=missing_countdown_fallback_s,
    )
    return int(now_ms) + int(round(acc_s * 1000))


def should_skip_factory_visit(
    state: AccountFactoryProgressState,
    *,
    now_ms: int,
    target_items_by_building,
    stock_targets,
    available_inventory=None,
    recipes=None,
    observed_instant_items=None,
    reserved_free_slot_buildings=None,
    reserve_free_slots: int = 0,
    respect_next_claim_at: bool = True,
    fill_non_empty_instant_slots: bool = False,
    top_up_short_non_empty: bool = False,
    check_ingredients: bool = False,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    demand_produce_enabled: bool = True,
    respect_min_next_visit: bool = True,
    min_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
) -> FactoryVisitSkipDecision:
    if not state.dynamic.calibrated or state.dynamic.dirty_reason:
        return FactoryVisitSkipDecision(
            False, "calibration_required", None, tuple(target_items_by_building), {}
        )
    min_next_visit_ms = (
        int(state.dynamic.min_next_visit_at_ms)
        if (
            respect_min_next_visit
            and state.dynamic.min_next_visit_at_ms is not None
            and not isinstance(state.dynamic.min_next_visit_at_ms, bool)
        )
        else None
    )
    if min_next_visit_ms is not None and now_ms < min_next_visit_ms:
        projections_cd: dict[str, BuildingProgressProjection] = {}
        wakeups_cd: list[int] = []
        permanent_cd = set(state.permanent.permanent_instant_items)
        all_bldg_names = set(target_items_by_building) | set(state.dynamic.buildings)
        for building in all_bldg_names:
            bldg_cd = state.dynamic.buildings.get(building)
            if bldg_cd is None:
                continue
            p_cd = project_building_progress(
                bldg_cd,
                state.daily,
                now_ms=now_ms,
                recipes=recipes,
                observed_instant_items=observed_instant_items,
                permanent_instant_items=permanent_cd,
            )
            if building in target_items_by_building:
                projections_cd[building] = p_cd
            if bldg_cd.queue_slots and bldg_cd.next_claim_at_ms is not None:
                wakeups_cd.append(max(int(bldg_cd.next_claim_at_ms), min_next_visit_ms))
            elif p_cd.next_completion_ms is not None:
                wakeups_cd.append(max(int(p_cd.next_completion_ms), min_next_visit_ms))
        effective_cd_wake = min(wakeups_cd) if wakeups_cd else min_next_visit_ms
        return FactoryVisitSkipDecision(
            True,
            "min_visit_cooldown",
            effective_cd_wake,
            (),
            projections_cd,
        )
    inventory = dict(state.dynamic.stock)
    inventory.update(available_inventory or {})
    reserved = set(reserved_free_slot_buildings or ())
    base_reserve = max(0, int(reserve_free_slots))
    permanent = set(state.permanent.permanent_instant_items)
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG

    # 开启原料可达性过滤时，先推演空厂畅通秒产在当前物理库存下可即刻提供的虚拟库存，避免误跳过级联可造项
    virtual_raw: dict[str, int] = dict(inventory)
    rows_tuple = tuple(demand_rows or ())
    forbidden_cache = HigherPriorityForbiddenCache(rows_tuple, recipes=catalog)
    forbidden_for_restock: frozenset[str] = frozenset()
    demand_plan = None
    if check_ingredients:
        empty_unblocked_buildings: set[str] = set()
        for b_name, b_state in state.dynamic.buildings.items():
            b_proj = project_building_progress(
                b_state,
                state.daily,
                now_ms=now_ms,
                recipes=recipes,
                observed_instant_items=observed_instant_items,
                permanent_instant_items=permanent,
            )
            b_explicit_wait = (
                respect_next_claim_at
                and b_state.next_claim_at_ms is not None
                and bool(b_state.queue_slots)
                and now_ms < b_state.next_claim_at_ms
            )
            if not b_proj.predicted_remaining_slots and not b_explicit_wait:
                empty_unblocked_buildings.add(b_name)

        if empty_unblocked_buildings:
            instant_nodes: list[tuple[str, RecipeNode]] = []
            for cand_name, cand_node in catalog.items():
                if cand_node.category != "crafted" or not cand_node.building_official:
                    continue
                if cand_node.building_official not in empty_unblocked_buildings:
                    continue
                if is_item_instant_under_daily(
                    cand_name,
                    state,
                    observed_instant_items=observed_instant_items,
                    recipes=recipes,
                ):
                    instant_nodes.append((cand_name, cand_node))
            for _ in range(max(1, len(instant_nodes))):
                changed = False
                for cand_name, cand_node in instant_nodes:
                    max_batches: int | None = None
                    for ing_name, req_qty in cand_node.ingredients:
                        if req_qty <= 0:
                            continue
                        possible = virtual_raw.get(ing_name, 0) // int(req_qty)
                        max_batches = (
                            possible
                            if max_batches is None
                            else min(max_batches, possible)
                        )
                    if max_batches is None:
                        max_batches = 1
                    if max_batches <= 0:
                        continue
                    yield_per = max(1, int(cand_node.yield_per_batch))
                    cap = (
                        cand_node.stock_cap
                        if cand_node.stock_cap > 0
                        else DEFAULT_NATIVE_STOCK_CAP
                    )
                    target_cap = max(cap, int(stock_targets.get(cand_name, 0)))
                    potential_qty = min(
                        target_cap,
                        inventory.get(cand_name, 0) + max_batches * yield_per,
                    )
                    if potential_qty > virtual_raw.get(cand_name, 0):
                        virtual_raw[cand_name] = potential_qty
                        changed = True
                if not changed:
                    break

        if rows_tuple:
            forbidden_for_restock = forbidden_cache.for_restock()
            if demand_produce_enabled:
                all_in_prog: dict[str, int] = {}
                for b_state in state.dynamic.buildings.values():
                    b_proj_all = project_building_progress(
                        b_state,
                        state.daily,
                        now_ms=now_ms,
                        recipes=recipes,
                        observed_instant_items=observed_instant_items,
                        permanent_instant_items=permanent,
                    )
                    for it_k, cnt_v in b_proj_all.predicted_completed.items():
                        all_in_prog[it_k] = all_in_prog.get(it_k, 0) + int(cnt_v)
                    for it_k in b_proj_all.predicted_remaining_slots:
                        all_in_prog[it_k] = all_in_prog.get(it_k, 0) + 1
                demand_plan = compute_factory_deducted_demands(
                    rows_tuple,
                    stock=inventory,
                    in_progress=all_in_prog,
                    recipes=catalog,
                )

    projections = {}
    needed = []
    wakeups = []
    for building, items in target_items_by_building.items():
        bldg = state.dynamic.buildings.get(building)
        if bldg is None:
            needed.append(building)
            continue
        p = project_building_progress(
            bldg,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent_instant_items=permanent,
        )
        projections[building] = p
        has_explicit_claim = respect_next_claim_at and bldg.next_claim_at_ms is not None
        if has_explicit_claim:
            assert bldg.next_claim_at_ms is not None
            if now_ms >= bldg.next_claim_at_ms:
                needed.append(building)
                continue
            wakeups.append(bldg.next_claim_at_ms)
        else:
            if p.next_completion_ms is not None:
                wakeups.append(p.next_completion_ms)
            if p.has_pending_completion or p.slot1_is_instant:
                needed.append(building)
                continue
        in_progress = dict(p.predicted_completed)
        for item in p.predicted_remaining_slots:
            in_progress[item] = in_progress.get(item, 0) + 1
        effective_reserve = max(base_reserve, 1 if building in reserved else 0)
        usable_free = max(0, p.predicted_free_slots - effective_reserve)
        slot1_blocked = is_slot1_blocked_by_non_instant(
            p.predicted_remaining_slots,
            slot1_is_instant=p.slot1_is_instant,
        )
        non_empty_waiting = slot1_blocked or (
            has_explicit_claim and bool(bldg.queue_slots)
        )
        has_instant_gap = False
        has_long_gap = False
        long_gap_items: list[str] = []
        for item in items:
            if inventory.get(item, 0) + in_progress.get(item, 0) >= stock_targets.get(
                item, 0
            ):
                continue
            item_is_instant = is_item_instant_under_daily(
                item,
                state,
                observed_instant_items=observed_instant_items,
                recipes=recipes,
            )
            if check_ingredients:
                node = catalog.get(item)
                if node is not None and node.ingredients:
                    if any(
                        virtual_raw.get(ing_name, 0) < int(req_qty)
                        for ing_name, req_qty in node.ingredients
                        if req_qty > 0
                    ):
                        continue
                    # 空厂秒产原地补满严格豁免按表礼让；非秒产与非空厂排队须遵守按表礼让
                    is_empty_instant = item_is_instant and not non_empty_waiting
                    if not is_empty_instant and rows_tuple:
                        order_net = (
                            demand_plan.crafted_net_demands.get(item, 0)
                            if demand_plan is not None
                            else 0
                        )
                        if order_net > 0 and demand_plan is not None:
                            rank = demand_plan.item_best_priority_rank.get(
                                item, 999_999
                            )
                            forbidden = forbidden_cache.for_rank(rank)
                        else:
                            forbidden = forbidden_for_restock
                        if any(
                            ing_name in forbidden
                            for ing_name, req_qty in node.ingredients
                            if req_qty > 0
                        ):
                            continue
            if item_is_instant:
                has_instant_gap = True
            else:
                has_long_gap = True
                long_gap_items.append(item)
        if non_empty_waiting:
            if has_explicit_claim or fill_non_empty_instant_slots:
                # 统一算法契约：非空厂在未到 next_claim_at_ms 前：
                # 1) 仅在显式开启 fill_non_empty_instant_slots 时才允许空位补秒产进厂（默认关闭）；
                # 2) 开启短队列续排且整队剩余已知总时长严格 < 5 分钟（不含未知槽）、有可用空槽，
                #    且存在至少 1 项已知正耗时可排非秒产加上后总时长 <= 5 分钟（含等号）-> 进厂续排；
                # 否则（含 6/6 满槽、剩余 >= 5 分钟、含未知槽或塞不下任何 <=5 分钟非秒产）0 点击跳过。
                if fill_non_empty_instant_slots and usable_free > 0 and has_instant_gap:
                    needed.append(building)
                elif top_up_short_non_empty and usable_free > 0 and has_long_gap:
                    adj_slot1_s = (
                        max(0.0, (int(p.next_completion_ms) - now_ms) / 1000.0)
                        if p.next_completion_ms is not None
                        else None
                    )
                    rem_known_s, has_unknown_slot = estimate_queue_known_remaining_s(
                        queue_slots=p.predicted_remaining_slots,
                        slot1_remaining_s=adj_slot1_s,
                        daily=state.daily,
                        permanent_instant_items=permanent
                        | set(observed_instant_items or ()),
                        recipes=recipes,
                    )
                    batch_cap_s = max(1.0, float(min_batch_seconds))
                    if not has_unknown_slot and rem_known_s < batch_cap_s - 1e-9:
                        remaining_budget_s = batch_cap_s - rem_known_s
                        is_single = is_single_unlocked_item_building(
                            building,
                            unlocked_items_by_building=state.daily.unlocked_items_by_building,
                            recipes=catalog,
                        )
                        is_terminal = is_terminal_factory_building(
                            building,
                            unlocked_items_by_building=state.daily.unlocked_items_by_building,
                            recipes=catalog,
                        )
                        # 混有秒产的无下游厂若同厂秒产存在缺口，本轮不续杯，让其自然跑空以便原地刷满秒产。
                        if is_terminal and has_instant_gap and not is_single:
                            can_fit_under_budget = False
                        else:
                            allow_overshoot_cycle = is_single or is_terminal
                            can_fit_under_budget = any(
                                (
                                    (
                                        dur
                                        := state.daily.observed_effective_durations_s.get(
                                            cand
                                        )
                                    )
                                    is not None
                                    and float(dur) > 0.0
                                    and (
                                        allow_overshoot_cycle
                                        or float(dur) <= remaining_budget_s + 1e-9
                                    )
                                )
                                for cand in long_gap_items
                            )
                        if can_fit_under_budget:
                            needed.append(building)
            elif usable_free > 0 and (has_instant_gap or has_long_gap):
                # 兼容未设置 next_claim_at_ms 的调用方：有可用空槽且存在缺口时进厂补排，
                # 满槽（默认 6/6 或显式 reserve_free_slots=1 时 5/6）0 点击跳过。
                needed.append(building)
        elif (p.predicted_free_slots > 0 and has_instant_gap) or (
            usable_free > 0 and has_long_gap
        ):
            needed.append(building)
    return FactoryVisitSkipDecision(
        not needed,
        "no_work_due" if not needed else "work_required",
        min(wakeups) if wakeups else None,
        tuple(needed),
        projections,
    )


def reconcile_building_visit_queue_delta(
    state,
    *,
    building,
    observed_queue_slots,
    slot1_remaining_s,
    now_ms,
    claimed_finished=False,
    recipes=None,
    next_claim_at_ms: int | None | _UnsetType = _UNSET,
):
    prev = state.dynamic.buildings.get(building)
    old, cur = {}, {}
    for item in prev.queue_slots if prev else ():
        old[item] = old.get(item, 0) + 1
    for item in observed_queue_slots:
        cur[item] = cur.get(item, 0) + 1
    done = {i: n - cur.get(i, 0) for i, n in old.items() if n > cur.get(i, 0)}
    credited = {}
    # `done` 已天然只包含「队列自然出队推进」的减少量；当 `claimed_finished` 为 True
    # 时同样按减少量结算（首遍显式收取的完工件数由调用方经详情卡真值同步入库）。
    # 这里不再依赖 `claimed_finished or prev` 的恒真短路：只要存在减少量即入账。
    for item, count in done.items():
        before = state.dynamic.stock.get(item, 0)
        cap = (recipes or DEFAULT_RECIPE_CATALOG).get(item)
        state.dynamic.stock[item] = min(
            cap.stock_cap if cap else DEFAULT_NATIVE_STOCK_CAP, before + count
        )
        credited[item] = state.dynamic.stock[item] - before
    drift = any(n > old.get(i, 0) for i, n in cur.items())
    resolved_slots = tuple(observed_queue_slots)
    if not resolved_slots:
        resolved_next_claim: int | None = None
    elif not isinstance(next_claim_at_ms, _UnsetType):
        resolved_next_claim = (
            int(next_claim_at_ms) if next_claim_at_ms is not None else None
        )
    else:
        preserve_prev = False
        if (
            prev is not None
            and prev.queue_slots == resolved_slots
            and prev.next_claim_at_ms is not None
            and int(now_ms) < int(prev.next_claim_at_ms)
        ):
            preserve_prev = True
            if slot1_remaining_s is not None and prev.slot1_remaining_s is not None:
                elapsed_s = max(0.0, (int(now_ms) - int(prev.recorded_at_ms)) / 1000.0)
                expected_rem_s = max(0.0, float(prev.slot1_remaining_s) - elapsed_s)
                if abs(float(slot1_remaining_s) - expected_rem_s) > 30.0:
                    preserve_prev = False
        if preserve_prev and prev is not None and prev.next_claim_at_ms is not None:
            resolved_next_claim = int(prev.next_claim_at_ms)
        else:
            resolved_next_claim = compute_queue_next_claim_at_ms(
                now_ms=int(now_ms),
                queue_slots=resolved_slots,
                slot1_remaining_s=slot1_remaining_s,
                daily=state.daily,
                permanent_instant_items=state.permanent.permanent_instant_items,
                recipes=recipes,
            )
    state.dynamic.buildings[building] = BuildingQueueState(
        building,
        resolved_slots,
        slot1_remaining_s,
        now_ms,
        prev.queue_capacity if prev else 6,
        prev.level if prev else None,
        next_claim_at_ms=resolved_next_claim,
    )
    return QueueDeltaReconciliation(
        building, done, credited, drift, "unexpected_queue_growth" if drift else None
    )


def apply_detail_card_truth_sync(
    state, *, item, observed_stock, observed_ingredients=None, drift_threshold=3
):
    previous = state.dynamic.stock.get(item)
    observed = max(0, int(observed_stock))
    state.dynamic.stock[item] = observed
    if observed_ingredients:
        state.dynamic.stock.update(
            {k: max(0, int(v)) for k, v in observed_ingredients.items()}
        )
    delta = observed - previous if previous is not None else 0
    return DetailTruthSyncResult(
        item,
        previous,
        observed,
        previous is not None and abs(delta) > drift_threshold,
        delta,
    )


def apply_external_consumption(state, consumed_items):
    for item, count in consumed_items.items():
        state.dynamic.stock[item] = max(
            0, state.dynamic.stock.get(item, 0) - max(0, int(count))
        )


def record_building_action_mutation(
    state,
    *,
    building,
    item,
    is_instant,
    now_ms,
    observed_queue_slots=None,
    slot1_remaining_s=None,
    recipes=None,
    ingredients: Mapping[str, int] | None = None,
    yield_qty: int = 1,
    deduct_ingredients: bool = True,
    next_claim_at_ms: int | None | _UnsetType = _UNSET,
):
    cap = (recipes or DEFAULT_RECIPE_CATALOG).get(item)
    stock_cap = cap.stock_cap if cap else DEFAULT_NATIVE_STOCK_CAP

    if deduct_ingredients:
        node = (recipes or DEFAULT_RECIPE_CATALOG).get(item)
        source = ingredients
        if source is None and node is not None:
            source = dict(node.ingredients)
        if source:
            for ing_name, req_qty in source.items():
                tracked = state.dynamic.stock.get(ing_name)
                if tracked is None or int(req_qty) <= 0:
                    # 只扣已追踪的库存键，绝不凭空制造负数
                    continue
                state.dynamic.stock[ing_name] = max(0, tracked - int(req_qty))

    if is_instant:
        produced = max(1, int(yield_qty))
        state.dynamic.stock[item] = min(
            stock_cap, state.dynamic.stock.get(item, 0) + produced
        )
    prev = state.dynamic.buildings.get(building)
    slots = list(
        observed_queue_slots
        if observed_queue_slots is not None
        else (prev.queue_slots if prev else ())
    )
    if not is_instant and observed_queue_slots is None:
        slots.append(item)
    resolved_slots = tuple(slots)
    if isinstance(next_claim_at_ms, _UnsetType):
        resolved_next_claim = (
            prev.next_claim_at_ms
            if (
                resolved_slots
                and prev is not None
                and prev.queue_slots
                and resolved_slots[0] == prev.queue_slots[0]
            )
            else None
        )
    else:
        resolved_next_claim = (
            int(next_claim_at_ms)
            if next_claim_at_ms is not None and resolved_slots
            else None
        )
    state.dynamic.buildings[building] = BuildingQueueState(
        building,
        resolved_slots,
        slot1_remaining_s,
        now_ms,
        prev.queue_capacity if prev else 6,
        prev.level if prev else None,
        next_claim_at_ms=resolved_next_claim,
    )


def update_daily_calibration(
    state,
    *,
    day_key,
    fixed_reduction_secs=None,
    speed_bonus_ratio=None,
    base_durations_s=None,
    observed_effective_durations_s=None,
    unlocked_items_by_building=None,
):
    rollover_if_new_day(state, day_key)
    d = state.daily
    if fixed_reduction_secs is not None:
        d.fixed_reduction_secs = fixed_reduction_secs
        d.reduction_calibrated = True
    if speed_bonus_ratio is not None:
        d.speed_bonus_ratio = speed_bonus_ratio
    d.base_durations_s.update(base_durations_s or {})
    d.observed_effective_durations_s.update(observed_effective_durations_s or {})
    d.unlocked_items_by_building.update(
        {k: tuple(v) for k, v in (unlocked_items_by_building or {}).items()}
    )


def invalidate_on_human_yield(state, *, reason="human_yield"):
    """人工退让：完整保留 `state.permanent` 与 `state.daily`，仅清空 `state.dynamic`。"""
    state.dynamic = FactoryDynamicProgress(dirty_reason=reason)


def invalidate_non_instant_calibration(
    state: AccountFactoryProgressState,
    *,
    current_day_key: str | None = None,
    reason: str = "manual_non_instant_refresh",
) -> None:
    """主动手动刷新非秒产清单与实测有效耗时。

    - 完整保留 `state.permanent`（永久秒产表）；
    - 保留 `base_durations_s` 与 `unlocked_items_by_building`，清空 `daily_non_instant_items`、
      `observed_effective_durations_s` 并重置减时校准，同时重置 `day_key` 与锚点日；
    - 清空 `state.dynamic` 并标记 `dirty_reason`，驱动下次进厂自动重新建账与探测。
    """
    resolved_day = (
        str(current_day_key).strip()
        if current_day_key is not None and str(current_day_key).strip()
        else state.daily.day_key
    )
    state.daily = FactoryDailyCalibration(
        day_key=resolved_day,
        base_durations_s=dict(state.daily.base_durations_s),
        unlocked_items_by_building=dict(state.daily.unlocked_items_by_building),
        non_instant_calibrated_day_key=resolved_day,
    )
    state.dynamic = FactoryDynamicProgress(dirty_reason=reason)


def _parse_iso_day(day_key: str) -> date | None:
    """严格解析 `YYYY-MM-DD` 格式的自然日键；非法或测试占位符返回 `None`。"""
    text = str(day_key or "").strip()
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def rollover_if_new_day(
    state: AccountFactoryProgressState,
    current_day_key: str,
    *,
    non_instant_refresh_days: int = DEFAULT_NON_INSTANT_REFRESH_DAYS,
) -> None:
    """跨自然日结转：始终保留 `state.permanent` 并清空 `state.dynamic`；非秒产与实测耗时每 N 天（默认 7 天）自动刷新。"""
    if state.daily.day_key == current_day_key:
        return

    state.dynamic = FactoryDynamicProgress()

    anchor_day = state.daily.non_instant_calibrated_day_key or state.daily.day_key
    anchor_date = _parse_iso_day(anchor_day)
    current_date = _parse_iso_day(current_day_key)
    refresh_days = max(1, int(non_instant_refresh_days))
    if (
        anchor_date is not None
        and current_date is not None
        and 0 <= (current_date - anchor_date).days < refresh_days
    ):
        state.daily.day_key = current_day_key
        state.daily.non_instant_calibrated_day_key = anchor_day
        # 跨自然日后清空「今日已探测」标记：7 天内仍保留旧实测耗时供离线规划参考，
        # 但新的一天首次在空厂第 1 槽排到各非秒产时会实测刷新一次。
        state.daily.duration_refreshed_day_by_item.clear()
        return

    state.daily = FactoryDailyCalibration(
        current_day_key,
        non_instant_calibrated_day_key=current_day_key,
    )


class FactoryProgressStore:
    def __init__(self, state_dir):
        self.state_dir = Path(state_dir)

    def _path(self, account_id):
        return self.state_dir / f"factory_progress_account_{account_id}.json"

    def load(
        self,
        account_id,
        *,
        current_day_key,
        non_instant_refresh_days: int = DEFAULT_NON_INSTANT_REFRESH_DAYS,
    ):
        try:
            raw = json.loads(self._path(account_id).read_text(encoding="utf-8"))
            if raw.get("schema_version") != 1 or int(raw["account_id"]) != int(
                account_id
            ):
                raise ValueError("incompatible state")
            raw_daily = dict(raw["daily"])
            daily_non_instant = raw_daily.pop("daily_non_instant_items", None) or []
            raw_anchor = raw_daily.pop("non_instant_calibrated_day_key", None)
            raw_refreshed_days = (
                raw_daily.pop("duration_refreshed_day_by_item", None) or {}
            )
            d = FactoryDailyCalibration(
                **raw_daily,
                non_instant_calibrated_day_key=str(raw_anchor or "").strip(),
                duration_refreshed_day_by_item={
                    str(k).strip(): str(v).strip()
                    for k, v in raw_refreshed_days.items()
                    if str(k).strip() and str(v).strip()
                }
                if isinstance(raw_refreshed_days, Mapping)
                else {},
            )
            d.daily_non_instant_items = {
                str(x).strip() for x in daily_non_instant if str(x).strip()
            }
            d.unlocked_items_by_building = {
                k: tuple(v) for k, v in d.unlocked_items_by_building.items()
            }
            # 向后兼容：旧 JSON 缺少 `permanent` 字段时按空永久秒产表恢复
            raw_permanent = raw.get("permanent") or {}
            permanent_instant = raw_permanent.get("permanent_instant_items") or []
            permanent = FactoryPermanentCalibration(
                {str(x).strip() for x in permanent_instant if str(x).strip()}
            )
            dyn = dict(raw["dynamic"])
            raw_min_visit = dyn.get("min_next_visit_at_ms")
            dyn["min_next_visit_at_ms"] = (
                int(raw_min_visit)
                if raw_min_visit is not None and not isinstance(raw_min_visit, bool)
                else None
            )
            dyn["buildings"] = {
                k: BuildingQueueState(
                    official_name=str(v.get("official_name") or k),
                    queue_slots=tuple(v.get("queue_slots") or ()),
                    slot1_remaining_s=v.get("slot1_remaining_s"),
                    recorded_at_ms=int(v.get("recorded_at_ms") or 0),
                    queue_capacity=int(v.get("queue_capacity") or 6),
                    level=v.get("level"),
                    next_claim_at_ms=(
                        int(v["next_claim_at_ms"])
                        if v.get("next_claim_at_ms") is not None
                        and not isinstance(v.get("next_claim_at_ms"), bool)
                        else None
                    ),
                )
                for k, v in (dyn.get("buildings") or {}).items()
            }
            state = AccountFactoryProgressState(
                int(account_id),
                d,
                FactoryDynamicProgress(**dyn),
                schema_version=int(raw["schema_version"]),
                permanent=permanent,
            )
        except Exception:
            return AccountFactoryProgressState(
                int(account_id),
                FactoryDailyCalibration(current_day_key),
                FactoryDynamicProgress(),
            )
        rollover_if_new_day(
            state,
            current_day_key,
            non_instant_refresh_days=non_instant_refresh_days,
        )
        return state

    def save(self, state):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(state.account_id)
        payload = asdict(state)
        # set[str] 落盘排序为 list[str]，避免 JSON 不可序列化且保证确定性
        payload["daily"]["daily_non_instant_items"] = sorted(
            payload["daily"].get("daily_non_instant_items") or ()
        )
        raw_ref_map = payload["daily"].get("duration_refreshed_day_by_item") or {}
        payload["daily"]["duration_refreshed_day_by_item"] = {
            str(k): str(v) for k, v in sorted(raw_ref_map.items())
        }
        payload["permanent"]["permanent_instant_items"] = sorted(
            payload["permanent"].get("permanent_instant_items") or ()
        )
        payload = json.dumps(payload, ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(dir=self.state_dir, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return path

    def clear_dynamic(self, account_id, *, current_day_key, reason="human_yield"):
        state = self.load(account_id, current_day_key=current_day_key)
        invalidate_on_human_yield(state, reason=reason)
        self.save(state)
        return state

    def clear_non_instant_calibration(
        self,
        account_id: int,
        *,
        current_day_key: str,
        reason: str = "manual_non_instant_refresh",
    ) -> AccountFactoryProgressState:
        state = self.load(account_id, current_day_key=current_day_key)
        invalidate_non_instant_calibration(
            state,
            current_day_key=current_day_key,
            reason=reason,
        )
        self.save(state)
        return state
