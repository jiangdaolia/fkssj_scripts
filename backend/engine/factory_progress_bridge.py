"""工厂进度账本与执行上下文/共享资源账本之间的桥接 helper（ADR-0016）。

将纯领域 `factory_progress_ledger` 与真实执行引擎解耦连接：
- 从 `TaskExecutionContext` / `CycleContext` 读取或惰性创建当前 `account_id` 的
  `AccountFactoryProgressState`（优先磁盘 `FactoryProgressStore`，否则仅内存，绝不污染工作区）；
- 将动态进度账本的扣减/人工退让清零与原子落盘封装为幂等小函数；
- 供 `SharedResourceLedger` 在同引擎消费模块扣减库存时同步调用 `apply_external_consumption`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.time_window import format_shanghai_day
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryProgressStore,
    apply_external_consumption,
    invalidate_non_instant_calibration,
    invalidate_on_human_yield,
    rollover_if_new_day,
)
from backend.engine.recipe_dag import (
    DEFAULT_RECIPE_CATALOG,
    normalize_factory_to_official,
)


FACTORY_PROGRESS_STORE_SERVICE_KEY: str = "island.factory.progress_store"
FACTORY_PROGRESS_STATE_SERVICE_KEY: str = "island.factory.progress_state"


def get_factory_progress_store(ctx: Any) -> FactoryProgressStore | None:
    """从核心上下文命名空间 `module_services` 读取工厂进度账本磁盘存储句柄。"""
    getter = getattr(ctx, "get_module_service", None)
    if callable(getter):
        store = getter(FACTORY_PROGRESS_STORE_SERVICE_KEY)
        if store is not None:
            return store
    return getattr(ctx, "factory_progress_store", None)


def set_factory_progress_store(ctx: Any, store: FactoryProgressStore | None) -> None:
    """将工厂进度账本磁盘存储句柄写入核心上下文命名空间 `module_services`。"""
    setter = getattr(ctx, "set_module_service", None)
    if callable(setter):
        setter(FACTORY_PROGRESS_STORE_SERVICE_KEY, store)
        return
    setattr(ctx, "factory_progress_store", store)


def get_factory_progress_state(ctx: Any) -> AccountFactoryProgressState | None:
    """从核心上下文命名空间 `module_services` 读取当前角色工厂进度内存态。"""
    getter = getattr(ctx, "get_module_service", None)
    if callable(getter):
        state = getter(FACTORY_PROGRESS_STATE_SERVICE_KEY)
        if state is not None:
            return state
    return getattr(ctx, "factory_progress_state", None)


def set_factory_progress_state(ctx: Any, state: AccountFactoryProgressState | None) -> None:
    """将当前角色工厂进度内存态写入核心上下文命名空间 `module_services`。"""
    setter = getattr(ctx, "set_module_service", None)
    if callable(setter):
        setter(FACTORY_PROGRESS_STATE_SERVICE_KEY, state)
        return
    setattr(ctx, "factory_progress_state", state)


def _current_day_key(ctx: TaskExecutionContext | CycleContext) -> str:
    day_key = str(getattr(ctx, "day_key", "") or "")
    if day_key:
        return day_key
    now_fn = getattr(ctx, "now_ms", None)
    if callable(now_fn):
        return format_shanghai_day(int(now_fn()))
    return format_shanghai_day(0)


def resolve_factory_progress_state(
    ctx: TaskExecutionContext | CycleContext,
) -> AccountFactoryProgressState:
    """读取当前角色附着的工厂进度状态；缺失时按磁盘/内存策略惰性创建并回挂到上下文。

    绝不自行写盘：仅 `persist_factory_progress_state` 与扣减/清零路径触发落盘，
    且仅在上下文显式配置 `FactoryProgressStore` 时落盘。
    """
    state = get_factory_progress_state(ctx)
    if state is not None:
        rollover_if_new_day(state, _current_day_key(ctx))
        return state

    account_id = int(getattr(ctx, "account_id", 1))
    day_key = _current_day_key(ctx)
    store = get_factory_progress_store(ctx)
    if isinstance(store, FactoryProgressStore):
        state = store.load(account_id, current_day_key=day_key)
    else:
        state = AccountFactoryProgressState(
            account_id,
            FactoryDailyCalibration(day_key),
            FactoryDynamicProgress(),
        )
    set_factory_progress_state(ctx, state)
    return state


def persist_factory_progress_state(
    ctx: TaskExecutionContext | CycleContext,
    state: AccountFactoryProgressState | None = None,
) -> None:
    """将角色工厂进度状态原子落盘（仅在显式配置 `FactoryProgressStore` 时生效）。"""
    target = state if state is not None else get_factory_progress_state(ctx)
    if target is None:
        return
    store = get_factory_progress_store(ctx)
    if isinstance(store, FactoryProgressStore):
        store.save(target)


def apply_factory_progress_external_consumption(
    ctx: TaskExecutionContext | CycleContext,
    consumed_items: Mapping[str, int],
) -> None:
    """同引擎消费模块扣减库存后同步扣减动态进度账本库存（零污染磁盘/工作区）。"""
    if not consumed_items:
        return
    state = get_factory_progress_state(ctx)
    if state is None:
        return
    cleaned = {
        str(k).strip(): int(v)
        for k, v in consumed_items.items()
        if str(k).strip() and int(v) > 0
    }
    if not cleaned:
        return
    apply_external_consumption(state, cleaned)
    persist_factory_progress_state(ctx, state)


def invalidate_factory_progress_on_human_yield(
    ctx: TaskExecutionContext | CycleContext,
    *,
    reason: str = "human_yield",
) -> None:
    """人工退让硬中断时清空动态库存与队列账本，保留永久秒产表与当日静态减时/耗时基线并原子落盘。"""
    state = resolve_factory_progress_state(ctx)
    invalidate_on_human_yield(state, reason=reason)
    persist_factory_progress_state(ctx, state)


def invalidate_factory_progress_on_restart(
    ctx: TaskExecutionContext | CycleContext,
    *,
    reason: str = "engine_restart",
) -> AccountFactoryProgressState:
    """脚本重启或新建引擎会话时清空动态层（保留永久秒产表与周期内静态耗时表）并原子落盘。"""
    state = resolve_factory_progress_state(ctx)
    invalidate_on_human_yield(state, reason=reason)
    persist_factory_progress_state(ctx, state)
    return state


def invalidate_factory_non_instant_calibration(
    ctx: TaskExecutionContext | CycleContext,
    *,
    reason: str = "manual_non_instant_refresh",
) -> AccountFactoryProgressState:
    """主动手动刷新非秒产清单与实测有效耗时：清空静态非秒产/实测耗时与动态层，保留永久秒产表并原子落盘。"""
    state = resolve_factory_progress_state(ctx)
    invalidate_non_instant_calibration(
        state,
        current_day_key=_current_day_key(ctx),
        reason=reason,
    )
    persist_factory_progress_state(ctx, state)
    return state


def build_factory_progress_consumer(
    ctx: TaskExecutionContext | CycleContext,
) -> Callable[[Mapping[str, int]], None]:
    """构造供 `SharedResourceLedger` 绑定的库存扣减同步回调。"""

    def _consumer(consumed_items: Mapping[str, int]) -> None:
        apply_factory_progress_external_consumption(ctx, consumed_items)

    return _consumer


def init_factory_progress_store(
    *,
    progress_state_dir: str | None,
    ports: Any,
    db_path: Path | None,
    is_live_run: bool | None = None,
) -> FactoryProgressStore | None:
    """按 ADR-0016 持久化隔离边界初始化工厂进度账本磁盘存储。

    - 显式传入 `progress_state_dir` 时始终使用该目录；
    - `progress_state_dir` 为 `None` 时，若 `is_live_run is True` 且存在 `db_path` 则默认落盘
      `Path(db_path).resolve().parent / "runtime_cache"`（独立 JSON，绝不写 console.db）；
    - 离线测试（`ports is not None` 或显式 `is_live_run=False`）且未显式传入时仅内存（返回 None）。

    `is_live_run` 为 `None` 时按旧 `ports` 参数向后兼容推断（`ports is None` 视为真机）。
    """
    if progress_state_dir:
        return FactoryProgressStore(Path(progress_state_dir).expanduser())
    if is_live_run is None:
        is_live_run = ports is None
    if is_live_run and db_path is not None:
        resolved = Path(db_path).expanduser().resolve()
        return FactoryProgressStore(resolved.parent / "runtime_cache")
    return None


def resolve_earliest_factory_claim_ms(
    ctx: TaskExecutionContext | CycleContext,
    *,
    now_ms: int,
    disabled_factories: Iterable[str] = (),
    degraded_buildings: Iterable[str] = (),
) -> int | None:
    """解析未禁用且未降级生产建筑非空队列中严格大于 `now_ms` 的最早 `next_claim_at_ms`。

    当上下文缺少工厂进度状态、动态层未校准（`calibrated is not True`）或存在 `dirty_reason` 时返回 `None`。
    """
    state = get_factory_progress_state(ctx)
    dynamic = getattr(state, "dynamic", None) if state is not None else None
    if dynamic is None or dynamic.calibrated is not True or dynamic.dirty_reason:
        return None

    disabled_official: set[str] = set()
    for entry in disabled_factories:
        norm = normalize_factory_to_official(str(entry or ""))
        if norm:
            disabled_official.add(norm)

    degraded_official: set[str] = set()
    for entry in degraded_buildings:
        raw = str(entry or "").strip()
        if not raw:
            continue
        degraded_official.add(raw)
        norm = normalize_factory_to_official(raw)
        if norm:
            degraded_official.add(norm)

    buildings = getattr(dynamic, "buildings", None)
    if not isinstance(buildings, Mapping):
        return None

    raw_min_visit = getattr(dynamic, "min_next_visit_at_ms", None)
    min_visit_ms = (
        int(raw_min_visit)
        if raw_min_visit is not None and not isinstance(raw_min_visit, bool)
        else None
    )

    earliest: int | None = None
    for bldg_key, bldg in buildings.items():
        raw_name = str(getattr(bldg, "official_name", "") or bldg_key or "").strip()
        official_name = normalize_factory_to_official(raw_name)
        if official_name and official_name in disabled_official:
            continue
        if (official_name and official_name in degraded_official) or (
            raw_name and raw_name in degraded_official
        ):
            continue
        if not getattr(bldg, "queue_slots", None):
            continue
        raw_claim = getattr(bldg, "next_claim_at_ms", None)
        if raw_claim is None:
            continue
        claim_ms = int(raw_claim)
        effective_claim_ms = (
            max(claim_ms, min_visit_ms)
            if (min_visit_ms is not None and min_visit_ms > now_ms)
            else claim_ms
        )
        if effective_claim_ms > now_ms and (
            earliest is None or effective_claim_ms < earliest
        ):
            earliest = effective_claim_ms
    return earliest


def resolve_effective_crafted_instant_items(
    ctx: TaskExecutionContext | CycleContext,
) -> frozenset[str]:
    """解析当前角色生效的制作材料秒产集合（单源只读，绝不写盘或污染磁盘）。

    合并 `ctx.effective_instant_items` 与本账号工厂进度账本永久层
    `permanent.permanent_instant_items`（优先复用已挂载 `factory_progress_state`，
    否则仅当配置了 `FactoryProgressStore` 时通过 `resolve_factory_progress_state` 只读加载），
    且严格限定为配方表中的**制作材料**（`node.category == "crafted"`），
    天然排除**农作物**（`crop`）、**基础原料**（`gatherable`）及未知物品。
    """
    candidates: set[str] = set()
    raw_eff = getattr(ctx, "effective_instant_items", None)
    if raw_eff:
        for item in raw_eff:
            clean = str(item or "").strip()
            if clean:
                candidates.add(clean)

    state = get_factory_progress_state(ctx)
    if state is None and isinstance(get_factory_progress_store(ctx), FactoryProgressStore):
        state = resolve_factory_progress_state(ctx)

    permanent = getattr(state, "permanent", None) if state is not None else None
    raw_perm = (
        getattr(permanent, "permanent_instant_items", None)
        if permanent is not None
        else None
    )
    if raw_perm:
        for item in raw_perm:
            clean = str(item or "").strip()
            if clean:
                candidates.add(clean)

    recipes = getattr(ctx, "recipes", None) or DEFAULT_RECIPE_CATALOG
    return frozenset(
        item
        for item in candidates
        if (node := recipes.get(item)) is not None and node.category == "crafted"
    )


__all__ = [
    "FACTORY_PROGRESS_STATE_SERVICE_KEY",
    "FACTORY_PROGRESS_STORE_SERVICE_KEY",
    "apply_factory_progress_external_consumption",
    "build_factory_progress_consumer",
    "get_factory_progress_state",
    "get_factory_progress_store",
    "init_factory_progress_store",
    "invalidate_factory_non_instant_calibration",
    "invalidate_factory_progress_on_human_yield",
    "invalidate_factory_progress_on_restart",
    "persist_factory_progress_state",
    "resolve_earliest_factory_claim_ms",
    "resolve_effective_crafted_instant_items",
    "resolve_factory_progress_state",
    "set_factory_progress_state",
    "set_factory_progress_store",
]
