"""执行引擎默认运行期装配入口（ADR-0039）。

将调度内核（`backend/engine/core/`）与玩法模块（`backend/engine/modules/`）的运行期装配收口到
引擎顶层，避免内核直接依赖或导入具体玩法业务模块。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from backend.engine.core.fact_store import (
    BUILTIN_HUD_BASELINE_PROVIDER_ID,
    FactProvider,
    FactStore,
)
from backend.engine.core.registry import ModuleRegistry


def build_default_fact_store(
    *,
    day_key: str = "",
    epoch: str = "",
    clock_fn: Callable[[], int] | None = None,
    registry: ModuleRegistry | None = None,
    extra_providers: Iterable[FactProvider] = (),
) -> FactStore:
    """装配默认运行期 `FactStore`：汇聚注册表模块提供者、注入基地零点击 HUD 提供者并追加外部提供者。"""
    from backend.engine.modules.island.hud_facts import HudBaselineFactProvider

    store = FactStore(day_key=day_key, epoch=epoch, clock_fn=clock_fn)
    if registry is not None:
        store.register_providers(registry.fact_providers())
    if BUILTIN_HUD_BASELINE_PROVIDER_ID not in store.registered_provider_ids():
        store.register_provider(HudBaselineFactProvider())
    store.register_providers(extra_providers)
    return store


__all__ = [
    "build_default_fact_store",
]
