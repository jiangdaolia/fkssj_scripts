"""基地居民随机事件能力声明模块（`island.choiceEvent`）。

职责边界：
- 声明托管台配置字段 `island.choiceEvent`（「基地 › 随机事件 · 自动处理」）的已实现能力状态（`connected`）；
- 基地居民二选一随机事件弹窗（如「发现海上资源补给」「居民想要离开」「偶遇幸存者」及其他居民事件）
  无需独立定时轮询任务，由 `HudGate` P2f 与外海漂浮物巡航弹窗处理器共享
  `backend.vision.choice_event.detect_resident_choice_event` 即时完成零付费红线校验与安全决策。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseGameplayModule,
    ModuleDescriptor,
)

ISLAND_CHOICE_EVENT_MODULE_ID = "island.choiceEvent"


def is_choice_event_enabled(cfg_source: Any) -> bool:
    """只读判定 `island.choiceEvent` 自动处理开关是否开启。"""
    desired = getattr(cfg_source, "desired_config", None)
    if not isinstance(desired, Mapping):
        if isinstance(cfg_source, Mapping):
            desired = cfg_source
        elif hasattr(cfg_source, "get_config_slice"):
            island = cfg_source.get_config_slice("island")
            desired = {"island": island} if isinstance(island, Mapping) else {}
        else:
            desired = {}
    island = desired.get("island")
    if not isinstance(island, Mapping):
        return False
    return bool(island.get("choiceEvent", False))


class IslandChoiceEventModule(BaseGameplayModule):
    """基地居民随机事件被动处理能力声明模块（零额外调度轮询）。"""

    descriptor = ModuleDescriptor(
        module_id=ISLAND_CHOICE_EVENT_MODULE_ID,
        target_card="",
        domain="island",
        priority=45,
        demand_source=None,
        establishes_reservation=False,
        capability_status="connected",
        implemented_config_paths=("island.choiceEvent",),
    )

    units: tuple[AutonomousTaskUnit, ...] = ()


__all__ = [
    "ISLAND_CHOICE_EVENT_MODULE_ID",
    "IslandChoiceEventModule",
    "is_choice_event_enabled",
]
