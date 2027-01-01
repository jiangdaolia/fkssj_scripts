"""执行引擎核心契约 L0：基础类型别名、运行子状态文案与前置事实模型（ADR-0014 / ADR-0040）。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping

# 运行期上下文前向契约别名（消除 contracts <-> context 循环依赖；由 core/context.py 承载具体实现）
ExecutionContextLike = Any

DemandSwitchResolver = Callable[[Mapping[str, Any]], bool]

# 真实执行引擎运行子状态权威中文文案映射（ADR-0040 单一真值源）
REAL_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
    "error": "安全熔断停机",
    "stopped": "已停止托管",
}


def normalize_implemented_config_paths(
    raw_paths: Any, *, owner: str
) -> tuple[str, ...]:
    """归一化精确叶子配置路径声明（ADR-0029），严格解耦于热重载 watched_config_paths。"""
    if raw_paths is None:
        return ()
    if isinstance(raw_paths, (str, bytes)):
        items: Iterable[Any] = (raw_paths,)
    elif isinstance(raw_paths, Iterable):
        items = raw_paths
    else:
        raise TypeError(
            f"{owner}.implemented_config_paths 必须为字符串或字符串可迭代对象: {raw_paths!r}"
        )
    normalized: list[str] = []
    for entry in items:
        if not isinstance(entry, str):
            raise TypeError(
                f"{owner}.implemented_config_paths 仅允许精确点分字符串路径（禁止元组前缀）: {entry!r}"
            )
        clean = entry.strip()
        if not clean or any(ch.isspace() for ch in clean):
            raise ValueError(
                f"{owner}.implemented_config_paths 不允许空字符串或空白字符: {entry!r}"
            )
        if clean.startswith("@"):
            raise ValueError(
                f"{owner}.implemented_config_paths 禁止直接声明虚拟折叠开关 {clean!r}（由解析器自动聚合）"
            )
        if clean.startswith(".") or clean.endswith(".") or ".." in clean:
            raise ValueError(
                f"{owner}.implemented_config_paths 包含非法点分路径: {entry!r}"
            )
        if clean not in normalized:
            normalized.append(clean)
    return tuple(normalized)


class FactScope(str, Enum):
    """前置事实（Fact）失效作用域（ADR-0014）。"""

    WAVE = "wave"
    DAILY = "daily"


@dataclass(frozen=True)
class FactRequirement:
    """调度任务对某条前置事实的声明式依赖（支持硬依赖与软依赖）。"""

    fact_key: str
    hard: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        clean_key = str(self.fact_key or "").strip()
        if not clean_key or any(ch.isspace() for ch in clean_key):
            raise ValueError(
                f"FactRequirement.fact_key 必须为非空无空白标识符: {self.fact_key!r}"
            )
        object.__setattr__(self, "fact_key", clean_key)
        object.__setattr__(self, "hard", bool(self.hard))
        object.__setattr__(self, "description", str(self.description or "").strip())


@dataclass(frozen=True)
class FactProvision:
    """调度任务或内置提供者产出的前置事实声明。"""

    fact_key: str
    scope: FactScope = FactScope.WAVE
    description: str = ""

    def __post_init__(self) -> None:
        clean_key = str(self.fact_key or "").strip()
        if not clean_key or any(ch.isspace() for ch in clean_key):
            raise ValueError(
                f"FactProvision.fact_key 必须为非空无空白标识符: {self.fact_key!r}"
            )
        scope_val = (
            self.scope
            if isinstance(self.scope, FactScope)
            else FactScope(str(self.scope))
        )
        object.__setattr__(self, "fact_key", clean_key)
        object.__setattr__(self, "scope", scope_val)
        object.__setattr__(self, "description", str(self.description or "").strip())


@dataclass(frozen=True)
class FactRecord:
    """前置事实账本（FactStore）中的结构化带作用域状态真值记录。"""

    fact_key: str
    scope: FactScope
    value: Any
    producer_task_id: str = ""
    observed_at_ms: int = 0
    day_key: str = ""
    epoch: str = ""
    revision: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean_key = str(self.fact_key or "").strip()
        if not clean_key or any(ch.isspace() for ch in clean_key):
            raise ValueError(
                f"FactRecord.fact_key 必须为非空无空白标识符: {self.fact_key!r}"
            )
        scope_val = (
            self.scope
            if isinstance(self.scope, FactScope)
            else FactScope(str(self.scope))
        )
        rev = int(self.revision)
        if rev < 1:
            raise ValueError(f"FactRecord.revision 必须 >= 1: {self.revision!r}")
        object.__setattr__(self, "fact_key", clean_key)
        object.__setattr__(self, "scope", scope_val)
        object.__setattr__(
            self, "producer_task_id", str(self.producer_task_id or "").strip()
        )
        object.__setattr__(self, "observed_at_ms", int(self.observed_at_ms))
        object.__setattr__(self, "day_key", str(self.day_key or "").strip())
        object.__setattr__(self, "epoch", str(self.epoch or "").strip())
        object.__setattr__(self, "revision", rev)
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))


__all__ = [
    "DemandSwitchResolver",
    "ExecutionContextLike",
    "FactProvision",
    "FactRecord",
    "FactRequirement",
    "FactScope",
    "REAL_STATUS_LABELS",
    "normalize_implemented_config_paths",
]
