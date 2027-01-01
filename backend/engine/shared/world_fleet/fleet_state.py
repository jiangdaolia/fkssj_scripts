"""世界舰队观测数据模型、会话（epoch）惰性战力缓存与诚实快照投影（Issue #104）。

- `WorldFleetStatus`：世界大地图零弹窗读数（左下「我的舰队」各槽三态 + 顶栏粗汽油）；
- `FleetSelectSnapshot`：`选择舰队` 弹窗同屏读数（各行精确战力 / 状态 / 复选框 + 底部精确汽油）；
- `FleetIntelCache`：按会话缓存各舰队精确战力与精确汽油，每次正常打开选队窗同屏全量覆写；新会话自动失效；
- `build_fleet_snapshot_items`：投影为 `world.fleet.data.current` 扁平数组（耐久未采集留 `None`，战力未读留 `None`）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from backend.engine.shared.world_fleet.fleet_ocr import format_power_text
from backend.engine.shared.world_fleet.fleet_solver import FleetCandidate, FleetState

_CN_ORDINALS: tuple[str, ...] = ("一", "二", "三", "四", "五", "六")


def default_fleet_name(index: int) -> str:
    i = int(index)
    return f"舰队{_CN_ORDINALS[i]}" if 0 <= i < len(_CN_ORDINALS) else f"舰队{i + 1}"


class CheckboxState(str, Enum):
    CHECKED = "checked"
    UNCHECKED = "unchecked"
    HIDDEN = "hidden"  # 行军 / 忙碌舰队隐藏复选框


@dataclass(frozen=True)
class FleetSlot:
    """「我的舰队」条单槽实时状态（`march_remaining_s` 仅行军态有值）。"""

    index: int
    state: FleetState
    march_remaining_s: int | None = None


@dataclass(frozen=True)
class WorldFleetStatus:
    frame_id: str
    slots: tuple[FleetSlot, ...]
    coarse_gasoline: int | None

    @property
    def slot_states(self) -> tuple[FleetState, ...]:
        return tuple(slot.state for slot in self.slots)

    @property
    def idle_count(self) -> int:
        return sum(1 for slot in self.slots if slot.state is FleetState.IDLE)


@dataclass(frozen=True)
class FleetSelectRow:
    index: int
    name: str
    power: int | None
    state: FleetState
    checkbox: CheckboxState
    march_remaining_s: int | None = None
    durability_ratio: float | None = None

    def as_candidate(self) -> FleetCandidate:
        return FleetCandidate(index=self.index, power=self.power, state=self.state)


@dataclass(frozen=True)
class FleetSelectSnapshot:
    frame_id: str
    rows: tuple[FleetSelectRow, ...]
    gasoline_balance: int | None
    gasoline_cost: int | None
    gasoline_text: str = ""
    depart_pt: tuple[float, float] | None = None

    @property
    def checked_indices(self) -> tuple[int, ...]:
        return tuple(r.index for r in self.rows if r.checkbox is CheckboxState.CHECKED)

    def candidates(self) -> tuple[FleetCandidate, ...]:
        return tuple(r.as_candidate() for r in self.rows)


@dataclass(frozen=True)
class _CachedFleet:
    name: str
    power: int


class FleetIntelCache:
    """按会话（epoch）缓存舰队精确战力与精确汽油；观测到新 epoch 即整体失效。"""

    def __init__(self) -> None:
        self._epoch: str | None = None
        self._fleets: dict[int, _CachedFleet] = {}
        self._gasoline: int | None = None
        self._updated_at_ms: int | None = None

    def _bind(self, epoch: str) -> None:
        if self._epoch != str(epoch):
            self.invalidate()
            self._epoch = str(epoch)

    def invalidate(self) -> None:
        self._fleets = {}
        self._gasoline = None
        self._updated_at_ms = None

    def overwrite_from_fleet_select(self, epoch: str, snapshot: FleetSelectSnapshot, *, now_ms: int) -> None:
        self._bind(epoch)
        self._fleets = {
            row.index: _CachedFleet(name=row.name, power=int(row.power))
            for row in snapshot.rows
            if row.power is not None
        }
        self._gasoline = snapshot.gasoline_balance
        self._updated_at_ms = int(now_ms)

    def powers(self, epoch: str) -> dict[int, int]:
        self._bind(epoch)
        return {i: f.power for i, f in self._fleets.items()}

    def names(self, epoch: str) -> dict[int, str]:
        self._bind(epoch)
        return {i: f.name for i, f in self._fleets.items()}

    def gasoline(self, epoch: str) -> int | None:
        self._bind(epoch)
        return self._gasoline

    def updated_at_ms(self, epoch: str) -> int | None:
        self._bind(epoch)
        return self._updated_at_ms


def _format_mmss(seconds: int) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def build_fleet_snapshot_items(
    status: WorldFleetStatus | None,
    cache: FleetIntelCache,
    *,
    epoch: str,
) -> list[dict[str, Any]]:
    """投影 `world.fleet.data.current` 扁平数组；无世界读数时返回空数组（由上层区分 `known`）。"""
    if status is None:
        return []
    powers = cache.powers(epoch)
    names = cache.names(epoch)
    items: list[dict[str, Any]] = []
    for slot in status.slots:
        power = powers.get(slot.index)
        movement = (
            f"行军 {_format_mmss(slot.march_remaining_s)}"
            if slot.state is FleetState.MARCHING and slot.march_remaining_s is not None
            else None
        )
        items.append(
            {
                "id": f"fleet-{slot.index + 1}",
                "name": names.get(slot.index) or default_fleet_name(slot.index),
                "power": power,
                "powerText": format_power_text(power),
                "durability": None,
                "maxDurability": None,
                "state": slot.state.value,
                "movement": movement,
            }
        )
    return items


__all__ = [
    "CheckboxState",
    "FleetIntelCache",
    "FleetSelectRow",
    "FleetSelectSnapshot",
    "FleetSlot",
    "WorldFleetStatus",
    "build_fleet_snapshot_items",
    "default_fleet_name",
]
