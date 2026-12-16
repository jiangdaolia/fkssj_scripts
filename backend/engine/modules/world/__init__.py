"""世界（world）玩法域模块包。

共享世界导航与舰队调度底座（Issue #104 / ADR-0013），供联盟情报、硅矿、海盗、资源地、世界 BOSS 等世界玩法复用：
- `WorldNavigator`：基地一步进海图正交验真、海图图钉强证明选中、幂等规范撤退、绿勾角标探针；
- `WorldFleetService`：世界零弹窗舰队三态 / 粗汽油读数、选队窗同屏精确读数与会话缓存、三类派兵求解、
  选队防误耗双保险出征、未标定安全降级的挖矿召回扩展口、诚实舰队快照投影。
"""

from backend.engine.modules.world.fleet_service import DispatchOutcome, RecallAssessment, WorldFleetService
from backend.engine.modules.world.fleet_solver import (
    DispatchKind,
    DispatchMission,
    DispatchPlan,
    FleetState,
    PrecheckVerdict,
)
from backend.engine.modules.world.fleet_state import (
    CheckboxState,
    FleetSelectRow,
    FleetSelectSnapshot,
    FleetSlot,
    WorldFleetStatus,
)
from backend.engine.modules.world.navigator import PinSelection, RadarEntry, WithdrawReport, WorldNavigator

__all__ = [
    "CheckboxState",
    "DispatchKind",
    "DispatchMission",
    "DispatchOutcome",
    "DispatchPlan",
    "FleetSelectRow",
    "FleetSelectSnapshot",
    "FleetSlot",
    "FleetState",
    "PinSelection",
    "PrecheckVerdict",
    "RadarEntry",
    "RecallAssessment",
    "WithdrawReport",
    "WorldFleetService",
    "WorldFleetStatus",
    "WorldNavigator",
]
