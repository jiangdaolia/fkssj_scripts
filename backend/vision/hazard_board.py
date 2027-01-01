"""Layer A 在场付费区实时风险公告板（视觉管线发布 -> 输入驱动动态硬阻断，ADR-0013 / #363）。

职责单一且零内部依赖：
- 定义 `LAYER_A_SCENE_HAZARD_KINDS` 与不可变 `LiveLayerAHazard` 矩形；
- 维护线程安全的 `LayerAHazardBoard` 共享公告板：视觉管线发布最新帧检出的 Layer A 在场付费区，
  输入驱动对任何点击（普通 / 模态证明 / 强上下文证明）先查询公告板，命中即硬阻断。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Sequence

LAYER_A_SCENE_HAZARD_KINDS: tuple[str, ...] = (
    "refugee_item_diamond_buy",  # 解救难民物品来源子卡 `购买 💎`
    "fleet_select_repair_speedup",  # `选择舰队` 右侧 `维修` / `>>` 加速列
    "march_ring_speedup",  # 行军圆环 `加速`
    "fleet_repair_button",  # `远征舰队详情` 等面板内 `维修` 按钮
    "homeland_top_diamond_bar",  # 家园工坊顶栏钻石区
    "homeland_bottom_sell_delete",  # 家园工坊底部卖出/红色删除按钮
    "homeland_vip_auto_merge",  # 家园工坊左下自动合成 VIP 按钮
    "homeland_shop_diamond_zone",  # 家园工坊商店钻石特惠/热卖区
    "homeland_stamina_diamond_row",  # 家园工坊购买体力 100 钻行
    "homeland_stamina_cash_pack",  # 家园工坊购买体力 3 元现金礼包横幅
    "homeland_warehouse_expand_diamond",  # 家园工坊仓库 500 钻扩格按钮
    "homeland_diamond_bubble",  # 家园工坊棋盘或弹窗中的钻石泡泡
)


@dataclass(frozen=True)
class LiveLayerAHazard:
    """当前实时帧中正向识别到的 Layer A 在场付费区矩形。"""

    kind: str
    x1: int
    y1: int
    x2: int
    y2: int
    frame_id: str = ""
    detail: str = ""

    @property
    def zone_name(self) -> str:
        return f"layer_a:{self.kind}"

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class LayerAHazardBoard:
    """视觉管线最近一次 Layer A 在场付费区识别结果的共享公告板。

    输入驱动对任何点击（普通 / 模态证明 / 强上下文证明）均先查询公告板，命中即硬阻断；
    公告内容保持到下一次对新帧的识别覆盖为止（宁可多拦，绝不漏拦）。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame_id: str | None = None
        self._hazards: tuple[LiveLayerAHazard, ...] = ()

    def publish(self, frame_id: str, hazards: Sequence[LiveLayerAHazard]) -> None:
        with self._lock:
            self._frame_id = str(frame_id)
            self._hazards = tuple(hazards)

    @property
    def frame_id(self) -> str | None:
        return self._frame_id

    def snapshot(self) -> tuple[LiveLayerAHazard, ...]:
        with self._lock:
            return self._hazards

    def check(self, x: float, y: float) -> LiveLayerAHazard | None:
        for hazard in self.snapshot():
            if hazard.contains(x, y):
                return hazard
        return None


__all__ = [
    "LAYER_A_SCENE_HAZARD_KINDS",
    "LayerAHazardBoard",
    "LiveLayerAHazard",
]
