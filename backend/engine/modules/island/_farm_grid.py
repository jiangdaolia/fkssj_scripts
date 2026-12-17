"""零拖动 1 号田锚定、HUD 复位换排与固定邻格偏移步进状态模型（ADR-0017）。

核心契约：
1. 农田固定每排 4 块（东北→西南：`1→2→3→4`、`5→6→7→8`、`9→10→11→12`），满排后新排向西北外扩；
2. 装备厂 HUD 复位后零拖动直点固定 1 号田锚点 `(235, 1185)`，游戏自动将选中田块精确吸附至 `(447, 875)`；
3. 同排顺序步进仅点西南邻格 `SW (298, 965)`（最多 4 格）；每换一排均先经装备厂 HUD 复位回到 1 号田，
   再沿西北邻格 `NW (298, 785)` 步进 `col_idx` 次直达该排排头（`5`、`9`、`13`...），彻底消除跨屏拖拽惯性与累计误差；
4. 步进前先检干净主界面上目标邻格附近是否已出现未解锁资源升级胶囊，步进后结合锁田文案/非农田面安全终止遍历；
5. 全程 3 个固定点 `(235, 1185)`、`SW (298, 965)`、`NW (298, 785)` 均远离 10 类付费硬黑名单与两侧边栏。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island._farm_vision import (
    FARM_MAX_COLUMNS,
    FARM_NEIGHBOR_NW_PT,
    FARM_NEIGHBOR_SW_PT,
    FARM_PLOT1_ANCHOR_PT,
    FARM_PLOTS_PER_COLUMN,
    has_locked_plot_cost_capsules,
)

PlotStatus = Literal[
    "unknown",
    "empty",
    "growing",
    "mature_full_blocked",
    "planted",
    "locked",
]


@dataclass
class FarmLatticePlot:
    """按游戏自然解锁编号 `(col, row_in_col)` 索引的单块农田状态记录。

    `plot_num` 为 1-based 自然编号：`1,2,3,4`（第 0 排）、`5,6,7,8`（第 1 排）、`9,10,11,12`（第 2 排）...
    """

    plot_num: int
    col: int
    row_in_col: int
    status: PlotStatus = "unknown"
    crop_name: str = ""
    remaining_s: int = 0


@dataclass
class FarmLatticeState:
    """同波次农田零拖动邻格步进状态表（由 `harvest` 建账，供 `replant` 精准按需补种）。"""

    plots_per_column: int = FARM_PLOTS_PER_COLUMN
    max_columns: int = FARM_MAX_COLUMNS
    plots: dict[int, FarmLatticePlot] = field(default_factory=dict)
    locked_plot_num: int | None = None

    def get_or_create(self, col: int, row_in_col: int) -> FarmLatticePlot:
        plot_num = col * self.plots_per_column + row_in_col + 1
        existing = self.plots.get(plot_num)
        if existing is not None:
            return existing
        rec = FarmLatticePlot(plot_num=plot_num, col=col, row_in_col=row_in_col)
        self.plots[plot_num] = rec
        return rec

    def mark_locked(self, col: int, row_in_col: int) -> None:
        plot_num = col * self.plots_per_column + row_in_col + 1
        self.locked_plot_num = plot_num
        rec = self.plots.get(plot_num)
        if rec is not None:
            rec.status = "locked"

    def unlocked_plots(self) -> list[FarmLatticePlot]:
        return [
            self.plots[k]
            for k in sorted(self.plots.keys())
            if self.plots[k].status != "locked"
        ]

    def empty_plots(self) -> list[FarmLatticePlot]:
        return [p for p in self.unlocked_plots() if p.status == "empty"]

    def growing_plots(self) -> list[FarmLatticePlot]:
        return [p for p in self.unlocked_plots() if p.status == "growing"]

    def growing_yield_by_crop(self, yield_per_plot: int = 5) -> dict[str, int]:
        out: dict[str, int] = {}
        yp = max(1, int(yield_per_plot))
        for p in self.growing_plots():
            if p.crop_name:
                out[p.crop_name] = out.get(p.crop_name, 0) + yp
        return out

    def columns_with_empty_plots(self) -> list[int]:
        """按排号升序返回所有包含待播空地的排索引（供 `replant` 跳过无空地的整排）。"""
        cols = sorted({p.col for p in self.empty_plots()})
        return cols

    def empty_rows_in_column(self, col: int) -> list[int]:
        """返回指定排内所有已知空地的行内偏移（0..3 升序）。"""
        return sorted(p.row_in_col for p in self.empty_plots() if p.col == col)


def is_live_lattice_walk_supported(ctx: TaskExecutionContext | CycleContext) -> bool:
    """判断当前上下文是否启用实机零拖动邻格步进协议（固定 `_frames` 离线桩默认保持兼容回退）。"""
    ports = getattr(ctx, "ports", None)
    if ports is None:
        return False
    if bool(ctx.get_module_output("_farm_force_lattice_walk")):
        return True
    if hasattr(ports.window, "_frames"):
        return False
    return True


def is_neighbor_target_locked_on_hud(
    hud_frame_bgr: np.ndarray | None,
    target_pt: tuple[float, float],
) -> bool:
    """在点击下一个邻格前，预检干净主界面该位置上方是否已出现未解锁农田资源消耗胶囊。"""
    if hud_frame_bgr is None or hud_frame_bgr.ndim != 3 or hud_frame_bgr.size == 0:
        return False
    fh, fw = hud_frame_bgr.shape[:2]
    tx, ty = int(round(target_pt[0])), int(round(target_pt[1]))
    # 实机标定（#125/PR#132 041 帧）：3 条深底绿/红字资源胶囊覆及目标中心偏下至 ty+85，
    # 实测 8 号锁田 dark=0.331(True)，其余 8 处已解锁空地/熟田/海面均 dark<=0.001(False)
    cap_roi = (
        max(0, tx - 65),
        max(0, ty - 70),
        min(fw, tx + 75),
        min(fh, ty + 85),
    )
    return has_locked_plot_cost_capsules(hud_frame_bgr, cap_roi)


__all__ = [
    "FARM_MAX_COLUMNS",
    "FARM_NEIGHBOR_NW_PT",
    "FARM_NEIGHBOR_SW_PT",
    "FARM_PLOT1_ANCHOR_PT",
    "FARM_PLOTS_PER_COLUMN",
    "FarmLatticePlot",
    "FarmLatticeState",
    "PlotStatus",
    "is_live_lattice_walk_supported",
    "is_neighbor_target_locked_on_hud",
]
