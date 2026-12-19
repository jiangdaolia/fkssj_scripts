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

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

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
from backend.engine.modules.island._supply_helpers import raise_if_interrupted
from backend.vision.ports import CapturedFrame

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
    observed_at_ms: int = 0
    mature_at_ms: int | None = None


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

    def earliest_mature_at_ms(self) -> int | None:
        """返回所有在田生长/新种地块中已知的最早成熟毫秒时间戳；无有效倒计时返回 None。"""
        candidates = [
            int(p.mature_at_ms)
            for p in self.unlocked_plots()
            if p.status in ("growing", "planted")
            and p.mature_at_ms is not None
            and int(p.mature_at_ms) > 0
        ]
        return min(candidates) if candidates else None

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


@dataclass(frozen=True)
class PreopenedEmptyPlot:
    """补探阶段已打开且保持在屏的空地上下文（供 `replant` 原地开种，避免重复点开）。"""

    col: int
    row_in_col: int
    frame: CapturedFrame
    parsed: dict[str, Any]


async def walk_lattice_empty_plots(
    ctx: TaskExecutionContext,
    *,
    lattice_map: FarmLatticeState,
    label_prefix: str,
    enter_col_head: Callable[..., tuple[str, CapturedFrame | None, dict[str, Any] | None]],
    step_sw: Callable[..., tuple[str, CapturedFrame | None, dict[str, Any] | None]],
    close_panel: Callable[..., bool],
    clear_last_frame: Callable[[], None],
    on_empty_plot: Callable[
        [int, int, CapturedFrame, dict[str, Any]],
        Awaitable[tuple[CapturedFrame | None, bool]],
    ],
    should_stop: Callable[[], bool] | None = None,
    preopened: PreopenedEmptyPlot | None = None,
    mark_locked_on_end: bool = True,
) -> PreopenedEmptyPlot | None:
    """共享零拖动晶格空地遍历与规范退场核心（供补探首块空地与 `replant` 逐块混种共用，CODING_STANDARDS #3）。

    返回未被消费的 `preopened`（调用方若非 None 须负责关闭），正常遍历或已被接管后返回 `None`。
    """
    has_known_empty_map = bool(lattice_map.empty_plots())
    target_cols = (
        lattice_map.columns_with_empty_plots()
        if has_known_empty_map
        else list(range(FARM_MAX_COLUMNS))
    )
    pending_preopened = preopened
    if pending_preopened is not None:
        pre_col = int(pending_preopened.col)
        if pre_col in target_cols:
            target_cols = [pre_col] + [c for c in target_cols if c != pre_col]
        else:
            target_cols = [pre_col] + list(target_cols)

    stopped_by_callback = False
    for col in target_cols:
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if should_stop is not None and should_stop():
            break

        known_rows_in_col = (
            set(lattice_map.empty_rows_in_column(col))
            if has_known_empty_map
            else None
        )
        max_row_in_col = (
            max(known_rows_in_col)
            if known_rows_in_col
            else (FARM_PLOTS_PER_COLUMN - 1)
        )

        if pending_preopened is not None and col == int(pending_preopened.col):
            start_row = int(pending_preopened.row_in_col)
            state = "empty"
            frame: CapturedFrame | None = pending_preopened.frame
            parsed: dict[str, Any] | None = pending_preopened.parsed
            pending_preopened = None
            if known_rows_in_col is not None:
                known_rows_in_col = set(known_rows_in_col) | {start_row}
                max_row_in_col = max(max_row_in_col, start_row)
        else:
            start_row = 0
            head_is_transit = (
                known_rows_in_col is not None and 0 not in known_rows_in_col
            )
            state, frame, parsed = enter_col_head(
                ctx,
                col=col,
                label_prefix=label_prefix,
                target_transit_only=head_is_transit,
            )
            if state not in ("mature", "empty", "growing") or frame is None:
                if mark_locked_on_end:
                    lattice_map.mark_locked(col, 0)
                if not has_known_empty_map:
                    break
                continue

        open_frame: CapturedFrame | None = frame
        reached_col_end = False

        for row_in_col in range(start_row, max_row_in_col + 1):
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            if should_stop is not None and should_stop():
                break

            plot_num = col * FARM_PLOTS_PER_COLUMN + row_in_col + 1
            if row_in_col > start_row:
                step_is_transit = (
                    known_rows_in_col is not None
                    and row_in_col not in known_rows_in_col
                )
                state, frame, parsed = step_sw(
                    ctx,
                    current_frame=open_frame,
                    label=f"{label_prefix}:plot_{plot_num}",
                    transit_only=step_is_transit,
                )
                open_frame = frame
                if state not in ("mature", "empty", "growing") or frame is None:
                    if mark_locked_on_end:
                        lattice_map.mark_locked(col, row_in_col)
                    open_frame = None
                    reached_col_end = True
                    break

            if known_rows_in_col is not None and row_in_col not in known_rows_in_col:
                continue
            if state != "empty" or frame is None or parsed is None:
                continue

            open_frame, stop_now = await on_empty_plot(col, row_in_col, frame, parsed)
            if stop_now:
                stopped_by_callback = True
                break

        if open_frame is not None:
            close_panel(ctx, open_frame, label=f"{label_prefix}:col{col}_close")
            clear_last_frame()
        if stopped_by_callback or (reached_col_end and not has_known_empty_map):
            break

    return pending_preopened


async def probe_first_empty_plot_seed_tray(
    ctx: TaskExecutionContext,
    *,
    prior_lattice: FarmLatticeState | None,
    enter_col_head: Callable[..., tuple[str, CapturedFrame | None, dict[str, Any] | None]],
    step_sw: Callable[..., tuple[str, CapturedFrame | None, dict[str, Any] | None]],
    close_panel: Callable[..., bool],
    clear_last_frame: Callable[[], None],
    invalidate_camera: Callable[[], None],
) -> PreopenedEmptyPlot | None:
    """复走共享晶格步进打开首块空地并保持该面板在屏，供 `replant` 实读 3×6 托盘并原地开种。"""
    lattice_map = (
        prior_lattice
        if isinstance(prior_lattice, FarmLatticeState)
        else FarmLatticeState(
            plots_per_column=FARM_PLOTS_PER_COLUMN,
            max_columns=FARM_MAX_COLUMNS,
        )
    )
    found: PreopenedEmptyPlot | None = None

    async def _capture_first_empty(
        col: int,
        row_in_col: int,
        frame: CapturedFrame,
        parsed: dict[str, Any],
    ) -> tuple[CapturedFrame | None, bool]:
        nonlocal found
        found = PreopenedEmptyPlot(
            col=col, row_in_col=row_in_col, frame=frame, parsed=parsed
        )
        # 返回 None 保留该空地面板打开供调用方原地开种（或复算仍无计划时由调用方统一关闭）
        return None, True

    await walk_lattice_empty_plots(
        ctx,
        lattice_map=lattice_map,
        label_prefix="task:farm_replant_probe",
        enter_col_head=enter_col_head,
        step_sw=step_sw,
        close_panel=close_panel,
        clear_last_frame=clear_last_frame,
        on_empty_plot=_capture_first_empty,
        mark_locked_on_end=False,
    )
    if found is None:
        invalidate_camera()
    return found


__all__ = [
    "FARM_MAX_COLUMNS",
    "FARM_NEIGHBOR_NW_PT",
    "FARM_NEIGHBOR_SW_PT",
    "FARM_PLOT1_ANCHOR_PT",
    "FARM_PLOTS_PER_COLUMN",
    "FarmLatticePlot",
    "FarmLatticeState",
    "PlotStatus",
    "PreopenedEmptyPlot",
    "is_live_lattice_walk_supported",
    "is_neighbor_target_locked_on_hud",
    "probe_first_empty_plot_seed_tray",
    "walk_lattice_empty_plots",
]
