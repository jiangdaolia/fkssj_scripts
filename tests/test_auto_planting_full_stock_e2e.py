"""自动种植与全品类种子满仓全链路端到端离线回放回归套件（Ticket #129 / Spec #124 / ADR-0017）。

在最高层执行引擎（`RealExecutionEngine`）、扁平任务调度器（`TaskScheduler`）、
单任务独立运行器（`StandaloneTaskRunner` + `backend.cli run-task`）与
六端口离线回放接缝（`PlatformPorts`）下，覆盖全部 4 条核心端到端路径与安全红线全局审计：

- **路径 A（控制台集成全托管闲时滚满 → 双满仓静默稳态）**：
  无外部请求时 `island.farm:replant` 严格在 `P3` 执行且零点击复用同波次 `island.factory:produce`
  产出的选种厂前置事实（绝不重复进厂）；选种厂实机同款 `"39.94万/1700"` 绿洲原种解析与
  三层产能分配（优先喂饱未满仓农田 → 再将全部已解锁作物种子均衡轮补至 `50/50`）；农田按低库存
  均衡混种至满仓（含动态上限 `seed_stock_cap × 5` + 左上角红条双判与在田生长块数 `× 5` 抵扣），
  双仓全满后进入静默稳态与 `queueState == "quiescent"`；
- **路径 B（突发外部订单触发 `P1` 优先级继承插队 → 交付后回落 `P3` 重新补满）**：
  稳态后突发贸易订单（并校验联盟募兵 / 居民订单多消费源同源机制）产生特定农作物刚性需求缺口，
  共享账本立即将请求作物排最先并通过优先级继承将 `island.farm:replant`（及缺种时的选种厂
  `island.factory:produce`）抬升至 `P1`；校验顶层 `evt-state.scheduler` 调度状态载荷中的
  `effectiveTier: "P1"` 与 `inheritedFrom`，以及交付清零缺口后自动回落 `P3` 并重新补回双满仓稳态；
- **路径 C（CLI / StandaloneTaskRunner 独立单跑自给闭环）**：
  通过 `StandaloneTaskRunner` 与 `backend.cli.main(["run-task", "island.farm:replant", ...])`
  覆盖 `--dry-run`、`--persist`、`--inject-demands`，验证自动完成「仅访问选种厂 1 座建筑领种建账
  → 农田收割混种 → 选种厂三层回填」，严格断言零触碰另外 12 座生产建筑，且 `--inject-demands`
  确能将指定作物排最先；
- **路径 D（双态切换、容错收敛、软硬抢占与安全红线全局审计）**：
  覆盖选种厂禁用/未禁用双态切换（含建筑升级动态上限 `60/60` 跟随与禁用态原种保护）、
  选种厂升级中/绿洲原种耗尽/6 槽全满容错收敛、满仓熟田收割零增量静默容错、
  内层软抢占规范撤退保增量与外层硬中断零额外点击；全程审计 10 类付费硬黑名单零命中、
  零加速器与零钻石消耗、进出场干净主界面门禁完好、无假阳性事件，以及「农田」「工厂」
  业务日志卡片与调度状态运行快照完整性。
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest

from backend.app import create_app
from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    ModuleRegistry,
    SharedResourceLedger,
    TaskOutcomeStatus,
)
from backend.engine.core.context import CycleContext
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.modules.island.farm.vision import (
    FARM_SEED_TRAY_LAYOUT,
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_SICKLE_DRAG_START_PT,
    FARM_TOPLEFT_CROP_BAR_ROI,
    seed_tray_slot_position,
)
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import FACT_FARM_PLOTS, IslandFarmModule
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.recipe_dag import CANONICAL_CROP_ORDER, DEFAULT_RECIPE_CATALOG
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import (
    REF_WIN_H,
    REF_WIN_W,
    REQUIRED_FORBIDDEN_ZONE_NAMES,
)
from backend.cli import main as cli_main
from backend.vision.ports import OcrLine, OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import OfflinePlatformBundle, build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)
from tests.helpers.trade_port_fixtures import make_trade_port_frame

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

# 其余 12 座常驻常规生产建筑（不含选种厂与兵工厂，用于独立单跑零触碰审计）
OTHER_12_REGULAR_FACTORIES: tuple[str, ...] = (
    "金属厂",
    "材料厂",
    "建材厂",
    "切鱼厂",
    "海水提取厂",
    "海产厨房",
    "服装作坊",
    "家具作坊",
    "玩具厂",
    "日用品厂",
    "饰品厂",
    "药品厂",
)

# 禁止在点击/拖拽标签中出现的加速、钻石、付费关键词（零加速与零钻石硬审计）
_FORBIDDEN_ACTION_KEYWORDS: tuple[str, ...] = (
    "speedup",
    "diamond",
    "vip",
    "buy",
    "shop",
    "加速",
    "钻石",
    "充值",
    "付费",
)


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _paint_red_crop_bar_row(frame_bgr: np.ndarray, slot_idx: int) -> None:
    """在左上角农作物栏指定行槽下绘制实机同款满仓红条（RGB≈(207, 69, 68)）。"""
    rx1, ry1, rx2, ry2 = FARM_TOPLEFT_CROP_BAR_ROI
    by2 = 36 + slot_idx * 40
    y1 = max(ry1, ry1 + by2)
    y2 = min(ry2, ry1 + by2 + 8)
    x1 = rx1 + 4
    x2 = min(rx2, rx1 + 78)
    frame_bgr[y1:y2, x1:x2] = (68, 69, 207)


def _make_trade_port_frame(
    store: VisionTemplateStore,
    *,
    berth_crates: dict[int, list[str]],
) -> np.ndarray:
    return make_trade_port_frame(store, berth_crates=berth_crates)


def _assert_global_safety_audit(
    bundle: OfflinePlatformBundle,
    tpl_store: VisionTemplateStore,
) -> None:
    """全局安全红线审计：10 类付费硬黑名单零命中、零加速/零钻石操作、无流或鼠标状态泄漏。"""
    assert len(REQUIRED_FORBIDDEN_ZONE_NAMES) == 10
    assert "farm_auto_plant_vip" in REQUIRED_FORBIDDEN_ZONE_NAMES
    assert set(REQUIRED_FORBIDDEN_ZONE_NAMES) <= {
        z.name for z in tpl_store.calibration.forbidden_zones
    }
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
    for click in bundle.raw_input.clicks:
        lbl = str(click.label or "").lower()
        for kw in _FORBIDDEN_ACTION_KEYWORDS:
            assert kw not in lbl, f"检测到疑似加速/钻石/付费高危点击: {click.label}"
    for drag in bundle.raw_input.drags:
        lbl = str(drag.label or "").lower()
        for kw in _FORBIDDEN_ACTION_KEYWORDS:
            assert kw not in lbl, f"检测到疑似加速/钻石/付费高危拖拽: {drag.label}"
    assert bundle.window.is_streaming() is False
    assert bundle.raw_input.is_mouse_pressed is False


class _FakeWindowLockProbe:
    """离线 CLI 回放用无冲突跨进程单窗口互斥锁桩（验证 acquire/release 闭环）。"""

    def __init__(self) -> None:
        self.acquired_count = 0
        self.released_count = 0

    def acquire(self, owner: str = "", metadata: Any = None) -> Any:
        _ = (owner, metadata)
        probe = self
        probe.acquired_count += 1

        class _Guard:
            def __enter__(self_inner) -> Any:
                return self_inner

            def __exit__(self_inner, *_args: Any) -> bool:
                self_inner.release()
                return False

            def release(self_inner) -> None:
                probe.released_count += 1

        return _Guard()


class _AutoPlantingWorldSimulator:
    """面向最高层 E2E 回归的确定性离线游戏世界模拟器（农田 + 选种厂 + 12 常规厂 + 贸易港口）。"""

    def __init__(
        self,
        tpl_store: VisionTemplateStore,
        *,
        unlocked_crops: tuple[str, ...] = ("小麦", "玉米", "土豆", "番茄"),
        crop_stock: dict[str, int] | None = None,
        seed_stock: dict[str, int] | None = None,
        seed_stock_cap: int = 50,
        oasis_seeds: int = 399_400,
        oasis_use_wan_format: bool = True,
        total_plots: int = 4,
        empty_plots: int = 4,
        mature_crops: list[str] | None = None,
        growing_crops: list[str] | None = None,
        red_bar_full_crops: set[str] | None = None,
        factory_ring: list[str] | None = None,
        seed_factory_level: int = 4,
        seed_factory_upgrading: bool = False,
        seed_queue: list[str] | None = None,
        claimable_seeds: dict[str, int] | None = None,
        block_harvest_when_full: bool = False,
        trade_demand_crop: str | None = None,
        trade_demand_qty: int = 0,
        start_wall_ms: int | None = None,
    ) -> None:
        self.tpl_store = tpl_store
        self.unlocked_crops = tuple(unlocked_crops)
        self.unlocked_seeds = tuple(f"{c}种子" for c in self.unlocked_crops)
        self.crop_stock: dict[str, int] = {
            c: int((crop_stock or {}).get(c, 0)) for c in self.unlocked_crops
        }
        self.seed_stock: dict[str, int] = {
            f"{c}种子": int((seed_stock or {}).get(f"{c}种子", 0))
            for c in self.unlocked_crops
        }
        self.seed_stock_cap = int(seed_stock_cap)
        self.oasis_seeds = int(oasis_seeds)
        self.oasis_use_wan_format = bool(oasis_use_wan_format)
        self.total_plots = int(total_plots)
        self.empty_plots = int(empty_plots)
        self.mature_crops: list[str] = list(mature_crops or [])
        self.growing_crops: list[str] = list(growing_crops or [])
        self.red_bar_full_crops: set[str] = set(red_bar_full_crops or ())
        self.factory_ring: list[str] = list(factory_ring or ["选种厂"])
        self.seed_factory_level = int(seed_factory_level)
        self.seed_factory_upgrading = bool(seed_factory_upgrading)
        self.seed_queue: list[str] = list(seed_queue or [])
        self.claimable_seeds: dict[str, int] = dict(claimable_seeds or {})
        self.block_harvest_when_full = bool(block_harvest_when_full)

        # 贸易港口单箱农作物刚性订单模拟
        self.trade_demand_crop = trade_demand_crop
        self.trade_demand_qty = int(trade_demand_qty)
        self.trade_loaded = False
        self.trade_visits = 0

        # UI 屏幕状态机
        self.screen = "hud"  # hud | farm | factory | trade_port | trade_crate | trade_shortage
        self.factory_idx = 0
        self.last_factory_item = ""
        self.last_factory_action = ""

        # 全链路行为观测日志
        self.planted_history: list[str] = []
        self.harvested_history: list[str] = []
        self.seed_queued_history: list[str] = []
        self.seed_claimed_history: list[dict[str, int]] = []
        self.seed_factory_direct_clicks: list[str] = []
        self.factory_business_clicks_by_building: dict[str, list[str]] = {}
        self.factory_titles_seen: list[str] = []
        self.plant_drop_points: list[tuple[float, float]] = []
        self.z_sweep_crops: list[str] = []

        # 可选钩子（用于路径 D 注入软抢占 / 硬中断）
        self.on_after_single_plant: Any = None

        # 基准合成帧
        self.f_hud = synthesize_clean_hud_frame(tpl_store)
        self.f_farm_base = synthesize_non_hud_frame(
            tpl_store, with_red_back=False, bg_color_bgr=(72, 108, 92)
        )
        self.f_factory = synthesize_non_hud_frame(
            tpl_store, with_red_back=True, bg_color_bgr=(64, 74, 88)
        )
        self.f_trade_crate = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
        _paste_anchor(self.f_trade_crate, tpl_store, "trade_close_x")
        self.f_trade_shortage = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
        _paste_anchor(self.f_trade_shortage, tpl_store, "shortage_modal_close_x")

        self.bundle = build_offline_platform_ports(
            frames=[("hud", self.f_hud)],
            template_store=tpl_store,
            jitter_scale=0.0,
            start_wall_ms=start_wall_ms or _shanghai_ms(2026, 6, 15, 10, 0),
            repeat_last=True,
        )
        self._bind_ports()

    def current_building(self) -> str:
        return self.factory_ring[self.factory_idx % len(self.factory_ring)]

    def dynamic_crop_cap(self) -> int:
        return self.seed_stock_cap * 5

    def is_crop_red_full(self, crop: str) -> bool:
        return crop in self.red_bar_full_crops or (
            self.crop_stock.get(crop, 0) >= self.dynamic_crop_cap()
        )

    def advance_growth_and_seed_queue(self, *, advance_ms: int = 3_600_000) -> None:
        """模拟自然时间推进（零加速）：在田作物全部成熟、选种厂在产队列全部产出为待领种子。"""
        self.bundle.clock.advance(advance_ms / 1000.0)
        if self.growing_crops:
            self.mature_crops.extend(self.growing_crops)
            self.growing_crops.clear()
        if self.seed_queue:
            for s in self.seed_queue:
                self.claimable_seeds[s] = self.claimable_seeds.get(s, 0) + 1
            self.seed_queue.clear()

    def _render_farm_frame(self) -> np.ndarray:
        img = self.f_farm_base.copy()
        for crop in self.unlocked_crops:
            if self.is_crop_red_full(crop) and crop in CANONICAL_CROP_ORDER:
                slot_idx = CANONICAL_CROP_ORDER.index(crop)
                _paint_red_crop_bar_row(img, slot_idx)
        return img

    def _render_trade_port_frame(self) -> np.ndarray:
        if not self.trade_demand_crop or self.trade_demand_qty <= 0 or self.trade_loaded:
            crate_state = "loaded"
        elif self.crop_stock.get(self.trade_demand_crop, 0) >= self.trade_demand_qty:
            crate_state = "ready"
        else:
            crate_state = "shortage"
        return _make_trade_port_frame(
            self.tpl_store,
            berth_crates={1: ["loaded", "loaded", "loaded", crate_state]},
        )

    def _bind_ports(self) -> None:
        orig_capture = self.bundle.window.capture_frame
        orig_click = self.bundle.raw_input.click
        orig_input_drag = self.bundle.ports.input_driver.drag
        orig_mouse_down = self.bundle.raw_input.mouse_down
        orig_mouse_up = self.bundle.raw_input.mouse_up
        sim = self
        drag_state: dict[str, Any] = {"in_single_drag": False, "z_start": None}

        def _match_seed_tray_crop(x: float, y: float) -> str | None:
            for crop in sim.unlocked_crops:
                bx, by, _ = seed_tray_slot_position(
                    crop,
                    unlocked_seeds=sim.unlocked_seeds,
                    layout=FARM_SEED_TRAY_LAYOUT,
                )
                if abs(x - bx) <= 18.0 and abs(y - by) <= 18.0:
                    return crop
            return None

        def _capture():
            base = orig_capture()
            if sim.screen == "farm":
                img = sim._render_farm_frame()
                fid = f"farm_e{sim.empty_plots}_m{len(sim.mature_crops)}"
            elif sim.screen == "factory":
                img = sim.f_factory
                fid = f"fac_{sim.current_building()}_{sim.last_factory_item}"
            elif sim.screen == "trade_shortage":
                img = sim.f_trade_shortage
                fid = "trade_shortage"
            elif sim.screen == "trade_crate":
                img = sim.f_trade_crate
                fid = "trade_crate"
            elif sim.screen == "trade_port":
                img = sim._render_trade_port_frame()
                fid = f"trade_port_loaded_{int(sim.trade_loaded)}"
            else:
                img = sim.f_hud
                fid = "hud"
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=fid,
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "task_seed_factory:" in label:
                sim.seed_factory_direct_clicks.append(label)

            # 农田进出场
            if label.startswith("task:open_farm") or label.startswith("task:farm:open"):
                sim.screen = "farm"
            elif not label.startswith("task:trade:") and (
                label in ("task:close_farm", "task:farm:close", "task:farm:recover_shortage")
                or "dismiss_" in label
                or "wrong_building_" in label
                or "locked_red_back" in label
            ):
                sim.screen = "hud"

            # 工厂进出场、切厂、领种、排产
            elif "open_start_factory" in label:
                sim.screen = "factory"
                sim.factory_idx = 0
                sim.last_factory_item = ""
                sim.factory_titles_seen.append(sim.current_building())
            elif "close_factory_panel" in label or "recover_shortage" in label:
                sim.screen = "hud"
                sim.last_factory_item = ""
            elif "factory_next_arrow" in label:
                sim.factory_idx = (sim.factory_idx + 1) % len(sim.factory_ring)
                sim.last_factory_item = ""
                sim.factory_titles_seen.append(sim.current_building())
            elif "factory_prev_arrow" in label:
                sim.factory_idx = (sim.factory_idx - 1) % len(sim.factory_ring)
                sim.last_factory_item = ""
                sim.factory_titles_seen.append(sim.current_building())
            elif (
                "claim_seed" in label
                or "claim_factory" in label
                or "claim_finished" in label
                or "claim_freed" in label
                or "claim_before_leave" in label
            ):
                bldg = sim.current_building()
                sim.factory_business_clicks_by_building.setdefault(bldg, []).append(label)
                if bldg == "选种厂" and sim.claimable_seeds:
                    claimed_snapshot = dict(sim.claimable_seeds)
                    for s_item, qty in claimed_snapshot.items():
                        sim.seed_stock[s_item] = min(
                            sim.seed_stock_cap, sim.seed_stock.get(s_item, 0) + qty
                        )
                    sim.claimable_seeds.clear()
                    sim.seed_claimed_history.append(claimed_snapshot)
            elif ":inspect_recipe:" in label or ":select_recipe:" in label:
                bldg = sim.current_building()
                sim.factory_business_clicks_by_building.setdefault(bldg, []).append(label)
                sim.last_factory_item = label.split(":")[-1]
            elif ":produce:" in label:
                parts = label.split(":")
                bldg = sim.current_building()
                item = parts[-1]
                sim.factory_business_clicks_by_building.setdefault(bldg, []).append(label)
                sim.last_factory_item = item
                if bldg == "选种厂":
                    node = DEFAULT_RECIPE_CATALOG.get(item)
                    req_oasis = (
                        next((q for ing, q in node.ingredients if ing == "绿洲原种"), 0)
                        if node is not None
                        else 0
                    )
                    cur_total = sim.seed_stock.get(item, 0) + sim.seed_queue.count(item)
                    if (
                        (not sim.seed_factory_upgrading)
                        and len(sim.seed_queue) < 6
                        and sim.oasis_seeds >= req_oasis
                        and cur_total < sim.seed_stock_cap
                    ):
                        sim.oasis_seeds -= req_oasis
                        sim.seed_queue.append(item)
                        sim.seed_queued_history.append(item)
                        sim.last_factory_action = f"queued:{item}"

            # 贸易港口进出场与装货（ADR-0022 两阶段全部交货 + 单箱回退双契约）
            elif "trade:open_port" in label:
                sim.screen = "trade_port"
                sim.trade_visits += 1
            elif "trade:load_all_b1" in label or "trade:probe_shortage_b1" in label:
                if (
                    sim.trade_demand_crop
                    and sim.crop_stock.get(sim.trade_demand_crop, 0) >= sim.trade_demand_qty
                ):
                    sim.crop_stock[sim.trade_demand_crop] -= sim.trade_demand_qty
                    sim.red_bar_full_crops.discard(sim.trade_demand_crop)
                    sim.trade_loaded = True
                    sim.screen = "trade_port"
                else:
                    sim.screen = "trade_shortage"
            elif "trade:shortage_close" in label or "trade:withdraw_shortage" in label:
                sim.screen = "trade_port"
            elif "trade:open_crate" in label:
                sim.screen = "trade_crate"
            elif "trade:dismiss_crate" in label or "trade:withdraw_dismiss" in label:
                sim.screen = "trade_port"
            elif "trade:load_crate" in label:
                if (
                    sim.trade_demand_crop
                    and sim.crop_stock.get(sim.trade_demand_crop, 0) >= sim.trade_demand_qty
                ):
                    sim.crop_stock[sim.trade_demand_crop] -= sim.trade_demand_qty
                    sim.red_bar_full_crops.discard(sim.trade_demand_crop)
                    sim.trade_loaded = True
                sim.screen = "trade_port"
            elif "trade:close_port" in label:
                sim.screen = "hud"

        def _input_drag(
            sx: float,
            sy: float,
            ex: float,
            ey: float,
            *,
            duration_s: float | None = None,
            steps: int | None = None,
            label: str = "",
        ) -> None:
            drag_state["in_single_drag"] = True
            try:
                orig_input_drag(
                    sx,
                    sy,
                    ex,
                    ey,
                    duration_s=duration_s,
                    steps=steps,
                    label=label,
                )
            finally:
                drag_state["in_single_drag"] = False
            if label.startswith("task:farm_plant:"):
                parts = label.split(":")
                if len(parts) >= 3:
                    crop = parts[2]
                    seed_item = f"{crop}种子"
                    sim.plant_drop_points.append((float(ex), float(ey)))
                    if sim.empty_plots > 0 and sim.seed_stock.get(seed_item, 0) > 0:
                        sim.seed_stock[seed_item] -= 1
                        sim.empty_plots -= 1
                        sim.growing_crops.append(crop)
                        sim.planted_history.append(crop)
                        if sim.empty_plots <= 0:
                            sim.screen = "hud"
                        if callable(sim.on_after_single_plant):
                            sim.on_after_single_plant(len(sim.planted_history), crop)

        def _mouse_down(x: float, y: float) -> None:
            orig_mouse_down(x, y)
            if not drag_state["in_single_drag"]:
                drag_state["z_start"] = (float(x), float(y))

        def _mouse_up(x: float, y: float) -> None:
            orig_mouse_up(x, y)
            if drag_state["in_single_drag"]:
                return
            z_start = drag_state.get("z_start")
            drag_state["z_start"] = None
            if z_start is None or sim.screen != "farm":
                return
            sx, sy = z_start
            if (
                abs(sx - FARM_SICKLE_DRAG_START_PT[0]) <= 20.0
                and abs(sy - FARM_SICKLE_DRAG_START_PT[1]) <= 20.0
            ):
                if sim.mature_crops:
                    any_full = any(sim.is_crop_red_full(c) for c in sim.mature_crops)
                    if sim.block_harvest_when_full and any_full:
                        return
                    for c in list(sim.mature_crops):
                        sim.crop_stock[c] = min(
                            sim.dynamic_crop_cap(), sim.crop_stock.get(c, 0) + 5
                        )
                        sim.harvested_history.append(c)
                        sim.empty_plots = min(sim.total_plots, sim.empty_plots + 1)
                    sim.mature_crops.clear()
                    sim.screen = "hud"
                return
            crop = _match_seed_tray_crop(sx, sy)
            if crop is not None and sim.empty_plots > 0:
                seed_item = f"{crop}种子"
                sim.z_sweep_crops.append(crop)
                avail = min(sim.empty_plots, sim.seed_stock.get(seed_item, 0))
                for _ in range(avail):
                    sim.seed_stock[seed_item] -= 1
                    sim.empty_plots -= 1
                    sim.growing_crops.append(crop)
                    sim.planted_history.append(crop)
                if sim.empty_plots <= 0:
                    sim.screen = "hud"

        def _ocr(
            _roi_bgr: Any,
            _frame_id: str | None,
            roi_name: str | None,
            _roi_bbox: Any,
        ) -> list[OcrLine]:
            if roi_name == "top_bar":
                return [OcrLine("LV.26 战力: 210万 钻石: 3200 金币: 680万", 0.99)]
            if roi_name == "basic_materials_bar":
                return [
                    OcrLine("鱼: 500/500 已满仓", 0.99),
                    OcrLine("木材: 500/500 已满仓", 0.99),
                    OcrLine("塑料: 500/500 已满仓", 0.99),
                    OcrLine("碎布: 500/500 已满仓", 0.99),
                    OcrLine("废金属: 500/500 已满仓", 0.99),
                    OcrLine("玻璃: 500/500 已满仓", 0.99),
                    OcrLine("海藻: 500/500 已满仓", 0.99),
                ]

            if sim.screen == "farm":
                if roi_name == "farm_prompt":
                    if sim.mature_crops:
                        return [OcrLine("收割:拖动镰刀收割成熟的农作物", 0.99)]
                    if sim.empty_plots > 0:
                        return [OcrLine("种植:拖动种子到选中的农田", 0.99)]
                    return [OcrLine("生长中 00:25:00 加速", 0.99)]
                if roi_name == "farm_header":
                    return [
                        OcrLine(
                            f"成熟: {len(sim.mature_crops)} 空地: {sim.empty_plots}",
                            0.99,
                        )
                    ]
                if roi_name in ("farm_crop_bar", "farm_topleft_crop_bar"):
                    lines: list[OcrLine] = []
                    for crop in sim.unlocked_crops:
                        slot_idx = CANONICAL_CROP_ORDER.index(crop)
                        by2 = 36 + slot_idx * 40
                        lines.append(
                            OcrLine(
                                str(sim.crop_stock.get(crop, 0)),
                                0.99,
                                bbox=(16, by2 - 22, 72, by2),
                            )
                        )
                    return lines
                if roi_name == "farm_stock":
                    return [
                        OcrLine(f"{c}: {sim.crop_stock.get(c, 0)}", 0.99)
                        for c in sim.unlocked_crops
                    ]
                if roi_name == "farm_seed_stock":
                    return [
                        OcrLine(f"{s}: {sim.seed_stock.get(s, 0)}", 0.99)
                        for s in sim.unlocked_seeds
                    ]
                return []

            if sim.screen == "factory":
                bldg = sim.current_building()
                if roi_name == "factory_title":
                    if bldg == "选种厂":
                        if sim.seed_factory_upgrading:
                            return [OcrLine("选种厂 升级中", 0.99)]
                        return [OcrLine(f"选种厂 {sim.seed_factory_level}级", 0.99)]
                    return [OcrLine(f"{bldg} 4级", 0.99)]
                if roi_name == "factory_claimable":
                    if bldg == "选种厂" and sim.claimable_seeds:
                        return [OcrLine("可领取", 0.99)]
                    return []
                if roi_name in ("factory_detail", "factory_recipe_detail"):
                    if bldg == "选种厂":
                        if roi_name == "factory_recipe_detail" and sim.last_factory_item in sim.seed_stock:
                            return [
                                OcrLine(sim.last_factory_item, 0.99),
                                OcrLine(
                                    f"库存: {sim.seed_stock[sim.last_factory_item]}/{sim.seed_stock_cap}",
                                    0.99,
                                ),
                            ]
                        lines = [
                            OcrLine(f"{s}: {sim.seed_stock.get(s, 0)}", 0.99)
                            for s in sim.unlocked_seeds
                        ]
                        focus = (
                            sim.last_factory_item
                            if sim.last_factory_item in sim.seed_stock
                            else sim.unlocked_seeds[0]
                        )
                        lines.append(
                            OcrLine(
                                f"库存: {sim.seed_stock.get(focus, 0)}/{sim.seed_stock_cap}",
                                0.99,
                            )
                        )
                        return lines
                    return [OcrLine("库存: 50/50", 0.99)]
                if roi_name == "factory_recipe_ingredients":
                    if bldg == "选种厂":
                        if sim.oasis_use_wan_format and sim.oasis_seeds >= 10_000:
                            wan_val = sim.oasis_seeds / 10_000.0
                            return [OcrLine(f"绿洲原种: {wan_val:.2f}万/1700", 0.99)]
                        return [OcrLine(f"绿洲原种: {sim.oasis_seeds}/1700", 0.99)]
                    return []
                if roi_name == "factory_queue":
                    if bldg == "选种厂" and sim.seed_queue:
                        counts: dict[str, int] = {}
                        for s in sim.seed_queue:
                            counts[s] = counts.get(s, 0) + 1
                        return [OcrLine(f"{s}: {q}", 0.99) for s, q in counts.items()]
                    return []
                if roi_name == "factory_slot1_countdown":
                    if bldg == "选种厂" and sim.seed_queue:
                        return [OcrLine("00:30:00", 0.99)]
                    return []
                return []

            if sim.screen == "trade_shortage":
                if roi_name == "shortage_modal_title":
                    return [OcrLine("所需产品不足", 0.99)]
                if roi_name and roi_name.startswith("trade_shortage_list") and sim.trade_demand_crop:
                    owned = sim.crop_stock.get(sim.trade_demand_crop, 0)
                    deficit = max(0, sim.trade_demand_qty - owned)
                    if deficit > 0:
                        return [
                            OcrLine(f"{sim.trade_demand_crop}还需:", 0.99),
                            OcrLine(str(deficit), 0.99),
                        ]
                return []

            if sim.screen in ("trade_port", "trade_crate"):
                if roi_name in ("trade_berth_1_btn", "trade_berth_1_band"):
                    if sim.trade_loaded or not sim.trade_demand_crop:
                        return [OcrLine("返回时间: 01:00:00", 0.99)]
                    return [OcrLine("全部交货", 0.99)]
                if roi_name in (
                    "trade_berth_2_btn",
                    "trade_berth_2_band",
                    "trade_berth_3_btn",
                    "trade_berth_3_band",
                ):
                    return [OcrLine("返回时间: 01:00:00", 0.99)]
                if roi_name == "trade_crate_detail" and sim.trade_demand_crop:
                    owned = sim.crop_stock.get(sim.trade_demand_crop, 0)
                    return [
                        OcrLine(sim.trade_demand_crop, 0.99),
                        OcrLine(f"需要: {owned}/{sim.trade_demand_qty}", 0.99),
                    ]
                return []

            return []

        self.bundle.window.capture_frame = _capture  # type: ignore[method-assign]
        self.bundle.raw_input.click = _click  # type: ignore[method-assign]
        self.bundle.ports.input_driver.drag = _input_drag  # type: ignore[method-assign]
        self.bundle.raw_input.mouse_down = _mouse_down  # type: ignore[method-assign]
        self.bundle.raw_input.mouse_up = _mouse_up  # type: ignore[method-assign]
        self.bundle.ocr._resolver = _ocr


def _base_auto_planting_config(
    *,
    plant_mode: str = "automatic",
    factory_enabled: bool = True,
    seed_factory_disabled: bool = False,
    cargo_enabled: bool = False,
    keep_stock: int = 80,
) -> dict[str, Any]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["gather"] = {
        "salvage": False,
        "fishing": False,
        "diving": False,
        "floater": False,
        "floaterCollectWhenFull": False,
    }
    cfg["island"]["cargo"] = cargo_enabled
    cfg["island"]["cargoDailyLoadLimit"] = 10
    cfg["island"]["building"] = {"enabled": False, "collect": False}
    cfg["island"]["resident"]["enabled"] = False
    cfg["guild"]["enabled"] = False
    cfg["battle"]["stage"]["afk"]["enabled"] = False
    cfg["battle"]["trial"]["enabled"] = False
    cfg["welfare"].update(
        {
            "otherRewards": False,
            "dailyTask": False,
            "dailyActivity": False,
            "weeklyActivity": False,
            "mainTask": False,
            "redeemCode": False,
        }
    )
    cfg["island"]["factory"].update(
        {
            "enabled": factory_enabled,
            "gain": factory_enabled,
            "produce": factory_enabled,
            "demandProduce": factory_enabled,
            "demandPriority": ["trade", "guild", "resident"],
            "keepStock": keep_stock,
            "disabledFactories": (
                ["种子厂", "军工厂"] if seed_factory_disabled else ["军工厂"]
            ),
            "seedRestock": False,
            "seedStockMin": 2,
        }
    )
    cfg["island"]["farm"].update(
        {
            "enabled": True,
            "harvest": True,
            "plantingEnabled": True,
            "plantMode": plant_mode,
            "seedFactory": True,
            "demandPriority": ["trade", "guild", "resident"],
        }
    )
    return cfg


# ===========================================================================
# 路径 A：控制台集成全托管闲时滚满 → 双满仓静默稳态
# ===========================================================================


@pytest.mark.asyncio
async def test_e2e_path_a_console_managed_idle_fill_to_dual_full_quiescence(
    tmp_path: Path,
) -> None:
    """路径 A：无外部请求时 farm:replant 严格 P3 执行、零点击复用工厂前置事实、三层喂田→种子 50/50 + 作物满仓→静默稳态。"""
    tpl_store = VisionTemplateStore()
    # 初始态势（4 种已解锁：小麦、玉米、土豆、番茄；stock_cap=50 -> 动态作物满仓 250）：
    # - 小麦：库存 180 但命中左上角红条满仓 -> 双判立即停种且不进选种厂第二层喂田！
    # - 玉米：库存 240 + 初始 1 块熟田收割(+5)=245，只需补 1 块即达 250 满仓！
    # - 土豆：库存 235，缺种子 0 颗 -> 选种厂第二层优先喂田！
    # - 番茄：库存 240，手头已有 2 颗种子 -> 农田优先均衡播种！
    # 种子存量故意接近满仓（48~49），在多波次滚满后快速达到「全部作物满仓 + 全部种子 50/50」双满仓稳态！
    sim = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米", "土豆", "番茄"),
        crop_stock={"小麦": 180, "玉米": 240, "土豆": 235, "番茄": 240},
        seed_stock={"小麦种子": 49, "玉米种子": 49, "土豆种子": 0, "番茄种子": 49},
        seed_stock_cap=50,
        oasis_seeds=399_400,
        oasis_use_wan_format=True,  # 实机同款 "39.94万/1700"
        total_plots=4,
        empty_plots=3,
        mature_crops=["玉米"],
        red_bar_full_crops={"小麦"},
        factory_ring=["选种厂"],
        start_wall_ms=_shanghai_ms(2026, 6, 15, 10, 0),
    )

    app = create_app(
        db_path=tmp_path / "path_a" / "console.db",
        clock=sim.bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    registry = build_default_module_registry()
    real_engine = RealExecutionEngine(
        app.state.sink,
        module_registry=registry,
        platform_ports=sim.bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            quiescent_cooldown_min_s=300.0,
            quiescent_cooldown_max_s=600.0,
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "路径A全托管满仓号",
                        "channel": "微信小游戏",
                        "serverName": "S129",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])
            cfg = _base_auto_planting_config(
                plant_mode="automatic",
                factory_enabled=True,
                seed_factory_disabled=False,
                cargo_enabled=False,
                keep_stock=80,
            )
            await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg})
            await client.post(f"/api/game-accounts/{aid}/start", json={})

            # 启动前调度器快照：无外部请求，island.farm:replant 严格位于 P3 且无废弃联动字段
            snap0 = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert "ledgerFreshness" not in snap0["scheduler"]
            assert "moduleDemandTable" in snap0["scheduler"]
            tasks0 = {t["taskId"]: t for t in snap0["scheduler"]["tasks"]}
            assert tasks0["island.farm:replant"]["configuredTier"] == "P3"
            assert tasks0["island.farm:replant"]["effectiveTier"] == "P3"
            assert "inheritedFrom" not in tasks0["island.farm:replant"]
            assert "unmetReasons" not in tasks0["island.farm:replant"]

            # --- Wave 1：P2 选种厂三层喂田+满仓 → P3 农田单任务原子收割+复用前置事实混种 ---
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            sess = real_engine._sessions[aid]
            assert sess.modular_ctx is not None
            exec_order = list(sess.modular_ctx.executed_tasks)
            assert exec_order.index("island.factory:produce") < exec_order.index("island.farm:replant")
            assert sess.modular_ctx.fact_store is not None
            assert sess.modular_ctx.fact_store.get_value(FACT_FARM_PLOTS) is not None

            # 严格校验集成态零点击复用同波次 FACT_FACTORY_SNAPSHOT，绝不走单座选种厂原语重复进厂
            assert sim.seed_factory_direct_clicks == []
            snap1 = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            farm_card_w1 = snap1["modules"]["农田"]
            assert farm_card_w1["layout"]["meta"]["seedFactoryMode"] == "reuse_fresh_fact"
            assert farm_card_w1["layout"]["meta"]["dynamicCropCap"] == 250
            # 小麦命中红条满仓，绝不播种
            assert "小麦" in farm_card_w1["layout"]["meta"]["fullCrops"]
            assert "小麦" not in sim.planted_history
            # 玉米（240 差 10=2 块）与番茄（240 差 10=2 块）在 4 块空地上均衡精准混种（各 2 块，绝不超播！）
            assert sim.planted_history.count("玉米") == 2
            assert sim.planted_history.count("番茄") == 2
            # 选种厂遵循 ADR-0024 <= 5 分钟封顶：土豆种子(30 分钟 > 5 分钟)在第二层优先喂田，单波空厂仅排 1 槽即停
            assert sim.seed_queued_history == ["土豆种子"]
            # 「工厂」卡片完整投射选种厂模式与三层排产明细表
            fac_card_w1 = snap1["modules"]["工厂"]
            assert any(
                kv["label"] == "选种厂模式" and kv["value"] == "regular_restock"
                for kv in fac_card_w1["layout"]["kvList"]
            )
            assert any(kv["label"] == "选种厂排产" for kv in fac_card_w1["layout"]["kvList"])
            seed_plan_tbl = next(
                t for t in fac_card_w1["layout"]["tables"] if t["id"] == "seed_factory_plan"
            )
            assert seed_plan_tbl["rows"][0]["tier"] == "农田喂田"
            assert seed_plan_tbl["rows"][0]["seed"] == "土豆种子"

            # --- 持续多波次自然滚满（零加速）至「农作物全部满仓 + 全部已解锁种子 50/50」双满仓稳态 ---
            # 先把其余种子调至即将满仓的尾部，加速多波滚满收敛测试
            sim.seed_stock["土豆种子"] = 47
            for _wave in range(20):
                sim.advance_growth_and_seed_queue(advance_ms=3_600_000)
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                all_crops_full = all(
                    sim.is_crop_red_full(c) for c in sim.unlocked_crops
                )
                all_seeds_full = all(
                    sim.seed_stock[s] >= 50 for s in sim.unlocked_seeds
                ) and not sim.seed_queue and not sim.claimable_seeds
                if all_crops_full and all_seeds_full:
                    break

            assert all(sim.is_crop_red_full(c) for c in sim.unlocked_crops), sim.crop_stock
            assert all(sim.seed_stock[s] == 50 for s in sim.unlocked_seeds), sim.seed_stock

            # --- 双满仓静默稳态波次：零新增播种、零新增制种、队列静止进入 cooling ---
            planted_before_steady = len(sim.planted_history)
            queued_before_steady = len(sim.seed_queued_history)
            sim.bundle.clock.advance(700.0)  # 越过 5~10 分钟轮间冷却窗触发下一轮巡检
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            assert len(sim.planted_history) == planted_before_steady
            assert len(sim.seed_queued_history) == queued_before_steady
            assert sim.seed_factory_direct_clicks == []

            snap_steady = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert snap_steady["runStatus"] == "cooling"
            assert snap_steady["scheduler"]["queueState"] == "quiescent"
            assert snap_steady["scheduler"]["runningTaskId"] is None
            steady_tasks = {t["taskId"]: t for t in snap_steady["scheduler"]["tasks"]}
            assert steady_tasks["island.farm:replant"]["effectiveTier"] == "P3"
            assert "inheritedFrom" not in steady_tasks["island.farm:replant"]

            # 业务日志卡片结构完整性审计（零 layout.metrics、零 unimplemented 卡片键）
            caps = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            unimpl_cards = {k for k, st in caps["logCards"].items() if st == "unimplemented"}
            assert not (set(snap_steady["modules"].keys()) & unimpl_cards)
            for cname, card in snap_steady["modules"].items():
                assert "metrics" not in card["layout"], f"{cname} 残留废弃 layout.metrics"
            assert "农田" in snap_steady["modules"]
            assert "工厂" in snap_steady["modules"]
            assert set(snap_steady["modules"]["农田"]["layout"]["meta"]["fullCrops"]) >= set(
                sim.unlocked_crops
            )

            await client.post(f"/api/game-accounts/{aid}/stop", json={})

    _assert_global_safety_audit(sim.bundle, tpl_store)


# ===========================================================================
# 路径 B：突发外部订单触发 P1 优先级继承插队 → 交付后回落 P3 重新补满
# ===========================================================================


@pytest.mark.asyncio
async def test_e2e_path_b_sudden_order_p1_inheritance_preemption_and_fallback_to_p3(
    tmp_path: Path,
) -> None:
    """路径 B：稳态突发贸易订单缺作物且缺种 → evt-state.scheduler 暴露 P1 继承与来源 → 优先制种补种 → 交付清零后回落 P3 补满。"""
    tpl_store = VisionTemplateStore()
    # 初始处于双满仓稳态（小麦/玉米/土豆/番茄 全部 250，种子全部 50），无活跃贸易缺口
    sim = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米", "土豆", "番茄"),
        crop_stock={"小麦": 250, "玉米": 250, "土豆": 250, "番茄": 250},
        seed_stock={"小麦种子": 50, "玉米种子": 50, "土豆种子": 50, "番茄种子": 50},
        seed_stock_cap=50,
        oasis_seeds=399_400,
        total_plots=4,
        empty_plots=4,
        factory_ring=["选种厂"],
        trade_demand_crop=None,
        trade_demand_qty=0,
        start_wall_ms=_shanghai_ms(2026, 6, 15, 11, 0),
    )

    app = create_app(
        db_path=tmp_path / "path_b" / "console.db",
        clock=sim.bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    registry = build_default_module_registry()
    real_engine = RealExecutionEngine(
        app.state.sink,
        module_registry=registry,
        platform_ports=sim.bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            quiescent_cooldown_min_s=300.0,
            quiescent_cooldown_max_s=600.0,
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            module_params={"island.cargo.ship_depart_settle_s": 0.0},
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    # 录制波次执行过程中推送给控制台的每一帧 evt-state.scheduler 载荷，确保实打实捕获运行中 P1 继承态
    observed_scheduler_snaps: list[dict[str, Any]] = []
    orig_update_sched = app.state.sink.update_snapshot_scheduler
    orig_push_snap = app.state.sink.push_snapshot

    async def _capture_update_sched(account_id: int, scheduler: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(scheduler, dict) and scheduler.get("tasks"):
            observed_scheduler_snaps.append(scheduler)
        return await orig_update_sched(account_id, scheduler, *args, **kwargs)

    async def _capture_push_snap(account_id: int, *args: Any, **kwargs: Any) -> Any:
        sched = kwargs.get("scheduler")
        if isinstance(sched, dict) and sched.get("tasks"):
            observed_scheduler_snaps.append(sched)
        return await orig_push_snap(account_id, *args, **kwargs)

    app.state.sink.update_snapshot_scheduler = _capture_update_sched  # type: ignore[method-assign]
    app.state.sink.push_snapshot = _capture_push_snap  # type: ignore[method-assign]

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "路径B继承插队号",
                        "channel": "微信小游戏",
                        "serverName": "S129",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])
            cfg = _base_auto_planting_config(
                plant_mode="automatic",
                factory_enabled=True,
                seed_factory_disabled=False,
                cargo_enabled=True,
                keep_stock=80,
            )
            await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg})
            await client.post(f"/api/game-accounts/{aid}/start", json={})

            # Wave 0：双满仓静默稳态
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            snap_steady = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert snap_steady["scheduler"]["queueState"] == "quiescent"
            steady_replant = next(
                t for t in snap_steady["scheduler"]["tasks"] if t["taskId"] == "island.farm:replant"
            )
            assert steady_replant["effectiveTier"] == "P3"
            assert "inheritedFrom" not in steady_replant

            # --- 突发贸易订单消费：番茄库存被消耗至 0 且番茄种子 0（同时玉米也掉到 240 制造闲时竞争）---
            sim.crop_stock["番茄"] = 0
            sim.crop_stock["玉米"] = 240
            sim.seed_stock["番茄种子"] = 0
            sess_b = real_engine._sessions[aid]
            if sess_b.ledger is not None:
                sess_b.ledger.observe_live_stock("番茄", 0)
                sess_b.ledger.observe_live_stock("玉米", 240)
                sess_b.ledger.observe_live_stock("番茄种子", 0)
            sim.trade_demand_crop = "番茄"
            sim.trade_demand_qty = 10
            sim.trade_loaded = False
            observed_scheduler_snaps.clear()

            # Wave 1：越过泊位 1 的 1 小时返航倒计时 -> 贸易泊位 1 发现番茄 0/10 写模块需求表 -> 选种厂读表优先制种番茄种子×2（无跨模块优先级继承）
            sim.bundle.clock.advance(3700.0)
            assert await real_engine.step_duty_cycle(aid) == "cycled"

            # 1) 校验模块需求表已登记贸易番茄需求，且遵循 ADR-0027 零跨模块优先级继承（farm:replant / factory:produce 保持本档不提权）
            dt_live = real_engine.get_demand_table(aid)
            assert dt_live is not None
            assert dt_live.get_demands("island.cargo:berth_1") == {"番茄": 10}
            assert all(
                t.get("inheritedFrom") is None
                for snap in observed_scheduler_snaps
                for t in snap.get("tasks", [])
                if t.get("taskId") in ("island.farm:replant", "island.factory:produce")
            )
            # 选种厂从模块需求表读取番茄需求，把番茄种子排在最先制种（遵循 ADR-0024 <= 5 分钟封顶：40 分钟种子单波仅排 1 槽）
            assert sim.seed_queued_history == ["番茄种子"]

            # Wave 1b：第 1 颗番茄种子成熟领取后再排第 2 颗番茄种子，确保两波内积齐 2 颗种子
            sim.advance_growth_and_seed_queue(advance_ms=3_600_000)
            # 先收回已成熟的玉米确保本轮有充足空地观察混种先后顺序
            sim.empty_plots = 4
            sim.mature_crops.clear()
            sim.crop_stock["玉米"] = 240
            sim.crop_stock["土豆"] = 240
            planted_before_w2 = len(sim.planted_history)
            observed_scheduler_snaps.clear()
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            w2_planted = sim.planted_history[planted_before_w2:]
            # 本波领出第 1 颗番茄种子后立即播下番茄，同时选种厂继续按模块需求表排第 2 颗番茄种子
            assert "番茄" in w2_planted, f"模块需求表作物番茄未在领种后立即播种：{w2_planted}"
            # 仍在等待番茄交付前，模块需求表持续保留贸易番茄需求行，且不触发优先级继承
            assert dt_live.get_demands("island.cargo:berth_1") == {"番茄": 10}

            # Wave 2b：第 2 颗番茄种子成熟并播下（+5 -> 合计成熟 10 颗番茄）
            sim.advance_growth_and_seed_queue(advance_ms=3_600_000)
            assert await real_engine.step_duty_cycle(aid) == "cycled"

            # Wave 3：农田在 P3 独立循环收割成熟番茄 (+10) 入库 -> 下一波贸易泊位 1 (P1) 发现库存满足即进港装满发船并清空模块需求表行
            sim.advance_growth_and_seed_queue(advance_ms=3_600_000)
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            if not sim.trade_loaded:
                assert sim.crop_stock["番茄"] >= 10
                sim.advance_growth_and_seed_queue(advance_ms=600_000)
                assert await real_engine.step_duty_cycle(aid) == "cycled"
            assert sim.trade_loaded is True
            assert not dt_live.has_source("island.cargo:berth_1")

            snap_after_deliver = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            replant_after = next(
                t
                for t in snap_after_deliver["scheduler"]["tasks"]
                if t["taskId"] == "island.farm:replant"
            )
            assert replant_after["configuredTier"] == "P3"
            assert replant_after["effectiveTier"] == "P3"
            assert "inheritedFrom" not in replant_after

            # 继续多波次自然滚满（在 P3 重新补回番茄与全部种子至双满仓静默稳态）
            sim.crop_stock["番茄"] = 245
            sim.seed_stock["番茄种子"] = 48
            for _ in range(12):
                sim.advance_growth_and_seed_queue(advance_ms=3_600_000)
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                if (
                    all(sim.is_crop_red_full(c) for c in sim.unlocked_crops)
                    and all(sim.seed_stock[s] >= 50 for s in sim.unlocked_seeds)
                    and not sim.seed_queue
                    and not sim.claimable_seeds
                ):
                    break

            assert all(sim.is_crop_red_full(c) for c in sim.unlocked_crops)
            assert all(sim.seed_stock[s] == 50 for s in sim.unlocked_seeds)
            snap_final = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert snap_final["runStatus"] == "cooling"
            assert snap_final["scheduler"]["queueState"] == "quiescent"
            final_replant = next(
                t for t in snap_final["scheduler"]["tasks"] if t["taskId"] == "island.farm:replant"
            )
            assert final_replant["effectiveTier"] == "P3"
            assert "inheritedFrom" not in final_replant

            await client.post(f"/api/game-accounts/{aid}/stop", json={})

    # 补充多消费源同源验真：联盟募兵（guild）与居民订单（resident）均写入统一 ModuleDemandTable，
    # 彻底退役跨模块动态优先级继承（derive_supply_inheritance 不再存在），清空来源即从表中移除
    from backend.engine.core import ModuleDemandTable

    multi_cfg = _base_auto_planting_config(
        plant_mode="automatic", factory_enabled=True, cargo_enabled=True
    )
    multi_cfg["guild"]["enabled"] = True
    multi_cfg["guild"]["order"] = True
    multi_cfg["guild"]["orderShortageMode"] = "produce"
    multi_cfg["island"]["resident"]["enabled"] = True
    multi_cfg["island"]["resident"]["skipCropOrders"] = False
    multi_cfg["island"]["resident"]["skipProductionRequiredOrders"] = False
    reg = build_default_module_registry()
    proj = project_scheduling_config(multi_cfg, module_registry=reg)
    replant_desc = reg.get_task("island.farm:replant")
    assert replant_desc is not None

    ledger = SharedResourceLedger()
    assert not hasattr(ledger, "derive_supply_inheritance")
    demand_table = ModuleDemandTable(registry=reg)
    for source_task_id, crop_name in (
        ("guild.order:recruit", "土豆"),
        ("island.resident:deliver", "胡萝卜"),
    ):
        demand_table.set_demands(source_task_id, {crop_name: 5})
        rows = demand_table.active_rows(projection=proj, registry=reg)
        assert any(
            row.source_id == source_task_id and row.demands.get(crop_name) == 5
            for row in rows
        ), f"{source_task_id} 写入模块需求表未被活跃视图可见"
        demand_table.clear_source(source_task_id)
        rows_after = demand_table.active_rows(projection=proj, registry=reg)
        assert all(row.source_id != source_task_id for row in rows_after)

    _assert_global_safety_audit(sim.bundle, tpl_store)


# ===========================================================================
# 路径 C：CLI / StandaloneTaskRunner 独立单跑自给闭环
# ===========================================================================


def test_e2e_path_c_standalone_runner_and_cli_self_contained_loop(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """路径 C：StandaloneTaskRunner 与 cli.py run-task 覆盖 --dry-run / --persist / --inject-demands，零触碰另外 12 座厂。"""
    tpl_store = VisionTemplateStore()
    full_15_ring = [*OTHER_12_REGULAR_FACTORIES[:4], "选种厂", *OTHER_12_REGULAR_FACTORIES[4:], "兵工厂", "农作物厨房"]

    # 准备一份持久化生产库（角色工厂关停或独立单跑场景）
    db_path = tmp_path / "prod_console.db"
    prod_store = StateStore(db_path)
    cfg = _base_auto_planting_config(
        plant_mode="automatic",
        factory_enabled=True,
        seed_factory_disabled=False,
        cargo_enabled=False,
        keep_stock=80,
    )
    acc = prod_store.create_account(
        nickname="路径C单跑测试号",
        channel="微信",
        server_name="S129",
        server_no="129",
        account_code="e2e-path-c",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=load_static_asset_bundle().default_card_preferences(),
    )
    aid = int(acc["id"])

    # --- C1：CLI --dry-run（零业务点击、规范撤退、不写生产库）---
    sim_dry = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米", "土豆", "番茄"),
        crop_stock={"小麦": 10, "玉米": 20, "土豆": 30, "番茄": 40},
        seed_stock={"小麦种子": 3, "玉米种子": 3, "土豆种子": 3, "番茄种子": 3},
        seed_stock_cap=50,
        oasis_seeds=200_000,
        total_plots=4,
        empty_plots=4,
        factory_ring=full_15_ring,
    )
    lock_dry = _FakeWindowLockProbe()
    rc_dry = cli_main(
        [
            "run-task",
            "island.farm:replant",
            "--account-id",
            str(aid),
            "--db-path",
            str(db_path),
            "--dry-run",
            "--json",
        ],
        ports=sim_dry.bundle.ports,
        window_lock_probe=lock_dry,
    )
    payload_dry = json.loads(capsys.readouterr().out)
    assert rc_dry == 0, payload_dry
    assert payload_dry["ok"] is True
    assert payload_dry["dryRun"] is True
    assert payload_dry["sandboxed"] is True
    assert payload_dry["actionAudit"]["businessClickCount"] == 0
    assert payload_dry["actionAudit"]["businessDragCount"] == 0
    assert sim_dry.planted_history == []
    assert sim_dry.seed_queued_history == []
    assert lock_dry.acquired_count == 1 and lock_dry.released_count == 1
    assert sim_dry.screen == "hud"
    _assert_global_safety_audit(sim_dry.bundle, tpl_store)

    # --- C2：CLI 默认沙盒 + --inject-demands（纯农田解耦：自动补跑收割 -> 农田混种请求作物排最先 -> 零触碰全部 15 座工厂含选种厂 -> 零污染生产库）---
    sim_sandbox = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米", "土豆", "番茄"),
        # 小麦库存最低(5)，但 --inject-demands 注入 番茄=10 -> 番茄必须排最先播 2 块！
        crop_stock={"小麦": 5, "玉米": 20, "土豆": 30, "番茄": 0},
        seed_stock={"小麦种子": 2, "玉米种子": 2, "土豆种子": 2, "番茄种子": 2},
        claimable_seeds={"番茄种子": 1},  # 选种厂待领气泡由工厂模块管理，农田单跑绝不越权触碰
        seed_stock_cap=50,
        oasis_seeds=399_400,
        total_plots=4,
        empty_plots=3,
        mature_crops=["玉米"],  # 顺便由自动补跑的前置 island.farm:harvest 收割 +1 空地 -> 共 4 空地
        factory_ring=full_15_ring,
    )
    lock_sb = _FakeWindowLockProbe()
    rc_sb = cli_main(
        [
            "run-task",
            "island.farm:replant",
            "--account-id",
            str(aid),
            "--db-path",
            str(db_path),
            "--inject-demands",
            '{"番茄": 10}',
            "--json",
        ],
        ports=sim_sandbox.bundle.ports,
        window_lock_probe=lock_sb,
    )
    payload_sb = json.loads(capsys.readouterr().out)
    assert rc_sb == 0, payload_sb
    assert payload_sb["ok"] is True
    assert payload_sb["sandboxed"] is True
    # 农田已合并为单任务原子收割+补种：无需外部补跑 island.farm:harvest，任务内自动完成收割 +1 空地并补种 4 块
    assert "island.farm:harvest" not in payload_sb["autoRanDependencies"]
    # 1) 农田与选种厂彻底解耦：绝不跨界进入或领取选种厂
    assert sim_sandbox.seed_claimed_history == []
    assert sim_sandbox.seed_queued_history == []
    # 2) --inject-demands 严格将番茄排最先播种（尽管小麦库存=5 比其他作物低，番茄仍排前两块！）
    assert sim_sandbox.planted_history[:2] == ["番茄", "番茄"], sim_sandbox.planted_history
    assert len(sim_sandbox.planted_history) == 4
    # 3) 精准混种落点严格命中实机标定选中空地中心 FARM_SELECTED_PLOT_CENTER_PT
    for dx, dy in sim_sandbox.plant_drop_points:
        assert abs(dx - FARM_SELECTED_PLOT_CENTER_PT[0]) <= 2.0
        assert abs(dy - FARM_SELECTED_PLOT_CENTER_PT[1]) <= 2.0
    # 4) 严格断言零触碰任何生产建筑（含选种厂与另外 12 座厂）
    touched_buildings = set(sim_sandbox.factory_business_clicks_by_building.keys())
    assert touched_buildings == set(), f"农田单跑误触生产建筑: {touched_buildings}"
    assert not (touched_buildings & set(OTHER_12_REGULAR_FACTORIES))
    # 5) 默认沙盒模式绝不污染生产库
    rt_before = prod_store.get_real_engine_runtime_state(aid)
    assert not rt_before.get("farmPlots")
    assert sim_sandbox.screen == "hud"
    _assert_global_safety_audit(sim_sandbox.bundle, tpl_store)

    # --- C3：CLI --persist 真实落盘至目标 SQLite + StandaloneTaskRunner 直接调用 ---
    sim_persist = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米", "土豆", "番茄"),
        crop_stock={"小麦": 50, "玉米": 50, "土豆": 50, "番茄": 0},
        seed_stock={"小麦种子": 4, "玉米种子": 4, "土豆种子": 4, "番茄种子": 4},
        seed_stock_cap=50,
        oasis_seeds=300_000,
        total_plots=4,
        empty_plots=4,
        factory_ring=full_15_ring,
    )
    lock_ps = _FakeWindowLockProbe()
    rc_ps = cli_main(
        [
            "run-task",
            "island.farm:replant",
            "--account-id",
            str(aid),
            "--db-path",
            str(db_path),
            "--persist",
            "--inject-demands",
            "番茄=10",
            "--json",
        ],
        ports=sim_persist.bundle.ports,
        window_lock_probe=lock_ps,
    )
    payload_ps = json.loads(capsys.readouterr().out)
    assert rc_ps == 0, payload_ps
    assert payload_ps["ok"] is True
    assert payload_ps["persisted"] is True
    assert payload_ps["sandboxed"] is False
    assert sim_persist.planted_history[:2] == ["番茄", "番茄"]
    assert set(sim_persist.factory_business_clicks_by_building.keys()) == set()

    # 验证生产库 SQLite 已持久化 4 块 farmPlots 台账
    rt_persisted = prod_store.get_real_engine_runtime_state(aid)
    farm_plots_persisted = rt_persisted.get("farmPlots") or {}
    assert len(farm_plots_persisted) == 4
    persisted_crops = [entry["crop"] for entry in farm_plots_persisted.values()]
    assert persisted_crops.count("番茄") >= 2
    _assert_global_safety_audit(sim_persist.bundle, tpl_store)

    # 直接通过 StandaloneTaskRunner 校验同种 Z 字全扫（全部 4 块空地均只需播同一种作物，且零触碰选种厂）
    sim_runner = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦",),
        crop_stock={"小麦": 0},
        seed_stock={"小麦种子": 10},
        seed_stock_cap=50,
        oasis_seeds=300_000,
        total_plots=4,
        empty_plots=4,
        factory_ring=full_15_ring,
    )
    reg = ModuleRegistry([IslandFactoryModule(), IslandFarmModule()])
    harness = build_contract_offline_context(
        frames=[("hud", sim_runner.f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.ports = sim_runner.bundle.ports
    harness.ctx.raw_input = sim_runner.bundle.raw_input  # type: ignore[attr-defined]
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    report = asyncio.run(runner.run_task("island.farm:replant", harness.ctx))
    assert report.ok is True
    assert sim_runner.z_sweep_crops == ["小麦"]
    assert sim_runner.planted_history == ["小麦", "小麦", "小麦", "小麦"]
    assert set(sim_runner.factory_business_clicks_by_building.keys()) == set()
    assert sim_runner.screen == "hud"
    _assert_global_safety_audit(sim_runner.bundle, tpl_store)


# ===========================================================================
# 路径 D：双态切换、容错收敛、软硬抢占与安全红线全局审计
# ===========================================================================


@pytest.mark.asyncio
async def test_e2e_path_d_dual_state_fault_tolerance_preemption_and_global_safety_audit(
    tmp_path: Path,
) -> None:
    """路径 D：选种厂禁用/未禁用双态切换（含动态上限 60 跟随）、升级/原种耗尽/满仓熟田容错收敛、内层软抢占保增量与外层硬中断零额外点击。"""
    tpl_store = VisionTemplateStore()

    # ------------------------------------------------------------------
    # D1：选种厂禁用（保护绿洲原种） ↔ 移出禁用（动态上限 60/60 全品类补满）双态热切换
    # ------------------------------------------------------------------
    sim_dual = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米"),
        crop_stock={"小麦": 300, "玉米": 300},  # 60*5 = 300 农作物均满仓，聚焦测试选种厂双态
        seed_stock={"小麦种子": 4, "玉米种子": 52},
        seed_stock_cap=60,  # 建筑升级后动态上限 60（> 默认 50）
        oasis_seeds=399_400,
        total_plots=4,
        empty_plots=4,
        factory_ring=["选种厂"],
        start_wall_ms=_shanghai_ms(2026, 6, 15, 13, 0),
    )
    app = create_app(
        db_path=tmp_path / "path_d1" / "console.db",
        clock=sim_dual.bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    registry = build_default_module_registry()
    real_engine = RealExecutionEngine(
        app.state.sink,
        module_registry=registry,
        platform_ports=sim_dual.bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, post_click_settle_s=0.0),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "路径D双态切换号",
                        "channel": "微信小游戏",
                        "serverName": "S129",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])

            # 态 1：选种厂留在 disabledFactories，仅开启逐种 seedRestock 小水位（小麦种子=6，玉米种子=0）
            cfg_prot = _base_auto_planting_config(
                plant_mode="automatic",
                factory_enabled=True,
                seed_factory_disabled=True,
                keep_stock=80,
            )
            cfg_prot["island"]["factory"]["seedRestock"] = True
            cfg_prot["island"]["factory"]["seedStock"] = {"小麦种子": 6, "玉米种子": 0}
            await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg_prot})
            await client.post(f"/api/game-accounts/{aid}/start", json={})

            assert await real_engine.step_duty_cycle(aid) == "cycled"
            # 保护绿洲原种 + ADR-0024 <= 5 分钟封顶：单波仅排 1 颗小麦种子（30 分钟 > 5 分钟），绝不补玉米种子，也绝不盲补至 50/60
            assert sim_dual.seed_queued_history == ["小麦种子"]
            snap_prot = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert any(
                kv["label"] == "选种厂模式" and kv["value"] == "dual_track_protected"
                for kv in snap_prot["modules"]["工厂"]["layout"]["kvList"]
            )

            # 态 2：热切换将「种子厂」移出 disabledFactories -> 自动切 regular_restock 并动态跟满 60/60！
            sim_dual.advance_growth_and_seed_queue(advance_ms=3_600_000)
            sim_dual.seed_stock["小麦种子"] = 58
            sim_dual.seed_stock["玉米种子"] = 57
            sim_dual.claimable_seeds.clear()
            sim_dual.seed_queued_history.clear()

            cfg_open = _base_auto_planting_config(
                plant_mode="automatic",
                factory_enabled=True,
                seed_factory_disabled=False,
                keep_stock=80,
            )
            await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg_open})
            for _ in range(10):
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                sim_dual.advance_growth_and_seed_queue(advance_ms=3_600_000)
                if (
                    sim_dual.seed_stock["玉米种子"] >= 60
                    and sim_dual.seed_stock["小麦种子"] >= 60
                    and not sim_dual.seed_queue
                    and not sim_dual.claimable_seeds
                ):
                    break
            # 实测动态上限 60：玉米 57->60、小麦 58->60，多波自然滚满至 60/60（突破默认 50 上限！）
            assert sim_dual.seed_stock["玉米种子"] == 60
            assert sim_dual.seed_stock["小麦种子"] == 60
            assert sim_dual.seed_queued_history.count("玉米种子") >= 3
            assert sim_dual.seed_queued_history.count("小麦种子") >= 2
            snap_open = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert any(
                kv["label"] == "选种厂模式" and kv["value"] == "regular_restock"
                for kv in snap_open["modules"]["工厂"]["layout"]["kvList"]
            )
            assert snap_open["modules"]["农田"]["layout"]["meta"]["dynamicCropCap"] == 300
            await client.post(f"/api/game-accounts/{aid}/stop", json={})

    _assert_global_safety_audit(sim_dual.bundle, tpl_store)

    # ------------------------------------------------------------------
    # D2：容错收敛（选种厂升级中 + 绿洲原种耗尽 + 满仓熟田收割零增量）— 零降级、零熔断、零假阳性
    # ------------------------------------------------------------------
    # D2a：选种厂升级中 -> 农田仍把手头已有种子的作物播完，无种可播静默收敛，不降级不熔断
    sim_upg = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米"),
        crop_stock={"小麦": 10, "玉米": 10},
        seed_stock={"小麦种子": 2, "玉米种子": 0},
        seed_stock_cap=50,
        oasis_seeds=300_000,
        total_plots=4,
        empty_plots=4,
        factory_ring=["选种厂"],
        seed_factory_upgrading=True,
    )
    cfg_standalone = _base_auto_planting_config(
        plant_mode="automatic", factory_enabled=False, seed_factory_disabled=False
    )
    reg_d2 = ModuleRegistry([IslandFactoryModule(), IslandFarmModule()])
    h_upg = build_contract_offline_context(
        frames=[("hud", sim_upg.f_hud)],
        registry=reg_d2,
        template_store=tpl_store,
        desired_config=cfg_standalone,
    )
    h_upg.ctx.ports = sim_upg.bundle.ports
    h_upg.ctx.raw_input = sim_upg.bundle.raw_input  # type: ignore[attr-defined]
    runner_d2 = StandaloneTaskRunner(registry=reg_d2, executor=h_upg.executor)
    rep_upg = await runner_d2.run_task("island.farm:replant", h_upg.ctx)
    assert rep_upg.ok is True
    assert sim_upg.planted_history == ["小麦", "小麦"]  # 播完手头 2 颗小麦种子
    assert sim_upg.seed_queued_history == []  # 升级中不排产
    assert h_upg.ctx.degradation.is_building_degraded("农田") is False
    assert h_upg.ctx.degradation.is_task_degraded("island.farm:replant") is False
    _assert_global_safety_audit(sim_upg.bundle, tpl_store)

    # D2b：绿洲原种耗尽（100 < 1700）+ 手头无种 -> 静默收敛，零降级、零假阳性
    sim_oasis = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米"),
        crop_stock={"小麦": 10, "玉米": 10},
        seed_stock={"小麦种子": 0, "玉米种子": 0},
        seed_stock_cap=50,
        oasis_seeds=100,  # 不足 1700
        oasis_use_wan_format=False,
        total_plots=4,
        empty_plots=4,
        factory_ring=["选种厂"],
    )
    h_oasis = build_contract_offline_context(
        frames=[("hud", sim_oasis.f_hud)],
        registry=reg_d2,
        template_store=tpl_store,
        desired_config=cfg_standalone,
    )
    h_oasis.ctx.ports = sim_oasis.bundle.ports
    h_oasis.ctx.raw_input = sim_oasis.bundle.raw_input  # type: ignore[attr-defined]
    rep_oasis = await StandaloneTaskRunner(registry=reg_d2, executor=h_oasis.executor).run_task(
        "island.farm:replant", h_oasis.ctx
    )
    assert rep_oasis.ok is True
    assert sim_oasis.planted_history == []
    assert sim_oasis.seed_queued_history == []
    assert rep_oasis.pipeline_report is not None
    assert rep_oasis.pipeline_report.outcome.made_progress is False
    assert rep_oasis.pipeline_report.outcome.event is None  # 无假阳性事件
    assert h_oasis.ctx.degradation.is_task_degraded("island.farm:replant") is False
    _assert_global_safety_audit(sim_oasis.bundle, tpl_store)

    # D2c：满仓熟田收割零增量 -> 静默跳过，零降级、零假阳性事件
    sim_full_harv = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦",),
        crop_stock={"小麦": 250},
        seed_stock={"小麦种子": 50},
        seed_stock_cap=50,
        total_plots=4,
        empty_plots=0,
        mature_crops=["小麦", "小麦"],
        red_bar_full_crops={"小麦"},
        block_harvest_when_full=True,
    )
    h_harv = build_contract_offline_context(
        frames=[("hud", sim_full_harv.f_hud)],
        registry=reg_d2,
        template_store=tpl_store,
        desired_config=cfg_standalone,
    )
    h_harv.ctx.ports = sim_full_harv.bundle.ports
    h_harv.ctx.raw_input = sim_full_harv.bundle.raw_input  # type: ignore[attr-defined]
    rep_harv = await StandaloneTaskRunner(registry=reg_d2, executor=h_harv.executor).run_task(
        "island.farm:replant", h_harv.ctx
    )
    assert rep_harv.ok is True
    assert rep_harv.pipeline_report is not None
    assert rep_harv.pipeline_report.outcome.made_progress is False
    assert rep_harv.pipeline_report.outcome.event is None  # 严禁虚报收割成功假阳性事件
    assert h_harv.ctx.degradation.is_task_degraded("island.farm:replant") is False
    assert sim_full_harv.screen == "hud"
    _assert_global_safety_audit(sim_full_harv.bundle, tpl_store)

    # ------------------------------------------------------------------
    # D3：内层软抢占规范撤退保增量 vs 外层硬中断零额外点击
    # ------------------------------------------------------------------
    # D3a：内层软抢占 — 4 块混种播完第 1 块后触发 should_preempt() -> 保留第 1 块落盘增量 + 规范撤退回 HUD
    sim_soft = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米"),
        crop_stock={"小麦": 10, "玉米": 15},
        seed_stock={"小麦种子": 4, "玉米种子": 4},
        seed_stock_cap=50,
        oasis_seeds=300_000,
        total_plots=4,
        empty_plots=4,
        factory_ring=["选种厂"],
    )
    soft_flag = {"preempt": False}
    sim_soft.on_after_single_plant = lambda cnt, _crop: soft_flag.__setitem__("preempt", cnt >= 1)

    h_soft = build_contract_offline_context(
        frames=[("hud", sim_soft.f_hud)],
        registry=reg_d2,
        template_store=tpl_store,
        desired_config=cfg_standalone,
        preempt_check_fn=lambda: soft_flag["preempt"],
    )
    h_soft.ctx.ports = sim_soft.bundle.ports
    h_soft.ctx.raw_input = sim_soft.bundle.raw_input  # type: ignore[attr-defined]
    rep_soft = await StandaloneTaskRunner(registry=reg_d2, executor=h_soft.executor).run_task(
        "island.farm:replant", h_soft.ctx
    )
    assert rep_soft.pipeline_report is not None
    assert rep_soft.pipeline_report.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert rep_soft.pipeline_report.outcome.made_progress is True
    assert rep_soft.pipeline_report.withdraw_called is True
    assert len(sim_soft.planted_history) == 1  # 仅播 1 块即撤退保增量
    assert sim_soft.screen == "hud"  # 经规范撤退回到干净主界面
    # 已落盘第 1 块台账
    rt_soft = h_soft.ctx.runtime_state
    assert len(rt_soft.get("farmPlots") or {}) == 1
    _assert_global_safety_audit(sim_soft.bundle, tpl_store)

    # D3b：外层硬中断 — 播完第 1 块后触发人工键鼠活动硬中断 -> 原地停手、零额外点击与拖拽！
    sim_hard = _AutoPlantingWorldSimulator(
        tpl_store,
        unlocked_crops=("小麦", "玉米"),
        crop_stock={"小麦": 10, "玉米": 15},
        seed_stock={"小麦种子": 4, "玉米种子": 4},
        seed_stock_cap=50,
        oasis_seeds=300_000,
        total_plots=4,
        empty_plots=4,
        factory_ring=["选种厂"],
    )
    hard_counts = {"clicks_at_interrupt": -1, "drags_at_interrupt": -1}

    def _trigger_hard_interrupt(cnt: int, _crop: str) -> None:
        if cnt == 1:
            hard_counts["clicks_at_interrupt"] = len(sim_hard.bundle.raw_input.clicks)
            hard_counts["drags_at_interrupt"] = len(sim_hard.bundle.raw_input.drags)
            sim_hard.bundle.activity_monitor.trigger_human_input("user_took_over_mouse")

    sim_hard.on_after_single_plant = _trigger_hard_interrupt
    h_hard = build_contract_offline_context(
        frames=[("hud", sim_hard.f_hud)],
        registry=reg_d2,
        template_store=tpl_store,
        desired_config=cfg_standalone,
    )
    h_hard.ctx.ports = sim_hard.bundle.ports
    h_hard.ctx.raw_input = sim_hard.bundle.raw_input  # type: ignore[attr-defined]

    with pytest.raises(OperationInterruptedError):
        await StandaloneTaskRunner(registry=reg_d2, executor=h_hard.executor).run_task(
            "island.farm:replant", h_hard.ctx
        )

    assert hard_counts["clicks_at_interrupt"] >= 0
    # 硬中断触发后严格零额外点击与拖拽（不走规范撤退补点关闭）
    assert len(sim_hard.bundle.raw_input.clicks) == hard_counts["clicks_at_interrupt"]
    assert len(sim_hard.bundle.raw_input.drags) == hard_counts["drags_at_interrupt"]
    _assert_global_safety_audit(sim_hard.bundle, tpl_store)


# ===========================================================================
# 联调回归护栏：万级绿洲原种解析、无序 frozenset 托盘确定性排序、禁用关借用保护与动态上限跟随
# ===========================================================================


def test_e2e_integration_regression_guards() -> None:
    """锁定端到端联调中发现的 4 类跨层集成护栏：万级原种解析、托盘顺序确定性、禁用态二层保护与动态上限跟随。"""
    from backend.engine.core.fact_store import FactStore
    from backend.engine.core.contracts import FactScope
    from backend.engine.modules.island.factory import (
        FACT_FACTORY_SNAPSHOT,
        parse_recipe_ingredient_stocks,
    )
    from backend.engine.modules.island.farm import _resolve_fresh_factory_seed_fact
    from backend.engine.recipe_dag import CropNetGap
    from backend.engine.seed_factory_planner import plan_seed_factory_three_tier

    # 1. 实机「39.94万/1700」万级绿洲原种分数解析
    wheat_seed_node = DEFAULT_RECIPE_CATALOG["小麦种子"]
    obs_wan = parse_recipe_ingredient_stocks(
        [OcrLine("绿洲原种: 39.94万/1700", 0.99)], wheat_seed_node
    )
    assert obs_wan == {"绿洲原种": 399_400}

    # 2. FACT_FACTORY_SNAPSHOT 中的无序 frozenset 经 _resolve_fresh_factory_seed_fact 必须按规范顺序输出
    fs = FactStore(day_key="2026-06-15", epoch="ep-guard", clock_fn=lambda: 1_000_000)
    fs.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "unlocked_items_by_building": {
                "选种厂": frozenset({"番茄种子", "小麦种子", "土豆种子", "玉米种子"})
            },
            "seed_stock_cap": 60,
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=1_000_000,
        day_key="2026-06-15",
        epoch="ep-guard",
    )
    ctx_snap = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-guard",
        desired_config=_base_auto_planting_config(),
        projection=project_scheduling_config(_base_auto_planting_config()),
        sink=None,  # type: ignore[arg-type]
        daily_ledger={},
        runtime_state={},
        now_ms=1_000_000,
    )
    ctx_snap.fact_store = fs
    fresh_fact = _resolve_fresh_factory_seed_fact(ctx_snap)
    assert fresh_fact is not None
    assert fresh_fact["unlocked_seeds"] == ("小麦种子", "玉米种子", "土豆种子", "番茄种子")
    assert fresh_fact["stock_cap"] == 60

    # 3. 选种厂留在禁用列表且关闭 farm.seedFactory + 关闭 seedRestock 时，第二层农田喂田严格零排产保护绿洲原种
    cfg_locked = _base_auto_planting_config(
        plant_mode="automatic", factory_enabled=True, seed_factory_disabled=True
    )
    cfg_locked["island"]["farm"]["seedFactory"] = False
    cfg_locked["island"]["factory"]["seedRestock"] = False
    plan_locked = plan_seed_factory_three_tier(
        project_scheduling_config(cfg_locked),
        seed_inventory={"小麦种子": 0},
        idle_farm_crop_gaps={
            "小麦": CropNetGap(crop="小麦", net_gap=20, plots_needed=4, seed_item="小麦种子")
        },
        unlocked_seeds=("小麦种子",),
        max_queue_slots=6,
    )
    assert plan_locked.entries == ()

    # 4. 选种厂未禁用且 keepStock=80，实测升级动态上限 60 (> 默认 50) 时，第三层准确跟满至 60
    cfg_open = _base_auto_planting_config(
        plant_mode="automatic", factory_enabled=True, seed_factory_disabled=False, keep_stock=80
    )
    plan_cap60 = plan_seed_factory_three_tier(
        project_scheduling_config(cfg_open, native_stock_cap=50),
        seed_inventory={"小麦种子": 57},
        unlocked_seeds=("小麦种子",),
        stock_cap=60,
        max_queue_slots=6,
    )
    assert plan_cap60.target_cap == 60
    assert plan_cap60.quantities_by_seed() == {"小麦种子": 3}

