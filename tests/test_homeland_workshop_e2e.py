"""家园工坊端到端无钻闭环六端口离线回放与契约测试（Spec #214 / Issue #219 / ADR-0032）。

严格站在六端口（PlatformPorts）公共边界测试，不 mock 任何内部协作函数：
- 全程走真实 `OpenCVVisionPipeline`、`HumanizedInputDriver`、`HomelandIconStore`、`recognize_board`、
  `recognize_orders`、`plan_next_action`、`run_homeland_daily_free_phase`、`run_homeland_workshop_batch_phase`
  与 `StandaloneTaskRunner`；
- 零 `pytest.mark.skip` / `skipif` / `xfail`，本地存在脱敏实机夹具时同时执行实机帧驱动校验，
  CI 无夹具时无缝回退合成帧执行同等契约断言。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import (
    EligibilityView,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.modules.island.homeland.chains import get_default_homeland_chains
from backend.engine.modules.island.homeland.daily_free import (
    WORKSHOP_REWARD_ZONE_PT,
    WORKSHOP_SHOP_ENTRY_PT,
    WORKSHOP_STAMINA_BAR_PT,
)
from backend.engine.modules.island.homeland.nav import (
    COMMAND_CENTER_DEFAULT_PT,
    HOMELAND_MODAL_OUTSIDE_SAFE_PT,
    HOMELAND_SHELTER_EXIT_PT,
    HOMELAND_WORKSHOP_EXIT_SAFE_PT,
    SHELTER_ENTER_WORKSHOP_PT,
)
from backend.engine.modules.island.homeland.templates import HomelandIconStore
from backend.engine.modules.island.homeland.vision import (
    BOARD_X0,
    BOARD_Y0,
    CELL_H,
    CELL_W,
    COLS,
    ORDER_TRAY_SPECS,
    ROWS,
    SHOP_CLOSE_X_PT,
    SHOP_FREE_CHEST_BTN_PT,
    STAMINA_FREE_BTN_PT,
    STAMINA_MODAL_CLOSE_X_PT,
)
from backend.engine.modules.island.homeland.web_cache import HomelandCobwebCache
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.engine.modules.island.homeland import (
    HOMELAND_MODULE_ID,
    HOMELAND_OUTPUT_KEY,
    HOMELAND_WORKSHOP_COOLDOWN_KEY,
    HOMELAND_WORKSHOP_INTERVAL_MS,
    HomelandWorkshopResult,
    IslandHomelandModule,
    IslandHomelandWorkshopTask,
)
from backend.engine.modules.island.resident import RESIDENT_SHORTCUT_PT
from backend.engine.protocol import EngineSink
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.homeland_fixtures import (
    build_synthetic_workshop_frame,
    load_homeland_live_fixtures,
    resolve_homeland_live_fixture_dir,
)
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
)


class _InMemoryContextAuditSink:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record_context_click(self, record: dict[str, Any]) -> None:
        self.records.append(dict(record))


@dataclass
class SimCell:
    """离线工坊模拟器单格真值。"""

    kind: str  # NORMAL | PRODUCER | CONSUMABLE | COBWEB | WOOD | BUBBLE | UNKNOWN
    name: str = ""
    level: int = 0
    on_cooldown: bool = False
    remaining_uses: int | None = None
    spawn_chain: str = ""
    cooldown_desc: str = "正在冷却充能，请稍后再试"
    detail_desc: str = ""
    unknown_visual: bool = False


@dataclass
class SimOrder:
    """离线工坊模拟器单条订单真值。"""

    tray_index: int
    items: list[tuple[str, int]]
    reward: int = 25


def _make_homeland_config(
    *,
    enabled: bool = True,
    workshop_enabled: bool = True,
    auto_compose: bool = True,
    stamina_reserve: int = 0,
    submit_orders: bool = True,
    use_stamina_bottles: bool = False,
    bottle_level: int = 5,
    use_coins: bool = False,
    coin_level: int = 5,
    buy_free: bool = False,
    buy_diamonds: bool = False,
) -> dict[str, Any]:
    return {
        "island": {
            "homeland": {
                "enabled": enabled,
                "workshop": {
                    "enabled": workshop_enabled,
                    "autoCompose": auto_compose,
                    "staminaReserve": stamina_reserve,
                    "submitOrders": submit_orders,
                    "useStaminaBottles": use_stamina_bottles,
                    "bottleLevel": bottle_level,
                    "useCoins": use_coins,
                    "coinLevel": coin_level,
                    "buyFree": buy_free,
                    "buyDiamonds": buy_diamonds,
                },
            }
        }
    }


def _xy_to_board_rc(x: float, y: float) -> tuple[int, int] | None:
    c = int((x - BOARD_X0) // CELL_W)
    r = int((y - BOARD_Y0) // CELL_H)
    if 0 <= r < ROWS and 0 <= c < COLS:
        return (r, c)
    return None


def _draw_reward_zone_badge(frame: np.ndarray, count: int) -> None:
    if count <= 0:
        return
    # 右上红角标 + 右下白色向下箭头（满足 detect_reward_zone 双正交特征）
    cv2.rectangle(frame, (86, 268), (116, 300), (30, 30, 235), -1)
    cv2.rectangle(frame, (84, 346), (114, 374), (250, 250, 250), -1)


def _make_non_hud_screen(
    *,
    red_back: bool = False,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (185, 168, 145), dtype=np.uint8)
    if red_back:
        frame[1530:1600, 35:115] = (20, 20, 235)
    return frame


@dataclass
class HomelandE2ESimulator:
    """可编程家园工坊六端口端到端状态机模拟器。"""

    icon_store: HomelandIconStore
    board: dict[tuple[int, int], SimCell] = field(default_factory=dict)
    orders: list[SimOrder] = field(default_factory=list)
    stamina: int = 40
    coins: int = 100
    screen: str = "hud"
    active_modal: str | None = None  # None | shop | stamina | unexpected | order_tree
    active_recipe_item: tuple[str, int] | None = None
    free_chest_available: bool = False
    free_stamina_available: bool = False
    reward_zone_items: list[tuple[str, int]] = field(default_factory=list)
    reject_merge_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = field(default_factory=set)
    unexpected_modal_on_tap_no: int | None = None
    fail_entry_anchor: bool = False
    selected_cell: tuple[int, int] | None = None
    flying_coins_until_s: float = -1.0
    bottle_stamina_gain: int = 100
    coin_value_by_level: dict[int, int] = field(
        default_factory=lambda: {1: 1, 2: 4, 3: 15, 4: 40, 5: 120}
    )

    # 运行观测记录
    taps_on_board: list[tuple[int, int]] = field(default_factory=list)
    drags_on_board: list[tuple[tuple[int, int], tuple[int, int]]] = field(default_factory=list)
    orders_submitted_count: int = 0
    coins_collected_count: int = 0
    bottles_collected_count: int = 0
    unexpected_modals_triggered: int = 0
    modals_closed_count: int = 0
    transitions: list[str] = field(default_factory=list)
    _total_board_taps: int = 0
    _frame_seq: int = 0
    _drag_start: tuple[float, float] | None = None
    _last_render_meta: dict[str, Any] = field(default_factory=dict)

    def _catalog(self) -> Any:
        return get_default_homeland_chains()

    def _empty_coords(self) -> list[tuple[int, int]]:
        return [
            (r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if (r, c) not in self.board
        ]

    def _compute_order_readiness(self) -> tuple[int | None, set[tuple[int, int]], dict[int, list[bool]]]:
        """按当前盘面计算前 3 条订单满足度、绿勾棋盘格集合与就绪托盘索引。"""
        cat = self._catalog()
        normal_by_key: dict[tuple[str, int], list[tuple[int, int]]] = {}
        for rc, cell in sorted(self.board.items()):
            if cell.kind == "NORMAL" and cell.name and cell.level > 0:
                normal_by_key.setdefault((cell.name, cell.level), []).append(rc)
            elif cell.kind == "PRODUCER" and cell.name:
                hit = cat.lookup_item(cell.name)
                if hit is not None and hit.role == "secondary_producer_component":
                    normal_by_key.setdefault((cell.name, cell.level), []).append(rc)

        used_for_checks: set[tuple[int, int]] = set()
        per_order_checks: dict[int, list[bool]] = {}
        ready_tray: int | None = None

        for order in sorted(self.orders, key=lambda o: o.tray_index)[:3]:
            checks: list[bool] = []
            # 模拟逐项匹配盘面棋子
            local_used: set[tuple[int, int]] = set()
            for nm, lv in order.items:
                cands = [
                    rc
                    for rc in normal_by_key.get((nm, lv), [])
                    if rc not in local_used
                ]
                if cands:
                    chosen = cands[0]
                    local_used.add(chosen)
                    used_for_checks.add(chosen)
                    checks.append(True)
                else:
                    checks.append(False)
            per_order_checks[order.tray_index] = checks
            if checks and all(checks) and ready_tray is None:
                ready_tray = order.tray_index
        return ready_tray, used_for_checks, per_order_checks

    def _handle_board_tap(self, rc: tuple[int, int]) -> None:
        self.taps_on_board.append(rc)
        self._total_board_taps += 1
        if (
            self.unexpected_modal_on_tap_no is not None
            and self._total_board_taps == self.unexpected_modal_on_tap_no
        ):
            self.active_modal = "unexpected"
            self.unexpected_modals_triggered += 1
            return

        cell = self.board.get(rc)
        self.selected_cell = rc
        if cell is None:
            return
        if cell.kind == "CONSUMABLE":
            cat = self._catalog()
            hit = cat.lookup_item(cell.name)
            if hit is not None and hit.chain_id == "coin":
                gain = self.coin_value_by_level.get(cell.level, 50)
                self.coins += gain
                self.coins_collected_count += 1
                del self.board[rc]
                self.selected_cell = None
            elif hit is not None and hit.chain_id == "stamina_bottle":
                self.stamina += self.bottle_stamina_gain
                self.bottles_collected_count += 1
                del self.board[rc]
                self.selected_cell = None
            return

        if cell.kind == "PRODUCER":
            if cell.on_cooldown:
                return
            if self.stamina <= 0:
                self.active_modal = "stamina"
                return
            empties = self._empty_coords()
            if not empties:
                return
            cat = self._catalog()
            spawn_chain = cell.spawn_chain
            if not spawn_chain:
                if "海水过滤器" in cell.name:
                    spawn_chain = "water"
                elif "打捞网" in cell.name:
                    spawn_chain = "filter"
                elif "风干机" in cell.name or "渔网" in cell.name:
                    spawn_chain = "fish_main"
                elif "缝纫机" in cell.name or "针线包" in cell.name or "线团" in cell.name:
                    spawn_chain = "cloth_main"
                else:
                    spawn_chain = "fish_main"
            lv1_name = cat.item_at(spawn_chain, 1) or "鱼"
            target_rc = empties[0]
            self.board[target_rc] = SimCell(kind="NORMAL", name=lv1_name, level=1)
            self.stamina -= 1
            if cell.remaining_uses is not None:
                cell.remaining_uses -= 1
                if cell.remaining_uses <= 0:
                    del self.board[rc]
                    self.selected_cell = None

    def _handle_board_drag(self, src_rc: tuple[int, int], dst_rc: tuple[int, int]) -> None:
        self.drags_on_board.append((src_rc, dst_rc))
        if (src_rc, dst_rc) in self.reject_merge_pairs:
            return
        src = self.board.get(src_rc)
        dst = self.board.get(dst_rc)
        if src is None or dst is None:
            return
        if src.kind not in ("NORMAL", "CONSUMABLE"):
            return
        if dst.kind not in ("NORMAL", "CONSUMABLE", "COBWEB"):
            return
        if src.name != dst.name or src.level != dst.level:
            return
        cat = self._catalog()
        nxt = cat.next_item(src.name, src.level)
        if nxt is None:
            return
        nxt_name, nxt_lv = nxt
        hit = cat.lookup_item(nxt_name)
        if hit is not None and hit.role in ("consumable_coin", "consumable_stamina"):
            nxt_kind = "CONSUMABLE"
        elif hit is not None and hit.role == "secondary_producer_component" and nxt_lv == 5:
            nxt_kind = "PRODUCER"
        else:
            nxt_kind = "NORMAL"

        del self.board[src_rc]
        self.board[dst_rc] = SimCell(
            kind=nxt_kind,
            name=nxt_name,
            level=nxt_lv,
            remaining_uses=10 if nxt_kind == "PRODUCER" and "海水过滤器" in nxt_name else None,
            spawn_chain="water" if nxt_kind == "PRODUCER" and "海水过滤器" in nxt_name else "",
        )
        self.selected_cell = None

    def _handle_submit_order(self, tray_index: int, now_s: float) -> None:
        ready_tray, _, _ = self._compute_order_readiness()
        if ready_tray != tray_index:
            return
        target_order = next((o for o in self.orders if o.tray_index == tray_index), None)
        if target_order is None:
            return
        for nm, lv in target_order.items:
            for rc, cell in sorted(self.board.items()):
                if cell.kind == "NORMAL" and cell.name == nm and cell.level == lv:
                    del self.board[rc]
                    break
        self.coins += target_order.reward
        self.orders_submitted_count += 1
        self.orders = [o for o in self.orders if o.tray_index != tray_index]
        self.flying_coins_until_s = now_s + 0.9
        self.selected_cell = None

    def attach(self, harness: Any) -> _InMemoryContextAuditSink:
        """将该模拟器绑定到 `build_contract_offline_context` 产出的离线六端口容器上。"""
        tpl_store = VisionTemplateStore()
        hud_clean = synthesize_clean_hud_frame(tpl_store)
        resident_frame = _make_non_hud_screen(red_back=True)
        shelter_frame = _make_non_hud_screen(red_back=True)
        clock = harness.bundle.clock
        audit = _InMemoryContextAuditSink()
        harness.bundle.ports.input_driver.set_context_click_audit_sink(audit)

        def _cap() -> CapturedFrame:
            self._frame_seq += 1
            fid = f"e2e_f_{self._frame_seq}_{self.screen}"
            now_s = clock.monotonic()
            meta: dict[str, Any] = {"screen": self.screen, "modal": self.active_modal}

            if self.screen == "hud":
                img = hud_clean.copy()
            elif self.screen == "resident":
                img = resident_frame.copy()
            elif self.screen == "hud_panned":
                img = hud_clean.copy()
            elif self.screen == "cmd_bubble":
                img = hud_clean.copy()
            elif self.screen == "shelter":
                img = shelter_frame.copy()
            else:
                ready_tray, checked_cells, per_order_checks = self._compute_order_readiness()
                pieces: dict[tuple[int, int], tuple[str, int, str]] = {}
                wood_cells: set[tuple[int, int]] = set()
                cobweb_cells: set[tuple[int, int]] = set()
                producer_cells: set[tuple[int, int]] = set()
                for rc, cell in self.board.items():
                    if cell.kind == "WOOD":
                        wood_cells.add(rc)
                    elif cell.kind == "COBWEB":
                        cobweb_cells.add(rc)
                    elif cell.kind == "BUBBLE":
                        pieces[rc] = ("__bubble_unknown__", 1, "board_clean")
                    elif cell.unknown_visual:
                        pieces[rc] = ("__custom_unknown__", 1, "board_clean")
                    else:
                        var = "board_checked" if rc in checked_cells else "board_clean"
                        pieces[rc] = (cell.name, cell.level, var)
                        if cell.kind == "PRODUCER" and not cell.on_cooldown:
                            producer_cells.add(rc)

                order_trays: list[list[tuple[str, int, bool, int]]] = [[], [], []]
                for order in sorted(self.orders, key=lambda o: o.tray_index)[:3]:
                    if 0 <= order.tray_index < 3:
                        chks = per_order_checks.get(order.tray_index, [False] * len(order.items))
                        order_trays[order.tray_index] = [
                            (nm, lv, chks[i] if i < len(chks) else False, 0)
                            for i, (nm, lv) in enumerate(order.items[:2])
                        ]

                flying_active = now_s < self.flying_coins_until_s
                img = build_synthetic_workshop_frame(
                    self.icon_store,
                    pieces=pieces,
                    wood_cells=wood_cells,
                    cobweb_cells=cobweb_cells,
                    producer_cells=producer_cells,
                    checked_cells=checked_cells,
                    order_trays=order_trays,
                    ready_order_tray=None if self.active_modal else ready_tray,
                    flying_coins=flying_active and not self.active_modal,
                    darkened_modal=bool(self.active_modal),
                    modal_kind=(
                        "shop"
                        if self.active_modal == "shop"
                        else ("stamina" if self.active_modal == "stamina" else "")
                    ),
                )
                if self.reward_zone_items and not self.active_modal:
                    _draw_reward_zone_badge(img, len(self.reward_zone_items))
                meta.update(
                    {
                        "ready_tray": ready_tray,
                        "stamina": self.stamina,
                        "coins": self.coins,
                        "selected_cell": self.selected_cell,
                        "reward_count": len(self.reward_zone_items),
                        "free_chest_available": self.free_chest_available,
                        "free_stamina_available": self.free_stamina_available,
                        "orders": list(self.orders),
                        "board_snapshot": dict(self.board),
                    }
                )

            self._last_render_meta[fid] = meta
            return CapturedFrame(frame_bgr=img, timestamp_s=clock.monotonic(), frame_id=fid)

        def _ocr_resolver(
            _roi_bgr: np.ndarray,
            frame_id: str | None,
            roi_name: str | None,
            _roi: tuple[int, int, int, int] | None,
        ) -> list[OcrLine]:
            meta = self._last_render_meta.get(frame_id or "", {})
            scr = meta.get("screen", self.screen)
            modal = meta.get("modal")
            roi_name = roi_name or ""

            if scr == "resident" and roi_name == "homeland_resident_title":
                return [OcrLine(text="居民需求", confidence=0.98, bbox=(120, 20, 320, 70))]
            if scr == "hud_panned" and roi_name == "homeland_command_center":
                return []
            if scr == "cmd_bubble" and roi_name == "homeland_command_bubble":
                from backend.engine.modules.island.homeland.nav import COMMAND_CENTER_BUBBLE_ROI

                bx1, by1, _, _ = COMMAND_CENTER_BUBBLE_ROI
                return [
                    OcrLine(text="委任", confidence=0.98, bbox=(187 - bx1, 1287 - by1, 258 - bx1, 1324 - by1)),
                    OcrLine(text="庇护所", confidence=0.98, bbox=(306 - bx1, 1287 - by1, 418 - bx1, 1321 - by1)),
                ]
            if scr == "shelter":
                if roi_name == "homeland_shelter_left_anchors":
                    return [
                        OcrLine(text="家装图鉴", confidence=0.98, bbox=(14, 21, 131, 56)),
                        OcrLine(text="英雄入住", confidence=0.98, bbox=(11, 177, 133, 212)),
                    ]
                if roi_name == "homeland_shelter_workshop_btn":
                    return [OcrLine(text="工坊", confidence=0.98, bbox=(55, 65, 125, 105))]
                return []

            if scr != "workshop":
                return []

            if roi_name in ("homeland_warehouse_anchor", "homeland_anchor_warehouse"):
                return (
                    []
                    if (self.fail_entry_anchor or modal == "order_tree")
                    else [OcrLine(text="仓库", confidence=0.98, bbox=(26, 39, 82, 73))]
                )
            if roi_name in ("homeland_shelter_anchor", "homeland_anchor_shelter"):
                return [OcrLine(text="庇护所", confidence=0.98, bbox=(28, 39, 108, 70))]
            if roi_name == "homeland_stamina":
                return [OcrLine(text=str(meta.get("stamina", self.stamina)), confidence=0.98, bbox=(20, 8, 90, 32))]
            if roi_name == "homeland_coins":
                return [OcrLine(text=str(meta.get("coins", self.coins)), confidence=0.98, bbox=(20, 8, 90, 32))]

            if roi_name == "homeland_reward_zone":
                rcount = int(meta.get("reward_count", 0))
                if rcount > 0:
                    return [OcrLine(text=str(rcount), confidence=0.96, bbox=(68, 4, 96, 30))]
                return []

            if roi_name == "homeland_ready_order" and not modal:
                ready_tray = meta.get("ready_tray")
                if ready_tray is not None:
                    spec = ORDER_TRAY_SPECS[ready_tray]
                    rx = (spec.x1 + 110) - 30
                    ry = 288 - 265
                    return [
                        OcrLine(text="完成", confidence=0.98, bbox=(rx - 22, ry - 12, rx + 22, ry + 12))
                    ]
                return []

            if roi_name.startswith("homeland_order_reward_"):
                idx = int(roi_name.rsplit("_", 1)[-1])
                for o in meta.get("orders", ()):
                    if o.tray_index == idx:
                        return [OcrLine(text=f"+{o.reward}", confidence=0.96, bbox=(10, 5, 65, 30))]
                return []

            if roi_name == "homeland_detail_bar":
                sel = meta.get("selected_cell")
                snap_board: dict[tuple[int, int], SimCell] = meta.get("board_snapshot", {})
                if sel is not None and sel in snap_board:
                    c = snap_board[sel]
                    if c.kind == "BUBBLE":
                        return [
                            OcrLine(text="时间泡泡(等级1)", confidence=0.97, bbox=(10, 12, 220, 42)),
                            OcrLine(text="消耗钻石立即解锁或等待自然消散", confidence=0.95, bbox=(10, 68, 360, 102)),
                        ]
                    desc = c.detail_desc
                    if c.kind == "PRODUCER":
                        desc = c.cooldown_desc if c.on_cooldown else (desc or "点击以生成物品")
                    elif c.kind == "CONSUMABLE":
                        desc = desc or "点击收集该道具"
                    return [
                        OcrLine(text=f"{c.name}(等级{c.level})", confidence=0.97, bbox=(10, 12, 240, 42)),
                        OcrLine(text=desc or "合成获取更高等级物品", confidence=0.95, bbox=(10, 68, 360, 102)),
                    ]
                return []

            if roi_name == "homeland_modal_title":
                if modal == "shop":
                    return [OcrLine(text="商店", confidence=0.98, bbox=(196, 20, 293, 71))]
                if modal == "stamina":
                    return [OcrLine(text="购买体力", confidence=0.98, bbox=(150, 161, 337, 212))]
                if modal == "unexpected":
                    return [OcrLine(text="系统提示", confidence=0.96, bbox=(180, 30, 310, 75))]
                if modal == "order_tree" and self.active_recipe_item is not None:
                    nm, lv = self.active_recipe_item
                    return [
                        OcrLine(text=nm, confidence=0.98, bbox=(172, 18, 318, 70)),
                        OcrLine(text=f"等级{lv}", confidence=0.98, bbox=(206, 122, 290, 158)),
                    ]
                return []

            if roi_name == "homeland_recipe_title" and modal == "order_tree" and self.active_recipe_item is not None:
                nm, lv = self.active_recipe_item
                return [
                    OcrLine(text=nm, confidence=0.98, bbox=(172, 18, 318, 70)),
                    OcrLine(text=f"等级{lv}", confidence=0.98, bbox=(206, 122, 290, 158)),
                ]

            if roi_name == "homeland_modal_body":
                if modal == "order_tree" and self.active_recipe_item is not None:
                    nm, lv = self.active_recipe_item
                    return [
                        OcrLine(text=nm, confidence=0.98, bbox=(322, 58, 467, 110)),
                        OcrLine(text=f"等级{lv}", confidence=0.98, bbox=(346, 162, 439, 196)),
                    ]
                if modal == "shop":
                    return [
                        OcrLine(text="商店", confidence=0.98, bbox=(340, 60, 440, 110)),
                        OcrLine(text="每日特惠", confidence=0.98, bbox=(120, 180, 280, 220)),
                        OcrLine(text="热卖中", confidence=0.98, bbox=(120, 620, 280, 660)),
                    ]
                if modal == "stamina":
                    return [
                        OcrLine(text="购买体力", confidence=0.98, bbox=(300, 200, 480, 250)),
                        OcrLine(text="超值工坊体力礼包", confidence=0.96, bbox=(180, 960, 480, 1010)),
                    ]
                if modal == "unexpected":
                    return [OcrLine(text="工坊提示框", confidence=0.96, bbox=(220, 220, 420, 270))]
                return []

            if roi_name == "homeland_shop_free_chest" and modal == "shop":
                if meta.get("free_chest_available"):
                    return [
                        OcrLine(text="日限购1/1", confidence=0.98, bbox=(38, 15, 141, 39)),
                        OcrLine(text="免费", confidence=0.98, bbox=(55, 58, 125, 92)),
                    ]
                return [
                    OcrLine(text="日限购0/1", confidence=0.98, bbox=(38, 15, 141, 39)),
                    OcrLine(text="已售罄", confidence=0.98, bbox=(45, 58, 135, 92)),
                ]

            if roi_name == "homeland_stamina_free_row" and modal == "stamina":
                if meta.get("free_stamina_available"):
                    return [
                        OcrLine(text="+100", confidence=0.98, bbox=(100, 16, 230, 65)),
                        OcrLine(text="免费", confidence=0.98, bbox=(70, 108, 160, 148)),
                    ]
                return [OcrLine(text="已领", confidence=0.98, bbox=(70, 108, 160, 148))]

            if roi_name == "homeland_stamina_paid_diamond_row" and modal == "stamina":
                return [OcrLine(text="100", confidence=0.98, bbox=(120, 90, 210, 135))]
            if roi_name == "homeland_stamina_paid_cash_row" and modal == "stamina":
                return [OcrLine(text="3元超值礼包", confidence=0.98, bbox=(120, 90, 320, 140))]

            return []

        orig_click = harness.bundle.raw_input.click
        orig_down = harness.bundle.raw_input.mouse_down
        orig_up = harness.bundle.raw_input.mouse_up

        def _down(x: float, y: float, *args: Any, **kwargs: Any) -> None:
            orig_down(x, y, *args, **kwargs)
            self._drag_start = (x, y)

        def _up(x: float, y: float, *args: Any, **kwargs: Any) -> None:
            orig_up(x, y, *args, **kwargs)
            if self._drag_start is None:
                return
            sx, sy = self._drag_start
            self._drag_start = None
            if self.screen == "hud" and (sx - x) > 200.0 and (y - sy) > 200.0:
                self.screen = "hud_panned"
                self.transitions.append("pan_to_cmd")
                return
            if self.screen == "workshop" and not self.active_modal:
                src_rc = _xy_to_board_rc(sx, sy)
                dst_rc = _xy_to_board_rc(x, y)
                if src_rc is not None and dst_rc is not None and src_rc != dst_rc:
                    self._handle_board_drag(src_rc, dst_rc)

        def _clk(x: float, y: float, *args: Any, **kwargs: Any) -> None:
            orig_click(x, y, *args, **kwargs)
            if self.screen == "hud":
                if abs(x - RESIDENT_SHORTCUT_PT[0]) <= 35 and abs(y - RESIDENT_SHORTCUT_PT[1]) <= 35:
                    self.screen = "resident"
                    self.transitions.append("open_resident")
                return
            if self.screen == "resident":
                if abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
                    self.screen = "hud"
                    self.transitions.append("resident_reset_back")
                return
            if self.screen == "hud_panned":
                if abs(x - COMMAND_CENTER_DEFAULT_PT[0]) <= 180 and abs(y - COMMAND_CENTER_DEFAULT_PT[1]) <= 150:
                    self.screen = "cmd_bubble"
                    self.transitions.append("open_cmd_bubble")
                return
            if self.screen == "cmd_bubble":
                if 280.0 <= x <= 440.0 and 1140.0 <= y <= 1220.0:
                    self.screen = "shelter"
                    self.transitions.append("enter_shelter")
                return
            if self.screen == "shelter":
                if abs(x - SHELTER_ENTER_WORKSHOP_PT[0]) <= 60 and abs(y - SHELTER_ENTER_WORKSHOP_PT[1]) <= 40:
                    self.screen = "workshop"
                    self.transitions.append("enter_workshop")
                    return
                if abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
                    self.screen = "hud"
                    self.transitions.append("shelter_back_hud")
                return

            if self.screen != "workshop":
                return

            if self.active_modal is not None:
                if self.active_modal == "shop" and abs(x - SHOP_FREE_CHEST_BTN_PT[0]) <= 70 and abs(y - SHOP_FREE_CHEST_BTN_PT[1]) <= 40:
                    if self.free_chest_available:
                        self.free_chest_available = False
                        self.reward_zone_items.append(("碎布", 1))
                        self.transitions.append("claim_free_chest")
                    return
                if self.active_modal == "stamina" and abs(x - STAMINA_FREE_BTN_PT[0]) <= 80 and abs(y - STAMINA_FREE_BTN_PT[1]) <= 45:
                    if self.free_stamina_available:
                        self.free_stamina_available = False
                        self.stamina += 100
                        self.transitions.append("claim_free_stamina")
                    return
                if (
                    (abs(x - SHOP_CLOSE_X_PT[0]) <= 40 and abs(y - SHOP_CLOSE_X_PT[1]) <= 40)
                    or (abs(x - STAMINA_MODAL_CLOSE_X_PT[0]) <= 40 and abs(y - STAMINA_MODAL_CLOSE_X_PT[1]) <= 40)
                    or (abs(x - HOMELAND_MODAL_OUTSIDE_SAFE_PT[0]) <= 50 and abs(y - HOMELAND_MODAL_OUTSIDE_SAFE_PT[1]) <= 50)
                ):
                    self.active_modal = None
                    self.active_recipe_item = None
                    self.modals_closed_count += 1
                    self.transitions.append("close_modal")
                return

            # 退场至庇护所
            if (
                (abs(x - HOMELAND_SHELTER_EXIT_PT[0]) <= 75 and abs(y - HOMELAND_SHELTER_EXIT_PT[1]) <= 45)
                or (abs(x - HOMELAND_WORKSHOP_EXIT_SAFE_PT[0]) <= 45 and abs(y - HOMELAND_WORKSHOP_EXIT_SAFE_PT[1]) <= 45)
            ):
                self.screen = "shelter"
                self.transitions.append("workshop_to_shelter")
                return

            # 打开商店 / 购买体力弹窗 / 奖励区取出
            if abs(x - WORKSHOP_SHOP_ENTRY_PT[0]) <= 45 and abs(y - WORKSHOP_SHOP_ENTRY_PT[1]) <= 45:
                self.active_modal = "shop"
                return
            if abs(x - WORKSHOP_STAMINA_BAR_PT[0]) <= 60 and abs(y - WORKSHOP_STAMINA_BAR_PT[1]) <= 30:
                self.active_modal = "stamina"
                return
            if abs(x - WORKSHOP_REWARD_ZONE_PT[0]) <= 50 and abs(y - WORKSHOP_REWARD_ZONE_PT[1]) <= 50:
                if self.reward_zone_items:
                    empties = self._empty_coords()
                    if empties:
                        nm, lv = self.reward_zone_items.pop(0)
                        self.board[empties[0]] = SimCell(kind="NORMAL", name=nm, level=lv)
                        self.transitions.append("extract_reward")
                return

            # 点击绿色「完成」交单按钮
            ready_tray, _, _ = self._compute_order_readiness()
            if ready_tray is not None:
                spec = ORDER_TRAY_SPECS[ready_tray]
                if abs(x - (spec.x1 + 110)) <= 60 and abs(y - 288.0) <= 35:
                    self._handle_submit_order(ready_tray, clock.monotonic())
                    return

            # 点击订单槽位打开合成树弹窗
            if 300.0 <= y <= 385.0:
                for order in self.orders[:3]:
                    spec = ORDER_TRAY_SPECS[order.tray_index]
                    if spec.x1 <= x <= spec.x2 and order.items:
                        self.active_modal = "order_tree"
                        self.active_recipe_item = order.items[0]
                        self.transitions.append(f"open_order_tree_{order.tray_index}")
                        return

            # 点击棋盘格
            rc = _xy_to_board_rc(x, y)
            if rc is not None:
                self._handle_board_tap(rc)

        harness.bundle.ocr._resolver = _ocr_resolver
        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
        harness.bundle.raw_input.mouse_down = _down  # type: ignore[method-assign]
        harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]
        return audit


# ---------------------------------------------------------------------------
# 切片 1：端到端主闭环（连点 K 下 + 0.5s 落位 → 分层拖拽验真 → 交单 1.2s 飞币 + 家园币增量 → 10h 周期）
# ---------------------------------------------------------------------------


def test_homeland_e2e_burst_tap_disjoint_merge_order_submit_and_10h_cycle(
    tmp_path: Path,
) -> None:
    """完整端到端闭环：进场双锚点 → 每日免费/奖励区 → 批量连点 → 分层无冲突拖拽 → 自动交单飞币验证 → 规范撤退与 10h 周期。"""
    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")
    db_path = tmp_path / "homeland_e2e.db"
    store_db = StateStore(db_path)
    cfg = _make_homeland_config(
        auto_compose=True,
        submit_orders=True,
        stamina_reserve=5,
        buy_free=True,
    )
    acct = store_db.create_account(
        nickname="工坊端到端角色",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="homeland-e2e-1",
        sort_order=1,
        engine_binding={"type": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acct["id"])
    sink = EngineSink(store_db)

    # 盘面：1 个咸鱼风干机（Lv4 生成器）+ 2 个鱼（Lv1），订单需求 1 个鱼饼（Lv3，需 4 个 Lv1 鱼 -> 净缺口 2 个）
    # 初始体力 7，保留线 5 -> 恰好可消费 2 点体力，批量连点 2 下产出 2 条鱼，合并成 2 个生鱼片，再合成 1 个鱼饼交单 (+35 家园币)
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
            (2, 1): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 2): SimCell(kind="NORMAL", name="鱼", level=1),
        },
        orders=[SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=35)],
        stamina=7,
        coins=120,
        free_chest_available=True,
        free_stamina_available=False,
    )

    tpl_store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.desired_config = cfg
    harness.ctx.post_click_settle_s = 0.0
    harness.ctx.account_id = aid
    harness.ctx.sink = sink
    sim.attach(harness)

    task = IslandHomelandWorkshopTask(icon_store=icon_store)
    mod = IslandHomelandModule(workshop_task=task)
    runner = StandaloneTaskRunner(registry=ModuleRegistry([mod]))

    start_ms = harness.bundle.clock.now_ms()
    report = asyncio.run(runner.run_task_unit(task, harness.ctx))

    assert report.ok is True
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.pipeline_report.outcome.made_progress is True
    assert sim.screen == "hud"
    assert sim.orders_submitted_count == 1
    assert sim.coins == 155  # 120 + 35 家园币正交增长
    assert sim.stamina == 5  # 严守保留体力线 5
    assert len(sim.taps_on_board) == 2  # 批量连点恰好 2 下
    assert len(sim.drags_on_board) >= 3  # 2 对鱼->生鱼片 + 1 对生鱼片->鱼饼
    # 动画等待：至少包含 0.5s 连点落位 + 1.2s 交单飞币
    assert harness.bundle.clock.total_slept_s >= 1.7
    harness.bundle.raw_input.assert_no_forbidden_clicks()

    # 按收尾实测体力 5 点自然回体至 150 点（145 × 4 分钟）计算持久化唤醒周期与运行摘要卡片字段
    from backend.engine.modules.island.homeland import compute_homeland_workshop_next_due_ms

    cds = store_db.get_module_cooldowns(aid, HOMELAND_MODULE_ID)
    assert HOMELAND_WORKSHOP_COOLDOWN_KEY in cds
    due_ms = int(cds[HOMELAND_WORKSHOP_COOLDOWN_KEY])
    assert due_ms >= compute_homeland_workshop_next_due_ms(start_ms, latest_stamina=5)

    res = harness.ctx.get_module_output(HOMELAND_OUTPUT_KEY)
    assert isinstance(res, HomelandWorkshopResult)
    assert res.metrics["ordersSubmitted"] == 1
    assert res.metrics["mergesCompleted"] >= 3
    assert res.metrics["latestStamina"] == 5
    assert res.metrics["latestCoins"] == 155
    assert res.metrics["emptyCells"] >= 60

    card = mod.build_card(harness.ctx)
    assert card is not None
    kv_text = " ".join(f"{it['label']}:{it['value']}" for it in card.kv_list)
    assert "5" in kv_text and "155" in kv_text


# ---------------------------------------------------------------------------
# 切片 2：源格未清空拉黑、次级生成器耗尽补造、生成器冷却避让
# ---------------------------------------------------------------------------


def _run_e2e_scenario(
    sim: HomelandE2ESimulator,
    cfg: dict[str, Any],
    *,
    icon_store: HomelandIconStore,
    store_db: StateStore | None = None,
    account_id: int | None = None,
    cobweb_cache: HomelandCobwebCache | None = None,
) -> tuple[Any, Any, Any, HomelandWorkshopResult]:
    tpl_store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.desired_config = cfg
    harness.ctx.post_click_settle_s = 0.0
    if store_db is not None and account_id is not None:
        harness.ctx.account_id = account_id
        harness.ctx.sink = EngineSink(store_db)
    sim.attach(harness)

    task = IslandHomelandWorkshopTask(
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
    )
    mod = IslandHomelandModule(workshop_task=task)
    runner = StandaloneTaskRunner(registry=ModuleRegistry([mod]))
    report = asyncio.run(runner.run_task_unit(task, harness.ctx))
    res = harness.ctx.get_module_output(HOMELAND_OUTPUT_KEY)
    assert isinstance(res, HomelandWorkshopResult)
    return report, harness, mod, res


def test_homeland_e2e_merge_source_not_emptied_blacklists_pair_and_continues(
    tmp_path: Path,
) -> None:
    """拖拽合并后源格未清空时，立即将该失败对拉入本轮黑名单，避免重复拖拽并转合其他合法对。"""
    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")
    cfg = _make_homeland_config(auto_compose=True, submit_orders=True, stamina_reserve=0)

    # 3 条 1 级鱼：((2, 0), (2, 1)) 被模拟器拒合，拉黑后必须自动改合 ((2, 0), (2, 2)) 或 ((2, 1), (2, 2))
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (2, 0): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 1): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 2): SimCell(kind="NORMAL", name="鱼", level=1),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=20)],
        stamina=0,
        coins=50,
        reject_merge_pairs={((2, 0), (2, 1)), ((2, 1), (2, 0))},
    )

    report, harness, _mod, res = _run_e2e_scenario(sim, cfg, icon_store=icon_store)
    assert report.ok is True
    assert sim.screen == "hud"
    # 拒合对只尝试过 1 次（不会死循环重试），随后自动换对合成生鱼片并交付订单
    assert sim.drags_on_board.count(((2, 0), (2, 1))) == 1
    assert sim.orders_submitted_count == 1
    assert sim.coins == 70
    assert res.metrics["mergesCompleted"] == 1
    harness.bundle.raw_input.assert_no_forbidden_clicks()


def test_homeland_e2e_secondary_filter_depletes_and_switches_to_salvage_net_rebuild(
    tmp_path: Path,
) -> None:
    """次级生成器（5 级海水过滤器）连点耗尽消失后，移除盘面记录并自动切换打捞网补造。"""
    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")
    cfg = _make_homeland_config(auto_compose=True, submit_orders=True, stamina_reserve=0)

    # 订单需要淡水 (water Lv2)；盘面有 1 个仅剩 1 次的 5 级海水过滤器 + 1 个简易打捞网 + 1 个海水提取器(Lv4) + 2 个尿液过滤器(Lv3)
    # 预期：先连点海水过滤器产出 1 份海水混合物后过滤器消失 -> 求解器立即切换合出/补造 1 个新的 5 级海水过滤器（最多 1 个），再继续产水完成淡水订单！
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (3, 2): SimCell(
                kind="PRODUCER",
                name="海水过滤器",
                level=5,
                remaining_uses=1,
                spawn_chain="water",
            ),
            (4, 3): SimCell(kind="PRODUCER", name="简易打捞网", level=5, spawn_chain="filter"),
            (5, 1): SimCell(kind="NORMAL", name="海水提取器", level=4),
            (5, 2): SimCell(kind="NORMAL", name="尿液过滤器", level=3),
            (5, 3): SimCell(kind="NORMAL", name="尿液过滤器", level=3),
        },
        orders=[SimOrder(tray_index=0, items=[("淡水", 2)], reward=30)],
        stamina=6,
        coins=80,
    )

    report, harness, _mod, res = _run_e2e_scenario(sim, cfg, icon_store=icon_store)
    assert report.ok is True
    assert sim.screen == "hud"
    assert res.metrics["secondaryProducersDepleted"] >= 1
    assert sim.orders_submitted_count == 1
    assert sim.coins == 110
    # 盘面最多保留 1 个 5 级海水过滤器
    lv5_filters = [
        c
        for c in sim.board.values()
        if c.name == "海水过滤器" and c.level == 5
    ]
    assert len(lv5_filters) == 1
    harness.bundle.raw_input.assert_no_forbidden_clicks()


def test_homeland_e2e_generator_cooldown_avoided_and_fallback_producer_used(
    tmp_path: Path,
) -> None:
    """主生成器连点无耗体无产出且详情栏提示冷却时，临时加入本轮冷却避让并切换另一可用生成器。"""
    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")
    cfg = _make_homeland_config(auto_compose=True, submit_orders=True, stamina_reserve=0)

    # 两个咸鱼风干机：高优先级 (3, 1) 正在冷却（保留闪电图标模拟未失闪但实点冷却），备用 (3, 4) 正常可用
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (3, 1): SimCell(
                kind="PRODUCER",
                name="咸鱼风干机",
                level=5,
                on_cooldown=True,
                spawn_chain="fish_main",
                cooldown_desc="正在冷却中，剩余 12 分钟恢复",
            ),
            (3, 4): SimCell(
                kind="PRODUCER",
                name="咸鱼风干机",
                level=5,
                on_cooldown=False,
                spawn_chain="fish_main",
            ),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=25)],
        stamina=5,
        coins=40,
    )

    report, harness, _mod, res = _run_e2e_scenario(sim, cfg, icon_store=icon_store)
    assert report.ok is True
    assert sim.screen == "hud"
    assert res.metrics["cooldownGeneratorsAvoided"] >= 1
    assert (3, 4) in sim.taps_on_board
    assert sim.orders_submitted_count == 1
    assert sim.coins == 65
    harness.bundle.raw_input.assert_no_forbidden_clicks()


# ---------------------------------------------------------------------------
# 切片 3：意外模态弹窗恢复、时间泡泡跳过、未知网状格缓存与库外图标自学习
# ---------------------------------------------------------------------------


def test_homeland_e2e_unexpected_modal_recovered_and_time_bubble_skipped(
    tmp_path: Path,
) -> None:
    """连点遇意外模态弹窗安全关闭重读状态继续执行；遇时间泡泡直接跳过且绝不花钻解锁。"""
    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")
    cfg = _make_homeland_config(auto_compose=True, submit_orders=True, stamina_reserve=0)

    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
            (1, 2): SimCell(kind="BUBBLE", name="时间泡泡", level=1),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=20)],
        stamina=4,
        coins=100,
        unexpected_modal_on_tap_no=2,
    )

    report, harness, _mod, res = _run_e2e_scenario(sim, cfg, icon_store=icon_store)
    assert report.ok is True
    assert sim.screen == "hud"
    assert sim.unexpected_modals_triggered == 1
    assert sim.modals_closed_count >= 1
    assert res.metrics["modalsRecovered"] >= 1
    assert res.metrics["bubblesSkipped"] >= 1
    # 时间泡泡仍留在盘面未被点击解锁（仅允许首次未知识别单点 1 次，之后永不再点）
    assert sim.taps_on_board.count((1, 2)) <= 1
    assert (1, 2) in sim.board and sim.board[(1, 2)].kind == "BUBBLE"
    assert sim.orders_submitted_count == 1
    assert sim.coins == 120
    harness.bundle.raw_input.assert_no_forbidden_clicks()


def test_homeland_e2e_unknown_cobweb_cached_then_unlocked_and_unknown_icon_learned(
    tmp_path: Path,
) -> None:
    """未知网状格单点读详情栏落盘 SQLite 缓存并在解锁后自动清除；库外新图标自学习落盘热覆盖层。"""
    override_dir = tmp_path / "overrides"
    icon_store = HomelandIconStore(override_dir=override_dir)
    db_path = tmp_path / "cobweb_e2e.db"
    store_db = StateStore(db_path)
    cfg = _make_homeland_config(auto_compose=True, submit_orders=True, stamina_reserve=0)
    acct = store_db.create_account(
        nickname="网状格与自学习角色",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="homeland-learn-1",
        sort_order=1,
        engine_binding={"type": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acct["id"])

    # 盘面：未知网状格 (1, 4) = 鱼(Lv1) + 可移动 鱼(Lv1) + 库外未知图标 (5, 5) = 奇怪贝壳(Lv2)
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (1, 4): SimCell(kind="COBWEB", name="鱼", level=1),
            (2, 4): SimCell(kind="NORMAL", name="鱼", level=1),
            (5, 5): SimCell(kind="NORMAL", name="海螺化石", level=2, unknown_visual=True),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=25)],
        stamina=0,
        coins=10,
    )

    report, harness, _mod, res = _run_e2e_scenario(
        sim,
        cfg,
        icon_store=icon_store,
        store_db=store_db,
        account_id=aid,
    )
    assert report.ok is True
    assert sim.screen == "hud"
    # 网状格被识别学习 -> 同级鱼拖入解锁 -> 合并成生鱼片并交付订单 -> SQLite 网状格缓存自动移除
    assert res.metrics["cobwebsUnlocked"] >= 1
    assert sim.orders_submitted_count == 1
    assert store_db.get_homeland_cobweb_cache(aid) == {}
    # 库外未知图标落盘热覆盖层（永不修改种子目录）
    assert (override_dir / "海螺化石_Lv2_board_clean.png").is_file()
    assert icon_store.source_of("海螺化石", 2, "board_clean") == "override"
    harness.bundle.raw_input.assert_no_forbidden_clicks()


# ---------------------------------------------------------------------------
# 切片 4：独立开关语义（staminaReserve / autoCompose / submitOrders / useCoins / useStaminaBottles < 200）
# ---------------------------------------------------------------------------


def test_homeland_e2e_switch_semantics_reserve_coins_and_stamina_bottles_under_200(
    tmp_path: Path,
) -> None:
    """严格验证独立开关语义：保留体力线放行 0 体力合并与交单；家园币达标即收；体力瓶 <200 逐瓶点击复核。"""
    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")

    # 子场景 A：到达 staminaReserve=15 时停止耗体连点，但继续 0 体力合并并交单
    cfg_reserve = _make_homeland_config(
        auto_compose=True, submit_orders=True, stamina_reserve=15
    )
    sim_reserve = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
            (2, 1): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 2): SimCell(kind="NORMAL", name="鱼", level=1),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=20)],
        stamina=15,
        coins=100,
    )
    rep_a, h_a, _m_a, res_a = _run_e2e_scenario(sim_reserve, cfg_reserve, icon_store=icon_store)
    assert rep_a.ok is True
    assert sim_reserve.taps_on_board == []  # 严禁耗体连点
    assert sim_reserve.stamina == 15
    assert sim_reserve.orders_submitted_count == 1
    assert res_a.metrics["mergesCompleted"] == 1
    h_a.bundle.raw_input.assert_no_forbidden_clicks()

    # 子场景 B：useCoins(Lv4) 仅收 Lv4 家园币不收 Lv2；useStaminaBottles(Lv4) 体力 150<200 仅喝 1 瓶变 250 后立刻停用第 2 瓶
    cfg_consumables = _make_homeland_config(
        auto_compose=False,
        submit_orders=True,
        use_coins=True,
        coin_level=4,
        use_stamina_bottles=True,
        bottle_level=4,
    )
    sim_cons = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (1, 1): SimCell(kind="CONSUMABLE", name="一叠家园币", level=4),
            (1, 2): SimCell(kind="CONSUMABLE", name="少量家园币", level=2),
            (1, 3): SimCell(kind="CONSUMABLE", name="4级体力瓶", level=4),
            (1, 4): SimCell(kind="CONSUMABLE", name="4级体力瓶", level=4),
            (2, 1): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 2): SimCell(kind="NORMAL", name="鱼", level=1),
        },
        orders=[],
        stamina=150,
        coins=200,
        bottle_stamina_gain=100,
    )
    rep_b, h_b, _m_b, res_b = _run_e2e_scenario(sim_cons, cfg_consumables, icon_store=icon_store)
    assert rep_b.ok is True
    assert sim_cons.drags_on_board == []  # autoCompose=False 严禁合并
    assert sim_cons.coins_collected_count == 1
    assert sim_cons.coins == 240  # 200 + 40 (Lv4 家园币)
    assert (1, 2) in sim_cons.board  # Lv2 未达标家园币保留
    assert sim_cons.bottles_collected_count == 1  # 喝第 1 瓶后 150->250 >= 200，立刻停喝第 2 瓶！
    assert sim_cons.stamina == 250
    assert (1, 4) in sim_cons.board  # 第 2 瓶完好保留
    assert res_b.metrics["consumablesUsedCoins"] == 1
    assert res_b.metrics["consumablesUsedBottles"] == 1
    h_b.bundle.raw_input.assert_no_forbidden_clicks()


# ---------------------------------------------------------------------------
# 切片 5：满盘死锁零卖子安全撤退、局部降级、10h 持久化周期与通用运行摘要卡片
# ---------------------------------------------------------------------------


def test_homeland_e2e_full_board_deadlock_zero_sell_degrades_and_persists_10h_cycle(
    tmp_path: Path,
) -> None:
    """0 空位且无可合对/无可交单/无合规可用道具时，绝不卖/删棋子，规范撤退+局部降级+写入 10h 周期并输出完整运行摘要。"""
    from backend.vision.homeland_safety import HOMELAND_BOTTOM_SELL_DELETE_RECT

    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")
    db_path = tmp_path / "deadlock_e2e.db"
    store_db = StateStore(db_path)
    cfg = _make_homeland_config(
        auto_compose=True,
        submit_orders=True,
        stamina_reserve=0,
        use_coins=False,
        use_stamina_bottles=False,
    )
    acct = store_db.create_account(
        nickname="满盘死锁角色",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="homeland-deadlock-1",
        sort_order=1,
        engine_binding={"type": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acct["id"])

    # 构造 7×9 共 63 格完全占满且无任何合法可合并对（木板 + 互异单件棋子 + 1 个生成器）
    full_board: dict[tuple[int, int], SimCell] = {}
    distinct_singles = [
        ("鱼", 1),
        ("生鱼片", 2),
        ("鱼饼", 3),
        ("鱼丸", 4),
        ("烤鱼丸", 5),
        ("烤鱼", 6),
        ("碎布", 1),
        ("布匹", 3),
        ("衣服", 5),
        ("淡水", 2),
        ("净化水", 3),
    ]
    idx = 0
    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) == (4, 3):
                full_board[(r, c)] = SimCell(
                    kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"
                )
            elif idx < len(distinct_singles):
                nm, lv = distinct_singles[idx]
                full_board[(r, c)] = SimCell(kind="NORMAL", name=nm, level=lv)
                idx += 1
            else:
                full_board[(r, c)] = SimCell(kind="WOOD")
    assert len(full_board) == ROWS * COLS == 63

    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board=full_board,
        orders=[SimOrder(tray_index=0, items=[("香煎鱼排", 7)], reward=90)],
        stamina=45,
        coins=320,
    )
    report, harness, mod, res = _run_e2e_scenario(
        sim,
        cfg,
        icon_store=icon_store,
        store_db=store_db,
        account_id=aid,
    )

    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert sim.screen == "hud"
    # 严禁卖/删任何棋子：盘面 63 格完好无损，零点击触碰底部卖出/删除禁区与黑名单
    assert len(sim.board) == 63
    sx1, sy1, sx2, sy2 = HOMELAND_BOTTOM_SELL_DELETE_RECT
    for act in harness.bundle.raw_input.clicks:
        assert not (sx1 <= act.x <= sx2 and sy1 <= act.y <= sy2)
    harness.bundle.raw_input.assert_no_forbidden_clicks()

    # 满盘死锁属于合法退出，必须写入 completed_at + 10h 持久化周期（跨重启保留）
    reopened = StateStore(db_path)
    cds = reopened.get_module_cooldowns(aid, HOMELAND_MODULE_ID)
    assert HOMELAND_WORKSHOP_COOLDOWN_KEY in cds
    due_ms = int(cds[HOMELAND_WORKSHOP_COOLDOWN_KEY])
    assert due_ms >= res.completed_at_ms + HOMELAND_WORKSHOP_INTERVAL_MS  # type: ignore[operator]

    # 满盘死锁在通用运行卡片与运行摘要日志中完整呈现体力、家园币、统计、空位 0 与下次 10h 到期时间
    assert res.completed_cleanly is True
    assert res.next_due_at_ms == due_ms
    assert res.metrics["deadlock"] is True
    assert res.metrics["latestStamina"] == 45
    assert res.metrics["latestCoins"] == 320
    assert res.metrics["emptyCells"] == 0
    assert res.metrics["ordersSubmitted"] == 0
    assert res.metrics["mergesCompleted"] == 0
    assert res.metrics["cobwebsUnlocked"] == 0

    card = mod.build_card(harness.ctx)
    assert card is not None
    assert card.card_name == "建筑"
    assert card.alert is not None and "死锁" in card.alert["text"]
    kv_map = {it["label"]: it["value"] for it in card.kv_list}
    assert kv_map["工坊体力"] == "45"
    assert kv_map["家园币"] == "320"
    assert kv_map["盘面空位"] == "0 格"
    assert "交单 0 / 合成 0 / 解格 0" in kv_map["本轮统计"]
    assert kv_map["下次唤醒"] != "--"

    # 未满 10h 静默等待，满 10h 再次可运行
    task = mod.workshop_task
    rt_state = {"cooldowns": {f"{HOMELAND_MODULE_ID}:{HOMELAND_WORKSHOP_COOLDOWN_KEY}": due_ms}}
    wait_elig = task.evaluate_eligibility(
        EligibilityView(
            account_id=aid,
            day_key="2026-12-20",
            now_ms=due_ms - 10_000,
            desired_config=cfg,
            runtime_state=rt_state,
        )
    )
    assert wait_elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert wait_elig.persistent_schedule is True
    run_elig = task.evaluate_eligibility(
        EligibilityView(
            account_id=aid,
            day_key="2026-12-20",
            now_ms=due_ms,
            desired_config=cfg,
            runtime_state=rt_state,
        )
    )
    assert run_elig.status is TaskEligibilityStatus.RUNNABLE


# ---------------------------------------------------------------------------
# 切片 6：中途硬中断/软抢占绝不推进 10h 周期，恢复后继续跑完再写入 completed_at + 10h
# ---------------------------------------------------------------------------


def test_homeland_e2e_mid_run_interrupt_does_not_advance_10h_and_resumes_to_completion(
    tmp_path: Path,
) -> None:
    """中途遭遇外层硬中断或内层软抢占未跑完时绝不推进 10h 计时，恢复后继续跑完再落盘 completed_at + 10h。"""
    from backend.vision.ports import OperationInterruptedError

    icon_store = HomelandIconStore(override_dir=tmp_path / "overrides")
    db_path = tmp_path / "resume_e2e.db"
    store_db = StateStore(db_path)
    cfg = _make_homeland_config(auto_compose=True, submit_orders=True, stamina_reserve=0)
    acct = store_db.create_account(
        nickname="中断续跑角色",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="homeland-resume-1",
        sort_order=1,
        engine_binding={"type": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acct["id"])

    # 第 1 次：在连点后的落位动画等待切片中触发外层硬中断（人工退让 / 急停）
    sim_int = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=25)],
        stamina=4,
        coins=100,
    )
    tpl_store = VisionTemplateStore()
    h_int = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    h_int.ctx.desired_config = cfg
    h_int.ctx.post_click_settle_s = 0.0
    h_int.ctx.account_id = aid
    h_int.ctx.sink = EngineSink(store_db)
    sim_int.attach(h_int)

    def _trigger_hard_interrupt_mid_burst(clk: Any) -> None:
        if len(sim_int.taps_on_board) >= 2 and clk.total_slept_s >= 0.15:
            h_int.bundle.activity_monitor.trigger_human_input("mouse_move")

    h_int.bundle.clock.set_slice_hook(_trigger_hard_interrupt_mid_burst)
    task_1 = IslandHomelandWorkshopTask(icon_store=icon_store)
    mod_1 = IslandHomelandModule(workshop_task=task_1)
    runner_1 = StandaloneTaskRunner(registry=ModuleRegistry([mod_1]))
    with pytest.raises(OperationInterruptedError):
        asyncio.run(runner_1.run_task_unit(task_1, h_int.ctx))

    # 硬中断未跑完：严禁推进 10h 周期，也不调用撤退（仍在工坊原地停手）
    assert store_db.get_module_cooldowns(aid, HOMELAND_MODULE_ID) == {}
    assert sim_int.screen == "workshop"

    # 第 2 次：内层软抢占中途让出 -> 规范撤退回干净主界面，同样严禁提前推进 10h 周期
    sim_preempt = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
            (2, 1): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 2): SimCell(kind="NORMAL", name="鱼", level=1),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=25)],
        stamina=4,
        coins=100,
    )
    h_pre = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    h_pre.ctx.desired_config = cfg
    h_pre.ctx.post_click_settle_s = 0.0
    h_pre.ctx.account_id = aid
    h_pre.ctx.sink = EngineSink(store_db)
    h_pre.ctx._preempt_check_fn = lambda: len(sim_preempt.drags_on_board) >= 1
    sim_preempt.attach(h_pre)

    task_2 = IslandHomelandWorkshopTask(icon_store=icon_store)
    mod_2 = IslandHomelandModule(workshop_task=task_2)
    runner_2 = StandaloneTaskRunner(registry=ModuleRegistry([mod_2]))
    rep_pre = asyncio.run(runner_2.run_task_unit(task_2, h_pre.ctx))
    assert rep_pre.pipeline_report is not None
    assert rep_pre.pipeline_report.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert sim_preempt.screen == "hud"
    assert store_db.get_module_cooldowns(aid, HOMELAND_MODULE_ID) == {}

    # 第 3 次：人工/抢占恢复后继续跑完 -> 此时才写入 completed_at + 10h 持久化周期！
    sim_resume = HomelandE2ESimulator(
        icon_store=icon_store,
        board=dict(sim_preempt.board),
        orders=list(sim_preempt.orders),
        stamina=sim_preempt.stamina,
        coins=sim_preempt.coins,
    )
    rep_ok, h_ok, _mod_ok, res_ok = _run_e2e_scenario(
        sim_resume,
        cfg,
        icon_store=icon_store,
        store_db=store_db,
        account_id=aid,
    )
    assert rep_ok.ok is True
    assert sim_resume.screen == "hud"
    assert sim_resume.orders_submitted_count == 1
    cds_final = store_db.get_module_cooldowns(aid, HOMELAND_MODULE_ID)
    assert HOMELAND_WORKSHOP_COOLDOWN_KEY in cds_final
    assert int(cds_final[HOMELAND_WORKSHOP_COOLDOWN_KEY]) == res_ok.next_due_at_ms
    h_ok.bundle.raw_input.assert_no_forbidden_clicks()


# ---------------------------------------------------------------------------
# 切片 7：真实全闭环（零 batch_hook 注入）6 项自治任务离线契约测试矩阵与实机夹具协同校验
# ---------------------------------------------------------------------------


def _build_full_e2e_homeland_contract_scenario(tmp_path: Path) -> Any:
    """构造不注入任何 `workshop_batch_hook` 的真实全闭环 6 项离线契约测试矩阵场景。"""
    from backend.engine.modules.island.homeland import HOMELAND_WORKSHOP_TASK_ID
    from tests.helpers.task_contract_matrix import ContractCaseSetup, TaskContractScenario

    icon_store = HomelandIconStore(override_dir=tmp_path / "matrix_overrides")
    tpl_store = VisionTemplateStore()

    def _make_setup(
        *,
        mode: str,
        expected_status: TaskOutcomeStatus | None = None,
        expect_progress: bool | None = None,
        expect_degraded_fp: bool = False,
    ) -> ContractCaseSetup:
        cfg = _make_homeland_config(
            auto_compose=(mode != "noop"),
            submit_orders=True,
            stamina_reserve=0,
            buy_free=False,
        )
        if mode == "noop":
            board: dict[tuple[int, int], SimCell] = {}
            orders: list[SimOrder] = []
        else:
            board = {
                (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
                (2, 1): SimCell(kind="NORMAL", name="鱼", level=1),
                (2, 2): SimCell(kind="NORMAL", name="鱼", level=1),
            }
            orders = [SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=35)]

        sim = HomelandE2ESimulator(
            icon_store=icon_store,
            board=board,
            orders=orders,
            stamina=4,
            coins=100,
            fail_entry_anchor=(mode == "false_positive"),
        )
        harness = build_contract_offline_context(
            frames=[("init", synthesize_clean_hud_frame(tpl_store))],
            registry=ModuleRegistry([]),
            template_store=tpl_store,
        )
        harness.ctx.desired_config = cfg
        harness.ctx.post_click_settle_s = 0.0
        if mode == "soft_preempt":
            harness.ctx._preempt_check_fn = lambda: len(sim.taps_on_board) >= 2
        sim.attach(harness)

        # 关键：不注入任何 workshop_batch_hook / daily_free_hook，100% 跑真实生产闭环！
        task = IslandHomelandWorkshopTask(icon_store=icon_store)
        mod = IslandHomelandModule(workshop_task=task)
        reg = ModuleRegistry([mod])
        return ContractCaseSetup(
            unit=task,
            harness=harness,
            registry=reg,
            expected_outcome_status=expected_status,
            expect_made_progress=expect_progress,
            expect_degraded_on_false_positive=expect_degraded_fp,
            expected_post_withdraw_check=(
                (
                    lambda h_arg, _rep: (
                        f"{HOMELAND_MODULE_ID}:{HOMELAND_WORKSHOP_COOLDOWN_KEY}"
                        not in (h_arg.ctx.runtime_state.get("cooldowns") or {})
                    )
                )
                if mode == "soft_preempt"
                else None
            ),
        )

    return TaskContractScenario(
        task_id=HOMELAND_WORKSHOP_TASK_ID,
        normal_flow=lambda: _make_setup(
            mode="normal",
            expected_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_progress=True,
        ),
        verified_noop=lambda: _make_setup(
            mode="noop",
            expected_status=TaskOutcomeStatus.COMPLETED,
            expect_progress=False,
        ),
        false_positive=lambda: _make_setup(
            mode="false_positive",
            expect_degraded_fp=True,
        ),
        soft_preempt_and_recovery=lambda: _make_setup(
            mode="soft_preempt",
            expected_status=TaskOutcomeStatus.PREEMPTED,
        ),
        hard_interrupt=lambda: _make_setup(mode="normal"),
    )


@pytest.mark.parametrize(
    "case_id",
    (
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ),
)
def test_homeland_e2e_full_production_loop_6_item_contract_matrix(
    case_id: str,
    tmp_path: Path,
) -> None:
    """零 batch_hook 注入的完整家园工坊闭环通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    scenario = _build_full_e2e_homeland_contract_scenario(tmp_path)
    run_contract_matrix_case(scenario, case_id)


def test_homeland_e2e_live_fixture_or_synthetic_vision_to_solver_to_safety_pipeline(
    tmp_path: Path,
) -> None:
    """实机脱敏夹具（本地 0 skipped）与合成帧（CI 0 skipped）全链路验证：视觉快照 → 求解器决策 → 强上下文安全门禁。"""
    from backend.engine.modules.island.homeland.batch_state import (
        BatchRunState as _BatchRunState,
        build_solver_state as _build_solver_state,
    )
    from backend.engine.modules.island.homeland.solver import WorkshopSolverConfig, plan_next_action
    from backend.engine.modules.island.homeland.vision import inspect_workshop_frame
    from tests.helpers.homeland_fixtures import LIVE_PROBE_INITIAL_COBWEBS, make_transcript_ocr_fn

    icon_store = HomelandIconStore(override_dir=tmp_path / "fixture_overrides")
    live_dir = resolve_homeland_live_fixture_dir()
    if live_dir is not None:
        frames, _meta = load_homeland_live_fixtures()
        frame_id = "workshop_v2_order_ready_1"
        frame_bgr = frames[frame_id]
        ocr_fn = make_transcript_ocr_fn(frame_id)
        cobweb_cache = HomelandCobwebCache(initial=LIVE_PROBE_INITIAL_COBWEBS)
    else:
        frame_bgr = build_synthetic_workshop_frame(
            icon_store,
            pieces={
                (4, 3): ("咸鱼风干机", 5, "board_clean"),
                (2, 1): ("烤鱼丸", 5, "board_checked"),
            },
            producer_cells={(4, 3)},
            checked_cells={(2, 1)},
            order_trays=[[("烤鱼丸", 5, True, 0)], [], []],
            ready_order_tray=0,
        )
        spec = ORDER_TRAY_SPECS[0]
        rx = (spec.x1 + 110) - 30
        ry = 288 - 265

        def ocr_fn(_img: np.ndarray, _roi: tuple[int, int, int, int], roi_name: str = "") -> list[OcrLine]:
            table = {
                "homeland_anchor_warehouse": [OcrLine(text="仓库", confidence=0.98, bbox=(26, 39, 82, 73))],
                "homeland_anchor_shelter": [OcrLine(text="庇护所", confidence=0.98, bbox=(28, 39, 108, 70))],
                "homeland_stamina": [OcrLine(text="30", confidence=0.98, bbox=(20, 8, 90, 32))],
                "homeland_coins": [OcrLine(text="180", confidence=0.98, bbox=(20, 8, 90, 32))],
                "homeland_ready_order": [
                    OcrLine(text="完成", confidence=0.98, bbox=(rx - 22, ry - 12, rx + 22, ry + 12))
                ],
            }
            return table.get(roi_name, [])

        cobweb_cache = HomelandCobwebCache()

    snap = inspect_workshop_frame(
        frame_bgr,
        icon_store=icon_store,
        ocr_roi_fn=ocr_fn,
        cobweb_cache=cobweb_cache,
    )
    assert snap.in_workshop is True
    assert snap.modal.is_open is False
    assert snap.ready_order_button is not None
    assert snap.board is not None

    dummy_frame = CapturedFrame(frame_bgr=frame_bgr, timestamp_s=0.0, frame_id="live_check")
    board_state = _build_solver_state(snap, _BatchRunState(cur_frame=dummy_frame))
    plan = plan_next_action(
        board_state,
        WorkshopSolverConfig(auto_compose=True, submit_orders=True),
    )
    assert plan.kind == "submit_order"
    assert plan.submit_order is not None

    # 同步校验初始干净工坊帧（实机 workshop_v2_start 或合成帧）：1 帧直认并产出合法合并或连点决策
    if live_dir is not None:
        start_bgr = frames["workshop_v2_start"]
        start_ocr = make_transcript_ocr_fn("workshop_v2_start")
    else:
        start_bgr = build_synthetic_workshop_frame(
            icon_store,
            pieces={
                (4, 3): ("咸鱼风干机", 5, "board_clean"),
                (2, 1): ("鱼", 1, "board_clean"),
                (2, 2): ("鱼", 1, "board_clean"),
            },
            producer_cells={(4, 3)},
            order_trays=[[("鱼饼", 3, False, 0)], [], []],
        )

        def start_ocr(_img: np.ndarray, _roi: tuple[int, int, int, int], roi_name: str = "") -> list[OcrLine]:
            return {
                "homeland_anchor_warehouse": [OcrLine(text="仓库", confidence=0.98, bbox=(26, 39, 82, 73))],
                "homeland_anchor_shelter": [OcrLine(text="庇护所", confidence=0.98, bbox=(28, 39, 108, 70))],
                "homeland_stamina": [OcrLine(text="40", confidence=0.98, bbox=(20, 8, 90, 32))],
                "homeland_coins": [OcrLine(text="180", confidence=0.98, bbox=(20, 8, 90, 32))],
            }.get(roi_name, [])

    start_snap = inspect_workshop_frame(
        start_bgr,
        icon_store=icon_store,
        ocr_roi_fn=start_ocr,
        cobweb_cache=cobweb_cache,
    )
    assert start_snap.in_workshop is True
    assert start_snap.board is not None
    start_state = _build_solver_state(
        start_snap,
        _BatchRunState(cur_frame=CapturedFrame(frame_bgr=start_bgr, timestamp_s=0.0, frame_id="start_check")),
    )
    start_plan = plan_next_action(
        start_state,
        WorkshopSolverConfig(auto_compose=True, submit_orders=True),
    )
    assert start_plan.kind in ("merge_wave", "burst_tap", "submit_order", "use_consumable")


def test_verify_homeland_workshop_on_all_live_fixtures_or_synthetic_parity(
    tmp_path: Path,
) -> None:
    """实机 24 帧脱敏夹具（或 CI 合成帧）直连 OpenCVVisionPipeline.verify_homeland_workshop：
    - 全部干净工坊帧必须返回 verified=True, modal_open=False（含订单栏 +60/+12/完成 OCR 时绝不误判 unknown_modal）；
    - 商店/购买体力/仓库/合成树模态帧必须准确识别对应模态类型、发布专属 Layer A 禁区，
      并在允许对应模态且单底栏锚点在场时放行强上下文点击证明（含 order_tree 关窗）。
    """
    from backend.engine.modules.island.homeland.nav import HOMELAND_MODAL_OUTSIDE_SAFE_PT
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports
    from tests.helpers.homeland_fixtures import (
        EXPECTED_LIVE_FRAME_COUNT,
        make_transcript_ocr_fn,
    )

    icon_store = HomelandIconStore(override_dir=tmp_path / "verify_overrides")
    live_dir = resolve_homeland_live_fixture_dir()
    store = VisionTemplateStore()

    if live_dir is not None:
        frames, _meta = load_homeland_live_fixtures()
        assert len(frames) == EXPECTED_LIVE_FRAME_COUNT

        non_workshop_ids = {
            "base_resident_exit",
            "base_command_center",
            "shelter_home",
            "shelter_entry_alt",
        }
        modal_expectations: dict[str, tuple[str, tuple[str, ...]]] = {
            "workshop_modal_shop": ("shop", ("homeland_shop_diamond_zone",)),
            "workshop_modal_stamina": (
                "buy_stamina",
                ("homeland_stamina_diamond_row", "homeland_stamina_cash_pack"),
            ),
            "workshop_modal_warehouse": ("warehouse", ("homeland_warehouse_expand_diamond",)),
            "workshop_modal_water_tree": ("order_tree", ()),
            "workshop_modal_fish_tree": ("order_tree", ()),
        }
        clean_workshop_ids = [
            fid
            for fid in frames
            if fid not in non_workshop_ids and fid not in modal_expectations
        ]
        assert len(clean_workshop_ids) == 15

        bundle = build_offline_platform_ports(
            frames=[(fid, img) for fid, img in frames.items()],
            template_store=store,
        )

        def _live_ocr_resolver(
            _roi_bgr: np.ndarray,
            frame_id: str | None,
            roi_name: str | None,
            roi_bbox: tuple[int, int, int, int] | None,
        ) -> list[OcrLine]:
            if not frame_id or frame_id not in frames:
                return []
            fn = make_transcript_ocr_fn(frame_id)
            bbox = roi_bbox if roi_bbox is not None else (0, 0, 1, 1)
            # 模拟实机对 homeland_modal_title (与订单奖励栏重叠) 会读到 +60 +12 的场景
            if roi_name == "homeland_modal_title":
                return fn(frames[frame_id], (200, 260, 700, 430), "homeland_recipe_title")
            return fn(frames[frame_id], bbox, roi_name or "")

        bundle.ocr._resolver = _live_ocr_resolver

        # 1. 非工坊帧必须拒绝
        for fid in sorted(non_workshop_ids):
            ver = bundle.vision.homeland_safety.verify_homeland_workshop(frames[fid], frame_id=fid)
            assert ver.verified is False, f"非工坊帧 {fid} 不应通过工坊验真"

        # 2. 全部 15 帧干净工坊帧必须 100% 返回 verified=True, modal_open=False
        for fid in clean_workshop_ids:
            ver = bundle.vision.homeland_safety.verify_homeland_workshop(frames[fid], frame_id=fid)
            assert ver.verified is True, f"干净工坊帧 {fid} 验真失败: {ver.reasons}"
            assert ver.modal_open is False, f"干净工坊帧 {fid} 误报模态: {ver.modal_kind}"
            assert ver.modal_kind == "none"
            hazard_kinds = {h.kind for h in ver.hazards}
            assert {
                "homeland_top_diamond_bar",
                "homeland_bottom_sell_delete",
                "homeland_vip_auto_merge",
            }.issubset(hazard_kinds)

        # 3. 全部 5 帧工坊模态帧必须精准分类、发布对应 Layer A 禁区，且允许对应模态时放行单锚点关窗证明
        for fid, (expected_kind, expected_hazard_kinds) in modal_expectations.items():
            ver_blocked = bundle.vision.homeland_safety.verify_homeland_workshop(frames[fid], frame_id=fid)
            assert ver_blocked.verified is False
            assert ver_blocked.modal_open is True
            assert ver_blocked.modal_kind == expected_kind, (
                f"模态帧 {fid} 期望 {expected_kind}，实际 {ver_blocked.modal_kind}"
            )

            ver_allowed = bundle.vision.homeland_safety.verify_homeland_workshop(
                frames[fid],
                frame_id=fid,
                allow_modal_kinds=(expected_kind,),  # type: ignore[arg-type]
            )
            assert ver_allowed.verified is True, f"允许模态 {expected_kind} 时 {fid} 验真失败: {ver_allowed.reasons}"
            assert ver_allowed.modal_open is True
            assert ver_allowed.modal_kind == expected_kind
            hazard_kinds = {h.kind for h in ver_allowed.hazards}
            for hk in expected_hazard_kinds:
                assert hk in hazard_kinds, f"{fid} 缺少 Layer A 禁区 {hk}"

            if expected_kind == "order_tree":
                close_proof = bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
                    frames[fid],
                    frame_id=fid,
                    target=HOMELAND_MODAL_OUTSIDE_SAFE_PT,
                    allow_modal_kinds=("order_tree",),
                    action_word="关闭合成树",
                )
                assert close_proof is not None, f"合成树弹窗 {fid} 未能签发关窗强上下文证明"
        return

    # CI 无实机夹具时，构造干净帧（含 +60 +12 订单栏噪声 OCR）与 4 类模态帧执行同等契约断言
    clean_frame = build_synthetic_workshop_frame(icon_store)
    shop_frame = build_synthetic_workshop_frame(icon_store, darkened_modal=True, modal_kind="shop")
    stamina_frame = build_synthetic_workshop_frame(icon_store, darkened_modal=True, modal_kind="buy_stamina")
    warehouse_frame = build_synthetic_workshop_frame(icon_store, darkened_modal=True)
    tree_frame = build_synthetic_workshop_frame(icon_store, darkened_modal=True)
    bundle = build_offline_platform_ports(
        frames=[
            ("ci_clean", clean_frame),
            ("ci_shop", shop_frame),
            ("ci_stamina", stamina_frame),
            ("ci_warehouse", warehouse_frame),
            ("ci_tree", tree_frame),
        ],
        template_store=store,
    )
    bundle.ocr.register("ci_clean", "homeland_warehouse_anchor", [OcrLine("仓库", 0.98, (26, 39, 82, 73))])
    bundle.ocr.register("ci_clean", "homeland_shelter_anchor", [OcrLine("庇护所", 0.98, (28, 39, 108, 70))])
    bundle.ocr.register(
        "ci_clean",
        "homeland_modal_title",
        [OcrLine("+60", 0.95, (0, 18, 48, 42)), OcrLine("+12", 0.95, (288, 20, 334, 42))],
    )
    ver_clean = bundle.vision.homeland_safety.verify_homeland_workshop(clean_frame, frame_id="ci_clean")
    assert ver_clean.verified is True
    assert ver_clean.modal_open is False
    assert ver_clean.modal_kind == "none"

    for fid, img, kind, title_txt, req_hazards in (
        ("ci_shop", shop_frame, "shop", "商店", ("homeland_shop_diamond_zone",)),
        ("ci_stamina", stamina_frame, "buy_stamina", "购买体力", ("homeland_stamina_diamond_row", "homeland_stamina_cash_pack")),
        ("ci_warehouse", warehouse_frame, "warehouse", "仓库", ("homeland_warehouse_expand_diamond",)),
        ("ci_tree", tree_frame, "order_tree", "海藻酒 等级7", ()),
    ):
        bundle.ocr.register(fid, "homeland_shelter_anchor", [OcrLine("庇护所", 0.95, (28, 39, 108, 70))])
        bundle.ocr.register(fid, "homeland_modal_body", [OcrLine(title_txt, 0.98, (180, 20, 340, 70))])
        ver_m = bundle.vision.homeland_safety.verify_homeland_workshop(
            img,
            frame_id=fid,
            allow_modal_kinds=(kind,),  # type: ignore[arg-type]
        )
        assert ver_m.verified is True
        assert ver_m.modal_open is True
        assert ver_m.modal_kind == kind
        h_kinds = {h.kind for h in ver_m.hazards}
        for rk in req_hazards:
            assert rk in h_kinds
        if kind == "order_tree":
            assert (
                bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
                    img,
                    frame_id=fid,
                    target=HOMELAND_MODAL_OUTSIDE_SAFE_PT,
                    allow_modal_kinds=("order_tree",),
                )
                is not None
            )


def test_verify_homeland_workshop_ci_synthetic_parity_when_live_fixtures_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """确认 CI 无实机夹具时，verify_homeland_workshop 合成帧分支同样 0 skipped 严格执行。"""
    monkeypatch.setattr(
        "tests.test_homeland_workshop_e2e.resolve_homeland_live_fixture_dir",
        lambda: None,
    )
    test_verify_homeland_workshop_on_all_live_fixtures_or_synthetic_parity(tmp_path)


def test_homeland_diamond_bubble_live_layer_a_hazard_premarks_and_blocks_clicks_and_drags(
    tmp_path: Path,
) -> None:
    """注入真实 LiveLayerAHazard(kind='homeland_diamond_bubble', ...) 必须预标记为泡泡且整轮零点击、零拖拽。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        mark_diamond_bubble_cells as _mark_diamond_bubble_cells,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland.vision import cell_center
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings
    from backend.vision.calibration import LiveLayerAHazard

    # 1. 单元边界：真实 LiveLayerAHazard.zone_name == "layer_a:homeland_diamond_bubble"
    bubble_rc = (2, 4)
    bx, by = cell_center(*bubble_rc)
    real_hazard = LiveLayerAHazard(
        kind="homeland_diamond_bubble",
        x1=int(bx - 45),
        y1=int(by - 45),
        x2=int(bx + 45),
        y2=int(by + 45),
        frame_id="bubble_f1",
        detail="工坊钻石泡泡 (💎30)",
    )
    assert real_hazard.zone_name == "layer_a:homeland_diamond_bubble"

    dummy_frame = CapturedFrame(
        frame_bgr=np.zeros((1674, 894, 3), dtype=np.uint8),
        timestamp_s=0.0,
        frame_id="bubble_f1",
    )
    st = _BatchRunState(cur_frame=dummy_frame)
    _mark_diamond_bubble_cells((real_hazard,), st)
    assert bubble_rc in st.bubble_coords
    assert st.bubbles_skipped == 1

    # 2. 端到端闭环：棋盘上 (2,4) 存在钻石泡泡（由 OCR 检出 💎30 发布 LiveLayerAHazard），
    #    即使 (2,4) 与 (2,3) 同为可合棋子，整轮也绝不能点击或拖拽 (2,4)！
    icon_store = HomelandIconStore(override_dir=tmp_path / "bubble_overrides")
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (2, 3): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 4): SimCell(kind="NORMAL", name="鱼", level=1),
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
        },
        orders=[SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=20)],
        stamina=0,
        coins=100,
        screen="workshop",
    )
    tpl_store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)
    orig_resolver = harness.bundle.ocr._resolver

    def _ocr_with_diamond_bubble(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi_bbox: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if roi_name == "homeland_board_scan":
            # HOMELAND_BOARD_SCAN_ROI=(50, 430, 845, 1445)
            rel_x = int(bx - 50)
            rel_y = int(by - 430)
            return [OcrLine(text="💎30", confidence=0.96, bbox=(rel_x - 20, rel_y - 15, rel_x + 20, rel_y + 15))]
        return orig_resolver(roi_bgr, frame_id, roi_name, roi_bbox)

    harness.bundle.ocr._resolver = _ocr_with_diamond_bubble

    init_frame = harness.bundle.ports.window.capture_frame()
    res = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=init_frame,
            settings=HomelandWorkshopSettings(
                enabled=True, auto_compose=True, submit_orders=True, stamina_reserve=0
            ),
            icon_store=sim.icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                drag_duration_s=0.0,
                drag_gap_s=0.0,
                merge_wave_settle_s=0.0,
                learn_tap_settle_s=0.0,
            ),
        )
    )
    assert res.metrics["bubblesSkipped"] >= 1
    assert bubble_rc not in sim.taps_on_board
    assert all(src != bubble_rc and dst != bubble_rc for src, dst in sim.drags_on_board)

    # 断言整轮对该钻石泡泡格零点击、零拖拽（包括起终点）
    for act in harness.bundle.raw_input.actions:
        if act.kind in ("click", "mouse_down", "mouse_up") and act.x is not None and act.y is not None:
            dist = ((act.x - bx) ** 2 + (act.y - by) ** 2) ** 0.5
            assert dist > 45.0, f"严禁触碰钻石泡泡格 {bubble_rc}，却捕获动作 {act}"


def test_homeland_batch_transient_skip_vs_permanent_pruning_and_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CODING_STANDARDS §1：当帧验真失败/防双击仅当圈跳过，绝不永久标泡泡或永久拉黑，且盘面变动自动失效黑名单。"""
    from backend.engine.modules.island.homeland.batch_actions import (
        execute_merge_wave as _execute_merge_wave,
    )
    from backend.engine.modules.island.homeland.batch_learning import (
        learn_single_unknown_cell as _learn_single_unknown_cell,
        learn_unknown_cells_if_needed as _learn_unknown_cells_if_needed,
    )
    from backend.engine.modules.island.homeland.batch_state import (
        BatchRunState as _BatchRunState,
        HomelandBatchTimings,
    )
    from backend.engine.modules.island.homeland.solver import MergeStep, MergeWaveAction
    from backend.engine.modules.island.homeland.vision import (
        BoardCell as VisionBoardCell,
        BoardRecognitionResult,
        BoardScanStats,
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )
    from backend.engine.modules.island.homeland.web_cache import HomelandCobwebCache
    from backend.vision.ports import ForbiddenClickError

    icon_store = HomelandIconStore(override_dir=tmp_path / "pruning_overrides")
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (2, 1): SimCell(kind="NORMAL", name="鱼", level=1),
            (2, 2): SimCell(kind="NORMAL", name="鱼", level=1),
            (3, 3): SimCell(kind="NORMAL", name="自定义未知棋子", level=2),
        },
        orders=[SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=20)],
        stamina=10,
        coins=100,
        screen="workshop",
    )
    tpl_store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    ws_frame = harness.bundle.ports.window.capture_frame()
    state = _BatchRunState(cur_frame=ws_frame)
    cobweb_cache = HomelandCobwebCache()
    fast_timings = HomelandBatchTimings(
        drag_duration_s=0.0,
        drag_gap_s=0.0,
        merge_wave_settle_s=0.0,
        learn_tap_settle_s=0.0,
    )

    # 1. _learn_single_unknown_cell：homeland_context_click 返回 False（当帧验真未过）绝不写入 bubble_coords！
    board_cells = {
        (3, 3): VisionBoardCell(row=3, col=3, kind="UNKNOWN"),
        (0, 0): VisionBoardCell(row=0, col=0, kind="EMPTY"),
    }
    monkeypatch.setattr(
        "backend.engine.modules.island.homeland.batch_learning.homeland_context_click",
        lambda *_a, **_kw: False,
    )
    _learn_single_unknown_cell(
        harness.ctx,
        board_cells,
        (3, 3),
        state,
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        timings=fast_timings,
    )
    assert (3, 3) not in state.bubble_coords
    assert state.bubbles_skipped == 0
    assert board_cells[(3, 3)].kind != "BUBBLE"

    # 2. 满盘触发 skipped_for_double_tap_safety 时，绝不永久锁死 learned_unknown_attempted，后续腾出空位可重试学习
    full_cells = {
        (3, 3): VisionBoardCell(row=3, col=3, kind="UNKNOWN"),
    }
    state.last_selected = (3, 3)
    snap_full = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=10,
        coins=100,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=220.0),
        board=BoardRecognitionResult(
            cells=full_cells,
            unknown_coords=[(3, 3)],
            unlocked_cobweb_coords=[],
            flying_coins_active=False,
            stats=BoardScanStats(unknown_count=1),
        ),
        orders=(),
    )
    _learn_unknown_cells_if_needed(
        harness.ctx,
        snap_full,
        state,
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        timings=fast_timings,
    )
    assert (3, 3) not in state.learned_unknown_attempted

    # 3. 真正抛出 ForbiddenClickError 时才将坐标写入 bubble_coords
    def _raise_forbidden(*_a: Any, **_kw: Any) -> bool:
        raise ForbiddenClickError(
            zone_name="layer_a:homeland_diamond_bubble",
            x=400.0,
            y=800.0,
            original_x=400.0,
            original_y=800.0,
            stage="pre_jitter",
            label="test",
        )

    monkeypatch.setattr(
        "backend.engine.modules.island.homeland.batch_learning.homeland_context_click",
        _raise_forbidden,
    )
    state.last_selected = None
    _learn_single_unknown_cell(
        harness.ctx,
        board_cells,
        (3, 3),
        state,
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        timings=fast_timings,
    )
    assert (3, 3) in state.bubble_coords
    assert state.bubbles_skipped == 1

    # 4. _execute_merge_wave：dragged=False（当帧未验真）绝不写入跨圈 failed_merges
    monkeypatch.setattr(
        "backend.engine.modules.island.homeland.batch_actions.homeland_context_drag",
        lambda *_a, **_kw: False,
    )
    step = MergeStep(
        src=(2, 1),
        dst=(2, 2),
        item_name="鱼",
        level=1,
        result_name="生鱼片",
        result_level=2,
    )
    progressed, preempted = _execute_merge_wave(
        harness.ctx,
        MergeWaveAction(steps=(step,)),
        state,
        cobweb_cache=cobweb_cache,
        timings=fast_timings,
    )
    assert progressed is False and preempted is False
    assert ((2, 1), (2, 2)) not in state.failed_merges
    assert ((2, 2), (2, 1)) not in state.failed_merges

    # 5. 真正拖拽失败加入 failed_merges 后，一旦相关坐标成功参与合并（盘面变动），必须自动失效该黑名单项
    state.failed_merges.add(((2, 1), (2, 5)))
    state.failed_merges.add(((2, 5), (2, 1)))
    monkeypatch.undo()
    progressed2, _ = _execute_merge_wave(
        harness.ctx,
        MergeWaveAction(steps=(step,)),
        state,
        cobweb_cache=cobweb_cache,
        timings=fast_timings,
    )
    assert progressed2 is True
    assert ((2, 1), (2, 5)) not in state.failed_merges
    assert ((2, 5), (2, 1)) not in state.failed_merges


def test_homeland_batch_switch_isolation_for_unknown_learning_and_order_learning(
    tmp_path: Path,
) -> None:
    """关 autoCompose 且关消耗品时绝不擅自点棋盘未知格；关 submitOrders 且有就绪单时不跳过其余订单槽学习。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        learn_unmatched_orders_if_needed as _learn_unmatched_orders_if_needed,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland.vision import (
        UnmatchedOrderSlot,
        WorkshopFrameSnapshot,
        WorkshopModalState,
        WorkshopOrder as VisionWorkshopOrder,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    icon_store = HomelandIconStore(override_dir=tmp_path / "switch_iso_overrides")
    fast_timings = HomelandBatchTimings(
        burst_tap_interval_s=0.0,
        burst_settle_s=0.0,
        drag_duration_s=0.0,
        drag_gap_s=0.0,
        merge_wave_settle_s=0.0,
        learn_tap_settle_s=0.0,
    )

    # A. autoCompose=False, useCoins=False, useStaminaBottles=False -> 盘面有未知棋子也必须零点击棋盘！
    sim_off = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (3, 3): SimCell(kind="NORMAL", name="神秘未知鱼", level=2),
            (0, 0): SimCell(kind="COBWEB", name="螺丝", level=1),
        },
        orders=[SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=20)],
        stamina=30,
        coins=100,
        screen="workshop",
    )
    tpl_store = VisionTemplateStore()
    harness_off = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness_off.ctx.post_click_settle_s = 0.0
    sim_off.attach(harness_off)

    res_off = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness_off.ctx,
            frame=harness_off.bundle.ports.window.capture_frame(),
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=False,
                submit_orders=False,
                use_coins=False,
                use_stamina_bottles=False,
            ),
            icon_store=icon_store,
            timings=fast_timings,
        )
    )
    assert res_off.completed_cleanly is True
    assert sim_off.taps_on_board == [], f"关闭合成与道具开关时不得擅自点击棋盘未知格: {sim_off.taps_on_board}"

    # B. submit_orders=False 且顶部存在就绪单按钮时，仍须继续学习其余未命中订单槽位
    sim_order = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(2, 1): SimCell(kind="NORMAL", name="鱼饼", level=3)},
        orders=[
            SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=20),
            SimOrder(tray_index=1, items=[("神秘汤", 4)], reward=40),
        ],
        stamina=20,
        coins=100,
        screen="workshop",
    )
    harness_ord = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness_ord.ctx.post_click_settle_s = 0.0
    sim_order.attach(harness_ord)
    ws_frame = harness_ord.bundle.ports.window.capture_frame()
    st_ord = _BatchRunState(cur_frame=ws_frame)
    unmatched = UnmatchedOrderSlot(tray_index=1, slot_x=413, slot_y=340, checked=False)
    snap_with_ready = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=20,
        coins=100,
        ready_order_button=(125.0, 288.0),
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=220.0),
        board=None,
        orders=(
            VisionWorkshopOrder(tray_index=1, reward=40, items=(), unmatched_slots=(unmatched,)),
        ),
    )
    updated_orders, preempted = _learn_unmatched_orders_if_needed(
        harness_ord.ctx,
        snap_with_ready,
        st_ord,
        icon_store=icon_store,
        timings=fast_timings,
        submit_orders=False,
    )
    assert preempted is False
    assert len(updated_orders) == 1
    assert len(updated_orders[0].items) == 1
    assert updated_orders[0].items[0].name == "神秘汤"
    assert sim_order.active_modal is None  # 合成树弹窗必须通过强上下文证明单锚点放行安全关闭


def test_homeland_batch_max_iterations_cap_returns_incomplete_and_does_not_advance_10h_cooldown(
    tmp_path: Path,
) -> None:
    """跑满 max_iterations 上限且仍有剩余可消耗工坊体力/未完结工作时，必须返回 completed_cleanly=False 且绝不提前写入 10h 冷却。"""
    from backend.engine.modules.island.homeland.batch import HomelandBatchTimings
    from backend.engine.modules.island.homeland import read_homeland_workshop_next_due_ms

    icon_store = HomelandIconStore(override_dir=tmp_path / "max_iter_overrides")
    db = StateStore(tmp_path / "max_iter.db")
    cfg = _make_homeland_config(
        auto_compose=True,
        submit_orders=True,
        stamina_reserve=0,
        buy_free=False,
    )
    acct = db.create_account(
        nickname="迭代上限测试角色",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="homeland-max-iter",
        sort_order=1,
        engine_binding={"type": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acct["id"])
    sink = EngineSink(db)

    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
        },
        orders=[SimOrder(tray_index=0, items=[("烤鱼", 6)], reward=60)],
        stamina=50,
        coins=100,
    )
    tpl_store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.desired_config = cfg
    harness.ctx.post_click_settle_s = 0.0
    harness.ctx.account_id = aid
    harness.ctx.sink = sink
    sim.attach(harness)

    task = IslandHomelandWorkshopTask(
        icon_store=icon_store,
        batch_timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            drag_duration_s=0.0,
            drag_gap_s=0.0,
            merge_wave_settle_s=0.0,
            max_iterations=2,
        ),
    )
    mod = IslandHomelandModule(workshop_task=task)
    runner = StandaloneTaskRunner(registry=ModuleRegistry([mod]))
    rep = asyncio.run(runner.run_task_unit(task, harness.ctx))
    assert rep.ok is True

    result = harness.ctx.get_module_output("island.homeland:workshop")
    assert result is not None
    assert result.completed_cleanly is False
    assert result.next_due_at_ms is None
    assert "工坊体力 " in result.summary
    assert read_homeland_workshop_next_due_ms(harness.ctx.runtime_state) is None
    assert sim.stamina > 0

    # 校验三处阶段结果类型已统一为单一共享 HomelandPhaseOutcome
    from backend.engine.modules.island.homeland.batch import HomelandBatchResult
    from backend.engine.modules.island.homeland.daily_free import DailyFreePhaseResult
    from backend.engine.modules.island.homeland import HomelandPhaseOutcome

    assert DailyFreePhaseResult is HomelandPhaseOutcome
    assert HomelandBatchResult is HomelandPhaseOutcome


def test_homeland_batch_static_blue_board_flying_coins_false_positive_does_not_spin_80_iters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归：静态蓝棋子/家园币触发 flying_coins_active 假阳性时，经帧间静止校验与有界上限立即放行，绝不空转 80 轮零操作。"""
    from backend.engine.modules.island.homeland import vision as _homeland_vision
    from backend.engine.modules.island.homeland.batch import HomelandBatchTimings

    monkeypatch.setattr(_homeland_vision, "detect_flying_coins_animation", lambda _img: True)
    icon_store = HomelandIconStore()
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=20)],
        stamina=10,
        coins=100,
    )

    tpl_store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.desired_config = {
        "island": {
            "homeland": {
                "enabled": True,
                "workshop": {
                    "enabled": True,
                    "autoCompose": True,
                    "submitOrders": True,
                    "staminaReserve": 0,
                    "buyFree": False,
                    "useCoins": False,
                    "useStaminaBottles": False,
                },
            }
        }
    }
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    task = IslandHomelandWorkshopTask(
        icon_store=icon_store,
        batch_timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            drag_duration_s=0.0,
            drag_gap_s=0.0,
            merge_wave_settle_s=0.0,
            order_submit_settle_s=0.0,
            flying_coins_retry_s=0.0,
            max_iterations=20,
        ),
    )
    mod = IslandHomelandModule(workshop_task=task)
    runner = StandaloneTaskRunner(registry=ModuleRegistry([mod]))
    rep = asyncio.run(runner.run_task_unit(task, harness.ctx))
    assert rep.ok is True
    assert sim.orders_submitted_count >= 1, "静态蓝盘面误触发飞币检测不应阻断批量连点、合并与交单"
    assert sim.coins >= 120


def test_homeland_batch_learns_one_unknown_icon_and_rematches_all_identical_cells_without_blind_burst_tap(
    tmp_path: Path,
) -> None:
    """回归：盘面同时出现多个相同库外新图标时，仅单点学习 1 次即重匹配全部同款格并直接合并交单，零重复学习与零误连点生成器。"""
    from backend.engine.modules.island.homeland.batch import HomelandBatchTimings

    override_dir = tmp_path / "rematch_overrides" / "homeland_items"
    icon_store = HomelandIconStore(override_dir=override_dir)
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (6, 3): SimCell(kind="PRODUCER", name="线团", level=5, spawn_chain="cloth_main"),
            (1, 1): SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True),
            (1, 2): SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True),
            (1, 3): SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True),
            (2, 1): SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True),
            (2, 2): SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True),
            (2, 3): SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True),
        },
        orders=[SimOrder(tray_index=0, items=[("布匹", 3)], reward=30)],
        stamina=60,
        coins=100,
    )
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "rematch_overrides")
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.desired_config = _make_homeland_config(
        auto_compose=True,
        submit_orders=True,
        stamina_reserve=0,
        buy_free=False,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    task = IslandHomelandWorkshopTask(
        icon_store=icon_store,
        batch_timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            drag_duration_s=0.0,
            drag_gap_s=0.0,
            merge_wave_settle_s=0.0,
            order_submit_settle_s=0.0,
            flying_coins_retry_s=0.0,
            learn_tap_settle_s=0.0,
            max_iterations=15,
        ),
    )
    mod = IslandHomelandModule(workshop_task=task)
    runner = StandaloneTaskRunner(registry=ModuleRegistry([mod]))
    rep = asyncio.run(runner.run_task_unit(task, harness.ctx))
    assert rep.ok is True

    result = harness.ctx.get_module_output(HOMELAND_OUTPUT_KEY)
    assert isinstance(result, HomelandWorkshopResult)
    # 6 个同款库外「碎布 Lv1」仅学习 1 次即全部重匹配认出，绝不重复点击其他 5 格
    assert int(result.metrics["unknownCellsLearned"]) == 1
    # 已有 6 个碎布足够合成布匹 Lv3，严禁盲目连点线团生成器
    assert int(result.metrics["burstTapsTotal"]) == 0
    assert (6, 3) not in sim.taps_on_board
    assert sim.stamina == 60
    assert sim.orders_submitted_count == 1
    assert sim.coins == 130
    assert (override_dir / "碎布_Lv1_board_clean.png").is_file()


def test_homeland_batch_prioritizes_unknown_normal_cells_over_unknown_cobwebs(
    tmp_path: Path,
) -> None:
    """回归：盘面同时存在 >8 个未知网状格（排在前排）与未知普通棋子（排在后排）时，优先学完未知普通棋子。"""
    from backend.engine.modules.island.homeland.batch import HomelandBatchTimings

    override_dir = tmp_path / "prio_overrides" / "homeland_items"
    icon_store = HomelandIconStore(override_dir=override_dir)
    cobweb_coords = [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
        (0, 5), (0, 6), (1, 0), (1, 1), (1, 2),
    ]
    board: dict[tuple[int, int], SimCell] = {
        rc: SimCell(kind="COBWEB", name="螺丝", level=1) for rc in cobweb_coords
    }
    board[(5, 1)] = SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True)
    board[(5, 2)] = SimCell(kind="NORMAL", name="碎布", level=1, unknown_visual=True)
    board[(6, 3)] = SimCell(kind="PRODUCER", name="线团", level=5, spawn_chain="cloth_main")

    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board=board,
        orders=[SimOrder(tray_index=0, items=[("长绳", 2)], reward=15)],
        stamina=40,
        coins=100,
    )
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "prio_overrides")
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.desired_config = _make_homeland_config(
        auto_compose=True,
        submit_orders=True,
        stamina_reserve=0,
        buy_free=False,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    task = IslandHomelandWorkshopTask(
        icon_store=icon_store,
        batch_timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            drag_duration_s=0.0,
            drag_gap_s=0.0,
            merge_wave_settle_s=0.0,
            order_submit_settle_s=0.0,
            flying_coins_retry_s=0.0,
            learn_tap_settle_s=0.0,
            max_unknown_learns_per_round=4,
            max_iterations=10,
        ),
    )
    mod = IslandHomelandModule(workshop_task=task)
    runner = StandaloneTaskRunner(registry=ModuleRegistry([mod]))
    rep = asyncio.run(runner.run_task_unit(task, harness.ctx))
    assert rep.ok is True

    # 即使 10 个未知网状格位于第 0-1 行，首笔单点学习必须优先落在第 5 行未知普通棋子 (5,1)
    assert sim.taps_on_board
    assert sim.taps_on_board[0] == (5, 1)
    # (5,2) 同款由即时重匹配直接认出，不得重复单点 (5,2)，且零连点线团即合并交单
    assert (5, 2) not in sim.taps_on_board
    assert (6, 3) not in sim.taps_on_board
    assert sim.orders_submitted_count == 1


def test_homeland_execute_burst_tap_short_circuits_on_zero_empty_cells_and_clamps_to_live_empties(
    tmp_path: Path,
) -> None:
    """回归：0 空位时 `_execute_burst_tap` 零点击短路；空位不足请求连点数时严格钳制为实测空位数。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        execute_burst_tap as _execute_burst_tap,
    )
    from backend.engine.modules.island.homeland.solver import BurstTapAction
    from backend.engine.modules.island.homeland.vision import (
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )

    icon_store = HomelandIconStore(override_dir=tmp_path / "burst_guard_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "burst_guard_tpl")

    # 场景 A：实测满盘 0 空位（即使 state.empty_cells 误传正数）-> 零点击短路
    full_board = {
        (r, c): (
            SimCell(kind="PRODUCER", name="线团", level=5, spawn_chain="cloth_main")
            if (r, c) == (6, 3)
            else SimCell(kind="WOOD")
        )
        for r in range(ROWS)
        for c in range(COLS)
    }
    sim_full = HomelandE2ESimulator(icon_store=icon_store, board=full_board, stamina=50, coins=100)
    sim_full.screen = "workshop"
    harness_full = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness_full.ctx.post_click_settle_s = 0.0
    sim_full.attach(harness_full)
    cur_full = harness_full.bundle.ports.window.capture_frame()
    snap_stub = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=50,
        coins=100,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(),
    )
    action = BurstTapAction(
        producer_coord=(6, 3),
        producer_name="线团",
        producer_level=5,
        taps=10,
        target_chain="cloth_main",
        target_item="布匹",
        target_level=3,
        deficit=10,
        is_consumable_producer=False,
    )
    timings = HomelandBatchTimings(burst_tap_interval_s=0.0, burst_settle_s=0.0)

    state_a = _BatchRunState(cur_frame=cur_full, empty_cells=5)
    progressed_a, preempted_a = _execute_burst_tap(
        harness_full.ctx, snap_stub, action, state_a, timings=timings
    )
    assert (progressed_a, preempted_a) == (False, False)
    assert sim_full.taps_on_board == []
    assert state_a.empty_cells == 0

    # 场景 B：盘面仅剩 2 空位（触及默认安全预留线 empty_reserve=2），但 action.taps=10 -> 零点击短路，严禁塞满棋盘
    two_empty_board = dict(full_board)
    del two_empty_board[(0, 0)]
    del two_empty_board[(0, 1)]
    sim_two = HomelandE2ESimulator(
        icon_store=icon_store, board=two_empty_board, stamina=50, coins=100
    )
    sim_two.screen = "workshop"
    harness_two = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness_two.ctx.post_click_settle_s = 0.0
    sim_two.attach(harness_two)
    cur_two = harness_two.bundle.ports.window.capture_frame()

    # state.empty_cells == 0 时也必须零点击短路
    state_zero = _BatchRunState(cur_frame=cur_two, empty_cells=0)
    progressed_z, preempted_z = _execute_burst_tap(
        harness_two.ctx, snap_stub, action, state_zero, timings=timings
    )
    assert (progressed_z, preempted_z) == (False, False)
    assert sim_two.taps_on_board == []

    # 默认预留 2 个安全空位：实测仅剩 2 空位 -> 零点击短路，保留 2 个空位并更新实时空位计数
    state_b = _BatchRunState(cur_frame=cur_two, empty_cells=5)
    progressed_b, preempted_b = _execute_burst_tap(
        harness_two.ctx, snap_stub, action, state_b, timings=timings
    )
    assert (progressed_b, preempted_b) == (False, False)
    assert sim_two.taps_on_board == []
    assert state_b.burst_taps_total == 0
    assert state_b.empty_cells == 2

    # 显式 empty_reserve=0 时允许用尽 2 空位（钳制为恰好 2 下）
    state_b_zero_res = _BatchRunState(cur_frame=cur_two, empty_cells=5)
    progressed_bz, preempted_bz = _execute_burst_tap(
        harness_two.ctx, snap_stub, action, state_b_zero_res, timings=timings, empty_reserve=0
    )
    assert (progressed_bz, preempted_bz) == (True, False)
    assert sim_two.taps_on_board == [(6, 3), (6, 3)]
    assert state_b_zero_res.burst_taps_total == 2
    assert state_b_zero_res.empty_cells == 0

    # 场景 C：盘面实测 4 空位，action.taps=10，默认预留 2 空位 -> 严格钳制为 2 下，点完恰好保留 2 个安全空位
    four_empty_board = dict(full_board)
    for rc in ((0, 0), (0, 1), (0, 2), (0, 3)):
        del four_empty_board[rc]
    sim_four = HomelandE2ESimulator(
        icon_store=icon_store, board=four_empty_board, stamina=50, coins=100
    )
    sim_four.screen = "workshop"
    harness_four = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness_four.ctx.post_click_settle_s = 0.0
    sim_four.attach(harness_four)
    cur_four = harness_four.bundle.ports.window.capture_frame()

    state_c = _BatchRunState(cur_frame=cur_four, empty_cells=8)
    progressed_c, preempted_c = _execute_burst_tap(
        harness_four.ctx, snap_stub, action, state_c, timings=timings
    )
    assert (progressed_c, preempted_c) == (True, False)
    assert sim_four.taps_on_board == [(6, 3), (6, 3)]
    assert state_c.burst_taps_total == 2
    assert state_c.empty_cells == 2


def test_homeland_task_default_icon_store_binds_to_vision_template_store_override_dir(
    tmp_path: Path,
) -> None:
    """回归：默认 `HomelandIconStore` 优先绑定 `ctx.ports.vision.template_store.override_dir / 'homeland_items'`，同时保留显式注入最高优先级。"""
    from backend.engine.modules.island.homeland.batch import HomelandBatchTimings

    custom_override_root = tmp_path / "isolated_vision_overrides"
    tpl_store = VisionTemplateStore(override_dir=custom_override_root)
    sim_store = HomelandIconStore(override_dir=tmp_path / "sim_only_store")
    sim = HomelandE2ESimulator(
        icon_store=sim_store,
        board={
            (2, 2): SimCell(kind="NORMAL", name="测试海星", level=2, unknown_visual=True),
        },
        orders=[],
        stamina=10,
        coins=100,
    )
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.desired_config = _make_homeland_config(
        auto_compose=True,
        submit_orders=False,
        stamina_reserve=0,
        buy_free=False,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    # 1. 不显式注入 icon_store：应自动绑定至 custom_override_root / "homeland_items"
    task_default = IslandHomelandWorkshopTask(
        batch_timings=HomelandBatchTimings(learn_tap_settle_s=0.0, max_iterations=4)
    )
    mod_default = IslandHomelandModule(workshop_task=task_default)
    runner_default = StandaloneTaskRunner(registry=ModuleRegistry([mod_default]))
    rep = asyncio.run(runner_default.run_task_unit(task_default, harness.ctx))
    assert rep.ok is True
    assert task_default._icon_store is not None
    assert task_default._icon_store.override_dir == custom_override_root / "homeland_items"
    assert (custom_override_root / "homeland_items" / "测试海星_Lv2_board_clean.png").is_file()

    # 2. 显式注入 icon_store 保持最高优先级，不被 template_store.override_dir 覆盖
    explicit_dir = tmp_path / "explicit_override_dir"
    explicit_store = HomelandIconStore(override_dir=explicit_dir)
    sim2 = HomelandE2ESimulator(
        icon_store=sim_store,
        board={
            (2, 2): SimCell(kind="NORMAL", name="显式珊瑚", level=3, unknown_visual=True),
        },
        orders=[],
        stamina=10,
        coins=100,
    )
    harness2 = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness2.ctx.desired_config = _make_homeland_config(
        auto_compose=True,
        submit_orders=False,
        stamina_reserve=0,
        buy_free=False,
    )
    harness2.ctx.post_click_settle_s = 0.0
    sim2.attach(harness2)

    task_explicit = IslandHomelandWorkshopTask(
        icon_store=explicit_store,
        batch_timings=HomelandBatchTimings(learn_tap_settle_s=0.0, max_iterations=4),
    )
    mod_explicit = IslandHomelandModule(workshop_task=task_explicit)
    runner_explicit = StandaloneTaskRunner(registry=ModuleRegistry([mod_explicit]))
    rep2 = asyncio.run(runner_explicit.run_task_unit(task_explicit, harness2.ctx))
    assert rep2.ok is True
    assert task_explicit._icon_store is explicit_store
    assert (explicit_dir / "显式珊瑚_Lv3_board_clean.png").is_file()
    assert not (custom_override_root / "homeland_items" / "显式珊瑚_Lv3_board_clean.png").exists()


def test_homeland_batch_refreshes_board_and_empty_count_after_learning_before_planning_burst_tap(
    tmp_path: Path,
) -> None:
    """回归：学习阶段点击更新实时帧后若最后 1 个空位被填满，进入求解器前必须用最新帧重扫并同步 0 空位，绝不拿学习前陈旧快照继续连点生成器。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    override_dir = tmp_path / "post_learn_refresh_overrides" / "homeland_items"
    icon_store = HomelandIconStore(override_dir=override_dir)
    # 62 格已占满，仅留 (0,0) 1 个空位；(2,2) 为未知新图标，(6,3) 为线团生成器
    board: dict[tuple[int, int], SimCell] = {
        (r, c): SimCell(kind="WOOD")
        for r in range(ROWS)
        for c in range(COLS)
        if (r, c) != (0, 0)
    }
    board[(6, 3)] = SimCell(kind="PRODUCER", name="线团", level=5, spawn_chain="cloth_main")
    board[(2, 2)] = SimCell(kind="NORMAL", name="鱼胶汤", level=5, unknown_visual=True)

    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board=board,
        orders=[SimOrder(tray_index=0, items=[("布匹", 3)], reward=30)],
        stamina=50,
        coins=100,
    )
    sim.screen = "workshop"
    orig_handle_tap = sim._handle_board_tap

    def _tap_fills_last_empty(rc: tuple[int, int]) -> None:
        orig_handle_tap(rc)
        # 模拟点击学习期间最后 1 个空位 (0,0) 被占满（0 空位），验证本轮绝不拿学习前旧快照继续连点生成器
        if rc == (2, 2) and (0, 0) not in sim.board:
            sim.board[(0, 0)] = SimCell(kind="WOOD")

    sim._handle_board_tap = _tap_fills_last_empty  # type: ignore[method-assign]

    tpl_store = VisionTemplateStore(override_dir=tmp_path / "post_learn_refresh_overrides")
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    initial_frame = harness.bundle.ports.window.capture_frame()
    res = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=initial_frame,
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=0,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                learn_tap_settle_s=0.0,
                max_iterations=5,
            ),
        )
    )

    assert res.metrics["deadlock"] is True
    assert int(res.metrics["emptyCells"]) == 0
    assert int(res.metrics["burstTapsTotal"]) == 0
    assert (6, 3) not in sim.taps_on_board
    assert sim.taps_on_board == [(2, 2)]


def test_homeland_batch_retries_stamina_ocr_on_transient_none_and_completes_order(
    tmp_path: Path,
) -> None:
    """场景 A：干净在场态下首帧体力 OCR 瞬时漏读返回 None，重试截帧 OCR 命中 70 后继续连点、合并与交单，绝不提前退出。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    assert HomelandBatchTimings().stamina_retry_delay_s == pytest.approx(0.25)

    icon_store = HomelandIconStore(override_dir=tmp_path / "stamina_retry_a_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "stamina_retry_a_tpl")
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
        },
        orders=[SimOrder(tray_index=0, items=[("生鱼片", 2)], reward=20)],
        stamina=70,
        coins=100,
    )
    sim.screen = "workshop"

    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    orig_resolver = harness.bundle.ocr._resolver
    stamina_calls: list[tuple[str | None, list[str]]] = []
    coins_calls: list[tuple[str | None, list[str]]] = []

    def _flaky_first_stamina_ocr(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if roi_name == "homeland_stamina":
            if len(stamina_calls) == 0:
                stamina_calls.append((frame_id, []))
                return []
            lines = orig_resolver(roi_bgr, frame_id, roi_name, roi)
            stamina_calls.append((frame_id, [ln.text for ln in lines]))
            return lines
        if roi_name == "homeland_coins":
            if len(coins_calls) == 0:
                coins_calls.append((frame_id, []))
                return []
            lines = orig_resolver(roi_bgr, frame_id, roi_name, roi)
            coins_calls.append((frame_id, [ln.text for ln in lines]))
            return lines
        return orig_resolver(roi_bgr, frame_id, roi_name, roi)

    harness.bundle.ocr._resolver = _flaky_first_stamina_ocr

    initial_frame = harness.bundle.ports.window.capture_frame()
    res = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=initial_frame,
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=0,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                drag_duration_s=0.0,
                drag_gap_s=0.0,
                merge_wave_settle_s=0.0,
                order_submit_settle_s=0.0,
                flying_coins_retry_s=0.0,
                stamina_retry_delay_s=0.0,
                max_iterations=15,
            ),
        )
    )

    assert len(stamina_calls) >= 2
    assert stamina_calls[0][1] == []
    assert stamina_calls[1][0] != stamina_calls[0][0], "重试 OCR 必须基于重新截帧的新画面"
    assert stamina_calls[1][1] == ["70"]
    assert len(coins_calls) >= 2 and coins_calls[1][0] == stamina_calls[1][0] and coins_calls[1][1] == ["100"]
    assert res.completed_cleanly is True
    assert sim.taps_on_board
    assert sim.orders_submitted_count == 1
    assert sim.coins == 120
    assert int(res.metrics["ordersSubmitted"]) == 1


def test_homeland_batch_falls_back_to_latest_stamina_when_retry_also_returns_none(
    tmp_path: Path,
) -> None:
    """场景 B：前序帧已读出 stamina=70，随后某轮首次与重试 OCR 均返回 None 时回退使用 latest_stamina=70 不提前退出；从未读出过则保持 None。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        build_solver_state as _build_solver_state,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland.vision import (
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    icon_store = HomelandIconStore(override_dir=tmp_path / "stamina_fallback_b_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "stamina_fallback_b_tpl")
    # 初始盘面已有 2 条「鱼」Lv1 + 咸鱼风干机，目标订单「鱼饼」Lv3（需 4 条鱼）：
    # 第 1 轮读出体力 70 并合并 2 条鱼 -> 生鱼片 Lv2（不耗体、不触发连点后体力读数）；
    # 第 2 轮首次与重试体力 OCR 均返回 None -> 应回退 latest_stamina=70 继续连点补足 2 条鱼并最终完成交单。
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
            (1, 1): SimCell(kind="NORMAL", name="鱼", level=1),
            (1, 2): SimCell(kind="NORMAL", name="鱼", level=1),
        },
        orders=[SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=30)],
        stamina=70,
        coins=100,
    )
    sim.screen = "workshop"

    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    # 先校验：当自始至终从未读出过体力（latest_stamina=None）时，_build_solver_state 仍保持 stamina=None
    probe_frame = harness.bundle.ports.window.capture_frame()
    empty_snap = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=None,
        coins=100,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(),
    )
    assert _build_solver_state(empty_snap, _BatchRunState(cur_frame=probe_frame)).stamina is None

    orig_resolver = harness.bundle.ocr._resolver
    stamina_calls: list[tuple[str | None, list[str]]] = []

    def _double_blank_on_second_round(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if roi_name == "homeland_stamina":
            idx = len(stamina_calls)
            # idx==0: 第 1 轮读出 70；idx==1 和 idx==2: 第 2 轮首读与重试均漏读
            if idx in (1, 2):
                stamina_calls.append((frame_id, []))
                return []
            lines = orig_resolver(roi_bgr, frame_id, roi_name, roi)
            stamina_calls.append((frame_id, [ln.text for ln in lines]))
            return lines
        return orig_resolver(roi_bgr, frame_id, roi_name, roi)

    harness.bundle.ocr._resolver = _double_blank_on_second_round

    initial_frame = harness.bundle.ports.window.capture_frame()
    res = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=initial_frame,
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=0,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                drag_duration_s=0.0,
                drag_gap_s=0.0,
                merge_wave_settle_s=0.0,
                order_submit_settle_s=0.0,
                flying_coins_retry_s=0.0,
                stamina_retry_delay_s=0.0,
                max_iterations=20,
            ),
        )
    )

    assert len(stamina_calls) >= 3
    assert stamina_calls[0][1] == ["70"]
    assert stamina_calls[1][1] == []
    assert stamina_calls[2][1] == []
    assert stamina_calls[2][0] != stamina_calls[1][0], "第 2 轮漏读应触发重新截帧重试 OCR"
    assert res.completed_cleanly is True
    assert sim.taps_on_board, "连续两帧漏读时应回退 latest_stamina=70 继续连点产出"
    assert sim.orders_submitted_count == 1
    assert sim.coins == 130
    assert int(res.metrics["latestStamina"]) == 68


def test_homeland_execute_burst_tap_retries_stamina_ocr_after_settle_and_updates_latest_stamina(
    tmp_path: Path,
) -> None:
    """场景 C：_execute_burst_tap 落位后首次 read_stamina 返回 None，重试截帧 OCR 命中扣减后体力并同步更新 latest_stamina 与 cur_frame。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        execute_burst_tap as _execute_burst_tap,
    )
    from backend.engine.modules.island.homeland.solver import BurstTapAction
    from backend.engine.modules.island.homeland.vision import (
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )

    icon_store = HomelandIconStore(override_dir=tmp_path / "burst_stamina_retry_c_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "burst_stamina_retry_c_tpl")
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
        },
        stamina=70,
        coins=100,
    )
    sim.screen = "workshop"

    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    cur_frame = harness.bundle.ports.window.capture_frame()
    orig_resolver = harness.bundle.ocr._resolver
    stamina_calls: list[tuple[str | None, list[str]]] = []

    def _flaky_after_burst_stamina(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if roi_name == "homeland_stamina":
            if len(stamina_calls) == 0:
                stamina_calls.append((frame_id, []))
                return []
            lines = orig_resolver(roi_bgr, frame_id, roi_name, roi)
            stamina_calls.append((frame_id, [ln.text for ln in lines]))
            return lines
        return orig_resolver(roi_bgr, frame_id, roi_name, roi)

    harness.bundle.ocr._resolver = _flaky_after_burst_stamina

    snap_stub = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=70,
        coins=100,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(),
    )
    action = BurstTapAction(
        producer_coord=(4, 3),
        producer_name="咸鱼风干机",
        producer_level=5,
        taps=2,
        target_chain="fish_main",
        target_item="生鱼片",
        target_level=2,
        deficit=2,
        is_consumable_producer=False,
    )
    state = _BatchRunState(cur_frame=cur_frame, empty_cells=62, latest_stamina=70)
    progressed, preempted = _execute_burst_tap(
        harness.ctx,
        snap_stub,
        action,
        state,
        timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            stamina_retry_delay_s=0.0,
        ),
    )

    assert (progressed, preempted) == (True, False)
    assert len(stamina_calls) == 2
    assert stamina_calls[0][1] == []
    assert stamina_calls[1][0] != stamina_calls[0][0], "连点落位后漏读体力必须重新截帧再 OCR"
    assert stamina_calls[1][1] == ["68"]
    assert state.latest_stamina == 68
    assert state.cur_frame.frame_id == stamina_calls[1][0]
    assert state.evidences
    assert "stamina=68" in state.evidences[-1].after
    assert state.evidences[-1].frame_id == stamina_calls[1][0]


def test_homeland_execute_burst_tap_retries_once_when_unselected_single_tap_only_selects(
    tmp_path: Path,
) -> None:
    """回归 #255：未选中生成器规划 taps=1 时，首击仅选中不产出，须自动补点 1 下并成功产出。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        execute_burst_tap as _execute_burst_tap,
    )
    from backend.engine.modules.island.homeland.solver import BurstTapAction
    from backend.engine.modules.island.homeland.vision import (
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )

    icon_store = HomelandIconStore(override_dir=tmp_path / "burst_select_retry_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "burst_select_retry_tpl")
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(6, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        stamina=105,
        coins=40,
    )
    sim.screen = "workshop"
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    # 模拟实机行为：首次点击未选中生成器仅选中、不产出也不耗体；第二次点击才产出
    orig_click = harness.bundle.raw_input.click
    tap_count = 0

    def _select_then_spawn_click(x: float, y: float, *args: Any, **kwargs: Any) -> None:
        nonlocal tap_count
        tap_count += 1
        if tap_count == 1:
            sim.taps_on_board.append((6, 3))
            sim.selected_cell = (6, 3)
            return
        orig_click(x, y, *args, **kwargs)

    harness.bundle.raw_input.click = _select_then_spawn_click  # type: ignore[method-assign]

    cur_frame = harness.bundle.ports.window.capture_frame()
    snap_stub = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=105,
        coins=40,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(),
    )
    action = BurstTapAction(
        producer_coord=(6, 3),
        producer_name="咸鱼风干机",
        producer_level=5,
        taps=1,
        target_chain="fish_main",
        target_item="生鱼片",
        target_level=2,
        deficit=1,
        is_consumable_producer=False,
    )
    state = _BatchRunState(
        cur_frame=cur_frame,
        empty_cells=62,
        latest_stamina=105,
        last_selected=(6, 2),
    )
    progressed, preempted = _execute_burst_tap(
        harness.ctx,
        snap_stub,
        action,
        state,
        timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            stamina_retry_delay_s=0.0,
        ),
    )

    assert (progressed, preempted) == (True, False)
    assert tap_count == 2
    assert state.latest_stamina == 104
    assert state.burst_taps_total == 1
    assert state.last_selected == (6, 3)
    assert (6, 3) not in state.cooldown_generators


def test_homeland_learned_cells_fallback_prevents_repeated_relearning_of_sparkling_producer(
    tmp_path: Path,
) -> None:
    """回归 #255：本轮已学出身份的带闪光/绿框生成器在下帧未匹配时复用已学身份，且盘面变动后失效。"""
    from backend.engine.modules.island.homeland.batch import (
        apply_learned_cells_fallback as _apply_learned_cells_fallback,
        BatchRunState as _BatchRunState,
    )
    from backend.engine.modules.island.homeland.vision import (
        BoardCell as VisionBoardCell,
        BoardRecognitionResult,
        BoardScanStats,
    )

    tpl_store = VisionTemplateStore(override_dir=tmp_path / "learned_fallback_tpl")
    frame = synthesize_clean_hud_frame(tpl_store)
    state = _BatchRunState(cur_frame=frame)
    state.learned_cells[(6, 2)] = VisionBoardCell(
        row=6,
        col=2,
        kind="PRODUCER",
        name="咸鱼风干机",
        level=5,
        has_lightning=True,
        match_score=1.0,
        via="single_tap_learned:board_clean",
    )

    board = BoardRecognitionResult(
        cells={
            (6, 2): VisionBoardCell(
                row=6,
                col=2,
                kind="PRODUCER",
                name="",
                level=0,
                has_lightning=True,
                via="unmatched",
            ),
        },
        unknown_coords=[(6, 2)],
        unlocked_cobweb_coords=[],
        flying_coins_active=False,
        stats=BoardScanStats(unknown_count=1),
    )
    _apply_learned_cells_fallback(board, state)
    assert board.unknown_coords == []
    assert board.stats.unknown_count == 0
    assert board.cells[(6, 2)].name == "咸鱼风干机"
    assert board.cells[(6, 2)].level == 5
    assert board.cells[(6, 2)].kind == "PRODUCER"
    assert board.cells[(6, 2)].via == "learned_session_reuse"

    # 坐标发生盘面变动后必须自动失效，不再错误复用旧身份
    state.invalidate_coord((6, 2))
    assert (6, 2) not in state.learned_cells


def test_homeland_batch_no_progress_cap_marks_completed_cleanly_false_without_10h_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归 #255：触发 no_progress_cap 属于异常中止而非自然收敛，须返回 completed_cleanly=False 并不写 10h 冷却。"""
    import backend.engine.modules.island.homeland.batch as batch_mod
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland.solver import BurstTapAction, WorkshopPlan
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    icon_store = HomelandIconStore(override_dir=tmp_path / "no_progress_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "no_progress_tpl")
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(6, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        stamina=105,
        coins=40,
    )
    sim.screen = "workshop"
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    monkeypatch.setattr(
        batch_mod,
        "plan_next_action",
        lambda *_args, **_kwargs: WorkshopPlan(
            kind="burst_tap",
            burst_tap=BurstTapAction(
                producer_coord=(6, 3),
                producer_name="咸鱼风干机",
                producer_level=5,
                taps=1,
                target_chain="fish_main",
                target_item="生鱼片",
                target_level=2,
                deficit=1,
                is_consumable_producer=False,
            ),
        ),
    )
    monkeypatch.setattr(batch_mod, "dispatch_plan", lambda *_args, **_kwargs: (False, False))

    start_frame = harness.bundle.ports.window.capture_frame()
    outcome = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=start_frame,
            settings=HomelandWorkshopSettings(
                enabled=True, auto_compose=True, submit_orders=True, stamina_reserve=0
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                max_iterations=10,
                max_no_progress_rounds=2,
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
            ),
        )
    )
    assert outcome.metrics.get("stopReason") == "no_progress_cap"
    assert outcome.completed_cleanly is False


def test_homeland_learn_order_slot_rejects_world_announcement_marquee_noise(
    tmp_path: Path,
) -> None:
    """回归 #255：订单合成树弹窗标题 OCR 遇世界公告跑马灯噪声时严禁落盘，多行时优先取合法物品名。"""
    from backend.engine.modules.island.homeland.vision import (
        UnmatchedOrderSlot,
        is_plausible_homeland_item_name,
        learn_order_slot_once,
    )
    from backend.vision.ports import OcrLine

    assert not is_plausible_homeland_item_name("你有点烦i招募传说+品质英雄机器屠")
    assert is_plausible_homeland_item_name("咸鱼风干机")
    assert is_plausible_homeland_item_name("海藻酒")

    store = HomelandIconStore(override_dir=tmp_path / "order_noise_overrides")
    frame = np.full((1674, 894, 3), 200, dtype=np.uint8)
    modal_frame = np.full((1674, 894, 3), 40, dtype=np.uint8)
    slot = UnmatchedOrderSlot(tray_index=0, slot_x=120, slot_y=340, checked=False)

    # 场景 A：仅识别到世界公告跑马灯 + 等级 -> 必须拒绝落盘并返回 None
    def _ocr_only_marquee(_img: np.ndarray, _roi: tuple[int, int, int, int], roi_name: str) -> list[OcrLine]:
        if roi_name == "homeland_recipe_title":
            return [
                OcrLine(text="你有点烦i招募传说+品质英雄机器屠", confidence=0.99, bbox=(10, 20, 420, 50)),
                OcrLine(text="等级7", confidence=0.99, bbox=(10, 100, 120, 130)),
            ]
        return []

    res_noise = learn_order_slot_once(
        frame,
        slot,
        icon_store=store,
        click_pt_fn=lambda _x, _y: None,
        capture_frame_fn=lambda: modal_frame,
        ocr_roi_fn=_ocr_only_marquee,
    )
    assert res_noise is None
    assert not (tmp_path / "order_noise_overrides" / "index.json").exists()

    # 场景 B：跑马灯与真实物品名共存 -> 自动过滤跑马灯并落盘真实物品名
    def _ocr_mixed(_img: np.ndarray, _roi: tuple[int, int, int, int], roi_name: str) -> list[OcrLine]:
        if roi_name == "homeland_recipe_title":
            return [
                OcrLine(text="你有点烦i招募传说+品质英雄机器屠", confidence=0.99, bbox=(10, 10, 420, 35)),
                OcrLine(text="海藻酒", confidence=0.99, bbox=(10, 45, 160, 75)),
                OcrLine(text="等级7", confidence=0.99, bbox=(10, 100, 120, 130)),
            ]
        return []

    res_clean = learn_order_slot_once(
        frame,
        slot,
        icon_store=store,
        click_pt_fn=lambda _x, _y: None,
        capture_frame_fn=lambda: modal_frame,
        ocr_roi_fn=_ocr_mixed,
    )
    assert res_clean is not None
    assert res_clean.name == "海藻酒"
    assert res_clean.level == 7
    assert store.has("海藻酒", 7, "order_clean")


def test_homeland_burst_tap_buy_stamina_modal_marks_exhausted_and_exits_cleanly(
    tmp_path: Path,
) -> None:
    """回归 #257：体力归 0 且顶部体力 OCR 漏读回退旧值时，点生成器弹出购买体力弹窗须立即标记耗尽并干净收尾，绝不死循环。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland.vision import read_stamina
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings
    from backend.vision.ports import OcrLine

    # 1. read_stamina 过滤回体倒计时（含冒号）并兼容 X/Y 分数格式
    dummy_img = np.zeros((1674, 894, 3), dtype=np.uint8)
    assert (
        read_stamina(
            dummy_img,
            ocr_roi_fn=lambda _img, _roi, _name: [
                OcrLine(text="01:58", confidence=0.98, bbox=(10, 5, 90, 30)),
            ],
        )
        is None
    )
    assert (
        read_stamina(
            dummy_img,
            ocr_roi_fn=lambda _img, _roi, _name: [
                OcrLine(text="0/100", confidence=0.98, bbox=(10, 5, 90, 30)),
            ],
        )
        == 0
    )

    # 2. 模拟体力归 0 后顶部单字符 "0" OCR 漏读，但首轮缓存了 latest_stamina=1；
    #    点击生成器弹出 buy_stamina 弹窗 -> 关窗并标记 stamina_exhausted=True -> 下一轮立即 noop(stamina_reserved) 干净退出
    icon_store = HomelandIconStore(override_dir=tmp_path / "stamina_exhausted_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "stamina_exhausted_tpl")
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(6, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        orders=[
            SimOrder(
                tray_index=0,
                reward=20,
                items=[("生鱼片", 2)],
            )
        ],
        stamina=1,
        coins=40,
    )
    sim.screen = "workshop"
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    # 覆写 OCR：当体力归 0 时模拟单字符 "0" 漏读返回 []
    orig_resolver = harness.bundle.ocr._resolver

    def _drop_zero_stamina(roi_bgr: Any, frame_id: str | None, roi_name: str | None, roi: Any) -> Any:
        if roi_name == "homeland_stamina" and sim.stamina <= 0:
            return []
        return orig_resolver(roi_bgr, frame_id, roi_name, roi)

    harness.bundle.ocr._resolver = _drop_zero_stamina

    # 覆写点击：当体力为 0 且点击生成器时，直接打开 buy_stamina 弹窗
    orig_click = harness.bundle.raw_input.click
    buy_stamina_popups = 0

    def _popup_buy_stamina_when_zero(x: float, y: float, *args: Any, **kwargs: Any) -> None:
        nonlocal buy_stamina_popups
        if sim.screen == "workshop" and not sim.active_modal and sim.stamina <= 0:
            from backend.engine.modules.island.homeland.vision import cell_center

            px, py = cell_center(6, 3)
            if abs(x - px) < 40 and abs(y - py) < 40:
                buy_stamina_popups += 1
                sim.active_modal = "stamina"
                return
        orig_click(x, y, *args, **kwargs)

    harness.bundle.raw_input.click = _popup_buy_stamina_when_zero  # type: ignore[method-assign]

    start_frame = harness.bundle.ports.window.capture_frame()
    outcome = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=start_frame,
            settings=HomelandWorkshopSettings(
                enabled=True, auto_compose=True, submit_orders=True, stamina_reserve=0
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                max_iterations=20,
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                stamina_retry_delay_s=0.0,
                modal_close_settle_s=0.0,
            ),
        )
    )

    assert outcome.completed_cleanly is True
    assert outcome.metrics.get("stopReason") == "stamina_reserved"
    assert outcome.metrics.get("latestStamina") == 0
    assert buy_stamina_popups <= 1, "最多触发一次购买体力弹窗后即应识别体力耗尽并收尾，严禁死循环"


def test_homeland_learn_unmatched_order_caches_learned_slot_and_stops_repeated_taps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归 #257：本轮已点击学出的订单槽位须缓存在 learned_order_slots 中，后续帧即使图形仍未命中也不得重复点击；交单后清空。"""
    import backend.engine.modules.island.homeland.batch_learning as batch_learning_mod
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        learn_unmatched_orders_if_needed as _learn_unmatched_orders_if_needed,
    )
    from backend.engine.modules.island.homeland.vision import (
        UnmatchedOrderSlot,
        WorkshopFrameSnapshot,
        WorkshopModalState,
        WorkshopOrder,
        WorkshopOrderItem,
    )

    tpl_store = VisionTemplateStore(override_dir=tmp_path / "order_cache_tpl")
    icon_store = HomelandIconStore(override_dir=tmp_path / "order_cache_icons")
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    cur_frame = harness.bundle.ports.window.capture_frame()
    state = _BatchRunState(cur_frame=cur_frame)
    slot = UnmatchedOrderSlot(tray_index=0, slot_x=83, slot_y=340, checked=False)
    snap = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=0,
        coins=40,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(WorkshopOrder(tray_index=0, reward=20, items=(), unmatched_slots=(slot,)),),
    )

    learn_calls = 0

    def _fake_learn_single(*_args: Any, **_kwargs: Any) -> tuple[WorkshopOrderItem, bool, bool]:
        nonlocal learn_calls
        learn_calls += 1
        return (
            WorkshopOrderItem(
                name="鱼丸",
                level=4,
                checked=False,
                slot_x=83,
                slot_y=340,
                match_score=1.0,
                via="order_popup_learned:order_clean",
            ),
            True,
            True,
        )

    monkeypatch.setattr(batch_learning_mod, "learn_single_order_slot", _fake_learn_single)
    timings = HomelandBatchTimings(learn_tap_settle_s=0.0)

    orders_1, preempted_1 = _learn_unmatched_orders_if_needed(
        harness.ctx, snap, state, icon_store=icon_store, timings=timings
    )
    assert preempted_1 is False
    assert learn_calls == 1
    assert orders_1[0].items[0].name == "鱼丸"

    # 第二轮即使 recognize_orders 仍返回同一 unmatched slot，也不得再次点击订单里的鱼丸
    orders_2, preempted_2 = _learn_unmatched_orders_if_needed(
        harness.ctx, snap, state, icon_store=icon_store, timings=timings
    )
    assert preempted_2 is False
    assert learn_calls == 1
    assert orders_2[0].items[0].name == "鱼丸"
    assert orders_2[0].items[0].via == "order_session_reuse"

    # 交单后缓存自动失效
    state.invalidate_after_order_submit()
    assert state.learned_order_slots == {}


def test_homeland_execute_burst_tap_recaptures_live_frame_before_tapping_and_respects_empty_reserve(
    tmp_path: Path,
) -> None:
    """回归：每批点击生成器前强制实时截帧核查棋盘空位，旧帧空位偏大时按实时帧空位扣除预留后钳制或零点击短路。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        execute_burst_tap as _execute_burst_tap,
    )
    from backend.engine.modules.island.homeland.solver import BurstTapAction
    from backend.engine.modules.island.homeland.vision import (
        BoardCell as VisionBoardCell,
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )

    icon_store = HomelandIconStore(override_dir=tmp_path / "live_recapture_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "live_recapture_tpl")

    # 初始构造 6 空位棋盘，捕获陈旧缓存帧 stale_frame（6 空位）
    board: dict[tuple[int, int], SimCell] = {
        (r, c): (
            SimCell(kind="PRODUCER", name="线团", level=5, spawn_chain="cloth_main")
            if (r, c) == (6, 3)
            else SimCell(kind="WOOD")
        )
        for r in range(ROWS)
        for c in range(COLS)
    }
    for rc in ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)):
        del board[rc]

    sim = HomelandE2ESimulator(icon_store=icon_store, board=board, stamina=50, coins=100)
    sim.screen = "workshop"
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    stale_frame = harness.bundle.ports.window.capture_frame()
    snap_stub = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=50,
        coins=100,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(),
    )
    action = BurstTapAction(
        producer_coord=(6, 3),
        producer_name="线团",
        producer_level=5,
        taps=4,
        target_chain="cloth_main",
        target_item="布匹",
        target_level=3,
        deficit=4,
        is_consumable_producer=False,
    )
    timings = HomelandBatchTimings(burst_tap_interval_s=0.0, burst_settle_s=0.0)

    # 场景 1：点击前实机盘面被延迟落位/泡泡占掉 3 格（实时仅剩 3 空位，而非 stale_frame 的 6 空位）
    # -> 必须通过点击前实时截帧发现仅剩 3 空位，扣除 2 个安全预留空位后仅点 1 下，点完仍留 2 空位！
    sim.board[(0, 3)] = SimCell(kind="WOOD")
    sim.board[(0, 4)] = SimCell(kind="WOOD")
    sim.board[(0, 5)] = SimCell(kind="WOOD")

    state_shrunk = _BatchRunState(cur_frame=stale_frame, empty_cells=6)
    progressed_1, preempted_1 = _execute_burst_tap(
        harness.ctx, snap_stub, action, state_shrunk, timings=timings
    )
    assert (progressed_1, preempted_1) == (True, False)
    assert state_shrunk.cur_frame.frame_id != stale_frame.frame_id
    assert sim.taps_on_board == [(6, 3)]
    assert state_shrunk.burst_taps_total == 1
    assert state_shrunk.empty_cells == 2

    # 场景 2：点击前旧缓存帧仍有 6 空位，但实时棋盘已缩水至 2 空位（触及安全预留线）
    # -> 零点击短路、刷新 state.cur_frame 与 state.empty_cells=2，并清空 prev_board 让主循环用实时帧重算
    sim.taps_on_board.clear()
    state_at_reserve = _BatchRunState(
        cur_frame=stale_frame,
        empty_cells=6,
        prev_board={(6, 3): VisionBoardCell(row=6, col=3, kind="PRODUCER", name="线团", level=5)},
    )
    progressed_2, preempted_2 = _execute_burst_tap(
        harness.ctx, snap_stub, action, state_at_reserve, timings=timings
    )
    assert (progressed_2, preempted_2) == (False, False)
    assert sim.taps_on_board == []
    assert state_at_reserve.cur_frame.frame_id != stale_frame.frame_id
    assert state_at_reserve.empty_cells == 2
    assert state_at_reserve.prev_board == {}

    # 场景 3：点击前实时截帧发现意外弹出购买体力模态弹窗 -> 零点击生成器，安全关窗并标记体力耗尽
    sim.active_modal = "stamina"
    state_modal = _BatchRunState(cur_frame=stale_frame, empty_cells=6, latest_stamina=10)
    progressed_3, preempted_3 = _execute_burst_tap(
        harness.ctx, snap_stub, action, state_modal, timings=timings
    )
    assert (progressed_3, preempted_3) == (True, False)
    assert sim.taps_on_board == []
    assert sim.active_modal is None
    assert state_modal.stamina_exhausted is True
    assert state_modal.latest_stamina == 0
    assert state_modal.modals_recovered == 1


def test_homeland_batch_maintains_empty_reserve_through_merge_and_cleanly_stops_when_at_reserve(
    tmp_path: Path,
) -> None:
    """全闭环回归：4 空位起手时每批保留至少 2 个安全空位并交替合并完成交单；2 空位无可合对时零点击安全收尾。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    icon_store = HomelandIconStore(override_dir=tmp_path / "reserve_loop_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "reserve_loop_tpl")

    # 场景 1：仅 5 个空位 + 咸鱼风干机，目标 鱼饼(Lv3，缺口 4)
    # 预留 2 空位 -> 首批最多连点 3 下（盘面保持 2 空位），随后合并 2 鱼->1 生鱼片（空位回升至 3），
    # 再点 1 下（盘面保持 2 空位）-> 连续合并出 鱼饼(Lv3) 并交单，全程最低空位始终 >= 2！
    board_5_empty: dict[tuple[int, int], SimCell] = {
        (r, c): (
            SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")
            if (r, c) == (6, 3)
            else SimCell(kind="WOOD")
        )
        for r in range(ROWS)
        for c in range(COLS)
    }
    for rc in ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4)):
        del board_5_empty[rc]

    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board=board_5_empty,
        orders=[SimOrder(tray_index=0, items=[("鱼饼", 3)], reward=35)],
        stamina=30,
        coins=100,
    )
    sim.screen = "workshop"

    min_empty_seen = 99
    orig_tap = sim._handle_board_tap

    def _track_min_empty(rc: tuple[int, int]) -> None:
        nonlocal min_empty_seen
        orig_tap(rc)
        min_empty_seen = min(min_empty_seen, len(sim._empty_coords()))

    sim._handle_board_tap = _track_min_empty  # type: ignore[method-assign]

    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    res = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=harness.bundle.ports.window.capture_frame(),
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=0,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                drag_duration_s=0.0,
                drag_steps=2,
                drag_gap_s=0.0,
                merge_wave_settle_s=0.0,
                order_submit_settle_s=0.0,
                flying_coins_retry_s=0.0,
                max_iterations=25,
            ),
        )
    )
    assert res.completed_cleanly is True
    assert res.metrics["ordersSubmitted"] == 1
    assert res.metrics["deadlock"] is False
    assert min_empty_seen >= 2, f"全程必须保留至少 2 个安全空位，实测最低空位={min_empty_seen}"

    # 场景 2：仅剩 2 空位且盘面无可合对 -> 零点击生成器，安全收尾 empty_cells_reserved（非 deadlock）
    board_2_empty: dict[tuple[int, int], SimCell] = {
        (r, c): (
            SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")
            if (r, c) == (6, 3)
            else SimCell(kind="WOOD")
        )
        for r in range(ROWS)
        for c in range(COLS)
    }
    del board_2_empty[(0, 0)]
    del board_2_empty[(0, 1)]

    sim2 = HomelandE2ESimulator(
        icon_store=icon_store,
        board=board_2_empty,
        orders=[SimOrder(tray_index=0, items=[("烤鱼", 6)], reward=50)],
        stamina=50,
        coins=100,
    )
    sim2.screen = "workshop"
    harness2 = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness2.ctx.post_click_settle_s = 0.0
    sim2.attach(harness2)

    res2 = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness2.ctx,
            frame=harness2.bundle.ports.window.capture_frame(),
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=0,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                max_iterations=10,
            ),
        )
    )
    assert res2.completed_cleanly is True
    assert res2.degraded_reason == ""
    assert res2.metrics["deadlock"] is False
    assert res2.metrics["stopReason"] == "empty_cells_reserved"
    assert res2.metrics["emptyCells"] == 2
    assert sim2.taps_on_board == []


def test_homeland_execute_burst_tap_select_retry_skips_when_empty_cells_drop_to_reserve(
    tmp_path: Path,
) -> None:
    """回归：未选中生成器首击仅选中后，若落位实时帧空位已跌至安全预留线（<= 2），绝不补点第 2 下。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        execute_burst_tap as _execute_burst_tap,
    )
    from backend.engine.modules.island.homeland.solver import BurstTapAction
    from backend.engine.modules.island.homeland.vision import (
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )

    icon_store = HomelandIconStore(override_dir=tmp_path / "select_retry_reserve_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "select_retry_reserve_tpl")
    board: dict[tuple[int, int], SimCell] = {
        (r, c): (
            SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")
            if (r, c) == (6, 3)
            else SimCell(kind="WOOD")
        )
        for r in range(ROWS)
        for c in range(COLS)
    }
    for rc in ((0, 0), (0, 1), (0, 2)):
        del board[rc]

    sim = HomelandE2ESimulator(icon_store=icon_store, board=board, stamina=50, coins=100)
    sim.screen = "workshop"
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    # 模拟未选中首击仅选中不产出，且期间棋盘空位被占 1 格跌至 2 空位（触及安全预留线）
    tap_count = 0

    def _select_and_shrink(x: float, y: float, *args: Any, **kwargs: Any) -> None:
        nonlocal tap_count
        tap_count += 1
        sim.taps_on_board.append((6, 3))
        sim.selected_cell = (6, 3)
        sim.board[(0, 2)] = SimCell(kind="WOOD")

    harness.bundle.raw_input.click = _select_and_shrink  # type: ignore[method-assign]

    snap_stub = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=50,
        coins=100,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(),
    )
    action = BurstTapAction(
        producer_coord=(6, 3),
        producer_name="咸鱼风干机",
        producer_level=5,
        taps=1,
        target_chain="fish_main",
        target_item="生鱼片",
        target_level=2,
        deficit=1,
        is_consumable_producer=False,
    )
    state = _BatchRunState(
        cur_frame=harness.bundle.ports.window.capture_frame(),
        empty_cells=3,
        latest_stamina=50,
        last_selected=(6, 2),
    )
    progressed, preempted = _execute_burst_tap(
        harness.ctx,
        snap_stub,
        action,
        state,
        timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            learn_tap_settle_s=0.0,
        ),
    )
    assert preempted is False
    assert tap_count == 1, "空位已跌至 2 格预留线，严禁继续补点第 2 下"
    assert state.empty_cells == 2

    # 场景 B：3 空位未选中首击仅选中且空位仍为 3（预算 1 > 0）-> 补点 1 下产出并恰好保留 2 个安全空位
    board_b: dict[tuple[int, int], SimCell] = {
        (r, c): (
            SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")
            if (r, c) == (6, 3)
            else SimCell(kind="WOOD")
        )
        for r in range(ROWS)
        for c in range(COLS)
    }
    for rc in ((0, 0), (0, 1), (0, 2)):
        del board_b[rc]
    sim_b = HomelandE2ESimulator(icon_store=icon_store, board=board_b, stamina=50, coins=100)
    sim_b.screen = "workshop"
    harness_b = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness_b.ctx.post_click_settle_s = 0.0
    sim_b.attach(harness_b)
    orig_click_b = harness_b.bundle.raw_input.click
    tap_count_b = 0

    def _select_then_spawn_b(x: float, y: float, *args: Any, **kwargs: Any) -> None:
        nonlocal tap_count_b
        tap_count_b += 1
        if tap_count_b == 1:
            sim_b.taps_on_board.append((6, 3))
            sim_b.selected_cell = (6, 3)
            return
        orig_click_b(x, y, *args, **kwargs)

    harness_b.bundle.raw_input.click = _select_then_spawn_b  # type: ignore[method-assign]
    state_b = _BatchRunState(
        cur_frame=harness_b.bundle.ports.window.capture_frame(),
        empty_cells=3,
        latest_stamina=50,
        last_selected=(6, 2),
    )
    progressed_b, preempted_b = _execute_burst_tap(
        harness_b.ctx,
        snap_stub,
        action,
        state_b,
        timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            learn_tap_settle_s=0.0,
        ),
    )
    assert (progressed_b, preempted_b) == (True, False)
    assert tap_count_b == 2
    assert state_b.empty_cells == 2


def test_homeland_stamina_ocr_drop_and_reserve_exit_recheck_prevents_false_early_stop(
    tmp_path: Path,
) -> None:
    """实机回归：防止体力 OCR 单帧丢位（如将 44 错读成 4）触发假 stamina_reserved 提前收尾并误锁 10h 冷却。

    覆盖 4 个核心场景：
    1. _execute_burst_tap 连点 1 下前体力 45，落位后首帧错读成 4（物理不可能暴跌）-> 重截帧复核恢复 44；
    2. 批量主循环中单帧将真实体力 44 错读成 4（含首帧无基线错读）-> 退出 stamina_reserved 前强制重截帧复核并继续消耗至真实保留线 10；
    3. 非纯色真实像素 ROI 上 1x 漏位读成 4、2x 放大补读出 44 -> 同帧自动采信 44；
    4. 玩家真实低体力（连续独立截帧稳定读出 4）-> 正常以 stamina_reserved 干净收尾，绝不死循环。
    """
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        BatchRunState as _BatchRunState,
        execute_burst_tap as _execute_burst_tap,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland.solver import BurstTapAction
    from backend.engine.modules.island.homeland.vision import (
        WORKSHOP_STAMINA_ROI,
        WorkshopFrameSnapshot,
        WorkshopModalState,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    icon_store = HomelandIconStore(override_dir=tmp_path / "stamina_drop_guard_overrides")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "stamina_drop_guard_tpl")

    # ------------------------------------------------------------------
    # 场景 1：_execute_burst_tap 连点 1 下前 45，落位后单帧错读成 4 -> 自动重截帧恢复 44
    # ------------------------------------------------------------------
    sim1 = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        stamina=45,
        coins=100,
    )
    sim1.screen = "workshop"
    harness1 = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness1.ctx.post_click_settle_s = 0.0
    sim1.attach(harness1)

    orig_resolver1 = harness1.bundle.ocr._resolver
    calls1: list[tuple[str | None, list[str]]] = []

    def _drop_to_4_once(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if roi_name == "homeland_stamina":
            if len(calls1) == 0:
                calls1.append((frame_id, ["4"]))
                return [OcrLine(text="4", confidence=0.95, bbox=(10, 5, 40, 30))]
            lines = orig_resolver1(roi_bgr, frame_id, roi_name, roi)
            calls1.append((frame_id, [ln.text for ln in lines]))
            return lines
        return orig_resolver1(roi_bgr, frame_id, roi_name, roi)

    harness1.bundle.ocr._resolver = _drop_to_4_once
    snap_stub1 = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=45,
        coins=100,
        ready_order_button=None,
        flying_coins_active=False,
        modal=WorkshopModalState(is_open=False, kind="none", top_v=200.0, bot_v=200.0),
        board=None,
        orders=(),
    )
    action1 = BurstTapAction(
        producer_coord=(4, 3),
        producer_name="咸鱼风干机",
        producer_level=5,
        taps=1,
        target_chain="fish_main",
        target_item="生鱼片",
        target_level=2,
        deficit=1,
        is_consumable_producer=False,
    )
    state1 = _BatchRunState(
        cur_frame=harness1.bundle.ports.window.capture_frame(),
        empty_cells=62,
        latest_stamina=45,
        last_selected=(4, 3),
    )
    progressed1, preempted1 = _execute_burst_tap(
        harness1.ctx,
        snap_stub1,
        action1,
        state1,
        timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            stamina_retry_delay_s=0.0,
        ),
    )
    assert (progressed1, preempted1) == (True, False)
    assert len(calls1) == 2
    assert calls1[0][1] == ["4"]
    assert calls1[1][1] == ["44"]
    assert calls1[1][0] != calls1[0][0], "异常暴跌必须触发独立重截帧复核"
    assert state1.latest_stamina == 44

    # ------------------------------------------------------------------
    # 场景 2：批量主循环首帧（无基线）与中途各一次错读成 4 -> 退出前强制复核恢复并消耗至真实保留线 10
    # ------------------------------------------------------------------
    sim2 = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        orders=[SimOrder(tray_index=0, items=[("烤鱼", 6)], reward=90)],
        stamina=32,
        coins=100,
    )
    sim2.screen = "workshop"
    harness2 = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness2.ctx.post_click_settle_s = 0.0
    sim2.attach(harness2)

    orig_resolver2 = harness2.bundle.ocr._resolver
    stamina_reads2 = 0
    mid_glitch_injected = False

    def _glitch_first_and_mid(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        nonlocal stamina_reads2, mid_glitch_injected
        if roi_name == "homeland_stamina":
            stamina_reads2 += 1
            if stamina_reads2 == 1:
                # 首帧无基线时直接将 24 错读成 2（<= stamina_reserve=10）
                return [OcrLine(text="2", confidence=0.92, bbox=(10, 5, 40, 30))]
            if not mid_glitch_injected and 12 <= sim2.stamina <= 20:
                mid_glitch_injected = True
                return [OcrLine(text="4", confidence=0.92, bbox=(10, 5, 40, 30))]
        return orig_resolver2(roi_bgr, frame_id, roi_name, roi)

    harness2.bundle.ocr._resolver = _glitch_first_and_mid
    res2 = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness2.ctx,
            frame=harness2.bundle.ports.window.capture_frame(),
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=10,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                drag_duration_s=0.0,
                drag_gap_s=0.0,
                merge_wave_settle_s=0.0,
                order_submit_settle_s=0.0,
                flying_coins_retry_s=0.0,
                stamina_retry_delay_s=0.0,
                max_iterations=30,
            ),
        )
    )
    assert res2.completed_cleanly is True
    assert mid_glitch_injected is True, "必须实际命中并拦截中途单帧丢位误读"
    assert res2.metrics.get("stopReason") == "stamina_reserved"
    assert res2.metrics.get("latestStamina") == 10
    assert sim2.stamina == 10, "首帧与中途丢位误读都必须被复核拦截，不能把 24/1x 体力误留在盘面"

    # ------------------------------------------------------------------
    # 场景 3：非纯色真实像素 ROI 上 1x 漏位读成 4，同帧 2x 放大补读出 44 -> 立即采信 44
    # ------------------------------------------------------------------
    sim3 = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        stamina=45,
        coins=100,
    )
    sim3.screen = "workshop"
    harness3 = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness3.ctx.post_click_settle_s = 0.0
    sim3.attach(harness3)

    orig_capture3 = harness3.bundle.ports.window.capture_frame

    def _capture_with_textured_stamina_roi() -> CapturedFrame:
        fr = orig_capture3()
        sx1, sy1, sx2, sy2 = WORKSHOP_STAMINA_ROI
        # 注入高对比度非纯色像素（模拟真实数字描边纹理，std >> 3.0）
        fr.frame_bgr[sy1:sy2, sx1:sx2] = 40
        fr.frame_bgr[sy1 + 8 : sy2 - 8, sx1 + 20 : sx2 - 20] = 245
        return fr

    harness3.bundle.ports.window.capture_frame = _capture_with_textured_stamina_roi  # type: ignore[method-assign]
    orig_resolver3 = harness3.bundle.ocr._resolver
    upscale_hits3: list[tuple[int, int]] = []

    def _drop_1x_recover_2x(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if roi_name == "homeland_stamina":
            return [OcrLine(text="4", confidence=0.90, bbox=(10, 5, 40, 30))]
        if roi_name == "homeland_stamina_2x":
            upscale_hits3.append((int(roi_bgr.shape[1]), int(roi_bgr.shape[0])))
            return [OcrLine(text="44", confidence=0.99, bbox=(20, 10, 80, 60))]
        return orig_resolver3(roi_bgr, frame_id, roi_name, roi)

    harness3.bundle.ocr._resolver = _drop_1x_recover_2x
    state3 = _BatchRunState(
        cur_frame=harness3.bundle.ports.window.capture_frame(),
        empty_cells=62,
        latest_stamina=45,
        last_selected=(4, 3),
    )
    progressed3, preempted3 = _execute_burst_tap(
        harness3.ctx,
        snap_stub1,
        action1,
        state3,
        timings=HomelandBatchTimings(
            burst_tap_interval_s=0.0,
            burst_settle_s=0.0,
            stamina_retry_delay_s=0.0,
        ),
    )
    assert (progressed3, preempted3) == (True, False)
    assert upscale_hits3, "非纯色帧 1x 异常暴跌时必须触发 2x 双三次放大补读"
    assert upscale_hits3[0] == (
        (WORKSHOP_STAMINA_ROI[2] - WORKSHOP_STAMINA_ROI[0]) * 2,
        (WORKSHOP_STAMINA_ROI[3] - WORKSHOP_STAMINA_ROI[1]) * 2,
    )
    assert state3.latest_stamina == 44

    # ------------------------------------------------------------------
    # 场景 4：真实低体力（连续独立截帧稳定读出 4）-> 正常以 stamina_reserved 干净收尾，不死循环
    # ------------------------------------------------------------------
    sim4 = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        orders=[SimOrder(tray_index=0, items=[("烤鱼", 6)], reward=50)],
        stamina=4,
        coins=100,
    )
    sim4.screen = "workshop"
    harness4 = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness4.ctx.post_click_settle_s = 0.0
    sim4.attach(harness4)

    res4 = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness4.ctx,
            frame=harness4.bundle.ports.window.capture_frame(),
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=10,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                stamina_retry_delay_s=0.0,
                max_iterations=10,
            ),
        )
    )
    assert res4.completed_cleanly is True
    assert res4.metrics.get("stopReason") == "stamina_reserved"
    assert res4.metrics.get("latestStamina") == 4


def test_homeland_stamina_reserve_not_breached_when_post_burst_ocr_misses(
    tmp_path: Path,
) -> None:
    """回归：连点消耗至 staminaReserve 后若顶部体力 OCR 连续漏读，不得沿用过期 latest_stamina 击穿保留线。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    icon_store = HomelandIconStore(override_dir=tmp_path / "stamina_miss_icons")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "stamina_miss_tpl")

    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={(4, 3): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main")},
        orders=[SimOrder(tray_index=0, items=[("烤鱼", 6)], reward=90)],
        stamina=15,
        coins=100,
    )
    sim.screen = "workshop"
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    orig_resolver = harness.bundle.ocr._resolver

    def _miss_once_at_reserve(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if roi_name in ("homeland_stamina", "homeland_stamina_2x") and sim.stamina <= 10:
            return []
        return orig_resolver(roi_bgr, frame_id, roi_name, roi)

    harness.bundle.ocr._resolver = _miss_once_at_reserve

    res = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=harness.bundle.ports.window.capture_frame(),
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=10,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                drag_duration_s=0.0,
                drag_gap_s=0.0,
                merge_wave_settle_s=0.0,
                order_submit_settle_s=0.0,
                flying_coins_retry_s=0.0,
                stamina_retry_delay_s=0.0,
                max_iterations=20,
            ),
        )
    )
    assert res.completed_cleanly is True
    assert res.metrics.get("stopReason") == "stamina_reserved"
    assert sim.stamina == 10, f"体力不应跌破保留线 10，实际={sim.stamina}"
    assert res.metrics.get("latestStamina") == 10


def test_homeland_three_unmergeable_cells_triangle_does_not_abort_with_no_progress_cap(
    tmp_path: Path,
) -> None:
    """实机回归：盘面 3 格被识别为同级可合棋子但实际无法两两合并时，不得在 3 次三角拖拽后触发 no_progress_cap 锁死整盘体力。"""
    from backend.engine.modules.island.homeland.batch import (
        HomelandBatchTimings,
        run_homeland_workshop_batch_phase,
    )
    from backend.engine.modules.island.homeland import HomelandWorkshopSettings

    icon_store = HomelandIconStore(override_dir=tmp_path / "triangle_icons")
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "triangle_tpl")

    # 3 个被视觉识别为同级（隔热棉 Lv4）但游戏内无法合并的格子 + 1 个正常生成器 + 充足体力
    sim = HomelandE2ESimulator(
        icon_store=icon_store,
        board={
            (3, 2): SimCell(kind="ITEM", name="隔热棉", level=4),
            (4, 1): SimCell(kind="ITEM", name="隔热棉", level=4),
            (4, 3): SimCell(kind="ITEM", name="隔热棉", level=4),
            (6, 2): SimCell(kind="PRODUCER", name="咸鱼风干机", level=5, spawn_chain="fish_main"),
        },
        orders=[SimOrder(tray_index=0, items=[("烤鱼", 6)], reward=90)],
        stamina=18,
        coins=85,
    )
    sim.screen = "workshop"
    harness = build_contract_offline_context(
        frames=[("init", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([]),
        template_store=tpl_store,
    )
    harness.ctx.post_click_settle_s = 0.0
    sim.attach(harness)

    # 模拟游戏内 (3,2)/(4,1)/(4,3) 三格两两拖拽均不发生合并（如模板混淆或不可合并，仅弹回/互换）
    blocked_coords = {(3, 2), (4, 1), (4, 3)}
    orig_drag = harness.bundle.raw_input.drag

    def _reject_triangle_merge(
        x1: float, y1: float, x2: float, y2: float, *args: Any, **kwargs: Any
    ) -> None:
        from backend.engine.modules.island.homeland.vision import cell_center

        def _hit(x: float, y: float) -> tuple[int, int] | None:
            for rc in blocked_coords:
                cx, cy = cell_center(*rc)
                if abs(x - cx) < 35 and abs(y - cy) < 35:
                    return rc
            return None

        if _hit(x1, y1) is not None and _hit(x2, y2) is not None:
            return  # 模拟合并失败（源格不清空）
        orig_drag(x1, y1, x2, y2, *args, **kwargs)

    harness.bundle.raw_input.drag = _reject_triangle_merge  # type: ignore[method-assign]

    res = asyncio.run(
        run_homeland_workshop_batch_phase(
            harness.ctx,
            frame=harness.bundle.ports.window.capture_frame(),
            settings=HomelandWorkshopSettings(
                enabled=True,
                auto_compose=True,
                submit_orders=True,
                stamina_reserve=10,
            ),
            icon_store=icon_store,
            timings=HomelandBatchTimings(
                burst_tap_interval_s=0.0,
                burst_settle_s=0.0,
                drag_duration_s=0.0,
                drag_gap_s=0.0,
                merge_wave_settle_s=0.0,
                order_submit_settle_s=0.0,
                flying_coins_retry_s=0.0,
                stamina_retry_delay_s=0.0,
                learn_tap_settle_s=0.0,
                max_iterations=30,
                max_no_progress_rounds=3,
            ),
        )
    )
    assert res.completed_cleanly is True, f"不应因 3 格三角失败对提前中止，stopReason={res.metrics.get('stopReason')}"
    assert res.metrics.get("stopReason") == "stamina_reserved"
    assert sim.stamina == 10, f"避让失败三角后应正常消耗体力至保留线 10，实际={sim.stamina}"
    assert res.metrics.get("burstTapsTotal", 0) >= 8


def test_homeland_e2e_test_module_has_zero_skip_or_xfail_markers() -> None:
    """AST 守护：工坊端到端离线回放与契约测试文件严禁使用 skip / skipif / xfail 豁免。"""
    import ast

    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("skip", "skipif", "xfail"):
            pytest.fail(f"{src_path.name}:{node.lineno} 禁止使用 pytest.mark.{node.attr}")
