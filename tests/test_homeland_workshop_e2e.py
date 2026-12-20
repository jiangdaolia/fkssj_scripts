"""家园工坊端到端无钻闭环六端口离线回放与契约测试（Spec #214 / Issue #219 / ADR-0028）。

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
from backend.engine.modules.island._homeland_chains import get_default_homeland_chains
from backend.engine.modules.island._homeland_daily_free import (
    WORKSHOP_REWARD_ZONE_PT,
    WORKSHOP_SHOP_ENTRY_PT,
    WORKSHOP_STAMINA_BAR_PT,
)
from backend.engine.modules.island._homeland_nav import (
    COMMAND_CENTER_DEFAULT_PT,
    HOMELAND_MODAL_OUTSIDE_SAFE_PT,
    HOMELAND_SHELTER_EXIT_PT,
    HOMELAND_WORKSHOP_EXIT_SAFE_PT,
    SHELTER_ENTER_WORKSHOP_PT,
)
from backend.engine.modules.island._homeland_templates import HomelandIconStore
from backend.engine.modules.island._homeland_vision import (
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
from backend.engine.modules.island._homeland_web_cache import HomelandCobwebCache
from backend.engine.modules.island._vision_helpers import RED_BACK_PT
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
    active_modal: str | None = None  # None | shop | stamina | unexpected | recipe_tree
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
                return [OcrLine(text="指挥中心", confidence=0.98, bbox=(110, 180, 260, 235))]
            if scr == "cmd_bubble" and roi_name == "homeland_command_bubble":
                return [
                    OcrLine(text="委任", confidence=0.98, bbox=(62, 145, 148, 194)),
                    OcrLine(text="庇护所", confidence=0.98, bbox=(194, 143, 308, 191)),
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
                    if self.fail_entry_anchor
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
                return []

            if roi_name == "homeland_modal_body":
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
            if self.screen == "hud" and (x - sx) > 200.0 and (sy - y) > 200.0:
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

    # 10h 持久化周期与运行摘要卡片字段
    cds = store_db.get_module_cooldowns(aid, HOMELAND_MODULE_ID)
    assert HOMELAND_WORKSHOP_COOLDOWN_KEY in cds
    due_ms = int(cds[HOMELAND_WORKSHOP_COOLDOWN_KEY])
    assert due_ms >= start_ms + HOMELAND_WORKSHOP_INTERVAL_MS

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
    from backend.engine.modules.island._homeland_batch import _BatchRunState, _build_solver_state
    from backend.engine.modules.island._homeland_solver import WorkshopSolverConfig, plan_next_action
    from backend.engine.modules.island._homeland_vision import inspect_workshop_frame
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


def test_homeland_e2e_test_module_has_zero_skip_or_xfail_markers() -> None:
    """AST 守护：工坊端到端离线回放与契约测试文件严禁使用 skip / skipif / xfail 豁免。"""
    import ast

    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("skip", "skipif", "xfail"):
            pytest.fail(f"{src_path.name}:{node.lineno} 禁止使用 pytest.mark.{node.attr}")
