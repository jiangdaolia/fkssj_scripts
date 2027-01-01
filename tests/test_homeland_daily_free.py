"""家园工坊每日免费双账本（商店免费宝箱 + 购买体力免费 100 体力）与工坊奖励区取出端到端回放测试（工单 #218）。

覆盖验收矩阵（零 skip / skipif / xfail）：
1. SQLite `real_engine_daily_ledgers.module_states_json["island.homeland"]` 双账本持久化、
   进程重启保留、角色隔离与删除外键级联清理、以及跨 `Asia/Shanghai` 0 点自动复位；
2. 商店/购买体力暗化模态下双锚点验真与 Layer A 硬禁区（商店钻石项、100 钻行、3 元现金礼包）硬拦截；
3. 工坊奖励区双特征检测与零误报（覆盖实机夹具/CI 合成帧）；
4. 完整六端口离线端到端回放：首次领取双项 + 奖励区逐个取出落盘、观测玩家当日已手动领过即记账、
   同日再进零开窗去重（仍可取出工坊奖励区待领物品）、关闭 `buyFree` 零开窗、跨 0 点复位、
   软抢占与硬中断检查点保护（未完整收尾不提前推进 10 小时周期）。
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.protocol import EngineSink
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.homeland_safety import (
    HOMELAND_SHOP_DAILY_DIAMOND_RECT,
    HOMELAND_SHOP_HOT_SALE_RECT,
    HOMELAND_STAMINA_CASH_PACK_RECT,
    HOMELAND_STAMINA_DIAMOND_ROW_RECT,
)
from backend.vision.ports import ForbiddenClickError, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


class _AuditSink:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record_context_click(self, record: dict[str, Any]) -> None:
        self.records.append(dict(record))


def _ts_shanghai_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _create_account(db: StateStore, nickname: str, sort_order: int = 1) -> int:
    acct = db.create_account(
        nickname=nickname,
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code=f"homeland-218-{sort_order}",
        sort_order=sort_order,
        engine_binding={"type": "wechat_vision"},
        default_desired_config={},
        default_card_prefs={},
    )
    return int(acct["id"])


# ---------------------------------------------------------------------------
# 切片 1：SQLite 每日免费双账本持久化、重启保留、删号级联、跨上海 0 点复位与暗化模态 Layer A 守卫
# ---------------------------------------------------------------------------


def test_daily_free_dual_ledger_persists_across_restart_cascades_and_resets_at_shanghai_midnight(
    tmp_path: Path,
) -> None:
    """双账本写入 real_engine_daily_ledgers.module_states_json['island.homeland']，跨重启保留、删号级联且跨上海 0 点自动复位。"""
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        FREE_STAMINA_CLAIMED_KEY,
        persist_homeland_daily_free_patch,
        read_homeland_daily_free_state,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID

    db_path = tmp_path / "daily_free.db"
    db = StateStore(db_path)
    acc1 = _create_account(db, "工坊角色一", 1)
    acc2 = _create_account(db, "工坊角色二", 2)
    sink = EngineSink(db)

    now_box = [_ts_shanghai_ms(2026, 12, 20, 23, 58, 0)]

    def _make_ctx(account_id: int, cur_sink: EngineSink) -> TaskExecutionContext:
        cyc = CycleContext(
            account_id=account_id,
            epoch=1,
            day_key="2026-12-20",
            desired_config={},
            projection=None,
            sink=cur_sink,
            clock_fn=lambda: now_box[0],
        )
        return TaskExecutionContext.from_cycle_context(cyc)

    ctx1 = _make_ctx(acc1, sink)
    init_state = read_homeland_daily_free_state(ctx1)
    assert init_state.free_chest_claimed is False
    assert init_state.free_stamina_claimed is False
    assert init_state.day_key == "2026-12-20"

    # 独立写入免费宝箱，再独立写入免费 100 体力
    asyncio.run(
        persist_homeland_daily_free_patch(
            ctx1,
            {FREE_CHEST_CLAIMED_KEY: True, "homeland_free_chest_source": "claimed_by_script"},
        )
    )
    mid_state = read_homeland_daily_free_state(ctx1)
    assert mid_state.free_chest_claimed is True
    assert mid_state.free_stamina_claimed is False

    asyncio.run(
        persist_homeland_daily_free_patch(
            ctx1,
            {FREE_STAMINA_CLAIMED_KEY: True, "homeland_free_stamina_source": "observed_already_claimed"},
        )
    )

    # 角色二严格隔离，不受角色一影响
    ctx2 = _make_ctx(acc2, sink)
    state_acc2 = read_homeland_daily_free_state(ctx2)
    assert state_acc2.free_chest_claimed is False
    assert state_acc2.free_stamina_claimed is False

    # 模拟进程重启：重新打开 SQLite StateStore，双标记与原始字段 100% 保留
    reopened_db = StateStore(db_path)
    raw_mod_state = reopened_db.get_module_daily_state(
        acc1, HOMELAND_MODULE_ID, day_key="2026-12-20", now_ms=now_box[0]
    )
    assert raw_mod_state[FREE_CHEST_CLAIMED_KEY] is True
    assert raw_mod_state[FREE_STAMINA_CLAIMED_KEY] is True

    restarted_ctx1 = _make_ctx(acc1, EngineSink(reopened_db))
    after_restart = read_homeland_daily_free_state(restarted_ctx1)
    assert after_restart.free_chest_claimed is True
    assert after_restart.free_stamina_claimed is True

    # 跨 Asia/Shanghai 0 点（23:58 -> 次日 00:01）：自动切至新 day_key，双账本天然复位
    now_box[0] = _ts_shanghai_ms(2026, 12, 21, 0, 1, 0)
    next_day_state = read_homeland_daily_free_state(restarted_ctx1)
    assert next_day_state.day_key == "2026-12-21"
    assert next_day_state.free_chest_claimed is False
    assert next_day_state.free_stamina_claimed is False

    # 删除角色档案时由外键 ON DELETE CASCADE 自动清理关联跨日台账行
    import sqlite3

    reopened_db.delete_account(acc1)
    with sqlite3.connect(db_path) as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM real_engine_daily_ledgers WHERE account_id = ?",
            (acc1,),
        ).fetchone()[0]
    assert int(cnt) == 0


def test_dimmed_shop_and_stamina_modals_verify_with_shelter_anchor_and_block_paid_rows() -> None:
    """实机暗化商店/购买体力模态下即使左下仓库被暗化漏读，仍凭庇护所+标题双正交锚点验真并发布 Layer A 禁区。"""
    store = VisionTemplateStore()
    audit = _AuditSink()

    def _dim_frame() -> np.ndarray:
        img = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 45, 45), dtype=np.uint8)
        return img

    shop_img = _dim_frame()
    stamina_img = _dim_frame()
    bundle = build_offline_platform_ports(
        frames=[("shop_dim", shop_img), ("stamina_dim", stamina_img)],
        template_store=store,
        context_audit_sink=audit,
    )
    # 模拟真实 Apple Vision 转录：暗化模态下仅有庇护所锚点 + 模态标题，无仓库锚点
    bundle.ocr.register(
        "shop_dim",
        "homeland_shelter_anchor",
        [OcrLine("庇护所", 0.90, (28, 42, 116, 67))],
    )
    bundle.ocr.register(
        "shop_dim",
        "homeland_modal_title",
        [OcrLine("商店", 0.98, (196, 20, 294, 71))],
    )
    bundle.ocr.register(
        "stamina_dim",
        "homeland_shelter_anchor",
        [OcrLine("庇护所", 0.90, (28, 42, 116, 67))],
    )
    bundle.ocr.register(
        "stamina_dim",
        "homeland_modal_title",
        [OcrLine("购买体力", 0.98, (150, 160, 337, 212))],
    )

    shop_ver = bundle.vision.homeland_safety.verify_homeland_workshop(
        shop_img, frame_id="shop_dim", allow_modal_kinds=("shop",)
    )
    assert shop_ver.verified is True
    assert shop_ver.modal_kind == "shop"
    # 商店免费宝箱放行，钻石特惠与热卖区永久拦截
    assert (
        bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            shop_img, frame_id="shop_dim", target=(700.0, 713.0), allow_modal_kinds=("shop",)
        )
        is not None
    )
    for rect in (HOMELAND_SHOP_DAILY_DIAMOND_RECT, HOMELAND_SHOP_HOT_SALE_RECT):
        cx, cy = (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0
        assert (
            bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
                shop_img, frame_id="shop_dim", target=(cx, cy), allow_modal_kinds=("shop",)
            )
            is None
        )
        with pytest.raises(ForbiddenClickError):
            bundle.humanized_input.click(cx, cy, label="shop_paid_block")

    stam_ver = bundle.vision.homeland_safety.verify_homeland_workshop(
        stamina_img, frame_id="stamina_dim", allow_modal_kinds=("buy_stamina",)
    )
    assert stam_ver.verified is True
    assert stam_ver.modal_kind == "buy_stamina"
    # 上方免费 +100 放行，100 钻行与 3 元现金礼包横幅永久拦截
    assert (
        bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            stamina_img,
            frame_id="stamina_dim",
            target=(657.0, 812.0),
            allow_modal_kinds=("buy_stamina",),
        )
        is not None
    )
    for rect in (HOMELAND_STAMINA_DIAMOND_ROW_RECT, HOMELAND_STAMINA_CASH_PACK_RECT):
        cx, cy = (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0
        assert (
            bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
                stamina_img,
                frame_id="stamina_dim",
                target=(cx, cy),
                allow_modal_kinds=("buy_stamina",),
            )
            is None
        )
        with pytest.raises(ForbiddenClickError):
            bundle.humanized_input.click(cx, cy, label="stamina_paid_block")


# ---------------------------------------------------------------------------
# 切片 2：工坊奖励区双特征感知（零误报实机/合成帧 + 红标白箭正检）与棋盘空位计数
# ---------------------------------------------------------------------------


def _draw_reward_zone_item(frame: np.ndarray, *, has_item: bool) -> None:
    """在合成工坊帧左上订单台面奖励区 (20, 265, 120, 380) 绘制/清除待取棋子、红角标与白下箭。"""
    import cv2

    if not has_item:
        frame[265:380, 20:120] = (225, 225, 228)
        return
    # 棋子底槽
    cv2.rectangle(frame, (26, 282), (108, 372), (180, 155, 120), -1)
    cv2.circle(frame, (66, 328), 22, (60, 150, 220), -1)
    # 右上红色数字角标（x=[82..120], y=[265..305]）
    cv2.circle(frame, (101, 285), 14, (30, 30, 235), -1)
    # 右下白色向下箭头（x=[80..118], y=[342..378]）
    pts = np.array([[88, 348], [110, 348], [99, 372]], dtype=np.int32)
    cv2.fillPoly(frame, [pts], (250, 250, 250))


def test_reward_zone_detection_zero_false_positives_and_empty_board_counting() -> None:
    """实机/合成无奖工坊帧零误报；出现红角标+白下箭时精准正检；正确统计 63 格空位。"""
    from backend.engine.modules.island.homeland.daily_free import (
        WORKSHOP_REWARD_ZONE_PT,
        count_empty_board_cells,
        detect_reward_zone,
    )
    from backend.engine.modules.island.homeland.templates import (
        DEFAULT_HOMELAND_SEED_DIR,
        HomelandIconStore,
    )
    from backend.engine.modules.island.homeland.vision import COLS, ROWS
    from tests.helpers.homeland_fixtures import (
        build_synthetic_workshop_frame,
        load_homeland_live_fixtures,
        resolve_homeland_live_fixture_dir,
    )

    icon_store = HomelandIconStore(seed_dir=DEFAULT_HOMELAND_SEED_DIR, override_dir=None)

    # 1. 本地存在实机夹具时，遍历全部 14 帧无模态实机工坊帧确保零误报；CI 无夹具时以合成订单帧校验
    if resolve_homeland_live_fixture_dir() is not None:
        frames, _ = load_homeland_live_fixtures()
        checked = 0
        for fid, img in sorted(frames.items()):
            if fid.startswith("workshop_") and "modal" not in fid:
                state = detect_reward_zone(img)
                assert state.has_reward is False, f"{fid} 无奖励区时不应误报"
                checked += 1
        assert checked >= 12
    else:
        clean_order_frame = build_synthetic_workshop_frame(
            icon_store,
            order_trays=[[("隔热棉", 4, True, 0), ("海藻酒", 7, False, 0)]],
        )
        assert detect_reward_zone(clean_order_frame).has_reward is False

    # 2. 有待取奖励（红角标 + 白下箭 + 可选角标 OCR 数量）-> 精准正检
    reward_frame = build_synthetic_workshop_frame(
        icon_store,
        wood_cells={(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in {(0, 0), (0, 1)}},
    )
    _draw_reward_zone_item(reward_frame, has_item=True)
    detected = detect_reward_zone(
        reward_frame,
        ocr_roi_fn=lambda _img, _roi, name="": (
            [OcrLine("2", 0.99, (68, 8, 92, 32))] if name == "homeland_reward_zone" else []
        ),
    )
    assert detected.has_reward is True
    assert detected.badge_count == 2
    assert detected.click_pt == WORKSHOP_REWARD_ZONE_PT
    assert count_empty_board_cells(reward_frame) == 2

    # 3. 满盘（0 空位）精确返回 0
    full_board_frame = build_synthetic_workshop_frame(
        icon_store,
        wood_cells={(r, c) for r in range(ROWS) for c in range(COLS)},
    )
    assert count_empty_board_cells(full_board_frame) == 0


# ---------------------------------------------------------------------------
# 切片 3：完整六端口离线端到端回放（首领双项+奖励区取出、已手动领过即记账、同日零开窗、关 buyFree）
# ---------------------------------------------------------------------------


def _point_in_rect(x: float, y: float, rect: tuple[int, int, int, int]) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def _make_homeland_cfg(*, buy_free: bool = True) -> dict[str, Any]:
    return {
        "island": {
            "homeland": {
                "enabled": True,
                "workshop": {
                    "enabled": True,
                    "autoCompose": False,
                    "staminaReserve": 0,
                    "submitOrders": False,
                    "useStaminaBottles": False,
                    "bottleLevel": 5,
                    "useCoins": False,
                    "coinLevel": 5,
                    "buyFree": buy_free,
                    "buyDiamonds": False,
                },
            }
        }
    }


def _build_daily_free_e2e_harness(
    *,
    db: StateStore,
    account_id: int,
    now_box: list[int],
    buy_free: bool = True,
    shop_free_available: bool = True,
    shop_claimed_style: str = "limit_zero",
    shop_reward_drop_count: int = 2,
    stamina_free_available: bool = True,
    stamina_claimed_style: str = "claimed_text",
    initial_stamina: int = 42,
    initial_empty_cells: int = 3,
    initial_reward_count: int = 0,
    initial_screen: str = "hud",
    preempt_after_shop_claim: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """构造完整六端口家园工坊每日免费状态机仿真器（真实 SQLite + OpenCV + Layer A 公告板）。"""
    import cv2

    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.homeland.daily_free import (
        WORKSHOP_REWARD_ZONE_PT,
        WORKSHOP_SHOP_ENTRY_PT,
        WORKSHOP_STAMINA_BAR_PT,
    )
    from backend.engine.modules.island.homeland.nav import (
        HOMELAND_MODAL_OUTSIDE_SAFE_PT,
        HOMELAND_SHELTER_EXIT_PT,
        HOMELAND_WORKSHOP_EXIT_SAFE_PT,
        SHELTER_ENTER_WORKSHOP_PT,
    )
    from backend.engine.modules.island.homeland.templates import (
        DEFAULT_HOMELAND_SEED_DIR,
        HomelandIconStore,
    )
    from backend.engine.modules.island.homeland.vision import (
        COLS,
        ROWS,
        SHOP_CLOSE_X_PT,
        SHOP_FREE_CHEST_BTN_PT,
        SHOP_FREE_CHEST_BTN_RECT,
        STAMINA_FREE_BTN_PT,
        STAMINA_FREE_BTN_RECT,
        STAMINA_MODAL_CLOSE_X_PT,
    )
    from backend.engine.shared.vision_io import RED_BACK_PT
    from backend.engine.modules.island.homeland import IslandHomelandModule, IslandHomelandWorkshopTask
    from backend.engine.modules.island.resident import RESIDENT_SHORTCUT_PT
    from tests.helpers.homeland_fixtures import build_synthetic_workshop_frame
    from tests.helpers.task_contract_matrix import (
        build_contract_offline_context,
        synthesize_clean_hud_frame,
    )

    store = VisionTemplateStore()
    icon_store = HomelandIconStore(seed_dir=DEFAULT_HOMELAND_SEED_DIR, override_dir=None)
    clean_hud = synthesize_clean_hud_frame(store)
    resident_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (150, 160, 170), dtype=np.uint8)
    resident_frame[1530:1600, 35:115] = (20, 20, 235)
    shelter_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (165, 155, 145), dtype=np.uint8)
    shelter_frame[1530:1600, 35:115] = (20, 20, 235)  # 红返回

    all_cells = [(r, c) for r in range(ROWS) for c in range(COLS)]

    state: dict[str, Any] = {
        "screen": initial_screen,
        "shop_free_available": shop_free_available,
        "stamina_free_available": stamina_free_available,
        "stamina": initial_stamina,
        "empty_cells": initial_empty_cells,
        "reward_count": initial_reward_count,
        "frame_seq": 0,
        "shop_opens": 0,
        "stamina_opens": 0,
        "shop_free_clicks": 0,
        "stamina_free_clicks": 0,
        "reward_zone_clicks": 0,
        "modal_clicks_coords": [],
        "all_click_coords": [],
        "should_preempt": False,
    }

    task = IslandHomelandWorkshopTask()
    mod = IslandHomelandModule(workshop_task=task)
    reg = ModuleRegistry([mod])

    harness = build_contract_offline_context(
        frames=[("init_0", clean_hud)],
        registry=reg,
        template_store=store,
    )
    sink = EngineSink(db)
    harness.ctx.account_id = account_id
    harness.ctx.sink = sink
    harness.ctx.clock_fn = lambda: now_box[0]
    harness.ctx.desired_config = _make_homeland_cfg(buy_free=buy_free)
    harness.ctx.bind_task_execution_hooks(
        task_id=task.descriptor.task_id,
        preempt_check_fn=lambda: bool(state["should_preempt"]),
    )
    audit = _AuditSink()
    harness.bundle.ports.input_driver.set_context_click_audit_sink(audit)
    state["audit"] = audit

    def _render_frame() -> np.ndarray:
        scr = state["screen"]
        if scr in ("hud", "hud_panned", "cmd_bubble"):
            return clean_hud.copy()
        if scr == "resident":
            return resident_frame.copy()
        if scr == "shelter":
            return shelter_frame.copy()
        empty_n = max(0, min(len(all_cells), int(state["empty_cells"])))
        wood_set = set(all_cells[empty_n:])
        if scr == "workshop":
            img = build_synthetic_workshop_frame(icon_store, wood_cells=wood_set)
            if state["reward_count"] > 0:
                _draw_reward_zone_item(img, has_item=True)
            return img
        if scr == "shop_modal":
            img = build_synthetic_workshop_frame(
                icon_store,
                wood_cells=wood_set,
                darkened_modal=True,
                modal_kind="shop" if state["shop_free_available"] else "",
            )
            if not state["shop_free_available"]:
                x1, y1, x2, y2 = SHOP_FREE_CHEST_BTN_RECT
                cv2.rectangle(img, (x1 + 8, y1 + 8), (x2 - 8, y2 - 8), (120, 120, 120), -1)
            return img
        if scr == "stamina_modal":
            img = build_synthetic_workshop_frame(
                icon_store,
                wood_cells=wood_set,
                darkened_modal=True,
                modal_kind="stamina" if state["stamina_free_available"] else "",
            )
            if not state["stamina_free_available"]:
                x1, y1, x2, y2 = STAMINA_FREE_BTN_RECT
                cv2.rectangle(img, (x1 + 8, y1 + 8), (x2 - 8, y2 - 8), (120, 120, 120), -1)
            return img
        return clean_hud.copy()

    def _ocr_resolver(
        _roi_bgr: np.ndarray,
        _frame_id: str | None,
        roi_name: str | None,
        _roi_bbox: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        scr = state["screen"]
        if scr == "resident" and roi_name == "homeland_resident_title":
            return [OcrLine("居民需求", 0.98, (120, 20, 280, 60))]
        if scr == "hud_panned" and roi_name == "homeland_command_center":
            return []
        if scr == "cmd_bubble" and roi_name == "homeland_command_bubble":
            from backend.engine.modules.island.homeland.nav import COMMAND_CENTER_BUBBLE_ROI

            bx1, by1, _, _ = COMMAND_CENTER_BUBBLE_ROI
            return [
                OcrLine("委任", 0.97, (187 - bx1, 1287 - by1, 258 - bx1, 1324 - by1)),
                OcrLine("庇护所", 0.98, (306 - bx1, 1287 - by1, 418 - bx1, 1321 - by1)),
            ]
        if scr == "shelter":
            if roi_name == "homeland_shelter_left_anchors":
                return [
                    OcrLine("家装图鉴", 0.98, (14, 21, 131, 56)),
                    OcrLine("英雄入住", 0.98, (11, 177, 133, 212)),
                ]
            if roi_name == "homeland_shelter_workshop_btn":
                return [OcrLine("工坊", 0.98, (40, 40, 110, 80))]
            return []
        if scr in ("workshop", "shop_modal", "stamina_modal"):
            # 模拟实机：干净工坊双锚点齐全；暗化模态下仓库被暗化漏读，仅庇护所+模态标题在场
            if roi_name == "homeland_shelter_anchor":
                return [OcrLine("庇护所", 0.96, (28, 39, 108, 70))]
            if roi_name == "homeland_warehouse_anchor" and scr == "workshop":
                return [OcrLine("仓库", 0.98, (26, 39, 82, 73))]
            if roi_name == "homeland_stamina":
                return [OcrLine(str(state["stamina"]), 0.99, (24, 8, 70, 32))]
            if roi_name == "homeland_reward_zone" and scr == "workshop" and state["reward_count"] > 0:
                return [OcrLine(str(state["reward_count"]), 0.99, (68, 8, 92, 32))]
            if scr == "shop_modal":
                if roi_name == "homeland_modal_title":
                    return [OcrLine("商店", 0.99, (196, 20, 294, 70))]
                if roi_name == "homeland_modal_body":
                    return [
                        OcrLine("商店", 1.0, (344, 60, 443, 110)),
                        OcrLine("每日特惠", 1.0, (329, 153, 460, 191)),
                        OcrLine("热卖中", 1.0, (346, 650, 443, 686)),
                    ]
                if roi_name == "homeland_shop_free_chest":
                    if state["shop_free_available"]:
                        return [
                            OcrLine("日限购1/1", 1.0, (40, 12, 145, 38)),
                            OcrLine("免费", 1.0, (56, 63, 117, 95)),
                        ]
                    if shop_claimed_style == "gray_button":
                        return [
                            OcrLine("免费", 1.0, (56, 63, 117, 95)),
                        ]
                    if shop_claimed_style == "sold_out":
                        return [OcrLine("已售", 1.0, (56, 63, 117, 95))]
                    return [
                        OcrLine("日限购0/1", 1.0, (40, 12, 145, 38)),
                        OcrLine("已领", 1.0, (56, 63, 117, 95)),
                    ]
            if scr == "stamina_modal":
                if roi_name == "homeland_modal_title":
                    return [OcrLine("购买体力", 0.99, (150, 160, 337, 212))]
                if roi_name == "homeland_modal_body":
                    return [
                        OcrLine("购买体力", 1.0, (299, 198, 486, 254)),
                        OcrLine("超值工坊体力礼包", 0.95, (12, 986, 274, 1024)),
                    ]
                if roi_name == "homeland_stamina_free_row":
                    if state["stamina_free_available"]:
                        return [
                            OcrLine("+100", 0.98, (104, 16, 235, 65)),
                            OcrLine("免费", 1.0, (79, 113, 155, 152)),
                        ]
                    if stamina_claimed_style == "gray_free":
                        return [
                            OcrLine("+100", 0.98, (104, 16, 235, 65)),
                            OcrLine("免费", 1.0, (79, 113, 155, 152)),
                        ]
                    return [OcrLine("已领", 1.0, (79, 113, 155, 152))]
                if roi_name == "homeland_stamina_paid_diamond_row":
                    return [OcrLine("100", 1.0, (130, 30, 230, 78)), OcrLine("100", 1.0, (140, 132, 208, 166))]
                if roi_name == "homeland_stamina_paid_cash_row":
                    return [
                        OcrLine("超值工坊体力礼包", 1.0, (22, 18, 284, 54)),
                        OcrLine("3元", 1.0, (655, 135, 721, 175)),
                    ]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver

    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click
    orig_down = harness.bundle.raw_input.mouse_down
    orig_up = harness.bundle.raw_input.mouse_up
    drag_start: list[tuple[float, float]] = []

    def _cap() -> Any:
        base = orig_cap()
        state["frame_seq"] += 1
        fid = f"{state['screen']}_{state['frame_seq']}"
        return type(base)(
            frame_bgr=_render_frame(),
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _down(x: float, y: float) -> None:
        orig_down(x, y)
        drag_start.clear()
        drag_start.append((x, y))

    def _up(x: float, y: float) -> None:
        orig_up(x, y)
        if state["screen"] == "hud" and drag_start:
            sx, sy = drag_start[0]
            if (sx - x) > 150.0 and (y - sy) > 150.0:
                state["screen"] = "hud_panned"

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        scr = state["screen"]
        state["all_click_coords"].append((scr, x, y, label))
        if scr in ("shop_modal", "stamina_modal"):
            state["modal_clicks_coords"].append((scr, x, y, label))

        if scr == "hud":
            if abs(x - RESIDENT_SHORTCUT_PT[0]) <= 30 and abs(y - RESIDENT_SHORTCUT_PT[1]) <= 30:
                state["screen"] = "resident"
            return
        if scr == "resident":
            if abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
                state["screen"] = "hud"
            return
        if scr == "hud_panned":
            if 200.0 <= x <= 520.0 and 880.0 <= y <= 1180.0:
                state["screen"] = "cmd_bubble"
            return
        if scr == "cmd_bubble":
            if 280.0 <= x <= 440.0 and 1140.0 <= y <= 1220.0:
                state["screen"] = "shelter"
            return
        if scr == "workshop":
            if abs(x - WORKSHOP_SHOP_ENTRY_PT[0]) <= 35 and abs(y - WORKSHOP_SHOP_ENTRY_PT[1]) <= 35:
                state["screen"] = "shop_modal"
                state["shop_opens"] += 1
                return
            if abs(x - WORKSHOP_STAMINA_BAR_PT[0]) <= 45 and abs(y - WORKSHOP_STAMINA_BAR_PT[1]) <= 30:
                state["screen"] = "stamina_modal"
                state["stamina_opens"] += 1
                return
            if abs(x - WORKSHOP_REWARD_ZONE_PT[0]) <= 40 and abs(y - WORKSHOP_REWARD_ZONE_PT[1]) <= 45:
                state["reward_zone_clicks"] += 1
                if state["reward_count"] > 0 and state["empty_cells"] > 0:
                    state["reward_count"] -= 1
                    state["empty_cells"] -= 1
                return
            if (
                (abs(x - HOMELAND_SHELTER_EXIT_PT[0]) <= 75 and abs(y - HOMELAND_SHELTER_EXIT_PT[1]) <= 45)
                or (abs(x - HOMELAND_WORKSHOP_EXIT_SAFE_PT[0]) <= 45 and abs(y - HOMELAND_WORKSHOP_EXIT_SAFE_PT[1]) <= 45)
            ):
                state["screen"] = "shelter"
                return
        elif scr == "shop_modal":
            if abs(x - SHOP_FREE_CHEST_BTN_PT[0]) <= 50 and abs(y - SHOP_FREE_CHEST_BTN_PT[1]) <= 35:
                state["shop_free_clicks"] += 1
                if state["shop_free_available"]:
                    state["shop_free_available"] = False
                    state["reward_count"] += shop_reward_drop_count
                    if preempt_after_shop_claim:
                        state["should_preempt"] = True
                return
            if (
                (abs(x - SHOP_CLOSE_X_PT[0]) <= 40 and abs(y - SHOP_CLOSE_X_PT[1]) <= 40)
                or (abs(x - HOMELAND_MODAL_OUTSIDE_SAFE_PT[0]) <= 50 and abs(y - HOMELAND_MODAL_OUTSIDE_SAFE_PT[1]) <= 50)
            ):
                state["screen"] = "workshop"
                return
        elif scr == "stamina_modal":
            if abs(x - STAMINA_FREE_BTN_PT[0]) <= 60 and abs(y - STAMINA_FREE_BTN_PT[1]) <= 35:
                state["stamina_free_clicks"] += 1
                if state["stamina_free_available"]:
                    state["stamina_free_available"] = False
                    state["stamina"] += 100
                return
            if (
                (abs(x - STAMINA_MODAL_CLOSE_X_PT[0]) <= 40 and abs(y - STAMINA_MODAL_CLOSE_X_PT[1]) <= 40)
                or (abs(x - HOMELAND_MODAL_OUTSIDE_SAFE_PT[0]) <= 50 and abs(y - HOMELAND_MODAL_OUTSIDE_SAFE_PT[1]) <= 50)
            ):
                state["screen"] = "workshop"
                return
        elif scr == "shelter":
            if abs(x - SHELTER_ENTER_WORKSHOP_PT[0]) <= 60 and abs(y - SHELTER_ENTER_WORKSHOP_PT[1]) <= 40:
                state["screen"] = "workshop"
                return
            if abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
                state["screen"] = "hud"
                return

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_down = _down  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]
    return task, harness, state


def _assert_zero_paid_zone_clicks(state: dict[str, Any], harness: Any) -> None:
    harness.bundle.raw_input.assert_no_forbidden_clicks()
    for scr, x, y, label in state["modal_clicks_coords"]:
        if scr == "shop_modal":
            assert not _point_in_rect(x, y, HOMELAND_SHOP_DAILY_DIAMOND_RECT), f"误触商店钻石特惠: {label} ({x},{y})"
            assert not _point_in_rect(x, y, HOMELAND_SHOP_HOT_SALE_RECT), f"误触商店热卖区: {label} ({x},{y})"
        elif scr == "stamina_modal":
            assert not _point_in_rect(x, y, HOMELAND_STAMINA_DIAMOND_ROW_RECT), f"误触100钻体力行: {label} ({x},{y})"
            assert not _point_in_rect(x, y, HOMELAND_STAMINA_CASH_PACK_RECT), f"误触3元体力礼包: {label} ({x},{y})"


def test_e2e_first_claim_both_free_items_extracts_rewards_stops_when_full_and_persists(
    tmp_path: Path,
) -> None:
    """首领双项：商店免费宝箱 -> 奖励区逐个取出落盘（满盘即停不空点）-> 购买体力免费+100 正交验真增长 -> SQLite 持久化。"""
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        FREE_STAMINA_CLAIMED_KEY,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID

    db_path = tmp_path / "e2e_first.db"
    db = StateStore(db_path)
    aid = _create_account(db, "首领双项角色", 1)
    now_box = [_ts_shanghai_ms(2026, 12, 20, 10, 0, 0)]

    # 商店宝箱掉落 3 件奖励，但棋盘仅 2 空位：应取出恰好 2 件后因满盘停止，严禁第 3 次空点！
    task, harness, state = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_box,
        shop_reward_drop_count=3,
        initial_empty_cells=2,
        initial_stamina=42,
    )
    runner = StandaloneTaskRunner(registry=harness.registry)
    rep = asyncio.run(runner.run_task_unit(task, harness.ctx))

    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.made_progress is True
    assert state["screen"] == "hud"
    assert state["shop_opens"] == 1
    assert state["shop_free_clicks"] == 1
    assert state["reward_zone_clicks"] == 2
    assert state["empty_cells"] == 0
    assert state["reward_count"] == 1  # 满盘停手保留余件
    assert state["stamina_opens"] == 1
    assert state["stamina_free_clicks"] == 1
    assert state["stamina"] == 142
    _assert_zero_paid_zone_clicks(state, harness)

    # 重启 SQLite 校验双账本已持久化落盘
    reopened = StateStore(db_path)
    persisted = reopened.get_module_daily_state(
        aid, HOMELAND_MODULE_ID, day_key="2026-12-20", now_ms=now_box[0]
    )
    assert persisted[FREE_CHEST_CLAIMED_KEY] is True
    assert persisted[FREE_STAMINA_CLAIMED_KEY] is True


@pytest.mark.parametrize(
    ("shop_style", "stamina_style"),
    [
        ("limit_zero", "claimed_text"),
        ("gray_button", "gray_free"),
    ],
)
def test_e2e_observed_manual_claim_records_ledgers_with_zero_extra_clicks(
    tmp_path: Path,
    shop_style: str,
    stamina_style: str,
) -> None:
    """玩家当日已手动领过（限购归零/按钮灰显/已领）：立即落盘双账本、零额外领取点击并安全关窗。"""
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        FREE_CHEST_SOURCE_KEY,
        FREE_STAMINA_CLAIMED_KEY,
        FREE_STAMINA_SOURCE_KEY,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID

    db_path = tmp_path / f"manual_{shop_style}_{stamina_style}.db"
    db = StateStore(db_path)
    aid = _create_account(db, "已手动领过角色", 1)
    now_box = [_ts_shanghai_ms(2026, 12, 20, 11, 0, 0)]

    task, harness, state = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_box,
        shop_free_available=False,
        shop_claimed_style=shop_style,
        stamina_free_available=False,
        stamina_claimed_style=stamina_style,
        initial_stamina=80,
    )
    runner = StandaloneTaskRunner(registry=harness.registry)
    rep = asyncio.run(runner.run_task_unit(task, harness.ctx))

    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.pipeline_report.outcome.made_progress is False
    assert state["screen"] == "hud"
    assert state["shop_opens"] == 1
    assert state["stamina_opens"] == 1
    assert state["shop_free_clicks"] == 0
    assert state["stamina_free_clicks"] == 0
    assert state["stamina"] == 80
    _assert_zero_paid_zone_clicks(state, harness)

    persisted = db.get_module_daily_state(
        aid, HOMELAND_MODULE_ID, day_key="2026-12-20", now_ms=now_box[0]
    )
    assert persisted[FREE_CHEST_CLAIMED_KEY] is True
    assert persisted[FREE_CHEST_SOURCE_KEY] == "observed_already_claimed"
    assert persisted[FREE_STAMINA_CLAIMED_KEY] is True
    assert persisted[FREE_STAMINA_SOURCE_KEY] == "observed_already_claimed"


def test_e2e_same_day_reentry_skips_all_modals_and_still_extracts_visible_rewards_and_buy_free_off_skips_all(
    tmp_path: Path,
) -> None:
    """同日双项已标记后再次进工坊全程零开窗（仍可取出工坊奖励区待领物品）；关闭 buyFree 完全不触发两项检查与点击。"""
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        FREE_STAMINA_CLAIMED_KEY,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID

    db_path = tmp_path / "dedup_and_off.db"
    db = StateStore(db_path)
    aid = _create_account(db, "零开窗去重角色", 1)
    now_box = [_ts_shanghai_ms(2026, 12, 20, 14, 0, 0)]

    # 预置当日两项均已标记
    db.update_module_daily_state(
        aid,
        HOMELAND_MODULE_ID,
        {FREE_CHEST_CLAIMED_KEY: True, FREE_STAMINA_CLAIMED_KEY: True},
        day_key="2026-12-20",
        now_ms=now_box[0],
    )

    # 1. 同日再进（奖励区有 2 件待取且棋盘有 4 空位）：零开商店、零开购体，但正常取出 2 件奖励！
    task1, harness1, state1 = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_box,
        buy_free=True,
        shop_free_available=True,
        stamina_free_available=True,
        initial_empty_cells=4,
        initial_reward_count=2,
    )
    rep1 = asyncio.run(StandaloneTaskRunner(registry=harness1.registry).run_task_unit(task1, harness1.ctx))
    assert rep1.ok is True
    assert state1["shop_opens"] == 0
    assert state1["stamina_opens"] == 0
    assert state1["reward_zone_clicks"] == 2
    assert state1["reward_count"] == 0
    assert state1["empty_cells"] == 2
    assert state1["screen"] == "hud"
    _assert_zero_paid_zone_clicks(state1, harness1)

    # 2. 关闭 buyFree（新角色未领任何项）：全程零开窗、零商店/购体点击
    aid_off = _create_account(db, "关buyFree角色", 2)
    task2, harness2, state2 = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid_off,
        now_box=now_box,
        buy_free=False,
        shop_free_available=True,
        stamina_free_available=True,
        initial_empty_cells=5,
        initial_reward_count=0,
    )
    rep2 = asyncio.run(StandaloneTaskRunner(registry=harness2.registry).run_task_unit(task2, harness2.ctx))
    assert rep2.ok is True
    assert state2["shop_opens"] == 0
    assert state2["stamina_opens"] == 0
    assert state2["shop_free_clicks"] == 0
    assert state2["stamina_free_clicks"] == 0
    assert state2["reward_zone_clicks"] == 0
    assert state2["screen"] == "hud"
    _assert_zero_paid_zone_clicks(state2, harness2)


# ---------------------------------------------------------------------------
# 切片 4：跨上海 0 点端到端复位、软抢占/硬中断检查点、体力未增防假阳性与实机夹具付费硬拦截
# ---------------------------------------------------------------------------


def test_e2e_shanghai_midnight_reset_re_enables_both_free_claims_after_restart(
    tmp_path: Path,
) -> None:
    """跨 Asia/Shanghai 0 点端到端回放：当日首领 -> 同日重启后零开窗 -> 跨 0 点自动复位再次双领。"""
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        FREE_STAMINA_CLAIMED_KEY,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID

    db_path = tmp_path / "midnight_e2e.db"
    db = StateStore(db_path)
    aid = _create_account(db, "跨零点角色", 1)

    # Day 1 (23:55): 首次领取双项
    now_d1 = [_ts_shanghai_ms(2026, 12, 20, 23, 55, 0)]
    t1, h1, s1 = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_d1,
        shop_reward_drop_count=1,
        initial_empty_cells=3,
        initial_stamina=10,
    )
    r1 = asyncio.run(StandaloneTaskRunner(registry=h1.registry).run_task_unit(t1, h1.ctx))
    assert r1.ok is True
    assert s1["shop_opens"] == 1 and s1["shop_free_clicks"] == 1
    assert s1["stamina_opens"] == 1 and s1["stamina_free_clicks"] == 1
    assert s1["stamina"] == 110
    _assert_zero_paid_zone_clicks(s1, h1)

    # Day 1 (23:59, 重启 StateStore): 同日再进零开窗
    reopened_d1 = StateStore(db_path)
    now_d1_late = [_ts_shanghai_ms(2026, 12, 20, 23, 59, 0)]
    t2, h2, s2 = _build_daily_free_e2e_harness(
        db=reopened_d1,
        account_id=aid,
        now_box=now_d1_late,
        shop_free_available=True,
        stamina_free_available=True,
        initial_stamina=110,
    )
    r2 = asyncio.run(StandaloneTaskRunner(registry=h2.registry).run_task_unit(t2, h2.ctx))
    assert r2.ok is True
    assert s2["shop_opens"] == 0
    assert s2["stamina_opens"] == 0
    _assert_zero_paid_zone_clicks(s2, h2)

    # Day 2 (00:01, 跨上海 0 点): 自动复位，再次双领并落盘至新自然日
    reopened_d2 = StateStore(db_path)
    now_d2 = [_ts_shanghai_ms(2026, 12, 21, 0, 1, 0)]
    t3, h3, s3 = _build_daily_free_e2e_harness(
        db=reopened_d2,
        account_id=aid,
        now_box=now_d2,
        shop_free_available=True,
        stamina_free_available=True,
        shop_reward_drop_count=1,
        initial_empty_cells=4,
        initial_stamina=25,
    )
    r3 = asyncio.run(StandaloneTaskRunner(registry=h3.registry).run_task_unit(t3, h3.ctx))
    assert r3.ok is True
    assert s3["shop_opens"] == 1 and s3["shop_free_clicks"] == 1
    assert s3["reward_zone_clicks"] == 1
    assert s3["stamina_opens"] == 1 and s3["stamina_free_clicks"] == 1
    assert s3["stamina"] == 125
    _assert_zero_paid_zone_clicks(s3, h3)

    d2_state = reopened_d2.get_module_daily_state(
        aid, HOMELAND_MODULE_ID, day_key="2026-12-21", now_ms=now_d2[0]
    )
    assert d2_state[FREE_CHEST_CLAIMED_KEY] is True
    assert d2_state[FREE_STAMINA_CLAIMED_KEY] is True


def test_e2e_soft_preempt_and_hard_interrupt_checkpoints_preserve_ledger_without_advancing_10h(
    tmp_path: Path,
) -> None:
    """软抢占中途让出：保留已领宝箱账本、安全退场且绝不推进 10h 周期，恢复后仅补领体力；硬中断零追加点击穿透。"""
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        FREE_STAMINA_CLAIMED_KEY,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID
    from backend.vision.ports import OperationInterruptedError

    db_path = tmp_path / "interrupts.db"
    db = StateStore(db_path)
    aid = _create_account(db, "中断检查点角色", 1)
    now_box = [_ts_shanghai_ms(2026, 12, 20, 15, 0, 0)]

    # 1. 商店免费宝箱刚领完即遭遇软抢占
    t1, h1, s1 = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_box,
        shop_reward_drop_count=2,
        initial_empty_cells=4,
        initial_stamina=30,
        preempt_after_shop_claim=True,
    )
    r1 = asyncio.run(StandaloneTaskRunner(registry=h1.registry).run_task_unit(t1, h1.ctx))
    assert r1.pipeline_report is not None
    assert r1.pipeline_report.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert s1["screen"] == "hud"
    assert s1["shop_opens"] == 1 and s1["shop_free_clicks"] == 1
    assert s1["stamina_opens"] == 0
    # 未完整收尾：严禁写入 10 小时持久化冷却
    assert db.get_module_cooldowns(aid, HOMELAND_MODULE_ID) == {}
    mid_ledger = db.get_module_daily_state(
        aid, HOMELAND_MODULE_ID, day_key="2026-12-20", now_ms=now_box[0]
    )
    assert mid_ledger.get(FREE_CHEST_CLAIMED_KEY) is True
    assert bool(mid_ledger.get(FREE_STAMINA_CLAIMED_KEY, False)) is False
    _assert_zero_paid_zone_clicks(s1, h1)

    # 2. 同日恢复：跳过商店（零开商店），取出上次留下的 2 件奖励并补领免费 100 体力，完整收尾写入 10h 周期
    t2, h2, s2 = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_box,
        initial_reward_count=2,
        initial_empty_cells=4,
        initial_stamina=30,
    )
    r2 = asyncio.run(StandaloneTaskRunner(registry=h2.registry).run_task_unit(t2, h2.ctx))
    assert r2.ok is True
    assert r2.pipeline_report is not None
    assert r2.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert s2["shop_opens"] == 0
    assert s2["reward_zone_clicks"] == 2
    assert s2["stamina_opens"] == 1 and s2["stamina_free_clicks"] == 1
    assert s2["stamina"] == 130
    assert "workshop_next_due_at" in db.get_module_cooldowns(aid, HOMELAND_MODULE_ID)
    _assert_zero_paid_zone_clicks(s2, h2)

    # 3. 硬中断（急停）发生在开商店后瞬间：原地立即穿透 OperationInterruptedError，中断后追加点击为 0
    aid_hard = _create_account(db, "硬中断角色", 2)
    t3, h3, s3 = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid_hard,
        now_box=now_box,
    )
    orig_click_fn = h3.bundle.raw_input.click
    clicks_after_interrupt: list[tuple[float, float]] = []
    interrupted_flag = [False]

    def _interrupt_after_open_shop(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        if interrupted_flag[0]:
            clicks_after_interrupt.append((x, y))
        orig_click_fn(x, y, safe_radius_px=safe_radius_px, label=label)
        if s3["screen"] == "shop_modal" and not interrupted_flag[0]:
            interrupted_flag[0] = True
            h3.bundle.activity_monitor.trigger_emergency_stop()

    h3.bundle.raw_input.click = _interrupt_after_open_shop  # type: ignore[method-assign]
    with pytest.raises(OperationInterruptedError):
        asyncio.run(StandaloneTaskRunner(registry=h3.registry).run_task_unit(t3, h3.ctx))
    assert interrupted_flag[0] is True
    assert clicks_after_interrupt == []
    assert db.get_module_cooldowns(aid_hard, HOMELAND_MODULE_ID) == {}


def test_e2e_stamina_claim_without_observed_increase_does_not_mark_ledger_false_positive(
    tmp_path: Path,
) -> None:
    """点击免费 +100 后若正交验真未见工坊体力实际增长，严禁误标已领或虚报进展。"""
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        FREE_STAMINA_CLAIMED_KEY,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID

    db = StateStore(tmp_path / "no_increase.db")
    aid = _create_account(db, "防假阳性角色", 1)
    now_box = [_ts_shanghai_ms(2026, 12, 20, 16, 0, 0)]
    db.update_module_daily_state(
        aid,
        HOMELAND_MODULE_ID,
        {FREE_CHEST_CLAIMED_KEY: True},
        day_key="2026-12-20",
        now_ms=now_box[0],
    )

    task, harness, state = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_box,
        initial_stamina=42,
    )
    # 拦截体力增长：即使点了免费按钮，画面体力始终停在 42（模拟网络丢包/按钮失效）
    orig_clk = harness.bundle.raw_input.click

    def _drop_stamina_effect(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        state["stamina"] = 42

    harness.bundle.raw_input.click = _drop_stamina_effect  # type: ignore[method-assign]
    rep = asyncio.run(StandaloneTaskRunner(registry=harness.registry).run_task_unit(task, harness.ctx))
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.made_progress is False
    persisted = db.get_module_daily_state(
        aid, HOMELAND_MODULE_ID, day_key="2026-12-20", now_ms=now_box[0]
    )
    assert bool(persisted.get(FREE_STAMINA_CLAIMED_KEY, False)) is False
    _assert_zero_paid_zone_clicks(state, harness)


def test_shop_free_chest_fade_in_limit_1_of_1_never_marks_already_claimed_or_pollutes_ledger(
    tmp_path: Path,
) -> None:
    """商店弹窗渐入期绿占比低或 OCR 漏读「免费」但仍见「日限购1/1」时，绝不误判 already_claimed=True 或污染当日账本。"""
    from backend.engine.modules.island.homeland.daily_free import (
        FREE_CHEST_CLAIMED_KEY,
        run_homeland_daily_free_phase,
    )
    from backend.engine.modules.island.homeland.templates import HomelandIconStore
    from backend.engine.modules.island.homeland.vision import (
        SHOP_FREE_CHEST_BTN_RECT,
        detect_modal,
    )
    from backend.engine.modules.island.homeland import HOMELAND_MODULE_ID
    from tests.helpers.homeland_fixtures import build_synthetic_workshop_frame

    icons = HomelandIconStore(override_dir=tmp_path / "shop_fade_overrides")

    # 场景 A：日限购1/1 + 按钮渐入低绿占比（无绿填充，仅淡暗底）
    fade_img = build_synthetic_workshop_frame(icons, darkened_modal=True, modal_kind="")
    x1, y1, x2, y2 = SHOP_FREE_CHEST_BTN_RECT
    fade_img[y1:y2, x1:x2] = (55, 65, 55)  # 渐入期暗底，绿占比=0，非灰置按钮

    def _ocr_fade_in(_img: np.ndarray, _roi: tuple[int, int, int, int], roi_name: str = "") -> list[OcrLine]:
        if roi_name == "homeland_modal_body":
            return [
                OcrLine("商店", 1.0, (344, 60, 443, 110)),
                OcrLine("每日特惠", 1.0, (329, 153, 460, 191)),
            ]
        if roi_name == "homeland_shop_free_chest":
            return [
                OcrLine("日限购1/1", 1.0, (40, 12, 145, 38)),
                OcrLine("免费", 1.0, (56, 63, 117, 95)),
            ]
        return []

    modal_fade = detect_modal(fade_img, ocr_roi_fn=_ocr_fade_in)
    assert modal_fade.is_open is True
    assert modal_fade.kind == "shop"
    assert modal_fade.shop_free_chest is not None
    assert modal_fade.shop_free_chest.available is False
    assert modal_fade.shop_free_chest.already_claimed is False

    # 场景 B：绿按钮已亮但 OCR 漏读「免费」，仅读到「日限购1/1」
    green_img = build_synthetic_workshop_frame(icons, darkened_modal=True, modal_kind="shop")

    def _ocr_missing_free(_img: np.ndarray, _roi: tuple[int, int, int, int], roi_name: str = "") -> list[OcrLine]:
        if roi_name == "homeland_modal_body":
            return [
                OcrLine("商店", 1.0, (344, 60, 443, 110)),
                OcrLine("每日特惠", 1.0, (329, 153, 460, 191)),
            ]
        if roi_name == "homeland_shop_free_chest":
            return [OcrLine("日限购1/1", 1.0, (40, 12, 145, 38))]
        return []

    modal_missing_free = detect_modal(green_img, ocr_roi_fn=_ocr_missing_free)
    assert modal_missing_free.shop_free_chest is not None
    assert modal_missing_free.shop_free_chest.available is False
    assert modal_missing_free.shop_free_chest.already_claimed is False

    # 场景 C：完整运行每日免费阶段，遭遇「日限购1/1」但渐入未亮绿的商店帧 -> 不得落盘污染当日账本
    db = StateStore(tmp_path / "shop_fade_e2e.db")
    aid = _create_account(db, "商店渐入角色", 1)
    now_box = [_ts_shanghai_ms(2026, 12, 20, 10, 0, 0)]
    _task, harness, state = _build_daily_free_e2e_harness(
        db=db,
        account_id=aid,
        now_box=now_box,
        shop_free_available=False,
        shop_claimed_style="fade_in_1_of_1",
        stamina_free_available=False,
        stamina_claimed_style="claimed_text",
        initial_stamina=90,
    )
    state["screen"] = "workshop"
    orig_resolver = harness.bundle.ocr._resolver

    def _fade_ocr(
        roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        roi_bbox: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if state["screen"] == "shop_modal" and roi_name == "homeland_shop_free_chest":
            return [OcrLine("日限购1/1", 1.0, (40, 12, 145, 38))]
        return orig_resolver(roi_bgr, frame_id, roi_name, roi_bbox)

    harness.bundle.ocr._resolver = _fade_ocr
    init_frame = harness.bundle.ports.window.capture_frame()
    res = asyncio.run(
        run_homeland_daily_free_phase(
            harness.ctx,
            frame=init_frame,
            buy_free=True,
            module_id=HOMELAND_MODULE_ID,
        )
    )
    assert res.metrics["freeChestClaimed"] is False
    assert res.metrics["freeChestStatus"] == "skipped"
    persisted = db.get_module_daily_state(
        aid, HOMELAND_MODULE_ID, day_key="2026-12-20", now_ms=now_box[0]
    )
    assert not persisted.get(FREE_CHEST_CLAIMED_KEY)


def test_real_live_modal_fixtures_or_ci_parity_block_all_paid_rows_and_allow_free_buttons() -> None:
    """实机脱敏商店/购买体力夹具（CI 无夹具时切同构合成帧，0 skipped）硬断言免费放行、100 钻/3 元/商店钻石全禁。"""
    from backend.engine.modules.island.homeland.templates import (
        DEFAULT_HOMELAND_SEED_DIR,
        HomelandIconStore,
    )
    from backend.engine.modules.island.homeland.vision import (
        SHOP_FREE_CHEST_BTN_PT,
        STAMINA_FREE_BTN_PT,
        detect_modal,
    )
    from tests.helpers.homeland_fixtures import (
        build_synthetic_workshop_frame,
        load_homeland_live_fixtures,
        make_transcript_ocr_fn,
        resolve_homeland_live_fixture_dir,
    )

    store = VisionTemplateStore()
    audit = _AuditSink()
    if resolve_homeland_live_fixture_dir() is not None:
        live_frames, _ = load_homeland_live_fixtures()
        shop_img = live_frames["workshop_modal_shop"]
        stamina_img = live_frames["workshop_modal_stamina"]
        shop_tr = make_transcript_ocr_fn("workshop_modal_shop")
        stam_tr = make_transcript_ocr_fn("workshop_modal_stamina")
    else:
        icons = HomelandIconStore(seed_dir=DEFAULT_HOMELAND_SEED_DIR, override_dir=None)
        shop_img = build_synthetic_workshop_frame(icons, darkened_modal=True, modal_kind="shop")
        stamina_img = build_synthetic_workshop_frame(icons, darkened_modal=True, modal_kind="stamina")

        def shop_tr(
            _i: np.ndarray, _r: tuple[int, int, int, int], n: str = ""
        ) -> list[OcrLine]:
            return {
                "homeland_modal_body": [
                    OcrLine("商店", 1.0, (344, 60, 443, 110)),
                    OcrLine("每日特惠", 1.0, (329, 153, 460, 191)),
                ],
                "homeland_shop_free_chest": [
                    OcrLine("日限购1/1", 1.0, (40, 12, 145, 38)),
                    OcrLine("免费", 1.0, (56, 63, 117, 95)),
                ],
            }.get(n, [])

        def stam_tr(
            _i: np.ndarray, _r: tuple[int, int, int, int], n: str = ""
        ) -> list[OcrLine]:
            return {
                "homeland_modal_body": [OcrLine("购买体力", 1.0, (299, 198, 486, 254))],
                "homeland_stamina_free_row": [
                    OcrLine("+100", 1.0, (104, 16, 235, 65)),
                    OcrLine("免费", 1.0, (79, 113, 155, 152)),
                ],
                "homeland_stamina_paid_diamond_row": [OcrLine("100", 1.0, (130, 30, 230, 78))],
                "homeland_stamina_paid_cash_row": [OcrLine("3元", 1.0, (655, 135, 721, 175))],
            }.get(n, [])

    shop_modal = detect_modal(shop_img, ocr_roi_fn=shop_tr)
    assert shop_modal.is_open and shop_modal.kind == "shop"
    assert shop_modal.shop_free_chest is not None and shop_modal.shop_free_chest.available is True

    stam_modal = detect_modal(stamina_img, ocr_roi_fn=stam_tr)
    assert stam_modal.is_open and stam_modal.kind == "buy_stamina"
    assert stam_modal.stamina_free_row is not None and stam_modal.stamina_free_row.available is True

    bundle = build_offline_platform_ports(
        frames=[("live_shop", shop_img), ("live_stamina", stamina_img)],
        template_store=store,
        context_audit_sink=audit,
    )
    bundle.ocr.register("live_shop", "homeland_shelter_anchor", [OcrLine("庇护所", 0.90, (28, 42, 116, 67))])
    bundle.ocr.register("live_shop", "homeland_modal_title", [OcrLine("商店", 0.99, (196, 20, 294, 70))])
    bundle.ocr.register("live_stamina", "homeland_shelter_anchor", [OcrLine("庇护所", 0.90, (28, 42, 116, 67))])
    bundle.ocr.register("live_stamina", "homeland_modal_title", [OcrLine("购买体力", 0.99, (150, 160, 337, 212))])

    assert bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
        shop_img, frame_id="live_shop", target=SHOP_FREE_CHEST_BTN_PT, allow_modal_kinds=("shop",)
    ) is not None
    for rect in (HOMELAND_SHOP_DAILY_DIAMOND_RECT, HOMELAND_SHOP_HOT_SALE_RECT):
        pt = ((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0)
        assert bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            shop_img, frame_id="live_shop", target=pt, allow_modal_kinds=("shop",)
        ) is None

    assert bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
        stamina_img, frame_id="live_stamina", target=STAMINA_FREE_BTN_PT, allow_modal_kinds=("buy_stamina",)
    ) is not None
    for rect in (HOMELAND_STAMINA_DIAMOND_ROW_RECT, HOMELAND_STAMINA_CASH_PACK_RECT):
        pt = ((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0)
        assert bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            stamina_img, frame_id="live_stamina", target=pt, allow_modal_kinds=("buy_stamina",)
        ) is None
