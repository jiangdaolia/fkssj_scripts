"""家园工坊四变体纯图形识别、网状格坐标缓存与实机脱敏夹具离线回放测试（工单 #216）。

全程零 `pytest.mark.skip` / `skipif` / `xfail`：
- 本地存在 `<MAIN_REPO_ROOT>/data/runtime-artifacts/fixtures/homeland_workshop_live` 时，
  基于真实 OpenCV 执行全量实机脱敏夹具回放；
- CI 无实机夹具目录时，自动以同构合成帧执行同等契约断言，保证本地与 CI 均为 0 skipped。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.engine.modules.island._homeland_templates import (
    DEFAULT_HOMELAND_SEED_DIR,
    HOMELAND_ICON_VARIANTS,
    HomelandIconStore,
    normalize_homeland_item_name,
)
from backend.engine.modules.island._homeland_vision import (
    SHOP_FREE_CHEST_BTN_RECT,
    SHOP_PAID_DAILY_HAZARD_RECT,
    SHOP_PAID_HOT_HAZARD_RECT,
    STAMINA_FREE_BTN_RECT,
    STAMINA_PAID_CASH_HAZARD_RECT,
    STAMINA_PAID_DIAMOND_HAZARD_RECT,
    WAREHOUSE_EXPAND_HAZARD_RECT,
    inspect_workshop_frame,
    learn_unknown_cell_once,
    read_detail_bar,
    recognize_board,
    recognize_orders,
    rematch_unknown_board_cells,
)
from backend.engine.modules.island._homeland_web_cache import HomelandCobwebCache
from backend.store.database import StateStore
from backend.vision.artifacts import DEFAULT_REDACTION_COLOR_BGR
from backend.vision.ports import OcrLine
from tests.helpers.homeland_fixtures import (
    EXPECTED_LIVE_FRAME_COUNT,
    LIVE_PROBE_INITIAL_COBWEBS,
    build_synthetic_workshop_frame,
    load_homeland_live_fixtures,
    make_transcript_ocr_fn,
    resolve_homeland_live_fixture_dir,
)


def _create_test_account(store: StateStore, nickname: str, sort_order: int) -> int:
    return int(
        store.create_account(
            nickname=nickname,
            channel="wechat",
            server_name="1服",
            server_no="1",
            account_code=f"acc-{sort_order}",
            sort_order=sort_order,
            engine_binding={"type": "real"},
            default_desired_config={},
            default_card_prefs={},
        )["id"]
    )


def test_homeland_cobweb_cache_persists_per_account_removes_on_unlock_and_cascades_on_delete(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "console.db"
    store = StateStore(db_path)
    # 幂等重复 init_schema 不应报错或丢数据
    store.session.init_schema()

    acc1 = _create_test_account(store, "角色甲", 1)
    acc2 = _create_test_account(store, "角色乙", 2)

    cache1 = HomelandCobwebCache(store=store, account_id=acc1)
    cache2 = HomelandCobwebCache(store=store, account_id=acc2)

    assert cache1.all_entries() == {}
    cache1.set(0, 0, "连衣裙", 9)
    cache1.set(1, 6, "海藻汁", 6)
    cache2.set(0, 0, "螺丝", 1)

    # 角色档案间严格隔离
    assert cache1.get(0, 0) == ("连衣裙", 9)
    assert cache2.get(0, 0) == ("螺丝", 1)

    # 重开数据库后依然持久化存在
    reopened = StateStore(db_path)
    cache1_reloaded = HomelandCobwebCache(store=reopened, account_id=acc1)
    assert cache1_reloaded.all_entries() == {
        (0, 0): ("连衣裙", 9),
        (1, 6): ("海藻汁", 6),
    }

    # 解锁后移除该坐标记录并同步落盘
    assert cache1_reloaded.remove(1, 6) is True
    assert cache1_reloaded.remove(1, 6) is False
    assert reopened.get_homeland_cobweb_cache(acc1) == {(0, 0): ("连衣裙", 9)}

    # 删除角色档案后外键 ON DELETE CASCADE 自动级联清理，且不影响另一角色
    reopened.delete_account(acc1)
    assert reopened.get_homeland_cobweb_cache(acc1) == {}
    assert reopened.get_homeland_cobweb_cache(acc2) == {(0, 0): ("螺丝", 1)}


def test_homeland_icon_store_seed_dedup_dual_layer_override_and_sliding_match(
    tmp_path: Path,
) -> None:
    override_dir = tmp_path / "vision-overrides" / "homeland_items"
    store = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=override_dir,
    )

    assert HOMELAND_ICON_VARIANTS == (
        "board_clean",
        "board_checked",
        "order_clean",
        "order_checked",
    )
    assert store.wood_tile_bgr is not None
    assert store.wood_tile_bgr.shape[0] > 40 and store.wood_tile_bgr.shape[1] > 40

    # 清洗后的种子库必须包含 50 个唯一物品与 68 个四态变体（已清除 7 张锁态问号占位图与 1 张网状污染图，
    # 并补齐 5 张实机真棋盘/订单原图），且不存在繁体重复项「紙袋」
    keys = store.keys()
    assert len(keys) == 68
    assert len({(nm, lv) for nm, lv, _ in keys}) == 50
    assert ("纸袋", 3, "board_clean") in keys
    assert ("紙袋", 3, "board_clean") not in keys
    for added_key in (
        ("2级体力瓶", 2, "board_clean"),
        ("3级体力瓶", 3, "board_clean"),
        ("一枚家园币", 1, "board_clean"),
        ("大量家园币", 3, "board_clean"),
        ("布匹", 3, "order_checked"),
    ):
        assert added_key in keys
    assert normalize_homeland_item_name("紙袋") == "纸袋"

    # 滑窗中心核匹配：将种子图标「烤鱼丸 Lv5 (order_clean)」粘贴到偏心 11px 的搜索窗口中，仍能零误差命中
    tpl = store.get("烤鱼丸", 5, "order_clean")
    assert tpl is not None
    canvas = np.full((96, 96, 3), 180, dtype=np.uint8)
    th, tw = tpl.shape[:2]
    ox, oy = 11, 13
    canvas[oy : oy + th, ox : ox + tw] = tpl
    hit = store.match_variants(
        canvas,
        preferred_variants=("order_clean", "board_clean"),
        core_size=44,
        min_score=0.80,
    )
    assert hit is not None
    assert (hit.name, hit.level, hit.variant) == ("烤鱼丸", 5, "order_clean")
    assert hit.score >= 0.95

    # 下半部叠加绿色大绿勾遮挡时，upper_only 上半身回退仍可命中原棋子
    occluded = canvas.copy()
    occluded[oy + int(th * 0.58) : oy + th, ox : ox + tw] = (40, 220, 60)
    hit_upper = store.match_variants(
        occluded,
        preferred_variants=("order_clean",),
        core_size=44,
        min_score=0.95,
        fallback_upper_variants=("order_clean",),
        fallback_min_score=0.80,
    )
    assert hit_upper is not None
    assert (hit_upper.name, hit_upper.level) == ("烤鱼丸", 5)
    assert hit_upper.used_upper_fallback is True

    # 自学习新图标持久化仅写入本机热覆盖目录，绝不写入仓库只读种子目录，且重新加载可命中
    rng = np.random.default_rng(216)
    custom_crop = rng.integers(30, 230, size=(74, 74, 3), dtype=np.uint8)
    cv2.circle(custom_crop, (37, 37), 22, (20, 120, 240), -1)
    saved_path = store.persist_override("测试海星", 4, "board_clean", custom_crop)
    assert saved_path.is_file()
    assert saved_path.resolve().is_relative_to(override_dir.resolve())
    assert not (DEFAULT_HOMELAND_SEED_DIR / saved_path.name).exists()

    # 热覆盖同名变体优先覆盖种子层
    override_crop = rng.integers(10, 245, size=(74, 74, 3), dtype=np.uint8)
    cv2.rectangle(override_crop, (12, 12), (62, 62), (240, 60, 20), -1)
    store.persist_override("纸袋", 3, "board_clean", override_crop, overwrite=True)

    reloaded = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=override_dir,
    )
    assert reloaded.source_of("测试海星", 4, "board_clean") == "override"
    assert reloaded.source_of("纸袋", 3, "board_clean") == "override"
    reloaded_paper = reloaded.get("纸袋", 3, "board_clean")
    assert reloaded_paper is not None
    assert np.array_equal(reloaded_paper, override_crop)

    # 路径穿越防护
    with pytest.raises(ValueError):
        store.persist_override("../恶意穿越", 1, "board_clean", custom_crop)


def test_recognize_board_five_states_stable_reuse_and_cobweb_unlock_cleanup(
    tmp_path: Path,
) -> None:
    db = StateStore(tmp_path / "console.db")
    acc_id = _create_test_account(db, "工坊角色", 1)
    cobweb_cache = HomelandCobwebCache(store=db, account_id=acc_id)
    cobweb_cache.set(0, 0, "连衣裙", 9)

    icon_store = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=tmp_path / "overrides",
    )

    frame1 = build_synthetic_workshop_frame(
        icon_store,
        wood_cells={(8, 0), (8, 1)},
        cobweb_cells={(0, 0), (1, 6)},  # (0,0) 已缓存，(1,6) 未知待单点，绝不宽松强猜
        pieces={
            (2, 2): ("鱼", 1, "board_clean"),
            (3, 4): ("衣服", 5, "board_checked"),
            (6, 2): ("咸鱼风干机", 5, "board_clean"),
            (4, 3): ("1级体力瓶", 1, "board_clean"),
        },
        producer_cells={(6, 2)},
        checked_cells={(3, 4)},
        cell_shift_px={(2, 2): (8, -6)},  # 跨列/像素漂移容错
    )

    res1 = recognize_board(frame1, icon_store=icon_store, cobweb_cache=cobweb_cache)
    assert len(res1.cells) == 63
    assert res1.cells[(8, 0)].kind == "WOOD"
    assert res1.cells[(8, 1)].kind == "WOOD"
    assert res1.cells[(5, 5)].kind == "EMPTY"

    # 已知网状格零点击命中坐标缓存；未知网状格标为 COBWEB 但名称为空并进入 unknowns（绝不强猜）
    assert res1.cells[(0, 0)].kind == "COBWEB"
    assert (res1.cells[(0, 0)].name, res1.cells[(0, 0)].level) == ("连衣裙", 9)
    assert res1.cells[(1, 6)].kind == "COBWEB"
    assert res1.cells[(1, 6)].name == ""
    assert (1, 6) in res1.unknown_coords
    assert (0, 0) not in res1.unknown_coords

    # 带闪电生成器、大绿勾订单成品、普通棋子、消耗品全部识别正确
    assert res1.cells[(6, 2)].kind == "PRODUCER"
    assert res1.cells[(6, 2)].has_lightning is True
    assert res1.cells[(6, 2)].name == "咸鱼风干机"

    assert res1.cells[(3, 4)].kind == "NORMAL"
    assert res1.cells[(3, 4)].has_check is True
    assert (res1.cells[(3, 4)].name, res1.cells[(3, 4)].level) == ("衣服", 5)

    assert res1.cells[(2, 2)].kind == "NORMAL"
    assert (res1.cells[(2, 2)].name, res1.cells[(2, 2)].level) == ("鱼", 1)

    assert res1.cells[(4, 3)].kind == "CONSUMABLE"
    assert (res1.cells[(4, 3)].name, res1.cells[(4, 3)].level) == ("1级体力瓶", 1)
    assert res1.stats.graphic_hits >= 4

    # 帧 2：原网状格 (0,0) 已解锁变为普通棋子「鱼皮 Lv1」，其余棋子像素稳定未变 -> 稳定复用 + 自动移除 SQLite 缓存
    frame2 = build_synthetic_workshop_frame(
        icon_store,
        wood_cells={(8, 0), (8, 1)},
        cobweb_cells={(1, 6)},
        pieces={
            (0, 0): ("鱼皮", 1, "board_clean"),
            (2, 2): ("鱼", 1, "board_clean"),
            (3, 4): ("衣服", 5, "board_checked"),
            (6, 2): ("咸鱼风干机", 5, "board_clean"),
            (4, 3): ("1级体力瓶", 1, "board_clean"),
        },
        producer_cells={(6, 2)},
        checked_cells={(3, 4)},
        cell_shift_px={(2, 2): (8, -6)},
    )
    res2 = recognize_board(
        frame2,
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        prev_board=res1.cells,
    )
    assert res2.cells[(0, 0)].kind == "NORMAL"
    assert (res2.cells[(0, 0)].name, res2.cells[(0, 0)].level) == ("鱼皮", 1)
    assert (0, 0) in res2.unlocked_cobweb_coords
    assert cobweb_cache.get(0, 0) is None
    assert db.get_homeland_cobweb_cache(acc_id) == {}
    # 未变化的 4 个常规/生成器/消耗品棋子走帧间像素稳定复用，避免重复模板匹配
    assert res2.stats.stable_reuses >= 4
    assert res2.stats.graphic_hits == 1


def _rects_disjoint(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_recognize_orders_with_tray_shift_and_workshop_modal_free_vs_paid_separation(
    tmp_path: Path,
) -> None:
    icon_store = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=tmp_path / "overrides",
    )

    # 1. 前 3 条可见工坊订单（含托盘滑动 ±10px 偏移与绿勾态）零点击四变体滑窗直认
    order_frame = build_synthetic_workshop_frame(
        icon_store,
        order_trays=[
            [("隔热棉", 4, True, 8), ("海藻酒", 7, False, -9)],
            [("衣服", 5, True, -7), ("鱼油胶囊", 7, False, 10)],
            [("烤鱼", 6, False, 6), ("烤鱼丸", 5, True, -6)],
        ],
        ready_order_tray=0,
    )

    ocr_table: dict[str, list[OcrLine]] = {
        "homeland_anchor_warehouse": [OcrLine("仓库", 0.99, (25, 38, 82, 72))],
        "homeland_anchor_shelter": [OcrLine("庇护所", 0.99, (28, 38, 108, 72))],
        "homeland_stamina": [OcrLine("52", 0.99, (20, 8, 65, 34))],
        "homeland_coins": [OcrLine("167", 0.99, (18, 8, 72, 34))],
        "homeland_order_reward_0": [OcrLine("+60", 0.99, (8, 5, 58, 32))],
        "homeland_order_reward_1": [OcrLine("+66", 0.99, (8, 5, 58, 32))],
        "homeland_order_reward_2": [OcrLine("+20", 0.99, (8, 5, 58, 32))],
        "homeland_ready_order": [OcrLine("完成", 0.99, (66, 10, 124, 38))],
    }

    def _stub_ocr(
        _img: np.ndarray,
        _roi: tuple[int, int, int, int],
        roi_name: str = "",
    ) -> list[OcrLine]:
        return ocr_table.get(roi_name, [])

    orders = recognize_orders(order_frame, icon_store=icon_store, ocr_roi_fn=_stub_ocr)
    assert len(orders) == 3
    assert orders[0].reward == 60
    assert {(it.name, it.level, it.checked) for it in orders[0].items} == {
        ("隔热棉", 4, True),
        ("海藻酒", 7, False),
    }
    assert orders[1].reward == 66
    assert {(it.name, it.level, it.checked) for it in orders[1].items} == {
        ("衣服", 5, True),
        ("鱼油胶囊", 7, False),
    }
    assert orders[2].reward == 20
    assert {(it.name, it.level, it.checked) for it in orders[2].items} == {
        ("烤鱼", 6, False),
        ("烤鱼丸", 5, True),
    }

    snap = inspect_workshop_frame(order_frame, icon_store=icon_store, ocr_roi_fn=_stub_ocr)
    assert snap.in_workshop is True
    assert snap.stamina == 52
    assert snap.coins == 167
    assert snap.ready_order_button is not None
    assert snap.modal.is_open is False
    assert snap.flying_coins_active is False

    # 2. 商店免费宝箱弹窗：准确识别右上绿色免费宝箱，并严密隔离左侧钻石与下方热卖付费禁区
    shop_frame = build_synthetic_workshop_frame(
        icon_store,
        darkened_modal=True,
        modal_kind="shop",
    )
    shop_ocr = {
        "homeland_anchor_shelter": [OcrLine("庇护所", 0.99, (28, 38, 108, 72))],
        "homeland_stamina": [OcrLine("156", 0.99, (20, 8, 65, 34))],
        "homeland_coins": [OcrLine("97", 0.99, (18, 8, 60, 34))],
        "homeland_modal_body": [
            OcrLine("商店", 1.0, (346, 60, 443, 111)),
            OcrLine("每日特惠", 0.95, (331, 153, 460, 190)),
            OcrLine("热卖中", 1.0, (346, 649, 443, 685)),
        ],
        "homeland_shop_free_chest": [
            OcrLine("日限购1/1", 1.0, (38, 15, 141, 39)),
            OcrLine("免费", 1.0, (55, 61, 116, 95)),
        ],
    }
    shop_snap = inspect_workshop_frame(
        shop_frame,
        icon_store=icon_store,
        ocr_roi_fn=lambda _i, _r, n="": shop_ocr.get(n, []),
    )
    assert shop_snap.modal.is_open is True
    assert shop_snap.modal.kind == "shop"
    assert shop_snap.modal.shop_free_chest is not None
    assert shop_snap.modal.shop_free_chest.available is True
    assert shop_snap.modal.shop_free_chest.limit_text == "日限购1/1"
    assert _rects_disjoint(SHOP_FREE_CHEST_BTN_RECT, SHOP_PAID_DAILY_HAZARD_RECT)
    assert _rects_disjoint(SHOP_FREE_CHEST_BTN_RECT, SHOP_PAID_HOT_HAZARD_RECT)
    assert SHOP_PAID_DAILY_HAZARD_RECT in shop_snap.modal.paid_hazard_rects
    assert SHOP_PAID_HOT_HAZARD_RECT in shop_snap.modal.paid_hazard_rects

    # 3. 购买体力弹窗：精准分离上方免费 +100 行与中间 100 钻 / 底部 3 元付费禁区
    stamina_frame = build_synthetic_workshop_frame(
        icon_store,
        darkened_modal=True,
        modal_kind="stamina",
    )
    stamina_ocr = {
        "homeland_anchor_shelter": [OcrLine("庇护所", 0.99, (28, 38, 108, 72))],
        "homeland_stamina": [OcrLine("3", 0.99, (20, 8, 50, 34))],
        "homeland_coins": [OcrLine("191", 0.99, (18, 8, 72, 34))],
        "homeland_modal_body": [
            OcrLine("购买体力", 1.0, (300, 201, 487, 252)),
            OcrLine("+100", 0.9, (594, 476, 725, 525)),
            OcrLine("免费", 0.95, (569, 573, 645, 612)),
        ],
        "homeland_stamina_free_row": [
            OcrLine("+100", 0.95, (104, 16, 235, 65)),
            OcrLine("免费", 1.0, (79, 113, 155, 152)),
        ],
        "homeland_stamina_paid_diamond_row": [
            OcrLine("100", 0.95, (119, 32, 228, 81)),
            OcrLine("100", 1.0, (136, 132, 209, 169)),
        ],
        "homeland_stamina_paid_cash_row": [
            OcrLine("超值工坊体力礼包", 0.9, (21, 17, 286, 56)),
            OcrLine("3元", 0.95, (655, 136, 718, 177)),
        ],
    }
    stamina_snap = inspect_workshop_frame(
        stamina_frame,
        icon_store=icon_store,
        ocr_roi_fn=lambda _i, _r, n="": stamina_ocr.get(n, []),
    )
    assert stamina_snap.modal.is_open is True
    assert stamina_snap.modal.kind == "buy_stamina"
    assert stamina_snap.modal.stamina_free_row is not None
    assert stamina_snap.modal.stamina_free_row.available is True
    assert stamina_snap.modal.stamina_free_row.amount == 100
    assert stamina_snap.modal.stamina_free_row.diamond_paid_row_detected is True
    assert stamina_snap.modal.stamina_free_row.cash_paid_row_detected is True
    assert _rects_disjoint(STAMINA_FREE_BTN_RECT, STAMINA_PAID_DIAMOND_HAZARD_RECT)
    assert _rects_disjoint(STAMINA_FREE_BTN_RECT, STAMINA_PAID_CASH_HAZARD_RECT)
    assert STAMINA_PAID_DIAMOND_HAZARD_RECT in stamina_snap.modal.paid_hazard_rects
    assert STAMINA_PAID_CASH_HAZARD_RECT in stamina_snap.modal.paid_hazard_rects


def test_single_tap_self_learning_persists_override_avoids_double_tap_and_hits_next_frame(
    tmp_path: Path,
) -> None:
    db = StateStore(tmp_path / "console.db")
    acc_id = _create_test_account(db, "自学习角色", 1)
    cobweb_cache = HomelandCobwebCache(store=db, account_id=acc_id)
    override_dir = tmp_path / "vision-overrides" / "homeland_items"
    icon_store = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=override_dir,
    )

    # 构造含 1 个库外未知新图标 (2,3) 与 1 个未知网状格 (1,6) 的棋盘帧
    frame = build_synthetic_workshop_frame(
        icon_store,
        pieces={(2, 3): ("神秘海螺", 3, "board_clean")},
        cobweb_cells={(1, 6)},
        producer_cells={(2, 3)},  # 带闪电生成器，严禁因已选中而双击触发消耗体力！
    )
    scan1 = recognize_board(frame, icon_store=icon_store, cobweb_cache=cobweb_cache)
    assert (2, 3) in scan1.unknown_coords
    assert (1, 6) in scan1.unknown_coords

    clicks: list[tuple[int, int]] = []

    def _click(r: int, c: int) -> None:
        clicks.append((r, c))

    # 1) 假设 (2,3) 恰好处于 last_selected 状态：必须先点一个空格取消选中，再单点一次 (2,3) 防双击！
    detail_ocr_map = {
        (2, 3): [
            OcrLine("神秘海螺(等级3)", 0.99, (10, 12, 220, 44)),
            OcrLine("点击以生成新棋子。", 0.99, (10, 66, 260, 96)),
        ],
        (1, 6): [
            OcrLine("海藻汁(等级6)", 0.99, (10, 12, 210, 44)),
            OcrLine("合成相同棋子，解除蜘蛛网。", 0.99, (10, 66, 300, 96)),
        ],
    }

    learned_piece = learn_unknown_cell_once(
        frame,
        scan1.cells,
        (2, 3),
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        last_selected=(2, 3),
        click_cell_fn=_click,
        capture_frame_fn=lambda: frame,
        ocr_roi_fn=lambda _i, _r, n="": (
            detail_ocr_map[(2, 3)] if n == "homeland_detail_bar" else []
        ),
    )
    assert len(clicks) == 2
    assert scan1.cells[clicks[0]].kind == "EMPTY"  # 先点空格取消选中
    assert clicks[1] == (2, 3)  # 再单点目标格恰好一次
    assert learned_piece.cell.kind == "PRODUCER"
    assert (learned_piece.cell.name, learned_piece.cell.level) == ("神秘海螺", 3)
    assert learned_piece.persisted_icon_path is not None
    assert learned_piece.persisted_icon_path.resolve().is_relative_to(override_dir.resolve())
    assert learned_piece.last_selected == (2, 3)

    # 2) 未知网状格 (1,6) 单点一次落盘至 SQLite 坐标缓存（不写入普通图形模板库）
    clicks.clear()
    learned_web = learn_unknown_cell_once(
        frame,
        scan1.cells,
        (1, 6),
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        last_selected=learned_piece.last_selected,
        click_cell_fn=_click,
        capture_frame_fn=lambda: frame,
        ocr_roi_fn=lambda _i, _r, n="": (
            detail_ocr_map[(1, 6)] if n == "homeland_detail_bar" else []
        ),
    )
    assert clicks == [(1, 6)]
    assert learned_web.cell.kind == "COBWEB"
    assert (learned_web.cell.name, learned_web.cell.level) == ("海藻汁", 6)
    assert learned_web.persisted_cobweb is True
    assert db.get_homeland_cobweb_cache(acc_id) == {(1, 6): ("海藻汁", 6)}

    # 3) 重建全新实例模拟后续帧/重启进程：零点击直接命中（新图标命中热覆盖层，网状格命中 SQLite 缓存）
    reloaded_icons = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=override_dir,
    )
    reloaded_webs = HomelandCobwebCache(store=db, account_id=acc_id)
    scan2 = recognize_board(frame, icon_store=reloaded_icons, cobweb_cache=reloaded_webs)
    assert scan2.unknown_coords == []
    assert (scan2.cells[(2, 3)].name, scan2.cells[(2, 3)].level) == ("神秘海螺", 3)
    assert scan2.cells[(2, 3)].kind == "PRODUCER"
    assert (scan2.cells[(1, 6)].name, scan2.cells[(1, 6)].level) == ("海藻汁", 6)
    assert scan2.cells[(1, 6)].kind == "COBWEB"


def _assert_rect_redacted(img: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = rect
    patch = img[y1:y2, x1:x2]
    expected = np.array(DEFAULT_REDACTION_COLOR_BGR, dtype=np.uint8)
    assert bool(np.all(patch == expected)), f"区域 {rect} 未执行不可逆脱敏打码"


def test_real_opencv_sanitized_live_fixture_replay_or_ci_synthetic_parity(
    tmp_path: Path,
) -> None:
    """基于真实 OpenCV 的脱敏实机夹具全量离线回放（本地 24 帧实机，CI 自动切合成帧，双环境 0 skipped）。"""
    icon_store = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=tmp_path / "overrides",
    )
    fixture_dir = resolve_homeland_live_fixture_dir()

    if fixture_dir is not None:
        frames, meta = load_homeland_live_fixtures()
        assert len(frames) == EXPECTED_LIVE_FRAME_COUNT
        assert meta["fixtureName"] == "homeland_workshop_live"

        # 1. 脱敏红线核验：主界面帧完整脱敏；工坊帧仅打码标题栏与钻石区，严禁误抹工坊体力与家园币
        for entry in meta["frames"]:
            fid = str(entry["frameId"])
            img = frames[fid]
            for rect_vals in entry["redactedRects"]:
                _assert_rect_redacted(img, tuple(int(v) for v in rect_vals))  # type: ignore[arg-type]
            if entry["redactionProfile"] == "workshop":
                stam_patch = img[108:148, 118:228]
                coin_patch = img[108:148, 285:395]
                mask = np.array(DEFAULT_REDACTION_COLOR_BGR, dtype=np.uint8)
                assert not bool(np.all(stam_patch == mask)), f"{fid} 误抹工坊体力区"
                assert not bool(np.all(coin_patch == mask)), f"{fid} 误抹家园币区"

        webs = HomelandCobwebCache(initial=LIVE_PROBE_INITIAL_COBWEBS)

        # 2. 干净工坊帧 19：63 格五态全盘 0 未知、双锚点与体力/家园币精准读出
        snap_19 = inspect_workshop_frame(
            frames["workshop_clean_19"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_clean_19"),
            cobweb_cache=webs,
        )
        assert snap_19.in_workshop is True
        assert snap_19.stamina == 182
        assert snap_19.coins == 85
        assert snap_19.flying_coins_active is False
        assert snap_19.modal.is_open is False
        assert snap_19.board is not None
        assert len(snap_19.board.cells) == 63
        assert snap_19.board.unknown_coords == []
        assert sum(1 for c in snap_19.board.cells.values() if c.kind == "EMPTY") == 16
        assert sum(1 for c in snap_19.board.cells.values() if c.kind == "WOOD") == 10
        assert sum(1 for c in snap_19.board.cells.values() if c.kind == "COBWEB") == 12
        assert sum(1 for c in snap_19.board.cells.values() if c.kind == "PRODUCER") == 4
        assert snap_19.board.stats.graphic_hits == 25

        # 3. 帧间像素稳定复用（19 -> 25 详情选择帧：盘面棋子像素稳定，稳定复用命中率高）
        snap_25 = inspect_workshop_frame(
            frames["workshop_select_lv5_water"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_select_lv5_water"),
            cobweb_cache=webs,
            prev_board=snap_19.board.cells,
        )
        assert snap_25.board is not None
        assert snap_25.board.stats.stable_reuses >= 20
        detail_25 = read_detail_bar(
            frames["workshop_select_lv5_water"],
            ocr_roi_fn=make_transcript_ocr_fn("workshop_select_lv5_water"),
        )
        assert (detail_25.name, detail_25.level, detail_25.has_sell_button) == ("海藻水", 5, True)

        detail_28 = read_detail_bar(
            frames["workshop_select_lv5_filter"],
            ocr_roi_fn=make_transcript_ocr_fn("workshop_select_lv5_filter"),
        )
        assert (detail_28.name, detail_28.level, detail_28.has_sell_button) == ("海水过滤器", 5, False)
        assert "使用完后消失" in detail_28.description

        # 4. v2 初始帧与交单补位后帧：前 3 条可见工坊订单 6/6 全部零点击四变体滑窗命中
        snap_start = inspect_workshop_frame(
            frames["workshop_v2_start"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_v2_start"),
            cobweb_cache=webs,
        )
        assert snap_start.stamina == 52
        assert snap_start.coins == 167
        assert len(snap_start.orders) == 3
        assert all(len(o.unmatched_slots) == 0 for o in snap_start.orders)
        assert {(it.name, it.level, it.checked) for it in snap_start.orders[0].items} == {
            ("隔热棉", 4, True),
            ("海藻酒", 7, False),
        }
        assert {(it.name, it.level, it.checked) for it in snap_start.orders[1].items} == {
            ("衣服", 5, True),
            ("鱼油胶囊", 7, False),
        }
        assert {(it.name, it.level, it.checked) for it in snap_start.orders[2].items} == {
            ("烤鱼", 6, False),
            ("烤鱼丸", 5, True),
        }

        snap_done2 = inspect_workshop_frame(
            frames["workshop_v2_order_done_2"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_v2_order_done_2"),
            cobweb_cache=webs,
        )
        assert snap_done2.coins == 191
        assert snap_done2.flying_coins_active is True
        assert all(len(o.unmatched_slots) == 0 for o in snap_done2.orders)
        assert {(it.name, it.level) for it in snap_done2.orders[2].items} == {
            ("净化水", 3),
            ("布匹", 3),
        }

        # 5. 就绪订单绿色「完成」按钮 + 飞币粒子干扰校验（order_done_1 飞币覆盖空格时不误判未知）
        snap_ready1 = inspect_workshop_frame(
            frames["workshop_v2_order_ready_1"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_v2_order_ready_1"),
            cobweb_cache=webs,
        )
        assert snap_ready1.ready_order_button is not None
        assert snap_ready1.flying_coins_active is False
        assert snap_ready1.board is not None

        snap_done1 = inspect_workshop_frame(
            frames["workshop_v2_order_done_1"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_v2_order_done_1"),
            cobweb_cache=webs,
            prev_board=snap_ready1.board.cells,
        )
        assert snap_done1.flying_coins_active is True
        assert snap_done1.coins == 187
        assert snap_done1.board is not None
        assert snap_done1.board.unknown_coords == []

        # 6. 体力耗尽与次级生成器耗尽消失校验（清洗后 碎布/救生衣/鱼饼/生鱼片/淡水 全部高分稳定命中，0 UNKNOWN）
        snap_zero = inspect_workshop_frame(
            frames["workshop_v2_stamina_zero"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_v2_stamina_zero"),
            cobweb_cache=webs,
        )
        assert snap_zero.stamina == 0
        assert snap_zero.coins == 191
        assert snap_zero.board is not None
        assert snap_zero.board.unknown_coords == []
        assert sum(1 for c in snap_zero.board.cells.values() if c.kind == "PRODUCER") == 3
        for rc, exp_name, exp_lv in (
            ((3, 5), "淡水", 2),
            ((4, 1), "鱼饼", 3),
            ((4, 6), "生鱼片", 2),
            ((5, 5), "救生衣", 6),
            ((5, 6), "碎布", 1),
        ):
            cell = snap_zero.board.cells[rc]
            assert (cell.name, cell.level) == (exp_name, exp_lv), f"{rc} 误识别为 {cell}"
            assert cell.match_score >= 0.90, f"{rc} {exp_name} 匹配分过低: {cell.match_score}"

        assert snap_start.board is not None
        assert snap_start.board.unknown_coords == []
        assert snap_ready1.board.unknown_coords == []

        # 7. 商店每日免费宝箱、购买体力免费 +100 vs 100 钻/3 元禁区与仓库 500 钻禁区
        snap_shop = inspect_workshop_frame(
            frames["workshop_modal_shop"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_modal_shop"),
        )
        assert snap_shop.modal.is_open is True
        assert snap_shop.modal.kind == "shop"
        assert snap_shop.modal.shop_free_chest is not None
        assert snap_shop.modal.shop_free_chest.available is True
        assert snap_shop.modal.shop_free_chest.limit_text == "日限购1/1"
        assert SHOP_PAID_DAILY_HAZARD_RECT in snap_shop.modal.paid_hazard_rects
        assert SHOP_PAID_HOT_HAZARD_RECT in snap_shop.modal.paid_hazard_rects

        snap_stam = inspect_workshop_frame(
            frames["workshop_modal_stamina"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_modal_stamina"),
        )
        assert snap_stam.modal.is_open is True
        assert snap_stam.modal.kind == "buy_stamina"
        assert snap_stam.modal.stamina_free_row is not None
        assert snap_stam.modal.stamina_free_row.available is True
        assert snap_stam.modal.stamina_free_row.amount == 100
        assert snap_stam.modal.stamina_free_row.diamond_paid_row_detected is True
        assert snap_stam.modal.stamina_free_row.cash_paid_row_detected is True
        assert STAMINA_PAID_DIAMOND_HAZARD_RECT in snap_stam.modal.paid_hazard_rects
        assert STAMINA_PAID_CASH_HAZARD_RECT in snap_stam.modal.paid_hazard_rects

        snap_wh = inspect_workshop_frame(
            frames["workshop_modal_warehouse"],
            icon_store=icon_store,
            ocr_roi_fn=make_transcript_ocr_fn("workshop_modal_warehouse"),
        )
        assert snap_wh.modal.is_open is True
        assert snap_wh.modal.kind == "warehouse"
        assert WAREHOUSE_EXPAND_HAZARD_RECT in snap_wh.modal.paid_hazard_rects
        return

    # CI 无本地实机夹具目录时，以同构合成帧验证飞币粒子抗干扰、清洗后高频种子模板高分命中与脱敏坐标契约（0 skipped）
    base_frame = build_synthetic_workshop_frame(
        icon_store,
        pieces={
            (2, 2): ("鱼", 1, "board_clean"),
            (3, 5): ("淡水", 2, "board_clean"),
            (4, 1): ("鱼饼", 3, "board_clean"),
            (4, 4): ("海水过滤器", 5, "board_clean"),
            (4, 6): ("生鱼片", 2, "board_clean"),
            (5, 5): ("救生衣", 6, "board_clean"),
            (5, 6): ("碎布", 1, "board_clean"),
        },
        producer_cells={(4, 4)},
        wood_cells={(8, 0)},
    )
    _assert_rect_redacted(base_frame, (0, 0, 894, 88))
    _assert_rect_redacted(base_frame, (390, 100, 540, 155))
    r1 = recognize_board(base_frame, icon_store=icon_store)
    assert r1.flying_coins_active is False
    assert r1.unknown_coords == []
    for rc, exp_name, exp_lv in (
        ((3, 5), "淡水", 2),
        ((4, 1), "鱼饼", 3),
        ((4, 6), "生鱼片", 2),
        ((5, 5), "救生衣", 6),
        ((5, 6), "碎布", 1),
    ):
        assert (r1.cells[rc].name, r1.cells[rc].level) == (exp_name, exp_lv)
        assert r1.cells[rc].match_score >= 0.95

    flying_frame = build_synthetic_workshop_frame(
        icon_store,
        pieces={(2, 2): ("鱼", 1, "board_clean"), (4, 4): ("海水过滤器", 5, "board_clean")},
        producer_cells={(4, 4)},
        wood_cells={(8, 0)},
        flying_coins=True,
    )
    r2 = recognize_board(flying_frame, icon_store=icon_store, prev_board=r1.cells)
    assert r2.flying_coins_active is True
    assert r2.unknown_coords == []


def test_classify_piece_kind_uses_authoritative_chains_catalog_for_all_five_systems() -> None:
    """五体系全部 28 项生成器（含木工、珊瑚、鱼钩）无闪电冷却态均须归类 PRODUCER，且普通成品珊瑚手串不被误判。"""
    from backend.engine.modules.island._homeland_chains import get_default_homeland_chains
    from backend.engine.modules.island._homeland_vision import _classify_piece_kind

    catalog = get_default_homeland_chains()
    assert len(catalog.producer_names) >= 28

    for producer_name in (
        "扳手",
        "工具箱",
        "电钻",
        "木工台",
        "锯子",
        "锤子",
        "珊瑚礁",
        "贝壳",
        "珠宝盒",
        "珍珠贝",
        "鱼钩",
        "海水过滤器",
    ):
        assert _classify_piece_kind(producer_name, has_lightning=False) == "PRODUCER", (
            f"生成器 {producer_name!r} 无闪电冷却时不得被误归类为 NORMAL"
        )

    # 防御子串碰撞：普通成品「珊瑚手串」虽含「珊瑚」二字，无闪电时必须保持 NORMAL
    assert _classify_piece_kind("珊瑚手串", has_lightning=False) == "NORMAL"
    assert _classify_piece_kind("1级体力瓶", has_lightning=False) == "CONSUMABLE"
    assert _classify_piece_kind("5级家园币", has_lightning=False) == "CONSUMABLE"
    # 实机家园币别名（一枚家园币 Lv1 / 大量家园币 Lv3）须精确映射至 coin 合成链并归类 CONSUMABLE
    for coin_alias, exp_lv in (("一枚家园币", 1), ("大量家园币", 3)):
        hit = catalog.lookup_item(coin_alias)
        assert hit is not None
        assert (hit.chain_id, hit.level) == ("coin", exp_lv)
        assert _classify_piece_kind(coin_alias, has_lightning=False) == "CONSUMABLE"


def test_learn_unknown_overwrites_stale_seed_and_rematches_identical_cells_immediately(
    tmp_path: Path,
) -> None:
    """当只读种子模板失真未命中时，单点学习必须热覆盖写入 override_dir 并立刻重匹配盘面其余同款未知格。"""
    override_dir = tmp_path / "vision-overrides" / "homeland_items"
    icon_store = HomelandIconStore(
        seed_dir=DEFAULT_HOMELAND_SEED_DIR,
        override_dir=override_dir,
    )
    # 构造 4 个同款库外外观、但详情栏实为既有种子名「碎布(等级1)」的未知棋子
    frame = build_synthetic_workshop_frame(
        icon_store,
        pieces={
            (1, 1): ("__stale_rag_visual__", 1, "board_clean"),
            (1, 2): ("__stale_rag_visual__", 1, "board_clean"),
            (2, 1): ("__stale_rag_visual__", 1, "board_clean"),
            (2, 2): ("__stale_rag_visual__", 1, "board_clean"),
        },
    )
    board_res = recognize_board(frame, icon_store=icon_store)
    assert set(board_res.unknown_coords) == {(1, 1), (1, 2), (2, 1), (2, 2)}

    learned = learn_unknown_cell_once(
        frame,
        board_res.cells,
        (1, 1),
        icon_store=icon_store,
        cobweb_cache=None,
        last_selected=None,
        click_cell_fn=lambda _r, _c: None,
        capture_frame_fn=lambda: frame,
        ocr_roi_fn=lambda _i, _r, n="": (
            [OcrLine("碎布(等级1)", 0.99, (10, 12, 180, 44))]
            if n == "homeland_detail_bar"
            else []
        ),
    )
    assert learned.persisted_icon_path is not None
    assert learned.persisted_icon_path.resolve().is_relative_to(override_dir.resolve())
    assert icon_store.source_of("碎布", 1, "board_clean") == "override"

    rematched = rematch_unknown_board_cells(frame, board_res, icon_store=icon_store)
    assert set(rematched) == {(1, 2), (2, 1), (2, 2)}
    assert board_res.unknown_coords == []
    for rc in ((1, 1), (1, 2), (2, 1), (2, 2)):
        assert (board_res.cells[rc].name, board_res.cells[rc].level) == ("碎布", 1)


def test_ci_fallback_path_runs_with_zero_skips_when_live_fixtures_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tests.test_homeland_vision_replay.resolve_homeland_live_fixture_dir",
        lambda: None,
    )
    test_real_opencv_sanitized_live_fixture_replay_or_ci_synthetic_parity(tmp_path)






