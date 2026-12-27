"""家园工坊五大体系合成链字典与目标导向批量合成求解器行为单测（#217）。"""

from __future__ import annotations

import copy
import json

import pytest

from backend.engine.modules.island._homeland_chains import (
    DEFAULT_HOMELAND_CHAINS_PATH,
    HomelandChainsAssetError,
    get_default_homeland_chains,
    load_homeland_chains,
    validate_homeland_chains_asset,
)
from backend.engine.modules.island._homeland_solver import (
    DEFAULT_BURST_EMPTY_RESERVE,
    BoardCell,
    OrderItem,
    WorkshopBoardState,
    WorkshopOrder,
    WorkshopSolverConfig,
    compute_burst_empty_budget,
    estimate_lv1_deficit,
    plan_burst_tap,
    plan_consumable_use,
    plan_disjoint_merge_wave,
    plan_next_action,
)


def _board(*cells: BoardCell, empty_count: int = 0) -> dict[tuple[int, int], BoardCell]:
    grid: dict[tuple[int, int], BoardCell] = {
        (cell.row, cell.col): cell for cell in cells
    }
    added = 0
    for r in range(9):
        for c in range(7):
            if added >= empty_count:
                break
            if (r, c) not in grid:
                grid[(r, c)] = BoardCell(r, c, "EMPTY")
                added += 1
        if added >= empty_count:
            break
    return grid


class TestHomelandChainsCatalog:
    def test_default_asset_covers_all_five_systems_and_consumables(self) -> None:
        catalog = load_homeland_chains()
        assert catalog is get_default_homeland_chains()

        # 五大工坊体系齐全：捕鱼、打捞与净水、缝纫、木工与家具、珊瑚与珠宝
        assert set(catalog.systems.keys()) == {
            "fishing",
            "salvage",
            "sewing",
            "woodworking",
            "coral",
        }

        expected_chains = {
            "fish_main": ("fishing", False, 5, 11),
            "fish_sub": ("fishing", True, 5, 7),
            "filter": ("salvage", False, 5, 5),
            "water": ("salvage", False, 3, 10),
            "cloth_main": ("sewing", False, 5, 10),
            "paper_sub": ("sewing", True, 5, 7),
            "wood_main": ("woodworking", False, 5, 10),
            "toy_sub": ("woodworking", True, 5, 8),
            "coral_main": ("coral", False, 5, 10),
            "stamina_bottle": ("consumable", False, 5, 5),
            "coin": ("consumable", False, 5, 5),
        }
        for chain_id, (
            system,
            is_byproduct,
            safety_cap,
            length,
        ) in expected_chains.items():
            chain = catalog.get_chain(chain_id)
            assert chain is not None, f"missing chain {chain_id}"
            assert chain.system == system
            assert chain.is_byproduct is is_byproduct
            assert chain.safety_cap_level == safety_cap
            assert len(chain.items) == length

        # 核验代表性跨体系棋子查询与升级结果
        assert catalog.lookup_item("衣服") is not None
        assert catalog.lookup_item("衣服").chain_id == "cloth_main"
        assert catalog.lookup_item("衣服").level == 5
        assert catalog.next_item("衣服") == ("救生衣", 6)
        assert catalog.next_item("仰望星空") is None
        assert catalog.is_max_level("仰望星空") is True
        assert catalog.is_max_level("衣服") is False

        # 核验繁体 / 别名归一
        paper_alias = catalog.lookup_item("紙袋")
        assert paper_alias is not None
        assert (
            paper_alias.chain_id,
            paper_alias.level,
            paper_alias.canonical_name,
        ) == (
            "paper_sub",
            3,
            "纸袋",
        )
        pants_alias = catalog.lookup_item("长裤")
        assert pants_alias is not None
        assert (pants_alias.chain_id, pants_alias.level) == ("cloth_main", 10)

        # 核验木工家具 + 副产玩具、珊瑚珠宝以及消耗品 1-5 级
        assert catalog.lookup_item("螺丝").chain_id == "wood_main"
        assert catalog.lookup_item("吊灯").level == 4
        assert catalog.lookup_item("躺椅").level == 7
        assert catalog.lookup_item("胶水").chain_id == "toy_sub"
        assert catalog.lookup_item("小海螺").chain_id == "coral_main"
        assert catalog.lookup_item("1级体力瓶").level == 1
        assert catalog.lookup_item("5级体力瓶").level == 5
        assert catalog.lookup_item("少量家园币").level == 2
        assert catalog.lookup_item("一叠家园币").level == 4
        assert catalog.lookup_item("5级家园币").level == 5

    def test_producer_mappings_and_consumable_seawater_filter_metadata(self) -> None:
        catalog = get_default_homeland_chains()

        assert catalog.producer_matches_chain("咸鱼风干机", "fish_main") is True
        assert catalog.producer_matches_chain("咸鱼风干机", "fish_sub") is True
        assert catalog.producer_matches_chain("简易打捞网", "filter") is True
        assert catalog.producer_matches_chain("海水过滤器", "water") is True
        assert catalog.producer_matches_chain("线团", "cloth_main") is True
        assert catalog.producer_matches_chain("线团", "paper_sub") is True
        assert catalog.producer_matches_chain("扳手", "wood_main") is True
        assert catalog.producer_matches_chain("工具箱", "toy_sub") is True
        assert catalog.producer_matches_chain("珊瑚礁", "coral_main") is True

        # 消耗型 5 级海水过滤器次级生成器元数据与保守连点上限
        sec = catalog.secondary_producer_for_chain("water")
        assert sec is not None
        assert sec.chain_id == "filter"
        assert sec.item_name == "海水过滤器"
        assert sec.level == 5
        assert sec.max_on_board == 1
        assert sec.conservative_max_burst == 10
        assert catalog.is_consumable_producer_name("海水过滤器") is True
        assert catalog.is_consumable_producer_name("咸鱼风干机") is False
        assert catalog.max_burst_for_producer("海水过滤器", "water") == 10
        assert catalog.max_burst_for_producer("咸鱼风干机", "fish_main") == 18

    def test_validate_asset_rejects_duplicate_items_and_broken_secondary_ref(
        self,
    ) -> None:
        raw = json.loads(DEFAULT_HOMELAND_CHAINS_PATH.read_text(encoding="utf-8"))

        dup = copy.deepcopy(raw)
        dup["chains"]["fish_sub"]["items"][0] = "鱼"
        with pytest.raises(HomelandChainsAssetError, match="重复"):
            validate_homeland_chains_asset(dup)

        broken_sec = copy.deepcopy(raw)
        broken_sec["chains"]["water"]["requiresSecondaryProducer"]["chainId"] = (
            "nonexistent"
        )
        with pytest.raises(HomelandChainsAssetError, match="次级生成器"):
            validate_homeland_chains_asset(broken_sec)

        bad_version = copy.deepcopy(raw)
        bad_version["schemaVersion"] = 999
        with pytest.raises(HomelandChainsAssetError, match="schemaVersion"):
            validate_homeland_chains_asset(bad_version)


class TestEstimateLv1Deficit:
    def test_exact_piece_present_returns_zero_and_lower_pieces_subtract_units(
        self,
    ) -> None:
        # 衣服(Lv5) = 16 个 1 级碎布
        assert estimate_lv1_deficit("衣服", 5, _board()) == 16

        # 盘面已有 1 件 衣服(Lv5) -> 缺口为 0
        board_done = _board(BoardCell(0, 0, "NORMAL", "衣服", 5))
        assert estimate_lv1_deficit("衣服", 5, board_done) == 0

        # 盘面有 1 隔热棉(Lv4=8) + 1 布匹(Lv3=4) + 1 碎布(Lv1=1) -> 缺口 16 - 13 = 3
        board_partial = _board(
            BoardCell(0, 0, "NORMAL", "隔热棉", 4),
            BoardCell(0, 1, "NORMAL", "布匹", 3),
            BoardCell(0, 2, "NORMAL", "碎布", 1),
            # 更高阶救生衣(Lv6) 不可拆解，不计入材料
            BoardCell(0, 3, "NORMAL", "救生衣", 6),
        )
        assert estimate_lv1_deficit("衣服", 5, board_partial) == 3

    def test_excludes_green_checked_pieces_and_counts_target_minus_one_cobweb(
        self,
    ) -> None:
        # 衣服(Lv5) 需要 16；已有 1 件打绿勾的隔热棉(Lv4) 受保护不可拆解，不计入；
        # 网状格里恰好有 1 件隔热棉(Lv4) 可折半工作量（贡献 8）-> 剩余缺口 8
        board = _board(
            BoardCell(0, 0, "NORMAL", "隔热棉", 4, has_check=True),
            BoardCell(1, 0, "COBWEB", "隔热棉", 4),
        )
        assert estimate_lv1_deficit("衣服", 5, board) == 8

        # 盘面已存在满级 5 级海水过滤器生成器 -> 缺口为 0
        board_with_filter = _board(
            BoardCell(2, 2, "PRODUCER", "海水过滤器", 5, has_lightning=True),
        )
        assert estimate_lv1_deficit("海水过滤器", 5, board_with_filter) == 0


class TestPlanDisjointMergeWave:
    def test_regression_two_lv5_clothes_never_merge_into_unneeded_lv6_life_jacket(
        self,
    ) -> None:
        """显式回归：两件 5 级衣服绝不合出无需求的 6 级救生衣（涵盖订单需求、无需求宽裕盘面及紧缩盘面）。"""
        cfg = WorkshopSolverConfig(auto_compose=True)

        # 场景 A：订单要 5 级衣服（一件带绿勾、一件不带），无 6 级以上需求
        state_with_order = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "衣服", 5, has_check=True),
                BoardCell(0, 1, "NORMAL", "衣服", 5, has_check=False),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("衣服", 5, checked=False),)
                ),
            ),
        )
        assert plan_disjoint_merge_wave(state_with_order, cfg) == ()

        # 场景 B：无任何缝纫订单，盘面宽裕（10 空位）
        state_no_order_spacious = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "衣服", 5),
                BoardCell(0, 1, "NORMAL", "衣服", 5),
                empty_count=10,
            ),
            orders=(),
        )
        assert plan_disjoint_merge_wave(state_no_order_spacious, cfg) == ()

        # 场景 C：无任何缝纫订单，即使盘面紧张（空位 <= 4），主产安全封顶 5 级也绝不合出 6 级救生衣
        state_no_order_tight = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "衣服", 5),
                BoardCell(0, 1, "NORMAL", "衣服", 5),
                empty_count=3,
            ),
            orders=(),
        )
        assert plan_disjoint_merge_wave(state_no_order_tight, cfg) == ()

    def test_protects_green_checked_finished_piece_even_when_higher_order_exists(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig(auto_compose=True)
        orders = (
            WorkshopOrder(tray_index=0, items=(OrderItem("衣服", 5, checked=True),)),
            WorkshopOrder(tray_index=1, items=(OrderItem("救生衣", 6, checked=False),)),
        )

        # 只有 2 件 5 级衣服（其中 1 件已被订单 0 锁定）-> 绝不拆散订单 0 成品
        state_two = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "衣服", 5, has_check=True),
                BoardCell(0, 1, "NORMAL", "衣服", 5, has_check=False),
                empty_count=10,
            ),
            orders=orders,
        )
        assert plan_disjoint_merge_wave(state_two, cfg) == ()

        # 有 3 件 5 级衣服（1 件绿勾留给订单 0，2 件未勾富余）-> 保留绿勾件，仅合并 2 件富余出救生衣(Lv6)
        state_three = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "衣服", 5, has_check=True),
                BoardCell(0, 1, "NORMAL", "衣服", 5, has_check=False),
                BoardCell(0, 2, "NORMAL", "衣服", 5, has_check=False),
                empty_count=10,
            ),
            orders=orders,
        )
        wave = plan_disjoint_merge_wave(state_three, cfg)
        assert len(wave) == 1
        assert wave[0].src == (0, 1)
        assert wave[0].dst == (0, 2)
        assert (wave[0].result_name, wave[0].result_level) == ("救生衣", 6)

    def test_offscreen_green_checks_on_all_copies_only_reserve_one_and_merge_surplus(
        self,
    ) -> None:
        """实机回归：屏幕外隐藏订单令盘面全部 4 件鱼丸(Lv4)都打绿勾时，仅保底留 1 件，放行富余合成烤鱼丸(Lv5)。"""
        cfg = WorkshopSolverConfig(auto_compose=True)
        orders = (
            WorkshopOrder(
                tray_index=0,
                items=(OrderItem("烤鱼丸", 5, checked=False),),
                reward=10,
                has_bonus_reward=True,
            ),
        )
        # 4 件全部带绿勾的鱼丸(Lv4)，但当前可见订单要烤鱼丸(Lv5)而非鱼丸(Lv4)
        cells = _board(
            BoardCell(1, 0, "NORMAL", "鱼丸", 4, has_check=True),
            BoardCell(1, 1, "NORMAL", "鱼丸", 4, has_check=True),
            BoardCell(2, 0, "NORMAL", "鱼丸", 4, has_check=True),
            BoardCell(2, 1, "NORMAL", "鱼丸", 4, has_check=True),
            empty_count=8,
        )
        # 保留 1 件后仍有 3 件富余（3*8=24 >= 16）-> 烤鱼丸(Lv5)净缺口为 0，绝不再盲目消耗体力产出
        assert estimate_lv1_deficit("烤鱼丸", 5, cells) == 0
        wave = plan_disjoint_merge_wave(
            WorkshopBoardState(cells=cells, orders=orders, stamina=50), cfg
        )
        assert len(wave) == 1
        assert (wave[0].result_name, wave[0].result_level) == ("烤鱼丸", 5)
        # 必须至少保留最后 1 件绿勾鱼丸不被拆散
        assert (2, 1) not in (wave[0].src, wave[0].dst)

    def test_ignores_fourth_offscreen_order_and_never_merges_above_target_level(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig(auto_compose=True)
        # 前 3 条可见订单只要求布匹(Lv3)；第 4 条（tray_index=3）不可见订单才要救生衣(Lv6)
        state = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "布匹", 3),
                BoardCell(0, 1, "NORMAL", "布匹", 3),
                BoardCell(1, 0, "NORMAL", "衣服", 5),
                BoardCell(1, 1, "NORMAL", "衣服", 5),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("布匹", 3, checked=False),)
                ),
                WorkshopOrder(
                    tray_index=1, items=(OrderItem("鱼丸", 4, checked=False),)
                ),
                WorkshopOrder(
                    tray_index=2, items=(OrderItem("淡水", 2, checked=False),)
                ),
                WorkshopOrder(
                    tray_index=3, items=(OrderItem("救生衣", 6, checked=False),)
                ),
            ),
        )
        # 布匹已达 Lv3 且不可超过目标等级；第 4 条订单不可见 -> 衣服也不得合出 6 级
        assert plan_disjoint_merge_wave(state, cfg) == ()

    def test_byproduct_and_non_target_per_level_keep_under_three_policy(self) -> None:
        cfg = WorkshopSolverConfig(auto_compose=True)

        # 1. 每级独立保留 < 3 个（<= 2 个）：即使整条链总数 > 2，只要每个等级 <= 2 且空位宽裕 -> 原样保留不合
        state_keep = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "鱼皮", 1),
                BoardCell(0, 1, "NORMAL", "鱼皮", 1),
                BoardCell(0, 2, "NORMAL", "鱼露", 2),
                BoardCell(0, 3, "NORMAL", "鱼露", 2),
                BoardCell(1, 0, "NORMAL", "粗纸", 1),
                BoardCell(1, 1, "NORMAL", "粗纸", 1),
                BoardCell(1, 2, "NORMAL", "卷纸", 2),
                BoardCell(1, 3, "NORMAL", "卷纸", 2),
                BoardCell(1, 4, "NORMAL", "纸袋", 3),
                BoardCell(1, 5, "NORMAL", "纸袋", 3),
                BoardCell(2, 0, "NORMAL", "海水混合物", 1),
                BoardCell(2, 1, "NORMAL", "海水混合物", 1),
                BoardCell(3, 0, "NORMAL", "鱼", 1),
                BoardCell(3, 1, "NORMAL", "鱼", 1),
                empty_count=8,
            ),
            orders=(),
        )
        assert plan_disjoint_merge_wave(state_keep, cfg) == ()

        # 2. 实机回归：5 个 3 级纸袋（不再被 safetyCapLevel=3 截断）-> 单波合 2 对出礼品盒(Lv4)，留 1 个纸袋 (< 3)
        state_five_paper_bags = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "纸袋", 3),
                BoardCell(0, 1, "NORMAL", "纸袋", 3),
                BoardCell(0, 2, "NORMAL", "纸袋", 3),
                BoardCell(0, 3, "NORMAL", "纸袋", 3),
                BoardCell(0, 4, "NORMAL", "纸袋", 3),
                empty_count=12,
            ),
            orders=(),
        )
        wave_five = plan_disjoint_merge_wave(state_five_paper_bags, cfg)
        assert len(wave_five) == 2
        assert all(
            (s.item_name, s.level, s.result_name, s.result_level)
            == ("纸袋", 3, "礼品盒", 4)
            for s in wave_five
        )

        # 3. 沿副产整条合成链一路向上合并至满级：3个->合1对剩1个，4个->合1对剩2个，满级扑克牌(Lv7)不再合
        state_chain_cascade = WorkshopBoardState(
            cells=_board(
                # Lv4 礼品盒 3 个 -> 合 1 对出 Lv5 风筝（剩 1 个）
                BoardCell(0, 0, "NORMAL", "礼品盒", 4),
                BoardCell(0, 1, "NORMAL", "礼品盒", 4),
                BoardCell(0, 2, "NORMAL", "礼品盒", 4),
                # Lv5 风筝 4 个 -> 合 1 对出 Lv6 报纸（剩 2 个）
                BoardCell(1, 0, "NORMAL", "风筝", 5),
                BoardCell(1, 1, "NORMAL", "风筝", 5),
                BoardCell(1, 2, "NORMAL", "风筝", 5),
                BoardCell(1, 3, "NORMAL", "风筝", 5),
                # Lv6 报纸 3 个 -> 合 1 对出 Lv7 扑克牌（剩 1 个）
                BoardCell(2, 0, "NORMAL", "报纸", 6),
                BoardCell(2, 1, "NORMAL", "报纸", 6),
                BoardCell(2, 2, "NORMAL", "报纸", 6),
                # Lv7 扑克牌 3 个（满级）-> 不合并
                BoardCell(3, 0, "NORMAL", "扑克牌", 7),
                BoardCell(3, 1, "NORMAL", "扑克牌", 7),
                BoardCell(3, 2, "NORMAL", "扑克牌", 7),
                empty_count=10,
            ),
            orders=(),
        )
        wave_cascade = plan_disjoint_merge_wave(state_chain_cascade, cfg)
        assert [(s.item_name, s.result_name, s.result_level) for s in wave_cascade] == [
            ("礼品盒", "风筝", 5),
            ("风筝", "报纸", 6),
            ("报纸", "扑克牌", 7),
        ]

        # 4. 相对副产场景：正在做副产订单（风筝 Lv5）时，顺带产出的主产链（衣服 Lv5 / 救生衣 Lv6）同样每级留 < 3 个
        state_main_as_byproduct = WorkshopBoardState(
            cells=_board(
                # 3 件 5 级衣服 -> 合 1 对出 6 级救生衣（留 1 件）
                BoardCell(0, 0, "NORMAL", "衣服", 5),
                BoardCell(0, 1, "NORMAL", "衣服", 5),
                BoardCell(0, 2, "NORMAL", "衣服", 5),
                # 2 件 4 级隔热棉 -> 保留不合
                BoardCell(1, 0, "NORMAL", "隔热棉", 4),
                BoardCell(1, 1, "NORMAL", "隔热棉", 4),
                # 4 件 6 级救生衣 -> 合 1 对出 7 级渔夫帽（留 2 件）
                BoardCell(2, 0, "NORMAL", "救生衣", 6),
                BoardCell(2, 1, "NORMAL", "救生衣", 6),
                BoardCell(2, 2, "NORMAL", "救生衣", 6),
                BoardCell(2, 3, "NORMAL", "救生衣", 6),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("风筝", 5, checked=False),)
                ),
            ),
        )
        wave_main_overflow = plan_disjoint_merge_wave(state_main_as_byproduct, cfg)
        assert [
            (s.item_name, s.result_name, s.result_level) for s in wave_main_overflow
        ] == [
            ("衣服", "救生衣", 6),
            ("救生衣", "渔夫帽", 7),
        ]

        # 5. 目标链上高于目标等级的溢出件（如订单要纸袋 Lv3，盘面有 3 个礼品盒 Lv4）同样按每级 < 3 归并
        state_above_target_overflow = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "粗纸", 1),
                BoardCell(0, 1, "NORMAL", "粗纸", 1),
                BoardCell(1, 0, "NORMAL", "礼品盒", 4),
                BoardCell(1, 1, "NORMAL", "礼品盒", 4),
                BoardCell(1, 2, "NORMAL", "礼品盒", 4),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("纸袋", 3, checked=False),)
                ),
            ),
        )
        wave_above = plan_disjoint_merge_wave(state_above_target_overflow, cfg)
        assert [(s.item_name, s.result_name, s.result_level) for s in wave_above] == [
            ("粗纸", "卷纸", 2),
            ("礼品盒", "风筝", 5),
        ]

        # 6. 盘面空位 <= 4 格时，副产不再卡 3 级（鱼油 Lv3 可继续合为鱼胶 Lv4 腾格），达安全封顶（如净化水 Lv3 / 烤鱼丸 Lv5）仍保留不合
        state_tight_caps = WorkshopBoardState(
            cells=_board(
                # 允许归并（< 5 级）
                BoardCell(0, 0, "NORMAL", "鱼皮", 1),
                BoardCell(0, 1, "NORMAL", "鱼皮", 1),
                BoardCell(1, 0, "NORMAL", "鱼油", 3),
                BoardCell(1, 1, "NORMAL", "鱼油", 3),
                # 仅 2 件且已达安全封顶 -> 保留不合
                BoardCell(2, 0, "NORMAL", "净化水", 3),
                BoardCell(2, 1, "NORMAL", "净化水", 3),
                BoardCell(3, 0, "NORMAL", "烤鱼丸", 5),
                BoardCell(3, 1, "NORMAL", "烤鱼丸", 5),
                empty_count=4,
            ),
            orders=(),
        )
        wave_tight = plan_disjoint_merge_wave(state_tight_caps, cfg)
        assert [(s.item_name, s.result_name) for s in wave_tight] == [
            ("鱼皮", "鱼露"),
            ("鱼油", "鱼胶"),
        ]

    def test_max_one_lv5_seawater_filter_cap_even_within_single_wave(self) -> None:
        cfg = WorkshopSolverConfig(auto_compose=True)

        # 盘面 0 个 5 级海水过滤器，但有 4 个 4 级海水提取器 -> 单波也最多合出 1 个 5 级过滤器
        state_four_lv4 = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "海水提取器", 4),
                BoardCell(0, 1, "NORMAL", "海水提取器", 4),
                BoardCell(0, 2, "NORMAL", "海水提取器", 4),
                BoardCell(0, 3, "NORMAL", "海水提取器", 4),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("海藻水", 5, checked=False),)
                ),
            ),
        )
        wave = plan_disjoint_merge_wave(state_four_lv4, cfg)
        assert len(wave) == 1
        assert wave[0].result_name == "海水过滤器"
        assert wave[0].result_level == 5

        # 盘面已有 1 个 5 级海水过滤器 -> 水系次级生成器链除外，即使已有 3 个 4 级海水提取器也禁止合出第二个
        state_already_one = WorkshopBoardState(
            cells=_board(
                BoardCell(4, 4, "PRODUCER", "海水过滤器", 5, has_lightning=True),
                BoardCell(0, 0, "NORMAL", "海水提取器", 4),
                BoardCell(0, 1, "NORMAL", "海水提取器", 4),
                BoardCell(0, 2, "NORMAL", "海水提取器", 4),
                empty_count=3,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("海藻水", 5, checked=False),)
                ),
            ),
        )
        assert plan_disjoint_merge_wave(state_already_one, cfg) == ()

    def test_cobweb_unlock_priority_disjoint_coords_and_blacklist_exclusion(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig(auto_compose=True, use_coins=True, coin_level=5)

        state = WorkshopBoardState(
            cells=_board(
                # 可直接解锁网状格（布匹 Lv3），但 (0,0)->(2,0) 已在失败黑名单，需自动改用 (0,1)->(2,0)
                BoardCell(0, 0, "NORMAL", "布匹", 3),
                BoardCell(0, 1, "NORMAL", "布匹", 3),
                BoardCell(2, 0, "COBWEB", "布匹", 3),
                # 3 个 1 级鱼用于鱼丸(Lv4)目标，且 (1,0)-(1,1) 黑名单 -> 应配对 (1,0)-(1,2)
                BoardCell(1, 0, "NORMAL", "鱼", 1),
                BoardCell(1, 1, "NORMAL", "鱼", 1),
                BoardCell(1, 2, "NORMAL", "鱼", 1),
                # 2 个 4 级家园币可合到 5 级，2 个 5 级家园币绝不合并
                BoardCell(3, 0, "CONSUMABLE", "一叠家园币", 4),
                BoardCell(3, 1, "CONSUMABLE", "一叠家园币", 4),
                BoardCell(4, 0, "CONSUMABLE", "5级家园币", 5),
                BoardCell(4, 1, "CONSUMABLE", "5级家园币", 5),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("鱼丸", 4, checked=False),)
                ),
            ),
            failed_merges=frozenset({((0, 0), (2, 0)), ((1, 0), (1, 1))}),
        )
        wave = plan_disjoint_merge_wave(state, cfg)

        # 校验所有坐标严格互不重叠
        touched: list[tuple[int, int]] = []
        for step in wave:
            touched.append(step.src)
            touched.append(step.dst)
            assert (step.src, step.dst) not in state.failed_merges
        assert len(touched) == len(set(touched))

        # 首个动作必须是网状格解锁，且绕开黑名单对 (0,0)->(2,0)
        assert wave[0].unlocks_cobweb is True
        assert (wave[0].src, wave[0].dst) == ((0, 1), (2, 0))

        # 鱼系合并绕开黑名单对 (1,0)-(1,1)，配对 (1,0)-(1,2)
        fish_steps = [s for s in wave if s.item_name == "鱼"]
        assert len(fish_steps) == 1
        assert {fish_steps[0].src, fish_steps[0].dst} == {(1, 0), (1, 2)}

        # 4 级家园币合出 5 级家园币，5 级家园币不被合并
        coin_steps = [s for s in wave if "家园币" in s.item_name]
        assert len(coin_steps) == 1
        assert (coin_steps[0].level, coin_steps[0].result_level) == (4, 5)


class TestPlanBurstTap:
    def test_burst_count_bounded_by_deficit_empty_spendable_stamina_and_cap(
        self,
    ) -> None:
        # 目标 烤鱼(Lv6) 缺口 32，常规生成器单批上限 18
        base_cells = _board(
            BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
            empty_count=30,
        )
        order = (
            WorkshopOrder(tray_index=0, items=(OrderItem("烤鱼", 6, checked=False),)),
        )

        # 1. 受单批常规上限 18 约束
        act_cap = plan_burst_tap(
            WorkshopBoardState(cells=base_cells, orders=order, stamina=100),
            WorkshopSolverConfig(auto_compose=True, stamina_reserve=0),
        )
        assert act_cap is not None
        assert act_cap.taps == 18
        assert act_cap.producer_coord == (0, 0)
        assert act_cap.is_consumable_producer is False

        # 2. 受盘面空位数 5 约束（默认预留 2 个安全空位 -> 本批最多点 3 下；显式 reserve=0 可放开至 5 下）
        few_empty = _board(
            BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
            empty_count=5,
        )
        act_empty = plan_burst_tap(
            WorkshopBoardState(cells=few_empty, orders=order, stamina=100),
            WorkshopSolverConfig(auto_compose=True, stamina_reserve=0),
        )
        assert act_empty is not None
        assert act_empty.taps == 5 - DEFAULT_BURST_EMPTY_RESERVE == 3

        act_empty_no_reserve = plan_burst_tap(
            WorkshopBoardState(cells=few_empty, orders=order, stamina=100),
            WorkshopSolverConfig(
                auto_compose=True, stamina_reserve=0, burst_empty_reserve=0
            ),
        )
        assert act_empty_no_reserve is not None
        assert act_empty_no_reserve.taps == 5

        # 3. 受距离 staminaReserve 的可消耗体力余额约束（200 - 199 = 1）
        act_reserve_one = plan_burst_tap(
            WorkshopBoardState(cells=base_cells, orders=order, stamina=200),
            WorkshopSolverConfig(auto_compose=True, stamina_reserve=199),
        )
        assert act_reserve_one is not None
        assert act_reserve_one.taps == 1

        # 4. 体力已降至 staminaReserve -> 阻断耗体产出
        assert (
            plan_burst_tap(
                WorkshopBoardState(cells=base_cells, orders=order, stamina=50),
                WorkshopSolverConfig(auto_compose=True, stamina_reserve=50),
            )
            is None
        )

        # 5. 受目标 1 级缺口约束（鱼饼 Lv3 缺口 4，已有 1 个 鱼 Lv1 -> 缺口 3）
        small_deficit_cells = _board(
            BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
            BoardCell(0, 1, "NORMAL", "鱼", 1),
            empty_count=20,
        )
        act_def = plan_burst_tap(
            WorkshopBoardState(
                cells=small_deficit_cells,
                orders=(
                    WorkshopOrder(
                        tray_index=0, items=(OrderItem("鱼饼", 3, checked=False),)
                    ),
                ),
                stamina=100,
            ),
            WorkshopSolverConfig(auto_compose=True),
        )
        assert act_def is not None
        assert act_def.taps == 3

    def test_water_order_auto_rebuilds_lv5_filter_then_taps_consumable_filter_conservatively(
        self,
    ) -> None:
        order = (
            WorkshopOrder(tray_index=0, items=(OrderItem("海藻水", 5, checked=False),)),
        )
        cfg = WorkshopSolverConfig(auto_compose=True)

        # 无 5 级海水过滤器 -> 自动切换点击简易打捞网补造 1 个 5 级海水过滤器（缺口 16）
        state_no_filter = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "简易打捞网", 5, has_lightning=True),
                empty_count=25,
            ),
            orders=order,
            stamina=100,
        )
        act_build = plan_burst_tap(state_no_filter, cfg)
        assert act_build is not None
        assert act_build.producer_name == "简易打捞网"
        assert act_build.target_chain == "filter"
        assert act_build.target_item == "海水过滤器"
        assert act_build.target_level == 5
        assert act_build.taps == 16
        assert act_build.is_consumable_producer is False

        # 已有 5 级海水过滤器 -> 点击海水过滤器产水，且受消耗型次级生成器保守上限 10 约束
        state_with_filter = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "简易打捞网", 5, has_lightning=True),
                BoardCell(1, 0, "PRODUCER", "海水过滤器", 5, has_lightning=True),
                empty_count=25,
            ),
            orders=order,
            stamina=100,
        )
        act_water = plan_burst_tap(state_with_filter, cfg)
        assert act_water is not None
        assert act_water.producer_name == "海水过滤器"
        assert act_water.target_chain == "water"
        assert act_water.taps == 10
        assert act_water.is_consumable_producer is True

    def test_allows_spawning_for_byproduct_orders_ignores_offscreen_and_skips_cooldown_producers(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig(auto_compose=True)

        # 放开副产物订单主动产出：仅有副产物订单（鱼油胶囊 Lv7 / 纸袋 Lv3）时可主动点击对应生成器
        state_byproduct_fish = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                empty_count=15,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("鱼油胶囊", 7, checked=False),)
                ),
            ),
            stamina=100,
        )
        act_bp_fish = plan_burst_tap(state_byproduct_fish, cfg)
        assert act_bp_fish is not None
        assert act_bp_fish.producer_name == "咸鱼风干机"
        assert act_bp_fish.target_chain == "fish_sub"
        assert act_bp_fish.target_item == "鱼油胶囊"
        assert act_bp_fish.taps == 15 - DEFAULT_BURST_EMPTY_RESERVE

        state_byproduct_paper = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "线团", 5, has_lightning=True),
                empty_count=15,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("纸袋", 3, checked=False),)
                ),
            ),
            stamina=100,
        )
        act_bp_paper = plan_burst_tap(state_byproduct_paper, cfg)
        assert act_bp_paper is not None
        assert act_bp_paper.producer_name == "线团"
        assert act_bp_paper.target_chain == "paper_sub"
        assert act_bp_paper.target_item == "纸袋"
        assert act_bp_paper.taps == 4

        # 无订单但有副产网状格（纸袋 Lv3）且盘面有缝纫生成器 -> 允许为副产网状格产出
        state_byproduct_cobweb = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "线团", 5, has_lightning=True),
                BoardCell(2, 2, "COBWEB", "纸袋", 3),
                empty_count=10,
            ),
            orders=(),
            stamina=50,
        )
        act_bp_web = plan_burst_tap(state_byproduct_cobweb, cfg)
        assert act_bp_web is not None
        assert act_bp_web.producer_name == "线团"
        assert act_bp_web.target_chain == "paper_sub"
        assert act_bp_web.target_item == "纸袋"
        assert act_bp_web.taps == 4

        # 第 1 个生成器冷却中，自动切换到第 2 个未冷却的同系生成器，并优先按最小缺口选择订单目标
        state_multi = WorkshopBoardState(
            cells=_board(
                BoardCell(
                    0,
                    0,
                    "PRODUCER",
                    "咸鱼风干机",
                    5,
                    has_lightning=True,
                    on_cooldown=True,
                ),
                BoardCell(
                    0, 1, "PRODUCER", "鱼桶", 4, has_lightning=True, on_cooldown=False
                ),
                BoardCell(
                    1, 0, "PRODUCER", "线团", 5, has_lightning=True, on_cooldown=False
                ),
                empty_count=20,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("衣服", 5, checked=False),)
                ),  # 缺口 16
                WorkshopOrder(
                    tray_index=1, items=(OrderItem("鱼饼", 3, checked=False),)
                ),  # 缺口 4
                WorkshopOrder(
                    tray_index=2, items=(OrderItem("生鱼片", 2, checked=True),)
                ),  # 已满足
                WorkshopOrder(
                    tray_index=3, items=(OrderItem("碎布", 1, checked=False),)
                ),  # 第4条不可见
            ),
            stamina=100,
        )
        act = plan_burst_tap(state_multi, cfg)
        assert act is not None
        assert act.producer_coord == (0, 1)
        assert act.producer_name == "鱼桶"
        assert act.target_item == "鱼饼"
        assert act.taps == 4

        # 无任何订单但有已露出可解锁的非副产网状格（如 木板 Lv3 缺口 4）-> 为网状格产出
        state_cobweb_goal = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "扳手", 5, has_lightning=True),
                BoardCell(2, 2, "COBWEB", "木板", 3),
                empty_count=10,
            ),
            orders=(),
            stamina=50,
        )
        act_web = plan_burst_tap(state_cobweb_goal, cfg)
        assert act_web is not None
        assert act_web.producer_name == "扳手"
        assert act_web.target_chain == "wood_main"
        assert act_web.target_item == "木板"
        assert act_web.taps == 4

    def test_whole_order_total_cost_priority_beats_cheap_single_item_in_expensive_order(
        self,
    ) -> None:
        """整单总合成成本排序：优先完成整单成本最低的订单，绝不被高成本大单中的低成本单件误导。"""
        cfg = WorkshopSolverConfig(auto_compose=True)

        # 场景 1（核心回归）：订单 A（1 件已绿勾 + 1 件缺口 20，整单 20） vs 订单 B（缺口 8 + 缺口 64，整单 72）
        # 即使订单 B 排在更靠前的托盘 0 且单件「隔热棉 Lv4」仅缺 8，仍必须优先规划整单 20 的订单 A！
        state_20_vs_72 = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "PRODUCER", "线团", 5, has_lightning=True),
                BoardCell(0, 2, "PRODUCER", "海水过滤器", 5, has_lightning=True),
                BoardCell(1, 0, "NORMAL", "衣服", 5, has_check=True),
                # 盘面已有 鱼丸 Lv4 (8) + 鱼饼 Lv3 (4) = 12，故 烤鱼 Lv6 (32) 净缺口恰好为 20
                BoardCell(1, 1, "NORMAL", "鱼丸", 4),
                BoardCell(1, 2, "NORMAL", "鱼饼", 3),
                empty_count=20,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0,
                    items=(
                        OrderItem("隔热棉", 4, checked=False),  # 缺口 8
                        OrderItem("海藻酒", 7, checked=False),  # 缺口 64 -> 整单 72
                    ),
                ),
                WorkshopOrder(
                    tray_index=1,
                    items=(
                        OrderItem("衣服", 5, checked=True),  # 已满足 (0)
                        OrderItem("烤鱼", 6, checked=False),  # 缺口 20 -> 整单 20
                    ),
                ),
            ),
            stamina=100,
        )
        act1 = plan_burst_tap(state_20_vs_72, cfg)
        assert act1 is not None
        assert act1.producer_name == "咸鱼风干机"
        assert act1.target_chain == "fish_main"
        assert act1.target_item == "烤鱼"
        assert act1.deficit == 20

        # 场景 2（实机现场）：无滤水器时，订单 1（布匹已勾 + 净化水 4 + 重建过滤器 16 = 整单 20）
        # 必须优先于订单 2（隔热棉 8 + 海藻酒 64 + 重建过滤器 16 = 整单 88）
        state_live_orders = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "简易打捞网", 5, has_lightning=True),
                BoardCell(0, 1, "PRODUCER", "线团", 5, has_lightning=True),
                BoardCell(1, 0, "NORMAL", "布匹", 3, has_check=True),
                empty_count=20,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=1,
                    items=(
                        OrderItem("布匹", 3, checked=True),
                        OrderItem("净化水", 3, checked=False),
                    ),
                ),
                WorkshopOrder(
                    tray_index=2,
                    items=(
                        OrderItem("隔热棉", 4, checked=False),
                        OrderItem("海藻酒", 7, checked=False),
                    ),
                ),
            ),
            stamina=100,
        )
        act2 = plan_burst_tap(state_live_orders, cfg)
        assert act2 is not None
        assert act2.producer_name == "简易打捞网"
        assert act2.target_chain == "filter"
        assert act2.target_item == "海水过滤器"

        # 场景 3（未打勾副产物净缺口计入整单成本）：
        # 订单 0（隔热棉 8 + 未打勾副产 鱼油胶囊 64 = 整单 72）不得误排在订单 1（烤鱼丸 16 = 整单 16）之前
        state_byproduct_cost = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "PRODUCER", "线团", 5, has_lightning=True),
                empty_count=20,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0,
                    items=(
                        OrderItem("隔热棉", 4, checked=False),  # 8
                        OrderItem("鱼油胶囊", 7, checked=False),  # 副产 64 -> 整单 72
                    ),
                ),
                WorkshopOrder(
                    tray_index=1,
                    items=(OrderItem("烤鱼丸", 5, checked=False),),  # 整单 16
                ),
            ),
            stamina=100,
        )
        act3 = plan_burst_tap(state_byproduct_cost, cfg)
        assert act3 is not None
        assert act3.producer_name == "咸鱼风干机"
        assert act3.target_item == "烤鱼丸"

        # 场景 4（未识别槽位 / 未知链惩罚）：
        # 订单 0 含 1 个未识别槽位（unmatched_count=1）即使已识出 碎布(1)，也须让位于可完整算清的 鱼丸(8)
        state_unmatched_penalty = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "PRODUCER", "线团", 5, has_lightning=True),
                empty_count=20,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0,
                    items=(OrderItem("碎布", 1, checked=False),),
                    unmatched_count=1,
                ),
                WorkshopOrder(
                    tray_index=1,
                    items=(OrderItem("鱼丸", 4, checked=False),),
                ),
            ),
            stamina=100,
        )
        act4 = plan_burst_tap(state_unmatched_penalty, cfg)
        assert act4 is not None
        assert act4.producer_name == "咸鱼风干机"
        assert act4.target_item == "鱼丸"

        # 场景 5（同单两件水系物品仅计一次滤水器重建成本）：
        # 订单 0：净化水(4) + 苏打水(8) + 重建过滤器(16) = 28 < 订单 1：烤鱼(32)
        state_once_rebuild = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "简易打捞网", 5, has_lightning=True),
                BoardCell(0, 1, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                empty_count=20,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0,
                    items=(
                        OrderItem("净化水", 3, checked=False),
                        OrderItem("苏打水", 4, checked=False),
                    ),
                ),
                WorkshopOrder(
                    tray_index=1,
                    items=(OrderItem("烤鱼", 6, checked=False),),
                ),
            ),
            stamina=100,
        )
        act5 = plan_burst_tap(state_once_rebuild, cfg)
        assert act5 is not None
        assert act5.producer_name == "简易打捞网"
        assert act5.target_chain == "filter"


class TestPlanNextActionAndConsumables:
    def test_submit_order_priority_and_independence_from_auto_compose_and_stamina_reserve(
        self,
    ) -> None:
        state = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "鱼", 1),
                BoardCell(0, 1, "NORMAL", "鱼", 1),
                empty_count=0,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0,
                    items=(OrderItem("鱼", 1, checked=True),),
                    reward=30,
                    ready=True,
                ),
                WorkshopOrder(
                    tray_index=3,
                    items=(OrderItem("生鱼片", 2, checked=True),),
                    reward=99,
                    ready=True,
                ),
            ),
            stamina=0,
        )

        # 即使 autoCompose=False、体力=0、空位=0，只要 submitOrders=True 仍优先交单
        plan = plan_next_action(
            state,
            WorkshopSolverConfig(
                auto_compose=False, submit_orders=True, stamina_reserve=50
            ),
        )
        assert plan.kind == "submit_order"
        assert plan.submit_order is not None
        assert plan.submit_order.tray_index == 0
        assert plan.submit_order.reward == 30

        # submitOrders=False 时绝不交单；仅第 4 条（tray=3）就绪时也绝不交单
        plan_no_submit = plan_next_action(
            state,
            WorkshopSolverConfig(auto_compose=False, submit_orders=False),
        )
        assert plan_no_submit.kind == "noop"

        only_offscreen = WorkshopBoardState(
            cells=_board(empty_count=5),
            orders=(
                WorkshopOrder(
                    tray_index=0,
                    items=(OrderItem("鱼", 1, checked=False),),
                    ready=False,
                ),
                WorkshopOrder(
                    tray_index=1,
                    items=(OrderItem("淡水", 2, checked=False),),
                    ready=False,
                ),
                WorkshopOrder(
                    tray_index=2,
                    items=(OrderItem("碎布", 1, checked=False),),
                    ready=False,
                ),
                WorkshopOrder(
                    tray_index=3,
                    items=(OrderItem("烤鱼", 6, checked=True),),
                    reward=88,
                    ready=True,
                ),
            ),
            stamina=0,
        )
        assert (
            plan_next_action(
                only_offscreen,
                WorkshopSolverConfig(auto_compose=False, submit_orders=True),
            ).kind
            == "noop"
        )

    def test_stamina_reserve_blocks_spawning_but_still_runs_zero_stamina_merges(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig(
            auto_compose=True, submit_orders=True, stamina_reserve=50
        )

        # 体力 40 <= staminaReserve(50)，但盘面有 0 体力目标合并（鱼+鱼->生鱼片）-> 正常执行合并
        state_can_merge = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "NORMAL", "鱼", 1),
                BoardCell(0, 2, "NORMAL", "鱼", 1),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("生鱼片", 2, checked=False),)
                ),
            ),
            stamina=40,
        )
        plan_merge = plan_next_action(state_can_merge, cfg)
        assert plan_merge.kind == "merge_wave"
        assert plan_merge.merge_wave is not None
        assert len(plan_merge.merge_wave.steps) == 1

        # 合并完毕无可合对且体力 40 <= 50 -> 阻断耗体产出，安全 noop(stamina_reserved=True)
        state_after_merge = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "NORMAL", "生鱼片", 2),
                empty_count=11,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("鱼饼", 3, checked=False),)
                ),
            ),
            stamina=40,
        )
        plan_reserved = plan_next_action(state_after_merge, cfg)
        assert plan_reserved.kind == "noop"
        assert plan_reserved.noop is not None
        assert plan_reserved.noop.stamina_reserved is True

    def test_use_coins_and_use_stamina_bottles_thresholds_and_one_by_one_semantics(
        self,
    ) -> None:
        # 1. useCoins=True, coinLevel=4 -> 仅使用 >= 4 级的家园币，3 级不使用
        state_coins = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "CONSUMABLE", "3级家园币", 3),
                BoardCell(0, 1, "CONSUMABLE", "一叠家园币", 4),
                empty_count=10,
            ),
            stamina=150,
        )
        assert (
            plan_consumable_use(
                state_coins, WorkshopSolverConfig(use_coins=False, coin_level=4)
            )
            is None
        )
        use_coin = plan_consumable_use(
            state_coins, WorkshopSolverConfig(use_coins=True, coin_level=4)
        )
        assert use_coin is not None
        assert (use_coin.consumable_kind, use_coin.coord, use_coin.level) == (
            "coin",
            (0, 1),
            4,
        )

        # 2. useStaminaBottles=True, bottleLevel=5 -> 仅体力 < 200 才触发，且每次仅返回 1 瓶
        bottles_cells = _board(
            BoardCell(1, 0, "CONSUMABLE", "5级体力瓶", 5),
            BoardCell(1, 1, "CONSUMABLE", "5级体力瓶", 5),
            BoardCell(1, 2, "CONSUMABLE", "4级体力瓶", 4),
            empty_count=10,
        )
        cfg_bottle = WorkshopSolverConfig(
            auto_compose=True, use_stamina_bottles=True, bottle_level=5
        )
        # 体力 199 < 200 -> 逐瓶使用 1 瓶
        plan_199 = plan_next_action(
            WorkshopBoardState(cells=bottles_cells, stamina=199), cfg_bottle
        )
        assert plan_199.kind == "use_consumable"
        assert plan_199.use_consumable is not None
        assert plan_199.use_consumable.consumable_kind == "stamina_bottle"
        assert plan_199.use_consumable.level == 5

        # 体力 200 / 240 / None -> 绝不使用体力瓶
        assert (
            plan_consumable_use(
                WorkshopBoardState(cells=bottles_cells, stamina=200), cfg_bottle
            )
            is None
        )
        assert (
            plan_consumable_use(
                WorkshopBoardState(cells=bottles_cells, stamina=240), cfg_bottle
            )
            is None
        )
        assert (
            plan_consumable_use(
                WorkshopBoardState(cells=bottles_cells, stamina=None), cfg_bottle
            )
            is None
        )
        # 开关关闭 -> 即使体力 10 也绝不使用
        assert (
            plan_consumable_use(
                WorkshopBoardState(cells=bottles_cells, stamina=10),
                WorkshopSolverConfig(use_stamina_bottles=False, bottle_level=1),
            )
            is None
        )

    def test_full_board_deadlock_with_zero_empty_cells_never_emits_sell_or_delete(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig(
            auto_compose=True,
            submit_orders=True,
            use_coins=True,
            coin_level=5,
            use_stamina_bottles=True,
            bottle_level=5,
        )

        # 0 空位，有 2 件 5 级衣服与 2 件 5 级鱼胶汤（均已达安全封顶禁合）、无就绪订单、无达标道具 -> 判定满盘死锁
        deadlock_state = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "NORMAL", "衣服", 5),
                BoardCell(0, 2, "NORMAL", "衣服", 5),
                BoardCell(0, 3, "NORMAL", "鱼胶汤", 5),
                BoardCell(0, 4, "NORMAL", "鱼胶汤", 5),
                BoardCell(0, 5, "CONSUMABLE", "一叠家园币", 4),
                BoardCell(0, 6, "BUBBLE", "时间泡泡", 1),
                empty_count=0,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("烤鱼", 6, checked=False),)
                ),
            ),
            stamina=100,
        )
        plan = plan_next_action(deadlock_state, cfg)
        assert plan.kind == "deadlock"
        assert plan.deadlock is not None
        assert plan.deadlock.empty_cells == 0

        # 同样 0 空位，但存在 1 个达标 5 级家园币 -> 先使用道具腾格，不误判死锁
        recoverable_state = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "NORMAL", "衣服", 5),
                BoardCell(0, 2, "NORMAL", "衣服", 5),
                BoardCell(0, 3, "CONSUMABLE", "5级家园币", 5),
                empty_count=0,
            ),
            orders=(),
            stamina=100,
        )
        plan_rec = plan_next_action(recoverable_state, cfg)
        assert plan_rec.kind == "use_consumable"
        assert plan_rec.use_consumable is not None
        assert plan_rec.use_consumable.coord == (0, 3)

    def test_all_producers_on_cooldown_reports_temporary_noop_and_config_parses_desired_config(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig.from_desired_config(
            {
                "island": {
                    "homeland": {
                        "enabled": True,
                        "workshop": {
                            "enabled": True,
                            "autoCompose": True,
                            "staminaReserve": 25,
                            "submitOrders": True,
                            "useStaminaBottles": True,
                            "bottleLevel": 4,
                            "useCoins": True,
                            "coinLevel": 3,
                        },
                    }
                }
            }
        )
        assert cfg.auto_compose is True
        assert cfg.stamina_reserve == 25
        assert cfg.submit_orders is True
        assert cfg.use_stamina_bottles is True
        assert cfg.bottle_level == 4
        assert cfg.use_coins is True
        assert cfg.coin_level == 3

        state_cd = WorkshopBoardState(
            cells=_board(
                BoardCell(
                    0,
                    0,
                    "PRODUCER",
                    "咸鱼风干机",
                    5,
                    has_lightning=True,
                    on_cooldown=True,
                ),
                empty_count=10,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("鱼丸", 4, checked=False),)
                ),
            ),
            stamina=80,
        )
        plan_cd = plan_next_action(state_cd, cfg)
        assert plan_cd.kind == "noop"
        assert plan_cd.noop is not None
        assert plan_cd.noop.all_producers_on_cooldown is True

    def test_surplus_pieces_at_satisfied_order_level_preserve_order_and_merge_overflow_and_wood_coral(
        self,
    ) -> None:
        cfg = WorkshopSolverConfig(auto_compose=True)

        # 订单 0 要 1 个布匹(Lv3)，盘面有 3 个布匹(Lv3)（1 勾 + 2 无勾）：
        # 严格保护 1 个绿勾布匹留给订单，把多余的 2 个无勾布匹合 1 对成隔热棉(Lv4) 以使该级回落到 < 3 个
        state_surplus_three = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "布匹", 3, has_check=True),
                BoardCell(0, 1, "NORMAL", "布匹", 3),
                BoardCell(0, 2, "NORMAL", "布匹", 3),
                empty_count=8,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0, items=(OrderItem("布匹", 3, checked=True),)
                ),
            ),
        )
        wave_surplus = plan_disjoint_merge_wave(state_surplus_three, cfg)
        assert len(wave_surplus) == 1
        assert (wave_surplus[0].src, wave_surplus[0].dst) == ((0, 1), (0, 2))
        assert (wave_surplus[0].result_name, wave_surplus[0].result_level) == (
            "隔热棉",
            4,
        )

        # 订单 0 要 2 个布匹(Lv3)，盘面只有 3 个布匹(Lv3) -> 必须保护 2 个给订单，仅剩 1 个不可配对，绝不拆散订单
        state_surplus_protected = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "布匹", 3, has_check=True),
                BoardCell(0, 1, "NORMAL", "布匹", 3, has_check=True),
                BoardCell(0, 2, "NORMAL", "布匹", 3),
                empty_count=8,
            ),
            orders=(
                WorkshopOrder(
                    tray_index=0,
                    items=(
                        OrderItem("布匹", 3, checked=True),
                        OrderItem("布匹", 3, checked=True),
                    ),
                ),
            ),
        )
        assert plan_disjoint_merge_wave(state_surplus_protected, cfg) == ()

        # 珊瑚与珠宝体系：1 级小海螺网状格可经珊瑚礁连点 1 次产出
        state_coral = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "珊瑚礁", 5, has_lightning=True),
                BoardCell(7, 4, "COBWEB", "小海螺", 1),
                empty_count=10,
            ),
            orders=(),
            stamina=30,
        )
        plan_coral = plan_next_action(state_coral, cfg)
        assert plan_coral.kind == "burst_tap"
        assert plan_coral.burst_tap is not None
        assert (
            plan_coral.burst_tap.producer_name,
            plan_coral.burst_tap.target_chain,
            plan_coral.burst_tap.taps,
        ) == ("珊瑚礁", "coral_main", 1)

        # 木工副产玩具链：宽裕盘面 2 个 3 级鱼皮风筝保留不合；盘面紧张或达到 3 个时向上合并出 4 级海洋球
        state_toy_two = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "鱼皮风筝", 3),
                BoardCell(0, 1, "NORMAL", "鱼皮风筝", 3),
                empty_count=8,
            ),
            orders=(),
        )
        assert plan_disjoint_merge_wave(state_toy_two, cfg) == ()

        state_toy_three = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "NORMAL", "鱼皮风筝", 3),
                BoardCell(0, 1, "NORMAL", "鱼皮风筝", 3),
                BoardCell(0, 2, "NORMAL", "鱼皮风筝", 3),
                empty_count=8,
            ),
            orders=(),
        )
        wave_toy = plan_disjoint_merge_wave(state_toy_three, cfg)
        assert len(wave_toy) == 1
        assert (
            wave_toy[0].item_name,
            wave_toy[0].result_name,
            wave_toy[0].result_level,
        ) == (
            "鱼皮风筝",
            "海洋球",
            4,
        )

    def test_burst_empty_reserve_prefers_merge_and_exits_cleanly_without_filling_board(
        self,
    ) -> None:
        """默认预留 2 个安全空位：空位 <= 2 时先合成腾格，无可合对则安全 noop(empty_cells_reserved)，绝不塞满棋盘或误判死锁。"""
        assert compute_burst_empty_budget(0) == 0
        assert compute_burst_empty_budget(1) == 0
        assert compute_burst_empty_budget(2) == 0
        assert compute_burst_empty_budget(3) == 1
        assert compute_burst_empty_budget(5, empty_reserve=2) == 3
        assert compute_burst_empty_budget(2, empty_reserve=1) == 1
        assert compute_burst_empty_budget(2, empty_reserve=0) == 2

        cfg = WorkshopSolverConfig(auto_compose=True, submit_orders=True)
        order = (
            WorkshopOrder(tray_index=0, items=(OrderItem("烤鱼", 6, checked=False),)),
        )

        # 场景 1：仅剩 2 个空位但存在可合对 -> 优先返回 merge_wave 先合成腾格
        state_can_merge = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "NORMAL", "鱼", 1),
                BoardCell(0, 2, "NORMAL", "鱼", 1),
                empty_count=2,
            ),
            orders=order,
            stamina=80,
        )
        plan_merge = plan_next_action(state_can_merge, cfg)
        assert plan_merge.kind == "merge_wave"
        assert plan_merge.merge_wave is not None
        assert len(plan_merge.merge_wave.steps) == 1

        # 场景 2：仅剩 2 个空位且无可合对、仍有订单目标 -> 禁止点击生成器，安全返回 empty_cells_reserved（非 deadlock）
        state_reserved = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                BoardCell(0, 1, "NORMAL", "鱼", 1),
                empty_count=2,
            ),
            orders=order,
            stamina=80,
        )
        assert plan_burst_tap(state_reserved, cfg) is None
        plan_noop = plan_next_action(state_reserved, cfg)
        assert plan_noop.kind == "noop"
        assert plan_noop.noop is not None
        assert plan_noop.noop.reason == "empty_cells_reserved"
        assert plan_noop.noop.empty_cells_reserved is True

        # 场景 3：仅剩 2 个空位且无任何产出目标 -> 返回 no_feasible_spawn_goal
        state_no_goal = WorkshopBoardState(
            cells=_board(
                BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
                empty_count=2,
            ),
            orders=(),
            stamina=80,
        )
        plan_no_goal = plan_next_action(state_no_goal, cfg)
        assert plan_no_goal.kind == "noop"
        assert plan_no_goal.noop is not None
        assert plan_no_goal.noop.reason == "no_feasible_spawn_goal"
        assert plan_no_goal.noop.empty_cells_reserved is False

    def test_defers_conflicting_normal_ready_order_when_bonus_order_can_advance(
        self,
    ) -> None:
        """存在未就绪附加产物订单时，暂缓提交与其共用合成链的普通就绪单；不冲突或无推进空间时正常提交。"""
        cfg = WorkshopSolverConfig(
            auto_compose=True, submit_orders=True, stamina_reserve=10
        )
        # 场景 1：普通单 tray0 要鱼饼 Lv3（已就绪），附加产物单 tray1 要同链更高阶烤鱼 Lv4（未就绪），且有体力可产鱼
        cells_advance = _board(
            BoardCell(0, 0, "PRODUCER", "咸鱼风干机", 5, has_lightning=True),
            BoardCell(0, 1, "NORMAL", "鱼饼", 3),
            empty_count=20,
        )
        orders_conflict = (
            WorkshopOrder(
                tray_index=0,
                items=(OrderItem("鱼饼", 3, checked=True),),
                reward=66,
                ready=True,
                has_bonus_reward=False,
            ),
            WorkshopOrder(
                tray_index=1,
                items=(OrderItem("烤鱼", 4, checked=False),),
                reward=120,
                ready=False,
                has_bonus_reward=True,
            ),
        )
        plan_defer = plan_next_action(
            WorkshopBoardState(cells=cells_advance, orders=orders_conflict, stamina=80),
            cfg,
        )
        # 不抢走鱼饼去交普通单，而是继续点击咸鱼风干机为附加产物单合烤鱼
        assert plan_defer.kind == "burst_tap"

        # 场景 2：体力已触及保留值且无可合并对 -> 兜底交付被暂缓的普通单，绝不死锁
        plan_fallback = plan_next_action(
            WorkshopBoardState(cells=cells_advance, orders=orders_conflict, stamina=10),
            cfg,
        )
        assert plan_fallback.kind == "submit_order"
        assert plan_fallback.submit_order is not None
        assert plan_fallback.submit_order.tray_index == 0

        # 场景 3：普通单与附加产物单不在同一合成链（海藻水 vs 烤鱼）-> 不抢材料，立刻交付腾空位
        orders_disjoint = (
            WorkshopOrder(
                tray_index=0,
                items=(OrderItem("海藻水", 5, checked=True),),
                reward=66,
                ready=True,
                has_bonus_reward=False,
            ),
            WorkshopOrder(
                tray_index=1,
                items=(OrderItem("烤鱼", 4, checked=False),),
                reward=120,
                ready=False,
                has_bonus_reward=True,
            ),
        )
        plan_disjoint = plan_next_action(
            WorkshopBoardState(cells=cells_advance, orders=orders_disjoint, stamina=80),
            cfg,
        )
        assert plan_disjoint.kind == "submit_order"
        assert plan_disjoint.submit_order is not None
        assert plan_disjoint.submit_order.tray_index == 0
