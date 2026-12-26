"""家园工坊纯领域数据模型与目标导向批量合成求解器（ADR-0032）。

职责边界：
- 严格纯领域模块：零 I/O、零 OpenCV、零 numpy、零点击副作用，仅接收规范化棋盘/订单/配置快照
  并输出确定性动作规划；动作模型在类型层杜绝任何卖出/删除棋子指令。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from backend.engine.modules.island._homeland_chains import (
    HomelandChainCatalog,
    get_default_homeland_chains,
)

Coord = tuple[int, int]
DEFAULT_BURST_EMPTY_RESERVE: int = 2
CellKind = Literal[
    "EMPTY",
    "WOOD",
    "COBWEB",
    "NORMAL",
    "PRODUCER",
    "CONSUMABLE",
    "BUBBLE",
    "UNKNOWN",
]


@dataclass(frozen=True)
class BoardCell:
    row: int
    col: int
    kind: CellKind
    name: str = ""
    level: int = 0
    has_check: bool = False
    has_lightning: bool = False
    on_cooldown: bool = False

    @property
    def coord(self) -> Coord:
        return (self.row, self.col)


@dataclass(frozen=True)
class OrderItem:
    name: str
    level: int
    checked: bool = False
    chain_id: str = ""


@dataclass(frozen=True)
class WorkshopOrder:
    tray_index: int
    items: tuple[OrderItem, ...] = ()
    reward: int = 0
    ready: bool = False
    unmatched_count: int = 0
    has_bonus_reward: bool = False


@dataclass(frozen=True)
class WorkshopSolverConfig:
    auto_compose: bool = True
    stamina_reserve: int = 10
    submit_orders: bool = True
    use_stamina_bottles: bool = False
    bottle_level: int = 5
    use_coins: bool = False
    coin_level: int = 5
    stamina_use_threshold: int = 200
    byproduct_keep_limit: int = 2
    tight_empty_threshold: int = 4
    burst_empty_reserve: int = DEFAULT_BURST_EMPTY_RESERVE
    default_max_burst: int = 18
    consumable_producer_max_burst: int = 10
    max_visible_orders: int = 3

    @classmethod
    def from_desired_config(
        cls, desired_config: Mapping[str, Any]
    ) -> WorkshopSolverConfig:
        """从 `desiredConfig` 的 `island.homeland.workshop` 子树解析求解器配置。"""
        island = (
            desired_config.get("island")
            if isinstance(desired_config, Mapping)
            else None
        )
        homeland = island.get("homeland") if isinstance(island, Mapping) else None
        workshop = homeland.get("workshop") if isinstance(homeland, Mapping) else None
        if not isinstance(workshop, Mapping):
            return cls()

        def _clamp_int(key: str, default: int, lo: int, hi: int) -> int:
            raw = workshop.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return default
            return max(lo, min(hi, int(raw)))

        return cls(
            auto_compose=bool(workshop.get("autoCompose", False)),
            stamina_reserve=_clamp_int("staminaReserve", 10, 0, 199),
            submit_orders=bool(workshop.get("submitOrders", False)),
            use_stamina_bottles=bool(workshop.get("useStaminaBottles", False)),
            bottle_level=_clamp_int("bottleLevel", 5, 1, 5),
            use_coins=bool(workshop.get("useCoins", False)),
            coin_level=_clamp_int("coinLevel", 5, 1, 5),
        )


@dataclass(frozen=True)
class WorkshopBoardState:
    cells: Mapping[Coord, BoardCell]
    orders: tuple[WorkshopOrder, ...] = ()
    stamina: int | None = None
    failed_merges: frozenset[tuple[Coord, Coord]] = frozenset()


@dataclass(frozen=True)
class MergeStep:
    src: Coord
    dst: Coord
    item_name: str
    level: int
    result_name: str
    result_level: int
    unlocks_cobweb: bool = False
    reason: str = ""


@dataclass(frozen=True)
class BurstTapAction:
    producer_coord: Coord
    producer_name: str
    producer_level: int
    taps: int
    target_chain: str
    target_item: str
    target_level: int
    deficit: int
    is_consumable_producer: bool
    reason: str = ""


@dataclass(frozen=True)
class SubmitOrderAction:
    tray_index: int
    reward: int = 0


@dataclass(frozen=True)
class UseConsumableAction:
    coord: Coord
    name: str
    level: int
    consumable_kind: Literal["coin", "stamina_bottle"]


@dataclass(frozen=True)
class MergeWaveAction:
    steps: tuple[MergeStep, ...]


@dataclass(frozen=True)
class DeadlockAction:
    reason: str
    empty_cells: int
    stamina: int | None = None


@dataclass(frozen=True)
class NoopAction:
    reason: str
    stamina_reserved: bool = False
    empty_cells_reserved: bool = False
    all_producers_on_cooldown: bool = False


PlanKind = Literal[
    "submit_order",
    "use_consumable",
    "merge_wave",
    "burst_tap",
    "deadlock",
    "noop",
]


@dataclass(frozen=True)
class WorkshopPlan:
    kind: PlanKind
    submit_order: SubmitOrderAction | None = None
    use_consumable: UseConsumableAction | None = None
    merge_wave: MergeWaveAction | None = None
    burst_tap: BurstTapAction | None = None
    deadlock: DeadlockAction | None = None
    noop: NoopAction | None = None


def _resolve_chain_level(
    name: str,
    level: int,
    catalog: HomelandChainCatalog,
    *,
    explicit_chain_id: str = "",
) -> tuple[str, int, str]:
    hit = catalog.lookup_item(name)
    if hit is not None:
        resolved_lv = int(level) if level > 0 else hit.level
        return (hit.chain_id, resolved_lv, hit.canonical_name)
    cleaned_chain = str(explicit_chain_id or "").strip()
    if cleaned_chain and catalog.get_chain(cleaned_chain) is not None and level > 0:
        canonical = catalog.item_at(cleaned_chain, level) or str(name or "").strip()
        return (cleaned_chain, int(level), canonical)
    return ("unknown", max(0, int(level)), str(name or "").strip())


def _visible_orders(
    state: WorkshopBoardState, config: WorkshopSolverConfig
) -> tuple[WorkshopOrder, ...]:
    ordered = sorted(state.orders, key=lambda o: o.tray_index)
    return tuple(ordered[: max(0, config.max_visible_orders)])


def _count_lv5_secondary_filters(
    cells: Mapping[Coord, BoardCell],
    catalog: HomelandChainCatalog,
) -> int:
    sec = catalog.secondary_producer_for_chain("water")
    if sec is None:
        return 0
    count = 0
    for cell in cells.values():
        if cell.kind not in ("PRODUCER", "NORMAL") or not cell.name:
            continue
        c_chain, c_lv, c_name = _resolve_chain_level(cell.name, cell.level, catalog)
        if c_chain == sec.chain_id and c_lv == sec.level and c_name == sec.item_name:
            count += 1
        elif cell.kind == "PRODUCER" and sec.item_name in cell.name:
            count += 1
    return count


def _compute_order_exact_demand(
    visible_orders: tuple[WorkshopOrder, ...],
    catalog: HomelandChainCatalog,
) -> dict[tuple[str, int], int]:
    """统计前 3 条可见工坊订单对每个 `(chain_id, level)` 的精确成品需求件数（用于保护成品不被拆散）。"""
    demand: dict[tuple[str, int], int] = {}
    for order in visible_orders:
        for item in order.items:
            ch, lv, _ = _resolve_chain_level(
                item.name, item.level, catalog, explicit_chain_id=item.chain_id
            )
            if ch != "unknown" and lv > 0:
                demand[(ch, lv)] = demand.get((ch, lv), 0) + 1
    return demand


def _chain_has_producer_on_board(
    chain_id: str,
    cells: Mapping[Coord, BoardCell],
    catalog: HomelandChainCatalog,
) -> bool:
    for cell in cells.values():
        if cell.kind == "PRODUCER" and catalog.producer_matches_chain(
            cell.name, chain_id
        ):
            return True
    sec = catalog.secondary_producer_for_chain(chain_id)
    if sec is not None:
        return _chain_has_producer_on_board(sec.chain_id, cells, catalog)
    return False


def _filter_unprotected_cells(
    cells: list[BoardCell],
    chain_id: str,
    level: int,
    order_exact_demand: Mapping[tuple[str, int], int],
) -> list[BoardCell]:
    """剔除受订单成品需求与绿勾保护的棋子，仅返回可安全参与合并/解锁的富余棋子。"""
    # 稳定排序：未打绿勾的棋子排前面优先参与合并，打绿勾的排后面优先保留
    ordered = sorted(cells, key=lambda c: (1 if c.has_check else 0, c.row, c.col))
    demand = int(order_exact_demand.get((chain_id, level), 0))
    if demand > 0:
        if len(ordered) <= demand:
            return []
        return ordered[: len(ordered) - demand]
    # 游戏客户端会给匹配任意订单（含屏幕外隐藏订单）的同类棋子全部打上绿勾：
    # 当该等级不在当前可见订单精确需求内时，最多保守预留 1 件，绝不将全部 N 件同类棋子锁死
    if any(c.has_check for c in ordered):
        if len(ordered) <= 1:
            return []
        return ordered[: len(ordered) - 1]
    return ordered


def _is_blacklisted(
    src: Coord,
    dst: Coord,
    failed_merges: frozenset[tuple[Coord, Coord]],
    *,
    symmetric: bool,
) -> bool:
    if (src, dst) in failed_merges:
        return True
    if symmetric and (dst, src) in failed_merges:
        return True
    return False


def estimate_lv1_deficit(
    target_name: str,
    target_level: int,
    cells: Mapping[Coord, BoardCell],
    *,
    catalog: HomelandChainCatalog | None = None,
    required_count: int = 1,
    reserved_by_level: Mapping[tuple[str, int], int] | None = None,
    include_cobweb_halving: bool = True,
) -> int:
    """估算合成 `required_count` 份目标棋子所需的 1 级基础棋子净缺口。"""
    cat = catalog or get_default_homeland_chains()
    if target_level <= 0 or required_count <= 0:
        return 0

    target_chain, resolved_lv, target_canonical = _resolve_chain_level(
        target_name, target_level, cat
    )
    if target_chain == "unknown":
        return 0

    chain_def = cat.get_chain(target_chain)
    allow_producer_exact = bool(
        chain_def is not None
        and chain_def.role == "secondary_producer_component"
        and resolved_lv == chain_def.max_level
    )

    have_exact = 0
    for cell in cells.values():
        if cell.kind == "NORMAL" or (allow_producer_exact and cell.kind == "PRODUCER"):
            c_chain, c_lv, c_name = _resolve_chain_level(cell.name, cell.level, cat)
            if (
                c_chain == target_chain
                and c_lv == resolved_lv
                and c_name == target_canonical
            ):
                have_exact += 1

    if have_exact >= required_count:
        return 0

    missing_copies = required_count - have_exact
    need_units = missing_copies * (2 ** max(0, resolved_lv - 1))

    # 统计同链更低阶且未受订单预留/绿勾保护的可用基础单位
    by_level_cells: dict[int, list[BoardCell]] = {}
    for cell in cells.values():
        if cell.kind != "NORMAL" or not cell.name or cell.level <= 0:
            continue
        c_chain, c_lv, _ = _resolve_chain_level(cell.name, cell.level, cat)
        if c_chain == target_chain and 1 <= c_lv < resolved_lv:
            by_level_cells.setdefault(c_lv, []).append(cell)

    have_units = 0
    for lv, lv_cells in by_level_cells.items():
        reserved = int((reserved_by_level or {}).get((target_chain, lv), 0))
        if reserved > 0:
            usable_count = max(0, len(lv_cells) - reserved)
        elif any(c.has_check for c in lv_cells):
            # 屏幕外隐藏订单或未识别槽位可能令盘面全部同类棋子带绿勾：最多保底预留 1 件，避免全部锁死
            usable_count = max(0, len(lv_cells) - 1)
        else:
            usable_count = len(lv_cells)
        have_units += usable_count * (2 ** (lv - 1))

    # 网状格中若已有 target_level - 1 的同链棋子，可使单份目标所需基础单位折半
    if include_cobweb_halving and resolved_lv > 1:
        cobweb_bonus_copies = 0
        for cell in cells.values():
            if cell.kind != "COBWEB" or not cell.name or cell.level <= 0:
                continue
            c_chain, c_lv, _ = _resolve_chain_level(cell.name, cell.level, cat)
            if c_chain == target_chain and c_lv == resolved_lv - 1:
                have_units += 2 ** (c_lv - 1)
                cobweb_bonus_copies += 1
                if cobweb_bonus_copies >= missing_copies:
                    break

    return max(0, need_units - have_units)


def _count_exact_pieces(
    chain_id: str,
    level: int,
    cells: Mapping[Coord, BoardCell],
    catalog: HomelandChainCatalog,
    *,
    include_producer: bool = False,
) -> int:
    canonical = catalog.item_at(chain_id, level)
    if canonical is None:
        return 0
    count = 0
    for cell in cells.values():
        if cell.kind == "NORMAL" or (include_producer and cell.kind == "PRODUCER"):
            c_chain, c_lv, c_name = _resolve_chain_level(cell.name, cell.level, catalog)
            if c_chain == chain_id and c_lv == level and c_name == canonical:
                count += 1
    return count


def _compute_active_merge_targets(
    state: WorkshopBoardState,
    visible_orders: tuple[WorkshopOrder, ...],
    order_exact_demand: Mapping[tuple[str, int], int],
    catalog: HomelandChainCatalog,
) -> dict[str, int]:
    """计算当前允许主动向上合并的目标链路及最高目标等级（仅限前 3 订单未满足项与可达网状格）。"""
    targets: dict[str, int] = {}

    # 1. 前 3 条可见订单中盘面尚未凑齐精确成品数的目标项
    for (ch, lv), req_count in order_exact_demand.items():
        chain_def = catalog.get_chain(ch)
        if chain_def is None:
            continue
        include_producer = bool(
            chain_def.role == "secondary_producer_component"
            and lv == chain_def.max_level
        )
        have_exact = _count_exact_pieces(
            ch, lv, state.cells, catalog, include_producer=include_producer
        )
        if have_exact < req_count:
            targets[ch] = max(targets.get(ch, 0), lv)

    # 2. 已露出可解锁网状格（盘面已有足够材料或存在对应生成器，主产与副产均允许）
    for cell in state.cells.values():
        if cell.kind != "COBWEB" or not cell.name or cell.level <= 0:
            continue
        ch, lv, canonical = _resolve_chain_level(cell.name, cell.level, catalog)
        if ch == "unknown" or lv <= 1:
            continue
        chain_def = catalog.get_chain(ch)
        if chain_def is None or chain_def.role in (
            "consumable_stamina",
            "consumable_coin",
        ):
            continue
        board_deficit = estimate_lv1_deficit(
            canonical,
            lv,
            state.cells,
            catalog=catalog,
            required_count=1,
            reserved_by_level=order_exact_demand,
            include_cobweb_halving=False,
        )
        reachable = (board_deficit == 0) or _chain_has_producer_on_board(
            ch, state.cells, catalog
        )
        if reachable:
            targets[ch] = max(targets.get(ch, 0), lv)

    return targets


def _pair_disjoint_cells(
    candidates: list[BoardCell],
    used: set[Coord],
    failed_merges: frozenset[tuple[Coord, Coord]],
    *,
    max_pairs: int | None = None,
) -> list[tuple[BoardCell, BoardCell]]:
    """在候选棋子中贪心挑选严格互不重叠且不在黑名单内的同级配对。"""
    avail = [c for c in candidates if c.coord not in used]
    pairs: list[tuple[BoardCell, BoardCell]] = []
    local_used: set[Coord] = set()
    for i, first in enumerate(avail):
        if max_pairs is not None and len(pairs) >= max_pairs:
            break
        if first.coord in local_used:
            continue
        for second in avail[i + 1 :]:
            if second.coord in local_used:
                continue
            if _is_blacklisted(
                first.coord, second.coord, failed_merges, symmetric=True
            ):
                continue
            pairs.append((first, second))
            local_used.add(first.coord)
            local_used.add(second.coord)
            break
    return pairs


def plan_disjoint_merge_wave(
    state: WorkshopBoardState,
    config: WorkshopSolverConfig,
    *,
    catalog: HomelandChainCatalog | None = None,
) -> tuple[MergeStep, ...]:
    """规划单波次严格互不重叠的 0 体力拖拽合并对（同一坐标在一波内最多出现一次）。"""
    if not config.auto_compose:
        return ()

    cat = catalog or get_default_homeland_chains()
    visible_orders = _visible_orders(state, config)
    order_exact_demand = _compute_order_exact_demand(visible_orders, cat)
    active_targets = _compute_active_merge_targets(
        state, visible_orders, order_exact_demand, cat
    )

    empty_count = sum(1 for c in state.cells.values() if c.kind == "EMPTY")
    tight_board = empty_count <= config.tight_empty_threshold
    sec_spec = cat.secondary_producer_for_chain("water")
    max_lv5_filters = sec_spec.max_on_board if sec_spec is not None else 1
    existing_lv5_filters = _count_lv5_secondary_filters(state.cells, cat)
    planned_lv5_filters = 0

    wave: list[MergeStep] = []
    used: set[Coord] = set()

    # 按 (chain_id, level) 分组盘面可移动的 NORMAL / CONSUMABLE 棋子
    movable_by_key: dict[tuple[str, int], list[BoardCell]] = {}
    for cell in state.cells.values():
        if (
            cell.kind not in ("NORMAL", "CONSUMABLE")
            or not cell.name
            or cell.level <= 0
        ):
            continue
        ch, lv, _ = _resolve_chain_level(cell.name, cell.level, cat)
        if ch != "unknown":
            movable_by_key.setdefault((ch, lv), []).append(cell)

    # 阶段 1：优先精确解锁已露出网状格（不拆散受保护订单成品，不超额生成第 2 个 5 级海水过滤器）
    cobwebs = sorted(
        (
            c
            for c in state.cells.values()
            if c.kind == "COBWEB" and c.name and c.level > 0
        ),
        key=lambda c: (c.level, c.row, c.col),
    )
    for dst in cobwebs:
        if dst.coord in used:
            continue
        ch, lv, canonical = _resolve_chain_level(dst.name, dst.level, cat)
        if ch == "unknown":
            continue
        nxt = cat.next_item(canonical, lv)
        if nxt is None:
            continue
        if (
            sec_spec is not None
            and ch == sec_spec.chain_id
            and lv == sec_spec.level - 1
            and existing_lv5_filters + planned_lv5_filters >= max_lv5_filters
        ):
            continue
        raw_sources = movable_by_key.get((ch, lv), [])
        eligible_sources = _filter_unprotected_cells(
            raw_sources, ch, lv, order_exact_demand
        )
        for src in eligible_sources:
            if src.coord in used:
                continue
            if _is_blacklisted(
                src.coord, dst.coord, state.failed_merges, symmetric=False
            ):
                continue
            wave.append(
                MergeStep(
                    src=src.coord,
                    dst=dst.coord,
                    item_name=canonical,
                    level=lv,
                    result_name=nxt[0],
                    result_level=nxt[1],
                    unlocks_cobweb=True,
                    reason="unlock_cobweb",
                )
            )
            used.add(src.coord)
            used.add(dst.coord)
            if (
                sec_spec is not None
                and ch == sec_spec.chain_id
                and lv == sec_spec.level - 1
            ):
                planned_lv5_filters += 1
            break

    # 统计每条链路在可见订单中的最高需求等级（即使已凑齐，也不得把同链富余棋子合到高于订单所需等级）
    max_order_level_by_chain: dict[str, int] = {}
    for ch, lv in order_exact_demand:
        max_order_level_by_chain[ch] = max(max_order_level_by_chain.get(ch, 0), lv)

    # 统计水系次级生成器组件链（filter）当前未受订单精确预留保护的棋子数量（该链不参与每级超额沿链合至满级）
    filter_non_target_remaining: dict[str, int] = {}
    if sec_spec is not None:
        for (ch, lv), cells in movable_by_key.items():
            if ch != sec_spec.chain_id:
                continue
            unprotected = [
                c
                for c in _filter_unprotected_cells(cells, ch, lv, order_exact_demand)
                if c.coord not in used
            ]
            filter_non_target_remaining[ch] = filter_non_target_remaining.get(
                ch, 0
            ) + len(unprotected)

    # 阶段 2：按最低阶优先规划同级互不重叠配对
    for (ch, lv), cells in sorted(
        movable_by_key.items(), key=lambda kv: (kv[0][1], kv[0][0])
    ):
        chain_def = cat.get_chain(ch)
        if chain_def is None:
            continue
        canonical = chain_def.item_at(lv)
        if canonical is None:
            continue
        nxt = cat.next_item(canonical, lv)
        if nxt is None:
            continue

        avail_at_lv = [c for c in cells if c.coord not in used]

        # 2a. 消耗品道具（家园币 / 体力瓶）
        if chain_def.role == "consumable_coin":
            merge_cap = config.coin_level if config.use_coins else chain_def.max_level
            if lv >= merge_cap:
                continue
            eligible = sorted(avail_at_lv, key=lambda c: (c.row, c.col))
            pairs = _pair_disjoint_cells(eligible, used, state.failed_merges)
            reason = "merge_consumable_coin"
        elif chain_def.role == "consumable_stamina":
            merge_cap = (
                config.bottle_level
                if config.use_stamina_bottles
                else chain_def.max_level
            )
            if lv >= merge_cap:
                continue
            eligible = sorted(avail_at_lv, key=lambda c: (c.row, c.col))
            pairs = _pair_disjoint_cells(eligible, used, state.failed_merges)
            reason = "merge_consumable_stamina"
        # 2b. 二级次级生成器组件链（海水过滤器：水系次级生成器链除外，最多保留 1 个满级 5 级）
        elif sec_spec is not None and ch == sec_spec.chain_id:
            target_lv = active_targets.get(ch, 0)
            if lv >= sec_spec.level:
                continue
            if lv == sec_spec.level - 1:
                remaining_filter_slots = max_lv5_filters - (
                    existing_lv5_filters + planned_lv5_filters
                )
                if remaining_filter_slots <= 0:
                    continue
                eligible = _filter_unprotected_cells(
                    avail_at_lv, ch, lv, order_exact_demand
                )
                pairs = _pair_disjoint_cells(
                    eligible,
                    used,
                    state.failed_merges,
                    max_pairs=remaining_filter_slots,
                )
                reason = "build_secondary_producer"
            elif (
                existing_lv5_filters + planned_lv5_filters < max_lv5_filters
                or target_lv > lv
            ):
                eligible = _filter_unprotected_cells(
                    avail_at_lv, ch, lv, order_exact_demand
                )
                pairs = _pair_disjoint_cells(eligible, used, state.failed_merges)
                reason = "build_secondary_producer" if target_lv <= lv else "goal_merge"
            else:
                # 盘面已有 1 个满级过滤器且无过滤器订单需求 -> 按非目标链路归并腾格，严禁越过 3 级安全封顶
                if lv >= 3:
                    continue
                rem = filter_non_target_remaining.get(ch, 0)
                if not tight_board and rem <= config.byproduct_keep_limit:
                    continue
                eligible = _filter_unprotected_cells(
                    avail_at_lv, ch, lv, order_exact_demand
                )
                max_pairs = (
                    None if tight_board else max(0, rem - config.byproduct_keep_limit)
                )
                pairs = _pair_disjoint_cells(
                    eligible, used, state.failed_merges, max_pairs=max_pairs
                )
                filter_non_target_remaining[ch] = max(0, rem - len(pairs))
                reason = "cleanup_non_target"
        # 2c. 当前目标链路中严格低于目标等级的棋子（前 3 订单未满足项或可达网状格）
        elif active_targets.get(ch, 0) > lv:
            eligible = _filter_unprotected_cells(
                avail_at_lv, ch, lv, order_exact_demand
            )
            pairs = _pair_disjoint_cells(eligible, used, state.failed_merges)
            reason = "goal_merge"
        # 2d. 非目标链路或目标链中 >= 目标等级的富余棋子（主产链与副产链一视同仁）：
        #     - 整条合成链上每个未满级等级最多保留 byproduct_keep_limit（默认 2，即 < 3）个，
        #       单级总数 >= 3 个时忽略安全封顶直接沿链向上合并（保护订单成品与绿勾）；
        #     - 单级总数 <= 2 个时宽裕盘面保留不合，仅在空位 <= 4 且非目标低阶（< effective_cap）时腾格。
        else:
            total_at_lv = len(avail_at_lv)
            keep_limit = max(0, int(config.byproduct_keep_limit))
            if total_at_lv > keep_limit:
                needed_pairs = (total_at_lv - keep_limit + 1) // 2
                eligible = _filter_unprotected_cells(
                    avail_at_lv, ch, lv, order_exact_demand
                )
                pairs = _pair_disjoint_cells(
                    eligible, used, state.failed_merges, max_pairs=needed_pairs
                )
                reason = "cleanup_over_keep_limit"
            elif tight_board and active_targets.get(ch, 0) == 0:
                effective_cap = chain_def.safety_cap_level
                order_cap = max_order_level_by_chain.get(ch, 0)
                if order_cap > 0:
                    effective_cap = min(effective_cap, order_cap)
                if lv >= effective_cap:
                    continue
                eligible = _filter_unprotected_cells(
                    avail_at_lv, ch, lv, order_exact_demand
                )
                pairs = _pair_disjoint_cells(eligible, used, state.failed_merges)
                reason = "cleanup_tight_board"
            else:
                continue

        for src, dst in pairs:
            wave.append(
                MergeStep(
                    src=src.coord,
                    dst=dst.coord,
                    item_name=canonical,
                    level=lv,
                    result_name=nxt[0],
                    result_level=nxt[1],
                    unlocks_cobweb=False,
                    reason=reason,
                )
            )
            used.add(src.coord)
            used.add(dst.coord)
            if (
                sec_spec is not None
                and ch == sec_spec.chain_id
                and lv == sec_spec.level - 1
            ):
                planned_lv5_filters += 1

    return tuple(wave)


@dataclass(frozen=True)
class _SpawnGoal:
    priority_group: (
        int  # 0 = 多报酬可见订单, 1 = 普通单报酬可见订单, 2 = 已露出可解锁网状格
    )
    sort_cost: int
    secondary_tie: tuple[int, ...]
    spawn_chain: str
    target_item: str
    target_level: int
    deficit: int
    reason: str


# 未识别订单槽位或库外未知链物品的整单成本保守高位惩罚，防止误排在可完整算清的低成本订单之前
_UNKNOWN_ORDER_ITEM_COST_PENALTY: int = 10_000


def _append_spawn_goal(
    goals: list[_SpawnGoal],
    *,
    state: WorkshopBoardState,
    catalog: HomelandChainCatalog,
    order_exact_demand: Mapping[tuple[str, int], int],
    lv5_filters: int,
    priority_group: int,
    secondary_tie: tuple[int, ...],
    chain_id: str,
    canonical_name: str,
    level: int,
    deficit: int,
    direct_reason: str,
    rebuild_reason: str,
    sort_cost_override: int | None = None,
) -> None:
    """按是否需要重建次级生成器（如 5 级海水过滤器）统一构造并追加 `_SpawnGoal`。"""
    sec = catalog.secondary_producer_for_chain(chain_id)
    if sec is not None and lv5_filters < 1:
        fdef = max(
            1,
            estimate_lv1_deficit(
                sec.item_name,
                sec.level,
                state.cells,
                catalog=catalog,
                required_count=1,
                reserved_by_level=order_exact_demand,
            ),
        )
        goals.append(
            _SpawnGoal(
                priority_group=priority_group,
                sort_cost=sort_cost_override
                if sort_cost_override is not None
                else (deficit + fdef),
                secondary_tie=secondary_tie,
                spawn_chain=sec.chain_id,
                target_item=sec.item_name,
                target_level=sec.level,
                deficit=fdef,
                reason=rebuild_reason,
            )
        )
    else:
        goals.append(
            _SpawnGoal(
                priority_group=priority_group,
                sort_cost=sort_cost_override
                if sort_cost_override is not None
                else deficit,
                secondary_tie=secondary_tie,
                spawn_chain=chain_id,
                target_item=canonical_name,
                target_level=level,
                deficit=deficit,
                reason=direct_reason,
            )
        )


def _collect_spawn_goals(
    state: WorkshopBoardState,
    config: WorkshopSolverConfig,
    catalog: HomelandChainCatalog,
) -> list[_SpawnGoal]:
    visible_orders = _visible_orders(state, config)
    order_exact_demand = _compute_order_exact_demand(visible_orders, catalog)
    lv5_filters = _count_lv5_secondary_filters(state.cells, catalog)
    goals: list[_SpawnGoal] = []

    # 1. 前 3 条可见订单未满足项：按「整单总合成成本」排序（必须完成订单内全部未满足项才能交单变现）
    #    - 主产与副产未打勾净缺口均计入整单成本，并均允许触发对应生成器主动产出；
    #    - 订单内需重建次级生成器（如 5 级海水过滤器）时，将重建缺口计入整单成本一次；
    #    - 订单存在未识别槽位（unmatched_count）或库外未知链物品时，附加保守高位惩罚。
    for order in visible_orders:
        order_total_cost = (
            max(0, int(order.unmatched_count)) * _UNKNOWN_ORDER_ITEM_COST_PENALTY
        )
        needed_secondary_rebuilds: dict[tuple[str, int], int] = {}
        counted_cost_keys: set[tuple[str, int]] = set()
        spawnable_items: list[tuple[str, str, int, int, int]] = []

        for item in order.items:
            if item.checked:
                continue
            ch, lv, canonical = _resolve_chain_level(
                item.name, item.level, catalog, explicit_chain_id=item.chain_id
            )
            chain_def = catalog.get_chain(ch) if ch != "unknown" and lv > 0 else None
            if ch == "unknown" or lv <= 0 or chain_def is None:
                order_total_cost += _UNKNOWN_ORDER_ITEM_COST_PENALTY
                continue

            req_count = max(1, order_exact_demand.get((ch, lv), 1))
            deficit = estimate_lv1_deficit(
                canonical,
                lv,
                state.cells,
                catalog=catalog,
                required_count=req_count,
                reserved_by_level=order_exact_demand,
            )
            cost_key = (ch, lv)
            if cost_key not in counted_cost_keys:
                counted_cost_keys.add(cost_key)
                order_total_cost += deficit

            if (
                chain_def.role in ("consumable_stamina", "consumable_coin")
                or deficit <= 0
            ):
                continue

            sec = catalog.secondary_producer_for_chain(ch)
            item_eff_cost = deficit
            if sec is not None and lv5_filters < 1:
                sec_key = (sec.chain_id, sec.level)
                if sec_key not in needed_secondary_rebuilds:
                    needed_secondary_rebuilds[sec_key] = max(
                        1,
                        estimate_lv1_deficit(
                            sec.item_name,
                            sec.level,
                            state.cells,
                            catalog=catalog,
                            required_count=1,
                            reserved_by_level=order_exact_demand,
                        ),
                    )
                item_eff_cost += needed_secondary_rebuilds[sec_key]
            spawnable_items.append((ch, canonical, lv, deficit, item_eff_cost))

        order_total_cost += sum(needed_secondary_rebuilds.values())

        order_priority_group = 0 if order.has_bonus_reward else 1
        for ch, canonical, lv, deficit, item_eff_cost in spawnable_items:
            _append_spawn_goal(
                goals,
                state=state,
                catalog=catalog,
                order_exact_demand=order_exact_demand,
                lv5_filters=lv5_filters,
                priority_group=order_priority_group,
                secondary_tie=(item_eff_cost, order.tray_index, lv),
                chain_id=ch,
                canonical_name=canonical,
                level=lv,
                deficit=deficit,
                direct_reason=f"order_tray{order.tray_index}_{canonical}_lv{lv}",
                rebuild_reason=f"rebuild_secondary_producer_for_{canonical}_lv{lv}",
                sort_cost_override=order_total_cost,
            )

    # 2. 已露出可解锁网状格（优先级次于可见订单，主产与副产均允许主动产出）
    for cell in sorted(
        (
            c
            for c in state.cells.values()
            if c.kind == "COBWEB" and c.name and c.level > 0
        ),
        key=lambda c: (c.level, c.row, c.col),
    ):
        ch, lv, canonical = _resolve_chain_level(cell.name, cell.level, catalog)
        if ch == "unknown" or lv <= 0:
            continue
        chain_def = catalog.get_chain(ch)
        if chain_def is None or chain_def.role in (
            "consumable_stamina",
            "consumable_coin",
        ):
            continue
        deficit = estimate_lv1_deficit(
            canonical,
            lv,
            state.cells,
            catalog=catalog,
            required_count=1,
            reserved_by_level=order_exact_demand,
            include_cobweb_halving=False,
        )
        if deficit <= 0:
            continue

        _append_spawn_goal(
            goals,
            state=state,
            catalog=catalog,
            order_exact_demand=order_exact_demand,
            lv5_filters=lv5_filters,
            priority_group=2,
            secondary_tie=(lv, cell.row, cell.col),
            chain_id=ch,
            canonical_name=canonical,
            level=lv,
            deficit=deficit,
            direct_reason=f"cobweb_{cell.row}_{cell.col}_{canonical}_lv{lv}",
            rebuild_reason=f"rebuild_secondary_producer_for_cobweb_{canonical}_lv{lv}",
        )

    goals.sort(key=lambda g: (g.priority_group, g.sort_cost, g.secondary_tie))
    return goals


def compute_burst_empty_budget(
    empty_count: int,
    *,
    empty_reserve: int = DEFAULT_BURST_EMPTY_RESERVE,
) -> int:
    """按当前棋盘空位数与安全预留空位数计算本批点击生成器最多可消耗的空位预算。

    - 预留至少 `empty_reserve`（默认 2）个安全空位，避免将棋盘彻底塞满；
    - 当 `empty_count <= empty_reserve` 时返回 `0`（应先合成腾格或安全收尾）。
    """
    reserve = max(0, int(empty_reserve))
    return max(0, int(empty_count) - reserve)


def plan_burst_tap(
    state: WorkshopBoardState,
    config: WorkshopSolverConfig,
    *,
    catalog: HomelandChainCatalog | None = None,
) -> BurstTapAction | None:
    """结合目标 1 级缺口、空位数（扣除安全预留）、可用工坊体力余额与单批上限，规划一次性批量连点生成器动作。"""
    if not config.auto_compose:
        return None
    if state.stamina is None:
        return None

    spendable_stamina = state.stamina - config.stamina_reserve
    if spendable_stamina <= 0:
        return None

    empty_count = sum(1 for c in state.cells.values() if c.kind == "EMPTY")
    empty_budget = compute_burst_empty_budget(
        empty_count, empty_reserve=config.burst_empty_reserve
    )
    if empty_budget <= 0:
        return None

    cat = catalog or get_default_homeland_chains()
    active_producers = sorted(
        (
            c
            for c in state.cells.values()
            if c.kind == "PRODUCER" and c.name and not c.on_cooldown
        ),
        key=lambda c: (-c.level, c.row, c.col),
    )
    if not active_producers:
        return None

    goals = _collect_spawn_goals(state, config, cat)
    for goal in goals:
        for producer in active_producers:
            if not cat.producer_matches_chain(producer.name, goal.spawn_chain):
                continue
            chain_def = cat.get_chain(goal.spawn_chain)
            is_consumable = bool(
                cat.is_consumable_producer_name(producer.name)
                or (chain_def is not None and chain_def.consumable_producer)
            )
            chain_cap = cat.max_burst_for_producer(
                producer.name,
                goal.spawn_chain,
                default_regular=config.default_max_burst,
                default_consumable=config.consumable_producer_max_burst,
            )
            cfg_cap = (
                config.consumable_producer_max_burst
                if is_consumable
                else config.default_max_burst
            )
            max_burst = max(1, min(chain_cap, cfg_cap))
            taps = min(goal.deficit, empty_budget, spendable_stamina, max_burst)
            if taps <= 0:
                continue
            return BurstTapAction(
                producer_coord=producer.coord,
                producer_name=producer.name,
                producer_level=producer.level,
                taps=taps,
                target_chain=goal.spawn_chain,
                target_item=goal.target_item,
                target_level=goal.target_level,
                deficit=goal.deficit,
                is_consumable_producer=is_consumable,
                reason=goal.reason,
            )
    return None


def _pick_highest_consumable(
    state: WorkshopBoardState,
    catalog: HomelandChainCatalog,
    *,
    chain_id: str,
    min_level: int,
    consumable_kind: Literal["coin", "stamina_bottle"],
) -> UseConsumableAction | None:
    """按指定消耗品链路与最低等级阈值筛选最高等级棋子（同级按行列稳定排序）。"""
    candidates: list[tuple[int, Coord, str]] = []
    for cell in state.cells.values():
        if (
            cell.kind not in ("CONSUMABLE", "NORMAL")
            or not cell.name
            or cell.level <= 0
        ):
            continue
        ch, lv, canonical = _resolve_chain_level(cell.name, cell.level, catalog)
        if ch == chain_id and lv >= min_level:
            candidates.append((lv, cell.coord, canonical))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1]))
    lv, coord, canonical = candidates[0]
    return UseConsumableAction(
        coord=coord,
        name=canonical,
        level=lv,
        consumable_kind=consumable_kind,
    )


def plan_consumable_use(
    state: WorkshopBoardState,
    config: WorkshopSolverConfig,
    *,
    catalog: HomelandChainCatalog | None = None,
) -> UseConsumableAction | None:
    """规划单次合规道具收集动作：达标家园币直接收集，达标体力瓶在工坊体力 < 200 时逐瓶使用。"""
    cat = catalog or get_default_homeland_chains()

    if config.use_coins:
        coin_action = _pick_highest_consumable(
            state,
            cat,
            chain_id="coin",
            min_level=config.coin_level,
            consumable_kind="coin",
        )
        if coin_action is not None:
            return coin_action

    if (
        config.use_stamina_bottles
        and state.stamina is not None
        and state.stamina < config.stamina_use_threshold
    ):
        return _pick_highest_consumable(
            state,
            cat,
            chain_id="stamina_bottle",
            min_level=config.bottle_level,
            consumable_kind="stamina_bottle",
        )

    return None


def _has_cooldown_blocked_goal(
    state: WorkshopBoardState,
    config: WorkshopSolverConfig,
    catalog: HomelandChainCatalog,
) -> bool:
    goals = _collect_spawn_goals(state, config, catalog)
    cooldown_producers = [
        c
        for c in state.cells.values()
        if c.kind == "PRODUCER" and c.name and c.on_cooldown
    ]
    if not goals or not cooldown_producers:
        return False
    for goal in goals:
        if any(
            catalog.producer_matches_chain(p.name, goal.spawn_chain)
            for p in cooldown_producers
        ):
            return True
    return False


def plan_next_action(
    state: WorkshopBoardState,
    config: WorkshopSolverConfig,
    *,
    catalog: HomelandChainCatalog | None = None,
) -> WorkshopPlan:
    """顶层纯领域求解入口：按确定性优先级输出下一步动作，绝不产生任何卖出/删除指令。"""
    cat = catalog or get_default_homeland_chains()
    visible_orders = _visible_orders(state, config)

    # 1. 就绪工坊订单优先交付（0 体力，独立于 autoCompose 与 staminaReserve；多报酬订单优先）
    #    同链条保护：若存在未就绪的「附加产物订单」，则暂缓交付与它共用合成链的普通就绪订单，
    #    避免把本可继续合给附加产物订单的材料提前交走；当无可合并/可产出动作时再兜底交付防死锁。
    deferred_conflicting_orders: list[WorkshopOrder] = []
    if config.submit_orders:
        pending_bonus_chains: set[str] = set()
        for order in visible_orders:
            if order.has_bonus_reward and not order.ready:
                for item in order.items:
                    if item.checked:
                        continue
                    ch, lv, _canonical = _resolve_chain_level(
                        item.name, item.level, cat, explicit_chain_id=item.chain_id
                    )
                    if ch != "unknown" and lv > 0:
                        pending_bonus_chains.add(ch)

        for order in sorted(
            visible_orders,
            key=lambda o: (0 if o.has_bonus_reward else 1, o.tray_index),
        ):
            if not order.ready:
                continue
            if not order.has_bonus_reward and pending_bonus_chains:
                order_chains = {
                    _resolve_chain_level(
                        it.name, it.level, cat, explicit_chain_id=it.chain_id
                    )[0]
                    for it in order.items
                }
                order_chains.discard("unknown")
                if not order_chains or (order_chains & pending_bonus_chains):
                    deferred_conflicting_orders.append(order)
                    continue
            return WorkshopPlan(
                kind="submit_order",
                submit_order=SubmitOrderAction(
                    tray_index=order.tray_index,
                    reward=order.reward,
                ),
            )

    # 2. 合规道具收集（家园币达标即收；体力瓶仅体力 < 200 且达标时逐瓶使用）
    consumable = plan_consumable_use(state, config, catalog=cat)
    if consumable is not None:
        return WorkshopPlan(kind="use_consumable", use_consumable=consumable)

    # 3. 0 体力分层互不重叠拖拽合并波次（不受 staminaReserve 阻断）
    if config.auto_compose:
        merge_steps = plan_disjoint_merge_wave(state, config, catalog=cat)
        if merge_steps:
            return WorkshopPlan(
                kind="merge_wave",
                merge_wave=MergeWaveAction(steps=merge_steps),
            )

    # 4. 目标导向批量连点生成器（受 staminaReserve / 空位数 / 缺口 / 单批上限约束）
    if config.auto_compose:
        burst = plan_burst_tap(state, config, catalog=cat)
        if burst is not None:
            return WorkshopPlan(kind="burst_tap", burst_tap=burst)

    # 4b. 兜底交付被暂缓的同链普通就绪单（避免棋盘满/体力耗尽时卡死或漏交）
    if deferred_conflicting_orders:
        fallback_order = deferred_conflicting_orders[0]
        return WorkshopPlan(
            kind="submit_order",
            submit_order=SubmitOrderAction(
                tray_index=fallback_order.tray_index,
                reward=fallback_order.reward,
            ),
        )

    # 5. 满盘死锁判定 vs 合法收尾/暂跳过
    empty_count = sum(1 for c in state.cells.values() if c.kind == "EMPTY")
    if config.auto_compose and empty_count == 0:
        return WorkshopPlan(
            kind="deadlock",
            deadlock=DeadlockAction(
                reason="board_full_no_feasible_action",
                empty_cells=0,
                stamina=state.stamina,
            ),
        )

    if not config.auto_compose:
        return WorkshopPlan(
            kind="noop", noop=NoopAction(reason="auto_compose_disabled")
        )
    if state.stamina is None:
        return WorkshopPlan(kind="noop", noop=NoopAction(reason="stamina_unknown"))
    if state.stamina <= config.stamina_reserve:
        return WorkshopPlan(
            kind="noop",
            noop=NoopAction(reason="stamina_reserved", stamina_reserved=True),
        )
    if compute_burst_empty_budget(
        empty_count, empty_reserve=config.burst_empty_reserve
    ) <= 0 and _collect_spawn_goals(state, config, cat):
        return WorkshopPlan(
            kind="noop",
            noop=NoopAction(reason="empty_cells_reserved", empty_cells_reserved=True),
        )
    if _has_cooldown_blocked_goal(state, config, cat):
        return WorkshopPlan(
            kind="noop",
            noop=NoopAction(
                reason="all_producers_on_cooldown",
                all_producers_on_cooldown=True,
            ),
        )
    return WorkshopPlan(kind="noop", noop=NoopAction(reason="no_feasible_spawn_goal"))
