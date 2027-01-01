"""世界舰队共享底座纯领域单元测试（Issue #104）：OCR 污噪清洗解析、派兵组合求解、会话缓存与快照投影。

全部为纯函数 / 纯数据测试，Linux CI（无 `data/`、无 pyobjc）100% 运行。
OCR 样本取自 `tests/fixtures/world_radar_probe_ocr_transcripts.json` 中 Apple Vision 实录的真实污噪文本。
"""

from __future__ import annotations

import pytest

from backend.engine.shared.world_fleet.fleet_ocr import (
    parse_coarse_gasoline,
    parse_fleet_power,
    parse_gasoline_ratio,
)
from backend.engine.shared.world_fleet.fleet_solver import (
    DispatchKind,
    DispatchMission,
    FleetCandidate,
    FleetState,
    precheck_dispatch,
    solve_dispatch,
)
from backend.engine.shared.world_fleet.fleet_state import (
    CheckboxState,
    FleetIntelCache,
    FleetSelectRow,
    FleetSelectSnapshot,
    FleetSlot,
    WorldFleetStatus,
    build_fleet_snapshot_items,
)

IDLE = FleetState.IDLE
MARCHING = FleetState.MARCHING
GARRISONED = FleetState.GARRISONED


def _fleets(*specs: tuple[int | None, FleetState]) -> tuple[FleetCandidate, ...]:
    return tuple(FleetCandidate(index=i, power=p, state=s) for i, (p, s) in enumerate(specs))

# ---------------------------------------------------------------------------
# OCR 污噪宽容清洗与兜底解析
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("150.16万", 1_501_600),
        ("150.16万®", 1_501_600),  # 尾部图标字符噪声
        ("234,10万", 2_341_000),  # 小数点误识为逗号
        ("12150.16万9空闲中", 1_501_600),  # 前置战力拳头图标误识为 `12` + 同行状态粘连
        ("1250.16万", 501_600),  # 2 位数战力叠加拳头前缀 `12`，绝不误放大为 250.16万
        ("1250.16万●空闲中", 501_600),
        ("1298,40万", 984_000),
        ("1250万", 500_000),
        ("125.50万", 1_255_000),  # 合法 3 位数 12x 战力不得误剥前缀
        ("120.00万", 1_200_000),
        ("129.99万", 1_299_900),
        ("12234,10万●空闲中", 2_341_000),
        ("(2150,16万●空闲中", 1_501_600),
        ("12234.10万", 2_341_000),
        ("1232745万&空闲中", 3_274_500),  # 前置拳头 `12` + 丢失小数点（327.45万），绝不截断为 745万
        ("32745万", 3_274_500),  # 局部裁切丢失小数点（327.45万）
        ("125289万空闲中", 528_900),  # 前置拳头 `12` + 2 位整数丢小数点（52.89万）
        ("推荐战力:29.90万", 299_000),
        ("推荐战力:342万", 3_420_000),
        ("1.25亿", 125_000_000),
        ("98765", 98_765),
    ],
)
def test_parse_fleet_power_tolerates_recorded_apple_vision_noise(text: str, expected: int) -> None:
    assert parse_fleet_power(text) == expected


@pytest.mark.parametrize("text", ["", "空闲中", "舰队一", "00:04", "维修"])
def test_parse_fleet_power_returns_none_without_numeric_power(text: str) -> None:
    assert parse_fleet_power(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [("30.38万", 303_800), ("30.40万", 304_000), ("31.05万", 310_500), ("9664", 9_664), ("1,234", 1_234)],
)
def test_parse_coarse_gasoline_reads_world_top_bar(text: str, expected: int) -> None:
    assert parse_coarse_gasoline(text) == expected


@pytest.mark.parametrize("text", ["", "汽油", "--"])
def test_parse_coarse_gasoline_returns_none_on_empty_or_garbage(text: str) -> None:
    assert parse_coarse_gasoline(text) is None


@pytest.mark.parametrize(
    ("text", "hint", "balance", "cost"),
    [
        ("302939/500", None, 302_939, 500),
        ("302939/1000", None, 302_939, 1_000),
        ("304539/600", None, 304_539, 600),
        ("302239/500", 302_900, 302_239, 500),
        # 斜杠丢失：以世界顶栏粗汽油为量级先验唯一消歧
        ("309759500", 309_700, 309_759, 500),
        ("310559500", 310_500, 310_559, 500),
        # 斜杠误识为 `1`
        ("3029391000", 302_900, 302_939, 1_000),
        ("30293911000", 302_900, 302_939, 1_000),
    ],
)
def test_parse_gasoline_ratio_handles_lost_or_misread_slash(
    text: str, hint: int | None, balance: int, cost: int
) -> None:
    reading = parse_gasoline_ratio(text, balance_hint=hint)
    assert reading is not None
    assert (reading.balance, reading.cost) == (balance, cost)


@pytest.mark.parametrize(
    ("expected_cost", "cost"),
    [(500, 500), (1_500, 1_500), (None, 1_500), (1_000, 1_500)],
)
def test_parse_gasoline_ratio_ambiguous_slash_prefers_expected_cost_else_worst_case(
    expected_cost: int | None, cost: int
) -> None:
    """`3058691500` 既可能是 `305869/500`（斜杠误识为 1）也可能是 `305869/1500`（斜杠丢失）。

    期望耗量在候选内时取期望（复选框实测勾选数另行独立校验）；否则按最坏耗量（最大）保守取值。
    """
    reading = parse_gasoline_ratio("3058691500", balance_hint=305_800, expected_cost=expected_cost)
    assert reading is not None
    assert (reading.balance, reading.cost) == (305_869, cost)


@pytest.mark.parametrize(
    ("text", "hint"),
    [
        ("309759500", None),  # 无斜杠且无量级先验：无法唯一消歧，宁可失败
        ("302939/500", 900_000),  # 有斜杠但余额与粗读量级严重不符（疑似漏位误识）
        ("309759500", 900_000),  # 先验与任何候选都不吻合
        ("出征", 300_000),
        ("", 300_000),
    ],
)
def test_parse_gasoline_ratio_fails_safe_when_ambiguous(text: str, hint: int | None) -> None:
    assert parse_gasoline_ratio(text, balance_hint=hint) is None


# ---------------------------------------------------------------------------
# 三类派兵最优组合求解
# ---------------------------------------------------------------------------


def test_non_combat_picks_single_weakest_idle_fleet_costing_500() -> None:
    fleets = _fleets((2_341_000, IDLE), (1_501_600, IDLE), (900_000, MARCHING), (500_000, GARRISONED))
    result = solve_dispatch(DispatchMission(kind=DispatchKind.NON_COMBAT), fleets, gasoline=302_939)
    assert result.plan is not None
    assert result.plan.fleet_indices == (1,)
    assert result.plan.cost == 500


def test_non_combat_skips_when_no_idle_fleet_or_gasoline_below_500() -> None:
    busy = _fleets((1_000_000, MARCHING), (2_000_000, GARRISONED))
    assert solve_dispatch(DispatchMission(kind=DispatchKind.NON_COMBAT), busy, gasoline=300_000).plan is None
    idle = _fleets((1_000_000, IDLE))
    poor = solve_dispatch(DispatchMission(kind=DispatchKind.NON_COMBAT), idle, gasoline=499)
    assert poor.plan is None
    assert "汽油" in poor.reason


def test_repel_pirates_prefers_fewest_fleets_then_smallest_total_power() -> None:
    # 推荐 100万 × 115% → 门槛 115万：单队 [150万] 与 [234万] 均达标，取总战力最小的单队（保留主力）
    fleets = _fleets((2_341_000, IDLE), (1_501_600, IDLE), (800_000, IDLE))
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=1_000_000, power_margin_pct=115)
    result = solve_dispatch(mission, fleets, gasoline=300_000)
    assert result.plan is not None
    assert result.plan.fleet_indices == (1,)
    assert result.plan.total_power == 1_501_600


def test_repel_pirates_combines_minimum_fleet_count_when_no_single_fleet_suffices() -> None:
    # 门槛 200万 × 115% = 230万：单队均不足；两队组合 {80万+150万=230万} 恰达标且总战力最小
    fleets = _fleets((800_000, IDLE), (1_501_600, IDLE), (2_200_000, IDLE))
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=2_000_000, power_margin_pct=115)
    result = solve_dispatch(mission, fleets, gasoline=300_000)
    assert result.plan is not None
    assert result.plan.fleet_indices == (0, 1)
    assert result.plan.total_power == 2_301_600
    assert result.plan.cost == 1_000


def test_repel_pirates_never_touches_garrisoned_or_marching_fleets() -> None:
    # 驻防中 / 行军中舰队战力再高也绝不入选；仅空闲队不达标即跳过
    fleets = _fleets((9_000_000, GARRISONED), (9_000_000, MARCHING), (500_000, IDLE))
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=1_000_000)
    result = solve_dispatch(mission, fleets, gasoline=300_000)
    assert result.plan is None
    assert result.needs_recall is False


def test_repel_pirates_respects_gasoline_for_multi_fleet_combinations() -> None:
    fleets = _fleets((800_000, IDLE), (1_501_600, IDLE))
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=2_000_000, power_margin_pct=100)
    assert solve_dispatch(mission, fleets, gasoline=999).plan is None
    assert solve_dispatch(mission, fleets, gasoline=1_000).plan is not None


def test_repel_pirates_uses_configured_power_margin_pct() -> None:
    fleets = _fleets((1_100_000, IDLE))
    strict = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=1_000_000, power_margin_pct=115)
    loose = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=1_000_000, power_margin_pct=100)
    assert solve_dispatch(strict, fleets, gasoline=10_000).plan is None
    assert solve_dispatch(loose, fleets, gasoline=10_000).plan is not None


def test_repel_pirates_without_recommended_power_fails_safe() -> None:
    fleets = _fleets((9_000_000, IDLE))
    result = solve_dispatch(DispatchMission(kind=DispatchKind.REPEL_PIRATES), fleets, gasoline=10_000)
    assert result.plan is None
    assert "推荐战力" in result.reason


def test_louis_uses_idle_fleets_first_and_flags_recall_when_insufficient() -> None:
    mission = DispatchMission(kind=DispatchKind.LOUIS_TRACE, recommended_power=1_000_000, power_margin_pct=115)
    enough = solve_dispatch(mission, _fleets((1_200_000, IDLE), (5_000_000, GARRISONED)), gasoline=10_000)
    assert enough.plan is not None and enough.plan.fleet_indices == (0,)
    short = solve_dispatch(mission, _fleets((500_000, IDLE), (5_000_000, GARRISONED)), gasoline=10_000)
    assert short.plan is None
    assert short.needs_recall is True


# ---------------------------------------------------------------------------
# 开选队窗前的零弹窗预检（汽油硬门禁 + 已知缓存战力必打不过）
# ---------------------------------------------------------------------------


def test_precheck_skips_without_opening_fleet_select_when_coarse_gasoline_below_500() -> None:
    mission = DispatchMission(kind=DispatchKind.NON_COMBAT)
    verdict = precheck_dispatch(mission, slot_states=(IDLE,), cached_powers={}, coarse_gasoline=480)
    assert verdict.proceed is False
    assert "汽油" in verdict.reason
    assert precheck_dispatch(mission, slot_states=(IDLE,), cached_powers={}, coarse_gasoline=500).proceed is True


def test_precheck_skips_when_no_idle_fleet_on_world_bar() -> None:
    mission = DispatchMission(kind=DispatchKind.NON_COMBAT)
    verdict = precheck_dispatch(mission, slot_states=(MARCHING, GARRISONED), cached_powers={}, coarse_gasoline=300_000)
    assert verdict.proceed is False


def test_precheck_repel_skips_when_cached_idle_power_can_never_win() -> None:
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=2_000_000, power_margin_pct=115)
    verdict = precheck_dispatch(
        mission,
        slot_states=(IDLE, IDLE, GARRISONED),
        cached_powers={0: 800_000, 1: 1_000_000, 2: 9_000_000},
        coarse_gasoline=300_000,
    )
    assert verdict.proceed is False
    assert "战力" in verdict.reason


def test_precheck_repel_proceeds_when_an_idle_fleet_power_is_not_cached_yet() -> None:
    # 新空闲队（缓存未知战力）出现时必须开窗实读，不得凭旧缓存直接判负
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=2_000_000, power_margin_pct=115)
    verdict = precheck_dispatch(
        mission, slot_states=(IDLE, IDLE), cached_powers={0: 800_000}, coarse_gasoline=300_000
    )
    assert verdict.proceed is True


def test_precheck_proceeds_with_unknown_coarse_gasoline_but_never_with_known_shortage() -> None:
    mission = DispatchMission(kind=DispatchKind.NON_COMBAT)
    assert precheck_dispatch(mission, slot_states=(IDLE,), cached_powers={}, coarse_gasoline=None).proceed is True


# ---------------------------------------------------------------------------
# 会话（epoch）惰性战力缓存与诚实快照投影
# ---------------------------------------------------------------------------


def _select_snapshot(*rows: FleetSelectRow, balance: int | None = 302_939) -> FleetSelectSnapshot:
    return FleetSelectSnapshot(frame_id="f", rows=rows, gasoline_balance=balance, gasoline_cost=500)


ROW_A = FleetSelectRow(index=0, name="舰队一", power=1_501_600, state=IDLE, checkbox=CheckboxState.CHECKED)
ROW_B = FleetSelectRow(index=1, name="舰队二", power=2_341_000, state=IDLE, checkbox=CheckboxState.UNCHECKED)


def test_cache_is_fully_overwritten_by_each_fleet_select_snapshot_within_epoch() -> None:
    cache = FleetIntelCache()
    cache.overwrite_from_fleet_select("e1", _select_snapshot(ROW_A, ROW_B), now_ms=1_000)
    assert cache.powers("e1") == {0: 1_501_600, 1: 2_341_000}
    assert cache.gasoline("e1") == 302_939

    stronger = FleetSelectRow(index=0, name="舰队一", power=1_600_000, state=IDLE, checkbox=CheckboxState.CHECKED)
    cache.overwrite_from_fleet_select("e1", _select_snapshot(stronger, balance=301_000), now_ms=2_000)
    assert cache.powers("e1") == {0: 1_600_000}  # 同屏全量覆写，而非增量合并
    assert cache.gasoline("e1") == 301_000


def test_cache_auto_invalidates_on_new_epoch_and_on_explicit_invalidate() -> None:
    cache = FleetIntelCache()
    cache.overwrite_from_fleet_select("e1", _select_snapshot(ROW_A, ROW_B), now_ms=1_000)
    assert cache.powers("e2") == {}
    assert cache.gasoline("e2") is None
    assert cache.powers("e1") == {}  # 新会话一旦观测即失效，旧会话缓存不再复活

    cache.overwrite_from_fleet_select("e2", _select_snapshot(ROW_A), now_ms=3_000)
    cache.invalidate()
    assert cache.powers("e2") == {}


def test_cache_ignores_rows_whose_power_was_not_read() -> None:
    unread = FleetSelectRow(index=1, name="舰队二", power=None, state=IDLE, checkbox=CheckboxState.UNCHECKED)
    cache = FleetIntelCache()
    cache.overwrite_from_fleet_select("e1", _select_snapshot(ROW_A, unread), now_ms=1_000)
    assert cache.powers("e1") == {0: 1_501_600}


def test_snapshot_items_project_flat_current_array_with_unknown_durability_left_none() -> None:
    cache = FleetIntelCache()
    cache.overwrite_from_fleet_select("e1", _select_snapshot(ROW_A, ROW_B), now_ms=1_000)
    status = WorldFleetStatus(
        frame_id="w",
        slots=(FleetSlot(index=0, state=MARCHING, march_remaining_s=16), FleetSlot(index=1, state=IDLE)),
        coarse_gasoline=301_900,
    )
    items = build_fleet_snapshot_items(status, cache, epoch="e1")
    assert items == [
        {
            "id": "fleet-1",
            "name": "舰队一",
            "power": 1_501_600,
            "powerText": "150.16万",
            "durability": None,
            "maxDurability": None,
            "state": "行军中",
            "movement": "行军 00:16",
        },
        {
            "id": "fleet-2",
            "name": "舰队二",
            "power": 2_341_000,
            "powerText": "234.10万",
            "durability": None,
            "maxDurability": None,
            "state": "空闲中",
            "movement": None,
        },
    ]


def test_snapshot_items_leave_power_unknown_before_any_fleet_select_and_empty_without_status() -> None:
    status = WorldFleetStatus(frame_id="w", slots=(FleetSlot(index=0, state=GARRISONED),), coarse_gasoline=None)
    items = build_fleet_snapshot_items(status, FleetIntelCache(), epoch="e1")
    assert items == [
        {
            "id": "fleet-1",
            "name": "舰队一",
            "power": None,
            "powerText": "",
            "durability": None,
            "maxDurability": None,
            "state": "驻防中",
            "movement": None,
        }
    ]
    assert build_fleet_snapshot_items(None, FleetIntelCache(), epoch="e1") == []
