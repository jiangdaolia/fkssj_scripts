"""Spec #330 子工单 #343：基地核心与经济玩法模块标准只读唤醒契约行为等价回归测试。

测试接缝（Seam）：
- 各基地玩法模块（`IslandFactoryModule`、`IslandFarmModule`、`IslandResidentModule`、
  `IslandMuseumModule`、`IslandEquipModule`、`IslandPetBreedModule`、
  `IslandHomelandModule`、`IslandFloaterModule`）及其自治任务单元的公开只读方法
  `resolve_next_wakeup(view: WakeupQueryView) -> WakeupCandidate | None`。
- 以旧 `three_module_loop.resolve_earliest_*` / `compute_shortest_production_wake_at_ms`
  与显式真值用例作为独立对照基准，覆盖活跃冷却、双源取新、到期立即唤醒（`allow_immediate`）、
  配置关闭、任务暂停/降级、单建筑降级、周活动门控与空/过期冷却边界。
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    CycleLoopPolicy,
    WakeupQueryView,
    select_earliest_wakeup,
)
from backend.engine.factory_progress_bridge import (
    resolve_earliest_factory_claim_ms as resolve_bridge_factory_claim_ms,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
)
from backend.engine.modules.island.equip import IslandEquipModule
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import (
    FARM_COOLDOWN_NEXT_WAKE_AT_KEY,
    FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY,
    IslandFarmModule,
)
from backend.engine.modules.island.floater import (
    FLOATER_COOLDOWN_MS,
    IslandFloaterModule,
    align_floater_due_to_second_half_hour_ms,
)
from backend.engine.modules.island.homeland import IslandHomelandModule
from backend.engine.modules.island.museum import IslandMuseumModule
from backend.engine.modules.island.pet_breed import IslandPetBreedModule
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.three_module_loop import (
    compute_factory_independent_wake_at_ms,
    compute_shortest_production_wake_at_ms,
    resolve_earliest_equip_due_ms,
    resolve_earliest_factory_claim_ms,
    resolve_earliest_farm_due_ms,
    resolve_earliest_farm_mature_ms,
    resolve_earliest_floater_due_ms,
    resolve_earliest_homeland_workshop_due_ms,
    resolve_earliest_museum_due_ms,
    resolve_earliest_pet_breed_due_ms,
    resolve_earliest_resident_due_ms,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, 0, tzinfo=SHANGHAI_TZ).timestamp()
        * 1000
    )


def _make_ctx(
    *,
    now_ms: int,
    desired_config: dict[str, Any],
    runtime_state: dict[str, Any] | None = None,
    daily_ledger: dict[str, Any] | None = None,
) -> CycleContext:
    return CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-island-wakeup-test",
        desired_config=desired_config,
        projection=project_scheduling_config(desired_config),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger=daily_ledger or {},
        runtime_state=runtime_state or {},
    )


# ---------------------------------------------------------------------------
# Slice 1: resident / museum / homeland / floater
# ---------------------------------------------------------------------------


def test_island_resident_resolve_next_wakeup_matches_legacy() -> None:
    """`IslandResidentModule.resolve_next_wakeup` 与 `resolve_earliest_resident_due_ms` 全场景 100% 行为等价。"""
    mod = IslandResidentModule()
    now_ms = 1_765_600_000_000
    cfg_on: dict[str, Any] = {"island": {"resident": {"enabled": True, "dailyCap": 0}}}
    cfg_off: dict[str, Any] = {"island": {"resident": {"enabled": False, "dailyCap": 0}}}

    # 1. 活跃冷却（扁平与嵌套双源并存取 max，模块输出更早则与 runtime_state 取 min）
    rt_dual = {
        "cooldowns": {"island.resident:refresh_next_due_at": now_ms + 120_000},
        "moduleCooldowns": {
            "island.resident": {"refresh_next_due_at": now_ms + 240_000}
        },
    }
    ctx = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_dual)
    view = WakeupQueryView.from_context(ctx, now_ms=now_ms)
    legacy = resolve_earliest_resident_due_ms(ctx, runtime_state=rt_dual, desired_config=cfg_on, now_ms=now_ms)
    cand = mod.resolve_next_wakeup(view)
    assert legacy == now_ms + 240_000
    assert cand is not None
    assert cand.wake_at_ms == legacy
    assert cand.source == "resident_due"
    assert cand.module_id == "island.resident"
    assert cand.task_id == "island.resident:deliver"
    assert cand.allow_immediate is False

    # 2. 模块输出更早 -> 取 min(output, max(flat, nested))
    ctx.set_module_output("island.resident", SimpleNamespace(next_due_at_ms=now_ms + 90_000))
    view_out = WakeupQueryView.from_context(ctx, now_ms=now_ms)
    legacy_out = resolve_earliest_resident_due_ms(ctx, runtime_state=rt_dual, desired_config=cfg_on, now_ms=now_ms)
    cand_out = mod.resolve_next_wakeup(view_out)
    assert legacy_out == now_ms + 90_000
    assert cand_out is not None and cand_out.wake_at_ms == legacy_out

    # 3. 开关关闭 -> None
    ctx_off = _make_ctx(now_ms=now_ms, desired_config=cfg_off, runtime_state=rt_dual)
    assert resolve_earliest_resident_due_ms(ctx_off, runtime_state=rt_dual, desired_config=cfg_off, now_ms=now_ms) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_off, now_ms=now_ms)) is None

    # 4. 当日完成数达有效上限（dailyCap=0 -> 默认 40；显式 dailyCap=15 -> 15）-> None
    ctx_cap40 = _make_ctx(
        now_ms=now_ms,
        desired_config=cfg_on,
        runtime_state=rt_dual,
        daily_ledger={"residentOrdersCompleted": 40},
    )
    assert resolve_earliest_resident_due_ms(ctx_cap40, runtime_state=rt_dual, desired_config=cfg_on, now_ms=now_ms) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_cap40, now_ms=now_ms)) is None

    cfg_cap15: dict[str, Any] = {"island": {"resident": {"enabled": True, "dailyCap": 15}}}
    ctx_cap15 = _make_ctx(
        now_ms=now_ms,
        desired_config=cfg_cap15,
        runtime_state=rt_dual,
        daily_ledger={"residentOrdersCompleted": 15},
    )
    assert resolve_earliest_resident_due_ms(ctx_cap15, runtime_state=rt_dual, desired_config=cfg_cap15, now_ms=now_ms) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_cap15, now_ms=now_ms)) is None

    # 5. 暂停 / 降级 / 策略白名单阻断 / 过期冷却 / 空冷却 -> None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, paused_task_ids=("island.resident:deliver",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, degraded_task_ids=("island.resident:deliver",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx, now_ms=now_ms, cycle_loop_policy=CycleLoopPolicy(allowed_module_ids=("island.farm",))
        )
    ) is None
    rt_expired = {"cooldowns": {"island.resident:refresh_next_due_at": now_ms - 1_000}}
    ctx_exp = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_expired)
    assert resolve_earliest_resident_due_ms(ctx_exp, runtime_state=rt_expired, desired_config=cfg_on, now_ms=now_ms) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_exp, now_ms=now_ms)) is None
    ctx_empty = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state={})
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_empty, now_ms=now_ms)) is None


def test_island_museum_resolve_next_wakeup_matches_legacy() -> None:
    """`IslandMuseumModule.resolve_next_wakeup` 与 `resolve_earliest_museum_due_ms` 全场景 100% 行为等价。"""
    mod = IslandMuseumModule()
    now_ms = 1_765_600_000_000
    cfg_on: dict[str, Any] = {"island": {"museum": {"enabled": True}}}
    cfg_off: dict[str, Any] = {"island": {"museum": {"enabled": False}}}
    rt = {
        "cooldowns": {"island.museum:explore_next_due_at": now_ms + 300_000},
        "moduleCooldowns": {"island.museum": {"explore_next_due_at": now_ms + 600_000}},
    }

    ctx = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt)
    legacy = resolve_earliest_museum_due_ms(ctx, runtime_state=rt, desired_config=cfg_on, now_ms=now_ms)
    cand = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx, now_ms=now_ms))
    assert legacy == now_ms + 600_000
    assert cand is not None
    assert cand.wake_at_ms == legacy
    assert cand.source == "museum_due"
    assert cand.module_id == "island.museum"
    assert cand.task_id == "island.museum:explore"

    # 模块输出更早
    ctx.set_module_output("island.museum:explore", SimpleNamespace(next_due_at_ms=now_ms + 180_000))
    legacy_out = resolve_earliest_museum_due_ms(ctx, runtime_state=rt, desired_config=cfg_on, now_ms=now_ms)
    cand_out = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx, now_ms=now_ms))
    assert legacy_out == now_ms + 180_000
    assert cand_out is not None and cand_out.wake_at_ms == legacy_out

    # 关闭 / 暂停 / 降级 / 空冷却
    ctx_off = _make_ctx(now_ms=now_ms, desired_config=cfg_off, runtime_state=rt)
    assert resolve_earliest_museum_due_ms(ctx_off, runtime_state=rt, desired_config=cfg_off, now_ms=now_ms) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_off, now_ms=now_ms)) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, paused_task_ids=("island.museum:explore",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, degraded_task_ids=("island.museum:explore",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(_make_ctx(now_ms=now_ms, desired_config=cfg_on), now_ms=now_ms)
    ) is None


def test_island_homeland_resolve_next_wakeup_matches_legacy() -> None:
    """`IslandHomelandModule.resolve_next_wakeup` 与 `resolve_earliest_homeland_workshop_due_ms` 全场景 100% 行为等价。"""
    mod = IslandHomelandModule()
    now_ms = 1_765_600_000_000
    cfg_on: dict[str, Any] = {
        "island": {"homeland": {"enabled": True, "workshop": {"enabled": True}}}
    }
    cfg_sub_off: dict[str, Any] = {
        "island": {"homeland": {"enabled": True, "workshop": {"enabled": False}}}
    }
    cfg_top_off: dict[str, Any] = {
        "island": {"homeland": {"enabled": False, "workshop": {"enabled": True}}}
    }
    rt = {
        "cooldowns": {"island.homeland:workshop_next_due_at": now_ms + 900_000},
        "moduleCooldowns": {
            "island.homeland": {"workshop_next_due_at": now_ms + 1_200_000}
        },
    }

    ctx = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt)
    legacy = resolve_earliest_homeland_workshop_due_ms(
        ctx, runtime_state=rt, desired_config=cfg_on, now_ms=now_ms
    )
    cand = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx, now_ms=now_ms))
    assert legacy == now_ms + 1_200_000
    assert cand is not None
    assert cand.wake_at_ms == legacy
    assert cand.source == "homeland_workshop_due"
    assert cand.module_id == "island.homeland"
    assert cand.task_id == "island.homeland:workshop"

    # 模块输出更早
    ctx.set_module_output("island.homeland:workshop", SimpleNamespace(next_due_at_ms=now_ms + 450_000))
    legacy_out = resolve_earliest_homeland_workshop_due_ms(
        ctx, runtime_state=rt, desired_config=cfg_on, now_ms=now_ms
    )
    cand_out = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx, now_ms=now_ms))
    assert legacy_out == now_ms + 450_000
    assert cand_out is not None and cand_out.wake_at_ms == legacy_out

    # 任一开关关闭 -> None
    for off_cfg in (cfg_sub_off, cfg_top_off):
        ctx_off = _make_ctx(now_ms=now_ms, desired_config=off_cfg, runtime_state=rt)
        assert resolve_earliest_homeland_workshop_due_ms(
            ctx_off, runtime_state=rt, desired_config=off_cfg, now_ms=now_ms
        ) is None
        assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_off, now_ms=now_ms)) is None

    # 暂停 / 降级 / 空冷却
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, paused_task_ids=("island.homeland:workshop",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, degraded_task_ids=("island.homeland:workshop",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(_make_ctx(now_ms=now_ms, desired_config=cfg_on), now_ms=now_ms)
    ) is None


def test_island_floater_resolve_next_wakeup_matches_legacy() -> None:
    """`IslandFloaterModule.resolve_next_wakeup` 与 `resolve_earliest_floater_due_ms` 全场景 100% 行为等价。"""
    mod = IslandFloaterModule()
    now_ms = 1_765_600_000_000
    cfg_on: dict[str, Any] = {"gather": {"floater": True}}
    cfg_off: dict[str, Any] = {"gather": {"floater": False}}

    # 1. 优先按 floaterLastScannedAt + 3h 对齐后半小时（独立循环与最短生产唤醒策略均生效）
    last_scanned = now_ms - 60_000
    expected_aligned = align_floater_due_to_second_half_hour_ms(last_scanned + FLOATER_COOLDOWN_MS)
    rt_scanned = {"floaterLastScannedAt": last_scanned, "floaterNextDueAt": now_ms + 30_000}
    ctx = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_scanned)
    legacy = resolve_earliest_floater_due_ms(ctx, runtime_state=rt_scanned, desired_config=cfg_on, now_ms=now_ms)
    cand = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, independent_module_loops=True)
    )
    assert legacy == expected_aligned
    assert cand is not None
    assert cand.wake_at_ms == legacy
    assert cand.source == "floater_due"
    assert cand.module_id == "island.floater"
    assert cand.task_id == "island.floater:scan"

    shortest_policy = CycleLoopPolicy(
        independent_module_loops=False,
        use_shortest_production_wakeup=True,
    )
    cand_shortest = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx,
            now_ms=now_ms,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
        )
    )
    assert cand_shortest is not None and cand_shortest.wake_at_ms == legacy

    # 默认 5~10 分钟随机休眠分支（cycle_loop_policy=None 且 independent_module_loops=False）不介入生产唤醒
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, independent_module_loops=False)
    ) is None

    # 2. 无 floaterLastScannedAt 时回退 floaterNextDueAt 并对齐后半小时
    rt_next = {"floaterNextDueAt": now_ms + 1_800_000}
    ctx_next = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_next)
    legacy_next = resolve_earliest_floater_due_ms(ctx_next, runtime_state=rt_next, desired_config=cfg_on, now_ms=now_ms)
    cand_next = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_next, now_ms=now_ms, independent_module_loops=True)
    )
    assert cand_next is not None and cand_next.wake_at_ms == legacy_next

    # 3. 模块输出（支持 island.floater:scan 或 island.floater）更早时取 min
    ctx.set_module_output("island.floater", SimpleNamespace(next_due_at_ms=now_ms + 120_000))
    legacy_out = resolve_earliest_floater_due_ms(ctx, runtime_state=rt_scanned, desired_config=cfg_on, now_ms=now_ms)
    cand_out = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, independent_module_loops=True)
    )
    assert legacy_out == now_ms + 120_000
    assert cand_out is not None and cand_out.wake_at_ms == legacy_out

    # 4. 关闭 / 暂停 / 降级 / 空冷却 -> None
    ctx_off = _make_ctx(now_ms=now_ms, desired_config=cfg_off, runtime_state=rt_scanned)
    assert resolve_earliest_floater_due_ms(ctx_off, runtime_state=rt_scanned, desired_config=cfg_off, now_ms=now_ms) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_off, now_ms=now_ms, independent_module_loops=True)
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx, now_ms=now_ms, paused_task_ids=("island.floater:scan",), independent_module_loops=True
        )
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx, now_ms=now_ms, degraded_task_ids=("island.floater:scan",), independent_module_loops=True
        )
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            _make_ctx(now_ms=now_ms, desired_config=cfg_on),
            now_ms=now_ms,
            independent_module_loops=True,
        )
    ) is None


# ---------------------------------------------------------------------------
# Slice 2: equip / pet_breed (with weekly gating & dailyBreed)
# ---------------------------------------------------------------------------


def test_island_equip_resolve_next_wakeup_matches_legacy() -> None:
    """`IslandEquipModule.resolve_next_wakeup` 与 `resolve_earliest_equip_due_ms` 全场景 100% 行为等价。"""
    mod = IslandEquipModule()
    # 2026-12-18 周五（装备周活动日）10:00，2026-12-16 周三（非活动日）10:00
    fri_10 = _shanghai_ms(2026, 12, 18, 10, 0)
    wed_10 = _shanghai_ms(2026, 12, 16, 10, 0)

    cfg_plain: dict[str, Any] = {
        "island": {"equip": {"enabled": True, "collect": True, "make": True}},
        "activity": {"weekly": {"enabled": False}},
    }
    cfg_weekly: dict[str, Any] = {
        "island": {"equip": {"enabled": True, "collect": True, "make": True}},
        "activity": {
            "weekly": {
                "enabled": True,
                "equipment": {"enabled": True, "timeRange": {"start": "08:00", "end": "22:00"}},
            }
        },
    }
    cfg_off: dict[str, Any] = {
        "island": {"equip": {"enabled": True, "collect": False, "make": False}},
    }

    # 1. 普通活跃冷却（周活动关闭）
    rt_active = {"cooldowns": {"island.equip:forge_next_due_at": fri_10 + 180_000}}
    ctx = _make_ctx(now_ms=fri_10, desired_config=cfg_plain, runtime_state=rt_active)
    legacy = resolve_earliest_equip_due_ms(ctx, runtime_state=rt_active, desired_config=cfg_plain, now_ms=fri_10)
    cand = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx, now_ms=fri_10))
    assert legacy == fri_10 + 180_000
    assert cand is not None
    assert cand.wake_at_ms == legacy
    assert cand.source == "equip_due"
    assert cand.module_id == "island.equip"
    assert cand.task_id == "island.equip:forge"

    # 2. 周活动抑制态（周三非周五活动日）-> 返回下次周五活动窗口开启时刻
    ctx_wed = _make_ctx(now_ms=wed_10, desired_config=cfg_weekly, runtime_state={})
    legacy_sup = resolve_earliest_equip_due_ms(
        ctx_wed, runtime_state={}, desired_config=cfg_weekly, now_ms=wed_10
    )
    cand_sup = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_wed, now_ms=wed_10))
    assert legacy_sup is not None and legacy_sup > wed_10
    assert cand_sup is not None and cand_sup.wake_at_ms == legacy_sup

    # 3. 冷却恰好等于 weekly_aligned_due_at -> 解除对齐阻塞返回 None
    rt_aligned = {
        "cooldowns": {
            "island.equip:forge_next_due_at": fri_10 + 300_000,
            "island.equip:weekly_aligned_due_at": fri_10 + 300_000,
        }
    }
    ctx_al = _make_ctx(now_ms=fri_10, desired_config=cfg_plain, runtime_state=rt_aligned)
    assert resolve_earliest_equip_due_ms(ctx_al, runtime_state=rt_aligned, desired_config=cfg_plain, now_ms=fri_10) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_al, now_ms=fri_10)) is None

    # 4. 周五窗口内但锻造到期跨过 22:00 窗口结束 -> 自动顺延至下周五窗口开始
    fri_21 = _shanghai_ms(2026, 12, 18, 21, 0)
    rt_post_win = {"cooldowns": {"island.equip:forge_next_due_at": _shanghai_ms(2026, 12, 18, 23, 0)}}
    ctx_pw = _make_ctx(now_ms=fri_21, desired_config=cfg_weekly, runtime_state=rt_post_win)
    legacy_pw = resolve_earliest_equip_due_ms(
        ctx_pw, runtime_state=rt_post_win, desired_config=cfg_weekly, now_ms=fri_21
    )
    cand_pw = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_pw, now_ms=fri_21))
    assert legacy_pw is not None and legacy_pw > _shanghai_ms(2026, 12, 18, 23, 0)
    assert cand_pw is not None and cand_pw.wake_at_ms == legacy_pw

    # 5. collect=False & make=False / 暂停 / 降级 / 空冷却 -> None
    ctx_off = _make_ctx(now_ms=fri_10, desired_config=cfg_off, runtime_state=rt_active)
    assert resolve_earliest_equip_due_ms(ctx_off, runtime_state=rt_active, desired_config=cfg_off, now_ms=fri_10) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_off, now_ms=fri_10)) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=fri_10, paused_task_ids=("island.equip:forge",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=fri_10, degraded_task_ids=("island.equip:forge",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(_make_ctx(now_ms=fri_10, desired_config=cfg_plain), now_ms=fri_10)
    ) is None


def test_island_pet_breed_resolve_next_wakeup_matches_legacy() -> None:
    """`IslandPetBreedModule.resolve_next_wakeup` 与 `resolve_earliest_pet_breed_due_ms` 全场景 100% 行为等价。"""
    mod = IslandPetBreedModule()
    # 2026-12-15 周二（海兽周活动日），2026-12-16 周三（非海兽活动日）
    tue_10 = _shanghai_ms(2026, 12, 15, 10, 0)
    tue_21 = _shanghai_ms(2026, 12, 15, 21, 0)
    wed_10 = _shanghai_ms(2026, 12, 16, 10, 0)

    cfg_plain: dict[str, Any] = {
        "island": {"pet": {"enabled": True, "claim": True, "breed": True, "dailyBreed": False}},
        "activity": {"weekly": {"enabled": False}},
    }
    cfg_weekly_no_daily: dict[str, Any] = {
        "island": {"pet": {"enabled": True, "claim": True, "breed": True, "dailyBreed": False}},
        "activity": {
            "weekly": {
                "enabled": True,
                "pet": {"enabled": True, "timeRange": {"start": "08:00", "end": "22:00"}},
            }
        },
    }
    cfg_weekly_daily: dict[str, Any] = {
        "island": {"pet": {"enabled": True, "claim": True, "breed": True, "dailyBreed": True}},
        "activity": {
            "weekly": {
                "enabled": True,
                "pet": {"enabled": True, "timeRange": {"start": "08:00", "end": "22:00"}},
            }
        },
    }

    # 1. 普通活跃冷却（周活动关闭）
    rt_active = {"cooldowns": {"island.pet.breed:breed_next_due_at": tue_10 + 360_000}}
    ctx = _make_ctx(now_ms=tue_10, desired_config=cfg_plain, runtime_state=rt_active)
    legacy = resolve_earliest_pet_breed_due_ms(ctx, runtime_state=rt_active, desired_config=cfg_plain, now_ms=tue_10)
    cand = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx, now_ms=tue_10))
    assert legacy == tue_10 + 360_000
    assert cand is not None
    assert cand.wake_at_ms == legacy
    assert cand.source == "pet_breed_due"
    assert cand.module_id == "island.pet.breed"
    assert cand.task_id == "island.pet.breed:breed"

    # 2. 抑制态且未开启 dailyBreed -> 直接按周活动抑制唤醒时刻返回
    ctx_sup1 = _make_ctx(now_ms=wed_10, desired_config=cfg_weekly_no_daily, runtime_state={})
    legacy_sup1 = resolve_earliest_pet_breed_due_ms(
        ctx_sup1, runtime_state={}, desired_config=cfg_weekly_no_daily, now_ms=wed_10
    )
    cand_sup1 = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_sup1, now_ms=wed_10))
    assert legacy_sup1 is not None and legacy_sup1 > wed_10
    assert cand_sup1 is not None and cand_sup1.wake_at_ms == legacy_sup1

    # 3. 抑制态 + dailyBreed=True 且今日未完成 + 有更早冷却 -> 取 min(raw_sup_due, suppressed_wake)
    rt_sup_cd = {"cooldowns": {"island.pet.breed:breed_next_due_at": wed_10 + 180_000}}
    ctx_sup2 = _make_ctx(now_ms=wed_10, desired_config=cfg_weekly_daily, runtime_state=rt_sup_cd)
    legacy_sup2 = resolve_earliest_pet_breed_due_ms(
        ctx_sup2, runtime_state=rt_sup_cd, desired_config=cfg_weekly_daily, now_ms=wed_10
    )
    cand_sup2 = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_sup2, now_ms=wed_10))
    assert legacy_sup2 == wed_10 + 180_000
    assert cand_sup2 is not None and cand_sup2.wake_at_ms == legacy_sup2

    # 4. 抑制态 + dailyBreed=True 且今日未完成，但冷却标记为 suppressed_idle 对齐 -> 解除阻塞返回 None
    rt_sup_idle = {
        "cooldowns": {
            "island.pet.breed:breed_next_due_at": wed_10 + 600_000,
            "island.pet.breed:weekly_aligned_due_at": wed_10 + 600_000,
        },
        "petBreedSnapshot": {"weeklyAlignedMode": "suppressed_idle"},
    }
    ctx_sup_idle = _make_ctx(now_ms=wed_10, desired_config=cfg_weekly_daily, runtime_state=rt_sup_idle)
    assert resolve_earliest_pet_breed_due_ms(
        ctx_sup_idle, runtime_state=rt_sup_idle, desired_config=cfg_weekly_daily, now_ms=wed_10
    ) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_sup_idle, now_ms=wed_10)) is None

    # 5. 抑制态 + dailyBreed=True 且今日已完成 -> 按次日/下次窗口 suppressed_wake 返回
    ledger_done = {
        "dayKey": "2026-12-16",
        "moduleStates": {
            "island.pet.breed": {"dailyBreedDate": "2026-12-16", "dailyBreedDone": True}
        },
    }
    ctx_sup_done = _make_ctx(
        now_ms=wed_10,
        desired_config=cfg_weekly_daily,
        runtime_state={},
        daily_ledger=ledger_done,
    )
    legacy_sup_done = resolve_earliest_pet_breed_due_ms(
        ctx_sup_done, runtime_state={}, desired_config=cfg_weekly_daily, now_ms=wed_10
    )
    cand_sup_done = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_sup_done, now_ms=wed_10))
    assert legacy_sup_done is not None and legacy_sup_done > wed_10
    assert cand_sup_done is not None and cand_sup_done.wake_at_ms == legacy_sup_done

    # 6. 周二活动窗内但到期越过 22:00 窗尾 -> post_window_wake 对齐
    rt_post = {"cooldowns": {"island.pet.breed:breed_next_due_at": _shanghai_ms(2026, 12, 15, 23, 0)}}
    ctx_post = _make_ctx(now_ms=tue_21, desired_config=cfg_weekly_no_daily, runtime_state=rt_post)
    legacy_post = resolve_earliest_pet_breed_due_ms(
        ctx_post, runtime_state=rt_post, desired_config=cfg_weekly_no_daily, now_ms=tue_21
    )
    cand_post = mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_post, now_ms=tue_21))
    assert legacy_post is not None and legacy_post > _shanghai_ms(2026, 12, 15, 23, 0)
    assert cand_post is not None and cand_post.wake_at_ms == legacy_post

    # 7. 关闭 / 暂停 / 降级 / 空冷却 -> None
    cfg_off: dict[str, Any] = {"island": {"pet": {"enabled": False}}}
    ctx_off = _make_ctx(now_ms=tue_10, desired_config=cfg_off, runtime_state=rt_active)
    assert resolve_earliest_pet_breed_due_ms(ctx_off, runtime_state=rt_active, desired_config=cfg_off, now_ms=tue_10) is None
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_off, now_ms=tue_10)) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=tue_10, paused_task_ids=("island.pet.breed:breed",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=tue_10, degraded_task_ids=("island.pet.breed:breed",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(_make_ctx(now_ms=tue_10, desired_config=cfg_plain), now_ms=tue_10)
    ) is None


# ---------------------------------------------------------------------------
# Slice 3: farm (independent / shortest / default / allow_immediate / gates)
# ---------------------------------------------------------------------------


def test_island_farm_resolve_next_wakeup_matches_legacy_all_modes() -> None:
    """`IslandFarmModule.resolve_next_wakeup` 在独立循环、最短生产唤醒（含即时早醒）与默认模式下与旧逻辑 100% 等价。"""
    mod = IslandFarmModule()
    now_ms = 1_800_000_000_000
    cfg_on: dict[str, Any] = {
        "island": {"farm": {"enabled": True, "harvest": True, "plantingEnabled": True}}
    }
    cfg_half_off: dict[str, Any] = {
        "island": {"farm": {"enabled": True, "harvest": True, "plantingEnabled": False}}
    }
    cfg_off: dict[str, Any] = {"island": {"farm": {"enabled": False}}}

    # 1. independent_module_loops=True：校验持久化冷却、30 分钟单查上限与 cfg_changed 穿透
    rt_long = {
        "farmPlots": {
            "1": {"plotIndex": 1, "crop": "玉米", "plantedAt": now_ms, "matureAt": now_ms + 3_600_000}
        }
    }
    ctx_long = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_long)
    legacy_indep = resolve_earliest_farm_due_ms(
        ctx_long, runtime_state=rt_long, desired_config=cfg_on, now_ms=now_ms
    )
    cand_indep = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_long, now_ms=now_ms, independent_module_loops=True)
    )
    assert legacy_indep == now_ms + 1_800_000
    assert cand_indep is not None
    assert cand_indep.wake_at_ms == legacy_indep
    assert cand_indep.source == "farm_shortest"
    assert cand_indep.module_id == "island.farm"
    assert cand_indep.task_id == "island.farm:replant"
    assert cand_indep.allow_immediate is False

    # 持久化配置指纹不一致 -> cfg_changed 穿透返回 None
    rt_bad_sig = {
        "cooldowns": {
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_AT_KEY}": now_ms + 600_000,
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY}": 999_999_999,
        }
    }
    ctx_bad_sig = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_bad_sig)
    assert resolve_earliest_farm_due_ms(
        ctx_bad_sig, runtime_state=rt_bad_sig, desired_config=cfg_on, now_ms=now_ms
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_bad_sig, now_ms=now_ms, independent_module_loops=True)
    ) is None

    # 2. use_shortest_production_wakeup=True：第 1 波处于 +2 分钟缓冲期内，精准取 +1 分钟唤醒
    rt_buf = {
        "farmPlots": {
            "1": {"plotIndex": 1, "crop": "小麦", "plantedAt": now_ms - 360_000, "matureAt": now_ms - 60_000},
            "2": {"plotIndex": 2, "crop": "玉米", "plantedAt": now_ms - 60_000, "matureAt": now_ms + 900_000},
        }
    }
    ctx_buf = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_buf)
    shortest_policy = CycleLoopPolicy(
        independent_module_loops=False,
        use_shortest_production_wakeup=True,
    )
    legacy_mature = resolve_earliest_farm_mature_ms(ctx_buf, runtime_state=rt_buf, now_ms=now_ms)
    legacy_wake, legacy_src = compute_shortest_production_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=None,
        earliest_farm_ms=legacy_mature,
    )
    cand_buf = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx_buf,
            now_ms=now_ms,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
        )
    )
    assert legacy_wake == now_ms + 60_000
    assert legacy_src == "farm_shortest"
    assert cand_buf is not None
    assert cand_buf.wake_at_ms == legacy_wake
    assert cand_buf.source == "farm_shortest"
    assert cand_buf.allow_immediate is False

    # 3. use_shortest_production_wakeup=True：农田阶段完成后、本波结束前刚刚到期 -> farm_due_now + allow_immediate=True
    stage_done = now_ms - 30_000
    # mature_ms + 120_000 == now_ms - 10_000 -> 位于 (stage_done, now_ms] 区间内
    rt_just_due = {
        "farmPlots": {
            "1": {"plotIndex": 1, "crop": "小麦", "plantedAt": now_ms - 400_000, "matureAt": now_ms - 130_000}
        }
    }
    ctx_due = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_just_due)
    legacy_due_mature = resolve_earliest_farm_mature_ms(
        ctx_due, runtime_state=rt_just_due, now_ms=stage_done
    )
    legacy_due_wake, legacy_due_src = compute_shortest_production_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=None,
        earliest_farm_ms=legacy_due_mature,
        farm_stage_completed_at_ms=stage_done,
    )
    cand_due = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx_due,
            now_ms=now_ms,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
            farm_stage_completed_at_ms=stage_done,
        )
    )
    assert legacy_due_wake == now_ms
    assert legacy_due_src == "farm_due_now"
    assert cand_due is not None
    assert cand_due.wake_at_ms == now_ms
    assert cand_due.source == "farm_due_now"
    assert cand_due.allow_immediate is True

    # 4. 默认分支（policy=None）：保留真实成熟 + 2 分钟（不施加 30 分钟单查上限）
    cand_default = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_long, now_ms=now_ms, independent_module_loops=False)
    )
    assert cand_default is not None
    assert cand_default.wake_at_ms == now_ms + 3_600_000 + 120_000
    assert cand_default.source == "farm_shortest"

    # 5. 配置关闭 / 双向联动关闭 / 单建筑「农田」降级 / 任务暂停 / 任务降级 / 空台账 -> None
    for off_cfg in (cfg_off, cfg_half_off):
        ctx_off = _make_ctx(now_ms=now_ms, desired_config=off_cfg, runtime_state=rt_buf)
        assert mod.resolve_next_wakeup(
            WakeupQueryView.from_context(ctx_off, now_ms=now_ms, independent_module_loops=True)
        ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_buf, now_ms=now_ms, degraded_buildings=("农田",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_buf, now_ms=now_ms, paused_task_ids=("island.farm:replant",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx_buf, now_ms=now_ms, degraded_task_ids=("island.farm:replant",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(_make_ctx(now_ms=now_ms, desired_config=cfg_on), now_ms=now_ms)
    ) is None


# ---------------------------------------------------------------------------
# Slice 4: factory (default / shortest / independent / allow_immediate / gates)
# ---------------------------------------------------------------------------


def _make_factory_state(
    *,
    now_ms: int,
    buildings: dict[str, BuildingQueueState],
    calibrated: bool = True,
    dirty_reason: str | None = None,
    min_next_visit_at_ms: int | None = None,
) -> AccountFactoryProgressState:
    return AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(day_key="2026-12-18"),
        dynamic=FactoryDynamicProgress(
            calibrated=calibrated,
            buildings=buildings,
            last_full_calibration_ms=now_ms,
            dirty_reason=dirty_reason,
            min_next_visit_at_ms=min_next_visit_at_ms,
        ),
    )


def test_island_factory_resolve_next_wakeup_matches_legacy_all_modes() -> None:
    """`IslandFactoryModule.resolve_next_wakeup` 在默认、最短生产（含即时早醒）与独立循环模式下与旧逻辑 100% 等价。"""
    mod = IslandFactoryModule()
    now_ms = 1_800_000_000_000
    cfg_on: dict[str, Any] = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "disabledFactories": ["服装厂"],
            }
        }
    }
    cfg_off: dict[str, Any] = {"island": {"factory": {"enabled": False}}}

    # 1. 默认分支（policy=None）：过滤禁用建筑（别名规范化）与降级建筑，且不截断 45 分钟唤醒
    ctx = _make_ctx(now_ms=now_ms, desired_config=cfg_on)
    ctx.factory_progress_state = _make_factory_state(
        now_ms=now_ms,
        buildings={
            "服装作坊": BuildingQueueState(
                official_name="服装作坊",
                queue_slots=("皮衣",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=now_ms + 10 * 60_000,
            ),
            "建材厂": BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=now_ms + 8 * 60_000,
            ),
            "金属厂": BuildingQueueState(
                official_name="金属厂",
                queue_slots=("铁锭",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=now_ms + 45 * 60_000,
            ),
        },
    )
    legacy_def = resolve_bridge_factory_claim_ms(
        ctx,
        now_ms=now_ms,
        disabled_factories=("服装厂",),
        degraded_buildings=("建材厂",),
    )
    cand_def = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx,
            now_ms=now_ms,
            degraded_buildings=("建材厂",),
            independent_module_loops=False,
        )
    )
    assert legacy_def == now_ms + 45 * 60_000
    assert cand_def is not None
    assert cand_def.wake_at_ms == legacy_def
    assert cand_def.source == "factory_shortest"
    assert cand_def.module_id == "island.factory"
    assert cand_def.task_id == "island.factory:produce"
    assert cand_def.allow_immediate is False

    # 2. 默认分支下未校准 / 标脏 / 空队列 -> None
    for state_bad in (
        _make_factory_state(
            now_ms=now_ms,
            calibrated=False,
            buildings={
                "材料厂": BuildingQueueState(
                    official_name="材料厂",
                    queue_slots=("绳子",),
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + 600_000,
                )
            },
        ),
        _make_factory_state(
            now_ms=now_ms,
            dirty_reason="human_yield",
            buildings={
                "材料厂": BuildingQueueState(
                    official_name="材料厂",
                    queue_slots=("绳子",),
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + 600_000,
                )
            },
        ),
        _make_factory_state(
            now_ms=now_ms,
            buildings={
                "材料厂": BuildingQueueState(
                    official_name="材料厂",
                    queue_slots=(),
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + 600_000,
                )
            },
        ),
    ):
        ctx_bad = _make_ctx(now_ms=now_ms, desired_config=cfg_on)
        ctx_bad.factory_progress_state = state_bad
        assert resolve_bridge_factory_claim_ms(ctx_bad, now_ms=now_ms) is None
        assert mod.resolve_next_wakeup(
            WakeupQueryView.from_context(ctx_bad, now_ms=now_ms, independent_module_loops=False)
        ) is None

    # 3. independent_module_loops=True：45 分钟队列受 30 分钟单查上限约束（与 compute_factory_independent_wake_at_ms 一致）
    legacy_indep_wake, legacy_indep_src = compute_factory_independent_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=legacy_def,
    )
    cand_indep = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx,
            now_ms=now_ms,
            degraded_buildings=("建材厂",),
            independent_module_loops=True,
        )
    )
    assert legacy_indep_wake == now_ms + 1_800_000
    assert legacy_indep_src == "factory_shortest"
    assert cand_indep is not None
    assert cand_indep.wake_at_ms == legacy_indep_wake
    assert cand_indep.source == "factory_shortest"

    # 4. use_shortest_production_wakeup=True：5 分钟 min_next_visit_at_ms 底线生效
    shortest_policy = CycleLoopPolicy(
        independent_module_loops=False,
        use_shortest_production_wakeup=True,
    )
    t_now_4m = now_ms + 240_000
    ctx_floor = _make_ctx(now_ms=t_now_4m, desired_config=cfg_on)
    ctx_floor.factory_progress_state = _make_factory_state(
        now_ms=now_ms,
        min_next_visit_at_ms=now_ms + 300_000,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=now_ms + 210_000,
            )
        },
    )
    legacy_floor = resolve_bridge_factory_claim_ms(ctx_floor, now_ms=t_now_4m)
    cand_floor = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx_floor,
            now_ms=t_now_4m,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
        )
    )
    assert legacy_floor == now_ms + 300_000
    assert cand_floor is not None
    assert cand_floor.wake_at_ms == legacy_floor
    assert cand_floor.source == "factory_shortest"

    # 5. use_shortest_production_wakeup=True：采补阶段期间刚到期 -> factory_due_now + allow_immediate=True
    anchor_done = now_ms - 60_000
    ctx_imm = _make_ctx(now_ms=now_ms, desired_config=cfg_on)
    ctx_imm.factory_progress_state = _make_factory_state(
        now_ms=anchor_done,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=anchor_done,
                next_claim_at_ms=now_ms - 30_000,
            )
        },
    )
    legacy_imm_claim = resolve_bridge_factory_claim_ms(ctx_imm, now_ms=anchor_done)
    legacy_imm_wake, legacy_imm_src = compute_shortest_production_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=legacy_imm_claim,
        anchor_stage_completed_at_ms=anchor_done,
    )
    cand_imm = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx_imm,
            now_ms=now_ms,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
            anchor_stage_completed_at_ms=anchor_done,
        )
    )
    assert legacy_imm_wake == now_ms
    assert legacy_imm_src == "factory_due_now"
    assert cand_imm is not None
    assert cand_imm.wake_at_ms == now_ms
    assert cand_imm.source == "factory_due_now"
    assert cand_imm.allow_immediate is True

    # 6. use_shortest_production_wakeup=True 无账本时兜底读取 produce_out 与 moduleCooldowns
    ctx_out = _make_ctx(now_ms=now_ms, desired_config=cfg_on)
    ctx_out.set_output("island.factory:produce", {"nextWakeupMs": now_ms + 120_000})
    legacy_out = resolve_earliest_factory_claim_ms(ctx_out)
    cand_out = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx_out,
            now_ms=now_ms,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
        )
    )
    assert legacy_out == now_ms + 120_000
    assert cand_out is not None and cand_out.wake_at_ms == legacy_out

    rt_cd = {"moduleCooldowns": {"island.factory": {"nextClaimAt": now_ms + 240_000}}}
    ctx_cd = _make_ctx(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_cd)
    legacy_cd = resolve_earliest_factory_claim_ms(ctx_cd, runtime_state=rt_cd)
    cand_cd = mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx_cd,
            now_ms=now_ms,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
        )
    )
    assert legacy_cd == now_ms + 240_000
    assert cand_cd is not None and cand_cd.wake_at_ms == legacy_cd

    # 7. 关闭 / 暂停 / 降级 / 策略白名单阻断 -> None
    ctx_off = _make_ctx(now_ms=now_ms, desired_config=cfg_off)
    ctx_off.factory_progress_state = ctx.factory_progress_state
    assert mod.resolve_next_wakeup(WakeupQueryView.from_context(ctx_off, now_ms=now_ms)) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, paused_task_ids=("island.factory:produce",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(ctx, now_ms=now_ms, degraded_task_ids=("island.factory:produce",))
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx, now_ms=now_ms, cycle_loop_policy=CycleLoopPolicy(allowed_module_ids=("island.farm",))
        )
    ) is None


def test_island_package_has_no_three_module_loop_imports() -> None:
    """#343 契约守护：基地玩法域 `backend/engine/modules/island/` 不再依赖集中式 `three_module_loop.py`。"""
    import ast
    from pathlib import Path

    island_dir = Path("backend/engine/modules/island")
    offenders: list[str] = []
    for py_file in sorted(island_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "three_module_loop" in node.module:
                offenders.append(f"{py_file}:{node.lineno} -> {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "three_module_loop" in alias.name:
                        offenders.append(f"{py_file}:{node.lineno} -> {alias.name}")
    assert offenders == []


def test_all_eight_island_modules_aggregate_min_and_farm_output_precedence() -> None:
    """8 个基地模块同时汇总严格取 `min(...)`，暂停/禁用最早者自动切换至次早者，并覆盖农田晶格与跳过门禁优先级。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    cfg: dict[str, Any] = {
        "island": {
            "factory": {"enabled": True, "gain": True, "produce": True},
            "farm": {"enabled": True, "harvest": True, "plantingEnabled": True},
            "resident": {"enabled": True, "dailyCap": 0},
            "museum": {"enabled": True},
            "equip": {"enabled": True, "collect": True, "make": True},
            "pet": {"enabled": True, "claim": True, "breed": True},
            "homeland": {"enabled": True, "workshop": {"enabled": True}},
        },
        "gather": {"floater": True},
        "activity": {"weekly": {"enabled": False}},
    }
    rt: dict[str, Any] = {
        "cooldowns": {
            "island.resident:refresh_next_due_at": now_ms + 300_000,
            "island.museum:explore_next_due_at": now_ms + 400_000,
            "island.equip:forge_next_due_at": now_ms + 500_000,
            "island.pet.breed:breed_next_due_at": now_ms + 600_000,
            "island.homeland:workshop_next_due_at": now_ms + 700_000,
        },
        "floaterNextDueAt": now_ms + 2_400_000,
        "farmPlots": {
            "1": {"plotIndex": 1, "crop": "小麦", "plantedAt": now_ms, "matureAt": now_ms + 60_000}
        },
    }
    ctx = _make_ctx(now_ms=now_ms, desired_config=cfg, runtime_state=rt)
    ctx.factory_progress_state = _make_factory_state(
        now_ms=now_ms,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=now_ms + 240_000,
            )
        },
    )
    modules = (
        IslandFactoryModule(),
        IslandFarmModule(),
        IslandResidentModule(),
        IslandMuseumModule(),
        IslandEquipModule(),
        IslandPetBreedModule(),
        IslandHomelandModule(),
        IslandFloaterModule(),
    )

    # 1. 全 8 模块活跃：农田 60s + 120s = 180s 最早胜出
    view = WakeupQueryView.from_context(ctx, now_ms=now_ms, independent_module_loops=False)
    winner = select_earliest_wakeup(m.resolve_next_wakeup(view) for m in modules)
    assert winner is not None
    assert winner.module_id == "island.farm"
    assert winner.wake_at_ms == now_ms + 180_000

    # 2. 暂停农田 -> 工厂 240s 胜出
    view_no_farm = WakeupQueryView.from_context(
        ctx,
        now_ms=now_ms,
        paused_task_ids=("island.farm:replant",),
        independent_module_loops=False,
    )
    winner2 = select_earliest_wakeup(m.resolve_next_wakeup(view_no_farm) for m in modules)
    assert winner2 is not None
    assert winner2.module_id == "island.factory"
    assert winner2.wake_at_ms == now_ms + 240_000

    # 3. 农田 farm_lattice / _skip_gate_state 输出优先级（与 legacy 100% 一致）
    from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY

    farm_mod = IslandFarmModule()
    ctx.set_output("island.farm:_skip_gate_state", {"invalidated": False, "next_mature_at_ms": now_ms + 90_000})
    v_gate = WakeupQueryView.from_context(ctx, now_ms=now_ms, independent_module_loops=False)
    assert resolve_earliest_farm_mature_ms(ctx, runtime_state=rt, now_ms=now_ms) == now_ms + 90_000
    c_gate = farm_mod.resolve_next_wakeup(v_gate)
    assert c_gate is not None and c_gate.wake_at_ms == now_ms + 90_000 + 120_000

    # 晶格快照优先级高于 _skip_gate_state
    ctx.set_output(
        FARM_WAVE_STATE_KEY,
        {"farm_lattice": SimpleNamespace(earliest_mature_at_ms=lambda: now_ms + 45_000)},
    )
    v_lat = WakeupQueryView.from_context(ctx, now_ms=now_ms, independent_module_loops=False)
    assert resolve_earliest_farm_mature_ms(ctx, runtime_state=rt, now_ms=now_ms) == now_ms + 45_000
    c_lat = farm_mod.resolve_next_wakeup(v_lat)
    assert c_lat is not None and c_lat.wake_at_ms == now_ms + 45_000 + 120_000
