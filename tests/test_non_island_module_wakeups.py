"""非基地玩法模块只读唤醒下沉行为等价测试（Spec #330 / #344）。

测试接缝：
- 各非基地玩法模块/任务单元的公开只读接口 `resolve_next_wakeup(view: WakeupQueryView) -> WakeupCandidate | None`；
- 逐一与 `backend.engine.three_module_loop` 旧集中式唤醒函数对比典型场景、跨日/休赛期/周活动门控、
  配置指纹穿透、多源取 `min(...)` 及 `WakeupQueryView` 暂停/降级/白名单过滤，确保 100% 行为等价。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CycleLoopPolicy, WakeupQueryView, select_earliest_wakeup
from backend.engine.core.fact_store import FactStore
from backend.engine.core.registry import build_default_module_registry
from backend.engine.modules.antique._cultivation_policy import (
    ANTIQUE_CORE_MODULE_ID,
    ANTIQUE_CULTIVATION_COOLDOWN_KEY,
    ANTIQUE_CULTIVATION_TASK_ID,
    ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY,
    compute_antique_weekly_config_sig,
)
from backend.engine.modules.antique.cultivation import AntiqueCoreModule
from backend.engine.modules.antique.free_recruit import (
    ANTIQUE_BATCH_RECRUIT_TASK_ID,
    ANTIQUE_FREE_RECRUIT_MODULE_ID,
    ANTIQUE_FREE_RECRUIT_TASK_ID,
    AntiqueFreeRecruitModule,
)
from backend.engine.modules.battle.arena import (
    ARENA_MODULE_ID,
    ARENA_SWEEP_COOLDOWN_KEY,
    ARENA_SWEEP_TASK_ID,
    ArenaSweepResult,
    BattleArenaModule,
)
from backend.engine.modules.battle.league import (
    LEAGUE_HANGUP_COOLDOWN_KEY,
    LEAGUE_HANGUP_TASK_ID,
    LEAGUE_MODULE_ID,
    BattleLeagueModule,
    LeagueHangupResult,
)
from backend.engine.modules.battle.league_challenge import (
    LEAGUE_CHALLENGE_COOLDOWN_KEY,
    LEAGUE_CHALLENGE_PRE23_DAY_KEY,
    LEAGUE_CHALLENGE_TASK_ID,
    LeagueChallengeResult,
)
from backend.engine.modules.hero.batch_recruit import HERO_BATCH_RECRUIT_TASK_ID
from backend.engine.modules.hero.free_recruit import (
    FREE_RECRUIT_COOLDOWN_KEY,
    HERO_FREE_RECRUIT_MODULE_ID,
    HERO_FREE_RECRUIT_TASK_ID,
    FreeRecruitOutcomeSnapshot,
    HeroFreeRecruitModule,
)
from backend.engine.modules.hero.star_up import (
    HERO_GROWTH_MODULE_ID,
    HERO_STARUP_COOLDOWN_KEY,
    HERO_STARUP_TASK_ID,
    HERO_STARUP_WEEKLY_ALIGNED_KEY,
    HeroGrowthModule,
)
from backend.engine.modules.hero.sunday_cultivation import (
    HERO_GROWTH_LEDGER_MODULE_ID,
    compute_sunday_hero_config_sig,
)
from backend.engine.modules.welfare.daily import WelfareDailyModule, WelfareDailyOutput
from backend.engine.modules.world.radar import (
    WORLD_RADAR_MODULE_ID,
    WORLD_RADAR_TASK_ID,
    WorldRadarModule,
    WorldRadarOutput,
)
from backend.engine.modules.world.radar_wait import (
    RADAR_NEXT_REFRESH_CFG_SIG_KEY,
    RADAR_NEXT_REFRESH_COOLDOWN_KEY,
    compute_radar_config_sig,
)
from backend.engine.modules.world.treasure_loot import (
    LOOT_COOLDOWN_KEY,
    WORLD_TREASURE_LOOT_MODULE_ID,
    WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    WORLD_TREASURE_LOOT_TASK_ID,
    WorldTreasureLootModule,
)
from backend.engine.modules.world.treasure_loot_repair import LOOT_REPAIR_DUE_AT_KEY
from backend.engine.pipeline_types import (
    EveningTasksResult,
    IdleChestResult,
    RedeemCodesResult,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.shared.recruit import (
    BATCH_RECRUIT_COOLDOWN_KEY,
    BATCH_RECRUIT_WEEKLY_ALIGNED_KEY,
    BatchRecruitOutcomeSnapshot,
)
from backend.engine.shared.time_utils import SHANGHAI_TZ
from backend.engine.three_module_loop import (
    resolve_earliest_antique_cultivation_due_ms,
    resolve_earliest_arena_sweep_due_ms,
    resolve_earliest_free_recruit_due_ms,
    resolve_earliest_hero_growth_due_ms,
    resolve_earliest_idle_chest_due_ms,
    resolve_earliest_league_challenge_due_ms,
    resolve_earliest_league_hangup_due_ms,
    resolve_earliest_radar_due_ms,
    resolve_earliest_treasure_loot_due_ms,
)


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _make_cycle_context(
    cfg: dict[str, Any],
    *,
    runtime_state: dict[str, Any] | None = None,
    daily_ledger: dict[str, Any] | None = None,
    day_key: str = "2026-12-29",
) -> CycleContext:
    return CycleContext(
        account_id=1,
        epoch="ep-non-island-wakeup",
        sink=None,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        daily_ledger=daily_ledger or {},
        runtime_state=runtime_state or {},
        day_key=day_key,
        fact_store=FactStore(),
    )


def _radar_cfg(
    *,
    enabled: bool = True,
    refugee: bool = False,
    power_margin_pct: int = 100,
) -> dict[str, Any]:
    return {
        "world": {
            "radar": {
                "enabled": enabled,
                "pirate": True,
                "collectRes": True,
                "citySpy": False,
                "other": False,
                "fixed": False,
                "refugee": refugee,
            },
            "fleet": {"powerMarginPct": power_margin_pct},
        }
    }


def _treasure_loot_cfg(*, enabled: bool = True, hours: list[int] | None = None) -> dict[str, Any]:
    return {
        "world": {
            "treasureLoot": {
                "enabled": enabled,
                "fleets": [
                    {
                        "enabled": enabled,
                        "levels": [5],
                        "hours": list(hours) if hours is not None else [8, 9, 10, 11, 12],
                        "participationMode": "always",
                        "departureProgressMax": 99,
                        "maxPersonalProgress": 100,
                        "repeatAttack": True,
                    },
                    {"enabled": False, "levels": [], "hours": []},
                    {"enabled": False, "levels": [], "hours": []},
                ],
            }
        }
    }


# ---------------------------------------------------------------------------
# Slice 1: World domain (`world.radar`, `world.treasureLoot`)
# ---------------------------------------------------------------------------


def test_world_radar_wakeup_matches_legacy_including_config_sig_and_output_min() -> None:
    """`WorldRadarModule.resolve_next_wakeup` 与 `resolve_earliest_radar_due_ms` 100% 行为等价。"""
    mod = WorldRadarModule()
    now_ms = _shanghai_ms(2026, 12, 22, 10, 0, 0)
    radar_due = now_ms + 300_000
    cfg_on = _radar_cfg(enabled=True, refugee=False, power_margin_pct=100)
    cfg_changed = _radar_cfg(enabled=True, refugee=True, power_margin_pct=100)
    cfg_off = _radar_cfg(enabled=False)
    sig_on = compute_radar_config_sig(cfg_on)

    rt_state = {
        "cooldowns": {
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_COOLDOWN_KEY}": radar_due,
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_CFG_SIG_KEY}": sig_on,
        }
    }

    # 1. 正常匹配配置指纹 -> 返回持久化刷新唤醒点且 source == "radar_due"
    view_on = WakeupQueryView(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_state)
    cand_on = mod.resolve_next_wakeup(view_on)
    legacy_on = resolve_earliest_radar_due_ms(
        None, runtime_state=rt_state, desired_config=cfg_on, now_ms=now_ms
    )
    assert cand_on is not None
    assert cand_on.wake_at_ms == legacy_on == radar_due
    assert cand_on.source == "radar_due"
    assert cand_on.module_id == WORLD_RADAR_MODULE_ID
    assert cand_on.task_id == WORLD_RADAR_TASK_ID

    # 2. 开关关闭 -> None
    view_off = WakeupQueryView(now_ms=now_ms, desired_config=cfg_off, runtime_state=rt_state)
    assert mod.resolve_next_wakeup(view_off) is None
    assert resolve_earliest_radar_due_ms(
        None, runtime_state=rt_state, desired_config=cfg_off, now_ms=now_ms
    ) is None

    # 3. 配置指纹变更 -> 穿透旧刷新冷却返回 None
    view_changed = WakeupQueryView(now_ms=now_ms, desired_config=cfg_changed, runtime_state=rt_state)
    assert mod.resolve_next_wakeup(view_changed) is None
    assert resolve_earliest_radar_due_ms(
        None, runtime_state=rt_state, desired_config=cfg_changed, now_ms=now_ms
    ) is None

    # 4. 内存模块输出更早时取 min；配置变更同时穿透非持久化内存输出
    short_wake = now_ms + 30_000
    cyc = _make_cycle_context(cfg_on, runtime_state=rt_state)
    cyc.set_output(
        WORLD_RADAR_MODULE_ID,
        WorldRadarOutput(observed_at_ms=now_ms, next_due_at_ms=short_wake, config_sig=sig_on),
    )
    view_min = WakeupQueryView.from_context(cyc, now_ms=now_ms)
    cand_min = mod.resolve_next_wakeup(view_min)
    assert cand_min is not None
    assert cand_min.wake_at_ms == resolve_earliest_radar_due_ms(cyc, now_ms=now_ms) == short_wake

    view_inv = WakeupQueryView.from_context(cyc, now_ms=now_ms, desired_config=cfg_changed)
    assert mod.resolve_next_wakeup(view_inv) is None
    assert resolve_earliest_radar_due_ms(cyc, desired_config=cfg_changed, now_ms=now_ms) is None

    # 5. 暂停 / 降级 / 策略白名单门控生效
    assert mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            desired_config=cfg_on,
            runtime_state=rt_state,
            paused_task_ids=frozenset({WORLD_RADAR_TASK_ID}),
        )
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            desired_config=cfg_on,
            runtime_state=rt_state,
            degraded_task_ids=frozenset({WORLD_RADAR_TASK_ID}),
        )
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            desired_config=cfg_on,
            runtime_state=rt_state,
            cycle_loop_policy=CycleLoopPolicy(allowed_module_ids=("island.farm",)),
        )
    ) is None


def test_world_treasure_loot_wakeup_matches_legacy_for_hours_alignment_repair_and_cold_start() -> None:
    """`WorldTreasureLootModule.resolve_next_wakeup` 与 `resolve_earliest_treasure_loot_due_ms` 100% 等价。"""
    mod = WorldTreasureLootModule()
    cfg_on = _treasure_loot_cfg(enabled=True, hours=[8, 9, 10, 11, 12])
    cfg_off = _treasure_loot_cfg(enabled=False)

    ts_0753 = _shanghai_ms(2026, 12, 29, 7, 53, 46)
    ts_0759 = _shanghai_ms(2026, 12, 29, 7, 59, 9)
    ts_080005 = _shanghai_ms(2026, 12, 29, 8, 0, 5)
    ts_0910 = _shanghai_ms(2026, 12, 29, 9, 10, 0)

    # 1. 旧冷却落入非允许整点 07:59 -> 自动对齐到 08:00:05
    rt_align = {"cooldowns": {f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}": ts_0759}}
    cand_align = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_0753, desired_config=cfg_on, runtime_state=rt_align)
    )
    legacy_align = resolve_earliest_treasure_loot_due_ms(
        None, runtime_state=rt_align, desired_config=cfg_on, now_ms=ts_0753
    )
    assert cand_align is not None
    assert cand_align.wake_at_ms == legacy_align == ts_080005
    assert cand_align.source == "treasure_loot_due"
    assert cand_align.task_id == WORLD_TREASURE_LOOT_TASK_ID

    # 2. 冷启动无持久化冷却且处于允许整点外 -> 返回下个允许整点 08:00:05
    cand_cold = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_0753, desired_config=cfg_on, runtime_state={})
    )
    legacy_cold = resolve_earliest_treasure_loot_due_ms(
        None, runtime_state={}, desired_config=cfg_on, now_ms=ts_0753
    )
    assert cand_cold is not None
    assert cand_cold.wake_at_ms == legacy_cold == ts_080005

    # 3. 处于允许整点内且无冷却 -> None
    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_0910, desired_config=cfg_on, runtime_state={})
    ) is None
    assert resolve_earliest_treasure_loot_due_ms(
        None, runtime_state={}, desired_config=cfg_on, now_ms=ts_0910
    ) is None

    # 4. 抢船冷却与补修冷却并存时取 min(...)（且支持 moduleCooldowns 嵌套双源取 max）
    loot_due = ts_0910 + 600_000
    repair_due = ts_0910 + 90_000
    rt_both = {
        "cooldowns": {
            f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}": ts_0910 + 300_000,
        },
        "moduleCooldowns": {
            WORLD_TREASURE_LOOT_MODULE_ID: {
                LOOT_COOLDOWN_KEY: loot_due,
                LOOT_REPAIR_DUE_AT_KEY: repair_due,
            }
        },
    }
    cand_both = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_0910, desired_config=cfg_on, runtime_state=rt_both)
    )
    legacy_both = resolve_earliest_treasure_loot_due_ms(
        None, runtime_state=rt_both, desired_config=cfg_on, now_ms=ts_0910
    )
    assert cand_both is not None
    assert cand_both.wake_at_ms == legacy_both == repair_due
    assert cand_both.source == "treasure_loot_due"
    assert cand_both.task_id == WORLD_TREASURE_LOOT_REPAIR_TASK_ID

    # 5. 暂停补修任务后自动回退到抢船冷却（嵌套 max = loot_due）；开关关闭返回 None
    cand_repair_paused = mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=ts_0910,
            desired_config=cfg_on,
            runtime_state=rt_both,
            paused_task_ids=frozenset({WORLD_TREASURE_LOOT_REPAIR_TASK_ID}),
        )
    )
    assert cand_repair_paused is not None
    assert cand_repair_paused.wake_at_ms == loot_due
    assert cand_repair_paused.task_id == WORLD_TREASURE_LOOT_TASK_ID

    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_0910, desired_config=cfg_off, runtime_state=rt_both)
    ) is None


# ---------------------------------------------------------------------------
# Slice 2: Recruit domain (`hero.recruit`, `antique.recruit`)
# ---------------------------------------------------------------------------


def _recruit_cfg(
    *,
    hero_free: bool = True,
    hero_paid: bool = False,
    antique_master: bool = True,
    antique_free: bool = True,
    antique_paid: bool = False,
    weekly_enabled: bool = False,
    weekly_hero: bool = False,
    weekly_antique: bool = False,
    time_range: dict[str, str] | None = None,
) -> dict[str, Any]:
    tr = time_range or {"start": "08:00", "end": "22:00"}
    return {
        "hero": {
            "recruit": {
                "enabled": hero_free,
                "paid": hero_paid,
                "task": False,
            }
        },
        "antique": {
            "enabled": antique_master,
            "recruit": {
                "enabled": antique_free,
                "paid": antique_paid,
            },
        },
        "activity": {
            "weekly": {
                "enabled": weekly_enabled,
                "hero": {
                    "enabled": weekly_hero,
                    "timeRange": dict(tr),
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                },
                "antique": {
                    "enabled": weekly_antique,
                    "timeRange": dict(tr),
                    "stopCondition": "time",
                    "scoreTarget": "unlimited",
                },
            }
        },
    }


def test_hero_and_antique_recruit_wakeups_match_legacy_across_free_paid_weekly_and_sunday_settled() -> None:
    """`HeroFreeRecruitModule` 与 `AntiqueFreeRecruitModule` 的 `resolve_next_wakeup` 与 `resolve_earliest_free_recruit_due_ms` 100% 等价。"""
    hero_mod = HeroFreeRecruitModule()
    antique_mod = AntiqueFreeRecruitModule()

    # 2026-07-01 为周三，2026-07-05 为周日，2026-07-12 为下周日
    wed_10 = _shanghai_ms(2026, 7, 1, 10, 0, 0)
    sun_08 = _shanghai_ms(2026, 7, 5, 8, 0, 0)
    sun_10 = _shanghai_ms(2026, 7, 5, 10, 0, 0)
    next_sun_08 = _shanghai_ms(2026, 7, 12, 8, 0, 0)

    # 1. 双模块纯免费倒计时对比（英雄更晚、藏品更早 -> 聚合取 min）
    cfg_free = _recruit_cfg(hero_free=True, antique_master=True, antique_free=True)
    rt_free = {
        "cooldowns": {
            f"{HERO_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}": wed_10 + 900_000,
            f"{ANTIQUE_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}": wed_10 + 300_000,
        }
    }
    v_free = WakeupQueryView(now_ms=wed_10, desired_config=cfg_free, runtime_state=rt_free)
    c_hero = hero_mod.resolve_next_wakeup(v_free)
    c_ant = antique_mod.resolve_next_wakeup(v_free)
    assert c_hero is not None and c_hero.wake_at_ms == wed_10 + 900_000
    assert c_hero.source == "free_recruit_due"
    assert c_hero.task_id == HERO_FREE_RECRUIT_TASK_ID
    assert c_ant is not None and c_ant.wake_at_ms == wed_10 + 300_000
    assert c_ant.source == "free_recruit_due"
    assert c_ant.task_id == ANTIQUE_FREE_RECRUIT_TASK_ID

    winner = select_earliest_wakeup((c_hero, c_ant))
    assert winner is not None
    assert winner.wake_at_ms == resolve_earliest_free_recruit_due_ms(
        None, runtime_state=rt_free, desired_config=cfg_free, now_ms=wed_10
    )

    # 2. 内存输出早于持久化冷却 -> 取 min
    cyc_free = _make_cycle_context(cfg_free, runtime_state=rt_free)
    cyc_free.set_output(
        HERO_FREE_RECRUIT_TASK_ID,
        FreeRecruitOutcomeSnapshot(
            verified=True,
            state="cooling",
            claimed=False,
            countdown_s=120,
            next_due_at_ms=wed_10 + 120_000,
        ),
    )
    c_hero_out = hero_mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc_free, now_ms=wed_10))
    assert c_hero_out is not None
    assert c_hero_out.wake_at_ms == resolve_earliest_free_recruit_due_ms(
        cyc_free,
        now_ms=wed_10,
        allowed_module_ids=(HERO_FREE_RECRUIT_MODULE_ID,),
    ) == wed_10 + 120_000

    # 3. 周三开启英雄周活动门控 -> 英雄付费对齐至周日 08:00；非活动日旧对齐标记在活动日窗口内被穿透忽略
    cfg_wk_hero = _recruit_cfg(
        hero_free=True,
        hero_paid=True,
        antique_master=False,
        weekly_enabled=True,
        weekly_hero=True,
    )
    v_wk = WakeupQueryView(now_ms=wed_10, desired_config=cfg_wk_hero, runtime_state={})
    c_wk = hero_mod.resolve_next_wakeup(v_wk)
    assert c_wk is not None
    assert c_wk.wake_at_ms == resolve_earliest_free_recruit_due_ms(
        None, runtime_state={}, desired_config=cfg_wk_hero, now_ms=wed_10
    ) == sun_08
    assert c_wk.task_id == HERO_BATCH_RECRUIT_TASK_ID

    # 周日活动窗口内：若旧冷却等于 weekly_aligned_due_at 则穿透返回 None；若不等于则返回常规冷却
    rt_aligned = {
        "cooldowns": {
            f"{HERO_FREE_RECRUIT_MODULE_ID}:{BATCH_RECRUIT_COOLDOWN_KEY}": sun_10 + 600_000,
            f"{HERO_FREE_RECRUIT_MODULE_ID}:{BATCH_RECRUIT_WEEKLY_ALIGNED_KEY}": sun_10 + 600_000,
        }
    }
    assert hero_mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=sun_10, desired_config=cfg_wk_hero, runtime_state=rt_aligned)
    ) is None
    assert resolve_earliest_free_recruit_due_ms(
        None, runtime_state=rt_aligned, desired_config=cfg_wk_hero, now_ms=sun_10
    ) is None

    # 4. 周日英雄培育当日已止损/达标 -> 唤醒对齐下周日 08:00（即使不传 ctx 仅凭 view.daily_ledger 也生效）
    ledger_settled = {
        "dayKey": "2026-07-05",
        "moduleStates": {
            HERO_GROWTH_LEDGER_MODULE_ID: {
                "sundayDayKey": "2026-07-05",
                "sundayConfigSig": compute_sunday_hero_config_sig(cfg_wk_hero),
                "sundayStopLossSkipped": True,
                "sundayTargetReached": False,
            }
        },
    }
    cyc_settled = _make_cycle_context(cfg_wk_hero, daily_ledger=ledger_settled, day_key="2026-07-05")
    c_settled_ctx = hero_mod.resolve_next_wakeup(
        WakeupQueryView.from_context(cyc_settled, now_ms=sun_10)
    )
    c_settled_view = hero_mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=sun_10, desired_config=cfg_wk_hero, daily_ledger=ledger_settled)
    )
    legacy_settled = resolve_earliest_free_recruit_due_ms(
        cyc_settled, now_ms=sun_10, allowed_module_ids=(HERO_FREE_RECRUIT_MODULE_ID,)
    )
    assert c_settled_ctx is not None and c_settled_view is not None
    assert c_settled_ctx.wake_at_ms == c_settled_view.wake_at_ms == legacy_settled == next_sun_08

    # 5. 藏品付费批量招募常规冷却与输出取 min
    cfg_ant_paid = _recruit_cfg(
        hero_free=False,
        antique_master=True,
        antique_free=True,
        antique_paid=True,
    )
    rt_ant_paid = {
        "cooldowns": {
            f"{ANTIQUE_FREE_RECRUIT_MODULE_ID}:{BATCH_RECRUIT_COOLDOWN_KEY}": wed_10 + 1_200_000,
        }
    }
    cyc_ant = _make_cycle_context(cfg_ant_paid, runtime_state=rt_ant_paid)
    cyc_ant.set_output(
        ANTIQUE_BATCH_RECRUIT_TASK_ID,
        BatchRecruitOutcomeSnapshot(
            verified=True,
            rounds_executed=1,
            cards_consumed=10,
            remaining_balance=0,
            chest_claims=0,
            stop_reason="insufficient_tickets",
            next_due_at_ms=wed_10 + 450_000,
        ),
    )
    c_ant_paid = antique_mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc_ant, now_ms=wed_10))
    assert c_ant_paid is not None
    assert c_ant_paid.wake_at_ms == resolve_earliest_free_recruit_due_ms(
        cyc_ant, now_ms=wed_10, allowed_module_ids=(ANTIQUE_FREE_RECRUIT_MODULE_ID,)
    ) == wed_10 + 450_000
    assert c_ant_paid.task_id == ANTIQUE_BATCH_RECRUIT_TASK_ID


# ---------------------------------------------------------------------------
# Slice 3: Hero & Antique cultivation domain (`hero.growth`, `antique.core`)
# ---------------------------------------------------------------------------


def test_hero_growth_wakeup_matches_legacy_across_weekly_sunday_settled_and_cooldown() -> None:
    """`HeroGrowthModule.resolve_next_wakeup` 与 `resolve_earliest_hero_growth_due_ms` 100% 等价。"""
    mod = HeroGrowthModule()
    wed_10 = _shanghai_ms(2026, 7, 1, 10, 0, 0)
    sun_08 = _shanghai_ms(2026, 7, 5, 8, 0, 0)
    sun_10 = _shanghai_ms(2026, 7, 5, 10, 0, 0)
    next_sun_08 = _shanghai_ms(2026, 7, 12, 8, 0, 0)

    cfg_wk = {
        "hero": {"starUp": True, "heroes": [], "recruit": {"enabled": True, "paid": False}},
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "08:00", "end": "22:00"},
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                },
            }
        },
    }
    cfg_plain = {"hero": {"starUp": True, "heroes": []}, "activity": {"weekly": {"enabled": False}}}
    cfg_off = {"hero": {"starUp": False}}

    # 1. 非周日且开启周活动 -> 对齐周日 08:00
    c_wk = mod.resolve_next_wakeup(WakeupQueryView(now_ms=wed_10, desired_config=cfg_wk))
    assert c_wk is not None
    assert c_wk.wake_at_ms == resolve_earliest_hero_growth_due_ms(
        None, desired_config=cfg_wk, now_ms=wed_10
    ) == sun_08
    assert c_wk.source == "hero_growth_due"
    assert c_wk.module_id == HERO_GROWTH_MODULE_ID
    assert c_wk.task_id == HERO_STARUP_TASK_ID

    # 2. 周日已止损结案 -> 对齐下周日 08:00（ctx 与纯 view.daily_ledger 双路径一致）
    ledger_settled = {
        "dayKey": "2026-07-05",
        "moduleStates": {
            HERO_GROWTH_LEDGER_MODULE_ID: {
                "sundayDayKey": "2026-07-05",
                "sundayConfigSig": compute_sunday_hero_config_sig(cfg_wk),
                "sundayStopLossSkipped": True,
                "sundayTargetReached": False,
            }
        },
    }
    cyc = _make_cycle_context(cfg_wk, daily_ledger=ledger_settled, day_key="2026-07-05")
    c_sun_ctx = mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc, now_ms=sun_10))
    c_sun_view = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=sun_10, desired_config=cfg_wk, daily_ledger=ledger_settled)
    )
    assert c_sun_ctx is not None and c_sun_view is not None
    assert (
        c_sun_ctx.wake_at_ms
        == c_sun_view.wake_at_ms
        == resolve_earliest_hero_growth_due_ms(cyc, now_ms=sun_10)
        == next_sun_08
    )

    # 3. 常规冷却 & 周活动对齐锁穿透（aligned == stored -> None）
    rt_cd = {"cooldowns": {f"{HERO_GROWTH_MODULE_ID}:{HERO_STARUP_COOLDOWN_KEY}": wed_10 + 900_000}}
    c_cd = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_10, desired_config=cfg_plain, runtime_state=rt_cd)
    )
    assert c_cd is not None
    assert c_cd.wake_at_ms == resolve_earliest_hero_growth_due_ms(
        None, runtime_state=rt_cd, desired_config=cfg_plain, now_ms=wed_10
    ) == wed_10 + 900_000

    rt_aligned = {
        "cooldowns": {
            f"{HERO_GROWTH_MODULE_ID}:{HERO_STARUP_COOLDOWN_KEY}": wed_10 + 900_000,
            f"{HERO_GROWTH_MODULE_ID}:{HERO_STARUP_WEEKLY_ALIGNED_KEY}": wed_10 + 900_000,
        }
    }
    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_10, desired_config=cfg_plain, runtime_state=rt_aligned)
    ) is None
    assert resolve_earliest_hero_growth_due_ms(
        None, runtime_state=rt_aligned, desired_config=cfg_plain, now_ms=wed_10
    ) is None

    # 4. 开关关闭 -> None
    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_10, desired_config=cfg_off, runtime_state=rt_cd)
    ) is None


def test_antique_cultivation_wakeup_matches_legacy_across_weekly_wednesday_settled_and_cooldown() -> None:
    """`AntiqueCoreModule.resolve_next_wakeup` 与 `resolve_earliest_antique_cultivation_due_ms` 100% 等价。"""
    mod = AntiqueCoreModule()
    # 2026-07-01 为周三，2026-07-02 为周四，2026-07-08 为下周三
    wed_10 = _shanghai_ms(2026, 7, 1, 10, 0, 0)
    thu_10 = _shanghai_ms(2026, 7, 2, 10, 0, 0)
    next_wed_08 = _shanghai_ms(2026, 7, 8, 8, 0, 0)

    cfg_wk = {
        "antique": {
            "enabled": True,
            "upgrade": True,
            "activate": False,
            "recruit": {"enabled": True, "paid": True},
        },
        "activity": {
            "weekly": {
                "enabled": True,
                "antique": {
                    "enabled": True,
                    "timeRange": {"start": "08:00", "end": "22:00"},
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                },
            }
        },
    }
    cfg_plain = {
        "antique": {"enabled": True, "upgrade": True, "activate": False},
        "activity": {"weekly": {"enabled": False}},
    }
    cfg_off = {"antique": {"enabled": False, "upgrade": True}}

    # 1. 非周三（周四）开启周活动 -> 对齐下周三 08:00
    c_thu = mod.resolve_next_wakeup(WakeupQueryView(now_ms=thu_10, desired_config=cfg_wk))
    assert c_thu is not None
    assert c_thu.wake_at_ms == resolve_earliest_antique_cultivation_due_ms(
        None, desired_config=cfg_wk, now_ms=thu_10
    ) == next_wed_08
    assert c_thu.source == "antique_cultivation_due"
    assert c_thu.module_id == ANTIQUE_CORE_MODULE_ID
    assert c_thu.task_id == ANTIQUE_CULTIVATION_TASK_ID

    # 2. 周三当日已触发 16,000 止损结案 -> 对齐下周三 08:00（ctx 与纯 view.daily_ledger 一致）
    ledger_wed = {
        "dayKey": "2026-07-01",
        "moduleStates": {
            ANTIQUE_CORE_MODULE_ID: {
                "wednesdayDayKey": "2026-07-01",
                "wednesdayConfigSig": compute_antique_weekly_config_sig(cfg_wk),
                "wednesdayStopLossSkipped": True,
                "wednesdayTargetReached": False,
            }
        },
    }
    cyc_wed = _make_cycle_context(cfg_wk, daily_ledger=ledger_wed, day_key="2026-07-01")
    c_wed_ctx = mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc_wed, now_ms=wed_10))
    c_wed_view = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_10, desired_config=cfg_wk, daily_ledger=ledger_wed)
    )
    assert c_wed_ctx is not None and c_wed_view is not None
    assert (
        c_wed_ctx.wake_at_ms
        == c_wed_view.wake_at_ms
        == resolve_earliest_antique_cultivation_due_ms(cyc_wed, now_ms=wed_10)
        == next_wed_08
    )

    # 3. 常规冷却 & 对齐锁穿透 & 开关关闭
    rt_cd = {
        "cooldowns": {
            f"{ANTIQUE_CORE_MODULE_ID}:{ANTIQUE_CULTIVATION_COOLDOWN_KEY}": wed_10 + 1_200_000,
        }
    }
    c_cd = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_10, desired_config=cfg_plain, runtime_state=rt_cd)
    )
    assert c_cd is not None
    assert c_cd.wake_at_ms == resolve_earliest_antique_cultivation_due_ms(
        None, runtime_state=rt_cd, desired_config=cfg_plain, now_ms=wed_10
    ) == wed_10 + 1_200_000

    rt_aligned = {
        "cooldowns": {
            f"{ANTIQUE_CORE_MODULE_ID}:{ANTIQUE_CULTIVATION_COOLDOWN_KEY}": wed_10 + 1_200_000,
            f"{ANTIQUE_CORE_MODULE_ID}:{ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY}": wed_10 + 1_200_000,
        }
    }
    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_10, desired_config=cfg_plain, runtime_state=rt_aligned)
    ) is None
    assert resolve_earliest_antique_cultivation_due_ms(
        None, runtime_state=rt_aligned, desired_config=cfg_plain, now_ms=wed_10
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_10, desired_config=cfg_off, runtime_state=rt_cd)
    ) is None


# ---------------------------------------------------------------------------
# Slice 4: Welfare & Battle domain (`welfare.daily`, `battle.league`, `battle.arena`)
# ---------------------------------------------------------------------------


def test_welfare_idle_chest_wakeup_matches_legacy_including_dual_switches_and_output_min() -> None:
    """`WelfareDailyModule.resolve_next_wakeup` 与 `resolve_earliest_idle_chest_due_ms` 100% 等价。"""
    mod = WelfareDailyModule()
    now_ms = _shanghai_ms(2026, 12, 22, 14, 0, 0)
    rt_due = now_ms + 3_600_000
    out_due = now_ms + 900_000

    cfg_afk = {"battle": {"stage": {"afk": {"enabled": True}}}, "welfare": {"otherRewards": False}}
    cfg_other = {"battle": {"stage": {"afk": {"enabled": False}}}, "welfare": {"otherRewards": True}}
    cfg_off = {"battle": {"stage": {"afk": {"enabled": False}}}, "welfare": {"otherRewards": False}}
    rt = {"idleChestNextDueAt": rt_due}

    for cfg in (cfg_afk, cfg_other):
        cand = mod.resolve_next_wakeup(
            WakeupQueryView(now_ms=now_ms, desired_config=cfg, runtime_state=rt)
        )
        assert cand is not None
        assert cand.wake_at_ms == resolve_earliest_idle_chest_due_ms(
            None, runtime_state=rt, desired_config=cfg, now_ms=now_ms
        ) == rt_due
        assert cand.source == "idle_chest_due"
        assert cand.module_id == "welfare.daily"
        assert cand.task_id == "welfare.daily:idle_chest"
        assert cand.participates_in_default_quiescent is False

    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=now_ms, desired_config=cfg_off, runtime_state=rt)
    ) is None

    # 内存输出早于 runtime_state -> 取 min；受任务级白名单与暂停门控约束
    cyc = _make_cycle_context(cfg_afk, runtime_state=rt)
    cyc.set_output(
        "welfare.daily",
        WelfareDailyOutput(
            day_key="2026-12-22",
            idle_chest=IdleChestResult(enabled=True, claimed=True, next_due_at_ms=out_due),
            evening_tasks=EveningTasksResult(enabled=False),
            redeem_codes=RedeemCodesResult(enabled=False),
        ),
    )
    cand_min = mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc, now_ms=now_ms))
    assert cand_min is not None
    assert cand_min.wake_at_ms == resolve_earliest_idle_chest_due_ms(cyc, now_ms=now_ms) == out_due

    assert mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            desired_config=cfg_afk,
            runtime_state=rt,
            cycle_loop_policy=CycleLoopPolicy(allowed_task_ids=("welfare.daily:evening_tasks",)),
        )
    ) is None


def test_battle_league_wakeup_matches_legacy_across_hangup_challenge_closed_window_and_pre23() -> None:
    """`BattleLeagueModule.resolve_next_wakeup` 与积分赛挂机/挑战两项旧唤醒函数 100% 等价。"""
    mod = BattleLeagueModule()
    cfg_both = {"battle": {"league": {"enabled": True, "hangupReward": True, "challenge": True}}}
    cfg_hangup_only = {"battle": {"league": {"enabled": True, "hangupReward": True, "challenge": False}}}
    cfg_chal_only = {"battle": {"league": {"enabled": True, "hangupReward": False, "challenge": True}}}
    cfg_off = {"battle": {"league": {"enabled": False, "hangupReward": True, "challenge": True}}}

    # 1. 开放时段内挂机与挑战双冷却并存 -> 模块自动取 min，并兼容扁平/嵌套双源 max
    ts_1400 = _shanghai_ms(2026, 12, 22, 14, 0, 0)
    hangup_due = ts_1400 + 3_600_000  # 15:00
    chal_due = ts_1400 + 7_200_000    # 16:00
    rt_both = {
        "cooldowns": {
            f"{LEAGUE_MODULE_ID}:{LEAGUE_HANGUP_COOLDOWN_KEY}": ts_1400 + 600_000,
            f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": chal_due,
        },
        "moduleCooldowns": {
            LEAGUE_MODULE_ID: {
                LEAGUE_HANGUP_COOLDOWN_KEY: hangup_due,
            }
        },
    }
    c_both = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_1400, desired_config=cfg_both, runtime_state=rt_both)
    )
    legacy_hangup = resolve_earliest_league_hangup_due_ms(
        None, runtime_state=rt_both, desired_config=cfg_both, now_ms=ts_1400
    )
    legacy_chal = resolve_earliest_league_challenge_due_ms(
        None, runtime_state=rt_both, desired_config=cfg_both, now_ms=ts_1400
    )
    assert legacy_hangup == hangup_due
    assert legacy_chal == chal_due
    assert c_both is not None
    assert c_both.wake_at_ms == min(legacy_hangup, legacy_chal) == hangup_due
    assert c_both.source == "league_hangup_due"
    assert c_both.task_id == LEAGUE_HANGUP_TASK_ID

    # 暂停挂机任务后自动切至挑战冷却
    c_paused_hangup = mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=ts_1400,
            desired_config=cfg_both,
            runtime_state=rt_both,
            paused_task_ids=frozenset({LEAGUE_HANGUP_TASK_ID}),
        )
    )
    assert c_paused_hangup is not None
    assert c_paused_hangup.wake_at_ms == chal_due
    assert c_paused_hangup.source == "league_challenge_due"
    assert c_paused_hangup.task_id == LEAGUE_CHALLENGE_TASK_ID

    # 2. 休赛期（02:00）-> 挑战顺延至 06:01:00
    ts_0200 = _shanghai_ms(2026, 12, 22, 2, 0, 0)
    ts_0601 = _shanghai_ms(2026, 12, 22, 6, 1, 0)
    c_closed = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_0200, desired_config=cfg_chal_only, runtime_state={})
    )
    assert c_closed is not None
    assert c_closed.wake_at_ms == resolve_earliest_league_challenge_due_ms(
        None, runtime_state={}, desired_config=cfg_chal_only, now_ms=ts_0200
    ) == ts_0601

    # 3. 18:00 且常规 9h 到次日 03:00（未清 23 点前保底）-> 触发 22:45:00 保底取 min
    ts_1800 = _shanghai_ms(2026, 12, 22, 18, 0, 0)
    ts_2245 = _shanghai_ms(2026, 12, 22, 22, 45, 0)
    ts_next_0300 = _shanghai_ms(2026, 12, 23, 3, 0, 0)
    rt_pre23 = {"cooldowns": {f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": ts_next_0300}}
    c_pre23 = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_1800, desired_config=cfg_chal_only, runtime_state=rt_pre23)
    )
    assert c_pre23 is not None
    assert c_pre23.wake_at_ms == resolve_earliest_league_challenge_due_ms(
        None, runtime_state=rt_pre23, desired_config=cfg_chal_only, now_ms=ts_1800
    ) == ts_2245

    # 已标记今日已清 23 点前保底 -> 顺延至次日 06:01:00
    ts_next_0601 = _shanghai_ms(2026, 12, 23, 6, 1, 0)
    rt_drained = {
        "cooldowns": {
            f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": ts_next_0300,
            f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_PRE23_DAY_KEY}": "2026-12-22",
        }
    }
    c_drained = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_1800, desired_config=cfg_chal_only, runtime_state=rt_drained)
    )
    assert c_drained is not None
    assert c_drained.wake_at_ms == resolve_earliest_league_challenge_due_ms(
        None, runtime_state=rt_drained, desired_config=cfg_chal_only, now_ms=ts_1800
    ) == ts_next_0601

    # 4. 模块输出更早时取 min；总开关关闭返回 None
    cyc_out = _make_cycle_context(cfg_hangup_only, runtime_state=rt_both)
    cyc_out.set_output(
        LEAGUE_MODULE_ID,
        LeagueHangupResult(enabled=True, claimed=True, next_due_at_ms=ts_1400 + 180_000),
    )
    c_h_out = mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc_out, now_ms=ts_1400))
    assert c_h_out is not None
    assert c_h_out.wake_at_ms == resolve_earliest_league_hangup_due_ms(
        cyc_out, now_ms=ts_1400
    ) == ts_1400 + 180_000

    cyc_chal_out = _make_cycle_context(cfg_chal_only, runtime_state=rt_both)
    cyc_chal_out.set_output(
        LEAGUE_CHALLENGE_TASK_ID,
        LeagueChallengeResult(enabled=True, battles_completed=1, next_due_at_ms=ts_1400 + 240_000),
    )
    c_c_out = mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc_chal_out, now_ms=ts_1400))
    assert c_c_out is not None
    assert c_c_out.wake_at_ms == resolve_earliest_league_challenge_due_ms(
        cyc_chal_out, now_ms=ts_1400
    ) == ts_1400 + 240_000

    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=ts_1400, desired_config=cfg_off, runtime_state=rt_both)
    ) is None


def test_battle_arena_sweep_wakeup_matches_legacy_including_dual_sources_and_output_min() -> None:
    """`BattleArenaModule.resolve_next_wakeup` 与 `resolve_earliest_arena_sweep_due_ms` 100% 等价。"""
    mod = BattleArenaModule()
    now_ms = _shanghai_ms(2026, 12, 22, 15, 0, 0)
    cfg_on = {"battle": {"arena": {"enabled": True, "sweep": True}}}
    cfg_sweep_off = {"battle": {"arena": {"enabled": True, "sweep": False}}}
    cfg_off = {"battle": {"arena": {"enabled": False, "sweep": True}}}

    newer_due = now_ms + 9 * 3600 * 1000
    rt = {
        "cooldowns": {f"{ARENA_MODULE_ID}:{ARENA_SWEEP_COOLDOWN_KEY}": now_ms + 3600 * 1000},
        "moduleCooldowns": {ARENA_MODULE_ID: {ARENA_SWEEP_COOLDOWN_KEY: newer_due}},
    }

    cand = mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt)
    )
    assert cand is not None
    assert cand.wake_at_ms == resolve_earliest_arena_sweep_due_ms(
        None, runtime_state=rt, desired_config=cfg_on, now_ms=now_ms
    ) == newer_due
    assert cand.source == "arena_sweep_due"
    assert cand.module_id == ARENA_MODULE_ID
    assert cand.task_id == ARENA_SWEEP_TASK_ID

    # 内存输出更早时取 min
    cyc = _make_cycle_context(cfg_on, runtime_state=rt)
    cyc.set_output(
        ARENA_MODULE_ID,
        ArenaSweepResult(enabled=True, sweeps_done=2, next_due_at_ms=now_ms + 1_800_000),
    )
    cand_out = mod.resolve_next_wakeup(WakeupQueryView.from_context(cyc, now_ms=now_ms))
    assert cand_out is not None
    assert cand_out.wake_at_ms == resolve_earliest_arena_sweep_due_ms(
        cyc, now_ms=now_ms
    ) == now_ms + 1_800_000

    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=now_ms, desired_config=cfg_sweep_off, runtime_state=rt)
    ) is None
    assert mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=now_ms, desired_config=cfg_off, runtime_state=rt)
    ) is None


def test_default_registry_non_island_modules_aggregate_earliest_wakeup_cleanly() -> None:
    """默认注册表中全部 9 个非基地唤醒模块均自主申报 `WakeupCandidate`，聚合取最小且不误报无关模块。"""
    reg = build_default_module_registry()
    now_ms = _shanghai_ms(2026, 12, 22, 10, 0, 0)
    radar_cfg = _radar_cfg(enabled=True)
    full_cfg: dict[str, Any] = {
        "world": {
            "radar": radar_cfg["world"]["radar"],
            "fleet": radar_cfg["world"]["fleet"],
            "treasureLoot": _treasure_loot_cfg(enabled=True)["world"]["treasureLoot"],
        },
        "hero": {
            "starUp": True,
            "recruit": {"enabled": True, "paid": True},
        },
        "antique": {
            "enabled": True,
            "upgrade": True,
            "recruit": {"enabled": True, "paid": True},
        },
        "welfare": {"otherRewards": True},
        "battle": {
            "league": {"enabled": True, "hangupReward": True, "challenge": True},
            "arena": {"enabled": True, "sweep": True},
        },
        "activity": {"weekly": {"enabled": False}},
    }
    rt_state: dict[str, Any] = {
        "cooldowns": {
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_COOLDOWN_KEY}": now_ms + 900_000,
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_CFG_SIG_KEY}": compute_radar_config_sig(full_cfg),
            f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}": now_ms + 800_000,
            f"{HERO_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}": now_ms + 700_000,
            f"{ANTIQUE_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}": now_ms + 600_000,
            f"{ANTIQUE_CORE_MODULE_ID}:{ANTIQUE_CULTIVATION_COOLDOWN_KEY}": now_ms + 500_000,
            f"{HERO_GROWTH_MODULE_ID}:{HERO_STARUP_COOLDOWN_KEY}": now_ms + 400_000,
            f"{LEAGUE_MODULE_ID}:{LEAGUE_HANGUP_COOLDOWN_KEY}": now_ms + 300_000,
            f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": now_ms + 200_000,
            f"{ARENA_MODULE_ID}:{ARENA_SWEEP_COOLDOWN_KEY}": now_ms + 100_000,
        },
        "idleChestNextDueAt": now_ms + 350_000,
    }
    view = WakeupQueryView(now_ms=now_ms, desired_config=full_cfg, runtime_state=rt_state)

    non_island_cands = {}
    for mod in reg.modules:
        mod_id = mod.descriptor.module_id
        if mod_id.startswith("island."):
            continue
        cand = mod.resolve_next_wakeup(view)
        if cand is not None:
            non_island_cands[mod_id] = cand

    expected_modules = {
        WORLD_RADAR_MODULE_ID,
        WORLD_TREASURE_LOOT_MODULE_ID,
        HERO_FREE_RECRUIT_MODULE_ID,
        ANTIQUE_FREE_RECRUIT_MODULE_ID,
        ANTIQUE_CORE_MODULE_ID,
        HERO_GROWTH_MODULE_ID,
        "welfare.daily",
        LEAGUE_MODULE_ID,
        ARENA_MODULE_ID,
    }
    assert set(non_island_cands.keys()) == expected_modules
    earliest = select_earliest_wakeup(non_island_cands.values())
    assert earliest is not None
    assert earliest.module_id == ARENA_MODULE_ID
    assert earliest.wake_at_ms == now_ms + 100_000
