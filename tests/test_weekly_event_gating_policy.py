"""周活动「活动日门控」共享策略与当日持久化估算积分台账回归测试（ADR-0035/0036/0037）。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EligibilityView
from backend.engine.mock_engine import SHANGHAI_TZ, format_shanghai_day
from backend.engine.modules.activity.weekly_policy import (
    ANTIQUE_STARUP_WEEKLY_SCORES,
    EQUIP_WEEKLY_SCORES,
    HERO_RECRUIT_CARD_WEEKLY_SCORE,
    HERO_STARUP_WEEKLY_SCORES,
    PET_WEEKLY_SCORES,
    WEEKLY_LEDGER_MODULE_ID,
    evaluate_weekly_gating,
    record_weekly_estimated_score,
    record_weekly_verified_score,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)
from backend.engine.protocol import EngineSink
from backend.store.database import StateStore


def _shanghai_ms(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0
) -> int:
    dt = datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ)
    return int(dt.timestamp() * 1000)


def _weekly_cfg(
    *,
    enabled: bool = True,
    sub_key: str = "equipment",
    sub_enabled: bool = True,
    time_range: dict[str, str] | None = None,
    stop_condition: str = "time",
    score_target: str = "unlimited",
    custom_score: int | None = None,
    quality_order: str | None = None,
) -> dict[str, Any]:
    sub: dict[str, Any] = {
        "enabled": sub_enabled,
        "timeRange": time_range or {"start": "00:00", "end": "24:00"},
        "stopCondition": stop_condition,
        "scoreTarget": score_target,
        "customScore": custom_score,
    }
    if quality_order is not None:
        sub["qualityOrder"] = quality_order
    return {"activity": {"weekly": {"enabled": enabled, sub_key: sub}}}


def test_weekly_gating_disabled_when_master_or_sub_switch_off() -> None:
    # 2026-12-24 是周四（非周五装备日）
    thursday_ms = _shanghai_ms(2026, 12, 24, 15, 0)

    d_master_off = evaluate_weekly_gating(
        "equipment",
        now_ms=thursday_ms,
        desired_config=_weekly_cfg(enabled=False, sub_enabled=True),
    )
    assert not d_master_off.gating_active
    assert not d_master_off.suppressed
    assert d_master_off.phase == "disabled"
    assert d_master_off.wake_at_ms is None
    assert d_master_off.quality_order_override is None

    d_sub_off = evaluate_weekly_gating(
        "equipment",
        now_ms=thursday_ms,
        desired_config=_weekly_cfg(enabled=True, sub_enabled=False),
    )
    assert not d_sub_off.gating_active
    assert not d_sub_off.suppressed
    assert d_sub_off.phase == "disabled"


def test_weekly_gating_weekdays_time_range_and_next_window_alignment() -> None:
    # 2026-12-21 周一, 22 周二, 23 周三, 24 周四, 25 周五, 26 周六, 27 周日
    # 1. 非周五（周四 18:30）-> 抑制并精准对齐到次日周五 08:30
    cfg_fri = _weekly_cfg(
        sub_key="equipment",
        time_range={"start": "08:30", "end": "22:00"},
        quality_order="desc",
    )
    d_thu = evaluate_weekly_gating(
        "equipment",
        now_ms=_shanghai_ms(2026, 12, 24, 18, 30),
        desired_config=cfg_fri,
    )
    assert d_thu.gating_active
    assert d_thu.suppressed
    assert d_thu.phase == "non_event_day"
    assert d_thu.wake_at_ms == _shanghai_ms(2026, 12, 25, 8, 30)
    assert d_thu.quality_order_override is None

    # 2. 周五窗前（周五 06:00）-> 抑制并精准对齐到当日周五 08:30
    d_before = evaluate_weekly_gating(
        "equipment",
        now_ms=_shanghai_ms(2026, 12, 25, 6, 0),
        desired_config=cfg_fri,
    )
    assert d_before.suppressed
    assert d_before.phase == "before_window"
    assert d_before.wake_at_ms == _shanghai_ms(2026, 12, 25, 8, 30)
    assert d_before.quality_order_override is None

    # 3. 周五窗内（周五 08:30 整点起含）-> 放行并透出 qualityOrder="desc"
    d_active = evaluate_weekly_gating(
        "equipment",
        now_ms=_shanghai_ms(2026, 12, 25, 8, 30),
        desired_config=cfg_fri,
    )
    assert not d_active.suppressed
    assert d_active.phase == "active_window"
    assert d_active.wake_at_ms is None
    assert d_active.window_start_ms == _shanghai_ms(2026, 12, 25, 8, 30)
    assert d_active.window_end_ms == _shanghai_ms(2026, 12, 25, 22, 0)
    assert d_active.next_window_start_ms == _shanghai_ms(2027, 1, 1, 8, 30)
    assert d_active.quality_order_override == "desc"

    # 4. 周五越窗（周五 22:00 整点起不含）-> 立即恢复抑制并对齐下周五 08:30
    d_after = evaluate_weekly_gating(
        "equipment",
        now_ms=_shanghai_ms(2026, 12, 25, 22, 0),
        desired_config=cfg_fri,
    )
    assert d_after.suppressed
    assert d_after.phase == "after_window"
    assert d_after.wake_at_ms == _shanghai_ms(2027, 1, 1, 8, 30)
    assert d_after.quality_order_override is None

    # 5. 支持 24:00 终点与周二海兽 / 周三藏品 / 周日英雄
    d_tue_pet = evaluate_weekly_gating(
        "pet",
        now_ms=_shanghai_ms(2026, 12, 22, 23, 59, 59),
        desired_config=_weekly_cfg(sub_key="pet", quality_order="desc"),
    )
    assert not d_tue_pet.suppressed
    assert d_tue_pet.quality_order_override == "desc"
    assert d_tue_pet.window_end_ms == _shanghai_ms(2026, 12, 23, 0, 0)

    d_wed_antique = evaluate_weekly_gating(
        "antique",
        now_ms=_shanghai_ms(2026, 12, 23, 12, 0),
        desired_config=_weekly_cfg(sub_key="antique"),
    )
    assert not d_wed_antique.suppressed
    assert d_wed_antique.quality_order_override is None

    d_sun_hero = evaluate_weekly_gating(
        "hero",
        now_ms=_shanghai_ms(2026, 12, 27, 10, 0),
        desired_config=_weekly_cfg(sub_key="hero"),
    )
    assert not d_sun_hero.suppressed

    d_sat_hero = evaluate_weekly_gating(
        "hero",
        now_ms=_shanghai_ms(2026, 12, 26, 10, 0),
        desired_config=_weekly_cfg(
            sub_key="hero", time_range={"start": "09:00", "end": "23:00"}
        ),
    )
    assert d_sat_hero.suppressed
    assert d_sat_hero.wake_at_ms == _shanghai_ms(2026, 12, 27, 9, 0)


def test_weekly_score_tables_and_config_path_helpers() -> None:
    assert EQUIP_WEEKLY_SCORES == {
        "BLUE": 60,
        "PURPLE": 960,
        "ORANGE": 9_600,
        "RED": 72_000,
    }
    assert PET_WEEKLY_SCORES == {
        "BLUE": 100,
        "PURPLE": 2_000,
        "ORANGE": 16_000,
        "RED": 100_000,
    }
    assert HERO_STARUP_WEEKLY_SCORES == {
        "BLUE": 500,
        "PURPLE": 1_000,
        "ORANGE": 1_500,
        "RED": 2_000,
    }
    assert HERO_RECRUIT_CARD_WEEKLY_SCORE == 60
    assert ANTIQUE_STARUP_WEEKLY_SCORES == {
        "BLUE": 200,
        "PURPLE": 400,
        "ORANGE": 600,
        "RED": 600,
    }

    assert set(weekly_implemented_config_paths("equipment")) == {
        "activity.weekly.enabled",
        "activity.weekly.equipment.enabled",
        "activity.weekly.equipment.qualityOrder",
        "activity.weekly.equipment.timeRange",
        "activity.weekly.equipment.stopCondition",
        "activity.weekly.equipment.scoreTarget",
        "activity.weekly.equipment.customScore",
    }
    assert ("activity", "weekly", "equipment", "timeRange") in weekly_watched_config_paths(
        "equipment"
    )
    assert "activity.weekly.hero.qualityOrder" not in weekly_implemented_config_paths("hero")


def test_weekly_estimated_score_sqlite_persistence_restart_recovery_and_truth_injection(
    tmp_path: Path,
) -> None:
    """在真实 SQLite 持久化层验证当日估算积分累加、跨重启恢复、达标切回抑制、跨0点归零及二期真值注入。"""
    db_path = tmp_path / "weekly_ledger.db"
    store = StateStore(db_path)
    acc = store.create_account(
        nickname="周活动台账测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="weekly_ledger_01",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )
    acc_id = int(acc["id"])
    sink = EngineSink(store)

    fri_ms = _shanghai_ms(2026, 12, 25, 10, 0)
    cfg = _weekly_cfg(
        sub_key="equipment",
        time_range={"start": "08:00", "end": "23:00"},
        stop_condition="score",
        score_target="16000",
        quality_order="desc",
    )

    async def _run() -> None:
        ctx = TaskExecutionContext(
            account_id=acc_id,
            epoch="ep-1",
            desired_config=cfg,
            sink=sink,
            day_key=format_shanghai_day(fri_ms),
            daily_ledger=await sink.get_daily_ledger(acc_id, now_ms=fri_ms),
            runtime_state={},
            clock_fn=lambda: fri_ms,
        )

        # 第 1 件橙装 (+9600) -> 未达 16000
        rec1 = await record_weekly_estimated_score(
            ctx, "equipment", delta=9_600, now_ms=fri_ms, category="forge_ORANGE"
        )
        assert rec1.estimated_score == 9_600
        assert rec1.score_source == "estimated"
        d1 = evaluate_weekly_gating("equipment", now_ms=fri_ms, ctx=ctx)
        assert not d1.suppressed
        assert d1.effective_score == 9_600
        assert d1.target_score == 16_000
        assert not d1.score_reached

        # 模拟进程重启：重新打开 SQLite StateStore 并构造新 EligibilityView
        store_restarted = StateStore(db_path)
        reloaded_ledger = store_restarted.get_real_engine_daily_ledger(
            acc_id, now_ms=fri_ms
        )
        assert (
            reloaded_ledger["moduleStates"][WEEKLY_LEDGER_MODULE_ID]["equipment"][
                "estimatedScore"
            ]
            == 9_600
        )
        view_after_restart = EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(fri_ms),
            now_ms=fri_ms + 60_000,
            desired_config=cfg,
            daily_ledger=reloaded_ledger,
            runtime_state={},
        )
        d_restarted = evaluate_weekly_gating(
            "equipment", now_ms=fri_ms + 60_000, view=view_after_restart
        )
        assert not d_restarted.suppressed
        assert d_restarted.effective_score == 9_600

        # 第 2 件橙装 (+9600 -> 19200 >= 16000) -> 立即达标并切回抑制态，对齐下周五 08:00
        rec2 = await record_weekly_estimated_score(
            ctx, "equipment", delta=9_600, now_ms=fri_ms + 120_000, category="forge_ORANGE"
        )
        assert rec2.estimated_score == 19_200
        d2 = evaluate_weekly_gating("equipment", now_ms=fri_ms + 120_000, ctx=ctx)
        assert d2.suppressed
        assert d2.phase == "score_reached"
        assert d2.score_reached
        assert d2.wake_at_ms == _shanghai_ms(2027, 1, 1, 8, 0)
        assert "估算积分" in d2.summary

        # 跨自然日（下周五）自动归零，不继承上周估算积分
        next_fri_ms = _shanghai_ms(2027, 1, 1, 8, 0)
        next_fri_ledger = store_restarted.get_real_engine_daily_ledger(
            acc_id, now_ms=next_fri_ms
        )
        d_next_fri = evaluate_weekly_gating(
            "equipment",
            now_ms=next_fri_ms,
            desired_config=cfg,
            daily_ledger=next_fri_ledger,
        )
        assert not d_next_fri.suppressed
        assert d_next_fri.effective_score == 0

        # 二期面板真值积分注入：覆盖估算积分并可触发/解除达标裁决
        cfg_24k = _weekly_cfg(
            sub_key="equipment",
            time_range={"start": "08:00", "end": "23:00"},
            stop_condition="score",
            score_target="24000",
        )
        ctx.desired_config = cfg_24k
        d_before_truth = evaluate_weekly_gating(
            "equipment", now_ms=fri_ms + 180_000, ctx=ctx
        )
        assert not d_before_truth.suppressed  # 19200 < 24000

        # 方式 A：直接参数注入二期面板真值积分
        d_param_truth = evaluate_weekly_gating(
            "equipment",
            now_ms=fri_ms + 180_000,
            ctx=ctx,
            verified_score=25_000,
        )
        assert d_param_truth.suppressed
        assert d_param_truth.phase == "score_reached"
        assert d_param_truth.score_source == "panel_truth"
        assert d_param_truth.effective_score == 25_000

        # 方式 B：持久化写入当日真值积分，重启后仍生效
        rec_truth = await record_weekly_verified_score(
            ctx, "equipment", verified_score=24_500, now_ms=fri_ms + 180_000
        )
        assert rec_truth.score_source == "panel_truth"
        assert rec_truth.effective_score == 24_500
        assert rec_truth.estimated_score == 19_200
        reloaded_after_truth = store_restarted.get_real_engine_daily_ledger(
            acc_id, now_ms=fri_ms + 180_000
        )
        d_persisted_truth = evaluate_weekly_gating(
            "equipment",
            now_ms=fri_ms + 180_000,
            desired_config=cfg_24k,
            daily_ledger=reloaded_after_truth,
        )
        assert d_persisted_truth.suppressed
        assert d_persisted_truth.score_source == "panel_truth"
        assert d_persisted_truth.effective_score == 24_500

    asyncio.run(_run())


def test_weekly_custom_score_zero_suppresses_immediately() -> None:
    """schema 约定 customScore=0 表示不操作 -> 活动日窗口内也直接抑制。"""
    fri_ms = _shanghai_ms(2026, 12, 25, 10, 0)
    cfg = _weekly_cfg(
        sub_key="equipment",
        stop_condition="score",
        score_target="custom",
        custom_score=0,
    )
    decision = evaluate_weekly_gating("equipment", now_ms=fri_ms, desired_config=cfg)
    assert decision.gating_active
    assert decision.suppressed
    assert decision.phase == "score_reached"
    assert decision.target_score == 0
    assert decision.wake_at_ms == _shanghai_ms(2027, 1, 1, 0, 0)


def test_shared_plan_weekly_tiered_target_unifies_custom_unlimited_time_and_downgrade() -> None:
    """Standards Smell 1：共享阶梯降档纯函数对 time/unlimited/custom/24000->20000->16000/16000 止损行为一致。"""
    from backend.engine.modules.activity.weekly_policy import plan_weekly_tiered_target

    # 1. time 与 unlimited 均豁免 16,000 底线
    p_time = plan_weekly_tiered_target(
        stop_condition="time",
        configured_target_score=None,
        current_score=0,
        projected_total_score=500,
    )
    assert p_time.should_proceed is True and p_time.reason == "time_window"

    p_unlim = plan_weekly_tiered_target(
        stop_condition="score",
        score_target_raw="unlimited",
        configured_target_score=None,
        current_score=0,
        projected_total_score=500,
    )
    assert p_unlim.should_proceed is True and p_unlim.reason == "unlimited_target"

    # 2. custom=22,000 预估 18,000 -> 降档至 16,000；预估 15,000 -> 止损
    p_custom_down = plan_weekly_tiered_target(
        stop_condition="score",
        score_target_raw="custom",
        configured_target_score=22_000,
        current_score=0,
        projected_total_score=18_000,
    )
    assert p_custom_down.should_proceed is True
    assert p_custom_down.effective_target_score == 16_000
    assert p_custom_down.downgraded is True

    p_custom_stop = plan_weekly_tiered_target(
        stop_condition="score",
        score_target_raw="custom",
        configured_target_score=22_000,
        current_score=0,
        projected_total_score=15_000,
    )
    assert p_custom_stop.should_proceed is False
    assert p_custom_stop.stop_loss_triggered is True

    # 3. custom 显式设低于 16,000 的自定义目标（如 10,000）：满足时按自定义目标执行
    p_custom_low = plan_weekly_tiered_target(
        stop_condition="score",
        score_target_raw="custom",
        configured_target_score=10_000,
        current_score=0,
        projected_total_score=11_000,
    )
    assert p_custom_low.should_proceed is True
    assert p_custom_low.effective_target_score == 10_000
    assert p_custom_low.downgraded is False

    # 4. 降档后当前分已达生效档位 -> directly already_reached
    p_reached_after_down = plan_weekly_tiered_target(
        stop_condition="score",
        score_target_raw="24000",
        configured_target_score=24_000,
        current_score=16_500,
        projected_total_score=18_000,
    )
    assert p_reached_after_down.should_proceed is False
    assert p_reached_after_down.reason == "already_reached"
    assert p_reached_after_down.effective_target_score == 16_000
    assert p_reached_after_down.downgraded is True

