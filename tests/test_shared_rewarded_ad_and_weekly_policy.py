"""Unit tests for backend.engine.shared.{rewarded_ad, weekly_policy}."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from backend.engine import rewarded_ad_ledger
from backend.engine.core.contracts import (
    EligibilityView,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.rewarded_ad_ledger import (
    AD_EXHAUSTED_RECHECK_COOLDOWN_KEY,
    AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
    RewardedAdSessionLedger,
)
from backend.engine.shared import rewarded_ad, weekly_policy
from backend.vision.rewarded_ad import (
    AdExternalJumpError,
    RewardedAdResult,
    RewardedAdStatus,
)

_CST = timezone(timedelta(hours=8))


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=_CST).timestamp() * 1000)


# ---------------------------------------------------------------------------
# rewarded_ad seams
# ---------------------------------------------------------------------------


def test_read_ad_recheck_due_at_ms_is_single_source_with_ledger() -> None:
    assert rewarded_ad.read_ad_recheck_due_at_ms is rewarded_ad_ledger.read_ad_recheck_due_at_ms
    assert (
        rewarded_ad.read_ad_recheck_due_at_ms
        is rewarded_ad_ledger._read_recheck_due_from_runtime_state
    )

    ts_1015 = _ts_ms(2026, 12, 27, 10, 15, 0)
    ts_1030 = _ts_ms(2026, 12, 27, 10, 30, 0)

    rt_flat = {"cooldowns": {f"welfare.adShop:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}": ts_1015}}
    assert rewarded_ad.read_ad_recheck_due_at_ms(rt_flat, "welfare.adShop") == ts_1030

    rt_nested = {
        "moduleCooldowns": {"hero.adRecruit": {AD_EXHAUSTED_RECHECK_COOLDOWN_KEY: ts_1015}}
    }
    assert rewarded_ad.read_ad_recheck_due_at_ms(rt_nested, "hero.adRecruit") == ts_1030

    assert rewarded_ad.read_ad_recheck_due_at_ms({"cooldowns": {}}, "hero.adRecruit") is None
    assert (
        rewarded_ad.read_ad_recheck_due_at_ms(
            {"cooldowns": {f"hero.adRecruit:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}": True}},
            "hero.adRecruit",
        )
        is None
    )


def test_compute_and_evaluate_rewarded_ad_eligibility_second_half_hour_and_recheck() -> None:
    now_1010 = _ts_ms(2026, 12, 27, 10, 10, 0)
    now_1030 = _ts_ms(2026, 12, 27, 10, 30, 0)
    now_1040 = _ts_ms(2026, 12, 27, 10, 40, 0)

    # 12h after 10:10 is 22:10 -> aligned to 22:30
    expected_recheck = _ts_ms(2026, 12, 27, 22, 30, 0)
    assert rewarded_ad.compute_ad_recheck_due_at_ms(now_1010) == expected_recheck
    assert expected_recheck >= now_1010 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS

    # First half hour (:10) -> waits until :30
    view_early = EligibilityView(
        account_id=1,
        day_key="2026-12-27",
        now_ms=now_1010,
        desired_config={"welfare": {"rewardedAd": {"enabled": True}}},
    )
    elig_early = rewarded_ad.evaluate_rewarded_ad_eligibility(
        view_early, task_id="welfare.adShop:claim", module_id="welfare.adShop"
    )
    assert elig_early.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_early.wake_at_ms == now_1030

    # Second half hour (:40) -> runnable
    view_ok = EligibilityView(
        account_id=1,
        day_key="2026-12-27",
        now_ms=now_1040,
        desired_config={"welfare": {"rewardedAd": {"enabled": True}}},
    )
    elig_ok = rewarded_ad.evaluate_rewarded_ad_eligibility(
        view_ok, task_id="welfare.adShop:claim", module_id="welfare.adShop"
    )
    assert elig_ok.status is TaskEligibilityStatus.RUNNABLE

    # Active 12h recheck blocks even in second half hour
    view_recheck = EligibilityView(
        account_id=1,
        day_key="2026-12-27",
        now_ms=now_1040,
        desired_config={"welfare": {"rewardedAd": {"enabled": True}}},
        runtime_state={
            "cooldowns": {f"welfare.adShop:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}": expected_recheck}
        },
    )
    elig_recheck = rewarded_ad.evaluate_rewarded_ad_eligibility(
        view_recheck, task_id="welfare.adShop:claim", module_id="welfare.adShop"
    )
    assert elig_recheck.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_recheck.wake_at_ms == expected_recheck


def test_rewarded_ad_outcome_external_jump_and_non_success_drafts() -> None:
    now_ms = _ts_ms(2026, 12, 27, 10, 40, 0)
    ledger = RewardedAdSessionLedger()
    ctx = SimpleNamespace(
        now_ms=lambda: now_ms,
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 3}}},
        rewarded_ad_ledger=ledger,
        is_manual_trigger=False,
    )

    with pytest.raises(AdExternalJumpError):
        rewarded_ad.resolve_ad_player_outcome(
            ctx,  # type: ignore[arg-type]
            task_id="hero.adRecruit:claim",
            ad_result=RewardedAdResult(
                status=RewardedAdStatus.EXTERNAL_JUMP_DETECTED,
                ad_duration_s=0.0,
                settlement_dismissed=False,
                close_clicks=0,
                detail="外跳",
            ),
            external_jump_fallback_detail="fallback",
        )

    unavail = RewardedAdResult(
        status=RewardedAdStatus.AD_UNAVAILABLE,
        ad_duration_s=0.0,
        settlement_dismissed=False,
        close_clicks=0,
        detail="暂无广告",
    )
    decision, ts = rewarded_ad.resolve_ad_player_outcome(
        ctx,  # type: ignore[arg-type]
        task_id="hero.adRecruit:claim",
        ad_result=unavail,
        external_jump_fallback_detail="fallback",
    )
    draft = rewarded_ad.build_non_success_ad_draft(
        unavail,
        decision=decision,
        now_ms=ts,
        timeout_fallback_reason="超时",
    )
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.wake_at_ms is not None and draft.wake_at_ms > now_ms


def test_build_guarded_rewarded_ad_card_returns_none_when_inactive() -> None:
    ctx = SimpleNamespace(
        desired_config={},
        daily_ledger={},
        rewarded_ad_ledger=None,
        degradation=None,
        get_module_output=lambda _mid: None,
    )
    assert (
        rewarded_ad.build_guarded_rewarded_ad_card(
            ctx, module_id="hero.adRecruit", task_id="hero.adRecruit:claim"  # type: ignore[arg-type]
        )
        is None
    )


# ---------------------------------------------------------------------------
# weekly_policy seams
# ---------------------------------------------------------------------------


def test_weekly_policy_gating_phases_and_window_alignment() -> None:
    # 2026-12-25 is Friday (equipment day)
    fri_0700 = _ts_ms(2026, 12, 25, 7, 0, 0)
    fri_1000 = _ts_ms(2026, 12, 25, 10, 0, 0)
    fri_2100 = _ts_ms(2026, 12, 25, 21, 0, 0)
    thu_1000 = _ts_ms(2026, 12, 24, 10, 0, 0)

    cfg = {
        "activity": {
            "weekly": {
                "enabled": True,
                "equipment": {
                    "enabled": True,
                    "qualityOrder": "desc",
                    "timeRange": {"start": "08:00", "end": "20:00"},
                    "stopCondition": "score",
                    "scoreTarget": "20000",
                },
            }
        }
    }

    dec_thu = weekly_policy.evaluate_weekly_gating("equipment", now_ms=thu_1000, desired_config=cfg)
    assert dec_thu.phase == "non_event_day"
    assert dec_thu.suppressed is True
    assert dec_thu.wake_at_ms == _ts_ms(2026, 12, 25, 8, 0, 0)

    dec_before = weekly_policy.evaluate_weekly_gating("equipment", now_ms=fri_0700, desired_config=cfg)
    assert dec_before.phase == "before_window"
    assert dec_before.suppressed is True
    assert dec_before.wake_at_ms == _ts_ms(2026, 12, 25, 8, 0, 0)

    dec_active = weekly_policy.evaluate_weekly_gating("equipment", now_ms=fri_1000, desired_config=cfg)
    assert dec_active.phase == "active_window"
    assert dec_active.suppressed is False
    assert dec_active.quality_order_override == "desc"

    # Due crossing 20:00 aligns to next Friday 08:00
    eff_due, aligned = weekly_policy.align_due_with_weekly_window(fri_2100, dec_active)
    next_fri_0800 = _ts_ms(2027, 1, 1, 8, 0, 0)
    assert eff_due == next_fri_0800
    assert aligned == next_fri_0800

    # Panel truth score override triggers score_reached
    dec_reached = weekly_policy.evaluate_weekly_gating(
        "equipment", now_ms=fri_1000, desired_config=cfg, verified_score=20_000
    )
    assert dec_reached.phase == "score_reached"
    assert dec_reached.score_source == "panel_truth"
    assert "面板积分" in weekly_policy.format_weekly_score_display(dec_reached)


def test_plan_weekly_tiered_target_downgrades_and_triggers_stop_loss() -> None:
    # Feasible at configured 24k
    plan_ok = weekly_policy.plan_weekly_tiered_target(
        stop_condition="score",
        configured_target_score=24_000,
        current_score=4_000,
        projected_total_score=25_000,
    )
    assert plan_ok.should_proceed is True
    assert plan_ok.effective_target_score == 24_000
    assert plan_ok.downgraded is False

    # Downgrades 24k -> 20k when projected is 21k
    plan_down = weekly_policy.plan_weekly_tiered_target(
        stop_condition="score",
        configured_target_score=24_000,
        current_score=2_000,
        projected_total_score=21_000,
    )
    assert plan_down.should_proceed is True
    assert plan_down.effective_target_score == 20_000
    assert plan_down.downgraded is True
    assert plan_down.reason == "downgraded"

    # Below 16k floor -> stop loss
    plan_stop = weekly_policy.plan_weekly_tiered_target(
        stop_condition="score",
        configured_target_score=24_000,
        current_score=1_000,
        projected_total_score=15_500,
    )
    assert plan_stop.should_proceed is False
    assert plan_stop.stop_loss_triggered is True
    assert plan_stop.reason == "below_stop_loss_floor"


@pytest.mark.asyncio
async def test_weekly_score_and_cooldown_memory_persistence() -> None:
    now_ms = _ts_ms(2026, 12, 27, 15, 0, 0)
    ctx = SimpleNamespace(daily_ledger={}, runtime_state={})

    rec = await weekly_policy.record_weekly_estimated_score(
        ctx, "hero", delta=1_500, now_ms=now_ms, category="ORANGE", count=1
    )
    assert rec.estimated_score == 1_500
    assert rec.breakdown == {"ORANGE": 1}

    rec2 = await weekly_policy.record_weekly_verified_score(
        ctx, "hero", verified_score=18_000, now_ms=now_ms
    )
    assert rec2.effective_score == 18_000
    assert rec2.score_source == "panel_truth"

    await weekly_policy.persist_module_cooldowns(
        ctx, "hero.recruit", {"batch_next_due_at": now_ms + 60_000}
    )
    assert (
        weekly_policy.read_module_cooldown_ms(ctx.runtime_state, "hero.recruit", "batch_next_due_at")
        == now_ms + 60_000
    )
