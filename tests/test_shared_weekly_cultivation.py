"""跨玩法周培育共享日态管理、配置签名与阶梯目标规划深模块公开契约测试（Spec #356 / #369 / ADR-0040）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest

from backend.engine.core.contracts import (
    EligibilityView,
    TaskEligibilityStatus,
)
from backend.engine.shared.time_utils import SHANGHAI_TZ
from backend.engine.shared.weekly_cultivation import (
    WeeklyCultivationDailyState,
    WeeklyCultivationPlan,
    WeeklyCultivationSpec,
    build_weekly_cultivation_config_sig,
    evaluate_weekly_cultivation_settled_eligibility,
    persist_weekly_cultivation_cooldown,
    persist_weekly_cultivation_daily_state,
    plan_weekly_cultivation_target,
    read_weekly_cultivation_daily_state,
    resolve_weekly_cultivation_due_ms,
)
from backend.engine.shared.weekly_policy import evaluate_weekly_gating


def _ts_ms(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


class _DummyCtx:
    def __init__(
        self,
        *,
        desired_config: dict[str, Any],
        now_ms: int,
        daily_ledger: dict[str, Any] | None = None,
        runtime_state: dict[str, Any] | None = None,
        module_outputs: dict[str, Any] | None = None,
    ) -> None:
        self.account_id = 1
        self.desired_config = desired_config
        self._now_ms = now_ms
        self.day_key = ""
        self.daily_ledger = dict(daily_ledger or {})
        self.runtime_state = dict(runtime_state or {})
        self._outputs = dict(module_outputs or {})
        self.sink = None

    def now_ms(self) -> int:
        return self._now_ms

    def get_module_output(self, key: str) -> Any:
        return self._outputs.get(key)


def _sample_spec() -> WeeklyCultivationSpec:
    return WeeklyCultivationSpec(
        sub_key="hero",
        module_id="hero.growth",
        task_id="hero.growth:star_up",
        state_prefix="sunday",
        config_sig_sub_flag="wkh",
        cooldown_key="star_up_next_due_at",
        weekly_aligned_key="star_up_weekly_aligned_due_at",
        score_per_ticket=60,
        stop_loss_eligibility_reason="weekly_hero_stop_loss_16000",
        downgraded_reached_eligibility_reason="weekly_hero_downgraded_target_reached",
        extra_sig_parts=lambda cfg: (
            f"su={int(bool((cfg.get('hero') or {}).get('starUp', False)))}",
        ),
    )


def _hero_cfg(
    *,
    score_target: str = "24000",
    stop_condition: str = "score",
    star_up: bool = True,
    weekly_enabled: bool = True,
    weekly_hero: bool = True,
) -> dict[str, Any]:
    return {
        "hero": {"starUp": star_up},
        "activity": {
            "weekly": {
                "enabled": weekly_enabled,
                "hero": {
                    "enabled": weekly_hero,
                    "timeRange": {"start": "00:00", "end": "24:00"},
                    "stopCondition": stop_condition,
                    "scoreTarget": score_target,
                    "customScore": None,
                },
            }
        },
    }


def test_config_sig_reflects_weekly_and_domain_extra_parts() -> None:
    spec = _sample_spec()
    sig_a = build_weekly_cultivation_config_sig(_hero_cfg(score_target="24000"), spec=spec)
    sig_b = build_weekly_cultivation_config_sig(_hero_cfg(score_target="20000"), spec=spec)
    sig_c = build_weekly_cultivation_config_sig(_hero_cfg(star_up=False), spec=spec)

    assert sig_a != sig_b
    assert sig_a != sig_c
    assert "wkh=1" in sig_a
    assert "st=24000" in sig_a
    assert "su=1" in sig_a
    assert build_weekly_cultivation_config_sig(None, spec=spec) == ""


@pytest.mark.asyncio
async def test_daily_state_roundtrip_cross_day_and_config_sig_invalidation() -> None:
    spec = _sample_spec()
    now_ms = _ts_ms(2026, 12, 27, 10, 0)  # 周日
    cfg = _hero_cfg(score_target="24000")
    ctx = _DummyCtx(desired_config=cfg, now_ms=now_ms)

    await persist_weekly_cultivation_daily_state(
        ctx,
        spec,
        day_key="2026-12-27",
        now_ms=now_ms,
        effective_target_score=20_000,
        downgraded=True,
        target_reached=True,
        stop_loss_skipped=False,
        summary="已达降档目标 20000",
    )

    loaded = read_weekly_cultivation_daily_state(
        spec, day_key="2026-12-27", ctx=ctx
    )
    assert loaded == WeeklyCultivationDailyState(
        day_key="2026-12-27",
        config_sig=build_weekly_cultivation_config_sig(cfg, spec=spec),
        effective_target_score=20_000,
        downgraded=True,
        target_reached=True,
        stop_loss_skipped=False,
        summary="已达降档目标 20000",
    )

    # 跨日读取返回 None
    assert (
        read_weekly_cultivation_daily_state(spec, day_key="2026-12-28", ctx=ctx)
        is None
    )

    # 配置热更新（目标档位变动）自动解锁旧决策
    assert (
        read_weekly_cultivation_daily_state(
            spec,
            day_key="2026-12-27",
            desired_config=_hero_cfg(score_target="16000"),
            daily_ledger=ctx.daily_ledger,
        )
        is None
    )


def test_plan_weekly_cultivation_target_downgrade_stop_loss_and_ticket_math() -> None:
    # 1. 目标 24000，当前 1000 + 可升星 2000 + 300 张卡 * 60 = 21000 -> 降档至 20000，剩余缺口 19000 -> 317 张
    plan_down = plan_weekly_cultivation_target(
        gating_active=True,
        stop_condition="score",
        score_target_raw="24000",
        configured_target_score=24_000,
        current_score=1_000,
        pending_starup_score=2_000,
        ticket_balance=300,
        score_per_ticket=60,
    )
    assert isinstance(plan_down, WeeklyCultivationPlan)
    assert plan_down.should_proceed is True
    assert plan_down.downgraded is True
    assert plan_down.stop_loss_triggered is False
    assert plan_down.effective_target_score == 20_000
    assert plan_down.projected_total_score == 21_000
    assert plan_down.remaining_score_gap == 19_000
    assert plan_down.recommended_tickets == 317
    assert plan_down.reason == "downgraded"

    # 2. 总预估 15500 < 16000 止损底线 -> 触发止损留卡
    plan_stop = plan_weekly_cultivation_target(
        gating_active=True,
        stop_condition="score",
        score_target_raw="24000",
        configured_target_score=24_000,
        current_score=500,
        pending_starup_score=3_000,
        ticket_balance=200,
        score_per_ticket=60,
    )
    assert plan_stop.should_proceed is False
    assert plan_stop.stop_loss_triggered is True
    assert plan_stop.effective_target_score is None
    assert plan_stop.recommended_tickets == 0
    assert plan_stop.reason == "below_stop_loss_floor"

    # 3. unlimited 模式豁免 16000 止损底线
    plan_unlim = plan_weekly_cultivation_target(
        gating_active=True,
        stop_condition="score",
        score_target_raw="unlimited",
        configured_target_score=None,
        current_score=0,
        pending_starup_score=0,
        ticket_balance=10,
        score_per_ticket=60,
    )
    assert plan_unlim.should_proceed is True
    assert plan_unlim.stop_loss_triggered is False
    assert plan_unlim.reason == "unlimited_target"


@pytest.mark.asyncio
async def test_settled_eligibility_and_wakeup_resolution_with_aligned_unlock() -> None:
    spec = _sample_spec()
    sunday_ms = _ts_ms(2026, 12, 27, 10, 0)
    cfg = _hero_cfg(score_target="24000")
    ctx = _DummyCtx(desired_config=cfg, now_ms=sunday_ms)

    # 先写入当日止损结案态
    await persist_weekly_cultivation_daily_state(
        ctx,
        spec,
        day_key="2026-12-27",
        now_ms=sunday_ms,
        effective_target_score=None,
        downgraded=False,
        target_reached=False,
        stop_loss_skipped=True,
        summary="不足 16000 止损",
    )
    decision = evaluate_weekly_gating("hero", now_ms=sunday_ms, desired_config=cfg)
    view = EligibilityView(
        account_id=1,
        now_ms=sunday_ms,
        day_key="2026-12-27",
        desired_config=cfg,
        runtime_state=ctx.runtime_state,
        daily_ledger=ctx.daily_ledger,
    )
    elig = evaluate_weekly_cultivation_settled_eligibility(
        view, decision, spec, recheck_cooldown_s=1800
    )
    assert elig is not None
    assert elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig.reason == "weekly_hero_stop_loss_16000"
    assert elig.wake_at_ms == decision.next_window_start_ms

    # 唤醒解析对齐下周日
    due_settled = resolve_weekly_cultivation_due_ms(
        ctx,
        spec,
        is_enabled=lambda c: True,
        now_ms=sunday_ms,
    )
    assert due_settled == decision.next_window_start_ms

    # 写入周对齐冷却后，关闭周活动 -> 旧对齐冷却自动解锁返回 None
    aligned_ms = sunday_ms + 3600_000
    await persist_weekly_cultivation_cooldown(
        ctx, spec, next_due_at_ms=aligned_ms, weekly_aligned_due_at_ms=aligned_ms
    )
    due_unlocked = resolve_weekly_cultivation_due_ms(
        ctx,
        spec,
        is_enabled=lambda c: True,
        desired_config=_hero_cfg(weekly_enabled=False),
        now_ms=sunday_ms,
    )
    assert due_unlocked is None

    # 非周对齐的普通冷却仍正常生效
    plain_due = sunday_ms + 1800_000
    await persist_weekly_cultivation_cooldown(
        ctx, spec, next_due_at_ms=plain_due, weekly_aligned_due_at_ms=None
    )
    due_plain = resolve_weekly_cultivation_due_ms(
        ctx,
        spec,
        is_enabled=lambda c: True,
        desired_config=_hero_cfg(weekly_enabled=False),
        now_ms=sunday_ms,
    )
    assert due_plain == plain_due
