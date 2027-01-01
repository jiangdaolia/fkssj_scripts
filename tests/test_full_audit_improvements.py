"""全模块体检 P0/P1/P2 改善项专项回归测试。"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.core.contracts import (
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
)
from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
from backend.engine.core.registry import BaseAutonomousTask, BaseGameplayModule, ModuleDescriptor, ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.shared.rewarded_ad import (
    build_non_success_ad_draft,
    evaluate_rewarded_ad_eligibility,
)
from backend.engine.modules.battle._trial_layout import TrialTopRowState, classify_trial_top_row
from backend.engine.modules.battle.league_challenge import (
    LeagueOpponentSnapshot,
    select_lowest_power_opponent,
)
from backend.engine.modules.city_war.loop_logic import is_city_war_pre_open_grace
from backend.engine.modules.city_war.vision import _parse_hhmmss as parse_city_war_countdown_seconds
from backend.engine.modules.hero.free_recruit import (
    parse_free_recruit_countdown_s as parse_free_recruit_countdown_seconds,
    read_free_recruit_next_due_ms as read_free_recruit_cooldown_ms,
)
from backend.engine.modules.island._museum_vision import parse_countdown_seconds
from backend.engine.modules.island.resident.vision import _FRACTION_TOKEN_RE
from backend.engine.shared.time_utils import parse_duration_seconds_optional
from backend.engine.modules.island.farm import _format_farm_wait_summary
from backend.engine.modules.island.gather.diving import parse_diving_top_anchor
from backend.engine.modules.island.resident import ResidentOrderSnapshot, _evaluate_order_snapshot
from backend.engine.modules.world.radar.vision import (
    parse_refresh_countdown_s as parse_radar_refresh_countdown_s,
)
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.artifacts import SanitizedSnapshotStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.rewarded_ad.models import RewardedAdResult, RewardedAdStatus
from backend.vision.testing import build_offline_platform_ports


def _shanghai_ms(y: int, m: int, d: int, hh: int, mm: int, ss: int) -> int:
    dt = datetime.datetime(y, m, d, hh, mm, ss, tzinfo=ZoneInfo("Asia/Shanghai"))
    return int(dt.timestamp() * 1000)


def test_city_war_pre_open_grace_prevents_premature_exit_before_20_02() -> None:
    """城战 19:59:30 提前唤醒至 20:02:00 前处于热身宽限期，禁止提前退出跳过整场城战。"""
    assert is_city_war_pre_open_grace(_shanghai_ms(2026, 12, 26, 19, 57, 59)) is False
    assert is_city_war_pre_open_grace(_shanghai_ms(2026, 12, 26, 19, 59, 30)) is True
    assert is_city_war_pre_open_grace(_shanghai_ms(2026, 12, 26, 19, 59, 45)) is True
    assert is_city_war_pre_open_grace(_shanghai_ms(2026, 12, 26, 20, 1, 59)) is True
    assert is_city_war_pre_open_grace(_shanghai_ms(2026, 12, 26, 20, 2, 0)) is False


def test_farm_wait_summary_distinguishes_planted_crops_from_empty_field() -> None:
    """农田补种后若成熟时长待采样，不得误报「暂无在田作物」。"""
    ts = _shanghai_ms(2026, 12, 26, 13, 49, 1)
    assert "暂无在田作物" in _format_farm_wait_summary(ts, "farm_fallback_5m", has_planted_crops=False)
    planted_msg = _format_farm_wait_summary(ts, "farm_fallback_5m", has_planted_crops=True)
    assert "已补种作物" in planted_msg
    assert "暂无在田作物" not in planted_msg


def test_all_six_countdown_ocr_parsers_tolerate_dropped_colon_and_fullwidth() -> None:
    """全仓 6 处倒计时解析器均兼容冒号识为空格（如 02 28:20 / 00:10 24）及全角冒号。"""
    assert parse_duration_seconds_optional("02 28:20") == 2 * 3600 + 28 * 60 + 20
    assert parse_duration_seconds_optional("00:10 24") == 624
    assert parse_duration_seconds_optional("01：05") == 65
    assert parse_free_recruit_countdown_seconds("11 29:57后免费") == 11 * 3600 + 29 * 60 + 57
    assert parse_free_recruit_countdown_seconds("11:29 57后免费") == 11 * 3600 + 29 * 60 + 57
    assert parse_radar_refresh_countdown_s("刷新倒计时 03 12:05") == 3 * 3600 + 12 * 60 + 5
    assert parse_countdown_seconds("03 59:10") == 3 * 3600 + 59 * 60 + 10
    ok_div, div_s, _ = parse_diving_top_anchor([OcrLine("0 04:30", 0.99)])
    assert ok_div is True and div_s == 270
    assert parse_city_war_countdown_seconds("00 02:15") == 135


def test_trial_blue_btn_tolerates_small_green_noise_and_league_power_guards_dropped_wan() -> None:
    """试炼蓝色按钮允许 <=300px 微弱绿噪；积分赛同屏量级防呆避免漏识「万」送人头。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 52, 72), dtype=np.uint8)
    # 蓝色扫荡按钮约 15,000px + 边缘 40px 绿噪
    frame[605:685, 670:860] = (235, 130, 35)
    frame[605:607, 670:690] = (60, 200, 60)
    cls_res = classify_trial_top_row(frame)
    assert cls_res.state is TrialTopRowState.DIAMOND_EXHAUSTED
    assert 0 < cls_res.green_px <= 300

    # 490 万高战漏识「万」成 490，同屏其余对手为 300万 / 450万 -> 必须忽略异常低值 490
    opps = (
        LeagueOpponentSnapshot(0, 490, 1100, (700.0, 600.0), 4.0, red_px=6000),
        LeagueOpponentSnapshot(1, 3_000_000, 1050, (700.0, 750.0), 4.0, red_px=6000),
        LeagueOpponentSnapshot(2, 4_500_000, 1080, (700.0, 900.0), 4.0, red_px=6000),
    )
    picked = select_lowest_power_opponent(opps)
    assert picked is not None and picked.row_index == 1 and picked.power == 3_000_000


def test_rewarded_ad_loading_timeout_backs_off_first_and_wave_budget_short_circuits() -> None:
    """广告加载超时首次先退避 15 分钟复试，播放超时仍立即降级；波次配额满时前置零点击跳过。"""
    now_ms = 1_798_000_000_000
    ledger = RewardedAdSessionLedger(epoch="ep-1")
    cfg = {"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 1}}}

    # 1. 加载超时第 1 次 -> 15 分钟冷却退避（不降级）
    res_load = RewardedAdResult(RewardedAdStatus.FAILED_TIMEOUT, 14.0, False, 0, "广告加载超时（14.0s）未检测到广告顶栏")
    dec1 = ledger.record_outcome("welfare.adShop:claim", res_load.status, now_ms=now_ms, desired_config=cfg)
    draft1 = build_non_success_ad_draft(res_load, decision=dec1, now_ms=now_ms, timeout_fallback_reason="timeout")
    assert draft1.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft1.wake_at_ms is not None and draft1.wake_at_ms > now_ms

    # 2. 播放超时（非加载超时）-> 立即降级
    res_play = RewardedAdResult(RewardedAdStatus.FAILED_TIMEOUT, 75.0, False, 0, "广告播放超时（75.0s）")
    draft_play = build_non_success_ad_draft(res_play, decision=dec1, now_ms=now_ms, timeout_fallback_reason="timeout")
    assert draft_play.status is TaskOutcomeStatus.DEGRADED

    # 3. 波次配额满时前置拦截（零点击跳过）
    ledger.record_outcome("welfare.adShop:claim", RewardedAdStatus.REWARDED_COMPLETED, now_ms=now_ms + 1000, desired_config=cfg)
    elig = evaluate_rewarded_ad_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-26",
            now_ms=now_ms + 2000,
            desired_config=cfg,
            module_services={"welfare.rewarded_ad.ledger": ledger},
        ),
        task_id="hero.adRecruit:claim",
        module_id="hero.adRecruit",
    )
    assert elig.status is TaskEligibilityStatus.FINISHED_CYCLE


def test_free_recruit_cooldown_picks_max_and_resident_comma_and_filter_guard() -> None:
    """免费招募双源冷却取 max；居民分数兼容千分位逗号/全角斜杠，开启屏蔽规则时拒绝未知图标绕过。"""
    rt = {
        "cooldowns": {"hero.recruit:free_next_due_at": 1000},
        "moduleCooldowns": {"hero.recruit": {"free_next_due_at": 5000}},
    }
    assert read_free_recruit_cooldown_ms(rt, module_id="hero.recruit") == 5000

    m = _FRACTION_TOKEN_RE.search("1,250／20")
    assert m is not None
    assert int(m.group(1).replace(",", "")) == 1250
    assert int(m.group(2)) == 20

    snap = ResidentOrderSnapshot(active_tab=0, items=((None, 50, 10, False),), green_btn=True, blue_btn=False)
    ctx = CycleContext(
        account_id=1,
        epoch="ep-r",
        day_key="2026-12-26",
        desired_config={},
        projection=project_scheduling_config({}),
        sink=None,
    )
    from backend.engine.scheduling_projector import ResidentOrderProjection

    can_sub, reason, _, _ = _evaluate_order_snapshot(
        ctx,
        snap,
        ResidentOrderProjection(
            enabled=True,
            order_reward=True,
            daily_cap=0,
            stock_threshold=0,
            skip_crop_orders=False,
            skip_metal_orders=False,
            skip_production_required_orders=False,
            blocked_materials=("玉米",),
        ),
        forbidden_items=frozenset(),
    )
    assert can_sub is False and reason == "unidentified_item_filter_guard"


@pytest.mark.asyncio
async def test_degraded_task_captures_live_snapshot_before_withdraw_and_propagates_to_event(
    tmp_path: Path,
) -> None:
    """局部降级必须在 withdraw 关闭异常页面前抓存现场脱敏截图，并透传至 DegradedTaskRecord 与告警事件 meta.snapshotPath。"""
    live_dirty_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (30, 80, 190), dtype=np.uint8)
    bundle = build_offline_platform_ports(
        frames=[("dirty_modal", live_dirty_frame)],
        repeat_last=True,
        start_wall_ms=1_798_260_000_000,
    )
    snap_store = SanitizedSnapshotStore(artifacts_root=tmp_path / "artifacts", clock=bundle.clock)
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-snap",
        account_name="截图测试号",
        snapshot_store=snap_store,
    )

    class _FailingTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.snap:fail",
            display_name="现场截图测试",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            default_order=10,
            finish_scope=FinishScope.CYCLE,
            leaves_clean_hud=True,
        )

        def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
            _ = view
            return TaskEligibility.runnable()

        async def enter(self, ctx: TaskExecutionContext, *, session: Any = None) -> EntryVerificationResult:
            _ = (ctx, session)
            return EntryVerificationResult.failed("模拟进场验真失败", target_name="测试面板")

        async def execute(
            self, ctx: TaskExecutionContext, *, entry: EntryVerificationResult, session: Any = None
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed()

    class _DemoMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.snap", target_card="福利", domain="welfare")

        def task_units(self) -> tuple[BaseAutonomousTask, ...]:
            return (_FailingTask(),)

    reg = ModuleRegistry((_DemoMod(),))
    executor = TaskPipelineExecutor(
        config=TaskPipelineConfig(enforce_hud_gates=False, record_degradation_on_safety=False)
    )
    scheduler = TaskScheduler(registry=reg, executor=executor, clock_fn=bundle.clock.now_ms)
    ctx = CycleContext(
        account_id=2,
        epoch="ep-snap",
        day_key="2026-12-26",
        desired_config={},
        projection=project_scheduling_config({}),
        sink=None,
        ports=bundle.ports,
        safety=safety,
    )
    await scheduler.hydrate(ctx)
    steps = await scheduler.drain_until_quiescent(ctx, max_steps=3)
    assert len(steps) == 1
    assert steps[0].outcome.status is TaskOutcomeStatus.DEGRADED
    snap_path = steps[0].outcome.snapshot_path
    assert snap_path is not None and snap_path.endswith(".png")
    assert (tmp_path / "artifacts" / "snapshots" / "2" / snap_path).is_file()

    deg_rec = ctx.degradation.get_degraded_task("demo.snap:fail")
    assert deg_rec is not None and deg_rec.snapshot_path == snap_path
    assert steps[0].emitted_event is not None
    assert steps[0].emitted_event["meta"].get("snapshotPath") == snap_path
