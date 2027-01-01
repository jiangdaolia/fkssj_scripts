"""激励广告统一收口至每小时后半小时（Asia/Shanghai :30~:59）执行窗口单元测试（ADR-0023）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import (
    SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY,
    TaskExecutionContext,
)
from backend.engine.core.contracts import (
    EligibilityView,
    EntryVerificationResult,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.core.time_window import (
    SECOND_HALF_HOUR_WINDOW_REASON,
    SHANGHAI_TZ,
    align_to_second_half_hour_ms,
    is_in_second_half_hour,
)
from backend.engine.shared.rewarded_ad import (
    compute_ad_recheck_due_at_ms,
    persist_ad_recheck_due_at_ms,
    read_ad_recheck_due_at_ms,
)
from backend.engine.modules.antique.ad_recruit import AntiqueAdRecruitModule
from backend.engine.modules.battle.stage_ad_afk import BattleStageAdAfkModule
from backend.engine.modules.battle.trial_ad_sweep import BattleTrialAdSweepModule
from backend.engine.modules.hero.ad_recruit import HeroAdRecruitModule
from backend.engine.modules.welfare.ad_shop import (
    SHOP_TAB1_ROI,
    SHOP_TAB2_ROI,
    WelfareAdShopClaimTask,
    WelfareAdShopModule,
)
from backend.engine.rewarded_ad_ledger import (
    AD_EXHAUSTED_RECHECK_COOLDOWN_KEY,
    AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
    AD_EXHAUSTED_RECHECK_REASON,
    AD_POOL_COOLDOWN_MS,
    AD_UNAVAILABLE_TASK_COOLDOWN_MS,
    RewardedAdSessionLedger,
    build_rewarded_ad_card_section,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.rewarded_ad import RewardedAdResult, RewardedAdStatus
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _all_ads_enabled_config() -> dict[str, Any]:
    return {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "maxPerWake": 0,
                "adShop": {"enabled": True, "items": ["legendHeroShard", "heroExp"]},
                "heroRecruit": {"enabled": True},
                "antiqueRecruit": {"enabled": True},
                "trialSweep": {"enabled": True},
                "stageAfkBonus": {"enabled": True},
            }
        }
    }


def _make_ad_shop_frame() -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 235, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    x1, y1, x2, y2 = SHOP_TAB1_ROI
    hsv[y1:y2, x1:x2] = (100, 35, 190)
    x1, y1, x2, y2 = SHOP_TAB2_ROI
    hsv[y1:y2, x1:x2] = (20, 210, 240)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_align_to_second_half_hour_boundary_cases() -> None:
    t_00 = _shanghai_ms(2026, 12, 27, 14, 0, 0)
    t_15 = _shanghai_ms(2026, 12, 27, 14, 15, 23)
    t_29 = _shanghai_ms(2026, 12, 27, 14, 29, 59)
    t_30 = _shanghai_ms(2026, 12, 27, 14, 30, 0)
    t_45 = _shanghai_ms(2026, 12, 27, 14, 45, 12)
    t_59 = _shanghai_ms(2026, 12, 27, 14, 59, 59)

    assert align_to_second_half_hour_ms(t_00) == t_30
    assert align_to_second_half_hour_ms(t_15) == t_30
    assert align_to_second_half_hour_ms(t_29) == t_30
    assert align_to_second_half_hour_ms(t_30) == t_30
    assert align_to_second_half_hour_ms(t_45) == t_45
    assert align_to_second_half_hour_ms(t_59) == t_59

    assert is_in_second_half_hour(t_00) is False
    assert is_in_second_half_hour(t_29) is False
    assert is_in_second_half_hour(t_30) is True
    assert is_in_second_half_hour(t_59) is True


def test_all_five_rewarded_ad_tasks_gate_first_half_hour_and_run_in_second_half() -> None:
    """全部 5 个激励广告任务在前半小时（:00~:29）均返回 WAITING_SCHEDULE 至本小时 :30:00，后半小时（:30~:59）恢复 RUNNABLE。"""
    cfg = _all_ads_enabled_config()
    modules = (
        WelfareAdShopModule(),
        HeroAdRecruitModule(),
        AntiqueAdRecruitModule(),
        BattleTrialAdSweepModule(),
        BattleStageAdAfkModule(),
    )
    first_half_ms = _shanghai_ms(2026, 12, 27, 14, 12, 30)
    half_boundary_ms = _shanghai_ms(2026, 12, 27, 14, 30, 0)
    second_half_ms = _shanghai_ms(2026, 12, 27, 14, 48, 0)

    for mod in modules:
        unit = mod.task_units()[0]
        elig_fh = unit.evaluate_eligibility(
            EligibilityView(
                account_id=1,
                day_key="2026-12-27",
                now_ms=first_half_ms,
                desired_config=cfg,
            )
        )
        assert elig_fh.status is TaskEligibilityStatus.WAITING_SCHEDULE
        assert elig_fh.reason == SECOND_HALF_HOUR_WINDOW_REASON
        assert elig_fh.persistent_schedule is True
        assert elig_fh.wake_at_ms == half_boundary_ms

        for ok_ms in (half_boundary_ms, second_half_ms):
            elig_sh = unit.evaluate_eligibility(
                EligibilityView(
                    account_id=1,
                    day_key="2026-12-27",
                    now_ms=ok_ms,
                    desired_config=cfg,
                )
            )
            assert elig_sh.status is TaskEligibilityStatus.RUNNABLE


@pytest.mark.asyncio
async def test_recheck_and_ledger_cooldowns_align_to_second_half_hour() -> None:
    """12 小时复检冷却、单任务 15m 冷却与 30m 共享广告池冷却若落在前半小时均自动对齐至本小时 :30:00。"""
    cfg = _all_ads_enabled_config()
    task = WelfareAdShopClaimTask()

    # 1. 手动触发于前半小时 14:10 耗尽 -> +12h 为次日 02:10 -> 对齐至次日 02:30:00
    t_1410 = _shanghai_ms(2026, 12, 27, 14, 10, 0)
    expected_recheck = _shanghai_ms(2026, 12, 28, 2, 30, 0)
    assert compute_ad_recheck_due_at_ms(t_1410) == expected_recheck

    ctx = TaskExecutionContext.standalone(desired_config=cfg, now_ms=t_1410)
    await persist_ad_recheck_due_at_ms(
        ctx,
        module_id="welfare.adShop",
        next_due_at_ms=t_1410 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
    )
    assert read_ad_recheck_due_at_ms(ctx.runtime_state, "welfare.adShop") == expected_recheck

    # 即便历史 runtime_state 残留了前半小时时间戳 02:10，只读评估仍按对齐后的 02:30:00 门控
    legacy_rt = {"cooldowns": {f"welfare.adShop:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}": t_1410 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS}}
    elig_legacy = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-28",
            now_ms=_shanghai_ms(2026, 12, 28, 2, 15, 0),
            desired_config=cfg,
            runtime_state=legacy_rt,
        )
    )
    assert elig_legacy.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_legacy.reason == AD_EXHAUSTED_RECHECK_REASON
    assert elig_legacy.wake_at_ms == expected_recheck

    # 2. 14:50 触发 15m AD_UNAVAILABLE（原 15:05）-> 对齐至 15:30:00
    t_1450 = _shanghai_ms(2026, 12, 27, 14, 50, 0)
    t_1530 = _shanghai_ms(2026, 12, 27, 15, 30, 0)
    ledger = RewardedAdSessionLedger(epoch="ep-align-cd")
    ledger.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=t_1450, desired_config=cfg)
    elig_15m = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-27",
            now_ms=t_1450 + 5_000,
            desired_config=cfg,
            module_services={"welfare.rewarded_ad.ledger": ledger},
        )
    )
    assert elig_15m.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_15m.wake_at_ms == t_1530

    # 3. 14:40 触发 30m 共享广告池冷却（原 15:10）-> 对齐至 15:30:00
    t_1440 = _shanghai_ms(2026, 12, 27, 14, 40, 0)
    ledger_pool = RewardedAdSessionLedger(epoch="ep-align-pool")
    ledger_pool.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=t_1440, desired_config=cfg)
    ledger_pool.record_outcome("hero.adRecruit:claim", "AD_UNAVAILABLE", now_ms=t_1440 + 1_000, desired_config=cfg)
    ledger_pool.record_outcome("antique.adRecruit:claim", "AD_UNAVAILABLE", now_ms=t_1440 + 2_000, desired_config=cfg)
    assert ledger_pool.pool_cooldown_until_ms == t_1440 + 2_000 + AD_POOL_COOLDOWN_MS
    elig_pool = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-27",
            now_ms=t_1440 + 5_000,
            desired_config=cfg,
            module_services={"welfare.rewarded_ad.ledger": ledger_pool},
        )
    )
    assert elig_pool.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_pool.wake_at_ms == t_1530

    # 4. 14:35 触发 15m 冷却（14:50 仍在后半小时）-> 原样保留 14:50:00
    t_1435 = _shanghai_ms(2026, 12, 27, 14, 35, 0)
    ledger_keep = RewardedAdSessionLedger(epoch="ep-keep")
    ledger_keep.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=t_1435, desired_config=cfg)
    elig_keep = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-27",
            now_ms=t_1435 + 1_000,
            desired_config=cfg,
            module_services={"welfare.rewarded_ad.ledger": ledger_keep},
        )
    )
    assert elig_keep.wake_at_ms == t_1435 + AD_UNAVAILABLE_TASK_COOLDOWN_MS


@pytest.mark.asyncio
async def test_ad_shop_stops_before_next_ad_when_crossing_into_first_half_hour_and_manual_trigger_exempt() -> None:
    """14:59:50 领完第 1 项后跨入 15:00:10 前半小时 -> 停止新开第 2 条广告并顺延至 15:30:00；手动触发则在前半小时豁免放行。"""
    store = VisionTemplateStore()
    ad_shop = _make_ad_shop_frame()
    cfg = _all_ads_enabled_config()

    def _register_shop(ocr: Any, fid: str, item_texts: dict[str, list[str]]) -> None:
        ocr.register(
            fid,
            "ad_shop_tabs_band",
            [OcrLine("折扣商店", 0.99, (0, 0, 100, 30)), OcrLine("广告商店", 0.99, (0, 0, 100, 30))],
        )
        ocr.register(
            fid,
            "ad_shop_footer",
            [OcrLine("购买首充礼包或者VIP3以上解锁跳过广告特权", 0.99, (20, 10, 600, 50))],
        )
        ocr.register(
            fid,
            "ad_shop_body",
            [OcrLine("传说英雄万能碎片", 0.99, (10, 10, 200, 40)), OcrLine("英雄经验", 0.99, (10, 10, 200, 40))],
        )
        for k, txts in item_texts.items():
            ocr.register(
                fid,
                f"ad_shop_slot_{k}",
                [OcrLine(t, 0.99, (20, 20, 150, 60)) for t in txts],
            )

    # Case 1: 14:59:50 领第 1 条期间跨到 15:00:10 -> 不再开第 2 条广告，保留已领进展并顺延至 15:30:00
    t_145950 = _shanghai_ms(2026, 12, 27, 14, 59, 50)
    t_153000 = _shanghai_ms(2026, 12, 27, 15, 30, 0)
    bundle = build_offline_platform_ports(
        frames=[("shop_0", ad_shop), ("shop_1", ad_shop)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=t_145950,
        repeat_last=True,
    )
    _register_shop(
        bundle.ocr,
        "shop_0",
        {"legendHeroShard": ["今日可领取1次", "免费"], "heroExp": ["今日可领取1次", "免费"]},
    )
    _register_shop(
        bundle.ocr,
        "shop_1",
        {"legendHeroShard": ["已售完"], "heroExp": ["今日可领取1次", "免费"]},
    )

    watched: list[int] = []

    class _ClockAdvancingPlayer:
        def watch_rewarded_ad(self, **_kw: Any) -> RewardedAdResult:
            watched.append(1)
            bundle.clock.advance(20.0)  # 14:59:50 -> 15:00:10（跨入前半小时）
            return RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 20.0, True, 1, "ok")

    f0 = bundle.ports.window.capture_frame()
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=cfg,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-cross-hour")},
    )
    draft = await WelfareAdShopClaimTask(player_factory=lambda _c: _ClockAdvancingPlayer()).execute(
        ctx,
        entry=EntryVerificationResult.ok(target_name="广告商店", frame_id=f0.frame_id, panel_session={"ad_shop_frame": f0}),
    )
    assert len(watched) == 1
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.persistent_schedule is True
    assert draft.wake_at_ms == t_153000
    assert draft.claimed_made_progress is True
    assert len(draft.action_evidences) == 1

    # Case 2: 手动一键触发（is_manual_trigger=True）在前半小时 14:10 豁免后半小时限制，正常播完广告
    t_1410 = _shanghai_ms(2026, 12, 27, 14, 10, 0)
    bundle_m = build_offline_platform_ports(
        frames=[("shop_m0", ad_shop), ("shop_m1", ad_shop)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=t_1410,
        repeat_last=True,
    )
    _register_shop(bundle_m.ocr, "shop_m0", {"legendHeroShard": ["今日可领取1次", "免费"]})
    _register_shop(bundle_m.ocr, "shop_m1", {"legendHeroShard": ["已售完"]})
    manual_watched: list[int] = []

    class _ManualPlayer:
        def watch_rewarded_ad(self, **_kw: Any) -> RewardedAdResult:
            manual_watched.append(1)
            return RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 15.0, True, 1, "ok")

    fm0 = bundle_m.ports.window.capture_frame()
    cfg_single = {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "adShop": {"enabled": True, "items": ["legendHeroShard"]},
            }
        }
    }
    ctx_m = TaskExecutionContext.standalone(
        ports=bundle_m.ports,
        desired_config=cfg_single,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-manual-fh")},
    )
    ctx_m.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, True)
    draft_m = await WelfareAdShopClaimTask(player_factory=lambda _c: _ManualPlayer()).execute(
        ctx_m,
        entry=EntryVerificationResult.ok(target_name="广告商店", frame_id=fm0.frame_id, panel_session={"ad_shop_frame": fm0}),
    )
    assert len(manual_watched) == 1
    assert draft_m.claimed_made_progress is True
    assert draft_m.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_m.wake_at_ms == _shanghai_ms(2026, 12, 28, 2, 30, 0)


def test_welfare_card_shows_waiting_second_half_hour_in_first_half() -> None:
    """福利卡片在前半小时展示「等待后半小时 · 将于 XX:30 执行」，进入后半小时回归「待巡检」。"""
    cfg = _all_ads_enabled_config()
    t_first = _shanghai_ms(2026, 12, 27, 14, 15, 0)
    t_second = _shanghai_ms(2026, 12, 27, 14, 30, 0)

    sec_fh = build_rewarded_ad_card_section(None, now_ms=t_first, desired_config=cfg)
    for row in sec_fh["rows"]:
        assert row["state"] == "等待后半小时"
        assert "14:30" in row["detail"]

    sec_sh = build_rewarded_ad_card_section(None, now_ms=t_second, desired_config=cfg)
    for row in sec_sh["rows"]:
        assert row["state"] == "待巡检"


@pytest.mark.asyncio
async def test_scheduler_schedules_all_five_rewarded_ads_for_half_past_hour() -> None:
    """调度器在前半小时刷新全部 5 个激励广告任务后，earliest_any_schedule_wake_ms 准确指向本小时 :30:00。"""
    t_1410 = _shanghai_ms(2026, 12, 27, 14, 10, 0)
    t_1430 = _shanghai_ms(2026, 12, 27, 14, 30, 0)
    now_box = [t_1410]

    reg = ModuleRegistry(
        [
            WelfareAdShopModule(),
            HeroAdRecruitModule(),
            AntiqueAdRecruitModule(),
            BattleTrialAdSweepModule(),
            BattleStageAdAfkModule(),
        ]
    )
    sched = TaskScheduler(
        registry=reg,
        executor=TaskPipelineExecutor(),
        clock_fn=lambda: now_box[0],
        rewarded_ad_ledger=RewardedAdSessionLedger(epoch="ep-sched-sh"),
    )
    ctx = TaskExecutionContext.standalone(
        desired_config=_all_ads_enabled_config(),
        clock_fn=lambda: now_box[0],
        module_services={"welfare.rewarded_ad.ledger": sched.rewarded_ad_ledger},
    )
    await sched.refresh_eligibility(ctx)

    # 前半小时无 READY 广告任务，且最早定时唤醒精准落在 14:30:00
    assert sched.has_ready_schedulable_tasks(now_ms=t_1410) is False
    assert sched.earliest_any_schedule_wake_ms(now_ms=t_1410) == t_1430

    # 推进至 14:30:00 并触发唤醒 -> 广告任务立即可派发
    now_box[0] = t_1430
    sched.on_wake_tick(now_ms=t_1430, is_regular_wake=True, ctx=ctx)
    assert sched.has_ready_schedulable_tasks(now_ms=t_1430) is True
