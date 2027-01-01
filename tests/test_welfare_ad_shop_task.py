"""福利 · 广告商店（`welfare.adShop` → `welfare.adShop:claim`）自治任务单元测试（Issue #176 / ADR-0023）。"""

from __future__ import annotations

import asyncio
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.card_assembler import CardAssembler
from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    FinishScope,
    PriorityTier,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.welfare.ad_shop import (
    AD_SHOP_FOOTER_ROI,
    AD_SHOP_ITEM_SPECS,
    SHOP_DRAG_FROM_PT,
    SHOP_DRAG_TO_PT,
    SHOP_PLATFORM_CLICK_PT,
    SHOP_TAB1_ROI,
    SHOP_TAB2_ADSHOP_PT,
    SHOP_TAB2_ROI,
    TASK_CLIPBOARD_PT,
    TASKBOARD_DISCOUNT_SHOP_GOTO_PT,
    TRADE_PORT_SHORTCUT_PT,
    WelfareAdShopClaimTask,
    WelfareAdShopModule,
    classify_ad_shop_slot,
    compute_ad_shop_tab_sat_delta,
    verify_ad_shop_context,
)
from backend.engine.rewarded_ad_ledger import (
    AD_POOL_COOLDOWN_MS,
    AD_UNAVAILABLE_TASK_COOLDOWN_MS,
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
)
from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import OcrLine, OperationInterruptedError
from backend.vision.rewarded_ad import AdExternalJumpError, RewardedAdResult, RewardedAdStatus
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.world_safety_frames import make_clean_hud_frame


def _make_shop_frame(*, tab2_active: bool) -> np.ndarray:
    """构造带真实 HSV 饱和度差异的合成商店帧（tab1 vs tab2）。"""
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 200, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    x1, y1, x2, y2 = SHOP_TAB1_ROI
    tx1, ty1, tx2, ty2 = SHOP_TAB2_ROI
    if tab2_active:
        hsv[y1:y2, x1:x2] = (20, 65, 190)
        hsv[ty1:ty2, tx1:tx2] = (20, 155, 220)
    else:
        hsv[y1:y2, x1:x2] = (20, 155, 220)
        hsv[ty1:ty2, tx1:tx2] = (20, 65, 190)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _make_trade_port_frame(store: VisionTemplateStore) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 180, dtype=np.uint8)
    anchor = store.get_ui_anchor("trade_close_x")
    tpl = anchor.image_bgr
    th, tw = tpl.shape[:2]
    cx, cy = anchor.roi.center
    x1 = max(0, cx - tw // 2)
    y1 = max(0, cy - th // 2)
    img[y1 : y1 + th, x1 : x1 + tw] = tpl
    return img


def _make_ad_config(
    *,
    enabled: bool = True,
    ad_shop_enabled: bool = True,
    items: list[str] | None = None,
    max_per_wake: int = 0,
) -> dict[str, Any]:
    return {
        "welfare": {
            "rewardedAd": {
                "enabled": enabled,
                "maxPerWake": max_per_wake,
                "adShop": {
                    "enabled": ad_shop_enabled,
                    "items": (
                        list(items)
                        if items is not None
                        else [s.key for s in AD_SHOP_ITEM_SPECS]
                    ),
                },
                "heroRecruit": {"enabled": True},
                "antiqueRecruit": {"enabled": True},
                "trialSweep": {"enabled": True},
                "stageAfkBonus": {"enabled": True},
            }
        }
    }


def _register_ad_shop_ocr(
    ocr: Any,
    frame_id: str,
    *,
    slot_texts: dict[str, list[str]] | None = None,
    footer_text: str = "购买首充礼包或者VIP3以上解锁跳过广告特权",
    body_texts: list[str] | None = None,
    tabs_texts: list[str] | None = None,
) -> None:
    ocr.register(frame_id, "ad_shop_tabs_band", [OcrLine(t, 0.99, (0, 0, 100, 30)) for t in (tabs_texts or ["折扣商店", "广告商店"])])
    ocr.register(frame_id, "ad_shop_footer", [OcrLine(footer_text, 0.99, (20, 10, 600, 50))] if footer_text else [])
    ocr.register(frame_id, "ad_shop_body", [OcrLine(t, 0.99, (10, 10, 200, 40)) for t in (body_texts or ["传说英雄万能碎片", "英雄经验"])])
    for spec in AD_SHOP_ITEM_SPECS:
        texts = (slot_texts or {}).get(spec.key, ["今日可领取1次", "免费"])
        ocr.register(
            frame_id,
            f"ad_shop_slot_{spec.key}",
            [OcrLine(t, 0.95, (20, 20, 150, 60)) for t in texts],
        )


class _ScriptedPlayer:
    """可控激励广告播放器替身，验证任务层与账本/异常治理契约。"""

    def __init__(self, outcomes: list[RewardedAdResult | BaseException]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def watch_rewarded_ad(self, **kwargs: Any) -> RewardedAdResult:
        self.calls.append(dict(kwargs))
        if not self._outcomes:
            raise AssertionError("ScriptedPlayer exhausted")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


def test_ad_shop_descriptor_contract_and_forbidden_zone_safety() -> None:
    mod = WelfareAdShopModule()
    assert mod.descriptor.module_id == "welfare.adShop"
    assert mod.descriptor.target_card == "福利"
    units = mod.task_units()
    assert len(units) == 1
    td = units[0].descriptor
    assert td.task_id == "welfare.adShop:claim"
    assert td.default_tier is PriorityTier.P3
    assert td.finish_scope is FinishScope.CYCLE
    assert td.preemptible is True
    assert td.leaves_clean_hud is True
    assert td.preempt_withdrawal_timeout_ms == 90_000
    assert td.panel_group == ""

    # 校验全部直接点击点 0 命中 10 类付费硬黑名单（无需 StrongContextProof）
    direct_pts = [
        TRADE_PORT_SHORTCUT_PT,
        SHOP_DRAG_FROM_PT,
        SHOP_DRAG_TO_PT,
        SHOP_PLATFORM_CLICK_PT,
        TASK_CLIPBOARD_PT,
        TASKBOARD_DISCOUNT_SHOP_GOTO_PT,
        SHOP_TAB2_ADSHOP_PT,
        *(spec.safe_click_pt for spec in AD_SHOP_ITEM_SPECS),
    ]
    for pt in direct_pts:
        assert DEFAULT_CALIBRATION.check_forbidden_click(pt[0], pt[1], exempt_zones=frozenset()) is None


def test_ad_shop_evaluate_eligibility_switches_cooldowns_budget_and_daily_state() -> None:
    task = WelfareAdShopClaimTask()
    t0 = 1_770_000_000_000

    # 1. 总开关关闭 -> DISABLED
    view_off = EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0, desired_config=_make_ad_config(enabled=False))
    assert task.evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED

    # 2. 子开关关闭 -> DISABLED
    view_sub_off = EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0, desired_config=_make_ad_config(ad_shop_enabled=False))
    assert task.evaluate_eligibility(view_sub_off).status is TaskEligibilityStatus.DISABLED

    # 3. 勾选商品列表为空 -> DISABLED
    view_empty = EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0, desired_config=_make_ad_config(items=[]))
    assert task.evaluate_eligibility(view_empty).status is TaskEligibilityStatus.DISABLED

    # 4. 单任务 15m AD_UNAVAILABLE 冷却 -> WAITING_SCHEDULE(persistent=False)
    ledger = RewardedAdSessionLedger(epoch="ep-1")
    ledger.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=t0, desired_config=_make_ad_config())
    view_task_cd = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=t0 + 1_000,
        desired_config=_make_ad_config(),
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    elig_cd = task.evaluate_eligibility(view_task_cd)
    assert elig_cd.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_cd.persistent_schedule is False
    assert elig_cd.wake_at_ms == t0 + AD_UNAVAILABLE_TASK_COOLDOWN_MS

    # 5. 跨任务 3 连败激活 30m 共享广告池冷却 -> WAITING_SCHEDULE 至 pool_cooldown_until_ms（对齐至后半小时）
    from backend.engine.core.time_window import align_to_second_half_hour_ms

    ledger.record_outcome("hero.adRecruit:claim", "AD_UNAVAILABLE", now_ms=t0 + 2_000, desired_config=_make_ad_config())
    ledger.record_outcome("antique.adRecruit:claim", "AD_UNAVAILABLE", now_ms=t0 + 3_000, desired_config=_make_ad_config())
    view_pool_cd = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=t0 + 5_000,
        desired_config=_make_ad_config(),
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    elig_pool = task.evaluate_eligibility(view_pool_cd)
    assert elig_pool.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_pool.persistent_schedule is False
    assert elig_pool.wake_at_ms == align_to_second_half_hour_ms(t0 + 3_000 + AD_POOL_COOLDOWN_MS)

    # 6. maxPerWake 波次预算耗尽 -> FINISHED_CYCLE (wave_ad_budget_exhausted)
    ledger_budget = RewardedAdSessionLedger(epoch="ep-2")
    cfg_lim = _make_ad_config(max_per_wake=1)
    ledger_budget.record_outcome("hero.adRecruit:claim", "REWARDED_COMPLETED", now_ms=t0, desired_config=cfg_lim)
    elig_budget = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-19",
            now_ms=t0 + 1_000,
            desired_config=cfg_lim,
            module_services={"welfare.rewarded_ad.ledger": ledger_budget},
        )
    )
    assert elig_budget.status is TaskEligibilityStatus.FINISHED_CYCLE
    assert elig_budget.reason == WAVE_AD_BUDGET_EXHAUSTED_REASON

    # 7. 12 小时复检冷却期内且已勾选商品均售完 -> WAITING_SCHEDULE(persistent=True)；
    # 若玩家新增未售完勾选商品 或 12 小时已到期 -> RUNNABLE（旧库仅有 dailyCompleted 无冷却时亦自动放行复检）
    from backend.engine.rewarded_ad_ledger import (
        AD_EXHAUSTED_RECHECK_COOLDOWN_KEY,
        AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
        AD_EXHAUSTED_RECHECK_REASON,
    )

    daily_done_state = {
        "dailyCompleted": True,
        "exhaustedToday": True,
        "soldOutItems": ["legendHeroShard", "heroExp"],
    }
    cooling_rt = {"cooldowns": {f"welfare.adShop:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}": t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS}}
    view_done = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=t0,
        desired_config=_make_ad_config(items=["legendHeroShard", "heroExp"]),
        module_daily_states={"welfare.adShop": daily_done_state},
        runtime_state=cooling_rt,
    )
    elig_done = task.evaluate_eligibility(view_done)
    assert elig_done.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_done.persistent_schedule is True
    assert elig_done.reason == AD_EXHAUSTED_RECHECK_REASON
    assert elig_done.wake_at_ms == t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS

    # 冷却期内新增未售完勾选商品 -> 突破冷却立即可运行
    view_added = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=t0,
        desired_config=_make_ad_config(items=["legendHeroShard", "heroExp", "blueprint"]),
        module_daily_states={"welfare.adShop": daily_done_state},
        runtime_state=cooling_rt,
    )
    assert task.evaluate_eligibility(view_added).status is TaskEligibilityStatus.RUNNABLE

    # 12 小时到期 -> 自动恢复 RUNNABLE
    view_expired = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
        desired_config=_make_ad_config(items=["legendHeroShard", "heroExp"]),
        module_daily_states={"welfare.adShop": daily_done_state},
        runtime_state=cooling_rt,
    )
    assert task.evaluate_eligibility(view_expired).status is TaskEligibilityStatus.RUNNABLE


def test_ad_shop_context_proof_rejects_discount_and_missing_anchors() -> None:
    store = VisionTemplateStore()
    ad_img = _make_shop_frame(tab2_active=True)
    disc_img = _make_shop_frame(tab2_active=False)

    bundle = build_offline_platform_ports(
        frames=[("ad_ok", ad_img), ("disc_neg", disc_img), ("ad_no_footer", ad_img), ("ad_with_discount_kw", ad_img)],
        template_store=store,
        jitter_scale=0.0,
    )
    _register_ad_shop_ocr(bundle.ocr, "ad_ok")
    _register_ad_shop_ocr(bundle.ocr, "disc_neg", footer_text="免费刷新", body_texts=["8折", "6折", "4折"])
    _register_ad_shop_ocr(bundle.ocr, "ad_no_footer", footer_text="")
    _register_ad_shop_ocr(bundle.ocr, "ad_with_discount_kw", body_texts=["4折", "英雄经验"])

    ctx = TaskExecutionContext.standalone(ports=bundle.ports, desired_config=_make_ad_config())

    # 正样本通过
    f_ok = bundle.ports.window.capture_frame()
    t1, t2, delta = compute_ad_shop_tab_sat_delta(f_ok.frame_bgr)
    assert delta >= 50.0 and t2 > t1
    proof_ok = verify_ad_shop_context(ctx, f_ok)
    assert proof_ok.verified is True
    assert proof_ok.negative_hits == ()

    # 折扣商店负样本拒绝
    f_disc = bundle.ports.window.capture_frame()
    proof_disc = verify_ad_shop_context(ctx, f_disc)
    assert proof_disc.verified is False
    assert proof_disc.sat_anchor_ok is False
    assert "免费刷新" in proof_disc.negative_hits

    # 缺失底部免广文案拒绝
    f_nofoot = bundle.ports.window.capture_frame()
    proof_nofoot = verify_ad_shop_context(ctx, f_nofoot)
    assert proof_nofoot.verified is False
    assert proof_nofoot.footer_anchor_ok is False

    # 即使饱和度与底部文案通过，只要正文出现 4折/6折/8折/免费刷新仍 100% 拒绝
    f_negkw = bundle.ports.window.capture_frame()
    proof_negkw = verify_ad_shop_context(ctx, f_negkw)
    assert proof_negkw.verified is False
    assert "4折" in proof_negkw.negative_hits


def test_ad_shop_primary_nav_claim_shortcut_and_daily_completion() -> None:
    """首选贸易港口复位路径 -> 领取 2 项（1 条正常完播 + 1 条免广短路）-> 正交验真全部已售完 -> FinishScope.DAILY。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    trade = _make_trade_port_frame(store)
    ad_shop = _make_shop_frame(tab2_active=True)
    shop_disc = _make_shop_frame(tab2_active=False)

    # 帧序列：
    # 1. entry_gate clean
    # 2. enter: 点贸易港口 -> trade
    # 3. enter: 关贸易港口 + 拖拽 + 点 SHOP 地台 -> shop_disc（商店打开）
    # 4. enter: 点第2标签广告商店 -> ad_init（legendHeroShard=可领, heroExp=可领）
    # 5. execute: 完播 legendHeroShard 后重拍 -> ad_after_1（legendHeroShard=已售完, heroExp=可领）
    # 6. execute: 免广短路 heroExp 后重拍 -> ad_after_2（两项全已售完）
    # 7. withdraw: 仍广告商店 -> 点红返回 -> exit_gate clean
    frames = [
        ("clean_0", clean),
        ("trade_open", trade),
        ("clean_after_trade_close", clean),
        ("shop_opened", shop_disc),
        ("ad_init", ad_shop),
        ("ad_after_1", ad_shop),
        ("ad_after_2", ad_shop),
        ("withdraw_shop", ad_shop),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    _register_ad_shop_ocr(
        bundle.ocr,
        "ad_init",
        slot_texts={"legendHeroShard": ["今日可领取1次", "免费"], "heroExp": ["今日可领取1次", "免费"]},
    )
    _register_ad_shop_ocr(
        bundle.ocr,
        "ad_after_1",
        slot_texts={"legendHeroShard": ["已售完"], "heroExp": ["今日可领取1次", "免费"]},
    )
    _register_ad_shop_ocr(
        bundle.ocr,
        "ad_after_2",
        slot_texts={"legendHeroShard": ["已售完"], "heroExp": ["•巴售完"]},
    )

    player = _ScriptedPlayer(
        [
            RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 25.0, True, 1, "ok"),
            RewardedAdResult(RewardedAdStatus.AD_FREE_SHORTCUT, 1.2, True, 0, "vip shortcut"),
        ]
    )
    ledger = RewardedAdSessionLedger(epoch="ep-shop-1")
    cfg = _make_ad_config(items=["legendHeroShard", "heroExp"], max_per_wake=3)
    task = WelfareAdShopClaimTask(player_factory=lambda _ctx: player)
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=cfg,
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )

    executor = TaskPipelineExecutor(config=TaskPipelineConfig(enforce_hud_gates=True))
    report = asyncio.run(executor.run_task_unit(task, ctx))

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms is not None
    assert abs(report.outcome.wake_at_ms - (ctx.now_ms() + 12 * 60 * 60 * 1000)) <= 60_000
    assert report.outcome.made_progress is True
    assert len(report.evidence.action_evidences) == 2
    assert report.evidence.daily_exhaustion is not None
    assert report.evidence.daily_exhaustion.is_positive_evidence is True
    # 仅 REWARDED_COMPLETED 扣 1 点预算，AD_FREE_SHORTCUT 不扣预算
    assert ledger.wave_watched_count == 1
    assert len(player.calls) == 2
    assert all(c["settlement_mode"] == "modal" for c in player.calls)

    # 校验使用了拖拽 (680,520)->(180,1040) 以及 heroExp 第 3 列左偏安全点 (695, 816)
    mouse_downs = [(a.x, a.y) for a in bundle.raw_input.actions if a.kind == "mouse_down"]
    mouse_ups = [(a.x, a.y) for a in bundle.raw_input.actions if a.kind == "mouse_up"]
    assert SHOP_DRAG_FROM_PT in mouse_downs
    assert SHOP_DRAG_TO_PT in mouse_ups
    click_coords = [(c.x, c.y) for c in bundle.raw_input.clicks]
    assert (168.0, 816.0) in click_coords
    assert (695.0, 816.0) in click_coords
    # 校验所有非 verified_anchor 点击 0 命中 10 类黑名单
    for c in bundle.raw_input.clicks:
        if "verified_anchor:trade_close_x" in c.label:
            continue
        assert DEFAULT_CALIBRATION.check_forbidden_click(c.x, c.y, exempt_zones=frozenset()) is None


def test_ad_shop_fallback_taskboard_nav_when_primary_misses() -> None:
    """首选路径未打开商店时自动切备选任务板中继路径：剪贴板 -> OCR 定位折扣商店前往 (725,837) -> 地台 -> 广告商店。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    trade = _make_trade_port_frame(store)
    taskboard = np.full((REF_WIN_H, REF_WIN_W, 3), 160, dtype=np.uint8)
    ad_shop = _make_shop_frame(tab2_active=True)

    frames = [
        ("clean_0", clean),  # entry_gate
        ("trade_open", trade),  # primary: open trade
        ("clean_after_trade_close", clean),  # primary: confirmed clean HUD after trade_close_x
        ("primary_still_clean", clean),  # primary: after drag+click still clean -> fallback!
        ("taskboard_open", taskboard),  # fallback: clipboard opened
        ("shop_opened_fb", ad_shop),  # fallback: after goto+platform
        ("ad_tab_fb", ad_shop),  # fallback: after tab2 click -> verified
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    bundle.ocr.register(
        "taskboard_open",
        "taskboard_list",
        [
            OcrLine("在折扣商店中购买1次商品", 0.99, (76, 204, 434, 238)),
            OcrLine("前往", 0.95, (634, 260, 700, 296)),
        ],
    )
    _register_ad_shop_ocr(
        bundle.ocr,
        "ad_tab_fb",
        slot_texts={"legendHeroShard": ["已售完"]},
    )

    cfg = _make_ad_config(items=["legendHeroShard"])
    task = WelfareAdShopClaimTask(player_factory=lambda _ctx: _ScriptedPlayer([]))
    ctx = TaskExecutionContext.standalone(ports=bundle.ports, desired_config=cfg, now_ms=1_770_000_000_000)

    report = asyncio.run(TaskPipelineExecutor().run_task_unit(task, ctx))
    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms is not None
    assert abs(report.outcome.wake_at_ms - (ctx.now_ms() + 12 * 60 * 60 * 1000)) <= 60_000
    assert report.entry_result is not None
    assert report.entry_result.verified is True
    click_coords = [(c.x, c.y) for c in bundle.raw_input.clicks]
    assert TASK_CLIPBOARD_PT in click_coords
    assert any(abs(x - TASKBOARD_DISCOUNT_SHOP_GOTO_PT[0]) <= 1.0 and 820.0 <= y <= 856.0 for x, y in click_coords)


def test_ad_shop_preempt_and_wave_budget_yield_never_mark_daily() -> None:
    """单条完播并核验正交证据后：命中软抢占返回 PREEMPTED；命中波次预算耗尽以 FinishScope.CYCLE 让出（绝不误标 DAILY）。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    trade = _make_trade_port_frame(store)
    ad_shop = _make_shop_frame(tab2_active=True)

    # Case A: 命中软抢占
    frames_a = [
        ("clean_0", clean),
        ("trade_open", trade),
        ("clean_after_trade_close", clean),
        ("shop_open", ad_shop),
        ("ad_init", ad_shop),
        ("ad_after_1", ad_shop),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle_a = build_offline_platform_ports(
        frames=frames_a, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    _register_ad_shop_ocr(bundle_a.ocr, "ad_init")
    _register_ad_shop_ocr(bundle_a.ocr, "ad_after_1", slot_texts={"legendHeroShard": ["已售完"]})
    preempt_flag = {"hit": False}

    class _PreemptTriggerPlayer(_ScriptedPlayer):
        def watch_rewarded_ad(self, **kwargs: Any) -> RewardedAdResult:
            preempt_flag["hit"] = True
            return super().watch_rewarded_ad(**kwargs)

    player_a = _PreemptTriggerPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 20.0, True, 1, "ok")])
    ledger_a = RewardedAdSessionLedger(epoch="ep-preempt")
    ctx_a = TaskExecutionContext.standalone(
        ports=bundle_a.ports,
        desired_config=_make_ad_config(items=["legendHeroShard", "legendSkillBook"]),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger_a},
    )
    ctx_a._preempt_check_fn = lambda: preempt_flag["hit"]
    rep_a = asyncio.run(TaskPipelineExecutor().run_task_unit(WelfareAdShopClaimTask(player_factory=lambda _c: player_a), ctx_a))
    assert rep_a.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert rep_a.outcome.made_progress is True
    assert len(player_a.calls) == 1

    # Case B: maxPerWake=1 耗尽 -> FinishScope.CYCLE，绝不误标 DAILY
    bundle_b = build_offline_platform_ports(
        frames=frames_a, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    _register_ad_shop_ocr(bundle_b.ocr, "ad_init")
    _register_ad_shop_ocr(bundle_b.ocr, "ad_after_1", slot_texts={"legendHeroShard": ["已售完"]})
    player_b = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 22.0, True, 1, "ok")])
    ledger_b = RewardedAdSessionLedger(epoch="ep-budget")
    ctx_b = TaskExecutionContext.standalone(
        ports=bundle_b.ports,
        desired_config=_make_ad_config(items=["legendHeroShard", "legendSkillBook"], max_per_wake=1),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger_b},
    )
    rep_b = asyncio.run(TaskPipelineExecutor().run_task_unit(WelfareAdShopClaimTask(player_factory=lambda _c: player_b), ctx_b))
    assert rep_b.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_b.outcome.finish_scope is FinishScope.CYCLE
    assert rep_b.outcome.made_progress is True
    assert ledger_b.is_wave_budget_exhausted(ctx_b.desired_config) is True
    assert len(player_b.calls) == 1


def test_ad_shop_three_tier_error_governance_and_dry_run() -> None:
    """校验 AD_UNAVAILABLE(15m/3连败降级)、FAILED_TIMEOUT(降级)、EXTERNAL_JUMP_DETECTED(零点击熔断)、OperationInterruptedError(穿透)与 dry_run。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    trade = _make_trade_port_frame(store)
    ad_shop = _make_shop_frame(tab2_active=True)

    def _run_with(
        player_outcome: RewardedAdResult | BaseException,
        *,
        ledger: RewardedAdSessionLedger | None = None,
        dry_run: bool = False,
        safety: SafetyRuntime | None = None,
    ):
        frames = [
            ("clean_0", clean),
            ("trade_open", trade),
            ("clean_after_trade_close", clean),
            ("shop_open", ad_shop),
            ("ad_init", ad_shop),
            ("withdraw_in_shop", ad_shop),
            ("withdraw_in_shop_2", ad_shop),
            ("withdraw_clean", clean),
            ("exit_clean", clean),
        ]
        bundle = build_offline_platform_ports(
            frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
        )
        _register_ad_shop_ocr(bundle.ocr, "ad_init")
        p = _ScriptedPlayer([player_outcome]) if not dry_run else _ScriptedPlayer([])
        ctx = TaskExecutionContext.standalone(
            ports=bundle.ports,
            safety=safety,
            desired_config=_make_ad_config(items=["legendHeroShard"]),
            now_ms=1_770_000_000_000,
            dry_run=dry_run,
            module_services={"welfare.rewarded_ad.ledger": ledger or RewardedAdSessionLedger(epoch="ep-err")},
        )
        rep = asyncio.run(
            TaskPipelineExecutor().run_task_unit(
                WelfareAdShopClaimTask(player_factory=lambda _c: p),
                ctx,
                dry_run=dry_run,
            )
        )
        return rep, bundle, p

    # 1. dry_run=True -> 零业务点击
    rep_dry, bundle_dry, player_dry = _run_with(
        RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 1.0, True, 1, "unused"),
        dry_run=True,
    )
    assert rep_dry.outcome.status is TaskOutcomeStatus.COMPLETED
    assert len(player_dry.calls) == 0
    assert (168.0, 816.0) not in [(c.x, c.y) for c in bundle_dry.raw_input.clicks]

    # 2. AD_UNAVAILABLE -> 15m 非持久 WAITING_SCHEDULE；冷却到期后单任务第 3 次失败 -> DEGRADED
    ledger_u = RewardedAdSessionLedger(epoch="ep-u")
    rep_u1, bundle_u1, _ = _run_with(
        RewardedAdResult(RewardedAdStatus.AD_UNAVAILABLE, 1.0, False, 0, "暂无广告"),
        ledger=ledger_u,
    )
    assert rep_u1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_u1.outcome.persistent_schedule is False
    assert rep_u1.outcome.wake_at_ms == ledger_u.task_cooldown_until_ms("welfare.adShop:claim")
    assert rep_u1.outcome.wake_at_ms is not None
    assert abs(rep_u1.outcome.wake_at_ms - (bundle_u1.ports.clock.now_ms() + AD_UNAVAILABLE_TASK_COOLDOWN_MS)) <= 2_000

    # 模拟此前已发生 2 次已过冷却窗的历史失败，本次第 3 次失败触发单任务降级
    ledger_u3 = RewardedAdSessionLedger(epoch="ep-u3")
    past_ms = bundle_u1.ports.clock.now_ms() - 40 * 60 * 1000
    ledger_u3.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=past_ms)
    ledger_u3.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=past_ms + 1_000)
    rep_u3, _, _ = _run_with(
        RewardedAdResult(RewardedAdStatus.AD_UNAVAILABLE, 1.0, False, 0, "暂无广告"),
        ledger=ledger_u3,
    )
    assert rep_u3.outcome.status is TaskOutcomeStatus.DEGRADED

    # 3. FAILED_TIMEOUT -> DEGRADED（由执行器走 withdraw + exit_gate）
    rep_to, _, _ = _run_with(RewardedAdResult(RewardedAdStatus.FAILED_TIMEOUT, 75.0, False, 0, "timeout"))
    assert rep_to.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep_to.withdraw_called is True

    # 4. EXTERNAL_JUMP_DETECTED -> 立即零点击抛 AdExternalJumpError 触发全局安全熔断
    with pytest.raises(CircuitBreakerTrippedError) as exc_info:
        _run_with(RewardedAdResult(RewardedAdStatus.EXTERNAL_JUMP_DETECTED, 2.0, False, 0, "jumped to safari"))
    assert exc_info.value.breaker is not None
    assert exc_info.value.breaker.fault_code is FaultCode.AD_EXTERNAL_JUMP

    # 5. OperationInterruptedError -> 零点击穿透
    with pytest.raises(OperationInterruptedError):
        _run_with(OperationInterruptedError("human_input", signal_kind="human_input"))


def test_ad_shop_card_contribution_projects_to_welfare_card_only() -> None:
    reg = ModuleRegistry((WelfareAdShopModule(),))
    ledger = RewardedAdSessionLedger(epoch="ep-card")
    ledger.record_task_progress("welfare.adShop:claim", claimed_today=2, daily_limit=6, now_ms=1_770_000_000_000)
    assembler = CardAssembler(reg)
    ctx = CycleContext(
        account_id=1,
        epoch="ep-card",
        day_key="2026-12-19",
        desired_config=_make_ad_config(),
        projection=None,  # type: ignore[arg-type]
        sink=None,  # type: ignore[arg-type]
        now_ms_override=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    cards = assembler.assemble_cards(ctx)
    assert "福利" in cards
    assert "英雄" not in cards
    assert "藏品" not in cards
    welfare_sections = cards["福利"]["layout"]["overview"]["sections"]
    assert any(s.get("id") == "rewarded_ad" for s in welfare_sections)
    # 顺手校验 classify_ad_shop_slot 对未知空读不误判 sold_out
    empty_bundle = build_offline_platform_ports(frames=[("blank", _make_shop_frame(tab2_active=True))], jitter_scale=0.0)
    empty_ctx = TaskExecutionContext.standalone(ports=empty_bundle.ports)
    st, _ = classify_ad_shop_slot(empty_ctx, empty_bundle.ports.window.capture_frame(), AD_SHOP_ITEM_SPECS[0])
    assert st == "unknown"
    assert isinstance(AdExternalJumpError("test"), RuntimeError)
    assert AD_SHOP_FOOTER_ROI == (130, 1545, 770, 1620)


def test_ad_shop_primary_nav_waits_for_clean_hud_before_smooth_drag() -> None:
    """TDD 回归（实机问题 3）：
    关闭 trade_close_x 后若第 1 帧仍在关窗过渡（非干净 HUD），须重抓直到确认回到干净 HUD
    再执行平滑防甩尾拖拽（duration_s=0.65, steps=24），且拖完后等待地图相机停稳再点击 SHOP 地台。
    """
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    trade = _make_trade_port_frame(store)
    closing_anim = np.full((REF_WIN_H, REF_WIN_W, 3), 150, dtype=np.uint8)
    ad_shop = _make_shop_frame(tab2_active=True)

    frames = [
        ("trade_open", trade),
        ("trade_closing_anim", closing_anim),  # 关窗后第 1 帧仍在动画过渡，未回干净 HUD
        ("clean_after_close", clean),  # 关窗后第 2 帧确认回到干净 HUD
        ("shop_opened", ad_shop),
        ("ad_tab_verified", ad_shop),
    ]
    bundle = build_offline_platform_ports(frames=frames, template_store=store, jitter_scale=0.0)
    _register_ad_shop_ocr(bundle.ocr, "ad_tab_verified")

    events: list[tuple[str, Any]] = []
    orig_cap = bundle.window.capture_frame
    orig_drag = bundle.ports.input_driver.drag

    def _spy_cap():
        frame = orig_cap()
        events.append(("capture", frame.frame_id))
        return frame

    def _spy_drag(
        sx: float,
        sy: float,
        ex: float,
        ey: float,
        *,
        duration_s: float | None = None,
        steps: int | None = None,
        label: str = "",
    ) -> None:
        events.append(
            (
                "drag",
                {
                    "from": (sx, sy),
                    "to": (ex, ey),
                    "duration_s": duration_s,
                    "steps": steps,
                    "label": label,
                },
            )
        )
        orig_drag(sx, sy, ex, ey, duration_s=duration_s, steps=steps, label=label)

    bundle.window.capture_frame = _spy_cap  # type: ignore[method-assign]
    bundle.ports.input_driver.drag = _spy_drag  # type: ignore[method-assign]

    ctx = TaskExecutionContext.standalone(ports=bundle.ports, desired_config=_make_ad_config())
    entry = asyncio.run(WelfareAdShopClaimTask().enter(ctx))
    assert entry.verified is True
    assert entry.meta.get("navPath") == "primary_trade_drag"

    # 必须先观测到 clean_after_close，之后才发起拖拽
    cap_clean_idx = events.index(("capture", "clean_after_close"))
    drag_entries = [(idx, payload) for idx, (kind, payload) in enumerate(events) if kind == "drag"]
    assert len(drag_entries) == 1
    drag_idx, drag_payload = drag_entries[0]
    assert drag_idx > cap_clean_idx, f"拖拽发生在确认回到干净 HUD 之前: {events}"
    assert drag_payload["from"] == SHOP_DRAG_FROM_PT
    assert drag_payload["to"] == SHOP_DRAG_TO_PT
    assert drag_payload["duration_s"] == pytest.approx(0.65)
    assert drag_payload["steps"] == 24


def test_ad_shop_primary_polls_delayed_trade_port_open_before_dragging() -> None:
    """回归：实机点贸易港口快捷栏后若首帧仍停在主界面（弹窗动画慢半拍），须短轮询等到贸易港口弹出并关 X 后再拖拽。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    trade = _make_trade_port_frame(store)
    ad_shop = _make_shop_frame(tab2_active=True)

    frames = [
        ("hud_before_trade_pop", clean),  # 首帧动画未完成，仍停在主界面
        ("trade_open_delayed", trade),  # 二帧贸易港口正式弹出，必须验签关 X
        ("clean_after_close", clean),
        ("shop_opened", ad_shop),
        ("ad_tab_verified", ad_shop),
    ]
    bundle = build_offline_platform_ports(frames=frames, template_store=store, jitter_scale=0.0)
    _register_ad_shop_ocr(bundle.ocr, "ad_tab_verified")

    ctx = TaskExecutionContext.standalone(ports=bundle.ports, desired_config=_make_ad_config())
    entry = asyncio.run(WelfareAdShopClaimTask().enter(ctx))
    assert entry.verified is True
    assert entry.meta.get("navPath") == "primary_trade_drag"

    click_labels = [c.label for c in bundle.raw_input.clicks]
    open_idx = next(i for i, lbl in enumerate(click_labels) if "welfare:adShop:primary:open_trade_port" in lbl)
    close_idx = next(i for i, lbl in enumerate(click_labels) if "welfare:adShop:primary:close_trade_port" in lbl)
    shop_idx = next(i for i, lbl in enumerate(click_labels) if "welfare:adShop:primary:click_shop_platform" in lbl)
    assert open_idx < close_idx < shop_idx


def test_ad_shop_primary_cleanup_closes_trade_close_x_before_fallback() -> None:
    """回归：主路径异常停留在含 trade_close_x 的贸易港口面板时，切备选路径前须验签关 X 而非盲点无效红返回。"""
    store = VisionTemplateStore()
    trade = _make_trade_port_frame(store)
    taskboard = np.full((REF_WIN_H, REF_WIN_W, 3), 170, dtype=np.uint8)
    ad_shop = _make_shop_frame(tab2_active=True)

    frames = [
        ("trade_open", trade),
        ("still_trade_after_close", trade),  # close_trade_port 后 3 次检查均未回 clean_hud -> 主路径失败并携带 trade 帧
        ("still_trade_2", trade),
        ("still_trade_3", trade),
        ("tb_open", taskboard),
        ("shop_from_tb", ad_shop),
        ("ad_tab_ok", ad_shop),
    ]
    bundle = build_offline_platform_ports(frames=frames, template_store=store, jitter_scale=0.0)
    bundle.ocr.register(
        "tb_open",
        "taskboard_list",
        [
            OcrLine("在折扣商店中购买1次商品", 0.96, (40, 200, 420, 240)),
            OcrLine("前往", 0.96, (600, 260, 680, 295)),
        ],
    )
    _register_ad_shop_ocr(bundle.ocr, "ad_tab_ok")

    ctx = TaskExecutionContext.standalone(ports=bundle.ports, desired_config=_make_ad_config())
    entry = asyncio.run(WelfareAdShopClaimTask().enter(ctx))
    assert entry.verified is True
    assert entry.meta.get("navPath") == "fallback_taskboard"

    click_labels = [c.label for c in bundle.raw_input.clicks]
    assert any("welfare:adShop:primary_cleanup_trade_close_x" in lbl for lbl in click_labels)
    assert not any("welfare:adShop:primary_cleanup_back" in lbl for lbl in click_labels)
