"""英雄 & 藏品 · 视频招募/搜集（`hero.adRecruit:claim` & `antique.adRecruit:claim`）自治任务单元测试（Issue #176 / ADR-0023）。"""

from __future__ import annotations

import asyncio
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.capabilities import resolve_account_card_capabilities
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
from backend.engine.modules.antique.ad_recruit import (
    AntiqueAdRecruitClaimTask,
    AntiqueAdRecruitModule,
)
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_ROI,
    ANTIQUE_TAB_SAFE_PT,
    HERO_BOTTOM_TAB_PT,
    HERO_RECRUIT_ENTER_SAFE_PT,
    HERO_TAB_ROI,
    HERO_TAB_SAFE_PT,
    RECRUIT_TV_ICON_ROI,
    RECRUIT_TV_SAFE_CLICK_PT,
    HeroAdRecruitClaimTask,
    HeroAdRecruitModule,
    _has_tv_trigger_keyword,
    _parse_tv_count,
    probe_recruit_tv,
    verify_recruit_panel_context,
)
from backend.engine.rewarded_ad_ledger import (
    AD_POOL_COOLDOWN_MS,
    AD_UNAVAILABLE_TASK_COOLDOWN_MS,
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
)
from backend.engine.safety_runtime import CircuitBreakerTrippedError
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import OcrLine, OperationInterruptedError
from backend.vision.rewarded_ad import RewardedAdResult, RewardedAdStatus
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.world_safety_frames import make_clean_hud_frame


def _make_recruit_frame(*, active: str, has_tv: bool) -> np.ndarray:
    """构造带底部标签亮度差 ΔV >= +40 及可选紫色小电视图标的合成招募帧。"""
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hx1, hy1, hx2, hy2 = HERO_TAB_ROI
    ax1, ay1, ax2, ay2 = ANTIQUE_TAB_ROI
    if active == "hero":
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 200)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 130)
    else:
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 130)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 200)

    if has_tv:
        tx1, ty1, tx2, ty2 = RECRUIT_TV_ICON_ROI
        # 模拟小电视紫色机身 + 白色屏幕高对比特征
        hsv[ty1 + 20 : ty1 + 70, tx1 + 20 : tx1 + 80] = (140, 180, 210)
        hsv[ty1 + 30 : ty1 + 60, tx1 + 30 : tx1 + 70] = (0, 10, 245)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _make_hero_main_frame() -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), 140, dtype=np.uint8)


def _make_ad_config(
    *,
    enabled: bool = True,
    hero_enabled: bool = True,
    antique_enabled: bool = True,
    max_per_wake: int = 0,
) -> dict[str, Any]:
    return {
        "welfare": {
            "rewardedAd": {
                "enabled": enabled,
                "maxPerWake": max_per_wake,
                "adShop": {"enabled": True, "items": ["legendHeroShard"]},
                "heroRecruit": {"enabled": hero_enabled},
                "antiqueRecruit": {"enabled": antique_enabled},
                "trialSweep": {"enabled": True},
                "stageAfkBonus": {"enabled": True},
            }
        }
    }


def _register_recruit_ocr(
    ocr: Any,
    frame_id: str,
    *,
    target: str,
    tv_texts: list[str] | None,
) -> None:
    if target == "hero":
        ocr.register(frame_id, "recruit_pity_band", [OcrLine("再招募15次必得传说品质英雄", 0.99, (40, 20, 450, 60))])
        ocr.register(frame_id, "recruit_cta_band", [OcrLine("招募10次", 0.99, (480, 70, 620, 115))])
    else:
        ocr.register(frame_id, "recruit_pity_band", [OcrLine("再搜集8次必得史诗品质藏品", 0.99, (40, 20, 450, 60))])
        ocr.register(frame_id, "recruit_cta_band", [OcrLine("搜集10次", 0.99, (480, 70, 620, 115))])
    if tv_texts is not None:
        ocr.register(
            frame_id,
            "recruit_tv_count",
            [OcrLine(t, 0.95, (15, 5 + i * 35, 130, 38 + i * 35)) for i, t in enumerate(tv_texts)],
        )


class _ScriptedPlayer:
    def __init__(self, outcomes: list[RewardedAdResult | BaseException]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def watch_rewarded_ad(self, **kwargs: Any) -> RewardedAdResult:
        self.calls.append(dict(kwargs))
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


def test_hero_and_antique_modules_independent_no_cross_panel_group_and_no_card_pollution() -> None:
    hero_mod = HeroAdRecruitModule()
    antique_mod = AntiqueAdRecruitModule()

    assert hero_mod.descriptor.module_id == "hero.adRecruit"
    assert hero_mod.descriptor.target_card == "福利"
    assert antique_mod.descriptor.module_id == "antique.adRecruit"
    assert antique_mod.descriptor.target_card == "福利"

    hero_td = hero_mod.task_units()[0].descriptor
    antique_td = antique_mod.task_units()[0].descriptor
    assert hero_td.task_id == "hero.adRecruit:claim"
    assert antique_td.task_id == "antique.adRecruit:claim"
    for td in (hero_td, antique_td):
        assert td.default_tier is PriorityTier.P3
        assert td.finish_scope is FinishScope.CYCLE
        assert td.preemptible is True
        assert td.leaves_clean_hud is True
        assert td.preempt_withdrawal_timeout_ms == 90_000
        assert td.panel_group == ""

    # 注册到同一个 ModuleRegistry 且不污染「英雄」「藏品」卡片能力
    reg = ModuleRegistry((hero_mod, antique_mod))
    caps = reg.derive_capabilities()
    card_caps = resolve_account_card_capabilities("wechat_vision", caps)
    assert card_caps["英雄"] == "unimplemented"
    assert card_caps["藏品"] == "unimplemented"
    assert card_caps["福利"] == "partial"

    # 卡片原生投影至「福利」，且不污染「英雄」「藏品」
    ledger = RewardedAdSessionLedger(epoch="ep-c")
    ctx = CycleContext(
        account_id=1,
        epoch="ep-c",
        day_key="2026-12-19",
        desired_config=_make_ad_config(),
        projection=None,  # type: ignore[arg-type]
        sink=None,  # type: ignore[arg-type]
        now_ms_override=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    cards = CardAssembler(reg).assemble_cards(ctx)
    assert "福利" in cards
    assert "英雄" not in cards
    assert "藏品" not in cards
    # 两个模块贡献合并后 rewarded_ad section 去重仅保留 1 份
    ad_secs = [s for s in cards["福利"]["layout"]["overview"]["sections"] if s.get("id") == "rewarded_ad"]
    assert len(ad_secs) == 1

    # 校验全部直接安全坐标 0 命中 10 类黑名单
    for pt in (
        HERO_BOTTOM_TAB_PT,
        HERO_RECRUIT_ENTER_SAFE_PT,
        HERO_TAB_SAFE_PT,
        ANTIQUE_TAB_SAFE_PT,
        RECRUIT_TV_SAFE_CLICK_PT,
    ):
        assert DEFAULT_CALIBRATION.check_forbidden_click(pt[0], pt[1], exempt_zones=frozenset()) is None


def test_recruit_evaluate_eligibility_switches_cooldowns_and_budget() -> None:
    hero_task = HeroAdRecruitClaimTask()
    antique_task = AntiqueAdRecruitClaimTask()
    t0 = 1_770_000_000_000

    assert hero_task.evaluate_eligibility(
        EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0, desired_config=_make_ad_config(enabled=False))
    ).status is TaskEligibilityStatus.DISABLED
    assert hero_task.evaluate_eligibility(
        EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0, desired_config=_make_ad_config(hero_enabled=False))
    ).status is TaskEligibilityStatus.DISABLED
    assert antique_task.evaluate_eligibility(
        EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0, desired_config=_make_ad_config(antique_enabled=False))
    ).status is TaskEligibilityStatus.DISABLED

    # 15m 单任务冷却与 30m 共享广告池冷却
    ledger = RewardedAdSessionLedger(epoch="ep-r")
    ledger.record_outcome("hero.adRecruit:claim", "AD_UNAVAILABLE", now_ms=t0)
    elig_h = hero_task.evaluate_eligibility(
        EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0 + 1_000, desired_config=_make_ad_config(), module_services={"welfare.rewarded_ad.ledger": ledger})
    )
    assert elig_h.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_h.persistent_schedule is False
    assert elig_h.wake_at_ms == t0 + AD_UNAVAILABLE_TASK_COOLDOWN_MS
    # 藏品此刻尚未被阻断
    assert antique_task.evaluate_eligibility(
        EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0 + 1_000, desired_config=_make_ad_config(), module_services={"welfare.rewarded_ad.ledger": ledger})
    ).status is TaskEligibilityStatus.RUNNABLE

    # 跨任务 3 连败 -> 池冷却阻断全部（对齐至后半小时）
    from backend.engine.core.time_window import align_to_second_half_hour_ms

    ledger.record_outcome("antique.adRecruit:claim", "AD_UNAVAILABLE", now_ms=t0 + 2_000)
    ledger.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=t0 + 3_000)
    elig_a = antique_task.evaluate_eligibility(
        EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0 + 5_000, desired_config=_make_ad_config(), module_services={"welfare.rewarded_ad.ledger": ledger})
    )
    assert elig_a.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_a.wake_at_ms == align_to_second_half_hour_ms(t0 + 3_000 + AD_POOL_COOLDOWN_MS)

    # 波次预算耗尽 -> FINISHED_CYCLE
    ledger_b = RewardedAdSessionLedger(epoch="ep-b")
    cfg_lim = _make_ad_config(max_per_wake=1)
    ledger_b.record_outcome("welfare.adShop:claim", "REWARDED_COMPLETED", now_ms=t0, desired_config=cfg_lim)
    elig_b = hero_task.evaluate_eligibility(
        EligibilityView(account_id=1, day_key="2026-12-19", now_ms=t0 + 1_000, desired_config=cfg_lim, module_services={"welfare.rewarded_ad.ledger": ledger_b})
    )
    assert elig_b.status is TaskEligibilityStatus.FINISHED_CYCLE
    assert elig_b.reason == WAVE_AD_BUDGET_EXHAUSTED_REASON


def test_recruit_panel_context_and_tv_probe_positive_and_negative() -> None:
    hero_avail = _make_recruit_frame(active="hero", has_tv=True)
    antique_avail = _make_recruit_frame(active="antique", has_tv=True)
    antique_gone = _make_recruit_frame(active="antique", has_tv=False)

    bundle = build_offline_platform_ports(
        frames=[
            ("h_ok", hero_avail),
            ("a_ok", antique_avail),
            ("a_gone", antique_gone),
            ("h_icon_no_ocr", hero_avail),
        ],
        jitter_scale=0.0,
    )
    _register_recruit_ocr(bundle.ocr, "h_ok", target="hero", tv_texts=["招募1次", "(1/3)"])
    _register_recruit_ocr(bundle.ocr, "a_ok", target="antique", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle.ocr, "a_gone", target="antique", tv_texts=[])
    _register_recruit_ocr(bundle.ocr, "h_icon_no_ocr", target="hero", tv_texts=[])

    ctx = TaskExecutionContext.standalone(ports=bundle.ports)

    f_h = bundle.ports.window.capture_frame()
    assert verify_recruit_panel_context(ctx, f_h, target="hero").verified is True
    assert verify_recruit_panel_context(ctx, f_h, target="antique").verified is False
    tv_h = probe_recruit_tv(ctx, f_h)
    assert tv_h.state == "available"
    assert tv_h.claimed_count == 1

    f_a = bundle.ports.window.capture_frame()
    assert verify_recruit_panel_context(ctx, f_a, target="antique").verified is True
    assert verify_recruit_panel_context(ctx, f_a, target="hero").verified is False
    tv_a = probe_recruit_tv(ctx, f_a)
    assert tv_a.state == "available"
    assert tv_a.claimed_count == 0

    f_gone = bundle.ports.window.capture_frame()
    assert verify_recruit_panel_context(ctx, f_gone, target="antique").verified is True
    tv_gone = probe_recruit_tv(ctx, f_gone)
    assert tv_gone.state == "absent"
    assert tv_gone.icon_present is False

    # 图标仍在但 OCR 空读 -> unknown，绝不误判为 absent！
    f_unk = bundle.ports.window.capture_frame()
    tv_unk = probe_recruit_tv(ctx, f_unk)
    assert tv_unk.state == "unknown"
    assert tv_unk.icon_present is True


def test_hero_ad_recruit_full_3of3_flow_and_orthogonal_evidence() -> None:
    """英雄视频招募 0/3 -> 1/3 -> 2/3 -> 小电视消失：完整 3 条（含 1 条免广短路）后写 FinishScope.DAILY 并红返回撤退。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    hero_main = _make_hero_main_frame()
    h_avail = _make_recruit_frame(active="hero", has_tv=True)
    h_gone = _make_recruit_frame(active="hero", has_tv=False)

    frames = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("h_0of3", h_avail),
        ("h_1of3", h_avail),
        ("h_2of3", h_avail),
        ("h_gone", h_gone),
        ("withdraw_1", h_gone),
        ("withdraw_2", hero_main),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle.ocr, "h_0of3", target="hero", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle.ocr, "h_1of3", target="hero", tv_texts=["招募1次", "(1/3)"])
    _register_recruit_ocr(bundle.ocr, "h_2of3", target="hero", tv_texts=["招募1次", "(2/3)"])
    _register_recruit_ocr(bundle.ocr, "h_gone", target="hero", tv_texts=[])

    player = _ScriptedPlayer(
        [
            RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 24.0, True, 1, "ad1"),
            RewardedAdResult(RewardedAdStatus.AD_FREE_SHORTCUT, 1.0, True, 0, "ad2_vip"),
            RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 26.0, True, 1, "ad3"),
        ]
    )
    ledger = RewardedAdSessionLedger(epoch="ep-hero-full")
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=_make_ad_config(max_per_wake=5),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )

    rep = asyncio.run(
        TaskPipelineExecutor(config=TaskPipelineConfig(enforce_hud_gates=True)).run_task_unit(
            HeroAdRecruitClaimTask(player_factory=lambda _c: player),
            ctx,
        )
    )
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.outcome.persistent_schedule is True
    assert rep.outcome.wake_at_ms is not None
    assert abs(rep.outcome.wake_at_ms - (ctx.now_ms() + 12 * 60 * 60 * 1000)) <= 60_000
    assert rep.outcome.made_progress is True
    assert len(rep.evidence.action_evidences) == 3
    assert ledger.wave_watched_count == 2  # 2 次真看广告 + 1 次免广短路不扣预算
    assert all(c["settlement_mode"] == "modal" for c in player.calls)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_antique_ad_recruit_switches_to_right_tab_and_respects_budget_preempt_and_errors() -> None:
    """藏品视频搜集：从英雄招募自动切换右标签 (640, 1555)，校验波次限流、软抢占、外跳熔断与 dry_run。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    hero_main = _make_hero_main_frame()
    h_avail = _make_recruit_frame(active="hero", has_tv=True)
    a_avail = _make_recruit_frame(active="antique", has_tv=True)

    # 1. 波次限流 maxPerWake=1：领完第 1 条（0/3->1/3）后以 FinishScope.CYCLE 让出，绝不标 DAILY
    frames = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("opened_hero_tab", h_avail),  # 进招募默认在英雄页
        ("switched_antique_0", a_avail),  # 点藏品右标签 (640, 1555) 后进入藏品页
        ("switched_antique_1", a_avail),  # 看完第 1 条后变 1/3
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle.ocr, "opened_hero_tab", target="hero", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle.ocr, "switched_antique_0", target="antique", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle.ocr, "switched_antique_1", target="antique", tv_texts=["招募1次", "(1/3)"])

    player = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 25.0, True, 1, "ok")])
    ledger = RewardedAdSessionLedger(epoch="ep-antique-1")
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=_make_ad_config(max_per_wake=1),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    rep = asyncio.run(
        TaskPipelineExecutor().run_task_unit(AntiqueAdRecruitClaimTask(player_factory=lambda _c: player), ctx)
    )
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.finish_scope is FinishScope.CYCLE
    assert rep.outcome.made_progress is True
    assert ANTIQUE_TAB_SAFE_PT in [(c.x, c.y) for c in bundle.raw_input.clicks]
    assert RECRUIT_TV_SAFE_CLICK_PT in [(c.x, c.y) for c in bundle.raw_input.clicks]
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 2. EXTERNAL_JUMP_DETECTED -> 立即零点击触发全局安全熔断
    bundle_j = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    bundle_j.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle_j.ocr, "opened_hero_tab", target="hero", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle_j.ocr, "switched_antique_0", target="antique", tv_texts=["招募1次", "(0/3)"])
    player_j = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.EXTERNAL_JUMP_DETECTED, 3.0, False, 0, "external jump")])
    ctx_j = TaskExecutionContext.standalone(
        ports=bundle_j.ports,
        desired_config=_make_ad_config(),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-j")},
    )
    with pytest.raises(CircuitBreakerTrippedError) as exc_j:
        asyncio.run(
            TaskPipelineExecutor().run_task_unit(AntiqueAdRecruitClaimTask(player_factory=lambda _c: player_j), ctx_j)
        )
    assert exc_j.value.breaker is not None
    assert exc_j.value.breaker.fault_code is FaultCode.AD_EXTERNAL_JUMP

    # 3. OperationInterruptedError -> 零点击穿透
    bundle_i = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    bundle_i.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle_i.ocr, "opened_hero_tab", target="hero", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle_i.ocr, "switched_antique_0", target="antique", tv_texts=["招募1次", "(0/3)"])
    player_i = _ScriptedPlayer([OperationInterruptedError("manual_pause", signal_kind="manual_pause")])
    ctx_i = TaskExecutionContext.standalone(
        ports=bundle_i.ports,
        desired_config=_make_ad_config(),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-i")},
    )
    with pytest.raises(OperationInterruptedError):
        asyncio.run(
            TaskPipelineExecutor().run_task_unit(AntiqueAdRecruitClaimTask(player_factory=lambda _c: player_i), ctx_i)
        )

    # 4. dry_run=True -> 零业务点击（不点小电视）
    bundle_d = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    bundle_d.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle_d.ocr, "opened_hero_tab", target="hero", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle_d.ocr, "switched_antique_0", target="antique", tv_texts=["招募1次", "(0/3)"])
    player_d = _ScriptedPlayer([])
    ctx_d = TaskExecutionContext.standalone(
        ports=bundle_d.ports,
        desired_config=_make_ad_config(),
        now_ms=1_770_000_000_000,
        dry_run=True,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-d")},
    )
    rep_d = asyncio.run(
        TaskPipelineExecutor().run_task_unit(
            AntiqueAdRecruitClaimTask(player_factory=lambda _c: player_d),
            ctx_d,
            dry_run=True,
        )
    )
    assert rep_d.outcome.status is TaskOutcomeStatus.COMPLETED
    assert len(player_d.calls) == 0
    assert RECRUIT_TV_SAFE_CLICK_PT not in [(c.x, c.y) for c in bundle_d.raw_input.clicks]


def test_recruit_tv_probe_parses_ocr_jitter_and_fullwidth_spacing() -> None:
    """TDD 回归（实机问题 2）：兼容全角括号、空格及 Apple Vision 将细体 1 识为 I/l/| 的计数清洗。"""
    a_avail = _make_recruit_frame(active="antique", has_tv=True)
    cases = [
        ("c_i", ["招募1次", "(I/3)"], 1, 3),
        ("c_l", ["搜集1次", "l/3"], 1, 3),
        ("c_pipe", ["招募1次", "(|/3)"], 1, 3),
        ("c_space_fw", ["搜集1次", "（ 1 / 3 ）"], 1, 3),
        ("c_zero", ["招募1次", "( 0 / 3 )"], 0, 3),
    ]
    bundle = build_offline_platform_ports(
        frames=[(fid, a_avail) for fid, _, _, _ in cases],
        jitter_scale=0.0,
    )
    for fid, texts, _, _ in cases:
        _register_recruit_ocr(bundle.ocr, fid, target="antique", tv_texts=texts)

    ctx = TaskExecutionContext.standalone(ports=bundle.ports)
    for _, _, exp_claimed, exp_cap in cases:
        f = bundle.ports.window.capture_frame()
        tv = probe_recruit_tv(ctx, f)
        assert tv.state == "available"
        assert tv.claimed_count == exp_claimed
        assert tv.daily_cap == exp_cap


def test_antique_ad_recruit_post_ad_steady_recapture_and_residual_settlement_dismiss() -> None:
    """TDD 回归（实机问题 2）：
    1) 完播后第 1 帧仍在藏品结算尾帧（非目标面板且含「点击任意区域关闭」无广告顶栏）->
       安全点 1 次 CONGRATS_SAFE_BLANK_PT 消解；
    2) 第 2 帧回到藏品面板但仍显示 (0/3)，第 3 帧刷新为 OCR 抖动 (I/3) ->
       稳态重抓成功捕获 ActionEvidence，maxPerWake=1 返回 made_progress=True。
    """
    from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT

    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    hero_main = _make_hero_main_frame()
    h_avail = _make_recruit_frame(active="hero", has_tv=True)
    a_avail = _make_recruit_frame(active="antique", has_tv=True)
    settle_overlay = np.full((REF_WIN_H, REF_WIN_W, 3), 50, dtype=np.uint8)

    frames = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("opened_hero_tab", h_avail),
        ("switched_antique_0", a_avail),
        ("after_residual_settlement", settle_overlay),  # 完播第 1 帧：残留藏品结算层
        ("after_lagging_0of3", a_avail),  # 完播第 2 帧：面板恢复但仍滞后显示 (0/3)
        ("after_settled_i_of_3", a_avail),  # 完播第 3 帧：计数刷新为 OCR 抖动 (I/3)
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames, template_store=store, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle.ocr, "opened_hero_tab", target="hero", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle.ocr, "switched_antique_0", target="antique", tv_texts=["招募1次", "(0/3)"])
    bundle.ocr.register(
        "after_residual_settlement",
        "ad_settlement_footer",
        [OcrLine("点击任意区域关闭", 0.99, (120, 40, 420, 80))],
    )
    _register_recruit_ocr(bundle.ocr, "after_lagging_0of3", target="antique", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle.ocr, "after_settled_i_of_3", target="antique", tv_texts=["招募1次", "(I/3)"])

    player = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 34.0, True, 1, "ok")])
    ledger = RewardedAdSessionLedger(epoch="ep-antique-recapture")
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=_make_ad_config(max_per_wake=1),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    rep = asyncio.run(
        TaskPipelineExecutor().run_task_unit(AntiqueAdRecruitClaimTask(player_factory=lambda _c: player), ctx)
    )
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.finish_scope is FinishScope.CYCLE
    assert rep.outcome.made_progress is True
    assert len(rep.evidence.action_evidences) == 1
    assert rep.evidence.action_evidences[0].verified is True
    assert CONGRATS_SAFE_BLANK_PT in [(c.x, c.y) for c in bundle.raw_input.clicks]
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_antique_ad_recruit_budget_exhausted_with_unverified_no_change_returns_degraded() -> None:
    """TDD 回归（实机问题 2）：完播消耗了 maxPerWake=1 波次预算但连续重抓始终停在 (0/3) 时，
    严禁被 wave_ad_budget_exhausted 掩盖为 verified_noop=True，必须诚实返回 DEGRADED。
    """
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    hero_main = _make_hero_main_frame()
    h_avail = _make_recruit_frame(active="hero", has_tv=True)
    a_avail = _make_recruit_frame(active="antique", has_tv=True)

    frames = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("opened_hero_tab", h_avail),
        ("switched_antique_0", a_avail),
        ("after_stuck_1", a_avail),
        ("after_stuck_2", a_avail),
        ("after_stuck_3", a_avail),
        ("after_stuck_4", a_avail),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle.ocr, "opened_hero_tab", target="hero", tv_texts=["招募1次", "(0/3)"])
    for fid in ("switched_antique_0", "after_stuck_1", "after_stuck_2", "after_stuck_3", "after_stuck_4"):
        _register_recruit_ocr(bundle.ocr, fid, target="antique", tv_texts=["招募1次", "(0/3)"])

    player = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 34.0, True, 1, "ok")])
    ledger = RewardedAdSessionLedger(epoch="ep-antique-no-change")
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=_make_ad_config(max_per_wake=1),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    rep = asyncio.run(
        TaskPipelineExecutor().run_task_unit(AntiqueAdRecruitClaimTask(player_factory=lambda _c: player), ctx)
    )
    assert rep.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep.outcome.made_progress is False
    assert "no_change_attempts=1" in rep.outcome.error_reason
    assert ledger.wave_watched_count == 1
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        # 标准斜杠 / 全角斜杠 / 细体 1 OCR 抖动
        ("招募1次 (0/3)", (0, 3)),
        ("搜集1次 （ 2 ／ 3 ）", (2, 3)),
        ("招募1次 (I/3)", (1, 3)),
        ("招募1次 (l/3)", (1, 3)),
        ("招募1次 (|/3)", (1, 3)),
        # 实机低分下括号内细体斜杠误识为冒号
        ("招毒1次 (0:3)", (0, 3)),
        ("招募1次 （2：3）", (2, 3)),
        ("招募1次 (I:3)", (1, 3)),
        # 实机 Apple Vision 漏斜杠兼容（括号内合法 0..3 + 日上限 3）
        ("(03)", (0, 3)),
        ("(13)", (1, 3)),
        ("招募1次 (23)", (2, 3)),
        ("搜集1次 （23）", (2, 3)),
        ("( 2 3 )", (2, 3)),
        ("招募1次 (I3)", (1, 3)),
        ("招募1次 (l3)", (1, 3)),
        ("招募1次 (|3)", (1, 3)),
        ("(33)", (3, 3)),
        # 严格负向防误匹配：无括号、倒计时冒号、分子越界、分母不等于 3、三位数字或无计数
        ("00:30", (None, 3)),
        ("招募1次 (4:3)", (None, 3)),
        ("招募1次 (0:8)", (None, 3)),
        ("招募1次 23", (None, 3)),
        ("招募1次 (43)", (None, 3)),
        ("招募1次 (25)", (None, 3)),
        ("招募1次 (234)", (None, 3)),
        ("招募1次", (None, 3)),
        ("", (None, 3)),
    ],
)
def test_parse_tv_count_tolerates_slash_dropped_ocr_without_false_positives(
    ocr_text: str,
    expected: tuple[int | None, int],
) -> None:
    """实机 Apple Vision 偶发将 `(2/3)` 漏斜杠读作 `(23)`：
    仅在括弧内且分子为 `0..3`/`I`/`l`/`|`、分母为日上限 `3` 时兜底识别，严防裸数字误匹配。
    """
    assert _parse_tv_count(ocr_text) == expected


def test_hero_ad_recruit_verifies_progress_when_post_ad_ocr_drops_slash() -> None:
    """端到端回归：英雄视频招募进场 `(1/3)`，完播返回时 OCR 漏斜杠识为 `招募1次 (23)` 仍应正向验真。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    hero_main = _make_hero_main_frame()
    h_avail = _make_recruit_frame(active="hero", has_tv=True)

    frames = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("opened_1of3", h_avail),
        ("after_23_dropped_slash", h_avail),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle.ocr, "opened_1of3", target="hero", tv_texts=["招募1次", "(1/3)"])
    _register_recruit_ocr(bundle.ocr, "after_23_dropped_slash", target="hero", tv_texts=["招募1次 (23)"])

    player = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 32.0, True, 1, "ok")])
    ledger = RewardedAdSessionLedger(epoch="ep-hero-slash-drop")
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=_make_ad_config(max_per_wake=1),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    rep = asyncio.run(
        TaskPipelineExecutor().run_task_unit(HeroAdRecruitClaimTask(player_factory=lambda _c: player), ctx)
    )
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.finish_scope is FinishScope.CYCLE
    assert rep.outcome.made_progress is True
    assert len(rep.evidence.action_evidences) == 1
    assert rep.evidence.action_evidences[0].verified is True
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_hero_ad_recruit_debounces_transient_absent_and_uses_12h_recheck_cycle() -> None:
    """回归测试：
    1) 首帧切入招募页小电视尚未淡入（absent）时自动防抖重拍第 2 帧发现 (0/3)，正常观看领奖绝不误判已耗尽；
    2) 连续 2 帧确认 absent 时写入 12 小时持久化复检冷却（不虚报 claimedCount=3），冷却期内返回
       WAITING_SCHEDULE(persistent=True)，12 小时到期后自动恢复 RUNNABLE；
    3) 退场门禁兜底降级（exit_gate_fallback_used）时绝不落盘 12 小时复检冷却。
    """
    from backend.engine.rewarded_ad_ledger import (
        AD_EXHAUSTED_RECHECK_COOLDOWN_KEY,
        AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
        AD_EXHAUSTED_RECHECK_REASON,
    )

    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    hero_main = _make_hero_main_frame()
    h_avail = _make_recruit_frame(active="hero", has_tv=True)
    h_gone = _make_recruit_frame(active="hero", has_tv=False)

    # Case 1: 首帧 absent（小电视未淡入），第 2 帧小电视出现 (0/3) -> 正常观看 1 条并让出
    frames_debounce = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("opened_transient_absent", h_gone),
        ("debounced_0of3", h_avail),
        ("after_1of3", h_avail),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle1 = build_offline_platform_ports(
        frames=frames_debounce,
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    bundle1.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle1.ocr, "opened_transient_absent", target="hero", tv_texts=[])
    _register_recruit_ocr(bundle1.ocr, "debounced_0of3", target="hero", tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle1.ocr, "after_1of3", target="hero", tv_texts=["招募1次", "(1/3)"])

    player1 = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 25.0, True, 1, "ok")])
    ctx1 = TaskExecutionContext.standalone(
        ports=bundle1.ports,
        desired_config=_make_ad_config(max_per_wake=1),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-hero-debounce")},
    )
    rep1 = asyncio.run(
        TaskPipelineExecutor().run_task_unit(HeroAdRecruitClaimTask(player_factory=lambda _c: player1), ctx1)
    )
    assert rep1.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep1.outcome.finish_scope is FinishScope.CYCLE
    assert rep1.outcome.made_progress is True
    assert len(player1.calls) == 1
    assert f"hero.adRecruit:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}" not in (
        ctx1.runtime_state.get("cooldowns") or {}
    )

    # Case 2: 连续 2 帧均确认 absent（0 次观看）-> 落盘 12 小时持久化冷却，不虚报 claimedCount=3
    t0 = 1_770_100_000_000 + 10 * 60 * 1000  # 2026-02-03 14:36:40+08:00（后半小时）
    frames_absent = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("gone_1", h_gone),
        ("gone_2", h_gone),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle2 = build_offline_platform_ports(
        frames=frames_absent,
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=t0,
        repeat_last=True,
    )
    bundle2.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle2.ocr, "gone_1", target="hero", tv_texts=[])
    _register_recruit_ocr(bundle2.ocr, "gone_2", target="hero", tv_texts=[])

    ctx2 = TaskExecutionContext.standalone(
        ports=bundle2.ports,
        desired_config=_make_ad_config(),
        now_ms=t0,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-hero-12h")},
    )
    task = HeroAdRecruitClaimTask(player_factory=lambda _c: _ScriptedPlayer([]))
    rep2 = asyncio.run(TaskPipelineExecutor().run_task_unit(task, ctx2))
    assert rep2.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep2.outcome.persistent_schedule is True
    assert rep2.outcome.wake_at_ms is not None
    expected_due = rep2.outcome.wake_at_ms
    assert abs(expected_due - (t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS)) <= 60_000
    assert rep2.outcome.made_progress is False
    assert (ctx2.runtime_state.get("cooldowns") or {}).get(
        f"hero.adRecruit:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}"
    ) == expected_due
    assert ctx2.get_module_daily_state("hero.adRecruit").get("claimedCount") == 0

    # 冷却期内保持 WAITING_SCHEDULE(persistent=True)
    elig_mid = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-20",
            now_ms=t0 + 6 * 60 * 60 * 1000,
            desired_config=_make_ad_config(),
            module_daily_states={"hero.adRecruit": ctx2.get_module_daily_state("hero.adRecruit")},
            runtime_state=ctx2.runtime_state,
        )
    )
    assert elig_mid.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_mid.persistent_schedule is True
    assert elig_mid.reason == AD_EXHAUSTED_RECHECK_REASON
    assert elig_mid.wake_at_ms == expected_due

    # 12 小时到期后自动恢复 RUNNABLE（不再被旧 dailyCompleted 锁死整天）
    elig_due = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-20",
            now_ms=expected_due,
            desired_config=_make_ad_config(),
            module_daily_states={"hero.adRecruit": ctx2.get_module_daily_state("hero.adRecruit")},
            runtime_state=ctx2.runtime_state,
        )
    )
    assert elig_due.status is TaskEligibilityStatus.RUNNABLE


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        ("招募1次", True),
        ("搜集1次", True),
        ("招毒1次", True),
        ("招幕1次", True),
        ("招毒I次", True),
        ("收募1次", True),
        ("搜焦1次", True),
        ("1次", False),
        ("点击关闭", False),
        ("传说英雄", False),
        ("", False),
    ],
)
def test_has_tv_trigger_keyword_tolerates_vm_single_char_typos_without_false_positives(
    ocr_text: str,
    expected: bool,
) -> None:
    assert _has_tv_trigger_keyword(ocr_text) is expected


def test_probe_recruit_tv_upscales_2x_on_vm_typo_or_bad_cap_and_keeps_cache() -> None:
    """回归：VM 1x 低分下首次 OCR 为「招毒1次」「(0/8)」「(8/3)」时触发 2x 放大补读，
    正常高分帧零触发 2x，无图标帧不放行 `(0:3)`，同帧不同倍率缓存键互不碰撞。
    """
    from backend.engine.shared.vision_io import ocr_roi

    hero_avail = _make_recruit_frame(active="hero", has_tv=True)
    antique_gone = _make_recruit_frame(active="antique", has_tv=False)

    bundle = build_offline_platform_ports(
        frames=[
            ("f_normal_hd", hero_avail),
            ("f_typo_upscaled", hero_avail),
            ("f_typo_only", hero_avail),
            ("f_bad_cap_0of8", hero_avail),
            ("f_bad_num_8of3", hero_avail),
            ("f_unrelated_with_icon", hero_avail),
            ("f_no_icon_typo", antique_gone),
            ("f_no_icon_colon", antique_gone),
        ],
        jitter_scale=0.0,
    )
    # 0. 高分正常帧：首次直接读出合法「招募1次 (0/3)」，零触发 recruit_tv_count_2x
    _register_recruit_ocr(bundle.ocr, "f_normal_hd", target="hero", tv_texts=["招募1次", "(0/3)"])
    # 1. 首次读作「招毒1次」（漏计数），2x 放大补读还原「招募1次 (0/3)」
    _register_recruit_ocr(bundle.ocr, "f_typo_upscaled", target="hero", tv_texts=["招毒1次"])
    bundle.ocr.register(
        "f_typo_upscaled",
        "recruit_tv_count_2x",
        [OcrLine("招募1次", 0.99), OcrLine("(0/3)", 0.6)],
    )
    # 2. 首次读作「招毒1次」且 2x 放大为空 -> 仍凭形近字+图标判 available，不误降级
    _register_recruit_ocr(bundle.ocr, "f_typo_only", target="hero", tv_texts=["招毒1次"])
    # 3. 首次读作「招募1次 (0/8)」（分母 != 3），2x 放大补读修正为「招募1次 (0/3)」
    _register_recruit_ocr(bundle.ocr, "f_bad_cap_0of8", target="hero", tv_texts=["招募1次", "(0/8)"])
    bundle.ocr.register(
        "f_bad_cap_0of8",
        "recruit_tv_count_2x",
        [OcrLine("招募1次", 0.99), OcrLine("(0/3)", 0.6)],
    )
    # 4. 首次读作「招募1次 (8/3)」（分子 > 3），2x 放大补读修正为「招募1次 (0/3)」
    _register_recruit_ocr(bundle.ocr, "f_bad_num_8of3", target="hero", tv_texts=["招募1次", "(8/3)"])
    bundle.ocr.register(
        "f_bad_num_8of3",
        "recruit_tv_count_2x",
        [OcrLine("招募1次", 0.99), OcrLine("(0/3)", 0.6)],
    )
    # 5. 图标存在但首次与 2x 均为无关文案 -> 维持 unknown 防假阳性
    _register_recruit_ocr(bundle.ocr, "f_unrelated_with_icon", target="hero", tv_texts=["点击关闭"])
    # 6. 无图标但意外读出「招毒1次」 -> 绝不误判 available 或 absent，维持 unknown
    _register_recruit_ocr(bundle.ocr, "f_no_icon_typo", target="antique", tv_texts=["招毒1次"])
    # 7. 无图标但意外读出「(0:3)」 -> 冒号容错受 icon_present=True 门禁保护，绝不误判 available
    _register_recruit_ocr(bundle.ocr, "f_no_icon_colon", target="antique", tv_texts=["(0:3)"])

    ctx = TaskExecutionContext.standalone(ports=bundle.ports)

    f0 = bundle.ports.window.capture_frame()
    tv0 = probe_recruit_tv(ctx, f0)
    assert tv0.state == "available"
    assert tv0.claimed_count == 0
    assert tv0.daily_cap == 3
    assert not any(
        fid == "f_normal_hd" and rname == "recruit_tv_count_2x"
        for fid, rname, _ in bundle.ocr.calls
    )

    f1 = bundle.ports.window.capture_frame()
    tv1 = probe_recruit_tv(ctx, f1)
    assert tv1.state == "available"
    assert tv1.claimed_count == 0
    assert tv1.daily_cap == 3
    assert "(0/3)" in tv1.ocr_text

    # 验证 ocr_roi(scale=2.0) 复用同帧缓存，且同 roi_name 不同倍率缓存键隔离不碰撞
    call_count_before = len(bundle.ocr.calls)
    cached_lines = ocr_roi(
        ctx, f1, (15, 515, 165, 600), roi_name="recruit_tv_count_2x", scale=2.0
    )
    assert len(cached_lines) == 2
    assert len(bundle.ocr.calls) == call_count_before
    # 用相同 roi_name="recruit_tv_count" 分别以 1x 与 2x 读取，2x 不得错命中 1x 缓存
    call_count_before_same_name = len(bundle.ocr.calls)
    _ = ocr_roi(ctx, f1, (15, 515, 165, 600), roi_name="recruit_tv_count", scale=2.0)
    assert len(bundle.ocr.calls) == call_count_before_same_name + 1

    f2 = bundle.ports.window.capture_frame()
    tv2 = probe_recruit_tv(ctx, f2)
    assert tv2.state == "available"
    assert tv2.claimed_count is None
    assert tv2.icon_present is True

    f3 = bundle.ports.window.capture_frame()
    tv3 = probe_recruit_tv(ctx, f3)
    assert tv3.state == "available"
    assert tv3.claimed_count == 0
    assert tv3.daily_cap == 3

    f4 = bundle.ports.window.capture_frame()
    tv4 = probe_recruit_tv(ctx, f4)
    assert tv4.state == "available"
    assert tv4.claimed_count == 0
    assert tv4.daily_cap == 3

    f5 = bundle.ports.window.capture_frame()
    tv5 = probe_recruit_tv(ctx, f5)
    assert tv5.state == "unknown"
    assert tv5.icon_present is True

    f6 = bundle.ports.window.capture_frame()
    tv6 = probe_recruit_tv(ctx, f6)
    assert tv6.state == "unknown"
    assert tv6.icon_present is False

    f7 = bundle.ports.window.capture_frame()
    tv7 = probe_recruit_tv(ctx, f7)
    assert tv7.state == "absent"
    assert tv7.icon_present is False


@pytest.mark.parametrize("target", ["hero", "antique"])
def test_ad_recruit_e2e_recovers_from_vm_zhaodu_ocr_via_2x_upscale(target: str) -> None:
    """端到端回归：英雄视频招募与藏品视频搜集在首次 OCR 均误识为「招毒1次」时，经 2x 补读完成完播与计数递增验真。"""
    store = VisionTemplateStore()
    clean = make_clean_hud_frame(store)
    hero_main = _make_hero_main_frame()
    panel_avail = _make_recruit_frame(active=target, has_tv=True)

    frames = [
        ("clean_0", clean),
        ("hero_main", hero_main),
        ("opened_zhaodu", panel_avail),
        ("after_zhaodu", panel_avail),
        ("withdraw_clean", clean),
        ("exit_clean", clean),
    ]
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 350, 115))])
    _register_recruit_ocr(bundle.ocr, "opened_zhaodu", target=target, tv_texts=["招毒1次"])
    bundle.ocr.register(
        "opened_zhaodu",
        "recruit_tv_count_2x",
        [OcrLine("招募1次", 0.99), OcrLine("(0/3)", 0.5)],
    )
    _register_recruit_ocr(bundle.ocr, "after_zhaodu", target=target, tv_texts=["招毒1次"])
    bundle.ocr.register(
        "after_zhaodu",
        "recruit_tv_count_2x",
        [OcrLine("招募1次", 0.99), OcrLine("(1/3)", 0.5)],
    )

    player = _ScriptedPlayer([RewardedAdResult(RewardedAdStatus.REWARDED_COMPLETED, 28.0, True, 1, "ok")])
    ledger = RewardedAdSessionLedger(epoch=f"ep-{target}-zhaodu")
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=_make_ad_config(max_per_wake=1),
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    task = (
        HeroAdRecruitClaimTask(player_factory=lambda _c: player)
        if target == "hero"
        else AntiqueAdRecruitClaimTask(player_factory=lambda _c: player)
    )
    rep = asyncio.run(TaskPipelineExecutor().run_task_unit(task, ctx))
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.finish_scope is FinishScope.CYCLE
    assert rep.outcome.made_progress is True
    assert len(rep.evidence.action_evidences) == 1
    assert rep.evidence.action_evidences[0].verified is True
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)
