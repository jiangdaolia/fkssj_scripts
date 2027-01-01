"""PR #178 双轴代码审查闭环专项回归测试（Spec 轴 #1-#7 + Standards 轴 #2-#6）。"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    BaseGameplayModule,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.modules.antique.ad_recruit import AntiqueAdRecruitModule
from backend.engine.modules.battle.stage_ad_afk import (
    HANGUP_CLOSE_X_PT,
    BattleStageAdAfkClaimTask,
    BattleStageAdAfkModule,
)
from backend.engine.modules.battle.trial_ad_sweep import (
    BattleTrialAdSweepModule,
    BattleTrialAdSweepTask,
)
from backend.engine.modules.hero.ad_recruit import (
    HERO_TAB_ROI,
    ANTIQUE_TAB_ROI,
    RECRUIT_TV_ICON_ROI,
    HeroAdRecruitModule,
)
from backend.engine.modules.welfare.ad_shop import (
    SHOP_TAB1_ROI,
    SHOP_TAB2_ROI,
    WelfareAdShopModule,
)
from backend.engine.rewarded_ad_ledger import (
    REWARDED_AD_TASK_IDS,
    RewardedAdSessionLedger,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT, FaultCode, HudGate
from backend.vision.ports import OcrLine
from backend.vision.rewarded_ad import (
    LEFT_PILL_ROI,
    RIGHT_PILL_ROI,
    AdExternalJumpError,
    OcrHit,
    RewardedAdConfig,
    RewardedAdPlayerService,
    RewardedAdResult,
    RewardedAdStatus,
    analyze_ad_frame_signal,
)
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.world_safety_frames import make_clean_hud_frame, paste_anchor

REPO_ROOT = Path(__file__).resolve().parent.parent


def _blank(bgr: tuple[int, int, int] = (35, 38, 45)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), bgr, dtype=np.uint8)


def _roi_line(
    text: str,
    roi: tuple[int, int, int, int],
    abs_bbox: tuple[int, int, int, int],
    confidence: float = 0.99,
) -> OcrLine:
    rx1, ry1, _, _ = roi
    x1, y1, x2, y2 = abs_bbox
    return OcrLine(
        text=text,
        confidence=confidence,
        bbox=(x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1),
    )


# ---------------------------------------------------------------------------
# Item 1 (Spec #2): .local/ 误入库文件移除与 .gitignore
# ---------------------------------------------------------------------------


def test_spec2_local_state_untracked_and_gitignored() -> None:
    import subprocess

    out = subprocess.check_output(
        ["git", "ls-files", ".local"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    assert out == "", f".local/ 下严禁残留 tracked 文件: {out!r}"
    gitignore_lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".local/" in [ln.strip() for ln in gitignore_lines]


# ---------------------------------------------------------------------------
# Item 2 (Spec #3): FAILED_TIMEOUT 撤退时对广告页零点击，交由 HudGate 收敛
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_factory",
    [
        lambda: WelfareAdShopModule().task_units()[0],
        lambda: HeroAdRecruitModule().task_units()[0],
        lambda: AntiqueAdRecruitModule().task_units()[0],
        lambda: BattleTrialAdSweepModule().task_units()[0],
        lambda: BattleStageAdAfkModule().task_units()[0],
    ],
    ids=[
        "welfare.adShop:claim",
        "hero.adRecruit:claim",
        "antique.adRecruit:claim",
        "battle.trial.adSweep:claim",
        "battle.stage.adAfk:claim",
    ],
)
async def test_spec3_failed_timeout_withdraw_zero_clicks_on_active_ad_then_hud_gate_converges(
    task_factory: Any,
) -> None:
    """全部 5 个广告任务在广告页残留态调用 withdraw() 必须 0 点击，交由 HudGate 安全收口。"""
    store = VisionTemplateStore()
    f_ad_ready = _blank((28, 30, 38))
    f_clean = make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("f_ad_ready", f_ad_ready), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "f_ad_ready",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle.ocr.register(
        "f_ad_ready",
        "ad_right_pill_mask",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )

    # 1. withdraw() 面临仍在广告页的帧：严禁点击 RED_BACK_PT(75, 1565) 或任何 y>=220 区域，必须 0 点击返回！
    bundle_wd = build_offline_platform_ports(
        frames=[("f_ad_ready", f_ad_ready)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle_wd.ocr.register(
        "f_ad_ready",
        "ad_left_pill_mask",
        [_roi_line("广告 试玩 12秒获得奖励", LEFT_PILL_ROI, (40, 132, 380, 164))],
    )
    bundle_wd.ocr.register(
        "f_ad_ready",
        "ad_right_pill_mask",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )
    ctx_wd = TaskExecutionContext.standalone(ports=bundle_wd.ports)
    unit = task_factory()
    await unit.withdraw(ctx_wd, reason=WithdrawReason.RECOVERABLE_ERROR)
    assert bundle_wd.raw_input.clicks == (), (
        f"{unit.descriptor.task_id}.withdraw() 在广告页上产生了禁止点击: {bundle_wd.raw_input.clicks}"
    )

    # 2. 随后交由 HudGate 残留广告收敛原子步骤：仅点击顶栏关闭点 (y < 200) 安全退回干净 HUD
    res = HudGate(bundle.ports).ensure_clean_hud()
    assert res.passed is True
    assert len(bundle.raw_input.clicks) == 1
    assert bundle.raw_input.clicks[0].y < 200.0
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_spec3_executor_failed_timeout_zero_click_withdraw_then_exit_gate_hud_gate_recovers() -> None:
    """全管线端到端验证：播放器返回 FAILED_TIMEOUT 且停留在广告页时，
    TaskPipelineExecutor 先跑 withdraw()（0 次点击广告正文 y>=220），再由 exit_gate 的 HudGate
    残留广告收敛点击顶栏关闭点 (825, 148) 安全回到干净 HUD，任务记 DEGRADED 且零误点。
    """
    store = VisionTemplateStore()
    f_hud = make_clean_hud_frame(store)
    f_rec_tv = _blank((120, 120, 120))
    hsv = cv2.cvtColor(f_rec_tv, cv2.COLOR_BGR2HSV)
    hsv[HERO_TAB_ROI[1] : HERO_TAB_ROI[3], HERO_TAB_ROI[0] : HERO_TAB_ROI[2]] = (20, 80, 200)
    hsv[ANTIQUE_TAB_ROI[1] : ANTIQUE_TAB_ROI[3], ANTIQUE_TAB_ROI[0] : ANTIQUE_TAB_ROI[2]] = (20, 80, 130)
    tx1, ty1, _, _ = RECRUIT_TV_ICON_ROI
    hsv[ty1 + 20 : ty1 + 70, tx1 + 20 : tx1 + 80] = (140, 180, 210)
    f_rec_tv = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    f_ad_stuck = _blank((25, 25, 32))

    st = {"screen": "hud"}
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    orig_cap = bundle.window.capture_frame
    orig_clk = bundle.ports.input_driver.click
    clicks_during_ad: list[tuple[str, float, float]] = []

    def _cap():
        base = orig_cap()
        if st["screen"] == "hud":
            return base
        if st["screen"] == "recruit":
            return type(base)(
                frame_bgr=f_rec_tv,
                timestamp_s=base.timestamp_s,
                frame_id="recruit_tv",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return type(base)(
            frame_bgr=f_ad_stuck,
            timestamp_s=base.timestamp_s,
            frame_id="ad_stuck_ready",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        if st["screen"] == "ad_stuck":
            clicks_during_ad.append((label, float(x), float(y)))
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_hero_tab" in label or "enter_recruit" in label:
            st["screen"] = "recruit"
        elif "click_tv" in label:
            st["screen"] = "ad_stuck"
        elif "hud_gate:residual_ad" in label:
            st["screen"] = "hud"

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "recruit_tv":
            if roi_name == "recruit_pity_band":
                return [OcrLine("再招募15次必得传说品质英雄", 0.99)]
            if roi_name == "recruit_cta_band":
                return [OcrLine("招募10次", 0.99)]
            if roi_name == "recruit_tv_count":
                return [OcrLine("招募1次", 0.95), OcrLine("(0/3)", 0.95)]
            return []
        if frame_id == "ad_stuck_ready":
            if roi_name == "ad_left_pill_mask":
                return [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))]
            if roi_name == "ad_right_pill_mask":
                return [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))]
        return []

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
    bundle.ocr._resolver = _ocr

    class _TimeoutPlayer:
        def watch_rewarded_ad(self, **_kwargs: Any) -> RewardedAdResult:
            return RewardedAdResult(RewardedAdStatus.FAILED_TIMEOUT, 75.0, False, 0, "playback timeout")

    mod = HeroAdRecruitModule(player_factory=lambda _c: _TimeoutPlayer())
    cfg = {"welfare": {"rewardedAd": {"enabled": True, "heroRecruit": {"enabled": True}}}}
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=cfg,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-e2e-timeout")},
    )
    report = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], ctx)
    assert report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert report.withdraw_called is True
    assert report.exit_gate_fallback_used is True
    # 广告页在场期间：严禁任何 withdraw_back 或 y>=220 点击；唯一点击只能是 HudGate 残留广告顶栏关闭 (y<200)
    assert len(clicks_during_ad) == 1
    assert "hud_gate:residual_ad" in clicks_during_ad[0][0]
    assert clicks_during_ad[0][2] < 200.0
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


# ---------------------------------------------------------------------------
# Item 3 (Spec #4): CLOSING 超时防死循环 & SETTLEMENT 回弹广告顶栏不触发 ForbiddenClickError
# ---------------------------------------------------------------------------


def test_spec4_closing_two_stage_without_close_or_reward_ready_times_out_cleanly() -> None:
    """进入 CLOSING 后遇到二阶段页（has_ad_chrome=True、无 reward_ready 且漏识关闭），超时必返回 FAILED_TIMEOUT。"""
    bundle = build_offline_platform_ports(
        frames=[
            ("f_ready", _blank((25, 25, 30))),
            ("f_stage2_stuck", _blank((35, 30, 35))),
        ],
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "f_ready",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle.ocr.register(
        "f_ready",
        "ad_right_pill_mask",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )
    # 二阶段页：左上仅有「广告 试玩中」（has_ad_chrome=True, reward_ready=False），右上漏识关闭（close_button_pt=None）
    bundle.ocr.register(
        "f_stage2_stuck",
        "ad_left_pill_mask",
        [_roi_line("广告 试玩体验中", LEFT_PILL_ROI, (40, 132, 320, 164))],
    )

    cfg = RewardedAdConfig(
        close_retry_max=3,
        close_retry_interval_s=3.0,
        poll_interval_s=1.0,
    )
    player = RewardedAdPlayerService(bundle.ports, config=cfg)
    res = player.watch_rewarded_ad()
    assert res.status is RewardedAdStatus.FAILED_TIMEOUT
    assert res.close_clicks == 1
    # 确保在合理超时内退出，没有无限空转
    assert bundle.clock.monotonic() <= 25.0


def test_spec4_settlement_bounce_back_to_ad_chrome_never_raises_forbidden_click() -> None:
    """SETTLEMENT 观察窗内广告顶栏延迟回弹时，绝不点 CONGRATS_SAFE_BLANK_PT 触发 ForbiddenClickError。"""
    # Case A: 关闭重试预算未耗尽 -> 安全切回 CLOSING 完成二次关闭并成功返回 REWARDED_COMPLETED
    bundle_a = build_offline_platform_ports(
        frames=[
            ("f_ready_1", _blank((20, 20, 25))),
            ("f_settle_1", _blank((60, 55, 50))),
            ("f_bounce_ad", _blank((25, 22, 28))),
            ("f_bounce_ad_2", _blank((25, 22, 28))),
            ("f_entry_panel", _blank((90, 90, 95))),
        ],
        jitter_scale=0.0,
        repeat_last=True,
    )
    for fid in ("f_ready_1", "f_bounce_ad", "f_bounce_ad_2"):
        bundle_a.ocr.register(
            fid,
            "ad_left_pill_mask",
            [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
        )
        bundle_a.ocr.register(
            fid,
            "ad_right_pill_mask",
            [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
        )
    bundle_a.ocr.register(
        "f_settle_1",
        "ad_settlement_footer",
        [OcrLine("点击任意区域关闭", 0.99, (120, 40, 420, 80))],
    )

    player_a = RewardedAdPlayerService(
        bundle_a.ports,
        config=RewardedAdConfig(close_retry_max=3, close_retry_interval_s=2.0, poll_interval_s=1.0),
    )
    res_a = player_a.watch_rewarded_ad()
    assert res_a.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res_a.close_clicks == 2
    bundle_a.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # Case B: 关闭重试预算已耗尽（close_retry_max=1）-> 安全返回 FAILED_TIMEOUT 且不抛 ForbiddenClickError
    bundle_b = build_offline_platform_ports(
        frames=[
            ("f_ready_1", _blank((20, 20, 25))),
            ("f_settle_1", _blank((60, 55, 50))),
            ("f_bounce_ad", _blank((25, 22, 28))),
        ],
        jitter_scale=0.0,
        repeat_last=True,
    )
    for fid in ("f_ready_1", "f_bounce_ad"):
        bundle_b.ocr.register(
            fid,
            "ad_left_pill_mask",
            [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
        )
        bundle_b.ocr.register(
            fid,
            "ad_right_pill_mask",
            [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
        )
    bundle_b.ocr.register(
        "f_settle_1",
        "ad_settlement_footer",
        [OcrLine("点击任意区域关闭", 0.99, (120, 40, 420, 80))],
    )
    player_b = RewardedAdPlayerService(
        bundle_b.ports,
        config=RewardedAdConfig(close_retry_max=1, close_retry_interval_s=2.0, poll_interval_s=1.0),
    )
    res_b = player_b.watch_rewarded_ad()
    assert res_b.status is RewardedAdStatus.FAILED_TIMEOUT
    # 结算空白点仅在 f_settle_1 点了 1 次，f_bounce_ad 严禁再点结算空白点
    blank_clicks = [
        c for c in bundle_b.raw_input.clicks if abs(c.y - CONGRATS_SAFE_BLANK_PT[1]) < 15.0
    ]
    assert len(blank_clicks) == 1


# ---------------------------------------------------------------------------
# Item 4 (Spec #5 / Standards #4): stage_ad_afk 撤退移除 `or True` 恒真漏洞
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spec5_stage_ad_afk_withdraw_refuses_hangup_close_x_without_title() -> None:
    """无「挂机奖励」标题时，即使模板误命中 hangup_close_x，withdraw() 也绝不点击 hangup_close_x。"""
    store = VisionTemplateStore()
    f_fake_modal = _blank((55, 62, 84))
    paste_anchor(f_fake_modal, store, "hangup_close_x")
    f_clean = make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("f_fake_modal", f_fake_modal), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    # 刻意不注册「挂机奖励」标题，改为无关标题
    bundle.ocr.register("f_fake_modal", "stage_afk_title", [OcrLine("活动公告", 0.99, (20, 10, 180, 50))])

    verified_anchors_clicked: list[str] = []
    orig_vclk = bundle.ports.input_driver.click_verified_anchor

    def _spy_vclk(proof: Any, **kwargs: Any) -> Any:
        verified_anchors_clicked.append(str(proof.anchor_name))
        return orig_vclk(proof, **kwargs)

    bundle.ports.input_driver.click_verified_anchor = _spy_vclk  # type: ignore[method-assign]

    ctx = TaskExecutionContext.standalone(ports=bundle.ports)
    unit = BattleStageAdAfkClaimTask()
    await unit.withdraw(ctx, reason=WithdrawReason.COMPLETED)

    assert "hangup_close_x" not in verified_anchors_clicked
    assert all(
        not (abs(c.x - HANGUP_CLOSE_X_PT[0]) < 20.0 and abs(c.y - HANGUP_CLOSE_X_PT[1]) < 20.0)
        for c in bundle.raw_input.clicks
    )


# ---------------------------------------------------------------------------
# Item 5 (Spec #6): 非稀疏 basic.taskPriorities 下 maxPerWake > 0 公平轮转
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spec6_non_sparse_task_priorities_fair_rotation_and_cross_tier_preserved() -> None:
    """控制台保存完整非稀疏 basic.taskPriorities（intra_cfg[0]==0）+ maxPerWake=1 时，
    连续 3 个常规唤醒波次必须公平轮转不同广告任务且不破坏用户跨档调优（如提升某广告任务至 P1）。
    """
    now_holder = {"ms": 1_770_000_000_000}
    ad_ledger = RewardedAdSessionLedger(epoch="ep-rot-non-sparse")
    executed: list[str] = []

    class _StubAdTask(BaseAutonomousTask):
        def __init__(self, tid: str, default_order: int) -> None:
            self.descriptor = TaskDescriptor(
                task_id=tid,
                display_name=tid,
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                default_order=default_order,
                finish_scope=FinishScope.DAILY,
                leaves_clean_hud=False,
            )

        def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
            if view.get_module_service("welfare.rewarded_ad.ledger") is not None:
                blk = view.get_module_service("welfare.rewarded_ad.ledger").check_task_eligibility(
                    self.descriptor.task_id,
                    now_ms=view.now_ms,
                    desired_config=view.desired_config,
                )
                if blk is not None:
                    return blk
            return TaskEligibility.runnable()

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            if ad_ledger.is_wave_budget_exhausted(ctx.desired_config):
                ad_ledger.mark_yielded_for_budget(self.descriptor.task_id)
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=False,
                    verified_noop=True,
                )
            executed.append(self.descriptor.task_id)
            dec = ad_ledger.record_outcome(
                self.descriptor.task_id,
                "REWARDED_COMPLETED",
                now_ms=ctx.now_ms(),
                desired_config=ctx.desired_config,
            )
            if dec.budget_exhausted:
                ad_ledger.mark_yielded_for_budget(self.descriptor.task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="ad_watch", before=0, after=1, delta=1),),
            )

    class _SimpleMod(BaseGameplayModule):
        def __init__(self, mod_id: str, unit: BaseAutonomousTask) -> None:
            self.descriptor = ModuleDescriptor(module_id=mod_id, target_card="福利")
            self._units = (unit,)

        def task_units(self):
            return self._units

    # 构造完整非稀疏 basic.taskPriorities（模拟控制台保存）
    modules = [
        _SimpleMod(tid.split(":")[0], _StubAdTask(tid, 110 + i * 10))
        for i, tid in enumerate(REWARDED_AD_TASK_IDS)
    ]
    reg = ModuleRegistry(modules)
    non_sparse_cfg: dict[str, Any] = {
        "basic": {
            "taskPriorities": {
                "P0": [],
                "P1": [],
                "P2": [],
                "P3": list(REWARDED_AD_TASK_IDS),
            }
        },
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "maxPerWake": 1,
            }
        },
    }
    proj = project_scheduling_config(non_sparse_cfg, module_registry=reg)
    ctx = CycleContext(
        account_id=1,
        epoch="ep-rot-non-sparse",
        day_key="2026-12-19",
        desired_config=non_sparse_cfg,
        projection=proj,
        sink=None,
        now_ms_override=now_holder["ms"],
        registered_module_ids=reg.module_ids,
    )
    ctx.set_module_service("welfare.rewarded_ad.ledger", ad_ledger)

    sched = TaskScheduler(
        registry=reg,
        clock_fn=lambda: now_holder["ms"],
        rewarded_ad_ledger=ad_ledger,
    )
    await sched.hydrate(ctx)

    wave_winners: list[str] = []
    for wave_idx in range(3):
        executed.clear()
        if wave_idx > 0:
            now_holder["ms"] += 300_000
            sched.on_wake_tick(now_ms=now_holder["ms"], is_regular_wake=True, ctx=ctx)
        await sched.drain_until_quiescent(ctx)
        assert len(executed) == 1, f"Wave {wave_idx + 1} 期望仅运行 1 个广告任务，实际: {executed}"
        wave_winners.append(executed[0])

    assert wave_winners == [
        "welfare.adShop:claim",
        "hero.adRecruit:claim",
        "antique.adRecruit:claim",
    ], f"非稀疏 basic.taskPriorities 下未实现跨波次公平轮转: {wave_winners}"

    # 校验用户跨档调优（将 battle.stage.adAfk:claim 提升到 P1）绝不被轮转破坏
    promoted_cfg = {
        "basic": {
            "taskPriorities": {
                "P0": [],
                "P1": ["battle.stage.adAfk:claim"],
                "P2": [],
                "P3": list(REWARDED_AD_TASK_IDS[:4]),
            }
        },
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "maxPerWake": 1,
            }
        },
    }
    now_holder["ms"] += 300_000
    await sched.apply_config_update(
        ctx,
        desired_config=promoted_cfg,
        projection=project_scheduling_config(promoted_cfg, module_registry=reg),
    )
    sched.on_wake_tick(now_ms=now_holder["ms"], is_regular_wake=True, ctx=ctx)
    executed.clear()
    await sched.drain_until_quiescent(ctx)
    assert executed == ["battle.stage.adAfk:claim"]


# ---------------------------------------------------------------------------
# Item 6 (Spec #7): 试炼广告扫荡遇纯免费态礼让边界（非持久 WAITING_SCHEDULE）与术语规范
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spec7_trial_ad_sweep_yields_same_wave_with_waiting_schedule_and_glossary_clean() -> None:
    """当 battle.trial.enabled == True 且命中 FREE_GREEN 时，试炼广告扫荡以非持久 WAITING_SCHEDULE
    短退避让权给 battle.trial:sweep，允许同波内纯免费扫荡完成后复跑；并校验源码无违背 GLOSSARY 的裸词。
    """
    from tests.test_battle_trial_ad_sweep_and_drift_fix import _build_trial_ad_env

    # 1. 术语检查：trial_ad_sweep.py 不得出现裸“免费扫荡”（未带“纯”字前缀）
    src = (REPO_ROOT / "backend/engine/modules/battle/trial_ad_sweep.py").read_text(encoding="utf-8")
    bare_matches = re.findall(r"(?<!纯)免费扫荡", src)
    assert bare_matches == [], f"trial_ad_sweep.py 仍含 GLOSSARY _Avoid_ 词「免费扫荡」: {bare_matches}"

    # 2. 纯免费扫荡开启且 heroExp 处于第 1 档 FREE_GREEN -> 返回非持久 WAITING_SCHEDULE 短退避
    mod, (_, ctx, _), state = _build_trial_ad_env(
        tab_states={
            "heroExp": "free_green",
            "forge": "diamond_exhausted",
            "petExp": "diamond_exhausted",
        },
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    "trialSweep": {"enabled": True},
                }
            },
            "battle": {"trial": {"enabled": True}},
        },
    )
    t0 = ctx.now_ms()
    rep = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.outcome.persistent_schedule is False
    assert rep.outcome.wake_at_ms is not None
    assert t0 < rep.outcome.wake_at_ms <= t0 + 60_000
    assert all((x, y) != (670.0, 650.0) for _, x, y, _ in state["clicked_labels"])

    # 3. 调度器同波协同验证：adSweep 先于 trial:sweep 跑 -> 让权 WAITING_SCHEDULE -> trial:sweep 跑完 -> 短退避到期同波复跑！
    now_holder = {"ms": 1_770_000_000_000}
    run_order: list[str] = []
    free_done = {"val": False}

    class _FakeFreeTrialTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="battle.trial:sweep",
            display_name="试炼副本纯免费扫荡",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            default_order=200,  # 故意排在 adSweep 后，验证 adSweep 先跑让权
            finish_scope=FinishScope.DAILY,
            leaves_clean_hud=False,
        )

        async def execute(self, ctx: TaskExecutionContext, *, entry: EntryVerificationResult, session: Any = None) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            run_order.append("battle.trial:sweep")
            free_done["val"] = True
            now_holder["ms"] += 35_000  # 模拟纯免费扫荡耗时 35s，使短退避在同波内自然到期
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="free_sweep", before=0, after=1, delta=1),),
            )

    class _FakeAdTrialTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="battle.trial.adSweep:claim",
            display_name="试炼广告扫荡",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            default_order=100,
            finish_scope=FinishScope.DAILY,
            leaves_clean_hud=False,
        )

        async def execute(self, ctx: TaskExecutionContext, *, entry: EntryVerificationResult, session: Any = None) -> TaskExecutionDraft:
            _ = (entry, session)
            run_order.append("battle.trial.adSweep:claim")
            if not free_done["val"]:
                return TaskExecutionDraft.waiting_schedule(
                    ctx.now_ms() + 30_000,
                    persistent=False,
                    wait_summary="礼让纯免费扫荡",
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="ad_sweep", before=0, after=1, delta=1),),
            )

    class _WrapMod(BaseGameplayModule):
        def __init__(self, mod_id: str, unit: BaseAutonomousTask) -> None:
            self.descriptor = ModuleDescriptor(module_id=mod_id, target_card="福利")
            self._units = (unit,)

        def task_units(self):
            return self._units

    reg = ModuleRegistry(
        [
            _WrapMod("battle.trial", _FakeFreeTrialTask()),
            _WrapMod("battle.trial.adSweep", _FakeAdTrialTask()),
        ]
    )
    cfg = {"battle": {"trial": {"enabled": True}}, "welfare": {"rewardedAd": {"enabled": True}}}
    ctx_s = CycleContext(
        account_id=1,
        epoch="ep-same-wave-yield",
        day_key="2026-12-19",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=None,
        now_ms_override=now_holder["ms"],
        registered_module_ids=reg.module_ids,
    )
    sched = TaskScheduler(registry=reg, clock_fn=lambda: now_holder["ms"])
    await sched.hydrate(ctx_s)
    await sched.drain_until_quiescent(ctx_s)
    assert run_order == [
        "battle.trial.adSweep:claim",
        "battle.trial:sweep",
        "battle.trial.adSweep:claim",
    ]
    # 且 P3 非持久 WAITING_SCHEDULE 绝不触发 P0 强时效唤醒
    assert sched.earliest_p0_schedule_wake_ms(now_ms=now_holder["ms"]) is None


# ---------------------------------------------------------------------------
# Item 8 (Standards #2-#6): 拆包 + 共享辅助 + min 冷却 + 防抖 + HudGate 严准入 + 外跳去重
# ---------------------------------------------------------------------------


def test_standards_rewarded_ad_package_split_and_ast_zero_reverse_deps() -> None:
    """backend/vision/rewarded_ad/ 按职责拆包（models/vision/player/residual/__init__），
    单文件 < 1,500 行，且包内全部 .py 零 backend.engine.* / PyObjC 导入。
    """
    pkg_dir = REPO_ROOT / "backend" / "vision" / "rewarded_ad"
    assert pkg_dir.is_dir(), "backend/vision/rewarded_ad 必须拆为职责清晰的子包目录"
    assert not (REPO_ROOT / "backend" / "vision" / "rewarded_ad.py").exists()

    expected_files = {"__init__.py", "models.py", "vision.py", "player.py", "residual.py"}
    py_files = sorted(pkg_dir.glob("*.py"))
    assert expected_files <= {p.name for p in py_files}

    forbidden_prefixes = ("backend.engine", "Quartz", "Vision", "AppKit", "Foundation", "objc")
    for py_path in py_files:
        text = py_path.read_text(encoding="utf-8")
        assert len(text.splitlines()) < 1500, f"{py_path.name} 超出 1,500 行上限"
        tree = ast.parse(text, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{py_path.name} 禁止导入 {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(forbidden_prefixes), f"{py_path.name} 禁止导入 {mod}"


def test_standards_all_5_ad_tasks_min_cooldown_and_guarded_build_card() -> None:
    """CODING_STANDARDS #3/#5：5 个广告任务均严格对多等待源取 min(...)，且未启用无状态时 build_card 返回 None。"""
    now_ms = 1_770_000_000_000
    ad_ledger = RewardedAdSessionLedger(epoch="ep-min-cd")
    # 账本挂 15m 冷却 (now + 900_000)
    ad_ledger.record_outcome(
        "battle.trial.adSweep:claim",
        "AD_UNAVAILABLE",
        now_ms=now_ms,
        desired_config={"welfare": {"rewardedAd": {"enabled": True}}},
    )
    ad_ledger.record_outcome(
        "battle.stage.adAfk:claim",
        "AD_UNAVAILABLE",
        now_ms=now_ms,
        desired_config={"welfare": {"rewardedAd": {"enabled": True}}},
    )

    enabled_cfg = {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "trialSweep": {"enabled": True},
                "stageAfkBonus": {"enabled": True},
            }
        }
    }
    # 模块冷却早于账本冷却（now + 120_000 < now + 900_000）-> 严格取 min == now + 120_000
    earlier_due_ms = now_ms + 120_000
    view = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=now_ms,
        desired_config=enabled_cfg,
        module_cooldowns={
            "battle.trial.adSweep": {"nextDueAt": earlier_due_ms},
            "battle.stage.adAfk": {"nextDueAt": earlier_due_ms},
        },
        module_services={"welfare.rewarded_ad.ledger": ad_ledger},
    )
    for unit in (BattleTrialAdSweepTask(), BattleStageAdAfkClaimTask()):
        elig = unit.evaluate_eligibility(view)
        assert elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
        assert elig.wake_at_ms == earlier_due_ms, (
            f"{unit.descriptor.task_id} 未对多等待源取 min: got {elig.wake_at_ms}, expected {earlier_due_ms}"
        )

    # 全部 5 个广告模块在未启用、无账本/无台账/无输出/无降级时，build_card 统一返回 None（零污染既有无广告测试）
    empty_ctx = CycleContext(
        account_id=1,
        epoch="ep-empty-card",
        day_key="2026-12-19",
        desired_config={"welfare": {"rewardedAd": {"enabled": False}}},
        projection=None,  # type: ignore[arg-type]
        sink=None,
        now_ms_override=now_ms,
    )
    for mod in (
        WelfareAdShopModule(),
        HeroAdRecruitModule(),
        AntiqueAdRecruitModule(),
        BattleTrialAdSweepModule(),
        BattleStageAdAfkModule(),
    ):
        assert mod.build_card(empty_ctx) is None, (
            f"{mod.descriptor.module_id}.build_card() 在未启用且无状态时应返回 None"
        )


@pytest.mark.asyncio
async def test_standards_transient_unknown_ocr_debounce_retry_in_ad_shop_and_hero_recruit() -> None:
    """ad_shop.py 与 hero/ad_recruit.py 遇单帧瞬时 OCR unknown 且 0 进展时补 1 次防抖重拍并恢复。"""
    # 1. ad_shop: 第 1 帧所有格子 OCR 为空(unknown)，防抖重拍第 2 帧清晰读出「已售完」-> 正常完结 DAILY 而非误降级
    shop_img = np.full((REF_WIN_H, REF_WIN_W, 3), 200, dtype=np.uint8)
    hsv = cv2.cvtColor(shop_img, cv2.COLOR_BGR2HSV)
    hsv[SHOP_TAB1_ROI[1] : SHOP_TAB1_ROI[3], SHOP_TAB1_ROI[0] : SHOP_TAB1_ROI[2]] = (20, 65, 190)
    hsv[SHOP_TAB2_ROI[1] : SHOP_TAB2_ROI[3], SHOP_TAB2_ROI[0] : SHOP_TAB2_ROI[2]] = (20, 155, 220)
    shop_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    bundle_s = build_offline_platform_ports(
        frames=[("shop_blurry", shop_bgr.copy()), ("shop_clear", shop_bgr.copy())],
        jitter_scale=0.0,
        repeat_last=True,
    )
    for fid in ("shop_blurry", "shop_clear"):
        bundle_s.ocr.register(fid, "ad_shop_tabs_band", [OcrLine("折扣商店", 0.99), OcrLine("广告商店", 0.99)])
        bundle_s.ocr.register(fid, "ad_shop_footer", [OcrLine("购买首充礼包或者VIP3以上解锁跳过广告特权", 0.99)])
        bundle_s.ocr.register(fid, "ad_shop_body", [OcrLine("传说英雄万能碎片", 0.99)])
    # shop_blurry 格子不注册 OCR -> unknown；shop_clear 注册「已售完」
    bundle_s.ocr.register("shop_clear", "ad_shop_slot_legendHeroShard", [OcrLine("已售完", 0.99)])

    cfg_s = {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "adShop": {"enabled": True, "items": ["legendHeroShard"]},
            }
        }
    }
    ctx_s = TaskExecutionContext.standalone(ports=bundle_s.ports, desired_config=cfg_s)
    blurry_frame = bundle_s.ports.window.capture_frame()
    entry_s = EntryVerificationResult.ok(
        target_name="广告商店",
        panel_session={"ad_shop_frame": blurry_frame},
    )
    draft_s = await WelfareAdShopModule().task_units()[0].execute(ctx_s, entry=entry_s)
    assert draft_s.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_s.persistent_schedule is True
    assert draft_s.wake_at_ms is not None

    # 2. hero.adRecruit: 第 1 帧小电视图标在但 OCR 空(unknown)，防抖重拍第 2 帧小电视消失(absent) -> 正常 DAILY 而非误降级
    rec_img_icon = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv_r = cv2.cvtColor(rec_img_icon, cv2.COLOR_BGR2HSV)
    hsv_r[HERO_TAB_ROI[1] : HERO_TAB_ROI[3], HERO_TAB_ROI[0] : HERO_TAB_ROI[2]] = (20, 80, 200)
    hsv_r[ANTIQUE_TAB_ROI[1] : ANTIQUE_TAB_ROI[3], ANTIQUE_TAB_ROI[0] : ANTIQUE_TAB_ROI[2]] = (20, 80, 130)
    tx1, ty1, _, _ = RECRUIT_TV_ICON_ROI
    hsv_r[ty1 + 20 : ty1 + 70, tx1 + 20 : tx1 + 80] = (140, 180, 210)
    rec_bgr_blurry = cv2.cvtColor(hsv_r, cv2.COLOR_HSV2BGR)

    rec_img_clear = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv_c = cv2.cvtColor(rec_img_clear, cv2.COLOR_BGR2HSV)
    hsv_c[HERO_TAB_ROI[1] : HERO_TAB_ROI[3], HERO_TAB_ROI[0] : HERO_TAB_ROI[2]] = (20, 80, 200)
    hsv_c[ANTIQUE_TAB_ROI[1] : ANTIQUE_TAB_ROI[3], ANTIQUE_TAB_ROI[0] : ANTIQUE_TAB_ROI[2]] = (20, 80, 130)
    rec_bgr_clear = cv2.cvtColor(hsv_c, cv2.COLOR_HSV2BGR)

    bundle_h = build_offline_platform_ports(
        frames=[("hero_blurry", rec_bgr_blurry), ("hero_clear", rec_bgr_clear)],
        jitter_scale=0.0,
        repeat_last=True,
    )
    for fid in ("hero_blurry", "hero_clear"):
        bundle_h.ocr.register(fid, "recruit_pity_band", [OcrLine("再招募15次必得传说品质英雄", 0.99)])
        bundle_h.ocr.register(fid, "recruit_cta_band", [OcrLine("招募10次", 0.99)])

    cfg_h = {"welfare": {"rewardedAd": {"enabled": True, "heroRecruit": {"enabled": True}}}}
    ctx_h = TaskExecutionContext.standalone(ports=bundle_h.ports, desired_config=cfg_h)
    blurry_h = bundle_h.ports.window.capture_frame()
    entry_h = EntryVerificationResult.ok(
        target_name="英雄视频招募",
        panel_session={"recruit_frame": blurry_h},
    )
    draft_h = await HeroAdRecruitModule().task_units()[0].execute(ctx_h, entry=entry_h)
    assert draft_h.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_h.persistent_schedule is True
    assert draft_h.wake_at_ms is not None


def test_standards6_hud_gate_strict_ad_chrome_p0_priority_and_single_probe_per_frame() -> None:
    """收紧 has_ad_chrome、确保 P0 缺货模态不被广告探针抢占、且单帧仅调用一次 probe_frame。"""
    # 1. 宽松的左上「10秒获得奖励」（无「广告」字样且无右胶囊「关闭」）严禁误判为 has_ad_chrome
    sig_loose = analyze_ad_frame_signal(
        frame_id="f_loose",
        left_pill_hits=(OcrHit("10秒后可获得奖励", 0.95, (40, 132, 320, 164), "raw"),),
        right_pill_hits=(),
        modal_hits=(),
        settlement_footer_hits=(),
        settlement_header_hits=(),
    )
    assert sig_loose.has_ad_chrome is False

    # 正样本：带「关闭」右胶囊 + 倒计时/奖励 -> True；带「广告」字样 -> True；精确「已获得奖励」 -> True
    sig_with_close = analyze_ad_frame_signal(
        frame_id="f_close",
        left_pill_hits=(OcrHit("10秒后可获得奖励", 0.95, (40, 132, 320, 164), "raw"),),
        right_pill_hits=(OcrHit("关闭", 0.99, (805, 136, 845, 162), "mask"),),
        modal_hits=(),
        settlement_footer_hits=(),
        settlement_header_hits=(),
    )
    assert sig_with_close.has_ad_chrome is True

    # 2. P0（缺货模态）绝不被广告探针抢占；且当 forced_tutorial 也触发探测时，单帧不重复调用两次 probe_frame
    store = VisionTemplateStore()
    f_shortage = _blank((60, 62, 70))
    paste_anchor(f_shortage, store, "shortage_modal_close_x")
    f_clean = make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("f_shortage", f_shortage), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register("f_shortage", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    # 即便同时给左上角构造广告字样，P0 缺货模态必须优先关闭而非被广告探针抢占
    bundle.ocr.register(
        "f_shortage",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )

    probe_calls: list[str] = []
    player = RewardedAdPlayerService(bundle.ports)
    orig_probe = player.probe_frame

    def _spy_probe(frame: Any, **kwargs: Any) -> Any:
        probe_calls.append(frame.frame_id)
        return orig_probe(frame, **kwargs)

    player.probe_frame = _spy_probe  # type: ignore[method-assign]

    res = HudGate(bundle.ports, rewarded_ad_player=player).ensure_clean_hud()
    assert res.passed is True
    assert res.actions[0].priority == "P0"
    assert res.actions[0].action == "dismiss_shortage_modal"

    # 3. 同一帧触发 forced_tutorial 复核 + 残留广告收敛时，probe_frame 在该帧仅调用 1 次（不重复探测）
    f_playable = _blank((35, 38, 45))
    bundle_dup = build_offline_platform_ports(
        frames=[("f_playable", f_playable), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle_dup.ocr.register("f_playable", "tutorial_guide", [OcrLine("点击这里", 0.99)])
    bundle_dup.ocr.register(
        "f_playable",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle_dup.ocr.register(
        "f_playable",
        "ad_right_pill_mask",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )
    dup_calls: list[str] = []
    player_dup = RewardedAdPlayerService(bundle_dup.ports)
    orig_probe_dup = player_dup.probe_frame

    def _spy_probe_dup(frame: Any, **kwargs: Any) -> Any:
        dup_calls.append(frame.frame_id)
        return orig_probe_dup(frame, **kwargs)

    player_dup.probe_frame = _spy_probe_dup  # type: ignore[method-assign]
    res_dup = HudGate(bundle_dup.ports, rewarded_ad_player=player_dup).ensure_clean_hud()
    assert res_dup.passed is True
    assert dup_calls.count("f_playable") == 1, f"同一帧重复调用了 probe_frame: {dup_calls}"


def test_standards_extract_external_jump_fault_helper() -> None:
    """去重 AD_EXTERNAL_JUMP 异常识别 helper。"""
    from backend.engine.rewarded_ad_ledger import extract_external_jump_fault

    err = AdExternalJumpError("jumped to safari", frontmost_app="Safari")
    info = extract_external_jump_fault(err, default_reason="fallback")
    assert info is not None
    assert info.fault_code == FaultCode.AD_EXTERNAL_JUMP
    assert "jumped to safari" in info.reason
    assert extract_external_jump_fault(ValueError("not jump")) is None
