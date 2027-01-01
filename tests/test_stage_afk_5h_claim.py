"""主线闯关挂机奖励（`welfare.daily:idle_chest`）5h±20% 实机标定链路与任务级白名单回归测试（Issue #195 / ADR-0025）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.app import create_app
from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    CycleLoopPolicy,
    TaskOutcomeStatus,
    TaskState,
)
from backend.engine.core.fact_store import FactStore
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.shared.stage_afk import (
    HANGUP_CLOSE_X_PT,
    HANGUP_CONGRATS_DISMISS_PT,
    HANGUP_FREE_CLAIM_BTN_PT,
    HANGUP_MODAL_FULL_ROI,
    STAGE_BOTTOM_TAB_PT,
    STAGE_HANGUP_TV_PT,
)
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.engine.modules.welfare.daily import (
    FIVE_HOUR_BASE_MS,
    FIVE_HOUR_JITTER_RATIO,
    IDLE_CHEST_CLAIM_PT,
    IDLE_CHEST_CONGRATS_ROI,
    IDLE_CHEST_MODAL_ROI,
    IDLE_CHEST_TV_PT,
    WelfareDailyModule,
    WelfareIdleChestTask,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.core.contracts import (
    WakeupCandidate,
    WakeupQueryView,
    select_earliest_wakeup,
)
from backend.engine.core.loop_policy import (
    ANTIQUE_CORE_ALLOWED_MODULE_IDS,
    ARENA_ALLOWED_MODULE_IDS,
    BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    CITY_WAR_ALLOWED_MODULE_IDS,
    CORE_ECONOMY_ALLOWED_MODULE_IDS,
    DAILY_TASKS_ALLOWED_TASK_IDS,
    EQUIP_ALLOWED_MODULE_IDS,
    FLOATER_ALLOWED_MODULE_IDS,
    FREE_RECRUIT_ALLOWED_MODULE_IDS,
    HERO_GROWTH_ALLOWED_MODULE_IDS,
    HOMELAND_ALLOWED_MODULE_IDS,
    LEAGUE_ALLOWED_MODULE_IDS,
    MUSEUM_ALLOWED_MODULE_IDS,
    ORDER_MODULES_ALLOWED_MODULE_IDS,
    PET_BREED_ALLOWED_MODULE_IDS,
    RADAR_ALLOWED_MODULE_IDS,
    REWARDED_AD_ALLOWED_MODULE_IDS,
    STAGE_AFK_ALLOWED_TASK_IDS,
    TREASURE_LOOT_ALLOWED_MODULE_IDS,
    TRIAL_ALLOWED_MODULE_IDS,
    build_single_module_loop_policy,
)
from backend.store.database import StateStore
from backend.vision.calibration import DEFAULT_CALIBRATION
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.rewarded_ad_fixtures import (
    load_rewarded_ad_calibration_frames,
    requires_rewarded_ad_fixtures,
)
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _paste_anchor(frame_bgr: Any, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame_bgr[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def test_stage_afk_shared_coords_zero_forbidden_and_aligned() -> None:
    """验证挂机奖励共享安全坐标与 `welfare.daily` 对齐且 0 命中 10 类付费黑名单。"""
    assert IDLE_CHEST_TV_PT == STAGE_HANGUP_TV_PT == (95.0, 1300.0)
    assert IDLE_CHEST_CLAIM_PT == HANGUP_FREE_CLAIM_BTN_PT == (628.0, 1353.0)
    assert IDLE_CHEST_MODAL_ROI == HANGUP_MODAL_FULL_ROI == (120, 310, 770, 1410)
    assert IDLE_CHEST_CONGRATS_ROI == (180, 260, 720, 1620)
    assert HANGUP_CLOSE_X_PT == (822.0, 355.0)

    for name, pt in (
        ("stage_bottom_tab", STAGE_BOTTOM_TAB_PT),
        ("stage_hangup_tv", STAGE_HANGUP_TV_PT),
        ("hangup_free_claim_btn", HANGUP_FREE_CLAIM_BTN_PT),
        ("hangup_congrats_dismiss", HANGUP_CONGRATS_DISMISS_PT),
        ("stage_red_back", RED_BACK_PT),
    ):
        hit = DEFAULT_CALIBRATION.check_forbidden_click(pt[0], pt[1])
        assert hit is None, f"{name} {pt} 误命中付费黑名单: {hit}"


def test_app_default_single_module_policy_allows_only_idle_chest_task_from_welfare_daily(
    tmp_path: Path,
) -> None:
    """控制台默认单模块独立循环按任务级白名单仅放行 `welfare.daily:idle_chest`，绝不连带放开晚间任务或兑换码。"""
    app = create_app(db_path=tmp_path / "app_stage_afk.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None

    assert policy.allowed_module_ids == (
        *CORE_ECONOMY_ALLOWED_MODULE_IDS,
        *REWARDED_AD_ALLOWED_MODULE_IDS,
        *MUSEUM_ALLOWED_MODULE_IDS,
        *EQUIP_ALLOWED_MODULE_IDS,
        *PET_BREED_ALLOWED_MODULE_IDS,
        *TREASURE_LOOT_ALLOWED_MODULE_IDS,
        *FREE_RECRUIT_ALLOWED_MODULE_IDS,
        *ANTIQUE_CORE_ALLOWED_MODULE_IDS,
        *HERO_GROWTH_ALLOWED_MODULE_IDS,
        *LEAGUE_ALLOWED_MODULE_IDS,
        *ARENA_ALLOWED_MODULE_IDS,
        *HOMELAND_ALLOWED_MODULE_IDS,
        *RADAR_ALLOWED_MODULE_IDS,
        *FLOATER_ALLOWED_MODULE_IDS,
        *CITY_WAR_ALLOWED_MODULE_IDS,
        *TRIAL_ALLOWED_MODULE_IDS,
        *ORDER_MODULES_ALLOWED_MODULE_IDS,
    )
    assert "welfare.daily" not in policy.allowed_module_ids
    assert policy.allowed_task_ids == (
        *STAGE_AFK_ALLOWED_TASK_IDS,
        *DAILY_TASKS_ALLOWED_TASK_IDS,
        *BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    )

    assert policy.is_task_allowed("welfare.daily", "welfare.daily:idle_chest") is True
    assert policy.is_task_allowed("welfare.daily", "welfare.daily:evening_tasks") is True
    assert policy.is_task_allowed("welfare.daily", "welfare.daily:redeem_codes") is True
    assert policy.is_task_allowed("island.building", "island.building:facility_bubbles") is True
    assert policy.is_task_allowed("island.building", "island.building:collector") is False

    # 未显式传入 include_stage_afk 时严格保持纯净基础经济白名单
    pure_cfg = RealSchedulerConfig.for_single_module_loop()
    assert pure_cfg.cycle_loop_policy is not None
    assert pure_cfg.cycle_loop_policy.allowed_module_ids == CORE_ECONOMY_ALLOWED_MODULE_IDS
    assert pure_cfg.cycle_loop_policy.allowed_task_ids == ()


@pytest.mark.asyncio
async def test_scheduler_task_whitelist_isolates_idle_chest_and_excludes_evening_and_redeem(
    tmp_path: Path,
) -> None:
    """在 `TaskScheduler` 中即便晚间任务与兑换码开关全开，任务级白名单也仅调度 `welfare.daily:idle_chest`。"""
    reg = build_default_module_registry()
    policy = build_single_module_loop_policy(extra_allowed_task_ids=STAGE_AFK_ALLOWED_TASK_IDS)
    now_ms = 1_781_520_000_000  # Shanghai 21:46:40，已过 21:00 晚间窗口

    cfg: dict[str, Any] = {
        "battle": {"stage": {"afk": {"enabled": True, "claimAfterHours": 9, "levelUp": False}}},
        "welfare": {
            "otherRewards": False,
            "dailyTask": True,
            "dailyActivity": True,
            "weeklyActivity": True,
            "mainTask": True,
            "redeemCode": True,
        },
    }
    store_db = StateStore(tmp_path / "whitelist.db")
    sink = EngineSink(store_db)
    projection = project_scheduling_config(cfg, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-whitelist-1",
        desired_config=cfg,
        projection=projection,
        sink=sink,
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
        pending_redeem_codes=({"code": "TEST2026", "note": "test"},),
    )
    scheduler = TaskScheduler(
        registry=reg,
        ledger=SharedResourceLedger(),
        fact_store=FactStore(day_key="2026-06-15", epoch="ep-whitelist-1"),
        clock_fn=lambda: now_ms,
        cycle_loop_policy=policy,
    )
    await scheduler.refresh_eligibility(ctx)

    assert scheduler.get_task_view("welfare.daily:idle_chest").state is TaskState.READY
    with pytest.raises(KeyError):
        scheduler.get_task_view("welfare.daily:evening_tasks")
    with pytest.raises(KeyError):
        scheduler.get_task_view("welfare.daily:redeem_codes")


@pytest.mark.asyncio
async def test_idle_chest_fixed_5h_cooldown_ignores_elapsed_timer_retries_modal_and_exits_via_red_back(
    tmp_path: Path,
) -> None:
    """验证纯固定 5h±20% 冷却策略：
    - 即使弹窗仅挂机 00:10:24（远小于 5h）仍直接点免费「领取奖励」，绝不点「升1级」；
    - 进场动画延迟 2 帧后第 3 帧才就位时稳态重抓成功；
    - 撤退经实时帧 `hangup_close_x` 关窗，随后严格点击闯关页左下红返回 `RED_BACK_PT (75, 1565)`；
    - 领奖后持久化写入 4h~6h 冷却，冷却期内再评返回 `WAITING_SCHEDULE`，到期后恢复 `RUNNABLE`。
    """
    store_db = StateStore(tmp_path / "stage_afk_5h.db")
    sink = EngineSink(store_db)
    acc_id = store_db.create_account(
        nickname="挂机测试号",
        account_code="afk_5h_01",
        channel="微信小游戏",
        server_name="110服",
        server_no="110",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )["id"]

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_stage = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(60, 72, 85))
    f_modal_before = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(50, 56, 68))
    _paste_anchor(f_modal_before, tpl_store, "hangup_close_x")
    f_congrats = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(122, 148, 168))
    f_modal_after = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(72, 78, 90))
    _paste_anchor(f_modal_after, tpl_store, "hangup_close_x")

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:idle_chest")
    assert isinstance(unit, WelfareIdleChestTask)
    reg = ModuleRegistry([mod])

    now_box = {"ms": 1_781_500_000_000}
    cfg: dict[str, Any] = {
        "battle": {"stage": {"afk": {"enabled": True, "claimAfterHours": 9, "levelUp": False}}},
        "welfare": {"otherRewards": False},
    }
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    harness.ctx.now_ms = lambda: now_box["ms"]  # type: ignore[method-assign]

    state: dict[str, Any] = {
        "screen": "hud",
        "open_modal_captures": 0,
        "congrats_dismisses": 0,
        "clicks": [],
    }
    frames_map = {
        "hud": f_hud,
        "stage": f_stage,
        "modal_before": f_modal_before,
        "congrats": f_congrats,
        "modal_after": f_modal_after,
    }

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        sc = state["screen"]
        if sc == "opening_modal":
            state["open_modal_captures"] += 1
            # 模拟前 2 帧仍在弹窗弹出过渡态，第 3 帧弹窗完全就位
            sc = "stage" if state["open_modal_captures"] < 3 else "modal_before"
            if sc == "modal_before":
                state["screen"] = "modal_before"
        return type(base)(
            frame_bgr=frames_map[sc],
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        state["clicks"].append((label, round(x, 1), round(y, 1)))
        if label == "stage6:idle_chest:open_stage":
            state["screen"] = "stage"
        elif label == "stage6:idle_chest:open_modal":
            state["screen"] = "opening_modal"
        elif label == "stage6:idle_chest:claim_reward":
            state["screen"] = "congrats"
        elif label.startswith("stage6:idle_chest:dismiss_congrats"):
            state["congrats_dismisses"] += 1
            # 模拟第 1 次点击仍残留 1 帧恭喜获得，第 2 次点击后完全消解回挂机弹窗
            state["screen"] = "congrats" if state["congrats_dismisses"] == 1 else "modal_after"
        elif "stage6:idle_chest:close_modal" in label:
            state["screen"] = "stage"
        elif "stage6:idle_chest:return_base" in label:
            state["screen"] = "hud"

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "idle_chest_modal":
            if frame_id == "modal_before":
                return [OcrLine("挂机奖励 挂机时间:00:10 24(最多9小时) 领取奖励", 0.99)]
            if frame_id == "modal_after":
                return [OcrLine("挂机奖励 挂机时间:00:00:04(最多9小时)", 0.99)]
        if roi_name == "idle_chest_congrats" and frame_id == "congrats":
            return [OcrLine("恭喜获得 点击任意区域关闭", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    report = await harness.executor.run_task_unit(unit, harness.ctx)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.made_progress is True
    assert state["open_modal_captures"] == 3
    assert state["congrats_dismisses"] == 2

    # 关键坐标校验：点击 (95,1300) 开弹窗、(628,1353) 领奖、(447,1480) 消解恭喜获得、(75,1565) 左下红返回回基地
    by_label = {lbl: (x, y) for lbl, x, y in state["clicks"]}
    assert by_label["stage6:idle_chest:open_modal"] == STAGE_HANGUP_TV_PT
    assert by_label["stage6:idle_chest:claim_reward"] == HANGUP_FREE_CLAIM_BTN_PT
    assert by_label["stage6:idle_chest:dismiss_congrats"] == HANGUP_CONGRATS_DISMISS_PT
    assert by_label["stage6:idle_chest:dismiss_congrats_1"] == HANGUP_CONGRATS_DISMISS_PT
    return_clicks = [
        (x, y) for lbl, x, y in state["clicks"] if "stage6:idle_chest:return_base" in lbl
    ]
    assert return_clicks == [RED_BACK_PT]

    # 持久化冷却严格落在 5h ± 20% = [4h, 6h]
    persisted = store_db.get_real_engine_runtime_state(acc_id)
    assert persisted["idleChestLastClaimedAt"] == now_box["ms"]
    due_at = int(persisted["idleChestNextDueAt"])
    min_cd = int(round(FIVE_HOUR_BASE_MS * (1.0 - FIVE_HOUR_JITTER_RATIO)))
    max_cd = int(round(FIVE_HOUR_BASE_MS * (1.0 + FIVE_HOUR_JITTER_RATIO)))
    assert min_cd <= (due_at - now_box["ms"]) <= max_cd

    # 冷却期内重新评估 -> WAITING_SCHEDULE(persistent=True)
    harness.ctx.runtime_state = dict(persisted)
    harness.ctx.now_ms = lambda: due_at - 1_000  # type: ignore[method-assign]
    elig_mid = unit.evaluate_eligibility(harness.ctx.to_eligibility_view())
    assert elig_mid.status.value == "waiting_schedule"
    assert elig_mid.wake_at_ms == due_at
    assert elig_mid.persistent_schedule is True

    # 冷却到期后 -> RUNNABLE
    harness.ctx.now_ms = lambda: due_at  # type: ignore[method-assign]
    elig_due = unit.evaluate_eligibility(harness.ctx.to_eligibility_view())
    assert elig_due.status.value == "runnable"


def test_idle_chest_due_resolution_and_quiescent_wakeup_min_and_pause_guard(
    tmp_path: Path,
) -> None:
    """验证 `idleChestNextDueAt` 参与单模块独立循环休眠唤醒 `min(...)` 计算，且暂停/降级/关开关时绝不无效唤醒。"""
    now_ms = 1_781_500_000_000
    due_30m = now_ms + 30 * 60 * 1000
    due_2h = now_ms + 120 * 60 * 1000

    cfg_on = {"battle": {"stage": {"afk": {"enabled": True}}}, "welfare": {"otherRewards": False}}
    cfg_off = {"battle": {"stage": {"afk": {"enabled": False}}}, "welfare": {"otherRewards": False}}

    daily_mod = WelfareDailyModule()
    cand_on = daily_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            runtime_state={"idleChestNextDueAt": due_30m},
            desired_config=cfg_on,
        )
    )
    assert cand_on is not None and cand_on.wake_at_ms == due_30m
    assert (
        daily_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state={"idleChestNextDueAt": due_30m},
                desired_config=cfg_off,
            )
        )
        is None
    )

    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=due_2h, source="factory_shortest"),
            WakeupCandidate(wake_at_ms=due_2h, source="museum_due"),
            cand_on,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == due_30m
    assert winner.source == "idle_chest_due"

    # RealExecutionEngine 独立循环休眠窗口校验（含暂停与降级排除）
    store_db = StateStore(tmp_path / "wake_idle.db")
    sink = EngineSink(store_db)
    engine = RealExecutionEngine(
        sink,
        clock=lambda: now_ms,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            include_rewarded_ad=True,
            include_museum=True,
            include_stage_afk=True,
        ),
        enable_background_loop=False,
    )

    class _StubSafety:
        def __init__(self, degraded: bool = False) -> None:
            self._degraded = degraded
            self.degradation = self

        def is_task_degraded(self, task_id: str) -> bool:
            return self._degraded and task_id == "welfare.daily:idle_chest"

    class _StubScheduler:
        def earliest_any_schedule_wake_ms(self, *, now_ms: int, include_due: bool = False) -> int | None:
            _ = (now_ms, include_due)
            return due_2h

        def earliest_p0_schedule_wake_ms(self, *, now_ms: int) -> int | None:
            _ = now_ms
            return None

    class _StubSession:
        def __init__(self, rt: dict[str, Any], *, degraded: bool = False) -> None:
            self.desired_config = cfg_on
            self.modular_ctx = CycleContext.for_snapshot(
                account_id=1,
                epoch="ep-wake",
                desired_config=cfg_on,
                projection=project_scheduling_config(cfg_on),
                sink=sink,
                now_ms=now_ms,
                runtime_state=rt,
            )
            self.scheduler = _StubScheduler()
            self.safety = _StubSafety(degraded=degraded)

    # 正常情况：idle_chest 更早到期（30m < 2h）-> 唤醒时刻取 min = due_30m
    sess_ok = _StubSession({"idleChestNextDueAt": due_30m})
    _tier, _wmin, _wmax, t_reg, next_wake, _kind = engine._compute_quiescent_cooldown_window(
        sess_ok, now_ms=now_ms  # type: ignore[arg-type]
    )
    assert t_reg == due_30m
    assert next_wake == due_30m

    # 任务暂停（task pause）-> 不参与唤醒，保持 due_2h
    sess_paused = _StubSession(
        {"idleChestNextDueAt": due_30m, "pausedTasks": ["welfare.daily:idle_chest"]}
    )
    _tier, _wmin, _wmax, t_reg_p, next_wake_p, _kind = engine._compute_quiescent_cooldown_window(
        sess_paused, now_ms=now_ms  # type: ignore[arg-type]
    )
    assert t_reg_p == due_2h
    assert next_wake_p == due_2h

    # 任务局部降级 -> 不参与唤醒，保持 due_2h
    sess_deg = _StubSession({"idleChestNextDueAt": due_30m}, degraded=True)
    _tier, _wmin, _wmax, t_reg_d, next_wake_d, _kind = engine._compute_quiescent_cooldown_window(
        sess_deg, now_ms=now_ms  # type: ignore[arg-type]
    )
    assert t_reg_d == due_2h
    assert next_wake_d == due_2h

    # CycleLoopPolicy 精确测试：未放行 idle_chest 时返回 False
    policy_without = CycleLoopPolicy(allowed_module_ids=CORE_ECONOMY_ALLOWED_MODULE_IDS)
    assert policy_without.is_task_allowed("welfare.daily", "welfare.daily:idle_chest") is False


@requires_rewarded_ad_fixtures
@pytest.mark.asyncio
async def test_idle_chest_live_calibration_frame_14_and_16_replay(tmp_path: Path) -> None:
    """实机高清截图 `14_stage_afk_before_claim_over1min` -> `16_stage_afk_exhausted_under1min` 端到端离线回放。"""
    cal_frames = load_rewarded_ad_calibration_frames()
    f_before_real = cal_frames["14_stage_afk_before_claim_over1min"]
    f_after_real = cal_frames["16_stage_afk_exhausted_under1min"]

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_stage = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(55, 65, 78))
    f_congrats = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(130, 155, 175))

    store_db = StateStore(tmp_path / "live_replay.db")
    sink = EngineSink(store_db)
    acc_id = store_db.create_account(
        nickname="实机回放号",
        account_code="afk_live_01",
        channel="微信小游戏",
        server_name="110服",
        server_no="110",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )["id"]

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:idle_chest")
    reg = ModuleRegistry([mod])
    now_ms = 1_781_600_000_000
    cfg = {"battle": {"stage": {"afk": {"enabled": True, "claimAfterHours": 9}}}}
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    harness.ctx.now_ms = lambda: now_ms  # type: ignore[method-assign]

    state: dict[str, Any] = {"screen": "hud", "labels": []}
    screen_map = {
        "hud": f_hud,
        "stage": f_stage,
        "14_stage_afk_before_claim_over1min": f_before_real,
        "congrats": f_congrats,
        "16_stage_afk_exhausted_under1min": f_after_real,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        sc = state["screen"]
        return type(base)(
            frame_bgr=screen_map[sc],
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        state["labels"].append(label)
        if label == "stage6:idle_chest:open_stage":
            state["screen"] = "stage"
        elif label == "stage6:idle_chest:open_modal":
            state["screen"] = "14_stage_afk_before_claim_over1min"
        elif label == "stage6:idle_chest:claim_reward":
            state["screen"] = "congrats"
        elif label.startswith("stage6:idle_chest:dismiss_congrats"):
            state["screen"] = "16_stage_afk_exhausted_under1min"
        elif "stage6:idle_chest:close_modal" in label:
            state["screen"] = "stage"
        elif "stage6:idle_chest:return_base" in label:
            state["screen"] = "hud"

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "idle_chest_modal":
            if frame_id == "14_stage_afk_before_claim_over1min":
                return [OcrLine("挂机奖励 挂机时间:00:10 24(最多9小时) 领取奖励", 0.99)]
            if frame_id == "16_stage_afk_exhausted_under1min":
                return [OcrLine("挂机奖励 挂机时间:00:00:04(最多9小时)", 0.99)]
        if roi_name == "idle_chest_congrats" and frame_id == "congrats":
            return [OcrLine("恭喜获得 点击任意区域关闭", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    report = await harness.executor.run_task_unit(unit, harness.ctx)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.made_progress is True
    assert report.entry_result is not None
    assert "hangup_close_x" in report.entry_result.matched_anchors
    assert any("stage6:idle_chest:close_modal" in lbl for lbl in state["labels"])
    assert any("stage6:idle_chest:return_base" in lbl for lbl in state["labels"])
    assert state["screen"] == "hud"


@pytest.mark.asyncio
async def test_idle_chest_manually_claimed_under_1min_skips_click_and_defers_5h_without_degrading(
    tmp_path: Path,
) -> None:
    """玩家手动收掉导致无可领奖励（挂机时间 < 1 分钟或点击后提示时间不足）时：
    - 挂机时间 < 60s（如 00:00:04 且弹窗仍有「领取奖励」按钮）时不点击领奖、不降级、不改 last_claimed_at，
      直接顺延 5h±20% 持久化冷却；
    - 兜底路径：若计时器未读出，点击后屏幕提示「挂机时间不足1分钟，暂无奖励」，同样安全顺延 5h±20% 且不降级。
    """
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_stage = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(60, 72, 85))
    f_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(50, 56, 68))
    _paste_anchor(f_modal, tpl_store, "hangup_close_x")

    min_cd = int(round(FIVE_HOUR_BASE_MS * (1.0 - FIVE_HOUR_JITTER_RATIO)))
    max_cd = int(round(FIVE_HOUR_BASE_MS * (1.0 + FIVE_HOUR_JITTER_RATIO)))

    for scenario in ("under_1min_timer", "no_reward_toast_fallback"):
        store_db = StateStore(tmp_path / f"manual_{scenario}.db")
        sink = EngineSink(store_db)
        acc_id = store_db.create_account(
            nickname=f"手收测试_{scenario}",
            account_code=f"manual_{scenario}",
            channel="微信小游戏",
            server_name="110服",
            server_no="110",
            sort_order=1,
            default_desired_config={},
            default_card_prefs={"version": 1, "order": [], "hidden": []},
            engine_binding={"engineType": "wechat_vision"},
        )["id"]

        mod = WelfareDailyModule()
        unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:idle_chest")
        reg = ModuleRegistry([mod])
        now_ms = 1_781_700_000_000
        cfg = {"battle": {"stage": {"afk": {"enabled": True, "claimAfterHours": 9}}}}
        harness = build_contract_offline_context(
            frames=[("hud", f_hud)],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            sink=sink,
            account_id=acc_id,
        )
        harness.ctx.now_ms = lambda _ts=now_ms: _ts  # type: ignore[method-assign]

        st: dict[str, Any] = {"screen": "hud", "labels": []}
        fmap = {"hud": f_hud, "stage": f_stage, "modal": f_modal}
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap(
            _st: dict[str, Any] = st,
            _oc: Any = orig_cap,
            _fmap: dict[str, Any] = fmap,
        ) -> Any:
            base = _oc()
            sc = _st["screen"]
            return type(base)(
                frame_bgr=_fmap[sc],
                timestamp_s=base.timestamp_s,
                frame_id=sc,
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _clk(
            x: float,
            y: float,
            *,
            safe_radius_px: float | None = None,
            label: str = "",
            _st: dict[str, Any] = st,
            _ok: Any = orig_click,
        ) -> None:
            _ok(x, y, safe_radius_px=safe_radius_px, label=label)
            _st["labels"].append(label)
            if label == "stage6:idle_chest:open_stage":
                _st["screen"] = "stage"
            elif label == "stage6:idle_chest:open_modal":
                _st["screen"] = "modal"
            elif "stage6:idle_chest:close_modal" in label:
                _st["screen"] = "stage"
            elif "stage6:idle_chest:return_base" in label:
                _st["screen"] = "hud"

        def _ocr(
            _roi: Any,
            frame_id: str | None,
            roi_name: str | None,
            _bb: Any,
            _sc: str = scenario,
        ) -> list[OcrLine]:
            if frame_id == "modal":
                if _sc == "under_1min_timer":
                    if roi_name == "idle_chest_modal":
                        return [OcrLine("挂机奖励 挂机时间:00:00:04(最多9小时) 领取奖励", 0.99)]
                else:
                    if roi_name == "idle_chest_modal":
                        return [OcrLine("挂机奖励 领取奖励", 0.99)]
                    if roi_name == "idle_chest_congrats":
                        return [OcrLine("挂机时间不足1分钟，暂无可领奖励", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        report = await harness.executor.run_task_unit(unit, harness.ctx)
        assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
        assert report.outcome.made_progress is False
        assert harness.safety.degradation.is_task_degraded("welfare.daily:idle_chest") is False
        assert st["screen"] == "hud"

        if scenario == "under_1min_timer":
            assert "stage6:idle_chest:claim_reward" not in st["labels"]
        else:
            assert "stage6:idle_chest:claim_reward" in st["labels"]

        persisted = store_db.get_real_engine_runtime_state(acc_id)
        assert persisted["idleChestLastClaimedAt"] is None
        due_at = int(persisted["idleChestNextDueAt"])
        assert min_cd <= (due_at - now_ms) <= max_cd


@requires_rewarded_ad_fixtures
@pytest.mark.asyncio
async def test_idle_chest_live_calibration_frame_16_manual_empty_replay(tmp_path: Path) -> None:
    """实机高清截图 `16_stage_afk_exhausted_under1min`（00:00:04，模拟手动刚收掉）零误点直接安全退出并顺延 5h±20%。"""
    cal_frames = load_rewarded_ad_calibration_frames()
    f_empty_real = cal_frames["16_stage_afk_exhausted_under1min"]

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_stage = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(55, 65, 78))

    store_db = StateStore(tmp_path / "live_empty.db")
    sink = EngineSink(store_db)
    acc_id = store_db.create_account(
        nickname="实机手收空奖号",
        account_code="afk_live_empty_01",
        channel="微信小游戏",
        server_name="110服",
        server_no="110",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )["id"]

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:idle_chest")
    reg = ModuleRegistry([mod])
    now_ms = 1_781_800_000_000
    cfg = {"battle": {"stage": {"afk": {"enabled": True}}}}
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    harness.ctx.now_ms = lambda: now_ms  # type: ignore[method-assign]

    st: dict[str, Any] = {"screen": "hud", "labels": []}
    smap = {
        "hud": f_hud,
        "stage": f_stage,
        "16_stage_afk_exhausted_under1min": f_empty_real,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        sc = st["screen"]
        return type(base)(
            frame_bgr=smap[sc],
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        st["labels"].append(label)
        if label == "stage6:idle_chest:open_stage":
            st["screen"] = "stage"
        elif label == "stage6:idle_chest:open_modal":
            st["screen"] = "16_stage_afk_exhausted_under1min"
        elif "stage6:idle_chest:close_modal" in label:
            st["screen"] = "stage"
        elif "stage6:idle_chest:return_base" in label:
            st["screen"] = "hud"

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "16_stage_afk_exhausted_under1min" and roi_name in (
            "idle_chest_modal",
            "stage_afk_timer",
        ):
            return [OcrLine("挂机奖励 挂机时间:00:00:04(最多9小时) 领取奖励", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    report = await harness.executor.run_task_unit(unit, harness.ctx)
    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.made_progress is False
    assert report.entry_result is not None
    assert "hangup_close_x" in report.entry_result.matched_anchors
    assert "stage6:idle_chest:claim_reward" not in st["labels"]
    assert any("stage6:idle_chest:close_modal" in lbl for lbl in st["labels"])
    assert any("stage6:idle_chest:return_base" in lbl for lbl in st["labels"])
    assert st["screen"] == "hud"
    persisted = store_db.get_real_engine_runtime_state(acc_id)
    assert persisted["idleChestLastClaimedAt"] is None
    assert persisted["idleChestNextDueAt"] is not None


@requires_rewarded_ad_fixtures
@pytest.mark.asyncio
async def test_idle_chest_live_calibration_frame_15_under1min_2h_bubble_replay(
    tmp_path: Path,
) -> None:
    """实机高清截图 `15_stage_afk_under1min_2h_bubble`（00:00:05 + 紫色 2h 气泡）：不点免费领奖也不误触广告气泡，直接顺延 5h±20%。"""
    cal_frames = load_rewarded_ad_calibration_frames()
    f_bubble_real = cal_frames["15_stage_afk_under1min_2h_bubble"]

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_stage = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(55, 65, 78))

    store_db = StateStore(tmp_path / "live_15_bubble.db")
    sink = EngineSink(store_db)
    acc_id = store_db.create_account(
        nickname="实机15帧气泡号",
        account_code="afk_live_15_01",
        channel="微信小游戏",
        server_name="110服",
        server_no="110",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )["id"]

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:idle_chest")
    reg = ModuleRegistry([mod])
    now_ms = 1_781_850_000_000
    cfg = {"battle": {"stage": {"afk": {"enabled": True}}}}
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    harness.ctx.now_ms = lambda: now_ms  # type: ignore[method-assign]

    st: dict[str, Any] = {"screen": "hud", "labels": []}
    smap = {
        "hud": f_hud,
        "stage": f_stage,
        "15_stage_afk_under1min_2h_bubble": f_bubble_real,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        sc = st["screen"]
        return type(base)(
            frame_bgr=smap[sc],
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        st["labels"].append(label)
        if label == "stage6:idle_chest:open_stage":
            st["screen"] = "stage"
        elif label == "stage6:idle_chest:open_modal":
            st["screen"] = "15_stage_afk_under1min_2h_bubble"
        elif "stage6:idle_chest:close_modal" in label:
            st["screen"] = "stage"
        elif "stage6:idle_chest:return_base" in label:
            st["screen"] = "hud"

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "15_stage_afk_under1min_2h_bubble" and roi_name in (
            "idle_chest_modal",
            "stage_afk_timer",
        ):
            return [OcrLine("挂机奖励 挂机时间:00:00:05(最多9小时) 2小时收益 领取奖励", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    report = await harness.executor.run_task_unit(unit, harness.ctx)
    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.made_progress is False
    assert report.entry_result is not None
    assert "hangup_close_x" in report.entry_result.matched_anchors
    assert "stage6:idle_chest:claim_reward" not in st["labels"]
    assert st["screen"] == "hud"
    persisted = store_db.get_real_engine_runtime_state(acc_id)
    assert persisted["idleChestLastClaimedAt"] is None
    assert persisted["idleChestNextDueAt"] is not None


@pytest.mark.asyncio
async def test_idle_chest_timer_tick_increment_never_triggers_false_positive_claim(
    tmp_path: Path,
) -> None:
    """领奖点击后画面无变化且挂机时间仅自然走表 +1 秒（05:20:00 -> 05:20:01）时，严禁假阳性判定成功或写 5h 冷却。"""
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_stage = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(60, 72, 85))
    f_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(50, 56, 68))
    _paste_anchor(f_modal, tpl_store, "hangup_close_x")

    store_db = StateStore(tmp_path / "timer_tick_fp.db")
    sink = EngineSink(store_db)
    acc_id = store_db.create_account(
        nickname="走秒防误判号",
        account_code="afk_tick_fp",
        channel="微信小游戏",
        server_name="110服",
        server_no="110",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )["id"]

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:idle_chest")
    reg = ModuleRegistry([mod])
    now_ms = 1_781_900_000_000
    cfg = {"battle": {"stage": {"afk": {"enabled": True}}}}
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    harness.ctx.now_ms = lambda: now_ms  # type: ignore[method-assign]

    st: dict[str, Any] = {"screen": "hud", "claimed_clicked": False}
    fmap = {"hud": f_hud, "stage": f_stage, "modal": f_modal}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        sc = st["screen"]
        return type(base)(
            frame_bgr=fmap[sc],
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if label == "stage6:idle_chest:open_stage":
            st["screen"] = "stage"
        elif label == "stage6:idle_chest:open_modal":
            st["screen"] = "modal"
        elif label == "stage6:idle_chest:claim_reward":
            st["claimed_clicked"] = True
        elif "stage6:idle_chest:close_modal" in label:
            st["screen"] = "stage"
        elif "stage6:idle_chest:return_base" in label:
            st["screen"] = "hud"

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "modal" and roi_name == "idle_chest_modal":
            if st["claimed_clicked"]:
                return [OcrLine("挂机奖励 挂机时间:05:20:01(最多9小时) 领取奖励", 0.99)]
            return [OcrLine("挂机奖励 挂机时间:05:20:00(最多9小时) 领取奖励", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    report = await harness.executor.run_task_unit(unit, harness.ctx)
    assert report.outcome.made_progress is False
    persisted = store_db.get_real_engine_runtime_state(acc_id)
    assert persisted["idleChestLastClaimedAt"] is None
    assert persisted["idleChestNextDueAt"] is None
