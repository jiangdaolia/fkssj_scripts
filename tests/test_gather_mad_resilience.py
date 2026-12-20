"""Issue #187 (ADR-0026) TDD 测试：主动补采 MAD 防反关停、已验证自动持久化与连败 3 次降级门控。"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from backend.engine.protocol import EngineSink
from backend.store.database import StateStore


def _create_account(store: StateStore, nickname: str = "采集测试号", code: str = "gather_187") -> int:
    acc = store.create_account(
        nickname=nickname,
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code=code,
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return int(acc["id"])


# ---------------------------------------------------------------------------
# Slice 1: SQLite verified_auto_gather_scenes_json 增量迁移与读写规范化
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_runtime_state_migrates_idempotently_and_persists_verified_auto_gather_scenes(
    tmp_path: Path,
) -> None:
    """旧库缺少 verified_auto_gather_scenes_json 时须幂等增量迁移不丢数据，读写排序去重且跨其他列更新保留。"""
    db_path = tmp_path / "legacy_runtime_state_187.db"

    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA foreign_keys = ON;
        CREATE TABLE game_accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nickname TEXT NOT NULL,
            account_code TEXT NOT NULL DEFAULT '',
            channel TEXT NOT NULL,
            server_name TEXT NOT NULL DEFAULT '',
            server_no TEXT NOT NULL DEFAULT '',
            sort_order INTEGER NOT NULL DEFAULT 0,
            is_started INTEGER NOT NULL DEFAULT 0,
            engine_binding_json TEXT NOT NULL,
            event_card_prefs_json TEXT NOT NULL,
            desired_config_json TEXT NOT NULL,
            config_revision INTEGER NOT NULL DEFAULT 1,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE real_engine_runtime_state (
            account_id INTEGER PRIMARY KEY REFERENCES game_accounts(id) ON DELETE CASCADE,
            idle_chest_last_claimed_at INTEGER,
            idle_chest_next_due_at INTEGER,
            training_bubble_last_claimed_at INTEGER,
            training_bubble_next_due_at INTEGER,
            floater_last_scanned_at INTEGER,
            floater_next_due_at INTEGER,
            last_cooldown_tier TEXT NOT NULL DEFAULT '',
            next_wake_min_at INTEGER,
            next_wake_max_at INTEGER,
            next_wake_at INTEGER,
            farm_plots_json TEXT NOT NULL DEFAULT '{}',
            cooldowns_json TEXT NOT NULL DEFAULT '{}',
            paused_tasks_json TEXT NOT NULL DEFAULT '[]',
            updated_at INTEGER NOT NULL
        );
        INSERT INTO game_accounts (
            id, nickname, account_code, channel, server_name, server_no,
            engine_binding_json, event_card_prefs_json, desired_config_json,
            created_at, updated_at
        ) VALUES (
            9, '旧运行态角色', 'legacy_rt_09', 'wechat', 'S1', '9',
            '{"engineType": "wechat_vision"}', '{"version": 1, "order": [], "hidden": []}', '{}',
            1700000000000, 1700000000000
        );
        INSERT INTO real_engine_runtime_state (
            account_id, last_cooldown_tier, farm_plots_json, cooldowns_json,
            paused_tasks_json, updated_at
        ) VALUES (
            9, 'normal', '{"1": {"plotIndex": 1, "crop": "小麦"}}',
            '{"island.museum:explore_next_due_at": 1700003600000}',
            '["island.farm"]', 1700000001000
        );
        """
    )
    conn.commit()
    conn.close()

    # 首次打开完成增量迁移，第二次打开保持完全幂等
    store1 = StateStore(db_path)
    store2 = StateStore(db_path)

    migrated = store2.get_real_engine_runtime_state(9)
    assert migrated["exists"] is True
    assert migrated["lastCooldownTier"] == "normal"
    assert migrated["farmPlots"]["1"]["crop"] == "小麦"
    assert migrated["pausedTasks"] == ["island.farm"]
    assert migrated["verifiedAutoGatherScenes"] == []

    # 不存在行的新角色默认值同样为空列表
    aid_new = _create_account(store2, "新角色", "new_acc_187")
    assert store2.get_real_engine_runtime_state(aid_new)["verifiedAutoGatherScenes"] == []

    # 写入乱序、重复与空白项 -> 规范化为排序去重列表
    sink = EngineSink(store2)
    updated = await sink.update_runtime_state(
        9,
        verified_auto_gather_scenes=["salvage", "  ", "diving", "salvage", "fishing"],
    )
    assert updated["verifiedAutoGatherScenes"] == ["diving", "fishing", "salvage"]

    # 增量追加不丢失既有项；更新 cooldowns 与其他字段不覆盖 verifiedAutoGatherScenes
    await sink.update_runtime_state(
        aid_new,
        add_verified_auto_gather_scenes=["salvage", "salvage"],
    )
    await sink.update_runtime_state(
        aid_new,
        add_verified_auto_gather_scenes=["diving"],
    )
    await sink.update_module_cooldowns(
        aid_new,
        "island.museum",
        {"explore_next_due_at": 1_700_009_000_000},
    )
    await sink.update_runtime_state(aid_new, last_cooldown_tier="active")

    # 重新打开数据库验证持久化完整性
    reopened = StateStore(db_path)
    state_9 = reopened.get_real_engine_runtime_state(9)
    state_new = reopened.get_real_engine_runtime_state(aid_new)
    assert state_9["verifiedAutoGatherScenes"] == ["diving", "fishing", "salvage"]
    assert state_new["verifiedAutoGatherScenes"] == ["diving", "salvage"]
    assert state_new["lastCooldownTier"] == "active"
    assert reopened.get_module_cooldowns(aid_new, "island.museum") == {
        "explore_next_due_at": 1_700_009_000_000
    }
    _ = store1


# ---------------------------------------------------------------------------
# Slice 2: 进场 0.4s 稳定等待与双窗口 MAD 确认（防反关停）
# ---------------------------------------------------------------------------


def _make_gear_frame(gear_value: int, *, bg_color: tuple[int, int, int] = (72, 95, 118)) -> Any:
    import numpy as np

    from backend.engine.modules.island.gather.subscene import GATHER_AUTO_GEAR_ROI
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    frame[gy1:gy2, gx1:gx2] = int(gear_value)
    return frame


def test_ensure_subscene_auto_enabled_double_window_confirms_spinning_without_clicking() -> None:
    """窗口 1 瞬时静止但窗口 2 齿轮转动时，双窗口确认须判为已开启且零点击防反关停；双窗口均静止才点击 1 次。"""
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.modules.island.gather.subscene import (
        GATHER_AUTO_TOGGLE_PT,
        SALVAGE_NAV_SPEC,
        ensure_subscene_auto_enabled,
    )
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    f_50 = _make_gear_frame(50)
    f_120 = _make_gear_frame(120)

    # 场景 A：窗口 1 瞬时静止 (50 -> 50)，窗口 2 转动 (50 -> 120) -> 严禁点击自动按钮！
    bundle_a = build_offline_platform_ports(
        frames=[
            ("entry", f_50),
            ("win1_static", f_50),
            ("win2_spin", f_120),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    ctx_a = TaskExecutionContext.standalone(ports=bundle_a.ports)
    entry_a = bundle_a.window.capture_frame()
    outcome_a = ensure_subscene_auto_enabled(
        ctx_a,
        SALVAGE_NAV_SPEC,
        entry_frame=entry_a,
        confirm_double_window=True,
    )
    assert outcome_a.enabled is True
    assert outcome_a.clicked is False
    assert len(bundle_a.raw_input.clicks) == 0

    # 场景 B：双窗口均静止 (50 -> 50 -> 50)，点击 1 次后转动 (50 -> 120) -> 精确点击 1 次开启
    bundle_b = build_offline_platform_ports(
        frames=[
            ("entry", f_50),
            ("win1_static", f_50),
            ("win2_static", f_50),
            ("recheck_1", f_50),
            ("recheck_2", f_120),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    ctx_b = TaskExecutionContext.standalone(ports=bundle_b.ports)
    entry_b = bundle_b.window.capture_frame()
    outcome_b = ensure_subscene_auto_enabled(
        ctx_b,
        SALVAGE_NAV_SPEC,
        entry_frame=entry_b,
        confirm_double_window=True,
    )
    assert outcome_b.enabled is True
    assert outcome_b.clicked is True
    auto_clicks = [
        c for c in bundle_b.raw_input.clicks
        if (round(c.x, 1), round(c.y, 1)) == GATHER_AUTO_TOGGLE_PT
    ]
    assert len(auto_clicks) == 1


@pytest.mark.asyncio
async def test_live_clock_entry_stabilize_waits_0_4s_and_recaptures_before_mad() -> None:
    """实机活跃时钟下进入 ensure_subscene_auto_enabled 前须稳定等待 0.4s 并重截首帧；虚拟时钟保持 0.0s 零额外帧。"""
    from dataclasses import replace

    from backend.engine.core.context import ExecutionTuningConfig, TaskExecutionContext
    from backend.engine.core.contracts import EntryVerificationResult
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import (
        DEFAULT_GATHER_ENTRY_STABILIZE_S,
        GATHER_AUTO_TOGGLE_PT,
        GatherPollDecision,
        GatherSubsceneCallbacks,
        SALVAGE_NAV_SPEC,
        ActiveGatherTaskUnit,
    )
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import VirtualClock, build_offline_platform_ports

    assert DEFAULT_GATHER_ENTRY_STABILIZE_S == pytest.approx(0.4)

    tpl_store = VisionTemplateStore()
    f_50 = _make_gear_frame(50)
    f_120 = _make_gear_frame(120)

    class _FakeLiveClock(VirtualClock):
        """继承 VirtualClock 仅将 is_virtual 置为 False，零真实耗时验证实机分支。"""

        is_virtual = False

    live_clock = _FakeLiveClock()
    bundle = build_offline_platform_ports(
        frames=[
            ("entry_transition_stale", f_50),  # 进场过场帧
            ("stabilized_first", f_50),        # 0.4s 稳定后重截首帧
            ("mad_win1_second", f_120),        # +0.25s 齿轮转动 -> MAD=70 >= 3.0，零点击
            ("poll_full", f_120),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    live_ports = replace(bundle.ports, clock=live_clock)
    ctx = TaskExecutionContext.standalone(
        ports=live_ports,
        tuning=ExecutionTuningConfig(
            post_click_settle_s=0.0,
            gather_poll_interval_s=0.0,
            gather_max_dwell_s=60.0,
        ),
    )

    mod = IslandSalvageModule(exit_settle_s=0.0)
    cb = GatherSubsceneCallbacks(
        verify_entry=lambda _c, _f: True,
        poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=True, stop_reason="full"),
    )
    unit = ActiveGatherTaskUnit(
        descriptor=mod.tasks[0],
        nav_spec=SALVAGE_NAV_SPEC,
        callbacks_factory=lambda _c: cb,
        exit_settle_s=0.0,
    )
    stale_entry = bundle.window.capture_frame()
    unit._run_state = {
        "entered": True,
        "entry_frame": stale_entry,
        "before_owned": {"木材": 100},
        "callbacks": cb,
        "auto_enabled": False,
        "stop_reason": "",
        "polls_executed": 0,
    }

    t0 = live_clock.monotonic()
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult.ok(target_name="拾荒", meta={"alreadyFull": False}),
    )
    elapsed = live_clock.monotonic() - t0
    assert draft.status.value == "completed"
    assert unit._run_state["auto_enabled"] is True
    # 0.4s 进场稳定等待 + 0.25s 首窗 MAD = 0.65s
    assert elapsed == pytest.approx(0.65, abs=0.02)
    assert all(
        (round(c.x, 1), round(c.y, 1)) != GATHER_AUTO_TOGGLE_PT
        for c in bundle.raw_input.clicks
    )


# ---------------------------------------------------------------------------
# Slice 3: 拾荒补齐 post_retry_full_check（点击自动复测静止但满仓时正常退出不降级）
# ---------------------------------------------------------------------------


def _paste_anchor(frame: Any, store: Any, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: Any) -> Any:
    import numpy as np

    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_subscene_gear_frame(store: Any, *, gear_value: int) -> Any:
    frame = _make_gear_frame(gear_value)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


@pytest.mark.asyncio
async def test_salvage_post_retry_full_check_exits_cleanly_without_degradation(
    tmp_path: Path,
) -> None:
    """拾荒进场首帧未满仓、点击自动复测仍 MAD < 3.0 但复测帧出现中部「返航」满仓时，须正常满仓撤回且不降级。"""
    from backend.engine.core import (
        CycleContext,
        ModuleRegistry,
        SharedResourceLedger,
        TaskScheduler,
    )
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.pipeline_types import GatherSceneRun
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store = StateStore(tmp_path / "salvage_post_retry_full.db")
    account_id = _create_account(store, "拾荒满仓测试号", "salvage_full_187")
    sink = EngineSink(store)
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_gear_frame(50, bg_color=(52, 48, 72))
    f_static = _make_subscene_gear_frame(tpl_store, gear_value=50)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck_1", f_static),
            ("recheck_2_full", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3790/3800", 0.99),
            OcrLine("木材: 3790/3800", 0.99),
            OcrLine("碎布: 3790/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )
    bundle.ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle.ocr.register("entry_1", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    # 进场首帧未满仓，复测帧命中中部「返航」满仓信号
    bundle.ocr.register("recheck_2_full", "salvage_center", [OcrLine("全部满仓 返航", 0.99)])
    bundle.ocr.register(
        "hud_back",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )

    mod = IslandSalvageModule(exit_settle_s=0.0)
    reg = ModuleRegistry([mod])
    cfg: dict[str, Any] = {"gather": {"salvage": True}}
    proj = project_scheduling_config(cfg, module_registry=reg)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s-full-187", sink=sink)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg, degradation=safety.degradation)
    sched = TaskScheduler(registry=reg, ledger=ledger)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        registered_module_ids=frozenset(reg.module_ids),
    )
    ctx.ledger = ledger
    await ctx.hydrate_persisted_state()
    await sched.hydrate(ctx)
    await sched.drain_until_quiescent(ctx)

    assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is False
    run = ctx.get_module_output("island.gather.salvage")
    assert isinstance(run, GatherSceneRun)
    assert run.entered is True
    assert run.stop_reason == "full"
    assert run.polls_executed == 0


# ---------------------------------------------------------------------------
# Slice 4: 已验证自动持久化 + 防反关停补点 + 连败 3 次降级门控 + RealExecutionEngine 端到端
# ---------------------------------------------------------------------------


def _register_salvage_nav_and_hud_ocr(
    ocr: Any,
    *,
    hud_frame_id: str,
    wood_before: int = 100,
    wood_after: int = 100,
    hud_back_id: str = "hud_back",
) -> None:
    from backend.vision.ports import OcrLine

    ocr.register(
        hud_frame_id,
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine(f"木材: {wood_before}/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )
    ocr.register("storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    ocr.register("go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    ocr.register("entry_1", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    ocr.register(
        hud_back_id,
        "basic_materials_bar",
        [
            OcrLine("鱼: 3800/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine(f"木材: {wood_after}/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3800/3800", 0.99),
            OcrLine("玻璃: 3800/3800", 0.99),
            OcrLine("海藻: 3800/3800", 0.99),
        ],
    )


async def _run_single_salvage_cycle(
    *,
    ctx: Any,
    module: Any,
    safety: Any,
) -> list[Any]:
    from backend.engine.core import ModuleRegistry, SharedResourceLedger, TaskScheduler

    reg = ModuleRegistry([module])
    cfg = dict(ctx.desired_config)
    proj = ctx.projection
    ledger = SharedResourceLedger(
        registry=reg,
        projection=proj,
        desired_config=cfg,
        degradation=safety.degradation,
    )
    ctx.ledger = ledger
    sched = TaskScheduler(registry=reg, ledger=ledger)
    await sched.hydrate(ctx)
    return await sched.drain_until_quiescent(ctx)


@pytest.mark.asyncio
async def test_verified_auto_persists_on_success_and_recovers_via_reclick(
    tmp_path: Path,
) -> None:
    """首次确认自动运转须落盘 verifiedAutoGatherScenes；后续单次点击仍静止时补点 1 次恢复采集或命中满仓均不降级。"""
    from backend.engine.core import CycleContext, ModuleRegistry
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import GATHER_AUTO_TOGGLE_PT
    from backend.engine.pipeline_types import GatherSceneRun
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store = StateStore(tmp_path / "verified_reclick.db")
    account_id = _create_account(store, "已验证补点测试号", "verified_reclick_187")
    sink = EngineSink(store)
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_gear_frame(50, bg_color=(52, 48, 72))
    f_static = _make_subscene_gear_frame(tpl_store, gear_value=50)
    f_spin = _make_subscene_gear_frame(tpl_store, gear_value=120)

    mod = IslandSalvageModule(exit_settle_s=0.0)
    cfg: dict[str, Any] = {"gather": {"salvage": True}}
    proj = project_scheduling_config(cfg, module_registry=ModuleRegistry([mod]))

    # --- 第 1 轮：首次确认自动运转 -> 持久化写入 verifiedAutoGatherScenes=["salvage"] ---
    b1 = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2_spin", f_spin),
            ("poll_1_full", f_spin),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _register_salvage_nav_and_hud_ocr(b1.ocr, hud_frame_id="hud_init", wood_before=100, wood_after=350)
    b1.ocr.register("poll_1_full", "salvage_center", [OcrLine("全部满仓 返航", 0.99)])

    s1 = SafetyRuntime(ports=b1.ports, account_id=account_id, epoch="ep-v1", sink=sink)
    ctx1 = CycleContext(
        account_id=account_id,
        epoch=s1.epoch,
        day_key=format_shanghai_day(b1.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=b1.ports,
        safety=s1,
        post_click_settle_s=0.0,
        gather_poll_interval_s=10.0,
        registered_module_ids=frozenset({"island.gather.salvage"}),
    )
    await ctx1.hydrate_persisted_state()
    await _run_single_salvage_cycle(ctx=ctx1, module=mod, safety=s1)

    assert store.get_real_engine_runtime_state(account_id)["verifiedAutoGatherScenes"] == ["salvage"]
    assert ctx1.runtime_state["verifiedAutoGatherScenes"] == ["salvage"]

    # --- 第 2 轮：已验证自动账号第 1 次点击仍静止 -> 安全补点 1 次后复测 MAD >= 3.0 恢复正常采集 ---
    b2 = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2_static", f_static),      # mad1 = 0
            ("recheck1_a", f_static),
            ("recheck1_b", f_static),          # mad2 = 0 (点击 1 次后仍静止，且未满仓)
            ("recovery_a", f_static),
            ("recovery_b_spin", f_spin),       # mad3 = 70 >= 3.0 (补点 1 次后恢复运转！)
            ("poll_1_full", f_spin),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _register_salvage_nav_and_hud_ocr(b2.ocr, hud_frame_id="hud_init", wood_before=350, wood_after=600)
    b2.ocr.register("poll_1_full", "salvage_center", [OcrLine("全部满仓 返航", 0.99)])

    s2 = SafetyRuntime(ports=b2.ports, account_id=account_id, epoch="ep-v2", sink=sink)
    ctx2 = CycleContext(
        account_id=account_id,
        epoch=s2.epoch,
        day_key=format_shanghai_day(b2.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=b2.ports,
        safety=s2,
        post_click_settle_s=0.0,
        gather_poll_interval_s=10.0,
        registered_module_ids=frozenset({"island.gather.salvage"}),
    )
    await ctx2.hydrate_persisted_state()
    await _run_single_salvage_cycle(ctx=ctx2, module=mod, safety=s2)

    assert s2.degradation.is_task_degraded("island.gather.salvage:collect") is False
    auto_clicks_2 = [
        c for c in b2.raw_input.clicks if (round(c.x, 1), round(c.y, 1)) == GATHER_AUTO_TOGGLE_PT
    ]
    assert len(auto_clicks_2) == 2
    run2 = ctx2.get_module_output("island.gather.salvage")
    assert isinstance(run2, GatherSceneRun)
    assert run2.auto_enabled is True
    assert run2.stop_reason == "full"
    assert run2.gained == {"木材": 250}

    # --- 第 3 轮：已验证自动补点 1 次后复测仍静止，但复跑 post_retry_full_check 命中满仓 -> 正常退出不降级 ---
    b3 = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2_static", f_static),
            ("recheck1_a", f_static),
            ("recheck1_b", f_static),
            ("recovery_a", f_static),
            ("recovery_b_full", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _register_salvage_nav_and_hud_ocr(b3.ocr, hud_frame_id="hud_init", wood_before=3790, wood_after=3800)
    b3.ocr.register("recovery_b_full", "salvage_center", [OcrLine("全部满仓 返航", 0.99)])

    s3 = SafetyRuntime(ports=b3.ports, account_id=account_id, epoch="ep-v3", sink=sink)
    ctx3 = CycleContext(
        account_id=account_id,
        epoch=s3.epoch,
        day_key=format_shanghai_day(b3.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=b3.ports,
        safety=s3,
        post_click_settle_s=0.0,
        gather_poll_interval_s=10.0,
        registered_module_ids=frozenset({"island.gather.salvage"}),
    )
    await ctx3.hydrate_persisted_state()
    await _run_single_salvage_cycle(ctx=ctx3, module=mod, safety=s3)

    assert s3.degradation.is_task_degraded("island.gather.salvage:collect") is False
    run3 = ctx3.get_module_output("island.gather.salvage")
    assert isinstance(run3, GatherSceneRun)
    assert run3.stop_reason == "full"


@pytest.mark.asyncio
async def test_verified_auto_transient_retry_reset_on_success_and_degrade_on_third_failure(
    tmp_path: Path,
) -> None:
    """已验证自动场景连败 1/3、2/3 不降级并记 warning 撤回重试；中间成功清零连败；连败达 3/3 正式升级局部降级。"""
    from backend.engine.core import CycleContext, ModuleRegistry
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import (
        GATHER_AUTO_TOGGLE_PT,
        GATHER_SUBSCENE_RED_BACK_PT,
    )
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store = StateStore(tmp_path / "verified_retry_gate.db")
    account_id = _create_account(store, "连败门控测试号", "retry_gate_187")
    sink = EngineSink(store)
    await sink.update_runtime_state(account_id, verified_auto_gather_scenes=["salvage"])

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_gear_frame(50, bg_color=(52, 48, 72))
    f_static = _make_subscene_gear_frame(tpl_store, gear_value=50)
    f_spin = _make_subscene_gear_frame(tpl_store, gear_value=120)

    mod = IslandSalvageModule(exit_settle_s=0.0)
    cfg: dict[str, Any] = {"gather": {"salvage": True}}
    proj = project_scheduling_config(cfg, module_registry=ModuleRegistry([mod]))

    def _make_fail_bundle() -> Any:
        b = build_offline_platform_ports(
            frames=[
                ("hud_init", f_hud),
                ("storage", f_blank),
                ("go_get", f_blank),
                ("centered", f_hud),
                ("entry_1", f_static),
                ("entry_2", f_static),
                ("recheck1_a", f_static),
                ("recheck1_b", f_static),
                ("recovery_a", f_static),
                ("recovery_b", f_static),
                ("wd_pre", f_static),
                ("wd_cur", f_static),
                ("hud_back", f_hud),
            ],
            template_store=tpl_store,
            jitter_scale=0.0,
            repeat_last=True,
        )
        _register_salvage_nav_and_hud_ocr(b.ocr, hud_frame_id="hud_init", wood_before=100, wood_after=100)
        return b

    def _make_success_bundle() -> Any:
        b = build_offline_platform_ports(
            frames=[
                ("hud_init", f_hud),
                ("storage", f_blank),
                ("go_get", f_blank),
                ("centered", f_hud),
                ("entry_1", f_static),
                ("entry_2_spin", f_spin),
                ("poll_1_full", f_spin),
                ("hud_back", f_hud),
            ],
            template_store=tpl_store,
            jitter_scale=0.0,
            repeat_last=True,
        )
        _register_salvage_nav_and_hud_ocr(b.ocr, hud_frame_id="hud_init", wood_before=100, wood_after=300)
        b.ocr.register("poll_1_full", "salvage_center", [OcrLine("全部满仓 返航", 0.99)])
        return b

    b_init = _make_fail_bundle()
    safety = SafetyRuntime(ports=b_init.ports, account_id=account_id, epoch="ep-retry-gate", sink=sink)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(b_init.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=b_init.ports,
        safety=safety,
        post_click_settle_s=0.0,
        gather_poll_interval_s=10.0,
        registered_module_ids=frozenset({"island.gather.salvage"}),
    )
    await ctx.hydrate_persisted_state()

    def _swap_ports(bundle_obj: Any) -> None:
        ctx.ports = bundle_obj.ports
        safety._ports = bundle_obj.ports  # type: ignore[attr-defined]
        safety.hud_gate._ports = bundle_obj.ports  # type: ignore[attr-defined]
        ctx.fact_store = None

    # 1) 失败 1/3 -> 补点 2 次 + 安全撤回 + warning 事件 + 不降级
    steps_1 = await _run_single_salvage_cycle(ctx=ctx, module=mod, safety=safety)
    assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is False
    assert len([c for c in b_init.raw_input.clicks if (round(c.x, 1), round(c.y, 1)) == GATHER_AUTO_TOGGLE_PT]) == 2
    assert any((round(c.x, 1), round(c.y, 1)) == GATHER_SUBSCENE_RED_BACK_PT for c in b_init.raw_input.clicks)
    assert steps_1[-1].emitted_event is not None
    assert steps_1[-1].emitted_event["status"] == "warning"
    assert "1/3" in steps_1[-1].emitted_event["desc"]

    # 2) 失败 2/3 -> 仍不降级 + warning 事件含 2/3
    b_fail2 = _make_fail_bundle()
    _swap_ports(b_fail2)
    steps_2 = await _run_single_salvage_cycle(ctx=ctx, module=mod, safety=safety)
    assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is False
    assert steps_2[-1].emitted_event is not None
    assert steps_2[-1].emitted_event["status"] == "warning"
    assert "2/3" in steps_2[-1].emitted_event["desc"]

    # 3) 中间成功 1 轮 -> 连败计数清零！
    b_ok = _make_success_bundle()
    _swap_ports(b_ok)
    await _run_single_salvage_cycle(ctx=ctx, module=mod, safety=safety)
    assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is False

    # 4) 清零后再连败 1/3、2/3 均不降级，第 3 次（3/3）正式升级任务降级！
    for expected_idx in (1, 2):
        b_next = _make_fail_bundle()
        _swap_ports(b_next)
        steps_n = await _run_single_salvage_cycle(ctx=ctx, module=mod, safety=safety)
        assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is False
        assert steps_n[-1].emitted_event is not None
        assert steps_n[-1].emitted_event["status"] == "warning"
        assert f"{expected_idx}/3" in steps_n[-1].emitted_event["desc"]

    b_fail3 = _make_fail_bundle()
    _swap_ports(b_fail3)
    await _run_single_salvage_cycle(ctx=ctx, module=mod, safety=safety)
    assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is True


@pytest.mark.asyncio
async def test_unverified_auto_degrades_immediately_on_first_recheck_failure_without_reclick(
    tmp_path: Path,
) -> None:
    """从未验证过内置自动的场景：点击 1 次复测仍静止且未满仓时严禁补点，首次即返回 degraded 局部降级。"""
    from backend.engine.core import CycleContext, ModuleRegistry
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import GATHER_AUTO_TOGGLE_PT
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store = StateStore(tmp_path / "unverified_immediate_degrade.db")
    account_id = _create_account(store, "未解锁自动测试号", "unverified_187")
    sink = EngineSink(store)
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_gear_frame(50, bg_color=(52, 48, 72))
    f_static = _make_subscene_gear_frame(tpl_store, gear_value=50)

    b = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck_1", f_static),
            ("recheck_2", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _register_salvage_nav_and_hud_ocr(b.ocr, hud_frame_id="hud_init", wood_before=100, wood_after=100)

    mod = IslandSalvageModule(exit_settle_s=0.0)
    cfg: dict[str, Any] = {"gather": {"salvage": True}}
    proj = project_scheduling_config(cfg, module_registry=ModuleRegistry([mod]))
    safety = SafetyRuntime(ports=b.ports, account_id=account_id, epoch="ep-unverified", sink=sink)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(b.clock.now_ms()),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=b.ports,
        safety=safety,
        post_click_settle_s=0.0,
        registered_module_ids=frozenset({"island.gather.salvage"}),
    )
    await ctx.hydrate_persisted_state()
    await _run_single_salvage_cycle(ctx=ctx, module=mod, safety=safety)

    assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is True
    assert store.get_real_engine_runtime_state(account_id)["verifiedAutoGatherScenes"] == []
    auto_clicks = [
        c for c in b.raw_input.clicks if (round(c.x, 1), round(c.y, 1)) == GATHER_AUTO_TOGGLE_PT
    ]
    assert len(auto_clicks) == 1


@pytest.mark.asyncio
async def test_real_engine_persists_verified_auto_across_restart_and_clears_failures_on_clear_degradation(
    tmp_path: Path,
) -> None:
    """RealExecutionEngine 跨重启自动加载 verifiedAutoGatherScenes，告警入库 evt_history，手工解除降级清零连败计数。"""
    from backend.engine.core import ModuleRegistry
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.modules.island.gather.subscene import (
        GATHER_AUTO_CONSECUTIVE_FAILURES_KEY,
    )
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    clock_ref: list[Any] = [None]
    store = StateStore(
        tmp_path / "real_engine_verified_auto.db",
        clock=lambda: int(clock_ref[0].now_ms()) if clock_ref[0] is not None else 1_700_000_000_000,
    )
    account_id = _create_account(store, "引擎端到端角色", "re_187")
    sink = EngineSink(store)
    tpl_store = VisionTemplateStore()

    f_hud = _make_clean_hud_frame(tpl_store)
    f_blank = _make_gear_frame(50, bg_color=(52, 48, 72))
    f_static = _make_subscene_gear_frame(tpl_store, gear_value=50)
    f_spin = _make_subscene_gear_frame(tpl_store, gear_value=120)

    cfg: dict[str, Any] = {"gather": {"salvage": True}}

    # 会话 1：成功开启自动 -> 落盘 verifiedAutoGatherScenes=["salvage"]
    b1 = build_offline_platform_ports(
        frames=[
            ("hud_outer_gate", f_hud),
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2_spin", f_spin),
            ("poll_1_full", f_spin),
            ("wd_pre", f_spin),
            ("wd_cur", f_spin),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    clock_ref[0] = b1.clock
    _register_salvage_nav_and_hud_ocr(b1.ocr, hud_frame_id="hud_outer_gate", wood_before=100, wood_after=300)
    _register_salvage_nav_and_hud_ocr(b1.ocr, hud_frame_id="hud_init", wood_before=100, wood_after=300)
    b1.ocr.register("poll_1_full", "salvage_center", [OcrLine("全部满仓 返航", 0.99)])

    eng1 = RealExecutionEngine(
        sink=sink,
        module_registry=ModuleRegistry([IslandSalvageModule(exit_settle_s=0.0)]),
        platform_ports=b1.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            post_click_settle_s=0.0,
            gather_poll_interval_s=10.0,
        ),
    )
    await eng1.start(account_id, desired_config=cfg, config_revision=1)
    try:
        assert await eng1.step_duty_cycle(account_id) == "cycled"
    finally:
        await eng1.stop(account_id)

    assert store.get_real_engine_runtime_state(account_id)["verifiedAutoGatherScenes"] == ["salvage"]

    # 会话 2：重启引擎自动加载持久化 verifiedAutoGatherScenes；连败 1/3 不降级并写入 warning 事件
    b2 = build_offline_platform_ports(
        frames=[
            ("hud_outer_gate", f_hud),
            ("hud_init", f_hud),
            ("storage", f_blank),
            ("go_get", f_blank),
            ("centered", f_hud),
            ("entry_1", f_static),
            ("entry_2", f_static),
            ("recheck1_a", f_static),
            ("recheck1_b", f_static),
            ("recovery_a", f_static),
            ("recovery_b", f_static),
            ("wd_pre", f_static),
            ("wd_cur", f_static),
            ("hud_back", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    clock_ref[0] = b2.clock
    _register_salvage_nav_and_hud_ocr(b2.ocr, hud_frame_id="hud_outer_gate", wood_before=100, wood_after=100)
    _register_salvage_nav_and_hud_ocr(b2.ocr, hud_frame_id="hud_init", wood_before=100, wood_after=100)

    eng2 = RealExecutionEngine(
        sink=sink,
        module_registry=ModuleRegistry([IslandSalvageModule(exit_settle_s=0.0)]),
        platform_ports=b2.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            post_click_settle_s=0.0,
            gather_poll_interval_s=10.0,
        ),
    )
    await eng2.start(account_id, desired_config=cfg, config_revision=1)
    try:
        assert await eng2.step_duty_cycle(account_id) == "cycled"
        safety2 = eng2.get_safety_runtime(account_id)
        assert safety2 is not None
        assert safety2.degradation.is_task_degraded("island.gather.salvage:collect") is False

        hist = store.query_evt_history(account_id, limit=20)
        assert hist is not None
        warn_items = [e for e in hist["events"] if e["status"] == "warning" and "1/3" in e["desc"]]
        assert len(warn_items) >= 1

        # 模拟手工解除降级后，该子场景内存连败计数也须归零
        sess2 = eng2._sessions[account_id]
        assert sess2.modular_ctx is not None
        assert sess2.modular_ctx.get_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY).get("salvage") == 1
        safety2.degradation.mark_task_degraded("island.gather.salvage:collect", reason="模拟3次失败降级")
        res_clear = await eng2.clear_task_degradation(account_id, "island.gather.salvage:collect")
        assert res_clear["cleared"] is True
        assert sess2.modular_ctx.get_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY).get("salvage", 0) == 0
    finally:
        await eng2.stop(account_id)
