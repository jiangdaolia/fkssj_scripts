"""基地经济闭环上游五大校准与产供模块（Ticket #50 / #83）公共接缝测试。

按垂直切片验证：
1. `island.basic`：顶栏只读观测、Asia/Shanghai 每日一次固定减时校准与「登录与连接」五子态卡片投影；
2. `island.building`：海湾资源收集器气泡收取、训练营/冶炼厂 5h±20% 冷却经验气泡与「建筑」卡片投影；
3. `island.farm`：一趟农田收割建账、二趟 demand/custom/automatic 三模式贝塞尔补种、冷启动未知云朵保守按 0 计与「农田」卡片投影；
4. `island.factory`：一趟 < / > 动态闭环收货建账、二趟满槽短路、秒产刚性连搓 + 单轮 <=10 空闲秒产节流 + <=5s 自校准 + 挂起缺口留槽防抢料 + 海水/选种/兵工特化排产与「工厂」卡片（零伪造倒计时）；
5. `island.gather`：7 行原料采集至满仓/缺口触发拾荒/钓鱼/潜水自动补采、氧气耗尽退出、返基地 HUD 门禁熔断穿透与「资源」卡片（聚合收集器及外海漂浮物）；
6. 五大模块在 `TaskScheduler` + `RealExecutionEngine` 下端到端联动回放与 9 类付费硬黑名单零命中审计。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.core import (
    BaseGameplayModule,
    CardAssembler,
    CycleContext,
    FACT_HUD_TOP_BAR,
    FactRequirement,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    TaskDescriptor,
    TaskExecutionOutcome,
    TaskRole,
    TaskScheduler,
    TaskState,
)
from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT
from backend.engine.modules.island.gather.materials import get_basic_material_statuses
from backend.engine.pipeline_types import FixedReductionCalibration
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import DegradedBuildingRecord, SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import FunctionTaskUnit

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 22, 12), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _create_account_and_sink(
    tmp_path: Path, *, db_name: str = "island_supply.db"
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name)
    acc = store.create_account(
        nickname="上游产供测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-supply-50",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


class _RequireFreshLedgerProbe(BaseGameplayModule):
    """极简只读探针任务，用于在单模块测试中通过声明式软依赖触发按需 bootstrap。"""

    descriptor = ModuleDescriptor(
        module_id="test.bootstrap_probe",
        capability_id="",
        domain="island",
        target_card="",
        priority=999,
    )

    def __init__(self, *, on_bootstrap_done: Any = None) -> None:
        self._on_bootstrap_done = on_bootstrap_done
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="test.bootstrap_probe:noop",
                    display_name="按需建账探针",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=1,
                    finish_scope=FinishScope.CYCLE,
                    requires_facts=(
                        FactRequirement("island.basic:fixed_reduction", hard=False),
                        FactRequirement("island.building:collector", hard=False),
                        FactRequirement("island.farm:plots", hard=False),
                        FactRequirement(FACT_HUD_TOP_BAR, hard=False),
                    ),
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_noop,
            ),
        )

    async def _exec_noop(self, ctx: CycleContext) -> TaskExecutionOutcome:
        if callable(self._on_bootstrap_done):
            self._on_bootstrap_done(ctx)
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE, made_progress=False
        )


async def _run_flat_guarded_round(
    *,
    registry: ModuleRegistry,
    bundle: Any,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    desired_config: dict[str, Any],
    config_revision: int = 1,
    projection_version: int = 1,
    window_title: str = "",
    completed_cycles: int = 0,
    post_click_settle_s: float = 0.0,
    scheduler: TaskScheduler | None = None,
    use_base_observation: bool = False,
):
    """通过 `SafetyRuntime.run_guarded_cycle` + `TaskScheduler.drain_until_quiescent` 驱动一轮完整平铺调度。"""
    _ = use_base_observation
    projection = project_scheduling_config(desired_config, module_registry=registry)
    ledger = (
        scheduler.ledger
        if scheduler is not None
        else SharedResourceLedger(
            registry=registry,
            projection=projection,
            desired_config=desired_config,
            degradation=safety.degradation,
        )
    )
    sched = scheduler or TaskScheduler(
        registry=registry,
        ledger=ledger,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )

    async def _round_body(_attempt: int):
        now_ms = int(bundle.clock.now_ms())
        ctx = CycleContext.for_snapshot(
            account_id=account_id,
            epoch=safety.epoch,
            desired_config=desired_config,
            projection=projection,
            sink=sink,
            ports=bundle.ports,
            safety=safety,
            now_ms=now_ms,
            config_revision=config_revision,
            projection_version=projection_version,
            window_title=window_title,
            completed_cycles=completed_cycles,
            registered_module_ids=registry.module_ids,
        )
        ctx.post_click_settle_s = post_click_settle_s
        ctx.ledger = ledger
        if scheduler is not None:
            sched.on_wake_tick(now_ms=now_ms, is_regular_wake=True, ctx=ctx)
        else:
            ledger.mark_stale()
        await sched.hydrate(ctx)
        steps = await sched.drain_until_quiescent(ctx)
        return ctx, steps

    outcome = await safety.run_guarded_cycle(_round_body, desired_config=desired_config)
    return outcome, sched, ledger


@pytest.mark.asyncio
async def test_island_basic_top_bar_daily_calibration_and_five_substate_card_projection(
    tmp_path: Path,
) -> None:
    """Slice 1: island.basic 独立完成顶栏读取、Asia/Shanghai 每日一次固定减时校准与「登录与连接」五活跃子态卡片投影。"""
    from backend.engine.modules.island.basic import (
        IslandBasicModule,
        next_hosting_window_open_ms,
    )

    db, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice1_basic.db")
    tpl_store = VisionTemplateStore()

    clean_day1 = _make_clean_hud_frame(tpl_store)
    cmd_appoint = _make_panel_frame(tpl_store, (60, 75, 110))
    coll_info = _make_panel_frame(tpl_store, (75, 65, 115))
    clean_day1_round2 = _make_clean_hud_frame(tpl_store)

    clean_day2 = _make_clean_hud_frame(tpl_store)
    cmd_appoint_day2 = _make_panel_frame(tpl_store, (62, 77, 112))
    coll_info_day2 = _make_panel_frame(tpl_store, (77, 67, 117))

    day1_ms = int(datetime(2025, 12, 13, 23, 55, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    bundle = build_offline_platform_ports(
        frames=[
            # Day 1 Round 1: safety HUD -> basic entry_gate -> cmd -> coll -> withdraw -> exit_gate -> probe(in/out)
            ("d1_hud", clean_day1),
            ("d1_basic_entry", clean_day1),
            ("d1_cmd", cmd_appoint),
            ("d1_coll", coll_info),
            ("d1_basic_after", clean_day1),
            ("d1_basic_exit", clean_day1),
            ("d1_probe_in", clean_day1),
            ("d1_probe_out", clean_day1),
            # Day 1 Round 2: safety HUD (cached daily ledger, 0 calibration clicks) -> probe(in/out)
            ("d1_r2_hud", clean_day1_round2),
            ("d1_r2_probe_in", clean_day1_round2),
            ("d1_r2_probe_out", clean_day1_round2),
            # Day 2 Round 3: safety HUD -> basic entry_gate -> cmd -> coll -> withdraw -> exit_gate -> probe(in/out)
            ("d2_hud", clean_day2),
            ("d2_basic_entry", clean_day2),
            ("d2_cmd", cmd_appoint_day2),
            ("d2_coll", coll_info_day2),
            ("d2_basic_after", clean_day2),
            ("d2_basic_exit", clean_day2),
            ("d2_probe_in", clean_day2),
            ("d2_probe_out", clean_day2),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=day1_ms,
    )

    for fid in ("d1_hud", "d1_basic_entry"):
        bundle.ocr.register(
            fid,
            "top_bar",
            [
                OcrLine("23级", 0.99),
                OcrLine("战力 185.2万", 0.98),
                OcrLine("钻石 16796", 0.99),
                OcrLine("金币 420.5万", 0.99),
            ],
        )
    bundle.ocr.register(
        "d1_cmd",
        "command_center_appoint",
        [OcrLine("生产时间减少 12分钟", 0.98), OcrLine("生产速度 +20%", 0.97)],
    )
    bundle.ocr.register(
        "d1_coll",
        "collection_bonus_info",
        [OcrLine("全工厂生产时间减少 10分钟", 0.99)],
    )
    bundle.ocr.register(
        "d1_r2_hud",
        "top_bar",
        [
            OcrLine("23级", 0.99),
            OcrLine("战力 185.2万", 0.98),
            OcrLine("钻石 16796", 0.99),
            OcrLine("金币 421.0万", 0.99),
        ],
    )
    for fid in ("d2_hud", "d2_basic_entry"):
        bundle.ocr.register(
            fid,
            "top_bar",
            [
                OcrLine("24级", 0.99),
                OcrLine("战力 192.0万", 0.98),
                OcrLine("钻石 16896", 0.99),
                OcrLine("金币 510.0万", 0.99),
            ],
        )
    bundle.ocr.register(
        "d2_cmd",
        "command_center_appoint",
        [OcrLine("生产时间减少 12分钟", 0.98)],
    )
    bundle.ocr.register(
        "d2_coll",
        "collection_bonus_info",
        [OcrLine("全工厂生产时间减少 18分钟", 0.99)],
    )

    registry = ModuleRegistry([IslandBasicModule(), _RequireFreshLedgerProbe()])
    cfg: dict[str, Any] = {"basic": {"hostingTime": "08:00-23:59"}}
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-mod-basic-1",
        sink=sink,
    )
    assembler = CardAssembler(registry)

    # --- Day 1 Round 1: 采样指挥中心委任与藏品固定减时并落盘 ---
    out1, sched1, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
        config_revision=2,
        projection_version=1,
        window_title="WeChat.app · 疯狂水世界",
        completed_cycles=0,
        use_base_observation=True,
    )
    assert out1.status == "completed"
    ctx1, steps1 = out1.result
    tb1 = sched1.fact_store.get_fact(FACT_HUD_TOP_BAR)
    cal1_f = sched1.fact_store.get_fact("island.basic:fixed_reduction")
    assert tb1 is not None and tb1.value is not None
    assert tb1.value.level == 23
    assert tb1.value.power_text == "185.2万"
    assert tb1.value.diamond_text == "16796"
    assert tb1.value.gold_text == "420.5万"
    assert cal1_f is not None and cal1_f.value is not None
    cal1 = cal1_f.value
    assert cal1.day_key == "2025-12-13"
    assert cal1.from_cache is False
    assert cal1.command_center_secs == 720
    assert cal1.collection_secs == 600
    assert cal1.total_fixed_reduction_secs == 1320
    assert {"淡水", "布匹", "粗铁"} <= cal1.predicted_instant_items
    assert "酒精" not in cal1.predicted_instant_items

    cal_events_r1 = [
        st.emitted_event
        for st in steps1
        if st.emitted_event is not None and st.emitted_event.get("module") == "登录与连接"
    ]
    assert len(cal_events_r1) == 1
    assert "-1320s" in str(cal_events_r1[0]["title"])

    ledger_d1 = db.get_real_engine_daily_ledger(account_id, day_key="2025-12-13")
    assert ledger_d1["fixedReductionCalibrated"] is True
    assert ledger_d1["fixedReductionSecs"] == 1320

    clicks_after_r1 = len(bundle.raw_input.clicks)
    assert clicks_after_r1 == 7

    # --- Day 1 Round 2 (23:58 同日): 直接复用台账，零校准点击，不重复发射校准事件 ---
    bundle.clock.advance(180.0)
    out2, sched2, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
        config_revision=2,
        projection_version=1,
        window_title="WeChat.app · 疯狂水世界",
        completed_cycles=1,
        use_base_observation=True,
    )
    assert out2.status == "completed"
    ctx2, steps2 = out2.result
    assert ctx2.daily_ledger["fixedReductionCalibrated"] is True
    assert ctx2.daily_ledger["fixedReductionSecs"] == 1320
    assert "island.basic:calibration" not in ctx2.executed_tasks
    assert sched2.get_task_view("island.basic:calibration", now_ms=bundle.clock.now_ms()).state == TaskState.FINISHED
    assert len(bundle.raw_input.clicks) == clicks_after_r1
    assert not any(
        st.emitted_event is not None and st.emitted_event.get("module") == "登录与连接"
        for st in steps2
    )

    # --- Day 2 Round 3 (00:02 Asia/Shanghai 跨日): 自动重测并刷新 1800s 档案 ---
    bundle.clock.advance(240.0)
    out3, sched3, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
        config_revision=2,
        projection_version=1,
        window_title="WeChat.app · 疯狂水世界",
        completed_cycles=2,
        use_base_observation=True,
    )
    assert out3.status == "completed"
    ctx3, _ = out3.result
    tb3 = sched3.fact_store.get_fact(FACT_HUD_TOP_BAR)
    cal3_f = sched3.fact_store.get_fact("island.basic:fixed_reduction")
    assert tb3 is not None and tb3.value.level == 24
    assert cal3_f is not None and cal3_f.value is not None
    assert cal3_f.value.day_key == "2025-12-14"
    assert cal3_f.value.from_cache is False
    assert cal3_f.value.total_fixed_reduction_secs == 1800
    assert "黏土" in cal3_f.value.predicted_instant_items
    assert len(bundle.raw_input.clicks) > clicks_after_r1

    # --- 验证「登录与连接」卡片覆盖五活跃子态、唤醒窗口、局部降级摘要与 role_card 投影 ---
    safety.degradation.mark_degraded(
        DegradedBuildingRecord(
            building_name="金属厂",
            module_card="工厂",
            reason="位移降级",
            stage="stage1",
            recorded_at_ms=ctx3.now_ms(),
        )
    )
    safety.degradation.mark_module_degraded(
        "activity.seaKing",
        module_card="海商王",
        reason="面板 OCR 超时",
        stage="stage6",
        recorded_at_ms=ctx3.now_ms(),
    )

    expected_status_labels = {
        "running": "巡检运行中",
        "cooling": "轮间冷却中",
        "yielding": "人工退让中",
        "paused": "手动暂停中",
        "resting": "托管休息中",
    }
    ctx3.last_cooldown_tier = "busy"
    ctx3.next_wake_min_at = ctx3.now_ms() + 240_000
    ctx3.next_wake_max_at = ctx3.now_ms() + 480_000

    for substate, expected_label in expected_status_labels.items():
        ctx3.run_status = substate
        cards = assembler.assemble_cards(ctx3)
        assert set(cards.keys()) == {"登录与连接"}
        card = cards["登录与连接"]
        layout = card["layout"]
        assert "metrics" not in layout
        assert layout["headerStats"][0]["value"] == expected_label
        kv_by_label = {item["label"]: item["value"] for item in layout["kvList"]}
        assert "金属厂" in kv_by_label["本会话局部降级建筑"]
        assert "activity.seaKing" in kv_by_label["本会话局部降级建筑"]
        assert "1800s" in kv_by_label["当日固定减时档案"]
        if substate in ("cooling", "resting"):
            assert "忙碌追赶" in kv_by_label["预计下轮唤醒窗口"]
        elif substate == "paused":
            assert "手动暂停" in kv_by_label["预计下轮唤醒窗口"]
        elif substate == "yielding":
            assert "空闲自动恢复" in kv_by_label["预计下轮唤醒窗口"]

    role_card = assembler.build_role_card(ctx3, account_row={"serverName": "S10"})
    assert role_card["level"] == 24
    assert role_card["powerText"] == "192.0万"
    assert role_card["diamondText"] == "16896"
    assert role_card["goldText"] == "510.0万"
    assert role_card["season"] == "S10"
    assert role_card["seasonRemainingText"] == "仅同步已实现模块"

    t_2300 = int(datetime(2026, 12, 13, 23, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    t_next_0800 = int(datetime(2026, 12, 14, 8, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    assert next_hosting_window_open_ms("08:00-22:00", t_2300) == t_next_0800

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_island_building_collector_and_facility_bubbles_5h_cooldown_and_degradation_card(
    tmp_path: Path,
) -> None:
    """Slice 2: island.building 独立完成海湾资源收集器收取、训练营/冶炼厂 5h±20% 冷却气泡与「建筑」卡片及位移降级告警投影。"""
    from backend.engine.modules.island.building import IslandBuildingModule

    db, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice2_building.db")
    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)

    t0_ms = int(datetime(2025, 12, 13, 15, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    collector_available = {"yes": True}

    def _ocr_resolver(_roi_bgr: Any, _frame_id: str, roi_name: str, _roi_bbox: Any) -> list[OcrLine]:
        if roi_name == "resource_collector_bubble":
            if any(c.label == "stage1:claim_resource_collector" for c in bundle.raw_input.clicks):
                return []
            return [OcrLine("可领取", 0.99)] if collector_available["yes"] else []
        if roi_name == "training_smelter_bubble":
            if any(c.label == "stage6:facility_bubbles:claim" for c in bundle.raw_input.clicks):
                return []
            return [OcrLine("可领取 英雄经验", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    cfg: dict[str, Any] = {
        "island": {"building": {"enabled": True, "collect": True}},
    }
    cp2_cards_r1: dict[str, dict[str, Any]] = {}
    probe_bldg = _RequireFreshLedgerProbe()
    registry = ModuleRegistry([IslandBuildingModule(), probe_bldg])
    assembler = CardAssembler(registry)

    def _on_bootstrap(ctx_mid: CycleContext) -> None:
        cp2_cards_r1.update(assembler.assemble_cards(ctx_mid))

    probe_bldg._on_bootstrap_done = _on_bootstrap
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-mod-building-1",
        sink=sink,
    )

    # --- Round 1: bootstrap 收取资源收集器 + P3 收取训练营/冶炼厂气泡并写入 5h±20% 冷却 ---
    out1, sched_bldg, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
    )
    assert out1.status == "completed"
    ctx1, steps1 = out1.result
    col1 = ctx1.get_module_output("island.building:collector")
    assert col1 is not None
    assert col1.attempted is True
    assert col1.claimed is True

    # bootstrap 刚完成时：收集器已收取，训练营气泡尚处于已收取或待巡检（取决于 P3 执行次序）
    assert cp2_cards_r1["建筑"]["layout"]["headerStats"][0]["value"] == "已收取"

    rt1 = db.get_real_engine_runtime_state(account_id)
    bubble_delta = rt1["trainingBubbleNextDueAt"] - rt1["trainingBubbleLastClaimedAt"]
    assert 4 * 3600 * 1000 <= bubble_delta <= 6 * 3600 * 1000

    bldg_ev_descs = " | ".join(
        str(st.emitted_event.get("desc", ""))
        for st in steps1
        if st.emitted_event is not None and st.emitted_event.get("module") == "建筑"
    )
    assert "海湾资源收集器" in bldg_ev_descs
    assert "训练营/冶炼厂" in bldg_ev_descs

    cards_r1 = assembler.assemble_cards(ctx1)
    bldg_card_r1 = cards_r1["建筑"]
    assert "metrics" not in bldg_card_r1["layout"]
    assert bldg_card_r1["layout"]["headerStats"][0]["value"] == "已收取"
    assert bldg_card_r1["layout"]["headerStats"][1]["value"] == "已收取"

    # --- Round 2 (30 分钟后，仍在 5h 冷却内)：收集器无气泡、经验气泡因冷却跳过，且合并其他建筑降级告警 ---
    collector_available["yes"] = False
    bundle.clock.advance(1800.0)
    safety.degradation.mark_degraded(
        DegradedBuildingRecord(
            building_name="玩具厂",
            module_card="工厂",
            reason="标题未识别",
            stage="stage1",
            recorded_at_ms=bundle.ports.clock.now_ms(),
        )
    )
    clicks_before_r2 = len(bundle.raw_input.clicks)

    out2, _, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
        scheduler=sched_bldg,
    )
    assert out2.status == "completed"
    ctx2, steps2 = out2.result
    col2 = ctx2.get_module_output("island.building:collector")
    assert col2 is not None and col2.claimed is False
    assert not any(
        st.emitted_event is not None and st.emitted_event.get("module") == "建筑"
        for st in steps2
    )
    fac_view = sched_bldg.get_task_view(
        "island.building:facility_bubbles", now_ms=bundle.clock.now_ms()
    )
    assert fac_view.state == TaskState.WAITING and fac_view.reason == "waiting_schedule"

    # 仅执行了视口复位点击，零收集器点击、零训练营气泡点击
    r2_labels = [c.label for c in bundle.raw_input.clicks[clicks_before_r2:]]
    assert not any("claim_resource_collector" in lb for lb in r2_labels)
    assert not any("facility_bubbles:claim" in lb for lb in r2_labels)

    cards_r2 = assembler.assemble_cards(ctx2)
    bldg_card_r2 = cards_r2["建筑"]
    assert bldg_card_r2["layout"]["headerStats"][0]["value"] == "无可收气泡"
    assert bldg_card_r2["layout"]["headerStats"][2]["value"] == 1
    assert bldg_card_r2["layout"]["alert"]["type"] == "warning"
    assert "玩具厂" in bldg_card_r2["layout"]["alert"]["message"]

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
@pytest.mark.parametrize("plant_mode", ["demand", "custom", "automatic"])
async def test_island_farm_harvest_three_replant_modes_cold_start_plot_ledger_and_card_tables(
    tmp_path: Path,
    plant_mode: str,
) -> None:
    """Slice 3: island.farm 独立完成一趟收割盘点（单块 5 份、冷启动未知云朵保守按 0 计）、二趟三模式补种落盘及「农田」卡片投影。"""
    from backend.engine.modules.island.farm import IslandFarmModule

    store, sink, account_id = _create_account_and_sink(
        tmp_path, db_name=f"slice3_farm_{plant_mode}.db"
    )
    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    farm_panel = _make_panel_frame(tpl_store, (55, 95, 65))

    # 预置地块台账：0 号小麦（将被收割释放）、1 号土豆（单块 5 份）、2 号冷启动未知云朵（crop="" 保守按 0 计）
    await sink.upsert_farm_plots(
        account_id,
        {
            0: {"plotIndex": 0, "crop": "小麦", "plantedAt": 1_765_590_000_000},
            1: {"plotIndex": 1, "crop": "土豆", "plantedAt": 1_765_598_000_000},
            2: {"plotIndex": 2, "crop": "", "plantedAt": 1_765_599_000_000},
        },
        now_ms=1_765_599_000_000,
    )

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_765_600_000_000,
        repeat_last=True,
    )
    ui_farm: dict[str, Any] = {
        "screen": "hud",
        "mature": 1,
        "empty": 2,
        "seeds": {"小麦": 5, "玉米": 4, "土豆": 3},
    }
    orig_cap_farm = bundle.window.capture_frame

    def _dyn_cap_farm():
        base = orig_cap_farm()
        if ui_farm["screen"] == "farm":
            return type(base)(
                frame_bgr=farm_panel,
                timestamp_s=base.timestamp_s,
                frame_id="farm_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dyn_cap_farm  # type: ignore[method-assign]
    orig_click_farm = bundle.raw_input.click
    orig_md_farm = bundle.ports.input_driver.mouse_down
    orig_mu_farm = bundle.ports.input_driver.mouse_up
    orig_drag_farm = bundle.ports.input_driver.drag

    def _track_click_farm(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click_farm(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_farm" in label or "farm:open" in label:
            ui_farm["screen"] = "farm"
        elif "close_farm" in label or "farm:close" in label:
            ui_farm["screen"] = "hud"

    def _track_md_farm(x: float, y: float) -> None:
        orig_md_farm(x, y)
        if abs(x - 480.0) < 15.0 and abs(y - 1440.0) < 15.0:
            ui_farm["in_sickle"] = True

    def _track_mu_farm(x: float, y: float) -> None:
        orig_mu_farm(x, y)
        if ui_farm.pop("in_sickle", False) and ui_farm["mature"] > 0:
            ui_farm["empty"] += ui_farm["mature"]
            ui_farm["mature"] = 0

    def _track_drag_farm(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        orig_drag_farm(sx, sy, ex, ey, **kwargs)
        if "farm_plant:" in label:
            ui_farm["empty"] = max(0, ui_farm["empty"] - 1)
            crop = label.split("farm_plant:", 1)[1].split(":", 1)[0]
            if crop in ui_farm["seeds"]:
                ui_farm["seeds"][crop] = max(0, ui_farm["seeds"][crop] - 1)

    bundle.raw_input.click = _track_click_farm  # type: ignore[method-assign]
    bundle.ports.input_driver.mouse_down = _track_md_farm  # type: ignore[method-assign]
    bundle.ports.input_driver.mouse_up = _track_mu_farm  # type: ignore[method-assign]
    bundle.ports.input_driver.drag = _track_drag_farm  # type: ignore[method-assign]

    def _farm_ocr_resolver(
        _roi_bgr: Any, _frame_id: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "farm_header":
            return [OcrLine(f"农田 空地:{ui_farm['empty']} 成熟:{ui_farm['mature']}", 0.99)]
        if roi_name == "farm_stock":
            return [
                OcrLine("小麦: 10", 0.99),
                OcrLine("玉米: 0", 0.99),
                OcrLine("土豆: 20", 0.99),
            ]
        if roi_name == "farm_seed_stock":
            return [
                OcrLine(f"{crop}种子: {qty}", 0.99)
                for crop, qty in ui_farm["seeds"].items()
            ]
        return []

    bundle.ocr._resolver = _farm_ocr_resolver

    cp2_in_progress: dict[str, int] = {}

    class _StubTradeDemandModule(BaseGameplayModule):
        """仅在 demand 模式下通过共享账本提交玉米毛需求，驱动四层 DAG 产出 farm_crop_gaps。"""

        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            priority=10,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.cargo:berth_1",
                        display_name="贸易泊位1桩",
                        role=TaskRole.CONSUMER,
                        demand_source="trade",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        requires_facts=(FactRequirement("island.farm:plots", hard=False),),
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_berth,
                ),
            )

        async def _exec_berth(self, ctx: CycleContext) -> TaskExecutionOutcome:
            if ctx.ledger is not None:
                cp2_in_progress.update(ctx.ledger.in_progress)
            if plant_mode == "demand" and ctx.ledger is not None:
                ctx.ledger.set_task_demands("island.cargo:berth_1", {"玉米": 10})
                return TaskExecutionOutcome.waiting_resource(wait_summary="等待农田补种玉米")
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    modules_list: list[Any] = [IslandFarmModule()]
    if plant_mode == "demand":
        modules_list.append(_StubTradeDemandModule())
    else:
        modules_list.append(
            _RequireFreshLedgerProbe(
                on_bootstrap_done=lambda c: cp2_in_progress.update(
                    c.ledger.in_progress if c.ledger is not None else {}
                )
            )
        )
    registry = ModuleRegistry(modules_list)

    cfg: dict[str, Any] = {
        "island": {
            "cargo": plant_mode == "demand",
            "factory": {
                "enabled": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["trade"],
            },
            "farm": {
                "enabled": True,
                "harvest": True,
                "plantingEnabled": True,
                "plantMode": plant_mode,
                "seedFactory": True,
                "demandPriority": ["trade"],
                "cropSettings": [
                    {"itemId": "小麦", "priority": 1, "stock": 10},
                    {"itemId": "玉米", "priority": 2, "stock": 15},
                    {"itemId": "土豆", "priority": 3, "stock": 0},
                ],
            },
        }
    }
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch=f"ep-mod-farm-{plant_mode}",
        sink=sink,
    )
    assembler = CardAssembler(registry)

    outcome, _, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
    )
    assert outcome.status == "completed"
    ctx, steps = outcome.result

    # 验证单块 5 份且冷启动未知云朵（2 号空 crop）保守按 0 计：仅 0 号小麦(5) + 1 号土豆(5) 计入收获后在田产额
    assert cp2_in_progress == {"小麦": 5, "土豆": 5}
    farm_harvest_out = ctx.get_module_output("island.farm:harvest")
    farm_replant_out = ctx.get_module_output("island.farm:replant")
    assert farm_harvest_out is not None
    assert farm_harvest_out.harvested_plots == 1
    assert farm_harvest_out.empty_plots == 2

    # 验证三模式补种（空地 2 + 收割释放 1 = 3 块可种）
    assert farm_replant_out is not None
    assert farm_replant_out.available_empty_plots == 3
    if plant_mode == "demand":
        # 贸易缺 10 玉米 -> 10 / 5 = 2 块地
        assert farm_replant_out.planted_by_crop == {"玉米": 2}
    elif plant_mode == "custom":
        # 小麦已有 10 == stock 10；玉米 stock 15 缺 15 -> 3 块全种玉米
        assert farm_replant_out.planted_by_crop == {"玉米": 3}
    else:
        # automatic 按现货+在田最低优先补种，绝不点 VIP 自动种植按钮
        assert sum(farm_replant_out.planted_by_crop.values()) == 3
        assert farm_replant_out.planted_by_crop.get("玉米", 0) >= 1

    assert any(a.kind == "mouse_down" for a in bundle.raw_input.actions)
    assert any(a.kind == "mouse_move" for a in bundle.raw_input.actions)
    assert any(a.kind == "mouse_up" for a in bundle.raw_input.actions)
    assert bundle.raw_input.is_mouse_pressed is False

    persisted_plots = store.get_real_engine_runtime_state(account_id)["farmPlots"]
    assert "1" in persisted_plots and persisted_plots["1"]["crop"] == "土豆"
    # 0 号最旧地块被收割后已释放并被新种玉米复用
    assert "0" in persisted_plots and persisted_plots["0"]["crop"] == "玉米"

    cards = assembler.assemble_cards(ctx)
    farm_card = cards["农田"]
    assert "metrics" not in farm_card["layout"]
    tables = farm_card["layout"]["tables"]
    assert len(tables) == 1 and tables[0]["id"] == "farm_planted_plots"
    statuses_in_table = {row["status"] for row in tables[0]["rows"]}
    assert "本轮新种" in statuses_in_table
    assert "台账生长中" in statuses_in_table

    farm_ev_descs = " | ".join(
        str(st.emitted_event.get("desc", ""))
        for st in steps
        if st.emitted_event is not None and st.emitted_event.get("module") == "农田"
    )
    assert "农田收割 1 块" in farm_ev_descs
    assert "农田补种" in farm_ev_descs

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_island_factory_pass1_dynamic_ring_degradation_and_full_slot_short_circuit(
    tmp_path: Path,
) -> None:
    """Slice 4a: island.factory 一趟 15 厂动态 < / > 闭环、单厂位移局部降级不中断，以及满 6/6 槽且无秒产缺口时二趟零点击短路。"""
    from backend.engine.modules.island.factory import IslandFactoryModule

    _, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice4a_factory_sc.db")
    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    fac_panel = _make_panel_frame(tpl_store, (64, 72, 92))

    # 15 座已解锁生产建筑（含饰品厂与军工厂->兵工厂归一）+ 1 个位移异常步骤 + 回到起点金属厂闭合
    ring_titles = [
        "金属厂 2级",
        "??未知位移弹窗??",
        "海产厨房 4级",
        "服装作坊 3级",
        "日用品厂 3级",
        "选种厂 2级",
        "海水提取厂 3级",
        "农作物厨房 2级",
        "切鱼厂 4级",
        "家具作坊 2级",
        "材料厂 4级",
        "药品厂 1级",
        "玩具厂 1级",
        "建材厂 2级",
        "饰品厂 1级",
        "军工厂 1级",
        "金属厂 2级",
    ]
    state = {"in_factory": False, "step": 0}

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        if state["in_factory"]:
            return type(base)(
                frame_bgr=fac_panel,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{state['step']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            state["in_factory"] = True
        elif "close_factory_panel" in label:
            state["in_factory"] = False
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            state["step"] += 1

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr: Any, _frame_id: str, roi_name: str, _roi_bbox: Any) -> list[OcrLine]:
        idx = min(state["step"], len(ring_titles) - 1)
        title = ring_titles[idx]
        if roi_name == "factory_title":
            return [OcrLine(title, 0.99)]
        if roi_name == "factory_detail":
            if "军工厂" in title:
                return [OcrLine("耐火砖", 0.99), OcrLine("库存: 6/50", 0.99)]
            return [OcrLine("粗铁", 0.99), OcrLine("库存: 10/50", 0.99)]
        if roi_name == "factory_queue":
            # 全部满 6 槽且无可领取成品 -> 满足阶段 4 二趟满槽短路条件
            return [OcrLine("粗铁 x6", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    cfg: dict[str, Any] = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "keepStock": 40,
            }
        }
    }
    registry = ModuleRegistry([IslandFactoryModule()])
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-mod-fac-sc",
        sink=sink,
    )
    assembler = CardAssembler(registry)

    outcome, sched_sc, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
    )
    assert outcome.status == "completed"
    ctx, _ = outcome.result

    # 15 座生产建筑全部闭合遍历（军工厂归一为兵工厂），未知步骤局部降级不中断
    fac_fact = sched_sc.fact_store.get_fact(FACT_FACTORY_SNAPSHOT)
    assert fac_fact is not None and isinstance(fac_fact.value, dict)
    assert len(fac_fact.value["visited_buildings"]) == 15
    assert "饰品厂" in fac_fact.value["factories"]
    assert "兵工厂" in fac_fact.value["factories"]
    assert fac_fact.value["factories"]["兵工厂"].short_name == "军工厂"
    assert safety.degradation.build_module_alert("工厂") is not None

    # Round 1 单原子工厂闭环完成 15 座建筑巡检（全 6/6 满槽 -> 零排产点击）并写入进度账本
    produce_r1_out = ctx.get_module_output("island.factory:produce") or {}
    assert produce_r1_out.get("pass2_short_circuited") is False
    assert not any(":produce:" in c.label for c in bundle.raw_input.clicks)

    # Round 2（同一波次/5 分钟内再次触发，全厂仍 6/6 满槽且无秒产缺口）-> 第 0 步直接 0 点击短路跳过！
    clicks_before_r2 = len(bundle.raw_input.clicks)
    sched_sc.on_wake_tick(now_ms=bundle.clock.now_ms() + 1_000, is_regular_wake=True, ctx=ctx)
    await sched_sc.drain_until_quiescent(ctx)
    assert len(bundle.raw_input.clicks) == clicks_before_r2

    produce_sc_out = ctx.get_module_output("island.factory:produce") or {}
    assert produce_sc_out.get("pass2_short_circuited") is True

    cards = assembler.assemble_cards(ctx)
    fac_card = cards["工厂"]
    assert "短路跳过" in fac_card["latest"]["title"]
    assert fac_card["layout"]["alert"]["type"] == "warning"
    for fac_item in fac_card["layout"]["overview"]["factories"]:
        for slot in fac_item["slots"]:
            assert slot["endsAt"] is None

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_island_factory_pass2_instant_gap_idle_throttle_10_slot_reserve_special_buildings_and_card(
    tmp_path: Path,
) -> None:
    """Slice 4b: island.factory 二趟优先收货、秒产刚性连搓、单轮<=10件空闲秒产节流、<=5s自校准、挂起缺口留1槽防抢料、选种/兵工/海水双轨排产、详情卡双重准入与「工厂」卡片。"""
    from backend.engine.modules.island.factory import IslandFactoryModule

    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice4b_factory_p2.db")
    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    fac_panel = _make_panel_frame(tpl_store, (64, 72, 92))

    # 6 座代表性生产建筑闭环：材料厂 -> 金属厂 -> 海产厨房 -> 海水提取厂 -> 选种厂 -> 兵工厂 -> 材料厂
    ring = [
        "材料厂 3级",
        "金属厂 1级",
        "海产厨房 3级",
        "海水提取厂 3级",
        "选种厂 2级",
        "兵工厂 2级",
    ]
    state: dict[str, Any] = {
        "in_factory": False,
        "phase": "stage1",
        "step": 0,
        "selected_item": "",
        "claimed_freed_bldgs": set(),
        "instant_ready": False,
    }

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_765_600_000_000,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        if state["in_factory"]:
            return type(base)(
                frame_bgr=fac_panel,
                timestamp_s=base.timestamp_s,
                frame_id=f"{state['phase']}_fac_{state['step']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "task_collect:open_start_factory" in label:
            state["in_factory"] = True
            state["phase"] = "stage1"
            state["step"] = 0
        elif "task_produce:open_start_factory" in label:
            state["in_factory"] = True
            state["phase"] = "stage4"
            state["step"] = 0
        elif "close_factory_panel" in label:
            state["in_factory"] = False
            state["instant_ready"] = False
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            state["step"] += 1
            state["instant_ready"] = False
        elif "select_recipe:" in label:
            state["selected_item"] = label.rsplit(":", 1)[-1]
        elif (
            "claim_finished:" in label
            or "claim_freed:" in label
            or "claim_before_leave:" in label
        ):
            cur_title = ring[state["step"] % len(ring)]
            state["claimed_freed_bldgs"].add((state["phase"], cur_title))
            state["instant_ready"] = False
        elif "stage4:produce:" in label:
            cur_title = ring[state["step"] % len(ring)]
            item_p = label.rsplit(":", 1)[-1]
            if item_p == "布匹":
                state["cloth_stock"] = state.get("cloth_stock", 0) + 1
            if "材料厂" in cur_title or "金属厂" in cur_title:
                state["instant_ready"] = True
        elif "stage4:instant_claim:" in label:
            state["instant_ready"] = False

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr: Any, _frame_id: str, roi_name: str, _roi_bbox: Any) -> list[OcrLine]:
        title = ring[state["step"] % len(ring)]
        if roi_name == "factory_title":
            return [OcrLine(title, 0.99)]
        if roi_name == "factory_claimable":
            # 材料厂在一趟和二趟初访均有待领成品（点击领取后气泡消退）；二趟秒产触发后可瞬领
            if state["instant_ready"]:
                return [OcrLine("可领取", 0.99)]
            if "材料厂" in title and (state["phase"], title) not in state["claimed_freed_bldgs"]:
                return [OcrLine("可领取", 0.99)]
            return []
        if roi_name == "factory_detail":
            if "材料厂" in title:
                return [
                    OcrLine(f"布匹: {state.get('cloth_stock', 0)}", 0.99),
                    OcrLine("长绳: 50", 0.99),
                    OcrLine("粗纸: 0", 0.99),
                    OcrLine("预制板: 50", 0.99),
                ]
            if "金属厂" in title:
                return [OcrLine("粗铁: 0", 0.99)]
            if "海产厨房" in title:
                return [OcrLine("海藻酒: 0", 0.99), OcrLine("烤鱼: 0", 0.99), OcrLine("海藻汁: 0", 0.99)]
            if "海水提取厂" in title:
                return [OcrLine("淡水: 8", 0.99)]
            if "选种厂" in title:
                return [OcrLine("小麦种子: 1", 0.99), OcrLine("玉米种子: 0", 0.99)]
            if "兵工厂" in title:
                return [OcrLine("耐火砖: 0", 0.99)]
        if roi_name == "factory_queue":
            if "海产厨房" in title:
                # 2 槽占用 -> 剩 4 个空槽
                return [OcrLine("烤鱼 x2", 0.99)]
            return []
        if roi_name == "factory_recipe_detail":
            # 详情卡双重准入：粗纸故意返回塑料不足 (塑料 25/30)，验证绝不盲点生产按钮且保留足够塑料供海水厂排产！
            if state["selected_item"] == "粗纸":
                return [OcrLine("库存: 0/50", 0.99), OcrLine("塑料 25/30", 0.99)]
            return []
        if roi_name == "factory_slot1_countdown":
            if "金属厂" in title:
                return [OcrLine("00:00:04", 0.99)]  # <= 5s 动态秒产自校准！
            if "材料厂" in title:
                return [OcrLine("00:00:02", 0.99)]
            return [OcrLine("00:35:00", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    class _StubSeedAndDemandModule(BaseGameplayModule):
        """在消费者槽位注入充足基础原料、预判布匹为秒产，并提交贸易刚性需求：布匹×3、粗铁×2、海藻酒×2（缺酒精阻塞）。"""

        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            priority=10,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.cargo:berth_1",
                        display_name="贸易泊位1桩",
                        role=TaskRole.CONSUMER,
                        demand_source="trade",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        requires_facts=(FactRequirement(FACT_FACTORY_SNAPSHOT, hard=False),),
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_seed,
                ),
            )

        async def _exec_seed(self, ctx: CycleContext) -> TaskExecutionOutcome:
            raw_seed = {
                "碎布": 500,
                "塑料": 500,
                "木材": 500,
                "废金属": 500,
                "玻璃": 100,
                "鱼": 500,
                "海藻": 25,  # 海藻酒 x2 需锁定 12 海藻，剩余 13 < 海藻汁所需 20 -> 防抢料！
                "酒精": 0,   # 酒精为 0 -> 海藻酒 x2 刚性缺口被挂起阻塞！
                "绿洲原种": 100_000,
                "铁钉": 50,
                "红砖": 50,
                "水泥": 50,
            }
            if ctx.fact_store is not None:
                ctx.fact_store.set_fact(
                    "island.basic:fixed_reduction",
                    FixedReductionCalibration(
                        day_key=ctx.day_key,
                        calibrated=True,
                        from_cache=True,
                        command_center_secs=0,
                        collection_secs=0,
                        total_fixed_reduction_secs=0,
                        predicted_instant_items=frozenset({"布匹"}),
                    ),
                    scope=FactScope.DAILY,
                    producer_task_id="island.basic:calibration",
                    observed_at_ms=ctx.now_ms(),
                    day_key=ctx.day_key,
                )
            if ctx.ledger is not None:
                merged_stock = dict(ctx.ledger.stock)
                merged_stock.update(raw_seed)
                ctx.ledger.set_inventory_snapshot(
                    stock=merged_stock,
                    effective_instant_items={"布匹"},
                )
                ctx.ledger.set_task_demands(
                    "island.cargo:berth_1", {"布匹": 3, "粗铁": 2, "海藻酒": 2}
                )
            return TaskExecutionOutcome.waiting_resource(wait_summary="等待工厂补产")

    cfg: dict[str, Any] = {
        "island": {
            "cargo": True,
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["trade"],
                "keepStock": 40,
                "disabledFactories": ["种子厂", "军工厂"],
                "freshWaterStock": 4,
                "seedRestock": True,
                "seedStockMin": 2,
                "seedStock": {"小麦种子": 3, "玉米种子": 0},
                "arsenalStock": {
                    "耐火砖": 2,
                    "高温合金": 0,
                    "炮弹": 0,
                    "压电陶瓷": 0,
                    "碳纤维": 0,
                    "液态金属": 0,
                },
            },
            "farm": {"enabled": False},
        }
    }
    registry = ModuleRegistry([IslandFactoryModule(), _StubSeedAndDemandModule()])
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-mod-fac-p2",
        sink=sink,
    )
    assembler = CardAssembler(registry)

    outcome, _, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
    )
    assert outcome.status == "completed"
    ctx, steps = outcome.result

    produce_p2_out = ctx.get_module_output("island.factory:produce") or {}
    pass2_bldgs = produce_p2_out["buildings"]
    assert produce_p2_out.get("pass2_short_circuited") is False
    # 1) 材料厂（Issue #158 统一闭环）：produce 顺手收货 + 刚性布匹 3 件 + 原地补满常规水位（突破旧 10 件节流），
    #    且粗纸仍因详情卡 OCR 缺料零点击生产！
    mat_res = pass2_bldgs["材料厂"]
    assert mat_res.claimed_freed_storage is True
    assert mat_res.instant_mandatory_crafted == {"布匹": 3}
    assert mat_res.instant_idle_crafted.get("布匹", 0) > 10
    assert produce_p2_out["instant_restocked"].get("布匹", 0) > 10
    assert ctx.ledger is not None and ctx.ledger.stock["布匹"] >= 13
    produce_labels = [c.label for c in bundle.raw_input.clicks if "stage4:produce:" in c.label]
    assert all("粗纸" not in lb for lb in produce_labels)

    # 2) 金属厂：粗铁首槽 4s <= 5s 动态自校准落盘并原地搓齐刚性缺口 2 件
    metal_res = pass2_bldgs["金属厂"]
    assert "粗铁" in metal_res.newly_observed_instant_items
    assert metal_res.instant_mandatory_crafted.get("粗铁", 0) == 2
    ledger = store.get_real_engine_daily_ledger(
        account_id, now_ms=bundle.ports.clock.now_ms()
    )
    assert "粗铁" in ledger["observedInstantItems"]

    # 3) 海产厨房（非空厂且无已知秒产）：绝不取消原队，保持现有 4 空位且绝不抢共享海藻！
    kitchen_res = pass2_bldgs["海产厨房"]
    assert kitchen_res.free_slots_after == 4
    assert kitchen_res.long_idle_queued == {}
    assert ctx.ledger.stock["海藻"] == 25

    # 4) 海水提取厂（常规厂）、选种厂与兵工厂均由统一 produce 闭环完成排产
    sw_res = pass2_bldgs["海水提取厂"]
    assert (
        sw_res.long_idle_queued.get("淡水", 0)
        + sw_res.long_mandatory_queued.get("淡水", 0)
    ) >= 1
    # 遵循 ADR-0024 <= 5 分钟封顶：小麦种子单件 30 分钟 (> 5 分钟) 空厂仅排 1 槽即停
    assert pass2_bldgs["选种厂"].long_idle_queued == {"小麦种子": 1}
    assert set(pass2_bldgs["兵工厂"].long_idle_queued.keys()) <= {"耐火砖"}

    # 5) 「工厂」卡片投影：严禁伪造 endsAt，包含净需求缺口表与当日实测秒产清单表
    cards = assembler.assemble_cards(ctx)
    fac_card = cards["工厂"]
    assert "metrics" not in fac_card["layout"]
    assert fac_card["layout"]["overview"]["kind"] == "factory"
    for fac_obj in fac_card["layout"]["overview"]["factories"]:
        for slot in fac_obj["slots"]:
            assert slot["endsAt"] is None
    table_ids = [t["id"] for t in fac_card["layout"]["tables"]]
    assert table_ids == ["factory_net_gaps", "factory_instant_items", "seed_factory_plan"]

    fac_ev_descs = " | ".join(
        str(st.emitted_event.get("desc", ""))
        for st in steps
        if st.emitted_event is not None and st.emitted_event.get("module") == "工厂"
    )
    assert "原地连搓秒产" in fac_ev_descs and "长耗时入队" in fac_ev_descs

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_island_gather_7_row_watermark_gap_triggers_oxygen_exit_return_hud_breaker_and_resource_card(
    tmp_path: Path,
) -> None:
    """Slice 5: 拾荒/钓鱼/潜水三模块 + 漂浮物协同承担全满仓零点击跳过、采集至满仓/氧气耗尽退出、返基地门禁熔断穿透与「资源」复合卡片。"""
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.island.gather import (
        GATHER_AUTO_GEAR_ROI,
        IslandDivingModule,
        IslandFishingModule,
        IslandSalvageModule,
    )
    from backend.engine.pipeline_types import (
        CollectorSnapshot,
        TopBarObservation,
    )

    def _make_gear_panel(color: tuple[int, int, int], gear_luma: int) -> np.ndarray:
        frame = _make_panel_frame(tpl_store, color)
        gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
        frame[gy1:gy2, gx1:gx2] = (gear_luma, gear_luma, gear_luma)
        return frame

    # --- 场景 A：全 7 类满仓 -> 即使有缺口也零点击跳过，且设置 all_raw_full=True 并短路阶段 6 漂浮物 ---
    _, sink_a, acc_a = _create_account_and_sink(tmp_path, db_name="slice5_gather_full.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)

    bundle_a = build_offline_platform_ports(
        frames=[("hud_gate", f_hud), ("hud_bar", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    for fid in ("hud_gate", "hud_bar"):
        bundle_a.ocr.register(
            fid,
            "basic_materials_bar",
            [
                OcrLine("鱼: 500/500 已满仓", 0.99),
                OcrLine("木材: 500/500 已满仓", 0.99),
                OcrLine("塑料: 500/500 已满仓", 0.99),
                OcrLine("碎布: 500/500 已满仓", 0.99),
                OcrLine("废金属: 500/500 已满仓", 0.99),
                OcrLine("玻璃: 500/500 已满仓", 0.99),
                OcrLine("海藻: 500/500 已满仓", 0.99),
            ],
        )

    class _StubGapAndTopBarModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            priority=10,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.cargo:berth_1",
                        display_name="贸易泊位1桩",
                        role=TaskRole.CONSUMER,
                        demand_source="trade",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_stub,
                ),
            )

        async def _exec_stub(self, ctx: CycleContext) -> TaskExecutionOutcome:
            if ctx.fact_store is not None:
                ctx.fact_store.set_fact(
                    FACT_HUD_TOP_BAR,
                    TopBarObservation(
                        level=25, power_text="210万", gold_text="600万", diamond_text="8800"
                    ),
                    scope=FactScope.WAVE,
                    producer_task_id="test.hud_seed",
                    observed_at_ms=ctx.now_ms(),
                    day_key=ctx.day_key,
                )
            ctx.set_module_output(
                "island.building:collector", CollectorSnapshot(attempted=True, claimed=True)
            )
            if ctx.ledger is not None:
                ctx.ledger.set_task_demands("island.cargo:berth_1", {"烤鱼": 10})  # 派生鱼与木材缺口
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    cfg_a: dict[str, Any] = {
        "gather": {
            "salvage": True,
            "fishing": True,
            "diving": True,
            "floater": True,
            "floaterCollectWhenFull": False,
        },
        "island": {
            "cargo": True,
            "factory": {"enabled": True, "produce": True, "demandProduce": True, "demandPriority": ["trade"]},
        },
    }
    reg_a = ModuleRegistry(
        [
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            IslandDivingModule(exit_settle_s=0.0),
            IslandFloaterModule(),
            _StubGapAndTopBarModule(),
        ]
    )
    safety_a = SafetyRuntime(ports=bundle_a.ports, account_id=acc_a, epoch="ep-s5-a", sink=sink_a)
    out_a, _, _ = await _run_flat_guarded_round(
        registry=reg_a,
        bundle=bundle_a,
        safety=safety_a,
        sink=sink_a,
        account_id=acc_a,
        desired_config=cfg_a,
        post_click_settle_s=0.0,
    )
    assert out_a.status == "completed"
    ctx_a, _ = out_a.result
    statuses_a = get_basic_material_statuses(ctx_a)
    assert bool(statuses_a) and all(st.is_full for st in statuses_a.values())
    assert tuple(ctx_a.get_output("island.gather:_scenes_entered") or ()) == ()
    assert len(bundle_a.raw_input.clicks) == 0
    floater_a = ctx_a.get_module_output("island.floater")
    assert floater_a is not None and floater_a.skipped_reason == "warehouse_full"

    cards_a = CardAssembler(reg_a).assemble_cards(ctx_a)
    res_card_a = cards_a["资源"]
    assert "已跳过" in res_card_a["latest"]["title"]
    header_labels_a = [h["label"] for h in res_card_a["layout"]["headerStats"]]
    assert header_labels_a == ["战力", "金币", "钻石", "收集器", "拾荒", "钓鱼", "潜水", "漂浮物"]
    header_map_a = {h["label"]: h["value"] for h in res_card_a["layout"]["headerStats"]}
    assert header_map_a["战力"] == "210万"
    assert header_map_a["收集器"] == "已收取"
    assert header_map_a["漂浮物"] == "已跳过(warehouse_full)"
    assert len(res_card_a["layout"]["grid"]["items"]) == 7

    # --- 场景 B：未满仓采集至满仓（拾荒/钓鱼）与潜水氧气耗尽安全撤回 ---
    _, sink_b, acc_b = _create_account_and_sink(tmp_path, db_name="slice5_gather_run.db")
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_sub_a = _make_gear_panel((65, 100, 125), 55)
    f_sub_b = _make_gear_panel((65, 100, 125), 210)
    bundle_b = build_offline_platform_ports(
        frames=[
            ("hud_gate", f_hud),
            # 贸易需求桩 entry_gate + exit_gate
            ("stub_in", f_hud),
            ("stub_out", f_hud),
            # 拾荒：entry_gate(复采 7 行水位) + 4 步导航 + 记忆态旋转齿轮 + 1 次轮询达标 + withdraw + exit_gate 复采真实差额
            ("hud_init", f_hud),
            ("salvage_storage", f_modal),
            ("salvage_go_get", f_modal),
            ("salvage_centered", f_hud),
            ("salvage_entry", f_sub_a),
            ("salvage_mad_spin", f_sub_b),
            ("salvage_poll_1", f_sub_a),
            ("salvage_wd_check", f_sub_a),
            ("hud_after_salvage_back", f_hud),
            ("hud_after_salvage_gate", f_hud),
            # 钓鱼：entry_gate + 4 步导航 + 记忆态旋转齿轮 + 1 次轮询满仓 + withdraw + exit_gate 复采真实差额
            ("fish_entry_gate", f_hud),
            ("fish_storage", f_modal),
            ("fish_go_get", f_modal),
            ("fish_centered", f_hud),
            ("fish_entry", f_sub_a),
            ("fish_mad_spin", f_sub_b),
            ("fish_poll_1", f_sub_a),
            ("fish_wd_check", f_sub_a),
            ("hud_after_fish_back", f_hud),
            ("hud_after_fish_gate", f_hud),
            # 潜水：entry_gate + 4 步导航 + 记忆态旋转齿轮 + 氧气归零撤回 + withdraw + exit_gate 复采真实差额
            ("dive_entry_gate", f_hud),
            ("dive_storage", f_modal),
            ("dive_go_get", f_modal),
            ("dive_centered", f_hud),
            ("dive_entry", f_sub_a),
            ("dive_mad_spin", f_sub_b),
            ("dive_o2_zero", f_sub_a),
            ("dive_wd_check", f_sub_a),
            ("hud_after_dive_back", f_hud),
            ("hud_after_dive_gate", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle_b.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 420/500", 0.99),          # 未满仓 -> 触发钓鱼至满仓
            OcrLine("木材: 300/500", 0.99),        # 未满仓 -> 触发拾荒至满仓
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 200/500", 0.99),      # 未满仓 -> 触发潜水至氧气耗尽
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 100/500", 0.99),
        ],
    )
    for fid in ("salvage_storage", "fish_storage", "dive_storage"):
        bundle_b.ocr.register(fid, "resource_storage_title", [OcrLine("资源储量", 0.99)])
    for fid in ("salvage_go_get", "fish_go_get", "dive_go_get"):
        bundle_b.ocr.register(fid, "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle_b.ocr.register("salvage_entry", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    bundle_b.ocr.register(
        "salvage_poll_1",
        "salvage_capsules",
        [OcrLine("200", 0.99, bbox=(270, 355, 340, 385))],
    )
    bundle_b.ocr.register(
        "hud_after_salvage_gate",
        "basic_materials_bar",
        [
            OcrLine("鱼: 420/500", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 200/500", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 100/500", 0.99),
        ],
    )
    bundle_b.ocr.register(
        "fish_entry", "fishing_bottom", [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)]
    )
    bundle_b.ocr.register("fish_poll_1", "fishing_fish_count", [OcrLine("80", 0.99)])
    bundle_b.ocr.register(
        "hud_after_fish_gate",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 200/500", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 100/500", 0.99),
        ],
    )
    bundle_b.ocr.register(
        "dive_entry", "diving_top_anchor", [OcrLine("氧气剩余", 0.99), OcrLine("00:08:00", 0.99)]
    )
    bundle_b.ocr.register(
        "dive_o2_zero", "diving_top_anchor", [OcrLine("氧气剩余 00:00:00", 0.99)]
    )
    bundle_b.ocr.register(
        "hud_after_dive_gate",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 265/500", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 140/500", 0.99),
        ],
    )

    class _StubFishGapModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            priority=10,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.cargo:berth_1",
                        display_name="贸易泊位1桩",
                        role=TaskRole.CONSUMER,
                        demand_source="trade",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_gap,
                ),
            )

        async def _exec_gap(self, ctx: CycleContext) -> TaskExecutionOutcome:
            if ctx.ledger is not None:
                ctx.ledger.set_task_demands("island.cargo:berth_1", {"烤鱼": 20})
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    cfg_b = {
        "gather": {"salvage": True, "fishing": True, "diving": True, "floater": False},
        "island": cfg_a["island"],
    }
    reg_b = ModuleRegistry(
        [
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            IslandDivingModule(exit_settle_s=0.0),
            _StubFishGapModule(),
        ]
    )
    safety_b = SafetyRuntime(ports=bundle_b.ports, account_id=acc_b, epoch="ep-s5-b", sink=sink_b)
    out_b, _, _ = await _run_flat_guarded_round(
        registry=reg_b,
        bundle=bundle_b,
        safety=safety_b,
        sink=sink_b,
        account_id=acc_b,
        desired_config=cfg_b,
        post_click_settle_s=0.0,
    )
    assert out_b.status == "completed"
    ctx_b, steps_b = out_b.result
    assert tuple(ctx_b.get_output("island.gather:_scenes_entered") or ()) == ("拾荒", "钓鱼", "潜水")
    runs_by_scene = {r.scene: r for r in (ctx_b.get_output("island.gather:_scene_runs") or ())}
    assert runs_by_scene["拾荒"].stop_reason == "full"
    assert runs_by_scene["钓鱼"].stop_reason == "full"
    assert runs_by_scene["潜水"].stop_reason == "oxygen_depleted"
    assert ctx_b.ledger is not None
    assert ctx_b.ledger.stock["木材"] == 500
    assert ctx_b.ledger.stock["鱼"] == 500
    assert ctx_b.ledger.stock["废金属"] == 265
    assert ctx_b.ledger.stock["海藻"] == 140

    assert runs_by_scene["拾荒"].gained.get("木材") == 200
    gather_descs = " | ".join(
        str(st.emitted_event.get("desc", ""))
        for st in steps_b
        if st.emitted_event is not None and st.emitted_event.get("module") == "资源"
    )
    assert "拾荒补采结束（满仓撤回）" in gather_descs
    cards_b = CardAssembler(reg_b).assemble_cards(ctx_b)
    assert "木材+200" in cards_b["资源"]["latest"]["desc"]
    bundle_b.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # --- 场景 C：返基地遭遇未知强遮挡导致干净 HUD 门禁失败 -> 穿透触发安全熔断并立即阻断阶段 4-6 ---
    db_c, sink_c, acc_c = _create_account_and_sink(tmp_path, db_name="slice5_gather_brk.db")
    db_c.begin_account_start(acc_c)
    await sink_c.activate_epoch(acc_c, "ep-s5-brk")

    f_unknown_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (30, 30, 35), dtype=np.uint8)
    nav_state_c = {"phase": "hud", "tick": 0}
    stage4_spy = {"called": 0}

    bundle_c = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_cap_c = bundle_c.window.capture_frame

    def _cap_c():
        base = orig_cap_c()
        phase = nav_state_c["phase"]
        if phase == "storage":
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id="storage_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if phase == "go_get":
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id="go_get_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if phase == "salvage":
            nav_state_c["tick"] += 1
            img = f_sub_a if (nav_state_c["tick"] % 2 == 1) else f_sub_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"salvage_{nav_state_c['tick']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if phase == "unknown_after_salvage":
            return type(base)(
                frame_bgr=f_unknown_modal,
                timestamp_s=base.timestamp_s,
                frame_id="unknown_after_salvage",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle_c.window.capture_frame = _cap_c  # type: ignore[method-assign]
    orig_click_c = bundle_c.raw_input.click

    def _click_c(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click_c(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            nav_state_c["phase"] = "storage"
        elif "click_storage_get" in label:
            nav_state_c["phase"] = "go_get"
        elif "click_go_get" in label:
            nav_state_c["phase"] = "hud"
        elif "enter_subscene_right_btn" in label:
            nav_state_c["phase"] = "salvage"
        elif "exit_red_back" in label:
            nav_state_c["phase"] = "unknown_after_salvage"

    bundle_c.raw_input.click = _click_c  # type: ignore[method-assign]

    def _ocr_c(_roi_bgr: Any, _fid: str, roi_name: str, _bbox: Any) -> list[OcrLine]:
        if roi_name == "basic_materials_bar":
            return [OcrLine("碎布: 100/500", 0.99), OcrLine("鱼: 100/500", 0.99)]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if nav_state_c["phase"] == "storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if nav_state_c["phase"] == "go_get" else []
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_center":
            return [OcrLine("返航", 0.99)]
        return []

    bundle_c.ocr._resolver = _ocr_c

    class _SpyProductionModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.factory",
            target_card="工厂",
            priority=10,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.factory:produce",
                        display_name="工厂排产间谍桩",
                        role=TaskRole.PRODUCER,
                        supplies_categories=("crafted",),
                        default_tier=PriorityTier.P3,
                        default_order=50,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_spy,
                ),
            )

        async def _exec_spy(self, _ctx: CycleContext) -> TaskExecutionOutcome:
            stage4_spy["called"] += 1
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _StubSalvageDemandModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            priority=5,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.cargo:berth_1",
                        display_name="贸易泊位1桩",
                        role=TaskRole.CONSUMER,
                        demand_source="trade",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_demand,
                ),
            )

        async def _exec_demand(self, ctx: CycleContext) -> TaskExecutionOutcome:
            if ctx.ledger is not None:
                # 声明碎布刚性缺口，使 island.gather.salvage:collect 继承 P1 先于 P3 间谍排产执行
                ctx.ledger.set_task_demands("island.cargo:berth_1", {"布匹": 10})
            return TaskExecutionOutcome.waiting_resource(wait_summary="等待拾荒补碎布")

    reg_c = ModuleRegistry(
        [
            _StubSalvageDemandModule(),
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            _SpyProductionModule(),
        ]
    )
    cfg_c = {
        "gather": {"salvage": True, "fishing": True, "diving": True, "floater": False},
        "island": cfg_a["island"],
    }
    safety_c = SafetyRuntime(ports=bundle_c.ports, account_id=acc_c, epoch="ep-s5-brk", sink=sink_c)
    out_c, _, _ = await _run_flat_guarded_round(
        registry=reg_c,
        bundle=bundle_c,
        safety=safety_c,
        sink=sink_c,
        account_id=acc_c,
        desired_config=cfg_c,
        post_click_settle_s=0.0,
    )
    assert out_c.status == "circuit_breaker"
    assert stage4_spy["called"] == 0
    assert not any("fishing" in c.label for c in bundle_c.raw_input.clicks)
    bundle_c.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_all_five_upstream_supply_modules_4_checkpoints_blackboard_isolation_and_9_forbidden_zones_audit(
    tmp_path: Path,
) -> None:
    """Slice 6: 五大基地上游模块在 RealExecutionEngine + TaskScheduler 下完整端到端回放、黑板零耦合校验与 9 类付费硬黑名单静态+动态双重审计。"""
    import ast

    from backend.engine.modules.island import (
        _fulfillment_helpers,
        _supply_helpers,
        _vision_helpers,
        basic,
        building,
        factory,
        farm,
        gather,
    )
    from backend.engine.modules.island.basic import IslandBasicModule
    from backend.engine.modules.island.building import IslandBuildingModule
    from backend.engine.modules.island.factory import IslandFactoryModule
    from backend.engine.modules.island.farm import IslandFarmModule
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.island.gather import (
        GATHER_AUTO_GEAR_ROI,
        IslandDivingModule,
        IslandFishingModule,
        IslandSalvageModule,
        diving as gather_diving,
        fishing as gather_fishing,
        materials as gather_materials,
        salvage as gather_salvage,
        subscene as gather_subscene,
    )
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.vision.calibration import check_forbidden_click

    # --- 1. 架构隔离与静态付费硬黑名单全量坐标审计 ---
    assert _supply_helpers.safe_click is _vision_helpers.safe_click
    assert _supply_helpers.click_verified_modal_control is _vision_helpers.click_verified_modal_control
    assert _supply_helpers.dismiss_shortage_modal_if_present is _vision_helpers.dismiss_shortage_modal_if_present
    assert _fulfillment_helpers.click_point is _vision_helpers.safe_click
    assert _fulfillment_helpers.click_verified_modal_control is _vision_helpers.click_verified_modal_control
    assert _fulfillment_helpers.dismiss_shortage_modal_if_present is _vision_helpers.dismiss_shortage_modal_if_present
    module_files = [
        Path(_vision_helpers.__file__),
        Path(_supply_helpers.__file__),
        Path(_fulfillment_helpers.__file__),
        Path(basic.__file__),
        Path(building.__file__),
        Path(farm.__file__),
        Path(factory.__file__),
        Path(gather.__file__),
        Path(gather_materials.__file__),
        Path(gather_subscene.__file__),
        Path(gather_salvage.__file__),
        Path(gather_fishing.__file__),
        Path(gather_diving.__file__),
    ]
    peer_module_names = {
        "backend.engine.modules.island.basic",
        "backend.engine.modules.island.building",
        "backend.engine.modules.island.farm",
        "backend.engine.modules.island.factory",
        "backend.engine.modules.island.gather",
    }
    forbidden_legacy_imports = {
        "backend.engine.stage0_2_pipeline",
        "backend.engine.stage3_6_pipeline",
        "backend.engine.real_projection",
    }
    for py_path in module_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        own_mod = (
            "backend.engine.modules.island.gather"
            if py_path.parent.name == "gather"
            else f"backend.engine.modules.island.{py_path.stem}"
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in forbidden_legacy_imports, (
                    f"{py_path.name} 严禁依赖待清理旧巨石模块 {node.module}"
                )
                assert node.module not in (peer_module_names - {own_mod}), (
                    f"{py_path.name} 严禁直接导入兄弟玩法模块 {node.module}（须仅经 CycleContext 黑板交换状态）"
                )

    # 全部直接点击/拖拽静态坐标必须 100% 零命中 10 类付费硬黑名单
    direct_points: list[tuple[str, tuple[float, float]]] = [
        ("RED_BACK_PT", _supply_helpers.RED_BACK_PT),
        ("SAFE_MODAL_DISMISS_PT", _supply_helpers.SAFE_MODAL_DISMISS_PT),
        ("EQUIP_SHORTCUT_PT", _supply_helpers.EQUIP_SHORTCUT_PT),
        ("COMMAND_CENTER_ENTRY_PT", basic.COMMAND_CENTER_ENTRY_PT),
        ("COMMAND_CENTER_APPOINT_TAB_PT", basic.COMMAND_CENTER_APPOINT_TAB_PT),
        ("COLLECTION_BOTTOM_TAB_PT", basic.COLLECTION_BOTTOM_TAB_PT),
        ("COLLECTION_INFO_BTN_PT", basic.COLLECTION_INFO_BTN_PT),
        ("RESOURCE_COLLECTOR_PT", building.RESOURCE_COLLECTOR_PT),
        ("FACILITY_BUBBLE_FALLBACK_PT", building.FACILITY_BUBBLE_FALLBACK_PT),
        ("FARM_ENTRY_PT", farm.FARM_ENTRY_PT),
        ("FARM_SAFE_DISMISS_PT", farm.FARM_SAFE_DISMISS_PT),
        ("FARM_SICKLE_DRAG_START_PT", farm.FARM_SICKLE_DRAG_START_PT),
        ("FARM_SICKLE_DRAG_END_PT", farm.FARM_SICKLE_DRAG_END_PT),
        *[(f"FARM_SICKLE_Z1[{i}]", pt) for i, pt in enumerate(farm.FARM_SICKLE_Z_PATH_PRIMARY)],
        *[(f"FARM_SICKLE_Z2[{i}]", pt) for i, pt in enumerate(farm.FARM_SICKLE_Z_PATH_SECONDARY)],
        *[(f"FARM_SEED_BAG_PTS[{k}]", pt) for k, pt in farm.FARM_SEED_BAG_PTS.items()],
        *[(f"FARM_PLOT_TARGET_PTS[{i}]", pt) for i, pt in enumerate(farm.FARM_PLOT_TARGET_PTS)],
        ("START_FACTORY_PT", factory.START_FACTORY_PT),
        ("FALLBACK_START_FACTORY_PT", factory.FALLBACK_START_FACTORY_PT),
        ("FACTORY_PREV_ARROW_PT", factory.FACTORY_PREV_ARROW_PT),
        ("FACTORY_PRODUCE_BTN_PT", factory.FACTORY_PRODUCE_BTN_PT),
        ("FACTORY_RECIPE_SCROLL_FROM_PT", factory.FACTORY_RECIPE_SCROLL_FROM_PT),
        ("FACTORY_RECIPE_SCROLL_TO_PT", factory.FACTORY_RECIPE_SCROLL_TO_PT),
        *[
            (f"FACTORY_RECIPE_SLOT[{r},{c}]", (x, y))
            for r, y in enumerate(factory.FACTORY_RECIPE_SLOT_YS)
            for c, x in enumerate(factory.FACTORY_RECIPE_SLOT_XS)
        ],
        ("RESOURCE_STORAGE_OPEN_PT", gather.RESOURCE_STORAGE_OPEN_PT),
        ("GO_GET_FIRST_ROW_PT", gather.GO_GET_FIRST_ROW_PT),
        ("CENTERED_FACILITY_PT", gather.CENTERED_FACILITY_PT),
        ("GATHER_AUTO_TOGGLE_PT", gather.GATHER_AUTO_TOGGLE_PT),
        ("GATHER_SUBSCENE_RED_BACK_PT", gather.GATHER_SUBSCENE_RED_BACK_PT),
        ("GATHER_SETTLEMENT_DISMISS_PT", gather.GATHER_SETTLEMENT_DISMISS_PT),
        *[
            (f"{spec.config_key}.storage_get_pt", spec.storage_get_pt)
            for spec in (gather.SALVAGE_NAV_SPEC, gather.FISHING_NAV_SPEC, gather.DIVING_NAV_SPEC)
        ],
        *[
            (f"{spec.config_key}.facility_action_pt", spec.facility_action_pt)
            for spec in (gather.SALVAGE_NAV_SPEC, gather.FISHING_NAV_SPEC, gather.DIVING_NAV_SPEC)
        ],
    ]
    for pt_name, (px, py) in direct_points:
        hit = check_forbidden_click(px, py)
        assert hit is None, f"直接交互坐标 {pt_name}=({px}, {py}) 非法命中黑名单 {hit}"

    # --- 2. RealExecutionEngine + TaskScheduler 完整端到端回放 ---
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_panel = _make_panel_frame(tpl_store, (64, 74, 96))
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_salvage_a = _make_panel_frame(tpl_store, (68, 92, 118))
    f_salvage_b = f_salvage_a.copy()
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    f_salvage_a[gy1:gy2, gx1:gx2] = (50, 50, 50)
    f_salvage_b[gy1:gy2, gx1:gx2] = (210, 210, 210)

    t0_ms = int(datetime(2025, 12, 13, 14, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    store = StateStore(tmp_path / "slice6_e2e.db", clock=bundle.ports.clock.now_ms)
    acc_row = store.create_account(
        nickname="上游产供端到端号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-supply-e2e",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    sink = EngineSink(store)
    account_id = int(acc_row["id"])

    ui_state: dict[str, Any] = {
        "panel": "hud",
        "salvage_tick": 0,
        "salvage_done": False,
        "farm_mature": 1,
        "farm_empty": 1,
        "wheat_seeds": 4,
        "fac_claimed": False,
    }
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        panel = ui_state["panel"]
        if panel in ("gather_storage", "gather_go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=panel,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if panel == "gather_salvage":
            ui_state["salvage_tick"] += 1
            img = f_salvage_a if (ui_state["salvage_tick"] % 2 == 1) else f_salvage_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"salvage_{ui_state['salvage_tick']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if panel != "hud":
            return type(base)(
                frame_bgr=f_panel,
                timestamp_s=base.timestamp_s,
                frame_id=f"panel_{panel}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            ui_state["panel"] = "gather_storage"
        elif "click_storage_get" in label:
            ui_state["panel"] = "gather_go_get"
        elif "click_go_get" in label:
            ui_state["panel"] = "hud"
        elif "enter_subscene_right_btn" in label:
            ui_state["panel"] = "gather_salvage"
        elif "exit_red_back" in label:
            ui_state["panel"] = "hud"
            ui_state["salvage_done"] = True
        elif any(
            k in label
            for k in (
                "open_command_center",
                "open_collection_tab",
                "open_farm",
                "farm:open",
                "open_start_factory",
            )
        ):
            ui_state["panel"] = label
        elif any(
            k in label
            for k in (
                "close_command_center",
                "close_collection_tab",
                "close_farm",
                "farm:close",
                "close_factory_panel",
            )
        ):
            ui_state["panel"] = "hud"
        elif (
            "claim_finished:" in label
            or "claim_freed:" in label
            or "instant_claim:" in label
            or "claim_before_leave:" in label
        ):
            ui_state["fac_claimed"] = True
        elif "stage4:produce:" in label:
            ui_state["fac_claimed"] = False

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]
    orig_md_s6 = bundle.ports.input_driver.mouse_down
    orig_mu_s6 = bundle.ports.input_driver.mouse_up
    orig_drag_s6 = bundle.ports.input_driver.drag

    def _track_md_s6(x: float, y: float) -> None:
        orig_md_s6(x, y)
        if abs(x - 480.0) < 15.0 and abs(y - 1440.0) < 15.0:
            ui_state["in_sickle"] = True

    def _track_mu_s6(x: float, y: float) -> None:
        orig_mu_s6(x, y)
        if ui_state.pop("in_sickle", False) and ui_state["farm_mature"] > 0:
            ui_state["farm_empty"] += ui_state["farm_mature"]
            ui_state["farm_mature"] = 0

    def _track_drag_s6(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        orig_drag_s6(sx, sy, ex, ey, **kwargs)
        if "farm_plant:" in label:
            ui_state["farm_empty"] = max(0, ui_state["farm_empty"] - 1)
            ui_state["wheat_seeds"] = max(0, ui_state["wheat_seeds"] - 1)

    bundle.ports.input_driver.mouse_down = _track_md_s6  # type: ignore[method-assign]
    bundle.ports.input_driver.mouse_up = _track_mu_s6  # type: ignore[method-assign]
    bundle.ports.input_driver.drag = _track_drag_s6  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr: Any, _fid: str, roi_name: str, _bbox: Any) -> list[OcrLine]:
        if roi_name == "top_bar":
            return [
                OcrLine("LV.24", 0.99),
                OcrLine("战力: 185万", 0.99),
                OcrLine("钻石: 3200", 0.99),
                OcrLine("金币: 500万", 0.99),
            ]
        if roi_name == "command_center_appoint":
            return [OcrLine("生产时间减少 10分钟", 0.99)]
        if roi_name == "collection_bonus_info":
            return [OcrLine("全工厂生产时间减少 10分钟", 0.99)]  # 合计 1200s -> 布匹(300s) 命中秒产
        if roi_name == "farm_header":
            return [OcrLine(f"成熟: {ui_state['farm_mature']} 空地: {ui_state['farm_empty']}", 0.99)]
        if roi_name == "farm_stock":
            return [OcrLine("小麦: 5", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine(f"小麦种子: {ui_state['wheat_seeds']}", 0.99)]
        if roi_name == "factory_title":
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_claimable":
            return [] if ui_state["fac_claimed"] else [OcrLine("可领取", 0.99)]
        if roi_name == "factory_detail":
            return [
                OcrLine("布匹: 0", 0.99),
                OcrLine("长绳: 50", 0.99),
                OcrLine("粗纸: 50", 0.99),
                OcrLine("预制板: 50", 0.99),
            ]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:00:02", 0.99)]
        if roi_name == "resource_collector_bubble":
            if any(c.label == "stage1:claim_resource_collector" for c in bundle.raw_input.clicks):
                return []
            return [OcrLine("可领取", 0.99)]
        if roi_name == "basic_materials_bar":
            cloth_owned = 500 if ui_state["salvage_done"] else 200
            return [
                OcrLine("鱼: 500/500 已满仓", 0.99),
                OcrLine("木材: 500/500 已满仓", 0.99),
                OcrLine("塑料: 500/500 已满仓", 0.99),
                OcrLine(
                    f"碎布: {cloth_owned}/500{' 已满仓' if cloth_owned >= 500 else ''}",
                    0.99,
                ),
                OcrLine("废金属: 500/500 已满仓", 0.99),
                OcrLine("玻璃: 500/500 已满仓", 0.99),
                OcrLine("海藻: 500/500 已满仓", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if ui_state["panel"] == "gather_storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if ui_state["panel"] == "gather_go_get" else []
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_capsules":
            if ui_state["salvage_tick"] >= 3:
                return [OcrLine("300", 0.99, bbox=(610, 355, 680, 385))]
            return []
        if roi_name == "training_smelter_bubble":
            if any(c.label == "stage6:facility_bubbles:claim" for c in bundle.raw_input.clicks):
                return []
            return [OcrLine("可领取 英雄经验", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    class _StubTradeDemandModule(BaseGameplayModule):
        """轻量消费桩模块，验证与上游产供模块纯经共享账本与 CycleContext 黑板解耦协作。"""

        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            priority=10,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.cargo:berth_1",
                        display_name="贸易泊位1桩",
                        role=TaskRole.CONSUMER,
                        demand_source="trade",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        requires_facts=(
                            FactRequirement(FACT_FACTORY_SNAPSHOT, hard=True),
                            FactRequirement("island.farm:plots", hard=False),
                            FactRequirement("island.basic:fixed_reduction", hard=False),
                            FactRequirement("island.building:collector", hard=False),
                        ),
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_trade,
                ),
            )

        async def _exec_trade(self, ctx: CycleContext) -> TaskExecutionOutcome:
            if ctx.ledger is not None:
                ctx.ledger.set_task_demands("island.cargo:berth_1", {"布匹": 2})
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    registry = ModuleRegistry(
        [
            IslandBasicModule(),
            IslandBuildingModule(),
            IslandFarmModule(),
            IslandFactoryModule(),
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            IslandDivingModule(exit_settle_s=0.0),
            IslandFloaterModule(),
            _StubTradeDemandModule(),
        ]
    )

    desired_cfg: dict[str, Any] = {
        "basic": {"hostingTime": "00:00-24:00"},
        "gather": {
            "salvage": True,
            "fishing": False,
            "diving": False,
            "floater": False,
        },
        "island": {
            "cargo": True,
            "building": {"enabled": True, "collect": True},
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["trade"],
                "keepStock": 4,
                "disabledFactories": ["种子厂", "军工厂"],
            },
            "farm": {
                "enabled": True,
                "harvest": True,
                "plantingEnabled": True,
                "plantMode": "custom",
                "seedFactory": True,
                "cropSettings": [{"itemId": "小麦", "priority": 1, "stock": 15}],
            },
        },
    }
    store.save_account_desired_config(account_id, desired_cfg)

    pushed_snapshots: list[dict[str, Any]] = []
    orig_push = sink.push_snapshot

    async def _spy_push_snapshot(aid: int, **kwargs: Any) -> int:
        pushed_snapshots.append(
            {
                "run_status": kwargs.get("run_status"),
                "role_card": copy_dict(kwargs.get("role_card")),
                "modules": copy_dict(kwargs.get("modules")),
            }
        )
        return await orig_push(aid, **kwargs)

    def copy_dict(obj: Any) -> Any:
        import copy

        return copy.deepcopy(obj)

    sink.push_snapshot = _spy_push_snapshot  # type: ignore[method-assign]

    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            quiescent_cooldown_min_s=300.0,
            quiescent_cooldown_max_s=600.0,
            post_click_settle_s=0.0,
            startup_delay_s=0.0,
        ),
    )

    store.begin_account_start(account_id)
    await engine.start(account_id, desired_cfg, 1)
    store.complete_account_start_sync(account_id)

    # 初始快照（5 张产供卡片全部就绪，零 unimplemented 卡片，零 layout.metrics）
    assert len(pushed_snapshots) == 1
    cp1 = pushed_snapshots[0]
    expected_5_supply_cards = {"登录与连接", "资源", "建筑", "工厂", "农田"}
    assert expected_5_supply_cards <= set(cp1["modules"].keys())
    assert "世界" not in cp1["modules"]
    assert "联盟" not in cp1["modules"]
    assert cp1["modules"]["工厂"]["latest"]["title"] == "内部排产投影已加载"
    assert cp1["modules"]["建筑"]["layout"]["headerStats"][0]["value"] == "待巡检"

    # 执行完整扁平调度波次直至静止并切入 5–10m 轮间冷却
    step_res = await engine.step_duty_cycle(account_id)
    assert step_res == "cycled"
    assert len(pushed_snapshots) >= 3

    cp_final = pushed_snapshots[-1]

    # 验证终态快照：顶栏已同步、固定减时 -1200s、收集器与训练营气泡已收取、拾荒满仓、农田收割补种、工厂排产完成、切入 cooling
    assert cp_final["role_card"]["level"] == 24
    assert cp_final["role_card"]["powerText"] == "185万"
    assert cp_final["role_card"]["diamondText"] == "3200"
    assert cp_final["role_card"]["goldText"] == "500万"
    assert cp_final["run_status"] == "cooling"
    assert cp_final["modules"]["登录与连接"]["layout"]["headerStats"][0]["value"] == "轮间冷却中"
    assert cp_final["modules"]["登录与连接"]["layout"]["headerStats"][2]["value"] == "1 轮"
    assert cp_final["modules"]["登录与连接"]["layout"]["headerStats"][3]["value"] == "-1200s"
    assert cp_final["modules"]["建筑"]["layout"]["headerStats"][0]["value"] == "已收取"
    assert cp_final["modules"]["建筑"]["layout"]["headerStats"][1]["value"] == "已收取"
    assert cp_final["modules"]["农田"]["layout"]["headerStats"][1]["value"] == "1 块"
    assert cp_final["modules"]["农田"]["layout"]["headerStats"][2]["value"] == "2 块"
    assert "拾荒" in cp_final["modules"]["资源"]["latest"]["title"]
    assert "碎布+" in cp_final["modules"]["资源"]["latest"]["desc"]
    assert "工厂排产完成" in cp_final["modules"]["工厂"]["latest"]["title"]
    for fac_entry in cp_final["modules"]["工厂"]["layout"]["overview"]["factories"]:
        for slot in fac_entry["slots"]:
            assert slot["endsAt"] is None

    for snap in pushed_snapshots:
        for cname, cpayload in snap["modules"].items():
            assert "metrics" not in cpayload["layout"], f"{cname} 严禁残留废弃 layout.metrics"

    # 验证扁平任务事件流覆盖全部 5 张产供卡片归属模块
    evt_hist = store.query_evt_history(account_id, limit=50)
    assert evt_hist is not None
    ev_modules = {str(ev.get("module") or "") for ev in evt_hist["events"]}
    assert {"登录与连接", "资源", "建筑", "工厂", "农田"} <= ev_modules

    await engine.stop(account_id)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_island_farm_empty_panel_degradation_and_gather_disabled_switch_skip(
    tmp_path: Path,
) -> None:
    """补充验证：农田面板空识别仅当前会话局部降级并挂卡片 alert 而不熔断；采集子场景开关关闭时严格跳过不切场。"""
    from backend.engine.modules.island.farm import IslandFarmModule
    from backend.engine.modules.island.gather import (
        IslandDivingModule,
        IslandFishingModule,
        IslandSalvageModule,
    )

    _, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice_edge_deg.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_empty_farm = _make_panel_frame(tpl_store, (45, 55, 45))

    bundle = build_offline_platform_ports(
        frames=[("hud_gate", f_hud), ("empty_farm", f_empty_farm), ("hud_bar", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud_bar",
        "basic_materials_bar",
        [
            OcrLine("木材: 100/500", 0.99),  # 未满仓但 salvage=False -> 关闭不切场
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )

    cfg: dict[str, Any] = {
        "gather": {"salvage": False, "fishing": True, "diving": True},
        "island": {
            "farm": {"enabled": True, "harvest": True, "plantingEnabled": True, "plantMode": "custom"},
        },
    }
    registry = ModuleRegistry(
        [
            IslandFarmModule(),
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            IslandDivingModule(exit_settle_s=0.0),
        ]
    )
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-mod-edge-1",
        sink=sink,
    )

    outcome, sched_edge, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
    )
    assert outcome.status == "completed"
    ctx, _ = outcome.result
    assert safety.run_status != "error"
    farm_harvest_edge = ctx.get_module_output("island.farm:harvest")
    assert farm_harvest_edge is not None and farm_harvest_edge.degraded is True
    # ADR-0014 硬前置契约：农田空面板降级后未产出 island.farm:plots 事实，farm:replant 被调度器硬前置阻塞而不盲目进场
    assert ctx.get_module_output("island.farm:replant") is None
    replant_view = sched_edge.get_task_view("island.farm:replant", now_ms=bundle.clock.now_ms())
    assert replant_view.state is TaskState.WAITING
    assert replant_view.reason == "waiting_resource"
    assert replant_view.unmet_reasons.get("island.farm:plots") == "fact_provider_degraded"
    assert tuple(ctx.get_output("island.gather:_scenes_entered") or ()) == ()
    assert not any(
        t["taskId"] == "island.gather.salvage:collect"
        for t in sched_edge.build_scheduler_snapshot(now_ms=bundle.clock.now_ms())["tasks"]
    )
    by_scene = {r.scene: r for r in (ctx.get_output("island.gather:_scene_runs") or ())}
    assert by_scene["钓鱼"].skipped_reason == "warehouse_full"
    assert by_scene["潜水"].skipped_reason == "warehouse_full"

    cards = CardAssembler(registry).assemble_cards(ctx)
    assert cards["农田"]["layout"]["alert"]["type"] == "warning"
    assert "农田" in cards["农田"]["layout"]["alert"]["message"]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
