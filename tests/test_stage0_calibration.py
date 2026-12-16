"""公共接缝测试（Ticket #36 Slice 1）：阶段 0 干净 HUD 门禁、顶栏读取与 Asia/Shanghai 跨日固定减时校准。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "stage0.db")
    acc = store.create_account(
        nickname="真实测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-01",
        sort_order=1,
        engine_binding={"type": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


@pytest.mark.asyncio
async def test_stage0_calibrates_fixed_reduction_once_per_shanghai_day_and_recalibrates_after_midnight(
    tmp_path: Path,
) -> None:
    """阶段 0 首轮采集指挥中心委任与藏品固定减时并落盘台账；同日二轮零重测复用；跨 Asia/Shanghai 00:00 后自动重新校准。"""
    from backend.engine.core import (
        BaseGameplayModule,
        CycleContext,
        FactRequirement,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        SharedResourceLedger,
        TaskDescriptor,
        TaskExecutionOutcome,
        TaskRole,
        TaskScheduler,
    )
    from backend.engine.core.fact_store import FACT_HUD_TOP_BAR
    from backend.engine.modules.island.basic import IslandBasicModule
    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    FACT_FIXED_REDUCTION = "island.basic:fixed_reduction"

    db, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()

    clean_day1 = _make_clean_hud_frame(tpl_store)
    cmd_appoint = _make_panel_frame(tpl_store, (60, 75, 110))
    coll_info = _make_panel_frame(tpl_store, (75, 65, 115))
    clean_day1_after_cmd = _make_clean_hud_frame(tpl_store)
    clean_day1_after_coll = _make_clean_hud_frame(tpl_store)
    clean_day1_round2 = _make_clean_hud_frame(tpl_store)

    clean_day2 = _make_clean_hud_frame(tpl_store)
    cmd_appoint_day2 = _make_panel_frame(tpl_store, (62, 77, 112))
    coll_info_day2 = _make_panel_frame(tpl_store, (77, 67, 117))
    clean_day2_after_cmd = _make_clean_hud_frame(tpl_store)
    clean_day2_after_coll = _make_clean_hud_frame(tpl_store)

    # 2025-12-13 23:55:00+08:00
    day1_ms = int(datetime(2025, 12, 13, 23, 55, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)

    bundle = build_offline_platform_ports(
        frames=[
            # Round 1 (Day 1): guard HUD -> entry_gate HUD -> Command Center -> Collection [i] -> withdraw/exit_gate HUD -> probe HUD
            ("d1_hud_guard", clean_day1),
            ("d1_hud", clean_day1),
            ("d1_cmd", cmd_appoint),
            ("d1_coll", coll_info),
            ("d1_hud_after", clean_day1_after_coll),
            ("d1_hud_exit", clean_day1_after_coll),
            ("d1_probe_hud", clean_day1_after_coll),
            # Round 2 (same Day 1): guard HUD -> probe HUD (cached!)
            ("d1_r2_hud", clean_day1_round2),
            ("d1_r2_probe", clean_day1_round2),
            # Round 3 (Day 2 after 00:00 Asia/Shanghai): recalibrate
            ("d2_hud_guard", clean_day2),
            ("d2_hud", clean_day2),
            ("d2_cmd", cmd_appoint_day2),
            ("d2_coll", coll_info_day2),
            ("d2_hud_after", clean_day2_after_coll),
            ("d2_hud_exit", clean_day2_after_coll),
            ("d2_probe_hud", clean_day2_after_coll),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=day1_ms,
        repeat_last=True,
    )

    # Day 1 OCR fixtures
    for fid in ("d1_hud_guard", "d1_hud", "d1_hud_after", "d1_hud_exit", "d1_probe_hud"):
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
        [
            OcrLine("生产时间减少 12分钟", 0.98),
            OcrLine("生产速度 +20%", 0.97),
        ],
    )
    bundle.ocr.register(
        "d1_coll",
        "collection_bonus_info",
        [
            OcrLine("全工厂生产时间减少 10分钟", 0.99),
        ],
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

    # Day 2 OCR fixtures (upgraded collection -> +18min + 12min = 30min = 1800s)
    for fid in ("d2_hud_guard", "d2_hud", "d2_hud_after", "d2_hud_exit", "d2_probe_hud"):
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

    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-stage0-1",
        sink=sink,
    )
    class _LedgerTriggerProbe(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="test.ledger_probe",
            target_card="",
            capability_id="",
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="test.ledger_probe:check",
                    display_name="账本探针",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    requires_facts=(
                        FactRequirement(FACT_HUD_TOP_BAR),
                        FactRequirement(FACT_FIXED_REDUCTION),
                    ),
                    leaves_clean_hud=False,
                ),
            ),
        )

    registry = ModuleRegistry([IslandBasicModule(), _LedgerTriggerProbe()])
    projection = project_scheduling_config({}, module_registry=registry)

    async def _run_basic_round() -> Any:
        ledger = SharedResourceLedger(
            registry=registry,
            projection=projection,
            desired_config={},
            degradation=safety.degradation,
        )
        sched = TaskScheduler(
            registry=registry,
            ledger=ledger,
            clock_fn=bundle.ports.clock.now_ms,
        )
        ctx = CycleContext.for_snapshot(
            account_id=account_id,
            epoch=safety.epoch,
            desired_config={},
            projection=projection,
            sink=sink,
            ports=bundle.ports,
            safety=safety,
            degradation=safety.degradation,
            registered_module_ids=registry.module_ids,
            clock_fn=bundle.ports.clock.now_ms,
        )
        ctx.ledger = ledger

        async def _body(_attempt: int) -> CycleContext:
            await ctx.hydrate_persisted_state()
            await sched.hydrate(ctx)
            await sched.drain_until_quiescent(ctx)
            return ctx

        return await safety.run_guarded_cycle(_body, desired_config={})

    # --- Day 1 Round 1: must sample Command Center + Collection and persist ---
    out1 = await _run_basic_round()
    assert out1.status == "completed"
    res1 = out1.result.get_module_output("island.basic")
    assert res1 is not None
    assert res1.hud_gate_passed is True
    assert res1.window_raised is True
    assert res1.top_bar.level == 23
    assert res1.top_bar.diamond_text == "16796"
    assert res1.top_bar.gold_text == "420.5万"
    assert res1.calibration.day_key == "2025-12-13"
    assert res1.calibration.from_cache is False
    assert res1.calibration.command_center_secs == 720
    assert res1.calibration.collection_secs == 600
    assert res1.calibration.total_fixed_reduction_secs == 1320
    assert "淡水" in res1.calibration.predicted_instant_items
    assert "布匹" in res1.calibration.predicted_instant_items
    assert "粗铁" in res1.calibration.predicted_instant_items
    assert "酒精" not in res1.calibration.predicted_instant_items

    ledger_d1 = db.get_real_engine_daily_ledger(account_id, day_key="2025-12-13")
    assert ledger_d1["fixedReductionCalibrated"] is True
    assert ledger_d1["fixedReductionSecs"] == 1320
    assert ledger_d1["reductionProfile"]["commandCenterSecs"] == 720
    assert ledger_d1["reductionProfile"]["collectionSecs"] == 600

    clicks_after_r1 = len(bundle.raw_input.clicks)
    assert clicks_after_r1 >= 4

    # --- Day 1 Round 2 (23:58, same Shanghai day): MUST reuse ledger with ZERO calibration clicks ---
    bundle.clock.advance(180.0)
    out2 = await _run_basic_round()
    assert out2.status == "completed"
    assert "island.basic:calibration" not in out2.result.executed_tasks
    assert len(bundle.raw_input.clicks) == clicks_after_r1
    assert out2.result.daily_ledger["fixedReductionCalibrated"] is True
    assert out2.result.daily_ledger["fixedReductionSecs"] == 1320

    # --- Day 2 Round 3 (00:02 Asia/Shanghai): MUST recalibrate for new day_key ---
    bundle.clock.advance(240.0)
    out3 = await _run_basic_round()
    assert out3.status == "completed"
    res3 = out3.result.get_module_output("island.basic")
    assert res3 is not None
    assert res3.hud_gate_passed is True
    assert res3.top_bar.level == 24
    assert res3.calibration.day_key == "2025-12-14"
    assert res3.calibration.from_cache is False
    assert res3.calibration.total_fixed_reduction_secs == 1800
    assert "黏土" in res3.calibration.predicted_instant_items
    assert len(bundle.raw_input.clicks) > clicks_after_r1

    ledger_d2 = db.get_real_engine_daily_ledger(account_id, day_key="2025-12-14")
    assert ledger_d2["fixedReductionCalibrated"] is True
    assert ledger_d2["fixedReductionSecs"] == 1800

    # 全程零命中 9 类付费硬黑名单
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
