"""Spec #45 / Ticket #52 最终 Contract 切流与全量 10+1 模块跨边界协同契约测试。

覆盖核心接缝与不变量：
1. `build_default_module_registry()` 显式装配全部 10 类已实现玩法模块 + `island.floater`，
   `derive_capabilities()` 与 `RealExecutionEngine.get_capabilities()` 完全动态推导且无硬编码 `MVP_CONNECTED_REAL_MODULES`；
2. `island.building` 与 `welfare.daily` 在 `StageSlot.PERIPHERAL` 协同处理训练营/冶炼厂挂机经验气泡：
   全量注册时仅执行 1 次、零重复点击、不互相抢占 5h 冷却，「建筑」卡片准确显示已收取；
3. `island.gather` 与 `island.floater` 协同合成「资源」卡片：
   在阶段 6 之前（检查点 1/2/3）与阶段 6 之后（检查点 4）均零重复 `headerStats`/`kvList` 字段，
   且 7 行满仓时 `all_raw_full` 准确协同短路 `island.floater`；
4. `RealExecutionEngine` 默认构造直连 `CycleOrchestrator` + `CardAssembler` + 默认 `ModuleRegistry`，
   中间快照检查点不冻结后续阶段实时时钟。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine import capabilities as cap_mod
from backend.engine.capabilities import ALL_CAPABILITY_MODULE_IDS
from backend.engine.core import (
    CardAssembler,
    CycleContext,
    CycleOrchestrator,
    StageSlot,
    build_default_module_registry,
)
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import HudGateConfig
from backend.vision.ports import OcrLine
from backend.vision.pipeline import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _make_clean_hud_frame(tpl_store: VisionTemplateStore) -> np.ndarray:
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x1 = cx - tw // 2
        y1 = cy - th // 2
        frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr
    return frame


def test_default_module_registry_and_dynamic_capabilities_without_mvp_constant() -> None:
    """默认注册表显式装配 10 类已实现玩法 + island.floater，能力表 100% 动态推导且无硬编码常量。"""
    assert not hasattr(cap_mod, "MVP_CONNECTED_REAL_MODULES")

    reg = build_default_module_registry()
    expected_module_ids = {
        "island.basic",
        "island.building",
        "island.farm",
        "island.factory",
        "island.gather",
        "island.floater",
        "island.cargo",
        "guild.order",
        "island.resident",
        "welfare.daily",
        "battle.trial",
    }
    assert set(reg.module_ids) == expected_module_ids

    caps = reg.derive_capabilities()
    assert set(caps.keys()) == set(ALL_CAPABILITY_MODULE_IDS)
    assert "island.floater" not in caps
    expected_connected = {
        "island.basic",
        "island.building",
        "island.farm",
        "island.factory",
        "island.gather",
        "island.cargo",
        "island.resident",
        "guild.order",
        "welfare.daily",
        "battle.trial",
    }
    assert {k for k, v in caps.items() if v == "connected"} == expected_connected
    assert all(
        v == "unimplemented" for k, v in caps.items() if k not in expected_connected
    )

    # build_default_capabilities("wechat_vision") 也与注册表完全一致
    assert cap_mod.build_default_capabilities("wechat_vision") == caps


@pytest.mark.asyncio
async def test_building_and_welfare_facility_bubbles_coordination_no_duplicate_claim(
    tmp_path: Path,
) -> None:
    """全量默认注册表联调时，训练营/冶炼厂经验气泡由 island.building 独占执行一次，不与 welfare.daily 冲突。"""
    store = StateStore(tmp_path / "coord_bubbles.db")
    sink = EngineSink(store)
    assets = load_static_asset_bundle()
    acc = store.create_account(
        nickname="气泡协同号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="BUBBLE_COORD",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs={},
    )
    acc_id = int(acc["id"])
    epoch = "ep-bubble-coord"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    cfg: dict[str, Any] = {
        "island": {
            "building": {"enabled": True, "collect": True},
            "farm": {"enabled": False},
            "factory": {"enabled": False},
            "cargo": False,
            "resident": {"enabled": False},
        },
        "gather": {"scavenge": False, "fishing": False, "diving": False, "floater": False},
        "guild": {"enabled": False},
        "battle": {"stage": {"afk": {"enabled": True}}, "trial": {"enabled": False}},
        "welfare": {
            "otherRewards": True,
            "dailyTask": False,
            "dailyActivity": False,
            "weeklyActivity": False,
            "mainTask": False,
            "redeemCode": False,
        },
    }
    # 预填当日减时校准避免阶段 0 额外点击
    t0_ms = _shanghai_ms(2025, 12, 13, 15, 0)
    store.update_real_engine_daily_ledger(
        acc_id,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=0,
    )

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
    )
    bundle.ocr.register(
        None,
        "training_smelter_bubble",
        [OcrLine(text="可领取 经验", bbox=(360, 560, 520, 610), confidence=0.95)],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            "木材 50/50",
            "塑料 50/50",
            "碎布 50/50",
            "鱼 50/50",
            "废金属 50/50",
            "玻璃 50/50",
            "海藻 50/50",
        ],
    )
    registry = build_default_module_registry()
    assembler = CardAssembler(registry)
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=acc_id,
        epoch=epoch,
        sink=sink,
        hud_gate_config=HudGateConfig(),
        config=SafetyRuntimeConfig(),
    )
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg, module_registry=registry),
        post_click_settle_s=0.0,
    )

    out = await orch.run_guarded_cycle(desired_config=cfg)
    assert out.status == "completed"
    ctx: CycleContext = out.result

    # 仅点击 1 次训练营/冶炼厂经验气泡（绝不因 welfare.daily 与 island.building 重复点击）
    bubble_clicks = [c for c in bundle.raw_input.clicks if c.label == "stage6:facility_bubbles:claim"]
    assert len(bubble_clicks) == 1

    # 「建筑」卡片必须显示「已收取」（不能被 welfare.daily 抢先写入冷却导致误报 cooldown_active）
    assert ctx.facility_bubbles is not None
    assert ctx.facility_bubbles.claimed is True
    cards = assembler.assemble_cards(ctx)
    bldg_headers = {h["label"]: h["value"] for h in cards["建筑"]["layout"]["headerStats"]}
    assert bldg_headers["经验气泡"] == "已收取"
    assert "cooldown_active" not in cards["建筑"]["latest"]["desc"]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_gather_and_floater_resource_card_dedup_across_all_checkpoints_and_full_warehouse_short_circuit(
    tmp_path: Path,
) -> None:
    """阶段 6 之前的快照检查点与阶段 6 之后，「资源」卡片均无重复的漂浮物 headerStats/kvList，且满仓短路生效。"""
    store = StateStore(tmp_path / "coord_resource.db")
    sink = EngineSink(store)
    assets = load_static_asset_bundle()
    acc = store.create_account(
        nickname="资源协同号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="RES_COORD",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs={},
    )
    acc_id = int(acc["id"])
    epoch = "ep-res-coord"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    cfg = assets.clone_default_desired_config()
    cfg["gather"]["floater"] = True
    cfg["gather"]["floaterCollectWhenFull"] = False
    cfg["island"]["farm"]["enabled"] = False
    cfg["island"]["factory"]["enabled"] = False
    cfg["island"]["cargo"] = False
    cfg["island"]["resident"]["enabled"] = False
    cfg["guild"]["enabled"] = False
    cfg["battle"]["trial"]["enabled"] = False
    cfg["welfare"]["otherRewards"] = False
    cfg["welfare"]["dailyTask"] = False
    cfg["welfare"]["dailyActivity"] = False
    cfg["welfare"]["weeklyActivity"] = False
    cfg["welfare"]["mainTask"] = False
    cfg["welfare"]["redeemCode"] = False
    cfg["battle"]["stage"]["afk"]["enabled"] = False

    t0_ms = _shanghai_ms(2025, 12, 13, 10, 0)
    store.update_real_engine_daily_ledger(
        acc_id,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=0,
    )

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            "木材 50/50",
            "塑料 50/50",
            "碎布 50/50",
            "鱼 50/50",
            "废金属 50/50",
            "玻璃 50/50",
            "海藻 50/50",
        ],
    )

    engine = RealExecutionEngine(
        sink,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            post_click_settle_s=0.0,
            hud_gate_config=HudGateConfig(),
            safety_config=SafetyRuntimeConfig(),
        ),
    )

    # 默认构造即已装配全量 10+1 模块注册表
    assert engine.module_registry is not None
    assert "island.floater" in engine.module_registry
    assert engine.get_capabilities()["island.gather"] == "connected"

    await engine.start(acc_id, cfg, config_revision=1)

    # 检查点 1（阶段 6 尚未执行）：「资源」卡片不应有重复的「漂浮物」headerStats 或「外海漂浮物冷却」kvList
    snap_cp1 = store.get_runtime_snapshot(acc_id)
    assert snap_cp1 is not None
    res_cp1 = snap_cp1["modules"]["资源"]["layout"]
    assert [h["label"] for h in res_cp1["headerStats"]].count("漂浮物") == 1
    assert [k["label"] for k in res_cp1["kvList"]].count("外海漂浮物冷却") == 1

    # 执行完整 7 阶段：满仓应触发 all_raw_full 短路，island.floater 不开启 SCStream
    step_res = await engine.step_duty_cycle(acc_id)
    assert step_res == "cycled"
    assert bundle.window.stream_start_count == 0

    # 检查点 4（阶段 6 完成后）：同样无重复字段，且全部卡片无 unimplemented 键
    snap_cp4 = store.get_runtime_snapshot(acc_id)
    assert snap_cp4 is not None
    res_cp4 = snap_cp4["modules"]["资源"]["layout"]
    assert [h["label"] for h in res_cp4["headerStats"]].count("漂浮物") == 1
    assert [k["label"] for k in res_cp4["kvList"]].count("外海漂浮物冷却") == 1
    assert set(snap_cp4["modules"].keys()) == {
        "登录与连接",
        "资源",
        "建筑",
        "工厂",
        "农田",
        "居民需求",
        "贸易港口",
        "联盟",
        "试炼副本",
        "福利",
    }

    await engine.stop(acc_id)
