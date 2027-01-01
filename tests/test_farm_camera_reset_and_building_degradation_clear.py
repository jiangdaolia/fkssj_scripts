"""农田进场失败回退相机缓存失效与解除任务降级联动清除建筑级降级回归测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    TaskScheduler,
)
from backend.engine.modules.island.farm.vision import (
    FARM_CAMERA_PAN_START_PT,
    FARM_PLOT_PROBE_PTS,
    FARM_PLOT1_ANCHOR_PT,
)
from backend.engine.modules.island._supply_helpers import (
    EQUIP_SHORTCUT_PT,
    _FARM_CAMERA_PAN_DONE_KEY,
    _STAGE1_CAMERA_RESET_KEY,
)
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.engine.modules.island.farm import (
    FarmHarvestTask,
    _reset_and_enter_column_head,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.safety_runtime import (
    DegradedBuildingRecord,
    EpochDegradationRegistry,
)
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _close_pt(a: tuple[float, float], b: tuple[float, float], tol: float = 12.0) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


@pytest.mark.asyncio
async def test_reset_and_enter_column_head_failure_invalidates_camera_before_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """晶格直点 1 号田误入周边建筑失败回退时，必须先失效相机复位缓存，防止回退路径跳过装备厂复位叠加平移。"""
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True

    clean_hud = synthesize_clean_hud_frame()
    wrong_bldg = synthesize_non_hud_frame(with_red_back=True)
    farm_plant_panel = synthesize_non_hud_frame(with_red_back=False)

    # 帧序列：
    # 1. _reset_and_enter_column_head 点击 1 号田 -> 误入周边建筑（带红返，镜头已被拉偏）
    # 2. fallback _enter_farm_panel_common 点击 probe[0] -> 打开农田空地种植面板
    frames = [
        ("wrong_bldg", wrong_bldg),
        ("farm_plant", farm_plant_panel),
        ("clean_hud", clean_hud),
    ]
    ocr_entries = {
        ("farm_plant", "farm_prompt"): ["种植:拖动种子到选中的农田"],
        ("farm_plant", "farm_header"): [],
        ("farm_plant", "farm_crop_bar"): ["小麦 10"],
        ("farm_plant", "farm_seed_tray"): ["5"],
    }

    registry = build_default_module_registry()
    harness = build_contract_offline_context(
        frames=frames,
        registry=registry,
        desired_config=cfg,
        ocr_entries=ocr_entries,
    )
    # 启用实机晶格路径分支以命中 _reset_and_enter_column_head -> fallback _enter_farm_panel_common
    monkeypatch.setattr(
        "backend.engine.modules.island.farm.grid.is_live_lattice_walk_supported",
        lambda _ctx: True,
    )

    # 先直接验证 _reset_and_enter_column_head 失败后相机缓存已失效
    st, _fr, _pa = _reset_and_enter_column_head(harness.ctx, col=0, label_prefix="test:farm")
    assert st == "wrong_building"
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False
    assert harness.ctx.get_module_output(_FARM_CAMERA_PAN_DONE_KEY) is False

    # 再端到端验证 FarmHarvestTask.enter()：首击 1 号田误入周边建筑 -> 回退必须再次点击装备厂复位后再平移探查
    harness2 = build_contract_offline_context(
        frames=frames,
        registry=registry,
        desired_config=cfg,
        ocr_entries=ocr_entries,
    )
    task = FarmHarvestTask()
    entry = await task.enter(harness2.ctx)
    assert entry.verified is True

    actions = harness2.bundle.raw_input.actions
    equip_clicks = [
        idx
        for idx, act in enumerate(actions)
        if act.kind == "click" and _close_pt((act.x, act.y), EQUIP_SHORTCUT_PT)
    ]
    plot1_clicks = [
        idx
        for idx, act in enumerate(actions)
        if act.kind == "click" and _close_pt((act.x, act.y), FARM_PLOT1_ANCHOR_PT)
    ]
    pan_drags = [
        idx
        for idx, act in enumerate(actions)
        if act.kind == "mouse_down" and _close_pt((act.x, act.y), FARM_CAMERA_PAN_START_PT)
    ]
    probe_clicks = [
        idx
        for idx, act in enumerate(actions)
        if act.kind == "click" and _close_pt((act.x, act.y), FARM_PLOT_PROBE_PTS[0])
    ]
    red_backs = [
        idx
        for idx, act in enumerate(actions)
        if act.kind == "click" and _close_pt((act.x, act.y), RED_BACK_PT)
    ]
    assert len(plot1_clicks) == 1
    assert len(pan_drags) == 1
    assert len(probe_clicks) >= 1
    assert len(red_backs) >= 2
    # 必须有两次装备厂复位：第一次在点 1 号田之前，第二次在点 1 号田失败后、回退平移之前
    assert len(equip_clicks) == 2, f"回退路径跳过装备厂复位！actions={actions}"
    assert equip_clicks[0] < plot1_clicks[0] < equip_clicks[1] < pan_drags[0] < probe_clicks[0]


def test_epoch_degradation_registry_clear_buildings_for_card_isolated() -> None:
    """EpochDegradationRegistry 按卡片清除建筑级降级时仅清目标卡片，不连坐其他卡片。"""
    reg = EpochDegradationRegistry("ep-1")
    reg.mark_degraded(
        DegradedBuildingRecord(
            building_name="农田",
            module_card="农田",
            reason="定位失败",
            stage="task_farm_harvest",
            recorded_at_ms=1000,
        )
    )
    reg.mark_degraded(
        DegradedBuildingRecord(
            building_name="木材厂",
            module_card="工厂",
            reason="标题异常",
            stage="task_factory_produce",
            recorded_at_ms=1001,
        )
    )

    removed = reg.clear_buildings_for_card("农田")
    assert [r.building_name for r in removed] == ["农田"]
    assert reg.is_building_degraded("农田") is False
    assert reg.is_building_degraded("木材厂") is True

    removed_one = reg.clear_building_degraded("木材厂")
    assert removed_one is not None and removed_one.building_name == "木材厂"
    assert reg.is_building_degraded("木材厂") is False


def test_scheduler_clear_task_degradation_clears_associated_building_degradation() -> None:
    """TaskScheduler.clear_task_degradation 解除农田任务降级时同步清除农田建筑级降级，不连坐工厂。"""
    registry = build_default_module_registry()
    scheduler = TaskScheduler(registry=registry)
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["enabled"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True

    harness = build_contract_offline_context(
        frames=[("hud", synthesize_clean_hud_frame())],
        registry=registry,
        desired_config=cfg,
        epoch="ep-farm-clear",
    )
    ctx = harness.ctx
    degradation = ctx.degradation

    # 同时标记任务级降级与建筑级降级（外加其他卡片的建筑级降级验证隔离）
    degradation.mark_degraded(
        DegradedBuildingRecord(
            building_name="农田",
            module_card="农田",
            reason="点击农田锚点失败",
            stage="task_farm_harvest",
            recorded_at_ms=1000,
        )
    )
    degradation.mark_degraded(
        DegradedBuildingRecord(
            building_name="木材厂",
            module_card="工厂",
            reason="工厂标题异常",
            stage="task_factory_produce",
            recorded_at_ms=1000,
        )
    )
    scheduler.mark_task_degraded(
        "island.farm:replant",
        reason="点击农田锚点失败",
        ctx=ctx,
        now_ms=1000,
    )
    assert degradation.is_building_degraded("农田") is True
    assert degradation.is_task_degraded("island.farm:replant") is True

    cleared = scheduler.clear_task_degradation("island.farm:replant", ctx=ctx, now_ms=2000)
    assert cleared == ("island.farm:replant",)
    assert degradation.is_task_degraded("island.farm:replant") is False
    assert degradation.is_building_degraded("农田") is False
    assert degradation.is_building_degraded("木材厂") is True


@pytest.mark.asyncio
async def test_real_engine_clear_task_degradation_clears_safety_and_ctx_building_degradation(
    tmp_path: Path,
) -> None:
    """RealExecutionEngine.clear_task_degradation 同步清除 safety 与 modular_ctx 上的农田建筑级降级。"""
    assets = load_static_asset_bundle()
    store = StateStore(tmp_path / "console.db")
    sink = EngineSink(store)
    cfg = assets.clone_default_desired_config()
    cfg["island"]["enabled"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    account = store.create_account(
        nickname="大号",
        channel="微信小游戏",
        server_name="110服",
        server_no="110",
        account_code="test-farm-clear",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={"version": 1, "order": [], "hidden": []},
    )
    account_id = int(account["id"])

    engine = RealExecutionEngine(
        sink=sink,
        auto_bind_platform_ports=False,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(),
    )
    registry = build_default_module_registry()
    scheduler = TaskScheduler(registry=registry)

    harness = build_contract_offline_context(
        frames=[("hud", synthesize_clean_hud_frame())],
        registry=registry,
        desired_config=cfg,
        account_id=account_id,
        epoch="ep-real-1",
    )
    modular_ctx = harness.ctx
    # 故意构造独立的两个 registry 对象，验证即使 safety.degradation 与 modular_ctx.degradation 未共享引用也全部清除
    ctx_deg = modular_ctx.degradation
    safety_deg = EpochDegradationRegistry("ep-real-1")
    for reg in (ctx_deg, safety_deg):
        reg.mark_degraded(
            DegradedBuildingRecord(
                building_name="农田",
                module_card="农田",
                reason="点击农田锚点失败",
                stage="task_farm_harvest",
                recorded_at_ms=1000,
            )
        )
    scheduler.mark_task_degraded(
        "island.farm:replant",
        reason="点击农田锚点失败",
        ctx=modular_ctx,
        now_ms=1000,
    )

    class _FakeSafety:
        degradation = safety_deg

    class _FakeSession:
        pass

    sess: Any = _FakeSession()
    sess.account_id = account_id
    sess.epoch = "ep-real-1"
    sess.scheduler = scheduler
    sess.modular_ctx = modular_ctx
    sess.safety = _FakeSafety()
    sess.desired_config = cfg
    sess.stopped = False
    sess.paused = False
    sess.run_status = "cooling"
    sess.module_states = {}
    sess.gather_auto_failures = {}
    engine._sessions[account_id] = sess

    async def _noop_push(*_args: Any, **_kwargs: Any) -> None:
        return None

    engine._push_session_snapshot = _noop_push  # type: ignore[method-assign]

    res = await engine.clear_task_degradation(account_id, "island.farm:replant")
    assert res["cleared"] is True
    assert "island.farm:replant" in res["clearedTaskIds"]
    assert ctx_deg.is_building_degraded("农田") is False
    assert safety_deg.is_building_degraded("农田") is False
