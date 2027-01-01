"""基地建筑气泡防误触回归测试（`island.building:facility_bubbles` & `island.building:collector`）。

覆盖：
1. 未经实机校准的种子模板 `building_bubble.png` 不得在干净主界面上盲目触发点击；
2. 本机热覆盖校准模板（`source == "override"`）仍可正常命中并验真收取；
3. 点击气泡后若误点开装备厂/建筑弹窗（非干净 HUD），绝不误判已收取或写入 5h 冷却，
   须原地按 `red_back_btn` / 安全空白点退回干净主界面；若连续退场失败则显式报可恢复失败；
4. 实机脱敏夹具回放（`equip_factory_live/09_hud_while_forging.png` & `08_forging_in_progress.png`）。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import (
    FinishScope,
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.island._vision_helpers import RED_BACK_PT, SAFE_MODAL_DISMISS_PT
from backend.engine.modules.island.building import (
    FACILITY_BUBBLE_ROI,
    RESOURCE_COLLECTOR_ROI,
    IslandBuildingModule,
)
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
)
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)

_T0_MS = int(datetime(2027, 1, 1, 19, 39, 35, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
_CFG_ON: dict[str, Any] = {"island": {"building": {"enabled": True, "collect": True}}}


async def _run_unit(harness: Any, unit: Any) -> Any:
    runner = StandaloneTaskRunner(registry=harness.registry, executor=harness.executor)
    return await runner.run_task_unit(unit, harness.ctx)


def _resolve_equip_live_dir() -> Path | None:
    candidates = [REPO_ROOT / FIXTURE_RELATIVE_DIR / "equip_factory_live"]
    fallback = _git_common_dir_fixture_root()
    if fallback is not None:
        candidates.append(fallback / "equip_factory_live")
    for cand in candidates:
        if (cand / "09_hud_while_forging.png").is_file() and (cand / "08_forging_in_progress.png").is_file():
            return cand
    return None


def _synthesize_panel_frame(tpl_store: VisionTemplateStore, *, with_red_back: bool) -> np.ndarray:
    """构造非干净 HUD 建筑弹窗合成帧（可选挂载左下角 `red_back_btn` 锚点）。"""
    frame = np.full((1674, 894, 3), (120, 62, 55), dtype=np.uint8)
    if with_red_back:
        anchor = tpl_store.get_ui_anchor("red_back_btn")
        ah, aw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x1, y1 = max(0, cx - aw // 2), max(0, cy - ah // 2)
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    return frame


def _paste_center(frame: np.ndarray, patch: np.ndarray, cx: int, cy: int) -> np.ndarray:
    out = frame.copy()
    ph, pw = patch.shape[:2]
    x1, y1 = cx - pw // 2, cy - ph // 2
    out[y1 : y1 + ph, x1 : x1 + pw] = patch
    return out


@pytest.mark.asyncio
async def test_uncalibrated_seed_bubble_template_does_not_trigger_blind_clicks() -> None:
    """内置未校准种子图 `building_bubble.png` 出现在 ROI 中时，两项建筑气泡任务均不得误触点击。"""
    tpl_store = VisionTemplateStore()
    seed_patch = tpl_store.get_bubble_template("building_bubble").image_bgr

    clean = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))
    # 将种子模板原样贴进两个 ROI 中心，模拟实机屋顶纹理高分误命中
    with_roof_in_fac = _paste_center(
        clean,
        seed_patch,
        (FACILITY_BUBBLE_ROI[0] + FACILITY_BUBBLE_ROI[2]) // 2,
        (FACILITY_BUBBLE_ROI[1] + FACILITY_BUBBLE_ROI[3]) // 2,
    )
    with_roof_in_col = _paste_center(
        clean,
        seed_patch,
        (RESOURCE_COLLECTOR_ROI[0] + RESOURCE_COLLECTOR_ROI[2]) // 2,
        (RESOURCE_COLLECTOR_ROI[1] + RESOURCE_COLLECTOR_ROI[3]) // 2,
    )

    for task_id, frame in (
        ("island.building:facility_bubbles", with_roof_in_fac),
        ("island.building:collector", with_roof_in_col),
    ):
        mod = IslandBuildingModule()
        unit = next(u for u in mod.task_units() if u.descriptor.task_id == task_id)
        reg = ModuleRegistry([mod])
        harness = build_contract_offline_context(
            frames=[("hud_0", frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_CFG_ON,
            start_wall_ms=_T0_MS,
            ocr_entries={},
        )
        rep = await _run_unit(harness, unit)
        assert rep.pipeline_report is not None
        assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
        assert rep.pipeline_report.outcome.made_progress is False
        assert len(harness.bundle.raw_input.clicks) == 0, f"{task_id} 不应命中未校准种子模板触发盲点"


@pytest.mark.asyncio
async def test_calibrated_override_bubble_template_still_matches_and_claims(tmp_path: Path) -> None:
    """当本机 `vision-overrides` 提供校准后的 `building_bubble.png` 时，仍可正常模板匹配并验真收取。"""
    override_dir = tmp_path / "vision-overrides"
    bubbles_dir = override_dir / "calibration" / "bubbles"
    bubbles_dir.mkdir(parents=True)
    # 构造具备高辨识度图案的校准气泡覆盖图（64x64 黄底蓝纹）
    calibrated = np.full((64, 64, 3), (45, 200, 245), dtype=np.uint8)
    cv2.circle(calibrated, (32, 32), 20, (210, 90, 30), -1)
    cv2.rectangle(calibrated, (24, 18), (40, 46), (255, 255, 255), -1)
    assert cv2.imwrite(str(bubbles_dir / "building_bubble.png"), calibrated)

    tpl_store = VisionTemplateStore(override_dir=override_dir)
    assert tpl_store.get_bubble_template("building_bubble").source == "override"

    clean = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))
    target_x, target_y = 500, 680
    with_bubble = _paste_center(clean, calibrated, target_x, target_y)

    mod = IslandBuildingModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "island.building:facility_bubbles")
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[
            ("hud_entry", with_bubble),
            ("hud_before", with_bubble),
            ("hud_after", clean),
            ("hud_step2", clean),
            ("hud_exit", clean),
        ],
        registry=reg,
        template_store=tpl_store,
        desired_config=_CFG_ON,
        start_wall_ms=_T0_MS,
        ocr_entries={},
    )
    rep = await _run_unit(harness, unit)
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.made_progress is True
    claim_clicks = [c for c in harness.bundle.raw_input.clicks if c.label == "stage6:facility_bubbles:claim"]
    assert len(claim_clicks) == 1
    assert abs(claim_clicks[0].x - target_x) <= 6.0
    assert abs(claim_clicks[0].y - target_y) <= 6.0


@pytest.mark.asyncio
async def test_facility_bubbles_dismisses_accidental_red_back_panel_without_fake_claim() -> None:
    """点击气泡后误入带红返回的建筑面板（如装备厂）时：不记已收取、不锁 5h 冷却、主动点红返回退回干净 HUD 且不降级。"""
    tpl_store = VisionTemplateStore()
    clean = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))
    equip_panel = _synthesize_panel_frame(tpl_store, with_red_back=True)

    mod = IslandBuildingModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "island.building:facility_bubbles")
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[
            ("hud_entry", clean),
            ("hud_before", clean),
            ("panel_equip", equip_panel),
            ("hud_recovered", clean),
            ("hud_exit", clean),
        ],
        registry=reg,
        template_store=tpl_store,
        desired_config=_CFG_ON,
        start_wall_ms=_T0_MS,
        ocr_entries={
            ("hud_before", "training_smelter_bubble"): [OcrLine("可领取 经验", 0.99)],
        },
    )
    rep = await _run_unit(harness, unit)
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.COMPLETED
    assert outcome.finish_scope is FinishScope.CYCLE
    assert outcome.made_progress is False
    assert outcome.event is None
    assert harness.ctx.runtime_state.get("trainingBubbleNextDueAt") is None
    assert harness.ctx.degradation.is_task_degraded("island.building:facility_bubbles") is False

    res = harness.ctx.get_module_output("island.building:facility_bubbles")
    assert res is not None
    assert res.claimed is False
    assert res.skipped_reason == "accidental_panel_dismissed"

    dismiss_clicks = [
        c for c in harness.bundle.raw_input.clicks if c.label == "stage6:facility_bubbles:dismiss_red_back"
    ]
    assert len(dismiss_clicks) == 1
    assert abs(dismiss_clicks[0].x - RED_BACK_PT[0]) <= 1.0
    assert abs(dismiss_clicks[0].y - RED_BACK_PT[1]) <= 1.0
    harness.bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_facility_bubbles_dismisses_accidental_non_red_back_modal_via_safe_dismiss_pt() -> None:
    """点击气泡后误入无红返回弹窗时：点击安全空白点退回干净主界面，绝不误点左下角「闯关」，不锁 5h 冷却。"""
    tpl_store = VisionTemplateStore()
    clean = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))
    modal_no_red = _synthesize_panel_frame(tpl_store, with_red_back=False)

    mod = IslandBuildingModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "island.building:facility_bubbles")
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[
            ("hud_entry", clean),
            ("hud_before", clean),
            ("modal_no_red", modal_no_red),
            ("hud_recovered", clean),
            ("hud_exit", clean),
        ],
        registry=reg,
        template_store=tpl_store,
        desired_config=_CFG_ON,
        start_wall_ms=_T0_MS,
        ocr_entries={
            ("hud_before", "training_smelter_bubble"): [OcrLine("可领取 经验", 0.99)],
        },
    )
    rep = await _run_unit(harness, unit)
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.pipeline_report.outcome.made_progress is False
    assert harness.ctx.runtime_state.get("trainingBubbleNextDueAt") is None

    dismiss_clicks = [
        c for c in harness.bundle.raw_input.clicks if c.label == "stage6:facility_bubbles:dismiss_modal"
    ]
    assert len(dismiss_clicks) == 1
    assert abs(dismiss_clicks[0].x - SAFE_MODAL_DISMISS_PT[0]) <= 1.0
    assert abs(dismiss_clicks[0].y - SAFE_MODAL_DISMISS_PT[1]) <= 1.0
    harness.bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_facility_bubbles_fails_recoverably_if_accidental_panel_cannot_be_dismissed() -> None:
    """误入弹窗后连续 3 步退场仍未回干净主界面时，显式返回可恢复失败而非伪报已收取。"""
    tpl_store = VisionTemplateStore()
    clean = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))
    stuck_panel = _synthesize_panel_frame(tpl_store, with_red_back=True)

    mod = IslandBuildingModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "island.building:facility_bubbles")
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[
            ("hud_entry", clean),
            ("hud_before", clean),
            ("stuck_0", stuck_panel),
            ("stuck_1", stuck_panel),
            ("stuck_2", stuck_panel),
            ("stuck_3", stuck_panel),
            ("hud_exit", clean),
        ],
        registry=reg,
        template_store=tpl_store,
        desired_config=_CFG_ON,
        start_wall_ms=_T0_MS,
        ocr_entries={
            ("hud_before", "training_smelter_bubble"): [OcrLine("可领取 经验", 0.99)],
        },
    )
    rep = await _run_unit(harness, unit)
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep.pipeline_report.outcome.made_progress is False
    assert harness.ctx.runtime_state.get("trainingBubbleNextDueAt") is None


@pytest.mark.asyncio
async def test_collector_dismisses_accidental_panel_without_fake_claim() -> None:
    """海湾资源收集器点击后若误入带红返回的建筑弹窗，主动退回干净 HUD 且不伪报已收取、不降级。"""
    tpl_store = VisionTemplateStore()
    clean = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))
    equip_panel = _synthesize_panel_frame(tpl_store, with_red_back=True)

    mod = IslandBuildingModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "island.building:collector")
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[
            ("hud_entry", clean),
            ("hud_before", clean),
            ("panel_equip", equip_panel),
            ("hud_recovered", clean),
            ("hud_exit", clean),
        ],
        registry=reg,
        template_store=tpl_store,
        desired_config=_CFG_ON,
        start_wall_ms=_T0_MS,
        ocr_entries={
            ("hud_before", "resource_collector_bubble"): [OcrLine("可领取", 0.99)],
        },
    )
    rep = await _run_unit(harness, unit)
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.pipeline_report.outcome.made_progress is False
    assert harness.ctx.degradation.is_task_degraded("island.building:collector") is False

    snap = harness.ctx.get_module_output("island.building:collector")
    assert snap is not None
    assert snap.claimed is False
    dismiss_clicks = [
        c for c in harness.bundle.raw_input.clicks if c.label == "stage1:collector:dismiss_red_back"
    ]
    assert len(dismiss_clicks) == 1
    harness.bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
@pytest.mark.skipif(
    _resolve_equip_live_dir() is None,
    reason="equip_factory_live 实机脱敏夹具不存在（被 .gitignore 忽略，CI 环境跳过）",
)
async def test_live_equip_hud_fixture_zero_false_clicks_and_accidental_panel_recovery() -> None:
    """实机脱敏夹具回归：装备厂复位后的干净主界面 0 误点；即使强触发误入实机装备厂面板也能自动点红返回无降级退场。"""
    live_dir = _resolve_equip_live_dir()
    assert live_dir is not None
    hud_raw = cv2.imread(str(live_dir / "09_hud_while_forging.png"))
    panel_raw = cv2.imread(str(live_dir / "08_forging_in_progress.png"))
    assert hud_raw is not None and panel_raw is not None
    hud_ref = cv2.resize(hud_raw, (894, 1674)) if hud_raw.shape[:2] != (1674, 894) else hud_raw
    panel_ref = cv2.resize(panel_raw, (894, 1674)) if panel_raw.shape[:2] != (1674, 894) else panel_raw

    tpl_store = VisionTemplateStore()

    # 1. 实机装备厂视口干净 HUD（无文字气泡）：两任务必须 0 点击静默完结
    for task_id in ("island.building:facility_bubbles", "island.building:collector"):
        mod = IslandBuildingModule()
        unit = next(u for u in mod.task_units() if u.descriptor.task_id == task_id)
        reg = ModuleRegistry([mod])
        harness = build_contract_offline_context(
            frames=[("live_hud", hud_ref)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_CFG_ON,
            start_wall_ms=_T0_MS,
            ocr_entries={},
        )
        rep = await _run_unit(harness, unit)
        assert rep.pipeline_report is not None
        assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
        assert rep.pipeline_report.outcome.made_progress is False
        assert len(harness.bundle.raw_input.clicks) == 0

    # 2. 即使点击后误入实机装备厂面板（08_forging_in_progress.png），也能识别红返回并自愈回干净 HUD
    mod2 = IslandBuildingModule()
    unit2 = next(u for u in mod2.task_units() if u.descriptor.task_id == "island.building:facility_bubbles")
    reg2 = ModuleRegistry([mod2])
    harness2 = build_contract_offline_context(
        frames=[
            ("live_entry", hud_ref),
            ("live_before", hud_ref),
            ("live_equip_panel", panel_ref),
            ("live_recovered", hud_ref),
            ("live_exit", hud_ref),
        ],
        registry=reg2,
        template_store=tpl_store,
        desired_config=_CFG_ON,
        start_wall_ms=_T0_MS,
        ocr_entries={
            ("live_before", "training_smelter_bubble"): [OcrLine("可领取 经验", 0.99)],
        },
    )
    rep2 = await _run_unit(harness2, unit2)
    assert rep2.pipeline_report is not None
    assert rep2.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep2.pipeline_report.outcome.made_progress is False
    assert harness2.ctx.runtime_state.get("trainingBubbleNextDueAt") is None
    assert harness2.ctx.degradation.is_task_degraded("island.building:facility_bubbles") is False
    assert any(
        c.label == "stage6:facility_bubbles:dismiss_red_back"
        for c in harness2.bundle.raw_input.clicks
    )
