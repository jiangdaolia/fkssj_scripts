"""工单 #112（迁移批次 B：农田收割/补种与工厂收货/排产）自治契约与双向资源请求测试套件。

测试接缝（Seams）：
1. `ModuleRegistry` + `AutonomousTaskUnit` 元数据与纯只读 `evaluate_eligibility(EligibilityView)`；
2. `StandaloneTaskRunner` + 6 项强制离线契约测试矩阵（`tests/helpers/task_contract_matrix.py`）；
3. `TaskScheduler` + `SharedResourceLedger` + `FactStore` 双向资源请求队列与软依赖降级运行集成；
4. 过渡期 `CardAssembler` 与既有回归接口兼容性。
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    EligibilityView,
    FactScope,
    FinishScope,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.farm import (
    FACT_FARM_PLOTS,
    IslandFarmModule,
)
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _default_cfg() -> dict[str, Any]:
    return load_static_asset_bundle().clone_default_desired_config()


def _make_farm_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int] = (65, 110, 72)) -> np.ndarray:
    """合成非干净 HUD 的农田面板帧（无 red_back_btn，模拟真机农田弹窗）。"""
    return synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=color)


def test_farm_harvest_unit_contract_metadata_and_readonly_eligibility() -> None:
    """Slice 1a: island.farm:harvest 声明一等自治任务单元、关注配置路径、WAVE 事实产出与纯只读资格评估。"""
    mod = IslandFarmModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.farm:harvest")
    assert unit is not None
    assert not getattr(unit, "is_legacy_adapter", False)
    assert isinstance(unit, AutonomousTaskUnit)

    desc = unit.descriptor
    assert desc.task_id == "island.farm:harvest"
    assert desc.leaves_clean_hud is True
    assert desc.preemptible is True
    assert ("island", "farm", "enabled") in desc.watched_config_paths
    assert ("island", "farm", "harvest") in desc.watched_config_paths
    assert any(
        p.fact_key == FACT_FARM_PLOTS and p.scope is FactScope.WAVE
        for p in desc.provides_facts
    )

    cfg = _default_cfg()
    cfg["island"]["farm"]["enabled"] = False
    view_off = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg,
    )
    elig_off = unit.evaluate_eligibility(view_off)
    assert elig_off.status is TaskEligibilityStatus.DISABLED

    cfg_on = _default_cfg()
    cfg_on["island"]["farm"]["enabled"] = True
    view_on = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg_on,
    )
    elig_on = unit.evaluate_eligibility(view_on)
    assert elig_on.status is TaskEligibilityStatus.RUNNABLE


def _build_farm_harvest_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    farm_frame = _make_farm_panel_frame(tpl_store)
    dirty_red_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(70, 50, 60))
    dirty_unknown_frame = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(45, 45, 55))

    def _base_cfg() -> dict[str, Any]:
        cfg = _default_cfg()
        cfg["island"]["farm"]["enabled"] = True
        cfg["island"]["farm"]["harvest"] = True
        return cfg

    def _normal_flow() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:harvest")
        assert unit is not None

        ui = {"screen": "hud", "sweeps": 0}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
            runtime_state={
                "farmPlots": {
                    "0": {"plotIndex": 0, "crop": "小麦", "plantedAt": 1_765_590_000_000},
                }
            },
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click
        orig_up = harness.bundle.raw_input.mouse_up

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            fid = f"farm_s{ui['sweeps']}" if ui["screen"] == "farm" else "hud"
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=fid,
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_farm" in label:
                ui["screen"] = "farm"
            elif "close_farm" in label or "recover_close" in label:
                ui["screen"] = "hud"

        def _up(x: float, y: float) -> None:
            orig_up(x, y)
            if ui["screen"] == "farm":
                ui["sweeps"] += 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_prompt":
                return [OcrLine("收割:拖动镰刀到选中的农田", 0.99)] if ui["sweeps"] == 0 else [OcrLine("种植:拖动种子到选中的农田", 0.99)]
            if roi_name == "farm_crop_bar":
                wheat = 10 + ui["sweeps"] * 5
                return [OcrLine(str(wheat), 0.99, bbox=(10, 10, 40, 28))]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        def _check(h, _rep) -> bool:
            fact = h.fact_store.get_value(FACT_FARM_PLOTS)
            return fact is not None and fact.harvested_plots == 1 and h.ledger.stock.get("小麦") == 15

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=_check,
        )

    def _verified_noop() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:harvest")
        assert unit is not None

        ui = {"screen": "hud"}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=ui["screen"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_farm" in label:
                ui["screen"] = "farm"
            elif "close_farm" in label:
                ui["screen"] = "hud"

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_header":
                return [OcrLine("农田 空地:4 成熟:0", 0.99)]
            if roi_name == "farm_stock":
                return [OcrLine("小麦: 10", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        """镰刀拖拽前后作物库存与收割提示均无任何变化：严禁按默认 4 块虚报 made_progress=True！"""
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:harvest")
        assert unit is not None

        ui = {"screen": "hud"}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=ui["screen"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_farm" in label:
                ui["screen"] = "farm"
            elif "close_farm" in label:
                ui["screen"] = "hud"

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_prompt":
                # 无论拖拽多少次提示与库存均毫无变化
                return [OcrLine("收割:拖动镰刀到选中的农田", 0.99)]
            if roi_name == "farm_crop_bar":
                return [OcrLine("10", 0.99, bbox=(10, 10, 40, 28))]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=False,
        )

    def _soft_preempt() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:harvest")
        assert unit is not None

        ui = {"screen": "hud", "sweeps": 0, "preempt": False}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
            preempt_check_fn=lambda: bool(ui["preempt"]),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click
        orig_up = harness.bundle.raw_input.mouse_up

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"{ui['screen']}_{ui['sweeps']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_farm" in label:
                ui["screen"] = "farm"
            elif "close_farm" in label:
                ui["screen"] = "hud"

        def _up(x: float, y: float) -> None:
            orig_up(x, y)
            if ui["screen"] == "farm":
                ui["sweeps"] += 1
                ui["preempt"] = True

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_prompt":
                return [OcrLine("收割:拖动镰刀到选中的农田", 0.99)]
            if roi_name == "farm_crop_bar":
                wheat = 10 + ui["sweeps"] * 5
                return [OcrLine(str(wheat), 0.99, bbox=(10, 10, 40, 28))]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: h.ledger.stock.get("小麦") == 15,
        )

    def _dirty_exit_degraded() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:harvest")
        assert unit is not None

        ui = {"screen": "hud"}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            if ui["screen"] == "farm":
                img = farm_frame
            elif ui["screen"] == "dirty_red":
                img = dirty_red_frame
            else:
                img = hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=ui["screen"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_farm" in label:
                ui["screen"] = "farm"
            elif "close_farm" in label:
                # 模拟撤退点击后仍残留带 red_back_btn 的脏弹窗，触发 exit_gate HudGate 兜底收敛并降级
                ui["screen"] = "dirty_red"
            elif "red_back" in label or (x <= 120 and y >= 1500):
                ui["screen"] = "hud"

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] == "farm" and roi_name == "farm_header":
                return [OcrLine("农田 空地:2 成熟:0", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(unit=unit, harness=harness, registry=reg)

    def _dirty_exit_breaker() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:harvest")
        assert unit is not None

        ui = {"screen": "hud"}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            if ui["screen"] == "farm":
                img = farm_frame
            elif ui["screen"] == "stuck_unknown":
                img = dirty_unknown_frame
            else:
                img = hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=ui["screen"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_farm" in label:
                ui["screen"] = "farm"
            elif "close_farm" in label:
                # 未知不可消解遮挡 -> exit_gate 补跑 HudGate 失败并穿透 CircuitBreakerTrippedError
                ui["screen"] = "stuck_unknown"

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] == "farm" and roi_name == "farm_header":
                return [OcrLine("农田 空地:2 成熟:0", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(unit=unit, harness=harness, registry=reg)

    def _hard_interrupt() -> ContractCaseSetup:
        setup = _normal_flow()
        # 跳过视口复位点击，使首次 50ms 切片精准落在点击打开农田之后、镰刀拖拽之前
        setup.harness.ctx.set_module_output("_island_stage1_camera_reset_done", True)

        def _trigger(h) -> None:
            h.bundle.clock.set_slice_hook(
                lambda: h.bundle.activity_monitor.trigger_human_input("mouse_move")
            )

        setup.trigger_hard_interrupt = _trigger
        return setup

    return TaskContractScenario(
        task_id="island.farm:harvest",
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
        missing_facts=None,
        dirty_exit_escalation_degraded=_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_dirty_exit_breaker,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_farm_harvest_contract_matrix(case_id: str) -> None:
    """Slice 1b: island.farm:harvest 全量通过 6 项强制离线契约测试矩阵。"""
    run_contract_matrix_case(_build_farm_harvest_scenario(), case_id)


# ===========================================================================
# Slice 2: island.farm:replant 自治契约、6 项矩阵与缺种统一资源请求
# ===========================================================================


def test_farm_replant_unit_contract_metadata_and_readonly_eligibility() -> None:
    """Slice 2a: island.farm:replant 声明一等自治任务单元、硬依赖 island.farm:plots、关注配置路径与纯只读资格评估。"""
    mod = IslandFarmModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.farm:replant")
    assert unit is not None
    assert not getattr(unit, "is_legacy_adapter", False)
    assert isinstance(unit, AutonomousTaskUnit)

    desc = unit.descriptor
    assert desc.task_id == "island.farm:replant"
    assert desc.leaves_clean_hud is True
    assert desc.preemptible is True
    assert ("island", "farm", "enabled") in desc.watched_config_paths
    assert ("island", "farm", "plantingEnabled") in desc.watched_config_paths
    assert ("island", "farm", "plantMode") in desc.watched_config_paths
    assert any(
        r.fact_key == FACT_FARM_PLOTS and r.hard is True
        for r in desc.requires_facts
    )

    cfg = _default_cfg()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = False
    view_off = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg,
    )
    assert unit.evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED

    cfg_on = _default_cfg()
    cfg_on["island"]["farm"]["enabled"] = True
    cfg_on["island"]["farm"]["plantingEnabled"] = True
    view_on = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg_on,
    )
    assert unit.evaluate_eligibility(view_on).status is TaskEligibilityStatus.RUNNABLE


def _build_farm_replant_scenario() -> TaskContractScenario:
    from backend.engine.pipeline_types import FarmHarvestSnapshot

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    farm_frame = _make_farm_panel_frame(tpl_store)
    dirty_red_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(70, 50, 60))
    dirty_unknown_frame = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(45, 45, 55))

    def _base_cfg() -> dict[str, Any]:
        cfg = _default_cfg()
        cfg["island"]["farm"]["enabled"] = True
        cfg["island"]["farm"]["harvest"] = True
        cfg["island"]["farm"]["plantingEnabled"] = True
        cfg["island"]["farm"]["plantMode"] = "custom"
        cfg["island"]["farm"]["seedFactory"] = True
        cfg["island"]["farm"]["cropSettings"] = [
            {"itemId": "玉米", "priority": 1, "stock": 15},
        ]
        return cfg

    def _normal_flow() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None

        ui = {"screen": "hud", "seeds": 2, "empty": 2}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click
        orig_drag = harness.bundle.ports.input_driver.drag

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"{ui['screen']}_e{ui['empty']}_s{ui['seeds']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:open" in label or "open_farm" in label:
                ui["screen"] = "farm"
            elif "farm:close" in label or "close_farm" in label:
                ui["screen"] = "hud"

        def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
            orig_drag(sx, sy, ex, ey, **kwargs)
            if "farm_plant:" in str(kwargs.get("label") or "") and ui["seeds"] > 0 and ui["empty"] > 0:
                ui["seeds"] -= 1
                ui["empty"] -= 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_header":
                return [OcrLine(f"农田 空地:{ui['empty']} 成熟:0", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"玉米种子: {ui['seeds']}", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        fact_snap = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=0,
            empty_plots=2,
            crop_stock={"玉米": 0},
            seed_stock={"玉米种子": 2},
        )

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"玉米": 0, "玉米种子": 2},
            inject_facts={FACT_FARM_PLOTS: fact_snap},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.ledger.stock.get("玉米种子") == 0
                and h.ledger.in_progress.get("玉米") == 10
                and len((h.ctx.runtime_state.get("farmPlots") or {})) == 2
            ),
        )

    def _verified_noop() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None

        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        fact_snap = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=0,
            empty_plots=0,
            crop_stock={"玉米": 20},
            seed_stock={"玉米种子": 2},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"玉米": 20, "玉米种子": 2},
            inject_facts={FACT_FARM_PLOTS: fact_snap},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        """播种拖拽连续 3 次种子与空地均无变化：达到连续无变化上限即安全中止，严禁虚报 made_progress=True 或扣减库存。"""
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None

        ui = {"screen": "hud"}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=ui["screen"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:open" in label or "open_farm" in label:
                ui["screen"] = "farm"
            elif "farm:close" in label or "close_farm" in label:
                ui["screen"] = "hud"

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_header":
                return [OcrLine("农田 空地:4 成熟:0", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine("玉米种子: 4", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        fact_snap = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=0,
            empty_plots=4,
            crop_stock={"玉米": 0},
            seed_stock={"玉米种子": 4},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"玉米": 0, "玉米种子": 4},
            inject_facts={FACT_FARM_PLOTS: fact_snap},
            expect_degraded_on_false_positive=False,
        )

    def _missing_facts() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None

        ui = {"screen": "hud", "seeds": 2, "empty": 2}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click
        orig_drag = harness.bundle.ports.input_driver.drag

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"{ui['screen']}_e{ui['empty']}_s{ui['seeds']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:open" in label or "open_farm" in label:
                ui["screen"] = "farm"
            elif "farm:close" in label or "close_farm" in label:
                ui["screen"] = "hud"

        def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
            orig_drag(sx, sy, ex, ey, **kwargs)
            if "farm_plant:" in str(kwargs.get("label") or "") and ui["seeds"] > 0 and ui["empty"] > 0:
                ui["seeds"] -= 1
                ui["empty"] -= 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_header":
                return [OcrLine(f"农田 空地:{ui['empty']} 成熟:0", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"玉米种子: {ui['seeds']}", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"玉米": 0, "玉米种子": 2},
            expected_missing_facts=(FACT_FARM_PLOTS,),
            expected_auto_ran_deps=("island.farm:harvest",),
        )

    def _soft_preempt() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None

        ui = {"screen": "hud", "seeds": 2, "empty": 2, "preempt": False}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
            preempt_check_fn=lambda: bool(ui["preempt"]),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click
        orig_drag = harness.bundle.ports.input_driver.drag

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"{ui['screen']}_e{ui['empty']}_s{ui['seeds']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:open" in label or "open_farm" in label:
                ui["screen"] = "farm"
            elif "farm:close" in label or "close_farm" in label:
                ui["screen"] = "hud"

        def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
            orig_drag(sx, sy, ex, ey, **kwargs)
            if "farm_plant:" in str(kwargs.get("label") or "") and ui["seeds"] > 0 and ui["empty"] > 0:
                ui["seeds"] -= 1
                ui["empty"] -= 1
                ui["preempt"] = True

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_header":
                return [OcrLine(f"农田 空地:{ui['empty']} 成熟:0", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"玉米种子: {ui['seeds']}", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        fact_snap = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=0,
            empty_plots=2,
            crop_stock={"玉米": 0},
            seed_stock={"玉米种子": 2},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"玉米": 0, "玉米种子": 2},
            inject_facts={FACT_FARM_PLOTS: fact_snap},
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: (
                h.ledger.stock.get("玉米种子") == 1
                and len((h.ctx.runtime_state.get("farmPlots") or {})) == 1
            ),
        )

    def _dirty_exit_degraded() -> ContractCaseSetup:
        setup = _normal_flow()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"dirty": False}

        def _cap():
            base = orig_cap()
            if flag["dirty"]:
                return type(base)(
                    frame_bgr=dirty_red_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:close" in label or "close_farm" in label:
                flag["dirty"] = True
            elif "red_back" in label or (x <= 120 and y >= 1500):
                flag["dirty"] = False

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _dirty_exit_breaker() -> ContractCaseSetup:
        setup = _normal_flow()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"stuck": False}

        def _cap():
            base = orig_cap()
            if flag["stuck"]:
                return type(base)(
                    frame_bgr=dirty_unknown_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="stuck_unknown",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:close" in label or "close_farm" in label:
                flag["stuck"] = True

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _hard_interrupt() -> ContractCaseSetup:
        setup = _normal_flow()

        def _trigger(h) -> None:
            h.bundle.clock.set_slice_hook(
                lambda: h.bundle.activity_monitor.trigger_human_input("mouse_move")
            )

        setup.trigger_hard_interrupt = _trigger
        return setup

    return TaskContractScenario(
        task_id="island.farm:replant",
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
        missing_facts=_missing_facts,
        dirty_exit_escalation_degraded=_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_dirty_exit_breaker,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_farm_replant_contract_matrix(case_id: str) -> None:
    """Slice 2b: island.farm:replant 全量通过 6 项强制离线契约测试矩阵。"""
    run_contract_matrix_case(_build_farm_replant_scenario(), case_id)


def test_farm_replant_missing_seed_submits_unified_resource_request_and_auto_wakes() -> None:
    """Slice 2c: 农田补种刚性外部请求缺作物种子时提交非锁仓统一资源请求进入 waiting_resource，库存增量回写后经账本自动唤醒。"""
    from backend.engine.modules.island.factory import IslandFactoryModule
    from backend.engine.pipeline_types import FarmHarvestSnapshot

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)

    mod = IslandFarmModule()
    reg = ModuleRegistry([mod, IslandFactoryModule()])
    unit = reg.get_task_unit("island.farm:replant")
    assert unit is not None

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["farm"]["cropSettings"] = [{"itemId": "玉米", "priority": 1, "stock": 15}]

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    fact_snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=0,
        empty_plots=2,
        crop_stock={"玉米": 0},
        seed_stock={"玉米种子": 0},
    )

    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock={"玉米": 0, "玉米种子": 0, "绿洲原种": 5000},
            inject_demands={"玉米": 10},
            inject_facts={FACT_FARM_PLOTS: fact_snap},
        )
    )
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_RESOURCE
    assert rep.pipeline_report.outcome.made_progress is False
    # 验证登记了非锁仓统一资源请求
    reqs = {r.task_id: r for r in harness.ledger.active_resource_requests()}
    assert "island.farm:replant" in reqs
    assert reqs["island.farm:replant"].demands.get("玉米种子", 0) >= 2
    assert reqs["island.farm:replant"].establishes_reservation is False
    assert harness.ledger.should_wake_requester("island.farm:replant") is False

    # 选种厂补产 1 颗玉米种子并回写库存增量 -> 账本自动唤醒农田补种
    harness.ledger.record_stock_delta({"玉米种子": 1})
    assert harness.ledger.should_wake_requester("island.farm:replant") is True


# ===========================================================================
# Slice 3: island.factory:collect 自治契约与 6 项离线矩阵
# ===========================================================================


def _make_factory_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int] = (64, 72, 92)) -> np.ndarray:
    """合成带 red_back_btn 的工厂面板帧。"""
    return synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=color)


def test_factory_collect_unit_contract_metadata_and_readonly_eligibility() -> None:
    """Slice 3a: island.factory:collect 声明一等自治任务单元、关注配置路径、WAVE 事实产出与纯只读资格评估。"""
    from backend.engine.modules.island.factory import (
        FACT_FACTORY_SNAPSHOT,
        IslandFactoryModule,
    )

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:collect")
    assert unit is not None
    assert not getattr(unit, "is_legacy_adapter", False)
    assert isinstance(unit, AutonomousTaskUnit)

    desc = unit.descriptor
    assert desc.task_id == "island.factory:collect"
    assert desc.leaves_clean_hud is True
    assert desc.preemptible is True
    assert ("island", "factory", "enabled") in desc.watched_config_paths
    assert ("island", "factory", "gain") in desc.watched_config_paths
    assert any(
        p.fact_key == FACT_FACTORY_SNAPSHOT and p.scope is FactScope.WAVE
        for p in desc.provides_facts
    )

    cfg_off = _default_cfg()
    cfg_off["island"]["factory"]["enabled"] = False
    view_off = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg_off,
    )
    assert unit.evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED

    cfg_on = _default_cfg()
    cfg_on["island"]["factory"]["enabled"] = True
    view_on = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg_on,
    )
    assert unit.evaluate_eligibility(view_on).status is TaskEligibilityStatus.RUNNABLE


def _build_factory_collect_scenario() -> TaskContractScenario:
    from backend.engine.modules.island.factory import (
        FACT_FACTORY_SNAPSHOT,
        IslandFactoryModule,
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    dirty_red_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(75, 55, 65))
    dirty_unknown_frame = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(45, 45, 55))

    def _base_cfg() -> dict[str, Any]:
        cfg = _default_cfg()
        cfg["island"]["factory"]["enabled"] = True
        cfg["island"]["factory"]["gain"] = True
        return cfg

    def _normal_flow() -> ContractCaseSetup:
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:collect")
        assert unit is not None

        ring = ["金属厂 2级", "材料厂 3级"]
        ui = {"screen": "hud", "step": 0, "claimed_metal": False}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['step']}_{'c' if ui['claimed_metal'] else 'u'}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
                ui["step"] += 1
            elif "claim_factory:" in label:
                ui["claimed_metal"] = True

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            title = ring[ui["step"] % len(ring)]
            if roi_name == "factory_title":
                return [OcrLine(title, 0.99)]
            if roi_name == "factory_claimable":
                if "金属厂" in title and not ui["claimed_metal"]:
                    return [OcrLine("可领取", 0.99)]
                return []
            if roi_name == "factory_detail":
                if "金属厂" in title:
                    qty = 15 if ui["claimed_metal"] else 14
                    return [OcrLine("粗铁", 0.99), OcrLine(f"库存: {qty}/50", 0.99)]
                return [OcrLine("布匹", 0.99), OcrLine("库存: 8/50", 0.99)]
            if roi_name == "factory_queue":
                return [OcrLine("粗铁 x1", 0.99)] if "金属厂" in title else []
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        def _check(h, _r) -> bool:
            fact = h.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
            return (
                isinstance(fact, dict)
                and "金属厂" in fact["factories"]
                and fact["factories"]["金属厂"].claimed_finished is True
                and h.ledger.stock.get("粗铁") == 15
            )

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=_check,
        )

    def _verified_noop() -> ContractCaseSetup:
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:collect")
        assert unit is not None

        ui = {"screen": "hud", "step": 0}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['step']}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
                ui["step"] += 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            if roi_name == "factory_title":
                return [OcrLine("金属厂 2级", 0.99)]
            if roi_name == "factory_detail":
                return [OcrLine("粗铁", 0.99), OcrLine("库存: 14/50", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        """点击 factory_claimable 后气泡仍残留且库存无任何增量：绝不虚报 claimed_finished / made_progress=True！"""
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:collect")
        assert unit is not None

        ui = {"screen": "hud", "step": 0}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['step']}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
                ui["step"] += 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            if roi_name == "factory_title":
                return [OcrLine("金属厂 2级", 0.99)]
            if roi_name == "factory_claimable":
                # 点击前后气泡完全不变
                return [OcrLine("可领取", 0.99)]
            if roi_name == "factory_detail":
                # 库存毫无增量
                return [OcrLine("粗铁", 0.99), OcrLine("库存: 14/50", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=False,
        )

    def _soft_preempt() -> ContractCaseSetup:
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:collect")
        assert unit is not None

        ring = ["金属厂 2级", "材料厂 3级"]
        ui = {"screen": "hud", "step": 0, "claimed": False, "preempt": False}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
            preempt_check_fn=lambda: bool(ui["preempt"]),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['step']}_{'c' if ui['claimed'] else 'u'}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "claim_factory:" in label:
                ui["claimed"] = True
                ui["preempt"] = True

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            title = ring[ui["step"] % len(ring)]
            if roi_name == "factory_title":
                return [OcrLine(title, 0.99)]
            if roi_name == "factory_claimable":
                return [OcrLine("可领取", 0.99)] if not ui["claimed"] else []
            if roi_name == "factory_detail":
                qty = 15 if ui["claimed"] else 14
                return [OcrLine("粗铁", 0.99), OcrLine(f"库存: {qty}/50", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: h.ledger.stock.get("粗铁") == 15,
        )

    def _dirty_exit_degraded() -> ContractCaseSetup:
        setup = _verified_noop()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"dirty": False}

        def _cap():
            base = orig_cap()
            if flag["dirty"]:
                return type(base)(
                    frame_bgr=dirty_red_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "close_factory_panel" in label:
                flag["dirty"] = True
            elif "hud_gate" in label or (x <= 120 and y >= 1500 and flag["dirty"]):
                flag["dirty"] = False

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _dirty_exit_breaker() -> ContractCaseSetup:
        setup = _verified_noop()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"stuck": False}

        def _cap():
            base = orig_cap()
            if flag["stuck"]:
                return type(base)(
                    frame_bgr=dirty_unknown_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="stuck_unknown",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "close_factory_panel" in label:
                flag["stuck"] = True

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _hard_interrupt() -> ContractCaseSetup:
        setup = _normal_flow()
        setup.harness.ctx.set_module_output("_island_stage1_camera_reset_done", True)

        def _trigger(h) -> None:
            h.bundle.clock.set_slice_hook(
                lambda: h.bundle.activity_monitor.trigger_human_input("mouse_move")
            )

        setup.trigger_hard_interrupt = _trigger
        return setup

    return TaskContractScenario(
        task_id="island.factory:collect",
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
        missing_facts=None,
        dirty_exit_escalation_degraded=_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_dirty_exit_breaker,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_factory_collect_contract_matrix(case_id: str) -> None:
    """Slice 3b: island.factory:collect 全量通过 6 项强制离线契约测试矩阵。"""
    run_contract_matrix_case(_build_factory_collect_scenario(), case_id)


# ===========================================================================
# Slice 4: island.factory:produce 自治契约、6 项矩阵与三项跨模块双向依赖回归
# ===========================================================================


def test_factory_produce_unit_contract_metadata_readonly_eligibility_and_zero_scheduler_backdoor() -> None:
    """Slice 4a: island.factory:produce 声明一等自治任务单元、硬依赖 snapshot + 软依赖 fixed_reduction、纯只读资格，且零 _scheduler 私有后门。"""
    import ast
    from pathlib import Path

    from backend.engine.modules.island import factory as factory_mod_py
    from backend.engine.modules.island import farm as farm_mod_py
    from backend.engine.modules.island.factory import (
        FACT_BASIC_FIXED_REDUCTION,
        FACT_FACTORY_SNAPSHOT,
        IslandFactoryModule,
    )

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:produce")
    assert unit is not None
    assert not getattr(unit, "is_legacy_adapter", False)
    assert isinstance(unit, AutonomousTaskUnit)

    desc = unit.descriptor
    assert desc.task_id == "island.factory:produce"
    assert desc.leaves_clean_hud is True
    assert desc.preemptible is True
    assert ("island", "factory", "enabled") in desc.watched_config_paths
    assert ("island", "factory", "produce") in desc.watched_config_paths
    assert any(
        r.fact_key == FACT_FACTORY_SNAPSHOT and r.hard is True
        for r in desc.requires_facts
    )
    assert any(
        r.fact_key == FACT_BASIC_FIXED_REDUCTION and r.hard is False
        for r in desc.requires_facts
    )

    cfg_off = _default_cfg()
    cfg_off["island"]["factory"]["enabled"] = False
    view_off = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg_off,
    )
    assert unit.evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED

    # ADR-0024：凡工厂总开关开启，即使旧档案残留 produce=False 也强锁定为 RUNNABLE
    cfg_legacy_false = _default_cfg()
    cfg_legacy_false["island"]["factory"]["enabled"] = True
    cfg_legacy_false["island"]["factory"]["produce"] = False
    view_legacy_false = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg_legacy_false,
    )
    assert unit.evaluate_eligibility(view_legacy_false).status is TaskEligibilityStatus.RUNNABLE

    cfg_on = _default_cfg()
    cfg_on["island"]["factory"]["enabled"] = True
    cfg_on["island"]["factory"]["produce"] = True
    view_on = EligibilityView(
        account_id=1,
        day_key="2025-12-16",
        now_ms=1_765_800_000_000,
        desired_config=cfg_on,
    )
    assert unit.evaluate_eligibility(view_on).status is TaskEligibilityStatus.RUNNABLE

    # AST 静态审计：farm.py 与 factory.py 彻底清零对 _scheduler 私有属性与私下级联唤醒的引用
    for mod_py in (farm_mod_py, factory_mod_py):
        src = Path(mod_py.__file__).read_text(encoding="utf-8")
        assert "_scheduler" not in src, f"{mod_py.__name__} 禁止访问私有属性 _scheduler"
        assert "reactivate_cycle_task" not in src, f"{mod_py.__name__} 禁止私下调用 reactivate_cycle_task"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "_scheduler"
                assert node.attr != "reactivate_cycle_task"


def _build_factory_produce_scenario() -> TaskContractScenario:
    from backend.engine.modules.island.factory import (
        FACT_BASIC_FIXED_REDUCTION,
        FACT_FACTORY_SNAPSHOT,
        IslandFactoryModule,
    )
    from backend.engine.pipeline_types import FactoryBuildingSnapshot

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    dirty_red_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(75, 55, 65))
    dirty_unknown_frame = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(45, 45, 55))

    def _base_cfg() -> dict[str, Any]:
        cfg = _default_cfg()
        cfg["island"]["factory"]["enabled"] = True
        cfg["island"]["factory"]["gain"] = True
        cfg["island"]["factory"]["produce"] = True
        cfg["island"]["factory"]["demandProduce"] = True
        cfg["island"]["factory"]["keepStock"] = 0
        cfg["island"]["factory"]["freshWaterStock"] = 0
        cfg["island"]["factory"]["seedRestock"] = False
        return cfg

    def _snapshot_material_free(free_slots: int = 6) -> dict[str, Any]:
        return {
            "factories": {
                "材料厂": FactoryBuildingSnapshot(
                    official_name="材料厂",
                    short_name="材料厂",
                    level=4,
                    claimed_finished=False,
                    stock={"布匹": 0},
                    in_progress={},
                    queue_occupied=6 - free_slots,
                    queue_capacity=6,
                    free_slots=free_slots,
                ),
            },
            "visited_buildings": ("材料厂",),
            "observed_instant_items": frozenset(),
            "free_slots_by_building": {"材料厂": free_slots},
        }

    def _normal_flow() -> ContractCaseSetup:
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:produce")
        assert unit is not None

        ui = {"screen": "hud", "step": 0}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['step']}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
                ui["step"] += 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            if roi_name == "factory_title":
                return [OcrLine("材料厂 4级", 0.99)]
            if roi_name == "factory_slot1_countdown":
                return [OcrLine("00:00:02", 0.99)]
            if roi_name == "factory_claimable":
                return [OcrLine("可领取", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"碎布": 500, "布匹": 0},
            inject_demands={"布匹": 2},
            inject_facts={
                FACT_FACTORY_SNAPSHOT: _snapshot_material_free(6),
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"total_fixed_reduction_secs": 1200, "predicted_instant_items": ["布匹"]},
                    "scope": FactScope.DAILY,
                },
            },
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: h.ledger.stock.get("布匹") == 2,
        )

    def _verified_noop() -> ContractCaseSetup:
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:produce")
        assert unit is not None

        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"碎布": 500, "布匹": 0},
            inject_facts={FACT_FACTORY_SNAPSHOT: _snapshot_material_free(0)},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        """点击生产按钮后既无倒计时也无气泡/队列/库存变化：达到连续无变化上限安全中止，严禁虚报 made_progress=True！"""
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:produce")
        assert unit is not None

        ui = {"screen": "hud", "step": 0}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['step']}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
                ui["step"] += 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            if roi_name == "factory_title":
                return [OcrLine("材料厂 4级", 0.99)]
            # 点击生产后既无倒计时、无气泡、无队列变化也无库存变化
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"碎布": 500, "布匹": 0},
            inject_demands={"布匹": 4},
            inject_facts={
                FACT_FACTORY_SNAPSHOT: _snapshot_material_free(6),
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"total_fixed_reduction_secs": 1200, "predicted_instant_items": ["布匹"]},
                    "scope": FactScope.DAILY,
                },
            },
            expect_degraded_on_false_positive=False,
        )

    def _missing_facts() -> ContractCaseSetup:
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:produce")
        assert unit is not None

        ui = {"screen": "hud", "phase": "collect", "step": 0}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['phase']}_{ui['step']}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["phase"] = "collect" if "collect" in label else "produce"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
                ui["step"] += 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            if roi_name == "factory_title":
                return [OcrLine("材料厂 4级", 0.99)]
            if roi_name == "factory_detail" and ui["phase"] == "collect":
                return [OcrLine("布匹", 0.99), OcrLine("库存: 0/50", 0.99)]
            if roi_name == "factory_slot1_countdown" and ui["phase"] == "produce":
                return [OcrLine("00:05:00", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"碎布": 500, "布匹": 0},
            inject_demands={"布匹": 1},
            expected_missing_facts=(FACT_FACTORY_SNAPSHOT,),
            expected_auto_ran_deps=("island.factory:collect",),
        )

    def _soft_preempt() -> ContractCaseSetup:
        mod = IslandFactoryModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.factory:produce")
        assert unit is not None

        ui = {"screen": "hud", "step": 0, "preempt": False}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_base_cfg(),
            preempt_check_fn=lambda: bool(ui["preempt"]),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap():
            base = orig_cap()
            img = fac_frame if ui["screen"] == "factory" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{ui['step']}" if ui["screen"] == "factory" else "hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_start_factory" in label:
                ui["screen"] = "factory"
                ui["step"] = 0
            elif "close_factory_panel" in label:
                ui["screen"] = "hud"
            elif "instant_claim:" in label:
                ui["preempt"] = True

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "factory":
                return []
            if roi_name == "factory_title":
                return [OcrLine("材料厂 4级", 0.99)]
            if roi_name == "factory_slot1_countdown":
                return [OcrLine("00:00:02", 0.99)]
            if roi_name == "factory_claimable":
                return [OcrLine("可领取", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"碎布": 500, "布匹": 0},
            inject_demands={"布匹": 2},
            inject_facts={
                FACT_FACTORY_SNAPSHOT: _snapshot_material_free(6),
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"total_fixed_reduction_secs": 1200, "predicted_instant_items": ["布匹"]},
                    "scope": FactScope.DAILY,
                },
            },
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: h.ledger.stock.get("布匹") == 1,
        )

    def _dirty_exit_degraded() -> ContractCaseSetup:
        setup = _normal_flow()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"dirty": False}

        def _cap():
            base = orig_cap()
            if flag["dirty"]:
                return type(base)(
                    frame_bgr=dirty_red_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "close_factory_panel" in label:
                flag["dirty"] = True
            elif x <= 120 and y >= 1500 and flag["dirty"]:
                flag["dirty"] = False

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _dirty_exit_breaker() -> ContractCaseSetup:
        setup = _normal_flow()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"stuck": False}

        def _cap():
            base = orig_cap()
            if flag["stuck"]:
                return type(base)(
                    frame_bgr=dirty_unknown_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="stuck_unknown",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "close_factory_panel" in label:
                flag["stuck"] = True

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _hard_interrupt() -> ContractCaseSetup:
        setup = _normal_flow()

        def _trigger(h) -> None:
            h.bundle.clock.set_slice_hook(
                lambda: h.bundle.activity_monitor.trigger_human_input("mouse_move")
            )

        setup.trigger_hard_interrupt = _trigger
        return setup

    return TaskContractScenario(
        task_id="island.factory:produce",
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
        missing_facts=_missing_facts,
        dirty_exit_escalation_degraded=_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_dirty_exit_breaker,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_factory_produce_contract_matrix(case_id: str) -> None:
    """Slice 4b: island.factory:produce 全量通过 6 项强制离线契约测试矩阵。"""
    run_contract_matrix_case(_build_factory_produce_scenario(), case_id)


@pytest.mark.asyncio
async def test_bidirectional_farm_seed_shortage_triggers_seed_factory_and_auto_wakes_replant(tmp_path) -> None:
    """额外回归 ①: 农田缺种子 -> 统一资源请求(waiting_resource) -> 选种厂秒产回写增量 -> 账本自动唤醒农田补种（零 _scheduler 私有属性访问）。"""
    from backend.engine.core.context import CycleContext
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FactRequirement,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
        TaskState,
    )
    from backend.engine.core.fact_store import FactStore
    from backend.engine.core.ledger import SharedResourceLedger
    from backend.engine.core.scheduler import TaskScheduler
    from backend.engine.modules.island.factory import IslandFactoryModule
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    farm_frame = _make_farm_panel_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    class _StubCornTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="island.cargo:berth_1",
            display_name="贸易泊位1桩",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P1,
            default_order=10,
            demand_source="trade",
            establishes_reservation=True,
            leaves_clean_hud=False,
            requires_facts=(
                FactRequirement(fact_key="island.factory:snapshot", hard=True),
                FactRequirement(fact_key="island.farm:plots", hard=False),
            ),
        )

        async def execute(
            self, ctx, *, entry: EntryVerificationResult, session=None
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            assert ctx.ledger is not None
            ctx.ledger.set_task_demands(self.descriptor.task_id, {"玉米": 10})
            return TaskExecutionDraft.waiting_resource(wait_summary="等待玉米")

    class _StubCornConsumer(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (_StubCornTask(),)

    ui = {
        "screen": "hud",
        "fac_phase": "collect",
        "empty": 2,
        "seeds": 0,
        "step": 0,
    }
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_cap = bundle.window.capture_frame
    orig_click = bundle.raw_input.click
    orig_drag = bundle.ports.input_driver.drag

    def _cap():
        base = orig_cap()
        if ui["screen"] == "farm":
            img, fid = farm_frame, f"farm_e{ui['empty']}_s{ui['seeds']}"
        elif ui["screen"] == "factory":
            img, fid = fac_frame, f"fac_{ui['fac_phase']}_{ui['step']}"
        else:
            img, fid = hud_frame, "hud"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_farm" in label or "farm:open" in label:
            ui["screen"] = "farm"
        elif "close_farm" in label or "farm:close" in label:
            ui["screen"] = "hud"
        elif "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["fac_phase"] = "collect" if "collect" in label else "produce"
            ui["step"] = 0
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["step"] += 1
        elif "instant_claim:" in label and "玉米种子" in label:
            ui["seeds"] += 1

    def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        orig_drag(sx, sy, ex, ey, **kwargs)
        if "farm_plant:" in str(kwargs.get("label") or "") and ui["seeds"] > 0 and ui["empty"] > 0:
            ui["seeds"] -= 1
            ui["empty"] -= 1

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] == "farm":
            if roi_name == "farm_header":
                return [OcrLine(f"农田 空地:{ui['empty']} 成熟:0", 0.99)]
            if roi_name == "farm_stock":
                return [OcrLine("玉米: 0", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"玉米种子: {ui['seeds']}", 0.99)]
        if ui["screen"] == "factory":
            if roi_name == "factory_title":
                return [OcrLine("选种厂 2级", 0.99)]
            if roi_name == "factory_detail" and ui["fac_phase"] == "collect":
                return [OcrLine("玉米种子", 0.99), OcrLine("库存: 0/50", 0.99)]
            if roi_name == "factory_slot1_countdown":
                return [OcrLine("00:00:02", 0.99)]
            if roi_name == "factory_claimable" and ui["fac_phase"] == "produce":
                return [OcrLine("可领取", 0.99)]
        return []

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]
    bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
    bundle.ocr._resolver = _ocr

    cfg = _default_cfg()
    cfg["island"]["cargo"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["farm"]["demandPriority"] = ["trade"]
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["keepStock"] = 0
    cfg["island"]["factory"]["seedRestock"] = False
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["demandPriority"] = ["trade"]

    reg = ModuleRegistry([IslandFarmModule(), IslandFactoryModule(), _StubCornConsumer()])
    proj = project_scheduling_config(cfg, module_registry=reg)
    fact_store = FactStore.with_builtin_providers(clock_fn=bundle.clock.now_ms)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)

    ledger.set_inventory_snapshot(
        stock={"绿洲原种": 3600},
        effective_instant_items={"玉米种子"},
    )
    sched = TaskScheduler(
        registry=reg,
        ledger=ledger,
        fact_store=fact_store,
        clock_fn=bundle.clock.now_ms,
    )
    store = StateStore(tmp_path / "bidir_seed.db")
    account = store.create_account(
        nickname="双向种子唤醒测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="bidir-seed-112",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=_default_cfg(),
        default_card_prefs={},
    )
    sink = EngineSink(store)
    ctx = CycleContext.for_snapshot(
        account_id=int(account["id"]),
        epoch="ep-bidir-seed",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
    )
    ctx.post_click_settle_s = 0.0
    ctx.fact_store = fact_store
    ctx.ledger = ledger
    await sched.hydrate(ctx)

    steps = await sched.drain_until_quiescent(ctx, max_steps=20)
    ids = [s.task_id for s in steps]

    # 农田补种先因缺种子发资源请求入 waiting_resource -> 选种厂秒产补齐玉米种子(+2) -> 账本自动唤醒农田补种第 2 次种下 2 块玉米！
    assert ids.count("island.farm:replant") == 2
    assert ids.count("island.factory:produce") == 1
    first_replant = next(s for s in steps if s.task_id == "island.farm:replant")
    assert first_replant.state_after is TaskState.WAITING
    assert first_replant.reason_after == "waiting_resource"
    assert ledger.stock.get("玉米种子") == 0
    assert ledger.in_progress.get("玉米") == 10
    assert sched.is_quiescent is True


def test_factory_produce_runs_safely_with_default_duration_when_calibration_degraded_or_disabled() -> None:
    """额外回归 ②: 每日减时校准降级或关闭时，工厂排产作为软依赖方按默认配方耗时安全入队而不被误阻塞。"""
    from backend.engine.modules.island.factory import (
        FACT_FACTORY_SNAPSHOT,
        IslandFactoryModule,
    )
    from backend.engine.pipeline_types import FactoryBuildingSnapshot

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:produce")
    assert unit is not None

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["keepStock"] = 0
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["seedRestock"] = False

    ui = {"screen": "hud", "step": 0}
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    # 模拟每日减时校准提供者已降级/不可用（未注入 island.basic:fixed_reduction）
    harness.fact_store.mark_provider_unavailable("island.basic:calibration", reason="degraded")

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"fac_{ui['step']}" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["step"] = 0
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["step"] += 1

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("材料厂 4级", 0.99)]
        if roi_name == "factory_slot1_countdown":
            # 无固定减时加成 -> 按默认配方耗时 00:05:00 长耗时入队
            return [OcrLine("00:05:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=4,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset(),
        "free_slots_by_building": {"材料厂": 6},
    }

    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,  # 即便 --no-deps，软依赖缺失也绝不拒跑！
            inject_stock={"碎布": 500, "布匹": 0},
            inject_demands={"布匹": 1},
            inject_facts={FACT_FACTORY_SNAPSHOT: snap},
        )
    )
    assert rep.ok is True, f"软依赖缺失不应阻塞工厂排产: {rep.error}"
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.pipeline_report.outcome.made_progress is True
    # 按默认耗时走长耗时入队而非错误秒产
    assert harness.ledger.in_progress.get("布匹") == 1
    assert harness.ledger.free_slots_by_building.get("材料厂") == 5


def test_factory_produce_shortage_submits_non_reserving_request_without_blocking_high_priority_order() -> None:
    """额外回归 ③: 工厂缺基础原料时发出非锁仓统一资源请求，不锁死高优订单预留库存，原料补齐后自动唤醒。"""
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
    )
    from backend.engine.modules.island.factory import (
        FACT_FACTORY_SNAPSHOT,
        IslandFactoryModule,
    )
    from backend.engine.pipeline_types import FactoryBuildingSnapshot

    class _StubHighPrioCargoTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="island.cargo:berth_1",
            display_name="贸易泊位1",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P1,
            default_order=10,
            demand_source="trade",
            establishes_reservation=True,
            leaves_clean_hud=False,
        )

        async def execute(
            self, ctx, *, entry: EntryVerificationResult, session=None
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(verified_noop=True, verified_noop_reason="stub")

    class _StubHighPrioCargo(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (_StubHighPrioCargoTask(),)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    reg = ModuleRegistry([IslandFactoryModule(), _StubHighPrioCargo()])
    unit = reg.get_task_unit("island.factory:produce")
    assert unit is not None

    cfg = _default_cfg()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    cfg["island"]["factory"]["keepStock"] = 0
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["seedRestock"] = False

    ui = {"screen": "hud", "step": 0}
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"fac_{ui['step']}" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["step"] = 0
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["step"] += 1

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] == "factory" and roi_name == "factory_title":
            return [OcrLine("材料厂 4级", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    # 高优 P1 贸易泊位已锁定 20 份碎布预留，同时需要 1 件布匹（需 20 份自由碎布，当前自由碎布 = 0）
    harness.ledger.set_inventory_snapshot(stock={"碎布": 20, "布匹": 0})
    harness.ledger.set_task_demands(
        "island.cargo:berth_1",
        {"碎布": 20, "布匹": 1},
        establishes_reservation=True,
    )

    snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=4,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset(),
        "free_slots_by_building": {"材料厂": 6},
    }

    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_facts={FACT_FACTORY_SNAPSHOT: snap},
        )
    )
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_RESOURCE

    # 验证工厂排产发出非锁仓统一资源请求，绝不侵占高优贸易订单的 20 份碎布预留！
    reqs = {r.task_id: r for r in harness.ledger.active_resource_requests()}
    assert "island.factory:produce" in reqs
    assert reqs["island.factory:produce"].establishes_reservation is False
    assert reqs["island.factory:produce"].demands.get("碎布", 0) >= 20
    assert harness.ledger.gap_plan is not None
    assert harness.ledger.gap_plan.reservations_by_source.get("island.cargo:berth_1") == {"碎布": 20}
    assert "island.factory:produce" not in harness.ledger.gap_plan.reservations_by_source
    assert harness.ledger.should_wake_requester("island.factory:produce") is False

    # 上游拾荒补齐 20 份碎布回写增量 -> 账本自动唤醒工厂排产，且高优贸易预留仍完好无损！
    harness.ledger.record_stock_delta({"碎布": 20})
    assert harness.ledger.should_wake_requester("island.factory:produce") is True
    assert harness.ledger.gap_plan.reservations_by_source.get("island.cargo:berth_1") == {"碎布": 20}
