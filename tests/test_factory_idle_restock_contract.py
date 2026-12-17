"""工单 #118（父规格 #116）：一等自治闲时补库任务 `island.factory:idle_restock` 契约矩阵与零耦合回归测试套件。

覆盖范围（ADR-0014 + ADR-0015）：
1. 静态契约元数据与纯只读资格评估 `evaluate_eligibility(EligibilityView)`；
2. ADR-0014 强制 6 项离线契约测试矩阵（含突破旧 10 件秒产节流的多轮次级反复补产消耗、全满 50 静默完结、
   进场失败与无跃迁假阳性拦截、无前置快照自盘点闭环与软复用免盘点、软抢占幂等撤退保增量、外层硬中断零额外点击）；
3. 调度器动态零硬编码发现、`P3 / order=130` 排在三大主动补采之后、绝不触发优先级继承、跨档软抢占即刻响应；
4. 集成态单向只读礼让（高优库存预留 + 挂起刚性缺口厂最后 1 空槽）与账本零外发 `ResourceRequest` / 零预留；
5. `island.factory:produce` 解耦验证（常规厂不再执行旧逐厂空闲兜底，刚性缺口与选种厂/兵工厂专属水位保持正常）；
6. `IslandFactoryModule.build_card(...)` 投影兼容与 `backend.vision.cli run-task island.factory:idle_restock` 离线闭环。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    EligibilityView,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.modules.island.factory import (
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
    FactoryIdleRestockTask,
    IslandFactoryModule,
)
from backend.engine.pipeline_types import FactoryBuildingSnapshot
from backend.engine.protocol import EngineSink
from backend.engine.recipe_dag import FACTORY_OFFICIAL_TO_SHORT
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.cli import main as cli_main
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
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


def _make_factory_panel_frame(
    store: VisionTemplateStore,
    color: tuple[int, int, int] = (64, 76, 96),
) -> np.ndarray:
    """合成非干净 HUD 的生产建筑面板帧。"""
    return synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=color)


# ===========================================================================
# 1. 静态契约元数据与纯只读资格评估
# ===========================================================================


def test_idle_restock_descriptor_contract_and_pure_eligibility() -> None:
    """校验 island.factory:idle_restock 一等自治描述符字段与纯只读资格评估边界。"""
    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None
    assert isinstance(unit, FactoryIdleRestockTask)
    assert isinstance(unit, AutonomousTaskUnit)
    assert not getattr(unit, "is_legacy_adapter", False)

    desc = unit.descriptor
    assert desc.task_id == "island.factory:idle_restock"
    assert desc.display_name == "闲时全厂补库"
    assert desc.role is TaskRole.STANDALONE
    assert desc.default_tier is PriorityTier.P3
    assert desc.default_order == 130
    assert desc.finish_scope is FinishScope.CYCLE
    assert desc.establishes_reservation is False
    assert desc.preemptible is True
    assert desc.min_dwell_s == 0.0
    assert desc.leaves_clean_hud is True
    assert desc.supplies_categories == ()
    assert desc.demand_source is None

    for path in (
        ("island", "factory", "enabled"),
        ("island", "factory", "produce"),
        ("island", "factory", "keepStock"),
        ("island", "factory", "disabledFactories"),
        ("island", "factory", "freshWaterStock"),
    ):
        assert path in desc.watched_config_paths

    # 仅声明软依赖，绝不声明硬前置事实（保证 --no-deps 100% 独立可跑）
    assert all(not r.hard for r in desc.requires_facts)
    req_keys = {r.fact_key for r in desc.requires_facts}
    assert FACT_FACTORY_SNAPSHOT in req_keys
    assert FACT_BASIC_FIXED_REDUCTION in req_keys
    assert FACT_HUD_BASIC_MATERIALS in req_keys

    def _eval(cfg: dict[str, Any]) -> TaskEligibility:
        return unit.evaluate_eligibility(
            EligibilityView(
                account_id=1,
                day_key="2026-12-16",
                now_ms=1_765_800_000_000,
                desired_config=cfg,
            )
        )

    # 1) 工厂总开关关闭 -> DISABLED
    c1 = _default_cfg()
    c1["island"]["factory"]["enabled"] = False
    c1["island"]["factory"]["produce"] = True
    c1["island"]["factory"]["keepStock"] = 50
    assert _eval(c1).status is TaskEligibilityStatus.DISABLED

    # 2) 工厂排产开关关闭 -> DISABLED
    c2 = _default_cfg()
    c2["island"]["factory"]["enabled"] = True
    c2["island"]["factory"]["produce"] = False
    c2["island"]["factory"]["keepStock"] = 50
    assert _eval(c2).status is TaskEligibilityStatus.DISABLED

    # 3) keepStock=0 且 freshWaterStock=0 -> 有效目标水位为 0 -> DISABLED
    c3 = _default_cfg()
    c3["island"]["factory"]["enabled"] = True
    c3["island"]["factory"]["produce"] = True
    c3["island"]["factory"]["keepStock"] = 0
    c3["island"]["factory"]["freshWaterStock"] = 0
    assert _eval(c3).status is TaskEligibilityStatus.DISABLED

    # 4) keepStock=0 但 freshWaterStock=20 且海水厂未禁用 -> RUNNABLE
    c4 = _default_cfg()
    c4["island"]["factory"]["enabled"] = True
    c4["island"]["factory"]["produce"] = True
    c4["island"]["factory"]["keepStock"] = 0
    c4["island"]["factory"]["freshWaterStock"] = 20
    c4["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]
    assert _eval(c4).status is TaskEligibilityStatus.RUNNABLE

    # 5) 全部常规生产建筑均被禁用（即便选种厂/兵工厂未禁用）-> DISABLED
    c5 = _default_cfg()
    c5["island"]["factory"]["enabled"] = True
    c5["island"]["factory"]["produce"] = True
    c5["island"]["factory"]["keepStock"] = 50
    c5["island"]["factory"]["freshWaterStock"] = 50
    c5["island"]["factory"]["disabledFactories"] = [
        short
        for official, short in FACTORY_OFFICIAL_TO_SHORT.items()
        if official not in ("选种厂", "兵工厂")
    ]
    assert _eval(c5).status is TaskEligibilityStatus.DISABLED

    # 6) 正常开启常规厂与水位 -> RUNNABLE
    c6 = _default_cfg()
    c6["island"]["factory"]["enabled"] = True
    c6["island"]["factory"]["produce"] = True
    c6["island"]["factory"]["keepStock"] = 50
    assert _eval(c6).status is TaskEligibilityStatus.RUNNABLE


# ===========================================================================
# 2. ADR-0014 强制 6 项离线契约测试矩阵
# ===========================================================================


def _build_idle_restock_ring_harness(
    tpl_store: VisionTemplateStore,
    *,
    ring: list[tuple[str, int]],
    initial_stock: dict[str, int],
    initial_in_progress: dict[str, dict[str, int]] | None = None,
    instant_items: set[str] | None = None,
    keep_stock: int = 20,
    fresh_water_stock: int = 0,
    preempt_after_crafts: int | None = None,
    force_no_change: bool = False,
    force_entry_empty_title: bool = False,
    max_rounds: int = 6,
) -> tuple[FactoryIdleRestockTask, ModuleRegistry, Any, dict[str, Any]]:
    """构造可完整模拟多厂 < / > 环状巡检、秒产/入队、软抢占与假阳性测试的离线工厂交互夹具。"""
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    class _CustomFactoryMod(IslandFactoryModule):
        def __init__(self) -> None:
            super().__init__()
            self._idle_restock_unit = FactoryIdleRestockTask(max_rounds=max_rounds)
            self._units = (
                self._collect_unit,
                self._produce_unit,
                self._idle_restock_unit,
            )

    mod = _CustomFactoryMod()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert isinstance(unit, FactoryIdleRestockTask)

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = keep_stock
    cfg["island"]["factory"]["freshWaterStock"] = fresh_water_stock
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    inst_set = set(instant_items or ())
    state: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "stock": dict(initial_stock),
        "queue_by_bldg": {
            b: dict((initial_in_progress or {}).get(b, {})) for b, _ in ring
        },
        "selected_item": "",
        "last_produced_item": "",
        "craft_count": 0,
        "ring_steps": 0,
        "preempt": False,
        "dirty_mode": None,  # None | "dirty_red" | "stuck_unknown"
    }

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        preempt_check_fn=lambda: bool(state["preempt"]),
    )

    dirty_red_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=True, bg_color_bgr=(75, 55, 65)
    )
    dirty_unknown_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(45, 45, 55)
    )

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        if state["dirty_mode"] == "dirty_red":
            img, fid = dirty_red_frame, "dirty_red"
        elif state["dirty_mode"] == "stuck_unknown":
            img, fid = dirty_unknown_frame, "stuck_unknown"
        elif state["screen"] == "factory":
            img = fac_frame
            fid = f"fac_r{state['ring_idx']}_c{state['craft_count']}_{state['selected_item']}"
        else:
            img, fid = hud_frame, "hud"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(
        x: float,
        y: float,
        *,
        safe_radius_px: float | None = None,
        label: str = "",
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            state["screen"] = "factory"
            state["ring_idx"] = 0
            state["selected_item"] = ""
            state["last_produced_item"] = ""
        elif "close_factory_panel" in label:
            if state["dirty_mode"] is None:
                state["screen"] = "hud"
        elif state["dirty_mode"] == "dirty_red" and x <= 120 and y >= 1500:
            state["dirty_mode"] = None
            state["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            state["ring_idx"] = (state["ring_idx"] + 1) % max(1, len(ring))
            state["ring_steps"] += 1
            state["selected_item"] = ""
            state["last_produced_item"] = ""
        elif "select_recipe:" in label:
            parts = label.split(":")
            state["selected_item"] = parts[-1] if parts else ""
            state["last_produced_item"] = ""
        elif ":produce:" in label:
            parts = label.split(":")
            item = parts[-1] if parts else state["selected_item"]
            bldg = ring[state["ring_idx"]][0]
            if not force_no_change:
                state["last_produced_item"] = item
                node = harness.ctx.recipes.get(item)
                if node is not None:
                    for ing_name, req_qty in node.ingredients:
                        if req_qty > 0:
                            state["stock"][ing_name] = max(
                                0, state["stock"].get(ing_name, 0) - req_qty
                            )
                if item in inst_set:
                    state["stock"][item] = state["stock"].get(item, 0) + 1
                else:
                    qmap = state["queue_by_bldg"].setdefault(bldg, {})
                    qmap[item] = qmap.get(item, 0) + 1
                state["craft_count"] += 1
                if (
                    preempt_after_crafts is not None
                    and state["craft_count"] >= preempt_after_crafts
                ):
                    state["preempt"] = True

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if state["screen"] != "factory":
            return []
        bldg_name, bldg_lv = ring[state["ring_idx"]]
        if roi_name == "factory_title":
            if force_entry_empty_title:
                return []
            return [OcrLine(f"{bldg_name} {bldg_lv}级", 0.99)]
        if roi_name == "factory_detail":
            lines: list[OcrLine] = []
            for item_name, node in harness.ctx.recipes.items():
                if (
                    node.category == "crafted"
                    and node.building_official == bldg_name
                    and (node.unlock_level is None or node.unlock_level <= bldg_lv)
                ):
                    lines.append(OcrLine(f"{item_name}: {state['stock'].get(item_name, 0)}", 0.99))
            return lines
        if roi_name == "factory_recipe_detail":
            sel = state["selected_item"]
            if sel:
                cur = state["stock"].get(sel, 0)
                return [OcrLine(sel, 0.99), OcrLine(f"库存: {cur}/50", 0.99)]
            return []
        if roi_name == "factory_queue":
            qmap = state["queue_by_bldg"].get(bldg_name, {})
            return [OcrLine(f"{k}: {v}", 0.99) for k, v in qmap.items() if v > 0]
        if roi_name == "factory_slot1_countdown":
            if force_no_change:
                return []
            prod = state["last_produced_item"]
            if not prod:
                return []
            return [OcrLine("00:00:02", 0.99)] if prod in inst_set else [OcrLine("00:15:00", 0.99)]
        if roi_name == "factory_claimable":
            if force_no_change:
                return []
            prod = state["last_produced_item"]
            if prod and prod in inst_set:
                return [OcrLine("可领取", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    return unit, reg, harness, state


def _build_factory_idle_restock_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()

    def _normal_flow() -> ContractCaseSetup:
        # 两阶段排产：海水提取厂 1级(淡水, depth=0) -> 金属厂 1级(粗铁 <- 4淡水 + 40废金属, depth=1)
        # keepStock=20 -> 粗铁总需 20*4=80 淡水 + 自身20 = 100 淡水，Phase 1 秒产乒乓受 4 轮上限约束：
        # 淡水补满 -> 粗铁消耗 -> 再补满 -> 再消耗，最终双方收敛至 20，验证彻底废除旧 MAX_IDLE_INSTANT_PER_BUILDING=10 节流！
        ring = [("海水提取厂", 1), ("金属厂", 1)]
        init_stock = {
            "木材": 10_000,
            "塑料": 10_000,
            "废金属": 10_000,
            "淡水": 0,
            "粗铁": 0,
        }
        unit, reg, harness, _state = _build_idle_restock_ring_harness(
            tpl_store,
            ring=ring,
            initial_stock=init_stock,
            instant_items={"淡水", "粗铁"},
            keep_stock=20,
        )

        def _post_check(h, _rep) -> bool:
            # 统一稳态闭环：按拓扑先上游后下游执行秒产乒乓（淡水补满 -> 粗铁消耗 -> 再补满 -> 再消耗 -> 补足 20），
            # 3 轮即收敛且淡水与粗铁均回到 keepStock=20 目标水位；全程零 ResourceRequest
            out = h.ctx.get_module_output("island.factory:idle_restock")
            assert isinstance(out, dict)
            assert 1 <= out["rounds_executed"] <= 4
            assert out["instant_restocked"]["淡水"] == 100
            assert out["instant_restocked"]["粗铁"] == 20
            assert h.ledger.stock["淡水"] == 20
            assert h.ledger.stock["粗铁"] == 20
            assert h.ledger.active_resource_requests() == ()
            return True

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock=init_stock,
            inject_facts={
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1800,
                        "predicted_instant_items": ["淡水", "粗铁"],
                    },
                    "scope": FactScope.DAILY,
                },
            },
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=_post_check,
        )

    def _verified_noop() -> ContractCaseSetup:
        # 全厂已解锁常规制作材料均已满 50 -> 已验真无事可做静默完结，绝不误报降级
        ring = [("海水提取厂", 1), ("材料厂", 1)]
        init_stock = {"木材": 1000, "塑料": 1000, "碎布": 1000, "淡水": 50, "布匹": 50}
        unit, reg, harness, _state = _build_idle_restock_ring_harness(
            tpl_store,
            ring=ring,
            initial_stock=init_stock,
            instant_items={"淡水", "布匹"},
            keep_stock=50,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock=init_stock,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        # 点击生产按钮后既无倒计时也无气泡/队列/库存变化 -> 拦截假阳性，绝不判 made_progress=True
        ring = [("材料厂", 1)]
        init_stock = {"碎布": 1000, "布匹": 0}
        unit, reg, harness, _state = _build_idle_restock_ring_harness(
            tpl_store,
            ring=ring,
            initial_stock=init_stock,
            instant_items={"布匹"},
            keep_stock=20,
            force_no_change=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock=init_stock,
            inject_facts={
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1200,
                        "predicted_instant_items": ["布匹"],
                    },
                    "scope": FactScope.DAILY,
                },
            },
            expect_degraded_on_false_positive=False,
        )

    def _soft_preempt() -> ContractCaseSetup:
        # 第 3 次秒产完成后收到跨档软抢占 -> 安全检查点立刻收手、幂等撤退回干净 HUD 且保留已补库存 +3
        ring = [("材料厂", 1)]
        init_stock = {"碎布": 2000, "布匹": 0}
        unit, reg, harness, _state = _build_idle_restock_ring_harness(
            tpl_store,
            ring=ring,
            initial_stock=init_stock,
            instant_items={"布匹"},
            keep_stock=25,
            preempt_after_crafts=3,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock=init_stock,
            inject_facts={
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1200,
                        "predicted_instant_items": ["布匹"],
                    },
                    "scope": FactScope.DAILY,
                },
            },
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: (
                h.ledger.stock.get("布匹") == 3
                and h.ledger.active_resource_requests() == ()
            ),
        )

    def _dirty_exit_degraded() -> ContractCaseSetup:
        setup = _normal_flow()
        orig_click = setup.harness.bundle.raw_input.click
        orig_cap = setup.harness.bundle.window.capture_frame
        dirty_red = synthesize_non_hud_frame(
            tpl_store, with_red_back=True, bg_color_bgr=(75, 55, 65)
        )
        flag = {"dirty": False}

        def _cap():
            base = orig_cap()
            if flag["dirty"]:
                return type(base)(
                    frame_bgr=dirty_red,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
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
        orig_click = setup.harness.bundle.raw_input.click
        orig_cap = setup.harness.bundle.window.capture_frame
        dirty_unknown = synthesize_non_hud_frame(
            tpl_store, with_red_back=False, bg_color_bgr=(45, 45, 55)
        )
        flag = {"stuck": False}

        def _cap():
            base = orig_cap()
            if flag["stuck"]:
                return type(base)(
                    frame_bgr=dirty_unknown,
                    timestamp_s=base.timestamp_s,
                    frame_id="stuck_unknown",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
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
        task_id="island.factory:idle_restock",
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
        missing_facts=None,  # 零硬依赖，矩阵 #4 自动验证 --no-deps 与默认模式均可独立自盘点运行
        dirty_exit_escalation_degraded=_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_dirty_exit_breaker,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_factory_idle_restock_contract_matrix(case_id: str) -> None:
    """ADR-0014 强制 6 项离线契约测试矩阵全量通过。"""
    run_contract_matrix_case(_build_factory_idle_restock_scenario(), case_id)


def test_idle_restock_entry_verification_failure_blocks_execute_and_degrades() -> None:
    """进场标题 OCR 识别失败时严禁进入 execute，立即降级为 DEGRADED 且 made_progress=False。"""
    tpl_store = VisionTemplateStore()
    unit, reg, harness, state = _build_idle_restock_ring_harness(
        tpl_store,
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 500, "布匹": 0},
        keep_stock=20,
        force_entry_empty_title=True,
    )
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 500, "布匹": 0},
        )
    )
    assert rep.ok is False
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.evidence.entry_verified is False
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep.pipeline_report.outcome.made_progress is False
    assert state["craft_count"] == 0


def test_idle_restock_soft_reuses_fresh_factory_snapshot_without_full_ring_rescan() -> None:
    """同波次已有新鲜 FACT_FACTORY_SNAPSHOT 时软复用快照免重复全环盘点，直接切目标厂补库。"""
    tpl_store = VisionTemplateStore()
    ring = [("材料厂", 1), ("海水提取厂", 1)]
    init_stock = {"碎布": 2000, "木材": 1000, "塑料": 1000, "布匹": 0, "淡水": 50}
    unit, reg, harness, state = _build_idle_restock_ring_harness(
        tpl_store,
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=15,
    )
    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "海水提取厂": FactoryBuildingSnapshot(
                official_name="海水提取厂",
                short_name="海水厂",
                level=1,
                stock={"淡水": 50},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂", "海水提取厂"),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6, "海水提取厂": 6},
    }
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.made_progress is True
    # 起点即在材料厂且复用了新鲜快照，淡水已满 50 -> 零次 < / > 切厂，直接连搓 15 件布匹突破旧 10 件节流！
    assert state["ring_steps"] == 0
    assert harness.ledger.stock["布匹"] == 15
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert out["reused_snapshot"] is True
    assert out["instant_restocked"]["布匹"] == 15


# ===========================================================================
# 3. 调度器动态发现、P3 末位顺序、绝不继承优先级与跨档即刻软抢占
# ===========================================================================


@pytest.mark.asyncio
async def test_scheduler_auto_discovers_idle_restock_at_p3_after_gatherers_never_inherits_and_preempts(
    tmp_path: Path,
) -> None:
    """校验默认注册表自动发现 island.factory:idle_restock：
    - 角色 STANDALONE / 默认 P3 / order=130 严格排在三大主动补采之后；
    - 存在高优 P1 订单制作缺口时绝不触发优先级继承抬档；
    - 运行期间 P0/P1/P2 任务就绪即刻触发软抢占（min_dwell_s=0.0）。
    """
    reg = build_default_module_registry()
    desc = reg.get_task("island.factory:idle_restock")
    assert desc is not None
    assert desc.role is TaskRole.STANDALONE
    assert desc.default_tier is PriorityTier.P3
    assert desc.default_order == 130

    cfg = _default_cfg()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["gather"]["salvage"] = True
    cfg["gather"]["fishing"] = True
    cfg["gather"]["diving"] = True
    cfg["battle"]["trial"]["enabled"] = False
    cfg["welfare"]["dailyTask"] = False
    cfg["welfare"]["dailyActivity"] = False
    cfg["welfare"]["weeklyActivity"] = False
    cfg["welfare"]["mainTask"] = False
    cfg["welfare"]["otherRewards"] = False
    cfg["welfare"]["redeemCode"] = False
    cfg["battle"]["stage"]["afk"]["enabled"] = False
    cfg["island"]["building"]["enabled"] = False
    cfg["gather"]["floater"] = False
    cfg["island"]["farm"]["enabled"] = False
    cfg["island"]["resident"]["enabled"] = False
    cfg["guild"]["enabled"] = False

    proj = project_scheduling_config(cfg, module_registry=reg)
    store = StateStore(tmp_path / "sched_idle.db")
    acc = store.create_account(
        nickname="调度验证号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="sched-idle-118",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    clock_ms = 1_765_800_000_000
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    scheduler = TaskScheduler(registry=reg, ledger=ledger, clock_fn=lambda: clock_ms)
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-sched-118",
        desired_config=cfg,
        projection=proj,
        sink=EngineSink(store),
        now_ms=clock_ms,
        clock_fn=lambda: clock_ms,
    )
    ctx.ledger = ledger
    await scheduler.hydrate(ctx)
    scheduler.mark_ledger_fresh()

    # 注入高优 P1 贸易订单缺口（布匹 x5）
    ledger.set_inventory_snapshot(stock={"碎布": 500, "布匹": 0}, in_progress={})
    ledger.set_task_demands("island.cargo:berth_1", {"布匹": 5})

    # factory:produce 承接缺口继承抬升至 P1；idle_restock 绝不继承，始终钉在 P3！
    prod_view = scheduler.get_task_view("island.factory:produce")
    idle_view = scheduler.get_task_view("island.factory:idle_restock")
    assert prod_view.effective_tier is PriorityTier.P1
    assert prod_view.inherited_from is not None
    assert idle_view.configured_tier is PriorityTier.P3
    assert idle_view.effective_tier is PriorityTier.P3
    assert idle_view.inherited_from is None

    # 清除高优需求，检验 P3 内顺位严格排在 salvage(100) / fishing(110) / diving(120) 之后
    ledger.revoke_task_demands("island.cargo:berth_1")
    snap = scheduler.build_scheduler_snapshot(now_ms=clock_ms)
    p3_ids = [
        t["taskId"]
        for t in snap["tasks"]
        if t["effectiveTier"] == "P3" and t["state"] == "ready"
    ]
    assert p3_ids.index("island.gather.salvage:collect") < p3_ids.index("island.factory:idle_restock")
    assert p3_ids.index("island.gather.fishing:collect") < p3_ids.index("island.factory:idle_restock")
    assert p3_ids.index("island.gather.diving:collect") < p3_ids.index("island.factory:idle_restock")

    # 模拟 idle_restock 进入 running 时 P2 任务处于 ready -> 零驻留防抖即刻触发软抢占
    slot = scheduler._slots["island.factory:idle_restock"]
    slot.is_running = True
    slot.running_started_at_ms = clock_ms
    slot.dwell_started_at_ms = clock_ms
    assert scheduler.should_preempt_running(now_ms=clock_ms) is True

    # 停机态静态调度快照同样通过原生 AutonomousTaskUnit 零硬编码动态发现 idle_restock
    from backend.engine.core.task_control import build_static_scheduler_snapshot

    static_on = build_static_scheduler_snapshot(
        desired_config=cfg,
        daily_ledger={},
        runtime_state={},
        now_ms=clock_ms,
        registry=reg,
        projection=proj,
    )
    static_on_ids = [t["taskId"] for t in static_on["tasks"]]
    assert "island.factory:idle_restock" in static_on_ids
    assert static_on_ids.index("island.gather.diving:collect") < static_on_ids.index("island.factory:idle_restock")

    cfg_zero_stock = dict(cfg)
    cfg_zero_stock["island"] = dict(cfg["island"])
    cfg_zero_stock["island"]["factory"] = dict(cfg["island"]["factory"])
    cfg_zero_stock["island"]["factory"]["keepStock"] = 0
    cfg_zero_stock["island"]["factory"]["freshWaterStock"] = 0
    proj_zero = project_scheduling_config(cfg_zero_stock, module_registry=reg)
    static_off = build_static_scheduler_snapshot(
        desired_config=cfg_zero_stock,
        daily_ledger={},
        runtime_state={},
        now_ms=clock_ms,
        registry=reg,
        projection=proj_zero,
    )
    assert "island.factory:idle_restock" not in [t["taskId"] for t in static_off["tasks"]]


# ===========================================================================
# 4. 集成态只读礼让（预留库存 + 挂起刚性缺口最后 1 空槽）且零外发资源请求
# ===========================================================================


def test_idle_restock_readonly_courteous_yield_and_zero_ledger_requests() -> None:
    """集成态下只读礼让高优库存预留与挂起刚性缺口厂最后 1 空槽，且账本零新增 ResourceRequest / 预留。"""
    tpl_store = VisionTemplateStore()
    ring = [("海产厨房", 2)]
    # 烤鱼(鱼x1 + 木材x5) 非秒产，当前空闲 3 槽；海藻酒(海藻x6 + 酒精x1) 为挂起刚性缺口 -> 礼让最后 1 空槽最多只排 2 槽！
    # 同时有高优订单预留 鱼=10（总库存 鱼=12 -> 自由 鱼=2），绝不抽干高优预留的 10 条鱼！
    init_stock = {
        "鱼": 12,
        "木材": 500,
        "海藻": 50,
        "玻璃": 50,
        "酒精": 0,
        "烤鱼": 0,
        "海藻汁": 50,
        "海藻酒": 0,
    }
    unit, reg, harness, _state = _build_idle_restock_ring_harness(
        tpl_store,
        ring=ring,
        initial_stock=init_stock,
        initial_in_progress={"海产厨房": {"烤鱼": 3}},  # 已占 3 槽，剩 3 空槽
        instant_items=set(),
        keep_stock=20,
    )

    class _StubHighPrioTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="island.cargo:berth_1",
            display_name="贸易1号泊位",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P1,
            default_order=10,
            demand_source="trade",
            establishes_reservation=True,
            leaves_clean_hud=False,
        )

        async def execute(self, ctx, entry, *, session=None) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(finish_scope=FinishScope.CYCLE)

    class _StubHighPrioOrder(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (_StubHighPrioTask(),)

    reg.register(_StubHighPrioOrder())
    harness.ctx.desired_config["island"]["cargo"] = True
    harness.ctx.desired_config["island"]["factory"]["demandProduce"] = True
    harness.ctx.desired_config["island"]["factory"]["demandPriority"] = ["trade"]
    harness.ctx.projection = project_scheduling_config(
        harness.ctx.desired_config, module_registry=reg
    )
    harness.ledger = SharedResourceLedger(
        registry=reg,
        projection=harness.ctx.projection,
        desired_config=harness.ctx.desired_config,
    )
    harness.ctx.ledger = harness.ledger
    harness.ledger.set_inventory_snapshot(
        stock=init_stock,
        in_progress={"烤鱼": 3},
        free_slots_by_building={"海产厨房": 3},
    )
    # 登记高优订单：预留 10 条鱼，并对海产厨房挂起刚性缺口 海藻酒 x2（缺酒精无法直接生产）
    harness.ledger.set_task_demands("island.cargo:berth_1", {"鱼": 10, "海藻酒": 2})
    reqs_before = [r.task_id for r in harness.ledger.active_resource_requests()]
    assert reqs_before == ["island.cargo:berth_1"]

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.made_progress is True

    # 剩 3 空槽中留出最后 1 空槽给挂起刚性缺口厂 -> 至多排 2 槽烤鱼；同时鱼剩 10 严守高优预留零抽干！
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert out["long_restocked"] == {"烤鱼": 2}
    assert harness.ledger.stock["鱼"] == 10
    assert harness.ledger.free_slots_by_building["海产厨房"] == 1

    # 账本零新增资源请求、零新增库存预留归属 idle_restock
    reqs_after = [r.task_id for r in harness.ledger.active_resource_requests()]
    assert reqs_after == ["island.cargo:berth_1"]
    assert not harness.ledger.has_active_declaration("island.factory:idle_restock")
    assert "island.factory:idle_restock" not in harness.ledger.gap_plan.reservations_by_source


# ===========================================================================
# 5. island.factory:produce 解耦常规厂旧空闲兜底（保留刚性缺口与选种/兵工专属水位）
# ===========================================================================


def test_factory_produce_decoupled_from_regular_idle_fallback_keeps_mandatory_and_special_buildings() -> None:
    """验证 island.factory:produce：
    - 常规厂（材料厂、海水提取厂）在无刚性订单缺口时不再执行旧逐厂空闲兜底（秒产与长耗时均不兜底）；
    - 常规厂刚性订单缺口仍正常排产；
    - 选种厂与兵工厂专属水位保护逻辑保持完整。
    """
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    produce_unit = reg.get_task_unit("island.factory:produce")
    assert produce_unit is not None

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["freshWaterStock"] = 20
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStockMin"] = 2
    cfg["island"]["factory"]["seedStock"] = {"小麦种子": 3, "玉米种子": 0}
    cfg["island"]["factory"]["arsenalStock"] = {
        "耐火砖": 2,
        "高温合金": 0,
        "炮弹": 0,
        "压电陶瓷": 0,
        "碳纤维": 0,
        "液态金属": 0,
    }
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = False
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["seedFactory"] = True

    ring = ["材料厂 3级", "海水提取厂 3级", "选种厂 2级", "兵工厂 2级"]
    ui = {"screen": "hud", "idx": 0, "last_item": ""}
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
            frame_id=f"fac_{ui['idx']}" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["idx"] = 0
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["idx"] = (ui["idx"] + 1) % len(ring)
            ui["last_item"] = ""
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine(ring[ui["idx"]], 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:00:02", 0.99)] if ui["last_item"] == "布匹" else [OcrLine("00:30:00", 0.99)]
        if roi_name == "factory_claimable" and ui["last_item"] == "布匹":
            return [OcrLine("可领取", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂", short_name="材料厂", level=3, stock={"布匹": 0}, free_slots=6
            ),
            "海水提取厂": FactoryBuildingSnapshot(
                official_name="海水提取厂", short_name="海水厂", level=3, stock={"淡水": 0}, free_slots=6
            ),
            "选种厂": FactoryBuildingSnapshot(
                official_name="选种厂", short_name="种子厂", level=2, stock={"小麦种子": 1}, free_slots=6
            ),
            "兵工厂": FactoryBuildingSnapshot(
                official_name="兵工厂", short_name="军工厂", level=2, stock={"耐火砖": 0}, free_slots=6
            ),
        },
        "visited_buildings": ("材料厂", "海水提取厂", "选种厂", "兵工厂"),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6, "海水提取厂": 6, "选种厂": 6, "兵工厂": 6},
    }
    init_stock = {
        "布匹": 0,
        "淡水": 0,
        "小麦种子": 1,
        "耐火砖": 0,
        "碎布": 2000,
        "木材": 2000,
        "塑料": 2000,
        "绿洲原种": 100_000,
        "粗铁": 50,
        "铁钉": 50,
        "红砖": 50,
        "水泥": 50,
    }
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            produce_unit,
            harness.ctx,
            inject_stock=init_stock,
            inject_demands={"布匹": 3},  # 仅给材料厂 3 件刚性缺口，海水厂无刚性缺口
            inject_facts={
                FACT_FACTORY_SNAPSHOT: snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1200,
                        "predicted_instant_items": ["布匹"],
                    },
                    "scope": FactScope.DAILY,
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    bmap = out["buildings"]
    # 1. 材料厂：只搓刚性缺口 3 件布匹，绝不再执行旧 10 件空闲秒产兜底！
    assert bmap["材料厂"].instant_mandatory_crafted == {"布匹": 3}
    assert bmap["材料厂"].instant_idle_crafted == {}
    assert bmap["材料厂"].long_idle_queued == {}
    assert harness.ledger.stock["布匹"] == 3
    # 2. 海水提取厂（常规厂）：无刚性缺口 -> 绝不再执行旧淡水空闲兜底！
    assert bmap["海水提取厂"].instant_idle_crafted == {}
    assert bmap["海水提取厂"].long_idle_queued == {}
    # 3. 选种厂与兵工厂：保留专属水位保护逻辑
    assert bmap["选种厂"].long_idle_queued == {"小麦种子": 2}
    assert bmap["兵工厂"].long_idle_queued.get("耐火砖", 0) == 2


# ===========================================================================
# 6. 工厂卡片投影兼容与 CLI run-task 离线闭环
# ===========================================================================


def test_factory_card_projects_idle_restock_summary_and_preserves_contract() -> None:
    """IslandFactoryModule.build_card 兼容展示 idle_restock 本波补库统计，不破坏既有卡片结构契约。"""
    mod = IslandFactoryModule()
    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    proj = project_scheduling_config(cfg)
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-card-118",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        daily_ledger={},
        runtime_state={},
        now_ms=1_765_800_000_000,
    )
    ctx.executed_tasks.append("island.factory:idle_restock")
    ctx.set_module_output(
        "island.factory:idle_restock",
        {
            "instant_restocked": {"淡水": 30, "粗铁": 12},
            "long_restocked": {"烤鱼": 3},
            "rounds_executed": 2,
            "reused_snapshot": False,
            "visited_buildings": ["海水提取厂", "金属厂", "海产厨房"],
            "blocked_items": [],
            "total_restocked": 45,
        },
    )
    card = mod.build_card(ctx)
    assert card.card_name == "工厂"
    assert card.overview is not None
    assert card.overview["kind"] == "factory"
    assert card.overview["summary"]["idleRestockedTotal"] == 45
    assert [t["id"] for t in card.tables] == ["factory_net_gaps", "factory_instant_items"]
    assert card.latest is not None
    assert "45" in card.latest["title"] or "闲时补库" in card.latest["title"]


def test_cli_run_task_idle_restock_dry_run_and_no_deps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """校验 `python -m backend.vision.cli run-task island.factory:idle_restock` 参数解析与离线运行链路。"""
    from backend.engine.core.window_mutex import FakeWindowLockProbe

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    db_path = tmp_path / "cli_idle_restock.db"
    prod_store = StateStore(db_path)
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 20
    acc = prod_store.create_account(
        nickname="闲时补库CLI测试号",
        channel="微信",
        server_name="1区",
        server_no="1",
        account_code="cli-idle-restock-118",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    acc_id = int(acc["id"])
    probe = FakeWindowLockProbe(occupied=False)

    # 1) --dry-run --no-deps：进场验真后零业务点击撤退
    ui = {"screen": "hud"}
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    orig_cap = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _cap():
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame if ui["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=ui["screen"],
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] == "factory" and roi_name == "factory_title":
            return [OcrLine("材料厂 1级", 0.99)]
        return []

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]
    bundle.ocr._resolver = _ocr

    rc = cli_main(
        [
            "run-task",
            "island.factory:idle_restock",
            "--dry-run",
            "--no-deps",
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--json",
        ],
        ports=bundle.ports,
        window_lock_probe=probe,
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["ok"] is True
    assert payload["taskId"] == "island.factory:idle_restock"
    assert payload["dryRun"] is True
    assert payload["noDeps"] is True
    assert payload["actionAudit"]["businessClickCount"] == 0
    assert payload["entryResult"]["verified"] is True

    # 2) 非 dry-run + --no-deps + --inject-stock 真实离线执行（验证无需任何前置事实独立完成补库）
    ui_live = {"screen": "hud", "crafted": 0}
    bundle_live = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    orig_cap2 = bundle_live.window.capture_frame
    orig_click2 = bundle_live.raw_input.click

    def _cap2():
        base = orig_cap2()
        return type(base)(
            frame_bgr=fac_frame if ui_live["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"{ui_live['screen']}_{ui_live['crafted']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click2(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click2(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui_live["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui_live["screen"] = "hud"
        elif ":produce:" in label:
            ui_live["crafted"] += 1

    def _ocr2(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui_live["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("材料厂 1级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine(f"布匹: {ui_live['crafted']}", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui_live["crafted"] > 0:
            return [OcrLine("00:00:02", 0.99)]
        if roi_name == "factory_claimable" and ui_live["crafted"] > 0:
            return [OcrLine("可领取", 0.99)]
        return []

    bundle_live.window.capture_frame = _cap2  # type: ignore[method-assign]
    bundle_live.raw_input.click = _click2  # type: ignore[method-assign]
    bundle_live.ocr._resolver = _ocr2

    rc_live = cli_main(
        [
            "run-task",
            "island.factory:idle_restock",
            "--no-deps",
            "--inject-stock",
            "碎布=2000,布匹=0",
            "--inject-facts",
            '{"island.basic:fixed_reduction":{"value":{"predicted_instant_items":["布匹"]},"scope":"daily"}}',
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--json",
        ],
        ports=bundle_live.ports,
        window_lock_probe=probe,
    )
    live_payload = json.loads(capsys.readouterr().out)
    assert rc_live == 0
    assert live_payload["ok"] is True
    assert live_payload["outcome"]["status"] == "completed"
    assert live_payload["outcome"]["madeProgress"] is True
    assert ui_live["crafted"] == 20


# ===========================================================================
# 7. PR #119 双轴代码审查回归测试（修复 1 ~ 修复 4）
# ===========================================================================


def test_idle_restock_secondary_stock_cap_does_not_block_next_round_replenish() -> None:
    """两阶段秒产乒乓：次级秒产料「淡水」实机已满 50（stock_cap）后首圈不再重复补产，
    下游「粗铁」消耗 48 淡水后，Phase 1 回补淡水并续搓粗铁，最终双方均收敛至 keepStock=20。
    """
    tpl_store = VisionTemplateStore()
    ring = [("海水提取厂", 1), ("金属厂", 1)]
    # 实机初始淡水已经满 50（cap），废金属/木材/塑料充足，粗铁=0，keepStock=20
    # 复用快照假设淡水=40（触发第 1 圈先去补淡水并实机命中 stock_cap 50/50！）
    live_stock = {
        "木材": 10_000,
        "塑料": 10_000,
        "废金属": 10_000,
        "淡水": 50,
        "粗铁": 0,
    }
    snap_assumed_stock = {
        "木材": 10_000,
        "塑料": 10_000,
        "废金属": 10_000,
        "淡水": 40,
        "粗铁": 0,
    }
    unit, reg, harness, state = _build_idle_restock_ring_harness(
        tpl_store,
        ring=ring,
        initial_stock=live_stock,
        instant_items={"淡水", "粗铁"},
        keep_stock=20,
    )
    fresh_snap = {
        "factories": {
            "海水提取厂": FactoryBuildingSnapshot(
                official_name="海水提取厂",
                short_name="海水厂",
                level=1,
                stock={"淡水": 40},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "金属厂": FactoryBuildingSnapshot(
                official_name="金属厂",
                short_name="金属厂",
                level=1,
                stock={"粗铁": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("海水提取厂", "金属厂"),
        "observed_instant_items": frozenset({"淡水", "粗铁"}),
        "free_slots_by_building": {"海水提取厂": 6, "金属厂": 6},
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=snap_assumed_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1800,
                        "predicted_instant_items": ["淡水", "粗铁"],
                    },
                    "scope": FactScope.DAILY,
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert isinstance(out, dict)
    assert "淡水" not in out["blocked_items"]
    # 两阶段乒乓：首圈粗铁消耗 48 淡水 -> 后续圈回补淡水并续搓粗铁，最终双方均回到 keepStock=20
    assert state["stock"]["粗铁"] == 20
    assert state["stock"]["淡水"] == 20
    assert harness.ledger.stock["粗铁"] == 20
    assert harness.ledger.stock["淡水"] == 20
    assert out["instant_restocked"]["粗铁"] == 20
    assert out["instant_restocked"]["淡水"] == 50


def test_idle_restock_crafted_upstream_shortage_retries_next_round_while_raw_shortage_prunes() -> None:
    """两阶段秒产乒乓：依赖可产 crafted 次级材料的单品命中 shortage 仅跳过当圈（不进入永久剪枝），
    Phase 1 乒乓会回补次级料并续搓该品；仅依赖不可产基础原料的单品才进入永久 blocked_items 剪枝。
    """
    tpl_store = VisionTemplateStore()
    ring = [("金属厂", 1), ("海水提取厂", 1), ("材料厂", 1)]
    # 实机：淡水=0（快照误报 20），粗铁=0（依赖可产 crafted 淡水），碎布=0（快照误报 500），布匹=0（仅依赖基础原料碎布）
    live_stock = {
        "木材": 10_000,
        "塑料": 10_000,
        "废金属": 10_000,
        "碎布": 0,
        "淡水": 0,
        "粗铁": 0,
        "布匹": 0,
    }
    snap_assumed_stock = {
        "木材": 10_000,
        "塑料": 10_000,
        "废金属": 10_000,
        "碎布": 500,
        "淡水": 20,
        "粗铁": 0,
        "布匹": 0,
    }
    unit, reg, harness, state = _build_idle_restock_ring_harness(
        tpl_store,
        ring=ring,
        initial_stock=live_stock,
        instant_items={"淡水", "粗铁", "布匹"},
        keep_stock=5,
    )
    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_with_ing_fracs(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if state["screen"] == "factory" and roi_name == "factory_recipe_detail":
            sel = state["selected_item"]
            if sel == "粗铁":
                return [
                    OcrLine("粗铁", 0.99),
                    OcrLine(f"库存: {state['stock'].get('粗铁', 0)}/50", 0.99),
                    OcrLine(f"淡水 {state['stock'].get('淡水', 0)}/4", 0.99),
                    OcrLine(f"废金属 {state['stock'].get('废金属', 0)}/40", 0.99),
                ]
            if sel == "布匹":
                return [
                    OcrLine("布匹", 0.99),
                    OcrLine(f"库存: {state['stock'].get('布匹', 0)}/50", 0.99),
                    OcrLine(f"碎布 {state['stock'].get('碎布', 0)}/10", 0.99),
                ]
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_with_ing_fracs

    fresh_snap = {
        "factories": {
            "金属厂": FactoryBuildingSnapshot(
                official_name="金属厂",
                short_name="金属厂",
                level=1,
                stock={"粗铁": 0},
                free_slots=6,
            ),
            "海水提取厂": FactoryBuildingSnapshot(
                official_name="海水提取厂",
                short_name="海水厂",
                level=1,
                stock={"淡水": 20},
                free_slots=6,
            ),
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 0},
                free_slots=6,
            ),
        },
        "visited_buildings": ("金属厂", "海水提取厂", "材料厂"),
        "observed_instant_items": frozenset({"淡水", "粗铁", "布匹"}),
        "free_slots_by_building": {"金属厂": 6, "海水提取厂": 6, "材料厂": 6},
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=snap_assumed_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1800,
                        "predicted_instant_items": ["淡水", "粗铁", "布匹"],
                    },
                    "scope": FactScope.DAILY,
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert isinstance(out, dict)
    # 粗铁依赖可产次级料「淡水」，命中 shortage 后不进入永久剪枝；Phase 1 乒乓会回补淡水并续搓粗铁至 keepStock=5
    assert "粗铁" not in out["blocked_items"]
    assert state["stock"]["粗铁"] == 5
    assert state["stock"]["淡水"] == 5
    # 布匹仅依赖不可产基础原料「碎布」，实机缺碎布后应进入跨圈永久 blocked_items 剪枝
    assert "布匹" in out["blocked_items"]
    assert state["stock"]["布匹"] == 0


def test_idle_restock_syncs_live_detail_ocr_stock_to_working_inventory() -> None:
    """实机详情卡 OCR 返回的真实库存低于初始快照假设时即时同步回 working_inventory；
    Phase 1 秒产乒乓按真实库存继续补至 keepStock 目标（受 4 轮上限 + 零净增量即停约束）。
    """
    tpl_store = VisionTemplateStore()
    ring = [("材料厂", 1)]
    # 实机真实库存：布匹=10；但快照误以为布匹=15（keepStock=20，第 1 圈规划只排 5 件）
    live_stock = {"碎布": 2000, "布匹": 10}
    snap_assumed_stock = {"碎布": 2000, "布匹": 15}
    unit, reg, harness, state = _build_idle_restock_ring_harness(
        tpl_store,
        ring=ring,
        initial_stock=live_stock,
        instant_items={"布匹"},
        keep_stock=20,
    )
    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 15},
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6},
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=snap_assumed_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1200,
                        "predicted_instant_items": ["布匹"],
                    },
                    "scope": FactScope.DAILY,
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert isinstance(out, dict)
    # 快照假设 15 -> 详情卡实测 10 即时同步；Phase 1 乒乓两轮补齐至 keepStock=20
    assert out["instant_restocked"]["布匹"] == 10
    assert state["stock"]["布匹"] == 20
    assert harness.ledger.stock["布匹"] == 20
    assert out["rounds_executed"] == 2


def test_cli_run_task_idle_restock_auto_observes_hud_basic_materials_without_inject_stock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """修复 3：无 --inject-stock 时，独立单跑 island.factory:idle_restock 自动复用干净 HUD 7 行基础原料 OCR，
    软融合木材/塑料/碎布等底料水位并成功执行补库。
    """
    from backend.engine.core.window_mutex import FakeWindowLockProbe

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    db_path = tmp_path / "cli_idle_hud_obs.db"
    prod_store = StateStore(db_path)
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 12
    acc = prod_store.create_account(
        nickname="零注入HUD观测测试号",
        channel="微信",
        server_name="1区",
        server_no="1",
        account_code="cli-idle-hud-obs-119",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    acc_id = int(acc["id"])
    probe = FakeWindowLockProbe(occupied=False)

    ui = {"screen": "hud", "crafted": 0}
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    orig_cap = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _cap():
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame if ui["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"{ui['screen']}_{ui['crafted']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif ":produce:" in label:
            ui["crafted"] += 1

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] == "hud" and roi_name == "basic_materials_bar":
            return [
                OcrLine("鱼 500/2000", 0.99),
                OcrLine("塑料 2000/5000", 0.99),
                OcrLine("木材 2000/5000", 0.99),
                OcrLine("碎布 2000/5000", 0.99),
                OcrLine("废金属 1000/5000", 0.99),
                OcrLine("玻璃 500/2000", 0.99),
                OcrLine("海藻 500/2000", 0.99),
            ]
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("材料厂 1级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine(f"布匹: {ui['crafted']}", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["crafted"] > 0:
            return [OcrLine("00:00:02", 0.99)]
        if roi_name == "factory_claimable" and ui["crafted"] > 0:
            return [OcrLine("可领取", 0.99)]
        return []

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]
    bundle.ocr._resolver = _ocr

    rc = cli_main(
        [
            "run-task",
            "island.factory:idle_restock",
            "--inject-facts",
            '{"island.basic:fixed_reduction":{"value":{"predicted_instant_items":["布匹"]},"scope":"daily"}}',
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--json",
        ],
        ports=bundle.ports,
        window_lock_probe=probe,
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["ok"] is True
    assert payload["outcome"]["status"] == "completed"
    assert payload["outcome"]["madeProgress"] is True
    assert ui["crafted"] == 12


def test_factory_collect_snapshot_includes_unlocked_items_and_produce_unwatches_regular_keep_stock() -> None:
    """修复 4：FactoryCollectTask 写入 FACT_FACTORY_SNAPSHOT 包含 unlocked_items_by_building
    （与自盘点口径一致），且 island.factory:produce 不再监听常规厂已解耦的 keepStock / freshWaterStock。
    """
    from backend.engine.modules.island.factory import (
        FACTORY_RECIPE_COL_X1S,
        FACTORY_RECIPE_COL_X2S,
        FACTORY_RECIPE_ROW_Y1S,
        FACTORY_RECIPE_ROW_Y2S,
    )

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    prod_desc = reg.get_task("island.factory:produce")
    assert prod_desc is not None
    assert ("island", "factory", "keepStock") not in prod_desc.watched_config_paths
    assert ("island", "factory", "freshWaterStock") not in prod_desc.watched_config_paths
    for kept in (
        ("island", "factory", "enabled"),
        ("island", "factory", "produce"),
        ("island", "factory", "demandProduce"),
        ("island", "factory", "demandPriority"),
        ("island", "factory", "disabledFactories"),
        ("island", "factory", "seedRestock"),
        ("island", "factory", "seedStockMin"),
        ("island", "factory", "seedStock"),
        ("island", "factory", "arsenalStock"),
    ):
        assert kept in prod_desc.watched_config_paths

    # 运行 FactoryCollectTask 验证绿色解锁格写入 unlocked_items_by_building
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_green = _make_factory_panel_frame(tpl_store).copy()
    # 涂亮第 0 格（材料厂 slot 0 = 布匹）为亮绿色
    fac_green[
        FACTORY_RECIPE_ROW_Y1S[0] : FACTORY_RECIPE_ROW_Y2S[0],
        FACTORY_RECIPE_COL_X1S[0] : FACTORY_RECIPE_COL_X2S[0],
    ] = (40, 220, 40)

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True

    ui = {"screen": "hud"}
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
        return type(base)(
            frame_bgr=fac_green if ui["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=ui["screen"],
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("材料厂 5级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine("库存: 12/50", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    collect_unit = reg.get_task_unit("island.factory:collect")
    assert collect_unit is not None
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(collect_unit, harness.ctx, no_deps=True))
    assert rep.ok is True
    snap = harness.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
    assert isinstance(snap, dict)
    assert "unlocked_items_by_building" in snap
    assert snap["unlocked_items_by_building"] == {"材料厂": frozenset({"布匹"})}


def test_idle_restock_live_entry_resets_camera_observes_hud_under_no_deps_and_skips_excluded_recipes() -> None:
    """真机试跑回归：enter 必须先复位镜头、--no-deps 零点击观测 7 行底料，且自盘点跳过排除厂（选种厂）详情卡点击。"""
    from backend.engine.modules.island.factory import (
        FACTORY_RECIPE_COL_X1S,
        FACTORY_RECIPE_COL_X2S,
        FACTORY_RECIPE_ROW_Y1S,
        FACTORY_RECIPE_ROW_Y2S,
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_green = _make_factory_panel_frame(tpl_store).copy()
    fac_green[
        FACTORY_RECIPE_ROW_Y1S[0] : FACTORY_RECIPE_ROW_Y2S[0],
        FACTORY_RECIPE_COL_X1S[0] : FACTORY_RECIPE_COL_X2S[0],
    ] = (40, 220, 40)

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None

    ring = [("材料厂", 1), ("选种厂", 5)]
    ui = {"screen": "hud", "ring_idx": 0, "camera_reset_done": False, "cloth_queued": 0}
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
        return type(base)(
            frame_bgr=fac_green if ui["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"{ui['screen']}_{ui['ring_idx']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "equip_reset_back" in label:
            ui["camera_reset_done"] = True
        elif "open_start_factory" in label:
            # 只有复位镜头后点击起点工厂才进入面板，模拟真实镜头不在工厂区的场景
            if ui["camera_reset_done"]:
                ui["screen"] = "factory"
                ui["ring_idx"] = 0
        elif "factory_prev_arrow" in label:
            ui["ring_idx"] = (ui["ring_idx"] + 1) % len(ring)
        elif "stage4:produce:材料厂:布匹" in label:
            ui["cloth_queued"] += 1
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] == "hud":
            if roi_name == "basic_materials_bar":
                return [
                    OcrLine("鱼: 3220/3800", 0.99),
                    OcrLine("塑料: 2178/3800", 0.99),
                    OcrLine("木材: 2587/3800", 0.99),
                    OcrLine("碎布: 3800/3800", 0.99),
                    OcrLine("废金属: 1628/3800", 0.99),
                    OcrLine("玻璃: 2631/3800", 0.99),
                    OcrLine("海藻: 3308/3800", 0.99),
                ]
            return []
        bldg, lv = ring[ui["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine("布匹", 0.99), OcrLine("库存: 49/50", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["cloth_queued"] > 0:
            return [OcrLine("09分30秒", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))

    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.made_progress is True
    click_labels = [c.label for c in harness.bundle.raw_input.clicks]
    # 1) 必须先复位镜头再点起点工厂
    assert "stage1:equip_camera_reset" in click_labels
    assert click_labels.index("stage1:equip_reset_back") < click_labels.index(
        "task_idle_restock:open_start_factory"
    )
    # 2) --no-deps 零注入库存也能自动观测 7 行底料并成功给材料厂排产布匹
    assert ui["cloth_queued"] == 1
    # 3) 自盘点经过选种厂时绝不逐格点击种子详情卡
    assert not any("inspect_recipe:选种厂:" in lb for lb in click_labels)


def test_parse_recipe_ingredient_stocks_supports_name_unique_need_and_positional_match() -> None:
    """校验「生产所需」分数解析：支持显式原料名、唯一分母匹配（酒精/爆米花）与左到右同分母对齐（日用品），并忽略库存行与歧义分母。"""
    from backend.engine.modules.island.factory import parse_recipe_ingredient_stocks
    from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG

    # 1) 酒精（小麦:3, 玻璃:20, 木材:20）：仅凭无中文标签的实机分数行即可唯一命中 小麦=120，并按左到右匹配 玻璃/木材
    alcohol_node = DEFAULT_RECIPE_CATALOG["酒精"]
    parsed_alcohol = parse_recipe_ingredient_stocks(
        [
            OcrLine("生产所需", 1.0, bbox=(584, 1274, 708, 1306)),
            OcrLine("120/3", 1.0, bbox=(490, 1392, 560, 1416)),
            OcrLine("2631/20", 1.0, bbox=(610, 1392, 700, 1416)),
            OcrLine("2587/20", 1.0, bbox=(735, 1392, 825, 1416)),
        ],
        alcohol_node,
    )
    assert parsed_alcohol == {"小麦": 120, "玻璃": 2631, "木材": 2587}

    # 2) 日用品（玻璃:20, 废金属:20）：真机实测截图布局 2451/20（左）+ 1868/20（右）
    daily_node = DEFAULT_RECIPE_CATALOG["日用品"]
    parsed_daily = parse_recipe_ingredient_stocks(
        [
            OcrLine("库存: 48/50", 1.0, bbox=(250, 1390, 410, 1416)),
            OcrLine("1868/20", 1.0, bbox=(678, 1393, 764, 1417)),
            OcrLine("2451/20", 1.0, bbox=(532, 1392, 620, 1416)),
        ],
        daily_node,
    )
    assert parsed_daily == {"玻璃": 2451, "废金属": 1868}

    # 3) 爆米花（玉米:3, 粗纸:2）：即便只识别到玉米分数，唯一分母也能安全命中 玉米=80
    popcorn_node = DEFAULT_RECIPE_CATALOG["爆米花"]
    assert parse_recipe_ingredient_stocks(
        [OcrLine("80/3", 0.99, bbox=(530, 1392, 600, 1416))],
        popcorn_node,
    ) == {"玉米": 80}

    # 4) 显式名称匹配优先
    assert parse_recipe_ingredient_stocks(
        [OcrLine("小麦: 45/5", 0.99)],
        DEFAULT_RECIPE_CATALOG["面包"],
    ) == {"小麦": 45}


def test_idle_restock_self_scan_reads_crop_ingredients_and_queues_crop_kitchen_under_no_deps() -> None:
    """--no-deps 独立单跑农作物厨房：零 --inject-stock，自盘点从详情卡右下角「生产所需」读出小麦/玉米后成功给农作物厨房排产。"""
    from backend.engine.modules.island.factory import (
        FACTORY_RECIPE_COL_X1S,
        FACTORY_RECIPE_COL_X2S,
        FACTORY_RECIPE_ROW_Y1S,
        FACTORY_RECIPE_ROW_Y2S,
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_green = _make_factory_panel_frame(tpl_store).copy()
    # 涂亮前 2 格（农作物厨房 slot 0 = 酒精, slot 1 = 面包）
    for col_idx in (0, 1):
        fac_green[
            FACTORY_RECIPE_ROW_Y1S[0] : FACTORY_RECIPE_ROW_Y2S[0],
            FACTORY_RECIPE_COL_X1S[col_idx] : FACTORY_RECIPE_COL_X2S[col_idx],
        ] = (40, 220, 40)

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected_recipe": "酒精",
        "queued": {"酒精": 0, "面包": 0},
    }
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
        return type(base)(
            frame_bgr=fac_green if ui["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"{ui['screen']}_{ui['selected_recipe']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "inspect_recipe:农作物厨房:酒精" in label or "select_recipe:农作物厨房:酒精" in label:
            ui["selected_recipe"] = "酒精"
        elif "inspect_recipe:农作物厨房:面包" in label or "select_recipe:农作物厨房:面包" in label:
            ui["selected_recipe"] = "面包"
        elif "stage4:produce:农作物厨房:酒精" in label:
            ui["queued"]["酒精"] += 1
        elif "stage4:produce:农作物厨房:面包" in label:
            ui["queued"]["面包"] += 1
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] == "hud":
            if roi_name == "basic_materials_bar":
                return [
                    OcrLine("鱼: 3000/3800", 0.99),
                    OcrLine("塑料: 3000/3800", 0.99),
                    OcrLine("木材: 3000/3800", 0.99),
                    OcrLine("碎布: 3000/3800", 0.99),
                    OcrLine("废金属: 3000/3800", 0.99),
                    OcrLine("玻璃: 3000/3800", 0.99),
                    OcrLine("海藻: 3000/3800", 0.99),
                ]
            return []
        if roi_name == "factory_title":
            return [OcrLine("农作物厨房 2级", 0.99)]
        if roi_name == "factory_detail":
            if ui["selected_recipe"] == "酒精":
                return [OcrLine("酒精", 0.99), OcrLine("库存: 49/50", 0.99)]
            return [OcrLine("面包", 0.99), OcrLine("库存: 48/50", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            if ui["selected_recipe"] == "酒精":
                return [
                    OcrLine("120/3", 0.99, bbox=(490, 1392, 560, 1416)),
                    OcrLine("3000/20", 0.99, bbox=(610, 1392, 700, 1416)),
                    OcrLine("3000/20", 0.99, bbox=(735, 1392, 825, 1416)),
                ]
            return [OcrLine("120/5", 0.99, bbox=(532, 1392, 620, 1416))]
        if roi_name == "factory_slot1_countdown" and sum(ui["queued"].values()) > 0:
            return [OcrLine("15分00秒", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))

    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.made_progress is True
    # 读出小麦=120 后，农作物厨房成功排入酒精(缺1)与面包(缺2)
    assert ui["queued"]["酒精"] == 1
    assert ui["queued"]["面包"] == 2
    assert harness.ledger.stock["小麦"] == 120 - 3 - 10


def test_stage1_camera_reset_live_window_retries_back_when_equip_panel_lingers() -> None:
    """真机窗口（非 scripted _frames）镜头归位：等足 1.2s，若首次点返回后未回到干净 HUD 则补点一次返回；已干净则零补点。"""
    from dataclasses import replace

    from backend.engine.modules.island.factory import _ensure_stage1_camera_reset_fac

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    lingering_equip_frame = _make_factory_panel_frame(tpl_store).copy()
    red_anchor = tpl_store.get_ui_anchor("red_back_btn")
    rh, rw = red_anchor.image_bgr.shape[:2]
    lingering_equip_frame[
        red_anchor.roi.y1 : red_anchor.roi.y1 + rh,
        red_anchor.roi.x1 : red_anchor.roi.x1 + rw,
    ] = red_anchor.image_bgr

    class _LiveLikeWindow:
        """不带 _frames 属性的模拟真机窗口会话。"""

        def __init__(self, inner: Any, frames_to_return: list[Any]) -> None:
            self._inner = inner
            self._queue = list(frames_to_return)
            self.capture_count = 0

        def capture_frame(self) -> Any:
            self.capture_count += 1
            base = self._inner.capture_frame()
            bgr = self._queue.pop(0) if self._queue else hud_frame
            return type(base)(
                frame_bgr=bgr,
                timestamp_s=base.timestamp_s,
                frame_id=f"live_{self.capture_count}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def __getattr__(self, name: str) -> Any:
            if name == "_frames":
                raise AttributeError(name)
            return getattr(self._inner, name)

    # 场景 A（不带绿勾）：点装备厂即出现红返 -> 首次点 RED_BACK_PT 后仍在动画中 -> 触发一次 stage1:equip_reset_back_retry
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_default_cfg(),
    )
    t_before = harness.bundle.clock.monotonic()
    live_win = _LiveLikeWindow(
        harness.bundle.window,
        [lingering_equip_frame, lingering_equip_frame, hud_frame],
    )
    harness.ctx.ports = replace(harness.ctx.ports, window=live_win)
    harness.ctx.post_click_settle_s = 0.20

    _ensure_stage1_camera_reset_fac(harness.ctx)

    labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert labels == [
        "stage1:equip_camera_reset",
        "stage1:equip_reset_back",
        "stage1:equip_reset_back_retry",
    ]
    assert live_win.capture_count == 3
    assert harness.bundle.clock.monotonic() - t_before == pytest.approx(2.2)

    # 场景 B（不带绿勾）：首次点 RED_BACK_PT 后已回到干净 HUD -> 不触发二次返回
    harness_clean = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_default_cfg(),
    )
    t_clean_before = harness_clean.bundle.clock.monotonic()
    live_win_clean = _LiveLikeWindow(
        harness_clean.bundle.window, [lingering_equip_frame, hud_frame]
    )
    harness_clean.ctx.ports = replace(harness_clean.ctx.ports, window=live_win_clean)
    harness_clean.ctx.post_click_settle_s = 0.20

    _ensure_stage1_camera_reset_fac(harness_clean.ctx)

    clean_labels = [c.label for c in harness_clean.bundle.raw_input.clicks]
    assert clean_labels == [
        "stage1:equip_camera_reset",
        "stage1:equip_reset_back",
    ]
    assert live_win_clean.capture_count == 2
    assert harness_clean.bundle.clock.monotonic() - t_clean_before == pytest.approx(1.7)

    # 场景 C1（带绿勾直进）：首击装备厂弹出收装备奖励暗区浮层 -> 点安全空白直接进入装备厂（出现红返）
    # -> 绝不重复点装备厂图标，直接点红返安全退出
    reward_overlay_frame = np.full((1674, 894, 3), 24, dtype=np.uint8)
    harness_green_direct = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_default_cfg(),
    )
    live_win_green_direct = _LiveLikeWindow(
        harness_green_direct.bundle.window,
        [reward_overlay_frame, lingering_equip_frame, hud_frame],
    )
    harness_green_direct.ctx.ports = replace(
        harness_green_direct.ctx.ports, window=live_win_green_direct
    )
    harness_green_direct.ctx.post_click_settle_s = 0.20

    _ensure_stage1_camera_reset_fac(harness_green_direct.ctx)

    green_direct_labels = [c.label for c in harness_green_direct.bundle.raw_input.clicks]
    assert green_direct_labels == [
        "stage1:equip_camera_reset",
        "stage1:equip_reset_dismiss_reward",
        "stage1:equip_reset_back",
    ]

    # 场景 C2（带绿勾退回主城兜底）：点空白后回到干净主城 -> 补点装备厂打开面板（出现红返）-> 点红返安全退出
    harness_green = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_default_cfg(),
    )
    live_win_green = _LiveLikeWindow(
        harness_green.bundle.window,
        [reward_overlay_frame, hud_frame, lingering_equip_frame, hud_frame],
    )
    harness_green.ctx.ports = replace(harness_green.ctx.ports, window=live_win_green)
    harness_green.ctx.post_click_settle_s = 0.20

    _ensure_stage1_camera_reset_fac(harness_green.ctx)

    green_labels = [c.label for c in harness_green.bundle.raw_input.clicks]
    assert green_labels == [
        "stage1:equip_camera_reset",
        "stage1:equip_reset_dismiss_reward",
        "stage1:equip_camera_reset_retry",
        "stage1:equip_reset_back",
    ]

    # 场景 D（首击与补击均未弹面板、仍停在干净主城）：绝不盲点 RED_BACK_PT（防止误点左下角「闯关」）
    harness_no_open = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_default_cfg(),
    )
    live_win_no_open = _LiveLikeWindow(
        harness_no_open.bundle.window, [hud_frame, hud_frame]
    )
    harness_no_open.ctx.ports = replace(
        harness_no_open.ctx.ports, window=live_win_no_open
    )
    harness_no_open.ctx.post_click_settle_s = 0.20

    _ensure_stage1_camera_reset_fac(harness_no_open.ctx)

    no_open_labels = [c.label for c in harness_no_open.bundle.raw_input.clicks]
    assert no_open_labels == [
        "stage1:equip_camera_reset",
        "stage1:equip_camera_reset_retry",
    ]
    assert "stage1:equip_reset_back" not in no_open_labels

def test_stage1_camera_reset_scripted_frame_sequence_consumes_zero_extra_frames() -> None:
    """脚本化 FrameSequenceWindowSession（含 _frames）即使 post_click_settle_s > 0 也不额外 capture_frame，防止离线帧序列错位。"""
    from backend.engine.modules.island.factory import _ensure_stage1_camera_reset_fac

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud_0", hud_frame), ("hud_1", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_default_cfg(),
    )
    harness.ctx.post_click_settle_s = 0.20

    assert hasattr(harness.bundle.window, "_frames")
    orig_cap = harness.bundle.window.capture_frame
    capture_calls = 0

    def _counting_cap() -> Any:
        nonlocal capture_calls
        capture_calls += 1
        return orig_cap()

    harness.bundle.window.capture_frame = _counting_cap  # type: ignore[method-assign]

    _ensure_stage1_camera_reset_fac(harness.ctx)

    assert capture_calls == 0
    assert orig_cap().frame_id == "hud_0"
    labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert labels == [
        "stage1:equip_camera_reset",
        "stage1:equip_reset_back",
    ]



