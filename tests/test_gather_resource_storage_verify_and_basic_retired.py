"""Issue #193 TDD 测试：资源储量高清复核防误触发、左栏 ROI 收窄与槽位对齐、停用每日固定减时校准。"""

from __future__ import annotations

from typing import Any

import pytest

from backend.engine.core.contracts import (
    EligibilityView,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.basic import IslandBasicModule
from backend.engine.modules.island.gather import (
    LIVE_BASIC_MATERIAL_ORDER,
    RAW_MATERIAL_BAR_ROI,
    IslandDivingModule,
    IslandSalvageModule,
    ensure_basic_material_statuses,
    parse_basic_material_bar,
)
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def test_193_raw_material_bar_roi_narrowed_and_filters_right_noise_and_missing_rows() -> None:
    """左栏 ROI 收窄排除右侧 VIP 2/地图杂字，且缺行时按 40px 固定行高对齐防整表串行。"""
    assert RAW_MATERIAL_BAR_ROI == (40, 225, 130, 520)

    caps = {m: 4200 for m in LIVE_BASIC_MATERIAL_ORDER}

    # 1. 宽 ROI 混入右侧 VIP 2（x1=120 > 95）绝不挤占左栏 7 行槽位
    lines_with_vip = [
        OcrLine("3970", 0.99, bbox=(14, 18, 60, 34)),
        OcrLine("2", 0.99, bbox=(120, 28, 138, 52)),  # 右侧 VIP 2 噪声
        OcrLine("3753", 0.99, bbox=(14, 58, 60, 74)),
        OcrLine("3953", 0.99, bbox=(14, 98, 60, 114)),
        OcrLine("3473", 0.99, bbox=(14, 138, 60, 154)),
        OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)),
        OcrLine("4194", 0.99, bbox=(14, 218, 60, 234)),
        OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)),
    ]
    parsed_vip = parse_basic_material_bar(lines_with_vip, cached_caps=caps)
    assert parsed_vip["鱼"].owned == 3970
    assert parsed_vip["塑料"].owned == 3753
    assert parsed_vip["木材"].owned == 3953
    assert parsed_vip["碎布"].owned == 3473
    assert parsed_vip["废金属"].owned == 3922
    assert parsed_vip["玻璃"].owned == 4194
    assert parsed_vip["海藻"].owned == 4200

    # 2. 第 0 行「鱼」与第 3 行「碎布」漏读时，其余 5 行按 y 槽位精准落位不串行
    lines_missing_rows = [
        OcrLine("3753", 0.99, bbox=(14, 58, 60, 74)),   # row 1: 塑料
        OcrLine("3953", 0.99, bbox=(14, 98, 60, 114)),  # row 2: 木材
        OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)), # row 4: 废金属
        OcrLine("4194", 0.99, bbox=(14, 218, 60, 234)), # row 5: 玻璃
        OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)), # row 6: 海藻
    ]
    parsed_missing = parse_basic_material_bar(lines_missing_rows, cached_caps=caps)
    assert parsed_missing["鱼"].owned is None
    assert parsed_missing["塑料"].owned == 3753
    assert parsed_missing["木材"].owned == 3953
    assert parsed_missing["碎布"].owned is None
    assert parsed_missing["废金属"].owned == 3922
    assert parsed_missing["玻璃"].owned == 4194
    assert parsed_missing["海藻"].owned == 4200

    # 3. 左栏全空、仅出现右侧 VIP 2 杂字（x1 > 95）时绝不回退污染「鱼」库存
    only_right_noise = [OcrLine("2", 0.99, bbox=(120, 28, 138, 52))]
    parsed_noise = parse_basic_material_bar(only_right_noise, cached_caps=caps)
    assert all(st.owned is None for st in parsed_noise.values())


def test_193_first_cap_probe_preserves_crisp_modal_owned_over_garbled_outer_bar() -> None:
    """首次打开「资源储量」探测上限时直接采信弹窗清晰 owned/cap，不被外侧左栏丢首字覆盖。"""
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(30, 50, 70))

    harness = build_contract_offline_context(
        frames=[("hud", f_hud), ("storage_modal", f_modal), ("hud_after", f_hud)],
        registry=ModuleRegistry([IslandSalvageModule()]),
        template_store=tpl_store,
        desired_config={"gather": {"salvage": True}},
    )

    def _ocr(_roi: Any, fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "basic_materials_bar":
            # 模拟外侧半透明左栏把 塑料=3753 误读为 68、玻璃=4194 误读为 194
            return [
                OcrLine("3937", 0.99, bbox=(14, 18, 60, 34)),
                OcrLine("68", 0.99, bbox=(14, 58, 60, 74)),
                OcrLine("98", 0.99, bbox=(14, 98, 60, 114)),
                OcrLine("0", 0.99, bbox=(14, 138, 60, 154)),
                OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)),
                OcrLine("194", 0.99, bbox=(14, 218, 60, 234)),
                OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)),
            ]
        if roi_name == "resource_storage_title" and fid == "storage_modal":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "resource_storage_list" and fid == "storage_modal":
            return [
                OcrLine("鱼 3937/4200", 0.99, bbox=(20, 20, 500, 50)),
                OcrLine("塑料 3753/4200", 0.99, bbox=(20, 160, 500, 190)),
                OcrLine("木材 3953/4200", 0.99, bbox=(20, 300, 500, 330)),
                OcrLine("碎布 3473/4200", 0.99, bbox=(20, 440, 500, 470)),
                OcrLine("废金属 3922/4200", 0.99, bbox=(20, 580, 500, 610)),
                OcrLine("玻璃 4194/4200", 0.99, bbox=(20, 720, 500, 750)),
                OcrLine("海藻 4200/4200", 0.99, bbox=(20, 860, 500, 890)),
            ]
        return []

    harness.bundle.ocr._resolver = _ocr
    statuses = ensure_basic_material_statuses(harness.ctx)
    assert statuses["塑料"].owned == 3753
    assert statuses["塑料"].cap == 4200
    assert statuses["木材"].owned == 3953
    assert statuses["碎布"].owned == 3473
    assert statuses["玻璃"].owned == 4194
    assert harness.ctx.ledger is not None
    assert harness.ctx.ledger.stock["塑料"] == 3753
    assert harness.ctx.ledger.stock["玻璃"] == 4194


@pytest.mark.asyncio
async def test_193_gather_step1_storage_modal_vetoes_false_low_bar_and_syncs_all_scenes() -> None:
    """外侧左栏误读塑料=68/木材=98/碎布=0/玻璃=194 时，Step 1 打开资源储量复核发现均>=80%，
    直接关闭弹窗跳过进场，并刷新全局 7 项真值使后续潜水 0 点击直接跳过。
    """
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(35, 55, 75))

    salvage_mod = IslandSalvageModule()
    diving_mod = IslandDivingModule()
    reg = ModuleRegistry([salvage_mod, diving_mod])
    harness = build_contract_offline_context(
        frames=[
            ("hud_entry", f_hud),
            ("storage_modal", f_modal),
            ("hud_exit", f_hud),
        ],
        registry=reg,
        template_store=tpl_store,
        desired_config={"gather": {"salvage": True, "diving": True}},
        repeat_last=True,
    )
    # 预先写入上限缓存，模拟会话已过首次探测、后续单帧外侧左栏丢首字
    harness.ctx.material_cap_cache.set_caps(
        {m: 4200 for m in LIVE_BASIC_MATERIAL_ORDER},
        epoch=harness.ctx.epoch,
    )
    harness.ctx.set_module_param("island.gather.trigger_ratio_threshold", 0.80)

    def _ocr(_roi: Any, fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "basic_materials_bar":
            return [
                OcrLine("3937", 0.99, bbox=(14, 18, 60, 34)),
                OcrLine("68", 0.99, bbox=(14, 58, 60, 74)),
                OcrLine("98", 0.99, bbox=(14, 98, 60, 114)),
                OcrLine("0", 0.99, bbox=(14, 138, 60, 154)),
                OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)),
                OcrLine("194", 0.99, bbox=(14, 218, 60, 234)),
                OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)),
            ]
        if roi_name == "resource_storage_title" and fid == "storage_modal":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "resource_storage_list" and fid == "storage_modal":
            return [
                OcrLine("鱼 3937/4200", 0.99, bbox=(20, 20, 500, 50)),
                OcrLine("塑料 3753/4200", 0.99, bbox=(20, 160, 500, 190)),
                OcrLine("木材 3953/4200", 0.99, bbox=(20, 300, 500, 330)),
                OcrLine("碎布 3473/4200", 0.99, bbox=(20, 440, 500, 470)),
                OcrLine("废金属 3922/4200", 0.99, bbox=(20, 580, 500, 610)),
                OcrLine("玻璃 4194/4200", 0.99, bbox=(20, 720, 500, 750)),
                OcrLine("海藻 4200/4200", 0.99, bbox=(20, 860, 500, 890)),
            ]
        return []

    harness.bundle.ocr._resolver = _ocr

    salvage_unit = salvage_mod.task_units()[0]
    res = await TaskPipelineExecutor().run_task_unit(
        salvage_unit,
        harness.ctx,
    )
    assert res.outcome.status is TaskOutcomeStatus.COMPLETED
    assert res.outcome.made_progress is False
    salvage_run = harness.ctx.get_output("island.gather.salvage")
    assert salvage_run is not None
    assert salvage_run.skipped_reason == "above_threshold"
    assert salvage_run.entered is False

    click_labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert any("open_resource_storage" in lb for lb in click_labels)
    assert any("close_storage_verified_skip" in lb for lb in click_labels)
    # 绝不继续点 Step 2「获取」或进入子场景
    assert not any("click_storage_get" in lb for lb in click_labels)
    assert not any("enter_subscene_right_btn" in lb for lb in click_labels)

    # 弹窗真值已刷新至 FactStore 与 ledger，后续潜水 0 点击即跳过
    refreshed = harness.ctx.fact_store.get_value(FACT_HUD_BASIC_MATERIALS)
    assert refreshed["玻璃"].owned == 4194
    assert refreshed["塑料"].owned == 3753
    diving_unit = diving_mod.task_units()[0]
    elig = diving_unit.evaluate_eligibility(EligibilityView.from_context(harness.ctx))
    assert elig.status is TaskEligibilityStatus.FINISHED_CYCLE
    assert elig.reason == "above_threshold"


@pytest.mark.asyncio
async def test_193_gather_step1_storage_modal_proceeds_with_crisp_before_owned_when_low() -> None:
    """外侧左栏误读塑料=68 而资源储量实测塑料=2000/4200 (<80%) 时，零额外点击直入拾荒且增量按 4200-2000=2200 计算。"""
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(35, 55, 75))
    f_go_get = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(45, 55, 85))
    f_centered = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(25, 40, 55))
    f_salvage_1 = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(60, 70, 80))
    f_salvage_2 = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(120, 140, 160))

    salvage_mod = IslandSalvageModule()
    reg = ModuleRegistry([salvage_mod])
    harness = build_contract_offline_context(
        frames=[("hud_init", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config={"gather": {"salvage": True}},
        repeat_last=True,
    )
    harness.ctx.material_cap_cache.set_caps(
        {m: 4200 for m in LIVE_BASIC_MATERIAL_ORDER},
        epoch=harness.ctx.epoch,
    )
    harness.ctx.set_module_param("island.gather.trigger_ratio_threshold", 0.80)

    phase = {"state": "hud_before", "salvage_caps": 0}
    orig_click = harness.bundle.raw_input.click

    def _dyn_click(x: float, y: float, **kwargs: Any) -> None:
        orig_click(x, y, **kwargs)
        label = str(kwargs.get("label") or "")
        if "open_resource_storage" in label:
            phase["state"] = "storage_modal"
        elif "click_storage_get" in label:
            phase["state"] = "go_get"
        elif "click_go_get" in label:
            phase["state"] = "centered"
        elif "enter_subscene_right_btn" in label:
            phase["state"] = "salvage"
        elif "exit_red_back" in label or "red_back" in label:
            phase["state"] = "hud_after"

    def _dyn_capture():
        st = phase["state"]
        if st == "storage_modal":
            return harness.bundle.window._coerce(("storage_modal", f_modal), 10)
        if st == "go_get":
            return harness.bundle.window._coerce(("go_get", f_go_get), 20)
        if st == "centered":
            return harness.bundle.window._coerce(("centered", f_centered), 30)
        if st == "salvage":
            phase["salvage_caps"] += 1
            n = phase["salvage_caps"]
            if n == 1:
                return harness.bundle.window._coerce(("salvage_entry", f_salvage_1), 40 + n)
            if n == 2:
                return harness.bundle.window._coerce(("salvage_mad_2", f_salvage_2), 40 + n)
            return harness.bundle.window._coerce(("salvage_poll_full", f_salvage_2), 40 + n)
        if st == "hud_after":
            return harness.bundle.window._coerce(("hud_exit", f_hud), 90)
        return harness.bundle.window._coerce(("hud_before", f_hud), 1)

    harness.bundle.raw_input.click = _dyn_click  # type: ignore[method-assign]
    harness.bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]

    def _ocr(_roi: Any, fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "basic_materials_bar":
            if fid in ("hud_exit", "withdraw_hud"):
                return [
                    OcrLine("3937", 0.99, bbox=(14, 18, 60, 34)),
                    OcrLine("4200", 0.99, bbox=(14, 58, 60, 74)),
                    OcrLine("4200", 0.99, bbox=(14, 98, 60, 114)),
                    OcrLine("4200", 0.99, bbox=(14, 138, 60, 154)),
                    OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)),
                    OcrLine("4194", 0.99, bbox=(14, 218, 60, 234)),
                    OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)),
                ]
            return [
                OcrLine("3937", 0.99, bbox=(14, 18, 60, 34)),
                OcrLine("68", 0.99, bbox=(14, 58, 60, 74)),
                OcrLine("4000", 0.99, bbox=(14, 98, 60, 114)),
                OcrLine("4000", 0.99, bbox=(14, 138, 60, 154)),
                OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)),
                OcrLine("4194", 0.99, bbox=(14, 218, 60, 234)),
                OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)),
            ]
        if roi_name == "resource_storage_title" and fid == "storage_modal":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "resource_storage_list" and fid == "storage_modal":
            return [
                OcrLine("鱼 3937/4200", 0.99, bbox=(20, 20, 500, 50)),
                OcrLine("塑料 2000/4200", 0.99, bbox=(20, 160, 500, 190)),
                OcrLine("木材 4000/4200", 0.99, bbox=(20, 300, 500, 330)),
                OcrLine("碎布 4000/4200", 0.99, bbox=(20, 440, 500, 470)),
                OcrLine("废金属 3922/4200", 0.99, bbox=(20, 580, 500, 610)),
                OcrLine("玻璃 4194/4200", 0.99, bbox=(20, 720, 500, 750)),
                OcrLine("海藻 4200/4200", 0.99, bbox=(20, 860, 500, 890)),
            ]
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)]
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_center" and fid == "salvage_poll_full":
            return [OcrLine("全部满仓", 0.99)]
        return []

    harness.bundle.ocr._resolver = _ocr

    salvage_unit = salvage_mod.task_units()[0]
    res = await TaskPipelineExecutor().run_task_unit(
        salvage_unit,
        harness.ctx,
    )
    assert res.outcome.status is TaskOutcomeStatus.COMPLETED
    assert res.outcome.made_progress is True
    run_out = harness.ctx.get_output("island.gather.salvage")
    assert run_out is not None
    # 增量按资源储量真实进场前库存计算（塑料 4200-2000=2200），绝不按左栏误读 68 虚报 +4132
    assert run_out.gained == {"塑料": 2200, "木材": 200, "碎布": 200}
    click_labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert not any("close_storage_verified_skip" in lb for lb in click_labels)


@pytest.mark.asyncio
async def test_145_fresh_session_gather_opens_resource_storage_only_once_without_close_and_reopen() -> None:
    """回归 #145：新会话首次无上限缓存进入基础资源补采时，严禁先点开资源储量再关闭退出后二次重开。"""
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(35, 55, 75))
    f_go_get = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(45, 55, 85))
    f_centered = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(25, 40, 55))
    f_salvage_1 = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(60, 70, 80))
    f_salvage_2 = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(120, 140, 160))

    salvage_mod = IslandSalvageModule()
    reg = ModuleRegistry([salvage_mod])
    harness = build_contract_offline_context(
        frames=[("hud_init", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config={"gather": {"salvage": True}},
        repeat_last=True,
    )
    # 故意不预填 material_cap_cache，模拟新会话首次读到无上限纯数字左栏
    assert harness.ctx.material_cap_cache.get_caps(epoch=harness.ctx.epoch) == {}
    assert harness.ctx.material_cap_cache.is_probed(epoch=harness.ctx.epoch) is False
    harness.ctx.set_module_param("island.gather.trigger_ratio_threshold", 0.80)

    phase = {"state": "hud_before", "salvage_caps": 0}
    orig_click = harness.bundle.raw_input.click

    def _dyn_click(x: float, y: float, **kwargs: Any) -> None:
        orig_click(x, y, **kwargs)
        label = str(kwargs.get("label") or "")
        if "open_resource_storage" in label:
            phase["state"] = "storage_modal"
        elif "close_resource_storage" in label:
            phase["state"] = "hud_before"
        elif "click_storage_get" in label:
            phase["state"] = "go_get"
        elif "click_go_get" in label:
            phase["state"] = "centered"
        elif "enter_subscene_right_btn" in label:
            phase["state"] = "salvage"
        elif "exit_red_back" in label or "red_back" in label:
            phase["state"] = "hud_after"

    def _dyn_capture():
        st = phase["state"]
        if st == "storage_modal":
            return harness.bundle.window._coerce(("storage_modal", f_modal), 10)
        if st == "go_get":
            return harness.bundle.window._coerce(("go_get", f_go_get), 20)
        if st == "centered":
            return harness.bundle.window._coerce(("centered", f_centered), 30)
        if st == "salvage":
            phase["salvage_caps"] += 1
            n = phase["salvage_caps"]
            if n == 1:
                return harness.bundle.window._coerce(("salvage_entry", f_salvage_1), 40 + n)
            if n == 2:
                return harness.bundle.window._coerce(("salvage_mad_2", f_salvage_2), 40 + n)
            return harness.bundle.window._coerce(("salvage_poll_full", f_salvage_2), 40 + n)
        if st == "hud_after":
            return harness.bundle.window._coerce(("hud_exit", f_hud), 90)
        return harness.bundle.window._coerce(("hud_before", f_hud), 1)

    harness.bundle.raw_input.click = _dyn_click  # type: ignore[method-assign]
    harness.bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]

    def _ocr(_roi: Any, fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "basic_materials_bar":
            if fid in ("hud_exit", "withdraw_hud"):
                return [
                    OcrLine("3937", 0.99, bbox=(14, 18, 60, 34)),
                    OcrLine("4200", 0.99, bbox=(14, 58, 60, 74)),
                    OcrLine("4200", 0.99, bbox=(14, 98, 60, 114)),
                    OcrLine("4200", 0.99, bbox=(14, 138, 60, 154)),
                    OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)),
                    OcrLine("4194", 0.99, bbox=(14, 218, 60, 234)),
                    OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)),
                ]
            return [
                OcrLine("3937", 0.99, bbox=(14, 18, 60, 34)),
                OcrLine("2000", 0.99, bbox=(14, 58, 60, 74)),
                OcrLine("4000", 0.99, bbox=(14, 98, 60, 114)),
                OcrLine("4000", 0.99, bbox=(14, 138, 60, 154)),
                OcrLine("3922", 0.99, bbox=(14, 178, 60, 194)),
                OcrLine("4194", 0.99, bbox=(14, 218, 60, 234)),
                OcrLine("4200", 0.99, bbox=(14, 258, 60, 274)),
            ]
        if roi_name == "resource_storage_title" and fid == "storage_modal":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "resource_storage_list" and fid == "storage_modal":
            return [
                OcrLine("鱼 3937/4200", 0.99, bbox=(20, 20, 500, 50)),
                OcrLine("塑料 2000/4200", 0.99, bbox=(20, 160, 500, 190)),
                OcrLine("木材 4000/4200", 0.99, bbox=(20, 300, 500, 330)),
                OcrLine("碎布 4000/4200", 0.99, bbox=(20, 440, 500, 470)),
                OcrLine("废金属 3922/4200", 0.99, bbox=(20, 580, 500, 610)),
                OcrLine("玻璃 4194/4200", 0.99, bbox=(20, 720, 500, 750)),
                OcrLine("海藻 4200/4200", 0.99, bbox=(20, 860, 500, 890)),
            ]
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)]
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_center" and fid == "salvage_poll_full":
            return [OcrLine("全部满仓", 0.99)]
        return []

    harness.bundle.ocr._resolver = _ocr

    salvage_unit = salvage_mod.task_units()[0]
    res = await TaskPipelineExecutor().run_task_unit(salvage_unit, harness.ctx)
    assert res.outcome.status is TaskOutcomeStatus.COMPLETED
    assert res.outcome.made_progress is True

    click_labels = [c.label for c in harness.bundle.raw_input.clicks]
    open_clicks = [lb for lb in click_labels if "open_resource_storage" in lb]
    close_probe_clicks = [lb for lb in click_labels if "close_resource_storage" in lb]
    assert len(open_clicks) == 1, f"新会话进入补采应只点开 1 次资源储量弹窗，实际: {click_labels}"
    assert len(close_probe_clicks) == 0, f"严禁先关掉再重开资源储量弹窗，实际: {click_labels}"
    assert harness.ctx.material_cap_cache.get_caps(epoch=harness.ctx.epoch).get("塑料") == 4200
    assert harness.ctx.material_cap_cache.is_probed(epoch=harness.ctx.epoch) is True


def test_193_island_basic_calibration_is_disabled_by_default() -> None:
    """每日固定减时校准已停用，不再进入调度队列。"""
    mod = IslandBasicModule()
    unit = mod.task_units()[0]
    elig = unit.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-20",
            now_ms=1_797_740_000_000,
            desired_config={},
            daily_ledger={},
        )
    )
    assert elig.status is TaskEligibilityStatus.DISABLED
    assert elig.reason == "daily_calibration_retired"
