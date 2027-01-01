"""农田收割与补种原子合并、持久化单模块独立循环与控制台双开关联动回归测试（Issue #268）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    CycleContext,
    EligibilityView,
    EntryVerificationResult,
    FactScope,
    ModuleRegistry,
    TaskEligibilityStatus,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
    TaskScheduler,
    TaskState,
    build_static_scheduler_snapshot,
)
from backend.engine.core.contracts import WakeupQueryView
from backend.engine.core.loop_policy import (
    CORE_ECONOMY_ORDERED_STAGES,
    build_single_module_loop_policy,
)
from backend.engine.modules.island.farm import (
    FACT_FARM_PLOTS,
    FARM_COOLDOWN_NEXT_MATURE_AT_KEY,
    FARM_COOLDOWN_NEXT_WAKE_AT_KEY,
    FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY,
    FarmReplantTask,
    IslandFarmModule,
    _compute_farm_cfg_sig,
    _read_farm_cooldown_value,
    compute_farm_wakeup_at_ms,
    resolve_stored_farm_wake_at_ms,
)
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.schema.normalizer import normalize_desired_config
from backend.schema.share_codec import (
    export_config_share,
    parse_share_input,
    prepare_sanitized_import_payload,
    preview_apply_to_target,
)
from backend.store.database import StateStore
from backend.engine.protocol import EngineSink
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _find_schema_field(assets: Any, path: str) -> dict[str, Any]:
    for tab in assets.schema.get("tabs", []):
        for grp in tab.get("groups", []):
            for fld in grp.get("fields", []):
                if fld.get("path") == path:
                    return fld
    raise AssertionError(f"schema.json 缺少字段: {path}")


def test_farm_dual_switches_linked_in_schema_normalizer_projector_and_share_codec() -> (
    None
):
    """控制台自动收割与开启种植双开关在 schema 说明、后端归一化、调度投影与分享码全链路保持严格联动。"""
    assets = load_static_asset_bundle()
    catalog = assets.seed_catalog

    harvest_field = _find_schema_field(assets, "island.farm.harvest")
    planting_field = _find_schema_field(assets, "island.farm.plantingEnabled")
    assert not harvest_field.get("locked")
    assert not planting_field.get("locked")
    assert "双向联动" in str(harvest_field.get("notice") or "")
    assert "双向联动" in str(planting_field.get("notice") or "")
    assert "开启种植" in str(harvest_field.get("tooltip") or "")
    assert "自动收割" in str(planting_field.get("tooltip") or "")

    # 默认配置两开关同为 True（总开关仍默认 False）
    defaults = assets.clone_default_desired_config()
    assert defaults["island"]["farm"]["enabled"] is False
    assert defaults["island"]["farm"]["harvest"] is True
    assert defaults["island"]["farm"]["plantingEnabled"] is True

    # 1. normalizer：单边关闭 harvest -> 同步关闭 plantingEnabled
    m_off = normalize_desired_config(
        {"island": {"farm": {"enabled": True, "harvest": False}}},
        assets,
        catalog,
    )
    assert m_off["island"]["farm"]["harvest"] is False
    assert m_off["island"]["farm"]["plantingEnabled"] is False

    # 2. normalizer：带 previous_config 单边开启 plantingEnabled -> 同步开启 harvest
    m_on = normalize_desired_config(
        {
            "island": {
                "farm": {"enabled": True, "harvest": False, "plantingEnabled": True}
            }
        },
        assets,
        catalog,
        previous_config=m_off,
    )
    assert m_on["island"]["farm"]["harvest"] is True
    assert m_on["island"]["farm"]["plantingEnabled"] is True

    # 3. normalizer：无 previous_config 历史冲突 (True, False) -> 取逻辑与 False
    m_legacy = normalize_desired_config(
        {
            "island": {
                "farm": {"enabled": True, "harvest": True, "plantingEnabled": False}
            }
        },
        assets,
        catalog,
    )
    assert m_legacy["island"]["farm"]["harvest"] is False
    assert m_legacy["island"]["farm"]["plantingEnabled"] is False

    # 4. scheduling_projector：裸 dict 任一显式为 False 即联动关闭
    proj_off_h = project_scheduling_config(
        {
            "island": {
                "farm": {"enabled": True, "harvest": False, "plantingEnabled": True}
            }
        }
    )
    assert proj_off_h.farm.harvest_enabled is False
    assert proj_off_h.farm.planting_enabled is False

    proj_off_p = project_scheduling_config(
        {
            "island": {
                "farm": {"enabled": True, "harvest": True, "plantingEnabled": False}
            }
        }
    )
    assert proj_off_p.farm.harvest_enabled is False
    assert proj_off_p.farm.planting_enabled is False

    proj_on = project_scheduling_config({"island": {"farm": {"enabled": True}}})
    assert proj_on.farm.harvest_enabled is True
    assert proj_on.farm.planting_enabled is True

    # 5. share_codec：分享码单边携带关闭农田开关时自动同步另一开关
    src_cfg = assets.clone_default_desired_config()
    src_cfg["island"]["farm"]["enabled"] = True
    src_cfg["island"]["farm"]["harvest"] = False
    src_cfg["island"]["farm"]["plantingEnabled"] = False
    exported = export_config_share(src_cfg, assets, catalog, tabs=["island"])
    parsed = parse_share_input(
        share_text=exported["shareCode"],
        json_payload=None,
        requested_tabs=None,
        share_schema=assets.share_schema,
    )
    sanitized, stripped, ignored = prepare_sanitized_import_payload(
        parsed, assets, catalog
    )
    target_cfg = assets.clone_default_desired_config()
    target_cfg["island"]["farm"]["enabled"] = True
    preview = preview_apply_to_target(
        target_cfg, parsed, sanitized, stripped, ignored, assets, catalog
    )
    merged_share = preview["mergedConfig"]
    assert merged_share["island"]["farm"]["harvest"] is False
    assert merged_share["island"]["farm"]["plantingEnabled"] is False

    # 5b. share_codec：外部 JSON 仅单边传入 harvest=False 时自动补齐联动 plantingEnabled=False
    parsed_single = parse_share_input(
        share_text=None,
        json_payload={"island": {"farm": {"harvest": False}}},
        requested_tabs=["island"],
        share_schema=assets.share_schema,
    )
    san_single, str_single, ign_single = prepare_sanitized_import_payload(
        parsed_single, assets, catalog
    )
    preview_single = preview_apply_to_target(
        target_cfg, parsed_single, san_single, str_single, ign_single, assets, catalog
    )
    assert preview_single["mergedConfig"]["island"]["farm"]["harvest"] is False
    assert preview_single["mergedConfig"]["island"]["farm"]["plantingEnabled"] is False


def test_farm_atomic_descriptor_decoupled_from_factory_and_other_modules() -> None:
    """农田收口为唯一常态任务 island.farm:replant，移除独立 harvest BOOTSTRAP 与跨模块软依赖。"""
    reg = build_default_module_registry()

    assert reg.get_task("island.farm:harvest") is None
    replant = reg.get_task("island.farm:replant")
    assert replant is not None
    assert replant.display_name == "农田收割与补种"
    assert replant.role is TaskRole.PRODUCER
    assert any(
        p.fact_key == FACT_FARM_PLOTS and p.scope is FactScope.WAVE
        for p in replant.provides_facts
    )
    assert not any(r.fact_key == FACT_FARM_PLOTS for r in replant.requires_facts)
    assert "island.farm.harvest" in replant.implemented_config_paths
    assert "island.farm.plantingEnabled" in replant.implemented_config_paths

    # 工厂、贸易、居民、联盟募兵不再对 island.farm:plots 声明软依赖
    for tid in (
        "island.factory:produce",
        "island.cargo:berth_1",
        "island.resident:deliver",
        "guild.order:recruit",
    ):
        td = reg.get_task(tid)
        assert td is not None
        assert not any(r.fact_key == FACT_FARM_PLOTS for r in td.requires_facts), tid

    # 农田已脱离旧阶段序
    for stage in CORE_ECONOMY_ORDERED_STAGES:
        assert "island.farm:harvest" not in stage
        assert "island.farm:replant" not in stage


def test_farm_persistent_eligibility_static_snapshot_and_cfg_fingerprint_bypass() -> (
    None
):
    """持久化冷却在 evaluate_eligibility 与停机静态快照生效，配置指纹变更时即时穿透冷却。"""
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "custom"

    reg = ModuleRegistry([IslandFarmModule()])
    unit = reg.get_task_unit("island.farm:replant")
    assert unit is not None

    now_ms = 1_800_000_000_000
    proj = project_scheduling_config(cfg, module_registry=reg)
    cfg_sig = _compute_farm_cfg_sig(proj.farm)
    mature_at = now_ms + 600_000  # 10 分钟后成熟 -> +2 分钟 = 12 分钟后唤醒
    expected_wake = compute_farm_wakeup_at_ms(mature_at)
    assert expected_wake == now_ms + 720_000

    runtime_state = {
        "cooldowns": {
            f"island.farm:{FARM_COOLDOWN_NEXT_MATURE_AT_KEY}": mature_at,
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_AT_KEY}": now_ms + 900_000,
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY}": cfg_sig,
        }
    }

    # 1. 多等待源取更早未来时刻（nextMatureAt+2m = 720s < nextWakeAt = 900s）
    resolved_wake, resolved_tag = resolve_stored_farm_wake_at_ms(
        runtime_state, now_ms=now_ms, farm_cfg=proj.farm
    )
    assert resolved_wake == expected_wake
    assert resolved_tag == "farm_shortest"

    view = EligibilityView(
        account_id=1,
        day_key="2026-12-22",
        now_ms=now_ms,
        desired_config=cfg,
        projection=proj,
        runtime_state=runtime_state,
    )
    elig = unit.evaluate_eligibility(view)
    assert elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig.persistent_schedule is True
    assert elig.wake_at_ms == expected_wake
    assert "等待作物成熟" in elig.reason

    # 2. 停机静态快照直接显示农田独立唤醒倒计时（不再永远显示就绪）
    static_snap = build_static_scheduler_snapshot(
        desired_config=cfg,
        daily_ledger={},
        runtime_state=runtime_state,
        now_ms=now_ms,
        registry=reg,
    )
    assert static_snap["bootstrapTasks"] == []
    farm_rows = [
        t for t in static_snap["tasks"] if t["taskId"] == "island.farm:replant"
    ]
    assert len(farm_rows) == 1
    assert farm_rows[0]["displayName"] == "农田收割与补种"
    assert farm_rows[0]["state"] == "waiting"
    assert farm_rows[0]["reason"] == "waiting_schedule"
    assert farm_rows[0]["wakeAtMs"] == expected_wake

    # 3. 修改种植模式 -> 配置指纹变化 -> 即时穿透持久化冷却变为 RUNNABLE
    cfg_changed = assets.clone_default_desired_config()
    cfg_changed["island"]["farm"]["enabled"] = True
    cfg_changed["island"]["farm"]["plantMode"] = "demand"
    proj_changed = project_scheduling_config(cfg_changed, module_registry=reg)
    view_changed = EligibilityView(
        account_id=1,
        day_key="2026-12-22",
        now_ms=now_ms,
        desired_config=cfg_changed,
        projection=proj_changed,
        runtime_state=runtime_state,
    )
    assert (
        unit.evaluate_eligibility(view_changed).status is TaskEligibilityStatus.RUNNABLE
    )

    # 4. 休眠汇聚标准接口在开启时返回 expected_wake，在关闭双开关时返回 None
    farm_mod = IslandFarmModule()
    cand_on = farm_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            runtime_state=runtime_state,
            desired_config=cfg,
            independent_module_loops=True,
        )
    )
    assert cand_on is not None and cand_on.wake_at_ms == expected_wake
    cfg_disabled = assets.clone_default_desired_config()
    cfg_disabled["island"]["farm"]["enabled"] = True
    cfg_disabled["island"]["farm"]["harvest"] = False
    cfg_disabled["island"]["farm"]["plantingEnabled"] = False
    assert (
        farm_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=runtime_state,
                desired_config=cfg_disabled,
                independent_module_loops=True,
            )
        )
        is None
    )


@pytest.mark.asyncio
async def test_farm_manual_trigger_runs_atomically_during_cooldown_and_recomputes_persisted_wake(
    tmp_path: Path,
) -> None:
    """农田处于持久化冷却等待时，一键直接启动不卡前置事实，单次原子完成收割+补种并重算落盘倒计时。"""
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["cropSettings"] = [
        {"itemId": "玉米", "priority": 1, "stock": 10}
    ]

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    farm_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(65, 110, 72)
    )

    reg = ModuleRegistry([IslandFarmModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    now_ms = harness.bundle.clock.now_ms()
    proj = project_scheduling_config(cfg, module_registry=reg)

    # 预置未来 1 小时持久化冷却（模拟刚跑完处于等待状态）
    store = StateStore(tmp_path / "farm_manual.db", clock=harness.bundle.clock.now_ms)
    acc = store.create_account(
        nickname="农田直启验证号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="farm-manual-268",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    aid = int(acc["id"])
    sink = EngineSink(store)
    store.update_module_cooldowns(
        aid,
        "island.farm",
        {
            FARM_COOLDOWN_NEXT_WAKE_AT_KEY: now_ms + 3_600_000,
            FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY: _compute_farm_cfg_sig(proj.farm),
        },
        now_ms=now_ms,
    )

    ui = {"screen": "hud", "mature": 1, "empty": 0, "seeds": 1}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click
    orig_up = harness.bundle.raw_input.mouse_up
    orig_drag = harness.bundle.ports.input_driver.drag

    def _cap():
        base = orig_cap()
        img = farm_frame if ui["screen"] == "farm" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"{ui['screen']}_m{ui['mature']}_e{ui['empty']}_s{ui['seeds']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_farm" in label or "farm:open" in label:
            ui["screen"] = "farm"
        elif "close_farm" in label or "farm:close" in label:
            ui["screen"] = "hud"

    def _up(x: float, y: float) -> None:
        orig_up(x, y)
        if ui["screen"] == "farm" and ui["mature"] > 0:
            ui["empty"] += ui["mature"]
            ui["mature"] = 0

    def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        orig_drag(sx, sy, ex, ey, **kwargs)
        if (
            "farm_plant:" in str(kwargs.get("label") or "")
            and ui["empty"] > 0
            and ui["seeds"] > 0
        ):
            ui["empty"] -= 1
            ui["seeds"] -= 1

    def _ocr(
        _roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        if ui["screen"] != "farm":
            return []
        if roi_name == "farm_header":
            return [OcrLine(f"农田 成熟:{ui['mature']} 空地:{ui['empty']}", 0.99)]
        if roi_name == "farm_stock":
            return [OcrLine("玉米: 0", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine(f"玉米种子: {ui['seeds']}", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-farm-manual",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=harness.bundle.ports,
        runtime_state=store.get_real_engine_runtime_state(aid),
        clock_fn=harness.bundle.clock.now_ms,
    )
    ctx.post_click_settle_s = 0.0
    ctx.ledger = harness.ledger
    ctx.fact_store = harness.fact_store

    sched = TaskScheduler(
        registry=reg,
        ledger=harness.ledger,
        fact_store=harness.fact_store,
        clock_fn=harness.bundle.clock.now_ms,
        cycle_loop_policy=build_single_module_loop_policy(),
    )
    await sched.hydrate(ctx)

    # 水合后处于持久化 WAITING_SCHEDULE（预置 1 小时冷却受单查 30 分钟上限钳制）
    v0 = sched.get_task_view("island.farm:replant", now_ms=now_ms)
    assert v0.state is TaskState.WAITING and v0.reason == "waiting_schedule"
    assert v0.wake_at_ms == now_ms + 1_800_000

    # 一键直接启动：绝不被缺失/冷却中的前置事实阻塞，单步原子完成收割 + 补种并重算 5 分钟保底持久化倒计时
    sched.request_manual_trigger("island.farm:replant", ctx=ctx, now_ms=now_ms)
    assert (
        sched.prepare_for_manual_trigger_wave(
            task_id="island.farm:replant", now_ms=now_ms, ctx=ctx
        )
        is True
    )
    rec = await sched.step_once(
        ctx, only_task_id="island.farm:replant", manual_trigger=True
    )
    assert rec is not None
    assert rec.task_id == "island.farm:replant"
    assert rec.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rec.outcome.persistent_schedule is True
    assert rec.outcome.made_progress is True
    assert (
        rec.state_after is TaskState.WAITING and rec.reason_after == "waiting_schedule"
    )

    # 验证单次原子任务内同时完成了收割 1 块与补种 1 块，并落盘新冷却（覆盖原 1 小时旧值）
    h_out = ctx.get_module_output("island.farm:harvest")
    r_out = ctx.get_module_output("island.farm:replant")
    assert h_out is not None and h_out.harvested_plots == 1
    assert r_out is not None and r_out.planted_by_crop == {"玉米": 1}

    persisted_cds = store.get_module_cooldowns(aid, "island.farm")
    assert FARM_COOLDOWN_NEXT_WAKE_AT_KEY in persisted_cds
    assert persisted_cds[FARM_COOLDOWN_NEXT_WAKE_AT_KEY] < now_ms + 3_600_000
    assert persisted_cds[FARM_COOLDOWN_NEXT_WAKE_AT_KEY] >= now_ms + 300_000

    # 验证 RealExecutionEngine 独立循环休眠汇聚能够读到农田持久化到期时间
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        platform_ports=harness.bundle.ports,
        clock=harness.bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
        ),
    )
    assert engine is not None
    cand_persisted = IslandFarmModule().resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx,
            now_ms=harness.bundle.clock.now_ms(),
            runtime_state=store.get_real_engine_runtime_state(aid),
            desired_config=cfg,
            independent_module_loops=True,
        )
    )
    assert (
        cand_persisted is not None
        and cand_persisted.wake_at_ms == persisted_cds[FARM_COOLDOWN_NEXT_WAKE_AT_KEY]
    )


def test_farm_due_ms_respects_cfg_sig_and_hash_reader_prefers_authoritative_flat_source() -> (
    None
):
    """审查边界回归：农田唤醒查询同步校验配置指纹，且指纹读取不按哈希数值取 max。"""
    assets = load_static_asset_bundle()
    cfg_custom = assets.clone_default_desired_config()
    cfg_custom["island"]["farm"]["enabled"] = True
    cfg_custom["island"]["farm"]["plantMode"] = "custom"
    proj_custom = project_scheduling_config(cfg_custom)
    sig_custom = _compute_farm_cfg_sig(proj_custom.farm)

    cfg_demand = assets.clone_default_desired_config()
    cfg_demand["island"]["farm"]["enabled"] = True
    cfg_demand["island"]["farm"]["plantMode"] = "demand"

    now_ms = 1_800_000_000_000
    rt_mismatch = {
        "cooldowns": {
            f"island.farm:{FARM_COOLDOWN_NEXT_MATURE_AT_KEY}": now_ms + 600_000,
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_AT_KEY}": now_ms + 720_000,
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY}": sig_custom,
        }
    }

    # 1. 同配置命中持久化冷却；切换 plantMode 后农田唤醒查询同步穿透返回 None
    farm_mod = IslandFarmModule()
    cand_custom = farm_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            runtime_state=rt_mismatch,
            desired_config=cfg_custom,
            independent_module_loops=True,
        )
    )
    assert cand_custom is not None and cand_custom.wake_at_ms == now_ms + 720_000
    assert (
        farm_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt_mismatch,
                desired_config=cfg_demand,
                independent_module_loops=True,
            )
        )
        is None
    )

    # 2. 扁平权威 cooldowns 存较小的新哈希、嵌套 moduleCooldowns 残留较大的旧哈希时，必须采信权威扁平值
    stale_larger_sig = sig_custom + 999_999
    rt_split = {
        "cooldowns": {
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_AT_KEY}": now_ms + 500_000,
            f"island.farm:{FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY}": sig_custom,
        },
        "moduleCooldowns": {
            "island.farm": {
                FARM_COOLDOWN_NEXT_WAKE_AT_KEY: now_ms + 500_000,
                FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY: stale_larger_sig,
            }
        },
    }
    assert (
        _read_farm_cooldown_value(
            rt_split, FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY, pick_max=False
        )
        == sig_custom
    )
    wake_ms, _ = resolve_stored_farm_wake_at_ms(
        rt_split, now_ms=now_ms, farm_cfg=proj_custom.farm
    )
    assert wake_ms == now_ms + 500_000


@pytest.mark.asyncio
async def test_farm_atomic_replant_enter_failure_returns_degraded_and_preempt_does_not_persist_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """审查边界回归：补种进场失败读取 EntryVerificationResult.reason 返回 DEGRADED；中途抢占不提前落盘冷却。"""
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFarmModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    unit = FarmReplantTask()
    tctx = harness.ctx
    tctx.current_task_id = "island.farm:replant"

    async def _fake_harvest_execute(
        _ctx: Any, *, entry: Any = None, session: Any = None
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        return TaskExecutionDraft.completed(
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="no_mature",
        )

    async def _fake_harvest_withdraw(
        _ctx: Any, *, reason: Any, session: Any = None
    ) -> None:
        _ = (reason, session)

    async def _fake_enter_replant_fail(_ctx: Any) -> EntryVerificationResult:
        return EntryVerificationResult.failed(
            "补种面板正交验真失败模拟", target_name="农田"
        )

    monkeypatch.setattr(unit._harvest_phase, "execute", _fake_harvest_execute)
    monkeypatch.setattr(unit._harvest_phase, "withdraw", _fake_harvest_withdraw)
    monkeypatch.setattr(unit, "_enter_replant_phase", _fake_enter_replant_fail)

    atomic_entry = EntryVerificationResult.ok(
        target_name="农田",
        ocr_summary="ok",
        panel_session={
            "_atomic_mode": "atomic_harvest_replant",
            "harvest_entry": EntryVerificationResult.ok(
                target_name="农田",
                ocr_summary="ok",
                panel_session={"lattice_walk": True},
            ),
            "skip_gate_hit": False,
        },
    )
    degraded_draft = await unit.execute(tctx, entry=atomic_entry)
    assert degraded_draft.status is TaskOutcomeStatus.DEGRADED
    assert "补种面板正交验真失败模拟" in degraded_draft.error_reason

    # 2. 中途抢占时返回 PREEMPTED 且绝不提前落盘 nextMatureAt / nextWakeAt
    async def _fake_enter_replant_ok(_ctx: Any) -> EntryVerificationResult:
        return EntryVerificationResult.ok(
            target_name="农田", ocr_summary="ok", panel_session={}
        )

    async def _fake_replant_preempt(_ctx: Any, *, entry: Any) -> TaskExecutionDraft:
        _ = entry
        return TaskExecutionDraft.preempted(claimed_made_progress=True)

    monkeypatch.setattr(unit, "_enter_replant_phase", _fake_enter_replant_ok)
    monkeypatch.setattr(unit, "_execute_replant_phase", _fake_replant_preempt)

    preempt_draft = await unit.execute(tctx, entry=atomic_entry)
    assert preempt_draft.status is TaskOutcomeStatus.PREEMPTED
    assert preempt_draft.daily_commit_fn is None
    assert (
        _read_farm_cooldown_value(tctx.runtime_state, FARM_COOLDOWN_NEXT_MATURE_AT_KEY)
        is None
    )
    assert (
        _read_farm_cooldown_value(tctx.runtime_state, FARM_COOLDOWN_NEXT_WAKE_AT_KEY)
        is None
    )
