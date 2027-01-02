"""Spec #45 / Ticket #52 最终 Contract 切流与全量 10+1 模块跨边界协同契约测试。

覆盖核心接缝与不变量：
1. `build_default_module_registry()` 显式装配全部 10 类已实现玩法模块 + `island.floater`，
   `derive_capabilities()` 与 `RealExecutionEngine.get_capabilities()` 完全动态推导且无硬编码 `MVP_CONNECTED_REAL_MODULES`；
2. `island.building` 与 `welfare.daily` 在扁平化调度器下协同处理训练营/冶炼厂挂机经验气泡：
   全量注册时仅执行 1 次、零重复点击、不互相抢占 5h 冷却，「建筑」卡片准确显示已收取；
3. `island.gather` 与 `island.floater` 协同合成「资源」卡片：
   在各推盘边界均零重复 `headerStats`/`kvList` 字段，
   且 7 行满仓时 `all_raw_full` 准确协同短路 `island.floater`；
4. `RealExecutionEngine` 默认构造直连 `TaskScheduler` + `SharedResourceLedger` + `CardAssembler` + 默认 `ModuleRegistry`，
   中间快照推盘不冻结后续任务实时时钟。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine import capabilities as cap_mod
from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    resolve_account_capabilities,
)
from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    CardAssembler,
    CycleContext,
    ModuleRegistry,
    SharedResourceLedger,
    TaskScheduler,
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
    """默认注册表显式装配 13 类一等玩法模块（含拾荒/钓鱼/潜水/漂浮物，旧单体 island.gather 已退役），能力表 100% 动态推导。"""
    assert not hasattr(cap_mod, "MVP_CONNECTED_REAL_MODULES")

    reg = build_default_module_registry()
    expected_module_ids = {
        "island.basic",
        "island.building",
        "island.farm",
        "island.factory",
        "island.gather.salvage",
        "island.gather.fishing",
        "island.gather.diving",
        "island.floater",
        "island.cargo",
        "island.choiceEvent",
        "guild.order",
        "island.resident",
        "activity.weekOrder",
        "island.museum",
        "island.equip",
        "island.pet.breed",
        "island.homeland",
        "hero.growth",
        "hero.recruit",
        "antique.recruit",
        "antique.core",
        "welfare.daily",
        "welfare.adShop",
        "hero.adRecruit",
        "antique.adRecruit",
        "battle.arena",
        "battle.league",
        "battle.trial",
        "battle.trial.adSweep",
        "battle.stage.adAfk",
        "world.radar",
        "world.treasureLoot",
        "cityWar.core",
    }
    assert set(reg.module_ids) == expected_module_ids
    assert "island.gather" not in reg

    caps = reg.derive_capabilities()
    assert set(caps.keys()) == set(ALL_CAPABILITY_MODULE_IDS)
    assert caps["island.floater"] == "connected"
    assert caps["island.gather"] == "unimplemented"
    assert caps["island.gather.enhance"] == "unimplemented"
    assert caps["island.gather.extra"] == "unimplemented"
    expected_connected = {
        "island.basic",
        "island.building",
        "island.farm",
        "island.factory",
        "island.gather.salvage",
        "island.gather.fishing",
        "island.gather.diving",
        "island.floater",
        "island.cargo",
        "island.choiceEvent",
        "island.resident",
        "guild.order",
        "activity.weekOrder",
        "hero.growth",
        "hero.recruit",
        "antique.recruit",
        "welfare.daily",
        "welfare.adShop",
        "hero.adRecruit",
        "antique.adRecruit",
        "battle.trial",
        "battle.trial.adSweep",
        "battle.stage.adAfk",
        "world.radar",
        "cityWar.core",
    }
    assert {k for k, v in caps.items() if v == "connected"} == expected_connected
    assert {k for k, v in caps.items() if v == "partial"} == {
        "island.museum",
        "island.equip",
        "island.pet.breed",
        "island.homeland",
        "antique.core",
        "battle.arena",
        "battle.league",
        "world.treasureLoot",
    }
    assert all(
        v == "unimplemented"
        for k, v in caps.items()
        if k not in expected_connected
        and k not in {"island.museum", "island.equip", "island.pet.breed", "island.homeland", "antique.core", "battle.arena", "battle.league", "world.treasureLoot"}
    )

    # build_default_capabilities("wechat_vision") 也与注册表完全一致
    assert cap_mod.build_default_capabilities("wechat_vision") == caps

    # 复合聚合校验（ADR-0029 字段级真相口径）：island:采集 5/12 为 partial，资源卡片与配置分组同口径均为 partial
    assets = load_static_asset_bundle()
    resolved_full = resolve_account_capabilities(assets, caps, "wechat_vision")
    assert resolved_full["sections"]["island:采集"] == "partial"
    assert resolved_full["logCards"]["资源"] == "partial"

    from backend.engine.modules.island.basic import IslandBasicModule
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.island.gather import IslandSalvageModule

    subset_reg = ModuleRegistry([IslandBasicModule(), IslandSalvageModule(), IslandFloaterModule()])
    resolved_subset = resolve_account_capabilities(
        assets, subset_reg.derive_capabilities(), "wechat_vision"
    )
    assert resolved_subset["sections"]["island:采集"] == "partial"
    assert resolved_subset["logCards"]["资源"] == "partial"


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
    f_hud = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 22, 12), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x1, y1 = max(0, cx - aw // 2), max(0, cy - ah // 2)
        f_hud[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
    )

    def _coord_ocr_resolver(_roi, _fid, roi_name, _bbox):
        if roi_name == "training_smelter_bubble":
            if any(c.label == "stage6:facility_bubbles:claim" for c in bundle.raw_input.clicks):
                return []
            return [OcrLine(text="可领取 经验", bbox=(360, 560, 520, 610), confidence=0.95)]
        if roi_name == "basic_materials_bar":
            return [
                OcrLine(text=t, confidence=0.99)
                for t in (
                    "木材 50/50",
                    "塑料 50/50",
                    "碎布 50/50",
                    "鱼 50/50",
                    "废金属 50/50",
                    "玻璃 50/50",
                    "海藻 50/50",
                )
            ]
        return []

    bundle.ocr._resolver = _coord_ocr_resolver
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
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger()
    scheduler = TaskScheduler(registry=registry, ledger=ledger)
    ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch=epoch,
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        degradation=safety.degradation,
        registered_module_ids=registry.module_ids,
    )
    ctx.ledger = ledger
    ctx.post_click_settle_s = 0.0

    async def _run_body(_attempt: int) -> CycleContext:
        await scheduler.hydrate(ctx)
        await scheduler.drain_until_quiescent(ctx)
        return ctx

    out = await safety.run_guarded_cycle(_run_body, desired_config=cfg)
    assert out.status == "completed"
    ctx = out.result

    # 仅点击 1 次训练营/冶炼厂经验气泡（绝不因 welfare.daily 与 island.building 重复点击）
    bubble_clicks = [c for c in bundle.raw_input.clicks if c.label == "stage6:facility_bubbles:claim"]
    assert len(bubble_clicks) == 1

    # 「建筑」卡片必须显示「已收取」（不能被 welfare.daily 抢先写入冷却导致误报 cooldown_active）
    fb_res = ctx.get_module_output("island.building:facility_bubbles")
    assert fb_res is not None
    assert fb_res.claimed is True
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

    t0_ms = _shanghai_ms(2025, 12, 13, 10, 35)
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

    # 默认构造即已装配全量 13 类一等模块注册表（含拾荒/钓鱼/潜水/漂浮物，旧 island.gather 已退役）
    assert engine.module_registry is not None
    assert "island.floater" in engine.module_registry
    assert "island.gather.salvage" in engine.module_registry
    assert "island.gather.fishing" in engine.module_registry
    assert "island.gather.diving" in engine.module_registry
    assert "island.gather" not in engine.module_registry
    engine_caps = engine.get_capabilities()
    assert engine_caps["island.gather.salvage"] == "connected"
    assert engine_caps["island.gather.fishing"] == "connected"
    assert engine_caps["island.gather.diving"] == "connected"
    assert engine_caps["island.floater"] == "connected"
    assert engine_caps["island.gather"] == "unimplemented"

    import copy

    pushed_snapshots: list[dict[str, Any]] = []
    orig_push = sink.push_snapshot

    async def _spy_push(aid: int, **kwargs: Any) -> int:
        pushed_snapshots.append(copy.deepcopy(kwargs.get("modules") or {}))
        return await orig_push(aid, **kwargs)

    sink.push_snapshot = _spy_push  # type: ignore[method-assign]

    await engine.start(acc_id, cfg, config_revision=1)

    # 执行完整周期：满仓时主动补采（拾荒/钓鱼/潜水）短路，而 island.floater 按 ADR-0033 每 15 分钟无条件巡海扫描
    step_res = await engine.step_duty_cycle(acc_id)
    assert step_res == "cycled"
    assert bundle.window.stream_start_count == 1
    assert bundle.window.stream_stop_count == 1

    # 双边界与静止刷盘全量校验：「资源」复合卡片固定顺序、零重复 headerStats / kvList / grid.items
    assert len(pushed_snapshots) >= 3
    expected_header_order = ["战力", "金币", "钻石", "收集器", "拾荒", "钓鱼", "潜水", "漂浮物"]
    for cp_idx, mods in enumerate(pushed_snapshots, start=1):
        res_layout = mods["资源"]["layout"]
        h_labels = [h["label"] for h in res_layout["headerStats"]]
        kv_labels = [k["label"] for k in res_layout["kvList"]]
        assert h_labels == expected_header_order, f"检查点 {cp_idx} headerStats 顺序或去重异常: {h_labels}"
        assert len(kv_labels) == len(set(kv_labels)), f"检查点 {cp_idx} kvList 存在重复: {kv_labels}"
        assert kv_labels.count("外海漂浮物冷却") == 1
        if "grid" in res_layout:
            grid_ids = [item["id"] for item in res_layout["grid"]["items"]]
            assert len(grid_ids) == 7 and len(grid_ids) == len(set(grid_ids)), (
                f"检查点 {cp_idx} grid.items 存在重复或缺失: {grid_ids}"
            )

    # 检查点 4（阶段 6 完成后）：同样无重复字段，且全部卡片无 unimplemented 键
    snap_cp4 = store.get_runtime_snapshot(acc_id)
    assert snap_cp4 is not None
    res_cp4 = snap_cp4["modules"]["资源"]["layout"]
    assert [h["label"] for h in res_cp4["headerStats"]] == expected_header_order
    assert len(res_cp4["grid"]["items"]) == 7
    assert set(snap_cp4["modules"].keys()) == {
        "登录与连接",
        "资源",
        "建筑",
        "工厂",
        "农田",
        "居民需求",
        "贸易港口",
        "博物馆探宝",
        "装备厂",
        "海兽",
        "英雄",
        "藏品",
        "联盟",
        "试炼副本",
        "竞技场",
        "积分赛",
        "福利",
        "世界",
        "活动",
    }

    await engine.stop(acc_id)


@pytest.mark.asyncio
async def test_resource_composite_card_single_module_degradation_alert_isolation(
    tmp_path: Path,
) -> None:
    """四采集模块协同运行中，单模块（拾荒）导航异常退回干净 HUD 局部降级时，「资源」卡片挂告警且同轮钓鱼/潜水/漂浮物不受阻断。"""
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.island.gather import (
        IslandDivingModule,
        IslandFishingModule,
        IslandSalvageModule,
    )

    store = StateStore(tmp_path / "coord_deg.db")
    sink = EngineSink(store)
    assets = load_static_asset_bundle()
    acc = store.create_account(
        nickname="采集降级隔离号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="RES_DEG_ISO",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs={},
    )
    acc_id = int(acc["id"])
    epoch = "ep-res-deg-iso"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    # 给干净 HUD 加上可检测漂浮物，验证拾荒局部降级后阶段 6 漂浮物仍正常打捞
    cx, cy = 470, 960
    cv2.ellipse(f_hud, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
    cv2.rectangle(f_hud, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
    cv2.rectangle(f_hud, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)

    t0_ms = _shanghai_ms(2025, 12, 13, 10, 35)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    # 木材未满触发拾荒；鱼/废金属/玻璃/海藻满仓使钓鱼/潜水完成态跳过；拾荒点击原料栏后无「资源储量」标题 -> 退回干净 HUD 局部降级
    bundle.ocr.register(
        "hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("塑料: 450/500", 0.99),
            OcrLine("木材: 100/500", 0.99),
            OcrLine("碎布: 450/500", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )

    registry = ModuleRegistry(
        [
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            IslandDivingModule(exit_settle_s=0.0),
            IslandFloaterModule(),
        ]
    )
    cfg: dict[str, Any] = {
        "gather": {
            "salvage": True,
            "fishing": True,
            "diving": True,
            "floater": True,
            "floaterCollectWhenFull": False,
        }
    }
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=acc_id,
        epoch=epoch,
        sink=sink,
        hud_gate_config=HudGateConfig(),
        config=SafetyRuntimeConfig(),
    )
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger()
    scheduler = TaskScheduler(registry=registry, ledger=ledger)
    ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch=epoch,
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        degradation=safety.degradation,
        registered_module_ids=registry.module_ids,
    )
    ctx.ledger = ledger
    ctx.post_click_settle_s = 0.0
    ctx.set_module_param("island.floater.scan_frames", 3)

    async def _run_iso_body(_attempt: int) -> CycleContext:
        await scheduler.hydrate(ctx)
        await scheduler.drain_until_quiescent(ctx)
        return ctx

    out = await safety.run_guarded_cycle(_run_iso_body, desired_config=cfg)
    assert out.status == "completed"
    assert out.breaker is None
    ctx = out.result

    # 仅拾荒子任务局部降级，同轮钓鱼/潜水满仓不降级，漂浮物不受阻断照常打捞
    assert safety.degradation.is_task_degraded("island.gather.salvage:collect") is True
    assert safety.degradation.is_task_degraded("island.gather.fishing:collect") is False
    assert safety.degradation.is_task_degraded("island.gather.diving:collect") is False
    assert safety.degradation.is_task_degraded("island.floater:scan") is False
    assert "island.gather.fishing:collect" not in ctx.executed_tasks or (
        ctx.get_module_output("island.gather.fishing") is not None
        and ctx.get_module_output("island.gather.fishing").skipped_reason == "warehouse_full"
    )
    assert "island.gather.diving:collect" not in ctx.executed_tasks or (
        ctx.get_module_output("island.gather.diving") is not None
        and ctx.get_module_output("island.gather.diving").skipped_reason == "warehouse_full"
    )
    assert "island.floater" in ctx.executed_modules
    fl_res = ctx.get_module_output("island.floater:scan")
    assert fl_res is not None and fl_res.scanned is True

    cards = CardAssembler(registry).assemble_cards(ctx)
    res_card = cards["资源"]
    assert res_card["layout"]["alert"]["type"] == "warning"
    assert "资源储量" in res_card["layout"]["alert"]["message"]
    header_labels = [h["label"] for h in res_card["layout"]["headerStats"]]
    assert header_labels == ["战力", "金币", "钻石", "收集器", "拾荒", "钓鱼", "潜水", "漂浮物"]
    header_map = {h["label"]: h["value"] for h in res_card["layout"]["headerStats"]}
    assert header_map["拾荒"] == "局部降级"
    kv_labels = [k["label"] for k in res_card["layout"]["kvList"]]
    assert len(kv_labels) == len(set(kv_labels))
    grid_ids = [item["id"] for item in res_card["layout"]["grid"]["items"]]
    assert len(grid_ids) == 7 and len(grid_ids) == len(set(grid_ids))
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
