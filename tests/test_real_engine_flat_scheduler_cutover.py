"""工单 #81 公共接缝离线虚拟时钟确定性回放测试：
切流 `RealExecutionEngine` 至扁平 `TaskScheduler` 内核、5~10 分钟队列静止重置休眠、
`P0` 截断轻量/过线转全量排空、极端 0 `ready` 静默护栏、角色级安全护栏跨层协同、
双边界快照推盘与实效任务事件。
"""

from __future__ import annotations

import asyncio
import copy
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    BaseGameplayModule,
    CardContribution,
    CycleContext,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskRole,
)
from backend.engine.modules.island.basic import IslandBasicModule
from backend.engine.modules.island.floater import IslandFloaterModule
from backend.engine.modules.island.gather import (
    GATHER_AUTO_GEAR_ROI,
    IslandFishingModule,
    IslandSalvageModule,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import FunctionTaskUnit

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(
    year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0
) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp()
        * 1000
    )


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(tpl_store: VisionTemplateStore) -> np.ndarray:
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(frame, tpl_store, name)
    return frame


def _make_spinning_gear_pair(tpl_store: VisionTemplateStore) -> tuple[np.ndarray, np.ndarray]:
    f_a = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 95, 120), dtype=np.uint8)
    _paste_anchor(f_a, tpl_store, "red_back_btn")
    f_b = f_a.copy()
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    f_a[gy1:gy2, gx1:gx2] = (40, 40, 40)
    f_b[gy1:gy2, gx1:gx2] = (220, 220, 220)
    return f_a, f_b


class _ContractTradeBerthsModule(BaseGameplayModule):
    """遵循原生 AutonomousTaskUnit 契约的贸易双泊位模块（1号泊位缺布匹，2号泊位 P1 返航定时）。"""

    descriptor = ModuleDescriptor(
        module_id="island.cargo",
        target_card="贸易港口",
        domain="island",
        demand_source="trade",
        establishes_reservation=True,
    )

    def __init__(self, *, berth2_return_delay_ms: int = 120_000) -> None:
        self.berth2_return_delay_ms = berth2_return_delay_ms
        self.execution_log: list[str] = []
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易订单·1号泊位",
                    group_display_name="贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=11,
                    priority_group="island.cargo",
                    finish_scope=FinishScope.CYCLE,
                    demand_source="trade",
                    establishes_reservation=True,
                    watched_config_paths=(("island", "cargo"),),
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_berth1,
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_2",
                    display_name="贸易订单·2号泊位",
                    group_display_name="贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=12,
                    priority_group="island.cargo",
                    finish_scope=FinishScope.CYCLE,
                    demand_source="trade",
                    establishes_reservation=True,
                    watched_config_paths=(("island", "cargo"),),
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_berth2,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        if not view.projection.trade.enabled:
            return TaskEligibility.disabled("trade_disabled")
        return TaskEligibility.runnable()

    async def _exec_berth2(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.execution_log.append("island.cargo:berth_2")
        return TaskExecutionOutcome.waiting_schedule(
            ctx.now_ms() + self.berth2_return_delay_ms,
            persistent=False,
            wait_summary="2号货船返航中",
            made_progress=False,
        )

    async def _exec_berth1(self, ctx: CycleContext) -> TaskExecutionOutcome:
        task_id = "island.cargo:berth_1"
        self.execution_log.append(task_id)
        assert ctx.ledger is not None
        assert ctx.demand_table is not None
        cloth_qty = ctx.ledger.stock.get("布匹", 0)
        if cloth_qty >= 2:
            ctx.ledger.record_stock_delta({"布匹": -2})
            ctx.demand_table.clear_source(task_id)
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE,
                made_progress=True,
                event=TaskEventContribution(
                    module="贸易港口",
                    status="success",
                    title="1号贸易货船满载发船",
                    desc="装船布匹×2 并发船",
                ),
            )
        ctx.demand_table.set_demands(task_id, {"布匹": 2})
        return TaskExecutionOutcome.waiting_schedule(
            ctx.now_ms() + 300_000,
            persistent=False,
            wait_summary="等待布匹×2",
            made_progress=False,
        )

    def on_guard_recovered(
        self, ctx: CycleContext, *, clear_ephemeral_schedules: bool = False
    ) -> None:
        from backend.engine.modules.island.cargo import IslandCargoModule

        IslandCargoModule().on_guard_recovered(
            ctx, clear_ephemeral_schedules=clear_ephemeral_schedules
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return CardContribution(
            card_name="贸易港口",
            latest={"ts": ctx.now_ms(), "status": "info", "title": "贸易港口已同步", "desc": ""},
            header_stats=[{"label": "出港访问", "value": str(len(self.execution_log))}],
        )


class _ContractResidentFishConsumerModule(BaseGameplayModule):
    """仅消耗自由库存（不触发刚性补采拆解）的居民订单模块：等待空闲补满钓鱼回库后二次唤醒交单。"""

    descriptor = ModuleDescriptor(
        module_id="island.resident",
        target_card="居民需求",
        domain="island",
        demand_source="resident",
        establishes_reservation=False,
    )

    def __init__(self, *, world_stock: dict[str, int]) -> None:
        self.runs = 0
        self.delivered = False
        self._world_stock = world_stock
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.resident:deliver",
                    display_name="居民订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=30,
                    finish_scope=FinishScope.DAILY,
                    demand_source="resident",
                    establishes_reservation=False,
                    watched_config_paths=(("island", "resident"),),
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_deliver,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        if not view.projection.resident.enabled:
            return TaskEligibility.disabled("resident_disabled")
        return TaskEligibility.runnable()

    async def _exec_deliver(self, ctx: CycleContext) -> TaskExecutionOutcome:
        task_id = "island.resident:deliver"
        self.runs += 1
        assert ctx.ledger is not None
        assert ctx.demand_table is not None
        if ctx.ledger.stock.get("鱼", 0) >= 400:
            self._world_stock["鱼"] = max(0, self._world_stock["鱼"] - 100)
            ctx.ledger.record_stock_delta({"鱼": -100})
            ctx.demand_table.clear_source(task_id)
            self.delivered = True
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.DAILY,
                made_progress=True,
                event=TaskEventContribution(
                    module="居民需求",
                    status="success",
                    title="居民订单已交付",
                    desc="交付鲜鱼订单 1 笔",
                ),
            )
        ctx.demand_table.set_demands(task_id, {"鱼": 400})
        return TaskExecutionOutcome.waiting_schedule(
            ctx.now_ms() + 300_000,
            persistent=False,
            wait_summary="等待鱼×400",
            made_progress=False,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return CardContribution(
            card_name="居民需求",
            latest={"ts": ctx.now_ms(), "status": "info", "title": "居民需求已同步", "desc": ""},
            header_stats=[{"label": "已交付", "value": "1 单" if self.delivered else "0 单"}],
        )


class _ContractClothFactoryModule(BaseGameplayModule):
    """消耗碎布秒产布匹的工厂排产模块（使刚在 P1 补满的碎布降回未满仓，验证静止前空闲补满兜底复检）。"""

    descriptor = ModuleDescriptor(
        module_id="island.factory",
        target_card="工厂",
        domain="island",
    )

    def __init__(self, *, world_stock: dict[str, int]) -> None:
        self.runs = 0
        self._world_stock = world_stock
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    supplies_categories=("crafted",),
                    watched_config_paths=(("island", "factory"),),
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_produce,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        if not (view.projection.factory.enabled and view.projection.factory.produce_enabled):
            return TaskEligibility.disabled("factory_disabled")
        return TaskEligibility.runnable()

    async def _exec_produce(self, ctx: CycleContext) -> TaskExecutionOutcome:
        from backend.engine.demand_deduction_planner import compute_priority_deducted_demands

        self.runs += 1
        assert ctx.ledger is not None
        assert ctx.demand_table is not None
        rows = ctx.demand_table.active_rows(projection=ctx.projection, degradation=ctx.degradation)
        plan = compute_priority_deducted_demands(
            rows,
            stock=ctx.ledger.stock,
            in_progress=ctx.ledger.in_progress,
            expand_recipes=False,
        )
        need_cloth = int(plan.crafted_net_demands.get("布匹", 0))
        if need_cloth > 0 and ctx.ledger.stock.get("碎布", 0) >= 60:
            self._world_stock["碎布"] = max(0, self._world_stock["碎布"] - 60)
            ctx.ledger.record_stock_delta({"碎布": -60, "布匹": 2})
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE,
                made_progress=True,
                event=TaskEventContribution(
                    module="工厂",
                    status="success",
                    title="材料厂秒产完成",
                    desc="秒产布匹×2（消耗碎布×60）",
                ),
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=False,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return CardContribution(
            card_name="工厂",
            latest={"ts": ctx.now_ms(), "status": "info", "title": "工厂已同步", "desc": ""},
            header_stats=[{"label": "排产趟数", "value": str(self.runs)}],
        )


@pytest.mark.asyncio
async def test_slice1_quiescence_idle_fill_recheck_wake_downstream_and_unified_5_to_10m_cooldown(
    tmp_path: Path,
) -> None:
    """验收项 1：
    - RealExecutionEngine 主循环切流至扁平 TaskScheduler；
    - P1 拾荒补齐碎布 -> 工厂秒产布匹消耗碎布（导致碎布 440/500 重新未满仓） -> 贸易1号船发船；
    - P3 末尾钓鱼空闲补满鱼(100->500) -> 经账本重算唤醒阻塞中的居民订单继续排空交单（又消耗鱼 500->400）；
    - 临近队列静止前自动触发「主动补采空闲补满兜底复检」：重激活因后续工厂/居民消耗而重新未满仓的拾荒与钓鱼补回 500/500；
    - 彻底达成队列静止后立即停 SCStream，进入统一 5~10 分钟随机轮间冷却（300s~600s，废除 4~8/12~20m 双档）；
    - 休眠期内 P1~P3 定时到期（贸易2号船返航）、配置热更新与跨 Asia/Shanghai 00:00 午夜均绝不提前打破休眠。
    """
    # 设在 23:56:00 启动，以便排空后休眠 5~10 分钟自然跨越次日 00:00:00 午夜
    t0_ms = _shanghai_ms(2026, 12, 15, 23, 56, 0)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_sub_a, f_sub_b = _make_spinning_gear_pair(tpl_store)

    world: dict[str, Any] = {
        "phase": "hud",
        "tick": 0,
        "salvage_entries": 0,
        "fishing_entries": 0,
        "stock": {
            "鱼": 100,
            "木材": 500,
            "塑料": 500,
            "碎布": 0,
            "废金属": 500,
            "玻璃": 500,
            "海藻": 500,
        },
    }

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dynamic_capture():
        base = orig_capture()
        ph = world["phase"]
        if ph in ("storage", "go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=ph,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if ph in ("salvage", "fishing"):
            world["tick"] += 1
            img = f_sub_a if world["tick"] % 2 == 1 else f_sub_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=ph,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            world["phase"] = "storage"
        elif "click_storage_get" in label:
            world["phase"] = "go_get"
        elif "click_go_get" in label:
            world["phase"] = "hud"
        elif "gather:salvage:enter_subscene" in label:
            world["phase"] = "salvage"
            world["salvage_entries"] += 1
        elif "gather:fishing:enter_subscene" in label:
            world["phase"] = "fishing"
            world["fishing_entries"] += 1
        elif "gather:salvage:exit_red_back" in label:
            world["phase"] = "hud"
            world["stock"]["木材"] = 500
            world["stock"]["塑料"] = 500
            world["stock"]["碎布"] = 500
        elif "gather:fishing:exit_red_back" in label:
            world["phase"] = "hud"
            world["stock"]["鱼"] = 500

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr, _frame_id, roi_name, _roi_bbox):
        if roi_name == "top_bar":
            return [OcrLine("LV.30 战力: 200万 钻石: 1500 金币: 300万", 0.99)]
        if roi_name == "basic_materials_bar":
            st = world["stock"]
            return [
                OcrLine(f"鱼 {st['鱼']}/500", 0.99),
                OcrLine(f"塑料 {st['塑料']}/500", 0.99),
                OcrLine(f"木材 {st['木材']}/500", 0.99),
                OcrLine(f"碎布 {st['碎布']}/500", 0.99),
                OcrLine(f"废金属 {st['废金属']}/500", 0.99),
                OcrLine(f"玻璃 {st['玻璃']}/500", 0.99),
                OcrLine(f"海藻 {st['海藻']}/500", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if world["phase"] == "storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if world["phase"] == "go_get" else []
        if roi_name == "go_get_btn":
            return [OcrLine("前往", 0.99)]
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_capsules":
            return [
                OcrLine("满仓", 0.99, bbox=(260, 355, 320, 385)),
                OcrLine("满仓", 0.99, bbox=(450, 355, 510, 385)),
                OcrLine("满仓", 0.99, bbox=(620, 355, 680, 385)),
            ]
        if roi_name == "fishing_bottom":
            return [OcrLine("图鉴 自动", 0.99)]
        if roi_name == "fishing_fish_count":
            return [OcrLine("500", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["cargo"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["skipProductionRequiredOrders"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "resident"]
    cfg["gather"]["salvage"] = True
    cfg["gather"]["fishing"] = True
    cfg["gather"]["floater"] = True
    cfg["gather"]["floaterCollectWhenFull"] = True

    store = StateStore(tmp_path / "cutover_slice1.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="切流测试1号",
        channel="微信小游戏",
        server_name="101服",
        server_no="101",
        account_code="CUTOVER_S1",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    # 预置当日减时校准完成，专注验证主排空与空闲兜底复检
    store.update_real_engine_daily_ledger(
        aid,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=600,
    )

    trade_mod = _ContractTradeBerthsModule(berth2_return_delay_ms=120_000)
    resident_mod = _ContractResidentFishConsumerModule(world_stock=world["stock"])
    factory_mod = _ContractClothFactoryModule(world_stock=world["stock"])
    salvage_mod = IslandSalvageModule(exit_settle_s=0.0)
    fishing_mod = IslandFishingModule(exit_settle_s=0.0)
    floater_mod = IslandFloaterModule()
    basic_mod = IslandBasicModule()

    registry = ModuleRegistry(
        [
            basic_mod,
            trade_mod,
            resident_mod,
            factory_mod,
            floater_mod,
            salvage_mod,
            fishing_mod,
        ]
    )

    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            module_params={"island.floater.scan_frames": 2, "island.gather.poll_interval_s": 1.0, "island.gather.max_dwell_s": 30.0},
        ),
    )

    store.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    store.complete_account_start_sync(aid)

    res = await engine.step_duty_cycle(aid)
    assert res == "cycled"

    # 1. 验证 ADR-0027 模块独立循环闭环（零跨模块动态优先级继承、零同波次即时强唤）：
    # - Wave 1：贸易1号船缺布匹写模块需求表并独立冷却；居民缺鱼写表并独立冷却；
    #   拾荒/钓鱼按 80% 低水位独立补采至 500；工厂本波碎布仍不足(先于 P3 拾荒执行)；
    # - 队列达成静止后进入统一 5~10 分钟轮间冷却，且 evt-state.scheduler 输出 moduleDemandTable 且无废弃联动字段。
    assert trade_mod.execution_log.count("island.cargo:berth_1") == 1
    assert resident_mod.runs == 1
    assert resident_mod.delivered is False
    assert world["salvage_entries"] == 1
    assert world["fishing_entries"] == 1
    assert world["stock"]["碎布"] == 500
    assert world["stock"]["鱼"] == 500

    # 2. 达成队列静止后必须立即停止 SCStream 并切入统一 5~10 分钟 (300s~600s) 随机轮间冷却
    assert bundle.window.stream_start_count >= 1
    assert bundle.window.is_streaming() is False
    assert engine.get_run_status(aid) == "cooling"

    end_ms = bundle.clock.now_ms()
    rt = store.get_real_engine_runtime_state(aid)
    assert rt["lastCooldownTier"] == "quiescent"
    assert rt["nextWakeMinAt"] == end_ms + 300_000
    assert rt["nextWakeMaxAt"] == end_ms + 600_000
    cooldown_s = (rt["nextWakeAt"] - end_ms) / 1000.0
    assert 300.0 <= cooldown_s <= 600.0

    snap_cool = store.get_runtime_snapshot(aid)
    assert snap_cool is not None
    assert snap_cool["scheduler"]["queueState"] == "quiescent"
    assert snap_cool["scheduler"]["nextWakeAtMs"] == rt["nextWakeAt"]
    assert snap_cool["scheduler"]["nextWakeKind"] == "regular"
    assert "ledgerFreshness" not in snap_cool["scheduler"]
    assert isinstance(snap_cool["scheduler"].get("moduleDemandTable"), list)
    table_sources = {row["sourceId"] for row in snap_cool["scheduler"]["moduleDemandTable"]}
    assert {"island.cargo:berth_1", "island.resident:deliver"}.issubset(table_sources)
    for t_view in snap_cool["scheduler"]["tasks"]:
        assert "inheritedFrom" not in t_view
        assert "unmetReasons" not in t_view

    # 3. 休眠期内：
    # (a) 推进 130s -> P1 贸易2号船返航定时(120s)已到期，但 P1~P3 定时绝不截断休眠！
    caps_in_sleep = bundle.window.capture_count
    raises_in_sleep = bundle.window.raise_count
    bundle.clock.advance(130.0)
    assert await engine.step_duty_cycle(aid) == "cooling_wait"

    # (b) 仍在托管窗内的配置热更新（甚至将某任务改档至 P0）-> 绝不打破当前休眠！
    cfg_hot = copy.deepcopy(cfg)
    cfg_hot["basic"]["taskPriorities"] = {"P0": ["island.cargo"]}
    await engine.on_config_updated(aid, cfg_hot, config_revision=2)
    assert await engine.step_duty_cycle(aid) == "cooling_wait"

    # (c) 继续推进跨越次日 Asia/Shanghai 00:00:00（距 end_ms 共 260s < 300s 最小休眠下界）-> 跨日 00:00 绝不打破休眠！
    bundle.clock.advance(130.0)
    assert format_shanghai_day_helper(bundle.clock.now_ms()) == "2026-12-16"
    assert await engine.step_duty_cycle(aid) == "cooling_wait"
    assert bundle.window.capture_count == caps_in_sleep
    assert bundle.window.raise_count == raises_in_sleep

    await engine.stop(aid)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


def format_shanghai_day_helper(ts_ms: int) -> str:
    from backend.engine.mock_engine import format_shanghai_day

    return format_shanghai_day(ts_ms)


class _ContractP0TimedEventModule(BaseGameplayModule):
    """P0 强时效定时事件测试模块（支持配置执行耗时与下一次定时唤醒时刻）。"""

    descriptor = ModuleDescriptor(
        module_id="cityWar.core",
        target_card="登录与连接",
        domain="cityWar",
    )

    def __init__(self, *, clock: Any, initial_wake_ms: int) -> None:
        self._clock = clock
        self.next_wake_ms: int | None = initial_wake_ms
        self.exec_duration_s: float = 5.0
        self.next_reschedule_delay_ms: int | None = 180_000
        self.runs: int = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="cityWar.core:battle",
                    display_name="20:00 城战集结",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=1,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_battle,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        now_ms = view.now_ms
        if self.next_wake_ms is not None and now_ms < self.next_wake_ms:
            return TaskEligibility.waiting_schedule(
                self.next_wake_ms,
                reason="城战倒计时等待中",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def _exec_battle(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        if self.exec_duration_s > 0:
            self._clock.advance(self.exec_duration_s)
        end_ms = ctx.now_ms()
        ev = TaskEventContribution(
            module="登录与连接",
            status="success",
            title="城战集结执行完成",
            desc=f"完成第 {self.runs} 轮城战集结",
        )
        if self.next_reschedule_delay_ms is not None:
            self.next_wake_ms = end_ms + self.next_reschedule_delay_ms
            return TaskExecutionOutcome.waiting_schedule(
                self.next_wake_ms,
                persistent=True,
                wait_summary="等待下一场城战",
                made_progress=True,
                event=ev,
            )
        self.next_wake_ms = None
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=ev,
        )


class _ContractSimpleRoutineModule(BaseGameplayModule):
    """P2 日常周期任务测试模块（验证 P0 轻量唤醒不重逛刚排空完的日常，过 T_regular 自动转全量排空）。"""

    descriptor = ModuleDescriptor(
        module_id="island.farm",
        target_card="农田",
        domain="island",
    )

    def __init__(self) -> None:
        self.runs = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:replant",
                    display_name="农田补种",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    supplies_categories=("crop",),
                    watched_config_paths=(("island", "farm"),),
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_replant,
            ),
        )

    async def _exec_replant(self, ctx: CycleContext) -> TaskExecutionOutcome:
        _ = ctx
        self.runs += 1
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="农田",
                status="success",
                title="农田补种完成",
                desc=f"完成第 {self.runs} 轮农田巡检",
            ),
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return CardContribution(
            card_name="农田",
            latest={"ts": ctx.now_ms(), "status": "info", "title": "农田已同步", "desc": ""},
            header_stats=[{"label": "巡检次数", "value": str(self.runs)}],
        )


@pytest.mark.asyncio
async def test_slice2_p0_truncates_sleep_lightweight_drain_auto_upgrade_past_t_regular_and_reset_cooldown(
    tmp_path: Path,
) -> None:
    """验收项 2：
    - P0 waiting_schedule 提前截断常规 5~10m 休眠（next_wake_at = min(T_regular, P0_wake_at), nextWakeKind='p0_schedule'）；
    - P0 提前唤醒（now < T_regular）且快速跑完时：仅走轻量到期排空，绝不重逛刚排空完的 finished(cycle) 与 waiting_resource 日常；
    - 轻量排空再次静止后统一重置完整 5~10 分钟新休眠；
    - 当 P0 执行耗时越过原定 T_regular 时：同波自动升级为全量排空（顺手重跑常规 cycle/waiting_resource 日常，且不重跑刚完成的 P0），再次静止后统一重置 5~10 分钟休眠。
    """
    t0_ms = _shanghai_ms(2026, 12, 16, 14, 0, 0)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle.ocr.register(
        None,
        "top_bar",
        [OcrLine("LV.30 战力: 210万 钻石: 1600 金币: 320万", 0.99)],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine("鱼 500/500", 0.99),
            OcrLine("塑料 500/500", 0.99),
            OcrLine("木材 500/500", 0.99),
            OcrLine("碎布 500/500", 0.99),
            OcrLine("废金属 500/500", 0.99),
            OcrLine("玻璃 500/500", 0.99),
            OcrLine("海藻 500/500", 0.99),
        ],
    )

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["cargo"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True

    store = StateStore(tmp_path / "cutover_slice2.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="P0截断测试号",
        channel="微信小游戏",
        server_name="102服",
        server_no="102",
        account_code="CUTOVER_S2",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    store.update_real_engine_daily_ledger(
        aid,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=600,
    )

    p0_first_wake = t0_ms + 120_000  # 2 分钟后（远早于 5~10m T_regular）
    p0_mod = _ContractP0TimedEventModule(clock=bundle.clock, initial_wake_ms=p0_first_wake)
    routine_mod = _ContractSimpleRoutineModule()
    # 贸易1号船缺布匹进入 waiting_resource，2号船 600s 后才返航
    trade_mod = _ContractTradeBerthsModule(berth2_return_delay_ms=600_000)
    basic_mod = IslandBasicModule()

    registry = ModuleRegistry([basic_mod, p0_mod, trade_mod, routine_mod])
    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, post_click_settle_s=0.0),
    )

    store.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    store.complete_account_start_sync(aid)

    # 1. 首波常规排空：农田补种(cycle完结) + 贸易1号船(waiting_resource) + 贸易2号船(600s定时)，P0 尚未到期
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert p0_mod.runs == 0
    assert routine_mod.runs == 1
    assert trade_mod.execution_log.count("island.cargo:berth_1") == 1

    # 验证休眠唤醒时刻被 P0 waiting_schedule 提前截断至 t0 + 120s (< T_regular)
    snap1 = store.get_runtime_snapshot(aid)
    assert snap1 is not None
    assert snap1["runStatus"] == "cooling"
    assert snap1["scheduler"]["nextWakeAtMs"] == p0_first_wake
    assert snap1["scheduler"]["nextWakeKind"] == "p0_schedule"

    # 2. 抵达 t0 + 121s：P0 提前唤醒，耗时仅 5s（远早于原定 T_regular >= t0 + 300s）
    bundle.clock.advance(121.0)
    p0_mod.exec_duration_s = 5.0
    p0_mod.next_reschedule_delay_ms = 180_000  # 下次 P0 定在 +180s
    assert await engine.step_duty_cycle(aid) == "cycled"

    # 轻量排空：仅跑了到期的 P0，绝不重跑刚完结的农田补种(finished:cycle)与阻塞的贸易1号船(waiting_resource)
    assert p0_mod.runs == 1
    assert routine_mod.runs == 1
    assert trade_mod.execution_log.count("island.cargo:berth_1") == 1

    # 轻量排空再次静止后，统一重置全新的 5~10 分钟 T_regular_2（故 t_after_lw + 300s <= nextWakeMinAt），
    # 并继续按新 P0 (+180s) 截断 nextWakeAtMs
    t_after_lw = bundle.clock.now_ms()
    rt_after_lw = store.get_real_engine_runtime_state(aid)
    assert rt_after_lw["nextWakeMinAt"] == t_after_lw + 300_000
    assert rt_after_lw["nextWakeMaxAt"] == t_after_lw + 600_000
    assert rt_after_lw["nextWakeAt"] == p0_mod.next_wake_ms

    # 3. 推进 181s 触发第 2 次 P0 提前唤醒，但本次 P0 执行耗时 450s（结束时刻 t_after_lw + 631s 越过最大可能 T_regular_2 <= t_after_lw + 600s）
    bundle.clock.advance(181.0)
    p0_mod.exec_duration_s = 450.0
    p0_mod.next_reschedule_delay_ms = None  # P0 本场结束后完结为 finished(cycle)
    assert await engine.step_duty_cycle(aid) == "cycled"

    # 自动转入全量排空：P0 仅跑了本次的 1 次（累计 2 次，绝不被误复位连跑两次），
    # 而上一波的农田补种与贸易1号船均自动顺手完成了新一轮常规排空！
    assert p0_mod.runs == 2
    assert routine_mod.runs == 2
    assert trade_mod.execution_log.count("island.cargo:berth_1") == 2

    # 再次达成队列静止后，统一重新计时完整的 5~10 分钟 (300s~600s) 随机轮间冷却
    t_after_upgrade = bundle.clock.now_ms()
    rt_final = store.get_real_engine_runtime_state(aid)
    assert rt_final["lastCooldownTier"] == "quiescent"
    final_cd_s = (rt_final["nextWakeAt"] - t_after_upgrade) / 1000.0
    assert 300.0 <= final_cd_s <= 600.0
    snap_final = store.get_runtime_snapshot(aid)
    assert snap_final is not None
    assert snap_final["scheduler"]["nextWakeKind"] == "regular"

    await engine.stop(aid)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)



class _ContractDailyOnceModule(BaseGameplayModule):
    """每日仅跑 1 次的常态任务（验证 0 ready 纯内存护栏、跨日 00:00 复位与外层护栏恢复保留未跨日 daily）。"""

    descriptor = ModuleDescriptor(
        module_id="battle.trial",
        target_card="试炼副本",
        domain="battle",
    )

    def __init__(self) -> None:
        self.runs = 0
        self.card_builds = 0
        self.completed_day_key = ""
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本扫荡",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.DAILY,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_sweep,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        if self.completed_day_key == format_shanghai_day_helper(view.now_ms):
            return TaskEligibility.finished_daily("today_done")
        return TaskEligibility.runnable()

    async def _exec_sweep(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        self.completed_day_key = format_shanghai_day_helper(ctx.now_ms())
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.DAILY,
            made_progress=True,
            event=TaskEventContribution(
                module="试炼副本",
                status="success",
                title="试炼副本扫荡完成",
                desc=f"完成第 {self.runs} 天试炼扫荡",
            ),
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        self.card_builds += 1
        return CardContribution(
            card_name="试炼副本",
            latest={"ts": ctx.now_ms(), "status": "info", "title": "试炼副本已同步", "desc": ""},
            header_stats=[{"label": "挑战天数", "value": str(self.runs)}],
        )


class _ContractPersistentChestModule(BaseGameplayModule):
    """5 小时持久化长冷却任务（验证 0 ready 护栏及人工中断恢复严格保留 persistent=True 定时）。"""

    descriptor = ModuleDescriptor(
        module_id="welfare.chest_stub",
        target_card="福利",
        domain="welfare",
    )

    def __init__(self, *, cooldown_ms: int = 5 * 3600 * 1000) -> None:
        self.cooldown_ms = cooldown_ms
        self.next_due_ms: int | None = None
        self.runs = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.chest_stub:idle_5h",
                    display_name="主界面5h免费宝箱",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=15,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_chest,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        now_ms = view.now_ms
        if self.next_due_ms is not None and now_ms < self.next_due_ms:
            return TaskEligibility.waiting_schedule(
                self.next_due_ms,
                reason="5h_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def _exec_chest(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        self.next_due_ms = ctx.now_ms() + self.cooldown_ms
        return TaskExecutionOutcome.waiting_schedule(
            self.next_due_ms,
            persistent=True,
            wait_summary="5h 冷却中",
            made_progress=True,
            event=TaskEventContribution(
                module="福利",
                status="success",
                title="5h 免费宝箱已领取",
                desc="收取 1 次免费挂机宝箱",
            ),
        )


@pytest.mark.asyncio
async def test_slice3_zero_ready_pure_memory_wake_guard_and_sleep_resting_zero_window_probe(
    tmp_path: Path,
) -> None:
    """验收项 3：
    - 唤醒先在纯内存依次执行跨 Asia/Shanghai 00:00 复位 -> 常规波次复位 -> 到期 waiting_schedule 激活；
    - 当预处理后可派发 ready 常态任务数为 0（全为 manual_paused / 当日 finished(daily) / 未到期长冷却，即使 bootstrap 仍开启）：
      绝不拉起游戏窗口、绝不开启截屏流、绝不执行干净主界面门禁，纯内存静默重算下次 5~10m 唤醒；
    - 休眠（cooling）与托管休息（resting）期间不探测窗口可见性，窗口隐藏/最小化/锁屏绝不触发误熔断；
    - 跨过次日 Asia/Shanghai 00:00 后唤醒，纯内存跨日复位自动解锁 finished(daily) 并正常接管跑完。
    """
    t0_ms = _shanghai_ms(2026, 12, 16, 23, 40, 0)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle.ocr.register(
        None,
        "top_bar",
        [OcrLine("LV.30 战力: 210万 钻石: 1600 金币: 320万", 0.99)],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine("鱼 500/500", 0.99),
            OcrLine("塑料 500/500", 0.99),
            OcrLine("木材 500/500", 0.99),
            OcrLine("碎布 500/500", 0.99),
            OcrLine("废金属 500/500", 0.99),
            OcrLine("玻璃 500/500", 0.99),
            OcrLine("海藻 500/500", 0.99),
        ],
    )

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True

    store = StateStore(tmp_path / "cutover_slice3.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="零就绪护栏测试号",
        channel="微信小游戏",
        server_name="103服",
        server_no="103",
        account_code="CUTOVER_S3",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    store.update_real_engine_daily_ledger(
        aid,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=600,
    )

    basic_mod = IslandBasicModule()
    farm_mod = _ContractSimpleRoutineModule()
    daily_mod = _ContractDailyOnceModule()
    chest_mod = _ContractPersistentChestModule(cooldown_ms=5 * 3600 * 1000)

    registry = ModuleRegistry([basic_mod, farm_mod, daily_mod, chest_mod])
    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, post_click_settle_s=0.0),
    )

    store.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    store.complete_account_start_sync(aid)

    # 1. 首波正常排空：farm -> finished(cycle), daily -> finished(daily), chest -> waiting_schedule(+5h)
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert farm_mod.runs == 1
    assert daily_mod.runs == 1
    assert chest_mod.runs == 1

    # 2. 休眠期将唯一 cycle 任务单任务暂停（此时 3 个常态任务分别为 manual_paused / finished:daily / +5h waiting_schedule）
    rt_before = store.get_real_engine_runtime_state(aid)
    wake1_ms = int(rt_before["nextWakeAt"])
    await engine.set_task_paused(aid, "island.farm:replant", True)
    assert engine.get_run_status(aid) == "cooling"
    assert store.get_real_engine_runtime_state(aid)["nextWakeAt"] == wake1_ms

    # 3. 休眠期模拟窗口最小化消失 + 系统锁屏：冷却等待与 0 ready 唤醒点均绝不触碰窗口、绝不误熔断！
    raises_base = bundle.window.raise_count
    captures_base = bundle.window.capture_count
    streams_base = bundle.window.stream_start_count
    hud_runs_base = engine.get_hud_gate_runs(aid)

    bundle.window.window_present = False
    bundle.activity_monitor.set_window_present(False)
    bundle.activity_monitor.set_screen_locked(True)

    bundle.clock.advance(60.0)
    assert await engine.step_duty_cycle(aid) == "cooling_wait"
    assert engine.get_run_status(aid) == "cooling"

    # 推进至本轮休眠到期（仍在当日 23:51 左右，未跨 00:00，窗口仍不可见且锁屏中）：
    # 0 个 ready 常态任务 -> 纯内存静默重算下一轮 5~10m 休眠，零拉窗、零启流、零截帧、零 HUD 门禁、零误熔断！
    remaining_to_wake1_s = max(1.0, (wake1_ms - bundle.clock.now_ms()) / 1000.0 + 1.0)
    bundle.clock.advance(remaining_to_wake1_s)
    assert format_shanghai_day_helper(bundle.clock.now_ms()) == "2026-12-16"

    assert await engine.step_duty_cycle(aid) == "cooling_wait"
    assert engine.get_run_status(aid) == "cooling"
    assert store.get_account(aid)["isStarted"] is True
    assert bundle.window.raise_count == raises_base
    assert bundle.window.capture_count == captures_base
    assert bundle.window.stream_start_count == streams_base
    assert engine.get_hud_gate_runs(aid) == hud_runs_base

    rt_recomputed = store.get_real_engine_runtime_state(aid)
    wake2_ms = int(rt_recomputed["nextWakeAt"])
    recomputed_cd_s = (wake2_ms - bundle.clock.now_ms()) / 1000.0
    assert 300.0 <= recomputed_cd_s <= 600.0

    # 4. 切入托管休息期（resting）同样零窗口可见性探测，窗口缺失+锁屏绝不误熔断
    cfg_rest = copy.deepcopy(cfg)
    cfg_rest["basic"]["hostingTime"] = "08:00-22:00"
    await engine.on_config_updated(aid, cfg_rest, config_revision=2)
    assert engine.get_run_status(aid) == "resting"
    assert await engine.step_duty_cycle(aid) == "resting_wait"
    assert store.get_account(aid)["isStarted"] is True
    assert bundle.window.raise_count == raises_base
    assert bundle.window.capture_count == captures_base

    # 5. 切回全天托管并恢复窗口解锁，先在当日再次进入休眠，随后跨过次日 Asia/Shanghai 00:00 唤醒：
    # 纯内存跨日复位将 daily_mod 从 finished(daily) 解锁为 ready，正常接管执行第 2 天挑战（manual_paused 仍保持暂停）
    bundle.window.window_present = True
    bundle.activity_monitor.set_window_present(True)
    bundle.activity_monitor.set_screen_locked(False)
    bundle.activity_monitor.clear_interrupts()

    await engine.on_config_updated(aid, cfg, config_revision=3)
    # 此刻仍在 2026-12-16 当日，从 resting 恢复仍 0 ready -> 静默切入 cooling（仍不拉窗）
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert bundle.window.raise_count == raises_base
    assert bundle.window.capture_count == captures_base

    wake_cross_day_ms = int(store.get_real_engine_runtime_state(aid)["nextWakeAt"])
    # 确保推进到次日 00:05 且越过 wake_cross_day_ms
    next_day_target_ms = max(
        wake_cross_day_ms + 1_000,
        _shanghai_ms(2026, 12, 17, 0, 5, 0),
    )
    bundle.clock.advance((next_day_target_ms - bundle.clock.now_ms()) / 1000.0)
    assert format_shanghai_day_helper(bundle.clock.now_ms()) == "2026-12-17"

    assert await engine.step_duty_cycle(aid) == "cycled"
    assert daily_mod.runs == 2
    assert farm_mod.runs == 1  # manual_paused 跨日严格保持暂停

    await engine.stop(aid)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


class _ContractDragAcrossWindowCloseModule(BaseGameplayModule):
    """执行跨托管时间窗边界拖拽与截帧流的测试模块（验证 50ms 外层硬中断、保底 mouseUp、零额外点击与停流）。"""

    descriptor = ModuleDescriptor(
        module_id="island.farm",
        target_card="农田",
        domain="island",
    )

    def __init__(self) -> None:
        self.started_runs = 0
        self.completed_runs = 0
        self.drag_duration_s = 2.0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:drag_harvest",
                    display_name="农田滑收",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    supplies_categories=("crop",),
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_drag,
            ),
        )

    async def _exec_drag(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.started_runs += 1
        assert ctx.ports is not None
        ctx.ports.window.start_stream(6.0)
        if self.drag_duration_s > 0:
            ctx.ports.input_driver.drag(
                320.0,
                460.0,
                560.0,
                460.0,
                duration_s=self.drag_duration_s,
                label="task_farm:drag_across_hosting_close",
            )
            # 若在拖拽中跨出托管窗，上一行已抛出 OperationInterruptedError("hosting_window_closed")，绝不会执行到下方额外点击！
            ctx.ports.input_driver.click(400.0, 460.0, label="task_farm:post_drag_click_forbidden_after_close")
        ctx.ports.window.stop_stream()
        self.completed_runs += 1
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="农田",
                status="success",
                title="农田滑收完成",
                desc="完成农田滑收",
            ),
        )


@pytest.mark.asyncio
async def test_slice4_hosting_resting_blocks_p0_mid_drag_hard_interrupt_jitter_exemption_and_p0_human_yield(
    tmp_path: Path,
) -> None:
    """验收项 4：
    - 运行中途时钟跨出 basic.hostingTime 纳入外层 50ms 硬中断（原地零额外点击、保底 mouseUp 释放按压态并停 SCStream 转 resting）；
    - 托管休息期（resting）绝对禁止任何任务（含 P0）唤醒；
    - 窗首恢复默认保留 1~5 分钟随机复工抖动，仅对窗首已有到期 P0 任务豁免抖动且绝不早于窗首；
    - P0 唤醒遇到人工占用（后台未静默满 60s 或活跃键鼠）无条件进入人工退让（yielding），绝不反抢焦点，待撤手空闲后重过干净 HUD 门禁执行。
    """
    # 设在 21:59:59 启动，托管时间窗 08:00-22:00（1s 后即跨出 22:00 关窗线）
    t0_ms = _shanghai_ms(2026, 12, 16, 21, 59, 59)
    close_22_ms = _shanghai_ms(2026, 12, 16, 22, 0, 0)
    open_08_next_ms = _shanghai_ms(2026, 12, 17, 8, 0, 0)

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=1.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle.ocr.register(
        None,
        "top_bar",
        [OcrLine("LV.30 战力: 210万 钻石: 1600 金币: 320万", 0.99)],
    )

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "08:00-22:00"

    store = StateStore(tmp_path / "cutover_slice4.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="护栏协同测试号",
        channel="微信小游戏",
        server_name="104服",
        server_no="104",
        account_code="CUTOVER_S4",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    store.update_real_engine_daily_ledger(
        aid,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=600,
    )

    drag_mod = _ContractDragAcrossWindowCloseModule()
    # 先将 P0 定时设在次日 09:00（窗首 08:00 时无到期 P0，用于先测默认 1~5m 窗首复工抖动）
    p0_mod = _ContractP0TimedEventModule(
        clock=bundle.clock,
        initial_wake_ms=_shanghai_ms(2026, 12, 17, 9, 0, 0),
    )
    p0_mod.exec_duration_s = 1.0
    p0_mod.next_reschedule_delay_ms = None

    registry = ModuleRegistry([p0_mod, drag_mod])
    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, post_click_settle_s=0.0),
    )

    store.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    store.complete_account_start_sync(aid)

    # 1. 在 21:59:59 启动滑收拖拽（耗时 2.0s 跨越 22:00:00）：
    # 必须在跨出 22:00:00 后的首个 50ms 切片内立即硬中断！
    step_res = await engine.step_duty_cycle(aid)
    assert step_res == "resting_wait"
    assert drag_mod.started_runs == 1
    assert drag_mod.completed_runs == 0
    assert engine.get_run_status(aid) == "resting"
    assert bundle.window.is_streaming() is False
    assert bundle.raw_input.is_mouse_pressed is False
    assert any(a.kind == "mouse_down" for a in bundle.raw_input.actions)
    assert bundle.raw_input.actions[-1].kind == "mouse_up"
    assert not any(
        a.kind == "click" and "post_drag_click_forbidden_after_close" in a.label
        for a in bundle.raw_input.actions
    )
    # 验证中断发生在跨过 22:00:00 后的 ~50ms 量级内（远早于 2.0s 完整拖拽结束）
    assert close_22_ms <= bundle.clock.now_ms() <= close_22_ms + 250

    # 2. 窗首 08:00 无到期 P0 时：默认保留 1~5 分钟（60s~300s）随机复工抖动
    rt_rest_no_p0 = store.get_real_engine_runtime_state(aid)
    assert rt_rest_no_p0["nextWakeMinAt"] == open_08_next_ms + 60_000
    assert rt_rest_no_p0["nextWakeMaxAt"] == open_08_next_ms + 300_000
    assert open_08_next_ms + 60_000 <= rt_rest_no_p0["nextWakeAt"] <= open_08_next_ms + 300_000

    # 推进至次日 08:00:15（已过窗首，但仍在 1~5m 复工抖动窗内）-> 保持 resting_wait 零截屏零抢焦
    bundle.clock.advance((open_08_next_ms + 15_000 - bundle.clock.now_ms()) / 1000.0)
    raises_at_jitter = bundle.window.raise_count
    caps_at_jitter = bundle.window.capture_count
    assert await engine.step_duty_cycle(aid) == "resting_wait"
    assert bundle.window.raise_count == raises_at_jitter
    assert bundle.window.capture_count == caps_at_jitter

    # 3. 验证托管休息期严格禁止 P0 唤醒 & 窗首已有到期 P0 豁免 1~5m 抖动（且绝不早于窗首）：
    # 推进至同日 22:05 进入新一晚 resting，并将 P0 定时设在次日 07:55（窗外休息期内！）
    night2_ms = _shanghai_ms(2026, 12, 17, 22, 5, 0)
    open_day3_08_ms = _shanghai_ms(2026, 12, 18, 8, 0, 0)
    p0_in_resting_ms = _shanghai_ms(2026, 12, 18, 7, 55, 0)

    drag_mod.drag_duration_s = 0.0  # 后续唤醒快速完结
    p0_mod.next_wake_ms = p0_in_resting_ms
    sched = engine.get_task_scheduler(aid)
    assert sched is not None
    # 先在窗内刷新一次使调度器登记 P0 07:55 的 waiting_schedule，随后推进至 22:05 进入 resting
    await engine.on_config_updated(aid, copy.deepcopy(cfg), config_revision=2)
    bundle.clock.advance((night2_ms - bundle.clock.now_ms()) / 1000.0)
    assert await engine.step_duty_cycle(aid) == "resting_wait"
    assert engine.get_run_status(aid) == "resting"

    # 因 P0 在 07:55 <= 窗首 08:00 已到期，resting 的 nextWakeAt 豁免 1~5m 抖动，精确对齐窗首 08:00（绝不早于 08:00！）
    rt_rest_with_p0 = store.get_real_engine_runtime_state(aid)
    assert rt_rest_with_p0["nextWakeAt"] == open_day3_08_ms
    snap_rest_p0 = store.get_runtime_snapshot(aid)
    assert snap_rest_p0 is not None
    assert snap_rest_p0["scheduler"]["nextWakeAtMs"] == open_day3_08_ms
    assert snap_rest_p0["scheduler"]["nextWakeKind"] == "p0_schedule"

    # 推进至 07:56:00（P0 已过 07:55 到期点，但仍处于托管休息期 < 08:00）：绝对禁止唤醒！
    bundle.clock.advance((p0_in_resting_ms + 60_000 - bundle.clock.now_ms()) / 1000.0)
    raises_before_08 = bundle.window.raise_count
    caps_before_08 = bundle.window.capture_count
    assert await engine.step_duty_cycle(aid) == "resting_wait"
    assert p0_mod.runs == 0
    assert bundle.window.raise_count == raises_before_08
    assert bundle.window.capture_count == caps_before_08

    # 4. 推进至 07:59:30 模拟玩家切到浏览器活动（距 08:00:00 仅 30s < 60s 后台静默阈值），再抵达 08:00:00 窗首：
    # P0 豁免抖动准点尝试唤醒，但遇到人工占用必须无条件进入 yielding（零 raise_window 反抢焦），待空闲满 60s 后自动恢复跑完 P0！
    bundle.clock.advance((_shanghai_ms(2026, 12, 18, 7, 59, 30) - bundle.clock.now_ms()) / 1000.0)
    bundle.activity_monitor.trigger_human_input("user_typing_in_browser")
    bundle.activity_monitor.frontmost_app_name = "Google Chrome"
    bundle.activity_monitor.set_foreground_active(False)

    bundle.clock.advance(30.0)  # 精确抵达 08:00:00 窗首（无需等 1~5m 抖动！）
    assert bundle.clock.now_ms() == open_day3_08_ms

    duty_fut = asyncio.create_task(engine.step_duty_cycle(aid))
    try:
        assert await engine.wait_for_status(aid, "yielding", timeout_s=1.0) == "yielding"
        # 在 yielding 期间绝不调用 raise_window 抢焦点，P0 尚未执行
        assert bundle.window.raise_count == raises_before_08
        assert p0_mod.runs == 0
        snap_yield = store.get_runtime_snapshot(aid)
        assert snap_yield is not None
        assert snap_yield["runStatus"] == "yielding"
        assert snap_yield["yieldSource"] == "wake_background_not_idle"

        # VirtualClock 在 wait_while_yielding 切片中自动推进剩余 30s 空闲时间后恢复接管、重过 HUD 门禁并执行 P0
        assert await asyncio.wait_for(duty_fut, timeout=2.0) == "cycled"
        assert bundle.window.raise_count == raises_before_08 + 1
        assert p0_mod.runs == 1
        assert drag_mod.completed_runs == 1
    finally:
        if not duty_fut.done():
            duty_fut.cancel()
            await asyncio.gather(duty_fut, return_exceptions=True)

    await engine.stop(aid)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


class _ContractDegradableBuildingModule(BaseGameplayModule):
    """可触发子任务局部降级的建筑测试模块（验证护栏恢复严格保留未跨日 degraded 与异常事件发射）。"""

    descriptor = ModuleDescriptor(
        module_id="island.building",
        target_card="建筑",
        domain="island",
    )

    def __init__(self) -> None:
        self.runs = 0
        self.should_fail = True
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.building:upgrade",
                    display_name="海岛建筑升级",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P2,
                    default_order=25,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_upgrade,
            ),
        )

    async def _exec_upgrade(self, _ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        if self.should_fail:
            raise RuntimeError("建筑升级弹窗锚点被遮挡")
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
            event=TaskEventContribution(
                module="建筑",
                status="success",
                title="建筑升级完成",
                desc="升级海岛设施 1 座",
            ),
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        deg = ctx.degradation.list_degraded_tasks(module_id=self.descriptor.module_id)
        return CardContribution(
            card_name="建筑",
            latest={
                "ts": ctx.now_ms(),
                "status": "warning" if deg else "info",
                "title": "建筑子任务局部降级" if deg else "建筑已同步",
                "desc": deg[0].reason if deg else "",
            },
            header_stats=[{"label": "巡检趟数", "value": str(self.runs)}],
        )


@pytest.mark.asyncio
async def test_slice5_guard_recovery_state_preservation_cargo_timer_clear_and_circuit_breaker_teardown(
    tmp_path: Path,
) -> None:
    """验收项 5：
    - 外层角色级护栏（人工退让/手动暂停/托管休息）恢复并重过干净主界面门禁后：
      账本标 stale 并撤销旧预留与缺口；原被抢占/waiting_resource/finished(cycle) 统一退回 ready；
      严格保留 manual_paused、未跨日 degraded、未跨日 finished(daily) 与持久化型 waiting_schedule（5h 宝箱）；
    - 人工中断（paused / yielding）恢复额外清除贸易船内存返航倒计时（persistent=False waiting_schedule 与卡片 arrival_at_ms），
      非人工护栏（resting）恢复则保留未到期的内存定时；
    - 安全熔断（circuit_breaker）原子停机（isStarted=false, runStatus='error'）、冻结最后业务快照并将 scheduler 置 idle、彻底销毁会话内存。
    """
    from backend.engine.pipeline_types import TradeBerthSnapshot, TradeFulfillmentResult

    t0_ms = _shanghai_ms(2026, 12, 16, 10, 0, 0)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle.ocr.register(
        None,
        "top_bar",
        [OcrLine("LV.30 战力: 210万 钻石: 1600 金币: 320万", 0.99)],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine("鱼 500/500", 0.99),
            OcrLine("塑料 500/500", 0.99),
            OcrLine("木材 500/500", 0.99),
            OcrLine("碎布 500/500", 0.99),
            OcrLine("废金属 500/500", 0.99),
            OcrLine("玻璃 500/500", 0.99),
            OcrLine("海藻 500/500", 0.99),
        ],
    )

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["cargo"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True

    store = StateStore(tmp_path / "cutover_slice5.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="清场与熔断测试号",
        channel="微信小游戏",
        server_name="105服",
        server_no="105",
        account_code="CUTOVER_S5",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    store.update_real_engine_daily_ledger(
        aid,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=600,
    )

    basic_mod = IslandBasicModule()
    trade_mod = _ContractTradeBerthsModule(berth2_return_delay_ms=1_200_000)  # 20m 内存返航倒计时
    farm_mod = _ContractSimpleRoutineModule()
    # 给第 2 个 cycle 模块独立 module_id / task_id，方便同时验证 manual_paused 与 finished(cycle)
    paused_mod = _ContractSimpleRoutineModule()
    paused_mod.descriptor = ModuleDescriptor(
        module_id="alliance.help",
        target_card="同盟",
        domain="alliance",
    )
    paused_mod.units = (
        FunctionTaskUnit(
            TaskDescriptor(
                task_id="alliance.help:assist",
                display_name="同盟互助",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                default_order=30,
                finish_scope=FinishScope.CYCLE,
                leaves_clean_hud=False,
            ),
            execute_fn=paused_mod._exec_replant,
        ),
    )
    daily_mod = _ContractDailyOnceModule()
    chest_mod = _ContractPersistentChestModule(cooldown_ms=5 * 3600 * 1000)
    deg_mod = _ContractDegradableBuildingModule()

    registry = ModuleRegistry(
        [basic_mod, trade_mod, farm_mod, paused_mod, daily_mod, chest_mod, deg_mod]
    )
    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            post_click_settle_s=0.0,
            window_open_jitter_min_s=0.0,
            window_open_jitter_max_s=0.0,
        ),
    )

    store.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    store.complete_account_start_sync(aid)
    await engine.set_task_paused(aid, "alliance.help:assist", True)

    # 1. 首波排空构造全谱系状态：
    # - alliance.help:assist -> manual_paused
    # - island.building:upgrade -> degraded (当日)
    # - arena.daily:challenge -> finished(daily) (当日)
    # - welfare.chest_stub:idle_5h -> waiting_schedule(persistent=True, +5h)
    # - island.cargo:berth_2 -> waiting_schedule(persistent=False, +20m 货船返航内存倒计时)
    # - island.cargo:berth_1 -> waiting_schedule(persistent=False, +5m 冷却，模块需求表登记布匹×2)
    # - island.farm:replant -> finished(cycle)
    assert await engine.step_duty_cycle(aid) == "cycled"
    sched = engine.get_task_scheduler(aid)
    assert sched is not None
    assert sched.demand_table.has_source("island.cargo:berth_1") is True
    assert paused_mod.runs == 0
    assert deg_mod.runs == 1
    assert daily_mod.runs == 1
    assert chest_mod.runs == 1
    assert farm_mod.runs == 1
    assert trade_mod.execution_log.count("island.cargo:berth_1") == 1
    assert trade_mod.execution_log.count("island.cargo:berth_2") == 1

    # 在上下文中写入模拟贸易卡片泊位返航倒计时，验证人工中断恢复时严格保留未到期返航 arrival_at_ms
    sess = engine._sessions[aid]
    assert sess.modular_ctx is not None
    expected_return_at_ms = bundle.clock.now_ms() + 1_200_000
    sess.modular_ctx.set_module_output(
        "island.cargo",
        TradeFulfillmentResult(
            enabled=True,
            berths=(
                TradeBerthSnapshot(
                    berth_index=2,
                    state="returning",
                    arrival_at_ms=expected_return_at_ms,
                ),
            ),
        ),
    )

    # 2. 非人工护栏（托管休息 resting）恢复：
    # 重过干净主界面门禁后，finished(cycle)(farm) 回 ready 重跑；
    # 严格保留 manual_paused、当日 degraded、当日 finished(daily)、持久化 5h 宝箱、未到期的内存定时(berth_1/berth_2)及模块需求表行！
    cfg_out = copy.deepcopy(cfg)
    cfg_out["basic"]["hostingTime"] = "22:00-23:00"
    await engine.on_config_updated(aid, cfg_out, config_revision=2)
    assert engine.get_run_status(aid) == "resting"

    await engine.on_config_updated(aid, cfg, config_revision=3)
    assert await engine.step_duty_cycle(aid) == "cycled"

    assert paused_mod.runs == 0
    assert deg_mod.runs == 1
    assert daily_mod.runs == 1
    assert chest_mod.runs == 1
    assert farm_mod.runs == 2
    assert trade_mod.execution_log.count("island.cargo:berth_1") == 1  # resting 恢复保留未到期冷却与表行
    assert sched.demand_table.has_source("island.cargo:berth_1") is True
    assert trade_mod.execution_log.count("island.cargo:berth_2") == 1  # resting 恢复不提前清内存返航倒计时

    # 3. 人工中断护栏（手动暂停 paused -> resume）恢复并重过干净主界面门禁：
    # 除重置 finished(cycle) 与清空模块需求表外，额外清除贸易船内存返航倒计时与非持久化冷却（berth_1/berth_2 重回 ready 复检，且卡片 arrival_at_ms 清空），
    # 同时依然严格保留 manual_paused、未跨日 degraded、未跨日 finished(daily) 与 5h 持久化宝箱！
    observed_demand_cleared_before_dispatch: list[bool] = []
    orig_farm_exec = farm_mod.units[0]._execute_fn

    async def _spy_farm_exec(ctx: CycleContext) -> TaskExecutionOutcome:
        assert ctx.demand_table is not None
        observed_demand_cleared_before_dispatch.append(
            not ctx.demand_table.has_source("island.cargo:berth_1")
        )
        assert orig_farm_exec is not None
        return await orig_farm_exec(ctx)

    farm_mod.units[0]._execute_fn = _spy_farm_exec

    await engine.pause(aid)
    assert engine.get_run_status(aid) == "paused"
    await engine.resume(aid)
    assert await engine.step_duty_cycle(aid) == "cycled"

    assert paused_mod.runs == 0  # manual_paused 严格保留
    assert deg_mod.runs == 1  # 未跨日 degraded 严格保留
    assert daily_mod.runs == 1  # 未跨日 finished(daily) 严格保留
    assert chest_mod.runs == 1  # 持久化 5h waiting_schedule 严格保留
    assert farm_mod.runs == 3  # finished(cycle) 已重置重跑
    assert trade_mod.execution_log.count("island.cargo:berth_1") == 2  # 人工暂停恢复已清非持久化冷却与表行并重跑
    assert trade_mod.execution_log.count("island.cargo:berth_2") == 2  # 人工暂停恢复已清除贸易船内存倒计时并重跑！

    preserved_trade_out = sess.modular_ctx.get_module_output("island.cargo")
    assert isinstance(preserved_trade_out, TradeFulfillmentResult)
    assert [b.arrival_at_ms for b in preserved_trade_out.berths] == [expected_return_at_ms]

    # 4. 触发安全熔断（全局急停）：原子停机（isStarted=false, runStatus='error'）、冻结最后业务快照并将 scheduler 置 idle、销毁会话内存
    bundle.activity_monitor.trigger_emergency_stop("Ctrl+Shift+Q")
    assert await engine.step_duty_cycle(aid) == "circuit_breaker"

    acc_after = store.get_account(aid)
    assert acc_after is not None
    assert acc_after["isStarted"] is False
    assert acc_after["runStatus"] == "error"

    snap_err = store.get_runtime_snapshot(aid)
    assert snap_err is not None
    assert snap_err["runStatus"] == "error"
    assert {"登录与连接", "农田", "建筑", "贸易港口"}.issubset(snap_err["modules"].keys())
    assert snap_err["modules"]["农田"]["layout"]["headerStats"][0]["value"] == "3"
    assert snap_err["scheduler"]["queueState"] == "idle"
    assert snap_err["scheduler"]["runningTaskId"] is None

    assert engine.get_task_scheduler(aid) is None
    assert engine.get_active_epoch(aid) is None
    assert engine.get_safety_runtime(aid) is None
    assert await engine.step_duty_cycle(aid) == "stopped"


class _ContractSlowPreemptedGatherModule(BaseGameplayModule):
    """收到跨大档软抢占后撤回耗时 16s（超 15s 预算）的补采测试模块（验证软抢占撤回超时单条合并告警事件）。"""

    descriptor = ModuleDescriptor(
        module_id="island.gather.diving",
        target_card="资源",
        domain="gather",
    )

    def __init__(
        self,
        *,
        clock: Any,
        on_entered_dwell: Any,
    ) -> None:
        self._clock = clock
        self._on_entered_dwell = on_entered_dwell
        self.runs = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.diving:gather",
                    display_name="潜水补采",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                    supplies_items=("废金属", "玻璃", "海藻"),
                    preemptible=True,
                    min_dwell_s=15.0,
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_gather,
            ),
        )

    async def _exec_gather(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        if self.runs == 1:
            ctx.mark_dwell_started()
            # 驻留满 16s 跨过 15s 防抖窗后，外部热更新注入 P1 高优任务触发跨大档软抢占
            self._clock.advance(16.0)
            await self._on_entered_dwell()
            assert ctx.should_preempt() is True
            # 模拟收到软抢占信号后撤回耗时 16.5s (> 15.0s 预算) 才退回干净主界面
            self._clock.advance(16.5)
            return TaskExecutionOutcome.preempted(
                resume_context={"round": 1},
                made_progress=True,
                event=TaskEventContribution(
                    module="资源",
                    status="success",
                    title="潜水阶段回库",
                    desc="软抢占退场回写海藻+80",
                ),
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=False,
            event=None,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return CardContribution(
            card_name="资源",
            latest={"ts": ctx.now_ms(), "status": "info", "title": "资源已同步", "desc": ""},
            header_stats=[{"label": "潜水趟数", "value": str(self.runs)}],
        )


@pytest.mark.asyncio
async def test_slice6_dual_boundary_snapshot_pushes_and_real_action_only_task_events(
    tmp_path: Path,
) -> None:
    """验收项 6：
    - 双边界快照推盘：
      (1) 任务进入 running：仅调用轻量 update_snapshot_scheduler 刷新调度元数据并递增 revision（不动 25 张业务卡，不调无关卡片 build_card）；
      (2) 任务退出回干净主界面：增量刷新受影响业务卡片与调度态（未受影响的无关业务卡片零重算）；
      (3) 达成队列静止进入休眠前：执行一次完整快照刷盘（queueState='quiescent', runStatus='cooling'）；
    - 实效任务事件（废除阶段汇总噪音事件）：
      空扫 bootstrap、冷却跳过、21:00 晚间任务领到 0 项（玩家已手动领完）均发射 0 条任务事件；
      真实业务进展、子任务降级、软抢占撤回超 15s 预算均精确发射至多 1 条归属对应业务卡的事件。
    """
    from backend.engine.modules.welfare.daily import WelfareDailyModule

    # 设在 21:05:00（已入 21:00 晚间任务窗口，且挂机宝箱设在未到期冷却中、无待兑口令）
    t0_ms = _shanghai_ms(2026, 12, 16, 21, 5, 0)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_evening_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 66, 82), dtype=np.uint8)
    _paste_anchor(f_evening_panel, tpl_store, "red_back_btn")
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    evening_open = {"open": False}
    orig_cap_s6 = bundle.window.capture_frame
    orig_clk_s6 = bundle.raw_input.click

    def _cap_s6():
        base = orig_cap_s6()
        if evening_open["open"]:
            return type(base)(
                frame_bgr=f_evening_panel.copy(),
                timestamp_s=base.timestamp_s,
                frame_id="evening_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _clk_s6(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk_s6(x, y, safe_radius_px=safe_radius_px, label=label)
        if label in ("stage6:tasks:open_clipboard", "stage6:tasks:daily_tab", "stage6:tasks:growth_tab"):
            evening_open["open"] = True
        elif "stage6:tasks:exit" in label:
            evening_open["open"] = False

    bundle.window.capture_frame = _cap_s6  # type: ignore[method-assign]
    bundle.raw_input.click = _clk_s6  # type: ignore[method-assign]
    bundle.ocr.register(
        None,
        "top_bar",
        [OcrLine("LV.30 战力: 210万 钻石: 1600 金币: 320万", 0.99)],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine("鱼 500/500", 0.99),
            OcrLine("塑料 500/500", 0.99),
            OcrLine("木材 500/500", 0.99),
            OcrLine("碎布 500/500", 0.99),
            OcrLine("废金属 500/500", 0.99),
            OcrLine("玻璃 500/500", 0.99),
            OcrLine("海藻 500/500", 0.99),
        ],
    )
    # 21:00 晚间任务面板全部为「已领 / 前往」（0 项可领），验证静默转 finished(daily) 且 0 噪音事件
    bundle.ocr.register(None, "activity_chests", [OcrLine("已领", 0.99)])
    bundle.ocr.register(None, "daily_task_list", [OcrLine("前往", 0.99), OcrLine("已领", 0.99)])
    bundle.ocr.register(None, "growth_task_list", [OcrLine("已领", 0.99)])

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["welfare"]["otherRewards"] = True
    cfg["welfare"]["dailyTask"] = True
    cfg["welfare"]["dailyActivity"] = True
    cfg["welfare"]["mainTask"] = True
    cfg["welfare"]["redeemCode"] = True

    store = StateStore(tmp_path / "cutover_slice6.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="双边界推盘测试号",
        channel="微信小游戏",
        server_name="106服",
        server_no="106",
        account_code="CUTOVER_S6",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    store.update_real_engine_daily_ledger(
        aid,
        now_ms=t0_ms,
        fixed_reduction_calibrated=True,
        fixed_reduction_secs=600,
    )
    # 预置 5h 宝箱在未来冷却中，使 welfare.daily 仅执行 evening_tasks (0 项领完)
    store.update_real_engine_runtime_state(
        aid,
        now_ms=t0_ms,
        idle_chest_next_due_at=t0_ms + 3 * 3600 * 1000,
    )

    basic_mod = IslandBasicModule()
    farm_mod = _ContractSimpleRoutineModule()
    deg_mod = _ContractDegradableBuildingModule()
    welfare_mod = WelfareDailyModule()
    unrelated_arena_mod = _ContractDailyOnceModule()
    # 先在启动时禁用竞技场，用来检验其他任务退出增量刷盘时绝不无故重算无关卡片（或启用后跑完在后续任务中零重算）

    engine_holder: dict[str, RealExecutionEngine] = {}

    async def _inject_p1_preemption() -> None:
        eng = engine_holder["engine"]
        cfg_hot = copy.deepcopy(cfg)
        # 热更新将已完结的农田参数(cropGridCount)变更并提至 P1，触发重激活抢占正在 P3 驻留的潜水任务
        cfg_hot["island"]["farm"]["cropGridCount"] = 5
        cfg_hot["basic"]["taskPriorities"] = {"P1": ["island.farm:replant"]}
        await eng.on_config_updated(aid, cfg_hot, config_revision=2)

    slow_gather_mod = _ContractSlowPreemptedGatherModule(
        clock=bundle.clock,
        on_entered_dwell=_inject_p1_preemption,
    )

    registry = ModuleRegistry(
        [basic_mod, unrelated_arena_mod, farm_mod, deg_mod, welfare_mod, slow_gather_mod]
    )
    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, post_click_settle_s=0.0),
    )
    engine_holder["engine"] = engine

    # 挂载双边界推盘追踪探针
    boundary_trace: list[dict[str, Any]] = []
    orig_update_sched = sink.update_snapshot_scheduler
    orig_push_snap = sink.push_snapshot

    async def _spy_update_sched(
        account_id: int,
        scheduler: Mapping[str, Any],
        *,
        updated_at: int | None = None,
        run_status: str | None = None,
    ) -> int | None:
        before = store.get_runtime_snapshot(account_id)
        before_rev = int(before["revision"]) if before else 0
        before_modules = copy.deepcopy(before["modules"]) if before else {}
        new_rev = await orig_update_sched(
            account_id,
            scheduler,
            updated_at=updated_at,
            run_status=run_status,
        )
        after = store.get_runtime_snapshot(account_id)
        assert after is not None
        boundary_trace.append(
            {
                "kind": "running_lightweight",
                "rev_before": before_rev,
                "rev_after": int(after["revision"]),
                "running_task_id": after["scheduler"]["runningTaskId"],
                "queue_state": after["scheduler"]["queueState"],
                "modules_unchanged": after["modules"] == before_modules,
            }
        )
        return new_rev

    async def _spy_push_snap(account_id: int, **kwargs: Any) -> None:
        before = store.get_runtime_snapshot(account_id)
        before_rev = int(before["revision"]) if before else 0
        await orig_push_snap(account_id, **kwargs)
        after = store.get_runtime_snapshot(account_id)
        assert after is not None
        sched_obj = after.get("scheduler") or {}
        boundary_trace.append(
            {
                "kind": "snapshot_push",
                "rev_before": before_rev,
                "rev_after": int(after["revision"]),
                "run_status": after["runStatus"],
                "running_task_id": sched_obj.get("runningTaskId"),
                "queue_state": sched_obj.get("queueState"),
            }
        )

    sink.update_snapshot_scheduler = _spy_update_sched  # type: ignore[method-assign]
    sink.push_snapshot = _spy_push_snap  # type: ignore[method-assign]

    store.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    store.complete_account_start_sync(aid)

    boundary_trace.clear()
    events_before_cycle = len((store.query_evt_history(aid, limit=100) or {})["events"])

    assert await engine.step_duty_cycle(aid) == "cycled"

    # 1. 验证双边界 ①（任务进入 running）：每次进入 running 均走轻量 update_snapshot_scheduler，
    # revision 严格递增 +1，runningTaskId 非空，queueState == 'draining'，且 25 张业务卡片 100% 原封不动！
    running_pushes = [item for item in boundary_trace if item["kind"] == "running_lightweight"]
    assert len(running_pushes) >= 5
    for rp in running_pushes:
        assert rp["rev_after"] == rp["rev_before"] + 1
        assert rp["running_task_id"] is not None
        assert rp["queue_state"] == "draining"
        assert rp["modules_unchanged"] is True

    # 2. 验证双边界 ②（任务退出增量刷盘）与 ③（静止前全量刷盘）：
    # - 竞技场仅在自身退场与最终静止前全量刷盘时调用 build_card，中间农田/建筑/福利/打捞退场增量刷盘时绝不重复重算竞技场卡片！
    #   （start 全量 1 次 + 竞技场自身退场增量 1 次 + 热更新全量 1 次 + 队列静止前全量 1 次 = 4 次，远小于总快照推送次数）
    snap_pushes = [item for item in boundary_trace if item["kind"] == "snapshot_push"]
    assert len(snap_pushes) >= 6
    assert unrelated_arena_mod.card_builds == 4
    assert snap_pushes[-1]["run_status"] == "cooling"
    assert snap_pushes[-1]["queue_state"] == "quiescent"
    assert snap_pushes[-1]["running_task_id"] is None

    # 3. 验证实效任务事件（零阶段汇总噪音、零空扫噪音、单次执行至多 1 条事件）：
    all_events = (store.query_evt_history(aid, limit=100) or {})["events"]
    cycle_events = all_events[: len(all_events) - events_before_cycle]
    # 过滤掉 on_config_updated 自身发出的配置更新系统事件，聚焦任务执行产生的业务/异常事件
    task_events = [
        e for e in cycle_events if "配置热更新已重算排产投影" not in e["title"]
    ]

    # 绝不存在旧 stage0..stage6 阶段汇总事件，也绝不存在 21:00 0 项领奖或空扫兑换码噪音事件
    assert not any(
        str((e.get("meta") or {}).get("stage", "")).startswith("stage") for e in task_events
    )
    assert not any(e["module"] == "福利" for e in task_events)

    # 精确断言各实效动作与异常告警事件（每单次任务执行至多 1 条）：
    # - 竞技场挑战完成: 1 条 (竞技场)
    # - 农田补种完成: 首跑 1 条 + 热更新 P1 重激活 1 条 = 2 条 (农田)
    # - 建筑子任务局部降级告警: 1 条 warning (建筑)
    # - 潜水软抢占撤回 >15s 超时合并告警: 1 条 warning (打捞, errorReason='PREEMPT_WITHDRAWAL_TIMEOUT')
    arena_evs = [e for e in task_events if e["module"] == "试炼副本"]
    farm_evs = [e for e in task_events if e["module"] == "农田"]
    bldg_evs = [e for e in task_events if e["module"] == "建筑"]
    diving_evs = [e for e in task_events if e["module"] == "资源"]

    assert len(arena_evs) == 1 and arena_evs[0]["status"] == "success"
    assert len(farm_evs) == 2 and all(e["status"] == "success" for e in farm_evs)
    assert len(bldg_evs) == 1
    assert bldg_evs[0]["status"] == "warning"
    assert "建筑升级弹窗锚点被遮挡" in bldg_evs[0]["desc"]

    # 潜水第一次执行同时满足 made_progress=True 与撤回 >15s 超时，必须合并为单条 warning 事件（至多 1 条，绝不拆发 2 条！）
    assert len(diving_evs) == 1
    assert diving_evs[0]["status"] == "warning"
    assert diving_evs[0]["errorReason"] == "PREEMPT_WITHDRAWAL_TIMEOUT"
    assert "软抢占退场回写海藻+80" in diving_evs[0]["desc"]

    assert len(task_events) == 5

    await engine.stop(aid)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
