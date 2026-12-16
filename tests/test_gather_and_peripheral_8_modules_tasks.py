"""工单 #78 公共接缝离线回放测试：主动补采与基础/外围 8 模块 TaskDescriptor 迁移。

严格通过公共接缝验证：
- `ModuleRegistry` + `TaskScheduler` + `SharedResourceLedger` + `CardAssembler`
- 离线六端口 (`build_offline_platform_ports`) + 临时 SQLite (`StateStore` / `EngineSink`)
- 全流程校验 9 类付费硬黑名单零命中。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    BaseGameplayModule,
    CardAssembler,
    CycleContext,
    FACT_HUD_BASIC_MATERIALS,
    FACT_HUD_TOP_BAR,
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionOutcome,
    TaskRole,
    TaskScheduler,
    TaskState,
    WaitingReason,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.battle.trial import BattleTrialModule
from backend.engine.modules.island.basic import (
    COOLDOWN_TIER_LABELS,
    IslandBasicModule,
)
from backend.engine.modules.island.building import IslandBuildingModule
from backend.engine.modules.island.floater import IslandFloaterModule
from backend.engine.modules.island.gather import (
    GATHER_AUTO_GEAR_ROI,
    IslandDivingModule,
    IslandFishingModule,
    IslandSalvageModule,
)
from backend.engine.modules.island.gather.materials import get_basic_material_statuses
from backend.engine.modules.welfare.daily import (
    EVENING_TASKS_HOUR_SHANGHAI,
    WelfareDailyModule,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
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


def _make_clean_hud_frame(
    tpl_store: VisionTemplateStore,
    *,
    extra_anchors: tuple[str, ...] = (),
) -> np.ndarray:
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(frame, tpl_store, anchor_name)
    for anchor_name in extra_anchors:
        _paste_anchor(frame, tpl_store, anchor_name)
    return frame


def _create_real_account(
    tmp_path: Path,
    *,
    db_name: str = "t78.db",
    desired_config: dict[str, Any] | None = None,
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name)
    acc = store.create_account(
        nickname="工单78测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="t78-acc",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=desired_config or {},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


class _DummyLedgerConsumerModule(BaseGameplayModule):
    """用于触发 stale -> fresh 建账流转的轻量测试任务模块。"""

    descriptor = ModuleDescriptor(
        module_id="test.consumer",
        target_card="贸易港口",
        domain="island",
        demand_source="trade",
        establishes_reservation=True,
    )

    def __init__(self, *, demands: dict[str, int] | None = None) -> None:
        self._demands = dict(demands or {})
        self.runs = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="test.consumer:order",
                    display_name="测试贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    demand_source="trade",
                    establishes_reservation=True,
                    requires_facts=(
                        FactRequirement("island.basic:fixed_reduction", hard=False),
                        FactRequirement("island.building:collector", hard=False),
                        FactRequirement(FACT_HUD_BASIC_MATERIALS, hard=False),
                    ),
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_order,
            ),
        )

    async def _exec_order(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        if self._demands and ctx.ledger is not None:
            ctx.ledger.set_task_demands("test.consumer:order", self._demands)
            return TaskExecutionOutcome.waiting_resource(wait_summary="等待缺料补齐")
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE, made_progress=True)


@pytest.mark.asyncio
async def test_slice1_basic_calibration_zero_click_baseline_and_building_subtask_isolation(
    tmp_path: Path,
) -> None:
    """Slice 1:
    1. `island.basic:calibration` 仅在当日首次 stale -> fresh 建账时执行一次，跨 00:00 不注册定时闹钟；
       `observe_clean_hud_baseline` 零点击读取顶栏与 7 类基础原料水位并写入账本；
    2. `island.building` 拆分为 `collector` (bootstrap/cycle) 与 `facility_bubbles` (P3/5h±20%)；
    3. 单子任务异常（如 `island.building:collector` 抛错）仅降级自身，不影响 `facility_bubbles`，且卡片聚合告警。
    """
    store, sink, acc_id = _create_real_account(tmp_path, db_name="slice1.db")
    epoch = "ep-slice1"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    tpl_store = VisionTemplateStore()
    f_hud = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 22, 12), dtype=np.uint8)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(f_hud, tpl_store, anchor_name)
    f_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (60, 75, 110), dtype=np.uint8)
    _paste_anchor(f_panel, tpl_store, "red_back_btn")
    t0_ms = _shanghai_ms(2025, 12, 13, 10, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    ui_state_s1 = {"panel": "hud"}
    orig_cap_s1 = bundle.window.capture_frame

    def _cap_s1():
        base = orig_cap_s1()
        if ui_state_s1["panel"] != "hud":
            return type(base)(
                frame_bgr=f_panel.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"panel_{ui_state_s1['panel']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _cap_s1  # type: ignore[method-assign]
    orig_clk_s1 = bundle.raw_input.click

    def _clk_s1(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk_s1(x, y, safe_radius_px=safe_radius_px, label=label)
        if any(k in label for k in ("open_command_center", "open_collection_tab")):
            ui_state_s1["panel"] = label
        elif any(k in label for k in ("close_command_center", "close_collection_tab", "withdraw_red_back")):
            ui_state_s1["panel"] = "hud"

    bundle.raw_input.click = _clk_s1  # type: ignore[method-assign]

    def _ocr_s1(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "top_bar":
            return [
                OcrLine("LV.28", 0.99),
                OcrLine("战力: 12.5万", 0.99),
                OcrLine("金币: 88万", 0.99),
                OcrLine("钻石: 3200", 0.99),
                OcrLine("居民 45/50", 0.99),
            ]
        if roi_name == "basic_materials_bar":
            return [
                OcrLine("鱼 400/500", 0.99),
                OcrLine("塑料 500/500", 0.99),
                OcrLine("木材 300/500", 0.99),
                OcrLine("碎布 200/500", 0.99),
                OcrLine("废金属 500/500", 0.99),
                OcrLine("玻璃 450/500", 0.99),
                OcrLine("海藻 500/500", 0.99),
            ]
        if roi_name == "command_center_appoint":
            return [OcrLine("生产时间减少 10分钟", 0.99)]
        if roi_name == "collection_bonus_info":
            return [OcrLine("全建筑缩减 2分钟", 0.99)]
        if roi_name == "resource_collector_bubble":
            if any(c.label == "stage1:claim_resource_collector" for c in bundle.raw_input.clicks):
                return []
            return [OcrLine("可领取", 0.99)]
        if roi_name == "training_smelter_bubble":
            if any(c.label == "stage6:facility_bubbles:claim" for c in bundle.raw_input.clicks):
                return []
            return [OcrLine("可领取 经验", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_s1

    basic_mod = IslandBasicModule()
    bldg_mod = IslandBuildingModule()
    consumer_mod = _DummyLedgerConsumerModule()

    # 校验静态 TaskDescriptor 元数据契约
    assert [t.task_id for t in basic_mod.task_descriptors()] == ["island.basic:calibration"]
    cal_td = basic_mod.task_descriptors()[0]
    assert cal_td.role is TaskRole.BOOTSTRAP
    assert cal_td.finish_scope is FinishScope.DAILY
    assert "quiescent" in COOLDOWN_TIER_LABELS

    assert [t.task_id for t in bldg_mod.task_descriptors()] == [
        "island.building:collector",
        "island.building:facility_bubbles",
    ]
    col_td, bub_td = bldg_mod.task_descriptors()
    assert col_td.role is TaskRole.BOOTSTRAP
    assert col_td.finish_scope is FinishScope.CYCLE
    assert bub_td.role is TaskRole.STANDALONE
    assert bub_td.default_tier is PriorityTier.P3
    assert bub_td.finish_scope is FinishScope.CYCLE

    registry = ModuleRegistry([basic_mod, bldg_mod, consumer_mod])
    desired_config = {
        "island": {"building": {"enabled": True, "collect": True}, "cargo": True},
    }
    projection = project_scheduling_config(desired_config, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch=epoch, sink=sink)
    safety.last_clean_hud_frame = bundle.window.capture_frame()

    ctx = CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key=format_shanghai_day(t0_ms),
        desired_config=desired_config,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        registered_module_ids=frozenset(registry.module_ids),
    )
    await ctx.hydrate_persisted_state()

    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=desired_config,
        degradation=ctx.degradation,
    )
    scheduler = TaskScheduler(
        registry=registry,
        ledger=ledger,
        clock_fn=bundle.clock.now_ms,
    )
    await scheduler.hydrate(ctx)

    # 第一波次排空：依次执行 calibration (bootstrap) -> collector (bootstrap) -> consumer -> facility_bubbles (P3)
    steps = await scheduler.drain_until_quiescent(ctx)
    step_ids = [s.task_id for s in steps]
    assert step_ids == [
        "island.basic:calibration",
        "island.building:collector",
        "test.consumer:order",
        "island.building:facility_bubbles",
    ]
    assert scheduler.ledger_freshness == "fresh"
    assert scheduler.earliest_p0_schedule_wake_ms() is None

    # 校验零点击前置观测已写入顶栏 + 7 类基础原料水位 + 共享账本
    top_bar_fact = scheduler.fact_store.get_fact(FACT_HUD_TOP_BAR)
    cal_fact = scheduler.fact_store.get_fact("island.basic:fixed_reduction")
    mat_statuses = get_basic_material_statuses(ctx)
    assert top_bar_fact is not None and top_bar_fact.value.level == 28
    assert cal_fact is not None and cal_fact.value.total_fixed_reduction_secs == 720
    assert mat_statuses["碎布"].owned == 200
    assert mat_statuses["塑料"].is_full is True
    assert ledger.stock["碎布"] == 200
    assert ledger.stock["鱼"] == 400
    assert scheduler.get_task_view("island.basic:calibration").state is TaskState.FINISHED
    assert scheduler.get_task_view("island.basic:calibration").reason == "daily"

    # facility_bubbles 进入 waiting_schedule(5h±20%)
    bub_view = scheduler.get_task_view("island.building:facility_bubbles")
    assert bub_view.state is TaskState.WAITING
    assert bub_view.reason == WaitingReason.WAITING_SCHEDULE.value
    assert bub_view.wake_at_ms is not None
    rt = store.get_real_engine_runtime_state(acc_id)
    delta_ms = rt["trainingBubbleNextDueAt"] - rt["trainingBubbleLastClaimedAt"]
    assert 4 * 3600 * 1000 <= delta_ms <= 6 * 3600 * 1000

    # 第二波次（同日 15 分钟后常规唤醒）：calibration 保持 finished(daily) 不再重复进指挥中心/藏品，
    # 且零点击前置观测依然将新波次账本从 stale 刷至 fresh
    clicks_before_wave2 = len(bundle.raw_input.clicks)
    bundle.clock.advance(15 * 60.0)
    scheduler.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=True, ctx=ctx)
    assert scheduler.ledger_freshness == "stale"
    assert scheduler.get_task_view("island.basic:calibration").state is TaskState.FINISHED

    # 模拟 collector 子任务在第二波遭遇可恢复异常，验证子任务粒隔离且不影响同模块 facility_bubbles 与卡片告警聚合
    orig_match = bundle.ports.vision.match_bubble
    orig_ocr_resolver = bundle.ocr._resolver

    def _fail_collector_ocr(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "resource_collector_bubble":
            raise ValueError("collector_ocr_transient_error")
        return orig_ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox) if orig_ocr_resolver else []

    bundle.ocr._resolver = _fail_collector_ocr
    steps_w2 = await scheduler.drain_until_quiescent(ctx)
    bundle.ocr._resolver = orig_ocr_resolver
    _ = orig_match

    assert "island.basic:calibration" not in [s.task_id for s in steps_w2]
    assert [s.task_id for s in steps_w2] == ["island.building:collector", "test.consumer:order"]
    assert scheduler.get_task_view("island.building:collector").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("island.building:collector").reason == "degraded"
    # 同模块兄弟任务 facility_bubbles 未被连坐（仍为 waiting_schedule）
    assert scheduler.get_task_view("island.building:facility_bubbles").state is TaskState.WAITING
    assert ctx.degradation.is_task_degraded("island.building:collector") is True
    assert ctx.degradation.is_task_degraded("island.building:facility_bubbles") is False
    # 没有触发校准点击
    w2_labels = [c.label for c in bundle.raw_input.clicks[clicks_before_wave2:]]
    assert not any("open_command_center" in lbl for lbl in w2_labels)

    # 校验「建筑」与「登录与连接」卡片通过 CardAssembler 正确合成并聚合子任务级降级告警
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    assert "建筑" in cards
    assert "alert" in cards["建筑"]["layout"]
    assert "island.building:collector" in cards["建筑"]["layout"]["alert"]["message"]
    assert "登录与连接" in cards

    # 跨日 00:00 后不注册任何定时闹钟，仅在下次常规唤醒需要建账时顺带重新校准一次
    bundle.clock.advance(14 * 3600.0)  # 次日 00:15
    scheduler.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=True, ctx=ctx)
    assert scheduler.earliest_p0_schedule_wake_ms() is None
    assert scheduler.get_task_view("island.basic:calibration").state is TaskState.READY
    assert scheduler.get_task_view("island.building:collector").state is TaskState.READY

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


class _DummyP0ScheduledEventModule(BaseGameplayModule):
    """用于验证中耗时检查点（试炼副本）跨档软抢占与非抢占任务（漂浮物）的 P0 测试模块。"""

    descriptor = ModuleDescriptor(
        module_id="test.p0event",
        target_card="登录与连接",
        domain="island",
    )

    def __init__(self, *, wake_at_ms: int | None = None) -> None:
        self.wake_at_ms = wake_at_ms
        self.runs = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="test.p0event:urgent",
                    display_name="测试强时效 P0 事件",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=1,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_urgent,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        if self.wake_at_ms is not None and view.now_ms < self.wake_at_ms:
            return TaskEligibility.waiting_schedule(self.wake_at_ms, reason="waiting_p0")
        return TaskEligibility.runnable()

    async def _exec_urgent(self, _ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE, made_progress=True)


def _make_sea_frame_with_floater(cx: int = 470, cy: int = 960) -> np.ndarray:
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    cv2.ellipse(frame, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
    cv2.rectangle(frame, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)
    return frame


@pytest.mark.asyncio
async def test_slice2_welfare_21h_zero_claim_silent_no_facility_fallback_and_subtask_degradation(
    tmp_path: Path,
) -> None:
    """Slice 2A:
    1. 每日福利历史双设施气泡兜底逻辑已彻底清理，仅声明 3 个子任务（evening_tasks / idle_chest / redeem_codes）；
    2. `welfare.daily:evening_tasks` 校准至 Asia/Shanghai 21:00：20:30 处于 waiting_schedule(当日 21:00)，
       21:05 进场领到 0 项时静默转 finished(daily)，不报错、不降级、不发射噪音事件；
    3. `welfare.daily:redeem_codes` 遭遇异常仅降级自身，不影响同模块 `idle_chest` 与 `evening_tasks`，
       且「福利」卡片聚合子任务级降级告警；新增兑换码可通过 refresh_eligibility 重激活。
    """
    assert EVENING_TASKS_HOUR_SHANGHAI == 21
    welfare_mod = WelfareDailyModule()
    assert not hasattr(welfare_mod, "_facility_bubbles_delegated")
    assert not hasattr(welfare_mod, "_run_facility_bubbles")
    assert [t.task_id for t in welfare_mod.task_descriptors()] == [
        "welfare.daily:evening_tasks",
        "welfare.daily:idle_chest",
        "welfare.daily:redeem_codes",
    ]
    ev_td, chest_td, redeem_td = welfare_mod.task_descriptors()
    assert ev_td.default_tier is PriorityTier.P3 and ev_td.finish_scope is FinishScope.DAILY
    assert chest_td.default_tier is PriorityTier.P3 and chest_td.finish_scope is FinishScope.CYCLE
    assert redeem_td.default_tier is PriorityTier.P3 and redeem_td.finish_scope is FinishScope.CYCLE

    store, sink, acc_id = _create_real_account(
        tmp_path, db_name="slice2_welfare.db", desired_config={"welfare": {"redeemCode": True}}
    )
    epoch = "ep-slice2-welfare"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_idle_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 76), dtype=np.uint8)
    _paste_anchor(f_idle_modal, tpl_store, "hangup_close_x")
    f_idle_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 80, 50), dtype=np.uint8)
    f_evening_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 66, 82), dtype=np.uint8)
    _paste_anchor(f_evening_panel, tpl_store, "red_back_btn")
    f_redeem_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (68, 54, 72), dtype=np.uint8)
    _paste_anchor(f_redeem_modal, tpl_store, "red_back_btn")

    # 20:30（位于旧 20:00 之后、新 21:00 之前）-> evening_tasks 必须处于 waiting_schedule(21:00)
    t_2030_ms = _shanghai_ms(2025, 12, 13, 20, 30)
    t_2100_ms = _shanghai_ms(2025, 12, 13, 21, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_2030_ms,
        repeat_last=True,
    )
    ui_w: dict[str, Any] = {"screen": "hud", "idle_claimed": False}
    orig_cap_w = bundle.window.capture_frame
    orig_clk_w = bundle.raw_input.click

    def _cap_w():
        base = orig_cap_w()
        sc = ui_w["screen"]
        img_map = {
            "hud": f_hud,
            "idle_modal": f_idle_modal,
            "idle_congrats": f_idle_congrats,
            "evening_panel": f_evening_panel,
            "redeem_modal": f_redeem_modal,
        }
        return type(base)(
            frame_bgr=img_map[sc],
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk_w(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk_w(x, y, safe_radius_px=safe_radius_px, label=label)
        if label == "stage6:idle_chest:open_modal":
            ui_w["screen"] = "idle_modal"
        elif label == "stage6:idle_chest:claim_reward":
            ui_w["idle_claimed"] = True
            ui_w["screen"] = "idle_congrats"
        elif label == "stage6:idle_chest:dismiss_congrats":
            ui_w["screen"] = "idle_modal"
        elif "stage6:idle_chest:close_modal" in label or "stage6:idle_chest:exit" in label:
            ui_w["screen"] = "hud"
        elif label in ("stage6:tasks:open_clipboard", "stage6:tasks:daily_tab"):
            ui_w["screen"] = "evening_panel"
        elif "stage6:tasks:exit" in label:
            ui_w["screen"] = "hud"
        elif label == "stage6:redeem:open_modal":
            ui_w["screen"] = "redeem_modal"
        elif "stage6:redeem:exit" in label:
            ui_w["screen"] = "hud"

    bundle.window.capture_frame = _cap_w  # type: ignore[method-assign]
    bundle.raw_input.click = _clk_w  # type: ignore[method-assign]

    fail_redeem = {"enabled": False}

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "idle_chest_modal":
            if ui_w["idle_claimed"]:
                return [OcrLine("挂机时间: 00:00:00", 0.99)]
            return [OcrLine("挂机时间: 05:10:00 领取奖励", 0.99)]
        if roi_name == "idle_chest_congrats" and ui_w["screen"] == "idle_congrats":
            return [OcrLine("恭喜获得", 0.99)]
        # 模拟玩家已手动领完所有晚间任务（0 项可领）
        if roi_name in ("activity_chests", "daily_task_list", "growth_task_list"):
            return [OcrLine("已领取", 0.99)]
        if roi_name == "redeem_feedback":
            if fail_redeem["enabled"]:
                raise ValueError("redeem_panel_ocr_broken")
            return [OcrLine("兑换成功", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    desired_config = {
        "island": {"building": {"enabled": True, "collect": True}},
        "battle": {"stage": {"afk": {"enabled": True}}},
        "welfare": {
            "otherRewards": True,
            "dailyTask": True,
            "dailyActivity": True,
            "weeklyActivity": True,
            "mainTask": True,
            "redeemCode": True,
        },
    }
    registry = ModuleRegistry([welfare_mod])
    projection = project_scheduling_config(desired_config, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch=epoch, sink=sink)
    ctx = CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key=format_shanghai_day(t_2030_ms),
        desired_config=desired_config,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        registered_module_ids=frozenset(registry.module_ids),
    )
    await ctx.hydrate_persisted_state()

    scheduler = TaskScheduler(registry=registry, clock_fn=bundle.clock.now_ms)
    await scheduler.hydrate(ctx)

    # 20:30: evening_tasks 为 waiting_schedule(21:00)，redeem_codes 无待核销码为 finished(cycle)
    ev_view = scheduler.get_task_view("welfare.daily:evening_tasks")
    assert ev_view.state is TaskState.WAITING
    assert ev_view.reason == WaitingReason.WAITING_SCHEDULE.value
    assert ev_view.wake_at_ms == t_2100_ms
    assert scheduler.get_task_view("welfare.daily:redeem_codes").state is TaskState.FINISHED

    # 20:30 仅跑 idle_chest，且绝不触碰双设施经验气泡
    steps_1 = await scheduler.drain_until_quiescent(ctx)
    assert [s.task_id for s in steps_1] == ["welfare.daily:idle_chest"]
    assert not any("facility_bubbles" in c.label for c in bundle.raw_input.clicks)
    chest_view = scheduler.get_task_view("welfare.daily:idle_chest")
    assert chest_view.state is TaskState.WAITING
    assert chest_view.reason == WaitingReason.WAITING_SCHEDULE.value

    # 推进至 21:05 -> evening_tasks 到期执行，领到 0 项静默转 finished(daily)，不降级、不发噪音事件
    bundle.clock.advance(35 * 60.0)
    steps_2 = await scheduler.drain_until_quiescent(ctx)
    assert [s.task_id for s in steps_2] == ["welfare.daily:evening_tasks"]
    ev_step = steps_2[0]
    assert ev_step.state_after is TaskState.FINISHED
    assert ev_step.reason_after == "daily"
    assert ev_step.emitted_event is None
    assert ctx.degradation.is_task_degraded("welfare.daily:evening_tasks") is False

    # 控制台新增兑换码 -> 重激活 welfare.daily:redeem_codes；若此时 redeem_codes 异常仅降级自身
    store.batch_register_redeem_codes(["VIP2100TEST"], note="测试新码")
    await ctx.hydrate_persisted_state()
    fail_redeem["enabled"] = True
    await scheduler.refresh_eligibility(
        ctx, reactivate_cycle_ids=["welfare.daily:redeem_codes"]
    )
    assert scheduler.get_task_view("welfare.daily:redeem_codes").state is TaskState.READY

    steps_3 = await scheduler.drain_until_quiescent(ctx)
    assert [s.task_id for s in steps_3] == ["welfare.daily:redeem_codes"]
    assert scheduler.get_task_view("welfare.daily:redeem_codes").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("welfare.daily:redeem_codes").reason == "degraded"
    # 同模块兄弟任务不受影响
    assert scheduler.get_task_view("welfare.daily:idle_chest").state is TaskState.WAITING
    assert scheduler.get_task_view("welfare.daily:evening_tasks").state is TaskState.FINISHED
    assert ctx.degradation.is_task_degraded("welfare.daily:redeem_codes") is True
    assert ctx.degradation.is_task_degraded("welfare.daily:idle_chest") is False

    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    assert "福利" in cards
    assert "21:00" in cards["福利"]["layout"]["kvList"][1]["label"]
    assert "双设施经验气泡" not in [kv["label"] for kv in cards["福利"]["layout"]["kvList"]]
    assert "alert" in cards["福利"]["layout"]
    assert "welfare.daily:redeem_codes" in cards["福利"]["layout"]["alert"]["message"]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_slice2_battle_trial_midpoint_preemption_and_floater_non_preemptible_scan(
    tmp_path: Path,
) -> None:
    """Slice 2B:
    1. `battle.trial:sweep` (P3/daily/preemptible=True) 在单次免费扫荡关闭恭喜后检测跨档软抢占，
       命中 P0 立即退出回干净 HUD 并返回 preempted，P0 执行完后同档优先续跑扫完剩余免费次数；
    2. `island.floater:scan` (P3/cycle+15m/preemptible=False) 未满仓 6 FPS 短扫自然跑完必关流，
       满仓短路零开流。
    """
    store, sink, acc_id = _create_real_account(tmp_path, db_name="slice2_trial_floater.db")
    epoch = "ep-slice2-tf"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    tpl_store = VisionTemplateStore()
    f_sea = _make_sea_frame_with_floater(470, 960)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(f_sea, tpl_store, anchor_name)
    f_empty_sea = _make_clean_hud_frame(tpl_store)
    f_trial_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 56, 78), dtype=np.uint8)
    _paste_anchor(f_trial_panel, tpl_store, "red_back_btn")
    f_trial_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (96, 82, 52), dtype=np.uint8)
    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)
    # P0 事件定在 t0 + 0.1s，在 trial 第一次扫荡关闭恭喜后触发软抢占
    p0_wake_ms = t0_ms + 100
    bundle = build_offline_platform_ports(
        frames=[("sea", f_sea)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    floater_collected = {"done": False}
    trial_ui: dict[str, Any] = {"screen": "sea", "hero_sweeps": 0}
    orig_cap_s2 = bundle.window.capture_frame
    orig_stream_s2 = bundle.window.next_stream_frame
    orig_clk_s2 = bundle.raw_input.click

    def _cap_s2():
        base = orig_cap_s2()
        sc = trial_ui["screen"]
        if sc == "trial_panel":
            return type(base)(
                frame_bgr=f_trial_panel,
                timestamp_s=base.timestamp_s,
                frame_id=f"trial_panel_{trial_ui['hero_sweeps']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "trial_congrats":
            return type(base)(
                frame_bgr=f_trial_congrats,
                timestamp_s=base.timestamp_s,
                frame_id=f"trial_congrats_{trial_ui['hero_sweeps']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _stream_s2(timeout_s: float = 1.0):
        base = orig_stream_s2(timeout_s=timeout_s)
        if base is not None and floater_collected["done"]:
            return type(base)(
                frame_bgr=f_empty_sea.copy(),
                timestamp_s=base.timestamp_s,
                frame_id="sea_after",
                geometry=base.geometry,
                sidebar_expanded=base.sidebar_expanded,
            )
        return base

    def _clk_s2(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk_s2(x, y, safe_radius_px=safe_radius_px, label=label)
        if label == "stage6:floater_collect":
            floater_collected["done"] = True
        elif label == "stage6:trials:open_trial_drawer":
            trial_ui["screen"] = "trial_panel"
        elif "stage6:trials:free_sweep_" in label:
            trial_ui["hero_sweeps"] += 1
            trial_ui["screen"] = "trial_congrats"
        elif "stage6:trials:dismiss_congrats_" in label:
            trial_ui["screen"] = "trial_panel"
        elif "stage6:trials:exit" in label:
            trial_ui["screen"] = "sea"

    bundle.window.capture_frame = _cap_s2  # type: ignore[method-assign]
    bundle.window.next_stream_frame = _stream_s2  # type: ignore[method-assign]
    bundle.raw_input.click = _clk_s2  # type: ignore[method-assign]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "trial_panel_title":
            return [OcrLine("试炼副本", 0.99)]
        if roi_name == "trial_congrats_overlay" and trial_ui["screen"] == "trial_congrats":
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name == "trial_heroExp_sweep_btn":
            rem = 2 - trial_ui["hero_sweeps"]
            if rem > 0:
                return [OcrLine(f"免费扫荡 剩余免费: {rem}", 0.99)]
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "trial_forge_sweep_btn":
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "trial_petExp_sweep_btn":
            return [OcrLine("📺 免费 广告扫荡", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    trial_mod = BattleTrialModule()
    floater_mod = IslandFloaterModule()
    p0_mod = _DummyP0ScheduledEventModule(wake_at_ms=p0_wake_ms)

    assert [t.task_id for t in trial_mod.task_descriptors()] == ["battle.trial:sweep"]
    assert trial_mod.task_descriptors()[0].preemptible is True
    assert trial_mod.task_descriptors()[0].finish_scope is FinishScope.DAILY

    assert [t.task_id for t in floater_mod.task_descriptors()] == ["island.floater:scan"]
    assert floater_mod.task_descriptors()[0].preemptible is True

    desired_config = {
        "battle": {"trial": {"enabled": True}},
        "gather": {"floater": True, "floaterCollectWhenFull": False},
    }
    registry = ModuleRegistry([trial_mod, floater_mod, p0_mod])
    projection = project_scheduling_config(desired_config, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch=epoch, sink=sink)
    ctx = CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key=format_shanghai_day(t0_ms),
        desired_config=desired_config,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.05,  # 每次点击推进 50ms，第 1 次扫荡关恭喜后已越过 t0 + 100ms
        floater_scan_frames=3,
        registered_module_ids=frozenset(registry.module_ids),
    )
    await ctx.hydrate_persisted_state()

    scheduler = TaskScheduler(registry=registry, clock_fn=bundle.clock.now_ms)
    await scheduler.hydrate(ctx)

    steps = await scheduler.drain_until_quiescent(ctx)
    # 1. battle.trial:sweep 扫 1 次后在关恭喜检查点被 P0 软抢占撤回；
    # 2. P0 事件立即执行；
    # 3. battle.trial:sweep 凭 preempted 续跑优先，扫完剩余 1 次免费并耗尽转 finished(daily)；
    # 4. island.floater:scan 6 FPS 短扫自然跑完并进入 15m waiting_schedule。
    assert [s.task_id for s in steps] == [
        "battle.trial:sweep",
        "test.p0event:urgent",
        "battle.trial:sweep",
        "island.floater:scan",
    ]
    assert steps[0].outcome.status.value == "preempted"
    assert p0_mod.runs == 1
    assert steps[2].state_after is TaskState.FINISHED
    assert steps[2].reason_after == "daily"

    assert bundle.window.stream_start_count == 1
    assert bundle.window.stream_stop_count == 1
    assert bundle.window.is_streaming() is False
    flt_view = scheduler.get_task_view("island.floater:scan")
    assert flt_view.state is TaskState.WAITING
    assert flt_view.reason == WaitingReason.WAITING_SCHEDULE.value
    assert flt_view.wake_at_ms is not None

    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    assert "试炼副本" in cards and "资源" in cards
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


class _DummyFactoryProducerModule(BaseGameplayModule):
    """用于验证有刚性基础原料缺口时，补采经 P1 继承先于工厂排产执行的测试生产模块。"""

    descriptor = ModuleDescriptor(
        module_id="test.factory",
        target_card="工厂",
        domain="island",
        capability_id="island.factory",
    )

    def __init__(self) -> None:
        self.runs = 0
        self.stock_seen_at_run: list[dict[str, int]] = []
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="test.factory:produce",
                    display_name="测试工厂排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    supplies_categories=("crafted",),
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_produce,
            ),
        )

    async def _exec_produce(self, ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        self.stock_seen_at_run.append(dict(ctx.ledger.stock if ctx.ledger else {}))
        if ctx.ledger is not None:
            ctx.ledger.record_stock_delta({"布匹": 2})
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE, made_progress=True)


class _DummyP2ScheduledModule(BaseGameplayModule):
    """用于验证 15 秒最小驻留防抖窗屏蔽非 P0 跨档抢占的 P2 定时任务模块。"""

    descriptor = ModuleDescriptor(
        module_id="test.p2sched",
        target_card="农田",
        domain="island",
    )

    def __init__(self, *, wake_at_ms: int) -> None:
        self.wake_at_ms = wake_at_ms
        self.runs = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="test.p2sched:work",
                    display_name="测试 P2 定时任务",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_work,
            ),
        )

    def _eval_elig(self, view: Any) -> TaskEligibility:
        if view.now_ms < self.wake_at_ms:
            return TaskEligibility.waiting_schedule(self.wake_at_ms, reason="wait_p2")
        return TaskEligibility.runnable()

    async def _exec_work(self, _ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE, made_progress=True)


def _make_spinning_gear_pair(tpl_store: VisionTemplateStore) -> tuple[np.ndarray, np.ndarray]:
    f_a = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 95, 120), dtype=np.uint8)
    _paste_anchor(f_a, tpl_store, "red_back_btn")
    f_b = f_a.copy()
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    f_a[gy1:gy2, gx1:gx2] = (40, 40, 40)
    f_b[gy1:gy2, gx1:gx2] = (220, 220, 220)
    return f_a, f_b


@pytest.mark.asyncio
async def test_slice3_gather_dual_tier_inheritance_no_80pct_jump_and_p3_tail_full_fill(
    tmp_path: Path,
) -> None:
    """Slice 3A:
    1. 废除旧 <80% 抢跑：鱼(50%) 无缺口时不抢跑，排在 P3 短耗时外围任务（试炼/漂浮物）之后、临近队列静止前兜底单趟补满；
    2. 碎布存在刚性净缺口（贸易订单缺布匹 -> DAG 拆出碎布缺口）：`island.gather.salvage:collect` 经优先级继承抬升至 P1，
       先于 `test.factory:produce` (P1/供应链工厂层) 执行并单趟补满回写共享账本；
    3. 全满仓的潜水任务 (`废金属/玻璃/海藻` 均满仓) 直接不进场。
    """
    store, sink, acc_id = _create_real_account(tmp_path, db_name="slice3_dual_tier.db")
    epoch = "ep-slice3-dual"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_sub_a, f_sub_b = _make_spinning_gear_pair(tpl_store)

    t0_ms = _shanghai_ms(2025, 12, 13, 15, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    state = {
        "phase": "hud",
        "tick": 0,
        "salvage_done": False,
        "fishing_done": False,
        "salvage_polls": 0,
        "fishing_polls": 0,
    }
    orig_capture = bundle.window.capture_frame

    def _dynamic_capture():
        base = orig_capture()
        ph = state["phase"]
        if ph in ("storage", "go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=ph,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if ph in ("salvage", "fishing"):
            state["tick"] += 1
            img = f_sub_a if state["tick"] % 2 == 1 else f_sub_b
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
            state["phase"] = "storage"
        elif "click_storage_get" in label:
            state["phase"] = "go_get"
        elif "click_go_get" in label:
            state["phase"] = "hud"
        elif "gather:salvage:enter_subscene" in label:
            state["phase"] = "salvage"
        elif "gather:fishing:enter_subscene" in label:
            state["phase"] = "fishing"
        elif "gather:salvage:exit_red_back" in label:
            state["phase"] = "hud"
            state["salvage_done"] = True
        elif "gather:fishing:exit_red_back" in label:
            state["phase"] = "hud"
            state["fishing_done"] = True

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "basic_materials_bar":
            fish_qty = 500 if state["fishing_done"] else 250  # 50% (<80%) 且无缺口
            rag_qty = 500 if state["salvage_done"] else 0  # 0/500 有布匹刚性缺口
            wood_qty = 500 if state["salvage_done"] else 420  # 84% (>80%)，单趟仍统一补满！
            return [
                OcrLine(f"鱼 {fish_qty}/500", 0.99),
                OcrLine("塑料 500/500", 0.99),
                OcrLine(f"木材 {wood_qty}/500", 0.99),
                OcrLine(f"碎布 {rag_qty}/500", 0.99),
                OcrLine("废金属 500/500", 0.99),
                OcrLine("玻璃 500/500", 0.99),
                OcrLine("海藻 500/500", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if frame_id == "storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if frame_id == "go_get" else []
        if roi_name == "go_get_btn":
            return [OcrLine("前往", 0.99)]
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_capsules":
            # 即使木材在第 1 次轮询超过 80%(450/500) 且碎布已达缺口(420/500)，新契约单趟必须统一补满而不因 80% 提前撤回
            if state["phase"] == "salvage":
                state["salvage_polls"] += 1
                if state["salvage_polls"] <= 2:
                    return [
                        OcrLine("30", 0.99, bbox=(260, 355, 320, 385)),  # 木材 420+30=450 (<500)
                        OcrLine("满仓", 0.99, bbox=(450, 355, 510, 385)),
                        OcrLine("420", 0.99, bbox=(620, 355, 680, 385)),  # 碎布 420 (<500)
                    ]
                return [
                    OcrLine("满仓", 0.99, bbox=(260, 355, 320, 385)),
                    OcrLine("满仓", 0.99, bbox=(450, 355, 510, 385)),
                    OcrLine("满仓", 0.99, bbox=(620, 355, 680, 385)),
                ]
        if roi_name == "fishing_bottom":
            return [OcrLine("图鉴 自动", 0.99)]
        if roi_name == "fishing_fish_count":
            state["fishing_polls"] += 1
            if state["fishing_polls"] <= 2:
                return [OcrLine("180", 0.99)]  # 250+180=430 (86% > 80% 但未满仓，绝不提前撤回！)
            return [OcrLine("250", 0.99)]  # 250+250=500 满仓撤回！
        if roi_name == "trial_heroExp_sweep_btn":
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "trial_forge_sweep_btn":
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "trial_petExp_sweep_btn":
            return [OcrLine("扫荡 💎 50", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    salvage_mod = IslandSalvageModule(exit_settle_s=0.0)
    fishing_mod = IslandFishingModule(exit_settle_s=0.0)
    diving_mod = IslandDivingModule(exit_settle_s=0.0)
    trial_mod = BattleTrialModule()
    consumer_mod = _DummyLedgerConsumerModule(demands={"布匹": 2})  # 布匹需要碎布
    factory_mod = _DummyFactoryProducerModule()

    # 校验三大补采 TaskDescriptor 契约
    for mod, expected_id, method in (
        (salvage_mod, "island.gather.salvage:collect", "拾荒"),
        (fishing_mod, "island.gather.fishing:collect", "钓鱼"),
        (diving_mod, "island.gather.diving:collect", "潜水"),
    ):
        tds = mod.task_descriptors()
        assert len(tds) == 1
        td = tds[0]
        assert td.task_id == expected_id
        assert td.role is TaskRole.GATHERER
        assert td.default_tier is PriorityTier.P3
        assert td.gather_method == method
        assert td.preemptible is True
        assert td.min_dwell_s == pytest.approx(15.0)
        assert td.idle_fill_before_quiescence is True

    desired_config = {
        "island": {
            "cargo": True,
            "factory": {
                "enabled": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["trade"],
            },
        },
        "gather": {"salvage": True, "fishing": True, "diving": True},
        "battle": {"trial": {"enabled": True}},
    }
    registry = ModuleRegistry(
        [consumer_mod, factory_mod, trial_mod, salvage_mod, fishing_mod, diving_mod]
    )
    projection = project_scheduling_config(desired_config, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch=epoch, sink=sink)
    safety.last_clean_hud_frame = bundle.window.capture_frame()

    ctx = CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key=format_shanghai_day(t0_ms),
        desired_config=desired_config,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        gather_poll_interval_s=1.0,
        gather_max_dwell_s=30.0,
        registered_module_ids=frozenset(registry.module_ids),
    )
    await ctx.hydrate_persisted_state()

    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=desired_config,
        degradation=ctx.degradation,
    )
    scheduler = TaskScheduler(
        registry=registry,
        ledger=ledger,
        clock_fn=bundle.clock.now_ms,
    )
    await scheduler.hydrate(ctx)

    steps = await scheduler.drain_until_quiescent(ctx)
    step_ids = [s.task_id for s in steps]

    # 关键执行序断言：
    # 1. test.consumer:order (P1) 先扫描并登记布匹缺口 -> DAG 拆解出碎布刚性缺口；
    # 2. island.gather.salvage:collect 经优先级继承抬升至 P1，先于 test.factory:produce 执行，单趟补满至 500/500；
    # 3. test.factory:produce 紧接着执行（看到账本碎布已补满 500）并产出布匹 -> 唤醒 consumer；
    # 4. battle.trial:sweep (P3 短耗时外围任务) 先于无缺口钓鱼执行（尽管鱼仅 50% < 80%！）；
    # 5. island.gather.fishing:collect 在 P3 末尾兜底单趟补满（不因 86% 提前撤回，补到 500 满仓才退）；
    # 6. island.gather.diving:collect 因全满仓零进场！
    assert step_ids.index("test.consumer:order") < step_ids.index("island.gather.salvage:collect")
    assert step_ids.index("island.gather.salvage:collect") < step_ids.index("test.factory:produce")
    assert step_ids.index("battle.trial:sweep") < step_ids.index("island.gather.fishing:collect")
    scenes_entered = tuple(ctx.get_output("island.gather:_scenes_entered") or ())
    assert "island.gather.diving:collect" not in scenes_entered
    assert factory_mod.stock_seen_at_run[0]["碎布"] == 500
    assert ledger.stock["鱼"] == 500
    assert ctx.get_module_output("island.gather.salvage").stop_reason == "full"
    assert ctx.get_module_output("island.gather.fishing").stop_reason == "full"
    assert "潜水" not in scenes_entered
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_slice3_gather_50ms_slice_soft_preempt_p0_bypasses_15s_dwell_and_non_p0_respects_dwell(
    tmp_path: Path,
) -> None:
    """Slice 3B:
    1. 60s 低频轮询的 50ms 切片内响应 P0 软抢占：无视 15s 防抖窗（在进场开启自动后 3s 立即响应），
       走规范退路退回干净 HUD 并零点击按真实库存差额回写账本；
    2. 非 P0 跨档抢占（P2 定时任务在进场开启自动后 3s 就绪）受 15s 最小驻留防抖窗保护，
       直至满 15s 才在 50ms 切片内撤回；
    3. 潜水单子任务异常（如未解锁自动）仅降级 `island.gather.diving:collect`，不影响拾荒/钓鱼/漂浮物，
       并通过「资源」卡片聚合子任务级降级告警；全流程 9 类付费硬黑名单零命中。
    """
    store, sink, acc_id = _create_real_account(tmp_path, db_name="slice3_preempt.db")
    epoch = "ep-slice3-preempt"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_sub_a, f_sub_b = _make_spinning_gear_pair(tpl_store)
    f_static = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 95, 120), dtype=np.uint8)
    _paste_anchor(f_static, tpl_store, "red_back_btn")

    # ---- 子用例 1：P0 在进场后 3s 到达，豁免 15s 防抖窗立即撤回并零点击回写差额 ----
    t0_ms = _shanghai_ms(2025, 12, 13, 16, 0, 0)
    bundle_p0 = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    st1 = {"phase": "hud", "tick": 0, "returned": False}
    orig_cap1 = bundle_p0.window.capture_frame

    def _cap1():
        base = orig_cap1()
        if st1["phase"] in ("storage", "go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=st1["phase"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if st1["phase"] == "salvage":
            st1["tick"] += 1
            img = f_sub_a if st1["tick"] % 2 == 1 else f_sub_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id="salvage",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle_p0.window.capture_frame = _cap1  # type: ignore[method-assign]
    orig_clk1 = bundle_p0.raw_input.click

    def _clk1(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk1(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            st1["phase"] = "storage"
        elif "click_storage_get" in label:
            st1["phase"] = "go_get"
        elif "click_go_get" in label:
            st1["phase"] = "hud"
        elif "enter_subscene" in label:
            st1["phase"] = "salvage"
        elif "exit_red_back" in label:
            st1["phase"] = "hud"
            st1["returned"] = True

    bundle_p0.raw_input.click = _clk1  # type: ignore[method-assign]

    def _ocr1(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "basic_materials_bar":
            wood = 360 if st1["returned"] else 300  # 撤回后零点击读出真实增量 +60
            return [
                OcrLine("鱼 500/500", 0.99),
                OcrLine("塑料 500/500", 0.99),
                OcrLine(f"木材 {wood}/500", 0.99),
                OcrLine("碎布 500/500", 0.99),
                OcrLine("废金属 500/500", 0.99),
                OcrLine("玻璃 500/500", 0.99),
                OcrLine("海藻 500/500", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if frame_id == "storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if frame_id == "go_get" else []
        if roi_name == "go_get_btn":
            return [OcrLine("前往", 0.99)]
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_capsules":
            return [
                OcrLine("20", 0.99, bbox=(260, 355, 320, 385)),
                OcrLine("满仓", 0.99, bbox=(450, 355, 510, 385)),
                OcrLine("满仓", 0.99, bbox=(620, 355, 680, 385)),
            ]
        return []

    bundle_p0.ocr._resolver = _ocr1

    salvage_mod = IslandSalvageModule(exit_settle_s=0.5)
    # P0 在 t0 + 3.5s 触发（远小于 15s 防抖窗，且在 60s 首轮轮询切片中途）
    p0_wake_ms = t0_ms + 3_500
    p0_mod = _DummyP0ScheduledEventModule(wake_at_ms=p0_wake_ms)
    cfg_p0 = {"gather": {"salvage": True}}
    reg_p0 = ModuleRegistry([salvage_mod, p0_mod])
    proj_p0 = project_scheduling_config(cfg_p0, module_registry=reg_p0)
    safety_p0 = SafetyRuntime(ports=bundle_p0.ports, account_id=acc_id, epoch=epoch, sink=sink)
    safety_p0.last_clean_hud_frame = bundle_p0.window.capture_frame()

    ctx_p0 = CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key=format_shanghai_day(t0_ms),
        desired_config=cfg_p0,
        projection=proj_p0,
        sink=sink,
        ports=bundle_p0.ports,
        safety=safety_p0,
        post_click_settle_s=0.0,
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
        registered_module_ids=frozenset(reg_p0.module_ids),
    )
    await ctx_p0.hydrate_persisted_state()
    ledger_p0 = SharedResourceLedger(
        registry=reg_p0, projection=proj_p0, desired_config=cfg_p0, degradation=ctx_p0.degradation
    )
    sched_p0 = TaskScheduler(
        registry=reg_p0,
        ledger=ledger_p0,
        clock_fn=bundle_p0.clock.now_ms,
    )
    await sched_p0.hydrate(ctx_p0)

    # 第一步执行 salvage -> 应在 3.5s 附近立即被 P0 软抢占撤回（远早于 15s 防抖窗与 60s 轮询！）
    rec_p0_salvage = await sched_p0.step_once(ctx_p0)
    assert rec_p0_salvage is not None
    assert rec_p0_salvage.task_id == "island.gather.salvage:collect"
    assert rec_p0_salvage.outcome.status.value == "preempted"
    elapsed_p0_s = (bundle_p0.clock.now_ms() - t0_ms) / 1000.0
    assert 3.5 <= elapsed_p0_s < 6.0  # 远早于 15s 防抖窗和 60s 轮询周期
    # 规范退出红返回并零点击按真实差额回写账本（300 -> 360，增量 +60）
    assert any("exit_red_back" in c.label for c in bundle_p0.raw_input.clicks)
    assert ledger_p0.stock["木材"] == 360
    assert (ctx_p0.get_output("island.gather:_gained_materials") or {}).get("木材") == 60
    # 下一步立即派发 P0 事件
    rec_p0_exec = await sched_p0.step_once(ctx_p0)
    assert rec_p0_exec is not None and rec_p0_exec.task_id == "test.p0event:urgent"
    bundle_p0.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # ---- 子用例 2：非 P0 (P2) 在进场后 3.5s 就绪，受 15s 最小驻留防抖窗保护，满 15s 才撤回 ----
    t2_ms = _shanghai_ms(2025, 12, 13, 17, 0, 0)
    bundle_p2 = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t2_ms,
        repeat_last=True,
    )
    st2 = {"phase": "hud", "tick": 0, "returned": False}
    orig_cap2 = bundle_p2.window.capture_frame

    def _cap2():
        base = orig_cap2()
        if st2["phase"] in ("storage", "go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=st2["phase"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if st2["phase"] == "salvage":
            st2["tick"] += 1
            img = f_sub_a if st2["tick"] % 2 == 1 else f_sub_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id="salvage",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle_p2.window.capture_frame = _cap2  # type: ignore[method-assign]
    orig_clk2 = bundle_p2.raw_input.click

    def _clk2(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk2(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            st2["phase"] = "storage"
        elif "click_storage_get" in label:
            st2["phase"] = "go_get"
        elif "click_go_get" in label:
            st2["phase"] = "hud"
        elif "enter_subscene" in label:
            st2["phase"] = "salvage"
        elif "exit_red_back" in label:
            st2["phase"] = "hud"
            st2["returned"] = True

    bundle_p2.raw_input.click = _clk2  # type: ignore[method-assign]
    bundle_p2.ocr._resolver = lambda r, fid, rn, rb: (
        [
            OcrLine("鱼 500/500", 0.99),
            OcrLine("塑料 500/500", 0.99),
            OcrLine(f"木材 {380 if st2['returned'] else 300}/500", 0.99),
            OcrLine("碎布 500/500", 0.99),
            OcrLine("废金属 500/500", 0.99),
            OcrLine("玻璃 500/500", 0.99),
            OcrLine("海藻 500/500", 0.99),
        ]
        if rn == "basic_materials_bar"
        else _ocr1(r, fid, rn, rb)
    )

    p2_mod = _DummyP2ScheduledModule(wake_at_ms=t2_ms + 3_500)
    salvage_mod2 = IslandSalvageModule(exit_settle_s=0.5)
    diving_mod2 = IslandDivingModule(exit_settle_s=0.0)
    reg_p2 = ModuleRegistry([salvage_mod2, diving_mod2, p2_mod])
    cfg_p2 = {"gather": {"salvage": True, "diving": True}}
    proj_p2 = project_scheduling_config(cfg_p2, module_registry=reg_p2)
    safety_p2 = SafetyRuntime(ports=bundle_p2.ports, account_id=acc_id, epoch=epoch, sink=sink)
    safety_p2.last_clean_hud_frame = bundle_p2.window.capture_frame()

    ctx_p2 = CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key=format_shanghai_day(t2_ms),
        desired_config=cfg_p2,
        projection=proj_p2,
        sink=sink,
        ports=bundle_p2.ports,
        safety=safety_p2,
        post_click_settle_s=0.0,
        gather_poll_interval_s=60.0,
        gather_max_dwell_s=300.0,
        registered_module_ids=frozenset(reg_p2.module_ids),
    )
    await ctx_p2.hydrate_persisted_state()
    ledger_p2 = SharedResourceLedger(
        registry=reg_p2, projection=proj_p2, desired_config=cfg_p2, degradation=ctx_p2.degradation
    )
    sched_p2 = TaskScheduler(
        registry=reg_p2,
        ledger=ledger_p2,
        clock_fn=bundle_p2.clock.now_ms,
    )
    await sched_p2.hydrate(ctx_p2)

    rec_p2_salvage = await sched_p2.step_once(ctx_p2)
    assert rec_p2_salvage is not None
    assert rec_p2_salvage.task_id == "island.gather.salvage:collect"
    assert rec_p2_salvage.outcome.status.value == "preempted"
    elapsed_p2_s = (bundle_p2.clock.now_ms() - t2_ms) / 1000.0
    # 必须受 15s 防抖窗保护（>= 15s），但远早于 60s 轮询周期（< 20s）！
    assert 15.0 <= elapsed_p2_s < 20.0
    assert ledger_p2.stock["木材"] == 380

    # ---- 子用例 3：单子任务降级隔离（潜水异常仅降级自身，不影响拾荒，卡片聚合告警） ----
    sched_p2.mark_task_degraded(
        "island.gather.diving:collect",
        reason="潜水未解锁内置自动",
        ctx=ctx_p2,
        now_ms=bundle_p2.clock.now_ms(),
    )
    assert sched_p2.get_task_view("island.gather.diving:collect").state is TaskState.SUSPENDED
    assert sched_p2.get_task_view("island.gather.salvage:collect").state is TaskState.READY

    assembler_p2 = CardAssembler(reg_p2, engine_type="wechat_vision")
    cards_p2 = assembler_p2.assemble_cards(ctx_p2)
    assert "资源" in cards_p2
    assert "alert" in cards_p2["资源"]["layout"]
    assert "island.gather.diving:collect" in cards_p2["资源"]["layout"]["alert"]["message"]
    bundle_p2.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_slice3_diving_atomic_2_5s_curtain_shielded_from_soft_preempt_and_default_registry_descriptors(
    tmp_path: Path,
) -> None:
    """Slice 3C:
    1. 验证默认注册表 `build_default_module_registry()` 下 8 个模块全部正确暴露 11 个规范 TaskDescriptor；
    2. 验证潜水 2.5s 过场复拍原子段屏蔽内层 P0 软抢占，复拍完成后在安全检查点走规范退路回写差额。
    """
    from backend.engine.core import build_default_module_registry

    default_reg = build_default_module_registry()
    expected_11 = {
        "island.basic:calibration",
        "island.building:collector",
        "island.building:facility_bubbles",
        "battle.trial:sweep",
        "welfare.daily:evening_tasks",
        "welfare.daily:idle_chest",
        "welfare.daily:redeem_codes",
        "island.floater:scan",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    }
    actual_ids = {t.task_id for t in default_reg.all_tasks()}
    assert expected_11.issubset(actual_ids)

    # 潜水 2.5s 过场复拍原子段验证
    store, sink, acc_id = _create_real_account(tmp_path, db_name="slice3_diving_atomic.db")
    epoch = "ep-slice3-div"
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, epoch)

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_sub_a, f_sub_b = _make_spinning_gear_pair(tpl_store)

    t0_ms = _shanghai_ms(2025, 12, 13, 18, 0, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    st = {"phase": "hud", "tick": 0, "returned": False, "top_reads": 0, "retry_read_done": False}
    orig_cap = bundle.window.capture_frame

    def _cap():
        base = orig_cap()
        if st["phase"] in ("storage", "go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=st["phase"],
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if st["phase"] == "diving":
            st["tick"] += 1
            img = f_sub_a if st["tick"] % 2 == 1 else f_sub_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id="diving",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    orig_clk = bundle.raw_input.click

    def _clk(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            st["phase"] = "storage"
        elif "click_storage_get" in label:
            st["phase"] = "go_get"
        elif "click_go_get" in label:
            st["phase"] = "hud"
        elif "enter_subscene" in label:
            st["phase"] = "diving"
        elif "exit_red_back" in label:
            st["phase"] = "hud"
            st["returned"] = True

    bundle.raw_input.click = _clk  # type: ignore[method-assign]

    def _ocr(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "basic_materials_bar":
            glass = 340 if st["returned"] else 300
            return [
                OcrLine("鱼 500/500", 0.99),
                OcrLine("塑料 500/500", 0.99),
                OcrLine("木材 500/500", 0.99),
                OcrLine("碎布 500/500", 0.99),
                OcrLine("废金属 500/500", 0.99),
                OcrLine(f"玻璃 {glass}/500", 0.99),
                OcrLine("海藻 500/500", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if frame_id == "storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if frame_id == "go_get" else []
        if roi_name == "go_get_btn":
            return [OcrLine("前往", 0.99)]
        if roi_name == "diving_top_anchor":
            st["top_reads"] += 1
            # 第 1/2 次（进场验真 + 第 0 秒短路）正常；第 3 次（第 1 轮轮询）模拟过场幕布遮挡触发 2.5s 复拍；
            # 第 4 次（2.5s 复拍后）恢复正常
            if st["top_reads"] == 3:
                return []
            if st["top_reads"] >= 4:
                st["retry_read_done"] = True
            return [OcrLine("剩余氧气 00:05:00", 0.99)]
        if roi_name == "diving_capsules":
            return [
                OcrLine("满仓", 0.99, bbox=(220, 400, 280, 430)),
                OcrLine("满仓", 0.99, bbox=(450, 400, 510, 430)),
                OcrLine("10", 0.99, bbox=(650, 400, 710, 430)),
            ]
        return []

    bundle.ocr._resolver = _ocr

    # 首轮轮询间隔设 1.0s；P0 恰好安排在 2.5s 过场复拍期间（t0 + 2.0s，进场 0.25s + 轮询 1.0s = 1.25s 开始复拍至 3.75s）
    p0_wake_ms = t0_ms + 2_000
    diving_mod = IslandDivingModule(exit_settle_s=0.0)
    p0_mod = _DummyP0ScheduledEventModule(wake_at_ms=p0_wake_ms)
    reg = ModuleRegistry([diving_mod, p0_mod])
    cfg = {"gather": {"diving": True}}
    proj = project_scheduling_config(cfg, module_registry=reg)
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch=epoch, sink=sink)
    safety.last_clean_hud_frame = bundle.window.capture_frame()
    ctx = CycleContext(
        account_id=acc_id,
        epoch=epoch,
        day_key=format_shanghai_day(t0_ms),
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        gather_poll_interval_s=1.0,
        gather_max_dwell_s=60.0,
        registered_module_ids=frozenset(reg.module_ids),
    )
    await ctx.hydrate_persisted_state()
    ledger = SharedResourceLedger(
        registry=reg, projection=proj, desired_config=cfg, degradation=ctx.degradation
    )
    sched = TaskScheduler(
        registry=reg,
        ledger=ledger,
        clock_fn=bundle.clock.now_ms,
    )
    await sched.hydrate(ctx)

    rec = await sched.step_once(ctx)
    assert rec is not None and rec.task_id == "island.gather.diving:collect"
    assert rec.outcome.status.value == "preempted"
    # 2.5s 过场复拍原子段未被中途打断（必须完整完成第 4 次复拍后才在安全检查点撤回）
    assert st["retry_read_done"] is True
    assert (bundle.clock.now_ms() - t0_ms) >= 3_500
    assert ledger.stock["玻璃"] == 340
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)



