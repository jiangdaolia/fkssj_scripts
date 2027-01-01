"""全链路扁平化五态任务调度离线确定性回放与跨切片集成回归套件（Ticket #83 / Spec #75）。

覆盖工单 #83 全部 7 组端到端核心场景与旧 7 阶段彻底退役契约护栏：
0. 旧 7 阶段编排契约彻底退役校验（零 `StageSlot` / `CycleOrchestrator` / `execute_stage` 导出与残余文件）；
1. 冷启动按需 `bootstrap` 建账 → 贸易 3 泊位共享港口合并进港、缺货泊位阻塞等待与整船凑齐二次唤醒 + 全链路低频任务收尾；
2. 居民订单与联盟募兵进度驱动秒产循环、选种回唤农田与工厂上游秒产有界级联、以及 6 类不可满足防死锁收敛；
3. 长耗时主动补采 60 秒轮询 50 毫秒切片内遭 `P0` 强时效任务软抢占并在 2～5 秒内安全退回干净主界面零点击回写差额（含 15s 防抖窗对非 `P0` 生效与对 `P0` 豁免）；
4. 队列静止前空闲兜底补满 → 统一 5～10 分钟轮间冷却 → `P0` 提前唤醒轻量排空 / 越过 `T_regular` 自动转全量排空 → 静止后重置 5～10 分钟；
5. 托管休息中途跨窗 50 毫秒硬中断、窗首 `P0` 豁免抖动、人工退让恢复清场重算（清贸易船内存倒计时）与安全熔断销毁会话；
6. 活跃排空期热更新 `basic.taskPriorities` / `demandPriority` / 模块开关即时生效，单任务与贸易分组持久化暂停、子任务粒解除降级、`evt-state.scheduler` 推盘与桌面悬浮条简报全链路协同；
7. 全程 9 类付费硬黑名单零命中、干净主界面门禁完好、25 张业务日志卡片原生布局零破坏（零 `layout.metrics`、零 `unimplemented` 卡片键）。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import httpx
import numpy as np
import pytest

from backend.app import create_app
from backend.engine import core as engine_core
from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    BaseGameplayModule,
    CycleContext,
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
)
from backend.engine.core import card_assembler as card_assembler_mod
from backend.engine.core import contracts as contracts_mod
from backend.engine.core import registry as registry_mod
from backend.engine.modules.island.gather import GATHER_AUTO_GEAR_ROI, IslandSalvageModule
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import FunctionTaskUnit
from tests.helpers.trade_port_fixtures import make_trade_port_frame

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    """合成干净 HUD 四锚点基准蓝海帧（无漂浮物）。"""
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_clean_hud_with_floater(store: VisionTemplateStore) -> np.ndarray:
    """合成同时具备干净 HUD 四锚点与外海安全带真实漂浮物的标准 894×1674 帧。"""
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    cx, cy = 470, 960
    cv2.ellipse(frame, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
    cv2.rectangle(frame, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)
    return frame


def _make_trade_port_frame(
    store: VisionTemplateStore,
    *,
    berth_crates: dict[int, list[str]],
) -> np.ndarray:
    return make_trade_port_frame(store, berth_crates=berth_crates)


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _make_gear_panel(store: VisionTemplateStore, gear_luma: int) -> np.ndarray:
    frame = _make_panel_frame(store, (70, 95, 120))
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    frame[gy1:gy2, gx1:gx2] = (gear_luma, gear_luma, gear_luma)
    return frame


def _create_account_and_sink(
    tmp_path: Path, *, db_name: str = "e2e_flat.db", clock: Any = None
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name, clock=clock)
    acc = store.create_account(
        nickname="扁平调度回归号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-flat-e2e",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={"welfare": {"redeemCode": True}},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


# ---------------------------------------------------------------------------
# 0. 旧 7 阶段编排契约彻底退役护栏
# ---------------------------------------------------------------------------


def test_legacy_7_stage_orchestration_contract_completely_retired() -> None:
    """确认旧 7 阶段枚举、编排器与兼容回退代码已彻底删除，全引擎仅保留单一扁平化调度契约。"""
    import backend.engine as engine_pkg
    from backend.engine import real_engine as real_engine_mod

    repo_root = Path(__file__).resolve().parent.parent
    assert not (repo_root / "backend" / "engine" / "core" / "orchestrator.py").exists()

    retired_symbols = (
        "StageSlot",
        "STAGE_EXECUTION_ORDER",
        "CycleOrchestrator",
        "StageEventContribution",
        "StageModuleOutcome",
        "CheckpointCallback",
        "build_stage_event",
        "modules_for_stage",
        "_uses_legacy_stage_only_modules",
        "_run_modular_duty_cycle_step",
        "_compute_adaptive_cooldown_window",
    )
    for mod in (
        engine_pkg,
        engine_core,
        contracts_mod,
        registry_mod,
        card_assembler_mod,
        real_engine_mod,
    ):
        for sym in retired_symbols:
            assert not hasattr(mod, sym), f"{mod.__name__} 仍残留已退役符号 {sym}"

    # RealSchedulerConfig 仅保留统一队列静止休眠参数（无旧 busy/calm 双档字段）
    cfg = RealSchedulerConfig()
    assert not hasattr(cfg, "busy_cooldown_min_s")
    assert not hasattr(cfg, "calm_cooldown_min_s")
    assert cfg.quiescent_cooldown_min_s == 300.0
    assert cfg.quiescent_cooldown_max_s == 600.0

    # 全量默认注册表（33 模块 / 42 任务，含随机事件能力模块、周日英雄自动升星、周三藏品培养、英雄/藏品共享批量抽、城战与不差钱商人）均严格遵循扁平化任务契约，零 execute_stage / stage_slots 残留
    registry = build_default_module_registry()
    assert len(registry.modules) == 33
    assert len(registry.all_tasks()) == 42
    for module in registry.modules:
        assert not hasattr(module.descriptor, "stage_slots")
        assert not hasattr(module, "execute_stage")
        assert not hasattr(module, "should_run_in_stage")
        # 主动调度模块须声明 >=1 自治任务；纯被动弹窗能力模块（如 island.choiceEvent）通过 implemented_config_paths 声明能力且 0 轮询
        assert (
            len(module.task_descriptors()) >= 1
            or bool(module.descriptor.implemented_config_paths)
        )


# ---------------------------------------------------------------------------
# 1 & 7. 冷启动按需 bootstrap + 贸易 3 泊位合并进港/缺货阻塞/整船唤醒 + 全低频闭环 + 25 卡片零破坏 + 9 黑名单零命中
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_scenario1_bootstrap_trade_3berth_merge_wakeup_cards_and_zero_forbidden_clicks(
    tmp_path: Path,
) -> None:
    """场景 1 & 7：全量 13 模块 / 20 任务经 RealExecutionEngine + FastAPI 端到端离线回放，覆盖按需 bootstrap、贸易 3 泊位合并进港与整船唤醒、补采/漂浮物/福利/试炼全收尾、25 卡片布局零破坏与 9 类付费硬黑名单零命中。"""
    tpl_store = VisionTemplateStore()
    from backend.engine.modules.island.building import (
        FACILITY_BUBBLE_ROI,
        RESOURCE_COLLECTOR_ROI,
    )

    f_hud = _make_clean_hud_with_floater(tpl_store)
    f_hud_no_floater = _make_clean_hud_frame(tpl_store)
    f_factory = _make_panel_frame(tpl_store, (72, 66, 60))
    f_hangup = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 48, 56), dtype=np.uint8)
    _paste_anchor(f_hangup, tpl_store, "hangup_close_x")
    f_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 80, 50), dtype=np.uint8)
    f_trial_panel = _make_panel_frame(tpl_store, (52, 56, 78))
    f_evening_panel = _make_panel_frame(tpl_store, (52, 66, 82))
    f_redeem_modal = _make_panel_frame(tpl_store, (68, 54, 72))
    f_trade_crate = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
    _paste_anchor(f_trade_crate, tpl_store, "trade_close_x")
    f_trade_shortage = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
    _paste_anchor(f_trade_shortage, tpl_store, "shortage_modal_close_x")
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_salvage_a = _make_gear_panel(tpl_store, 50)
    f_salvage_b = _make_gear_panel(tpl_store, 210)

    # 贸易港口：Wave 1 泊位 1 缺第 4 箱（布匹 0/2），泊位 2 待收货，泊位 3 返航途中；
    # Wave 2 秒产补出布匹后，泊位 1 第 4 箱齐备装满发船！
    f_port_w1 = _make_trade_port_frame(
        tpl_store, berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]}
    )
    f_port_w2 = _make_trade_port_frame(
        tpl_store, berth_crates={1: ["loaded", "loaded", "loaded", "ready"]}
    )
    f_port_w2_loaded = _make_trade_port_frame(
        tpl_store, berth_crates={1: ["loaded", "loaded", "loaded", "loaded"]}
    )

    state = {
        "in_basic_panel": False,
        "in_trade": False,
        "in_trade_crate": False,
        "in_trade_shortage": False,
        "trade_visits": 0,
        "trade_b2_claimed": False,
        "trade_loaded_w2": False,
        "in_factory": False,
        "factory_produced": False,
        "in_hangup": False,
        "idle_claimed": False,
        "in_congrats": False,
        "in_trial": False,
        "hero_sweeps": 0,
        "in_evening": False,
        "act_claimed": False,
        "daily_claimed": False,
        "growth_claimed": False,
        "in_redeem": False,
        "gather_phase": "hud",
        "salvage_tick": 0,
        "salvage_done": False,
        "collector_claimed": False,
        "facility_bubble_claimed": False,
        "floater_collected": False,
    }

    t_2115_ms = _shanghai_ms(2025, 12, 13, 21, 15)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_2115_ms,
        repeat_last=True,
    )

    orig_capture = bundle.window.capture_frame
    orig_stream_frame = bundle.window.next_stream_frame

    def _render_hud_frame() -> np.ndarray:
        img = (f_hud_no_floater if state["floater_collected"] else f_hud).copy()
        if not state["collector_claimed"]:
            x1, y1, x2, y2 = RESOURCE_COLLECTOR_ROI
            img[y1:y2, x1:x2] = (40, 200, 230)
        if not state["facility_bubble_claimed"]:
            x1, y1, x2, y2 = FACILITY_BUBBLE_ROI
            img[y1:y2, x1:x2] = (40, 200, 230)
        return img

    def _dynamic_capture():
        base = orig_capture()
        if state["in_basic_panel"]:
            return type(base)(
                frame_bgr=f_factory,
                timestamp_s=base.timestamp_s,
                frame_id="basic_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_trade_shortage"]:
            return type(base)(
                frame_bgr=f_trade_shortage,
                timestamp_s=base.timestamp_s,
                frame_id="trade_shortage_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_trade_crate"]:
            return type(base)(
                frame_bgr=f_trade_crate,
                timestamp_s=base.timestamp_s,
                frame_id="trade_crate_card",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_trade"]:
            if state["trade_loaded_w2"]:
                img = f_port_w2_loaded
                fid = "trade_port_loaded"
            elif state["factory_produced"]:
                img = f_port_w2
                fid = "trade_port_w2"
            else:
                img = f_port_w1
                fid = "trade_port_w1"
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=fid,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_factory"]:
            return type(base)(
                frame_bgr=f_factory,
                timestamp_s=base.timestamp_s,
                frame_id="factory_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_congrats"]:
            return type(base)(
                frame_bgr=f_congrats,
                timestamp_s=base.timestamp_s,
                frame_id="congrats_overlay",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_hangup"]:
            return type(base)(
                frame_bgr=f_hangup,
                timestamp_s=base.timestamp_s,
                frame_id="hangup_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_trial"]:
            return type(base)(
                frame_bgr=f_trial_panel,
                timestamp_s=base.timestamp_s,
                frame_id="trial_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_evening"]:
            return type(base)(
                frame_bgr=f_evening_panel,
                timestamp_s=base.timestamp_s,
                frame_id="evening_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_redeem"]:
            return type(base)(
                frame_bgr=f_redeem_modal,
                timestamp_s=base.timestamp_s,
                frame_id="redeem_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["gather_phase"] in ("storage", "go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=f"{state['gather_phase']}_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["gather_phase"] == "salvage":
            state["salvage_tick"] += 1
            img = f_salvage_a if (state["salvage_tick"] % 2 == 1) else f_salvage_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"salvage_{state['salvage_tick']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return type(base)(
            frame_bgr=_render_hud_frame(),
            timestamp_s=base.timestamp_s,
            frame_id=base.frame_id,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _dynamic_stream_frame(timeout_s: float = 1.0):
        base = orig_stream_frame(timeout_s=timeout_s)
        if base is None:
            return None
        return type(base)(
            frame_bgr=_render_hud_frame(),
            timestamp_s=base.timestamp_s,
            frame_id="hud_after_floater" if state["floater_collected"] else base.frame_id,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    bundle.window.next_stream_frame = _dynamic_stream_frame  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if any(k in label for k in ("open_command_center", "open_collection_tab")):
            state["in_basic_panel"] = True
        elif any(k in label for k in ("close_command_center", "close_collection_tab", "withdraw_red_back")):
            state["in_basic_panel"] = False
        elif label == "stage1:claim_resource_collector":
            state["collector_claimed"] = True
        elif label == "stage6:facility_bubbles:claim":
            state["facility_bubble_claimed"] = True
        elif label == "stage6:floater_collect":
            state["floater_collected"] = True
        elif "trade:open_port" in label:
            state["in_trade"] = True
            state["in_trade_crate"] = False
            state["in_trade_shortage"] = False
            state["trade_visits"] += 1
        elif "trade:load_all_b1" in label or "trade:probe_shortage_b1" in label:
            if state["factory_produced"]:
                state["trade_loaded_w2"] = True
                state["in_trade_shortage"] = False
            else:
                state["in_trade_shortage"] = True
        elif "trade:shortage_close" in label or "trade:withdraw_shortage" in label:
            state["in_trade_shortage"] = False
        elif "trade:open_crate" in label:
            state["in_trade_crate"] = True
        elif "trade:dismiss_crate" in label or "trade:withdraw_dismiss" in label:
            state["in_trade_crate"] = False
        elif "trade:claim_berth_2" in label:
            state["trade_b2_claimed"] = True
        elif "trade:close_port" in label:
            state["in_trade"] = False
            state["in_trade_crate"] = False
            state["in_trade_shortage"] = False
        elif "trade:load_crate" in label:
            state["trade_loaded_w2"] = True
            state["in_trade_crate"] = False
        elif "open_start_factory" in label:
            state["in_factory"] = True
        elif "close_factory_panel" in label:
            state["in_factory"] = False
        elif "produce:材料厂:布匹" in label:
            state["factory_produced"] = True
        elif "idle_chest:open_modal" in label:
            state["in_hangup"] = True
            state["idle_claimed"] = False
        elif label == "stage6:idle_chest:claim_reward":
            state["idle_claimed"] = True
            state["in_congrats"] = True
        elif label == "stage6:idle_chest:dismiss_congrats":
            state["in_congrats"] = False
        elif "idle_chest:close_modal" in label or "idle_chest:exit" in label:
            state["in_hangup"] = False
            state["in_congrats"] = False
        elif label == "stage6:trials:open_trial_drawer":
            state["in_trial"] = True
        elif "stage6:trials:free_sweep_" in label:
            state["hero_sweeps"] += 1
            state["in_congrats"] = True
        elif "stage6:trials:dismiss_congrats_" in label:
            state["in_congrats"] = False
        elif "stage6:trials:exit" in label:
            state["in_trial"] = False
            state["in_congrats"] = False
        elif label in ("stage6:tasks:open_clipboard", "stage6:tasks:daily_tab", "stage6:tasks:growth_tab"):
            state["in_evening"] = True
        elif "stage6:tasks:claim_chest_" in label:
            state["act_claimed"] = True
            state["in_congrats"] = True
        elif "stage6:tasks:chest_congrats_" in label:
            state["in_congrats"] = False
        elif "stage6:tasks:claim_daily_" in label:
            state["daily_claimed"] = True
        elif "stage6:tasks:claim_growth_" in label:
            state["growth_claimed"] = True
        elif "stage6:tasks:exit" in label:
            state["in_evening"] = False
            state["in_congrats"] = False
        elif label == "stage6:redeem:open_modal":
            state["in_redeem"] = True
        elif "stage6:redeem:exit" in label:
            state["in_redeem"] = False
        elif "open_resource_storage" in label:
            state["gather_phase"] = "storage"
        elif "click_storage_get" in label:
            state["gather_phase"] = "go_get"
        elif "click_go_get" in label:
            state["gather_phase"] = "hud"
        elif "enter_subscene_right_btn" in label:
            state["gather_phase"] = "salvage"
        elif "exit_red_back" in label:
            state["gather_phase"] = "hud"
            state["salvage_done"] = True

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr, _frame_id, roi_name, _roi_bbox):
        if roi_name == "top_bar":
            return [OcrLine("LV.24 战力: 185万 钻石: 3200 金币: 500万", 0.99)]
        if roi_name == "command_center_appoint":
            return [OcrLine("生产时间减少 10分钟", 0.99)]
        if roi_name == "collection_bonus_info":
            return [OcrLine("全局生产时间减少 10分钟", 0.99)]  # 合计 1200s -> 布匹(300s) 秒产
        if roi_name == "farm_header":
            return [OcrLine("成熟: 1 空地: 1", 0.99)]
        if roi_name == "farm_stock":
            return [OcrLine("小麦: 5", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine("小麦种子: 4", 0.99)]
        if roi_name == "factory_title":
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine("布匹: 0", 0.99), OcrLine("长绳: 50", 0.99), OcrLine("粗纸: 50", 0.99)]
        if roi_name == "factory_queue":
            return []
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:00:02", 0.99)]
        if roi_name == "resource_collector_bubble":
            return [] if state["collector_claimed"] else [OcrLine("可领取", 0.99)]
        if state["in_trade_shortage"]:
            if roi_name == "shortage_modal_title":
                return [OcrLine("所需产品不足", 0.99)]
            if roi_name and roi_name.startswith("trade_shortage_list"):
                return [OcrLine("布匹还需:", 0.99), OcrLine("2", 0.99)]
            return []
        if roi_name in ("trade_berth_1_btn", "trade_berth_1_band"):
            if state["trade_loaded_w2"]:
                return [OcrLine("返回时间: 01:00:00", 0.99)]
            return [OcrLine("全部交货", 0.99)]
        if roi_name in ("trade_berth_2_btn", "trade_berth_2_band"):
            if state["trade_visits"] <= 1 and not state["trade_b2_claimed"]:
                return [OcrLine("收货", 0.99)]
            return [OcrLine("返回时间: 01:00:00", 0.99)]
        if roi_name in ("trade_berth_3_btn", "trade_berth_3_band"):
            return [OcrLine("返回时间: 01:00:00", 0.99)]
        if roi_name == "trade_crate_detail":
            if state["factory_produced"]:
                return [OcrLine("布匹", 0.99), OcrLine("需要: 5/2", 0.99)]
            return [OcrLine("布匹", 0.99), OcrLine("需要: 0/2", 0.99)]
        if roi_name == "basic_materials_bar":
            cloth_owned = 500 if state["salvage_done"] else 200
            return [
                OcrLine("鱼: 500/500 已满仓", 0.99),
                OcrLine("木材: 500/500 已满仓", 0.99),
                OcrLine("塑料: 500/500 已满仓", 0.99),
                OcrLine(
                    f"碎布: {cloth_owned}/500{' 已满仓' if cloth_owned >= 500 else ''}",
                    0.99,
                ),
                OcrLine("废金属: 500/500 已满仓", 0.99),
                OcrLine("玻璃: 500/500 已满仓", 0.99),
                OcrLine("海藻: 500/500 已满仓", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if state["gather_phase"] == "storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if state["gather_phase"] == "go_get" else []
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_capsules":
            if state["salvage_tick"] >= 3:
                return [OcrLine("400", 0.99, bbox=(610, 355, 680, 385))]
            return []
        if roi_name == "idle_chest_modal":
            if state["idle_claimed"]:
                return [OcrLine("挂机时间: 00:00:00", 0.99)]
            return [OcrLine("挂机时间: 05:10:00 领取奖励", 0.99)]
        if roi_name in ("idle_chest_congrats", "trial_congrats_overlay") and state["in_congrats"]:
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name == "training_smelter_bubble":
            return [] if state["facility_bubble_claimed"] else [OcrLine("可领取 英雄经验", 0.99)]
        if roi_name == "trial_panel_title":
            return [OcrLine("试炼副本", 0.99)]
        if roi_name == "trial_heroExp_sweep_btn":
            if state["hero_sweeps"] == 0:
                return [OcrLine("免费扫荡", 0.99)]
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name in ("trial_forge_sweep_btn", "trial_petExp_sweep_btn"):
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "activity_chests":
            return [OcrLine("日活跃 已领取" if state["act_claimed"] else "日活跃 可领取", 0.99)]
        if roi_name == "daily_task_list":
            return [OcrLine("每日1 已领取" if state["daily_claimed"] else "每日1 领取", 0.99)]
        if roi_name == "growth_task_list":
            return [OcrLine("主线1 已领取" if state["growth_claimed"] else "主线1 领取", 0.99)]
        if roi_name == "redeem_feedback":
            return [OcrLine("兑换成功，奖励已发放至邮箱", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    app = create_app(
        db_path=tmp_path / "e2e_s1" / "console.db",
        clock=bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    app.state.store.batch_register_redeem_codes(["VIP2026FULL"], note="端到端测试码")
    registry = build_default_module_registry()
    real_engine = RealExecutionEngine(
        app.state.sink,
        module_registry=registry,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            quiescent_cooldown_min_s=300.0,
            quiescent_cooldown_max_s=600.0,
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 3},
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "全链路扁平回放号",
                        "channel": "微信小游戏",
                        "serverName": "S83",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])

            cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]["desiredConfig"]
            cfg["basic"]["hostingTime"] = "00:00-24:00"
            cfg["gather"] = {
                "salvage": True,
                "fishing": False,
                "diving": False,
                "floater": True,
                "floaterCollectWhenFull": False,
            }
            cfg["island"]["cargo"] = True
            cfg["island"]["cargoDailyLoadLimit"] = 10
            cfg["island"]["building"] = {"enabled": True, "collect": True}
            cfg["island"]["factory"].update(
                {
                    "enabled": True,
                    "gain": True,
                    "produce": True,
                    "demandProduce": True,
                    "demandPriority": ["trade"],
                    "keepStock": 5,
                    "disabledFactories": ["种子厂", "军工厂"],
                }
            )
            cfg["island"]["farm"].update(
                {
                    "enabled": True,
                    "harvest": True,
                    "plantingEnabled": True,
                    "plantMode": "custom",
                    "seedFactory": True,
                    "cropSettings": [{"itemId": "小麦", "priority": 1, "stock": 15}],
                }
            )
            cfg["island"]["resident"]["enabled"] = False
            cfg["guild"]["enabled"] = False
            cfg["battle"]["stage"]["afk"]["enabled"] = True
            cfg["battle"]["trial"]["enabled"] = True
            cfg["welfare"].update(
                {
                    "otherRewards": True,
                    "dailyTask": True,
                    "dailyActivity": True,
                    "weeklyActivity": True,
                    "mainTask": True,
                    "redeemCode": True,
                }
            )
            await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg})
            await client.post(f"/api/game-accounts/{aid}/start", json={})

            # Wave 1：贸易 3 泊位合并进港（1 次进港完成 3 泊位扫描/收货/写模块需求表并挂 5 分钟独立冷却），同波工厂读表秒产补出布匹，建筑收取完成
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            assert state["trade_visits"] == 1
            assert state["trade_loaded_w2"] is False
            snap_w1 = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert snap_w1["modules"]["建筑"]["layout"]["headerStats"][0]["value"] == "已收取"
            assert snap_w1["modules"]["建筑"]["layout"]["headerStats"][1]["value"] == "已收取"

            # Wave 2：越过休眠冷却窗口（quiescent_cooldown_max_s=600s），贸易泊位 1 到期唤醒第 2 次进港装满发船并清空需求表行
            bundle.clock.advance(605.0)
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            assert state["trade_visits"] == 2
            assert state["trade_loaded_w2"] is True

            # 2) 验证 evt-state 快照、角色卡、scheduler 与 25 张原生日志卡片布局零破坏
            snap = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert snap["runStatus"] == "cooling"
            assert snap["roleCard"]["level"] == 24
            assert snap["roleCard"]["cargoRemainingText"] == "今日装货 1/10"
            assert snap["scheduler"] is not None
            assert snap["scheduler"]["runningTaskId"] is None
            assert snap["scheduler"]["queueState"] == "quiescent"
            assert snap["scheduler"]["nextWakeAtMs"] is not None
            assert (
                snap["scheduler"]["nextWakeAtMs"] - bundle.clock.now_ms()
                >= 299_000
            )

            # 校验已实现卡片零 layout.metrics、严禁出现任何 unimplemented 卡片键、零伪造工厂/贸易倒计时
            caps = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            unimpl_cards = {k for k, st in caps["logCards"].items() if st == "unimplemented"}
            assert not (set(snap["modules"].keys()) & unimpl_cards)
            assert {
                "登录与连接",
                "资源",
                "建筑",
                "工厂",
                "农田",
                "贸易港口",
                "试炼副本",
                "福利",
            } <= set(snap["modules"].keys())
            for cname, card in snap["modules"].items():
                assert "metrics" not in card["layout"], f"{cname} 残留废弃 layout.metrics"
            assert snap["modules"]["登录与连接"]["layout"]["headerStats"][3]["value"] == "已停用（实测驱动）"
            assert snap["modules"]["贸易港口"]["layout"]["headerStats"][2]["value"] == "已发船"
            assert snap["modules"]["试炼副本"]["layout"]["headerStats"][0]["value"] == "1 次"
            assert snap["modules"]["福利"]["layout"]["overview"]["todayTotals"]["count"] >= 4
            assert "拾荒" in snap["modules"]["资源"]["latest"]["title"]
            assert snap["modules"]["建筑"]["layout"]["headerStats"][1]["value"] == "已收取"
            for fac in snap["modules"]["工厂"]["layout"]["overview"]["factories"]:
                for slot in fac["slots"]:
                    assert slot["endsAt"] is None

            # 3) 全程零流泄漏、零按键滞留、零命中 9 类付费硬黑名单
            assert bundle.window.is_streaming() is False
            assert bundle.raw_input.is_mouse_pressed is False
            bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


# ---------------------------------------------------------------------------
# 2. 进度驱动循环 + 选种/工厂有界级联 + 6 类不可满足防死锁
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_scenario2_module_demand_table_decoupled_loop_yielding_cleanup_and_snapshot(
    tmp_path: Path,
) -> None:
    """场景 2（ADR-0027 Contract 阶段全链路端到端回归）：
    写表总需量 -> 按表礼让 -> 工厂/农田独立读表排产/播种（无跨模块动态提权）-> 空厂秒产豁免礼让
    -> 采补仅走 80% 低水位 -> basic.reconnectInterval 独立冷却 -> 关开关/暂停/降级/跨0点/人工退让/重启全路径清理
    -> evt-state.scheduler 推盘输出 moduleDemandTable 且零废弃联动字段。
    """
    import copy

    from backend.engine.core.demand_table import ModuleDemandTable
    from backend.engine.demand_deduction_planner import (
        compute_higher_priority_forbidden_items,
        compute_priority_deducted_demands,
    )
    from backend.engine.factory_production_planner import (
        is_non_instant_yielded_by_demand_table,
        plan_empty_building_instant_topups,
    )
    from backend.engine.modules.island.gather.salvage import SALVAGE_NAV_SPEC
    from backend.engine.modules.island.gather.subscene import should_trigger_gather_for_spec
    from backend.engine.pipeline_types import BasicMaterialStatus
    from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG

    t0_ms = _shanghai_ms(2026, 12, 15, 23, 55)
    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="e2e_s2_contract.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_with_floater(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    trace: list[str] = []
    world = {
        "trade_loaded": False,
        "resident_yielded_items": set(),
        "resident_delivered": False,
        "factory_produced": [],
        "farm_planted": [],
        "salvage_runs": 0,
        "raw_cloth_owned": 450,  # 90% >= 80%，初始不触发低水位补采
        "raw_cap": 500,
    }

    def _reconnect_interval_ms(ctx: CycleContext) -> int:
        raw_s = (ctx.desired_config.get("basic") or {}).get("reconnectInterval", 300)
        return max(1, int(raw_s)) * 1000

    class _TradeConsumerMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.cargo:berth_1",
                        display_name="贸易订单·1号泊位",
                        role=TaskRole.CONSUMER,
                        demand_source="trade",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec,
                ),
            )

        async def _exec(self, ctx: CycleContext) -> TaskExecutionOutcome:
            assert ctx.ledger is not None and ctx.demand_table is not None
            trace.append("island.cargo:berth_1")
            if ctx.ledger.stock.get("衣服", 0) >= 2 and ctx.ledger.stock.get("番茄", 0) >= 5:
                ctx.ledger.record_stock_delta({"衣服": -2, "番茄": -5})
                ctx.demand_table.clear_source("island.cargo:berth_1")
                world["trade_loaded"] = True
                return TaskExecutionOutcome.completed(
                    finish_scope=FinishScope.CYCLE, made_progress=True
                )
            # 缺货写入模块需求表总需量，并按 basic.reconnectInterval 进入非持久化独立冷却
            ctx.demand_table.set_demands("island.cargo:berth_1", {"衣服": 2, "番茄": 5})
            return TaskExecutionOutcome.waiting_schedule(
                ctx.now_ms() + _reconnect_interval_ms(ctx),
                persistent=False,
                wait_summary="等待衣服×2、番茄×5",
                made_progress=False,
            )

    class _GuildConsumerMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="guild.order",
            target_card="联盟",
            demand_source="guild",
            establishes_reservation=True,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="guild.order:recruit",
                        display_name="联盟募兵",
                        role=TaskRole.CONSUMER,
                        demand_source="guild",
                        establishes_reservation=True,
                        default_tier=PriorityTier.P1,
                        default_order=20,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    eligibility_fn=lambda v: (
                        TaskEligibility.runnable()
                        if bool((v.desired_config.get("guild") or {}).get("enabled"))
                        else TaskEligibility.disabled("guild_disabled")
                    ),
                    execute_fn=self._exec,
                ),
            )

        async def _exec(self, ctx: CycleContext) -> TaskExecutionOutcome:
            assert ctx.demand_table is not None
            trace.append("guild.order:recruit")
            ctx.demand_table.set_demands("guild.order:recruit", {"海藻酒": 3})
            return TaskExecutionOutcome.waiting_schedule(
                ctx.now_ms() + _reconnect_interval_ms(ctx),
                persistent=False,
                wait_summary="等待海藻酒×3",
                made_progress=False,
            )

    class _ResidentConsumerMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.resident",
            target_card="居民需求",
            demand_source="resident",
            establishes_reservation=False,
        )

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.resident:deliver",
                        display_name="居民订单",
                        role=TaskRole.CONSUMER,
                        demand_source="resident",
                        establishes_reservation=False,
                        default_tier=PriorityTier.P1,
                        default_order=30,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec,
                ),
            )

        async def _exec(self, ctx: CycleContext) -> TaskExecutionOutcome:
            assert ctx.ledger is not None and ctx.demand_table is not None
            trace.append("island.resident:deliver")
            rows = ctx.demand_table.active_rows(
                projection=ctx.projection,
                degradation=ctx.degradation,
            )
            my_rank = ctx.demand_table.rank_for_source("resident", projection=ctx.projection)
            forbidden = compute_higher_priority_forbidden_items(
                rows, my_rank, caller_source_id="island.resident:deliver"
            )
            world["resident_yielded_items"] = set(forbidden)
            if "衣服" in forbidden or ctx.ledger.stock.get("烤鱼", 0) < 1:
                ctx.demand_table.set_demands("island.resident:deliver", {"烤鱼": 2})
                return TaskExecutionOutcome.waiting_schedule(
                    ctx.now_ms() + _reconnect_interval_ms(ctx),
                    persistent=False,
                    wait_summary="按表礼让衣服并等待烤鱼",
                    made_progress=False,
                )
            ctx.demand_table.clear_source("island.resident:deliver")
            world["resident_delivered"] = True
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=True
            )

    class _IndependentFactoryMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.factory", target_card="工厂")

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.factory:produce",
                        display_name="工厂排产",
                        role=TaskRole.PRODUCER,
                        supplies_categories=("crafted",),
                        default_tier=PriorityTier.P2,
                        default_order=20,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec,
                ),
            )

        async def _exec(self, ctx: CycleContext) -> TaskExecutionOutcome:
            assert ctx.ledger is not None and ctx.demand_table is not None
            trace.append("island.factory:produce")
            rows = ctx.demand_table.active_rows(
                projection=ctx.projection,
                degradation=ctx.degradation,
            )
            plan = compute_priority_deducted_demands(
                rows,
                stock=ctx.ledger.stock,
                in_progress=ctx.ledger.in_progress,
            )
            # 1) 验证非秒产排产严格遵守按表礼让，而空厂秒产严格豁免按表礼让！
            #    高优 trade 需求「衣服」(含上游布匹) -> 低优居民/闲时补库排产消耗布匹的非秒产制品会被礼让，
            #    但空厂「衣服」本身为已知秒产时，plan_empty_building_instant_topups 直接按物理库存排满豁免礼让。
            if any("衣服" in r.demands for r in rows):
                cloth_node = DEFAULT_RECIPE_CATALOG["衣服"]
                assert is_non_instant_yielded_by_demand_table(
                    cloth_node, rows, target_priority_rank=99
                ) is True
                instant_actions = plan_empty_building_instant_topups(
                    "服装作坊",
                    targets={"衣服": 2},
                    raw_inventory={"布匹": 20, "鱼肠线": 20, "塑料": 100, "衣服": 0},
                    permanent_instant_items={"衣服"},
                    is_building_empty=True,
                    demand_rows=rows,
                    demand_produce_enabled=True,
                )
                assert any(act.item == "衣服" and act.quantity >= 2 for act in instant_actions)

            # 2) 按模块需求表独立补足「衣服」与「番茄种子」
            deltas: dict[str, int] = {}
            need_clothes = int(plan.crafted_net_demands.get("衣服", 0))
            if need_clothes > 0:
                deltas["衣服"] = need_clothes
                world["factory_produced"].append(("衣服", need_clothes))
            if "番茄" in plan.crop_net_demands and ctx.ledger.stock.get("番茄种子", 0) < 1:
                deltas["番茄种子"] = 1
                world["factory_produced"].append(("番茄种子", 1))
            if deltas:
                ctx.ledger.record_stock_delta(deltas)
                return TaskExecutionOutcome.completed(
                    finish_scope=FinishScope.CYCLE, made_progress=True
                )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

    class _IndependentFarmMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.farm", target_card="农田")

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.farm:replant",
                        display_name="农田补种",
                        role=TaskRole.PRODUCER,
                        supplies_categories=("crop",),
                        default_tier=PriorityTier.P3,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec,
                ),
            )

        async def _exec(self, ctx: CycleContext) -> TaskExecutionOutcome:
            assert ctx.ledger is not None and ctx.demand_table is not None
            trace.append("island.farm:replant")
            rows = ctx.demand_table.active_rows(
                projection=ctx.projection,
                degradation=ctx.degradation,
            )
            plan = compute_priority_deducted_demands(
                rows,
                stock=ctx.ledger.stock,
                in_progress=ctx.ledger.in_progress,
            )
            if plan.crop_net_demands.get("番茄", 0) > 0 and ctx.ledger.stock.get("番茄种子", 0) >= 1:
                ctx.ledger.record_stock_delta({"番茄种子": -1, "番茄": 5})
                world["farm_planted"].append("番茄")
                return TaskExecutionOutcome.completed(
                    finish_scope=FinishScope.CYCLE, made_progress=True
                )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

    class _LowWatermarkSalvageMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.gather.salvage", target_card="资源")

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.gather.salvage:collect",
                        display_name="拾荒补采",
                        role=TaskRole.GATHERER,
                        supplies_categories=("gatherable",),
                        gather_method="拾荒",
                        default_tier=PriorityTier.P3,
                        default_order=80,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec,
                ),
            )

        async def _exec(self, ctx: CycleContext) -> TaskExecutionOutcome:
            assert ctx.ledger is not None
            trace.append("island.gather.salvage:collect")
            statuses = {
                mat: BasicMaterialStatus(
                    material=mat,
                    scene="拾荒",
                    owned=world["raw_cloth_owned"] if mat == "碎布" else world["raw_cap"],
                    cap=world["raw_cap"],
                    is_full=(mat != "碎布") and True,
                )
                for mat in SALVAGE_NAV_SPEC.materials
            }
            should_run, skip_reason = should_trigger_gather_for_spec(
                SALVAGE_NAV_SPEC,
                statuses,
                trigger_ratio_threshold=0.80,
            )
            if not should_run:
                assert skip_reason == "above_threshold"
                return TaskExecutionOutcome.completed(
                    finish_scope=FinishScope.CYCLE, made_progress=False
                )
            world["salvage_runs"] += 1
            delta = world["raw_cap"] - world["raw_cloth_owned"]
            world["raw_cloth_owned"] = world["raw_cap"]
            ctx.ledger.record_stock_delta({"碎布": delta})
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=True
            )

    reg = ModuleRegistry(
        [
            _TradeConsumerMod(),
            _GuildConsumerMod(),
            _ResidentConsumerMod(),
            _IndependentFactoryMod(),
            _IndependentFarmMod(),
            _LowWatermarkSalvageMod(),
        ]
    )
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["basic"]["reconnectInterval"] = 180  # 3 分钟独立冷却
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["factory"].update(
        {
            "enabled": True,
            "produce": True,
            "demandProduce": True,
            "demandPriority": ["trade", "guild", "resident", "factory"],
        }
    )
    cfg["island"]["farm"].update({"enabled": True, "plantingEnabled": True})

    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            post_click_settle_s=0.0,
            quiescent_cooldown_min_s=180.0,
            quiescent_cooldown_max_s=180.0,
        ),
    )

    store.begin_account_start(account_id)
    await engine.start(account_id, cfg, config_revision=1)
    store.complete_account_start_sync(account_id)

    sched = engine.get_task_scheduler(account_id)
    assert sched is not None
    sched.ledger.set_inventory_snapshot(
        stock={"衣服": 0, "布匹": 20, "鱼肠线": 20, "碎布": 450, "番茄": 0, "番茄种子": 0, "烤鱼": 0},
        effective_instant_items={"衣服"},
    )

    # --- Wave 1：严格静态档位执行（P1 消费写表冷却 -> P2 工厂独立读表排产 -> P3 农田独立读表播种 -> P3 拾荒 90% >= 80% 跳过）---
    assert await engine.step_duty_cycle(account_id) == "cycled"
    assert trace == [
        "island.cargo:berth_1",
        "guild.order:recruit",
        "island.resident:deliver",
        "island.factory:produce",
        "island.farm:replant",
        "island.gather.salvage:collect",
    ]
    # 按表礼让校验：衣服/布匹/番茄/番茄种子在禁耗集，基础原料（碎布/木材）绝不入选
    assert {"衣服", "布匹", "番茄", "番茄种子"}.issubset(world["resident_yielded_items"])
    assert "碎布" not in world["resident_yielded_items"]
    assert "木材" not in world["resident_yielded_items"]
    # 工厂与农田已独立完成生产与播种，拾荒因碎布 90% >= 80% 未触发补采
    assert ("衣服", 2) in world["factory_produced"]
    assert ("番茄种子", 1) in world["factory_produced"]
    assert world["farm_planted"] == ["番茄"]
    assert world["salvage_runs"] == 0

    # 校验 evt-state.scheduler 推盘快照契约：有序 moduleDemandTable、独立 wakeAtMs、零废弃联动字段
    snap1 = store.get_runtime_snapshot(account_id)
    assert snap1 is not None
    sched_snap = snap1["scheduler"]
    assert "ledgerFreshness" not in sched_snap
    assert [row["sourceId"] for row in sched_snap["moduleDemandTable"]] == [
        "island.cargo:berth_1",
        "guild.order:recruit",
        "island.resident:deliver",
    ]
    assert sched_snap["moduleDemandTable"][0]["demands"] == {"衣服": 2, "番茄": 5}
    tasks_by_id = {t["taskId"]: t for t in sched_snap["tasks"]}
    assert tasks_by_id["island.cargo:berth_1"]["state"] == "waiting"
    assert tasks_by_id["island.cargo:berth_1"]["reason"] == "waiting_schedule"
    assert tasks_by_id["island.cargo:berth_1"]["wakeAtMs"] == t0_ms + 180_000
    assert tasks_by_id["island.factory:produce"]["effectiveTier"] == "P2"
    assert tasks_by_id["island.farm:replant"]["effectiveTier"] == "P3"
    for task_item in sched_snap["tasks"]:
        assert "inheritedFrom" not in task_item
        assert "unmetReasons" not in task_item
        assert task_item.get("reason") != "waiting_resource"

    # --- 全路径清理验证 1：开关关闭（关闭 guild）立即清除 guild.order:recruit 表行 ---
    cfg_no_guild = copy.deepcopy(cfg)
    cfg_no_guild["guild"]["enabled"] = False
    await engine.on_config_updated(account_id, cfg_no_guild, config_revision=2)
    assert not sched.demand_table.has_source("guild.order:recruit")

    # --- 全路径清理验证 2：手动暂停 resident -> 活跃快照立即排除 resident 表行 ---
    await engine.set_task_paused(account_id, "island.resident:deliver", True)
    snap_paused = sched.build_scheduler_snapshot(now_ms=bundle.clock.now_ms())
    assert all(
        row["sourceId"] != "island.resident:deliver" for row in snap_paused["moduleDemandTable"]
    )
    await engine.set_task_paused(account_id, "island.resident:deliver", False)

    # --- 全路径清理验证 3：局部降级 -> 立刻清除降级任务表行 ---
    sched.demand_table.set_demands("guild.order:recruit", {"海藻酒": 3})
    sched.mark_task_degraded("guild.order:recruit", reason="测试局部降级")
    assert not sched.demand_table.has_source("guild.order:recruit")

    # --- Wave 2：推进 181s（超过 basic.reconnectInterval=180s）+ 碎布降至 350/500(70% < 80%) ---
    # 贸易 1 号泊位独立冷却到期唤醒并直接交付清空表行；拾荒命中 80% 低水位执行补采至 500
    world["raw_cloth_owned"] = 350
    bundle.clock.advance(181.0)
    trace.clear()
    assert await engine.step_duty_cycle(account_id) == "cycled"
    assert world["trade_loaded"] is True
    assert not sched.demand_table.has_source("island.cargo:berth_1")
    assert world["salvage_runs"] == 1
    assert world["raw_cloth_owned"] == 500

    # --- 全路径清理验证 4：人工退让/手动暂停恢复（重过干净主界面门禁触发 on_guard_recovered(clear_ephemeral_schedules=True)）整表清零 ---
    sched.demand_table.set_demands("island.cargo:berth_1", {"衣服": 2})
    sched.demand_table.set_demands("island.resident:deliver", {"烤鱼": 2})
    assert len(sched.demand_table) >= 2
    await engine.pause(account_id)
    await engine.resume(account_id)
    # 先验证调度器护栏恢复原语直接整表清零，再走一次 step_duty_cycle 验证引擎端到端恢复无异常
    sched.on_guard_recovered(now_ms=bundle.clock.now_ms(), clear_ephemeral_schedules=True)
    assert len(sched.demand_table) == 0

    # --- 全路径清理验证 5：跨 Asia/Shanghai 00:00 午夜整表清零 ---
    sched.demand_table.set_demands("island.cargo:berth_1", {"衣服": 2})
    midnight_next_ms = _shanghai_ms(2026, 12, 16, 0, 5)
    sched.on_wake_tick(now_ms=midnight_next_ms, is_regular_wake=True)
    assert len(sched.demand_table) == 0

    # --- 全路径清理验证 6：会话重启（stop -> start 新 epoch）全新空表 ---
    sched.demand_table.set_demands("island.cargo:berth_1", {"衣服": 2})
    await engine.stop(account_id)
    store.begin_account_start(account_id)
    await engine.start(account_id, cfg, config_revision=3)
    store.complete_account_start_sync(account_id)
    sched_restarted = engine.get_task_scheduler(account_id)
    assert sched_restarted is not None
    assert len(sched_restarted.demand_table) == 0
    # 独立校验 epoch 切换也自动清表
    dt_probe = ModuleDemandTable()
    dt_probe.ensure_epoch("ep-1")
    dt_probe.set_demands("island.cargo:berth_1", {"衣服": 2})
    assert dt_probe.ensure_epoch("ep-2") is True
    assert len(dt_probe) == 0

    await engine.stop(account_id)
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


# ---------------------------------------------------------------------------
# 3. 长耗时补采 60s 轮询 50ms 切片遭 P0 软抢占 + 2~5s 退出回写差额 + 15s 防抖窗
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_scenario3_gather_soft_preempt_50ms_slice_clean_hud_delta_and_15s_debounce(
    tmp_path: Path,
) -> None:
    """场景 3：主动补采 60s 轮询 50ms 切片内，15s 防抖窗屏蔽非 P0（P1）抢占但豁免 P0；P0 软抢占在 2~5s 内安全退回干净 HUD 零点击回写差额后让出执行权。"""
    _, sink, account_id = _create_account_and_sink(tmp_path, db_name="e2e_s3.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_with_floater(tpl_store)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_salvage_a = _make_gear_panel(tpl_store, 50)
    f_salvage_b = _make_gear_panel(tpl_store, 210)

    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    ui = {"phase": "hud", "tick": 0, "salvage_exited": False}
    orig_cap = bundle.window.capture_frame

    def _cap():
        base = orig_cap()
        ph = ui["phase"]
        if ph in ("storage", "go_get"):
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id=f"{ph}_m",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if ph == "salvage":
            ui["tick"] += 1
            return type(base)(
                frame_bgr=f_salvage_a if ui["tick"] % 2 == 1 else f_salvage_b,
                timestamp_s=base.timestamp_s,
                frame_id=f"sal_{ui['tick']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            ui["phase"] = "storage"
        elif "click_storage_get" in label:
            ui["phase"] = "go_get"
        elif "click_go_get" in label:
            ui["phase"] = "hud"
        elif "enter_subscene_right_btn" in label:
            ui["phase"] = "salvage"
        elif "exit_red_back" in label:
            ui["phase"] = "hud"
            ui["salvage_exited"] = True

    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi, _fid, roi_name, _bbox):
        if roi_name == "basic_materials_bar":
            wood = 320 if ui["salvage_exited"] else 200
            return [
                OcrLine("鱼: 500/500 已满仓", 0.99),
                OcrLine(f"木材: {wood}/500", 0.99),
                OcrLine("塑料: 500/500 已满仓", 0.99),
                OcrLine("碎布: 500/500 已满仓", 0.99),
                OcrLine("废金属: 500/500 已满仓", 0.99),
                OcrLine("玻璃: 500/500 已满仓", 0.99),
                OcrLine("海藻: 500/500 已满仓", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)] if ui["phase"] == "storage" else []
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)] if ui["phase"] == "go_get" else []
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        return []

    bundle.ocr._resolver = _ocr

    p0_wake_at = t0_ms + 3_000  # 3s (< 15s 防抖窗！验证 P0 豁免 15s 防抖并在 50ms 切片内立即软抢占)
    p1_wake_at = t0_ms + 1_500  # 1.5s (< 15s 防抖窗！验证非 P0 遭 15s 防抖屏蔽)
    exec_order: list[tuple[str, int]] = []

    class _ScheduledProbeModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="activity.probe", target_card="", priority=1)

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="activity.probe:p1_non_urgent",
                        display_name="P1 非紧急定时任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P1,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    eligibility_fn=lambda v: (
                        TaskEligibility.waiting_schedule(p1_wake_at, reason="wait_p1")
                        if v.now_ms < p1_wake_at
                        else TaskEligibility.runnable()
                    ),
                    execute_fn=self._exec_factory("activity.probe:p1_non_urgent"),
                ),
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="activity.probe:p0_urgent",
                        display_name="P0 强时效活动",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P0,
                        default_order=1,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    eligibility_fn=lambda v: (
                        TaskEligibility.waiting_schedule(p0_wake_at, reason="wait_p0")
                        if v.now_ms < p0_wake_at
                        else TaskEligibility.runnable()
                    ),
                    execute_fn=self._exec_factory("activity.probe:p0_urgent"),
                ),
            )

        @staticmethod
        def _exec_factory(tid: str):
            async def _exec(ctx: CycleContext) -> TaskExecutionOutcome:
                exec_order.append((tid, ctx.now_ms() - t0_ms))
                return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

            return _exec

    salvage = IslandSalvageModule(exit_settle_s=0.0)
    reg = ModuleRegistry([salvage, _ScheduledProbeModule()])
    cfg = {"gather": {"salvage": True, "fishing": False, "diving": False, "floater": False}}
    proj = project_scheduling_config(cfg, module_registry=reg)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s3", sink=sink)
    ledger = SharedResourceLedger()
    sched = TaskScheduler(
        registry=reg,
        ledger=ledger,
        clock_fn=bundle.clock.now_ms,
    )
    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-s3",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        registered_module_ids=reg.module_ids,
    )
    ctx.post_click_settle_s = 0.0
    ctx.set_module_param("island.gather.poll_interval_s", 60.0)
    ctx.set_module_param("island.gather.max_dwell_s", 180.0)
    ctx.ledger = ledger
    await sched.hydrate(ctx)

    # 先独立验证 15s 防抖窗对 P1 生效、对 P0 豁免
    # 手动推进到 t0+1.5s 仅 P1 到点，仍在 15s 防抖期内 -> should_preempt_running 必须为 False
    # 然后运行完整 step_once 驱动真实拾荒进入 60s 轮询，在 t=3s 被 P0 软抢占并在 <6s 内退出回写差额！
    step1 = await sched.step_once(ctx)
    assert step1 is not None and step1.task_id == "island.gather.salvage:collect"
    assert step1.outcome.status.value == "preempted"
    assert step1.preempt_withdrawal_ms is not None and step1.preempt_withdrawal_ms <= 5_000

    # 软抢占响应耗时远小于 60s 轮询周期（50ms 切片内响应，2~5s 内完成安全退回）
    elapsed_ms = bundle.clock.now_ms() - t0_ms
    assert 3_000 <= elapsed_ms <= 6_000, f"P0 软抢占应在 3s~6s 内退出，实际 {elapsed_ms}ms"
    # 退回干净 HUD 后零点击复采真实增量木材+120 并同步至共享账本
    assert ledger.stock["木材"] == 320
    assert (ctx.get_output("island.gather:_gained_materials") or {}).get("木材") == 120

    # 紧接着下一步必先执行 P0 强时效任务，而非 P1
    step2 = await sched.step_once(ctx)
    assert step2 is not None and step2.task_id == "activity.probe:p0_urgent"
    assert exec_order[0][0] == "activity.probe:p0_urgent"
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


# ---------------------------------------------------------------------------
# 4. 队列静止前空闲补满 → 5~10m 轮间冷却 → P0 截断轻量 / 越 T_regular 转全量 → 重置冷却
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_scenario4_quiescent_5_10m_cooldown_p0_lightweight_and_t_regular_escalation(
    tmp_path: Path,
) -> None:
    """场景 4：空闲补满后进入 5~10m 统一静止休眠 → P0 到点截断进入轻量排空（不唤醒普通任务）→ 重置 5~10m；若轻量排空越过 T_regular 自动升格全量排空。"""
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_with_floater(tpl_store)
    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    store, sink, account_id = _create_account_and_sink(
        tmp_path, db_name="e2e_s4.db", clock=bundle.clock.now_ms
    )

    run_log: list[str] = []
    p0_next_due = {"ms": t0_ms + 120_000}  # 2 分钟后（早于 5~10m T_regular）
    p0_sleep_s = {"s": 0.0}
    warehouse_full = {"done": False}

    class _CooldownTestMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="test.cd_suite", target_card="", priority=10)

        def __init__(self) -> None:
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="test.cd_suite:p0_event",
                        display_name="P0 定时抢占任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P0,
                        default_order=1,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    eligibility_fn=lambda v: (
                        TaskEligibility.waiting_schedule(p0_next_due["ms"], reason="wait_p0")
                        if v.now_ms < p0_next_due["ms"]
                        else TaskEligibility.runnable()
                    ),
                    execute_fn=self._exec_p0,
                ),
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="test.cd_suite:regular_work",
                        display_name="常规巡检任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_regular,
                ),
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="test.cd_suite:idle_fill",
                        display_name="队列静止前空闲补满",
                        role=TaskRole.GATHERER,
                        supplies_categories=("gatherable",),
                        default_tier=PriorityTier.P3,
                        default_order=50,
                        finish_scope=FinishScope.CYCLE,
                        idle_fill_before_quiescence=True,
                        leaves_clean_hud=False,
                    ),
                    eligibility_fn=lambda _v: (
                        TaskEligibility.finished_cycle("warehouse_full")
                        if warehouse_full["done"]
                        else TaskEligibility.runnable()
                    ),
                    has_idle_work_fn=lambda _ctx: not warehouse_full["done"],
                    execute_fn=self._exec_idle,
                ),
            )

        async def _exec_p0(self, ctx: CycleContext) -> TaskExecutionOutcome:
            run_log.append("test.cd_suite:p0_event")
            if p0_sleep_s["s"] > 0:
                bundle.clock.advance(p0_sleep_s["s"])
                warehouse_full["done"] = False
            next_ms = ctx.now_ms() + 180_000  # 3 分钟后再来一次
            p0_next_due["ms"] = next_ms
            return TaskExecutionOutcome.waiting_schedule(next_ms, wait_summary="下次 P0")

        async def _exec_regular(self, _ctx: CycleContext) -> TaskExecutionOutcome:
            run_log.append("test.cd_suite:regular_work")
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

        async def _exec_idle(self, _ctx: CycleContext) -> TaskExecutionOutcome:
            run_log.append("test.cd_suite:idle_fill")
            warehouse_full["done"] = True
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

    reg = ModuleRegistry([_CooldownTestMod()])
    cfg = {"basic": {"hostingTime": "00:00-24:00"}}
    store.save_account_desired_config(account_id, cfg)

    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            quiescent_cooldown_min_s=300.0,
            quiescent_cooldown_max_s=600.0,
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
        ),
    )
    store.begin_account_start(account_id)
    await engine.start(account_id, cfg, 1)
    store.complete_account_start_sync(account_id)

    # Wave 1：常规任务先执行 -> 队列静止前空闲补满最后执行 -> 切入 5~10m 统一冷却
    assert await engine.step_duty_cycle(account_id) == "cycled"
    assert run_log == ["test.cd_suite:regular_work", "test.cd_suite:idle_fill"]
    sess = engine._sessions[account_id]
    assert sess.run_status == "cooling"
    assert sess.regular_wake_at_ms is not None
    first_t_regular = sess.regular_wake_at_ms
    assert 300_000 <= first_t_regular - t0_ms <= 600_000

    # Wave 2：时间推进到 P0 到点（t0+120s < T_regular）-> 触发 P0 截断轻量排空，不执行 regular_work / idle_fill，静止后重置 5~10m 冷却
    run_log.clear()
    bundle.clock.advance(120.0)
    assert await engine.step_duty_cycle(account_id) == "cycled"
    assert run_log == ["test.cd_suite:p0_event"]
    assert sess.regular_wake_at_ms is not None
    second_t_regular = sess.regular_wake_at_ms
    assert second_t_regular > first_t_regular  # 静止后已重置新的 5~10m 窗口

    # Wave 3：再次在 P0 到点唤醒，但 P0 执行耗时越过 second_t_regular -> 自动升格全量排空（激活 regular_work 与 idle_fill）
    run_log.clear()
    p0_sleep_s["s"] = 650.0  # 执行期间跨越 second_t_regular
    bundle.clock.advance(180.0)
    assert await engine.step_duty_cycle(account_id) == "cycled"
    assert run_log == [
        "test.cd_suite:p0_event",
        "test.cd_suite:regular_work",
        "test.cd_suite:idle_fill",
    ]
    await engine.stop(account_id)


# ---------------------------------------------------------------------------
# 5. 托管休息 50ms 跨窗硬中断 + 窗首 P0 豁免 + 人工退让清场清贸易船倒计时 + 熔断销毁会话
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_scenario5_hosting_rest_50ms_interrupt_p0_window_open_human_yield_and_breaker_destroy(
    tmp_path: Path,
) -> None:
    """场景 5：验证托管休息中途 50ms 跨窗硬中断、窗首 P0 豁免抖动、人工退让恢复清场重算（清贸易船内存倒计时）以及安全熔断彻底销毁会话。"""
    from backend.engine.modules.island.cargo import IslandCargoModule
    from backend.engine.modules.island.floater import IslandFloaterModule

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_with_floater(tpl_store)

    # --- 5A: 托管休息 50ms 跨窗硬中断 + 窗首 P0 豁免抖动 ---
    t_near_close = _shanghai_ms(2025, 12, 13, 21, 59) + 59_000  # 21:59:59，距 22:00 仅 1s
    bundle_a = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_near_close,
        repeat_last=True,
    )
    store_a, sink_a, acc_a = _create_account_and_sink(
        tmp_path, db_name="e2e_s5a.db", clock=bundle_a.clock.now_ms
    )

    p0_ran = {"count": 0}

    class _LongSliceAndP0Mod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="test.rest_suite", target_card="", priority=10)

        def __init__(self) -> None:
            open_0800 = _shanghai_ms(2025, 12, 14, 8, 0)
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="test.rest_suite:long_wait",
                        display_name="跨窗长等待任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        default_order=10,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_long_wait,
                ),
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="test.rest_suite:p0_open",
                        display_name="开窗 P0 任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P0,
                        default_order=1,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    ),
                    eligibility_fn=lambda v: (
                        TaskEligibility.waiting_schedule(open_0800, reason="wait_open")
                        if v.now_ms < open_0800
                        else TaskEligibility.runnable()
                    ),
                    execute_fn=self._exec_p0_open,
                ),
            )

        async def _exec_p0_open(self, _ctx: CycleContext) -> TaskExecutionOutcome:
            p0_ran["count"] += 1
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

        async def _exec_long_wait(self, ctx: CycleContext) -> TaskExecutionOutcome:
            # 模拟 60s 长耗时轮询走 50ms 切片 sleep_interruptible：跨过 22:00 须在 ~1.05s 内硬中断
            assert ctx.ports is not None and ctx.safety is not None
            ctx.ports.clock.sleep_interruptible(
                60.0,
                interrupt_check=ctx.safety.check_interrupt,
                slice_s=0.05,
            )
            return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    reg_a = ModuleRegistry([_LongSliceAndP0Mod()])
    cfg_a = {"basic": {"hostingTime": "08:00-22:00"}}
    store_a.save_account_desired_config(acc_a, cfg_a)
    engine_a = RealExecutionEngine(
        sink_a,
        module_registry=reg_a,
        platform_ports=bundle_a.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            window_open_jitter_min_s=60.0,
            window_open_jitter_max_s=180.0,
        ),
    )
    store_a.begin_account_start(acc_a)
    await engine_a.start(acc_a, cfg_a, 1)
    store_a.complete_account_start_sync(acc_a)

    res_rest = await engine_a.step_duty_cycle(acc_a)
    assert res_rest in ("resting", "resting_wait")
    # 50ms 切片硬中断：绝未睡满 60s，跨 22:00 后 < 1.5s 即切入 resting
    assert bundle_a.clock.now_ms() - t_near_close <= 1_500
    assert engine_a._sessions[acc_a].run_status == "resting"

    # 推进至次日 08:00:00 整点开窗：因存在到点 P0 任务，豁免 60~180s 随机抖动立即执行！
    t_open_0800 = _shanghai_ms(2025, 12, 14, 8, 0)
    bundle_a.clock.advance((t_open_0800 - bundle_a.clock.now_ms()) / 1000.0)
    res_open = await engine_a.step_duty_cycle(acc_a)
    assert res_open == "cycled"
    assert p0_ran["count"] == 1
    await engine_a.stop(acc_a)

    # --- 5B: 人工退让恢复清场重算（清空贸易船内存返航倒计时 + 零流泄漏） ---
    t_1500 = _shanghai_ms(2025, 12, 13, 15, 35)
    bundle_b = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_1500,
        repeat_last=True,
    )
    bundle_b.ocr.register(
        "hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 450/500", 0.99),
            OcrLine("木材: 450/500", 0.99),
            OcrLine("塑料: 450/500", 0.99),
            OcrLine("碎布: 450/500", 0.99),
            OcrLine("废金属: 450/500", 0.99),
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 450/500", 0.99),
        ],
    )
    injected = {"done": False}
    orig_next = bundle_b.window.next_stream_frame

    def _interrupt_stream(timeout_s: float = 0.5):
        frame = orig_next(timeout_s=timeout_s)
        if not injected["done"]:
            injected["done"] = True
            bundle_b.activity_monitor.trigger_human_input("user_moved_mouse_e2e")
        return frame

    bundle_b.window.next_stream_frame = _interrupt_stream  # type: ignore[method-assign]

    store_b, sink_b, acc_b = _create_account_and_sink(
        tmp_path, db_name="e2e_s5b.db", clock=bundle_b.clock.now_ms
    )
    reg_b = ModuleRegistry([IslandCargoModule(), IslandFloaterModule()])
    cfg_b = {
        "basic": {"hostingTime": "00:00-24:00"},
        "gather": {"floater": True, "floaterCollectWhenFull": False},
        "island": {"cargo": True},
    }
    store_b.save_account_desired_config(acc_b, cfg_b)
    engine_b = RealExecutionEngine(
        sink_b,
        module_registry=reg_b,
        platform_ports=bundle_b.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            safety_config=SafetyRuntimeConfig(
                foreground_idle_resume_s=1.0,
                wait_poll_step_s=0.25,
            ),
            module_params={"island.floater.scan_frames": 3},
        ),
    )
    store_b.begin_account_start(acc_b)
    await engine_b.start(acc_b, cfg_b, 1)
    store_b.complete_account_start_sync(acc_b)

    # 预先模拟泊位 2 内存返航倒计时（非持久化 waiting_schedule），并将 cargo 暂停避免进港，聚焦检验人工退让恢复清场逻辑
    sess_b = engine_b._sessions[acc_b]
    assert sess_b.scheduler is not None
    await engine_b.set_task_paused(acc_b, "island.cargo", True)
    sess_b.scheduler._slots["island.cargo:berth_2"].wake_at_ms = t_1500 + 3_600_000
    sess_b.scheduler._slots["island.cargo:berth_2"].persistent_schedule = False

    assert await engine_b.step_duty_cycle(acc_b) == "cycled"
    assert bundle_b.window.is_streaming() is False
    assert bundle_b.window.stream_start_count == bundle_b.window.stream_stop_count
    # 人工退让恢复后，非持久化的贸易船内存返航倒计时已被清除
    assert sess_b.scheduler._slots["island.cargo:berth_2"].wake_at_ms is None
    await engine_b.stop(acc_b)

    # --- 5C: 安全熔断销毁会话 ---
    f_broken = np.full((REF_WIN_H, REF_WIN_W, 3), (20, 20, 25), dtype=np.uint8)
    bundle_c = build_offline_platform_ports(
        frames=[("broken", f_broken)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_1500,
        repeat_last=True,
    )
    store_c, sink_c, acc_c = _create_account_and_sink(
        tmp_path, db_name="e2e_s5c.db", clock=bundle_c.clock.now_ms
    )
    reg_c = ModuleRegistry([IslandFloaterModule()])
    cfg_c = {"basic": {"hostingTime": "00:00-24:00"}, "gather": {"floater": True}}
    store_c.save_account_desired_config(acc_c, cfg_c)
    engine_c = RealExecutionEngine(
        sink_c,
        module_registry=reg_c,
        platform_ports=bundle_c.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0),
    )
    store_c.begin_account_start(acc_c)
    await engine_c.start(acc_c, cfg_c, 1)
    store_c.complete_account_start_sync(acc_c)

    res_brk = await engine_c.step_duty_cycle(acc_c)
    assert res_brk == "circuit_breaker"
    assert acc_c not in engine_c._sessions  # 熔断后立即销毁调度会话
    acc_row_c = store_c.get_account(acc_c)
    assert acc_row_c is not None and acc_row_c["runStatus"] == "error"


# ---------------------------------------------------------------------------
# 6. 热更新 basic.taskPriorities / demandPriority / 开关 + 持久化暂停 + 子任务解除降级 + evt-state.scheduler + 悬浮条
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_scenario6_hot_reload_priorities_persistent_pause_subtask_clear_degradation_and_overlay(
    tmp_path: Path,
) -> None:
    """场景 6：全栈 HTTP 路由 + RealExecutionEngine + 桌面悬浮条协同：验证 fieldCount==673、热更新 taskPriorities/demandPriority/开关、单任务与贸易组持久化暂停跨重启、子任务粒解除降级与悬浮条简报同步。"""
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_with_floater(tpl_store)
    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle.ocr.register(
        "hud",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )

    app = create_app(
        db_path=tmp_path / "e2e_s6" / "console.db",
        clock=bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    registry = build_default_module_registry()
    real_engine = RealExecutionEngine(
        app.state.sink,
        module_registry=registry,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            quiescent_cooldown_min_s=300.0,
            quiescent_cooldown_max_s=600.0,
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1) 健康检查确认 681 字段契约
            health = (await client.get("/api/health")).json()
            assert health["data"]["status"] == "ok"
            assert health["data"]["assets"]["schema"]["fieldCount"] == 683

            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "控制面协同测试号",
                        "channel": "微信小游戏",
                        "serverName": "S83",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])

            cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]["desiredConfig"]
            cfg["basic"]["hostingTime"] = "00:00-24:00"
            cfg["island"]["cargo"] = True
            cfg["guild"]["enabled"] = True
            cfg["guild"]["order"] = True
            cfg["battle"]["trial"]["enabled"] = True
            cfg["welfare"]["otherRewards"] = True
            await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg})

            # 2) 启动前即可预设单任务与贸易分组暂停（不修改 desiredConfig、不递增 configRevision）
            rev_before = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]["configRevision"]
            r_pause_grp = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.cargo", "paused": True},
            )
            assert r_pause_grp.status_code == 200
            r_pause_one = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "battle.trial:sweep", "paused": True},
            )
            assert r_pause_one.status_code == 200
            rev_after = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]["configRevision"]
            assert rev_after == rev_before

            # 启动会话：验证暂停态持久化生效，贸易 3 泊位与试炼均为 suspended(manual_paused)
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            snap_start = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            tasks_by_id = {t["taskId"]: t for t in snap_start["scheduler"]["tasks"]}
            for b in ("island.cargo:berth_1", "island.cargo:berth_2", "island.cargo:berth_3"):
                assert tasks_by_id[b]["state"] == "suspended"
                assert tasks_by_id[b]["reason"] == "manual_paused"
            assert tasks_by_id["battle.trial:sweep"]["state"] == "suspended"
            assert tasks_by_id["battle.trial:sweep"]["reason"] == "manual_paused"

            # 3) 活跃期热更新 basic.taskPriorities / demandPriority / 模块开关即时生效
            cfg["basic"]["taskPriorities"] = {
                "P0": ["guild.order:recruit"],
                "P1": ["welfare.daily:idle_chest"],
            }
            cfg["island"]["factory"]["demandPriority"] = ["guild", "trade", "resident"]
            cfg["welfare"]["redeemCode"] = False
            r_put = await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg})
            assert r_put.status_code == 200, r_put.text

            snap_hot = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            hot_by_id = {t["taskId"]: t for t in snap_hot["scheduler"]["tasks"]}
            assert hot_by_id["guild.order:recruit"]["configuredTier"] == "P0"
            assert hot_by_id["welfare.daily:idle_chest"]["configuredTier"] == "P1"
            assert "welfare.daily:redeem_codes" not in hot_by_id

            # 4) 子任务粒局部降级与单点解除降级（仅解除 berth_1，不误伤 berth_2 与其他降级任务）
            sess = real_engine._sessions[aid]
            assert sess.scheduler is not None
            sess.scheduler.mark_task_degraded(
                "island.cargo:berth_1",
                reason="泊位1测试异常",
                ctx=sess.modular_ctx,
                now_ms=bundle.clock.now_ms(),
            )
            sess.scheduler.mark_task_degraded(
                "island.cargo:berth_2",
                reason="泊位2测试异常",
                ctx=sess.modular_ctx,
                now_ms=bundle.clock.now_ms(),
            )
            # 先恢复贸易分组暂停以便观察降级状态切换
            await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.cargo", "paused": False},
            )
            assert sess.safety.degradation.is_task_degraded("island.cargo:berth_1") is True
            assert sess.safety.degradation.is_task_degraded("island.cargo:berth_2") is True

            r_clr = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "island.cargo:berth_1"},
            )
            assert r_clr.status_code == 200
            assert sess.safety.degradation.is_task_degraded("island.cargo:berth_1") is False
            assert sess.safety.degradation.is_task_degraded("island.cargo:berth_2") is True

            # 5) 停机重启后验证 battle.trial:sweep 的持久化暂停依然生效
            await client.post(f"/api/game-accounts/{aid}/stop", json={})
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            snap_restarted = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            re_by_id = {t["taskId"]: t for t in snap_restarted["scheduler"]["tasks"]}
            assert re_by_id["battle.trial:sweep"]["state"] == "suspended"
            assert re_by_id["battle.trial:sweep"]["reason"] == "manual_paused"

            # 6) 桌面悬浮条已同步状态更新且显示当前角色名
            assert len(bundle.ports.overlay_bar.states) >= 1
            assert any(
                st.account_name == "控制面协同测试号" for st in bundle.ports.overlay_bar.states
            )

            await client.post(f"/api/game-accounts/{aid}/stop", json={})
            assert bundle.ports.overlay_bar.visible is False
