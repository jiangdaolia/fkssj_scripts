"""居民订单四槽提交/免费刷新闭环、最小冷却持久化唤醒与卡片投射回归测试（ADR-0038 / #326）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.modules.island._resident_vision import (
    RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
    RESIDENT_MILESTONE_BAG_ROI,
    RESIDENT_REFRESH_BTN_ROI,
    RESIDENT_SUBMIT_BTN_ROI,
    RESIDENT_TAB_STRIP_ROIS,
    _identify_verified_resident_item,
    detect_active_resident_tab,
    is_milestone_bag_claimable,
)
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.resident import (
    RESIDENT_MILESTONE_BAG_PT,
    RESIDENT_SUBMIT_BTN_PT,
    RESIDENT_TAB_PTS,
    IslandResidentModule,
)
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.artifacts import JsonlContextClickAuditLog
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, name: str) -> None:
    anchor = store.get_ui_anchor(name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _paste_item_icon(
    frame: np.ndarray,
    store: VisionTemplateStore,
    item_name: str,
    *,
    cx: int,
    cy: int = 1320,
    scale: float = 0.85,
) -> None:
    import cv2

    tpl = store.get_item_template(item_name)
    img = tpl.image_bgr
    th, tw = img.shape[:2]
    nw = max(8, int(round(tw * scale)))
    nh = max(8, int(round(th * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x1 = cx - nw // 2
    y1 = cy - nh // 2
    if tpl.alpha_mask is not None:
        alpha = cv2.resize(tpl.alpha_mask, (nw, nh), interpolation=cv2.INTER_AREA)
        mask = (alpha > 127)[:, :, None]
        patch = frame[y1 : y1 + nh, x1 : x1 + nw]
        frame[y1 : y1 + nh, x1 : x1 + nw] = np.where(mask, resized, patch)
    else:
        frame[y1 : y1 + nh, x1 : x1 + nw] = resized


def _make_resident_frame(
    store: VisionTemplateStore,
    *,
    active_tab: int = 0,
    btn_mode: str = "green",
    milestone_red: bool = False,
    red_slots: tuple[int, ...] = (),
    slot_count: int = 2,
    item_names: tuple[str | None, ...] = (),
    bg_color: tuple[int, int, int] = (72, 66, 78),
) -> np.ndarray:
    """构造带真实页签白托条、绿/蓝主按钮与免费刷新按钮（或冷却橙黄禁区）的居民广场帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")

    for idx, (x1, y1, x2, y2) in enumerate(RESIDENT_TAB_STRIP_ROIS):
        color = (235, 232, 232) if idx == active_tab else (110, 62, 50)
        frame[y1:y2, x1:x2] = color

    mx1, my1, mx2, my2 = RESIDENT_MILESTONE_BAG_ROI
    if milestone_red:
        frame[my1 + 15 : my2 - 15, mx1 + 20 : mx2 - 20] = (40, 40, 235)
    else:
        frame[my1 + 15 : my2 - 15, mx1 + 20 : mx2 - 20] = (90, 90, 90)

    bx1, by1, bx2, by2 = RESIDENT_SUBMIT_BTN_ROI
    rx1, ry1, rx2, ry2 = RESIDENT_REFRESH_BTN_ROI
    cx1, cy1, cx2, cy2 = RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI

    if btn_mode == "cooldown":
        frame[cy1:cy2, cx1:cx2] = (30, 185, 250)
        return frame

    if btn_mode == "green":
        frame[by1:by2, bx1:bx2] = (70, 220, 60)
    elif btn_mode == "blue":
        frame[by1:by2, bx1:bx2] = (230, 140, 40)

    # 右下亮蓝 + 白色双箭头免费刷新按钮
    frame[ry1:ry2, rx1:rx2] = (235, 145, 45)
    frame[ry1 + 25 : ry1 + 65, rx1 + 35 : rx1 + 80] = (250, 250, 250)

    xs_map = {1: (431,), 2: (330, 531), 3: (231, 431, 631)}
    xs = xs_map[slot_count]
    for idx, name in enumerate(item_names):
        if name and idx < len(xs):
            _paste_item_icon(frame, store, name, cx=xs[idx])
    for idx in red_slots:
        sx = xs[idx]
        frame[1388:1418, sx - 42 : sx - 8] = (25, 25, 230)

    return frame


def _make_congrats_frame() -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), (30, 35, 48), dtype=np.uint8)


def test_schema_default_stock_threshold_is_10_and_post_submit_wording() -> None:
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    assert cfg["island"]["resident"]["stockThreshold"] == 10

    proj = project_scheduling_config(cfg)
    assert proj.resident.stock_threshold == 10

    # 未显式传 stockThreshold 时投影器默认也应为 10（而非 0）；显式 0 时保持 0
    cfg_omitted = assets.clone_default_desired_config()
    cfg_omitted["island"]["resident"].pop("stockThreshold", None)
    assert project_scheduling_config(cfg_omitted).resident.stock_threshold == 10

    cfg_zero = assets.clone_default_desired_config()
    cfg_zero["island"]["resident"]["stockThreshold"] = 0
    assert project_scheduling_config(cfg_zero).resident.stock_threshold == 0

    field = next(
        f
        for tab in assets.schema["tabs"]
        for grp in tab["groups"]
        for f in grp["fields"]
        if f.get("path") == "island.resident.stockThreshold"
    )
    assert field["default"] == 10
    assert "提交后" in field["tooltip"]
    assert "不少于" in field["tooltip"]
    assert "免费刷新" in field["tooltip"]


def test_resident_vision_detectors_active_tab_and_milestone_bag() -> None:
    store = VisionTemplateStore()
    for tab in range(4):
        f = _make_resident_frame(store, active_tab=tab, milestone_red=(tab == 2))
        assert detect_active_resident_tab(f) == tab
        assert is_milestone_bag_claimable(f) is (tab == 2)

    uniform = np.full((REF_WIN_H, REF_WIN_W, 3), (80, 80, 80), dtype=np.uint8)
    assert detect_active_resident_tab(uniform) is None
    assert is_milestone_bag_claimable(uniform) is False


@pytest.mark.asyncio
async def test_resident_gte_threshold_submits_and_lt_shortage_filter_yield_free_refresh_with_zero_demand_writes(
    tmp_path: Path,
) -> None:
    """端到端主接缝（ADR-0038 / #326）：
    1. `owned - need >= 10`（含 `12/2` 恰好剩 10、`13/2` 剩 11）直接提交；
    2. `owned - need < 10`（`11/2` 剩 9）、物理缺货（`0/1` 蓝按钮「获取物品」）、过滤命中（屏蔽材料）与
       高优模块在模块需求表中的禁耗礼让（`priority_yield`），全部走强上下文证明单槽免费刷新；
    3. 严禁点击蓝按钮打开缺货弹窗、严禁向模块需求表写入排产需求，且自动清空居民订单历史残留需求行；
    4. 4 槽全部进入冷却后，退出前遍历 4 槽读取冷却倒计时，返回 `min_cooldown + 10s` 持久化 `WAITING_SCHEDULE`，
       退回干净主界面并落盘 `cooldowns_json` 与 JSONL 强上下文审计。
    """
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_congrats = _make_congrats_frame()

    # 4 槽状态机：
    # - Tab 0: t0_a (12/2 恰好剩 10 -> 提交, 跳签 Tab 1) -> t0_b (11/2 剩 9 < 10 -> 免费刷新 -> 冷却 2分17秒=137s)
    # - Tab 1: t1_a (0/1 蓝按钮物理缺货 -> 免费刷新 -> 冷却 2分19秒=139s, 自动跳签 Tab 2)
    # - Tab 2: t2_a (屏蔽材料 卷纸 40/1 -> 免费刷新 -> 冷却 2分41秒=161s, 自动跳签 Tab 3)
    # - Tab 3: t3_a (高优贸易港口需求 面包 40/2 礼让 -> 免费刷新 -> 冷却 2分39秒=159s, 自动跳签 Tab 0)
    tab_orders: dict[int, list[dict[str, Any]]] = {
        0: [
            {
                "id": "t0_submit_eq10",
                "btn": "green",
                "fracs": [("12/2", 200), ("20/1", 400)],
                "reds": (),
                "items": ("衣服", "木板"),
                "jump": 1,
                "trigger_bag": True,
            },
            {
                "id": "t0_lt10_refresh",
                "btn": "green",
                "fracs": [("11/2", 300)],
                "reds": (),
                "items": ("衣服",),
                "cooldown_text": "2分17秒",
                "jump": 0,
            },
        ],
        1: [
            {
                "id": "t1_shortage_refresh",
                "btn": "blue",
                "fracs": [("45/2", 200), ("0/1", 400)],
                "reds": (1,),
                "items": ("衣服", "木板"),
                "cooldown_text": "2分19秒",
                "jump": 2,
            },
        ],
        2: [
            {
                "id": "t2_blocked_refresh",
                "btn": "green",
                "fracs": [("40/1", 300)],
                "reds": (),
                "items": ("卷纸",),
                "cooldown_text": "2分41秒",
                "jump": 3,
            },
        ],
        3: [
            {
                "id": "t3_yield_refresh",
                "btn": "green",
                "fracs": [("40/2", 300)],
                "reds": (),
                "items": ("面包",),
                "cooldown_text": "2分39秒",
                "jump": 0,
            },
        ],
    }

    state: dict[str, Any] = {
        "screen": "hud",
        "active_tab": 0,
        "tab_pos": {0: 0, 1: 0, 2: 0, 3: 0},
        "tab_cooldown": {0: None, 1: None, 2: None, 3: None},
        "bag_ready": False,
        "bag_claimed": 0,
        "submits": [],
        "refreshes": [],
        "scanned_tabs": [],
        "frame_seq": 0,
    }

    def _current_order() -> dict[str, Any]:
        t = state["active_tab"]
        arr = tab_orders[t]
        return arr[min(state["tab_pos"][t], len(arr) - 1)]

    def _render_frame() -> tuple[str, np.ndarray]:
        state["frame_seq"] += 1
        seq = state["frame_seq"]
        scr = state["screen"]
        if scr == "hud":
            return f"hud_{seq}", f_hud
        if scr == "congrats":
            return f"congrats_{seq}", f_congrats
        t = state["active_tab"]
        cd_text = state["tab_cooldown"][t]
        if cd_text is not None:
            return (
                f"cd_t{t}_{seq}",
                _make_resident_frame(store, active_tab=t, btn_mode="cooldown"),
            )
        order = _current_order()
        fid = f"{order['id']}_bag{int(state['bag_ready'])}_{seq}"
        img = _make_resident_frame(
            store,
            active_tab=t,
            btn_mode=order["btn"],
            milestone_red=bool(state["bag_ready"]),
            red_slots=tuple(order["reds"]),
            slot_count=len(order["fracs"]),
            item_names=tuple(order["items"]),
        )
        return fid, img

    audit_path = tmp_path / "resident_context_audit.jsonl"
    start_ms = 1_765_598_400_000
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        context_audit_sink=JsonlContextClickAuditLog(audit_path),
    )

    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _dynamic_capture() -> CapturedFrame:
        base = orig_capture()
        fid, img = _render_frame()
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _dynamic_click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
            state["active_tab"] = 0
        elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
            tab_idx = int(label.rsplit("_", 1)[-1])
            state["active_tab"] = tab_idx
            state["screen"] = "plaza"
            if "scan_cooldown_tab_" in label:
                state["scanned_tabs"].append(tab_idx)
        elif "resident:submit_tab_" in label:
            t = state["active_tab"]
            assert state["tab_cooldown"][t] is None
            order = _current_order()
            assert order["btn"] == "green", f"Attempted submit on non-green order: {order}"
            state["submits"].append((t, order["id"]))
            if order.get("trigger_bag"):
                state["bag_ready"] = True
            state["tab_pos"][t] += 1
            state["active_tab"] = order.get("jump", t)
            state["screen"] = "plaza"
        elif "resident:free_refresh_tab_" in label:
            t = state["active_tab"]
            assert state["tab_cooldown"][t] is None, f"Tried refresh on cooldown tab {t}"
            order = _current_order()
            state["refreshes"].append((t, order["id"]))
            state["tab_cooldown"][t] = order["cooldown_text"]
            # 模拟实机行为：有其他未冷却槽位时自动跳签，否则留驻本槽并显示冷却
            next_jump = order.get("jump", t)
            if state["tab_cooldown"][next_jump] is None:
                state["active_tab"] = next_jump
            else:
                state["active_tab"] = t
            state["screen"] = "plaza"
        elif "resident:claim_milestone_" in label:
            state["bag_ready"] = False
            state["bag_claimed"] += 1
            state["screen"] = "congrats"
        elif "resident:dismiss_milestone_congrats" in label:
            state["screen"] = "plaza"
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _dynamic_click  # type: ignore[method-assign]

    def _ocr_resolver(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if state["screen"] == "congrats":
            if roi_name == "resident_congrats_title":
                return [OcrLine("恭喜获得", 0.99)]
            return []
        if state["screen"] != "plaza":
            return []
        t = state["active_tab"]
        cd_text = state["tab_cooldown"][t]
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求: 12/40", 0.99)]
        if cd_text is not None:
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine(cd_text, 0.99)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("立即完成", 0.99)]
            return []
        order = _current_order()
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_refresh_label":
            return [OcrLine("刷新", 0.99)]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("奖励:", 0.95)]
        if roi_name == "resident_cooldown_timer":
            return [OcrLine("居民需求", 0.95)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("满足TA" if order["btn"] == "green" else "获取物品", 0.99)]
        if roi_name == "resident_fraction_row":
            return [
                OcrLine(txt, 0.99, bbox=(x_local, 20, x_local + 58, 44))
                for txt, x_local in order["fracs"]
            ]
        return []

    bundle.ocr._resolver = _ocr_resolver

    mod = IslandResidentModule()
    cargo_mod = IslandCargoModule()
    reg = ModuleRegistry([IslandFactoryModule(), cargo_mod, mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["orderReward"] = True
    cfg["island"]["resident"]["stockThreshold"] = 10
    cfg["island"]["resident"]["blockedMaterials"] = ["卷纸"]
    cfg["island"]["resident"]["dailyCap"] = 0
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "resident"]

    db_store = StateStore(tmp_path / "resident_adr38.db")
    acc = db_store.create_account(
        nickname="居民免费刷新测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-adr38",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(db_store)

    proj = project_scheduling_config(cfg, module_registry=reg)
    demand_table = ModuleDemandTable()
    # 预置：高优贸易港口需求 面包=5（触发居民礼让），以及居民自身一条历史残留需求行（退出须被清空）
    demand_table.set_demands("island.cargo:berth_1", {"面包": 5}, demand_source="trade")
    demand_table.set_demands("island.resident:deliver", {"木板": 9}, demand_source="resident")

    ledger = SharedResourceLedger()
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-adr38-e2e",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        ledger=ledger,
        demand_table=demand_table,
    )
    ctx.post_click_settle_s = 0.0

    runner = StandaloneTaskRunner(registry=reg)
    task_unit = mod.task_units()[0]
    report = await runner.run_task_unit(task_unit, ctx, no_deps=True)

    assert report.ok is True
    assert report.pipeline_report is not None
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.persistent_schedule is True
    assert outcome.made_progress is True
    assert state["screen"] == "hud"

    # 1. `12/2`（剩 10 >= 10）提交成功，里程碑外卖袋领奖 1 次
    assert state["submits"] == [(0, "t0_submit_eq10")]
    assert state["bag_claimed"] == 1

    # 2. 4 个槽位分别因缺货 / 屏蔽材料 / 高优礼让 / <10 触发单槽免费刷新
    assert state["refreshes"] == [
        (1, "t1_shortage_refresh"),
        (2, "t2_blocked_refresh"),
        (3, "t3_yield_refresh"),
        (0, "t0_lt10_refresh"),
    ]

    # 3. 彻底清空居民订单需求表行（且绝不写入新需求），高优贸易需求不受影响
    assert not demand_table.has_source("island.resident:deliver")
    assert demand_table.get_demands("island.cargo:berth_1") == {"面包": 5}

    # 4. 最小冷却 = min(137s, 139s, 161s, 159s) = 137s，叠加 +10s 缓冲 = 147s
    expected_wake_ms = start_ms + (137 + 10) * 1000
    assert outcome.wake_at_ms == expected_wake_ms

    # 5. 持久化冷却已落盘至 SQLite cooldowns_json，且在未到期前 evaluate_eligibility 返回持久化 WAITING_SCHEDULE
    stored_cds = db_store.get_module_cooldowns(int(acc["id"]), "island.resident")
    assert stored_cds["refresh_next_due_at"] == expected_wake_ms
    rt_state = db_store.get_real_engine_runtime_state(int(acc["id"]))
    assert rt_state["cooldowns"]["island.resident:refresh_next_due_at"] == expected_wake_ms

    from backend.engine.core.contracts import EligibilityView

    view_before = EligibilityView(
        account_id=int(acc["id"]),
        epoch="ep-after",
        now_ms=start_ms + 30_000,
        day_key="2025-12-13",
        desired_config=cfg,
        projection=proj,
        daily_ledger=db_store.get_real_engine_daily_ledger(int(acc["id"]), now_ms=start_ms),
        runtime_state=rt_state,
    )
    elig_before = task_unit.evaluate_eligibility(view_before)
    assert elig_before.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_before.wake_at_ms == expected_wake_ms
    assert elig_before.persistent_schedule is True

    # 6. 安全审计：零非法黑名单点击（4 次免费刷新均携带强上下文证明与 JSONL 审计），零点击物品图标
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    audit_lines = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(audit_lines) == 4
    assert all(row["context_kind"] == "resident_free_refresh" for row in audit_lines)
    for act in bundle.raw_input.clicks:
        assert act.y is not None
        if "resident" in act.label:
            assert not (1250 <= act.y <= 1390), f"Clicked resident item icon: {act}"

    # 7. 「居民需求」卡片投射：各槽写入实测真实 refreshAt（不伪造）、区分已交付/冷却中、头部展示下次唤醒
    card = mod.build_card(ctx)
    assert card.card_name == "居民需求"
    orders_ov = card.overview["orders"]
    state_names = {o["stateName"] for o in orders_ov}
    assert "已交付" in state_names
    assert "冷却中" in state_names
    cd_orders = {o["id"]: o["refreshAt"] for o in orders_ov if o["state"] == "cooldown"}
    assert cd_orders == {
        "res_slot_0": start_ms + 137_000,
        "res_slot_1": start_ms + 139_000,
        "res_slot_2": start_ms + 161_000,
        "res_slot_3": start_ms + 159_000,
    }
    assert any(stat["label"] == "下次唤醒" and stat["value"] != "--" for stat in card.header_stats)


@pytest.mark.asyncio
async def test_resident_all_cooldown_unreadable_timers_fallback_to_reconnect_interval_without_degradation(
    tmp_path: Path,
) -> None:
    """4 槽均处于冷却态且全部倒计时 OCR 不可读时，安全兜底回退重检间隔（默认 5 分钟），不触发安全熔断/降级。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_600_000_000
    state: dict[str, Any] = {"screen": "hud", "active_tab": 0, "seq": 0}

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "audit.jsonl"),
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{state['seq']}", base.geometry, False)
        return CapturedFrame(
            _make_resident_frame(store, active_tab=state["active_tab"], btn_mode="cooldown"),
            base.timestamp_s,
            f"cd_{state['active_tab']}_{state['seq']}",
            base.geometry,
            False,
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
            state["active_tab"] = 0
        elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
            state["active_tab"] = int(label.rsplit("_", 1)[-1])
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if state["screen"] != "plaza":
            return []
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求: 5/40", 0.99)]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("立即完成", 0.99)]
        # 所有 4 个槽位的倒计时 OCR 均无法解析
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["basic"]["reconnectInterval"] = 300_000

    db_store = StateStore(tmp_path / "resident_fallback.db")
    acc = db_store.create_account(
        nickname="全槽倒计时失败兜底号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-fb",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-fallback",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=ModuleDemandTable(),
    )
    ctx.post_click_settle_s = 0.0

    report = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.persistent_schedule is True
    assert outcome.wake_at_ms == start_ms + 300_000
    assert state["screen"] == "hud"
    assert not ctx.degradation.is_task_degraded("island.resident:deliver")
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    # 卡片不得伪造 refreshAt
    card = mod.build_card(ctx)
    assert all(o["refreshAt"] is None for o in card.overview["orders"])


def test_resident_milestone_and_submit_coords_clear_of_all_forbidden_zones() -> None:
    store = VisionTemplateStore()
    cal = store.calibration
    for label, pt, radius in [
        ("RESIDENT_SUBMIT_BTN_PT", RESIDENT_SUBMIT_BTN_PT, 6.0),
        ("RESIDENT_MILESTONE_BAG_PT", RESIDENT_MILESTONE_BAG_PT, 6.0),
        *[(f"RESIDENT_TAB_{i}", pt, 6.0) for i, pt in enumerate(RESIDENT_TAB_PTS)],
    ]:
        for dx, dy in ((0.0, 0.0), (radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)):
            hit = cal.check_forbidden_click(pt[0] + dx, pt[1] + dy)
            assert hit is None, f"{label} ({pt[0] + dx}, {pt[1] + dy}) hit forbidden zone {hit}"


def test_resident_item_match_ccoeff_guard_rejects_blank_lavender_false_positive() -> None:
    """浅紫白卡片背景上的无关亮色图形不得因 TM_SQDIFF_NORMED 误判为「衣服」。"""
    store = VisionTemplateStore()
    real_vis = OpenCVVisionPipeline(template_store=store)
    ports = type("_P", (), {"vision": real_vis})()

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (235, 226, 218), dtype=np.uint8)
    frame[1295:1345, 405:457] = (210, 210, 215)
    assert _identify_verified_resident_item(ports, frame, (367, 1256, 495, 1384)) is None


def test_resident_threshold_zero_crop_metal_filters_and_card_refreshed_state() -> None:
    """纯契约校验：`stockThreshold=0` 够交即提交、跳过农作物/跳过金属厂触发免费刷新，卡片区分已交付/冷却中/已刷新。"""
    from backend.engine.modules.island._resident_card import build_resident_card
    from backend.engine.modules.island._resident_vision import ResidentOrderSnapshot
    from backend.engine.modules.island.resident import _evaluate_order_snapshot
    from backend.engine.pipeline_types import ResidentFulfillmentResult, ResidentOrderRecord

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 0
    cfg["island"]["resident"]["skipCropOrders"] = True
    cfg["island"]["resident"]["skipMetalOrders"] = True
    reg = ModuleRegistry([IslandResidentModule()])
    proj = project_scheduling_config(cfg, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-card",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        daily_ledger={},
        runtime_state={},
    )
    res_cfg = {
        "stock_threshold": 0,
        "blocked_materials": frozenset(),
        "skip_crop_orders": True,
        "skip_metal_orders": True,
    }
    # 1. stockThreshold=0：2/2 够交即提交
    snap_ok = ResidentOrderSnapshot(
        items=(("衣服", 2, 2, False),), green_btn=True, blue_btn=False, active_tab=0
    )
    can_sub, reason, _, _ = _evaluate_order_snapshot(ctx, snap_ok, res_cfg, forbidden_items=frozenset())
    assert can_sub is True and reason == ""

    # 2. 跳过农作物（小麦）与跳过金属厂（粗铁）均拒交以走免费刷新
    snap_crop = ResidentOrderSnapshot(
        items=(("小麦", 50, 2, False),), green_btn=True, blue_btn=False, active_tab=1
    )
    can_crop, reason_crop, _, _ = _evaluate_order_snapshot(ctx, snap_crop, res_cfg, forbidden_items=frozenset())
    assert can_crop is False and reason_crop == "skip_crop_order"

    snap_metal = ResidentOrderSnapshot(
        items=(("粗铁", 50, 2, False),), green_btn=True, blue_btn=False, active_tab=2
    )
    can_metal, reason_metal, _, _ = _evaluate_order_snapshot(ctx, snap_metal, res_cfg, forbidden_items=frozenset())
    assert can_metal is False and reason_metal == "skip_metal_order"

    # 3. 卡片完整区分「已交付 / 冷却中 / 已刷新」三种状态文案与真实 refreshAt
    now_ms = 1_765_620_000_000
    ctx.set_module_output(
        "island.resident",
        ResidentFulfillmentResult(
            enabled=True,
            submitted_count=1,
            refreshed_count=1,
            orders_completed_today=12,
            daily_cap=40,
            next_due_at_ms=now_ms + 150_000,
            records=(
                ResidentOrderRecord(slot_index=0, items=(("衣服", 12, 2),), submitted=True, state="submitted"),
                ResidentOrderRecord(slot_index=1, items=(("小麦", 50, 2),), submitted=False, skipped_reason="skip_crop_order", state="refreshed"),
                ResidentOrderRecord(slot_index=2, items=(), submitted=False, skipped_reason="refresh_cooldown", state="cooldown", refresh_at_ms=now_ms + 140_000),
            ),
        ),
    )
    card = build_resident_card(ctx)
    by_state = {o["stateName"]: o for o in card.overview["orders"]}
    assert set(by_state.keys()) == {"已交付", "已刷新", "冷却中"}
    assert by_state["已交付"]["refreshAt"] is None
    assert by_state["已刷新"]["refreshAt"] is None
    assert by_state["冷却中"]["refreshAt"] == now_ms + 140_000
    assert any(s["label"] == "下次唤醒" and s["value"] != "--" for s in card.header_stats)
