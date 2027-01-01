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
    assert "非秒产" in field["tooltip"]
    assert "秒产" in field["tooltip"]
    assert "豁免" in field["tooltip"]


def test_schema_and_projector_default_order_reward_true_and_native_daily_cap_40() -> None:
    """ADR-0038 / #327：自动领取进度奖励默认开启，游戏原生默认每日上限为 40，更低正数 dailyCap 生效截断。"""
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    assert cfg["island"]["resident"]["orderReward"] is True
    assert cfg["island"]["resident"]["dailyCap"] == 0

    proj = project_scheduling_config(cfg)
    assert proj.resident.order_reward is True
    assert proj.resident.daily_cap == 0
    assert proj.resident.effective_daily_cap == 40

    # 未显式传 orderReward 时投影器默认也应为 True；显式 False 时尊重关闭
    cfg_omitted = assets.clone_default_desired_config()
    cfg_omitted["island"]["resident"].pop("orderReward", None)
    assert project_scheduling_config(cfg_omitted).resident.order_reward is True

    cfg_off = assets.clone_default_desired_config()
    cfg_off["island"]["resident"]["orderReward"] = False
    assert project_scheduling_config(cfg_off).resident.order_reward is False

    # 更低正数 dailyCap（如 15）生效截断；>= 40 或 0 均对齐游戏原生最高 40
    for configured, expected_effective in ((0, 40), (15, 15), (40, 40), (60, 40)):
        c = assets.clone_default_desired_config()
        c["island"]["resident"]["dailyCap"] = configured
        p = project_scheduling_config(c)
        assert p.resident.daily_cap == configured
        assert p.resident.effective_daily_cap == expected_effective

    all_fields = [
        f
        for tab in assets.schema["tabs"]
        for grp in tab["groups"]
        for f in grp["fields"]
    ]
    reward_field = next(f for f in all_fields if f.get("path") == "island.resident.orderReward")
    assert reward_field["default"] is True
    assert reward_field["tooltip"]

    cap_field = next(f for f in all_fields if f.get("path") == "island.resident.dailyCap")
    assert cap_field["default"] == 0
    assert "40" in cap_field["tooltip"]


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
    res_cfg = proj.resident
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


@pytest.mark.asyncio
async def test_resident_multistage_progress_upward_calibration_and_intermediate_milestone_advance(
    tmp_path: Path,
) -> None:
    """端到端主接缝（ADR-0038 / #327）：
    1. 玩家手动先交 4 单（本地台账为 0，顶部显示 `4/5`），进场后本地每日台账按顶部 X 向上校准至 4；
    2. 开启默认 `orderReward=True` 且 `dailyCap=0`（默认 40 上限），提交第 5 单达 `5/5`（M=5 < 40）时
       绝不误判当日完成，自动点击亮红外卖袋领奖、幂等关闭「恭喜获得」推进至下一阶段 `5/10`；
    3. 推进至 `5/10` 后继续循环交付第 6 单（`6/10`）并免费刷新其余槽位直至 4 槽冷却退出（`WAITING_SCHEDULE`）；
    4. 「居民需求」卡片头部准确投射当前阶段进度 `6/10` 与今日累计 `6/40`。
    """
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_congrats = _make_congrats_frame()

    stage_targets = (5, 10, 20, 30, 40)
    state: dict[str, Any] = {
        "screen": "hud",
        "active_tab": 0,
        "panel_x": 4,  # 玩家手动先交 4 单，本地台账为 0
        "stage_idx": 0,  # 当前阶段目标 M = 5
        "bag_ready": False,
        "bag_claimed": 0,
        "submits": 0,
        "tab_cooldown": {0: None, 1: None, 2: None, 3: None},
        "seq": 0,
    }

    def _cur_stage_m() -> int:
        return stage_targets[min(state["stage_idx"], len(stage_targets) - 1)]

    start_ms = 1_765_630_000_000
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "audit_stage.jsonl"),
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        seq = state["seq"]
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
        if state["screen"] == "congrats":
            return CapturedFrame(
                f_congrats, base.timestamp_s, f"congrats_{seq}", base.geometry, False
            )
        t = state["active_tab"]
        if state["tab_cooldown"][t] is not None:
            img = _make_resident_frame(
                store, active_tab=t, btn_mode="cooldown", milestone_red=bool(state["bag_ready"])
            )
            return CapturedFrame(img, base.timestamp_s, f"cd_t{t}_{seq}", base.geometry, False)
        # Tab 0 放 2 个可交单（第 5 单触达 5/5 亮红外卖袋，第 6 单推进 6/10 后第 3 笔低于阈值走刷新）；
        # Tab 1..3 直接低于阈值走免费刷新进入冷却
        can_pay = (t == 0 and state["submits"] < 2)
        img = _make_resident_frame(
            store,
            active_tab=t,
            btn_mode="green",
            milestone_red=bool(state["bag_ready"]),
            slot_count=1,
            item_names=("衣服",),
        )
        tag = f"pay_{state['submits']}" if can_pay else f"low_t{t}"
        return CapturedFrame(img, base.timestamp_s, f"{tag}_bag{int(state['bag_ready'])}_{seq}", base.geometry, False)

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
            state["active_tab"] = 0
        elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
            state["active_tab"] = int(label.rsplit("_", 1)[-1])
            state["screen"] = "plaza"
        elif "resident:submit_tab_" in label:
            state["submits"] += 1
            state["panel_x"] += 1
            if state["panel_x"] >= _cur_stage_m():
                state["bag_ready"] = True
            state["screen"] = "plaza"
        elif "resident:claim_milestone_" in label:
            state["bag_claimed"] += 1
            state["bag_ready"] = False
            if state["stage_idx"] + 1 < len(stage_targets):
                state["stage_idx"] += 1
            state["screen"] = "congrats"
        elif "resident:dismiss_milestone_congrats" in label:
            state["screen"] = "plaza"
        elif "resident:free_refresh_tab_" in label:
            t = state["active_tab"]
            state["tab_cooldown"][t] = f"{2 + t}分10秒"
            nxt = next((i for i in range(4) if state["tab_cooldown"][i] is None), t)
            state["active_tab"] = nxt
            state["screen"] = "plaza"
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if state["screen"] == "congrats":
            return [OcrLine("恭喜获得", 0.99)] if roi_name == "resident_congrats_title" else []
        if state["screen"] != "plaza":
            return []
        t = state["active_tab"]
        if roi_name == "resident_plaza_title":
            return [
                OcrLine("今日满足需求:", 0.95),
                OcrLine(f"{state['panel_x']}/{_cur_stage_m()}", 0.99),
            ]
        cd_text = state["tab_cooldown"][t]
        if cd_text is not None:
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine(cd_text, 0.99)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("立即完成", 0.99)]
            return []
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_refresh_label":
            return [OcrLine("刷新", 0.99)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("满足TA", 0.99)]
        if roi_name == "resident_fraction_row":
            if t == 0 and state["submits"] < 2:
                return [OcrLine(f"{30 - state['submits'] * 2}/2", 0.99, bbox=(300, 18, 360, 46))]
            return [OcrLine("11/2", 0.99, bbox=(300, 18, 360, 46))]
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    # 不显式设置 orderReward，验证默认开启 True 且 dailyCap=0 对齐默认 40 上限
    assert cfg["island"]["resident"]["orderReward"] is True
    assert cfg["island"]["resident"]["dailyCap"] == 0

    db_store = StateStore(tmp_path / "resident_multistage.db")
    acc = db_store.create_account(
        nickname="多阶段推进测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-ms",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(db_store)
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-ms",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=sink,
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
    # 中间阶段 5/5 领奖推进至 5/10 后继续提交第 6 单并刷新，绝不误判为 FINISHED_DAILY
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert state["submits"] == 2
    assert state["bag_claimed"] == 1
    assert (state["panel_x"], _cur_stage_m()) == (6, 10)
    assert state["screen"] == "hud"

    # 本地每日台账已从 0 校准至 4，再加 2 笔交付 = 6
    persisted = db_store.get_real_engine_daily_ledger(int(acc["id"]), now_ms=start_ms)
    assert persisted["residentOrdersCompleted"] == 6

    # 「居民需求」卡片头部准确投射当前阶段进度 `6/10` 与今日累计 `6/40`
    card = mod.build_card(ctx)
    stats_by_label = {s["label"]: s["value"] for s in card.header_stats}
    assert stats_by_label["今日已交"] == "6/40"
    assert stats_by_label["阶段进度"] == "6/10"
    assert stats_by_label["本轮交付"] == "2 单"
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_resident_40_40_claims_final_reward_then_finishes_daily_and_resets_next_day(
    tmp_path: Path,
) -> None:
    """端到端主接缝（ADR-0038 / #327）：
    1. `dailyCap=0`（默认 40 上限）+ 默认 `orderReward=True`：进场校准 `39/40`，交付第 40 单达 `40/40` 后，
       先检测并领完 40 档亮红最终额外奖励、关闭「恭喜获得」，再返回 `FINISHED_DAILY`、清空残留需求行与冷却；
    2. 当日重复 `evaluate_eligibility` 保持 `FINISHED_DAILY` 不再进场，跨自然日（次日 `Asia/Shanghai` 0 点后）恢复 `RUNNABLE`；
    3. 负向边界：`orderReward=False` 时不点外卖袋仍正常 `FINISHED_DAILY`；`orderReward=True` 但 40 档外卖袋未消红时绝不误判 `FINISHED_DAILY`。
    """
    from backend.engine.core.contracts import EligibilityView, FinishScope
    from backend.engine.mock_engine import format_shanghai_day

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_congrats = _make_congrats_frame()

    # 2025-12-13 10:00:00 Asia/Shanghai
    day1_ms = 1_765_591_200_000
    day1_key = format_shanghai_day(day1_ms)
    day2_ms = day1_ms + 86_400_000
    day2_key = format_shanghai_day(day2_ms)
    assert day1_key != day2_key

    async def _run_case(
        *,
        case_name: str,
        order_reward: bool,
        bag_sticks_red: bool,
    ) -> dict[str, Any]:
        state: dict[str, Any] = {
            "screen": "hud",
            "panel_x": 39,
            "bag_ready": False,
            "bag_claimed": 0,
            "submits": 0,
            "seq": 0,
        }
        bundle = build_offline_platform_ports(
            frames=[("hud", f_hud)],
            template_store=store,
            jitter_scale=0.0,
            start_wall_ms=day1_ms,
            context_audit_sink=JsonlContextClickAuditLog(tmp_path / f"audit_{case_name}.jsonl"),
        )
        orig_capture = bundle.window.capture_frame
        orig_click = bundle.raw_input.click

        def _capture() -> CapturedFrame:
            base = orig_capture()
            state["seq"] += 1
            seq = state["seq"]
            if state["screen"] == "hud":
                return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
            if state["screen"] == "congrats":
                return CapturedFrame(
                    f_congrats, base.timestamp_s, f"congrats_{seq}", base.geometry, False
                )
            img = _make_resident_frame(
                store,
                active_tab=0,
                btn_mode="green",
                milestone_red=bool(state["bag_ready"]),
                slot_count=1,
                item_names=("衣服",),
            )
            return CapturedFrame(
                img,
                base.timestamp_s,
                f"p40_{state['panel_x']}_bag{int(state['bag_ready'])}_{seq}",
                base.geometry,
                False,
            )

        def _click(
            x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
        ) -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "resident:open_plaza" in label:
                state["screen"] = "plaza"
            elif "resident:submit_tab_" in label:
                state["submits"] += 1
                state["panel_x"] = 40
                state["bag_ready"] = True
                state["screen"] = "plaza"
            elif "resident:claim_milestone_" in label:
                state["bag_claimed"] += 1
                if not bag_sticks_red:
                    state["bag_ready"] = False
                    state["screen"] = "congrats"
                else:
                    # 模拟点击无响应，外卖袋依旧亮红
                    state["screen"] = "plaza"
            elif "resident:dismiss_milestone_congrats" in label:
                state["screen"] = "plaza"
            elif "resident:close_plaza" in label:
                state["screen"] = "hud"

        bundle.window.capture_frame = _capture  # type: ignore[method-assign]
        bundle.raw_input.click = _click  # type: ignore[method-assign]

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            if state["screen"] == "congrats":
                return [OcrLine("恭喜获得", 0.99)] if roi_name == "resident_congrats_title" else []
            if state["screen"] != "plaza":
                return []
            if roi_name == "resident_plaza_title":
                return [OcrLine("今日满足需求:", 0.95), OcrLine(f"{state['panel_x']}/40", 0.99)]
            if roi_name == "resident_order_header":
                return [OcrLine("居民需求", 0.99)]
            if roi_name == "resident_fraction_row":
                return [OcrLine("40/2", 0.99, bbox=(300, 18, 360, 46))]
            return []

        bundle.ocr._resolver = _ocr

        mod = IslandResidentModule()
        reg = ModuleRegistry([mod])
        cfg = load_static_asset_bundle().clone_default_desired_config()
        cfg["island"]["resident"]["enabled"] = True
        cfg["island"]["resident"]["dailyCap"] = 0
        cfg["island"]["resident"]["orderReward"] = order_reward

        db_store = StateStore(tmp_path / f"res_40_{case_name}.db")
        acc = db_store.create_account(
            nickname=f"满40停跑_{case_name}",
            channel="wechat",
            server_name="1区",
            server_no="1",
            account_code=f"res40-{case_name}",
            sort_order=1,
            engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
            default_desired_config=cfg,
            default_card_prefs={},
        )
        aid = int(acc["id"])
        db_store.update_module_cooldowns(
            aid,
            "island.resident",
            {"refresh_next_due_at": day1_ms - 10_000},
            now_ms=day1_ms,
        )
        demand_table = ModuleDemandTable()
        demand_table.set_demands("island.resident:deliver", {"木板": 5}, demand_source="resident")
        proj = project_scheduling_config(cfg, module_registry=reg)
        ctx = CycleContext.for_snapshot(
            account_id=aid,
            epoch=f"ep-40-{case_name}",
            desired_config=cfg,
            projection=proj,
            sink=EngineSink(db_store),
            ports=bundle.ports,
            ledger=SharedResourceLedger(),
            demand_table=demand_table,
        )
        ctx.post_click_settle_s = 0.0
        unit = mod.task_units()[0]
        report = await StandaloneTaskRunner(registry=reg).run_task_unit(unit, ctx, no_deps=True)
        bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
        return {
            "state": state,
            "report": report,
            "db_store": db_store,
            "aid": aid,
            "cfg": cfg,
            "proj": proj,
            "ctx": ctx,
            "unit": unit,
            "mod": mod,
            "demand_table": demand_table,
        }

    # Case 1：默认 orderReward=True，40/40 先领完终奖 -> FINISHED_DAILY -> 同日不重入 -> 次日重置 RUNNABLE
    r_ok = await _run_case(case_name="default_reward", order_reward=True, bag_sticks_red=False)
    assert r_ok["report"].ok is True
    out_ok = r_ok["report"].pipeline_report.outcome
    ev_ok = r_ok["report"].pipeline_report.evidence
    assert out_ok.status is TaskOutcomeStatus.COMPLETED
    assert out_ok.finish_scope is FinishScope.DAILY
    assert ev_ok.daily_exhaustion is not None
    assert ev_ok.daily_exhaustion.current_count == 40
    assert ev_ok.daily_exhaustion.daily_cap == 40
    assert r_ok["state"]["submits"] == 1
    assert r_ok["state"]["bag_claimed"] == 1
    assert r_ok["state"]["screen"] == "hud"
    assert not r_ok["demand_table"].has_source("island.resident:deliver")
    assert "refresh_next_due_at" not in r_ok["db_store"].get_module_cooldowns(
        r_ok["aid"], "island.resident"
    )

    card_ok = r_ok["mod"].build_card(r_ok["ctx"])
    stats_ok = {s["label"]: s["value"] for s in card_ok.header_stats}
    assert stats_ok["今日已交"] == "40/40"
    assert stats_ok["阶段进度"] == "40/40"
    assert stats_ok["下次唤醒"] == "明日 0 点"

    # 同日重复评估保持 FINISHED_DAILY，不再进场
    dl_day1 = r_ok["db_store"].get_real_engine_daily_ledger(r_ok["aid"], now_ms=day1_ms + 60_000)
    assert dl_day1["residentOrdersCompleted"] == 40
    elig_same_day = r_ok["unit"].evaluate_eligibility(
        EligibilityView(
            account_id=r_ok["aid"],
            epoch="ep-same-day",
            now_ms=day1_ms + 60_000,
            day_key=day1_key,
            desired_config=r_ok["cfg"],
            projection=r_ok["proj"],
            daily_ledger=dl_day1,
            runtime_state=r_ok["ctx"].runtime_state,
        )
    )
    assert elig_same_day.status is TaskEligibilityStatus.FINISHED_DAILY

    # 跨自然日后每日台账归零，评估恢复 RUNNABLE
    dl_day2 = r_ok["db_store"].get_real_engine_daily_ledger(r_ok["aid"], now_ms=day2_ms)
    assert dl_day2["residentOrdersCompleted"] == 0
    elig_next_day = r_ok["unit"].evaluate_eligibility(
        EligibilityView(
            account_id=r_ok["aid"],
            epoch="ep-next-day",
            now_ms=day2_ms,
            day_key=day2_key,
            desired_config=r_ok["cfg"],
            projection=r_ok["proj"],
            daily_ledger=dl_day2,
            runtime_state=r_ok["ctx"].runtime_state,
        )
    )
    assert elig_next_day.status is TaskEligibilityStatus.RUNNABLE

    # Case 2：用户显式关闭 orderReward=False，达 40/40 不点外卖袋仍直接 FINISHED_DAILY
    r_off = await _run_case(case_name="reward_off", order_reward=False, bag_sticks_red=False)
    assert r_off["report"].ok is True
    assert r_off["report"].pipeline_report.outcome.finish_scope is FinishScope.DAILY
    assert r_off["state"]["bag_claimed"] == 0

    # Case 3：orderReward=True 且 40 档最终外卖袋点击后仍亮红未领走，绝不误判 FINISHED_DAILY
    r_stuck = await _run_case(case_name="bag_stuck", order_reward=True, bag_sticks_red=True)
    assert r_stuck["report"].ok is True
    assert r_stuck["report"].pipeline_report.outcome.finish_scope is FinishScope.CYCLE
    assert r_stuck["state"]["bag_claimed"] >= 1
    elig_retry = r_stuck["unit"].evaluate_eligibility(
        EligibilityView(
            account_id=r_stuck["aid"],
            epoch="ep-retry-bag",
            now_ms=day1_ms + 10_000,
            day_key=day1_key,
            desired_config=r_stuck["cfg"],
            projection=r_stuck["proj"],
            daily_ledger=r_stuck["db_store"].get_real_engine_daily_ledger(
                r_stuck["aid"], now_ms=day1_ms + 10_000
            ),
            runtime_state=r_stuck["ctx"].runtime_state,
        )
    )
    assert elig_retry.status is TaskEligibilityStatus.RUNNABLE


@pytest.mark.asyncio
async def test_resident_custom_lower_daily_cap_stops_early_and_projects_card_header(
    tmp_path: Path,
) -> None:
    """端到端主接缝（ADR-0038 / #327）：用户配置更低正数 `dailyCap=15`（< 40）时按 15 提前停跑，并准确投射卡片头部。"""
    from backend.engine.core.contracts import EligibilityView, FinishScope
    from backend.engine.mock_engine import format_shanghai_day

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    day1_ms = 1_765_591_200_000
    day1_key = format_shanghai_day(day1_ms)
    day2_ms = day1_ms + 86_400_000
    day2_key = format_shanghai_day(day2_ms)

    state: dict[str, Any] = {"screen": "hud", "panel_x": 14, "submits": 0, "seq": 0}
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=day1_ms,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "audit_cap15.jsonl"),
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        seq = state["seq"]
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
        img = _make_resident_frame(
            store, active_tab=0, btn_mode="green", milestone_red=False, slot_count=1, item_names=("衣服",)
        )
        return CapturedFrame(
            img, base.timestamp_s, f"cap15_{state['panel_x']}_{seq}", base.geometry, False
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
        elif "resident:submit_tab_" in label:
            state["submits"] += 1
            state["panel_x"] += 1
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if state["screen"] != "plaza":
            return []
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求:", 0.95), OcrLine(f"{state['panel_x']}/20", 0.99)]
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_fraction_row":
            return [OcrLine("40/2", 0.99, bbox=(300, 18, 360, 46))]
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["dailyCap"] = 15

    db_store = StateStore(tmp_path / "resident_cap15.db")
    acc = db_store.create_account(
        nickname="自定义上限15测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-cap15",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    demand_table = ModuleDemandTable()
    demand_table.set_demands("island.resident:deliver", {"衣服": 3}, demand_source="resident")
    proj = project_scheduling_config(cfg, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-cap15",
        desired_config=cfg,
        projection=proj,
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=demand_table,
    )
    ctx.post_click_settle_s = 0.0
    unit = mod.task_units()[0]
    report = await StandaloneTaskRunner(registry=reg).run_task_unit(unit, ctx, no_deps=True)

    assert report.ok is True
    out = report.pipeline_report.outcome
    ev = report.pipeline_report.evidence
    assert out.status is TaskOutcomeStatus.COMPLETED
    assert out.finish_scope is FinishScope.DAILY
    assert ev.daily_exhaustion is not None
    assert ev.daily_exhaustion.current_count == 15
    assert ev.daily_exhaustion.daily_cap == 15
    assert state["submits"] == 1
    assert state["screen"] == "hud"
    assert not demand_table.has_source("island.resident:deliver")

    card = mod.build_card(ctx)
    stats = {s["label"]: s["value"] for s in card.header_stats}
    assert stats["今日已交"] == "15/15"
    assert stats["阶段进度"] == "15/20"
    assert stats["下次唤醒"] == "明日 0 点"

    # 同日复评保持 FINISHED_DAILY，跨日恢复 RUNNABLE
    dl1 = db_store.get_real_engine_daily_ledger(aid, now_ms=day1_ms + 30_000)
    assert dl1["residentOrdersCompleted"] == 15
    assert (
        unit.evaluate_eligibility(
            EligibilityView(
                account_id=aid,
                epoch="ep-cap15-same",
                now_ms=day1_ms + 30_000,
                day_key=day1_key,
                desired_config=cfg,
                projection=proj,
                daily_ledger=dl1,
                runtime_state=ctx.runtime_state,
            )
        ).status
        is TaskEligibilityStatus.FINISHED_DAILY
    )
    dl2 = db_store.get_real_engine_daily_ledger(aid, now_ms=day2_ms)
    assert (
        unit.evaluate_eligibility(
            EligibilityView(
                account_id=aid,
                epoch="ep-cap15-next",
                now_ms=day2_ms,
                day_key=day2_key,
                desired_config=cfg,
                projection=proj,
                daily_ledger=dl2,
                runtime_state=ctx.runtime_state,
            )
        ).status
        is TaskEligibilityStatus.RUNNABLE
    )
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_resident_enter_already_40_40_calibrates_claims_final_bag_and_finishes_daily(
    tmp_path: Path,
) -> None:
    """玩家手动已在游戏内打满 40/40 且留有未领亮红终奖（本地台账仍为 0）：进场向上校准至 40，先领完终奖再 FINISHED_DAILY。"""
    from backend.engine.core.contracts import FinishScope

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_congrats = _make_congrats_frame()
    start_ms = 1_765_591_200_000

    state: dict[str, Any] = {
        "screen": "hud",
        "bag_ready": True,
        "bag_claimed": 0,
        "submits": 0,
        "seq": 0,
    }
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "audit_enter40.jsonl"),
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        seq = state["seq"]
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
        if state["screen"] == "congrats":
            return CapturedFrame(
                f_congrats, base.timestamp_s, f"congrats_{seq}", base.geometry, False
            )
        img = _make_resident_frame(
            store,
            active_tab=0,
            btn_mode="green",
            milestone_red=bool(state["bag_ready"]),
            slot_count=1,
            item_names=("衣服",),
        )
        return CapturedFrame(
            img, base.timestamp_s, f"e40_bag{int(state['bag_ready'])}_{seq}", base.geometry, False
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
        elif "resident:submit_tab_" in label:
            state["submits"] += 1
        elif "resident:claim_milestone_" in label:
            state["bag_claimed"] += 1
            state["bag_ready"] = False
            state["screen"] = "congrats"
        elif "resident:dismiss_milestone_congrats" in label:
            state["screen"] = "plaza"
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if state["screen"] == "congrats":
            return [OcrLine("恭喜获得", 0.99)] if roi_name == "resident_congrats_title" else []
        if state["screen"] != "plaza":
            return []
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求:", 0.95), OcrLine("40/40", 0.99)]
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_fraction_row":
            return [OcrLine("40/2", 0.99, bbox=(300, 18, 360, 46))]
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True

    db_store = StateStore(tmp_path / "resident_enter40.db")
    acc = db_store.create_account(
        nickname="进场已40测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-e40",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    demand_table = ModuleDemandTable()
    demand_table.set_demands("island.resident:deliver", {"木板": 2}, demand_source="resident")
    ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-e40",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=demand_table,
    )
    ctx.post_click_settle_s = 0.0

    report = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert report.ok is True
    out = report.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.COMPLETED
    assert out.finish_scope is FinishScope.DAILY
    assert out.made_progress is True
    assert state["submits"] == 0
    assert state["bag_claimed"] == 1
    assert state["screen"] == "hud"
    assert not demand_table.has_source("island.resident:deliver")
    assert db_store.get_real_engine_daily_ledger(aid, now_ms=start_ms)["residentOrdersCompleted"] == 40
    card = mod.build_card(ctx)
    stats = {s["label"]: s["value"] for s in card.header_stats}
    assert stats["今日已交"] == "40/40"
    assert stats["阶段进度"] == "40/40"
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_resident_final_reward_pending_persists_across_restart_config_reload_and_expires_next_day(
    tmp_path: Path,
) -> None:
    """终奖待领标记 `final_reward_pending_day` 持久化入 SQLite：跨重启保留、配置热更不抹除、跨自然日自动失效、领完后清理。"""
    from backend.engine.core.contracts import EligibilityView, FinishScope
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island._resident_card import (
        RESIDENT_FINAL_REWARD_PENDING_DAY_KEY,
        is_resident_final_reward_pending,
    )

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_congrats = _make_congrats_frame()
    day1_ms = 1_765_591_200_000
    day1_key = format_shanghai_day(day1_ms)
    day2_ms = day1_ms + 86_400_000
    day2_key = format_shanghai_day(day2_ms)

    state: dict[str, Any] = {
        "screen": "hud",
        "bag_ready": True,
        "bag_sticks_red": True,
        "seq": 0,
    }
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=day1_ms,
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        seq = state["seq"]
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
        if state["screen"] == "congrats":
            return CapturedFrame(
                f_congrats, base.timestamp_s, f"congrats_{seq}", base.geometry, False
            )
        img = _make_resident_frame(
            store,
            active_tab=0,
            btn_mode="cooldown",
            milestone_red=bool(state["bag_ready"]),
        )
        return CapturedFrame(
            img, base.timestamp_s, f"p40_bag{int(state['bag_ready'])}_{seq}", base.geometry, False
        )

    def _click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
        elif "resident:claim_milestone_" in label:
            if not state["bag_sticks_red"]:
                state["bag_ready"] = False
                state["screen"] = "congrats"
        elif "resident:dismiss_milestone_congrats" in label:
            state["screen"] = "plaza"
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if state["screen"] == "congrats":
            return [OcrLine("恭喜获得", 0.99)] if roi_name == "resident_congrats_title" else []
        if state["screen"] != "plaza":
            return []
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求: 40/40", 0.99)]
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["dailyCap"] = 0
    cfg["island"]["resident"]["orderReward"] = True
    proj = project_scheduling_config(cfg, module_registry=reg)

    db_store = StateStore(tmp_path / "res_final_pending_persist.db")
    acc = db_store.create_account(
        nickname="终奖持久化测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-fp",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-fp-1",
        desired_config=cfg,
        projection=proj,
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=ModuleDemandTable(),
    )
    ctx.post_click_settle_s = 0.0
    unit = mod.task_units()[0]

    # 1. 首轮 40/40 外卖袋点击后仍亮红 -> 返回 CYCLE 且持久化 final_reward_pending_day 至 SQLite
    rep1 = await StandaloneTaskRunner(registry=reg).run_task_unit(unit, ctx, no_deps=True)
    assert rep1.ok is True
    assert rep1.pipeline_report.outcome.finish_scope is FinishScope.CYCLE
    persisted_cds = db_store.get_module_cooldowns(aid, "island.resident")
    assert persisted_cds.get(RESIDENT_FINAL_REWARD_PENDING_DAY_KEY) == int(day1_key.replace("-", ""))

    # 2. 模拟跨进程冷启动：仅从 SQLite 重新读取 runtime_state（无内存 residentCooldownSnapshot）
    cold_rt = db_store.get_real_engine_runtime_state(aid)
    assert "residentCooldownSnapshot" not in cold_rt
    assert is_resident_final_reward_pending(
        cold_rt, day_key=day1_key, order_reward_enabled=True
    ) is True
    dl_day1 = db_store.get_real_engine_daily_ledger(aid, now_ms=day1_ms + 10_000)
    assert dl_day1["residentOrdersCompleted"] == 40
    elig_cold = unit.evaluate_eligibility(
        EligibilityView(
            account_id=aid,
            epoch="ep-fp-cold",
            now_ms=day1_ms + 10_000,
            day_key=day1_key,
            desired_config=cfg,
            projection=proj,
            daily_ledger=dl_day1,
            runtime_state=cold_rt,
        )
    )
    assert elig_cold.status is TaskEligibilityStatus.RUNNABLE

    # 3. 写入刷新冷却后触发配置热更 on_config_changed：仅清除刷新冷却，绝不抹除 final_reward_pending_day
    await ctx.update_module_cooldowns(
        "island.resident", {"refresh_next_due_at": day1_ms + 300_000}
    )
    await unit.on_config_changed(ctx)
    cds_after_hot = db_store.get_module_cooldowns(aid, "island.resident")
    assert "refresh_next_due_at" not in cds_after_hot
    assert cds_after_hot.get(RESIDENT_FINAL_REWARD_PENDING_DAY_KEY) == int(day1_key.replace("-", ""))
    assert is_resident_final_reward_pending(
        ctx.runtime_state, day_key=day1_key, order_reward_enabled=True
    ) is True
    elig_hot = unit.evaluate_eligibility(
        EligibilityView(
            account_id=aid,
            epoch="ep-fp-hot",
            now_ms=day1_ms + 5_000,
            day_key=day1_key,
            desired_config=cfg,
            projection=proj,
            daily_ledger=dl_day1,
            runtime_state=ctx.runtime_state,
        )
    )
    assert elig_hot.status is TaskEligibilityStatus.RUNNABLE

    # 4. 跨自然日自动失效：昨日标记对次日无效
    assert is_resident_final_reward_pending(
        cold_rt, day_key=day2_key, order_reward_enabled=True
    ) is False

    # 5. 次轮进场成功领走终奖 -> 返回 FINISHED_DAILY 并清除持久化 final_reward_pending_day
    state["bag_sticks_red"] = False
    rep2 = await StandaloneTaskRunner(registry=reg).run_task_unit(unit, ctx, no_deps=True)
    assert rep2.ok is True
    assert rep2.pipeline_report.outcome.finish_scope is FinishScope.DAILY
    assert RESIDENT_FINAL_REWARD_PENDING_DAY_KEY not in db_store.get_module_cooldowns(
        aid, "island.resident"
    )
    assert is_resident_final_reward_pending(
        ctx.runtime_state, day_key=day1_key, order_reward_enabled=True
    ) is False


@pytest.mark.asyncio
async def test_resident_native_cap_requires_stage_target_m_gte_40_before_finishing_daily(
    tmp_path: Path,
) -> None:
    """原生 40 上限（dailyCap=0）下，若阶段目标 M < 40（如 40/20），绝不误判为当日完成 FINISHED_DAILY。"""
    from backend.engine.core.contracts import FinishScope

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_591_200_000
    state: dict[str, Any] = {"screen": "hud", "active_tab": 0, "seq": 0}
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        seq = state["seq"]
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
        img = _make_resident_frame(
            store,
            active_tab=state["active_tab"],
            btn_mode="cooldown",
            milestone_red=False,
        )
        return CapturedFrame(img, base.timestamp_s, f"cd_m20_{seq}", base.geometry, False)

    def _click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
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
            # 模拟阶段目标仍为 M=20 < 40（尚未进入 40 最终阶段）
            return [OcrLine("今日满足需求: 40/20", 0.99)]
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
        if roi_name == "resident_cooldown_timer":
            return [OcrLine("3分00秒", 0.99)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("立即完成", 0.99)]
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["dailyCap"] = 0
    cfg["island"]["resident"]["orderReward"] = False

    db_store = StateStore(tmp_path / "res_m_lt_40.db")
    acc = db_store.create_account(
        nickname="阶段目标小于40测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-mlt40",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-mlt40",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=ModuleDemandTable(),
    )
    ctx.post_click_settle_s = 0.0

    rep = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert rep.ok is True
    assert rep.pipeline_report.outcome.finish_scope is not FinishScope.DAILY
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE


@pytest.mark.asyncio
async def test_resident_exit_cooldown_scan_syncs_stale_cur_tab_on_last_dirty_slot_auto_jump(
    tmp_path: Path,
) -> None:
    """末个脏槽免费刷新后若 UI 自动跳签至非脏槽，退出前 4 槽冷却扫描须同步真实 active_tab，绝不错位归属或漏扫。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_640_000_000

    # Tab 0/1/2 初始就在长冷却，Tab 3 是最后一个脏槽；Tab 3 免费刷新后自身进入 1分00秒 最短冷却，
    # 且模拟游戏自动把当前激活页签跳回到非脏槽 Tab 0（8分00秒）
    state: dict[str, Any] = {
        "screen": "hud",
        "active_tab": 0,
        "tab_cooldown": {
            0: "8分00秒",
            1: "7分00秒",
            2: "6分00秒",
            3: None,
        },
        "seq": 0,
    }

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "audit_cur_tab.jsonl"),
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        seq = state["seq"]
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
        t = state["active_tab"]
        if state["tab_cooldown"][t] is not None:
            img = _make_resident_frame(store, active_tab=t, btn_mode="cooldown")
            return CapturedFrame(img, base.timestamp_s, f"cd_t{t}_{seq}", base.geometry, False)
        img = _make_resident_frame(
            store,
            active_tab=t,
            btn_mode="green",
            slot_count=1,
            item_names=("衣服",),
        )
        return CapturedFrame(img, base.timestamp_s, f"norm_t{t}_{seq}", base.geometry, False)

    def _click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
            state["active_tab"] = 0
        elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
            state["active_tab"] = int(label.rsplit("_", 1)[-1])
        elif "resident:free_refresh_tab_" in label:
            t = state["active_tab"]
            assert t == 3
            state["tab_cooldown"][3] = "1分00秒"
            # 关键触发：末个脏槽刷新后 UI 自动跳签回非脏槽 Tab 0
            state["active_tab"] = 0
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if state["screen"] != "plaza":
            return []
        t = state["active_tab"]
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求: 12/40", 0.99)]
        cd_text = state["tab_cooldown"][t]
        if cd_text is not None:
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine(cd_text, 0.99)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("立即完成", 0.99)]
            return []
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_refresh_label":
            return [OcrLine("刷新", 0.99)]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("奖励:", 0.95)]
        if roi_name == "resident_cooldown_timer":
            return [OcrLine("居民需求", 0.95)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("满足TA", 0.99)]
        if roi_name == "resident_fraction_row":
            # owned=5, need=2 -> 剩余 3 < threshold 10 -> 触发免费刷新
            return [OcrLine("5/2", 0.99, bbox=(300, 18, 360, 46))]
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["orderReward"] = False
    cfg["island"]["resident"]["stockThreshold"] = 10

    db_store = StateStore(tmp_path / "res_cur_tab_sync.db")
    acc = db_store.create_account(
        nickname="退出扫描对齐测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-curtab",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-curtab",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=ModuleDemandTable(),
    )
    ctx.post_click_settle_s = 0.0

    rep = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert rep.ok is True
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE

    mod_out = ctx.get_module_output("island.resident")
    assert mod_out is not None
    # 精确核验 4 个槽各自归属真实冷却时长，绝不错位、绝不漏扫最短槽 Tab 3 (60s)
    assert mod_out.slot_refresh_at_ms == {
        0: start_ms + 480_000,
        1: start_ms + 420_000,
        2: start_ms + 360_000,
        3: start_ms + 60_000,
    }
    assert mod_out.next_due_at_ms == start_ms + 60_000 + 10_000


@pytest.mark.asyncio
async def test_resident_shortage_modal_remediation_refresh_requires_transition_verification_and_emits_evidence(
    tmp_path: Path,
) -> None:
    """缺货弹窗兜底补救免费刷新必须经过正交界面跃迁验真并产出 ActionEvidence，且无跃迁时严禁虚报刷新。"""
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_650_000_000

    async def _run_shortage_remediation_case(*, refresh_transitions: bool) -> dict[str, Any]:
        state: dict[str, Any] = {
            "screen": "hud",
            "active_tab": 0,
            "shortage_open": False,
            "tab_cooldown": {
                0: None,
                1: "4分00秒",
                2: "5分00秒",
                3: "6分00秒",
            },
            "seq": 0,
        }
        bundle = build_offline_platform_ports(
            frames=[("hud", f_hud)],
            template_store=store,
            jitter_scale=0.0,
            start_wall_ms=start_ms,
            context_audit_sink=JsonlContextClickAuditLog(
                tmp_path / f"audit_shortage_{int(refresh_transitions)}.jsonl"
            ),
        )
        orig_capture = bundle.window.capture_frame
        orig_click = bundle.raw_input.click

        f_shortage = np.full((REF_WIN_H, REF_WIN_W, 3), (42, 46, 56), dtype=np.uint8)
        _paste_anchor(f_shortage, store, "shortage_modal_close_x")

        def _capture() -> CapturedFrame:
            base = orig_capture()
            state["seq"] += 1
            seq = state["seq"]
            if state["screen"] == "hud":
                return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
            if state["shortage_open"]:
                return CapturedFrame(
                    f_shortage, base.timestamp_s, f"shortage_{seq}", base.geometry, False
                )
            t = state["active_tab"]
            if state["tab_cooldown"][t] is not None:
                img = _make_resident_frame(store, active_tab=t, btn_mode="cooldown")
                return CapturedFrame(img, base.timestamp_s, f"cd_t{t}_{seq}", base.geometry, False)
            img = _make_resident_frame(
                store,
                active_tab=t,
                btn_mode="green",
                slot_count=1,
                item_names=("衣服",),
            )
            return CapturedFrame(img, base.timestamp_s, f"norm_t{t}_{seq}", base.geometry, False)

        def _click(
            x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
        ) -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "resident:open_plaza" in label:
                state["screen"] = "plaza"
                state["active_tab"] = 0
            elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
                state["active_tab"] = int(label.rsplit("_", 1)[-1])
            elif "resident:submit_tab_" in label:
                # 意外弹出「所需产品不足」缺货弹窗
                state["shortage_open"] = True
            elif "shortage_close" in label or "shortage_modal_close" in label:
                state["shortage_open"] = False
            elif "resident:free_refresh_tab_" in label:
                if refresh_transitions:
                    state["tab_cooldown"][0] = "1分30秒"
                    # 补救刷新后自动跳签至非脏槽 Tab 1，同步校验 cur_tab 同步
                    state["active_tab"] = 1
                # refresh_transitions=False 时故意保持原地不变，测试正交验真拦住虚报
            elif "resident:close_plaza" in label:
                state["screen"] = "hud"

        bundle.window.capture_frame = _capture  # type: ignore[method-assign]
        bundle.raw_input.click = _click  # type: ignore[method-assign]

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            if state["screen"] != "plaza":
                return []
            if state["shortage_open"]:
                if roi_name == "shortage_modal_title":
                    return [OcrLine("所需产品不足", 0.99)]
                return []
            t = state["active_tab"]
            if roi_name == "resident_plaza_title":
                return [OcrLine("今日满足需求: 12/40", 0.99)]
            cd_text = state["tab_cooldown"][t]
            if cd_text is not None:
                if roi_name == "resident_cooldown_hint":
                    return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
                if roi_name == "resident_cooldown_timer":
                    return [OcrLine(cd_text, 0.99)]
                if roi_name == "resident_cooldown_speedup":
                    return [OcrLine("立即完成", 0.99)]
                return []
            if roi_name == "resident_order_header":
                return [OcrLine("居民需求", 0.99)]
            if roi_name == "resident_refresh_label":
                return [OcrLine("刷新", 0.99)]
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("奖励:", 0.95)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine("居民需求", 0.95)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("满足TA", 0.99)]
            if roi_name == "resident_fraction_row":
                return [OcrLine("40/2", 0.99, bbox=(300, 18, 360, 46))]
            return []

        bundle.ocr._resolver = _ocr

        mod = IslandResidentModule()
        reg = ModuleRegistry([mod])
        cfg = load_static_asset_bundle().clone_default_desired_config()
        cfg["island"]["resident"]["enabled"] = True
        cfg["island"]["resident"]["orderReward"] = False
        cfg["island"]["resident"]["stockThreshold"] = 10

        db_store = StateStore(tmp_path / f"res_shortage_{int(refresh_transitions)}.db")
        acc = db_store.create_account(
            nickname=f"缺货补救验真_{int(refresh_transitions)}",
            channel="wechat",
            server_name="1区",
            server_no="1",
            account_code=f"res-sh-{int(refresh_transitions)}",
            sort_order=1,
            engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
            default_desired_config=cfg,
            default_card_prefs={},
        )
        ctx = CycleContext.for_snapshot(
            account_id=int(acc["id"]),
            epoch=f"ep-sh-{int(refresh_transitions)}",
            desired_config=cfg,
            projection=project_scheduling_config(cfg, module_registry=reg),
            sink=EngineSink(db_store),
            ports=bundle.ports,
            ledger=SharedResourceLedger(),
            demand_table=ModuleDemandTable(),
        )
        ctx.post_click_settle_s = 0.0

        rep = await StandaloneTaskRunner(registry=reg).run_task_unit(
            mod.task_units()[0], ctx, no_deps=True
        )
        return {"rep": rep, "ctx": ctx}

    # Case A: 补救刷新真正发生界面跃迁 -> 计 refreshed_count=1 + 追加 verified ActionEvidence + 同步 cur_tab
    ok_case = await _run_shortage_remediation_case(refresh_transitions=True)
    ok_out = ok_case["ctx"].get_module_output("island.resident")
    assert ok_out is not None
    assert ok_out.refreshed_count == 1
    ok_evs = ok_case["rep"].pipeline_report.evidence.action_evidences
    assert any(
        ev.kind == "resident_order_free_refreshed" and ev.verified is True
        for ev in ok_evs
    )
    assert ok_out.slot_refresh_at_ms[0] == start_ms + 90_000
    assert ok_out.next_due_at_ms == start_ms + 90_000 + 10_000

    # Case B: 补救刷新点击后画面未发生任何跃迁 -> 绝不虚报刷新、绝不产出 ActionEvidence
    noop_case = await _run_shortage_remediation_case(refresh_transitions=False)
    noop_out = noop_case["ctx"].get_module_output("island.resident")
    assert noop_out is not None
    assert noop_out.refreshed_count == 0
    noop_evs = noop_case["rep"].pipeline_report.evidence.action_evidences
    assert not any(ev.kind == "resident_order_free_refreshed" for ev in noop_evs)
    assert any(
        r.skipped_reason == "shortage_modal_triggered_refresh_no_transition"
        for r in noop_out.records
    )


@pytest.mark.asyncio
async def test_resident_near_cap_39_of_40_single_slot_exits_immediately_without_tab_spin_or_ghost_cooldowns(
    tmp_path: Path,
) -> None:
    """回归场景 1（39/40 单槽实机形态）：仅 tab 0 存在，刷新并读到倒计时后 0 次切签立即退出，不向 slot 1/2/3 写幽灵冷却。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_660_000_000
    existing_tabs = {0}
    state: dict[str, Any] = {
        "screen": "hud",
        "active_tab": 0,
        "tab_cooldown": {0: None},
        "seq": 0,
        "plaza_captures": 0,
        "tab_switch_clicks": [],
    }

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "audit_39_40.jsonl"),
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _capture() -> CapturedFrame:
        base = orig_capture()
        state["seq"] += 1
        seq = state["seq"]
        if state["screen"] == "hud":
            return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
        state["plaza_captures"] += 1
        t = state["active_tab"]
        if state["tab_cooldown"].get(t) is not None:
            img = _make_resident_frame(store, active_tab=t, btn_mode="cooldown")
            return CapturedFrame(img, base.timestamp_s, f"cd_t{t}_{seq}", base.geometry, False)
        img = _make_resident_frame(
            store,
            active_tab=t,
            btn_mode="green",
            slot_count=1,
            item_names=("衣服",),
        )
        return CapturedFrame(img, base.timestamp_s, f"norm_t{t}_{seq}", base.geometry, False)

    def _click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
            state["active_tab"] = 0
        elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
            target = int(label.rsplit("_", 1)[-1])
            state["tab_switch_clicks"].append((label, target))
            if target in existing_tabs:
                state["active_tab"] = target
        elif "resident:free_refresh_tab_" in label:
            t = state["active_tab"]
            assert t == 0
            state["tab_cooldown"][0] = "9分59秒"
            state["active_tab"] = 0
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if state["screen"] != "plaza":
            return []
        t = state["active_tab"]
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求: 39/40", 0.99)]
        cd_text = state["tab_cooldown"].get(t)
        if cd_text is not None:
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine(cd_text, 0.99)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("立即完成", 0.99)]
            return []
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_refresh_label":
            return [OcrLine("刷新", 0.99)]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("奖励:", 0.95)]
        if roi_name == "resident_cooldown_timer":
            return [OcrLine("居民需求", 0.95)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("满足TA", 0.99)]
        if roi_name == "resident_fraction_row":
            return [OcrLine("5/2", 0.99, bbox=(300, 18, 360, 46))]
        return []

    bundle.ocr._resolver = _ocr

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["orderReward"] = False
    cfg["island"]["resident"]["stockThreshold"] = 10

    db_store = StateStore(tmp_path / "res_39_40.db")
    acc = db_store.create_account(
        nickname="39单槽回归测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-39-40",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-39-40",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=ModuleDemandTable(),
    )
    ctx.post_click_settle_s = 0.0

    rep = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert rep.ok is True
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.persistent_schedule is True
    assert state["screen"] == "hud"

    # 核心断言：0 次额外切签点击，绝不空转 160 轮（进场 + 刷新后 + 离场校验总抓帧 <= 4，非 160+）
    assert state["tab_switch_clicks"] == []
    assert state["plaza_captures"] <= 4

    expected_slot0_refresh_ms = start_ms + 599_000
    expected_wake_ms = start_ms + (599 + 10) * 1000
    assert outcome.wake_at_ms == expected_wake_ms

    mod_out = ctx.get_module_output("island.resident")
    assert mod_out is not None
    assert mod_out.refreshed_count == 1
    assert mod_out.slot_refresh_at_ms == {0: expected_slot0_refresh_ms}
    assert mod_out.next_due_at_ms == expected_wake_ms

    rt_snap = ctx.runtime_state.get("residentCooldownSnapshot", {})
    assert rt_snap.get("slotRefreshAt") == {"0": expected_slot0_refresh_ms}

    card = mod.build_card(ctx)
    cd_orders = {o["id"]: o["refreshAt"] for o in card.overview["orders"] if o["state"] == "cooldown"}
    assert cd_orders == {"res_slot_0": expected_slot0_refresh_ms}
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_resident_near_cap_37_of_40_three_slots_never_spins_on_missing_tab3_or_fakes_slot3_cooldown(
    tmp_path: Path,
) -> None:
    """回归场景 2（37/40 三槽形态）：仅 tab 0/1/2 存在，3 槽全部进入冷却后立即退出，绝不在 tab 3 空转或伪造 slot 3 冷却。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_662_000_000
    existing_tabs = {0, 1, 2}

    async def _run_37_40_case(*, initial_cooldowns: dict[int, str | None], case_tag: str) -> dict[str, Any]:
        state: dict[str, Any] = {
            "screen": "hud",
            "active_tab": 0,
            "tab_cooldown": dict(initial_cooldowns),
            "refresh_cooldowns": {0: "3分10秒", 1: "4分20秒", 2: "9分50秒"},
            "seq": 0,
            "plaza_captures": 0,
            "tab3_clicks": 0,
        }
        bundle = build_offline_platform_ports(
            frames=[("hud", f_hud)],
            template_store=store,
            jitter_scale=0.0,
            start_wall_ms=start_ms,
            context_audit_sink=JsonlContextClickAuditLog(tmp_path / f"audit_37_40_{case_tag}.jsonl"),
        )
        orig_capture = bundle.window.capture_frame
        orig_click = bundle.raw_input.click

        def _capture() -> CapturedFrame:
            base = orig_capture()
            state["seq"] += 1
            seq = state["seq"]
            if state["screen"] == "hud":
                return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
            state["plaza_captures"] += 1
            t = state["active_tab"]
            if state["tab_cooldown"].get(t) is not None:
                img = _make_resident_frame(store, active_tab=t, btn_mode="cooldown")
                return CapturedFrame(img, base.timestamp_s, f"cd_t{t}_{seq}", base.geometry, False)
            img = _make_resident_frame(
                store,
                active_tab=t,
                btn_mode="green",
                slot_count=1,
                item_names=("衣服",),
            )
            return CapturedFrame(img, base.timestamp_s, f"norm_t{t}_{seq}", base.geometry, False)

        def _click(
            x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
        ) -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "resident:open_plaza" in label:
                state["screen"] = "plaza"
                state["active_tab"] = 0
            elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
                target = int(label.rsplit("_", 1)[-1])
                if target == 3:
                    state["tab3_clicks"] += 1
                if target in existing_tabs:
                    state["active_tab"] = target
            elif "resident:free_refresh_tab_" in label:
                t = state["active_tab"]
                state["tab_cooldown"][t] = state["refresh_cooldowns"][t]
                next_active = next(
                    (idx for idx in (0, 1, 2) if state["tab_cooldown"].get(idx) is None),
                    t,
                )
                state["active_tab"] = next_active
            elif "resident:close_plaza" in label:
                state["screen"] = "hud"

        bundle.window.capture_frame = _capture  # type: ignore[method-assign]
        bundle.raw_input.click = _click  # type: ignore[method-assign]

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            if state["screen"] != "plaza":
                return []
            t = state["active_tab"]
            if roi_name == "resident_plaza_title":
                return [OcrLine("今日满足需求: 37/40", 0.99)]
            cd_text = state["tab_cooldown"].get(t)
            if cd_text is not None:
                if roi_name == "resident_cooldown_hint":
                    return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
                if roi_name == "resident_cooldown_timer":
                    return [OcrLine(cd_text, 0.99)]
                if roi_name == "resident_cooldown_speedup":
                    return [OcrLine("立即完成", 0.99)]
                return []
            if roi_name == "resident_order_header":
                return [OcrLine("居民需求", 0.99)]
            if roi_name == "resident_refresh_label":
                return [OcrLine("刷新", 0.99)]
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("奖励:", 0.95)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine("居民需求", 0.95)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("满足TA", 0.99)]
            if roi_name == "resident_fraction_row":
                return [OcrLine("5/2", 0.99, bbox=(300, 18, 360, 46))]
            return []

        bundle.ocr._resolver = _ocr

        mod = IslandResidentModule()
        reg = ModuleRegistry([mod])
        cfg = load_static_asset_bundle().clone_default_desired_config()
        cfg["island"]["resident"]["enabled"] = True
        cfg["island"]["resident"]["orderReward"] = False
        cfg["island"]["resident"]["stockThreshold"] = 10

        db_store = StateStore(tmp_path / f"res_37_40_{case_tag}.db")
        acc = db_store.create_account(
            nickname=f"37三槽回归_{case_tag}",
            channel="wechat",
            server_name="1区",
            server_no="1",
            account_code=f"res-37-{case_tag}",
            sort_order=1,
            engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
            default_desired_config=cfg,
            default_card_prefs={},
        )
        ctx = CycleContext.for_snapshot(
            account_id=int(acc["id"]),
            epoch=f"ep-37-{case_tag}",
            desired_config=cfg,
            projection=project_scheduling_config(cfg, module_registry=reg),
            sink=EngineSink(db_store),
            ports=bundle.ports,
            ledger=SharedResourceLedger(),
            demand_table=ModuleDemandTable(),
        )
        ctx.post_click_settle_s = 0.0
        rep = await StandaloneTaskRunner(registry=reg).run_task_unit(
            mod.task_units()[0], ctx, no_deps=True
        )
        bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
        return {"rep": rep, "ctx": ctx, "state": state, "mod": mod}

    expected_slots = {
        0: start_ms + 190_000,
        1: start_ms + 260_000,
        2: start_ms + 590_000,
    }
    expected_wake = start_ms + (190 + 10) * 1000

    # 子场景 A：tab 0/1 已冷却 + tab 2 刷新进入冷却 -> 3 槽均确认终态后立即短路退出，0 次点击 tab 3
    case_a = await _run_37_40_case(
        initial_cooldowns={0: "3分10秒", 1: "4分20秒", 2: None},
        case_tag="short_circuit",
    )
    assert case_a["rep"].ok is True
    assert case_a["rep"].pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert case_a["rep"].pipeline_report.outcome.wake_at_ms == expected_wake
    assert case_a["state"]["tab3_clicks"] == 0
    assert case_a["state"]["plaza_captures"] <= 10
    out_a = case_a["ctx"].get_module_output("island.resident")
    assert out_a is not None
    assert out_a.slot_refresh_at_ms == expected_slots
    assert 3 not in out_a.slot_refresh_at_ms
    card_a = case_a["mod"].build_card(case_a["ctx"])
    assert {o["id"] for o in card_a.overview["orders"] if o["state"] == "cooldown"} == {
        "res_slot_0",
        "res_slot_1",
        "res_slot_2",
    }

    # 子场景 B：tab 0/1/2 连续免费刷新跳转 -> 至多试探 1 次 tab 3 即刻剪枝退出，绝不空转 160 轮或伪造 slot 3
    case_b = await _run_37_40_case(
        initial_cooldowns={0: None, 1: None, 2: None},
        case_tag="chain_refresh",
    )
    assert case_b["rep"].ok is True
    assert case_b["rep"].pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert case_b["rep"].pipeline_report.outcome.wake_at_ms == expected_wake
    assert case_b["state"]["tab3_clicks"] <= 1
    assert case_b["state"]["plaza_captures"] <= 10
    out_b = case_b["ctx"].get_module_output("island.resident")
    assert out_b is not None
    assert out_b.slot_refresh_at_ms == expected_slots
    assert 3 not in out_b.slot_refresh_at_ms


@pytest.mark.asyncio
async def test_resident_generic_unreachable_tab_fallback_prunes_without_spin_and_exit_scan_rejects_mismatched_tab(
    tmp_path: Path,
) -> None:
    """回归场景 3（10/40 通用切签失败兜底 + 退出扫描切签落点校验）：
    1. 点击 tab 2 无变化（MAD < 2.0）时立即剪枝，不空转 160 轮；
    2. 点击 tab 2 有背景抖动（MAD >= 2.0）但 active_tab 仍停留原槽时，连续失败 2 次即剪枝；
    3. `scan_all_slots_cooldown_before_exit` 直接遇到未切到的槽位时，严禁把原槽倒计时错写给目标槽。
    """
    from backend.engine.modules.island._resident_ops import scan_all_slots_cooldown_before_exit

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_665_000_000
    existing_tabs = {0, 1, 3}

    async def _run_generic_unreachable_case(*, jitter_bg_on_failed_switch: bool, tag: str) -> dict[str, Any]:
        state: dict[str, Any] = {
            "screen": "hud",
            "active_tab": 0,
            "tab_cooldown": {0: "3分00秒", 1: "4分00秒", 3: "2分00秒"},
            "seq": 0,
            "plaza_captures": 0,
            "tab2_clicks": 0,
            "bg_shift": 0,
        }
        bundle = build_offline_platform_ports(
            frames=[("hud", f_hud)],
            template_store=store,
            jitter_scale=0.0,
            start_wall_ms=start_ms,
            context_audit_sink=JsonlContextClickAuditLog(tmp_path / f"audit_generic_{tag}.jsonl"),
        )
        orig_capture = bundle.window.capture_frame
        orig_click = bundle.raw_input.click

        def _capture() -> CapturedFrame:
            base = orig_capture()
            state["seq"] += 1
            seq = state["seq"]
            if state["screen"] == "hud":
                return CapturedFrame(f_hud, base.timestamp_s, f"hud_{seq}", base.geometry, False)
            state["plaza_captures"] += 1
            t = state["active_tab"]
            shift = state["bg_shift"]
            bg = (72 + shift, 66 + shift, 78 + shift)
            img = _make_resident_frame(store, active_tab=t, btn_mode="cooldown", bg_color=bg)
            return CapturedFrame(img, base.timestamp_s, f"cd_t{t}_{seq}", base.geometry, False)

        def _click(
            x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
        ) -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "resident:open_plaza" in label:
                state["screen"] = "plaza"
                state["active_tab"] = 0
            elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
                target = int(label.rsplit("_", 1)[-1])
                if target == 2:
                    state["tab2_clicks"] += 1
                    if jitter_bg_on_failed_switch:
                        state["bg_shift"] = (state["bg_shift"] + 15) % 60
                if target in existing_tabs:
                    state["active_tab"] = target
            elif "resident:close_plaza" in label:
                state["screen"] = "hud"

        bundle.window.capture_frame = _capture  # type: ignore[method-assign]
        bundle.raw_input.click = _click  # type: ignore[method-assign]

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            if state["screen"] != "plaza":
                return []
            t = state["active_tab"]
            if roi_name == "resident_plaza_title":
                return [OcrLine("今日满足需求: 10/40", 0.99)]
            cd_text = state["tab_cooldown"][t]
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine(cd_text, 0.99)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("立即完成", 0.99)]
            return []

        bundle.ocr._resolver = _ocr

        mod = IslandResidentModule()
        reg = ModuleRegistry([mod])
        cfg = load_static_asset_bundle().clone_default_desired_config()
        cfg["island"]["resident"]["enabled"] = True
        cfg["island"]["resident"]["orderReward"] = False

        db_store = StateStore(tmp_path / f"res_generic_{tag}.db")
        acc = db_store.create_account(
            nickname=f"通用切签兜底_{tag}",
            channel="wechat",
            server_name="1区",
            server_no="1",
            account_code=f"res-gen-{tag}",
            sort_order=1,
            engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
            default_desired_config=cfg,
            default_card_prefs={},
        )
        ctx = CycleContext.for_snapshot(
            account_id=int(acc["id"]),
            epoch=f"ep-gen-{tag}",
            desired_config=cfg,
            projection=project_scheduling_config(cfg, module_registry=reg),
            sink=EngineSink(db_store),
            ports=bundle.ports,
            ledger=SharedResourceLedger(),
            demand_table=ModuleDemandTable(),
        )
        ctx.post_click_settle_s = 0.0
        rep = await StandaloneTaskRunner(registry=reg).run_task_unit(
            mod.task_units()[0], ctx, no_deps=True
        )
        return {"rep": rep, "ctx": ctx, "state": state}

    expected_slots = {
        0: start_ms + 180_000,
        1: start_ms + 240_000,
        3: start_ms + 120_000,
    }
    expected_wake = start_ms + (120 + 10) * 1000

    # 3A: 静态无变化（MAD < 2.0）-> 点击 tab 2 仅 1 次即剪枝并继续扫完 tab 3
    case_static = await _run_generic_unreachable_case(
        jitter_bg_on_failed_switch=False, tag="static"
    )
    assert case_static["rep"].ok is True
    assert case_static["rep"].pipeline_report.outcome.wake_at_ms == expected_wake
    assert case_static["state"]["tab2_clicks"] == 1
    assert case_static["state"]["plaza_captures"] <= 12
    out_static = case_static["ctx"].get_module_output("island.resident")
    assert out_static is not None
    assert out_static.slot_refresh_at_ms == expected_slots
    assert 2 not in out_static.slot_refresh_at_ms

    # 3B: 背景抖动（MAD >= 2.0）但 active_tab 始终停留原槽 -> 连续失败 2 次即剪枝，绝不空转 160 轮
    case_jitter = await _run_generic_unreachable_case(
        jitter_bg_on_failed_switch=True, tag="jitter"
    )
    assert case_jitter["rep"].ok is True
    assert case_jitter["rep"].pipeline_report.outcome.wake_at_ms == expected_wake
    assert case_jitter["state"]["tab2_clicks"] == 2
    assert case_jitter["state"]["plaza_captures"] <= 14
    out_jitter = case_jitter["ctx"].get_module_output("island.resident")
    assert out_jitter is not None
    assert out_jitter.slot_refresh_at_ms == expected_slots
    assert 2 not in out_jitter.slot_refresh_at_ms

    # 3C: 直接验证 scan_all_slots_cooldown_before_exit 未传 unavailable_tabs 时，仍绝不将原槽倒计时错写给未切到的 tab 2
    direct_state: dict[str, Any] = {
        "active_tab": 0,
        "tab_cooldown": {0: "3分00秒", 1: "4分00秒", 3: "2分00秒"},
        "seq": 0,
    }
    direct_bundle = build_offline_platform_ports(
        frames=[("t0", _make_resident_frame(store, active_tab=0, btn_mode="cooldown"))],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
    )
    d_orig_capture = direct_bundle.window.capture_frame
    d_orig_click = direct_bundle.raw_input.click

    def _d_capture() -> CapturedFrame:
        base = d_orig_capture()
        direct_state["seq"] += 1
        t = direct_state["active_tab"]
        img = _make_resident_frame(store, active_tab=t, btn_mode="cooldown")
        return CapturedFrame(img, base.timestamp_s, f"d_t{t}_{direct_state['seq']}", base.geometry, False)

    def _d_click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        d_orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "scan_cooldown_tab_" in label:
            target = int(label.rsplit("_", 1)[-1])
            if target in existing_tabs:
                direct_state["active_tab"] = target

    direct_bundle.window.capture_frame = _d_capture  # type: ignore[method-assign]
    direct_bundle.raw_input.click = _d_click  # type: ignore[method-assign]

    def _d_ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        t = direct_state["active_tab"]
        cd_text = direct_state["tab_cooldown"][t]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
        if roi_name == "resident_cooldown_timer":
            return [OcrLine(cd_text, 0.99)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("立即完成", 0.99)]
        return []

    direct_bundle.ocr._resolver = _d_ocr
    direct_cfg = load_static_asset_bundle().clone_default_desired_config()
    direct_reg = ModuleRegistry([IslandResidentModule()])
    direct_ctx = CycleContext.for_snapshot(
        account_id=99,
        epoch="ep-direct-scan",
        desired_config=direct_cfg,
        projection=project_scheduling_config(direct_cfg, module_registry=direct_reg),
        sink=None,  # type: ignore[arg-type]
        ports=direct_bundle.ports,
        daily_ledger={},
        runtime_state={},
        ledger=SharedResourceLedger(),
        demand_table=ModuleDemandTable(),
    )
    direct_ctx.post_click_settle_s = 0.0
    tab_final_records: dict[int, Any] = {}
    wake_ms, slot_map, fallback_used = scan_all_slots_cooldown_before_exit(
        direct_ctx,  # type: ignore[arg-type]
        cur_tab=0,
        current_frame=_d_capture(),
        cached_snap=None,
        wait_s=0.0,
        tab_final_records=tab_final_records,
    )
    assert fallback_used is False
    assert wake_ms == expected_wake
    assert slot_map == expected_slots
    assert 2 not in slot_map
    assert 2 not in tab_final_records
