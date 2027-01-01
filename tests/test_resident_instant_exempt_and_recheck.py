"""居民订单秒产全豁免（库存留底与高优礼让）及仅秒产缺货保留不刷 15 分钟重检回归测试（ADR-0038）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.factory_progress_bridge import (
    resolve_effective_crafted_instant_items,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryPermanentCalibration,
    FactoryProgressStore,
)
from backend.engine.modules.island.resident.vision import ResidentOrderSnapshot
from backend.engine.modules.island.resident import _evaluate_order_snapshot
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle


def test_resolve_effective_crafted_instant_items_unions_context_and_permanent_store_read_only(
    tmp_path: Path,
) -> None:
    """单源秒产解析：合并 `ctx.effective_instant_items` 与 `FactoryProgressStore` 永久层，严格限定 `crafted`，绝不写盘。"""
    cfg = load_static_asset_bundle().clone_default_desired_config()
    proj = project_scheduling_config(cfg)

    # 1. 空磁盘目录 + 无预设文件：只读调用绝不落盘或创建 JSON 文件
    empty_dir = tmp_path / "empty_store"
    store_empty = FactoryProgressStore(empty_dir)
    ctx_empty = TaskExecutionContext.standalone(
        account_id=7,
        desired_config=cfg,
        projection=proj,
        daily_ledger={"observedInstantItems": ["木板", "小麦", "木材", "不存在的物资"]},
        module_services={"island.factory.progress_store": store_empty},
    )
    resolved_empty = resolve_effective_crafted_instant_items(ctx_empty)
    assert resolved_empty == frozenset({"木板"})
    assert not empty_dir.exists()

    # 2. 跨重启冷启动场景：从磁盘 `FactoryProgressStore` 永久层只读加载 `permanent_instant_items`
    #    并与 `SharedResourceLedger.effective_instant_items` 求并集，农作物/基础原料/未知物恒被排除
    persisted_dir = tmp_path / "persisted_store"
    store = FactoryProgressStore(persisted_dir)
    persisted_state = AccountFactoryProgressState(
        account_id=9,
        daily=FactoryDailyCalibration(day_key="2025-12-10"),
        dynamic=FactoryDynamicProgress(),
        permanent=FactoryPermanentCalibration(
            permanent_instant_items={"衣服", "小麦", "木材", "未知材料X"}
        ),
    )
    store.save(persisted_state)
    persisted_file = persisted_dir / "factory_progress_account_9.json"
    mtime_before = persisted_file.stat().st_mtime_ns

    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(effective_instant_items={"木板", "玉米", "鱼"})
    cycle_ctx = CycleContext.for_snapshot(
        account_id=9,
        epoch="ep-cold-start",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        daily_ledger={},
        runtime_state={},
        ledger=ledger,
        module_services={"island.factory.progress_store": store},
    )
    task_ctx = cycle_ctx.to_task_context(module_id="island.resident")

    resolved_cold = resolve_effective_crafted_instant_items(task_ctx)
    assert resolved_cold == frozenset({"木板", "衣服"})
    assert "小麦" not in resolved_cold
    assert "玉米" not in resolved_cold
    assert "木材" not in resolved_cold
    assert "鱼" not in resolved_cold
    assert "未知材料X" not in resolved_cold
    # 严格只读：磁盘文件未被重写
    assert persisted_file.stat().st_mtime_ns == mtime_before


def test_evaluate_order_snapshot_instant_exemptions_and_instant_shortage_wait(
    tmp_path: Path,
) -> None:
    """契约验证：秒产豁免留底阈值与高优礼让；非秒产/农作物/基础原料仍严守留底与礼让；仅秒产缺货保留不刷。"""
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 10
    cfg["island"]["resident"]["blockedMaterials"] = ["卷纸"]
    cfg["island"]["resident"]["skipCropOrders"] = False
    cfg["island"]["resident"]["skipMetalOrders"] = True
    proj = project_scheduling_config(cfg)

    # 通过 FactoryProgressStore 永久层注入秒产：木板、衣服、卷纸、粗铁，并故意混入农作物小麦与基础原料木材（必被排除）
    store = FactoryProgressStore(tmp_path / "fp_eval")
    store.save(
        AccountFactoryProgressState(
            account_id=1,
            daily=FactoryDailyCalibration(day_key="2025-12-10"),
            dynamic=FactoryDynamicProgress(),
            permanent=FactoryPermanentCalibration(
                permanent_instant_items={"木板", "衣服", "卷纸", "粗铁", "小麦", "木材"}
            ),
        )
    )
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        desired_config=cfg,
        projection=proj,
        module_services={"island.factory.progress_store": store},
    )
    res_cfg = proj.resident

    # 1. 秒产项物理够交且交完剩 0（2/2）或剩 3（5/2，< 10）直接提交
    can_0, reason_0, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("木板", 2, 2, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_cfg,
        forbidden_items=frozenset(),
    )
    assert can_0 is True and reason_0 == ""

    can_3, reason_3, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("木板", 5, 2, False), ("小麦", 12, 2, False)),
            green_btn=True,
            blue_btn=False,
            active_tab=0,
        ),
        res_cfg,
        forbidden_items=frozenset(),
    )
    assert can_3 is True and reason_3 == ""

    # 2. 秒产项命中高优 forbidden_items 豁免礼让直接提交；非秒产/农作物命中 forbidden_items 仍礼让刷新
    can_yield_exempt, reason_yield_exempt, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("衣服", 4, 2, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_cfg,
        forbidden_items=frozenset({"衣服"}),
    )
    assert can_yield_exempt is True and reason_yield_exempt == ""

    can_yield_non_inst, reason_yield_non_inst, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("衣服", 4, 2, False), ("面包", 40, 2, False)),
            green_btn=True,
            blue_btn=False,
            active_tab=0,
        ),
        res_cfg,
        forbidden_items=frozenset({"衣服", "面包"}),
    )
    assert can_yield_non_inst is False and reason_yield_non_inst == "priority_yield"

    can_yield_crop, reason_yield_crop, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("小麦", 50, 2, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_cfg,
        forbidden_items=frozenset({"小麦"}),
    )
    assert can_yield_crop is False and reason_yield_crop == "priority_yield"

    # 3. 过滤规则（blockedMaterials / skipMetalOrders）对秒产依然生效
    can_blk, reason_blk, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("卷纸", 50, 1, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_cfg,
        forbidden_items=frozenset(),
    )
    assert can_blk is False and reason_blk == "blocked_material"

    can_metal, reason_metal, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("粗铁", 50, 1, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_cfg,
        forbidden_items=frozenset(),
    )
    assert can_metal is False and reason_metal == "skip_metal_order"

    # 4. 农作物/基础原料/非秒产制作材料剩余 < 10 或物理缺货，即使同单含秒产（无论秒产够交或缺货）均触发免费刷新
    for items_case, expected_reason in (
        ((("木板", 20, 2, False), ("小麦", 11, 2, False)), "below_stock_threshold"),
        ((("木板", 1, 5, True), ("小麦", 11, 2, False)), "below_stock_threshold"),
        ((("木板", 20, 2, False), ("木材", 11, 2, False)), "below_stock_threshold"),
        ((("木板", 20, 2, False), ("面包", 11, 2, False)), "below_stock_threshold"),
        ((("木板", 20, 2, False), ("小麦", 1, 5, True)), "shortage"),
        ((("木板", 1, 5, True), ("木材", 0, 5, True)), "shortage"),
        ((("木板", 1, 5, True), ("面包", 0, 5, True)), "shortage"),
    ):
        can_sub, reason, _, _ = _evaluate_order_snapshot(
            ctx,
            ResidentOrderSnapshot(
                items=items_case,
                green_btn=all(not r for *_, r in items_case),
                blue_btn=any(r for *_, r in items_case),
                active_tab=0,
            ),
            res_cfg,
            forbidden_items=frozenset(),
        )
        assert can_sub is False and reason == expected_reason, (items_case, reason)

    # 5. 仅秒产物理缺货（owned < need / 红字 / 蓝按钮）+ 非秒产全满足 -> instant_shortage_wait
    can_wait, reason_wait, has_short, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("木板", 1, 5, True), ("小麦", 20, 2, False), ("木材", 30, 5, False)),
            green_btn=False,
            blue_btn=True,
            active_tab=0,
        ),
        res_cfg,
        forbidden_items=frozenset({"木板"}),
    )
    assert can_wait is False
    assert reason_wait == "instant_shortage_wait"
    assert has_short is True

    # 仅秒产项且视觉呈蓝按钮（即使分数未标红）亦判 instant_shortage_wait
    can_blue, reason_blue, _, _ = _evaluate_order_snapshot(
        ctx,
        ResidentOrderSnapshot(
            items=(("衣服", 5, 5, False),),
            green_btn=False,
            blue_btn=True,
            active_tab=0,
        ),
        res_cfg,
        forbidden_items=frozenset(),
    )
    assert can_blue is False and reason_blue == "instant_shortage_wait"


def _build_resident_e2e_harness(
    tmp_path: Path,
    *,
    tab_orders: dict[int, list[dict[str, object]]],
    initial_tab_cooldowns: dict[int, str | None] | None = None,
    permanent_instant_items: set[str] | None = None,
    higher_priority_demands: dict[str, int] | None = None,
    start_ms: int = 1_765_700_000_000,
    stock_threshold: int = 10,
) -> tuple[
    dict[str, object],
    object,
    object,
    object,
    object,
    object,
    Path,
]:
    """构建离线居民广场端到端测试台（复用真实视觉管道、强上下文证明、SQLite 与 FactoryProgressStore）。"""
    import numpy as np

    from backend.engine.core.demand_table import ModuleDemandTable
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.cargo import IslandCargoModule
    from backend.engine.modules.island.factory import IslandFactoryModule
    from backend.engine.modules.island.resident import IslandResidentModule
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore
    from backend.vision.artifacts import JsonlContextClickAuditLog
    from backend.vision.ports import CapturedFrame, OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports
    from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame
    from tests.test_resident_orders_refactor import _make_resident_frame

    store = VisionTemplateStore(override_dir=tmp_path / "tpl_overrides")
    # 离线注册高对比度农作物「小麦」内存透明底模板（不写盘），用于验证端到端农作物永不视为秒产
    wheat_bgra = np.zeros((72, 72, 4), dtype=np.uint8)
    wheat_bgra[10:62, 14:58, :3] = (20, 215, 245)  # 明亮麦穗金黄
    wheat_bgra[10:62, 14:58, 3] = 255
    for k in range(14, 58, 8):
        wheat_bgra[14:58, k : k + 3, :3] = (15, 110, 175)
    wheat_bgra[24:48, 24:48, :3] = (45, 235, 90)
    store.register_learned_item_template(
        "小麦", wheat_bgra, reference_panel="factory", persist=False
    )
    f_hud = synthesize_clean_hud_frame(store)

    state: dict[str, object] = {
        "screen": "hud",
        "active_tab": 0,
        "tab_pos": {0: 0, 1: 0, 2: 0, 3: 0},
        "tab_cooldown": dict(
            initial_tab_cooldowns
            if initial_tab_cooldowns is not None
            else {0: None, 1: None, 2: None, 3: None}
        ),
        "submits": [],
        "refreshes": [],
        "scanned_tabs": [],
        "frame_seq": 0,
    }

    def _current_order() -> dict[str, object]:
        t = int(state["active_tab"])  # type: ignore[arg-type]
        arr = tab_orders[t]
        pos = int(state["tab_pos"][t])  # type: ignore[index]
        return arr[min(pos, len(arr) - 1)]

    def _render_frame() -> tuple[str, np.ndarray]:
        state["frame_seq"] = int(state["frame_seq"]) + 1  # type: ignore[arg-type]
        seq = int(state["frame_seq"])  # type: ignore[arg-type]
        if state["screen"] == "hud":
            return f"hud_{seq}", f_hud
        t = int(state["active_tab"])  # type: ignore[arg-type]
        cd_text = state["tab_cooldown"][t]  # type: ignore[index]
        if cd_text is not None:
            return (
                f"cd_t{t}_{seq}",
                _make_resident_frame(store, active_tab=t, btn_mode="cooldown"),
            )
        order = _current_order()
        fid = f"{order['id']}_{seq}"
        img = _make_resident_frame(
            store,
            active_tab=t,
            btn_mode=str(order["btn"]),
            milestone_red=False,
            red_slots=tuple(order["reds"]),  # type: ignore[arg-type]
            slot_count=len(order["fracs"]),  # type: ignore[arg-type]
            item_names=tuple(order["items"]),  # type: ignore[arg-type]
        )
        return fid, img

    audit_path = tmp_path / "resident_instant_audit.jsonl"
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
                state["scanned_tabs"].append(tab_idx)  # type: ignore[union-attr]
        elif "resident:submit_tab_" in label:
            t = int(state["active_tab"])  # type: ignore[arg-type]
            assert state["tab_cooldown"][t] is None  # type: ignore[index]
            order = _current_order()
            assert order["btn"] == "green"
            state["submits"].append((t, order["id"]))  # type: ignore[union-attr]
            state["tab_pos"][t] += 1  # type: ignore[index]
            state["active_tab"] = int(order.get("jump", t))  # type: ignore[arg-type]
            state["screen"] = "plaza"
        elif "resident:free_refresh_tab_" in label:
            t = int(state["active_tab"])  # type: ignore[arg-type]
            assert state["tab_cooldown"][t] is None  # type: ignore[index]
            order = _current_order()
            state["refreshes"].append((t, order["id"]))  # type: ignore[union-attr]
            state["tab_cooldown"][t] = order["cooldown_text"]  # type: ignore[index]
            next_jump = int(order.get("jump", t))  # type: ignore[arg-type]
            if state["tab_cooldown"][next_jump] is None:  # type: ignore[index]
                state["active_tab"] = next_jump
            else:
                state["active_tab"] = t
            state["screen"] = "plaza"
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _dynamic_click  # type: ignore[method-assign]

    def _ocr_resolver(
        _roi: object, _frame_id: str | None, roi_name: str | None, _bb: object
    ) -> list[OcrLine]:
        if state["screen"] != "plaza":
            return []
        t = int(state["active_tab"])  # type: ignore[arg-type]
        cd_text = state["tab_cooldown"][t]  # type: ignore[index]
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求: 8/40", 0.99)]
        if cd_text is not None:
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine(str(cd_text), 0.99)]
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
                OcrLine(str(txt), 0.99, bbox=(int(x_local), 20, int(x_local) + 58, 44))
                for txt, x_local in order["fracs"]  # type: ignore[attr-defined]
            ]
        return []

    bundle.ocr._resolver = _ocr_resolver

    mod = IslandResidentModule()
    reg = ModuleRegistry([IslandFactoryModule(), IslandCargoModule(), mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["orderReward"] = True
    cfg["island"]["resident"]["stockThreshold"] = stock_threshold
    cfg["island"]["resident"]["dailyCap"] = 0
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "resident"]

    db_store = StateStore(tmp_path / "resident_instant_e2e.db")
    acc = db_store.create_account(
        nickname="秒产豁免测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-inst-e2e",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])
    sink = EngineSink(db_store)

    fp_store = FactoryProgressStore(tmp_path / "factory_progress_dir")
    if permanent_instant_items:
        fp_store.save(
            AccountFactoryProgressState(
                account_id=aid,
                daily=FactoryDailyCalibration(day_key="2025-12-10"),
                dynamic=FactoryDynamicProgress(),
                permanent=FactoryPermanentCalibration(
                    permanent_instant_items=set(permanent_instant_items)
                ),
            )
        )

    demand_table = ModuleDemandTable()
    if higher_priority_demands:
        demand_table.set_demands(
            "island.cargo:berth_1", dict(higher_priority_demands), demand_source="trade"
        )

    ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-inst-e2e",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=sink,
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=demand_table,
        module_services={"island.factory.progress_store": fp_store},
    )
    ctx.post_click_settle_s = 0.0
    return state, mod, reg, ctx, bundle, db_store, audit_path, store


@pytest.mark.asyncio
async def test_resident_instant_shortage_only_waits_15m_without_refresh_or_demand_write(
    tmp_path: Path,
) -> None:
    """纯秒产缺货等待槽（4 槽均仅缺秒产、非秒产均满足）：0 次免费刷新、0 写需求表、不降级、持久化 15 分钟重检唤醒、卡片不伪造 refreshAt。"""
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.resident import (
        RESIDENT_INSTANT_SHORTAGE_RECHECK_MS,
    )

    start_ms = 1_765_700_000_000
    assert RESIDENT_INSTANT_SHORTAGE_RECHECK_MS == 15 * 60 * 1000

    # 4 槽均仅缺秒产「木板」（通过 FactoryProgressStore 永久层冷启动识别），农作物「小麦」满足 >= 10
    tab_orders = {
        t: [
            {
                "id": f"t{t}_wait_instant",
                "btn": "blue",
                "fracs": [("1/5", 200), ("25/2", 400)],
                "reds": (0,),
                "items": ("木板", "小麦"),
                "cooldown_text": "10分00秒",
                "jump": (t + 1) % 4,
            }
        ]
        for t in range(4)
    }

    state, mod, reg, ctx, bundle, db_store, audit_path, tpl_store = _build_resident_e2e_harness(
        tmp_path,
        tab_orders=tab_orders,
        permanent_instant_items={"木板", "小麦"},  # 小麦为农作物绝不被视为秒产
        start_ms=start_ms,
    )

    report = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.persistent_schedule is True
    assert outcome.wake_at_ms == start_ms + RESIDENT_INSTANT_SHORTAGE_RECHECK_MS
    assert state["screen"] == "hud"
    assert state["submits"] == []
    # 严禁点击免费刷新（0 次）且退出前跳过全部 waiting_instant 槽位的冷却切签扫描
    assert state["refreshes"] == []
    assert state["scanned_tabs"] == []
    assert not audit_path.exists() or audit_path.read_text(encoding="utf-8").strip() == ""
    assert not ctx.demand_table.has_source("island.resident:deliver")
    assert not ctx.degradation.is_task_degraded("island.resident:deliver")
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # 持久化至 SQLite cooldowns_json
    stored_cds = db_store.get_module_cooldowns(ctx.account_id, "island.resident")
    assert stored_cds["refresh_next_due_at"] == start_ms + RESIDENT_INSTANT_SHORTAGE_RECHECK_MS

    # 卡片投射：全部 4 槽显示「待秒产补满」且绝不伪造 refreshAt，头部显示下次唤醒
    card = mod.build_card(ctx)
    orders_ov = card.overview["orders"]
    assert len(orders_ov) == 4
    assert all(o["state"] == "waiting_instant" for o in orders_ov)
    assert all(o["stateName"] == "待秒产补满" for o in orders_ov)
    assert all(o["refreshAt"] is None for o in orders_ov)
    assert any(stat["label"] == "下次唤醒" and stat["value"] != "--" for stat in card.header_stats)

    # 模拟冷重启（ctx 中无 module_output，仅 runtime_state）卡片仍准确保留待秒产槽位且 refreshAt=None
    ctx.module_outputs.clear()
    cold_card = mod.build_card(ctx)
    cold_orders = cold_card.overview["orders"]
    assert len(cold_orders) == 4
    assert all(o["state"] == "waiting_instant" for o in cold_orders)
    assert all(o["stateName"] == "待秒产补满" for o in cold_orders)
    assert all(o["refreshAt"] is None for o in cold_orders)


@pytest.mark.asyncio
async def test_resident_instant_exempt_submit_and_multi_wait_source_min_earlier_cooldown(
    tmp_path: Path,
) -> None:
    """混合场景（更早冷却胜出）：
    - Tab 0: 秒产「木板」剩 2 (<10) 且命中高优贸易礼让 -> 全豁免直接提交，接新单仅缺秒产 -> 保留 waiting_instant；
    - Tab 1: 非秒产「衣服」命中高优礼让 -> 免费刷新 -> 3分00秒冷却（3分10秒 < 15分）；
    - Tab 2: 含秒产「木板」+ 农作物「小麦」剩余 9 (<10) -> 免费刷新 -> 6分00秒冷却；
    - Tab 3: 已在冷却 5分00秒；
    最终唤醒 = min(3分10秒, 15分) = 3分10秒，且不扫描 Tab 0！
    """
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.runner import StandaloneTaskRunner

    start_ms = 1_765_710_000_000
    tab_orders = {
        0: [
            {
                "id": "t0_instant_exempt_submit",
                "btn": "green",
                "fracs": [("4/2", 200), ("20/2", 400)],
                "reds": (),
                "items": ("木板", "小麦"),
                "jump": 0,
            },
            {
                "id": "t0_instant_shortage_wait",
                "btn": "blue",
                "fracs": [("0/3", 200), ("20/2", 400)],
                "reds": (0,),
                "items": ("木板", "小麦"),
                "cooldown_text": "10分00秒",
                "jump": 1,
            },
        ],
        1: [
            {
                "id": "t1_non_instant_yield_refresh",
                "btn": "green",
                "fracs": [("50/2", 300)],
                "reds": (),
                "items": ("衣服",),
                "cooldown_text": "3分00秒",
                "jump": 2,
            },
        ],
        2: [
            {
                "id": "t2_crop_lt10_refresh",
                "btn": "green",
                "fracs": [("20/2", 200), ("11/2", 400)],
                "reds": (),
                "items": ("木板", "小麦"),
                "cooldown_text": "6分00秒",
                "jump": 0,
            },
        ],
        3: [],
    }

    state, mod, reg, ctx, bundle, db_store, _audit_path, tpl_store = _build_resident_e2e_harness(
        tmp_path,
        tab_orders=tab_orders,
        initial_tab_cooldowns={0: None, 1: None, 2: None, 3: "5分00秒"},
        permanent_instant_items={"木板", "小麦"},
        higher_priority_demands={"木板": 10, "衣服": 5},
        start_ms=start_ms,
    )

    report = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.persistent_schedule is True
    assert state["screen"] == "hud"

    # Tab 0 第 1 单（木板 4/2 剩 2 且命中高优贸易木板）豁免直接提交；第 2 单仅缺秒产保留不刷
    assert state["submits"] == [(0, "t0_instant_exempt_submit")]
    assert state["refreshes"] == [
        (1, "t1_non_instant_yield_refresh"),
        (2, "t2_crop_lt10_refresh"),
    ]
    # 退出前跳过 waiting_instant 的 Tab 0，仅扫描冷却槽
    assert 0 not in state["scanned_tabs"]
    # min(3分10秒=190s, 15分=900s) = 190s
    expected_wake = start_ms + (180 + 10) * 1000
    assert outcome.wake_at_ms == expected_wake
    assert (
        db_store.get_module_cooldowns(ctx.account_id, "island.resident")["refresh_next_due_at"]
        == expected_wake
    )
    assert not ctx.demand_table.has_source("island.resident:deliver")
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # 卡片同时准确投射：已交付 + 待秒产补满（refreshAt=None）+ 冷却中（真实 refreshAt）
    card = mod.build_card(ctx)
    orders_ov = card.overview["orders"]
    waiting_entries = [o for o in orders_ov if o["state"] == "waiting_instant"]
    assert len(waiting_entries) == 1
    assert waiting_entries[0]["id"] == "res_slot_0"
    assert waiting_entries[0]["stateName"] == "待秒产补满"
    assert waiting_entries[0]["refreshAt"] is None
    cd_entries = {o["id"]: o["refreshAt"] for o in orders_ov if o["state"] == "cooldown"}
    assert cd_entries == {
        "res_slot_1": start_ms + 180_000,
        "res_slot_2": start_ms + 360_000,
        "res_slot_3": start_ms + 300_000,
    }


@pytest.mark.asyncio
async def test_resident_multi_wait_source_min_selects_15m_when_cooldowns_later_than_15m(
    tmp_path: Path,
) -> None:
    """混合场景（15 分钟秒产重检更早胜出）：waiting_instant + 20 分钟冷却槽 -> min(20分10秒, 15分) = 15分。"""
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.resident import (
        RESIDENT_INSTANT_SHORTAGE_RECHECK_MS,
    )

    start_ms = 1_765_720_000_000
    tab_orders = {
        0: [
            {
                "id": "t0_wait_instant",
                "btn": "blue",
                "fracs": [("0/4", 300)],
                "reds": (0,),
                "items": ("木板",),
                "cooldown_text": "20分00秒",
                "jump": 1,
            }
        ],
        1: [],
        2: [],
        3: [],
    }

    state, mod, reg, ctx, bundle, db_store, _audit_path, tpl_store = _build_resident_e2e_harness(
        tmp_path,
        tab_orders=tab_orders,
        initial_tab_cooldowns={0: None, 1: "20分00秒", 2: "25分00秒", 3: "22分00秒"},
        permanent_instant_items={"木板"},
        start_ms=start_ms,
    )

    report = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.persistent_schedule is True
    assert state["screen"] == "hud"
    assert state["refreshes"] == []
    assert 0 not in state["scanned_tabs"]

    expected_wake = start_ms + RESIDENT_INSTANT_SHORTAGE_RECHECK_MS
    assert outcome.wake_at_ms == expected_wake
    assert (
        db_store.get_module_cooldowns(ctx.account_id, "island.resident")["refresh_next_due_at"]
        == expected_wake
    )
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_resident_15m_instant_wait_persists_across_restart_guard_and_clears_on_hot_reload_and_manual_trigger(
    tmp_path: Path,
) -> None:
    """15 分钟秒产重检唤醒持久化集成：跨重启水合、人工退让/手动暂停保留、配置热更与手动直启穿透清理。"""
    from backend.engine.core.contracts import CycleLoopPolicy, TaskState
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.resident.card import persist_resident_cooldown
    from backend.engine.modules.island.resident import (
        RESIDENT_INSTANT_SHORTAGE_RECHECK_MS,
        IslandResidentModule,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.store.database import StateStore
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports
    from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame

    t0_ms = 1_765_730_000_000
    wake_15m_ms = t0_ms + RESIDENT_INSTANT_SHORTAGE_RECHECK_MS

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
    )

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 10

    db = StateStore(tmp_path / "resident_15m_engine.db", clock=bundle.clock.now_ms)
    sink = EngineSink(db)
    acc = db.create_account(
        nickname="秒产15分持久化号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="RES_INST_15M",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])

    # 模拟上一进程仅缺秒产退出并持久化 15 分钟重检
    prev_ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-prev-15m",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=sink,
        ports=bundle.ports,
    )
    await persist_resident_cooldown(
        prev_ctx,
        next_due_at_ms=wake_15m_ms,
        slot_refresh_at_ms={},
        waiting_instant_slots=[0, 2],
    )

    # 1. 新建 RealExecutionEngine 冷启动水合 15 分钟唤醒
    registry = ModuleRegistry([IslandResidentModule()])
    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            factory_wakeup_min_cooldown_s=10.0,
            cycle_loop_policy=CycleLoopPolicy(independent_module_loops=True),
        ),
    )
    db.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    db.complete_account_start_sync(aid)

    session = engine._sessions[aid]
    assert session.scheduler is not None
    view_hydrated = session.scheduler.get_task_view("island.resident:deliver", now_ms=t0_ms)
    assert view_hydrated is not None
    assert view_hydrated.state is TaskState.WAITING
    assert view_hydrated.wake_at_ms == wake_15m_ms

    # 2. 人工退让与手动暂停严格保留 15 分钟唤醒
    await engine._apply_guard_recovery_cleanup(
        session, now_ms=t0_ms + 5_000, human_interrupted=True
    )
    assert (
        session.scheduler.get_task_view("island.resident:deliver", now_ms=t0_ms + 5_000).wake_at_ms
        == wake_15m_ms
    )
    await engine._apply_guard_recovery_cleanup(
        session, now_ms=t0_ms + 10_000, human_interrupted=False
    )
    assert (
        session.scheduler.get_task_view(
            "island.resident:deliver", now_ms=t0_ms + 10_000
        ).wake_at_ms
        == wake_15m_ms
    )

    # 3. 配置热更穿透清理
    cfg_updated = load_static_asset_bundle().clone_default_desired_config()
    cfg_updated["basic"]["hostingTime"] = "00:00-24:00"
    cfg_updated["island"]["resident"]["enabled"] = True
    cfg_updated["island"]["resident"]["stockThreshold"] = 5
    await engine.on_config_updated(aid, cfg_updated, config_revision=2)
    view_hot = session.scheduler.get_task_view("island.resident:deliver", now_ms=t0_ms + 15_000)
    assert view_hot is not None
    assert view_hot.state is TaskState.READY
    assert view_hot.wake_at_ms is None
    assert "refresh_next_due_at" not in db.get_module_cooldowns(aid, "island.resident")

    # 4. 重新写入 15 分钟重检后，手动直启穿透
    wake_15m_ms2 = t0_ms + 20_000 + RESIDENT_INSTANT_SHORTAGE_RECHECK_MS
    db.update_module_cooldowns(
        aid,
        "island.resident",
        {"refresh_next_due_at": wake_15m_ms2},
        now_ms=t0_ms + 20_000,
    )
    assert session.modular_ctx is not None
    await session.modular_ctx.hydrate_persisted_state()
    await session.scheduler.refresh_eligibility(session.modular_ctx)
    assert (
        session.scheduler.get_task_view("island.resident:deliver", now_ms=t0_ms + 20_000).state
        is TaskState.WAITING
    )

    session.run_status = "cooling"
    await engine.trigger_task_now(aid, "island.resident:deliver")
    await session.scheduler.refresh_eligibility(session.modular_ctx)
    view_triggered = session.scheduler.get_task_view(
        "island.resident:deliver", now_ms=t0_ms + 21_000
    )
    assert view_triggered is not None
    assert view_triggered.state is TaskState.READY
    assert view_triggered.wake_at_ms is None

    await engine.stop(aid)
