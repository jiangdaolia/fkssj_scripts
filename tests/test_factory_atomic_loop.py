"""工厂原子单次 HUD 进出执行闭环端到端行为测试（Spec #179 / Issue #182 / ADR-0024）。

严格在 Seam 1（`IslandFactoryModule` + `StandaloneTaskRunner` + 离线仿真端口）验证外部可观测行为：
1. 单次 HUD 原子进出（进 1 次、退 1 次）、独立发布波次级 `FACT_FACTORY_SNAPSHOT` 与第 0 步 0 点击跳过发布快照；
2. 离厂单次收气泡铁律（进厂/秒产连点/排长耗时/选种厂与兵工厂途中/途经中间厂均 0 气泡点击，仅离厂前最多点 1 次）；
3. 本厂秒产 OCR 复核有界闭环（吞点自动补点至满、最多 3 轮上限、0 增长立即止步）；
4. 进厂截图 `< 5s` 判空（`< 5s` 等清空转空厂、`>= 5s` 0 等待判非空、倒计时不可读 5s 兜底）；
5. Wave 1 首圈选种厂/兵工厂原地顺手处理（0 额外切厂）与首圈后跨厂级联秒产收敛；
6. Wave 2 纯内存规划按短到长零回头执行（跳过 0 工作厂、每厂最多 1 次、空厂到达先原地补本厂秒产再排货、统一 `<= 5m` 封顶）；
7. 本轮结束非空硬性不变量全部 4 条执行层保障。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from backend.engine.core.contracts import FinishScope, TaskOutcomeStatus
from backend.engine.core.registry import ModuleRegistry
from backend.engine.factory_progress_bridge import (
    build_factory_progress_consumer,
    resolve_factory_progress_state,
)
from backend.engine.modules.island.factory import (
    FACT_FACTORY_SNAPSHOT,
    IslandFactoryModule,
)
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _run_produce_unit(
    harness: Any,
    unit: Any,
    *,
    inject_stock: dict[str, int] | None = None,
    inject_demands: dict[str, int] | None = None,
) -> Any:
    """在 Seam 1 直接通过内核执行器驱动 `FactoryProduceTask`（单原子任务，无独立前置 collect 任务）。"""
    if inject_stock:
        harness.ledger.set_inventory_snapshot(stock=dict(inject_stock))
    if inject_demands:
        harness.ledger.set_task_demands(
            "guild_order",
            dict(inject_demands),
        )
    return asyncio.run(harness.executor.run_task_unit(unit, harness.ctx))


def _build_atomic_factory_sim(
    *,
    ring: list[tuple[str, int]],
    initial_stock: dict[str, int],
    item_real_durations_s: dict[str, float],
    initial_queues: dict[str, list[tuple[str, float]]] | None = None,
    initial_claimable: set[str] | None = None,
    keep_stock: int = 50,
    fresh_water_stock: int = 0,
    demand_produce: bool = True,
    disabled_factories: list[str] | None = None,
    seed_restock: bool = False,
    arsenal_stock: dict[str, int] | None = None,
    probe_enabled: bool = True,
    batch_enabled: bool = True,
    inject_pre_snapshot: bool = True,
    swallow_plan: dict[str, list[bool]] | None = None,
    unreadable_countdown_buildings: set[str] | None = None,
    live_detail_overrides: dict[str, dict[str, int]] | None = None,
    shortage_modal_items: set[str] | None = None,
    stock_cap_items: set[str] | None = None,
) -> tuple[Any, ModuleRegistry, Any, dict[str, Any]]:
    """构造可观测 HUD 进出、气泡点击阶段、吞点、倒计时不可读与实机详情卡漂移的仿真夹具。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=True, bg_color_bgr=(66, 74, 92)
    )
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = demand_produce
    cfg["island"]["factory"]["keepStock"] = keep_stock
    cfg["island"]["factory"]["cycleMinutes"] = 5
    cfg["island"]["factory"]["freshWaterStock"] = fresh_water_stock
    cfg["island"]["factory"]["disabledFactories"] = (
        list(disabled_factories)
        if disabled_factories is not None
        else ["种子厂", "军工厂"]
    )
    cfg["island"]["factory"]["seedRestock"] = seed_restock
    if arsenal_stock is not None:
        cfg["island"]["factory"]["arsenalStock"] = dict(arsenal_stock)

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:produce")
    assert unit is not None

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.instant_probe_enabled = probe_enabled
    harness.ctx.instant_batch_craft_enabled = batch_enabled
    harness.ledger.bind_factory_progress_consumer(
        build_factory_progress_consumer(harness.ctx)
    )

    clock = harness.bundle.clock
    t_init = clock.monotonic()
    queues: dict[str, list[tuple[str, float]]] = {}
    for bldg, _ in ring:
        init_q = (initial_queues or {}).get(bldg, [])
        queues[bldg] = [(it, t_init + float(rem)) for it, rem in init_q]

    sim: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "selected": "",
        "stock": dict(initial_stock),
        "queues": queues,
        "claimable": set(initial_claimable or ()),
        "hud_enter_count": 0,
        "hud_exit_count": 0,
        "produce_events": [],  # list[(bldg, item, mono_s)]
        "visited_steps": [],  # list[bldg]
        "claim_events": [],  # list[(bldg, label, event_seq_idx)]
        "all_action_log": [],  # list[(kind, bldg, detail)]
        "swallow_queues": {k: list(v) for k, v in (swallow_plan or {}).items()},
        "unreadable_countdown": set(unreadable_countdown_buildings or ()),
        "live_detail_overrides": {
            k: dict(v) for k, v in (live_detail_overrides or {}).items()
        },
        "shortage_modal_items": set(shortage_modal_items or ()),
        "stock_cap_items": set(stock_cap_items or ()),
        "shortage_modal_open": False,
        "toast_text": "",
    }

    if inject_pre_snapshot:
        from backend.engine.core.contracts import FactScope

        harness.ctx.fact_store.set_fact(
            FACT_FACTORY_SNAPSHOT,
            {
                "factories": {},
                "visited_buildings": (),
                "free_slots_by_building": {},
            },
            scope=FactScope.WAVE,
            producer_task_id="island.factory:produce",
            observed_at_ms=harness.ctx.now_ms(),
            day_key=harness.ctx.day_key,
            epoch=harness.ctx.epoch,
        )

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _tick() -> None:
        now = clock.monotonic()
        for bldg, q in sim["queues"].items():
            while q and q[0][1] <= now + 1e-6:
                done_it, _ = q.pop(0)
                sim["stock"][done_it] = min(50, sim["stock"].get(done_it, 0) + 1)
                sim["claimable"].add(bldg)

    def _cap() -> Any:
        _tick()
        base = orig_cap()
        bldg = ring[sim["ring_idx"]][0]
        q_len = len(sim["queues"][bldg])
        return type(base)(
            frame_bgr=fac_frame if sim["screen"] == "factory" else hud_frame,
            timestamp_s=clock.monotonic(),
            frame_id=(
                f"a_{bldg}_{q_len}_{len(sim['produce_events'])}_{clock.monotonic():.2f}"
                if sim["screen"] == "factory"
                else "hud"
            ),
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        _tick()
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        cur_bldg = ring[sim["ring_idx"]][0]
        sim["toast_text"] = ""

        if "shortage_modal_close" in label or "recover_shortage" in label:
            sim["shortage_modal_open"] = False
            return

        if "open_start_factory" in label:
            sim["screen"] = "factory"
            sim["ring_idx"] = 0
            sim["selected"] = ""
            sim["hud_enter_count"] += 1
            sim["visited_steps"].append(ring[0][0])
            sim["all_action_log"].append(("enter_factory", ring[0][0], label))
        elif "close_factory_panel" in label:
            sim["screen"] = "hud"
            sim["hud_exit_count"] += 1
            sim["all_action_log"].append(("exit_factory", cur_bldg, label))
        elif "factory_prev_arrow" in label:
            sim["all_action_log"].append(("leave_arrow", cur_bldg, label))
            sim["ring_idx"] = (sim["ring_idx"] + 1) % len(ring)
            sim["selected"] = ""
            sim["visited_steps"].append(ring[sim["ring_idx"]][0])
            sim["all_action_log"].append(("arrive", ring[sim["ring_idx"]][0], label))
        elif "factory_next_arrow" in label:
            sim["all_action_log"].append(("leave_arrow", cur_bldg, label))
            sim["ring_idx"] = (sim["ring_idx"] - 1) % len(ring)
            sim["selected"] = ""
            sim["visited_steps"].append(ring[sim["ring_idx"]][0])
            sim["all_action_log"].append(("arrive", ring[sim["ring_idx"]][0], label))
        elif "select_recipe:" in label or "inspect_recipe:" in label:
            sim["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            bldg = ring[sim["ring_idx"]][0]
            if item in sim["shortage_modal_items"]:
                sim["shortage_modal_open"] = True
                sim["all_action_log"].append(("produce_shortage_modal", bldg, item))
                return
            if item in sim["stock_cap_items"]:
                sim["toast_text"] = "库存已达上限"
                sim["all_action_log"].append(("produce_stock_cap", bldg, item))
                return
            swallow_q = sim["swallow_queues"].get(item)
            if swallow_q:
                swallowed = swallow_q.pop(0)
                if swallowed:
                    sim["all_action_log"].append(("produce_swallowed", bldg, item))
                    return
            node = harness.ctx.recipes[item]
            for ing_name, req_qty in node.ingredients:
                if req_qty > 0:
                    sim["stock"][ing_name] = max(
                        0, sim["stock"].get(ing_name, 0) - int(req_qty)
                    )
            now = clock.monotonic()
            dur = float(item_real_durations_s.get(item, 600.0))
            sim["produce_events"].append((bldg, item, now))
            sim["all_action_log"].append(("produce", bldg, item))
            q = sim["queues"][bldg]
            if dur <= 0.0 and not q:
                sim["stock"][item] = min(50, sim["stock"].get(item, 0) + 1)
                sim["claimable"].add(bldg)
            else:
                start_t = q[-1][1] if q else now
                q.append((item, start_t + max(0.0, dur)))
        elif "claim" in label:
            sim["claim_events"].append((cur_bldg, label, len(sim["all_action_log"])))
            sim["all_action_log"].append(("claim", cur_bldg, label))
            sim["claimable"].discard(cur_bldg)

    def _fmt_hhmmss(secs: float) -> str:
        s = max(1, int(round(secs)))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"

    def _ocr(
        _roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        _tick()
        if sim["screen"] != "factory":
            return []
        bldg, lv = ring[sim["ring_idx"]]
        q = sim["queues"][bldg]
        if roi_name == "factory_shortage_modal":
            return [OcrLine("材料不足", 0.99)] if sim["shortage_modal_open"] else []
        if roi_name == "factory_toast":
            return [OcrLine(sim["toast_text"], 0.99)] if sim["toast_text"] else []
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            sel = sim["selected"]
            if sel:
                overrides = sim["live_detail_overrides"].get(sel, {})
                shown_stock = overrides.get(sel, sim["stock"].get(sel, 0))
                return [
                    OcrLine(sel, 0.99),
                    OcrLine(f"库存: {shown_stock}/50", 0.99),
                ]
            return [
                OcrLine(f"{it}: {sim['stock'].get(it, 0)}", 0.99)
                for it, node in harness.ctx.recipes.items()
                if node.category == "crafted" and node.building_official == bldg
            ]
        if roi_name == "factory_recipe_ingredients":
            sel = sim["selected"]
            node = harness.ctx.recipes.get(sel) if sel else None
            if node is not None:
                overrides = sim["live_detail_overrides"].get(sel, {})
                return [
                    OcrLine(
                        f"{ing} {overrides.get(ing, sim['stock'].get(ing, 0))}/{qty}",
                        0.99,
                    )
                    for ing, qty in node.ingredients
                ]
            return []
        if roi_name == "factory_queue":
            counts: dict[str, int] = {}
            for it, _ in q:
                counts[it] = counts.get(it, 0) + 1
            return [OcrLine(f"{it} x{cnt}", 0.99) for it, cnt in counts.items()]
        if roi_name == "factory_slot1_countdown":
            if q:
                if bldg in sim["unreadable_countdown"]:
                    return []
                rem = max(1.0, q[0][1] - clock.monotonic())
                return [OcrLine(_fmt_hhmmss(rem), 0.99)]
            return []
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if bldg in sim["claimable"] else []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    return unit, reg, harness, sim


def test_atomic_single_hud_entry_publishes_snapshot_independently_and_on_step0_skip() -> (
    None
):
    """AC 1: 无预置 collect 快照时，单次 HUD 进出完成全闭环并独立发布 FACT_FACTORY_SNAPSHOT；第 0 步 0 点击跳过亦发布快照。"""
    ring = [("材料厂", 3), ("建材厂", 2)]
    init_stock = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "塑料": 2000,
        "布匹": 47,
        "长绳": 10,
        "粗纸": 50,
        "木板": 48,
        "墙纸": 10,
    }
    unit, reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "布匹": 0.0,
            "木板": 0.0,
            "长绳": 600.0,
            "墙纸": 600.0,
        },
        inject_pre_snapshot=True,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"布匹", "木板"})
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板", "墙纸"),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "墙纸"})
    fp.daily.observed_effective_durations_s.update({"长绳": 600.0, "墙纸": 600.0})

    rep1 = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep1.outcome.status is TaskOutcomeStatus.COMPLETED
    # 严格从 HUD 进入 1 次、退回 HUD 1 次
    assert sim["hud_enter_count"] == 1
    assert sim["hud_exit_count"] == 1
    # 独立发布了完整波次级 FACT_FACTORY_SNAPSHOT（即使 stage1_factories 为空！）
    snap_val = harness.ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
    assert isinstance(snap_val, dict)
    assert set(snap_val["factories"].keys()) == {"材料厂", "建材厂"}
    assert tuple(snap_val["visited_buildings"]) == ("材料厂", "建材厂")
    assert snap_val["factories"]["材料厂"].queue_occupied == 1
    assert snap_val["factories"]["建材厂"].queue_occupied == 1

    # 下一波（将旧快照复位为空壳，模拟无 collect 建筑明细时第 0 步 0 点击跳过），仍须发布完整 FACT_FACTORY_SNAPSHOT
    from backend.engine.core.contracts import FactScope

    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {"factories": {}, "visited_buildings": (), "free_slots_by_building": {}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )
    clicks_before = len(harness.bundle.raw_input.clicks)
    rep2 = _run_produce_unit(harness, unit, inject_stock=dict(sim["stock"]))
    assert rep2.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert len(harness.bundle.raw_input.clicks) == clicks_before
    assert sim["hud_enter_count"] == 1
    snap_after_skip = harness.ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
    assert isinstance(snap_after_skip, dict)
    assert set(snap_after_skip["factories"].keys()) == {"材料厂", "建材厂"}


def test_claim_bubble_only_once_before_leaving_never_on_entry_or_mid_craft_or_pass_through() -> (
    None
):
    """AC 2: 离厂单次收气泡铁律——进厂、补秒产途中、排长耗时途中、途经中间厂均 0 次点气泡，仅离开当前厂前最多点 1 次。"""
    ring = [("材料厂", 3), ("海水提取厂", 1), ("金属厂", 2)]
    init_stock = {
        "碎布": 5000,
        "海藻": 5000,
        "木材": 5000,
        "塑料": 5000,
        "废金属": 5000,
        "玻璃": 5000,
        "布匹": 45,  # 秒产缺 5
        "长绳": 10,  # 已知 120s
        "淡水": 45,  # 秒产缺 5，无非秒产 -> Wave 2 不访问，仅作为切厂途经中间厂
        "粗铁": 45,  # 秒产缺 5
        "铜锭": 10,  # 已知 600s
    }
    unit, reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "布匹": 0.0,
            "淡水": 0.0,
            "粗铁": 0.0,
            "长绳": 120.0,
            "铜锭": 600.0,
        },
        initial_claimable={"材料厂", "海水提取厂", "金属厂"},
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"布匹", "淡水", "粗铁"})
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "海水提取厂": ("淡水",),
        "金属厂": ("粗铁", "铜锭"),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "铜锭"})
    fp.daily.observed_effective_durations_s.update({"长绳": 120.0, "铜锭": 600.0})

    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim["hud_enter_count"] == 1
    assert sim["hud_exit_count"] == 1

    # 校验每一条 claim 事件必须紧挨在 leave_arrow 或 exit_factory 之前（绝不在进厂或生产过程）
    log = sim["all_action_log"]
    for idx, (kind, bldg, label) in enumerate(log):
        if kind == "claim":
            assert "claim_before_leave" in label, (
                f"禁止非离厂边界点气泡: {bldg} -> {label}"
            )
            assert idx + 1 < len(log)
            next_kind = log[idx + 1][0]
            assert next_kind in ("leave_arrow", "exit_factory"), (
                f"气泡点击未紧邻离厂动作: {log[idx]} 后紧跟 {log[idx + 1]}"
            )

    # 每次停留于单座建筑期间，最多点击 1 次气泡
    claims_in_visit = 0
    for kind, _bldg, _detail in log:
        if kind in ("enter_factory", "arrive"):
            claims_in_visit = 0
        elif kind == "claim":
            claims_in_visit += 1
            assert claims_in_visit <= 1


def test_instant_ocr_verify_bounded_loop_recovers_swallowed_clicks_and_bounds_at_3_or_zero_growth() -> (
    None
):
    """AC 3: 本厂秒产全点完(0 气泡) -> OCR 复核 -> 吞点续补至满；最多 3 轮上限且 0 增长立即止步。"""
    # (A) 吞掉第 2、4 次点击 -> 第 1 轮点 5 次仅涨 3 件(45->48) -> OCR 复核续补 2 次至 50
    unit_a, reg_a, harness_a, sim_a = _build_atomic_factory_sim(
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 5000, "布匹": 45},
        item_real_durations_s={"布匹": 0.0},
        swallow_plan={"布匹": [False, True, False, True, False, False, False]},
    )
    fp_a = resolve_factory_progress_state(harness_a.ctx)
    fp_a.permanent.permanent_instant_items.add("布匹")
    fp_a.daily.unlocked_items_by_building = {"材料厂": ("布匹",)}
    rep_a = _run_produce_unit(
        harness_a, unit_a, inject_stock={"碎布": 5000, "布匹": 45}
    )
    assert rep_a.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim_a["stock"]["布匹"] == 50
    # 仅离厂前点 1 次气泡，补秒产 2 轮过程 0 次点气泡
    assert len(sim_a["claim_events"]) <= 1

    # (B) 连续吞点每轮仅涨 1 件（缺口 6 件）-> 最多 3 轮硬止步（44 -> 45 -> 46 -> 47）
    swallow_b = [False, True, True, True, True, True]  # 轮1: 6点仅1成 -> 45
    swallow_b += [False, True, True, True, True]  # 轮2: 5点仅1成 -> 46
    swallow_b += [False, True, True, True]  # 轮3: 4点仅1成 -> 47
    swallow_b += [False, False, False]  # 若超过 3 轮会被消费
    unit_b, reg_b, harness_b, sim_b = _build_atomic_factory_sim(
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 5000, "布匹": 44},
        item_real_durations_s={"布匹": 0.0},
        swallow_plan={"布匹": swallow_b},
    )
    fp_b = resolve_factory_progress_state(harness_b.ctx)
    fp_b.permanent.permanent_instant_items.add("布匹")
    fp_b.daily.unlocked_items_by_building = {"材料厂": ("布匹",)}
    rep_b = _run_produce_unit(
        harness_b, unit_b, inject_stock={"碎布": 5000, "布匹": 44}
    )
    assert rep_b.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim_b["stock"]["布匹"] == 47

    # (C) 第 1 轮全吞（0 增长）-> 立即止步，不触发第 2 轮
    swallow_c = [True, True, True, False, False, False]
    unit_c, reg_c, harness_c, sim_c = _build_atomic_factory_sim(
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 5000, "布匹": 47},
        item_real_durations_s={"布匹": 0.0},
        swallow_plan={"布匹": swallow_c},
    )
    fp_c = resolve_factory_progress_state(harness_c.ctx)
    fp_c.permanent.permanent_instant_items.add("布匹")
    fp_c.daily.unlocked_items_by_building = {"材料厂": ("布匹",)}
    rep_c = _run_produce_unit(
        harness_c, unit_c, inject_stock={"碎布": 5000, "布匹": 47}
    )
    assert rep_c.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim_c["stock"]["布匹"] == 47


def test_entry_under_5s_empties_to_empty_ge_5s_zero_wait_and_unreadable_falls_back_5s() -> (
    None
):
    """AC 4a: 进厂 `< 5s` 等清空转空厂、`>= 5s` 0 等待直判非空、倒计时不可读兜底等 5s 复截。"""
    # (A) 单槽仅剩 2s (< 5s) -> 等出队清空 -> 原地补满秒产布匹至 50 并排入新长绳
    unit_a, reg_a, harness_a, sim_a = _build_atomic_factory_sim(
        ring=[("材料厂", 2)],
        initial_stock={"碎布": 5000, "海藻": 5000, "布匹": 45, "长绳": 10},
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
        initial_queues={"材料厂": [("长绳", 2.0)]},
    )
    fp_a = resolve_factory_progress_state(harness_a.ctx)
    fp_a.permanent.permanent_instant_items.add("布匹")
    fp_a.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳")}
    fp_a.daily.daily_non_instant_items.add("长绳")
    fp_a.daily.observed_effective_durations_s["长绳"] = 600.0

    rep_a = _run_produce_unit(
        harness_a,
        unit_a,
        inject_stock={"碎布": 5000, "海藻": 5000, "布匹": 45, "长绳": 10},
    )
    assert rep_a.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim_a["stock"]["布匹"] == 50
    assert [it for it, _ in sim_a["queues"]["材料厂"]] == ["长绳"]
    assert any(it == "长绳" for _, it, _ in sim_a["produce_events"])

    # (B) 第 1 槽剩 3s 但第 2 槽已知 600s -> 整队 603s >= 5s -> 0 等待直接判非空（绝不等待 5s 探测）
    unit_b, reg_b, harness_b, sim_b = _build_atomic_factory_sim(
        ring=[("材料厂", 2)],
        initial_stock={"碎布": 5000, "海藻": 5000, "布匹": 45, "长绳": 10},
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
        initial_queues={"材料厂": [("长绳", 3.0), ("长绳", 603.0)]},
    )
    fp_b = resolve_factory_progress_state(harness_b.ctx)
    fp_b.permanent.permanent_instant_items.add("布匹")
    fp_b.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳")}
    # 故意不把长绳提前放入 daily_non_instant_items，仅记录其有效耗时，验证 >= 5s 直接 0 等待判非空
    fp_b.daily.observed_effective_durations_s["长绳"] = 600.0

    t0_b = harness_b.bundle.clock.monotonic()
    rep_b = _run_produce_unit(
        harness_b,
        unit_b,
        inject_stock={"碎布": 5000, "海藻": 5000, "布匹": 45, "长绳": 10},
    )
    elapsed_b = harness_b.bundle.clock.monotonic() - t0_b
    assert rep_b.outcome.status is TaskOutcomeStatus.COMPLETED
    # 0 等待直判非空（仅含进退场基础 settle 耗时，绝无 5s 探测等待）
    assert elapsed_b < 4.0
    assert [it for it, _ in sim_b["queues"]["材料厂"]] == ["长绳", "长绳"]
    assert sim_b["produce_events"] == []

    # (C) 队列非空且倒计时不可读，但 2s 后出队清空 -> 兜底等 5s 复截发现清空并按空厂补满秒产
    unit_c, reg_c, harness_c, sim_c = _build_atomic_factory_sim(
        ring=[("材料厂", 2)],
        initial_stock={"碎布": 5000, "海藻": 5000, "布匹": 46, "长绳": 10},
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
        initial_queues={"材料厂": [("长绳", 2.0)]},
        unreadable_countdown_buildings={"材料厂"},
    )
    fp_c = resolve_factory_progress_state(harness_c.ctx)
    fp_c.permanent.permanent_instant_items.add("布匹")
    fp_c.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳")}
    fp_c.daily.observed_effective_durations_s["长绳"] = 600.0

    rep_c = _run_produce_unit(
        harness_c,
        unit_c,
        inject_stock={"碎布": 5000, "海藻": 5000, "布匹": 46, "长绳": 10},
    )
    assert rep_c.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim_c["stock"]["布匹"] == 50


def test_wave1_cross_factory_instant_convergence_and_special_buildings_in_place() -> (
    None
):
    """AC 4b: 首圈顺手原地处理选种厂与兵工厂（0 额外切厂），首圈后双向最短路径收敛跨厂级联秒产。"""
    # 金属厂的粗铁不耗淡水，我们用 食品厂/饮品厂 或 建材厂->家具作坊 级联秒产：
    # 家具作坊「躺椅」(设为秒产) 消耗 建材厂「木板」(秒产) + 材料厂「布匹」(满)
    # 故意把下游 家具作坊 放在上游 建材厂 之前，中间夹 选种厂 与 兵工厂
    ring = [("家具作坊", 2), ("选种厂", 3), ("兵工厂", 2), ("建材厂", 1)]
    init_stock = {
        "木材": 5000,
        "布匹": 50,
        "长绳": 50,
        "吊床": 50,
        "木板": 0,  # 上游空厂秒产初始为 0，首圈路过家具作坊时躺椅缺木板
        "躺椅": 48,  # 设为已知秒产，需 2 木板 + 2 布匹，缺 2 件
        "绿洲原种": 20000,
        "小麦种子": 0,
        "玉米种子": 50,
        "土豆种子": 50,
        "废金属": 5000,
        "塑料": 5000,
        "玻璃": 5000,
        "碎布": 5000,
        "淡水": 50,
        "粗铁": 50,
        "耐火砖": 0,
        "高温合金": 50,
        "炮弹": 50,
        "压电陶瓷": 50,
        "碳纤维": 50,
        "液态金属": 50,
    }
    unit, reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "木板": 0.0,
            "躺椅": 0.0,
            "小麦种子": 120.0,
            "耐火砖": 120.0,
        },
        disabled_factories=[],
        seed_restock=True,
        arsenal_stock={"耐火砖": 5},
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"木板", "躺椅"})
    fp.daily.unlocked_items_by_building = {
        "家具作坊": ("躺椅",),
        "选种厂": ("小麦种子",),
        "兵工厂": ("耐火砖",),
        "建材厂": ("木板",),
    }

    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim["hud_enter_count"] == 1
    assert sim["hud_exit_count"] == 1
    # 跨厂级联秒产收敛：上游木板补满 50 且下游躺椅补满 50（消耗的木板也回补满 50！）
    assert sim["stock"]["躺椅"] == 50
    assert sim["stock"]["木板"] == 50
    # 选种厂与兵工厂首圈原地顺手处理，0 额外切厂（各仅访问 1 次）
    assert any(b == "选种厂" for b, _, _ in sim["produce_events"])
    assert any(b == "兵工厂" for b, _, _ in sim["produce_events"])
    assert sim["visited_steps"].count("选种厂") == 1
    assert sim["visited_steps"].count("兵工厂") == 1


def test_wave2_shortest_first_zero_backtrack_skips_idle_and_tops_up_own_instants_in_place() -> (
    None
):
    """AC 5: Wave 2 面板内不退回 HUD，跳过 0 工作厂，按短到长零回头执行，空厂先原地补本厂秒产再按 <=5m 封顶排货。"""
    # 环上 4 座厂：
    # - 建材厂：空厂，秒产木板初始 50，非秒产防水地板 900s（最长）
    # - 海水提取厂：空厂，仅有秒产淡水满 50 -> 0 工作，Wave 2 跳过不访问
    # - 家具作坊：空厂，非秒产躺椅 180s（最短，消耗 2 木板）
    # - 材料厂：空厂，秒产布匹 50，非秒产长绳 600s（次长）
    ring = [("建材厂", 8), ("海水提取厂", 1), ("家具作坊", 2), ("材料厂", 2)]
    init_stock = {
        "木材": 5000,
        "塑料": 5000,
        "碎布": 5000,
        "海藻": 5000,
        "废金属": 5000,
        "玻璃": 5000,
        "橡胶": 50,
        "防水漆": 50,
        "淡水": 50,
        "布匹": 50,
        "木板": 50,
        "吊床": 50,
        "墙纸": 50,
        "电线": 50,
        "防风门窗": 50,
        "彩玻璃": 50,
        "排水管": 50,
        "琉璃瓦": 50,
        "瓷砖": 50,
        "制冰机": 50,
        "躺椅": 10,  # 180s -> 最短（排 1 件，2 件会 360s > 300s）
        "长绳": 10,  # 600s -> 中等（单件 > 300s 排 1 件即停）
        "防水地板": 10,  # 900s -> 最长（单件 > 300s 排 1 件即停）
    }
    unit, reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "淡水": 0.0,
            "布匹": 0.0,
            "木板": 0.0,
            "躺椅": 180.0,
            "长绳": 600.0,
            "防水地板": 900.0,
        },
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"淡水", "布匹", "木板"})
    fp.daily.unlocked_items_by_building = {
        "建材厂": ("木板", "防水地板"),
        "海水提取厂": ("淡水",),
        "家具作坊": ("躺椅",),
        "材料厂": ("布匹", "长绳"),
    }
    fp.daily.daily_non_instant_items.update({"躺椅", "长绳", "防水地板"})
    fp.daily.observed_effective_durations_s.update(
        {"躺椅": 180.0, "长绳": 600.0, "防水地板": 900.0}
    )

    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim["hud_enter_count"] == 1
    assert sim["hud_exit_count"] == 1

    # 校验 Wave 2 执行顺序严格从短到长：家具作坊(180s) -> 材料厂(600s) -> 建材厂(900s)
    events = [(b, it) for b, it, _ in sim["produce_events"]]
    idx_chair = events.index(("家具作坊", "躺椅"))
    idx_rope = events.index(("材料厂", "长绳"))
    idx_floor = events.index(("建材厂", "防水地板"))
    assert idx_chair < idx_rope < idx_floor

    # 躺椅(180s) 消耗了建材厂木板 2 件，但绝不在家具作坊排完后立刻跨厂折返建材厂！
    # 而是在排完材料厂(600s)、真正轮到建材厂(900s)时，原地先补满本厂秒产木板(2 件)，紧接着排防水地板！
    between_chair_and_rope = events[idx_chair + 1 : idx_rope]
    assert ("建材厂", "木板") not in between_chair_and_rope
    between_rope_and_floor = events[idx_rope + 1 : idx_floor]
    assert between_rope_and_floor == [("建材厂", "木板"), ("建材厂", "木板")]

    # 统一 <= 5 分钟封顶：躺椅 180s 只排 1 件（第 2 件 360s > 300s 停手）
    assert [it for it, _ in sim["queues"]["家具作坊"]] == ["躺椅"]
    assert [it for it, _ in sim["queues"]["材料厂"]] == ["长绳"]
    assert [it for it, _ in sim["queues"]["建材厂"]] == ["防水地板"]


def test_non_empty_invariants_all_four_execution_guarantees() -> None:
    """AC 6 (#179 补充评论全部 4 条): 本轮结束非空硬性不变量完整闭环。"""
    # --- 保障 1: Wave 2 空厂实机详情卡真实缺料/满仓 -> 原地动态改选本厂下一个可造非秒产直至入队 ---
    unit1, reg1, harness1, sim1 = _build_atomic_factory_sim(
        ring=[("材料厂", 3)],
        initial_stock={
            "碎布": 5000,
            "海藻": 5000,
            "木材": 5000,
            "塑料": 5000,
            "布匹": 50,
            "长绳": 5,  # 离线最优先，但实机详情卡真实缺海藻（覆盖为 0）
            "粗纸": 10,  # 备选，原料充足，必须动态回退选中并入队！
        },
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "粗纸": 600.0},
        live_detail_overrides={"长绳": {"海藻": 0}},
    )
    fp1 = resolve_factory_progress_state(harness1.ctx)
    fp1.permanent.permanent_instant_items.add("布匹")
    fp1.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳", "粗纸")}
    fp1.daily.daily_non_instant_items.update({"长绳", "粗纸"})
    fp1.daily.observed_effective_durations_s.update({"长绳": 600.0, "粗纸": 600.0})

    rep1 = _run_produce_unit(harness1, unit1, inject_stock=dict(sim1["stock"]))
    assert rep1.outcome.status is TaskOutcomeStatus.COMPLETED
    assert [it for it, _ in sim1["queues"]["材料厂"]] == ["粗纸"]

    # --- 保障 2: Wave 2 空厂第 1 槽未知探测晋升新秒产 -> 原地补满后继续选下一个未满库存非秒产入队 ---
    unit2, reg2, harness2, sim2 = _build_atomic_factory_sim(
        ring=[("材料厂", 2)],
        initial_stock={"碎布": 5000, "海藻": 5000, "布匹": 5, "长绳": 10},
        item_real_durations_s={"布匹": 1.0, "长绳": 600.0},
        probe_enabled=True,
    )
    fp2 = resolve_factory_progress_state(harness2.ctx)
    fp2.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳")}
    fp2.daily.daily_non_instant_items.add("长绳")
    fp2.daily.observed_effective_durations_s["长绳"] = 600.0
    # 故意不把布匹标为已知秒产且布匹比长绳更缺：第 1 槽探测出布匹是秒产 -> 原地补满 50 -> 必须继续排长绳！
    rep2 = _run_produce_unit(harness2, unit2, inject_stock=dict(sim2["stock"]))
    assert rep2.outcome.status is TaskOutcomeStatus.COMPLETED
    assert "布匹" in fp2.permanent.permanent_instant_items
    assert sim2["stock"]["布匹"] == 50
    assert [it for it, _ in sim2["queues"]["材料厂"]] == ["长绳"]

    # --- 保障 3: Wave 1 记为短剩余(< 5m)的非空厂，在 Wave 2 到达时原队列已自然清空 -> 自动转空厂逻辑先补秒产再排货 ---
    # 建筑 1: 家具作坊(空厂，未知第 1 槽等 5s 探测耗时 120s -> 耗时流逝 5s+)
    # 建筑 2: 材料厂(Wave 1 进厂时剩 6s >= 5s 记为短剩余非空厂；经家具作坊 5s 探测后轮到材料厂时原队已自然完工清空！)
    unit3, reg3, harness3, sim3 = _build_atomic_factory_sim(
        ring=[("家具作坊", 2), ("材料厂", 2)],
        initial_stock={
            "木材": 5000,
            "塑料": 5000,
            "碎布": 5000,
            "海藻": 5000,
            "木板": 50,
            "吊床": 50,
            "布匹": 46,  # 材料厂已知秒产缺 4 件，Wave 1 因非空未补
            "长绳": 10,  # 材料厂单件 600s > 300s（非空厂不会塞，但转空厂后必须排入 1 件！）
            "躺椅": 10,  # 家具作坊未知耗时，探测耗时 5s，令时钟流逝 5s+ 使材料厂 6s 队列自然清空
        },
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "躺椅": 120.0},
        initial_queues={"材料厂": [("长绳", 8.0)]},
        probe_enabled=True,
    )
    fp3 = resolve_factory_progress_state(harness3.ctx)
    fp3.permanent.permanent_instant_items.add("布匹")
    fp3.daily.unlocked_items_by_building = {
        "家具作坊": ("躺椅",),
        "材料厂": ("布匹", "长绳"),
    }
    fp3.daily.daily_non_instant_items.add("长绳")
    fp3.daily.observed_effective_durations_s["长绳"] = 600.0

    rep3 = _run_produce_unit(harness3, unit3, inject_stock=dict(sim3["stock"]))
    assert rep3.outcome.status is TaskOutcomeStatus.COMPLETED
    # 材料厂 Wave 1 剩余 >5s 记为非空；家具作坊先排 2 件躺椅(耗 4 布匹: 46->42)并流逝 5s+；
    # 轮到材料厂时原队列自然清空 -> 转空厂先补满全部 8 件秒产布匹(42->50)，再排入 600s 长绳！
    mat_events = [it for b, it, _ in sim3["produce_events"] if b == "材料厂"]
    assert mat_events == ["布匹"] * 8 + ["长绳"]
    assert sim3["stock"]["布匹"] == 50
    assert [it for it, _ in sim3["queues"]["材料厂"]] == ["长绳"]
    assert len(sim3["queues"]["家具作坊"]) >= 1

    # --- 保障 4: 跨厂共享原料紧缺时，不因保守估算把仍有可造替代项的空厂整座丢弃 ---
    # 材料厂(粗纸需木材+塑料，长绳需碎布+海藻) 与 建材厂(木板需木材) 共享木材（仅够建材厂用）；
    # 建材厂排木板(120s 更短)耗光木材后，材料厂仍有可造替代项长绳(600s)，两座厂本轮结束时均必须在产！
    unit4, reg4, harness4, sim4 = _build_atomic_factory_sim(
        ring=[("材料厂", 3), ("建材厂", 1)],
        initial_stock={
            "木材": 20,  # 仅够建材厂造 1 次木板（耗 20 木材），不够两厂同时造耗木材的品
            "废金属": 5000,
            "塑料": 5000,
            "碎布": 5000,
            "海藻": 5000,
            "布匹": 50,
            "粗纸": 5,  # 耗木材，缺口比长绳更大
            "长绳": 10,  # 仅耗碎布+海藻（不耗木材），可造替代项！
            "木板": 10,  # 120s，消耗 20 木材 + 20 废金属 + 20 塑料
        },
        item_real_durations_s={
            "布匹": 0.0,
            "木板": 120.0,
            "粗纸": 600.0,
            "长绳": 600.0,
        },
    )
    fp4 = resolve_factory_progress_state(harness4.ctx)
    fp4.permanent.permanent_instant_items.add("布匹")
    fp4.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "粗纸", "长绳"),
        "建材厂": ("木板",),
    }
    fp4.daily.daily_non_instant_items.update({"木板", "粗纸", "长绳"})
    fp4.daily.observed_effective_durations_s.update(
        {"木板": 120.0, "粗纸": 600.0, "长绳": 600.0}
    )

    rep4 = _run_produce_unit(harness4, unit4, inject_stock=dict(sim4["stock"]))
    assert rep4.outcome.status is TaskOutcomeStatus.COMPLETED
    assert len(sim4["queues"]["建材厂"]) >= 1
    assert [it for it, _ in sim4["queues"]["材料厂"]] == ["长绳"]


@pytest.mark.asyncio
async def test_full_scheduler_downstream_hard_consumers_pull_single_atomic_produce_and_card_projection() -> (
    None
):
    """Issue #183 验收：全量调度器下下游硬依赖消费者拉起单一原子 island.factory:produce（绝不反抢占）、
    整轮仅进出 HUD 1 次、直接消费快照、卡片投影完整，且三模块循环阶段与工厂5m/农田+2m唤醒无回归。"""
    from backend.engine.core import (
        BaseAutonomousTask,
        BaseGameplayModule,
        CycleContext,
        FactRequirement,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
        TaskScheduler,
    )
    from backend.engine.core.contracts import select_earliest_wakeup
    from backend.engine.core.loop_policy import CORE_ECONOMY_ORDERED_STAGES
    from backend.engine.modules.island.factory import (
        compute_factory_independent_wake_at_ms,
    )
    from backend.engine.modules.island.farm import (
        DEFAULT_FARM_WAKEUP_DELAY_S,
        compute_farm_wakeup_at_ms,
    )

    observed_by_consumers: dict[str, dict[str, Any]] = {}

    class _ConsumerStub(BaseAutonomousTask):
        def __init__(
            self,
            task_id: str,
            demand_source: str | None,
            tier: PriorityTier,
            hard: bool,
        ) -> None:
            self.descriptor = TaskDescriptor(
                task_id=task_id,
                display_name=task_id,
                role=TaskRole.CONSUMER if demand_source else TaskRole.PRODUCER,
                default_tier=tier,
                default_order=20,
                demand_source=demand_source,
                supplies_categories=("crop",) if not demand_source else (),
                requires_facts=(
                    FactRequirement(fact_key=FACT_FACTORY_SNAPSHOT, hard=hard),
                ),
                leaves_clean_hud=False,
            )

        async def execute(self, ctx, *, entry, session=None) -> TaskExecutionDraft:
            _ = (entry, session)
            fact = (
                ctx.fact_store.get_fact(FACT_FACTORY_SNAPSHOT)
                if ctx.fact_store is not None
                else None
            )
            assert fact is not None
            observed_by_consumers[self.descriptor.task_id] = {
                "producer": fact.producer_task_id,
                "factories": sorted((fact.value or {}).get("factories", {}).keys()),
            }
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="verified snapshot consumption",
            )

    class _ConsumerMod(BaseGameplayModule):
        def __init__(self, module_id: str, unit: BaseAutonomousTask) -> None:
            self.descriptor = ModuleDescriptor(
                module_id=module_id, target_card="工厂", domain="island"
            )
            self.units = (unit,)

    _prod_unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("材料厂", 2), ("建材厂", 1)],
        initial_stock={
            "碎布": 5000,
            "海藻": 5000,
            "木材": 5000,
            "废金属": 5000,
            "塑料": 5000,
            "布匹": 48,
            "长绳": 10,
            "木板": 10,
        },
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "木板": 600.0},
        keep_stock=50,
        inject_pre_snapshot=False,
    )
    cycle_ctx = CycleContext.for_snapshot(
        account_id=harness.ctx.account_id,
        epoch=harness.ctx.epoch,
        desired_config=harness.ctx.desired_config,
        projection=harness.ctx.projection,
        sink=harness.ctx.sink,
        ports=harness.bundle.ports,
        daily_ledger={},
        runtime_state={},
        clock_fn=harness.bundle.clock.now_ms,
        now_ms=harness.bundle.clock.now_ms(),
    )
    cycle_ctx.post_click_settle_s = 0.0
    cycle_ctx.fact_store = harness.ctx.fact_store
    cycle_ctx.ledger = harness.ledger
    cycle_ctx.set_module_service("island.factory.progress_state", resolve_factory_progress_state(harness.ctx))
    fp = cycle_ctx.get_module_service("island.factory.progress_state")
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.day_key = cycle_ctx.day_key
    fp.daily.non_instant_calibrated_day_key = cycle_ctx.day_key
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s.update({"长绳": 600.0, "木板": 600.0})

    fac_mod = IslandFactoryModule()
    reg = ModuleRegistry(
        [
            fac_mod,
            _ConsumerMod(
                "guild.order",
                _ConsumerStub("guild.order:recruit", "guild", PriorityTier.P1, True),
            ),
            _ConsumerMod(
                "island.resident",
                _ConsumerStub(
                    "island.resident:deliver", "resident", PriorityTier.P1, True
                ),
            ),
            _ConsumerMod(
                "island.farm",
                _ConsumerStub("island.farm:replant", None, PriorityTier.P3, False),
            ),
        ]
    )
    harness.ledger.set_inventory_snapshot(stock=dict(sim["stock"]))
    scheduler = TaskScheduler(
        registry=reg,
        ledger=harness.ledger,
        fact_store=cycle_ctx.fact_store,
        clock_fn=harness.bundle.clock.now_ms,
    )
    await scheduler.hydrate(cycle_ctx)
    steps = await scheduler.drain_until_quiescent(cycle_ctx, max_steps=15)
    exec_ids = [s.task_id for s in steps]

    # 1. 下游硬依赖消费者自动拉起单一原子 island.factory:produce，且未被 P1 消费者反抢占
    assert exec_ids[0] == "island.factory:produce"
    assert exec_ids.count("island.factory:produce") == 1
    assert sim["hud_enter_count"] == 1
    assert sim["hud_exit_count"] == 1

    # 2. 联盟募兵、居民订单、农田均直接消费 island.factory:produce 产出的 FACT_FACTORY_SNAPSHOT
    for consumer_id in (
        "guild.order:recruit",
        "island.resident:deliver",
        "island.farm:replant",
    ):
        assert (
            observed_by_consumers[consumer_id]["producer"] == "island.factory:produce"
        )
        assert observed_by_consumers[consumer_id]["factories"] == ["建材厂", "材料厂"]

    # 3. 工厂卡片投影完整无回归（不依赖任何旧 collect 输出）
    card = fac_mod.build_card(cycle_ctx)
    assert card.card_name == "工厂"
    assert card.overview is not None
    assert len(card.overview["factories"]) == 2
    assert card.latest is not None and "工厂排产完成" in card.latest["title"]

    # 4. 工厂阶段收口为单一任务（农田已脱离旧阶段序成为独立持久化循环模块），工厂 5m 底线与农田独立 +2m 唤醒完全正确
    assert CORE_ECONOMY_ORDERED_STAGES[0] == ("island.factory:produce",)
    base_ms = 1_766_000_000_000
    wake_fac, src_fac = compute_factory_independent_wake_at_ms(
        now_ms=base_ms,
        earliest_production_ms=base_ms + 120_000,
        factory_min_next_visit_at_ms=base_ms + 300_000,
    )
    assert (wake_fac, src_fac) == (base_ms + 300_000, "factory_shortest")
    from backend.engine.core.contracts import WakeupCandidate

    fac_cand = WakeupCandidate(
        wake_at_ms=base_ms + 600_000,
        source="factory_shortest",
        module_id="island.factory",
    )
    farm_wake_ms = compute_farm_wakeup_at_ms(base_ms + 60_000)
    assert farm_wake_ms is not None
    farm_cand = WakeupCandidate(
        wake_at_ms=farm_wake_ms,
        source="farm_shortest",
        module_id="island.farm",
    )
    winner = select_earliest_wakeup([fac_cand, farm_cand])
    assert DEFAULT_FARM_WAKEUP_DELAY_S == 120.0
    assert winner is not None
    assert (winner.wake_at_ms, winner.source) == (base_ms + 180_000, "farm_shortest")


def test_empty_title_never_reports_degraded_while_non_empty_unrecognized_title_still_reports() -> (
    None
):
    """PR #184 Standards #1: 空标题（面板未打开/过渡帧）严禁上报降级留证；真实非空未收录标题照常上报。"""

    class _SafetySpy:
        def __init__(self, degradation: Any) -> None:
            self.degradation = degradation
            self.reported: list[str] = []

        def check_interrupt(self) -> None:
            return None

        async def report_building_degraded(
            self, building_label: str, **_kwargs: Any
        ) -> None:
            self.reported.append(building_label)

    # (A) enter：空标题 / 纯空白标题 -> 验真失败但 0 次 report_building_degraded
    for blank_title in ("", "   "):
        unit, _reg, harness, sim = _build_atomic_factory_sim(
            ring=[("材料厂", 2)],
            initial_stock={"碎布": 5000, "布匹": 10},
            item_real_durations_s={"布匹": 0.0},
        )
        safety_spy = _SafetySpy(harness.ctx.degradation)
        harness.ctx.safety = safety_spy

        orig_ocr = harness.bundle.ocr._resolver

        def _blank_title_ocr(
            roi: Any,
            fid: str | None,
            roi_name: str | None,
            bbox: Any,
            _orig: Any = orig_ocr,
            _txt: str = blank_title,
        ) -> list[OcrLine]:
            if roi_name == "factory_title":
                return [OcrLine(_txt, 0.99)] if _txt else []
            return _orig(roi, fid, roi_name, bbox)

        harness.bundle.ocr._resolver = _blank_title_ocr
        entry_res = asyncio.run(unit.enter(harness.ctx))
        assert entry_res.verified is True
        assert entry_res.panel_session.get("entry_missed") is True
        assert safety_spy.reported == []
        draft = asyncio.run(unit.execute(harness.ctx, entry=entry_res))
        assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE

    # (B) enter：非空未收录标题 -> 同样不触发建筑/任务降级，转 5 分钟自动重试
    unit_u, _reg_u, harness_u, _sim_u = _build_atomic_factory_sim(
        ring=[("材料厂", 2)],
        initial_stock={"碎布": 5000, "布匹": 10},
        item_real_durations_s={"布匹": 0.0},
    )
    safety_u = _SafetySpy(harness_u.ctx.degradation)
    harness_u.ctx.safety = safety_u
    orig_ocr_u = harness_u.bundle.ocr._resolver

    def _unknown_title_ocr(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_title":
            return [OcrLine("神秘异界工坊 2级", 0.99)]
        return orig_ocr_u(roi, fid, roi_name, bbox)

    harness_u.bundle.ocr._resolver = _unknown_title_ocr
    entry_u = asyncio.run(unit_u.enter(harness_u.ctx))
    assert entry_u.verified is True
    assert entry_u.panel_session.get("entry_missed") is True
    assert safety_u.reported == []

    # (C) Wave 1 环状遍历中途：无论空标题还是非空未收录标题，均跳过不触发建筑降级
    unit_w, _reg_w, harness_w, sim_w = _build_atomic_factory_sim(
        ring=[("材料厂", 2), ("建材厂", 1), ("金属厂", 1)],
        initial_stock={"碎布": 5000, "海藻": 5000, "布匹": 50, "长绳": 10},
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
    )
    fp_w = resolve_factory_progress_state(harness_w.ctx)
    fp_w.permanent.permanent_instant_items.add("布匹")
    fp_w.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳")}
    fp_w.daily.daily_non_instant_items.add("长绳")
    fp_w.daily.observed_effective_durations_s["长绳"] = 600.0

    safety_w = _SafetySpy(harness_w.ctx.degradation)
    harness_w.ctx.safety = safety_w
    orig_ocr_w = harness_w.bundle.ocr._resolver

    def _wave1_mixed_title_ocr(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_title":
            if sim_w["ring_idx"] == 1:
                return []  # 过渡帧空标题 -> 跳过不降级
            if sim_w["ring_idx"] == 2:
                return [
                    OcrLine("未收录秘境窑 1级", 0.99)
                ]  # 非空未收录标题 -> 跳过不降级
        return orig_ocr_w(roi, fid, roi_name, bbox)

    harness_w.bundle.ocr._resolver = _wave1_mixed_title_ocr
    rep_w = _run_produce_unit(
        harness_w,
        unit_w,
        inject_stock={"碎布": 5000, "海藻": 5000, "布匹": 50, "长绳": 10},
    )
    assert rep_w.outcome.status is TaskOutcomeStatus.COMPLETED
    assert safety_w.reported == []

    # (D) 工厂倒计时 OCR 合理性上限 & 30 分钟单查唤醒上限
    from backend.engine.factory_progress_ledger import (
        sanitize_factory_countdown_seconds,
    )
    from backend.engine.modules.island.factory import (
        DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S,
        compute_factory_independent_wake_at_ms,
    )

    assert sanitize_factory_countdown_seconds(500 * 3600) is None
    assert sanitize_factory_countdown_seconds(3600, recipe_duration_s=300) is None
    assert sanitize_factory_countdown_seconds(500, recipe_duration_s=300) == 500.0
    assert sanitize_factory_countdown_seconds(3600, recipe_duration_s=7200) == 3600.0

    now_ms = 1_798_334_000_000
    wake_capped, tag_capped = compute_factory_independent_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=now_ms + 90 * 60 * 1000,
    )
    assert tag_capped == "factory_shortest"
    assert wake_capped == now_ms + int(DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S * 1000)

    wake_short, _ = compute_factory_independent_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=now_ms + 10 * 60 * 1000,
    )
    assert wake_short == now_ms + 10 * 60 * 1000


def test_wave2_handles_fallback_probe_5s_and_converts_naturally_drained_factory_to_empty() -> (
    None
):
    """PR #184 Spec #7 & Standards #2: Wave 2 到达短剩余非空厂遇 fallback_probe_5s 必须执行 5s 兜底复截，清空后切入空厂逻辑。"""
    ring = [("材料厂", 2), ("建材厂", 2)]
    init_stock = {
        "碎布": 5000,
        "海藻": 5000,
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "粗纸": 50,
        "布匹": 50,
        "长绳": 10,
        "木板": 47,  # 建材厂已知秒产，缺 3 件
        "墙纸": 10,  # 建材厂非秒产 600s
    }
    # 建材厂在 Wave 1 剩 12s（>= 5s -> Wave 1 记为短剩余非空厂，不等待）；
    # 在 Wave 2 到达建材厂时，将其倒计时设为不可读（fallback_probe_5s）且剩余仅 2s，
    # 必须走 5s 兜底复截等待自然清空 -> 自动转空厂先补木板至 50 再排入墙纸！
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "布匹": 0.0,
            "木板": 0.0,
            "长绳": 120.0,
            "墙纸": 120.0,
        },
        initial_queues={"建材厂": [("墙纸", 12.0)]},
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"布匹", "木板"})
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板", "墙纸"),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "墙纸"})
    fp.daily.observed_effective_durations_s.update({"长绳": 120.0, "墙纸": 120.0})

    orig_click = harness.bundle.raw_input.click
    wave2_arrived_bm = False

    def _hook_click(
        x: float, y: float, *, safe_radius_px=None, label: str = ""
    ) -> None:
        nonlocal wave2_arrived_bm
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if (
            "task_produce_wave2" in label
            and ring[sim["ring_idx"]][0] == "建材厂"
            and not wave2_arrived_bm
        ):
            wave2_arrived_bm = True
            # 模拟到达建材厂时队首仅剩 2s 且倒计时 OCR 不可读 -> 触发 fallback_probe_5s
            sim["queues"]["建材厂"] = [("墙纸", harness.bundle.clock.monotonic() + 2.0)]
            sim["unreadable_countdown"].add("建材厂")

    harness.bundle.raw_input.click = _hook_click  # type: ignore[method-assign]

    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert wave2_arrived_bm is True
    # 5s 兜底复截等待自然清空后，必须切入空厂逻辑：先补满秒产木板至 50，再排入新墙纸保证结束非空！
    assert sim["stock"]["木板"] == 50
    assert len(sim["queues"]["建材厂"]) >= 1
    assert all(it == "墙纸" for it, _ in sim["queues"]["建材厂"])
    assert any(b == "建材厂" and it == "墙纸" for b, it, _ in sim["produce_events"])


def test_wave2_exits_scheduling_when_post_promotion_instant_topup_blocks_slot1() -> (
    None
):
    """PR #184 Spec #8 & Standards #3: 第 1 槽晋升秒产后原地补秒产触发自愈降级塞住队首时，必须立即退出空厂续排并保留槽 1。"""
    ring = [("建材厂", 9)]
    init_stock = {
        "木材": 25,  # 仅够补 1 件木板，确保队列仅占 1/6（仍留 5 个空位），严格验证并非因队满退出
        "废金属": 5000,
        "塑料": 5000,
        "玻璃": 5000,
        "橡胶": 50,
        "防水漆": 50,
        "颜料": 50,
        "彩陶黏土": 50,
        "木板": 50,  # Wave 1 已满 50（暂不触发点击），但实机真实耗时 600s（误标永久秒产，待消耗后触发自愈降级）
        "防水地板": 0,  # 未知耗时且库存最低，耗 20 木板，实机 0s -> Wave 2 第 1 槽探测晋升秒产并拉起补木板
        "琉璃瓦": 10,  # 已知 600s 非秒产（同阶，库存高于防水地板，确保先选防水地板）
    }
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "防水地板": 0.0,
            "木板": 600.0,  # 误标永久秒产，补点时触发自愈降级并塞住第 1 槽！
            "琉璃瓦": 600.0,
        },
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("木板")
    fp.daily.unlocked_items_by_building = {"建材厂": ("木板", "防水地板", "琉璃瓦")}
    fp.daily.daily_non_instant_items.add("琉璃瓦")
    fp.daily.observed_effective_durations_s["琉璃瓦"] = 600.0

    rep = _run_produce_unit(
        harness,
        unit,
        inject_stock=init_stock,
    )
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    # 防水地板已成功晋升秒产，补木板触发自愈降级塞住第 1 槽 -> 必须立即退出，绝不再排入琉璃瓦，也不得覆写账本丢掉木板槽 1！
    assert "防水地板" in fp.permanent.permanent_instant_items
    assert not any(it == "琉璃瓦" for _, it, _ in sim["produce_events"])
    assert [it for it, _ in sim["queues"]["建材厂"]] == ["木板"]
    dyn_bm = fp.dynamic.buildings.get("建材厂")
    assert dyn_bm is not None
    assert dyn_bm.queue_slots == ("木板",)


def test_instant_ocr_verify_stops_after_one_round_when_obs_stock_none_reports_optimistic_delta_but_ocr_shows_zero_growth() -> (
    None
):
    """PR #184 Spec #9: 批量前详情卡库存未读(obs_stock=None)导致乐观记账 reported>0，但 OCR 复核显示 0 增长时必须第 1 轮即止。"""
    # 场景：布匹初始 47（缺 3 件），所有点击全部吞点（真实库存恒为 47）。
    # 第 1 轮选格前置详情卡隐藏库存行（obs_stock=None）-> 走单点乐观分支记录 reported=3，
    # 随后整厂 OCR 复核能正常读到真实库存 47（ocr_verified=True, gross_observed=0）。
    # 必须严格在第 1 轮即止（总点击 3 次），绝不可被 max(reported, gross_observed) 掩盖空跑满 3 轮（9 次）！
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 5000, "布匹": 47},
        item_real_durations_s={"布匹": 0.0},
        initial_claimable={
            "材料厂"
        },  # 场内已有残留可领取气泡，使 obs_stock=None 单点分支乐观报告 reported=3
        swallow_plan={"布匹": [True] * 20},
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {"材料厂": ("布匹",)}

    orig_ocr = harness.bundle.ocr._resolver
    swallowed_clicks = 0
    orig_click = harness.bundle.raw_input.click

    # 控制 OCR：
    # - 点击前与点击瞬间隐藏详情卡库存行（obs_stock is None -> 走乐观单点分支），并在点击后首帧给出短暂 00:00:01
    #   动画读数使单点分支乐观返回 crafted_instant（reported=3），但服务端吞点真实库存恒为 47；
    # - 3 次点击结束进入整厂 OCR 复核时，详情卡清晰读出真实库存 47/50（ocr_verified=True, gross_observed=0）。
    just_clicked = False
    post_click_detail_skipped = False
    verify_done_for_click_count = 0

    def _count_click(
        x: float, y: float, *, safe_radius_px=None, label: str = ""
    ) -> None:
        nonlocal swallowed_clicks, just_clicked, post_click_detail_skipped
        if ":produce:" in label and label.endswith(":布匹"):
            swallowed_clicks += 1
            just_clicked = True
            post_click_detail_skipped = False
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)

    harness.bundle.raw_input.click = _count_click  # type: ignore[method-assign]

    def _ocr_hide_pre_detail_show_verify(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        nonlocal just_clicked, post_click_detail_skipped, verify_done_for_click_count
        if roi_name == "factory_slot1_countdown" and just_clicked:
            just_clicked = False
            return [OcrLine("00:00:01", 0.99)]
        if roi_name == "factory_recipe_detail" and sim["selected"] == "布匹":
            # 每轮第 3 次点击后：跳过点击自身 post_frame 的 1 次详情指纹读取，
            # 紧接着的整厂 OCR 复核（_verify_building_stocks_via_ocr）清晰返回真实库存 47/50！
            if (
                swallowed_clicks > 0
                and swallowed_clicks % 3 == 0
                and not just_clicked
                and verify_done_for_click_count != swallowed_clicks
            ):
                if not post_click_detail_skipped:
                    post_click_detail_skipped = True
                    return [OcrLine("布匹", 0.99)]
                verify_done_for_click_count = swallowed_clicks
                return [OcrLine("布匹", 0.99), OcrLine("库存: 47/50", 0.99)]
            return [OcrLine("布匹", 0.99)]
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_hide_pre_detail_show_verify

    rep = _run_produce_unit(
        harness,
        unit,
        inject_stock={"碎布": 5000, "布匹": 47},
    )
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert sim["stock"]["布匹"] == 47
    # 严格第 1 轮（3 次）即止，绝不空跑第 2/3 轮（6~9 次）！
    assert swallowed_clicks == 3


def test_observe_building_panel_queue_parses_zero_countdown_as_zero_not_none_and_dead_helper_removed() -> (
    None
):
    """PR #184 Spec #10 & Standards #4: 00:00 倒计时必须解析为 0.0 而非 None；死函数 fill_non_empty_building_instant_slots 已移除。"""
    from backend.engine.modules.island.factory import instant_ops
    from backend.engine.modules.island.factory.click_ops import (
        _observe_building_panel_queue,
    )

    assert not hasattr(instant_ops, "fill_non_empty_building_instant_slots")

    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("材料厂", 2)],
        initial_stock={"碎布": 5000, "海藻": 5000, "布匹": 50, "长绳": 10},
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
        initial_queues={"材料厂": [("长绳", 10.0)]},
    )
    sim["screen"] = "factory"
    fp = resolve_factory_progress_state(harness.ctx)
    bldg_ordered = [
        n
        for n in harness.ctx.recipes.values()
        if n.category == "crafted" and n.building_official == "材料厂"
    ]
    orig_ocr = harness.bundle.ocr._resolver
    cd_override = "00:00"

    def _cd_ocr(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_slot1_countdown":
            return [OcrLine(cd_override, 0.99)] if cd_override else []
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _cd_ocr
    frame = harness.bundle.window.capture_frame()

    # 1. "00:00" -> 0.0（绝不可丢弃为 None 误触发 5s 兜底）
    res_zero = _observe_building_panel_queue(
        harness.ctx,
        frame,
        official_name="材料厂",
        ordered_recipes=bldg_ordered,
        level=2,
        first_pass_inspect_cells=False,
        state=fp,
        raw_inventory=dict(sim["stock"]),
    )
    assert res_zero[6] == 0.0

    # 2. "00:00:00" -> 0.0
    cd_override = "00:00:00"
    res_zero_hms = _observe_building_panel_queue(
        harness.ctx,
        frame,
        official_name="材料厂",
        ordered_recipes=bldg_ordered,
        level=2,
        first_pass_inspect_cells=False,
        state=fp,
        raw_inventory=dict(sim["stock"]),
    )
    assert res_zero_hms[6] == 0.0

    # 3. 空串或非时长乱码 -> 仍返回 None（倒计时不可读）
    for unreadable in ("", "生产中"):
        cd_override = unreadable
        res_unr = _observe_building_panel_queue(
            harness.ctx,
            frame,
            official_name="材料厂",
            ordered_recipes=bldg_ordered,
            level=2,
            first_pass_inspect_cells=False,
            state=fp,
            raw_inventory=dict(sim["stock"]),
        )
        assert res_unr[6] is None


def test_wave1_warm_known_blocked_ocrs_live_countdown_and_enables_wave2_topup() -> None:
    """方案 1（零额外切厂）：warm_known_blocked 命中时仍实机 OCR 第 1 槽倒计时；
    若游戏内已加速至 < cycleMinutes，Wave 1 立即刷新真实剩余时间与 next_claim_at_ms，
    并在 Wave 2 中顺利对该非空厂续排。
    """
    from backend.engine.factory_progress_ledger import BuildingQueueState

    ring = [("材料厂", 3), ("建材厂", 1)]
    init_stock = {
        "碎布": 5000,
        "海藻": 5000,
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "布匹": 50,
        "长绳": 10,
        "粗纸": 10,
        "木板": 10,
    }
    # 实机中材料厂队列第 1 槽实际只剩 60s（如玩家加速），但账本以为还剩 500s
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "布匹": 0.0,
            "长绳": 600.0,
            "粗纸": 120.0,
            "木板": 600.0,
        },
        initial_queues={
            "材料厂": [("长绳", 60.0)],
            "建材厂": [],
        },
        keep_stock=50,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳", "粗纸"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "粗纸", "木板"})
    fp.daily.observed_effective_durations_s.update(
        {"长绳": 600.0, "粗纸": 120.0, "木板": 600.0}
    )
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=500.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 500_000,
        ),
        "建材厂": BuildingQueueState(
            "建材厂",
            (),
            slot1_remaining_s=None,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=None,
        ),
    }

    countdown_ocrs: list[str] = []
    orig_ocr = harness.bundle.ocr._resolver

    def _spy_ocr(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_slot1_countdown" and sim["screen"] == "factory":
            countdown_ocrs.append(ring[sim["ring_idx"]][0])
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _spy_ocr

    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    # Wave 1 经过材料厂时必须真实读取第 1 槽倒计时 OCR
    assert "材料厂" in countdown_ocrs
    # 材料厂被 Wave 2 识别为剩余 ~60s < 300s，并在空槽续排粗纸（60 + 120 + 120 = 300s）
    mat_produced = [it for b, it, _ in sim["produce_events"] if b == "材料厂"]
    assert "粗纸" in mat_produced
    a_state = fp.dynamic.buildings["材料厂"]
    assert a_state.next_claim_at_ms is not None
    assert a_state.next_claim_at_ms < t0_ms + 400_000


def test_wave1_warm_known_blocked_exits_fast_path_when_live_countdown_under_5s() -> (
    None
):
    """warm_known_blocked 命中但实机倒计时已加速到 < 5s 时，退出快速路径并按空厂补秒产与排产。"""
    from backend.engine.factory_progress_ledger import BuildingQueueState

    ring = [("材料厂", 3), ("建材厂", 1)]
    init_stock = {
        "碎布": 5000,
        "海藻": 5000,
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "布匹": 45,  # 秒产未满，转空厂后应原地补满至 50
        "长绳": 10,
        "木板": 10,
    }
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "木板": 600.0},
        initial_queues={
            "材料厂": [("长绳", 3.0)],  # 实机仅剩 3s < 5s
            "建材厂": [],
        },
        keep_stock=50,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s.update({"长绳": 600.0, "木板": 600.0})
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=500.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 500_000,
        ),
        "建材厂": BuildingQueueState(
            "建材厂",
            (),
            slot1_remaining_s=None,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=None,
        ),
    }

    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    # 实机 < 5s 清空后已原地补满秒产布匹，并重新排入长绳
    assert sim["stock"]["布匹"] == 50
    mat_produced = [it for b, it, _ in sim["produce_events"] if b == "材料厂"]
    assert "布匹" in mat_produced
    assert "长绳" in mat_produced


def test_wave1_warm_known_blocked_unreadable_countdown_falls_back_to_decayed_ledger() -> (
    None
):
    """warm_known_blocked 命中且当前帧第 1 槽倒计时 OCR 偶发为空时，安全回退账本衰减值不误判空厂。"""
    from backend.engine.factory_progress_ledger import BuildingQueueState

    ring = [("材料厂", 2), ("建材厂", 1)]
    init_stock = {
        "碎布": 5000,
        "海藻": 5000,
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "布匹": 50,
        "长绳": 10,
        "木板": 10,
    }
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "木板": 600.0},
        initial_queues={
            "材料厂": [("长绳", 600.0)],
            "建材厂": [],
        },
        unreadable_countdown_buildings={"材料厂"},
        keep_stock=50,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s.update({"长绳": 600.0, "木板": 600.0})
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=600.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 600_000,
        ),
        "建材厂": BuildingQueueState(
            "建材厂",
            (),
            slot1_remaining_s=None,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=None,
        ),
    }

    harness.bundle.clock.advance(200.0)
    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    a_state = fp.dynamic.buildings["材料厂"]
    assert a_state.next_claim_at_ms == t0_ms + 600_000
    assert a_state.slot1_remaining_s is not None
    assert 395.0 <= a_state.slot1_remaining_s <= 405.0
    assert [it for b, it, _ in sim["produce_events"] if b == "材料厂"] == []


def test_wave1_warm_known_blocked_within_2s_tolerance_preserves_next_claim() -> None:
    """warm_known_blocked 实机 OCR 与账本衰减在 2 秒整秒取整容差内时，保留原 next_claim_at_ms 不后推。"""
    from backend.engine.factory_progress_ledger import BuildingQueueState

    ring = [("材料厂", 2), ("建材厂", 1)]
    init_stock = {
        "碎布": 5000,
        "海藻": 5000,
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "布匹": 50,
        "长绳": 10,
        "木板": 10,
    }
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "木板": 600.0},
        initial_queues={
            "材料厂": [("长绳", 600.0)],
            "建材厂": [],
        },
        keep_stock=50,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s.update({"长绳": 600.0, "木板": 600.0})
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=600.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 600_000,
        ),
        "建材厂": BuildingQueueState(
            "建材厂",
            (),
            slot1_remaining_s=None,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=None,
        ),
    }

    countdown_ocrs: list[str] = []
    orig_ocr = harness.bundle.ocr._resolver

    def _spy_ocr(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_slot1_countdown" and sim["screen"] == "factory":
            countdown_ocrs.append(ring[sim["ring_idx"]][0])
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _spy_ocr

    # 推进 200.4s，实机 OCR 与账本衰减处于 2 秒整秒取整容差内，保留原 next_claim_at_ms
    harness.bundle.clock.advance(200.4)
    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert "材料厂" in countdown_ocrs
    a_state = fp.dynamic.buildings["材料厂"]
    assert a_state.next_claim_at_ms == t0_ms + 600_000
    assert a_state.slot1_remaining_s is not None
    assert 395.0 <= a_state.slot1_remaining_s <= 402.0
    # 0 额外切厂：仅 Wave 1 绕环经过材料厂时做 1 次倒计时 OCR，Wave 2 不再访问材料厂
    assert countdown_ocrs.count("材料厂") == 1
    assert [it for b, it, _ in sim["produce_events"] if b == "材料厂"] == []
    assert sim["visited_steps"] == ["材料厂", "建材厂", "材料厂", "建材厂"]


def test_wave1_special_building_with_snap1_prefers_live_countdown_ocr_over_stale_ledger() -> (
    None
):
    """选种厂已有同波 snap1 且账本误以为还剩 500s 时，Wave 1 仍优先实机 OCR 第 1 槽倒计时；
    若实机只剩 3s（< 5s），立即等清空转空厂逻辑并原地补产，而非沿用过期账本跳过。
    """
    from backend.engine.core.contracts import FactScope
    from backend.engine.factory_progress_ledger import BuildingQueueState
    from backend.engine.pipeline_types import FactoryBuildingSnapshot

    ring = [("选种厂", 1), ("建材厂", 1)]
    init_stock = {
        "绿洲原种": 50000,
        "小麦种子": 2,
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "木板": 10,
    }
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"小麦种子": 120.0, "木板": 600.0},
        initial_queues={
            "选种厂": [("小麦种子", 3.0)],
            "建材厂": [],
        },  # 实机仅剩 3s < 5s
        disabled_factories=["军工厂"],
        seed_restock=True,
        keep_stock=50,
        inject_pre_snapshot=False,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.daily.unlocked_items_by_building = {
        "选种厂": ("小麦种子",),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"小麦种子", "木板"})
    fp.daily.observed_effective_durations_s.update({"小麦种子": 120.0, "木板": 600.0})
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "选种厂": BuildingQueueState(
            "选种厂",
            ("小麦种子",),
            slot1_remaining_s=500.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 500_000,
        ),
        "建材厂": BuildingQueueState(
            "建材厂",
            (),
            slot1_remaining_s=None,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=None,
        ),
    }
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {
                "选种厂": FactoryBuildingSnapshot(
                    official_name="选种厂",
                    short_name="种子厂",
                    level=1,
                    claimed_finished=False,
                    stock={"小麦种子": 2},
                    in_progress={"小麦种子": 1},
                    queue_occupied=1,
                    queue_capacity=6,
                    free_slots=5,
                )
            },
            "visited_buildings": ("选种厂", "建材厂"),
            "unlocked_items_by_building": {
                "选种厂": frozenset({"小麦种子"}),
                "建材厂": frozenset({"木板"}),
            },
            "free_slots_by_building": {"选种厂": 5, "建材厂": 6},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=t0_ms,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )

    countdown_ocrs: list[str] = []
    orig_ocr = harness.bundle.ocr._resolver

    def _spy_ocr(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_slot1_countdown" and sim["screen"] == "factory":
            countdown_ocrs.append(ring[sim["ring_idx"]][0])
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _spy_ocr

    harness.demand_table.set_demands(
        "island.farm:plant", {"小麦种子": 10}, demand_source="farm"
    )
    rep = _run_produce_unit(
        harness,
        unit,
        inject_stock=init_stock,
    )
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert "选种厂" in countdown_ocrs
    # 3s 实机倒计时自然清空后应继续排入小麦种子，且 next_claim_at_ms 按新入队重算（远小于 t0+500s）
    assert any(b == "选种厂" and it == "小麦种子" for b, it, _ in sim["produce_events"])
    sf_state = fp.dynamic.buildings["选种厂"]
    assert sf_state.next_claim_at_ms is not None
    assert sf_state.next_claim_at_ms < t0_ms + 400_000


def test_wave2_single_unlocked_item_building_covers_cycle_while_multi_item_stays_capped() -> (
    None
):
    """端到端：仅解锁 1 个产品的建材厂（木板 200s，周期 300s）允许排 2 件（400s >= 300s）刚好覆盖周期；
    同环解锁 2 个产品的材料厂（布匹秒产已满 + 长绳 200s）仍严格 <= 300s 只排 1 件长绳。
    """
    ring = [("建材厂", 1), ("材料厂", 2)]
    init_stock = {
        "碎布": 5000,
        "海藻": 5000,
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "布匹": 50,
        "长绳": 10,
        "木板": 10,
    }
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 200.0, "木板": 200.0},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "建材厂": ("木板",),
        "材料厂": ("布匹", "长绳"),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s.update({"长绳": 200.0, "木板": 200.0})
    fp.daily.duration_refreshed_day_by_item.update(
        {"长绳": fp.daily.day_key, "木板": fp.daily.day_key}
    )

    rep = _run_produce_unit(harness, unit, inject_stock=init_stock)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED

    bm_produced = [it for b, it, _ in sim["produce_events"] if b == "建材厂"]
    mat_produced = [it for b, it, _ in sim["produce_events"] if b == "材料厂"]
    # 建材厂仅解锁 1 个产品木板（200s，周期 300s）-> 排 2 件（400s）刚好覆盖周期即停
    assert bm_produced == ["木板", "木板"]
    # 材料厂解锁 2 个产品（布匹+长绳），即使布匹满仓也严守 <= 300s 仅排 1 件长绳
    assert mat_produced == ["长绳"]
