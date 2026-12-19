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
        harness.ledger.update_demands("guild_order", dict(inject_demands))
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
        "swallow_queues": {
            k: list(v) for k, v in (swallow_plan or {}).items()
        },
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

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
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


def test_atomic_single_hud_entry_publishes_snapshot_independently_and_on_step0_skip() -> None:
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


def test_claim_bubble_only_once_before_leaving_never_on_entry_or_mid_craft_or_pass_through() -> None:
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
            assert "claim_before_leave" in label, f"禁止非离厂边界点气泡: {bldg} -> {label}"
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


def test_instant_ocr_verify_bounded_loop_recovers_swallowed_clicks_and_bounds_at_3_or_zero_growth() -> None:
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


def test_entry_under_5s_empties_to_empty_ge_5s_zero_wait_and_unreadable_falls_back_5s() -> None:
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


def test_wave1_cross_factory_instant_convergence_and_special_buildings_in_place() -> None:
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


def test_wave2_shortest_first_zero_backtrack_skips_idle_and_tops_up_own_instants_in_place() -> None:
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
            "长绳": 5,   # 离线最优先，但实机详情卡真实缺海藻（覆盖为 0）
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
        initial_queues={"材料厂": [("长绳", 6.0)]},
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
    # 材料厂在 Wave 2 到达时原队列已自然清空 -> 自动转空厂逻辑：先补满 4 件秒产布匹(46->50)，再按空厂规则排入 600s 长绳！
    mat_events = [it for b, it, _ in sim3["produce_events"] if b == "材料厂"]
    assert mat_events == ["布匹", "布匹", "布匹", "布匹", "长绳"]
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
            "粗纸": 5,   # 耗木材，缺口比长绳更大
            "长绳": 10,  # 仅耗碎布+海藻（不耗木材），可造替代项！
            "木板": 10,  # 120s，消耗 20 木材 + 20 废金属 + 20 塑料
        },
        item_real_durations_s={"布匹": 0.0, "木板": 120.0, "粗纸": 600.0, "长绳": 600.0},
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
async def test_full_scheduler_downstream_hard_consumers_pull_single_atomic_produce_and_card_projection() -> None:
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
    from backend.engine.three_module_loop import (
        DEFAULT_FARM_WAKEUP_DELAY_S,
        THREE_MODULE_ORDERED_STAGES,
        compute_shortest_production_wake_at_ms,
    )

    observed_by_consumers: dict[str, dict[str, Any]] = {}

    class _ConsumerStub(BaseAutonomousTask):
        def __init__(self, task_id: str, demand_source: str | None, tier: PriorityTier, hard: bool) -> None:
            self.descriptor = TaskDescriptor(
                task_id=task_id,
                display_name=task_id,
                role=TaskRole.CONSUMER if demand_source else TaskRole.PRODUCER,
                default_tier=tier,
                default_order=20,
                demand_source=demand_source,
                supplies_categories=("crop",) if not demand_source else (),
                requires_facts=(FactRequirement(fact_key=FACT_FACTORY_SNAPSHOT, hard=hard),),
                leaves_clean_hud=False,
            )

        async def execute(self, ctx, *, entry, session=None) -> TaskExecutionDraft:
            _ = (entry, session)
            fact = ctx.fact_store.get_fact(FACT_FACTORY_SNAPSHOT) if ctx.fact_store is not None else None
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
            self.descriptor = ModuleDescriptor(module_id=module_id, target_card="工厂", domain="island")
            self.units = (unit,)

    _prod_unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("材料厂", 2), ("建材厂", 1)],
        initial_stock={"碎布": 5000, "海藻": 5000, "木材": 5000, "废金属": 5000, "塑料": 5000, "布匹": 48, "长绳": 10, "木板": 10},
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
    cycle_ctx.factory_progress_state = resolve_factory_progress_state(harness.ctx)
    fp = cycle_ctx.factory_progress_state
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.day_key = cycle_ctx.day_key
    fp.daily.non_instant_calibrated_day_key = cycle_ctx.day_key
    fp.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳"), "建材厂": ("木板",)}
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s.update({"长绳": 600.0, "木板": 600.0})

    fac_mod = IslandFactoryModule()
    reg = ModuleRegistry(
        [
            fac_mod,
            _ConsumerMod("guild.order", _ConsumerStub("guild.order:recruit", "guild", PriorityTier.P1, True)),
            _ConsumerMod("island.resident", _ConsumerStub("island.resident:deliver", "resident", PriorityTier.P1, True)),
            _ConsumerMod("island.farm", _ConsumerStub("island.farm:replant", None, PriorityTier.P3, False)),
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
    for consumer_id in ("guild.order:recruit", "island.resident:deliver", "island.farm:replant"):
        assert observed_by_consumers[consumer_id]["producer"] == "island.factory:produce"
        assert observed_by_consumers[consumer_id]["factories"] == ["建材厂", "材料厂"]

    # 3. 工厂卡片投影完整无回归（不依赖任何旧 collect 输出）
    card = fac_mod.build_card(cycle_ctx)
    assert card.card_name == "工厂"
    assert card.overview is not None
    assert len(card.overview["factories"]) == 2
    assert card.latest is not None and "工厂排产完成" in card.latest["title"]

    # 4. 三模块循环工厂阶段收口为单一任务，工厂 5m 底线与农田独立 +2m 唤醒完全正确
    assert THREE_MODULE_ORDERED_STAGES[1] == ("island.factory:produce",)
    base_ms = 1_766_000_000_000
    wake_fac, src_fac = compute_shortest_production_wake_at_ms(
        now_ms=base_ms,
        earliest_production_ms=base_ms + 120_000,
        factory_min_next_visit_at_ms=base_ms + 300_000,
    )
    assert (wake_fac, src_fac) == (base_ms + 300_000, "factory_shortest")
    wake_farm, src_farm = compute_shortest_production_wake_at_ms(
        now_ms=base_ms,
        earliest_production_ms=base_ms + 600_000,
        factory_min_next_visit_at_ms=base_ms + 300_000,
        earliest_farm_ms=base_ms + 60_000,
    )
    assert DEFAULT_FARM_WAKEUP_DELAY_S == 120.0
    assert (wake_farm, src_farm) == (base_ms + 180_000, "farm_shortest")
