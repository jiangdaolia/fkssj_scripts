"""统一 `island.factory:produce` 4 步执行闭环端到端集成测试（Issue #158 / #159 / ADR-0020）。

覆盖 10 大核心场景：
1. 订单 + 水位合并（订单高优且单件 >5 分钟也只排 1 个并记录 `next_claim_at_ms`）；
2. 短耗时动态重算混排至 >5 分钟（已知耗时 0 等待不等 5 秒）；
3. 第 1 槽未知等 5 秒（出队转永久秒产原地补满 vs 5 秒后仍在队列算 `remaining_s + 5.0` 入当日表再 0 等待续排）；
4. 第 2 槽遇未知排 1 个即停，`next_claim_at_ms` 停在前面已知部分完工；
5. 按详情卡消耗精准定向回补（消耗别厂秒产定向回补 + 本厂空位补秒产至 6/6；未消耗秒产零额外绕厂）；
6. 玩家手排非空厂绝不取消原队 + 记录 `next_claim_at_ms` + 空位补秒产至 6/6 + 人工退让清动态层重扫；
7. 未到全厂最早 `next_claim_at_ms` 且无空厂/空位秒产可做时 0 点击跳过并返回 `min(next_claim_at_ms)` 定点唤醒；
8. 配置监听路径（`keepStock` / `freshWaterStock`）与卡片投影完整无遗漏；
9. 玩家手排多槽（2 个已知短耗时 2 分钟 + 3 分钟；1 个已知短/长耗时 + 1 个未知项）的 `next_claim_at_ms` 推算与不取消原队；
10. 多厂全链路闭环（第 3 步先排无秒产厂 → 消耗别厂秒产定向回补 → 最后排带秒产厂并本厂空位补秒产 → 退出后全厂 `min(next_claim_at_ms)` 0 点击跳过）。
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from typing import Any

import pytest

from backend.engine.core.contracts import FactScope, TaskOutcomeStatus
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_progress_bridge import (
    build_factory_progress_consumer,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    BuildingQueueState,
    mark_item_slot1_duration_refreshed,
    rollover_if_new_day,
)
from backend.engine.modules.island.factory import (
    FACT_FACTORY_SNAPSHOT,
    IslandFactoryModule,
)
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine, OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _build_unified_produce_sim(
    *,
    ring: list[tuple[str, int]],
    initial_stock: dict[str, int],
    item_real_durations_s: dict[str, float],
    initial_queues: dict[str, list[tuple[str, float]]] | None = None,
    keep_stock: int = 50,
    fresh_water_stock: int = 0,
    demand_produce: bool = True,
    probe_enabled: bool = True,
    batch_enabled: bool = True,
    factory_cfg_overrides: dict[str, Any] | None = None,
) -> tuple[Any, ModuleRegistry, Any, dict[str, Any]]:
    """构造可精确模拟时间推进、队列倒计时、5 秒探测、详情卡真值与定向切厂的统一执行测试夹具。"""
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
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]
    if factory_cfg_overrides:
        cfg["island"]["factory"].update(factory_cfg_overrides)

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
        "claimable": set(),
        "produce_events": [],  # list[(bldg, item, mono_s)]
        "visited_steps": [],  # list[bldg]
    }

    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {},
            "visited_buildings": tuple(b for b, _ in ring),
            "free_slots_by_building": {
                b: max(0, 6 - len(queues[b])) for b, _ in ring
            },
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
                f"u_{bldg}_{q_len}_{len(sim['produce_events'])}_{clock.monotonic():.2f}"
                if sim["screen"] == "factory"
                else "hud"
            ),
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        _tick()
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            sim["screen"] = "factory"
            sim["ring_idx"] = 0
            sim["selected"] = ""
            sim["visited_steps"].append(ring[0][0])
        elif "close_factory_panel" in label:
            sim["screen"] = "hud"
        elif "factory_prev_arrow" in label:
            sim["ring_idx"] = (sim["ring_idx"] + 1) % len(ring)
            sim["selected"] = ""
            sim["visited_steps"].append(ring[sim["ring_idx"]][0])
        elif "factory_next_arrow" in label:
            sim["ring_idx"] = (sim["ring_idx"] - 1) % len(ring)
            sim["selected"] = ""
            sim["visited_steps"].append(ring[sim["ring_idx"]][0])
        elif "select_recipe:" in label or "inspect_recipe:" in label:
            sim["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            bldg = ring[sim["ring_idx"]][0]
            node = harness.ctx.recipes[item]
            for ing_name, req_qty in node.ingredients:
                if req_qty > 0:
                    sim["stock"][ing_name] = max(
                        0, sim["stock"].get(ing_name, 0) - int(req_qty)
                    )
            now = clock.monotonic()
            dur = float(item_real_durations_s.get(item, 600.0))
            sim["produce_events"].append((bldg, item, now))
            q = sim["queues"][bldg]
            if dur <= 0.0 and not q:
                sim["stock"][item] = min(50, sim["stock"].get(item, 0) + 1)
                sim["claimable"].add(bldg)
            else:
                start_t = q[-1][1] if q else now
                q.append((item, start_t + max(0.0, dur)))
        elif "claim" in label:
            sim["claimable"].discard(ring[sim["ring_idx"]][0])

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
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            sel = sim["selected"]
            if sel:
                return [
                    OcrLine(sel, 0.99),
                    OcrLine(f"库存: {sim['stock'].get(sel, 0)}/50", 0.99),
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
                return [
                    OcrLine(f"{ing} {sim['stock'].get(ing, 0)}/{qty}", 0.99)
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


def test_unified_order_and_restock_merged_single_long_item_stops_after_one() -> None:
    """场景 1：订单 + 水位合并；订单优先级高于备货水位，单件 >5 分钟的订单也只排 1 个并记录 `next_claim_at_ms`。"""
    ring = [("材料厂", 3)]
    init_stock = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "塑料": 2000,
        "布匹": 50,
        "长绳": 5,   # 备货水位更缺，但无订单
        "粗纸": 20,  # 有订单刚性缺口 3 件（单件 600s > 300s）
    }
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "粗纸": 600.0},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.observed_effective_durations_s["粗纸"] = 600.0
    fp.daily.observed_effective_durations_s["长绳"] = 600.0
    fp.daily.daily_non_instant_items.update({"粗纸", "长绳"})

    t_before_ms = harness.ctx.now_ms()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_demands={"粗纸": 23},  # 已有 20 件，净订单缺口 3 件
        )
    )
    assert rep.ok is True
    # 订单项粗纸抢先于更缺的长绳排入，且因单件 600s > 300s 仅排 1 个即停！
    assert [it for _, it, _ in sim["produce_events"]] == ["粗纸"]
    b_state = fp.dynamic.buildings["材料厂"]
    assert b_state.queue_slots == ("粗纸",)
    assert b_state.next_claim_at_ms is not None
    assert b_state.next_claim_at_ms >= t_before_ms + 600_000


def test_unified_short_duration_dynamic_mix_to_over_5min_with_zero_probe_wait() -> None:
    """场景 2（ADR-0024）：短耗时已知非秒产在统一 `<= 5 分钟` 上限内动态重算混排，全程 0 等待（不等 5 秒）。"""
    ring = [("材料厂", 3)]
    init_stock = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "塑料": 2000,
        "布匹": 50,
        "长绳": 30,  # 已知 120s（布匹秒产剥离后 w=3 -> 分母 150，30/150 == 10/50，首槽按槽位选长绳）
        "粗纸": 10,  # 已知 120s（w=1 -> 分母 50，排 1 件长绳后 31/150 > 10/50，动态重算交替混排）
    }
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 120.0},
        keep_stock=50,
        probe_enabled=True,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.observed_effective_durations_s["长绳"] = 120.0
    fp.daily.observed_effective_durations_s["粗纸"] = 120.0
    fp.daily.daily_non_instant_items.update({"长绳", "粗纸"})
    mark_item_slot1_duration_refreshed(fp, "长绳")
    mark_item_slot1_duration_refreshed(fp, "粗纸")

    t0 = harness.bundle.clock.monotonic()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    elapsed_s = harness.bundle.clock.monotonic() - t0
    assert rep.ok is True
    # ADR-0024 统一 <= 5 分钟封顶：2 件 × 120s = 240s <= 300s（第 3 件 360s > 300s 停手），且动态重算交替混排
    produced = [it for _, it, _ in sim["produce_events"]]
    assert len(produced) == 2
    assert set(produced) == {"长绳", "粗纸"}
    # 已知耗时 0 等待，绝不等 5 秒
    assert elapsed_s < 4.0
    b_state = fp.dynamic.buildings["材料厂"]
    assert len(b_state.queue_slots) == 2
    assert b_state.next_claim_at_ms is not None


def test_unified_slot1_unknown_5s_probe_instant_topup_vs_real_duration_learning() -> None:
    """场景 3：第 1 槽未知等 5 秒：
    (A) 5 秒内出队 -> 晋升永久秒产并原地补满；
    (B) 5 秒后仍在队列 -> 算出单件真实耗时 `remaining_s + 5.0` 入当日表，随后 0 等待再排第 2 件凑够 >5 分钟。
    """
    # --- (A) 第 1 槽未知布匹 1.5s 出队 -> 晋升永久秒产并原地补满至 50 ---
    unit_a, reg_a, harness_a, sim_a = _build_unified_produce_sim(
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 2000, "布匹": 46},
        item_real_durations_s={"布匹": 1.5},
        keep_stock=50,
        probe_enabled=True,
    )
    fp_a = resolve_factory_progress_state(harness_a.ctx)
    runner_a = StandaloneTaskRunner(registry=reg_a, executor=harness_a.executor)
    rep_a = asyncio.run(
        runner_a.run_task_unit(
            unit_a,
            harness_a.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "布匹": 46},
        )
    )
    assert rep_a.ok is True
    assert "布匹" in fp_a.permanent.permanent_instant_items
    assert sim_a["stock"]["布匹"] == 50

    # --- (B) 第 1 槽未知长绳真实耗时 120s -> 等 5 秒读到 ~115s -> 写入 ~120s 到当日表，再 0 等待排第 2 件凑至 240s <= 300s ---
    unit_b, reg_b, harness_b, sim_b = _build_unified_produce_sim(
        ring=[("材料厂", 2)],
        initial_stock={"碎布": 2000, "海藻": 2000, "布匹": 50, "长绳": 10},
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0},
        keep_stock=50,
        probe_enabled=True,
    )
    fp_b = resolve_factory_progress_state(harness_b.ctx)
    fp_b.permanent.permanent_instant_items.add("布匹")

    t0_b = harness_b.bundle.clock.monotonic()
    runner_b = StandaloneTaskRunner(registry=reg_b, executor=harness_b.executor)
    rep_b = asyncio.run(
        runner_b.run_task_unit(
            unit_b,
            harness_b.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "海藻": 2000, "布匹": 50, "长绳": 10},
        )
    )
    elapsed_b = harness_b.bundle.clock.monotonic() - t0_b
    assert rep_b.ok is True
    assert "长绳" in fp_b.daily.daily_non_instant_items
    learned_s = fp_b.daily.observed_effective_durations_s.get("长绳")
    assert learned_s is not None
    assert 118.0 <= learned_s <= 122.0
    # ADR-0024 <= 5m 封顶：排了 2 件长绳（240s <= 300s，第 3 件 360s > 300s 停手），且只等了第 1 件的 5 秒！
    assert [it for _, it, _ in sim_b["produce_events"]] == ["长绳", "长绳"]
    assert 5.0 <= elapsed_b < 9.0


def test_unified_slot2_unknown_stops_immediately_and_keeps_next_claim_at_known_part() -> None:
    """场景 4（ADR-0024）：第 1 槽已知 120s，第 2 槽自动跳过未知耗时的粗纸、仅续排已知 <= 5m 的长绳（总 240s <= 300s）。"""
    ring = [("材料厂", 3)]
    init_stock = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "塑料": 2000,
        "布匹": 50,
        "长绳": 10,  # 第 1 槽：已知 120s，当前最缺
        "粗纸": 10,  # 耗时未知：第 2~6 槽统一跳过未知项，绝不塞入破坏 <= 5m 封顶
    }
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 900.0},
        keep_stock=50,
        probe_enabled=True,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.observed_effective_durations_s["长绳"] = 120.0
    # 粗纸已知非秒产但当日未测出精确有效耗时 -> 第 1 槽不抢占探测，第 2 槽统一跳过未知耗时项
    fp.daily.daily_non_instant_items.update({"长绳", "粗纸"})
    mark_item_slot1_duration_refreshed(fp, "长绳")

    t0 = harness.bundle.clock.monotonic()
    now_start_ms = harness.ctx.now_ms()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    elapsed_s = harness.bundle.clock.monotonic() - t0
    assert rep.ok is True
    # ADR-0024：第 2 槽跳过未知粗纸，续排已知 120s 长绳凑至 240s <= 300s，全程不等 5 秒！
    assert [it for _, it, _ in sim["produce_events"]] == ["长绳", "长绳"]
    assert elapsed_s < 4.0
    b_state = fp.dynamic.buildings["材料厂"]
    assert b_state.queue_slots == ("长绳", "长绳")
    assert b_state.next_claim_at_ms is not None
    delta_s = (b_state.next_claim_at_ms - now_start_ms) / 1000.0
    assert 230.0 <= delta_s <= 250.0


def test_unified_precise_consumed_instant_refill_same_bldg_and_zero_extra_hops() -> None:
    """场景 5：按消耗精准定向回补：
    (A) 金属厂排粗铁消耗海水厂淡水 -> 立刻定向回补海水厂淡水满 50；
        同厂排产消耗本厂已知秒产 -> 用本厂剩余空位补本厂秒产（至 6/6）；
    (B) 仅消耗基础原料（未消耗别厂秒产）-> 绝不多绕厂去其他空厂！
    """
    # --- (A) 建材厂(木板已知秒产 + 防水地板消耗 20 木板) + 金属厂(铜锭消耗海水厂淡水) + 海水厂(淡水已知秒产) ---
    ring_a = [("海水提取厂", 1), ("建材厂", 8), ("金属厂", 2)]
    init_stock_a = {
        "木材": 5000,
        "塑料": 5000,
        "废金属": 5000,
        "玻璃": 5000,
        "碎布": 5000,
        "海藻": 0,
        "橡胶": 50,
        "防水漆": 50,
        "淡水": 50,
        "粗铁": 50,
        "铜锭": 10,  # 消耗 7 淡水 -> 应立刻定向回补海水提取厂淡水满 50
        "木板": 50,  # 建材厂已知秒产
        "墙纸": 50,
        "电线": 50,
        "防水地板": 10,  # 消耗 20 木板 -> 本厂排完后剩余 5 空位（填满 6/6）顺手补本厂秒产木板！
    }
    unit_a, reg_a, harness_a, sim_a = _build_unified_produce_sim(
        ring=ring_a,
        initial_stock=init_stock_a,
        item_real_durations_s={
            "淡水": 0.0,
            "粗铁": 0.0,
            "木板": 0.0,
            "铜锭": 600.0,
            "防水地板": 600.0,
        },
        keep_stock=50,
    )
    fp_a = resolve_factory_progress_state(harness_a.ctx)
    fp_a.permanent.permanent_instant_items.update({"淡水", "粗铁", "木板"})
    fp_a.daily.unlocked_items_by_building = {
        "海水提取厂": ("淡水",),
        "建材厂": ("木板", "防水地板"),
        "金属厂": ("粗铁", "铜锭"),
    }
    fp_a.daily.observed_effective_durations_s["铜锭"] = 600.0
    fp_a.daily.observed_effective_durations_s["防水地板"] = 600.0
    fp_a.daily.daily_non_instant_items.update({"铜锭", "防水地板"})

    runner_a = StandaloneTaskRunner(registry=reg_a, executor=harness_a.executor)
    rep_a = asyncio.run(
        runner_a.run_task_unit(
            unit_a,
            harness_a.ctx,
            no_deps=True,
            inject_stock=init_stock_a,
            inject_demands={"防水地板": 11},  # 确保建材厂优先排防水地板（消耗 20 木板）
        )
    )
    assert rep_a.ok is True
    # 1) ADR-0030 波尾空厂秒产补回：海水提取厂虽无非秒产可排，但淡水被金属厂耗掉 7 件后在波尾顺路补满回 50
    assert sim_a["stock"]["淡水"] == 50
    assert sum(1 for b, it, _ in sim_a["produce_events"] if b == "海水提取厂" and it == "淡水") == 7
    # 2) 建材厂排防水地板后非空队尾不再补本厂秒产木板（仅占第 1 槽）
    bldg_slots = fp_a.dynamic.buildings["建材厂"].queue_slots
    assert bldg_slots == ("防水地板",)

    # --- (B) 未消耗其他空厂秒产 -> 0 额外绕厂去海水提取厂！ ---
    ring_b = [("材料厂", 2), ("海水提取厂", 1)]
    init_stock_b = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "塑料": 2000,
        "布匹": 50,
        "长绳": 10,  # 仅消耗海藻+碎布，完全不消耗淡水
        "淡水": 50,
    }
    unit_b, reg_b, harness_b, sim_b = _build_unified_produce_sim(
        ring=ring_b,
        initial_stock=init_stock_b,
        item_real_durations_s={"布匹": 0.0, "淡水": 0.0, "长绳": 600.0},
        keep_stock=50,
    )
    fp_b = resolve_factory_progress_state(harness_b.ctx)
    fp_b.permanent.permanent_instant_items.update({"布匹", "淡水"})
    fp_b.daily.observed_effective_durations_s["长绳"] = 600.0
    fp_b.daily.daily_non_instant_items.add("长绳")

    runner_b = StandaloneTaskRunner(registry=reg_b, executor=harness_b.executor)
    rep_b = asyncio.run(
        runner_b.run_task_unit(
            unit_b,
            harness_b.ctx,
            no_deps=True,
            inject_stock=init_stock_b,
        )
    )
    assert rep_b.ok is True
    # 仅排长绳，绝不额外生产淡水或多余绕去海水提取厂回补
    assert [it for _, it, _ in sim_b["produce_events"]] == ["长绳"]
    assert sim_b["visited_steps"].count("海水提取厂") == 1


def test_unified_player_non_empty_queue_never_cancelled_fills_6_of_6_and_human_yield_rescans() -> None:
    """场景 6：玩家手排非空厂绝不取消原队 + 记录 `next_claim_at_ms` + 空位补本厂秒产至 6/6 + 人工退让清动态层重扫。"""
    ring = [("材料厂", 2)]
    init_stock = {"碎布": 2000, "海藻": 2000, "布匹": 40, "长绳": 10}
    # 玩家手排了 4 槽长绳（余 2 空位），本厂已知秒产布匹低于水位（40 < 50）
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
        initial_queues={"材料厂": [("长绳", 600.0), ("长绳", 1200.0), ("长绳", 1800.0), ("长绳", 2400.0)]},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.daily_non_instant_items.add("长绳")
    fp.daily.observed_effective_durations_s["长绳"] = 600.0

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep.ok is True
    # 1) 绝不取消玩家手排的 4 槽长绳；非空厂整队总时长 = 2400s >= 300s 且不再向队尾补秒产布匹
    q_items = [it for it, _ in sim["queues"]["材料厂"]]
    assert q_items == ["长绳", "长绳", "长绳", "长绳"]
    assert len(q_items) == 4
    b_state = fp.dynamic.buildings["材料厂"]
    assert b_state.queue_slots == ("长绳", "长绳", "长绳", "长绳")
    assert b_state.next_claim_at_ms is not None
    # 整队全槽时长：600 * 4 = 2400s
    assert 2385.0 <= (b_state.next_claim_at_ms - b_state.recorded_at_ms) / 1000.0 <= 2405.0

    # 2) 人工退让硬中断 -> 清空动态层、保留永久层与当日层
    harness.bundle.clock.set_slice_hook(
        lambda _c: harness.bundle.activity_monitor.trigger_human_input("mouse_move")
    )
    fp.dynamic.dirty_reason = "force_reenter_for_yield_test"
    with pytest.raises(OperationInterruptedError):
        asyncio.run(
            runner.run_task_unit(
                unit,
                harness.ctx,
                no_deps=True,
                inject_stock=init_stock,
            )
        )
    assert fp.dynamic.calibrated is False
    assert fp.dynamic.buildings == {}
    assert "布匹" in fp.permanent.permanent_instant_items
    assert "长绳" in fp.daily.daily_non_instant_items


def test_unified_zero_click_skip_before_earliest_next_claim_and_wakes_when_due() -> None:
    """场景 7：未到全厂最早 `next_claim_at_ms` 且无空厂/空位秒产可做时 0 点击跳过并返回 `min(next_claim_at_ms)`；到期即放行。"""
    ring = [("材料厂", 2), ("建材厂", 1)]
    init_stock = {"碎布": 2000, "木材": 2000, "布匹": 50, "长绳": 10, "木板": 10}
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "木板": 900.0},
        keep_stock=50,
    )
    now_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s["长绳"] = 300.0
    fp.daily.observed_effective_durations_s["木板"] = 900.0
    fp.dynamic.calibrated = True
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=300.0,
            recorded_at_ms=now_ms,
            next_claim_at_ms=now_ms + 300_000,
        ),
        "建材厂": BuildingQueueState(
            "建材厂",
            ("木板",),
            slot1_remaining_s=900.0,
            recorded_at_ms=now_ms,
            next_claim_at_ms=now_ms + 900_000,
        ),
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep_skip = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep_skip.ok is True
    assert rep_skip.pipeline_report is not None
    assert rep_skip.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    # 严格取全厂 min(next_claim_at_ms) = now_ms + 300_000
    assert rep_skip.pipeline_report.outcome.wake_at_ms == now_ms + 300_000
    # 0 点击！
    assert len(harness.bundle.raw_input.clicks) == 0

    # 时钟推进到 301s 后（材料厂已到 next_claim_at_ms）：立即进厂！
    harness.bundle.clock.advance(301.0)
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {"factories": {}, "visited_buildings": ("材料厂", "建材厂"), "free_slots_by_building": {"材料厂": 6, "建材厂": 5}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )
    rep_due = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep_due.ok is True
    assert len(harness.bundle.raw_input.clicks) > 0


def test_unified_descriptor_config_paths_and_card_without_idle_restock() -> None:
    """场景 8：校验 `island.factory` 已彻底移除 `idle_restock`，配置监听补全 `keepStock`/`freshWaterStock`，卡片投影正常。"""
    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    assert reg.get_task("island.factory:idle_restock") is None
    assert reg.get_task("island.factory:collect") is None
    assert [t.task_id for t in mod.tasks] == [
        "island.factory:produce",
    ]
    prod_desc = reg.get_task("island.factory:produce")
    assert prod_desc is not None
    assert ("island", "factory", "keepStock") in prod_desc.watched_config_paths
    assert ("island", "factory", "freshWaterStock") in prod_desc.watched_config_paths

    unit, _, harness, _ = _build_unified_produce_sim(
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 2000, "布匹": 45},
        item_real_durations_s={"布匹": 0.0},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "布匹": 45},
        )
    )
    assert rep.ok is True

    # 卡片投影完全依托 island.factory:produce 展示生产与补库统计
    card = mod.build_card(harness.ctx)  # type: ignore[arg-type]
    assert card.card_name == "工厂"
    assert card.overview["summary"]["idleRestockedTotal"] == 5
    assert any(kv["label"] == "闲时补库" and "5" in kv["value"] for kv in card.kv_list)


def test_unified_player_manual_multi_slot_next_claim_estimation_and_no_cancel() -> None:
    """场景 9：玩家手排多槽的整队 `next_claim_at_ms` 精确推算与绝不取消原队、且不补秒产：
    (A) 2 个已知短耗时（2 分钟 + 3 分钟）累加为 5 分钟（>= 5m 不补货，且不补秒产）；
    (B) 1 个已知短耗时（2 分钟）+ 1 个未知项 + 1 个已知短耗时（2 分钟）：跳过未知槽累加其余已知槽 = 4 分钟，且不补货；
    (C) 1 个已知长耗时（10 分钟）+ 1 个未知项：停在已知部分 10 分钟，不补秒产。
    """
    init_stock = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "塑料": 2000,
        "布匹": 45,  # 本厂已知秒产，低于水位 50，但非空厂绝不往队尾塞秒产
        "长绳": 10,
        "粗纸": 10,
    }

    # --- (A) 玩家手排：槽 1 长绳(剩余 120s) + 槽 2 粗纸(当日已知 180s) -> 累加 300s，绝不补秒产也不续非秒产 ---
    unit_a, reg_a, harness_a, sim_a = _build_unified_produce_sim(
        ring=[("材料厂", 3)],
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 180.0},
        initial_queues={"材料厂": [("长绳", 120.0), ("粗纸", 300.0)]},
        keep_stock=50,
    )
    fp_a = resolve_factory_progress_state(harness_a.ctx)
    fp_a.permanent.permanent_instant_items.add("布匹")
    fp_a.daily.daily_non_instant_items.update({"长绳", "粗纸"})
    fp_a.daily.observed_effective_durations_s["长绳"] = 120.0
    fp_a.daily.observed_effective_durations_s["粗纸"] = 180.0

    t0_a_ms = harness_a.ctx.now_ms()
    runner_a = StandaloneTaskRunner(registry=reg_a, executor=harness_a.executor)
    rep_a = asyncio.run(
        runner_a.run_task_unit(
            unit_a,
            harness_a.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep_a.ok is True
    q_a = [it for it, _ in sim_a["queues"]["材料厂"]]
    assert q_a == ["长绳", "粗纸"]
    b_state_a = fp_a.dynamic.buildings["材料厂"]
    assert b_state_a.queue_slots == ("长绳", "粗纸")
    assert b_state_a.next_claim_at_ms is not None
    delta_a_s = (b_state_a.next_claim_at_ms - t0_a_ms) / 1000.0
    assert 295.0 <= delta_a_s <= 305.0

    # --- (B) 玩家手排：槽 1 长绳(已知 120s) + 槽 2 粗纸(耗时未知) + 槽 3 长绳(已知 120s) -> 跳过未知槽累加其余已知槽 = 240s ---
    unit_b, reg_b, harness_b, sim_b = _build_unified_produce_sim(
        ring=[("材料厂", 3)],
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 900.0},
        initial_queues={"材料厂": [("长绳", 120.0), ("粗纸", 1020.0), ("长绳", 1140.0)]},
        keep_stock=50,
    )
    fp_b = resolve_factory_progress_state(harness_b.ctx)
    fp_b.permanent.permanent_instant_items.add("布匹")
    fp_b.daily.daily_non_instant_items.add("长绳")
    fp_b.daily.observed_effective_durations_s["长绳"] = 120.0

    t0_b_ms = harness_b.ctx.now_ms()
    runner_b = StandaloneTaskRunner(registry=reg_b, executor=harness_b.executor)
    rep_b = asyncio.run(
        runner_b.run_task_unit(
            unit_b,
            harness_b.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep_b.ok is True
    q_b = [it for it, _ in sim_b["queues"]["材料厂"]]
    assert q_b == ["长绳", "粗纸", "长绳"]
    b_state_b = fp_b.dynamic.buildings["材料厂"]
    assert b_state_b.next_claim_at_ms is not None
    delta_b_s = (b_state_b.next_claim_at_ms - t0_b_ms) / 1000.0
    assert 235.0 <= delta_b_s <= 245.0

    # --- (C) 玩家手排：槽 1 长绳(已知长耗时 600s) + 槽 2 粗纸(耗时未知) -> 已知部分 600s，绝不补秒产 ---
    unit_c, reg_c, harness_c, sim_c = _build_unified_produce_sim(
        ring=[("材料厂", 3)],
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "粗纸": 900.0},
        initial_queues={"材料厂": [("长绳", 600.0), ("粗纸", 1500.0)]},
        keep_stock=50,
    )
    fp_c = resolve_factory_progress_state(harness_c.ctx)
    fp_c.permanent.permanent_instant_items.add("布匹")
    fp_c.daily.daily_non_instant_items.add("长绳")
    fp_c.daily.observed_effective_durations_s["长绳"] = 600.0

    t0_c_ms = harness_c.ctx.now_ms()
    runner_c = StandaloneTaskRunner(registry=reg_c, executor=harness_c.executor)
    rep_c = asyncio.run(
        runner_c.run_task_unit(
            unit_c,
            harness_c.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep_c.ok is True
    q_c = [it for it, _ in sim_c["queues"]["材料厂"]]
    assert q_c == ["长绳", "粗纸"]
    b_state_c = fp_c.dynamic.buildings["材料厂"]
    assert b_state_c.next_claim_at_ms is not None
    delta_c_s = (b_state_c.next_claim_at_ms - t0_c_ms) / 1000.0
    assert 595.0 <= delta_c_s <= 605.0


def test_unified_multi_factory_non_instant_first_refill_then_instant_factory_and_zero_click_skip() -> None:
    """场景 10：多厂完整闭环端到端验证：
    1) 第 3 步先排无秒产厂（家具作坊 -> 躺椅 600s，消耗建材厂秒产木板）；
    2) 立刻定向回补建材厂空队列秒产木板至满水位 50；
    3) 最后排带秒产厂（建材厂 -> 防水地板 900s，消耗本厂秒产木板 20），并用本厂余下 5 空位补木板至 6/6；
    4) 退出后次轮在未到全厂 min(next_claim_at_ms) 前 0 点击跳过，并返回全厂最早唤醒时间。
    """
    # 故意将带秒产的建材厂放在环首，验证第 3 步依赖安全排序仍先排无秒产厂家具作坊
    ring = [("建材厂", 8), ("家具作坊", 2)]
    init_stock = {
        "木材": 5000,
        "塑料": 5000,
        "废金属": 5000,
        "玻璃": 5000,
        "碎布": 5000,
        "海藻": 5000,
        "橡胶": 50,
        "防水漆": 50,
        "布匹": 50,
        # 其余建材厂与家具作坊成品置满水位 50，聚焦验证躺椅 + 木板 + 防水地板链路
        "墙纸": 50,
        "彩玻璃": 50,
        "排水管": 50,
        "琉璃瓦": 50,
        "瓷砖": 50,
        "电线": 50,
        "防风门窗": 50,
        "制冰机": 50,
        "吊床": 50,
        "吊灯": 50,
        "壁挂闹钟": 50,
        "收音机": 50,
        "桌子": 50,
        "橱柜": 50,
        "沙发": 50,
        "烤箱": 50,
        "风扇": 50,
        "马桶": 50,
        "木板": 50,      # 建材厂已知秒产，初始满 50
        "防水地板": 10,  # 建材厂非秒产 900s，消耗 20 木板
        "躺椅": 10,      # 家具作坊非秒产 600s，消耗 2 木板 + 2 布匹
    }
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "木板": 0.0,
            "躺椅": 600.0,
            "防水地板": 900.0,
        },
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("木板")
    fp.daily.unlocked_items_by_building = {
        "建材厂": ("木板", "防水地板"),
        "家具作坊": ("躺椅",),
    }
    fp.daily.daily_non_instant_items.update({"躺椅", "防水地板"})
    fp.daily.observed_effective_durations_s["躺椅"] = 600.0
    fp.daily.observed_effective_durations_s["防水地板"] = 900.0

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep1 = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep1.ok is True

    # 校验严格执行顺序：
    # 1) 先在无秒产厂家具作坊排躺椅 -> 2) 立刻定向回补建材厂空队列秒产木板 -> 3) 最后排建材厂防水地板（非空队尾不再补本厂秒产）
    events = [(b, it) for b, it, _ in sim["produce_events"]]
    idx_chair = events.index(("家具作坊", "躺椅"))
    idx_floor = events.index(("建材厂", "防水地板"))
    assert idx_chair == 0
    assert idx_chair < idx_floor
    # 在躺椅排完之后、防水地板排入之前，必须先定向回补了建材厂的木板（补回消耗的 2 件）
    refill_before_floor = [
        ev for ev in events[idx_chair + 1 : idx_floor] if ev == ("建材厂", "木板")
    ]
    assert len(refill_before_floor) == 2
    # 防水地板排入后不再往队尾补本厂秒产
    tail_same_bldg_fill = events[idx_floor + 1 :]
    assert tail_same_bldg_fill == []

    b_furn = fp.dynamic.buildings["家具作坊"]
    b_mat = fp.dynamic.buildings["建材厂"]
    assert b_furn.queue_slots == ("躺椅",)
    assert b_mat.queue_slots == ("防水地板",)
    assert b_furn.next_claim_at_ms is not None
    assert b_mat.next_claim_at_ms is not None
    assert b_furn.next_claim_at_ms < b_mat.next_claim_at_ms
    assert fp.dynamic.calibrated is True
    assert fp.dynamic.dirty_reason is None

    # 4) 退出后在未到全厂 min(next_claim_at_ms) 前执行下一轮 -> 必须 0 点击跳过并返回最早唤醒时间！
    clicks_before_round2 = len(harness.bundle.raw_input.clicks)
    rep2 = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=dict(sim["stock"]),
        )
    )
    assert rep2.ok is True
    assert rep2.pipeline_report is not None
    assert rep2.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep2.pipeline_report.outcome.wake_at_ms == min(
        b_furn.next_claim_at_ms, b_mat.next_claim_at_ms
    )
    assert rep2.pipeline_report.outcome.wake_at_ms == b_furn.next_claim_at_ms
    assert len(harness.bundle.raw_input.clicks) == clicks_before_round2


def test_step_factory_ring_invalidates_stage1_camera_reset_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """切厂移动基地视口后必须失效 `_STAGE1_CAMERA_RESET_KEY`，防止后续排产跳过装备厂复位盲点空水面。"""
    from backend.engine.modules.island import factory as fac
    from backend.engine.modules.island.factory import navigation as fac_nav

    ring = [("金属厂", 2), ("饰品厂", 1)]
    _unit, _reg, harness, _sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock={"废金属": 2000, "淡水": 50, "粗铁": 50, "铜锭": 50},
        item_real_durations_s={"粗铁": 0.0, "铜锭": 600.0},
        keep_stock=50,
    )
    harness.ctx.set_module_output(fac._STAGE1_CAMERA_RESET_KEY, True)
    frame = harness.bundle.window.capture_frame()
    stepped = fac._step_factory_ring_common(
        harness.ctx,
        "prev",
        frame=frame,
        panel_verified=True,
        stage_prefix="task_collect",
    )
    assert stepped is True
    assert harness.ctx.get_module_output(fac._STAGE1_CAMERA_RESET_KEY) is False

    # direction="next" 成功切厂同样必须失效缓存
    monkeypatch.setattr(fac_nav, "_click_verified_fac", lambda *_a, **_kw: True)
    harness.ctx.set_module_output(fac._STAGE1_CAMERA_RESET_KEY, True)
    stepped_next = fac._step_factory_ring_common(
        harness.ctx,
        "next",
        frame=harness.bundle.window.capture_frame(),
        panel_verified=True,
        stage_prefix="task_collect",
    )
    assert stepped_next is True
    assert harness.ctx.get_module_output(fac._STAGE1_CAMERA_RESET_KEY) is False

    # direction="next" 未成功切厂时应保留原缓存标记
    monkeypatch.setattr(fac_nav, "_click_verified_fac", lambda *_a, **_kw: False)
    harness.ctx.set_module_output(fac._STAGE1_CAMERA_RESET_KEY, True)
    stepped_fail = fac._step_factory_ring_common(
        harness.ctx,
        "next",
        frame=harness.bundle.window.capture_frame(),
        panel_verified=False,
        stage_prefix="task_collect",
    )
    assert stepped_fail is False
    assert harness.ctx.get_module_output(fac._STAGE1_CAMERA_RESET_KEY) is True


def test_unified_non_empty_building_under_5min_skips_long_item_to_keep_under_5min() -> None:
    """场景 11：非空厂剩余 90s（< 5 分钟），但候选非秒产均为长耗时（鱼皮 464s、鱼骨 600s，塞入即超 5 分钟）：
    绝不塞入长耗时锁死秒产厂，也不补秒产；保留原队 90s，工厂最低 5 分钟循环后醒来该厂已自然清空！"""
    ring = [("切鱼厂", 5)]
    init_stock = {
        "鱼": 4000,
        "碎布": 4000,
        "废金属": 4000,
        "生鱼片": 45,  # 低于水位，但非空厂不补秒产
        "鱼油": 50,
        "鱼肠线": 50,
        "鱼皮": 49,
        "鱼骨": 10,
    }
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "生鱼片": 0.0,
            "鱼油": 0.0,
            "鱼肠线": 0.0,
            "鱼皮": 464.0,
            "鱼骨": 600.0,
        },
        initial_queues={"切鱼厂": [("鱼皮", 90.0)]},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"生鱼片", "鱼油", "鱼肠线"})
    fp.daily.unlocked_items_by_building = {
        "切鱼厂": ("生鱼片", "鱼油", "鱼皮", "鱼肠线", "鱼骨"),
    }
    fp.daily.daily_non_instant_items.update({"鱼皮", "鱼骨"})
    fp.daily.observed_effective_durations_s["鱼皮"] = 464.0
    fp.daily.observed_effective_durations_s["鱼骨"] = 600.0

    t0_ms = harness.ctx.now_ms()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep.ok is True
    q_after = [it for it, _ in sim["queues"]["切鱼厂"]]
    assert q_after == ["鱼皮"]
    b_state = fp.dynamic.buildings["切鱼厂"]
    assert b_state.queue_slots == ("鱼皮",)
    assert b_state.next_claim_at_ms is not None
    assert 80.0 <= (b_state.next_claim_at_ms - t0_ms) / 1000.0 <= 95.0
    # 工厂完整结束一轮后设置最低 5 分钟循环下界
    assert fp.dynamic.min_next_visit_at_ms is not None
    assert fp.dynamic.min_next_visit_at_ms >= t0_ms + 300_000


def test_unified_non_empty_building_under_5min_tops_up_strictly_under_5min_and_empty_after_5min() -> None:
    """场景 12：非空厂剩余 90s（< 5 分钟）且存在短耗时缺口（粗纸 120s）：
    1) 第 0 步 0 点击预判必须放行进厂（90 + 120 = 210 < 300s 可塞入）；
    2) 进厂后仅补 1 件粗纸（90 + 120 = 210s < 300s），第 2 件会达 330s >= 300s 坚决停手；
    3) 5 分钟内再运行下一轮 -> 受工厂最低 5 分钟底线约束 0 点击跳过，返回唤醒时间 = 5 分钟后；
    4) 5 分钟后再次循环 -> 队列已 100% 完工变空，进厂直接原地补满秒产布匹！"""
    ring = [("材料厂", 3)]
    init_stock = {"碎布": 3000, "海藻": 3000, "木材": 3000, "塑料": 3000, "布匹": 45, "长绳": 49, "粗纸": 10}
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 120.0},
        initial_queues={"材料厂": [("长绳", 90.0)]},
        keep_stock=50,
    )
    now_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳", "粗纸")}
    fp.daily.daily_non_instant_items.update({"长绳", "粗纸"})
    fp.daily.observed_effective_durations_s["长绳"] = 120.0
    fp.daily.observed_effective_durations_s["粗纸"] = 120.0
    fp.dynamic.calibrated = True
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=90.0,
            recorded_at_ms=now_ms,
            next_claim_at_ms=now_ms + 90_000,
        )
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep1 = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep1.ok is True
    assert rep1.pipeline_report is not None
    assert rep1.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    q_after = [it for it, _ in sim["queues"]["材料厂"]]
    # 只补 1 件粗纸（90 + 120 = 210s < 300s），绝不补第 2 件粗纸，也不往队尾塞秒产布匹
    assert q_after == ["长绳", "粗纸"]
    b_state = fp.dynamic.buildings["材料厂"]
    assert b_state.queue_slots == ("长绳", "粗纸")
    assert b_state.next_claim_at_ms is not None
    assert 195.0 <= (b_state.next_claim_at_ms - now_ms) / 1000.0 < 300.0
    assert fp.dynamic.min_next_visit_at_ms is not None

    # 3 分钟后（未到 5 分钟工厂循环底线）-> 0 点击跳过且唤醒点稳稳锚定在 min_next_visit_at_ms
    harness.bundle.clock.advance(180.0)
    clicks_before = len(harness.bundle.raw_input.clicks)
    rep2 = asyncio.run(
        runner.run_task_unit(
            unit, harness.ctx, no_deps=True, inject_stock=dict(sim["stock"])
        )
    )
    assert rep2.ok is True
    assert rep2.pipeline_report is not None
    assert rep2.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep2.pipeline_report.outcome.wake_at_ms == fp.dynamic.min_next_visit_at_ms
    assert len(harness.bundle.raw_input.clicks) == clicks_before

    # 再推进 125 秒（累计 > 5 分钟）-> 此时长绳+粗纸均已完工变空，进厂直接原地补满秒产布匹至 50！
    harness.bundle.clock.advance(125.0)
    rep3 = asyncio.run(
        runner.run_task_unit(
            unit, harness.ctx, no_deps=True, inject_stock=dict(sim["stock"])
        )
    )
    assert rep3.ok is True
    assert sim["stock"]["布匹"] == 50


def test_unified_non_empty_building_with_unknown_slot_does_not_blindly_top_up() -> None:
    """场景 13：非空厂第 1 槽剩 90s 但第 2 槽已是未知耗时项时，保守止步绝不盲目继续往后塞非秒产。"""
    ring = [("材料厂", 3)]
    init_stock = {"碎布": 3000, "海藻": 3000, "木材": 3000, "塑料": 3000, "布匹": 50, "长绳": 10, "粗纸": 10}
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 900.0},
        initial_queues={"材料厂": [("长绳", 90.0), ("粗纸", 990.0)]},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳", "粗纸")}
    fp.daily.daily_non_instant_items.add("长绳")
    fp.daily.observed_effective_durations_s["长绳"] = 120.0
    # 故意不登记粗纸耗时 -> 第 2 槽为未知耗时项

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep.ok is True
    q_after = [it for it, _ in sim["queues"]["材料厂"]]
    assert q_after == ["长绳", "粗纸"]


def test_unified_short_non_empty_runs_before_empty_and_triggers_cross_factory_instant_refill() -> None:
    """场景 14（Spec H2）：短剩余非空下游厂（金属厂剩 90s 续排 150s 铜锭 -> 总 240s < 300s，消耗 7 淡水）
    先于上游空厂（海水提取厂产秒产淡水）执行，消耗淡水后立刻触发海水提取厂原地回补满 50，再排海水厂食盐。"""
    ring = [("海水提取厂", 4), ("金属厂", 2)]
    init_stock = {
        "木材": 5000,
        "塑料": 5000,
        "碎布": 5000,
        "废金属": 5000,
        "玻璃": 5000,
        "海藻": 5000,
        "淡水": 50,
        "海藻泥": 50,
        "黏土": 50,
        "食盐": 10,
        "粗铁": 49,
        "铜锭": 10,
    }
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={
            "淡水": 0.0,
            "食盐": 600.0,
            "粗铁": 400.0,
            "铜锭": 150.0,
        },
        initial_queues={"金属厂": [("粗铁", 90.0)]},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")
    fp.daily.unlocked_items_by_building = {
        "海水提取厂": ("淡水", "食盐"),
        "金属厂": ("粗铁", "铜锭"),
    }
    fp.daily.daily_non_instant_items.update({"食盐", "粗铁", "铜锭"})
    fp.daily.observed_effective_durations_s.update(
        {"食盐": 600.0, "粗铁": 400.0, "铜锭": 150.0}
    )

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep.ok is True
    # 金属厂续排 1 件铜锭（90 + 150 = 240s < 300s，消耗 7 淡水），海水提取厂在被食盐锁死前先原地补回 7 淡水至 50，随后再排食盐
    assert [it for it, _ in sim["queues"]["金属厂"]] == ["粗铁", "铜锭"]
    assert [it for it, _ in sim["queues"]["海水提取厂"]] == ["食盐"]
    assert sim["stock"]["淡水"] == 50
    events = [(b, it) for b, it, _ in sim["produce_events"]]
    idx_copper = events.index(("金属厂", "铜锭"))
    idx_fw_refill = events.index(("海水提取厂", "淡水"))
    idx_salt = events.index(("海水提取厂", "食盐"))
    assert idx_copper < idx_fw_refill < idx_salt


def test_unified_non_empty_under_5min_skips_unknown_item_and_next_round_skips() -> None:
    """场景 15（Spec L2.2）：非空厂剩 90s 仅有未知耗时项（粗纸）可排时，绝不塞入未知项防堵秒产，
    保持原队 90s 并设置 5 分钟工厂循环底线，下一轮在 5 分钟内 0 点击跳过。"""
    ring = [("材料厂", 3)]
    init_stock = {"碎布": 3000, "海藻": 3000, "木材": 3000, "塑料": 3000, "布匹": 50, "长绳": 49, "粗纸": 10}
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 900.0},
        initial_queues={"材料厂": [("长绳", 90.0)]},
        keep_stock=50,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳", "粗纸")}
    fp.daily.daily_non_instant_items.add("长绳")
    fp.daily.observed_effective_durations_s["长绳"] = 120.0
    # 故意不登记粗纸耗时

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep1 = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep1.ok is True
    assert [it for it, _ in sim["queues"]["材料厂"]] == ["长绳"]
    b_state = fp.dynamic.buildings["材料厂"]
    assert b_state.queue_slots == ("长绳",)
    assert b_state.next_claim_at_ms is not None
    delta_s = (b_state.next_claim_at_ms - t0_ms) / 1000.0
    assert 80.0 <= delta_s <= 95.0

    # 下一轮第 0 步因工厂 5 分钟底线未到期 -> 0 点击跳过
    clicks_before = len(harness.bundle.raw_input.clicks)
    rep2 = asyncio.run(
        runner.run_task_unit(
            unit, harness.ctx, no_deps=True, inject_stock=dict(sim["stock"])
        )
    )
    assert rep2.ok is True
    assert rep2.pipeline_report is not None
    assert rep2.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert len(harness.bundle.raw_input.clicks) == clicks_before


def test_unified_non_empty_full_6_slots_under_5min_skips_zero_click() -> None:
    """场景 16（Spec L2.5）：非空厂满 6/6 槽且总剩余 < 300s 时，无可用空位，第 0 步 0 点击跳过。"""
    ring = [("材料厂", 3)]
    init_stock = {"碎布": 3000, "海藻": 3000, "木材": 3000, "塑料": 3000, "布匹": 50, "长绳": 10, "粗纸": 10}
    unit, reg, harness, _sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 30.0, "粗纸": 30.0},
        initial_queues={"材料厂": [("长绳", 30.0)] * 6},
        keep_stock=50,
    )
    now_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳", "粗纸")}
    fp.daily.daily_non_instant_items.update({"长绳", "粗纸"})
    fp.daily.observed_effective_durations_s.update({"长绳": 30.0, "粗纸": 30.0})
    fp.dynamic.calibrated = True
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",) * 6,
            slot1_remaining_s=30.0,
            recorded_at_ms=now_ms,
            queue_capacity=6,
            next_claim_at_ms=now_ms + 180_000,
        )
    }

    clicks_before = len(harness.bundle.raw_input.clicks)
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert len(harness.bundle.raw_input.clicks) == clicks_before


def test_step3_project_non_empty_queue_advances_completed_slot1_without_ghost_slot() -> None:
    """场景 17（Spec H1）：第 3 步投影非空多槽队列时若流逝时间跨过第 1 槽完工，
    必须推进至第 2 槽作为新队首并准确扣除剩余时间，绝不残留第 1 槽幽灵槽位。"""
    from backend.engine.modules.island.factory.loop import (
        _project_non_empty_queue_at,
    )
    from backend.engine.modules.island.factory.runtime import (
        UnifiedProduceRuntime,
    )

    ring = [("材料厂", 3)]
    init_stock = {"碎布": 3000, "海藻": 3000, "木材": 3000, "塑料": 3000, "布匹": 50, "长绳": 10, "粗纸": 10}
    _unit, _reg, harness, _sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 120.0, "粗纸": 120.0},
        keep_stock=50,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.daily_non_instant_items.update({"长绳", "粗纸"})
    fp.daily.observed_effective_durations_s.update({"长绳": 120.0, "粗纸": 120.0})
    fp.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("长绳", "粗纸"),
        slot1_remaining_s=10.0,
        recorded_at_ms=t0_ms,
        queue_capacity=6,
        next_claim_at_ms=t0_ms + 130_000,
    )
    from backend.engine.modules.island import factory as fac

    proj = fac._resolve_projection_fac(harness.ctx)
    rt = UnifiedProduceRuntime(
        harness.ctx, proj=proj, state=fp, task_id="island.factory:produce"
    )
    rt.queue_slots_by_building["材料厂"] = ["长绳", "粗纸"]

    snap = _project_non_empty_queue_at(rt, "材料厂", t0_ms + 25_000)
    assert snap is not None
    assert snap.remaining_slots == ("粗纸",)
    assert snap.slot1_remaining_s is not None
    assert 104.0 <= snap.slot1_remaining_s <= 106.0
    assert 104.0 <= snap.known_remaining_s <= 106.0
    assert snap.has_unknown_slot is False


def test_unified_demand_table_multi_priority_deduction_yielding_instant_exemption_and_non_blocking() -> None:
    """场景 18（ADR-0027 / Issue #204）：工厂统一闭环端到端消费 ModuleDemandTable：
    1. 同品多优先级抵扣：木板库存 3，高优需 5、低优需 3 -> 准确排入 5 件；合计达 8 停产；
    2. 非秒产闲时补库按表礼让：金属厂铜锭（非秒产）需消耗高优表内「淡水」-> 主动礼让不消耗、绝不伪造缺料弹窗；
    3. 空厂秒产原地补满严格豁免礼让：金属厂粗铁（已知秒产）虽消耗「淡水」仍原地补满至目标水位；
    4. 缺原料收尾绝不反向 submit_resource_request、绝不返回 WAITING_RESOURCE，正常 COMPLETED 并写入 5 分钟下界。
    """
    from backend.engine.core.demand_table import ModuleDemandTable

    # 1) 多优先级叠加抵扣：木板库存 3，高优 trade 需 5、低优 resident 需 3 -> 需排 5 块（50s/块，5*50=250s <= 300s）
    ring_deduct = [("建材厂", 1)]
    init_deduct = {
        "木材": 5000,
        "废金属": 5000,
        "塑料": 5000,
        "木板": 3,
    }
    unit_d, reg_d, harness_d, sim_d = _build_unified_produce_sim(
        ring=ring_deduct,
        initial_stock=init_deduct,
        item_real_durations_s={"木板": 50.0},
        keep_stock=0,
    )
    fp_d = resolve_factory_progress_state(harness_d.ctx)
    fp_d.daily.daily_non_instant_items.add("木板")
    fp_d.daily.observed_effective_durations_s["木板"] = 50.0
    fp_d.daily.unlocked_items_by_building["建材厂"] = ("木板",)

    dt_d = ModuleDemandTable()
    dt_d.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade", module_id="island.cargo")
    dt_d.set_demands("island.resident:orders", {"木板": 3}, demand_source="resident", module_id="island.resident")
    harness_d.ctx.demand_table = dt_d

    runner_d = StandaloneTaskRunner(registry=reg_d, executor=harness_d.executor)
    rep_d = asyncio.run(
        runner_d.run_task_unit(unit_d, harness_d.ctx, no_deps=True, inject_stock=init_deduct)
    )
    assert rep_d.ok is True
    assert rep_d.pipeline_report is not None
    assert rep_d.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert [it for _, it, _ in sim_d["produce_events"]] == ["木板"] * 5
    out_d = harness_d.ctx.get_module_output("island.factory:produce") or {}
    assert out_d.get("pending_unmet_gaps", {}).get("木板", 0) == 0

    # 2) 按表品名级礼让 + 空厂秒产原地补满豁免：
    #    高优 trade 在需求表中需要 淡水×20；
    #    金属厂：粗铁（已知秒产，需 淡水×4）严格豁免礼让并补满至 keep_stock=5；
    #            铜锭（非秒产，需 淡水×7）因闲时补库命中高优禁耗品「淡水」，主动礼让跳过绝不点产！
    ring_yield = [("金属厂", 2)]
    init_yield = {
        "废金属": 5000,
        "玻璃": 5000,
        "淡水": 50,
        "粗铁": 2,
        "铜锭": 0,
    }
    unit_y, reg_y, harness_y, sim_y = _build_unified_produce_sim(
        ring=ring_yield,
        initial_stock=init_yield,
        item_real_durations_s={"粗铁": 0.0, "铜锭": 600.0},
        keep_stock=5,
    )
    fp_y = resolve_factory_progress_state(harness_y.ctx)
    fp_y.permanent.permanent_instant_items.add("粗铁")
    fp_y.daily.daily_non_instant_items.add("铜锭")
    fp_y.daily.observed_effective_durations_s["铜锭"] = 600.0
    fp_y.daily.unlocked_items_by_building["金属厂"] = ("粗铁", "铜锭")

    dt_y = ModuleDemandTable()
    dt_y.set_demands("island.cargo:berth_1", {"淡水": 20}, demand_source="trade", module_id="island.cargo")
    harness_y.ctx.demand_table = dt_y

    runner_y = StandaloneTaskRunner(registry=reg_y, executor=harness_y.executor)
    rep_y = asyncio.run(
        runner_y.run_task_unit(unit_y, harness_y.ctx, no_deps=True, inject_stock=init_yield)
    )
    assert rep_y.ok is True
    assert rep_y.pipeline_report is not None
    assert rep_y.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    produced_items_y = [it for _, it, _ in sim_y["produce_events"]]
    # 粗铁秒产原地补满 3 件（2 -> 5），铜锭非秒产被按表礼让零点击跳过！
    assert produced_items_y == ["粗铁", "粗铁", "粗铁"]
    assert sim_y["stock"]["粗铁"] == 5
    assert sim_y["stock"]["铜锭"] == 0

    # 3) 工厂缺原料收尾不阻塞：高优需要 布匹×2 但物理碎布=0 -> 不发 submit_resource_request、不进 WAITING_RESOURCE
    ring_short = [("材料厂", 1)]
    init_short = {"碎布": 0, "布匹": 0}
    unit_s, reg_s, harness_s, _sim_s = _build_unified_produce_sim(
        ring=ring_short,
        initial_stock=init_short,
        item_real_durations_s={"布匹": 600.0},
        keep_stock=0,
    )
    dt_s = ModuleDemandTable()
    dt_s.set_demands("island.cargo:berth_1", {"布匹": 2}, demand_source="trade", module_id="island.cargo")
    harness_s.ctx.demand_table = dt_s

    t0_s = harness_s.ctx.now_ms()
    runner_s = StandaloneTaskRunner(registry=reg_s, executor=harness_s.executor)
    rep_s = asyncio.run(
        runner_s.run_task_unit(unit_s, harness_s.ctx, no_deps=True, inject_stock=init_short)
    )
    assert rep_s.ok is True
    assert rep_s.pipeline_report is not None
    assert rep_s.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert not hasattr(harness_s.ledger, "has_active_declaration")
    fp_s = resolve_factory_progress_state(harness_s.ctx)
    assert fp_s.dynamic.min_next_visit_at_ms is not None
    assert fp_s.dynamic.min_next_visit_at_ms >= t0_s + 300_000


def test_regular_factory_empty_slot1_refreshes_known_non_instant_once_per_day_and_promotes_next_day() -> None:
    """常规厂空厂第 1 槽排已知非秒产：每日首次等 5 秒刷新真实耗时并立即生效，同日第 2 次 0 等待，跨日后再探并支持变秒产晋升。"""
    init_stock = {"碎布": 2000, "海藻": 2000, "布匹": 50, "长绳": 10}
    durations = {"布匹": 0.0, "长绳": 120.0}
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=[("材料厂", 2)],
        initial_stock=init_stock,
        item_real_durations_s=durations,
        keep_stock=50,
        probe_enabled=True,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    # 模拟昨日遗留的旧耗时（600s），今日实际已加速至 120s
    fp.daily.daily_non_instant_items.add("长绳")
    fp.daily.observed_effective_durations_s["长绳"] = 600.0
    fp.daily.duration_refreshed_day_by_item.clear()

    # 第 1 次运行（当日首次）：必须等 5 秒探测，把 600s 刷新为 ~120s，且当次立即按新耗时续排第 2 件（240s <= 300s）
    t0 = harness.bundle.clock.monotonic()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep1 = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    elapsed1 = harness.bundle.clock.monotonic() - t0
    assert rep1.ok is True
    assert 5.0 <= elapsed1 < 9.0
    refreshed_s = fp.daily.observed_effective_durations_s.get("长绳")
    assert refreshed_s is not None and 118.0 <= refreshed_s <= 122.0
    assert fp.daily.duration_refreshed_day_by_item.get("长绳") == harness.ctx.day_key
    assert [it for _, it, _ in sim["produce_events"]] == ["长绳", "长绳"]

    # 第 2 次运行（同一自然日新波次、队列清空后再进空厂）：今日已刷新过 -> 0 等待直排，不再等 5 秒
    sim["queues"]["材料厂"].clear()
    sim["produce_events"].clear()
    fp.dynamic.buildings.clear()
    fp.dynamic.min_next_visit_at_ms = None
    fp.dynamic.calibrated = False
    harness.ctx.epoch = "wave-2"
    harness.ctx.fact_store.invalidate_fact(FACT_FACTORY_SNAPSHOT)
    if harness.ctx.ledger is not None:
        harness.ctx.ledger.in_progress.clear()
    t1 = harness.bundle.clock.monotonic()
    rep2 = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=sim["stock"])
    )
    elapsed2 = harness.bundle.clock.monotonic() - t1
    assert rep2.ok is True
    assert elapsed2 < 4.0
    assert [it for _, it, _ in sim["produce_events"]] == ["长绳", "长绳"]

    # 第 3 次运行（跨自然日 + 玩家升级使长绳变为 1.5s 秒产）：跨日后重新触发 5 秒探测 -> 自动晋升永久秒产并原地补满
    sim["queues"]["材料厂"].clear()
    sim["produce_events"].clear()
    sim["stock"]["长绳"] = 47
    durations["长绳"] = 1.5
    next_day = (date.fromisoformat(harness.ctx.day_key) + timedelta(days=1)).isoformat()
    harness.ctx.day_key = next_day
    harness.ctx.epoch = "wave-3"
    harness.ctx.fact_store.invalidate_fact(FACT_FACTORY_SNAPSHOT)
    if harness.ctx.ledger is not None:
        harness.ctx.ledger.in_progress.clear()
    rollover_if_new_day(fp, next_day)
    assert fp.daily.duration_refreshed_day_by_item == {}
    assert fp.daily.observed_effective_durations_s.get("长绳") is not None

    rep3 = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=sim["stock"])
    )
    assert rep3.ok is True
    assert "长绳" in fp.permanent.permanent_instant_items
    assert "长绳" not in fp.daily.daily_non_instant_items
    assert sim["stock"]["长绳"] == 50


def test_seed_factory_and_arsenal_empty_slot1_daily_5s_probe_refresh() -> None:
    """选种厂与兵工厂统一空厂第 1 槽非秒产 5 秒探测：每日刷新一次实测耗时，同日第 2 次不重复等待，变秒产自动晋升。"""
    # --- (A) 选种厂：昨日记录小麦种子 600s，今日实测 120s -> 首次等 5s 刷新耗时并写 slot1_remaining_s，同日第 2 次 0 等待 ---
    seed_stock = {"绿洲原种": 50000, "小麦种子": 0}
    seed_durations = {"小麦种子": 120.0}
    unit_sf, reg_sf, harness_sf, sim_sf = _build_unified_produce_sim(
        ring=[("选种厂", 1)],
        initial_stock=seed_stock,
        item_real_durations_s=seed_durations,
        keep_stock=10,
        probe_enabled=True,
        factory_cfg_overrides={
            "disabledFactories": ["种子厂", "军工厂"],
            "seedRestock": True,
            "seedStock": {"小麦种子": 5},
        },
    )
    fp_sf = resolve_factory_progress_state(harness_sf.ctx)
    fp_sf.daily.unlocked_items_by_building["选种厂"] = ("小麦种子",)
    fp_sf.daily.daily_non_instant_items.add("小麦种子")
    fp_sf.daily.observed_effective_durations_s["小麦种子"] = 600.0
    fp_sf.daily.duration_refreshed_day_by_item.clear()

    runner_sf = StandaloneTaskRunner(registry=reg_sf, executor=harness_sf.executor)
    t0_sf = harness_sf.bundle.clock.monotonic()
    rep_sf1 = asyncio.run(
        runner_sf.run_task_unit(
            unit_sf, harness_sf.ctx, no_deps=True, inject_stock=seed_stock
        )
    )
    elapsed_sf1 = harness_sf.bundle.clock.monotonic() - t0_sf
    assert rep_sf1.ok is True
    assert 5.0 <= elapsed_sf1 < 9.0
    sf_learned = fp_sf.daily.observed_effective_durations_s.get("小麦种子")
    assert sf_learned is not None and 118.0 <= sf_learned <= 122.0
    assert fp_sf.daily.duration_refreshed_day_by_item.get("小麦种子") == harness_sf.ctx.day_key
    sf_dyn = fp_sf.dynamic.buildings.get("选种厂")
    assert sf_dyn is not None and sf_dyn.slot1_remaining_s is not None
    assert 110.0 <= sf_dyn.slot1_remaining_s <= 120.0
    # 选种厂仅解锁 1 种 1 级种子，探测出 120s <= 5 分钟后，当轮原地重算续排至刚好覆盖 300s 周期（115+120+120=355s >= 300s 即停）
    assert sf_dyn.queue_slots == ("小麦种子", "小麦种子", "小麦种子")
    assert [it for _, it, _ in sim_sf["produce_events"]] == ["小麦种子", "小麦种子", "小麦种子"]

    # 同日第 2 次清空选种厂队列重跑 -> 今日已刷新，不再等 5 秒
    sim_sf["queues"]["选种厂"].clear()
    sim_sf["produce_events"].clear()
    fp_sf.dynamic.buildings.clear()
    fp_sf.dynamic.min_next_visit_at_ms = None
    fp_sf.dynamic.calibrated = False
    harness_sf.ctx.epoch = "wave-2"
    harness_sf.ctx.fact_store.invalidate_fact(FACT_FACTORY_SNAPSHOT)
    if harness_sf.ctx.ledger is not None:
        harness_sf.ctx.ledger.in_progress.clear()
    t1_sf = harness_sf.bundle.clock.monotonic()
    rep_sf2 = asyncio.run(
        runner_sf.run_task_unit(
            unit_sf, harness_sf.ctx, no_deps=True, inject_stock=sim_sf["stock"]
        )
    )
    elapsed_sf2 = harness_sf.bundle.clock.monotonic() - t1_sf
    assert rep_sf2.ok is True
    assert elapsed_sf2 < 4.0
    assert any(it == "小麦种子" for _, it, _ in sim_sf["produce_events"])

    # 选种厂跨日变秒产（1.5s）-> 重新探测后自动晋升永久秒产并原地补满至 seedStock=5
    sim_sf["queues"]["选种厂"].clear()
    sim_sf["produce_events"].clear()
    sim_sf["stock"]["小麦种子"] = 2
    seed_durations["小麦种子"] = 1.5
    next_day_sf = (date.fromisoformat(harness_sf.ctx.day_key) + timedelta(days=1)).isoformat()
    harness_sf.ctx.day_key = next_day_sf
    harness_sf.ctx.epoch = "wave-3"
    harness_sf.ctx.fact_store.invalidate_fact(FACT_FACTORY_SNAPSHOT)
    if harness_sf.ctx.ledger is not None:
        harness_sf.ctx.ledger.in_progress.clear()
    rollover_if_new_day(fp_sf, next_day_sf)
    rep_sf3 = asyncio.run(
        runner_sf.run_task_unit(
            unit_sf, harness_sf.ctx, no_deps=True, inject_stock=sim_sf["stock"]
        )
    )
    assert rep_sf3.ok is True
    assert "小麦种子" in fp_sf.permanent.permanent_instant_items
    assert "小麦种子" not in fp_sf.daily.daily_non_instant_items
    assert sim_sf["stock"]["小麦种子"] == 5

    # --- (B) 兵工厂：昨日记录耐火砖 1800s，今日实测 420s -> 首次等 5s 刷新耗时与动态槽位，同日第 2 次 0 等待 ---
    ars_stock = {"废金属": 5000, "粗铁": 200, "木材": 5000, "耐火砖": 0}
    ars_durations = {"耐火砖": 420.0}
    unit_ar, reg_ar, harness_ar, sim_ar = _build_unified_produce_sim(
        ring=[("兵工厂", 1)],
        initial_stock=ars_stock,
        item_real_durations_s=ars_durations,
        keep_stock=10,
        probe_enabled=True,
        factory_cfg_overrides={
            "disabledFactories": ["种子厂", "军工厂"],
            "arsenalStock": {"耐火砖": 2},
        },
    )
    fp_ar = resolve_factory_progress_state(harness_ar.ctx)
    fp_ar.daily.unlocked_items_by_building["兵工厂"] = ("耐火砖",)
    fp_ar.daily.daily_non_instant_items.add("耐火砖")
    fp_ar.daily.observed_effective_durations_s["耐火砖"] = 1800.0
    fp_ar.daily.duration_refreshed_day_by_item.clear()

    runner_ar = StandaloneTaskRunner(registry=reg_ar, executor=harness_ar.executor)
    t0_ar = harness_ar.bundle.clock.monotonic()
    rep_ar1 = asyncio.run(
        runner_ar.run_task_unit(
            unit_ar, harness_ar.ctx, no_deps=True, inject_stock=ars_stock
        )
    )
    elapsed_ar1 = harness_ar.bundle.clock.monotonic() - t0_ar
    assert rep_ar1.ok is True
    assert 5.0 <= elapsed_ar1 < 9.0
    ar_learned = fp_ar.daily.observed_effective_durations_s.get("耐火砖")
    assert ar_learned is not None and 418.0 <= ar_learned <= 422.0
    assert fp_ar.daily.duration_refreshed_day_by_item.get("耐火砖") == harness_ar.ctx.day_key
    ar_dyn = fp_ar.dynamic.buildings.get("兵工厂")
    assert ar_dyn is not None and ar_dyn.slot1_remaining_s is not None
    assert 410.0 <= ar_dyn.slot1_remaining_s <= 420.0

    # 同日第 2 次清空兵工厂重跑 -> 今日已刷新，不再等 5 秒
    sim_ar["queues"]["兵工厂"].clear()
    sim_ar["produce_events"].clear()
    fp_ar.dynamic.buildings.clear()
    fp_ar.dynamic.min_next_visit_at_ms = None
    fp_ar.dynamic.calibrated = False
    harness_ar.ctx.epoch = "wave-2"
    harness_ar.ctx.fact_store.invalidate_fact(FACT_FACTORY_SNAPSHOT)
    if harness_ar.ctx.ledger is not None:
        harness_ar.ctx.ledger.in_progress.clear()
    t1_ar = harness_ar.bundle.clock.monotonic()
    rep_ar2 = asyncio.run(
        runner_ar.run_task_unit(
            unit_ar, harness_ar.ctx, no_deps=True, inject_stock=sim_ar["stock"]
        )
    )
    elapsed_ar2 = harness_ar.bundle.clock.monotonic() - t1_ar
    assert rep_ar2.ok is True
    assert elapsed_ar2 < 4.0
    assert [it for _, it, _ in sim_ar["produce_events"]] == ["耐火砖", "耐火砖"]

    # --- (C) 兵工厂跨日变秒产（1.5s）-> 自动晋升永久秒产表并补满 ---
    sim_ar["queues"]["兵工厂"].clear()
    sim_ar["produce_events"].clear()
    sim_ar["stock"]["耐火砖"] = 0
    ars_durations["耐火砖"] = 1.5
    next_day_ar = (date.fromisoformat(harness_ar.ctx.day_key) + timedelta(days=1)).isoformat()
    harness_ar.ctx.day_key = next_day_ar
    harness_ar.ctx.epoch = "wave-3"
    harness_ar.ctx.fact_store.invalidate_fact(FACT_FACTORY_SNAPSHOT)
    if harness_ar.ctx.ledger is not None:
        harness_ar.ctx.ledger.in_progress.clear()
    rollover_if_new_day(fp_ar, next_day_ar)
    rep_ar3 = asyncio.run(
        runner_ar.run_task_unit(
            unit_ar, harness_ar.ctx, no_deps=True, inject_stock=sim_ar["stock"]
        )
    )
    assert rep_ar3.ok is True
    assert "耐火砖" in fp_ar.permanent.permanent_instant_items
    assert "耐火砖" not in fp_ar.daily.daily_non_instant_items
    assert sim_ar["stock"]["耐火砖"] == 2


def test_seed_factory_slot1_probe_short_duration_replans_to_5min_cap() -> None:
    """选种厂首槽实测出 <=5 分钟短耗时非秒产后，当轮原地重算续排至接近但不超过 5 分钟（单件 >5 分钟绝不续排）。"""

    def _run_seed_probe_case(
        *,
        level: int,
        initial_stock: dict[str, int],
        real_durations_s: dict[str, float],
        seed_stock_cfg: dict[str, int],
        unlocked: tuple[str, ...],
        prior_observed_s: dict[str, float] | None = None,
        prior_non_instant: set[str] | None = None,
    ) -> tuple[Any, Any, dict[str, Any], float]:
        unit, reg, harness, sim = _build_unified_produce_sim(
            ring=[("选种厂", level)],
            initial_stock=initial_stock,
            item_real_durations_s=real_durations_s,
            keep_stock=10,
            probe_enabled=True,
            factory_cfg_overrides={
                "disabledFactories": ["种子厂", "军工厂"],
                "seedRestock": True,
                "seedStock": seed_stock_cfg,
            },
        )
        fp = resolve_factory_progress_state(harness.ctx)
        fp.daily.unlocked_items_by_building["选种厂"] = unlocked
        fp.daily.observed_effective_durations_s.clear()
        if prior_observed_s:
            fp.daily.observed_effective_durations_s.update(prior_observed_s)
        if prior_non_instant:
            fp.daily.daily_non_instant_items.update(prior_non_instant)
        fp.daily.duration_refreshed_day_by_item.clear()
        runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
        t0 = harness.bundle.clock.monotonic()
        rep = asyncio.run(
            runner.run_task_unit(
                unit, harness.ctx, no_deps=True, inject_stock=initial_stock
            )
        )
        elapsed = harness.bundle.clock.monotonic() - t0
        assert rep.ok is True
        return fp, harness, sim, elapsed

    # --- (1) 首次无实测耗时（规划器回退 1800s 仅计划 1 槽）-> 实测 50s 后当轮立即补满 6/6 槽（45+5*50=295s <= 300s） ---
    fp_1, harness_1, sim_1, elapsed_1 = _run_seed_probe_case(
        level=6,
        initial_stock={"绿洲原种": 50000, "卷心菜种子": 0},
        real_durations_s={"卷心菜种子": 50.0},
        seed_stock_cfg={"卷心菜种子": 10},
        unlocked=("卷心菜种子",),
    )
    assert 5.0 <= elapsed_1 < 9.0
    learned_1 = fp_1.daily.observed_effective_durations_s.get("卷心菜种子")
    assert learned_1 is not None and 48.0 <= learned_1 <= 52.0
    assert [it for _, it, _ in sim_1["produce_events"]] == ["卷心菜种子"] * 6
    dyn_1 = fp_1.dynamic.buildings.get("选种厂")
    assert dyn_1 is not None and dyn_1.queue_slots == ("卷心菜种子",) * 6
    out_1 = harness_1.ctx.get_module_output("island.factory:produce")
    assert out_1["seed_factory_queued"] == {"卷心菜种子": 6}
    assert out_1["seed_factory_plan"]["totalQuantity"] == 6

    # --- (2) 昨日记录 120s（Pass 0 计划 2 槽），今日缩短至 40s -> 探测后当轮续排补齐其余 4 槽达满 6/6（35+5*40=235s <= 300s） ---
    fp_2, harness_2, sim_2, elapsed_2 = _run_seed_probe_case(
        level=1,
        initial_stock={"绿洲原种": 50000, "小麦种子": 0},
        real_durations_s={"小麦种子": 40.0},
        seed_stock_cfg={"小麦种子": 10},
        unlocked=("小麦种子",),
        prior_observed_s={"小麦种子": 120.0},
        prior_non_instant={"小麦种子"},
    )
    assert 5.0 <= elapsed_2 < 9.0
    assert [it for _, it, _ in sim_2["produce_events"]] == ["小麦种子"] * 6
    dyn_2 = fp_2.dynamic.buildings.get("选种厂")
    assert dyn_2 is not None and dyn_2.queue_slots == ("小麦种子",) * 6
    out_2 = harness_2.ctx.get_module_output("island.factory:produce")
    assert out_2["seed_factory_queued"] == {"小麦种子": 6}
    assert out_2["seed_factory_plan"]["totalQuantity"] == 6

    # --- (3) 实测单件 > 5 分钟边界（302s，5 秒后剩余 297s < 300s）-> 严守单件超 5 分钟只排 1 件，绝不触发二次续排 ---
    fp_3, _harness_3, sim_3, _elapsed_3 = _run_seed_probe_case(
        level=3,
        initial_stock={"绿洲原种": 50000, "土豆种子": 0, "玉米种子": 1},
        real_durations_s={"土豆种子": 302.0, "玉米种子": 2.5},
        seed_stock_cfg={"土豆种子": 5, "玉米种子": 5},
        unlocked=("土豆种子", "玉米种子"),
        prior_observed_s={"玉米种子": 2.5},
        prior_non_instant={"土豆种子", "玉米种子"},
    )
    assert [it for _, it, _ in sim_3["produce_events"]] == ["土豆种子"]
    dyn_3 = fp_3.dynamic.buildings.get("选种厂")
    assert dyn_3 is not None and dyn_3.queue_slots == ("土豆种子",)

    # --- (4) 昨日 120s（Pass 0 计划小麦×2+玉米×1）今日变长至 180s（Pass 0 实排小麦×1 触顶），Pass 1 续排已知 60s 玉米×2（175+120=295s <= 300s）-> 快照精确为 3 ---
    fp_4, harness_4, sim_4, elapsed_4 = _run_seed_probe_case(
        level=2,
        initial_stock={"绿洲原种": 50000, "小麦种子": 0, "玉米种子": 1},
        real_durations_s={"小麦种子": 180.0, "玉米种子": 60.0},
        seed_stock_cfg={"小麦种子": 5, "玉米种子": 5},
        unlocked=("小麦种子", "玉米种子"),
        prior_observed_s={"小麦种子": 120.0, "玉米种子": 60.0},
        prior_non_instant={"小麦种子", "玉米种子"},
    )
    assert 5.0 <= elapsed_4 < 9.0
    assert [it for _, it, _ in sim_4["produce_events"]] == [
        "小麦种子",
        "玉米种子",
        "玉米种子",
    ]
    dyn_4 = fp_4.dynamic.buildings.get("选种厂")
    assert dyn_4 is not None and dyn_4.queue_slots == ("小麦种子", "玉米种子", "玉米种子")
    out_4 = harness_4.ctx.get_module_output("island.factory:produce")
    assert out_4["seed_factory_queued"] == {"小麦种子": 1, "玉米种子": 2}
    assert out_4["seed_factory_plan"]["totalQuantity"] == 3


