"""贸易港口 RGBA 跨底色识图、方案 B 整船全齐再交货、缺货弹窗 OCR 防粘连与工厂增量采图专项测试。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.cargo.vision import (
    TRADE_BERTH_SPECS,
    TRADE_CRATE_XS,
)
from backend.engine.modules.island.cargo.whole_ship import (
    has_rendered_trade_crate_icons,
    read_trade_crate_quantity_from_pill,
)
from backend.engine.modules.island.factory.icon_learner import (
    FACTORY_PREVIEW_ICON_ROI,
    extract_factory_preview_rgba,
    is_item_icon_missing,
    maybe_learn_factory_item_icon,
)
from backend.engine.shared.modals import (
    SHORTAGE_TEXT_ROI,
    parse_shortage_modal_deficits,
    read_shortage_modal_deficits,
)
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.protocol import EngineSink
from backend.store.database import StateStore
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)
from tests.helpers.trade_port_fixtures import (
    paste_trade_crate_checked,
    paste_ui_anchor,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _paste_rgba_item(
    canvas_bgr: np.ndarray,
    store: VisionTemplateStore,
    item_name: str,
    *,
    center: tuple[int, int],
    scale: float,
) -> None:
    tpl = store.get_item_template(item_name)
    assert tpl.alpha_mask is not None
    th, tw = tpl.image_bgr.shape[:2]
    rw, rh = max(8, int(round(tw * scale))), max(8, int(round(th * scale)))
    r_bgr = cv2.resize(tpl.image_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    r_alpha = cv2.resize(tpl.alpha_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
    cx, cy = center
    x1, y1 = cx - rw // 2, cy - rh // 2
    roi = canvas_bgr[y1 : y1 + rh, x1 : x1 + rw]
    fg = r_alpha > 0
    roi[fg] = r_bgr[fg]


def _make_rendered_port_frame(
    store: VisionTemplateStore,
    *,
    berth_idx: int,
    crate_items: Mapping[int, str],
    bg_color_bgr: tuple[int, int, int] = (218, 214, 206),
) -> np.ndarray:
    frame = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=bg_color_bgr)
    paste_ui_anchor(frame, store, "trade_close_x")
    icon_cy = TRADE_BERTH_SPECS[berth_idx - 1][1]
    for c_idx, item_name in crate_items.items():
        cx = TRADE_CRATE_XS[c_idx]
        if store.has_item_template(item_name):
            _paste_rgba_item(frame, store, item_name, center=(cx, icon_cy), scale=0.80)
        else:
            # 模拟尚未入库的新物品/农作物（高纹理非模板图案）
            cv2.circle(frame, (cx, icon_cy), 34, (40, 190, 240), -1)
            cv2.circle(frame, (cx, icon_cy), 34, (20, 20, 20), 3)
            cv2.line(frame, (cx - 20, icon_cy - 12), (cx + 20, icon_cy + 12), (30, 60, 120), 3)
    return frame


def _create_sink(
    tmp_path: Path, *, db_name: str, desired_config: Mapping[str, Any]
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name)
    acc = store.create_account(
        nickname="贸易方案B测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="trade-whole-ship-test",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=dict(desired_config),
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


# ---------------------------------------------------------------------------
# 1. 「所需产品不足」弹窗 OCR 图标粘连修复（吊灯 `、2` 回归）
# ---------------------------------------------------------------------------


def test_shortage_modal_parser_cleans_punctuation_noise_and_reads_text_column() -> None:
    lines = [
        OcrLine("吊灯还需:", 1.0, (154, 60, 316, 96)),
        OcrLine("获取", 0.3, (568, 90, 638, 126)),
        OcrLine("、2", 0.3, (112, 112, 178, 144)),
        OcrLine("面包还需:", 1.0, (154, 210, 316, 246)),
        OcrLine("·15", 0.8, (150, 260, 200, 294)),
        OcrLine("烤鱼还需:", 1.0, (154, 360, 316, 396)),
        OcrLine("2个", 0.9, (154, 410, 200, 444)),  # 非法汉字混入，必须拒收
    ]
    deficits, invalid = parse_shortage_modal_deficits(lines)
    assert deficits == {"吊灯": 2, "面包": 15}
    assert any("烤鱼还需:<缺失数字>" in row for row in invalid)

    # 验证 read_shortage_modal_deficits 传给 OCR 的 ROI 是不含左侧图标与右侧按钮的 SHORTAGE_TEXT_ROI
    store = VisionTemplateStore()
    seen_rois: list[tuple[int, int, int, int]] = []
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("modal", synthesize_non_hud_frame(store))],
        registry=ModuleRegistry([mod]),
        template_store=store,
    )

    def _capture_roi(_img: Any, _fid: str | None, _rname: str | None, bb: Any) -> list[OcrLine]:
        if bb is not None:
            seen_rois.append(tuple(bb))
        return [OcrLine("吊灯还需:", 1.0, (10, 30, 170, 66)), OcrLine("2", 1.0, (10, 82, 38, 116))]

    harness.bundle.ocr._resolver = _capture_roi
    frame = CapturedFrame(frame_bgr=synthesize_non_hud_frame(store), timestamp_s=1.0, frame_id="modal")
    got_deficits, got_invalid = read_shortage_modal_deficits(
        harness.ctx, frame, roi_name="trade_shortage_list_b1_p1"
    )
    assert got_deficits == {"吊灯": 2}
    assert got_invalid == []
    assert seen_rois == [SHORTAGE_TEXT_ROI]


# ---------------------------------------------------------------------------
# 2. 66 项 RGBA 透明底种子模板与跨底色 Alpha 掩码匹配 + 运行时热注册
# ---------------------------------------------------------------------------


def test_rgba_seed_library_cross_background_matching_and_runtime_learning(
    tmp_path: Path,
) -> None:
    store = VisionTemplateStore(override_dir=tmp_path / "overrides")
    item_names = store.list_item_names()
    assert len(item_names) >= 66
    # 关键物品（含绿色系本体）必须均为带透明通道的 RGBA 模板且无右上角切角残像素
    for key_item in ("吊灯", "躺椅", "预制板", "晾衣架", "海藻酒", "海藻汁", "卷心菜种子", "睡袋", "钙片"):
        tpl = store.get_item_template(key_item)
        assert tpl.alpha_mask is not None
        assert tpl.tight_bgr is not None and tpl.tight_alpha is not None
        # 验证右上角切角三角区域无残留前景像素
        h, w = tpl.alpha_mask.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        assert int(tpl.alpha_mask[(xx - yy) >= (w - 16)].max()) == 0

    pipe = OpenCVVisionPipeline(template_store=store)

    # 跨底色测试：灰底(贸易 0.80x) / 淡紫底(募兵 0.85x) / 深蓝底(0.80x)
    for bg_bgr, panel, scale, item_name in (
        ((215, 210, 195), "cargo", 0.80, "吊灯"),
        ((232, 204, 212), "guild", 0.85, "海藻酒"),
        ((140, 80, 50), "cargo", 0.80, "躺椅"),
        ((232, 204, 212), "guild", 0.85, "鱼皮"),
    ):
        canvas = np.full((1674, 894, 3), bg_bgr, dtype=np.uint8)
        _paste_rgba_item(canvas, store, item_name, center=(400, 600), scale=scale)
        matched = pipe.identify_item_in_roi(
            canvas,
            roi=(335, 535, 465, 665),
            panel=panel,
            threshold=0.72,
            min_margin=0.08,
        )
        assert matched is not None
        assert matched.item_name == item_name
        assert matched.similarity >= 0.85

    # 运行时热注册新解锁物品（例如 银锭）到独立覆盖目录，验证即时生效与重启持久
    custom_rgba = np.zeros((142, 142, 4), dtype=np.uint8)
    cv2.rectangle(custom_rgba, (36, 40), (106, 102), (195, 190, 210, 255), -1)
    cv2.rectangle(custom_rgba, (36, 40), (106, 102), (20, 20, 20, 255), 3)
    cv2.putText(custom_rgba, "Ag", (48, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 60, 255), 3)
    assert store.has_item_template("银锭") is False
    store.register_learned_item_template("银锭", custom_rgba, persist=True)
    assert store.has_item_template("银锭") is True
    assert (tmp_path / "overrides" / "items" / "银锭.png").is_file()

    # 重启重新实例化 VisionTemplateStore，确认覆盖层持久生效
    reloaded = VisionTemplateStore(override_dir=tmp_path / "overrides")
    assert reloaded.has_item_template("银锭") is True
    assert reloaded.get_item_template("银锭").alpha_mask is not None


# ---------------------------------------------------------------------------
# 3. 工厂左下角预览框双色绿底精准抠图与自动增量学习
# ---------------------------------------------------------------------------


def test_factory_preview_rgba_keyer_and_auto_learner(tmp_path: Path) -> None:
    # 构造带精确双色斜切绿底 + 右上角切角框 + 绿色系中心图标的工厂帧
    frame = np.full((1674, 894, 3), (60, 50, 40), dtype=np.uint8)
    x1, y1, x2, y2 = FACTORY_PREVIEW_ICON_ROI
    patch = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    ph, pw = patch.shape[:2]
    yy, xx = np.mgrid[0:ph, 0:pw]
    patch[xx + yy < pw] = (117, 241, 166)
    patch[xx + yy >= pw] = (143, 224, 140)
    # 模拟右上角深灰斜切框线
    cv2.line(patch, (pw - 20, 4), (pw - 4, 20), (70, 70, 70), 3)
    # 模拟带黑描边的深绿色前景图标（验证不会误抠绿色本体）
    cv2.circle(patch, (pw // 2, ph // 2), 34, (45, 130, 55), -1)
    cv2.circle(patch, (pw // 2, ph // 2), 34, (25, 25, 25), 3)
    frame[y1:y2, x1:x2] = patch

    rgba = extract_factory_preview_rgba(frame)
    assert rgba is not None and rgba.shape == (142, 142, 4)
    # 四个背景角已透明，中心深绿前景完整保留
    assert int(rgba[5, 5, 3]) == 0
    assert int(rgba[-6, -6, 3]) == 0
    assert int(rgba[5, -6, 3]) == 0
    assert int(rgba[71, 71, 3]) == 255

    # 非绿底纯色帧安全拒绝
    flat = np.full((1674, 894, 3), (180, 180, 180), dtype=np.uint8)
    assert extract_factory_preview_rgba(flat) is None

    # 自动增量学习写入内存模板库
    store = VisionTemplateStore(override_dir=tmp_path / "overrides")
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("fac", frame)],
        registry=ModuleRegistry([mod]),
        template_store=store,
    )
    assert is_item_icon_missing(harness.ctx, "银锭") is True
    assert is_item_icon_missing(harness.ctx, "吊灯") is False
    learned = maybe_learn_factory_item_icon(harness.ctx, frame, "银锭")
    assert learned is True
    assert is_item_icon_missing(harness.ctx, "银锭") is False


# ---------------------------------------------------------------------------
# 4. 贸易港口方案 B：整船先识物、判高优、全齐再交货（绝不提前交部分箱子）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trade_port_plan_b_never_partially_loads_when_one_crate_short(
    tmp_path: Path,
) -> None:
    """方案 B 核心：3 箱够交 + 1 箱缺货 -> 整船 1 箱都不提前交，0 次点击交货，完整总需量写表。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_port = _make_rendered_port_frame(
        store,
        berth_idx=1,
        crate_items={0: "躺椅", 1: "吊灯", 2: "预制板", 3: "晾衣架"},
    )
    assert has_rendered_trade_crate_icons(f_port, TRADE_BERTH_SPECS[0][1], [0, 1, 2, 3]) is True

    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {"enabled": True, "demandPriority": ["museum", "guild", "trade"]},
        }
    }
    _db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_short.db", desired_config=cfg)
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=_shanghai_ms(2026, 12, 31, 12, 0),
    )
    harness.ctx.post_click_settle_s = 0.0
    # 前 3 箱库存充足，仅 吊灯 缺 2 个（库存 2 < 4）
    harness.ledger.set_inventory_snapshot(
        stock={"躺椅": 20, "吊灯": 2, "预制板": 10, "晾衣架": 8}
    )

    state = {"screen": "hud"}

    def _ocr(_img: Any, fid: str | None, rname: str | None, _bb: Any) -> list[OcrLine]:
        if fid == "port":
            if rname == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if rname == "trade_berth_1_btn":
                return [OcrLine("全部交货", 1.0)]
            if rname == "trade_crate_qty_b1_c0":
                return [OcrLine("4", 1.0)]
            if rname == "trade_crate_qty_b1_c1":
                return [OcrLine("4", 1.0)]
            if rname == "trade_crate_qty_b1_c2":
                return [OcrLine("2", 1.0)]
            if rname == "trade_crate_qty_b1_c3":
                return [OcrLine("3", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = f_port if state["screen"] == "port" else f_hud
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=state["screen"], geometry=base.geometry
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    rep = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    # 严禁任何提前交货点击（既不点全部交货，也不点单箱装货，也不需要多余点详情卡）
    assert not any("load_all" in c.label or "load_crate" in c.label for c in harness.bundle.raw_input.clicks)
    assert not any("open_crate" in c.label for c in harness.bundle.raw_input.clicks)
    # 完整整船需求写入模块需求表
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {
        "躺椅": 4,
        "吊灯": 4,
        "预制板": 2,
        "晾衣架": 3,
    }
    # 库存未被消耗
    assert harness.ledger.stock["躺椅"] == 20


@pytest.mark.asyncio
async def test_trade_port_plan_b_yields_whole_ship_on_higher_priority_conflict(
    tmp_path: Path,
) -> None:
    """方案 B 高优礼让：4 箱库存全齐，但其中 1 箱命中更高优模块需求 -> 整船 1 箱都不交，写表礼让。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_port = _make_rendered_port_frame(
        store,
        berth_idx=1,
        crate_items={0: "躺椅", 1: "吊灯", 2: "预制板", 3: "晾衣架"},
    )

    cfg = {
        "guild": {"enabled": True, "order": True, "orderShortage": "produce"},
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {
                "enabled": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["museum", "guild", "trade"],
            },
        },
    }
    _db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_yield.db", desired_config=cfg)
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([GuildOrderModule(), mod]),
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=_shanghai_ms(2026, 12, 31, 12, 5),
    )
    harness.ctx.post_click_settle_s = 0.0
    # 4 箱库存全部充足，但更高优 guild 正需要 吊灯
    harness.ledger.set_inventory_snapshot(
        stock={"躺椅": 20, "吊灯": 10, "预制板": 10, "晾衣架": 8}
    )
    assert harness.ctx.demand_table is not None
    harness.ctx.demand_table.set_demands("guild.order:recruit", {"吊灯": 3}, demand_source="guild")

    state = {"screen": "hud"}

    def _ocr(_img: Any, fid: str | None, rname: str | None, _bb: Any) -> list[OcrLine]:
        if fid == "port":
            if rname == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if rname == "trade_berth_1_btn":
                return [OcrLine("全部交货", 1.0)]
            if rname and rname.startswith("trade_crate_qty_b1_c"):
                return [OcrLine("2", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = f_port if state["screen"] == "port" else f_hud
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=state["screen"], geometry=base.geometry
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    rep = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert "礼让高优物资" in (rep.outcome.wait_summary or "")
    assert "吊灯" in (rep.outcome.wait_summary or "")
    assert not any("load_all" in c.label or "load_crate" in c.label for c in harness.bundle.raw_input.clicks)
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {
        "躺椅": 2,
        "吊灯": 2,
        "预制板": 2,
        "晾衣架": 2,
    }


@pytest.mark.asyncio
async def test_trade_port_plan_b_submits_whole_ship_when_all_ready_and_no_conflict(
    tmp_path: Path,
) -> None:
    """方案 B 放行发船：4 箱全部零点击认出、无高优冲突且全部库存充足 -> 一次「全部交货」满载发船并扣库存清表。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_port = _make_rendered_port_frame(
        store,
        berth_idx=1,
        crate_items={0: "躺椅", 1: "吊灯", 2: "预制板", 3: "晾衣架"},
    )
    f_departed = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(218, 214, 206))
    paste_ui_anchor(f_departed, store, "trade_close_x")

    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {"enabled": True, "demandPriority": ["museum", "guild", "trade"]},
        }
    }
    db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_ship.db", desired_config=cfg)
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([mod]),
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=_shanghai_ms(2026, 12, 31, 12, 10),
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ctx.set_module_param("island.cargo.ship_depart_settle_s", 0.0)
    harness.ledger.set_inventory_snapshot(
        stock={"躺椅": 10, "吊灯": 8, "预制板": 6, "晾衣架": 5}
    )

    state = {"screen": "hud"}

    def _ocr(_img: Any, fid: str | None, rname: str | None, _bb: Any) -> list[OcrLine]:
        if fid == "port":
            if rname == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if rname == "trade_berth_1_btn":
                return [OcrLine("全部交货", 1.0)]
            if rname == "trade_crate_qty_b1_c0":
                return [OcrLine("4", 1.0)]
            if rname == "trade_crate_qty_b1_c1":
                return [OcrLine("4", 1.0)]
            if rname == "trade_crate_qty_b1_c2":
                return [OcrLine("2", 1.0)]
            if rname == "trade_crate_qty_b1_c3":
                return [OcrLine("3", 1.0)]
        if fid == "departed" and rname == "trade_berth_1_band":
            return [OcrLine("返回时间:01:30:00", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        mapping: dict[str, Callable[[], np.ndarray]] = {
            "hud": lambda: f_hud,
            "port": lambda: f_port,
            "departed": lambda: f_departed,
        }
        return CapturedFrame(
            frame_bgr=mapping[state["screen"]](),
            timestamp_s=base.timestamp_s,
            frame_id=state["screen"],
            geometry=base.geometry,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "load_all_b1" in label:
            state["screen"] = "departed"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    rep = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.outcome.made_progress is True
    assert any("load_all_b1" in c.label for c in harness.bundle.raw_input.clicks)
    assert not any("open_crate" in c.label for c in harness.bundle.raw_input.clicks)
    # 扣减全部 4 箱库存，清空需求表，每日装货计 +1
    assert harness.ledger.stock["躺椅"] == 6
    assert harness.ledger.stock["吊灯"] == 4
    assert harness.ledger.stock["预制板"] == 4
    assert harness.ledger.stock["晾衣架"] == 2
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {}
    daily = db.get_real_engine_daily_ledger(acc_id, now_ms=harness.bundle.clock.now_ms())
    assert daily["cargoLoadsCompleted"] == 1


@pytest.mark.asyncio
async def test_trade_port_plan_b_unknown_icon_probes_detail_readonly_and_degrades_if_unresolved(
    tmp_path: Path,
) -> None:
    """方案 B 未知图标兜底：未入库图标只读点详情卡补全；若详情卡仍无法识名则单泊位局部降级，绝不盲交。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    # 槽位 0 为未收录图标（模拟农作物「玉米」）
    f_port = _make_rendered_port_frame(
        store,
        berth_idx=1,
        crate_items={0: "玉米", 1: "吊灯", 2: "预制板", 3: "晾衣架"},
    )
    f_card = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(215, 210, 195))

    cfg = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_unknown.db", desired_config=cfg)
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([mod]),
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=_shanghai_ms(2026, 12, 31, 12, 15),
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ledger.set_inventory_snapshot(stock={"吊灯": 10, "预制板": 10, "晾衣架": 10})

    state = {"screen": "hud", "card_returns_valid": True}

    def _ocr(_img: Any, fid: str | None, rname: str | None, _bb: Any) -> list[OcrLine]:
        if fid == "port":
            if rname == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if rname == "trade_berth_1_btn":
                return [OcrLine("全部交货", 1.0)]
            if rname and rname.startswith("trade_crate_qty_b1_c"):
                return [OcrLine("5", 1.0)]
        if fid == "card" and rname == "trade_crate_detail":
            if state["card_returns_valid"]:
                return [OcrLine("玉米", 1.0), OcrLine("需要: 2/5", 1.0)]
            return [OcrLine("全部交", 1.0)]  # 模拟点开未弹有效详情卡
        return []

    harness.bundle.ocr._resolver = _ocr
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = f_port if state["screen"] == "port" else (f_card if state["screen"] == "card" else f_hud)
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=state["screen"], geometry=base.geometry
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "open_crate_b1_c0" in label:
            state["screen"] = "card"
        elif "dismiss_crate" in label:
            state["screen"] = "port"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    # 子场景 1：详情卡读出 玉米 (2/5 缺货) -> 0 交货，写表包含 玉米×5
    rep1 = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert not any("load_all" in c.label or "load_crate" in c.label for c in harness.bundle.raw_input.clicks)
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {
        "玉米": 5,
        "吊灯": 5,
        "预制板": 5,
        "晾衣架": 5,
    }

    # 子场景 2：详情卡也未读出有效品名 -> 单泊位局部降级，严禁盲点全部交货
    state["card_returns_valid"] = False
    state["screen"] = "hud"
    harness.ctx.set_output("_trade_port_baseline_calibrated", False)
    rep2 = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep2.outcome.status is TaskOutcomeStatus.DEGRADED
    assert not any("load_all" in c.label or "load_crate" in c.label for c in harness.bundle.raw_input.clicks)


def test_real_trade_port_snapshot_pill_digits_and_rgba_match_if_present() -> None:
    """若主仓存在 2026-12-31 吊灯实机快照，验证 4 箱数字胶囊字模识别 (4,4,2,3) 与吊灯 RGBA 匹配 >= 0.90。"""
    common_git_dir = Path(__file__).resolve().parents[1] / ".git"
    repo_root = Path(__file__).resolve().parents[1]
    if common_git_dir.is_file():
        gitdir_line = common_git_dir.read_text(encoding="utf-8").strip()
        if gitdir_line.startswith("gitdir:"):
            main_git = Path(gitdir_line.split(":", 1)[1].strip()).parents[1]
            repo_root = main_git.parent
    snap_path = (
        repo_root
        / "data"
        / "runtime-artifacts"
        / "snapshots"
        / "2"
        / "20261231-122631-001-judge_island_cargo_berth-task_recoverable_degraded.png"
    )
    if not snap_path.is_file():
        return

    raw = cv2.imread(str(snap_path))
    assert raw is not None
    pad_top = max(0, 1674 - raw.shape[0])
    ref = cv2.copyMakeBorder(raw, pad_top, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    _, icon_cy, _, ny1, _ny2, _, _ = TRADE_BERTH_SPECS[0]

    qtys = [
        read_trade_crate_quantity_from_pill(ref, cx=cx, ny1=ny1) for cx in TRADE_CRATE_XS
    ]
    assert qtys == [4, 4, 2, 3]

    store = VisionTemplateStore()
    pipe = OpenCVVisionPipeline(template_store=store)
    cx1 = TRADE_CRATE_XS[1]
    matched = pipe.identify_item_in_roi(
        ref,
        roi=(cx1 - 58, icon_cy - 58, cx1 + 58, icon_cy + 58),
        panel="cargo",
        threshold=0.72,
        min_margin=0.08,
    )
    assert matched is not None
    assert matched.item_name == "吊灯"
    assert matched.similarity >= 0.90


@pytest.mark.asyncio
async def test_trade_port_plan_b_refreshes_checked_crates_on_settled_frame_preventing_false_degrade(
    tmp_path: Path,
) -> None:
    """回归：若首帧进港未落稳导致旧 before_checked 漏判绿勾，兄弟泊位刷新 port_frame 后必须实时重扫大绿勾，绝不把已勾箱误当未知箱降级。"""
    from backend.engine.modules.island.cargo.whole_ship import evaluate_whole_ship_pre_submit

    store = VisionTemplateStore()
    f_port_settled = _make_rendered_port_frame(
        store,
        berth_idx=1,
        crate_items={0: "躺椅", 1: "吊灯", 2: "预制板", 3: "晾衣架"},
    )
    # 模拟 0, 2, 3 号槽位已盖大绿勾（遮挡物品图标），仅 1 号槽位吊灯未打勾
    for checked_idx in (0, 2, 3):
        paste_trade_crate_checked(f_port_settled, berth_idx=1, crate_idx=checked_idx)

    cfg = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_checked_refresh.db", desired_config=cfg)
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("port_settled", f_port_settled)],
        registry=ModuleRegistry([mod]),
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ledger.set_inventory_snapshot(stock={"吊灯": 2})
    harness.bundle.ocr.register("port_settled", "trade_crate_qty_b1_c1", [OcrLine("4", 1.0)])

    res = evaluate_whole_ship_pre_submit(
        harness.ctx,
        berth_idx=1,
        berth_tid="island.cargo:berth_1",
        spec=TRADE_BERTH_SPECS[0],
        port_frame=CapturedFrame(frame_bgr=f_port_settled, timestamp_s=1.0, frame_id="port_settled"),
        panel_state={},
        before_checked=set(),  # 故意传入首帧漏判的陈旧空集合
        daily_limit=10,
        daily_loads_used=0,
        prior_evidences=(),
        claimed_reward_now=False,
    )
    assert res.handled is True
    assert res.can_submit_whole_ship is False
    assert res.draft is not None
    assert res.draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {"吊灯": 4}
    assert not any("open_crate" in c.label for c in harness.bundle.raw_input.clicks)


@pytest.mark.asyncio
async def test_trade_port_plan_b_waits_out_mid_animation_checkmarks_for_full_depart(
    tmp_path: Path,
) -> None:
    """回归：方案 B 放行整船「全部交货」后，若首拍仍在逐箱打勾动画（仅 2/4 绿勾），等待发船落稳重扫后须正确归口满载发船并挂返航倒计时。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_port = _make_rendered_port_frame(
        store,
        berth_idx=2,
        crate_items={0: "鱼胶", 1: "渔夫帽", 2: "刺身拼盘", 3: "马克杯"},
    )
    # 模拟点击全部交货后 1.2s 仅完成前 2 箱打勾动画，仍显示「全部交货」
    f_mid_anim = _make_rendered_port_frame(
        store,
        berth_idx=2,
        crate_items={0: "鱼胶", 1: "渔夫帽", 2: "刺身拼盘", 3: "马克杯"},
    )
    paste_trade_crate_checked(f_mid_anim, berth_idx=2, crate_idx=0)
    paste_trade_crate_checked(f_mid_anim, berth_idx=2, crate_idx=1)

    f_departed = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(218, 214, 206))
    paste_ui_anchor(f_departed, store, "trade_close_x")

    cfg = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_mid_anim.db", desired_config=cfg)
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([mod]),
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=_shanghai_ms(2026, 12, 31, 13, 52),
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ctx.set_module_param("island.cargo.ship_depart_settle_s", 0.01)  # 开启发船落稳等待复核分支
    harness.ledger.set_inventory_snapshot(
        stock={"鱼胶": 10, "渔夫帽": 10, "刺身拼盘": 10, "马克杯": 10}
    )

    state = {"screen": "hud", "post_captures": 0}

    def _ocr(_img: Any, fid: str | None, rname: str | None, _bb: Any) -> list[OcrLine]:
        if fid == "port":
            if rname == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if rname == "trade_berth_2_btn":
                return [OcrLine("全部交货", 1.0)]
            if rname and rname.startswith("trade_crate_qty_b2_c"):
                return [OcrLine("3", 1.0)]
        if fid == "mid_anim" and rname == "trade_berth_2_btn":
            return [OcrLine("全部交货", 1.0)]
        if fid == "departed" and rname == "trade_berth_2_band":
            return [OcrLine("返回时间:01:20:00", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        if state["screen"] == "mid_anim":
            state["post_captures"] += 1
            if state["post_captures"] >= 2:
                state["screen"] = "departed"
        mapping: dict[str, Callable[[], np.ndarray]] = {
            "hud": lambda: f_hud,
            "port": lambda: f_port,
            "mid_anim": lambda: f_mid_anim,
            "departed": lambda: f_departed,
        }
        return CapturedFrame(
            frame_bgr=mapping[state["screen"]](),
            timestamp_s=base.timestamp_s,
            frame_id=state["screen"],
            geometry=base.geometry,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "load_all_b2" in label:
            state["screen"] = "mid_anim"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    rep = await TaskPipelineExecutor().run_task_unit(mod.task_units()[1], harness.ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.outcome.made_progress is True
    assert rep.outcome.wake_at_ms is not None
    # 严禁误判局部装船后再补点第二次全部交货
    assert not any("probe_shortage_b2" in c.label for c in harness.bundle.raw_input.clicks)
    assert harness.ledger.stock["鱼胶"] == 7
    assert harness.ledger.stock["马克杯"] == 7


@pytest.mark.asyncio
async def test_plan_b_transient_occlusion_recovers_on_rescan_without_clicking_detail_card(
    tmp_path: Path,
) -> None:
    """实机事故回归（2026-12-31 18:28）：2号泊位收货后飞动特效短暂遮挡槽位 2 数量胶囊，
    导致首帧认出「彩陶黏土」但数量为 None；重拍一帧遮挡散去后应零点击直接补齐 4 箱，零降级、零点详情卡。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_port_occluded = _make_rendered_port_frame(
        store,
        berth_idx=2,
        crate_items={0: "粗纸", 1: "彩陶黏土", 2: "吊床", 3: "鱼胶汤"},
    )
    f_port_clean = f_port_occluded.copy()

    cfg = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_occluded_rescan.db", desired_config=cfg)
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([mod]),
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=_shanghai_ms(2026, 12, 31, 18, 28),
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ledger.set_inventory_snapshot(
        stock={"粗纸": 10, "彩陶黏土": 1, "吊床": 10, "鱼胶汤": 10}
    )

    state = {"screen": "hud", "port_captures": 0}

    def _ocr(_img: Any, fid: str | None, rname: str | None, _bb: Any) -> list[OcrLine]:
        if fid in ("port_occluded", "port_clean"):
            if rname == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if rname == "trade_berth_2_btn":
                return [OcrLine("全部交货", 1.0)]
            if rname == "trade_crate_qty_b2_c0":
                return [OcrLine("3", 1.0)]
            if rname == "trade_crate_qty_b2_c1":
                # 首帧被遮挡读不出数字，重拍第 2 帧清晰读出 4
                return [] if fid == "port_occluded" else [OcrLine("4", 1.0)]
            if rname == "trade_crate_qty_b2_c2":
                return [OcrLine("4", 1.0)]
            if rname == "trade_crate_qty_b2_c3":
                return [OcrLine("3", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        if state["screen"] == "port":
            state["port_captures"] += 1
            fid = "port_occluded" if state["port_captures"] == 1 else "port_clean"
            img = f_port_occluded if fid == "port_occluded" else f_port_clean
            return CapturedFrame(
                frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=fid, geometry=base.geometry
            )
        return CapturedFrame(
            frame_bgr=f_hud, timestamp_s=base.timestamp_s, frame_id="hud", geometry=base.geometry
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    rep = await TaskPipelineExecutor().run_task_unit(mod.task_units()[1], harness.ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_2") == {
        "粗纸": 3,
        "彩陶黏土": 4,
        "吊床": 4,
        "鱼胶汤": 3,
    }
    # 重拍复扫即自愈，无需点击单箱详情卡，也严禁盲点全部交货
    assert not any("open_crate" in c.label for c in harness.bundle.raw_input.clicks)
    assert not any("load_all" in c.label for c in harness.bundle.raw_input.clicks)


@pytest.mark.asyncio
async def test_plan_b_transient_unresolved_retries_once_before_degrading_and_blocks_short_circuit(
    tmp_path: Path,
) -> None:
    """纯瞬态遮挡/未弹开详情卡（无非官方新物品名）首次仅挂 2 分钟短冷却且禁止 0 点击短路，
    连续第 2 次仍未读清才升级局部降级；严禁盲交。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_port = _make_rendered_port_frame(
        store,
        berth_idx=2,
        crate_items={0: "粗纸", 1: "彩陶黏土", 2: "吊床", 3: "鱼胶汤"},
    )

    cfg = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="plan_b_transient_streak.db", desired_config=cfg)
    mod = IslandCargoModule()
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([mod]),
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=_shanghai_ms(2026, 12, 31, 18, 28),
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ledger.set_inventory_snapshot(
        stock={"粗纸": 10, "彩陶黏土": 10, "吊床": 10, "鱼胶汤": 10}
    )

    state = {"screen": "hud"}

    def _ocr(_img: Any, fid: str | None, rname: str | None, _bb: Any) -> list[OcrLine]:
        if fid == "port":
            if rname == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if rname == "trade_berth_2_btn":
                return [OcrLine("全部交货", 1.0)]
            if rname in ("trade_crate_qty_b2_c0", "trade_crate_qty_b2_c2", "trade_crate_qty_b2_c3"):
                return [OcrLine("3", 1.0)]
            # 模拟槽位 2 数量持续被遮挡，且点击后未弹开详情卡（trade_crate_detail OCR 为空）
        return []

    harness.bundle.ocr._resolver = _ocr
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = f_port if state["screen"] == "port" else f_hud
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=state["screen"], geometry=base.geometry
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    # 第 1 次：不立刻降级，挂 2 分钟短冷却自动重试，且绝不盲点全部交货
    rep1 = await TaskPipelineExecutor().run_task_unit(mod.task_units()[1], harness.ctx)
    assert rep1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep1.outcome.wake_at_ms is not None
    assert "瞬时特效遮挡" in (rep1.outcome.wait_summary or "")
    assert not any("load_all" in c.label for c in harness.bundle.raw_input.clicks)

    # 第 2 次（注意不再手动清校准位，验证不会误触 0 点击短路）：连续第 2 次仍未读清 -> 升级局部降级
    state["screen"] = "hud"
    clicks_before = len(harness.bundle.raw_input.clicks)
    rep2 = await TaskPipelineExecutor().run_task_unit(mod.task_units()[1], harness.ctx)
    assert rep2.outcome.status is TaskOutcomeStatus.DEGRADED
    assert any("open_port" in c.label for c in harness.bundle.raw_input.clicks[clicks_before:])
    assert not any("load_all" in c.label for c in harness.bundle.raw_input.clicks)


