"""联盟募兵任意槽位（2/3/4 槽）整行分数 OCR、缺货弹窗 179 词典写表与失败降级回归测试。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.modules.guild.order import (
    ALLIANCE_CITY_GRID_CELLS,
    GUILD_FRACTION_ROW_ROI,
    GUILD_ICON_CY,
    GuildOrderModule,
    _find_recommended_city,
    _identify_verified_guild_item,
    _read_guild_slots,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
)


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, name: str) -> None:
    tmpl = store.get_ui_anchor(name)
    rx1, ry1, rx2, ry2 = tmpl.roi.as_tuple()
    th, tw = tmpl.image_bgr.shape[:2]
    cx = (rx1 + rx2) // 2
    cy = (ry1 + ry2) // 2
    x1 = max(0, min(frame.shape[1] - tw, cx - tw // 2))
    y1 = max(0, min(frame.shape[0] - th, cy - th // 2))
    frame[y1 : y1 + th, x1 : x1 + tw] = tmpl.image_bgr


def _paint_green(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (45, 225, 55)


def _paint_red(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (35, 35, 235)


def _make_cities_frame(
    store: VisionTemplateStore,
    *,
    recommended_cell_index: int | None = 0,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (235, 220, 210), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    if recommended_cell_index is not None:
        _, (bx1, by1, bx2, by2) = ALLIANCE_CITY_GRID_CELLS[recommended_cell_index]
        _paint_green(frame, bx1 + 8, by1 + 8, bx2 - 8, by2 - 8)
    return frame


def _make_lavender_recruit_frame(
    store: VisionTemplateStore,
    *,
    red_abs_boxes: tuple[tuple[int, int, int, int], ...] = (),
    bg_color: tuple[int, int, int] = (242, 220, 212),
) -> np.ndarray:
    """构造无 4 种子物品模板的浅紫背景募兵帧（复现实机 2/4 槽位非模板物品界面）。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    for x1, y1, x2, y2 in red_abs_boxes:
        mid_x = x1 + max(4, int((x2 - x1) * 0.45))
        _paint_red(frame, x1, y1, mid_x, y2)
    return frame


def _make_shortage_modal_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (238, 220, 214), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    _paste_anchor(frame, store, "shortage_modal_close_x")
    return frame


def _resolve_guild_live_fixture_dir() -> Path | None:
    repo_root = Path(__file__).resolve().parents[1]
    rel = Path("data") / "runtime-artifacts" / "fixtures" / "guild_recruit_live"
    candidates = [repo_root / rel]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common = Path(proc.stdout.strip())
            if not common.is_absolute():
                common = (repo_root / common).resolve()
            candidates.append(common.parent / rel)
    except (OSError, subprocess.SubprocessError):
        pass
    for c in candidates:
        if (c / "03_recruit_panel.png").is_file():
            return c
    return None


@pytest.mark.asyncio
async def test_guild_recruit_4_slot_and_2_slot_submit_without_item_templates() -> None:
    """2/4 槽非模板物品物理充足且无高优禁耗品时，直接连续提交两单且绝不把浅紫背景误判为「衣服」。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_cities = _make_cities_frame(store, recommended_cell_index=0)
    f_rec_4 = _make_lavender_recruit_frame(store, bg_color=(242, 220, 212))
    f_rec_2 = _make_lavender_recruit_frame(store, bg_color=(228, 210, 204))

    mod = GuildOrderModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry([mod])
    cfg = {
        "guild": {
            "enabled": True,
            "order": True,
            "orderDailyLimit": 2,
            "orderShortage": "produce",
        },
        "island": {"factory": {"enabled": True, "demandPriority": ["guild", "trade"]}},
    }
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
    )

    state: dict[str, Any] = {"screen": "hud", "submitted": 0}

    def _ocr_resolver(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if roi_name == "guild_cities_title" and frame_id == "cities":
            return [OcrLine("联盟城市", 0.99)]
        if roi_name == "guild_demand_header" and frame_id in ("rec_4", "rec_2"):
            return [OcrLine("物资需求", 0.99)]
        if roi_name == "guild_submit_btn" and frame_id in ("rec_4", "rec_2"):
            return [OcrLine("募兵", 0.99)]
        if roi_name == "guild_fraction_row":
            if frame_id == "rec_4":
                return [
                    OcrLine("237/32", 0.99, bbox=(40, 16, 146, 54)),
                    OcrLine("12/4", 0.99, bbox=(256, 18, 310, 52)),
                    OcrLine("18/7", 0.99, bbox=(445, 16, 499, 52)),
                    OcrLine("46/15", 0.99, bbox=(619, 17, 707, 53)),
                ]
            if frame_id == "rec_2":
                return [
                    OcrLine("20/8", 0.99, bbox=(190, 16, 270, 52)),
                    OcrLine("15/6", 0.99, bbox=(490, 16, 570, 52)),
                ]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver

    screen_map = {
        "hud": lambda: ("hud", f_hud),
        "cities": lambda: ("cities", f_cities),
        "rec_4": lambda: ("rec_4", f_rec_4),
        "rec_2": lambda: ("rec_2", f_rec_2),
    }

    def _next_frame() -> CapturedFrame:
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(frame_id=fid, frame_bgr=img.copy(), timestamp_s=harness.bundle.clock.now_ms() / 1000.0)

    harness.bundle.window.capture_frame = _next_frame  # type: ignore[method-assign]

    orig_click = harness.bundle.raw_input.click

    def _patched_click(x: float, y: float, label: str = "", **kwargs: Any) -> None:
        orig_click(x, y, label=label, **kwargs)
        if "guild:open_cities" in label:
            state["screen"] = "cities"
        elif "guild:open_recommended_city" in label:
            state["screen"] = "rec_4"
        elif "guild:submit_recruit" in label:
            state["submitted"] += 1
            state["screen"] = "rec_2" if state["submitted"] == 1 else "rec_4"
        elif "guild:exit_alliance" in label or "guild:close_recruit" in label:
            state["screen"] = "hud"

    harness.bundle.raw_input.click = _patched_click  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(
        unit,
        harness.ctx,
        inject_facts={"island.factory:snapshot": {"stock": {"玉米": 237}}},
        inject_stock={"玉米": 237},
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert report.pipeline_report.outcome.made_progress is True
    assert state["submitted"] == 2
    assert harness.ctx.daily_ledger.get("guildOrdersCompleted") == 2
    guild_out = harness.ctx.get_module_output("guild.order")
    assert guild_out is not None
    assert all(s.item_name != "衣服" for s in guild_out.slots)
    harness.bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_guild_recruit_4_slot_shortage_uses_shortage_modal_179_catalog_and_writes_demand_table() -> None:
    """4 槽存在缺货红字且物品未收录进 4 张模板时，点击募兵打开「所需产品不足」一屏解析 179 词典并安全写表。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_cities = _make_cities_frame(store, recommended_cell_index=1)  # 推荐城在第 2 格！
    f_rec_4_short = _make_lavender_recruit_frame(
        store,
        red_abs_boxes=((326, 1088, 380, 1122), (515, 1086, 569, 1122)),
    )
    f_modal = _make_shortage_modal_frame(store)

    mod = GuildOrderModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry([mod])
    cfg = {
        "guild": {
            "enabled": True,
            "order": True,
            "orderDailyLimit": 5,
            "orderShortage": "produce",
        },
        "island": {"factory": {"enabled": True, "demandPriority": ["guild", "trade"]}},
    }
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
    )

    state: dict[str, Any] = {"screen": "hud", "opened_city_pt": None, "modal_closed": False}

    def _ocr_resolver(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if roi_name == "guild_cities_title" and frame_id == "cities":
            return [OcrLine("联盟城市", 0.99)]
        if roi_name == "guild_demand_header" and frame_id == "rec_4_short":
            return [OcrLine("物资需求", 0.99), OcrLine("09:08:06后刷新", 0.99)]
        if roi_name == "guild_submit_btn" and frame_id == "rec_4_short":
            return [OcrLine("募兵", 0.99)]
        if roi_name == "guild_fraction_row" and frame_id == "rec_4_short":
            return [
                OcrLine("237/32", 0.99, bbox=(40, 16, 146, 54)),
                OcrLine("3/4", 0.99, bbox=(256, 18, 310, 52)),
                OcrLine("3/7", 0.99, bbox=(445, 16, 499, 52)),
                OcrLine("46/15", 0.99, bbox=(619, 17, 707, 53)),
            ]
        if roi_name == "shortage_modal_title" and frame_id == "shortage_modal":
            return [OcrLine("所需产品不足", 0.99)]
        if roi_name == "guild_shortage_list" and frame_id == "shortage_modal":
            return [
                OcrLine("桌子还需:", 1.0, bbox=(150, 58, 316, 96)),
                OcrLine("1", 0.95, bbox=(154, 116, 172, 144)),
                OcrLine("躺椅还需:", 1.0, bbox=(150, 190, 314, 228)),
                OcrLine("4", 0.95, bbox=(146, 244, 178, 274)),
            ]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver

    screen_map = {
        "hud": lambda: ("hud", f_hud),
        "cities": lambda: ("cities", f_cities),
        "rec_4_short": lambda: ("rec_4_short", f_rec_4_short),
        "shortage_modal": lambda: ("shortage_modal", f_modal),
    }

    def _next_frame() -> CapturedFrame:
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(frame_id=fid, frame_bgr=img.copy(), timestamp_s=harness.bundle.clock.now_ms() / 1000.0)

    harness.bundle.window.capture_frame = _next_frame  # type: ignore[method-assign]

    orig_click = harness.bundle.raw_input.click

    def _patched_click(x: float, y: float, label: str = "", **kwargs: Any) -> None:
        orig_click(x, y, label=label, **kwargs)
        if "guild:open_cities" in label:
            state["screen"] = "cities"
        elif "guild:open_recommended_city" in label:
            state["opened_city_pt"] = (x, y)
            state["screen"] = "rec_4_short"
        elif "guild:open_shortage_modal" in label:
            state["screen"] = "shortage_modal"
        elif "guild:shortage_modal_close" in label:
            state["modal_closed"] = True
            state["screen"] = "rec_4_short"
        elif "guild:exit_alliance" in label or "guild:close_recruit" in label:
            state["screen"] = "hud"

    harness.bundle.raw_input.click = _patched_click  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(
        unit,
        harness.ctx,
        inject_facts={"island.factory:snapshot": {"stock": {"桌子": 3, "躺椅": 3}}},
        inject_stock={"桌子": 3, "躺椅": 3},
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.pipeline_report.outcome.made_progress is False
    # 验证动态定位并点击了第 2 格推荐城卡片 (447, 550)
    assert state["opened_city_pt"] == (447.0, 550.0)
    assert state["modal_closed"] is True
    # 按 ADR-0027 过渡口径：stock(3) + deficit(1) = 4, stock(3) + deficit(4) = 7
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("guild.order:recruit") == {
        "桌子": 4,
        "躺椅": 7,
    }
    cycle_ctx = CycleContext.for_snapshot(
        account_id=harness.ctx.account_id,
        epoch=harness.ctx.epoch,
        desired_config=harness.ctx.desired_config,
        projection=harness.ctx.projection,
        sink=harness.ctx.sink,  # type: ignore[arg-type]
        ports=harness.ctx.ports,
        daily_ledger=harness.ctx.daily_ledger,
        runtime_state={},
    )
    cycle_ctx.set_module_output("guild.order", harness.ctx.get_module_output("guild.order"))
    card = mod.build_card(cycle_ctx)
    reqs = card.sections[0]["requirements"]
    assert reqs == [{"name": "桌子", "count": 4}, {"name": "躺椅", "count": 7}]
    harness.bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_guild_recruit_unreadable_slots_fails_recoverable_instead_of_silent_noop() -> None:
    """进场虽匹配到「物资需求」但读不到任何有效分数时，必须返回 failed_recoverable 触发降级，绝不静默报无单可交。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_cities = _make_cities_frame(store, recommended_cell_index=0)
    f_rec_broken = _make_lavender_recruit_frame(store)

    mod = GuildOrderModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry([mod])
    cfg = {
        "guild": {
            "enabled": True,
            "order": True,
            "orderDailyLimit": 5,
            "orderShortage": "produce",
        },
        "island": {"factory": {"enabled": True, "demandPriority": ["guild"]}},
    }
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
    )
    state = {"screen": "hud"}

    def _ocr_resolver(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if roi_name == "guild_cities_title" and frame_id == "cities":
            return [OcrLine("联盟城市", 0.99)]
        if roi_name == "guild_demand_header" and frame_id == "rec_broken":
            return [OcrLine("物资需求", 0.99)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    screen_map = {
        "hud": lambda: ("hud", f_hud),
        "cities": lambda: ("cities", f_cities),
        "rec_broken": lambda: ("rec_broken", f_rec_broken),
    }

    def _next_frame() -> CapturedFrame:
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(frame_id=fid, frame_bgr=img.copy(), timestamp_s=harness.bundle.clock.now_ms() / 1000.0)

    harness.bundle.window.capture_frame = _next_frame  # type: ignore[method-assign]
    orig_click = harness.bundle.raw_input.click

    def _patched_click(x: float, y: float, label: str = "", **kwargs: Any) -> None:
        orig_click(x, y, label=label, **kwargs)
        if "guild:open_cities" in label:
            state["screen"] = "cities"
        elif "guild:open_recommended_city" in label:
            state["screen"] = "rec_broken"
        elif "guild:exit_alliance" in label or "guild:close_recruit" in label:
            state["screen"] = "hud"

    harness.bundle.raw_input.click = _patched_click  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(
        unit,
        harness.ctx,
        inject_facts={"island.factory:snapshot": {"stock": {}}},
        inject_stock={},
    )
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert "分数读取失败" in report.pipeline_report.outcome.error_reason


@pytest.mark.asyncio
async def test_guild_recruit_unknown_items_yield_conservatively_when_higher_priority_active() -> None:
    """存在更高优活跃需求行且募兵槽位含未收录模板物品时，保守礼让不误提交并进入 waiting_schedule。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_cities = _make_cities_frame(store, recommended_cell_index=0)
    f_rec_4 = _make_lavender_recruit_frame(store)

    mod = GuildOrderModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry([mod, IslandCargoModule()])
    cfg = {
        "guild": {
            "enabled": True,
            "order": True,
            "orderDailyLimit": 5,
            "orderShortage": "produce",
        },
        "island": {
            "cargo": True,
            "factory": {"enabled": True, "demandPriority": ["trade", "guild"]},
        },
    }
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
    )
    assert harness.ctx.demand_table is not None
    harness.ctx.demand_table.set_demands(
        "island.cargo:berth_1", {"木板": 4}, demand_source="trade"
    )
    state = {"screen": "hud", "submitted": 0}

    def _ocr_resolver(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if roi_name == "guild_cities_title" and frame_id == "cities":
            return [OcrLine("联盟城市", 0.99)]
        if roi_name == "guild_demand_header" and frame_id == "rec_4":
            return [OcrLine("物资需求", 0.99)]
        if roi_name == "guild_fraction_row" and frame_id == "rec_4":
            return [
                OcrLine("20/4", 0.99, bbox=(120, 16, 200, 52)),
                OcrLine("15/3", 0.99, bbox=(460, 16, 540, 52)),
            ]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    screen_map = {
        "hud": lambda: ("hud", f_hud),
        "cities": lambda: ("cities", f_cities),
        "rec_4": lambda: ("rec_4", f_rec_4),
    }

    def _next_frame() -> CapturedFrame:
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(frame_id=fid, frame_bgr=img.copy(), timestamp_s=harness.bundle.clock.now_ms() / 1000.0)

    harness.bundle.window.capture_frame = _next_frame  # type: ignore[method-assign]
    orig_click = harness.bundle.raw_input.click

    def _patched_click(x: float, y: float, label: str = "", **kwargs: Any) -> None:
        orig_click(x, y, label=label, **kwargs)
        if "guild:open_cities" in label:
            state["screen"] = "cities"
        elif "guild:open_recommended_city" in label:
            state["screen"] = "rec_4"
        elif "guild:submit_recruit" in label:
            state["submitted"] += 1
        elif "guild:exit_alliance" in label or "guild:close_recruit" in label:
            state["screen"] = "hud"

    harness.bundle.raw_input.click = _patched_click  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(
        unit,
        harness.ctx,
        inject_facts={"island.factory:snapshot": {"stock": {}}},
        inject_stock={},
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert state["submitted"] == 0


def test_guild_live_fixture_no_false_clothes_match_and_4_slot_fraction_alignment() -> None:
    """校验实机 4 槽募兵帧与城市列表帧的视觉几何与防「衣服」误匹配（无本机夹具时用合成淡紫帧兜底，0 skipped）。"""
    store = VisionTemplateStore()
    fixture_dir = _resolve_guild_live_fixture_dir()

    mod = GuildOrderModule()
    reg = ModuleRegistry([mod])
    cfg = {
        "guild": {"enabled": True, "order": True, "orderDailyLimit": 5, "orderShortage": "produce"},
        "island": {"factory": {"enabled": True, "demandPriority": ["guild"]}},
    }

    if fixture_dir is not None:
        cities_bgr = cv2.imread(str(fixture_dir / "02_alliance_cities.png"))
        rec_bgr = cv2.imread(str(fixture_dir / "03_recruit_panel.png"))
        assert cities_bgr is not None and rec_bgr is not None
    else:
        cities_bgr = _make_cities_frame(store, recommended_cell_index=0)
        rec_bgr = _make_lavender_recruit_frame(
            store,
            red_abs_boxes=((326, 1088, 380, 1122), (515, 1086, 569, 1122)),
        )

    harness = build_contract_offline_context(
        frames=[("cities", cities_bgr), ("rec", rec_bgr)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
    )
    # 使用实机 Apple Vision 录制转录的整行分数 OCR 结果
    harness.bundle.ocr.register(
        "rec",
        "guild_fraction_row",
        [
            OcrLine("237/32", 1.0, bbox=(40, 16, 146, 54)),
            OcrLine("3/4", 1.0, bbox=(256, 18, 310, 52)),
            OcrLine("3/7", 0.5, bbox=(445, 16, 499, 52)),
            OcrLine("46/15", 1.0, bbox=(619, 17, 707, 53)),
        ],
    )

    has_rec, card_pt, _ = _find_recommended_city(
        harness.ctx,
        CapturedFrame(frame_id="cities", frame_bgr=cities_bgr, timestamp_s=1.0),
    )
    assert has_rec is True
    assert card_pt == (185.0, 550.0)

    # 即使按旧 3 槽空隙坐标测试，TM_CCOEFF_NORMED 复核也绝不得把背景误判为「衣服」
    for sx in (256, 447, 634):
        assert (
            _identify_verified_guild_item(
                harness.bundle.ports,
                rec_bgr,
                (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64),
            )
            is None
        )

    slots = _read_guild_slots(
        harness.ctx,
        CapturedFrame(frame_id="rec", frame_bgr=rec_bgr, timestamp_s=2.0),
    )
    assert len(slots) == 4
    assert [(s.owned, s.need, s.sufficient, s.red_numerator) for s in slots] == [
        (237, 32, True, False),
        (3, 4, False, True),
        (3, 7, False, True),
        (46, 15, True, False),
    ]
    if fixture_dir is not None:
        # 实机 4 槽分别为「玉米（未入库）」「桌子」「躺椅」「吊床」：RGBA 图标库应零误判精准识别后三者
        assert [s.item_name for s in slots] == [None, "桌子", "躺椅", "吊床"]
    else:
        assert all(s.item_name is None for s in slots)
    assert GUILD_FRACTION_ROW_ROI == (70, 1070, 825, 1140)
