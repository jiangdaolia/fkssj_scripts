"""装备打造与海兽培育共享视觉原语、轮换评分与矩阵卡面构建器单测（Spec #356 / #370）。

测试接缝（Seam）：
- `backend.engine.shared.matrix_panel` 公开接口：
  1. 亮绿像素计数与复选框/快捷角标判定（`count_bright_green_pixels` / `is_green_roi_active`）；
  2. 通用金币/倒计时/库存分数/ROI 中心与品质卡坐标解析（`parse_cn_gold` / `parse_hms_countdown_s` /
     `parse_stock_fraction` / `roi_line_center` / `resolve_quality_card_center`）；
  3. 轮换池、品质排序、矩阵候选评分选择、库存扣减与万能图纸同步（`rotate_after_last` /
     `order_quality_codes` / `select_matrix_candidate` / `compute_deducted_stock`）；
  4. 基于 `CardBuilder` 的材料矩阵行与周活动门控统计/KV 组合原语（`build_material_matrix_rows` /
     `build_weekly_gating_score_stat` / `build_weekly_gating_kv_items` / `restore_cached_matrix_slots` /
     `append_matrix_card_tables`）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.matrix_panel import (
    MatrixCandidateSelection,
    QualityTierSpec,
    append_matrix_card_tables,
    build_material_matrix_rows,
    build_weekly_gating_kv_items,
    build_weekly_gating_score_stat,
    compute_deducted_stock,
    count_bright_green_pixels,
    is_green_roi_active,
    order_quality_codes,
    parse_cn_gold,
    parse_hms_countdown_s,
    parse_stock_fraction,
    resolve_quality_card_center,
    restore_cached_matrix_slots,
    roi_line_center,
    rotate_after_last,
    select_matrix_candidate,
)
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    WeeklyScoreRecord,
    WeeklyTimeRange,
)
from backend.vision.ports import OcrLine


def _make_frame_with_green_box(
    *,
    h: int = 200,
    w: int = 200,
    box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    if box is not None:
        x1, y1, x2, y2 = box
        # BGR 亮绿 (0, 220, 0) -> HSV 约 (60, 255, 220)，落入 H∈[35,85], S>=100, V>=100
        frame[y1:y2, x1:x2] = (0, 220, 0)
    return frame


def test_green_pixel_counter_and_roi_active_boundaries() -> None:
    """绿像素统计与阈值开关边界（空帧、越界裁剪、刚好达标与未达标）。"""
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert count_bright_green_pixels(empty, (0, 0, 20, 20)) == 0
    assert is_green_roi_active(empty, (0, 0, 20, 20), min_green_px=1) is False

    # 10x12 亮绿区域 = 120 像素
    frame = _make_frame_with_green_box(box=(20, 30, 30, 42))
    assert count_bright_green_pixels(frame, (15, 25, 40, 50)) == 120
    assert is_green_roi_active(frame, (15, 25, 40, 50), min_green_px=120) is True
    assert is_green_roi_active(frame, (15, 25, 40, 50), min_green_px=121) is False

    # 反向或无效 ROI 返回 0
    assert count_bright_green_pixels(frame, (40, 25, 15, 50)) == 0


def test_cn_gold_countdown_fraction_and_card_center_parsers() -> None:
    """中文金币、倒计时、库存分数、ROI 中心与品质卡坐标解析。"""
    assert parse_cn_gold("166.60万") == 1_666_000
    assert parse_cn_gold("2,000") == 2_000
    assert parse_cn_gold("1.5亿") == 150_000_000
    assert parse_cn_gold("   ") is None
    assert parse_cn_gold("无数字") is None

    assert parse_hms_countdown_s("0:30:00") == 1_800
    assert parse_hms_countdown_s("01：02：03") == 3_723
    assert parse_hms_countdown_s("00:00:00") is None
    assert parse_hms_countdown_s("") is None

    assert parse_stock_fraction("618/40") == (618, 40)
    assert parse_stock_fraction("/160") == (None, 160)
    assert parse_stock_fraction(" 71 ／ 400 ") == (71, 400)
    assert parse_stock_fraction("无效") is None

    line = OcrLine("618/40", 0.99, (120.0, 16.0, 208.0, 43.0))
    assert roi_line_center(line, (140, 990, 780, 1055)) == (304.0, 1019.5)

    s1 = {"BLUE": (306.0, 978.0), "PURPLE": (470.0, 978.0)}
    s2 = {"BLUE": (225.0, 978.0), "RED": (669.0, 978.0)}
    assert (
        resolve_quality_card_center(
            "PURPLE",
            {"PURPLE": (10, 160, (480.0, 978.0))},
            default_centers_s1=s1,
            default_centers_s2=s2,
        )
        == (480.0, 978.0)
    )
    assert (
        resolve_quality_card_center(
            "BLUE",
            {"RED": (0, 800, (669.0, 978.0))},
            default_centers_s1=s1,
            default_centers_s2=s2,
        )
        == (225.0, 978.0)
    )
    assert (
        resolve_quality_card_center(
            "ORANGE",
            {},
            default_centers_s1=s1,
            default_centers_s2=s2,
            fallback_key="BLUE",
        )
        == (306.0, 978.0)
    )


@dataclass(frozen=True)
class _DemoSlot:
    material_name: str
    material_stock: int | None
    material_need: int
    universal_stock: int | None
    gold_cost: int
    duration_text: str
    unlocked: bool = True
    unlock_text: str = ""


_DEMO_SPECS: tuple[QualityTierSpec, ...] = (
    QualityTierSpec("BLUE", "稀有", "blue", 40, 2_000, "0:30:00", 1_800),
    QualityTierSpec("PURPLE", "史诗", "purple", 160, 10_000, "2:00:00", 7_200),
    QualityTierSpec("ORANGE", "传说", "orange", 400, 100_000, "6:00:00", 21_600),
)
_DEMO_BY_CODE = {s.code: s for s in _DEMO_SPECS}


def test_rotation_quality_ordering_and_matrix_candidate_selector() -> None:
    """类别轮换、品质正逆序、主轴切换（类别优先 vs 品质优先）、金币与万能图纸补齐策略。"""
    assert rotate_after_last(("枪械", "防具", "兵刃"), "枪械") == ("防具", "兵刃", "枪械")
    assert rotate_after_last(("枪械", "防具", "兵刃"), None) == ("枪械", "防具", "兵刃")
    assert rotate_after_last(("枪械",), "枪械") == ("枪械",)
    assert rotate_after_last((), "枪械") == ()

    assert order_quality_codes(("BLUE", "PURPLE", "ORANGE"), quality_order="asc") == (
        "BLUE",
        "PURPLE",
        "ORANGE",
    )
    assert order_quality_codes(("BLUE", "PURPLE", "ORANGE"), quality_order="desc") == (
        "ORANGE",
        "PURPLE",
        "BLUE",
    )

    slots: dict[tuple[str, str], _DemoSlot] = {
        ("防具", "BLUE"): _DemoSlot("稀有防具材料", 50, 40, 100, 2_000, "0:30:00"),
        ("兵刃", "PURPLE"): _DemoSlot("史诗兵刃材料", 120, 160, 50, 10_000, "2:00:00"),
        ("枪械", "ORANGE"): _DemoSlot("传说枪械材料", 400, 400, 0, 100_000, "6:00:00"),
    }

    # 1. 类别优先 + asc：先选防具蓝档（专属直出）
    c_cat = select_matrix_candidate(
        slots,
        categories=("防具", "兵刃", "枪械"),
        qualities=("BLUE", "PURPLE", "ORANGE"),
        allow_universal=True,
        current_gold=500_000,
        quality_specs_by_code=_DEMO_BY_CODE,
        primary_axis="category",
    )
    assert c_cat == MatrixCandidateSelection(
        category="防具",
        quality_code="BLUE",
        needs_universal=False,
        material_stock=50,
        material_need=40,
        universal_stock=100,
        gold_cost=2_000,
        duration_text="0:30:00",
    )

    # 2. 品质优先 + desc：先选枪械橙档；若金币不足 100_000 则降级选兵刃紫档（需万能补齐）
    c_desc_rich = select_matrix_candidate(
        slots,
        categories=("防具", "兵刃", "枪械"),
        qualities=("ORANGE", "PURPLE", "BLUE"),
        allow_universal=True,
        current_gold=200_000,
        quality_specs_by_code=_DEMO_BY_CODE,
        primary_axis="quality",
    )
    assert c_desc_rich is not None
    assert (c_desc_rich.category, c_desc_rich.quality_code, c_desc_rich.needs_universal) == (
        "枪械",
        "ORANGE",
        False,
    )

    c_desc_mid = select_matrix_candidate(
        slots,
        categories=("防具", "兵刃", "枪械"),
        qualities=("ORANGE", "PURPLE", "BLUE"),
        allow_universal=True,
        current_gold=50_000,
        quality_specs_by_code=_DEMO_BY_CODE,
        primary_axis="quality",
    )
    assert c_desc_mid is not None
    assert (c_desc_mid.category, c_desc_mid.quality_code, c_desc_mid.needs_universal) == (
        "兵刃",
        "PURPLE",
        True,
    )

    # 3. 关闭万能图纸后，兵刃紫档被跳过，选中防具蓝档
    c_no_univ = select_matrix_candidate(
        slots,
        categories=("防具", "兵刃", "枪械"),
        qualities=("ORANGE", "PURPLE", "BLUE"),
        allow_universal=False,
        current_gold=50_000,
        quality_specs_by_code=_DEMO_BY_CODE,
        primary_axis="quality",
    )
    assert c_no_univ is not None
    assert (c_no_univ.category, c_no_univ.quality_code, c_no_univ.needs_universal) == (
        "防具",
        "BLUE",
        False,
    )

    # 4. 库存扣减（专属直扣 vs 万能补差）
    assert compute_deducted_stock(
        material_stock=120, material_need=40, universal_stock=50, used_universal=False
    ) == (80, 50)
    assert compute_deducted_stock(
        material_stock=120, material_need=160, universal_stock=50, used_universal=True
    ) == (0, 10)


def test_matrix_card_rows_weekly_stats_restore_and_card_builder_composition() -> None:
    """材料矩阵行生成、周活动门控头标/KV、缓存槽位恢复与 CardBuilder 表格组合。"""
    slots: dict[tuple[str, str], _DemoSlot] = {
        ("枪械", "BLUE"): _DemoSlot("稀有枪械材料", 60, 40, 12, 2_000, "0:30:00"),
    }
    rows = build_material_matrix_rows(
        categories=("枪械",),
        quality_specs=_DEMO_SPECS,
        slots=slots,
        gold=10_000,
        default_name_fn=lambda cat, q: f"{_DEMO_BY_CODE[q].label}{cat}材料",
        is_selected_fn=lambda cat, q: cat == "枪械" and q == "BLUE",
        skip_missing_qualities=frozenset({"ORANGE"}),
    )
    assert len(rows) == 2
    assert rows[0] == {
        "type": "枪械",
        "quality": "稀有",
        "color": "blue",
        "materials": "稀有枪械材料 60/40、金币 10000/2000",
        "time": "0:30:00",
        "universal": 12,
        "materialStock": 60,
        "materialNeed": 40,
        "selected": True,
        "unlocked": True,
        "unlockText": "",
    }
    assert rows[1]["materials"] == "史诗枪械材料 --/160、金币 10000/10000"
    assert rows[1]["selected"] is False

    decision = WeeklyGatingDecision(
        sub_key="equipment",
        day_key="2026-12-18",
        gating_active=True,
        suppressed=False,
        phase="active",
        reason="in_window",
        summary="周五窗口放行中",
        stop_condition="score",
        target_score=2000,
        score_record=WeeklyScoreRecord(
            sub_key="equipment",
            day_key="2026-12-18",
            estimated_score=800,
            verified_score=1200,
        ),
        effective_score=1200,
        score_source="panel_truth",
        score_reached=False,
        quality_order_override="desc",
        time_range=WeeklyTimeRange(),
        window_start_ms=None,
        window_end_ms=None,
        next_window_start_ms=None,
        wake_at_ms=None,
    )
    stat = build_weekly_gating_score_stat(decision)
    assert stat == {"label": "周活动面板积分", "value": "1200/2000", "color": "blue"}
    kvs = build_weekly_gating_kv_items(decision)
    assert [item["label"] for item in kvs] == ["活动日门控", "周活动积分"]
    assert kvs[0]["value"] == "周五窗口放行中"

    # 缓存恢复
    runtime_state: dict[str, Any] = {
        "demoSnap": {
            "gold": 999,
            "items": [{"cat": "枪械", "q": "BLUE", "stock": 42}, "bad"],
        }
    }
    restored, meta = restore_cached_matrix_slots(
        runtime_state,
        snapshot_key="demoSnap",
        slots_field="items",
        parse_slot=lambda item: (
            ((str(item["cat"]), str(item["q"])), int(item["stock"]))
            if "cat" in item
            else None
        ),
    )
    assert restored == {("枪械", "BLUE"): 42}
    assert meta["gold"] == 999

    # CardBuilder 表格组合
    builder = CardBuilder("测试矩阵", module_id="island.demo", updated_at=1000)
    append_matrix_card_tables(
        builder,
        matrix_rows=rows,
        recent_ops=[{"time": "10:00:00", "title": "测试"}],
        matrix_table_meta={
            "label": "锻造材料",
            "kind": "material-matrix",
            "columns": [{"key": "type", "label": "类型"}],
        },
        recent_ops_meta={"label": "最近操作"},
    )
    card = builder.build()
    assert len(card.tables) == 2
    assert card.tables[0]["label"] == "锻造材料"
    assert len(card.tables[0]["rows"]) == 2
    assert card.tables[1]["label"] == "最近操作"
    assert len(card.tables[1]["rows"]) == 1


def test_shared_read_weekly_aligned_due_ms_and_sync_universal_for_quality() -> None:
    """`matrix_panel` 统一收口的周对齐唤醒读取与同品质万能图纸同步原语。"""
    from backend.engine.shared.matrix_panel import (
        read_weekly_aligned_due_ms,
        sync_universal_for_quality,
    )

    # 1. 优先读 moduleCooldowns，其次回退快照镜像，非法/<=0/bool 返回 None
    rt_cd = {
        "moduleCooldowns": {"island.equip": {"weekly_aligned": 1_765_000_000_000}},
        "equipSnap": {"weeklyGatingAlignedDueAt": 1_764_000_000_000},
    }
    assert (
        read_weekly_aligned_due_ms(
            rt_cd,
            "island.equip",
            cooldown_key="weekly_aligned",
            snapshot_key="equipSnap",
        )
        == 1_765_000_000_000
    )
    rt_snap_only = {"equipSnap": {"weeklyGatingAlignedDueAt": 1_764_000_000_000}}
    assert (
        read_weekly_aligned_due_ms(
            rt_snap_only,
            "island.equip",
            cooldown_key="weekly_aligned",
            snapshot_key="equipSnap",
        )
        == 1_764_000_000_000
    )
    assert (
        read_weekly_aligned_due_ms(
            {"equipSnap": {"weeklyGatingAlignedDueAt": True}},
            "island.equip",
            cooldown_key="weekly_aligned",
            snapshot_key="equipSnap",
        )
        is None
    )

    # 2. 同品质万能图纸跨类别同步补齐（仅补 None 槽位，不覆盖已有实测值，且不影响其他品质）
    slots: dict[tuple[str, str], _DemoSlot] = {
        ("枪械", "BLUE"): _DemoSlot("稀有枪械", 10, 40, 18, 2_000, "0:30:00"),
        ("防具", "BLUE"): _DemoSlot("稀有防具", 20, 40, None, 2_000, "0:30:00"),
        ("防具", "PURPLE"): _DemoSlot("史诗防具", 20, 160, None, 10_000, "1:00:00"),
    }
    sync_universal_for_quality(slots, quality_code="BLUE", universal_stock=25)
    assert slots[("枪械", "BLUE")].universal_stock == 18
    assert slots[("防具", "BLUE")].universal_stock == 25
    assert slots[("防具", "PURPLE")].universal_stock is None
