"""海兽培育室视觉解析、槽位分类、选单策略与实机夹具回放测试（#280）。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from backend.engine.modules.island._pet_breed_vision import (
    PET_CARD_ROW_ROI,
    PET_CLAIM_CARD_SAFE_PT,
    PET_DEFAULT_SPECIES_TABS,
    PET_SHORTCUT_BADGE_ROI,
    PET_SHORTCUT_PT,
    PET_SLOT_SPECS,
    PET_SPECIES_TABS_ROI,
    PET_START_BREED_SAFE_PT,
    PET_UNIVERSAL_CHECKBOX_PT,
    PET_UNIVERSAL_CHECKBOX_ROI,
    PetGeneStockSlot,
    _clamp_card_click_pt,
    _clamp_species_click_pt,
    choose_pet_breed_candidate,
    classify_pet_slot_visual,
    has_pet_shortcut_ready_badge,
    is_pet_congrats_modal,
    is_pet_universal_checkbox_checked,
    observe_pet_breed_panel,
    parse_pet_countdown_s,
    parse_pet_gene_label,
    parse_pet_gold,
    resolve_allowed_pet_qualities,
    resolve_rotated_pet_species,
)
from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES
from backend.vision.ports import CapturedFrame, OcrLine
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)


def _find_pet_fixture_dir() -> Path | None:
    for root in (REPO_ROOT / FIXTURE_RELATIVE_DIR, _git_common_dir_fixture_root()):
        if root is None:
            continue
        candidate = root / "pet_breed_live"
        if candidate.is_dir():
            return candidate
    return None


class _PreRecordedOcrVision:
    """用实机预录全图 `.ocr.json` 按 ROI 切片回放 `ocr_roi`（CI/本地零依赖实机）。"""

    def __init__(self, ocr_items: list[dict[str, Any]]) -> None:
        self._items = ocr_items

    def ocr_roi(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        frame_id: int = 0,
    ) -> list[OcrLine]:
        rx1, ry1, rx2, ry2 = roi
        out: list[OcrLine] = []
        for item in self._items:
            x1, y1, x2, y2 = item["bbox"]
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                out.append(
                    OcrLine(
                        text=str(item["text"]),
                        confidence=float(item.get("conf", 1.0)),
                        bbox=(int(x1 - rx1), int(y1 - ry1), int(x2 - x1), int(y2 - y1)),
                    )
                )
        return out


# ---------------------------------------------------------------------------
# 1. 安全点击坐标全黑名单守护
# ---------------------------------------------------------------------------


def test_pet_breed_all_safe_click_points_avoid_forbidden_zones() -> None:
    points: dict[str, tuple[float, float]] = {
        "PET_SHORTCUT_PT": PET_SHORTCUT_PT,
        "PET_CLAIM_CARD_SAFE_PT": PET_CLAIM_CARD_SAFE_PT,
        "PET_UNIVERSAL_CHECKBOX_PT": PET_UNIVERSAL_CHECKBOX_PT,
        "PET_START_BREED_SAFE_PT": PET_START_BREED_SAFE_PT,
        **{f"SPECIES_{k}": v for k, v in PET_DEFAULT_SPECIES_TABS.items()},
        **{f"SLOT_{s['index']}": tuple(s["center"]) for s in PET_SLOT_SPECS},
    }
    for name, (px, py) in points.items():
        for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
            assert not zone.contains(px, py), (
                f"{name} ({px}, {py}) hit forbidden zone {zone.name}"
            )


def test_dynamic_ocr_clamped_points_avoid_all_forbidden_zones() -> None:
    """回归：品种标签与品质卡极端 ROI 边界 OCR 坐标经夹紧后 0 命中全部付费硬黑名单。"""
    sx1, sy1, sx2, sy2 = PET_SPECIES_TABS_ROI
    for raw_x in (sx1, 660, 755, sx2):
        for raw_y in (sy1, 995, 1005, sy2):
            px, py = _clamp_species_click_pt(raw_x, raw_y)
            for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
                assert not zone.contains(px, py), (
                    f"clamped species ({raw_x},{raw_y})->({px},{py}) hit {zone.name}"
                )

    cx1, cy1, cx2, cy2 = PET_CARD_ROW_ROI
    for raw_x in (cx1, 450, 745, cx2):
        for raw_y in (cy1, 1215, 1230, cy2):
            px, py = _clamp_card_click_pt(raw_x, raw_y)
            for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
                assert not zone.contains(px, py), (
                    f"clamped card ({raw_x},{raw_y})->({px},{py}) hit {zone.name}"
                )


# ---------------------------------------------------------------------------
# 2. 纯解析与选单策略
# ---------------------------------------------------------------------------


def test_parse_pet_gold_countdown_and_gene_labels() -> None:
    assert parse_pet_gold("165.60万") == 1_656_000
    assert parse_pet_gold("25万") == 250_000
    assert parse_pet_gold("4000") == 4_000
    assert parse_pet_countdown_s("03:36:24") == 3 * 3600 + 36 * 60 + 24
    assert parse_pet_countdown_s("36:00:00") == 36 * 3600

    assert parse_pet_gene_label("稀有海豚基因") == ("声波海豚", "BLUE")
    assert parse_pet_gene_label("史诗章鱼基因") == ("机械章鱼", "PURPLE")
    assert parse_pet_gene_label("传说鲨鱼基因") == ("铁炮鲨鱼", "ORANGE")
    assert parse_pet_gene_label("超凡鳌蟹基因") == ("装甲鳌蟹", "RED")

    assert resolve_allowed_pet_qualities("") == ()
    assert resolve_allowed_pet_qualities("稀有") == ("BLUE",)
    assert resolve_allowed_pet_qualities("史诗") == ("BLUE", "PURPLE")
    assert resolve_allowed_pet_qualities("传说") == ("BLUE", "PURPLE", "ORANGE")
    assert resolve_allowed_pet_qualities("超凡") == ("BLUE", "PURPLE", "ORANGE", "RED")

    assert resolve_rotated_pet_species(["声波海豚", "机械章鱼", "铁炮鲨鱼"], "声波海豚") == (
        "机械章鱼",
        "铁炮鲨鱼",
        "声波海豚",
    )


def test_choose_pet_breed_candidate_quality_order_rotation_universal_and_daily_only() -> None:
    slots: dict[tuple[str, str], PetGeneStockSlot] = {
        ("声波海豚", "BLUE"): PetGeneStockSlot(
            species="声波海豚",
            quality_code="BLUE",
            material_stock=120,
            material_need=80,
            universal_stock=500,
            gold_cost=4_000,
        ),
        ("机械章鱼", "BLUE"): PetGeneStockSlot(
            species="机械章鱼",
            quality_code="BLUE",
            material_stock=40,
            material_need=80,
            universal_stock=500,
            gold_cost=4_000,
        ),
        ("机械章鱼", "PURPLE"): PetGeneStockSlot(
            species="机械章鱼",
            quality_code="PURPLE",
            material_stock=450,
            material_need=400,
            universal_stock=500,
            gold_cost=20_000,
        ),
    }

    # 1. 不选品种或不选品质 -> None
    assert (
        choose_pet_breed_candidate(
            slots,
            configured_species=[],
            breed_min_quality="史诗",
            allow_universal=False,
            current_gold=100_000,
        )
        is None
    )
    assert (
        choose_pet_breed_candidate(
            slots,
            configured_species=["声波海豚"],
            breed_min_quality="",
            allow_universal=False,
            current_gold=100_000,
        )
        is None
    )

    # 2. 上次培育声波海豚，轮换先看机械章鱼（蓝不足且禁万能 -> 落到声波海豚蓝，依然低品质优先）
    cand = choose_pet_breed_candidate(
        slots,
        configured_species=["声波海豚", "机械章鱼"],
        breed_min_quality="史诗",
        allow_universal=False,
        current_gold=100_000,
        last_bred_species="声波海豚",
    )
    assert cand is not None
    assert (cand.species, cand.quality_code, cand.needs_universal) == ("声波海豚", "BLUE", False)

    # 3. 开启万能图纸 -> 轮换到机械章鱼蓝档用万能图纸补足
    cand_u = choose_pet_breed_candidate(
        slots,
        configured_species=["声波海豚", "机械章鱼"],
        breed_min_quality="史诗",
        allow_universal=True,
        current_gold=100_000,
        last_bred_species="声波海豚",
    )
    assert cand_u is not None
    assert (cand_u.species, cand_u.quality_code, cand_u.needs_universal) == (
        "机械章鱼",
        "BLUE",
        True,
    )

    # 4. 仅选机械章鱼、禁万能：普通模式可升到紫档；daily_only 模式坚持最低蓝档不升档
    cand_normal = choose_pet_breed_candidate(
        slots,
        configured_species=["机械章鱼"],
        breed_min_quality="史诗",
        allow_universal=False,
        current_gold=100_000,
        daily_only=False,
    )
    assert cand_normal is not None
    assert (cand_normal.species, cand_normal.quality_code) == ("机械章鱼", "PURPLE")

    cand_daily = choose_pet_breed_candidate(
        slots,
        configured_species=["机械章鱼"],
        breed_min_quality="史诗",
        allow_universal=False,
        current_gold=100_000,
        daily_only=True,
    )
    assert cand_daily is None

    # 5. 金币不足 -> None
    assert (
        choose_pet_breed_candidate(
            slots,
            configured_species=["声波海豚"],
            breed_min_quality="史诗",
            allow_universal=False,
            current_gold=3_999,
        )
        is None
    )


def test_synthetic_green_badges_and_slot_classification() -> None:
    frame = np.zeros((1674, 894, 3), dtype=np.uint8)
    assert not has_pet_shortcut_ready_badge(frame)
    assert not is_pet_universal_checkbox_checked(frame)

    x1, y1, x2, y2 = PET_SHORTCUT_BADGE_ROI
    frame[y1 + 5 : y2 - 5, x1 + 5 : x2 - 5] = (40, 220, 40)
    assert has_pet_shortcut_ready_badge(frame)

    cx1, cy1, cx2, cy2 = PET_UNIVERSAL_CHECKBOX_ROI
    frame[cy1 + 5 : cy2 - 5, cx1 + 5 : cx2 - 5] = (40, 220, 40)
    assert is_pet_universal_checkbox_checked(frame)

    # 槽位三分类合成帧
    slot_roi = PET_SLOT_SPECS[0]["icon_roi"]
    assert classify_pet_slot_visual(frame, slot_roi, timer_s=120) == "breeding"
    assert classify_pet_slot_visual(frame, slot_roi, timer_s=None) == "locked"

    sx1, sy1, sx2, sy2 = slot_roi
    frame[sy1 + 25 : sy2 - 25, sx1 + 45 : sx2 - 45] = (250, 250, 250)
    assert classify_pet_slot_visual(frame, slot_roi, timer_s=None) == "empty"


# ---------------------------------------------------------------------------
# 3. 实机夹具回放（存在 pet_breed_live 时自动全量验证）
# ---------------------------------------------------------------------------


def test_live_fixtures_pet_breed_replay() -> None:
    fixture_dir = _find_pet_fixture_dir()
    if fixture_dir is None:
        return

    def _load(stem: str) -> tuple[CapturedFrame, Any]:
        bgr = cv2.imread(str(fixture_dir / f"{stem}.png"))
        assert bgr is not None, f"missing fixture {stem}.png"
        ocr_items = json.loads((fixture_dir / f"{stem}.ocr.json").read_text(encoding="utf-8"))
        frame = CapturedFrame(frame_bgr=bgr, timestamp_s=1.0, frame_id=stem)
        ctx = SimpleNamespace(
            ports=SimpleNamespace(vision=_PreRecordedOcrVision(ocr_items)),
            safety=None,
        )
        return frame, ctx

    # 01_hud: 有绿勾角标
    f1, _ = _load("01_hud")
    assert has_pet_shortcut_ready_badge(f1.frame_bgr)

    # 12_hud_while_breeding: 培育中无绿勾
    f12, _ = _load("12_hud_while_breeding")
    assert not has_pet_shortcut_ready_badge(f12.frame_bgr)

    # 02_after_shortcut: 培育室面板、有「可领取」、2 空槽 + 1 锁槽、未勾选快速兑换
    f2, ctx2 = _load("02_after_shortcut")
    obs2 = observe_pet_breed_panel(ctx2, f2)
    assert obs2.is_pet_breed_panel
    assert obs2.has_claimable
    assert obs2.view_mode == "empty_slot"
    assert obs2.breed_level == 16
    assert obs2.gold == 1_656_000
    assert [s.state for s in obs2.slots] == ["empty", "empty", "locked"]
    assert obs2.active_species == "机械章鱼"
    assert obs2.active_quality == "BLUE"
    assert obs2.dedicated_stock == 1318
    assert obs2.universal_stock == 1225
    assert not obs2.universal_checked

    # 03_after_claim_click: 领取结算弹窗
    ocr3 = json.loads((fixture_dir / "03_after_claim_click.ocr.json").read_text(encoding="utf-8"))
    lines3 = [OcrLine(text=i["text"], confidence=1.0, bbox=(0, 0, 10, 10)) for i in ocr3]
    assert is_pet_congrats_modal(lines3)

    # 04_after_claim_dismiss: 「可领取」消失
    f4, ctx4 = _load("04_after_claim_dismiss")
    obs4 = observe_pet_breed_panel(ctx4, f4)
    assert obs4.is_pet_breed_panel
    assert not obs4.has_claimable

    # 08_universal_checked: 勾选快速兑换
    f8, ctx8 = _load("08_universal_checked")
    obs8 = observe_pet_breed_panel(ctx8, f8)
    assert obs8.universal_checked
    assert obs8.active_species == "声波海豚"
    assert obs8.active_quality == "PURPLE"

    # 10_breeding_slot1: 槽1培育中(03:36:24) + 槽2空 + 槽3锁，主面板进入喂养视图
    f10, ctx10 = _load("10_breeding_slot1")
    obs10 = observe_pet_breed_panel(ctx10, f10)
    assert obs10.is_pet_breed_panel
    assert obs10.view_mode == "breeding_slot"
    assert [s.state for s in obs10.slots] == ["breeding", "empty", "locked"]
    assert obs10.slots[0].remaining_s == 3 * 3600 + 36 * 60 + 24
    assert obs10.shortest_breeding_remaining_s == 3 * 3600 + 36 * 60 + 24

    # 11_breeding_slot2_empty: 选中空槽2，依然能同时观测到槽1的精确倒计时
    f11, ctx11 = _load("11_breeding_slot2_empty")
    obs11 = observe_pet_breed_panel(ctx11, f11)
    assert obs11.is_pet_breed_panel
    assert obs11.view_mode == "empty_slot"
    assert [s.state for s in obs11.slots] == ["breeding", "empty", "locked"]
    assert obs11.slots[0].remaining_s == 3 * 3600 + 36 * 60 + 23
