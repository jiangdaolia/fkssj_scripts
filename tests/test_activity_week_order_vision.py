"""不差钱商人（`activity.weekOrder`）强上下文证明、种子模板与视觉解析层测试（#313）。"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.modules.activity._week_order_vision import (
    WEEK_ORDER_GRAND_PRIZE_BADGE_ROI,
    WEEK_ORDER_GRAND_PRIZE_PT,
    WEEK_ORDER_GRAND_PRIZE_ROI,
    WEEK_ORDER_HINT_ROI,
    WEEK_ORDER_PROGRESS_NUM_ROI,
    WEEK_ORDER_PROGRESS_ROI,
    WEEK_ORDER_REMAINING_ROI,
    WEEK_ORDER_SKIP_ANIM_PT,
    WEEK_ORDER_SKIP_ANIM_ROI,
    WEEK_ORDER_SLOT_COUNT_ROIS,
    WEEK_ORDER_SUBMIT_BADGE_ROI,
    WEEK_ORDER_SUBMIT_BTN_BBOX,
    WEEK_ORDER_SUBMIT_BTN_PT,
    WEEK_ORDER_TITLE_ROI,
    has_submit_red_badge,
    inspect_week_order_slots,
    is_grand_prize_claimable,
    is_grand_prize_claimed,
    is_skip_animation_checked,
    observe_week_order_panel,
    parse_week_order_progress,
    parse_week_order_remaining_seconds,
)
from backend.engine.shared.modals import (
    CONGRATS_DISMISS_PT,
    is_congrats_modal,
    is_shortage_modal_open,
    read_shortage_modal_deficits,
)
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    STRONG_CONTEXT_KINDS,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.right_col_entry import (
    WEEK_ORDER_ENTRY_SPEC,
    load_right_col_entry_template,
)
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)


def _find_week_order_fixture_dir() -> Path | None:
    for root in (REPO_ROOT / FIXTURE_RELATIVE_DIR, _git_common_dir_fixture_root()):
        if root is None:
            continue
        candidate = root / "week_order_live"
        if candidate.is_dir():
            return candidate
    return None


def _make_blank_frame(color: tuple[int, int, int] = (80, 50, 30)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)


def _make_synthetic_panel_frame(
    *,
    slot_states: tuple[str, ...] = ("green", "green", "green", "white", "green"),
    submit_badge: bool = False,
    skip_checked: bool = True,
    grand_prize_claimed: bool = False,
    grand_prize_red_badge: bool = False,
) -> np.ndarray:
    """合成 894×1674 基准不差钱商人面板帧（纯 BGR 像素，无外部依赖）。"""
    frame = _make_blank_frame((140, 75, 40))

    # 绘制下方订单槽位数字条：green / white / empty
    for idx, state in enumerate(slot_states):
        if idx >= len(WEEK_ORDER_SLOT_COUNT_ROIS):
            break
        x1, y1, x2, y2 = WEEK_ORDER_SLOT_COUNT_ROIS[idx]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        if state == "green":
            # 亮绿色数字（HSV H≈60, S≈230, V≈235 -> BGR (30, 235, 30)）
            cv2.rectangle(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (30, 235, 30), -1)
        elif state == "white":
            # 纯白色数字（HSV S=0, V=250 -> BGR (250, 250, 250)）
            cv2.rectangle(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (250, 250, 250), -1)

    if submit_badge:
        bx1, by1, bx2, by2 = WEEK_ORDER_SUBMIT_BADGE_ROI
        cv2.circle(
            frame,
            ((bx1 + bx2) // 2, (by1 + by2) // 2),
            16,
            (30, 30, 235),
            -1,
        )

    if skip_checked:
        sx1, sy1, sx2, sy2 = WEEK_ORDER_SKIP_ANIM_ROI
        cv2.circle(
            frame,
            ((sx1 + sx2) // 2, (sy1 + sy2) // 2),
            14,
            (40, 225, 95),
            -1,
        )

    if grand_prize_claimed:
        gx1, gy1, gx2, gy2 = WEEK_ORDER_GRAND_PRIZE_ROI
        cv2.rectangle(
            frame,
            (gx1 + 40, gy1 + 40),
            (gx2 - 40, gy2 - 40),
            (35, 225, 80),
            -1,
        )

    if grand_prize_red_badge:
        rx1, ry1, rx2, ry2 = WEEK_ORDER_GRAND_PRIZE_BADGE_ROI
        cv2.circle(
            frame,
            ((rx1 + rx2) // 2, (ry1 + ry2) // 2),
            14,
            (25, 25, 235),
            -1,
        )

    return frame


class _StubOcrVision:
    def __init__(self, roi_map: dict[str, list[OcrLine]]) -> None:
        self._roi_map = roi_map

    def ocr_roi(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        frame_id: str | int = "",
    ) -> list[OcrLine]:
        _ = (frame_bgr, roi, frame_id)
        return list(self._roi_map.get(roi_name, ()))


# ---------------------------------------------------------------------------
# 1. 安全点击点零黑名单守护（含 8px 半径缓冲）
# ---------------------------------------------------------------------------


def test_week_order_all_safe_click_points_avoid_forbidden_zones() -> None:
    """所有安全点击点在中心与 8px 半径内必须 0 命中全部 DEFAULT_FORBIDDEN_CLICK_ZONES。"""
    bx1, by1, bx2, by2 = WEEK_ORDER_SUBMIT_BTN_BBOX
    sx, sy = WEEK_ORDER_SUBMIT_BTN_PT
    assert bx1 <= sx <= bx2 and by1 <= sy <= by2
    assert sx > 480.0  # 严格位于 factory_auto_produce_vip (x2=480) 右侧

    points: dict[str, tuple[float, float]] = {
        "WEEK_ORDER_SUBMIT_BTN_PT": WEEK_ORDER_SUBMIT_BTN_PT,
        "WEEK_ORDER_SKIP_ANIM_PT": WEEK_ORDER_SKIP_ANIM_PT,
        "WEEK_ORDER_GRAND_PRIZE_PT": WEEK_ORDER_GRAND_PRIZE_PT,
        "RED_BACK_PT": RED_BACK_PT,
        "CONGRATS_DISMISS_PT": CONGRATS_DISMISS_PT,
    }
    radius = 8.0
    sample_offsets = [(0.0, 0.0)] + [
        (radius * math.cos(angle), radius * math.sin(angle))
        for angle in (i * math.pi / 8.0 for i in range(16))
    ]
    for name, (px, py) in points.items():
        for dx, dy in sample_offsets:
            tx, ty = px + dx, py + dy
            for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
                assert not zone.contains(tx, ty), (
                    f"{name} ({tx:.1f}, {ty:.1f}) within {radius}px hit {zone.name}"
                )


def test_week_order_context_kind_and_seed_template_loaded() -> None:
    assert "activity_week_order_entry" in STRONG_CONTEXT_KINDS
    loaded = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
    assert loaded is not None
    tpl, edges, fg_mask = loaded
    assert tpl.ndim == 3 and tpl.shape[0] >= 50 and tpl.shape[1] >= 60
    assert edges.shape == tpl.shape[:2]
    assert fg_mask.shape == tpl.shape[:2]
    fg_ratio = float(np.mean(fg_mask > 0))
    assert 0.25 <= fg_ratio <= 0.85


# ---------------------------------------------------------------------------
# 2. 纯文本与图像解析测试（合成帧，CI 0 skipped）
# ---------------------------------------------------------------------------


def test_parse_week_order_progress_and_remaining_seconds() -> None:
    assert parse_week_order_progress("完成全部订单领大奖12/32") == (12, 32)
    assert parse_week_order_progress("完成全部订单领大奖 13 / 32") == (13, 32)
    assert parse_week_order_progress("0/32") == (0, 32)
    assert parse_week_order_progress("32/32") == (32, 32)
    assert parse_week_order_progress("33/32") is None
    assert parse_week_order_progress("12/0") is None
    assert parse_week_order_progress("完成全部订单领大奖13月2") is None
    assert parse_week_order_progress("") is None

    assert parse_week_order_remaining_seconds("5天") == 5 * 86400
    assert parse_week_order_remaining_seconds("1O5天") == 5 * 86400
    assert parse_week_order_remaining_seconds("L 5天") == 5 * 86400
    assert parse_week_order_remaining_seconds("3天10小时") == 3 * 86400 + 10 * 3600
    assert parse_week_order_remaining_seconds("10小时43分") == 10 * 3600 + 43 * 60
    assert parse_week_order_remaining_seconds("10小時43分") == 10 * 3600 + 43 * 60
    assert parse_week_order_remaining_seconds("2时30分15秒") == 2 * 3600 + 30 * 60 + 15
    assert parse_week_order_remaining_seconds("45分") == 45 * 60
    assert parse_week_order_remaining_seconds("30秒") == 30
    assert parse_week_order_remaining_seconds("02:15:30") == 2 * 3600 + 15 * 60 + 30
    assert parse_week_order_remaining_seconds("15:30") == 15 * 60 + 30
    assert parse_week_order_remaining_seconds("00:00:00") == 0
    assert parse_week_order_remaining_seconds("已结束") is None
    assert parse_week_order_remaining_seconds("") is None


def test_synthetic_slot_states_badges_skip_anim_and_grand_prize() -> None:
    # 缺料帧（Slot 3 白色，无红 !，跳过动画已勾）
    f_missing = _make_synthetic_panel_frame(
        slot_states=("green", "green", "green", "white", "green"),
        submit_badge=False,
        skip_checked=True,
    )
    slots = inspect_week_order_slots(f_missing)
    assert len(slots) == 5
    assert [s.is_sufficient for s in slots] == [True, True, True, False, True]
    assert [s.is_missing for s in slots] == [False, False, False, True, False]
    assert has_submit_red_badge(f_missing) is False
    assert is_skip_animation_checked(f_missing) is True
    assert is_grand_prize_claimed(f_missing) is False
    assert is_grand_prize_claimable(f_missing, orders_done=12, orders_total=32) is False

    # 全绿可交帧（红 ! 亮起，跳过动画未勾）
    f_ready = _make_synthetic_panel_frame(
        slot_states=("green", "green", "green", "green", "green"),
        submit_badge=True,
        skip_checked=False,
    )
    slots_ready = inspect_week_order_slots(f_ready)
    assert len(slots_ready) == 5
    assert all(s.is_sufficient and not s.is_missing for s in slots_ready)
    assert has_submit_red_badge(f_ready) is True
    assert is_skip_animation_checked(f_ready) is False

    # 仅 3 个槽位有数字时按有效数字像素自动过滤空槽
    f_three = _make_synthetic_panel_frame(
        slot_states=("empty", "green", "white", "green", "empty"),
    )
    active_slots = inspect_week_order_slots(f_three)
    assert [s.index for s in active_slots] == [1, 2, 3]
    assert [s.is_sufficient for s in active_slots] == [True, False, True]
    all_slots = inspect_week_order_slots(f_three, include_empty=True)
    assert len(all_slots) == 5
    assert [s.is_active for s in all_slots] == [False, True, True, True, False]

    # 中心大奖可领 / 已领判定
    f_claimable = _make_synthetic_panel_frame(grand_prize_red_badge=True)
    assert is_grand_prize_claimed(f_claimable) is False
    assert is_grand_prize_claimable(f_claimable, orders_done=32, orders_total=32) is True
    assert is_grand_prize_claimable(f_claimable) is True

    f_claimed = _make_synthetic_panel_frame(grand_prize_claimed=True)
    assert is_grand_prize_claimed(f_claimed) is True
    assert is_grand_prize_claimable(f_claimed, orders_done=32, orders_total=32) is False


def test_observe_week_order_panel_synthetic_and_progress_num_fallback() -> None:
    # 1. 非面板帧
    blank = _make_blank_frame()
    ctx_non = SimpleNamespace(
        ports=SimpleNamespace(vision=_StubOcrVision({})),
        safety=None,
    )
    snap_non = observe_week_order_panel(
        ctx_non, CapturedFrame(frame_bgr=blank, timestamp_s=1.0, frame_id="non_panel")
    )
    assert snap_non.is_panel is False
    assert snap_non.can_submit is False

    # 2. 整行进度 OCR 误识为 "13月2"，由 WEEK_ORDER_PROGRESS_NUM_ROI 子区兜底恢复 (13, 32)
    f_ready = _make_synthetic_panel_frame(
        slot_states=("green", "green", "green", "green", "green"),
        submit_badge=True,
        skip_checked=True,
    )
    vision_fallback = _StubOcrVision(
        {
            "week_order_title": [OcrLine("不差钱商人", 0.9, WEEK_ORDER_TITLE_ROI)],
            "week_order_progress": [
                OcrLine("完成全部订单领大奖13月2", 0.4, WEEK_ORDER_PROGRESS_ROI)
            ],
            "week_order_progress_num": [
                OcrLine("13/32", 0.9, WEEK_ORDER_PROGRESS_NUM_ROI)
            ],
            "week_order_remaining": [OcrLine("1O5天", 0.5, WEEK_ORDER_REMAINING_ROI)],
            "week_order_hint": [
                OcrLine("交付下列物品抽取1份奖励", 1.0, WEEK_ORDER_HINT_ROI)
            ],
        }
    )
    ctx_ready = SimpleNamespace(
        ports=SimpleNamespace(vision=vision_fallback),
        safety=None,
    )
    snap = observe_week_order_panel(
        ctx_ready, CapturedFrame(frame_bgr=f_ready, timestamp_s=2.0, frame_id="ready")
    )
    assert snap.is_panel is True
    assert snap.orders_done == 13
    assert snap.orders_total == 32
    assert snap.remaining_seconds == 5 * 86400
    assert snap.all_slots_sufficient is True
    assert snap.missing_slot_indices == ()
    assert snap.has_submit_badge is True
    assert snap.skip_animation_checked is True
    assert snap.can_submit is True
    assert snap.is_all_orders_done is False


# ---------------------------------------------------------------------------
# 3. verify_activity_week_order_entry 强上下文证明合成正负样本测试
# ---------------------------------------------------------------------------


def _make_stub_ocr_backend(
    *,
    bottom_text: str = "世界 联盟",
    shortage_text: str = "",
    right_col_lines: list[OcrLine] | None = None,
) -> Any:
    def _recognize(
        crop: np.ndarray,
        *,
        frame_id: str = "",
        roi_name: str = "",
        **_kw: Any,
    ) -> list[OcrLine]:
        _ = (crop, frame_id)
        if roi_name == "shortage_modal_title":
            return [OcrLine(shortage_text, 0.99, (10, 10, 200, 40))] if shortage_text else []
        if "bottom_nav" in roi_name:
            return [OcrLine(bottom_text, 0.99, (10, 10, 200, 40))] if bottom_text else []
        if "right_col" in roi_name:
            return list(right_col_lines or ())
        return []

    return SimpleNamespace(recognize=_recognize)


def test_verify_activity_week_order_entry_synthetic_positive_and_negative() -> None:
    loaded = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
    assert loaded is not None
    tpl, _edges, fg_mask = loaded
    th, tw = tpl.shape[:2]

    pipeline = OpenCVVisionPipeline()
    pipeline.ocr_backend = _make_stub_ocr_backend(bottom_text="基地 联盟")

    # 1. 原图模板正向匹配：放置于 (x=789..877, y=966..1036) -> 中心 (833, 1001)
    frame_pos = _make_blank_frame((150, 110, 60))
    frame_pos[966 : 966 + th, 789 : 789 + tw] = tpl
    proof = pipeline.right_col.verify_week_order_entry(frame_pos, frame_id="syn_pos")
    assert proof is not None
    assert proof.context_kind == "activity_week_order_entry"
    assert proof.x >= 832.0
    assert 350.0 <= proof.y <= 1140.0
    assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})
    diag = pipeline.right_col.get_last_week_order_diagnostics()
    assert diag["reason"] == "ok"
    assert diag["matched_key"] == "week_order_entry_icon"

    # 2. 复杂杂色背景替换海面外圈，仅前景掩码命中 -> 依然稳定签发
    rng = np.random.default_rng(42)
    frame_busy = rng.integers(30, 230, size=(REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    patch = frame_busy[966 : 966 + th, 789 : 789 + tw]
    patch[fg_mask > 0] = tpl[fg_mask > 0]
    proof_busy = pipeline.right_col.verify_week_order_entry(frame_busy, frame_id="syn_busy")
    assert proof_busy is not None
    assert proof_busy.context_kind == "activity_week_order_entry"
    assert proof_busy.x >= 832.0
    assert proof_busy.exempted_zones == frozenset({"right_shop_and_packs_col"})

    # 3. 模板未命中时右侧活动栏 OCR 明文「不差钱商人」兜底签发
    frame_ocr = _make_blank_frame((100, 90, 80))
    pipeline.ocr_backend = _make_stub_ocr_backend(
        bottom_text="世界 联盟",
        right_col_lines=[
            OcrLine("商城", 1.0, (60, 20, 120, 50)),
            OcrLine("不差钱商人", 0.98, (30, 696, 148, 726)),
        ],
    )
    proof_ocr = pipeline.right_col.verify_week_order_entry(frame_ocr, frame_id="syn_ocr")
    assert proof_ocr is not None
    assert proof_ocr.context_kind == "activity_week_order_entry"
    assert proof_ocr.x >= 832.0
    assert proof_ocr.exempted_zones == frozenset({"right_shop_and_packs_col"})
    assert pipeline.right_col.get_last_week_order_diagnostics()["matched_key"] == "week_order_ocr_label"

    # 4. 负样本：OCR 仅含高危/排除词（商城/首充/礼包/钻石）严禁签发
    pipeline.ocr_backend = _make_stub_ocr_backend(
        bottom_text="世界 联盟",
        right_col_lines=[
            OcrLine("商城", 1.0, (60, 20, 120, 50)),
            OcrLine("首充", 1.0, (60, 60, 120, 90)),
            OcrLine("不差钱礼包", 1.0, (30, 696, 148, 726)),
            OcrLine("钻石特惠", 1.0, (30, 500, 148, 530)),
        ],
    )
    assert pipeline.right_col.verify_week_order_entry(frame_ocr, frame_id="syn_bad_ocr") is None
    assert pipeline.right_col.get_last_week_order_diagnostics()["reason"] == "no_match"

    # 5. 负样本：缺货弹窗出现必须前置拒签
    pipeline.ocr_backend = _make_stub_ocr_backend(
        bottom_text="世界 联盟",
        shortage_text="所需产品不足",
    )
    assert pipeline.right_col.verify_week_order_entry(frame_pos, frame_id="syn_shortage") is None
    assert pipeline.right_col.get_last_week_order_diagnostics()["reason"] == "shortage_modal"

    # 6. 负样本：底栏缺失 世界/基地/联盟 必须前置拒签
    pipeline.ocr_backend = _make_stub_ocr_backend(bottom_text="全部交货 跳过动画")
    assert pipeline.right_col.verify_week_order_entry(frame_pos, frame_id="syn_no_nav") is None
    assert pipeline.right_col.get_last_week_order_diagnostics()["reason"] == "bottom_nav_missing"

    # 7. 负样本：图标偏移到左侧（tx < 832 接近 material_selectable_pack_use）或落入 trial_sweep_diamond_btn
    pipeline.ocr_backend = _make_stub_ocr_backend(bottom_text="世界 联盟")
    frame_left = _make_blank_frame((150, 110, 60))
    frame_left[966 : 966 + th, 765 : 765 + tw] = tpl  # center x = 809 < 832
    assert pipeline.right_col.verify_week_order_entry(frame_left, frame_id="syn_left") is None
    assert pipeline.right_col.get_last_week_order_diagnostics()["reason"] == "out_of_bounds"

    frame_trial = _make_blank_frame((150, 110, 60))
    frame_trial[610 : 610 + th, 789 : 789 + tw] = tpl  # center (833, 645) hits trial_sweep_diamond_btn
    assert pipeline.right_col.verify_week_order_entry(frame_trial, frame_id="syn_trial") is None
    assert pipeline.right_col.get_last_week_order_diagnostics()["reason"] == "zone_rejected"


# ---------------------------------------------------------------------------
# 4. 跨 worktree 实机夹具回放（week_order_live，无夹具时仅 skip 本类）
# ---------------------------------------------------------------------------


def _build_live_ocr_backend() -> Any:
    try:
        from backend.vision.macos.ocr import AppleVisionOcrBackend

        return AppleVisionOcrBackend()
    except Exception:
        return None


@pytest.mark.skipif(
    _find_week_order_fixture_dir() is None,
    reason="local week_order_live fixture directory not present",
)
class TestWeekOrderLiveFixtureReplay:
    """实机 894×1674 夹具回放：入口证明、正负样本分差、面板全态解析与缺货弹窗复用。"""

    def _fixture_dir(self) -> Path:
        d = _find_week_order_fixture_dir()
        assert d is not None
        return d

    def _make_live_pipeline_and_ctx(self) -> tuple[OpenCVVisionPipeline, Any]:
        ocr = _build_live_ocr_backend()
        if ocr is None:
            pytest.skip("AppleVisionOcrBackend unavailable on this host")
        pipeline = OpenCVVisionPipeline(ocr_backend=ocr)
        ctx = SimpleNamespace(ports=SimpleNamespace(vision=pipeline), safety=None)
        return pipeline, ctx

    def test_template_match_margin_positive_vs_negative_frames(self) -> None:
        fix_dir = self._fixture_dir()
        loaded = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
        assert loaded is not None
        tpl, _edges, fg_mask = loaded

        def _scores(fname: str) -> tuple[float, float]:
            img = cv2.imread(str(fix_dir / fname))
            assert img is not None, f"missing {fname}"
            roi = img[340:1160, 760:894]
            res_b = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            res_m_raw = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED, mask=fg_mask)
            res_m = np.where(
                np.isfinite(res_m_raw) & (res_m_raw <= 1.001), res_m_raw, -1.0
            )
            return float(cv2.minMaxLoc(res_b)[1]), float(cv2.minMaxLoc(res_m)[1])

        pos_scores = {
            fname: _scores(fname)
            for fname in ("03_right_bar_scrolled.png", "09_base_right_bar_scrolled.png")
        }
        neg_scores = {
            fname: _scores(fname)
            for fname in (
                "00_hud.png",
                "08_base_hud.png",
                "04_week_order_panel.png",
                "06_after_submit_900ms.png",
            )
        }
        min_pos_b = min(b for b, _m in pos_scores.values())
        min_pos_m = min(m for _b, m in pos_scores.values())
        max_neg_b = max(b for b, _m in neg_scores.values())
        max_neg_m = max(m for _b, m in neg_scores.values())
        assert min_pos_b >= 0.85 and min_pos_m >= 0.95
        assert max_neg_b <= 0.50 and max_neg_m <= 0.55
        assert min_pos_b - max_neg_b >= 0.40
        assert min_pos_m - max_neg_m >= 0.40

    def test_verify_entry_positive_and_negative_live_frames(self) -> None:
        fix_dir = self._fixture_dir()
        pipeline, _ctx = self._make_live_pipeline_and_ctx()

        for fname in (
            "03_right_bar_scrolled.png",
            "09_base_right_bar_scrolled.png",
            "14_back_base_hud.png",
        ):
            img = cv2.imread(str(fix_dir / fname))
            assert img is not None
            proof = pipeline.right_col.verify_week_order_entry(img, frame_id=fname)
            assert proof is not None, f"expected proof on {fname}, diag={pipeline.right_col.get_last_week_order_diagnostics()}"
            assert proof.context_kind == "activity_week_order_entry"
            assert proof.x >= 832.0
            assert 350.0 <= proof.y <= 1140.0
            assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})

        for fname in (
            "00_hud.png",
            "08_base_hud.png",
            "04_week_order_panel.png",
            "06_after_submit_900ms.png",
            "11_after_all_green_submit_800ms.png",
        ):
            img = cv2.imread(str(fix_dir / fname))
            assert img is not None
            proof = pipeline.right_col.verify_week_order_entry(img, frame_id=fname)
            assert proof is None, f"must reject negative frame {fname}, got {proof}"

    def test_observe_panel_missing_all_green_congrats_and_shortage_modal(self) -> None:
        fix_dir = self._fixture_dir()
        _pipeline, ctx = self._make_live_pipeline_and_ctx()

        # 1. 04_week_order_panel.png: 12/32 + 缺料（Slot 3 白色、无红 !、跳过动画已勾）
        img04 = cv2.imread(str(fix_dir / "04_week_order_panel.png"))
        assert img04 is not None
        snap04 = observe_week_order_panel(
            ctx, CapturedFrame(frame_bgr=img04, timestamp_s=1.0, frame_id="04")
        )
        assert snap04.is_panel is True
        assert snap04.orders_done == 12
        assert snap04.orders_total == 32
        assert snap04.remaining_seconds == 5 * 86400
        assert len(snap04.slots) == 5
        assert snap04.missing_slot_indices == (3,)
        assert snap04.all_slots_sufficient is False
        assert snap04.has_submit_badge is False
        assert snap04.skip_animation_checked is True
        assert snap04.grand_prize_claimed is False
        assert snap04.grand_prize_claimable is False

        # 2. 10_week_order_all_green.png: 12/32 + 全绿可交 + 红 !
        img10 = cv2.imread(str(fix_dir / "10_week_order_all_green.png"))
        assert img10 is not None
        snap10 = observe_week_order_panel(
            ctx, CapturedFrame(frame_bgr=img10, timestamp_s=2.0, frame_id="10")
        )
        assert snap10.is_panel is True
        assert snap10.orders_done == 12
        assert snap10.orders_total == 32
        assert snap10.remaining_seconds == 5 * 86400
        assert len(snap10.slots) == 5
        assert snap10.missing_slot_indices == ()
        assert snap10.all_slots_sufficient is True
        assert snap10.has_submit_badge is True
        assert snap10.skip_animation_checked is True
        assert snap10.can_submit is True

        # 3. 13_after_dismiss_congrats.png: 13/32 + 全绿可交 + 红 !
        img13 = cv2.imread(str(fix_dir / "13_after_dismiss_congrats.png"))
        assert img13 is not None
        snap13 = observe_week_order_panel(
            ctx, CapturedFrame(frame_bgr=img13, timestamp_s=3.0, frame_id="13")
        )
        assert snap13.is_panel is True
        assert snap13.orders_done == 13
        assert snap13.orders_total == 32
        assert snap13.remaining_seconds == 5 * 86400
        assert len(snap13.slots) == 5
        assert snap13.missing_slot_indices == ()
        assert snap13.all_slots_sufficient is True
        assert snap13.has_submit_badge is True
        assert snap13.skip_animation_checked is True
        assert snap13.can_submit is True

        # 4. 11_after_all_green_submit_800ms.png: 恭喜获得遮罩
        img11 = cv2.imread(str(fix_dir / "11_after_all_green_submit_800ms.png"))
        assert img11 is not None
        f11 = CapturedFrame(frame_bgr=img11, timestamp_s=4.0, frame_id="11")
        assert observe_week_order_panel(ctx, f11).is_panel is False
        assert is_congrats_modal(ctx, f11) is True

        # 5. 06_after_submit_900ms.png: 复用 _shortage_modal.py 解析 {"桌子": 1}
        img06 = cv2.imread(str(fix_dir / "06_after_submit_900ms.png"))
        assert img06 is not None
        f06 = CapturedFrame(frame_bgr=img06, timestamp_s=5.0, frame_id="06")
        assert is_shortage_modal_open(ctx, f06) is True
        deficits, invalid_rows = read_shortage_modal_deficits(
            ctx, f06, roi_name="week_order_shortage_replay"
        )
        assert deficits == {"桌子": 1}
        assert invalid_rows == []
