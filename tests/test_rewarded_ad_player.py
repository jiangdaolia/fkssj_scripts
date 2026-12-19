"""公共接缝测试（Issue #174 / ADR-0023）：共享激励广告播放器核心状态机、双胶囊 HSV 白字掩码 OCR、
三区域正向点击围栏、10 类黑名单零豁免、免广短路双通道、外跳熔断与 50ms 硬中断穿透。

全量使用合成帧与离线 PlatformPorts，零真机/零实机夹具依赖，Linux CI 0 skipped。
"""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.ports import ForbiddenClickError, OcrLine, OperationInterruptedError
from backend.vision.testing import build_offline_platform_ports


def _make_blank_frame(bgr: tuple[int, int, int] = (40, 40, 45)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), bgr, dtype=np.uint8)


def _roi_line(
    text: str,
    roi: tuple[int, int, int, int],
    abs_bbox: tuple[int, int, int, int],
    confidence: float = 0.99,
) -> OcrLine:
    rx1, ry1, _, _ = roi
    x1, y1, x2, y2 = abs_bbox
    return OcrLine(
        text=text,
        confidence=confidence,
        bbox=(x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1),
    )


# ---------------------------------------------------------------------------
# 1. 模块依赖方向红线（零 backend.engine.* / 零 PyObjC）
# ---------------------------------------------------------------------------


def test_rewarded_ad_module_has_zero_engine_or_pyobjc_imports() -> None:
    """backend/vision/rewarded_ad/ 包内全部 .py 文件绝不导入任何 backend.engine.* 或 PyObjC 框架。"""
    pkg_dir = Path(__file__).resolve().parents[1] / "backend" / "vision" / "rewarded_ad"
    assert pkg_dir.is_dir(), f"Missing package directory: {pkg_dir}"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 4, f"Expected split package files under {pkg_dir}"
    forbidden_prefixes = ("backend.engine", "Quartz", "Vision", "AppKit", "Foundation", "objc")
    found: list[str] = []
    for mod_path in py_files:
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden_prefixes):
                        found.append(f"{mod_path.name}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith(forbidden_prefixes):
                    found.append(f"{mod_path.name}:{mod}")
    assert found == [], f"Forbidden imports detected in backend/vision/rewarded_ad/: {found}"


# ---------------------------------------------------------------------------
# 2. 双胶囊 + HSV 白字掩码双通道 OCR & 回退关闭点约束
# ---------------------------------------------------------------------------


def test_hsv_white_text_mask_isolates_white_pill_text_from_high_contrast_bg() -> None:
    """HSV 白字掩码（S<=55, V>=195）转为 3 通道 BGR 后，保留胶囊白字并剔除高对比彩色背景大字。"""
    from backend.vision.rewarded_ad import RIGHT_PILL_ROI, build_white_text_mask_bgr

    frame = _make_blank_frame((180, 70, 20))  # 强蓝色高饱和背景（模拟电商深蓝大字「旗舰店」）
    # 在右上胶囊绘制纯白文字块（S=0, V=255）与高饱和亮黄干扰块（S=255, V=255）
    cv2.rectangle(frame, (800, 138), (850, 158), (255, 255, 255), -1)
    cv2.rectangle(frame, (770, 130), (792, 165), (0, 235, 255), -1)

    rx1, ry1, rx2, ry2 = RIGHT_PILL_ROI
    crop = frame[ry1:ry2, rx1:rx2]
    mask_bgr = build_white_text_mask_bgr(crop)

    assert mask_bgr.shape == crop.shape
    assert mask_bgr.dtype == np.uint8
    # 白字区域被保留为纯白 255
    assert int(mask_bgr[148 - ry1, 825 - rx1, 0]) == 255
    # 高饱和蓝底与亮黄干扰字均被抑制为 0
    assert int(mask_bgr[148 - ry1, 780 - rx1, 0]) == 0
    assert int(mask_bgr[125 - ry1, 865 - rx1, 0]) == 0


def test_dual_channel_ocr_recovers_noisy_close_and_fallback_only_when_reward_ready() -> None:
    """原图通道被背景大字污染时，HSV 白字掩码通道仍能识别含噪点 `!关闭"`；
    且仅当左上胶囊正向验真 `已获得奖励` 而右上胶囊漏识时才允许回退点击 (825.0, 148.0)。
    """
    from backend.vision.rewarded_ad import (
        DEFAULT_CLOSE_FALLBACK_PT,
        LEFT_PILL_ROI,
        RIGHT_PILL_ROI,
        RewardedAdPlayerService,
        RewardedAdStatus,
    )

    # Case A: 原图被电商大字污染，白字掩码恢复 已获得奖励 与 噪点 `!关闭"`
    bundle = build_offline_platform_ports(
        frames=[
            ("f_ready_noisy", _make_blank_frame((30, 50, 70))),
            ("f_entry_panel", _make_blank_frame((90, 90, 90))),
        ],
        jitter_scale=0.0,
    )
    bundle.ocr.register("f_ready_noisy", "ad_left_pill_raw", [OcrLine("维达旗舰店", 0.99)])
    bundle.ocr.register(
        "f_ready_noisy",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle.ocr.register("f_ready_noisy", "ad_right_pill_raw", [OcrLine("旗舰店", 0.95)])
    bundle.ocr.register(
        "f_ready_noisy",
        "ad_right_pill_mask",
        [_roi_line('!关闭"', RIGHT_PILL_ROI, (802, 134, 846, 162))],
    )

    player = RewardedAdPlayerService(bundle.ports)
    res = player.watch_rewarded_ad(settlement_mode="toast_only")
    assert res.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res.close_clicks == 1
    assert len(bundle.raw_input.clicks) == 1
    assert bundle.raw_input.clicks[0].x == pytest.approx(824.0)
    assert bundle.raw_input.clicks[0].y == pytest.approx(148.0)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # Case B: 左上胶囊正向验真 `广告 已获得奖励`，右上胶囊双通道瞬时漏识 `关闭` -> 回退点 (825.0, 148.0)
    bundle_fb = build_offline_platform_ports(
        frames=[
            ("f_ready_miss_close", _make_blank_frame((30, 50, 70))),
            ("f_entry_panel", _make_blank_frame((95, 95, 95))),
        ],
        jitter_scale=0.0,
    )
    bundle_fb.ocr.register(
        "f_ready_miss_close",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    res_fb = RewardedAdPlayerService(bundle_fb.ports).watch_rewarded_ad(settlement_mode="toast_only")
    assert res_fb.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res_fb.close_clicks == 1
    assert (bundle_fb.raw_input.clicks[0].x, bundle_fb.raw_input.clicks[0].y) == pytest.approx(
        DEFAULT_CLOSE_FALLBACK_PT
    )


# ---------------------------------------------------------------------------
# 3. 完整播放闭环：加载 -> 倒计时 -> 两阶段关闭重试 -> 结算观察窗与模态消解
# ---------------------------------------------------------------------------


def test_full_ad_lifecycle_with_two_stage_close_and_modal_settlement_returns_to_entry_panel() -> None:
    """完整闭环：加载不重击入口 -> 倒计时巡检 -> 完播两阶段关闭（间隔 3.0s 重试）-> 关广后观察窗命中
    `点击任意区域关闭` -> 点击 CONGRATS_SAFE_BLANK_PT 消解并停留在原入口面板（绝不越权退回 HUD）。
    """
    from backend.vision.rewarded_ad import (
        CONGRATS_SAFE_BLANK_PT,
        LEFT_PILL_ROI,
        RIGHT_PILL_ROI,
        SETTLEMENT_FOOTER_ROI,
        RewardedAdPlayerService,
        RewardedAdStatus,
    )

    bundle = build_offline_platform_ports(
        frames=[
            ("f_loading", _make_blank_frame((15, 15, 15))),
            ("f_cd_20", _make_blank_frame((30, 40, 50))),
            ("f_cd_5", _make_blank_frame((32, 42, 52))),
            ("f_ready_stage1", _make_blank_frame((40, 50, 60))),
            ("f_ready_stage2_wait1", _make_blank_frame((45, 55, 65))),
            ("f_ready_stage2_wait2", _make_blank_frame((45, 55, 65))),
            ("f_ready_stage2_retry", _make_blank_frame((45, 55, 65))),
            ("f_post_close_anim", _make_blank_frame((70, 70, 75))),
            ("f_settlement", _make_blank_frame((75, 75, 85))),
            ("f_entry_panel", _make_blank_frame((120, 120, 125))),
        ],
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "f_cd_20",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 20秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )
    bundle.ocr.register(
        "f_cd_20",
        "ad_right_pill_raw",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )
    bundle.ocr.register(
        "f_cd_5",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 5秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )
    for fid in ("f_ready_stage1", "f_ready_stage2_wait1", "f_ready_stage2_wait2", "f_ready_stage2_retry"):
        bundle.ocr.register(
            fid,
            "ad_left_pill_raw",
            [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
        )
        bundle.ocr.register(
            fid,
            "ad_right_pill_raw",
            [_roi_line(")关闭", RIGHT_PILL_ROI, (804, 136, 846, 162))],
        )
    bundle.ocr.register(
        "f_settlement",
        "ad_settlement_footer",
        [_roi_line("点击任意区域关闭", SETTLEMENT_FOOTER_ROI, (340, 1485, 560, 1525))],
    )

    player = RewardedAdPlayerService(bundle.ports)
    res = player.watch_rewarded_ad(settlement_mode="modal")

    assert res.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res.settlement_dismissed is True
    assert res.close_clicks == 2
    assert res.last_frame_id == "f_entry_panel"
    # 点击序列严格为：2 次安全关闭 + 1 次结算空白点，加载期零点击，绝不点红返回
    assert len(bundle.raw_input.clicks) == 3
    assert all(c.context_proof is None and c.verified_proof is None for c in bundle.raw_input.clicks)
    assert (bundle.raw_input.clicks[2].x, bundle.raw_input.clicks[2].y) == pytest.approx(
        CONGRATS_SAFE_BLANK_PT
    )
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_secondary_settlement_anchor_congrats_fuzzy_word_is_dismissed() -> None:
    """关广后底部白字漏识但顶部命中 `恭喜获得` 模糊词（如 `燕喜获得`）时，仍自动消解结算层。"""
    from backend.vision.rewarded_ad import (
        CONGRATS_SAFE_BLANK_PT,
        LEFT_PILL_ROI,
        SETTLEMENT_HEADER_ROI,
        RewardedAdPlayerService,
        RewardedAdStatus,
    )

    bundle = build_offline_platform_ports(
        frames=[
            ("f_ready", _make_blank_frame((30, 30, 35))),
            ("f_congrats_fuzzy", _make_blank_frame((60, 60, 70))),
            ("f_entry_panel", _make_blank_frame((110, 110, 115))),
        ],
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "f_ready",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle.ocr.register(
        "f_congrats_fuzzy",
        "ad_settlement_header",
        [_roi_line("燕喜获得", SETTLEMENT_HEADER_ROI, (300, 230, 580, 310))],
    )

    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(settlement_mode="modal")
    assert res.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res.settlement_dismissed is True
    assert (bundle.raw_input.clicks[-1].x, bundle.raw_input.clicks[-1].y) == pytest.approx(
        CONGRATS_SAFE_BLANK_PT
    )


# ---------------------------------------------------------------------------
# 4. 原生挽留弹窗精确匹配（严防误点标题「继续试玩」+ 2 次上限 -> 放弃）
# ---------------------------------------------------------------------------


def test_retention_modal_never_clicks_title_and_recovers_up_to_two_times_then_aborts() -> None:
    """挽留弹窗必须正向验真 `暂未获得奖励` 且按钮严格限定 y>=900 且 len<=6；
    正常播放期前 2 次点击 `继续` 恢复，第 3 次超限点击 `放弃` 并返回 ABORTED_EARLY。
    """
    from backend.vision.rewarded_ad import (
        AD_MODAL_ROI,
        LEFT_PILL_ROI,
        RewardedAdPlayerService,
        RewardedAdStatus,
    )

    # 先验证：仅有标题 `暂未获得奖励 是否继续试玩`（y=820 < 900）而无 y>=900 短按钮时绝不误点标题
    bundle_title_only = build_offline_platform_ports(
        frames=[
            ("f_title_only", _make_blank_frame((25, 25, 25))),
            ("f_ready", _make_blank_frame((35, 35, 35))),
            ("f_done", _make_blank_frame((90, 90, 90))),
        ],
        jitter_scale=0.0,
    )
    bundle_title_only.ocr.register(
        "f_title_only",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 18秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )
    bundle_title_only.ocr.register(
        "f_title_only",
        "ad_modal_center",
        [
            _roi_line("暂未获得奖励 是否继续试玩", AD_MODAL_ROI, (250, 800, 640, 845)),
            _roi_line("继续试玩", AD_MODAL_ROI, (480, 805, 620, 845)),
        ],
    )
    bundle_title_only.ocr.register(
        "f_ready",
        "ad_left_pill_raw",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    res_title = RewardedAdPlayerService(bundle_title_only.ports).watch_rewarded_ad(
        settlement_mode="toast_only"
    )
    assert res_title.status is RewardedAdStatus.REWARDED_COMPLETED
    # 全程只有 1 次顶栏关闭点击，绝未点击 y=820 的标题
    assert len(bundle_title_only.raw_input.clicks) == 1
    assert bundle_title_only.raw_input.clicks[0].y < 200.0

    # 再验证：连续 3 次挽留弹窗 -> 前 2 次点 `继续` (585, 1006)，第 3 次超限点 `放弃` (308, 1006) 返回 ABORTED_EARLY
    frames = [
        ("f_cd0", _make_blank_frame((20, 20, 25))),
        ("f_ret1", _make_blank_frame((22, 22, 27))),
        ("f_ret2", _make_blank_frame((24, 24, 29))),
        ("f_ret3", _make_blank_frame((26, 26, 31))),
        ("f_back_panel", _make_blank_frame((100, 100, 105))),
    ]
    bundle_ret = build_offline_platform_ports(frames=frames, jitter_scale=0.0)
    bundle_ret.ocr.register(
        "f_cd0",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 22秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )
    for fid in ("f_ret1", "f_ret2", "f_ret3"):
        bundle_ret.ocr.register(
            fid,
            "ad_left_pill_raw",
            [_roi_line("广告 试玩 21秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
        )
        bundle_ret.ocr.register(
            fid,
            "ad_modal_center",
            [
                _roi_line("暂未获得奖励 是否继续试玩", AD_MODAL_ROI, (250, 800, 640, 845)),
                _roi_line("放弃", AD_MODAL_ROI, (270, 986, 346, 1026)),
                _roi_line("继续", AD_MODAL_ROI, (547, 986, 623, 1026)),
            ],
        )

    res_ret = RewardedAdPlayerService(bundle_ret.ports).watch_rewarded_ad()
    assert res_ret.status is RewardedAdStatus.ABORTED_EARLY
    assert len(bundle_ret.raw_input.clicks) == 3
    assert (bundle_ret.raw_input.clicks[0].x, bundle_ret.raw_input.clicks[0].y) == pytest.approx((585.0, 1006.0))
    assert (bundle_ret.raw_input.clicks[1].x, bundle_ret.raw_input.clicks[1].y) == pytest.approx((585.0, 1006.0))
    assert (bundle_ret.raw_input.clicks[2].x, bundle_ret.raw_input.clicks[2].y) == pytest.approx((308.0, 1006.0))
    bundle_ret.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


# ---------------------------------------------------------------------------
# 5. 免广短路双通道 & 广告不可用 & 超时退化
# ---------------------------------------------------------------------------


def test_ad_free_shortcut_modal_and_toast_two_frame_debounce() -> None:
    """免广短路双通道：
    1. modal 类在 LOADING 窗内未见广告顶栏直接命中结算层 -> 消解并返回 AD_FREE_SHORTCUT；
    2. toast_only 类须经历 >=1.5s 稳定期且 shortcut_probe 连续 2 帧正向证实才返回 AD_FREE_SHORTCUT。
    """
    from backend.vision.rewarded_ad import (
        CONGRATS_SAFE_BLANK_PT,
        SETTLEMENT_FOOTER_ROI,
        RewardedAdPlayerService,
        RewardedAdStatus,
    )

    # 1. Modal shortcut
    bundle_modal = build_offline_platform_ports(
        frames=[
            ("f_vip_modal", _make_blank_frame((65, 65, 75))),
            ("f_entry", _make_blank_frame((110, 110, 115))),
        ],
        jitter_scale=0.0,
    )
    bundle_modal.ocr.register(
        "f_vip_modal",
        "ad_settlement_footer",
        [_roi_line("点击任意区域关闭", SETTLEMENT_FOOTER_ROI, (340, 1485, 560, 1525))],
    )
    res_modal = RewardedAdPlayerService(bundle_modal.ports).watch_rewarded_ad(settlement_mode="modal")
    assert res_modal.status is RewardedAdStatus.AD_FREE_SHORTCUT
    assert res_modal.settlement_dismissed is True
    assert res_modal.close_clicks == 0
    assert (bundle_modal.raw_input.clicks[0].x, bundle_modal.raw_input.clicks[0].y) == pytest.approx(
        CONGRATS_SAFE_BLANK_PT
    )

    # 2. Toast-only shortcut: 前 1.5s 内即使 probe=True 也不短路；>=1.5s 后单帧 True + False 清零，连续 2 帧 True 才短路
    bundle_toast = build_offline_platform_ports(
        frames=[(f"f_{i}", _make_blank_frame((100, 100, 100))) for i in range(8)],
        jitter_scale=0.0,
    )
    probe_results = {
        "f_0": True,   # t=0.0s (< 1.5s 忽略)
        "f_1": True,   # t=1.0s (< 1.5s 忽略)
        "f_2": True,   # t=2.0s (streak=1)
        "f_3": False,  # t=3.0s (streak=0 复位)
        "f_4": True,   # t=4.0s (streak=1)
        "f_5": True,   # t=5.0s (streak=2 -> 短路!)
    }
    res_toast = RewardedAdPlayerService(bundle_toast.ports).watch_rewarded_ad(
        settlement_mode="toast_only",
        shortcut_probe=lambda frame: probe_results.get(frame.frame_id, False),
    )
    assert res_toast.status is RewardedAdStatus.AD_FREE_SHORTCUT
    assert res_toast.settlement_dismissed is False
    assert res_toast.last_frame_id == "f_5"
    assert bundle_toast.raw_input.clicks == ()
    assert bundle_toast.clock.monotonic() >= 1.5


def test_ad_unavailable_and_timeouts() -> None:
    """广告不可用提示零点击返回 AD_UNAVAILABLE；加载 14s 超时、播放 75s 超时与关闭 3 次重试失败均返回 FAILED_TIMEOUT。"""
    from backend.vision.rewarded_ad import (
        AD_MODAL_ROI,
        LEFT_PILL_ROI,
        RIGHT_PILL_ROI,
        RewardedAdPlayerService,
        RewardedAdStatus,
    )

    # 1. AD_UNAVAILABLE
    bundle_unavail = build_offline_platform_ports(frames=[("f_unavail", _make_blank_frame())], jitter_scale=0.0)
    bundle_unavail.ocr.register(
        "f_unavail",
        "ad_modal_center",
        [_roi_line("暂无合适广告，请稍后再试", AD_MODAL_ROI, (250, 820, 650, 860))],
    )
    res_unavail = RewardedAdPlayerService(bundle_unavail.ports).watch_rewarded_ad()
    assert res_unavail.status is RewardedAdStatus.AD_UNAVAILABLE
    assert bundle_unavail.raw_input.clicks == ()

    # 2. LOADING timeout (14.0s)
    bundle_load_to = build_offline_platform_ports(frames=[("f_wait", _make_blank_frame())], jitter_scale=0.0)
    res_load_to = RewardedAdPlayerService(bundle_load_to.ports).watch_rewarded_ad()
    assert res_load_to.status is RewardedAdStatus.FAILED_TIMEOUT
    assert bundle_load_to.clock.monotonic() == pytest.approx(14.0, abs=0.05)
    assert bundle_load_to.raw_input.clicks == ()

    # 3. PLAYING_COUNTDOWN timeout (75.0s)
    bundle_play_to = build_offline_platform_ports(frames=[("f_stuck_cd", _make_blank_frame())], jitter_scale=0.0)
    bundle_play_to.ocr.register(
        "f_stuck_cd",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 15秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )
    res_play_to = RewardedAdPlayerService(bundle_play_to.ports).watch_rewarded_ad()
    assert res_play_to.status is RewardedAdStatus.FAILED_TIMEOUT
    assert bundle_play_to.clock.monotonic() == pytest.approx(75.0, abs=0.05)
    assert bundle_play_to.raw_input.clicks == ()

    # 4. CLOSING retry exhausted (3 clicks at 3.0s interval)
    bundle_close_to = build_offline_platform_ports(frames=[("f_stuck_ready", _make_blank_frame())], jitter_scale=0.0)
    bundle_close_to.ocr.register(
        "f_stuck_ready",
        "ad_left_pill_raw",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle_close_to.ocr.register(
        "f_stuck_ready",
        "ad_right_pill_raw",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )
    res_close_to = RewardedAdPlayerService(bundle_close_to.ports).watch_rewarded_ad()
    assert res_close_to.status is RewardedAdStatus.FAILED_TIMEOUT
    assert res_close_to.close_clicks == 3
    assert len(bundle_close_to.raw_input.clicks) == 3


# ---------------------------------------------------------------------------
# 6. 三区域正向围栏越界拦截、抖动半径上限 <= 4.0、10 类黑名单零豁免
# ---------------------------------------------------------------------------


def test_three_zone_positive_click_fence_blocks_out_of_bounds_and_unverified_context() -> None:
    """三区域正向围栏硬校验：正文 y>=220、越界坐标、未验真上下文一律抛 ForbiddenClickError；
    config 拒绝 safe_radius_px > 4.0。
    """
    from backend.vision.rewarded_ad import (
        CONGRATS_SAFE_BLANK_PT,
        AdFrameSignal,
        RewardedAdConfig,
        validate_ad_click_target,
    )

    with pytest.raises(ValueError, match="safe_radius_px"):
        RewardedAdConfig(safe_radius_px=4.5)

    empty_sig = AdFrameSignal(
        frame_id="f0",
        has_ad_chrome=False,
        has_left_ad_chrome=False,
        reward_ready=False,
    )
    ad_sig = AdFrameSignal(
        frame_id="f1",
        has_ad_chrome=True,
        has_left_ad_chrome=True,
        reward_ready=True,
    )
    ret_sig = AdFrameSignal(
        frame_id="f2",
        has_ad_chrome=True,
        has_left_ad_chrome=True,
        reward_ready=False,
        retention_modal_detected=True,
        retention_title_detected=True,
        retention_continue_pt=(585.0, 1006.0),
        retention_abort_pt=(308.0, 1006.0),
    )
    settle_sig = AdFrameSignal(
        frame_id="f3",
        has_ad_chrome=False,
        has_left_ad_chrome=False,
        reward_ready=False,
        settlement_modal_detected=True,
    )

    # 合法 3 区域放行
    validate_ad_click_target(825.0, 148.0, zone="ad_close", signal=ad_sig)
    validate_ad_click_target(585.0, 1006.0, zone="retention_button", signal=ret_sig)
    validate_ad_click_target(308.0, 1006.0, zone="retention_button", signal=ret_sig)
    validate_ad_click_target(*CONGRATS_SAFE_BLANK_PT, zone="settlement_blank", signal=settle_sig)

    # 越界/未验真/广告正文 y>=220 全部拦截抛 ForbiddenClickError
    with pytest.raises(ForbiddenClickError):
        validate_ad_click_target(825.0, 148.0, zone="ad_close", signal=empty_sig)
    with pytest.raises(ForbiddenClickError):
        validate_ad_click_target(447.0, 1250.0, zone="ad_close", signal=ad_sig)  # 广告正文「去购买」
    with pytest.raises(ForbiddenClickError):
        validate_ad_click_target(585.0, 820.0, zone="retention_button", signal=ret_sig)  # 标题 y<900
    with pytest.raises(ForbiddenClickError):
        validate_ad_click_target(585.0, 1006.0, zone="retention_button", signal=ad_sig)  # 无挽留弹窗
    with pytest.raises(ForbiddenClickError):
        validate_ad_click_target(*CONGRATS_SAFE_BLANK_PT, zone="settlement_blank", signal=ad_sig)  # 广告顶栏仍在
    with pytest.raises(ForbiddenClickError):
        validate_ad_click_target(400.0, 1545.0, zone="settlement_blank", signal=settle_sig)  # 偏离安全空白点


# ---------------------------------------------------------------------------
# 7. 防外跳零点击熔断 vs 50ms 外层硬中断穿透（零吞异常）
# ---------------------------------------------------------------------------


def test_external_jump_zero_click_and_optional_raise_ad_external_jump_error() -> None:
    """无近期人工键鼠输入时切离微信（如跳 Safari）或弹出未知新微信子窗，零点击返回 EXTERNAL_JUMP_DETECTED
    （开启 raise_on_external_jump=True 时抛 AdExternalJumpError 且携带 FaultCode.AD_EXTERNAL_JUMP）。
    """
    from backend.vision.hud_gate import FaultCode
    from backend.vision.rewarded_ad import (
        LEFT_PILL_ROI,
        AdExternalJumpError,
        RewardedAdPlayerService,
        RewardedAdStatus,
    )

    # Case A: 前台跳转至 Safari 且无近期人工输入
    bundle = build_offline_platform_ports(frames=[("f_ad", _make_blank_frame())], jitter_scale=0.0)
    bundle.ocr.register(
        "f_ad",
        "ad_left_pill_raw",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle.activity_monitor.frontmost_app_name = "Safari"
    bundle.activity_monitor.set_foreground_active(False)

    player = RewardedAdPlayerService(bundle.ports)
    res = player.watch_rewarded_ad()
    assert res.status is RewardedAdStatus.EXTERNAL_JUMP_DETECTED
    assert bundle.raw_input.clicks == ()

    with pytest.raises(AdExternalJumpError) as exc_info:
        player.watch_rewarded_ad(raise_on_external_jump=True)
    assert exc_info.value.fault_code is FaultCode.AD_EXTERNAL_JUMP
    assert bundle.raw_input.clicks == ()

    # Case B: 新增未知微信落地子窗（基线已有 1 个微信聊天窗，播放中途新增 1 个小程序落地窗）
    windows_seq = [
        ("wid=100 WeChat:微信",),
        ("wid=100 WeChat:微信", "wid=200 WeChatAppEx:购物商城"),
    ]
    call_idx = {"n": 0}

    def _extra_windows() -> tuple[str, ...]:
        idx = min(call_idx["n"], len(windows_seq) - 1)
        call_idx["n"] += 1
        return windows_seq[idx]

    bundle_win = build_offline_platform_ports(frames=[("f_ad", _make_blank_frame())], jitter_scale=0.0)
    bundle_win.ocr.register(
        "f_ad",
        "ad_left_pill_raw",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    player_win = RewardedAdPlayerService(bundle_win.ports, extra_windows_probe=_extra_windows)
    res_win = player_win.watch_rewarded_ad()
    assert res_win.status is RewardedAdStatus.EXTERNAL_JUMP_DETECTED
    assert bundle_win.raw_input.clicks == ()


@pytest.mark.parametrize(
    "trigger_kind",
    ["human_input", "human_switch_window", "manual_pause", "emergency_stop", "explicit_outside_window"],
)
def test_hard_interrupt_propagates_operation_interrupted_error_within_50ms_and_zero_clicks(
    trigger_kind: str,
) -> None:
    """50ms 人工退让 / 人工切窗 / 手动暂停 / 急停 / 跨出托管窗一律零点击向上穿透 OperationInterruptedError。"""
    from backend.vision.rewarded_ad import LEFT_PILL_ROI, RewardedAdPlayerService

    bundle = build_offline_platform_ports(frames=[("f_cd", _make_blank_frame())], jitter_scale=0.0)
    bundle.ocr.register(
        "f_cd",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 20秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )

    explicit_reason: dict[str, str | None] = {"value": None}

    def _on_slice(clock) -> None:
        if clock.monotonic() >= 0.10:
            if trigger_kind == "human_input":
                bundle.activity_monitor.trigger_human_input("mouse_move")
            elif trigger_kind == "human_switch_window":
                bundle.activity_monitor.trigger_human_input("cmd_tab")
                bundle.activity_monitor.frontmost_app_name = "Finder"
                bundle.activity_monitor.set_foreground_active(False)
            elif trigger_kind == "manual_pause":
                bundle.activity_monitor.trigger_manual_pause("floating_bar")
            elif trigger_kind == "emergency_stop":
                bundle.activity_monitor.trigger_emergency_stop("Ctrl+Shift+Q")
            elif trigger_kind == "explicit_outside_window":
                explicit_reason["value"] = "outside_hosting_window"

    bundle.clock.set_slice_hook(_on_slice)

    player = RewardedAdPlayerService(bundle.ports)
    with pytest.raises(OperationInterruptedError):
        player.watch_rewarded_ad(interrupt_check=lambda: explicit_reason["value"])

    assert bundle.raw_input.clicks == ()
    # 50ms 可中断切片在触发点附近即时退出，绝不拖延到整秒
    assert bundle.clock.monotonic() <= 0.20


def test_shifted_top_pill_wechat_shop_endcard_triggers_relaxed_left_scan_and_avoids_false_jump() -> None:
    """两阶段微信小店结束卡顶栏上移贴近 y=118 时：右胶囊命中「关闭」触发左胶囊放宽补扫，正确识别完播且不误报外跳。"""
    from backend.vision.rewarded_ad import LEFT_PILL_RELAXED_ROI, RIGHT_PILL_ROI, RewardedAdPlayerService
    from backend.vision.rewarded_ad.vision import detect_unknown_ad_landing_page_for_ports

    bundle = build_offline_platform_ports(frames=[("f_endcard", _make_blank_frame())], jitter_scale=0.0)
    # 紧致 LEFT_PILL_ROI (y1=118) 漏识为空，但右胶囊命中「关闭」、放宽左 ROI (y1=100) 命中「广告~|已获得奖励」
    bundle.ocr.register(
        "f_endcard",
        "ad_right_pill_mask",
        [_roi_line("关闭", RIGHT_PILL_ROI, (807, 124, 856, 148))],
    )
    bundle.ocr.register(
        "f_endcard",
        "ad_left_pill_relaxed_raw",
        [_roi_line("广告~|已获得奖励", LEFT_PILL_RELAXED_ROI, (40, 118, 280, 148))],
    )
    # 卡片正文含「微信小店」（两阶段广告内嵌商品卡，非脱离顶栏外跳）
    bundle.ocr.register(
        "f_endcard",
        "ad_landing_scan",
        [OcrLine(text="微信小店·零食商城", confidence=0.95, bbox=(120, 1200, 500, 1250))],
    )

    frame = bundle.ports.window.capture_frame()
    player = RewardedAdPlayerService(bundle.ports)
    sig = player.probe_frame(frame)

    assert sig.has_ad_chrome is True
    assert sig.reward_ready is True
    assert sig.close_button_pt is not None
    assert detect_unknown_ad_landing_page_for_ports(bundle.ports, frame, signal=sig) is None


def test_relaxed_left_scan_not_triggered_when_right_close_absent() -> None:
    """右上胶囊未命中「关闭」时，严禁触发放宽左胶囊补扫，避免无顶栏真实外跳或常规界面产生假阳性。"""
    from backend.vision.rewarded_ad import LEFT_PILL_RELAXED_ROI, RewardedAdPlayerService
    from backend.vision.rewarded_ad.vision import detect_unknown_ad_landing_page_for_ports

    bundle = build_offline_platform_ports(frames=[("f_jump", _make_blank_frame())], jitter_scale=0.0)
    # 即便放宽左 ROI 有疑似文字，因右胶囊未命中「关闭」，仍不得触发补扫
    bundle.ocr.register(
        "f_jump",
        "ad_left_pill_relaxed_raw",
        [_roi_line("广告~|已获得奖励", LEFT_PILL_RELAXED_ROI, (40, 118, 280, 148))],
    )
    bundle.ocr.register(
        "f_jump",
        "ad_landing_scan",
        [OcrLine(text="微信小店", confidence=0.95, bbox=(120, 1200, 500, 1250))],
    )

    frame = bundle.ports.window.capture_frame()
    player = RewardedAdPlayerService(bundle.ports)
    sig = player.probe_frame(frame)

    assert sig.has_ad_chrome is False
    assert detect_unknown_ad_landing_page_for_ports(bundle.ports, frame, signal=sig) is not None
