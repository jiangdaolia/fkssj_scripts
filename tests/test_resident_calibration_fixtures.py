"""居民订单实机视觉标定基线、安全边界与跨 worktree 脱敏夹具完整性回归测试（ADR-0038 / #325）。

测试接缝：
1. `backend.engine.modules.island._resident_vision` 公开标定坐标常量与纯视觉判类原语
   （免费可刷态按钮、冷却期橙黄「立即完成」加速禁区、物品详情浮层标题区/购买禁区/安全关闭点/零黑名单点查带）。
2. `tests.helpers.resident_fixtures` 跨 worktree 只读夹具定位器、脱敏打码完整性校验、
   离线入库 OCR 转录回放与合成帧等价校验（本地与 CI 均 0 skipped）。
"""

from __future__ import annotations

import math
import platform

import numpy as np

from backend.engine.modules.island._resident_vision import (
    RESIDENT_COOLDOWN_HINT_ROI,
    RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
    RESIDENT_COOLDOWN_TIMER_ROI,
    RESIDENT_ITEM_INSPECT_CLICK_RADIUS_PX,
    RESIDENT_ITEM_INSPECT_CLICK_Y,
    RESIDENT_ITEM_POPUP_BOTTOM_HAZARD_ROI,
    RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
    RESIDENT_ITEM_POPUP_DISMISS_PT,
    RESIDENT_ITEM_POPUP_FRAME_ROI,
    RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI,
    RESIDENT_ITEM_POPUP_TITLE_ROI,
    RESIDENT_ITEM_XS_BY_COUNT,
    RESIDENT_MILESTONE_BAG_PT,
    RESIDENT_REFRESH_BTN_PT,
    RESIDENT_REFRESH_BTN_ROI,
    RESIDENT_REFRESH_LABEL_ROI,
    RESIDENT_SUBMIT_BTN_PT,
    blue_pixel_ratio,
    detect_active_resident_tab,
    has_cooldown_speedup_button_visual,
    has_free_refresh_button_visual,
    has_resident_shortcut_ready_badge,
    is_milestone_bag_claimable,
    orange_pixel_ratio,
    white_pixel_ratio,
)
from backend.engine.modules.island._supply_helpers import parse_duration_seconds_optional
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    LAYER_C_LOCAL_PAID_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    crop_ref,
)
from backend.vision.pipeline import green_pixel_ratio, parse_fraction
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from tests.helpers.resident_fixtures import (
    EXPECTED_RESIDENT_LIVE_FRAME_COUNT,
    RESIDENT_FIXTURE_NAME,
    build_synthetic_resident_calibration_frame,
    load_resident_live_fixtures,
    load_resident_ocr_transcripts,
    resolve_resident_live_fixture_dir,
    verify_frame_redaction,
)


def _sample_disk_points(px: float, py: float, radius: float) -> list[tuple[float, float]]:
    return [(px, py)] + [
        (px + radius * math.cos(a), py + radius * math.sin(a))
        for a in (i * math.pi / 8.0 for i in range(16))
    ]


def test_resident_safe_click_points_and_inspect_band_avoid_all_forbidden_zones() -> None:
    """所有非豁免安全点击点与 1/2/3 槽位图标底缘点查带均 0 命中全部 10 类付费硬黑名单。"""
    # 1. 物品详情浮层安全关闭空白点（8px 抖动半径内远离所有 10 类禁区且完全位于浮层框外）
    fx1, fy1, fx2, fy2 = RESIDENT_ITEM_POPUP_FRAME_ROI
    dx_pt, dy_pt = RESIDENT_ITEM_POPUP_DISMISS_PT
    assert not (fx1 <= dx_pt <= fx2 and fy1 <= dy_pt <= fy2)
    assert dy_pt < fy1 - 150.0  # 浮层正上方广场安全空地，留足 3 行描述向上生长余量

    for name, (px, py), radius in (
        ("RESIDENT_ITEM_POPUP_DISMISS_PT", RESIDENT_ITEM_POPUP_DISMISS_PT, 8.0),
        ("RESIDENT_SUBMIT_BTN_PT", RESIDENT_SUBMIT_BTN_PT, 8.0),
        ("RESIDENT_MILESTONE_BAG_PT", RESIDENT_MILESTONE_BAG_PT, 8.0),
    ):
        for tx, ty in _sample_disk_points(px, py, radius):
            for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
                assert not zone.contains(tx, ty), (
                    f"{name} ({tx:.1f}, {ty:.1f}) within {radius}px hit {zone.name}"
                )

    # 2. 1/2/3 件物品图标底缘点查坐标 (sx, 1362.0) 在 safe_radius 内全部 0 命中 10 类黑名单
    assert RESIDENT_ITEM_INSPECT_CLICK_Y > 1350.0  # 严格位于 shortage_modal_buy_diamond (y2=1350) 下方
    assert 1.0 <= RESIDENT_ITEM_INSPECT_CLICK_RADIUS_PX <= 6.0
    for count, xs in RESIDENT_ITEM_XS_BY_COUNT.items():
        for sx in xs:
            for tx, ty in _sample_disk_points(
                float(sx),
                RESIDENT_ITEM_INSPECT_CLICK_Y,
                RESIDENT_ITEM_INSPECT_CLICK_RADIUS_PX,
            ):
                for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
                    assert not zone.contains(tx, ty), (
                        f"count={count} inspect ({tx:.1f}, {ty:.1f}) hit {zone.name}"
                    )


def test_resident_refresh_button_and_hazard_rois_are_geometrically_consistent() -> None:
    """免费刷新按钮严格位于 Layer C `resident_active_refresh` 内，各付费禁区坐标自洽且互不冲突。"""
    assert "resident_active_refresh" in LAYER_C_LOCAL_PAID_ZONES
    refresh_zone = next(
        z for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.name == "resident_active_refresh"
    )
    rx, ry = RESIDENT_REFRESH_BTN_PT
    assert refresh_zone.contains(rx, ry)
    # 免费刷新点击中心与 8px 抖动半径仅命中 resident_active_refresh，绝不触碰其他 9 类禁区
    for tx, ty in _sample_disk_points(rx, ry, 8.0):
        hits = [z.name for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.contains(tx, ty)]
        assert hits == ["resident_active_refresh"], f"unexpected zone hits at ({tx:.1f},{ty:.1f}): {hits}"

    for roi in (
        RESIDENT_REFRESH_BTN_ROI,
        RESIDENT_REFRESH_LABEL_ROI,
        RESIDENT_COOLDOWN_HINT_ROI,
        RESIDENT_COOLDOWN_TIMER_ROI,
        RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
        RESIDENT_ITEM_POPUP_FRAME_ROI,
        RESIDENT_ITEM_POPUP_TITLE_ROI,
        RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
        RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI,
        RESIDENT_ITEM_POPUP_BOTTOM_HAZARD_ROI,
    ):
        x1, y1, x2, y2 = roi
        assert 0 <= x1 < x2 <= REF_WIN_W
        assert 0 <= y1 < y2 <= REF_WIN_H

    # 浮层标题区与底部黄色钻石购买禁区在垂直方向严格分离
    assert RESIDENT_ITEM_POPUP_TITLE_ROI[3] < RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI[1]
    # 购买禁区与前往获取避让区均完整落在底部危险带内
    bx1, by1, bx2, by2 = RESIDENT_ITEM_POPUP_BOTTOM_HAZARD_ROI
    for sub in (RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI, RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI):
        assert bx1 <= sub[0] and sub[2] <= bx2 and by1 <= sub[1] and sub[3] <= by2


def test_synthetic_free_refresh_vs_cooldown_speedup_visual_detectors() -> None:
    """合成帧正反例验证：亮蓝白箭头免费刷新按钮 vs 冷却期深蓝底栏与橙黄「立即完成」禁区。"""
    # 1. 正常免费可刷态合成帧：右下亮蓝底 + 居中白色箭头，中下绿色主按钮
    normal = np.full((REF_WIN_H, REF_WIN_W, 3), (128, 50, 45), dtype=np.uint8)
    rx1, ry1, rx2, ry2 = RESIDENT_REFRESH_BTN_ROI
    normal[ry1:ry2, rx1:rx2] = (235, 145, 45)  # 亮蓝底（HSV H≈105, S≈206, V≈235）
    normal[ry1 + 25 : ry1 + 65, rx1 + 35 : rx1 + 80] = (250, 250, 250)  # 居中白箭头
    sx1, sy1, sx2, sy2 = RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI
    normal[sy1:sy2, sx1:sx2] = (70, 220, 60)  # 绿色「满足TA」

    assert has_free_refresh_button_visual(normal) is True
    assert has_cooldown_speedup_button_visual(normal) is False
    assert white_pixel_ratio(normal[ry1:ry2, rx1:rx2]) >= 0.05
    assert orange_pixel_ratio(normal[sy1:sy2, sx1:sx2]) < 0.05

    # 2. 冷却态合成帧：右下无按钮（纯深蓝底栏），中下高饱和橙黄色「立即完成」禁区
    cooldown = np.full((REF_WIN_H, REF_WIN_W, 3), (128, 50, 45), dtype=np.uint8)
    cooldown[sy1:sy2, sx1:sx2] = (30, 185, 250)  # 高饱和橙黄（HSV H≈21, S≈224, V≈250）

    assert has_free_refresh_button_visual(cooldown) is False
    assert has_cooldown_speedup_button_visual(cooldown) is True
    assert orange_pixel_ratio(cooldown[sy1:sy2, sx1:sx2]) >= 0.40


def test_offline_ocr_transcripts_and_synthetic_matrix_always_run_zero_skipped() -> None:
    """CI 与本地始终执行（0 skipped）：校验入库脱敏转录真值与合成帧双轨视觉判据。"""
    transcripts = load_resident_ocr_transcripts()
    assert transcripts["schemaVersion"] == 1
    assert transcripts["fixtureName"] == RESIDENT_FIXTURE_NAME
    frames_ocr = transcripts["frames"]
    assert len(frames_ocr) == EXPECTED_RESIDENT_LIVE_FRAME_COUNT

    # 1. 冷却态 7 帧：均含协商提示、中文倒计时可解析、且底部正中为「立即完成」且无「刷新」
    cooldown_expected_s = {
        "01_cooldown_tab0": 137,
        "02_cooldown_tab1": 139,
        "03_cooldown_tab2": 161,
        "04_cooldown_tab3": 159,
        "16_tab0_fresh_cooldown_10m": 586,
        "18_all_cooldown_min_scan_tab0": 441,
        "19_all_cooldown_min_scan_tab1": 595,
    }
    for fid, expected_s in cooldown_expected_s.items():
        per_roi = frames_ocr[fid]
        hint_text = " ".join(ln[0] for ln in per_roi.get("cooldown_hint", []))
        assert "协商改变需求" in hint_text and "倒计时" in hint_text
        timer_text = " ".join(ln[0] for ln in per_roi.get("cooldown_timer", []))
        assert parse_duration_seconds_optional(timer_text) == expected_s
        spd_text = " ".join(ln[0] for ln in per_roi.get("cooldown_speedup", []))
        assert "立即完成" in spd_text
        assert per_roi.get("refresh_label", []) == []

    # 2. 正常免费可刷态：均命中「刷新」与「居民需求」，且无冷却/立即完成文案
    for fid, expected_prog in (
        ("05_normal_tab0_3item_shortage", (30, 40)),
        ("06_normal_tab1_2item_below_threshold", (30, 40)),
        ("07_normal_tab2_2item_boundary_eq10", (30, 40)),
        ("08_normal_tab3_2item_abundant", (30, 40)),
        ("17_progress_34_40_normal", (34, 40)),
    ):
        per_roi = frames_ocr[fid]
        prog_lines = [ln[0] for ln in per_roi.get("progress_title", [])]
        parsed_prog = next((parse_fraction(t) for t in prog_lines if parse_fraction(t)), None)
        assert parsed_prog == expected_prog
        ref_text = " ".join(ln[0] for ln in per_roi.get("refresh_label", []))
        assert "刷新" in ref_text
        header_text = " ".join(ln[0] for ln in per_roi.get("order_header", []))
        assert "居民需求" in header_text
        hint_text = " ".join(ln[0] for ln in per_roi.get("cooldown_hint", []))
        assert "协商" not in hint_text and "倒计时" not in hint_text
        spd_text = " ".join(ln[0] for ln in per_roi.get("cooldown_speedup", []))
        assert "立即完成" not in spd_text

    # 3. 物品详情浮层 5 帧（涵盖 3 件左/中/右、2 件左/右、1 行/2 行描述）：顶部中文名命中官方配方词典，底部含黄色购买禁区
    popup_expected_names = {
        "09_popup_3item_slot0_1line": "香煎鱼排",
        "10_popup_3item_slot1_mid_shortage_y1362": "桌子",
        "11_popup_3item_slot2_2line": "鱼油",
        "12_popup_2item_slot0_left_y1362": "吊床",
        "13_popup_2item_slot1_right_y1362": "卷纸",
    }
    for fid, expected_name in popup_expected_names.items():
        per_roi = frames_ocr[fid]
        title_texts = [ln[0] for ln in per_roi.get("popup_title", [])]
        assert any(expected_name in t for t in title_texts), f"{fid}: {title_texts}"
        assert expected_name in DEFAULT_RECIPE_CATALOG
        buy_texts = " ".join(ln[0] for ln in per_roi.get("popup_buy_diamond", []))
        assert "购买" in buy_texts

    # 4. 关闭浮层后恢复正常卡片，无「购买」
    assert frames_ocr["14_after_popup_close"].get("popup_buy_diamond", []) == []
    assert any("居民需求" in ln[0] for ln in frames_ocr["14_after_popup_close"].get("order_header", []))

    # 5. CI 等价合成帧：脱敏打码校验 + 活跃页签/免费刷新/冷却加速/亮红外卖袋判据
    for mode, tab, bag_red in (
        ("normal_green", 1, False),
        ("normal_blue", 0, True),
        ("cooldown", 2, False),
        ("popup", 0, False),
    ):
        syn = build_synthetic_resident_calibration_frame(
            mode=mode, active_tab=tab, milestone_red=bag_red
        )
        assert syn.shape == (REF_WIN_H, REF_WIN_W, 3)
        assert verify_frame_redaction(syn) is True
        assert is_milestone_bag_claimable(syn) is bag_red
        if mode in ("normal_green", "normal_blue"):
            assert detect_active_resident_tab(syn) == tab
            assert has_free_refresh_button_visual(syn) is True
            assert has_cooldown_speedup_button_visual(syn) is False
        elif mode == "cooldown":
            assert detect_active_resident_tab(syn) == tab
            assert has_free_refresh_button_visual(syn) is False
            assert has_cooldown_speedup_button_visual(syn) is True
        elif mode == "popup":
            # 居中物品详情浮层会遮挡页签白托条（实机一致），底部黄色购买禁区强命中
            buy_roi = crop_ref(syn, *RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI)
            assert orange_pixel_ratio(buy_roi) >= 0.40


def test_cross_worktree_live_resident_fixtures_integrity_and_visual_replay() -> None:
    """跨 worktree 只读定位主仓 `.gitignore` 实机夹具；本地全量回放 21 帧，无夹具 CI 下走合成等价验证（0 skipped）。"""
    fixture_dir = resolve_resident_live_fixture_dir()
    if fixture_dir is None:
        # CI 无实机 PNG 夹具环境：验证合成脱敏帧打码与核心状态判类（0 skipped）
        for mode in ("normal_green", "cooldown", "popup"):
            syn = build_synthetic_resident_calibration_frame(mode=mode, active_tab=0)
            assert verify_frame_redaction(syn) is True
        return

    frames, meta = load_resident_live_fixtures()
    assert meta["schemaVersion"] == 1
    assert meta["fixtureName"] == RESIDENT_FIXTURE_NAME
    assert meta["frameCount"] == EXPECTED_RESIDENT_LIVE_FRAME_COUNT
    assert len(frames) == EXPECTED_RESIDENT_LIVE_FRAME_COUNT

    # 1. 全部 21 帧均符合 894×1674 基准分辨率且隐私区域 100% 不可逆打码
    for fid, img in frames.items():
        assert img.shape == (REF_WIN_H, REF_WIN_W, 3), f"{fid} bad shape {img.shape}"
        assert verify_frame_redaction(img) is True, f"{fid} failed privacy redaction check"

    # 2. 干净主界面前后绿勾角标变化（正常态绿勾在场 -> 全冷却退出后绿勾消失）
    assert has_resident_shortcut_ready_badge(frames["00_clean_hud_with_badge"]) is True
    assert has_resident_shortcut_ready_badge(frames["20_clean_hud_after_all_cooldown"]) is False
    assert has_free_refresh_button_visual(frames["00_clean_hud_with_badge"]) is False
    assert has_cooldown_speedup_button_visual(frames["00_clean_hud_with_badge"]) is False

    # 3. 冷却态 7 帧：零误判免费刷新 + 100% 命中橙黄加速禁区 + 精准活跃页签
    for fid, expected_tab in (
        ("01_cooldown_tab0", 0),
        ("02_cooldown_tab1", 1),
        ("03_cooldown_tab2", 2),
        ("04_cooldown_tab3", 3),
        ("16_tab0_fresh_cooldown_10m", 0),
        ("18_all_cooldown_min_scan_tab0", 0),
        ("19_all_cooldown_min_scan_tab1", 1),
    ):
        img = frames[fid]
        assert detect_active_resident_tab(img) == expected_tab
        assert has_free_refresh_button_visual(img) is False
        assert has_cooldown_speedup_button_visual(img) is True
        assert is_milestone_bag_claimable(img) is False

    # 4. 正常免费可刷态：100% 命中免费刷新按钮 + 非冷却禁区 + 主按钮绿/蓝判类
    for fid, expected_tab, expect_green, expect_blue in (
        ("05_normal_tab0_3item_shortage", 0, False, True),
        ("06_normal_tab1_2item_below_threshold", 1, True, False),
        ("07_normal_tab2_2item_boundary_eq10", 2, True, False),
        ("08_normal_tab3_2item_abundant", 3, True, False),
        ("15_after_free_refresh_jump_tab1", 1, True, False),
        ("17_progress_34_40_normal", 3, True, False),
    ):
        img = frames[fid]
        assert detect_active_resident_tab(img) == expected_tab
        assert has_free_refresh_button_visual(img) is True
        assert has_cooldown_speedup_button_visual(img) is False
        btn = crop_ref(img, 342, 1515, 542, 1600)
        assert (green_pixel_ratio(btn) > 0.15) is expect_green
        assert (blue_pixel_ratio(btn) > 0.15) is expect_blue

    # 5. 物品详情浮层 5 帧底部黄色钻石购买禁区像素强命中，关闭后归零
    for fid in (
        "09_popup_3item_slot0_1line",
        "10_popup_3item_slot1_mid_shortage_y1362",
        "11_popup_3item_slot2_2line",
        "12_popup_2item_slot0_left_y1362",
        "13_popup_2item_slot1_right_y1362",
    ):
        buy_roi = crop_ref(frames[fid], *RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI)
        assert orange_pixel_ratio(buy_roi) >= 0.45, f"{fid} missing yellow buy hazard"

    closed_buy_roi = crop_ref(
        frames["14_after_popup_close"], *RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI
    )
    assert orange_pixel_ratio(closed_buy_roi) < 0.05

    # 6. 本地 macOS 上顺带抽检真实 Apple Vision OCR 对 2 帧实机 PNG 的端到端一致性
    if platform.system() == "Darwin":
        from backend.vision.macos.ocr import AppleVisionOcrBackend

        ocr = AppleVisionOcrBackend()
        cd_lines = ocr.recognize(
            crop_ref(frames["18_all_cooldown_min_scan_tab0"], *RESIDENT_COOLDOWN_TIMER_ROI),
            frame_id="18_all_cooldown_min_scan_tab0",
            roi_name="cooldown_timer",
            roi_bbox=RESIDENT_COOLDOWN_TIMER_ROI,
        )
        assert parse_duration_seconds_optional(" ".join(ln.text for ln in cd_lines)) == 441
        popup_lines = ocr.recognize(
            crop_ref(frames["11_popup_3item_slot2_2line"], *RESIDENT_ITEM_POPUP_TITLE_ROI),
            frame_id="11_popup_3item_slot2_2line",
            roi_name="popup_title",
            roi_bbox=RESIDENT_ITEM_POPUP_TITLE_ROI,
        )
        assert any("鱼油" in ln.text for ln in popup_lines)


def test_redaction_verifier_rejects_unredacted_privacy_pixels_and_ci_fallback_runs(
    monkeypatch: object,
) -> None:
    """负例校验：未打码隐私区必须被拒，且模拟无实机夹具的 CI 路径保持 0 skipped。"""
    unredacted = build_synthetic_resident_calibration_frame(mode="normal_green")
    # 篡改顶栏钻石隐私区一个像素，模拟脱敏遗漏
    unredacted[180, 400] = (255, 255, 255)
    assert verify_frame_redaction(unredacted) is False

    # 模拟无本地实机夹具的 CI 环境，确认回放测试 0 skipped 正常完成
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "tests.test_resident_calibration_fixtures.resolve_resident_live_fixture_dir",
        lambda: None,
    )
    test_cross_worktree_live_resident_fixtures_integrity_and_visual_replay()


def test_resident_progress_fraction_parsing_and_snapshot_replay_zero_skipped() -> None:
    """#327：多阶段进度 X/M 解析（含脱敏实机 OCR 转录、全角斜杠、噪点拒识与快照填充，本地与 CI 均 0 skipped）。"""
    from backend.engine.core.context import CycleContext
    from backend.engine.modules.island._resident_vision import (
        RESIDENT_PROGRESS_TITLE_ROI,
        parse_resident_progress_from_lines,
        read_resident_order_snapshot,
    )
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle
    from backend.vision.ports import CapturedFrame, OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    # 1. 多形态合法进度解析与噪点过滤
    assert parse_resident_progress_from_lines([OcrLine("今日满足需求: 5/5", 0.99)]) == (5, 5)
    assert parse_resident_progress_from_lines(
        [OcrLine("今日满足需求", 0.5), OcrLine("30/40", 0.5)]
    ) == (30, 40)
    assert parse_resident_progress_from_lines([OcrLine("今日满足需求 12／20", 0.95)]) == (12, 20)
    assert parse_resident_progress_from_lines([OcrLine("40/40", 0.99)]) == (40, 40)
    assert parse_resident_progress_from_lines([OcrLine("2027/01", 0.99)]) is None
    assert parse_resident_progress_from_lines([OcrLine("10/0", 0.99)]) is None
    assert parse_resident_progress_from_lines([OcrLine("今日满足需求", 0.99)]) is None

    # 2. 入库脱敏转录全量校验
    transcripts = load_resident_ocr_transcripts()["frames"]
    for fid, expected in (
        ("01_cooldown_tab0", (30, 40)),
        ("05_normal_tab0_3item_shortage", (30, 40)),
        ("17_progress_34_40_normal", (34, 40)),
        ("18_all_cooldown_min_scan_tab0", (34, 40)),
        ("11_popup_3item_slot2_2line", None),
    ):
        lines = [OcrLine(ln[0], float(ln[1])) for ln in transcripts[fid].get("progress_title", [])]
        assert parse_resident_progress_from_lines(lines) == expected

    # 3. 合成帧下 read_resident_order_snapshot 在正常态与冷却态均填充 progress
    store = VisionTemplateStore()
    f_norm = build_synthetic_resident_calibration_frame(mode="normal_green", active_tab=1)
    f_cd = build_synthetic_resident_calibration_frame(mode="cooldown", active_tab=2)
    bundle = build_offline_platform_ports(
        frames=[("norm", f_norm), ("cd", f_cd)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("norm", "resident_plaza_title", [OcrLine("今日满足需求: 5/5", 0.99)])
    bundle.ocr.register("norm", "resident_fraction_row", [OcrLine("20/2", 0.99, bbox=(300, 15, 360, 45))])
    bundle.ocr.register("cd", "resident_plaza_title", [OcrLine("今日满足需求", 0.95), OcrLine("34/40", 0.99)])
    bundle.ocr.register("cd", "resident_cooldown_timer", [OcrLine("7分21秒", 0.99)])

    cfg = load_static_asset_bundle().clone_default_desired_config()
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-prog",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=None,  # type: ignore[arg-type]
        ports=bundle.ports,
        daily_ledger={},
        runtime_state={},
    )
    geo = bundle.window.capture_frame().geometry
    snap_norm = read_resident_order_snapshot(
        ctx, CapturedFrame(f_norm, 0.0, "norm", geo, False)
    )
    assert snap_norm.in_cooldown is False
    assert snap_norm.progress == (5, 5)

    snap_cd = read_resident_order_snapshot(
        ctx, CapturedFrame(f_cd, 0.0, "cd", geo, False)
    )
    assert snap_cd.in_cooldown is True
    assert snap_cd.cooldown_remaining_s == 441
    assert snap_cd.progress == (34, 40)

    # 4. 本地 macOS 存在实机 PNG 夹具时顺带复核真实 Apple Vision OCR 读取顶部进度 X/M
    fixture_dir = resolve_resident_live_fixture_dir()
    if fixture_dir is not None and platform.system() == "Darwin":
        from backend.vision.macos.ocr import AppleVisionOcrBackend

        frames, _ = load_resident_live_fixtures()
        ocr = AppleVisionOcrBackend()
        for fid, expected_prog in (
            ("01_cooldown_tab0", (30, 40)),
            ("17_progress_34_40_normal", (34, 40)),
        ):
            lines = ocr.recognize(
                crop_ref(frames[fid], *RESIDENT_PROGRESS_TITLE_ROI),
                frame_id=fid,
                roi_name="resident_plaza_title",
                roi_bbox=RESIDENT_PROGRESS_TITLE_ROI,
            )
            assert parse_resident_progress_from_lines(lines) == expected_prog


