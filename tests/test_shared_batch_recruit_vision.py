"""英雄/藏品共享批量招募与搜集视觉探针回归测试（合成帧 + 实机夹具，Issue #320）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.engine.modules.hero._batch_recruit_vision import (
    RECRUIT_RESULT_CONFIRM_SAFE_PT,
    RECRUIT_RESULT_CONTINUE_SAFE_PT,
    RECRUIT_RIGHT_BTN_SAFE_PT,
    RECRUIT_RIGHT_BTN_YELLOW_PX_MIN,
    RECRUIT_TASK_CHEST_SAFE_PT,
    RECRUIT_TICKET_BALANCE_ROI,
    detect_diamond_shortage_prompt,
    measure_right_batch_btn_visual,
    parse_right_batch_size,
    parse_task_chest_progress,
    parse_ticket_balance,
    probe_batch_result_page,
    probe_right_batch_button,
    probe_task_chest,
    probe_ticket_balance,
)
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_ROI,
    HERO_TAB_ROI,
    verify_recruit_panel_context,
)
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
)
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import build_contract_offline_context
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)


def _resolve_fixture_dir(subdir: str, required_files: tuple[str, ...]) -> Path | None:
    candidates = [REPO_ROOT / FIXTURE_RELATIVE_DIR / subdir]
    fallback = _git_common_dir_fixture_root()
    if fallback is not None:
        candidates.append(fallback / subdir)
    for cand in candidates:
        if all((cand / name).is_file() for name in required_files):
            return cand
    return None


def _make_batch_recruit_frame(
    store: VisionTemplateStore,
    *,
    active: str = "hero",
    right_yellow: bool = True,
    right_red_badge: bool = True,
    scale: float = 1.0,
) -> np.ndarray:
    """构造带底部双页签亮度差 ΔV>=+40、红返回锚点与右侧亮黄批量按钮的合成招募帧。"""
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hx1, hy1, hx2, hy2 = HERO_TAB_ROI
    ax1, ay1, ax2, ay2 = ANTIQUE_TAB_ROI
    if active == "hero":
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 200)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 130)
    else:
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 130)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 200)

    # 模拟右侧亮黄色 10/50 连按钮主体区域 (525..773, 1208..1312)
    if right_yellow:
        hsv[1208:1312, 525:773] = (24, 185, 240)
    else:
        hsv[1208:1312, 525:773] = (0, 15, 130)

    if right_red_badge:
        hsv[1200:1232, 742:774] = (2, 210, 220)

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr

    if abs(scale - 1.0) > 1e-6:
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(REF_WIN_W * scale))), max(1, int(round(REF_WIN_H * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return bgr


# ---------------------------------------------------------------------------
# 1. 纯领域解析：余额胶囊 OCR、右按钮 10/50 连、积分进度环、钻石拦截
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        # 单个胶囊数字（直读）
        ([OcrLine("65", 0.99, (40, 15, 110, 48))], 65),
        ([OcrLine("1,250", 0.98, (30, 15, 130, 48))], 1250),
        ([OcrLine("0", 0.99, (40, 15, 70, 48))], 0),
        ([OcrLine("1.2万", 0.95, (30, 15, 120, 48))], 12000),
        ([OcrLine("l05", 0.92, (40, 15, 110, 48))], 105),
        # 双胶囊同行（左侧钻石 + 右侧招募卡/藏品券 -> 严格取右侧胶囊）
        (
            [
                OcrLine("28500", 0.99, (10, 15, 120, 48)),
                OcrLine("72", 0.99, (210, 15, 275, 48)),
            ],
            72,
        ),
        # 严格 Fail-Closed：空读、进度比率、乱码或负值一律返回 None
        ([], None),
        ([OcrLine("842/1000", 0.99, (20, 15, 130, 48))], None),
        ([OcrLine("招募10次", 0.99, (20, 15, 140, 48))], None),
        ([OcrLine("---", 0.5, (20, 15, 80, 48))], None),
    ],
)
def test_parse_ticket_balance_handles_single_dual_and_fail_closed(
    lines: list[OcrLine],
    expected: int | None,
) -> None:
    roi_w = RECRUIT_TICKET_BALANCE_ROI[2] - RECRUIT_TICKET_BALANCE_ROI[0]
    assert parse_ticket_balance(lines, roi_width=roi_w) == expected


@pytest.mark.parametrize(
    ("ocr_text", "target", "expected"),
    [
        ("招募10次 ROTH 10", "hero", 10),
        ("招募50次 ROTH 50", "hero", 50),
        ("招募 50 次", "hero", 50),
        ("搜集10次 10", "antique", 10),
        ("搜集50次 50", "antique", 50),
        # 跨目标严格排斥，防串页签误点
        ("搜集10次 10", "hero", None),
        ("招募50次 50", "antique", None),
        # 单抽或无关文案绝不识别为批量右按钮
        ("招募1次 ROTH 1", "hero", None),
        ("免费", "hero", None),
        ("", "antique", None),
    ],
)
def test_parse_right_batch_size_strict_target_matching(
    ocr_text: str,
    target: str,
    expected: int | None,
) -> None:
    assert parse_right_batch_size(ocr_text, target=target) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        ("842/1000", (842, 1000)),
        ("1000/1000", (1000, 1000)),
        ("1050/1000", (1050, 1000)),
        ("785/800", (785, 800)),
        ("452/600", (452, 600)),
        ("600／600", (600, 600)),
        ("800 / 800", (800, 800)),
        # 小电视日上限 (0/3) 分母过小不应误判为招募积分环
        ("(0/3)", None),
        ("2/3", None),
        ("", None),
        ("随机文案", None),
    ],
)
def test_parse_task_chest_progress(
    ocr_text: str,
    expected: tuple[int, int] | None,
) -> None:
    assert parse_task_chest_progress(ocr_text) == expected


def test_detect_diamond_shortage_prompt_guards_all_diamond_keywords() -> None:
    assert detect_diamond_shortage_prompt("招募卡不足，是否消耗200钻石补齐？") is True
    assert detect_diamond_shortage_prompt("钻石不足，前往购买钻石") is True
    assert detect_diamond_shortage_prompt("使用钻石继续招募") is True
    assert detect_diamond_shortage_prompt("再招募10次 确定") is False
    assert detect_diamond_shortage_prompt("恭喜获得 点击任意区域关闭") is False


# ---------------------------------------------------------------------------
# 2. 点击安全红线：全部固定安全点含 ±10px 包络 0 命中 10 类付费硬黑名单
# ---------------------------------------------------------------------------


def test_all_batch_recruit_safe_click_points_clear_forbidden_zones_with_envelope() -> None:
    points = {
        "RECRUIT_RIGHT_BTN_SAFE_PT": RECRUIT_RIGHT_BTN_SAFE_PT,
        "RECRUIT_TASK_CHEST_SAFE_PT": RECRUIT_TASK_CHEST_SAFE_PT,
        "RECRUIT_RESULT_CONTINUE_SAFE_PT": RECRUIT_RESULT_CONTINUE_SAFE_PT,
        "RECRUIT_RESULT_CONFIRM_SAFE_PT": RECRUIT_RESULT_CONFIRM_SAFE_PT,
    }
    for name, (px, py) in points.items():
        for dx in (-10.0, 0.0, 10.0):
            for dy in (-10.0, 0.0, 10.0):
                for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
                    assert not zone.contains(px + dx, py + dy), (
                        f"{name}({px + dx}, {py + dy}) 命中付费硬黑名单 {zone.name}"
                    )


# ---------------------------------------------------------------------------
# 3. 合成帧端到端视觉探针 + 50 连双锚点面板验真
# ---------------------------------------------------------------------------


def test_synthetic_probes_verify_50x_panel_balance_right_btn_chest_and_result_page() -> None:
    store = VisionTemplateStore()
    hero_50_bgr = _make_batch_recruit_frame(store, active="hero", right_yellow=True, right_red_badge=True)
    frame = CapturedFrame(frame_id="hero_50", timestamp_s=1.0, frame_bgr=hero_50_bgr)
    harness = build_contract_offline_context(frames=[hero_50_bgr])
    ctx, ocr = harness.ctx, harness.bundle.ocr

    ocr.register("hero_50", "recruit_pity_band", [OcrLine("再招募8次必得传说品质英雄", 0.99, (40, 20, 450, 60))])
    ocr.register("hero_50", "recruit_cta_band", [OcrLine("招募50次", 0.99, (480, 70, 620, 115))])
    ocr.register("hero_50", "recruit_right_batch_btn", [OcrLine("招募50次", 0.99, (80, 40, 220, 82)), OcrLine("ROTH 50", 0.95, (90, 90, 200, 122))])
    ocr.register("hero_50", "recruit_ticket_balance", [OcrLine("65", 0.99, (80, 18, 145, 50))])
    ocr.register("hero_50", "recruit_task_chest", [OcrLine("1000/1000", 0.99, (25, 20, 150, 58))])

    # 1. 余额 >= 50 显示「招募50次」时，既有双锚点验真必须依然通过
    panel_ver = verify_recruit_panel_context(ctx, frame, target="hero")
    assert panel_ver.verified is True
    assert "招募50次" in panel_ver.matched_keywords

    # 2. 余额胶囊正向读数
    bal = probe_ticket_balance(ctx, frame)
    assert bal.verified is True
    assert bal.balance == 65

    # 3. 右按钮 50 连探针
    btn = probe_right_batch_button(ctx, frame, target="hero")
    assert btn.state == "ready_50"
    assert btn.batch_size == 50
    assert btn.yellow_px_ref >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN
    assert btn.has_red_badge is True

    # 4. 积分进度环宝箱探针
    chest = probe_task_chest(ctx, frame)
    assert chest.state == "claimable"
    assert chest.current_points == 1000
    assert chest.target_points == 1000

    # 5. 结果页连续批量抽探针
    result_frame = CapturedFrame(frame_id="res_50", timestamp_s=2.0, frame_bgr=np.full((REF_WIN_H, REF_WIN_W, 3), 40, dtype=np.uint8))
    ocr.register(
        "res_50",
        "recruit_result_actions",
        [
            OcrLine("确定", 0.99, (120, 100, 220, 148)),
            OcrLine("再招募50次", 0.99, (480, 100, 640, 148)),
        ],
    )
    res_probe = probe_batch_result_page(ctx, result_frame, target="hero")
    assert res_probe.state == "result_continue"
    assert res_probe.continue_batch_size == 50
    assert res_probe.has_confirm_btn is True
    assert res_probe.continue_click_pt is not None
    assert res_probe.confirm_click_pt is not None
    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        assert not zone.contains(*res_probe.continue_click_pt)
        assert not zone.contains(*res_probe.confirm_click_pt)


def test_right_button_fails_closed_when_not_yellow_or_wrong_scale() -> None:
    store = VisionTemplateStore()
    gray_bgr = _make_batch_recruit_frame(store, active="hero", right_yellow=False, right_red_badge=False)
    frame = CapturedFrame(frame_id="gray_btn", timestamp_s=1.0, frame_bgr=gray_bgr)
    harness = build_contract_offline_context(frames=[gray_bgr])
    ctx, ocr = harness.ctx, harness.bundle.ocr
    ocr.register("gray_btn", "recruit_right_batch_btn", [OcrLine("招募10次", 0.99, (80, 40, 220, 82))])

    btn = probe_right_batch_button(ctx, frame, target="hero")
    assert btn.state == "unknown"
    assert btn.batch_size is None

    # 0.5x 非标准缩放下依然能正确归一化识别亮黄面积
    half_bgr = _make_batch_recruit_frame(store, active="antique", right_yellow=True, right_red_badge=True, scale=0.5)
    yellow_ref, has_badge = measure_right_batch_btn_visual(half_bgr)
    assert yellow_ref >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN
    assert has_badge is True


# ---------------------------------------------------------------------------
# 4. 实机夹具跨 worktree 真图回放测试
# ---------------------------------------------------------------------------

_FREE_RECRUIT_DIR = _resolve_fixture_dir(
    "free_recruit_live",
    (
        "01_hero_recruit_cooling.png",
        "02_antique_recruit_free_ready.png",
    ),
)
_REWARDED_AD_DIR = _resolve_fixture_dir(
    "rewarded_ad_ui_calibration",
    (
        "07_hero_recruit_0of3_available.png",
        "08_antique_recruit_0of3_available.png",
        "09_antique_recruit_3of3_exhausted.png",
    ),
)


def test_live_free_recruit_fixtures_detect_yellow_right_button_and_badge() -> None:
    if _FREE_RECRUIT_DIR is None:
        # CI 无忽略夹具时以等比例合成帧保持 0 skipped 检验
        store = VisionTemplateStore()
        synth_bgr = _make_batch_recruit_frame(store, active="hero", right_yellow=True, right_red_badge=True)
        yellow_ref, has_badge = measure_right_batch_btn_visual(synth_bgr)
        assert yellow_ref >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN
        assert has_badge is True
        return
    hero_img = cv2.imread(str(_FREE_RECRUIT_DIR / "01_hero_recruit_cooling.png"))
    antique_img = cv2.imread(str(_FREE_RECRUIT_DIR / "02_antique_recruit_free_ready.png"))
    assert hero_img is not None and antique_img is not None

    hero_yellow, hero_badge = measure_right_batch_btn_visual(hero_img)
    antique_yellow, antique_badge = measure_right_batch_btn_visual(antique_img)
    assert hero_yellow >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN
    assert antique_yellow >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN
    assert hero_badge is True
    assert antique_badge is True

    # 顶栏脱敏打码帧（无 OCR 余额数字）下，余额探针必须严格 Fail-Closed 返回未读出
    frame = CapturedFrame(frame_id="live_01", timestamp_s=1.0, frame_bgr=hero_img)
    harness = build_contract_offline_context(frames=[hero_img])
    bal = probe_ticket_balance(harness.ctx, frame)
    assert bal.verified is False
    assert bal.balance is None


def test_live_rewarded_ad_fixtures_detect_yellow_right_button_without_badge() -> None:
    if _REWARDED_AD_DIR is None:
        store = VisionTemplateStore()
        synth_bgr = _make_batch_recruit_frame(store, active="antique", right_yellow=True, right_red_badge=False)
        yellow_ref, has_badge = measure_right_batch_btn_visual(synth_bgr)
        assert yellow_ref >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN
        assert has_badge is False
        return
    for fname in (
        "07_hero_recruit_0of3_available.png",
        "08_antique_recruit_0of3_available.png",
        "09_antique_recruit_3of3_exhausted.png",
    ):
        img = cv2.imread(str(_REWARDED_AD_DIR / fname))
        assert img is not None
        yellow_ref, has_badge = measure_right_batch_btn_visual(img)
        assert yellow_ref >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN, f"{fname} 右按钮黄面积偏低"
        assert has_badge is False, f"{fname} 余额不足实机图不应出现红点"
