"""居民订单专属视觉原语、实机标定 ROI 坐标、活跃页签识别与里程碑宝箱检测（ADR-0038）。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island._supply_helpers import parse_duration_seconds_optional
from backend.engine.modules.island._vision_helpers import (
    ocr_roi,
    post_click_settle_s as _settle_s,
    require_ports,
)
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import (
    green_pixel_ratio,
    has_red_numerator,
    parse_fraction,
)
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.resident_safety import (
    RESIDENT_COOLDOWN_HINT_ROI,
    RESIDENT_COOLDOWN_ORANGE_THRESHOLD,
    RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
    RESIDENT_COOLDOWN_TIMER_ROI,
    RESIDENT_HEADER_ROI,
    RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
    RESIDENT_ITEM_POPUP_BUY_ORANGE_THRESHOLD,
    RESIDENT_PROGRESS_TITLE_ROI,
    RESIDENT_REFRESH_BRIGHT_BLUE_THRESHOLD,
    RESIDENT_REFRESH_BTN_PT,
    RESIDENT_REFRESH_BTN_ROI,
    RESIDENT_REFRESH_LABEL_ROI,
    RESIDENT_REFRESH_WHITE_ARROW_THRESHOLD,
    RESIDENT_SUBMIT_BTN_ROI,
    bright_blue_pixel_ratio,
    has_cooldown_speedup_button_visual,
    has_free_refresh_button_visual,
    has_resident_item_popup_visual,
    orange_pixel_ratio,
    white_pixel_ratio,
)

# ---------------------------------------------------------------------------
# 居民订单专属 ROI 与安全点击坐标（基准 894×1674；已知物品 0 点击，未知物品仅一次性安全点查图标底缘 y=1362，100% 避开 10 类付费硬黑名单）
# ---------------------------------------------------------------------------

RESIDENT_SHORTCUT_PT: tuple[float, float] = (65.0, 1125.0)
RESIDENT_SHORTCUT_BADGE_ROI: tuple[int, int, int, int] = (75, 1068, 122, 1118)
RESIDENT_SHORTCUT_BADGE_GREEN_THRESHOLD: float = 0.08

# 顶部「今日满足需求：X/Y」进度区与外卖袋里程碑宝箱区（y ≈ 645..755）
RESIDENT_MILESTONE_BAG_ROI: tuple[int, int, int, int] = (460, 645, 595, 755)
RESIDENT_MILESTONE_BAG_PT: tuple[float, float] = (520.0, 705.0)
RESIDENT_MILESTONE_RED_THRESHOLD: float = 0.08

# 兼容旧符号导出，实际进场验真以 RESIDENT_PROGRESS_TITLE_ROI + RESIDENT_HEADER_ROI 为准
RESIDENT_PLAZA_TITLE_ROI: tuple[int, int, int, int] = RESIDENT_PROGRESS_TITLE_ROI
RESIDENT_SLOT_COUNT_ROI: tuple[int, int, int, int] = (62, 1188, 818, 1250)

# 4 位固定并排居民头像页签中心与顶部白托条（用于零点击判定当前选中页签）
RESIDENT_TAB_PTS: tuple[tuple[float, float], ...] = (
    (150.0, 855.0),
    (350.0, 855.0),
    (545.0, 855.0),
    (740.0, 855.0),
)
RESIDENT_TAB_STRIP_ROIS: tuple[tuple[int, int, int, int], ...] = (
    (60, 762, 240, 776),
    (260, 762, 440, 776),
    (455, 762, 635, 776),
    (650, 762, 830, 776),
)

# 需求物品图标行与「拥有/需求」单行分数区
RESIDENT_FRACTION_ROW_ROI: tuple[int, int, int, int] = (100, 1370, 780, 1435)
RESIDENT_ITEM_XS_BY_COUNT: dict[int, tuple[int, ...]] = {
    1: (431,),
    2: (330, 531),
    3: (231, 431, 631),
}
RESIDENT_ICON_CY = 1320

# 底部主按钮（绿「满足TA」 / 蓝「获取物品」）
# 点击右半区 (505, 1557)，严格避开 factory_auto_produce_vip (x2=480) 与 resident_active_refresh (x1=730)
RESIDENT_SUBMIT_BTN_PT: tuple[float, float] = (505.0, 1557.0)
RESIDENT_ICON_HALF_SIZE: int = 64
RESIDENT_RGBA_MIN_SIMILARITY: float = 0.72
RESIDENT_RGBA_MIN_MARGIN: float = 0.08
RESIDENT_TEMPLATE_CCOEFF_MIN: float = 0.45
RESIDENT_COOLDOWN_WAKE_BUFFER_MS: int = 10_000

# ---------------------------------------------------------------------------
# ADR-0038 / #325 实机标定基线（21 帧脱敏样本 resident_order_live，基准 894×1674）
# （免费刷新与冷却禁区坐标已单源上移至 `backend.vision.resident_safety` 并在此复导出）
# ---------------------------------------------------------------------------

# 未知物品图标一次性安全点查与物品详情浮层标定（1/2/3 件槽位均水平居中固定，底边固定 y≈1240）
# 图标底缘 y=1362 严格位于 Layer C `shortage_modal_buy_diamond` (y2=1350) 下方 +12px，0 命中 10 类黑名单
RESIDENT_ITEM_INSPECT_CLICK_Y: float = 1362.0
RESIDENT_ITEM_INSPECT_CLICK_RADIUS_PX: float = 4.0
RESIDENT_ITEM_POPUP_FRAME_ROI: tuple[int, int, int, int] = (120, 690, 774, 1245)
# 顶部官方中文名区（含紧邻 `拥有: N` 作为 Apple Vision 文本基线，5/5 零杂字命中 1/2 行描述浮层）
RESIDENT_ITEM_POPUP_TITLE_ROI: tuple[int, int, int, int] = (285, 730, 740, 910)
# 浮层底部绿色「前往获取」避让区与底部危险带（黄色钻石购买禁区由 resident_safety 单源导出）
RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI: tuple[int, int, int, int] = (475, 1086, 705, 1208)
RESIDENT_ITEM_POPUP_BOTTOM_HAZARD_ROI: tuple[int, int, int, int] = (120, 1080, 774, 1220)
# 浮层外上方安全关闭空白区（实测 5/5 一击关闭且远离全部 10 类黑名单与弹窗顶部）
RESIDENT_ITEM_POPUP_DISMISS_PT: tuple[float, float] = (447.0, 500.0)

_FRACTION_TOKEN_RE = re.compile(r"(\d[\d,，]*)\s*[/／]\s*(\d[\d,，]*)")


def resident_item_icon_roi(cx: int) -> tuple[int, int, int, int]:
    """根据居民订单槽位中心横坐标返回 128×128 图标裁剪 ROI（基准 894×1674）。"""
    half = RESIDENT_ICON_HALF_SIZE
    return (int(cx) - half, RESIDENT_ICON_CY - half, int(cx) + half, RESIDENT_ICON_CY + half)


def identify_resident_item_in_roi(
    ports: object,
    frame_bgr: np.ndarray,
    icon_roi: tuple[int, int, int, int],
) -> str | None:
    """采用透明底 RGBA 跨底色匹配识别居民面板物品图标（对齐贸易港口）。

    - 4 通道透明底模板（`alpha_mask is not None`）经 `OpenCVVisionPipeline` Alpha 掩码多尺度
      `TM_CCOEFF_NORMED` 配合 `threshold=0.72` 与 `min_margin=0.08` 直接裁决，0 点击跨浅灰白/浅紫底命中；
    - 仅对旧式无透明通道 3 通道模板保留中心 70% 核 `TM_CCOEFF_NORMED >= 0.45` 二次防误匹配；
    - 模板库未收录的物品或无关图形安全返回 `None`。
    """
    vision = getattr(ports, "vision", None)
    if vision is None:
        return None
    try:
        match = vision.identify_item_in_roi(
            frame_bgr,
            icon_roi,
            panel="resident",
            threshold=RESIDENT_RGBA_MIN_SIMILARITY,
            min_margin=RESIDENT_RGBA_MIN_MARGIN,
        )
    except TypeError:
        match = vision.identify_item_in_roi(frame_bgr, icon_roi, panel="resident")
    if match is None or not getattr(match, "matched", True) or not match.item_name:
        return None
    store = getattr(vision, "template_store", None)
    if store is None or not hasattr(store, "get_item_template"):
        return match.item_name
    try:
        tpl_entry = store.get_item_template(match.item_name)
    except Exception:
        return match.item_name
    if getattr(tpl_entry, "alpha_mask", None) is not None:
        return match.item_name
    tpl_bgr = getattr(tpl_entry, "image_bgr", None)
    if tpl_bgr is None or tpl_bgr.size == 0 or tpl_bgr.ndim != 3:
        return match.item_name
    th, tw = tpl_bgr.shape[:2]
    my, mx = int(round(th * 0.15)), int(round(tw * 0.15))
    core = tpl_bgr[my : th - my, mx : tw - mx]
    if core.size == 0:
        return match.item_name
    scale = float(getattr(match, "scale", 0.85) or 0.85)
    sw = max(4, int(round(core.shape[1] * scale)))
    sh = max(4, int(round(core.shape[0] * scale)))
    roi_bgr = crop_ref(frame_bgr, *icon_roi)
    if roi_bgr is None or roi_bgr.shape[0] < sh or roi_bgr.shape[1] < sw:
        return None
    scaled_core = cv2.resize(core, (sw, sh), interpolation=cv2.INTER_AREA)
    res = cv2.matchTemplate(roi_bgr, scaled_core, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    if not np.isfinite(float(max_val)) or float(max_val) < RESIDENT_TEMPLATE_CCOEFF_MIN:
        return None
    return match.item_name


def _identify_verified_resident_item(
    ports: object,
    frame_bgr: np.ndarray,
    icon_roi: tuple[int, int, int, int],
) -> str | None:
    """向后兼容别名：委托 `identify_resident_item_in_roi`。"""
    return identify_resident_item_in_roi(ports, frame_bgr, icon_roi)


@dataclass(frozen=True)
class ResidentOrderSnapshot:
    """居民订单面板当前页签的结构化视觉快照。"""

    items: tuple[tuple[str | None, int | None, int | None, bool], ...]
    green_btn: bool
    blue_btn: bool
    active_tab: int | None
    progress: tuple[int, int] | None = None
    in_cooldown: bool = False
    cooldown_remaining_s: int | None = None
    item_xs: tuple[int, ...] = ()

    def signature(self) -> tuple[object, ...]:
        return (
            self.items,
            self.green_btn,
            self.blue_btn,
            self.active_tab,
            self.in_cooldown,
        )


def blue_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内亮蓝按钮像素占比（用于识别缺货态蓝色「获取物品」按钮）。"""
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 80, 80]), np.array([130, 255, 255]))
    return float((mask > 0).mean())


def red_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内高饱和亮红像素占比（用于识别顶部外卖袋里程碑宝箱可领红态与红感叹号）。"""
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 120, 100]), np.array([12, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([168, 120, 100]), np.array([179, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)
    return float((mask > 0).mean())


def detect_active_resident_tab(frame_bgr: np.ndarray) -> int | None:
    """通过 4 个页签顶部浅灰白底托亮度差零点击判定当前选中居民槽位（0..3）。

    实机选中态亮度约 183、未选中态约 74；合成纯色测试帧各槽位亮度一致时返回 `None`。
    """
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return None
    means: list[tuple[float, int]] = []
    for idx, roi in enumerate(RESIDENT_TAB_STRIP_ROIS):
        crop = crop_ref(frame_bgr, *roi)
        if crop is None or crop.size == 0:
            return None
        means.append((float(crop.mean()), idx))
    means.sort(reverse=True)
    best_val, best_idx = means[0]
    second_val = means[1][0]
    if best_val >= 140.0 and (best_val - second_val) >= 35.0:
        return best_idx
    return None


def is_milestone_bag_claimable(frame_bgr: np.ndarray) -> bool:
    """判定顶部 `? Take Away` 里程碑外卖袋是否呈可领取高饱和红态（含红感叹号）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    roi = crop_ref(frame_bgr, *RESIDENT_MILESTONE_BAG_ROI)
    return red_pixel_ratio(roi) >= RESIDENT_MILESTONE_RED_THRESHOLD


def has_resident_shortcut_ready_badge(hud_frame_bgr: np.ndarray) -> bool:
    """零点击检测干净 HUD 左侧居民广场快捷图标右上角亮绿勾角标。"""
    if hud_frame_bgr is None or hud_frame_bgr.size == 0:
        return False
    roi = crop_ref(hud_frame_bgr, *RESIDENT_SHORTCUT_BADGE_ROI)
    return green_pixel_ratio(roi) >= RESIDENT_SHORTCUT_BADGE_GREEN_THRESHOLD


def resident_submit_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    """点击「满足TA」后的落稳等待（实机 >=0.9s 越过 EXP/金币飞字与新订单刷新；离线测试随 settle_s 置 0）。"""
    wait_s = _settle_s(ctx)
    if wait_s <= 0.0:
        return 0.0
    return max(wait_s, 0.9)


def parse_resident_progress_from_lines(
    lines: Sequence[OcrLine],
) -> tuple[int, int] | None:
    """从顶部进度区 OCR 文本行中解析多阶段进度 `(X, M)`（兼容全角斜杠，过滤超范围噪点）。"""
    for line in lines:
        raw_text = str(getattr(line, "text", "") or "").replace("／", "/")
        frac = parse_fraction(raw_text)
        if frac is None:
            continue
        x, m = frac
        if 0 <= x <= 200 and 1 <= m <= 200:
            return x, m
    return None


def parse_resident_progress_fraction(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> tuple[int, int] | None:
    """从顶部「今日满足需求：X/M」读取当前进度分数（OCR 模糊时安全返回 None）。"""
    lines = ocr_roi(
        ctx, frame, RESIDENT_PROGRESS_TITLE_ROI, roi_name="resident_plaza_title"
    )
    return parse_resident_progress_from_lines(lines)


def _snap_slot_x(cx_ref: float, total_count: int, fallback_idx: int) -> int:
    canonical = RESIDENT_ITEM_XS_BY_COUNT.get(total_count)
    if canonical is not None:
        nearest = min(canonical, key=lambda cx: abs(cx - cx_ref))
        if abs(nearest - cx_ref) <= 60.0:
            return nearest
        if 0 <= fallback_idx < len(canonical):
            return canonical[fallback_idx]
    return int(round(max(120.0, min(770.0, cx_ref))))


def read_resident_cooldown_remaining_s(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> int | None:
    """从居民槽位刷新冷却倒计时区 `RESIDENT_COOLDOWN_TIMER_ROI` 解析剩余秒数（不可读返回 None）。"""
    lines = ocr_roi(
        ctx,
        frame,
        RESIDENT_COOLDOWN_TIMER_ROI,
        roi_name="resident_cooldown_timer",
    )
    text = " ".join(str(ln.text or "").strip() for ln in lines if str(ln.text or "").strip())
    secs = parse_duration_seconds_optional(text)
    if secs is None or secs < 0:
        return None
    return int(secs)


def detect_resident_cooldown_slot(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    green_btn: bool | None = None,
    blue_btn: bool | None = None,
) -> tuple[bool, int | None]:
    """判定当前居民页签是否处于刷新冷却态，并尽力读取剩余冷却秒数（严格 0 点击）。"""
    has_refresh_btn = has_free_refresh_button_visual(frame.frame_bgr)
    if has_cooldown_speedup_button_visual(frame.frame_bgr) and not has_refresh_btn:
        return True, read_resident_cooldown_remaining_s(ctx, frame)

    if green_btn is None or blue_btn is None:
        btn_roi = crop_ref(frame.frame_bgr, *RESIDENT_SUBMIT_BTN_ROI)
        green_btn = green_pixel_ratio(btn_roi) > 0.15
        blue_btn = blue_pixel_ratio(btn_roi) > 0.15

    if green_btn or blue_btn or has_refresh_btn:
        return False, None

    hint_lines = ocr_roi(
        ctx, frame, RESIDENT_COOLDOWN_HINT_ROI, roi_name="resident_cooldown_hint"
    )
    hint_text = " ".join(str(ln.text or "").strip() for ln in hint_lines)
    speedup_lines = ocr_roi(
        ctx,
        frame,
        RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
        roi_name="resident_cooldown_speedup",
    )
    speedup_text = " ".join(str(ln.text or "").strip() for ln in speedup_lines)
    if any(tok in hint_text for tok in ("协商", "倒计时", "冷却")) or "立即完成" in speedup_text:
        return True, read_resident_cooldown_remaining_s(ctx, frame)
    return False, None


def read_resident_order_snapshot(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> ResidentOrderSnapshot:
    """零点击识别当前居民订单全部槽位的 `<拥有>/<需求>`、红字缺货态、按钮颜色、冷却态与选中页签。

    优先识别刷新冷却态避免误扫；正常单优先单次整行 OCR `RESIDENT_FRACTION_ROW_ROI`
    （零重叠、1 次 OCR 读齐 1~3 项）；若离线单测未注册 `resident_fraction_row`，
    自动回退 `resident_slot_count` + `resident_slot_{i}` 兼容路径。
    """
    ports = require_ports(ctx)
    btn_roi = crop_ref(frame.frame_bgr, *RESIDENT_SUBMIT_BTN_ROI)
    green_btn = green_pixel_ratio(btn_roi) > 0.15
    blue_btn = blue_pixel_ratio(btn_roi) > 0.15
    active_tab = detect_active_resident_tab(frame.frame_bgr)
    progress = parse_resident_progress_fraction(ctx, frame)

    in_cooldown, cooldown_remaining_s = detect_resident_cooldown_slot(
        ctx,
        frame,
        green_btn=green_btn,
        blue_btn=blue_btn,
    )
    if in_cooldown:
        return ResidentOrderSnapshot(
            items=(),
            green_btn=False,
            blue_btn=False,
            active_tab=active_tab,
            progress=progress,
            in_cooldown=True,
            cooldown_remaining_s=cooldown_remaining_s,
        )

    parsed: list[tuple[str | None, int | None, int | None, bool]] = []
    parsed_xs: list[int] = []

    row_lines = ocr_roi(
        ctx, frame, RESIDENT_FRACTION_ROW_ROI, roi_name="resident_fraction_row"
    )
    row_tokens: list[tuple[float, int | None, int, int]] = []
    for line_idx, line in enumerate(row_lines):
        matches = list(_FRACTION_TOKEN_RE.finditer(line.text or ""))
        if not matches:
            continue
        bbox = line.bbox
        if bbox is not None and len(matches) == 1:
            x_center_ref = float(RESIDENT_FRACTION_ROW_ROI[0]) + (float(bbox[0]) + float(bbox[2])) / 2.0
            row_tokens.append(
                (
                    x_center_ref,
                    int(round(x_center_ref)),
                    int(matches[0].group(1).replace(",", "").replace("，", "")),
                    int(matches[0].group(2).replace(",", "").replace("，", "")),
                )
            )
        else:
            base_x = (
                float(RESIDENT_FRACTION_ROW_ROI[0]) + float(bbox[0])
                if bbox is not None
                else float(line_idx * 200)
            )
            for m_idx, m in enumerate(matches):
                row_tokens.append(
                    (
                        base_x + m_idx * 50.0,
                        None,
                        int(m.group(1).replace(",", "").replace("，", "")),
                        int(m.group(2).replace(",", "").replace("，", "")),
                    )
                )

    if 1 <= len(row_tokens) <= 3:
        row_tokens.sort(key=lambda t: t[0])
        count = len(row_tokens)
        xs_canon = RESIDENT_ITEM_XS_BY_COUNT[count]
        for idx, (_x_sort, cx_ref, owned, need) in enumerate(row_tokens):
            sx = (
                _snap_slot_x(float(cx_ref), count, idx)
                if cx_ref is not None
                else xs_canon[idx]
            )
            icon_roi = resident_item_icon_roi(sx)
            item_name = identify_resident_item_in_roi(ports, frame.frame_bgr, icon_roi)
            frac_box = (sx - 65, 1378, sx + 65, 1428)
            red = has_red_numerator(crop_ref(frame.frame_bgr, *frac_box))
            parsed.append((item_name, owned, need, red))
            parsed_xs.append(sx)
    else:
        cnt_lines = ocr_roi(
            ctx, frame, RESIDENT_SLOT_COUNT_ROI, roi_name="resident_slot_count"
        )
        cnt_text = "".join(line.text.strip() for line in cnt_lines)
        slot_count: int | None = None
        if cnt_text.isdigit() and int(cnt_text) in RESIDENT_ITEM_XS_BY_COUNT:
            slot_count = int(cnt_text)

        if slot_count is None:
            for candidate in (3, 2, 1):
                xs_probe = RESIDENT_ITEM_XS_BY_COUNT[candidate]
                probe = ocr_roi(
                    ctx,
                    frame,
                    (xs_probe[0] - 45, 1378, xs_probe[0] + 45, 1428),
                    roi_name="resident_slot_0",
                )
                if any(parse_fraction(line.text) is not None for line in probe):
                    slot_count = candidate
                    break
            if slot_count is None:
                slot_count = 1

        xs = RESIDENT_ITEM_XS_BY_COUNT[slot_count]
        for idx, sx in enumerate(xs):
            icon_roi = resident_item_icon_roi(sx)
            item_name = identify_resident_item_in_roi(ports, frame.frame_bgr, icon_roi)
            frac_box = (sx - 65, 1378, sx + 65, 1428)
            frac_lines = ocr_roi(ctx, frame, frac_box, roi_name=f"resident_slot_{idx}")
            frac = parse_fraction("".join(line.text for line in frac_lines))
            red = has_red_numerator(crop_ref(frame.frame_bgr, *frac_box))
            owned = frac[0] if frac is not None else None
            need = frac[1] if frac is not None else None
            parsed.append((item_name, owned, need, red))
            parsed_xs.append(sx)

    return ResidentOrderSnapshot(
        items=tuple(parsed),
        green_btn=green_btn,
        blue_btn=blue_btn,
        active_tab=active_tab,
        progress=progress,
        item_xs=tuple(parsed_xs),
    )


__all__ = [
    "RESIDENT_COOLDOWN_HINT_ROI",
    "RESIDENT_COOLDOWN_ORANGE_THRESHOLD",
    "RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI",
    "RESIDENT_COOLDOWN_TIMER_ROI",
    "RESIDENT_COOLDOWN_WAKE_BUFFER_MS",
    "RESIDENT_FRACTION_ROW_ROI",
    "RESIDENT_HEADER_ROI",
    "RESIDENT_ICON_CY",
    "RESIDENT_ICON_HALF_SIZE",
    "RESIDENT_ITEM_INSPECT_CLICK_RADIUS_PX",
    "RESIDENT_ITEM_INSPECT_CLICK_Y",
    "RESIDENT_ITEM_POPUP_BOTTOM_HAZARD_ROI",
    "RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI",
    "RESIDENT_ITEM_POPUP_BUY_ORANGE_THRESHOLD",
    "RESIDENT_ITEM_POPUP_DISMISS_PT",
    "RESIDENT_ITEM_POPUP_FRAME_ROI",
    "RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI",
    "RESIDENT_ITEM_POPUP_TITLE_ROI",
    "RESIDENT_ITEM_XS_BY_COUNT",
    "RESIDENT_MILESTONE_BAG_PT",
    "RESIDENT_MILESTONE_BAG_ROI",
    "RESIDENT_MILESTONE_RED_THRESHOLD",
    "RESIDENT_PLAZA_TITLE_ROI",
    "RESIDENT_PROGRESS_TITLE_ROI",
    "RESIDENT_REFRESH_BRIGHT_BLUE_THRESHOLD",
    "RESIDENT_REFRESH_BTN_PT",
    "RESIDENT_REFRESH_BTN_ROI",
    "RESIDENT_REFRESH_LABEL_ROI",
    "RESIDENT_REFRESH_WHITE_ARROW_THRESHOLD",
    "RESIDENT_RGBA_MIN_MARGIN",
    "RESIDENT_RGBA_MIN_SIMILARITY",
    "RESIDENT_SHORTCUT_BADGE_GREEN_THRESHOLD",
    "RESIDENT_SHORTCUT_BADGE_ROI",
    "RESIDENT_SHORTCUT_PT",
    "RESIDENT_SLOT_COUNT_ROI",
    "RESIDENT_SUBMIT_BTN_PT",
    "RESIDENT_SUBMIT_BTN_ROI",
    "RESIDENT_TAB_PTS",
    "RESIDENT_TAB_STRIP_ROIS",
    "ResidentOrderSnapshot",
    "blue_pixel_ratio",
    "bright_blue_pixel_ratio",
    "detect_active_resident_tab",
    "detect_resident_cooldown_slot",
    "has_cooldown_speedup_button_visual",
    "has_free_refresh_button_visual",
    "has_resident_item_popup_visual",
    "has_resident_shortcut_ready_badge",
    "identify_resident_item_in_roi",
    "is_milestone_bag_claimable",
    "orange_pixel_ratio",
    "parse_resident_progress_fraction",
    "parse_resident_progress_from_lines",
    "read_resident_cooldown_remaining_s",
    "read_resident_order_snapshot",
    "red_pixel_ratio",
    "resident_item_icon_roi",
    "resident_submit_settle_s",
    "white_pixel_ratio",
]
