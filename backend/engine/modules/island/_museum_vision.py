"""博物馆探宝（`island.museum:explore`）实机视觉常量、状态观测与弹窗辅助。

坐标基准：894×1674 归一化参考帧（全部直接点击点严格避开 10 类高危付费硬黑名单）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Sequence

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    raise_if_interrupted,
    safe_click,
    safe_drag,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# 基准 894×1674 导航、面板与交互坐标（零重叠 10 类付费硬黑名单）
# ---------------------------------------------------------------------------

# 从装备厂复位中心（EQUIP_SHORTCUT_PT + 红返回）出发，对角向南偏东平移两次，
# 让博物馆主体稳稳停在屏幕中央安全区（避开左侧快捷栏 x<135 与右侧商城列 x>=755）。
MUSEUM_PAN_START_PT: tuple[float, float] = (460.0, 1180.0)
MUSEUM_PAN_END_PT: tuple[float, float] = (410.0, 500.0)
MUSEUM_PAN_DRAG_COUNT: int = 2

# 居中后博物馆建筑主体默认点击点及左右抗漂移备选点（均位于安全区 x=240..620, y=580..920）
MUSEUM_BUILDING_DEFAULT_PT: tuple[float, float] = (420.0, 775.0)
MUSEUM_BUILDING_FALLBACK_PTS: tuple[tuple[float, float], ...] = (
    (315.0, 785.0),
    (530.0, 770.0),
)
MUSEUM_BUILDING_SEARCH_ROI: tuple[int, int, int, int] = (140, 380, 740, 1020)

# 博物馆展厅底部右侧「寻宝」入口按钮（位于 resident_active_refresh x>=730 左侧安全区）
MUSEUM_HALL_FOOTER_ROI: tuple[int, int, int, int] = (560, 1450, 880, 1650)
MUSEUM_HALL_EXPLORE_BTN_PT: tuple[float, float] = (680.0, 1555.0)

# 「探险寻宝」主地图界面验真 ROI（顶栏标题 + 左下「探险小队」文字区）
MUSEUM_EXPLORE_TITLE_ROI: tuple[int, int, int, int] = (0, 88, 360, 210)
MUSEUM_EXPLORE_TRAY_LABEL_ROI: tuple[int, int, int, int] = (480, 1310, 620, 1465)

# 左下「探险小队」3 个槽位（2026-12-19 23:14 实测校准：y=1215..1475 完整覆盖居中「空闲」与底部「已完成 / HH:MM:SS」）
MUSEUM_TEAM_SLOT_ROIS: tuple[tuple[int, int, int, int], ...] = (
    (15, 1215, 190, 1475),
    (190, 1215, 360, 1475),
    (360, 1215, 535, 1475),
)
# 槽位 1/2 位于 x<315 安全区；槽位 3 (x=445) 取下半部 y=1368 严格避开 shortage_modal_buy_diamond (y2=1350)
MUSEUM_TEAM_SLOT_CENTERS: tuple[tuple[float, float], ...] = (
    (105.0, 1310.0),
    (275.0, 1310.0),
    (445.0, 1368.0),
)

# 8 张探险地图在「探险寻宝」大地图上的实测卡片中心点与倒计时完整 ROI（全量严格避开 10 类付费黑名单）
MUSEUM_MAP_NODES: tuple[tuple[int, str, tuple[float, float], tuple[int, int, int, int]], ...] = (
    (1, "旧灯塔瞭望台", (330.0, 385.0), (230, 290, 430, 565)),
    (2, "地图2", (630.0, 495.0), (535, 400, 725, 675)),
    (3, "地图3", (432.0, 690.0), (340, 595, 525, 865)),
    (4, "地图4", (195.0, 855.0), (105, 760, 290, 1030)),
    (5, "地图5", (698.0, 905.0), (605, 810, 790, 1080)),
    (6, "地图6", (412.0, 1020.0), (320, 925, 505, 1195)),
    (7, "地图7", (205.0, 1265.0), (115, 1185, 300, 1395)),
    (8, "地图8", (602.0, 1265.0), (465, 1185, 645, 1395)),
)

# 地图详情弹窗 ROI 与安全关闭空白点（零重叠 factory_auto_produce_vip / right_shop_and_packs_col）
MUSEUM_MAP_DETAIL_TITLE_ROI: tuple[int, int, int, int] = (140, 210, 740, 325)
MUSEUM_MAP_DETAIL_ACTION_ROI: tuple[int, int, int, int] = (45, 1160, 845, 1460)
MUSEUM_MODAL_SAFE_DISMISS_PT: tuple[float, float] = (560.0, 1545.0)
MUSEUM_CONGRATS_ROI: tuple[int, int, int, int] = (140, 240, 760, 1260)

# 实机标定（2026-12-19 23:14 实测）：三类弹窗底部按钮的安全下半部点击坐标
# 严格避开黑名单 shortage_modal_buy_diamond (315..585, 1215..1350)，全部落于 y=1365..1378 安全区！
MUSEUM_COMPLETE_CLAIM_BTN_PT: tuple[float, float] = (447.0, 1372.0)
MUSEUM_FORM_TEAM_BTN_PT: tuple[float, float] = (447.0, 1365.0)
MUSEUM_START_EXPLORE_BTN_PT: tuple[float, float] = (447.0, 1378.0)

# 「探险完成!」结算层与「组建小队」弹窗实机 ROI
MUSEUM_COMPLETE_BANNER_ROI: tuple[int, int, int, int] = (140, 210, 740, 365)
MUSEUM_COMPLETE_CLAIM_BTN_ROI: tuple[int, int, int, int] = (280, 1280, 620, 1425)
MUSEUM_FORM_TEAM_TITLE_ROI: tuple[int, int, int, int] = (240, 265, 650, 385)
MUSEUM_FORM_TEAM_HERO_ROI: tuple[int, int, int, int] = (60, 690, 520, 775)
MUSEUM_FORM_TEAM_SUPPLIES_ROI: tuple[int, int, int, int] = (140, 1060, 750, 1175)
MUSEUM_FORM_TEAM_START_BTN_ROI: tuple[int, int, int, int] = (280, 1285, 620, 1430)

# 兼容别名（保持导出向后兼容）
MUSEUM_DETAIL_PRIMARY_BTN_PT: tuple[float, float] = MUSEUM_FORM_TEAM_BTN_PT
MUSEUM_DISPATCH_AUTO_FILL_PT: tuple[float, float] = MUSEUM_FORM_TEAM_BTN_PT
MUSEUM_DISPATCH_CONFIRM_PT: tuple[float, float] = MUSEUM_START_EXPLORE_BTN_PT

# 默认 4 小时循环冷却、缺料（订单不满足）5 分钟重试冷却与实测返航缓冲
MUSEUM_DEFAULT_CYCLE_MS: int = 4 * 3600 * 1000
MUSEUM_SHORTAGE_RETRY_MS: int = 5 * 60 * 1000
MUSEUM_RETURN_BUFFER_MS: int = 15_000
MUSEUM_MIN_COOLDOWN_MS: int = 30_000
MUSEUM_COOLDOWN_KEY: str = "explore_next_due_at"

_COUNTDOWN_RE = re.compile(r"(\d{1,2})\s*[:：]\s*(\d{2})\s*[:：]\s*(\d{2})")
_CN_DURATION_RE = re.compile(r"(?:(\d+)\s*[小时时hH])?\s*(?:(\d+)\s*[分钟分mM])?")
_SUPPLY_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

_HALL_KEYWORDS: tuple[str, ...] = ("寻宝", "文物", "展品", "人气")
_EXPLORE_PANEL_KEYWORDS: tuple[str, ...] = ("探险寻宝", "深险寻宝", "寻宝", "探险小队")
_CLAIM_KEYWORDS: tuple[str, ...] = ("已完成", "领取奖励", "领取", "领奖", "可领取", "探索完成", "结算")
_COMPLETE_BANNER_KEYWORDS: tuple[str, ...] = ("探险完成", "探险进度", "基础奖励", "随机奖励")
_FORM_TEAM_KEYWORDS: tuple[str, ...] = ("组建小队", "组队")
_START_EXPLORE_KEYWORDS: tuple[str, ...] = ("开始探险", "开始探索", "出发")
_EXPLORING_KEYWORDS: tuple[str, ...] = ("英雄探索中", "探索中", "探险中", "加速")
_CONGRATS_KEYWORDS: tuple[str, ...] = ("恭喜获得", "点击空白区域关闭", "点击空白", "空白区域", "恭喜", "获得")
_LOCKED_KEYWORDS: tuple[str, ...] = ("解锁", "未开启", "未解锁")
_SHORTAGE_KEYWORDS: tuple[str, ...] = ("不足", "缺少", "材料不足", "所需产品不足")

TeamSlotStatus = Literal["exploring", "claimable", "idle", "locked", "unknown"]


@dataclass(frozen=True)
class MuseumTeamSlotState:
    """单个探险小队槽位（1..3）的观测状态。"""

    slot_index: int
    status: TeamSlotStatus
    remaining_s: int | None = None
    raw_text: str = ""
    center_pt: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class MuseumMapNodeState:
    """探险寻宝总地图上单个地图节点的观测状态。"""

    map_index: int
    name: str
    unlocked: bool
    exploring: bool = False
    claimable: bool = False
    remaining_s: int | None = None
    center_pt: tuple[float, float] = (0.0, 0.0)
    raw_text: str = ""


@dataclass(frozen=True)
class MuseumExploreResult:
    """博物馆探宝单轮执行结果（供卡片投影、冷却计算与日志事件消费）。"""

    enabled: bool = True
    verified: bool = False
    claimed_count: int = 0
    dispatched_count: int = 0
    exploring_count: int = 0
    idle_count: int = 0
    min_remaining_s: int | None = None
    next_due_at_ms: int | None = None
    teams: tuple[MuseumTeamSlotState, ...] = ()
    maps: tuple[MuseumMapNodeState, ...] = ()
    has_unmet_order: bool = False
    skipped_reason: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)


def parse_countdown_seconds(text: str) -> int | None:
    """从 OCR 文本解析 `HH:MM:SS` 或中文时长为总秒数（无法解析返回 None）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    m = _COUNTDOWN_RE.search(cleaned)
    if m:
        hours = int(m.group(1))
        minutes = int(m.group(2))
        seconds = int(m.group(3))
        if minutes < 60 and seconds < 60:
            return hours * 3600 + minutes * 60 + seconds
    m_cn = _CN_DURATION_RE.search(cleaned)
    if m_cn and (m_cn.group(1) or m_cn.group(2)):
        hours = int(m_cn.group(1) or 0)
        minutes = int(m_cn.group(2) or 0)
        total = hours * 3600 + minutes * 60
        if total > 0:
            return total
    return None


def compute_next_museum_due_ms(
    now_ms: int,
    *,
    min_remaining_s: int | None,
    dispatched_count: int = 0,
    has_unmet_order: bool = False,
    cycle_ms: int = MUSEUM_DEFAULT_CYCLE_MS,
    shortage_retry_ms: int = MUSEUM_SHORTAGE_RETRY_MS,
    buffer_ms: int = MUSEUM_RETURN_BUFFER_MS,
) -> int:
    """计算下一次博物馆探宝检查时间戳。

    规则：
    - 若存在探险物资/订单不满足（`has_unmet_order=True`），每 5 分钟唤醒一次；
      若同时有其他队伍在途且返航早于 5 分钟，则取两者更早者；
    - 否则优先遵循实测最短返航倒计时（+15s 缓冲），无精确倒计时兜底 4 小时整周期。
    """
    exploring_due: int | None = None
    if min_remaining_s is not None and min_remaining_s > 0:
        delta_ms = max(MUSEUM_MIN_COOLDOWN_MS, int(min_remaining_s) * 1000 + int(buffer_ms))
        exploring_due = int(now_ms) + delta_ms

    if has_unmet_order:
        retry_due = int(now_ms) + max(MUSEUM_MIN_COOLDOWN_MS, int(shortage_retry_ms))
        if exploring_due is not None and exploring_due < retry_due:
            return exploring_due
        return retry_due

    if exploring_due is not None:
        return exploring_due
    if dispatched_count > 0:
        return int(now_ms) + int(cycle_ms)
    return int(now_ms) + int(cycle_ms)


def _join_ocr_text(lines: Sequence[OcrLine]) -> str:
    return " ".join(line.text.strip() for line in lines if line.text and line.text.strip())


def is_museum_hall_frame(ctx: TaskExecutionContext, frame: CapturedFrame) -> tuple[bool, str]:
    """正交验真当前是否位于博物馆展厅主界面（红返回 + 右下「寻宝/文物」文案）。"""
    if is_clean_hud_frame(ctx, frame):
        return False, ""
    ports = ctx.ports
    if ports is None:
        return False, ""
    try:
        hud = ports.vision.check_clean_hud(frame.frame_bgr)
        has_red_back = bool(hud.has_red_back_button)
    except RuntimeError:
        has_red_back = False
    footer_lines = ocr_roi(ctx, frame, MUSEUM_HALL_FOOTER_ROI, roi_name="museum_hall_footer")
    footer_text = _join_ocr_text(footer_lines)
    matched_kw = any(kw in footer_text for kw in _HALL_KEYWORDS)
    if matched_kw and has_red_back:
        return True, footer_text
    if "寻宝" in footer_text and "文物" in footer_text:
        return True, footer_text
    return False, footer_text


def is_museum_explore_panel_frame(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[bool, str]:
    """正交验真当前是否位于「探险寻宝」大地图界面（顶栏标题或左下「探险小队」托盘）。"""
    if is_clean_hud_frame(ctx, frame):
        return False, ""
    title_lines = ocr_roi(ctx, frame, MUSEUM_EXPLORE_TITLE_ROI, roi_name="museum_explore_title")
    tray_lines = ocr_roi(ctx, frame, MUSEUM_EXPLORE_TRAY_LABEL_ROI, roi_name="museum_explore_tray")
    combined = f"{_join_ocr_text(title_lines)} {_join_ocr_text(tray_lines)}".strip()
    if any(kw in combined for kw in _EXPLORE_PANEL_KEYWORDS):
        return True, combined
    return False, combined


def is_congrats_overlay_frame(ctx: TaskExecutionContext, frame: CapturedFrame) -> tuple[bool, str]:
    """检测当前是否为领奖后的「恭喜获得 / 点击空白区域关闭」结算浮层。"""
    lines = ocr_roi(ctx, frame, MUSEUM_CONGRATS_ROI, roi_name="museum_congrats")
    footer_lines = ocr_roi(ctx, frame, (220, 1460, 680, 1590), roi_name="museum_congrats_footer")
    text = f"{_join_ocr_text(lines)} {_join_ocr_text(footer_lines)}".strip()
    return any(kw in text for kw in _CONGRATS_KEYWORDS), text


def is_explore_complete_overlay_frame(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[bool, bool, str]:
    """检测「探险完成!」全屏结算层，返回 (是否在结算层, 领取奖励按钮是否已出现, 文本摘要)。"""
    banner_lines = ocr_roi(
        ctx, frame, MUSEUM_COMPLETE_BANNER_ROI, roi_name="museum_complete_banner"
    )
    btn_lines = ocr_roi(
        ctx, frame, MUSEUM_COMPLETE_CLAIM_BTN_ROI, roi_name="museum_complete_claim_btn"
    )
    banner_text = _join_ocr_text(banner_lines)
    btn_text = _join_ocr_text(btn_lines)
    combined = f"{banner_text} {btn_text}".strip()
    in_complete = any(kw in combined for kw in _COMPLETE_BANNER_KEYWORDS)
    claim_ready = any(kw in btn_text for kw in ("领取奖励", "领取", "领奖"))
    return in_complete or claim_ready, claim_ready, combined


def parse_form_team_supplies_sufficient(text: str) -> tuple[bool, str]:
    """解析「组建小队」探险物资 `拥有量/需求量`（如 `16/1 29/1 50/1`），发现任一项不足立即返回 False。"""
    ratios = _SUPPLY_RATIO_RE.findall(str(text or ""))
    if not ratios:
        return True, ""
    shortages: list[str] = []
    for owned_s, req_s in ratios:
        owned = int(owned_s)
        req = int(req_s)
        if req > 0 and owned < req:
            shortages.append(f"{owned}/{req}")
    if shortages:
        return False, ",".join(shortages)
    return True, ""


def clamp_safe_lower_button_point(
    pt: tuple[float, float] | None,
    fallback_pt: tuple[float, float],
) -> tuple[float, float]:
    """将弹窗底部居中大按钮点击点安全收拢至 `shortage_modal_buy_diamond (y2=1350)` 下方安全半区。"""
    if pt is None:
        return fallback_pt
    cx, cy = float(pt[0]), float(pt[1])
    # 若坐标落在 shortage_modal_buy_diamond 水平带宽 (310..590) 内且 y<=1358，下移至按钮安全下半部
    if 310.0 <= cx <= 590.0 and cy <= 1358.0:
        return (cx, max(fallback_pt[1], 1365.0))
    return (cx, cy)


def _has_padlock_signature(roi_bgr: np.ndarray) -> bool:
    """基于实机灰色背景+白色锁头特征检测槽位/地图节点是否处于锁定态（离线单色合成帧默认不误判锁住）。"""
    if roi_bgr is None or roi_bgr.size == 0:
        return False
    h, w = roi_bgr.shape[:2]
    if h < 40 or w < 40:
        return False
    # 中央锁身小窗：高亮度低饱和纯白/浅灰像素集中，同时周边偏暗灰
    cy1, cy2 = int(h * 0.25), int(h * 0.72)
    cx1, cx2 = int(w * 0.30), int(w * 0.70)
    center = roi_bgr[cy1:cy2, cx1:cx2]
    hsv_center = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    # 锁体白灰区域（低饱和 S<45，高亮 V>180）与紫蓝锁孔边框（低彩度中暗区）
    white_ratio = float(np.mean((hsv_center[:, :, 1] < 45) & (hsv_center[:, :, 2] > 180)))
    hsv_all = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    colorful_ratio = float(np.mean((hsv_all[:, :, 1] > 95) & (hsv_all[:, :, 2] > 80)))
    return white_ratio > 0.14 and colorful_ratio < 0.08


def observe_team_slots(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[MuseumTeamSlotState, ...]:
    """读取「探险寻宝」左下 3 个探险小队槽位的状态与倒计时。"""
    slots: list[MuseumTeamSlotState] = []
    for idx, (roi, center) in enumerate(
        zip(MUSEUM_TEAM_SLOT_ROIS, MUSEUM_TEAM_SLOT_CENTERS, strict=True), start=1
    ):
        lines = ocr_roi(ctx, frame, roi, roi_name=f"museum_team_slot_{idx}")
        text = _join_ocr_text(lines)
        remaining_s = parse_countdown_seconds(text)
        roi_bgr = crop_ref(frame.frame_bgr, *roi)
        if any(kw in text for kw in _CLAIM_KEYWORDS):
            status: TeamSlotStatus = "claimable"
        elif remaining_s is not None and remaining_s > 0:
            status = "exploring"
        elif any(kw in text for kw in _LOCKED_KEYWORDS) or (
            not text and _has_padlock_signature(roi_bgr)
        ):
            status = "locked"
        elif any(kw in text for kw in ("空闲", "派遣", "可派遣", "待命", "+")):
            status = "idle"
        else:
            status = "unknown"
        slots.append(
            MuseumTeamSlotState(
                slot_index=idx,
                status=status,
                remaining_s=remaining_s,
                raw_text=text,
                center_pt=center,
            )
        )
    return tuple(slots)


def observe_map_nodes(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    preferred_map_names: Sequence[str] = (),
) -> tuple[MuseumMapNodeState, ...]:
    """扫描总地图上各节点的状态（已解锁 / 探索中倒计时 / 可领奖 / 锁定）。"""
    nodes: list[MuseumMapNodeState] = []
    for map_idx, default_name, center, roi in MUSEUM_MAP_NODES:
        lines = ocr_roi(ctx, frame, roi, roi_name=f"museum_map_node_{map_idx}")
        text = _join_ocr_text(lines)
        remaining_s = parse_countdown_seconds(text)
        roi_bgr = crop_ref(frame.frame_bgr, *roi)
        claimable = any(kw in text for kw in _CLAIM_KEYWORDS)
        exploring = (remaining_s is not None and remaining_s > 0) or any(
            kw in text for kw in _EXPLORING_KEYWORDS
        )
        locked = (
            not claimable
            and not exploring
            and (any(kw in text for kw in _LOCKED_KEYWORDS) or _has_padlock_signature(roi_bgr))
        )
        nodes.append(
            MuseumMapNodeState(
                map_index=map_idx,
                name=default_name,
                unlocked=not locked,
                exploring=exploring,
                claimable=claimable,
                remaining_s=remaining_s,
                center_pt=center,
                raw_text=text,
            )
        )
    if preferred_map_names:
        pref_set = {str(n).strip() for n in preferred_map_names if str(n).strip()}
        nodes.sort(key=lambda n: (0 if n.name in pref_set else 1, n.map_index))
    return tuple(nodes)


def find_ocr_button_center(
    lines: Sequence[OcrLine],
    roi: tuple[int, int, int, int],
    keywords: Sequence[str],
    *,
    exclude_keywords: Sequence[str] = (),
) -> tuple[float, float] | None:
    """在指定 ROI 的 OCR 行中定位命中关键词按钮的参考帧中心坐标。"""
    rx1, ry1, _rx2, _ry2 = roi
    for line in lines:
        txt = str(line.text or "").strip()
        if not txt:
            continue
        if exclude_keywords and any(ex in txt for ex in exclude_keywords):
            continue
        if any(kw in txt for kw in keywords):
            bx1, by1, bx2, by2 = line.bbox
            # 兼容 OCR bbox 为 ROI 相对坐标或全帧绝对坐标两种形态
            if bx2 <= (roi[2] - roi[0] + 8) and by2 <= (roi[3] - roi[1] + 8):
                cx = rx1 + (bx1 + bx2) / 2.0
                cy = ry1 + (by1 + by2) / 2.0
            else:
                cx = (bx1 + bx2) / 2.0
                cy = (by1 + by2) / 2.0
            return (float(cx), float(cy))
    return None


def pan_to_museum_building(ctx: TaskExecutionContext, *, settle_s: float) -> CapturedFrame:
    """从装备厂中心视口向南偏东平移两次，将博物馆建筑置于屏幕中央安全区。"""
    for idx in range(MUSEUM_PAN_DRAG_COUNT):
        raise_if_interrupted(ctx)
        safe_drag(
            ctx,
            MUSEUM_PAN_START_PT[0],
            MUSEUM_PAN_START_PT[1],
            MUSEUM_PAN_END_PT[0],
            MUSEUM_PAN_END_PT[1],
            label=f"museum:pan_to_building_{idx + 1}",
            duration_s=0.45 if settle_s > 0.0 else 0.0,
            steps=10 if settle_s > 0.0 else 1,
            settle_s=max(0.35, settle_s) if settle_s > 0.0 else 0.0,
        )
    return capture_frame(ctx)


def locate_museum_building_click_point(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[float, float]:
    """在当前基地视口中定位博物馆建筑可点击中心点（安全回退至标定默认点）。"""
    lines = ocr_roi(ctx, frame, MUSEUM_BUILDING_SEARCH_ROI, roi_name="museum_building_sign")
    pt = find_ocr_button_center(lines, MUSEUM_BUILDING_SEARCH_ROI, ("MUSEUM", "USEUM", "EUM", "博物馆"))
    if pt is not None:
        # 严格限制在安全区内（远离右侧商城列 x>=755 与左侧快捷栏 x<145）
        cx = min(max(pt[0], 180.0), 710.0)
        cy = min(max(pt[1], 420.0), 960.0)
        return (cx, cy)
    return MUSEUM_BUILDING_DEFAULT_PT


def dismiss_museum_modal_if_open(
    ctx: TaskExecutionContext, *, label: str, settle_s: float
) -> CapturedFrame:
    """安全点击弹窗底部暗区关闭地图详情或恭喜获得层（绝不触碰付费黑名单）。"""
    safe_click(
        ctx,
        MUSEUM_MODAL_SAFE_DISMISS_PT[0],
        MUSEUM_MODAL_SAFE_DISMISS_PT[1],
        label=label,
        safe_radius_px=6.0,
        settle_s=settle_s,
    )
    return capture_frame(ctx)


def click_museum_red_back(
    ctx: TaskExecutionContext, *, label: str, settle_s: float
) -> CapturedFrame:
    """点击博物馆/探险寻宝左下角红色返回按钮。"""
    safe_click(
        ctx,
        RED_BACK_PT[0],
        RED_BACK_PT[1],
        label=label,
        safe_radius_px=6.0,
        settle_s=settle_s,
    )
    return capture_frame(ctx)


__all__ = [
    "MUSEUM_BUILDING_DEFAULT_PT",
    "MUSEUM_BUILDING_FALLBACK_PTS",
    "MUSEUM_BUILDING_SEARCH_ROI",
    "MUSEUM_COMPLETE_BANNER_ROI",
    "MUSEUM_COMPLETE_CLAIM_BTN_PT",
    "MUSEUM_COMPLETE_CLAIM_BTN_ROI",
    "MUSEUM_CONGRATS_ROI",
    "MUSEUM_COOLDOWN_KEY",
    "MUSEUM_DEFAULT_CYCLE_MS",
    "MUSEUM_DETAIL_PRIMARY_BTN_PT",
    "MUSEUM_DISPATCH_AUTO_FILL_PT",
    "MUSEUM_DISPATCH_CONFIRM_PT",
    "MUSEUM_EXPLORE_TITLE_ROI",
    "MUSEUM_EXPLORE_TRAY_LABEL_ROI",
    "MUSEUM_FORM_TEAM_BTN_PT",
    "MUSEUM_FORM_TEAM_HERO_ROI",
    "MUSEUM_FORM_TEAM_START_BTN_ROI",
    "MUSEUM_FORM_TEAM_SUPPLIES_ROI",
    "MUSEUM_FORM_TEAM_TITLE_ROI",
    "MUSEUM_HALL_EXPLORE_BTN_PT",
    "MUSEUM_HALL_FOOTER_ROI",
    "MUSEUM_MAP_DETAIL_ACTION_ROI",
    "MUSEUM_MAP_DETAIL_TITLE_ROI",
    "MUSEUM_MAP_NODES",
    "MUSEUM_MIN_COOLDOWN_MS",
    "MUSEUM_MODAL_SAFE_DISMISS_PT",
    "MUSEUM_PAN_DRAG_COUNT",
    "MUSEUM_PAN_END_PT",
    "MUSEUM_PAN_START_PT",
    "MUSEUM_RETURN_BUFFER_MS",
    "MUSEUM_SHORTAGE_RETRY_MS",
    "MUSEUM_START_EXPLORE_BTN_PT",
    "MUSEUM_TEAM_SLOT_CENTERS",
    "MUSEUM_TEAM_SLOT_ROIS",
    "MuseumExploreResult",
    "MuseumMapNodeState",
    "MuseumTeamSlotState",
    "TeamSlotStatus",
    "clamp_safe_lower_button_point",
    "click_museum_red_back",
    "compute_next_museum_due_ms",
    "dismiss_museum_modal_if_open",
    "find_ocr_button_center",
    "is_congrats_overlay_frame",
    "is_explore_complete_overlay_frame",
    "is_museum_explore_panel_frame",
    "is_museum_hall_frame",
    "locate_museum_building_click_point",
    "observe_map_nodes",
    "observe_team_slots",
    "pan_to_museum_building",
    "parse_countdown_seconds",
    "parse_form_team_supplies_sufficient",
]
