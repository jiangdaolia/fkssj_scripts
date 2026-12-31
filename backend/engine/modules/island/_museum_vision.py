"""博物馆探宝（`island.museum:explore`）实机视觉常量、状态观测与弹窗辅助。

坐标基准：894×1674 归一化参考帧（全部直接点击点严格避开 10 类高危付费硬黑名单）。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island._cargo_vision import (
    TRADE_CLOSE_X_PT,
    TRADE_PORT_SHORTCUT_PT,
)
from backend.engine.modules.island._supply_helpers import invalidate_stage1_camera_reset
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    capture_frame,
    click_verified_modal_control,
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

# 经贸易港口快捷入口（TRADE_PORT_SHORTCUT_PT）打开并关闭后，镜头 100% 确定性停在码头，
# 博物馆右半栋主体稳稳露出于左侧基础材料列表（y<=495）下方、装备厂快捷栏（y>=715）上方安全区（x=60..190, y=515..670）。
# 2026-12-31 实机标定 + 一击直进验证通过；全部坐标远离 10 类付费硬黑名单且零拖拽。
MUSEUM_FROM_CARGO_DEFAULT_PT: tuple[float, float] = (125.0, 595.0)
MUSEUM_FROM_CARGO_FALLBACK_PTS: tuple[tuple[float, float], ...] = (
    (110.0, 545.0),
    (145.0, 645.0),
    (75.0, 635.0),
)

# 居中后博物馆建筑主体默认点击点及抗漂移备选点（2026-12-20 实机复校：主体覆盖 x=420..735, y=500..950；
# 全部点严守安全区 x<=645, y<=860，彻底远离左侧海面与 10 类付费黑名单）
MUSEUM_BUILDING_DEFAULT_PT: tuple[float, float] = (565.0, 770.0)
MUSEUM_BUILDING_FALLBACK_PTS: tuple[tuple[float, float], ...] = (
    (585.0, 710.0),
    (495.0, 815.0),
    (635.0, 780.0),
)
MUSEUM_BUILDING_SEARCH_ROI: tuple[int, int, int, int] = (120, 340, 740, 1020)
# 博物馆左上方黄船「OPEN」招牌中心 → 博物馆建筑主体核心的实测相对偏移向量
_MUSEUM_OPEN_SIGN_OFFSET: tuple[float, float] = (272.0, 318.0)

# 博物馆展厅底部右侧「寻宝」入口按钮（位于 resident_active_refresh x>=730 左侧安全区）
MUSEUM_HALL_FOOTER_ROI: tuple[int, int, int, int] = (560, 1450, 880, 1650)
MUSEUM_HALL_EXPLORE_BTN_PT: tuple[float, float] = (680.0, 1555.0)

# 「探险寻宝」主地图界面验真 ROI（顶栏标题 + 左下「探险小队」文字区）
MUSEUM_EXPLORE_TITLE_ROI: tuple[int, int, int, int] = (0, 88, 360, 210)
MUSEUM_EXPLORE_TRAY_LABEL_ROI: tuple[int, int, int, int] = (480, 1310, 620, 1465)

@dataclass(frozen=True)
class TeamSlotSpec:
    """左下「探险小队」单个槽位的几何与点击规范（单一真值源，消除平行元组漂移）。"""

    slot_index: int
    full_roi: tuple[int, int, int, int]
    box_roi: tuple[int, int, int, int]
    status_roi: tuple[int, int, int, int]
    center_pt: tuple[float, float]


@dataclass(frozen=True)
class MapNodeSpec:
    """「探险寻宝」大地图单个节点的点击点、倒计时 OCR 区与卡片视觉外框规范。"""

    map_index: int
    name: str
    center_pt: tuple[float, float]
    ocr_roi: tuple[int, int, int, int]
    card_bounds: tuple[int, int, int, int]


# 左下「探险小队」3 个槽位（2026-12-20 实机校准：卡槽真实纵区 y=1312..1478；点击点 y=1385 避开黑名单）
MUSEUM_TEAM_SLOT_SPECS: tuple[TeamSlotSpec, ...] = (
    TeamSlotSpec(
        slot_index=1,
        full_roi=(15, 1312, 190, 1478),
        box_roi=(23, 1315, 182, 1468),
        status_roi=(15, 1415, 188, 1478),
        center_pt=(105.0, 1385.0),
    ),
    TeamSlotSpec(
        slot_index=2,
        full_roi=(190, 1312, 360, 1478),
        box_roi=(198, 1315, 352, 1468),
        status_roi=(190, 1415, 360, 1478),
        center_pt=(275.0, 1385.0),
    ),
    TeamSlotSpec(
        slot_index=3,
        full_roi=(360, 1312, 535, 1478),
        box_roi=(368, 1315, 527, 1468),
        status_roi=(360, 1415, 535, 1478),
        center_pt=(445.0, 1385.0),
    ),
)

# 8 张探险地图规范（点击点严格避开 10 类付费黑名单，card_bounds 专用于绿勾与锁头正交判定）
MUSEUM_MAP_NODE_SPECS: tuple[MapNodeSpec, ...] = (
    MapNodeSpec(1, "旧灯塔瞭望台", (330.0, 385.0), (230, 290, 430, 565), (270, 372, 390, 514)),
    MapNodeSpec(2, "图书馆残址", (630.0, 495.0), (535, 400, 725, 675), (574, 486, 688, 624)),
    MapNodeSpec(3, "羽蛇神祭坛", (432.0, 690.0), (340, 595, 525, 865), (374, 671, 489, 819)),
    MapNodeSpec(4, "冬宫残影", (195.0, 855.0), (105, 760, 290, 1030), (139, 816, 253, 974)),
    MapNodeSpec(5, "法老之墓", (698.0, 905.0), (605, 810, 790, 1080), (642, 870, 757, 1029)),
    MapNodeSpec(6, "十字军锚地", (412.0, 1020.0), (320, 925, 505, 1195), (355, 977, 468, 1137)),
    MapNodeSpec(7, "月亮金字塔", (205.0, 1265.0), (115, 1185, 300, 1395), (149, 1257, 263, 1370)),
    MapNodeSpec(8, "沙漠绿洲", (602.0, 1265.0), (465, 1185, 645, 1395), (487, 1240, 602, 1355)),
)

# 向后兼容派生投影（全部由上方权威 Spec 元组纯派生，零平行维护）
MUSEUM_TEAM_SLOT_ROIS: tuple[tuple[int, int, int, int], ...] = tuple(
    s.full_roi for s in MUSEUM_TEAM_SLOT_SPECS
)
MUSEUM_TEAM_SLOT_BOX_ROIS: tuple[tuple[int, int, int, int], ...] = tuple(
    s.box_roi for s in MUSEUM_TEAM_SLOT_SPECS
)
MUSEUM_TEAM_SLOT_STATUS_ROIS: tuple[tuple[int, int, int, int], ...] = tuple(
    s.status_roi for s in MUSEUM_TEAM_SLOT_SPECS
)
MUSEUM_TEAM_SLOT_CENTERS: tuple[tuple[float, float], ...] = tuple(
    s.center_pt for s in MUSEUM_TEAM_SLOT_SPECS
)
MUSEUM_MAP_NODES: tuple[tuple[int, str, tuple[float, float], tuple[int, int, int, int]], ...] = tuple(
    (m.map_index, m.name, m.center_pt, m.ocr_roi) for m in MUSEUM_MAP_NODE_SPECS
)
MUSEUM_MAP_CARD_BOUNDS: dict[int, tuple[int, int, int, int]] = {
    m.map_index: m.card_bounds for m in MUSEUM_MAP_NODE_SPECS
}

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
MUSEUM_FORM_TEAM_DURATION_ROI: tuple[int, int, int, int] = (120, 1215, 760, 1300)
MUSEUM_FORM_TEAM_START_BTN_ROI: tuple[int, int, int, int] = (280, 1285, 620, 1430)

# 「组建小队」探宝倍数单选圆钮坐标（894×1674 基准，实机 10_form_team_modal.png 标定）
# 注：2倍(8小时) / 3倍(12小时) 圆钮落于 Layer C `shortage_modal_buy_diamond` 投影带，
# 严禁普通点击，必须经 `OpenCVVisionPipeline.issue_museum_form_team_duration_proof` 签发强上下文证明后点击。
MUSEUM_DURATION_RADIO_PTS: dict[int, tuple[float, float]] = {
    1: (174.0, 1254.0),
    2: (378.0, 1254.0),
    3: (583.0, 1254.0),
}
MUSEUM_FACTOR_HOURS: dict[int, int] = {
    1: 4,
    2: 8,
    3: 12,
}

# 兼容别名（保持导出向后兼容）
MUSEUM_DETAIL_PRIMARY_BTN_PT: tuple[float, float] = MUSEUM_FORM_TEAM_BTN_PT
MUSEUM_DISPATCH_AUTO_FILL_PT: tuple[float, float] = MUSEUM_FORM_TEAM_BTN_PT
MUSEUM_DISPATCH_CONFIRM_PT: tuple[float, float] = MUSEUM_START_EXPLORE_BTN_PT

# 默认 4 小时循环冷却、缺料（订单不满足）5 分钟重试冷却与实测返航缓冲
MUSEUM_DEFAULT_CYCLE_MS: int = 4 * 3600 * 1000
MUSEUM_SHORTAGE_RETRY_MS: int = 5 * 60 * 1000
MUSEUM_RECONNECT_INTERVAL_MIN_MS: int = 60_000
MUSEUM_RECONNECT_INTERVAL_MAX_MS: int = 59_940_000
MUSEUM_RETURN_BUFFER_MS: int = 15_000
MUSEUM_MIN_COOLDOWN_MS: int = 30_000
MUSEUM_COOLDOWN_KEY: str = "explore_next_due_at"

_IDLE_SLOT_KEYWORDS: tuple[str, ...] = ("空闲", "派遣", "可派遣", "待命", "+")

_COUNTDOWN_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?:\s*[:：]\s*(\d{2})\s*[:：.\s]\s*|\s+(\d{2})\s*[:：]\s*)(\d{2})(?!\d)"
)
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
    slots_unrecognized: bool = False
    skipped_reason: str = ""
    target_factor: int = 1
    effective_factor: int = 1
    notes: tuple[str, ...] = field(default_factory=tuple)


def normalize_museum_factor(raw: Any) -> int:
    """将配置中的探宝倍数规整至有效档位 `1`（4小时）/ `2`（8小时）/ `3`（12小时），异常值回退 1。"""
    if isinstance(raw, bool) or raw is None:
        return 1
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return 1
    if val <= 1:
        return 1
    if val >= 3:
        return 3
    return val


def museum_cycle_ms_for_factor(factor: int) -> int:
    """返回指定探宝倍数对应的整周期毫秒数（1倍=4h，2倍=8h，3倍=12h）。"""
    eff = normalize_museum_factor(factor)
    return MUSEUM_FACTOR_HOURS[eff] * 3600 * 1000


def observe_form_team_selected_factor(frame: CapturedFrame) -> int | None:
    """通过单选圆钮内亮绿选中点像素占比判定当前「组建小队」选中的探宝倍数（1/2/3；纯色合成帧返回 None）。"""
    frame_bgr = frame.frame_bgr
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    all_uniform = True
    best_factor: int | None = None
    best_ratio = 0.0
    for factor, (cx, cy) in MUSEUM_DURATION_RADIO_PTS.items():
        patch = crop_ref(
            frame_bgr,
            int(cx) - 22,
            int(cy) - 22,
            int(cx) + 22,
            int(cy) + 22,
        )
        if patch.size == 0:
            continue
        if not _is_uniform_synthetic_patch(patch):
            all_uniform = False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        green_mask = (
            (hsv[:, :, 0] >= 35)
            & (hsv[:, :, 0] <= 85)
            & (hsv[:, :, 1] >= 100)
            & (hsv[:, :, 2] >= 100)
        )
        ratio = float(np.mean(green_mask))
        if ratio > best_ratio:
            best_ratio = ratio
            best_factor = factor
    if all_uniform:
        return None
    if best_factor is not None and best_ratio >= 0.12:
        return best_factor
    return None


def parse_countdown_seconds(text: str) -> int | None:
    """从 OCR 文本解析 `HH:MM:SS` 或中文时长为总秒数（无法解析返回 None）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    m = _COUNTDOWN_RE.search(cleaned)
    if m:
        hours = int(m.group(1))
        raw_min = m.group(2) if m.group(2) is not None else m.group(3)
        minutes = int(raw_min)
        seconds = int(m.group(4))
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


def read_museum_retry_interval_ms(cfg_source: Any) -> int:
    """统一读取 `basic.reconnectInterval`（毫秒，1–999 分钟），缺省回退 5 分钟（ADR-0027）。"""
    basic_cfg = cfg_source.get_config_slice("basic")
    if isinstance(basic_cfg, Mapping):
        raw = basic_cfg.get("reconnectInterval")
        if raw is not None and not isinstance(raw, bool):
            try:
                val = int(raw)
            except (TypeError, ValueError):
                val = MUSEUM_SHORTAGE_RETRY_MS
            if MUSEUM_RECONNECT_INTERVAL_MIN_MS <= val <= MUSEUM_RECONNECT_INTERVAL_MAX_MS:
                return val
    return MUSEUM_SHORTAGE_RETRY_MS


def compute_next_museum_due_ms(
    now_ms: int,
    *,
    min_remaining_s: int | None,
    dispatched_count: int = 0,
    use_short_retry: bool | None = None,
    retry_interval_ms: int | None = None,
    has_unmet_order: bool = False,
    cycle_ms: int = MUSEUM_DEFAULT_CYCLE_MS,
    shortage_retry_ms: int = MUSEUM_SHORTAGE_RETRY_MS,
    buffer_ms: int = MUSEUM_RETURN_BUFFER_MS,
) -> int:
    """计算下一次博物馆探宝检查时间戳。

    规则：
    - 若需要短退避重检（缺料或槽位状态未识别，`use_short_retry=True` 或兼容参数 `has_unmet_order=True`），
      按 `retry_interval_ms`（默认 `basic.reconnectInterval` = 5 分钟）唤醒；
      若同时有其他队伍在途且返航早于该退避间隔，则取两者更早者；
    - 否则优先遵循实测最短返航倒计时（+15s 缓冲），无精确倒计时兜底 4 小时整周期。
    """
    exploring_due: int | None = None
    if min_remaining_s is not None and min_remaining_s > 0:
        delta_ms = max(MUSEUM_MIN_COOLDOWN_MS, int(min_remaining_s) * 1000 + int(buffer_ms))
        exploring_due = int(now_ms) + delta_ms

    effective_short_retry = bool(has_unmet_order if use_short_retry is None else use_short_retry)
    effective_retry_ms = int(shortage_retry_ms if retry_interval_ms is None else retry_interval_ms)

    if effective_short_retry:
        retry_due = int(now_ms) + max(MUSEUM_MIN_COOLDOWN_MS, effective_retry_ms)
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


def _is_uniform_synthetic_patch(roi_bgr: np.ndarray) -> bool:
    """判定裁剪区域是否为极低方差纯色合成测试帧，避免离线单色夹具触发实机放大/徽章误判。"""
    if roi_bgr is None or roi_bgr.size == 0:
        return True
    return float(np.std(roi_bgr)) < 3.0


def _has_padlock_signature(roi_bgr: np.ndarray) -> bool:
    """基于实机灰色背景+白色锁头特征检测槽位是否处于锁定态（离线单色合成帧默认不误判锁住）。"""
    if roi_bgr is None or roi_bgr.size == 0 or _is_uniform_synthetic_patch(roi_bgr):
        return False
    h, w = roi_bgr.shape[:2]
    if h < 40 or w < 40:
        return False
    # 中央锁身小窗：高亮度低饱和纯白/浅灰像素集中，同时周边偏暗灰
    cy1, cy2 = int(h * 0.25), int(h * 0.72)
    cx1, cx2 = int(w * 0.30), int(w * 0.70)
    center = roi_bgr[cy1:cy2, cx1:cx2]
    hsv_center = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    # 锁体白灰区域（低饱和 S<45，高亮 V>180）与低彩度背景
    white_ratio = float(np.mean((hsv_center[:, :, 1] < 45) & (hsv_center[:, :, 2] > 180)))
    hsv_all = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    colorful_ratio = float(np.mean((hsv_all[:, :, 1] > 95) & (hsv_all[:, :, 2] > 80)))
    return white_ratio > 0.14 and colorful_ratio < 0.08


def _has_map_card_padlock(
    frame_bgr: np.ndarray, card_bounds: tuple[int, int, int, int]
) -> bool:
    """基于地图卡片内框三维正交特征（暗化遮罩 + 中央白紫锁身 + 低亮彩）判定地图锁定态。"""
    x1, y1, x2, y2 = card_bounds
    h_img, w_img = frame_bgr.shape[:2]
    ix1, iy1 = max(0, x1 + 8), max(0, y1 + 8)
    ix2, iy2 = min(w_img, x2 - 8), min(h_img, min(y1 + 104, y2 - 8))
    if ix2 - ix1 < 36 or iy2 - iy1 < 36:
        return False
    interior = frame_bgr[iy1:iy2, ix1:ix2]
    if _is_uniform_synthetic_patch(interior):
        return False
    hsv_int = cv2.cvtColor(interior, cv2.COLOR_BGR2HSV)
    dark_ratio = float(np.mean(hsv_int[:, :, 2] < 115))
    vivid_ratio = float(np.mean((hsv_int[:, :, 1] > 100) & (hsv_int[:, :, 2] > 150)))

    # 卡片画面中央锁身区（约 48×52）
    cx = (ix1 + ix2) // 2
    cy = (iy1 + iy2) // 2
    lx1, ly1 = max(0, cx - 24), max(0, cy - 26)
    lx2, ly2 = min(w_img, cx + 24), min(h_img, cy + 26)
    lock_win = frame_bgr[ly1:ly2, lx1:lx2]
    hsv_lock = cv2.cvtColor(lock_win, cv2.COLOR_BGR2HSV)
    pale_lock_ratio = float(np.mean((hsv_lock[:, :, 1] < 65) & (hsv_lock[:, :, 2] > 175)))
    return dark_ratio >= 0.50 and pale_lock_ratio >= 0.20 and vivid_ratio < 0.10


def _has_map_claimable_check_badge(
    frame_bgr: np.ndarray, card_bounds: tuple[int, int, int, int]
) -> bool:
    """检测地图卡片右上角白底绿色对勾完成徽章（实机探险完成态无文字，以绿勾徽章正交补齐）。"""
    x1, y1, x2, _y2 = card_bounds
    h_img, w_img = frame_bgr.shape[:2]
    bx1, by1 = max(0, x2 - 42), max(0, y1 - 18)
    bx2, by2 = min(w_img, x2 + 24), min(h_img, y1 + 42)
    if bx2 - bx1 < 24 or by2 - by1 < 24:
        return False
    badge_bgr = frame_bgr[by1:by2, bx1:bx2]
    if _is_uniform_synthetic_patch(badge_bgr):
        return False
    hsv = cv2.cvtColor(badge_bgr, cv2.COLOR_BGR2HSV)
    green_mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 85)
        & (hsv[:, :, 1] >= 120)
        & (hsv[:, :, 2] >= 120)
    )
    green_px = int(np.sum(green_mask))
    green_ratio = float(np.mean(green_mask))
    white_ratio = float(np.mean((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 215)))
    return green_px >= 80 and 0.02 <= green_ratio <= 0.45 and white_ratio >= 0.12


def _ocr_upscaled_patch(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
    scale: float = 2.0,
) -> str:
    """对低对比小字 ROI 执行 2x 双三次放大后二次 OCR（仅在 1x 未出字且非纯色合成帧时触发）。"""
    patch = crop_ref(frame.frame_bgr, *roi)
    if _is_uniform_synthetic_patch(patch):
        return ""
    up = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    up_frame = CapturedFrame(
        frame_bgr=up,
        timestamp_s=frame.timestamp_s,
        frame_id=f"{frame.frame_id}_{roi_name}",
        geometry=frame.geometry,
        sidebar_expanded=frame.sidebar_expanded,
    )
    lines = ocr_roi(ctx, up_frame, (0, 0, up.shape[1], up.shape[0]), roi_name=roi_name)
    return _join_ocr_text(lines)


def _has_recognized_slot_signal(text: str) -> bool:
    """判定 OCR 文本是否命中任何有效探险小队状态语义（过滤背景/头像误识噪点）。"""
    if not text:
        return False
    if any(kw in text for kw in _CLAIM_KEYWORDS):
        return True
    rem = parse_countdown_seconds(text)
    if rem is not None and rem > 0:
        return True
    if any(kw in text for kw in _LOCKED_KEYWORDS):
        return True
    return any(kw in text for kw in _IDLE_SLOT_KEYWORDS)


def _ocr_team_slot_text(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    spec: TeamSlotSpec,
) -> str:
    """分层 OCR 读取探险小队槽位文字：仅命中已知状态语义才短路，防止 1x 噪点屏蔽底部胶囊回退。"""
    slot_idx = spec.slot_index
    full_text = _join_ocr_text(
        ocr_roi(ctx, frame, spec.full_roi, roi_name=f"museum_team_slot_{slot_idx}")
    )
    if _has_recognized_slot_signal(full_text):
        return full_text
    full_patch = crop_ref(frame.frame_bgr, *spec.full_roi)
    if _is_uniform_synthetic_patch(full_patch):
        return full_text

    # 底部黑底状态胶囊（「已完成 / HH:MM:SS」）紧缩裁剪，实机 1x 即可稳定出字
    status_text = _join_ocr_text(
        ocr_roi(ctx, frame, spec.status_roi, roi_name=f"museum_team_slot_{slot_idx}_status")
    )
    if _has_recognized_slot_signal(status_text):
        return status_text

    # 小字或低分窗口回退：2x 放大底部胶囊与整槽（覆盖居中「空闲」文案）
    status_2x = _ocr_upscaled_patch(
        ctx, frame, spec.status_roi, roi_name=f"museum_team_slot_{slot_idx}_status_2x"
    )
    if _has_recognized_slot_signal(status_2x):
        return status_2x

    full_2x = _ocr_upscaled_patch(
        ctx, frame, spec.full_roi, roi_name=f"museum_team_slot_{slot_idx}_2x"
    )
    if _has_recognized_slot_signal(full_2x):
        return full_2x

    return full_text or status_text or status_2x or full_2x


def observe_team_slots(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[MuseumTeamSlotState, ...]:
    """读取「探险寻宝」左下 3 个探险小队槽位的状态与倒计时（主真值源）。"""
    slots: list[MuseumTeamSlotState] = []
    for spec in MUSEUM_TEAM_SLOT_SPECS:
        text = _ocr_team_slot_text(ctx, frame, spec=spec)
        remaining_s = parse_countdown_seconds(text)
        box_bgr = crop_ref(frame.frame_bgr, *spec.box_roi)
        if any(kw in text for kw in _CLAIM_KEYWORDS):
            status: TeamSlotStatus = "claimable"
        elif remaining_s is not None and remaining_s > 0:
            status = "exploring"
        elif any(kw in text for kw in _IDLE_SLOT_KEYWORDS):
            status = "idle"
        elif any(kw in text for kw in _LOCKED_KEYWORDS) or _has_padlock_signature(box_bgr):
            status = "locked"
        else:
            status = "unknown"
        slots.append(
            MuseumTeamSlotState(
                slot_index=spec.slot_index,
                status=status,
                remaining_s=remaining_s,
                raw_text=text,
                center_pt=spec.center_pt,
            )
        )
    return tuple(slots)


def _match_preferred_map_rank(
    node: MuseumMapNodeState, preferred_entries: Sequence[str]
) -> tuple[int, int, int]:
    """计算地图节点排序键：命中用户指定名单者按名单顺序排前，其余按编号降序（高图优先）。"""
    if preferred_entries:
        idx_str = str(node.map_index)
        prefixed_name = f"{node.map_index}.{node.name}"
        for rank, raw in enumerate(preferred_entries):
            if raw == idx_str or raw == node.name or raw == prefixed_name or node.name in raw:
                return (0, rank, -node.map_index)
    return (1, 0, -node.map_index)


def observe_map_nodes(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    preferred_map_names: Sequence[str] = (),
) -> tuple[MuseumMapNodeState, ...]:
    """扫描总地图上各节点的状态（已解锁 / 探索中倒计时 / 绿勾可领奖 / 锁头锁定），作为正交校核源。"""
    nodes: list[MuseumMapNodeState] = []
    for spec in MUSEUM_MAP_NODE_SPECS:
        lines = ocr_roi(ctx, frame, spec.ocr_roi, roi_name=f"museum_map_node_{spec.map_index}")
        text = _join_ocr_text(lines)
        remaining_s = parse_countdown_seconds(text)
        badge_claimable = _has_map_claimable_check_badge(frame.frame_bgr, spec.card_bounds)
        claimable = any(kw in text for kw in _CLAIM_KEYWORDS) or badge_claimable
        exploring = (remaining_s is not None and remaining_s > 0) or any(
            kw in text for kw in _EXPLORING_KEYWORDS
        )
        visual_locked = _has_map_card_padlock(frame.frame_bgr, spec.card_bounds)
        locked = (
            not claimable
            and not exploring
            and (any(kw in text for kw in _LOCKED_KEYWORDS) or visual_locked)
        )
        nodes.append(
            MuseumMapNodeState(
                map_index=spec.map_index,
                name=spec.name,
                unlocked=not locked,
                exploring=exploring,
                claimable=claimable,
                remaining_s=remaining_s,
                center_pt=spec.center_pt,
                raw_text=text,
            )
        )
    pref_entries = [str(n).strip() for n in preferred_map_names if str(n).strip()]
    nodes.sort(key=lambda n: _match_preferred_map_rank(n, pref_entries))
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


def reset_cargo_camera_for_museum(
    ctx: TaskExecutionContext, *, settle_s: float
) -> CapturedFrame:
    """点击左侧贸易港口快捷入口将镜头确定性复位至码头并关闭面板（零拖拽，博物馆稳落左上角安全区）。"""
    is_live_settle = settle_s > 0.0
    try:
        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="museum:cargo_camera_reset",
            safe_radius_px=4.0,
            settle_s=max(0.8, settle_s) if is_live_settle else 0.0,
        )
        ports = getattr(ctx, "ports", None)
        if (
            is_live_settle
            and ports is not None
            and not hasattr(ports.window, "_frames")
        ):
            closed_once = False
            retried_focus_click = False
            for step_idx in range(6):
                raise_if_interrupted(ctx)
                check_frame = capture_frame(ctx)
                try:
                    hud = ports.vision.check_clean_hud(check_frame.frame_bgr)
                except RuntimeError:
                    hud = None
                if hud is not None and hud.is_clean_hud:
                    if not closed_once and not retried_focus_click:
                        retried_focus_click = True
                        safe_click(
                            ctx,
                            TRADE_PORT_SHORTCUT_PT[0],
                            TRADE_PORT_SHORTCUT_PT[1],
                            label="museum:cargo_camera_reset_retry",
                            safe_radius_px=4.0,
                            settle_s=max(0.8, settle_s),
                        )
                        continue
                    return check_frame
                closed_trade = click_verified_modal_control(
                    ctx,  # type: ignore[arg-type]
                    check_frame,
                    anchor_name="trade_close_x",
                    expected_pt=TRADE_CLOSE_X_PT,
                    panel_verified=True,
                    label=(
                        f"museum:cargo_camera_close_{step_idx}"
                        if step_idx > 0
                        else "museum:cargo_camera_close"
                    ),
                    safe_radius_px=4.0,
                    settle_s=max(0.55, settle_s),
                )
                if closed_trade:
                    closed_once = True
                    continue
                if hud is not None and hud.has_red_back_button:
                    safe_click(
                        ctx,
                        RED_BACK_PT[0],
                        RED_BACK_PT[1],
                        label=f"museum:cargo_camera_back_{step_idx}",
                        safe_radius_px=6.0,
                        settle_s=max(0.5, settle_s),
                    )
                    closed_once = True
                else:
                    safe_click(
                        ctx,
                        MUSEUM_MODAL_SAFE_DISMISS_PT[0],
                        MUSEUM_MODAL_SAFE_DISMISS_PT[1],
                        label=f"museum:cargo_camera_dismiss_{step_idx}",
                        safe_radius_px=6.0,
                        settle_s=max(0.5, settle_s),
                    )
                    closed_once = True
        else:
            check_frame = capture_frame(ctx)
            closed_trade = click_verified_modal_control(
                ctx,  # type: ignore[arg-type]
                check_frame,
                anchor_name="trade_close_x",
                expected_pt=TRADE_CLOSE_X_PT,
                panel_verified=True,
                label="museum:cargo_camera_close",
                safe_radius_px=4.0,
                settle_s=0.0,
            )
            if not closed_trade:
                safe_click(
                    ctx,
                    MUSEUM_MODAL_SAFE_DISMISS_PT[0],
                    MUSEUM_MODAL_SAFE_DISMISS_PT[1],
                    label="museum:cargo_camera_close",
                    safe_radius_px=6.0,
                    settle_s=0.0,
                )
    finally:
        # 镜头已从装备厂基准位切换至贸易港口码头，必须清零阶段 1 镜头复位缓存
        invalidate_stage1_camera_reset(ctx)
    return capture_frame(ctx)


def pan_to_museum_building(ctx: TaskExecutionContext, *, settle_s: float) -> CapturedFrame:
    """从装备厂中心视口向南偏东平移两次，将博物馆建筑置于屏幕中央安全区。"""
    try:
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
    finally:
        # 地图视口已从装备厂基准位拖向博物馆，必须清零镜头复位标记（即使中途抢占/中断也不留脏缓存）
        invalidate_stage1_camera_reset(ctx)
    return capture_frame(ctx)


def locate_museum_building_click_point(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[float, float]:
    """在当前基地视口中定位博物馆建筑可点击中心点（支持 MUSEUM 招牌与相邻黄船 OPEN 招牌相对锚定，严格避开黑名单）。"""
    lines = ocr_roi(ctx, frame, MUSEUM_BUILDING_SEARCH_ROI, roi_name="museum_building_sign")
    pt = find_ocr_button_center(lines, MUSEUM_BUILDING_SEARCH_ROI, ("MUSEUM", "USEUM", "EUM", "博物馆"))
    if pt is not None:
        # 严格限制在安全区内（远离左侧快捷栏 x<145、右侧商城列 x>=755、trial_sweep x>=675 及 material_pack y>=910）
        cx = min(max(pt[0], 180.0), 645.0)
        cy = min(max(pt[1], 420.0), 880.0)
        return (cx, cy)
    open_pt = find_ocr_button_center(lines, MUSEUM_BUILDING_SEARCH_ROI, ("OPEN",))
    if open_pt is not None:
        cx = min(max(open_pt[0] + _MUSEUM_OPEN_SIGN_OFFSET[0], 420.0), 645.0)
        cy = min(max(open_pt[1] + _MUSEUM_OPEN_SIGN_OFFSET[1], 600.0), 860.0)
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
    "MUSEUM_FROM_CARGO_DEFAULT_PT",
    "MUSEUM_FROM_CARGO_FALLBACK_PTS",
    "MUSEUM_COMPLETE_BANNER_ROI",
    "MUSEUM_COMPLETE_CLAIM_BTN_PT",
    "MUSEUM_COMPLETE_CLAIM_BTN_ROI",
    "MUSEUM_CONGRATS_ROI",
    "MUSEUM_COOLDOWN_KEY",
    "MUSEUM_DEFAULT_CYCLE_MS",
    "MUSEUM_DETAIL_PRIMARY_BTN_PT",
    "MUSEUM_DISPATCH_AUTO_FILL_PT",
    "MUSEUM_DISPATCH_CONFIRM_PT",
    "MUSEUM_DURATION_RADIO_PTS",
    "MUSEUM_EXPLORE_TITLE_ROI",
    "MUSEUM_EXPLORE_TRAY_LABEL_ROI",
    "MUSEUM_FACTOR_HOURS",
    "MUSEUM_FORM_TEAM_BTN_PT",
    "MUSEUM_FORM_TEAM_DURATION_ROI",
    "MUSEUM_FORM_TEAM_HERO_ROI",
    "MUSEUM_FORM_TEAM_START_BTN_ROI",
    "MUSEUM_FORM_TEAM_SUPPLIES_ROI",
    "MUSEUM_FORM_TEAM_TITLE_ROI",
    "MUSEUM_HALL_EXPLORE_BTN_PT",
    "MUSEUM_HALL_FOOTER_ROI",
    "MUSEUM_MAP_CARD_BOUNDS",
    "MUSEUM_MAP_DETAIL_ACTION_ROI",
    "MUSEUM_MAP_DETAIL_TITLE_ROI",
    "MUSEUM_MAP_NODES",
    "MUSEUM_MAP_NODE_SPECS",
    "MUSEUM_MIN_COOLDOWN_MS",
    "MUSEUM_MODAL_SAFE_DISMISS_PT",
    "MUSEUM_PAN_DRAG_COUNT",
    "MUSEUM_PAN_END_PT",
    "MUSEUM_PAN_START_PT",
    "MUSEUM_RECONNECT_INTERVAL_MAX_MS",
    "MUSEUM_RECONNECT_INTERVAL_MIN_MS",
    "MUSEUM_RETURN_BUFFER_MS",
    "MUSEUM_SHORTAGE_RETRY_MS",
    "MUSEUM_START_EXPLORE_BTN_PT",
    "MUSEUM_TEAM_SLOT_BOX_ROIS",
    "MUSEUM_TEAM_SLOT_CENTERS",
    "MUSEUM_TEAM_SLOT_ROIS",
    "MUSEUM_TEAM_SLOT_SPECS",
    "MUSEUM_TEAM_SLOT_STATUS_ROIS",
    "MapNodeSpec",
    "MuseumExploreResult",
    "MuseumMapNodeState",
    "MuseumTeamSlotState",
    "TeamSlotSpec",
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
    "museum_cycle_ms_for_factor",
    "normalize_museum_factor",
    "observe_form_team_selected_factor",
    "observe_map_nodes",
    "observe_team_slots",
    "pan_to_museum_building",
    "reset_cargo_camera_for_museum",
    "parse_countdown_seconds",
    "parse_form_team_supplies_sufficient",
    "read_museum_retry_interval_ms",
]
