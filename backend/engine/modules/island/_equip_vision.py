"""装备厂自动锻造（`island.equip:forge`）实机视觉常量、状态观测与选单策略。

基于 894×1674 基准坐标系实机标定（夹具目录 `data/runtime-artifacts/fixtures/equip_factory_live/`）：
- 左侧快捷栏装备厂入口 `EQUIP_SHORTCUT_PT = (65.0, 895.0)`，完工绿勾角标位于 `(72, 835, 122, 888)`；
- 面板内三类页签（枪械/防具/兵刃）位于 `y = 838`，品质卡位于 `y = 978`，详情栏位于 `y = 1338..1438`；
- 「快速兑换」（万能图纸）复选框位于 `(535, 1345, 578, 1388)`（点击 `(556.0, 1366.0)`），勾选时呈现高饱和亮绿对勾；
- 「开始锻造」主按钮占据 `x = 320..575, y = 1515..1635`，安全点击点取右半区 `(525.0, 1575.0)`，
  严格避让 `factory_auto_produce_vip`（`x2 = 480`）+45px 与 `resident_active_refresh`（`x1 = 730`）-205px；
- 锻造进行中主按钮切换为黄色「加速」，绝不点击；右侧倒计时区 `(580, 1335, 820, 1395)` 直接给出实测剩余秒数。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island._supply_helpers import EQUIP_SHORTCUT_PT
from backend.engine.modules.island._vision_helpers import ocr_roi
from backend.vision.hud_gate import MODAL_UPPER_HEADER_ROI
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# 1. 实机标定坐标与 ROI（894×1674 基准坐标系）
# ---------------------------------------------------------------------------

EQUIP_SHORTCUT_BADGE_ROI: tuple[int, int, int, int] = (72, 835, 122, 888)
EQUIP_TITLE_ROI: tuple[int, int, int, int] = (280, 610, 610, 680)
EQUIP_HEADER_ROI: tuple[int, int, int, int] = (45, 710, 620, 775)
EQUIP_GOLD_ROI: tuple[int, int, int, int] = (145, 175, 315, 220)
EQUIP_TABS_ROI: tuple[int, int, int, int] = (55, 800, 845, 875)
EQUIP_CARD_ROW_ROI: tuple[int, int, int, int] = (140, 990, 780, 1055)
EQUIP_DETAIL_NAME_ROI: tuple[int, int, int, int] = (100, 1335, 470, 1392)
EQUIP_DETAIL_DEDICATED_ROI: tuple[int, int, int, int] = (80, 1380, 215, 1445)
EQUIP_DETAIL_PROGRESS_ROI: tuple[int, int, int, int] = (320, 1388, 565, 1440)
EQUIP_UNIVERSAL_CHECKBOX_ROI: tuple[int, int, int, int] = (535, 1345, 578, 1388)
EQUIP_UNIVERSAL_CHECKBOX_PT: tuple[float, float] = (556.0, 1366.0)
EQUIP_UNIVERSAL_STOCK_ROI: tuple[int, int, int, int] = (700, 1345, 835, 1412)
EQUIP_FORGING_TIMER_ROI: tuple[int, int, int, int] = (580, 1335, 825, 1395)
EQUIP_IDLE_DURATION_ROI: tuple[int, int, int, int] = (365, 1465, 570, 1518)
EQUIP_PRIMARY_BTN_ROI: tuple[int, int, int, int] = (310, 1515, 585, 1640)
EQUIP_START_FORGE_SAFE_PT: tuple[float, float] = (525.0, 1575.0)
EQUIP_REWARD_DISMISS_PT: tuple[float, float] = (447.0, 320.0)
EQUIP_CONGRATS_ROI: tuple[int, int, int, int] = (180, 260, 720, 520)
EQUIP_LEVEL_UP_KEYWORDS: tuple[str, ...] = (
    "锻造等级提升",
    "等级提升",
    "等級提升",
    "恭喜升级",
)

EQUIP_TYPE_TABS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("枪械", (168.0, 838.0)),
    ("防具", (447.0, 838.0)),
    ("兵刃", (725.0, 838.0)),
)
EQUIP_TYPE_TAB_MAP: dict[str, tuple[float, float]] = dict(EQUIP_TYPE_TABS)
EQUIP_TYPES: tuple[str, ...] = ("枪械", "防具", "兵刃")

# S1 三卡默认中心坐标（S2 四卡出现时由卡面 `X/40 /160 /400 /800` 动态定位覆盖）
EQUIP_DEFAULT_CARD_CENTERS_S1: dict[str, tuple[float, float]] = {
    "BLUE": (306.0, 978.0),
    "PURPLE": (470.0, 978.0),
    "ORANGE": (633.0, 978.0),
}
EQUIP_DEFAULT_CARD_CENTERS_S2: dict[str, tuple[float, float]] = {
    "BLUE": (225.0, 978.0),
    "PURPLE": (373.0, 978.0),
    "ORANGE": (521.0, 978.0),
    "RED": (669.0, 978.0),
}

# 绿色对勾实测像素数：勾选/就绪约 540..740 px，未勾为 0 px
EQUIP_UNIVERSAL_CHECKED_MIN_GREEN_PX = 120
EQUIP_SHORTCUT_BADGE_MIN_GREEN_PX = 180

EQUIP_COOLDOWN_KEY = "forge_next_due_at"
EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY = "weekly_aligned_due_at"
EQUIP_DEFAULT_RETRY_COOLDOWN_S = 1800
EQUIP_FORGING_UNKNOWN_TIMER_COOLDOWN_S = 15
EQUIP_FORGE_FINISH_BUFFER_MS = 3_000


@dataclass(frozen=True)
class EquipQualitySpec:
    """装备打造品质档元信息（与 `schema.json` / `evt-state.sanitized.json` 对齐）。"""

    code: str
    label: str
    color: str
    material_need: int
    gold_cost: int
    default_duration_text: str
    default_duration_s: int


EQUIP_QUALITY_SPECS: tuple[EquipQualitySpec, ...] = (
    EquipQualitySpec("BLUE", "稀有", "blue", 40, 2_000, "0:30:00", 1_800),
    EquipQualitySpec("PURPLE", "史诗", "purple", 160, 10_000, "2:00:00", 7_200),
    EquipQualitySpec("ORANGE", "传说", "orange", 400, 100_000, "6:00:00", 21_600),
    EquipQualitySpec("RED", "超凡", "red", 800, 500_000, "12:00:00", 43_200),
)
EQUIP_QUALITY_BY_CODE: dict[str, EquipQualitySpec] = {
    spec.code: spec for spec in EQUIP_QUALITY_SPECS
}
EQUIP_QUALITY_BY_LABEL: dict[str, EquipQualitySpec] = {
    spec.label: spec for spec in EQUIP_QUALITY_SPECS
}
EQUIP_QUALITY_BY_NEED: dict[int, EquipQualitySpec] = {
    spec.material_need: spec for spec in EQUIP_QUALITY_SPECS
}
EQUIP_QUALITIES_ASC: tuple[str, ...] = tuple(spec.code for spec in EQUIP_QUALITY_SPECS)


# ---------------------------------------------------------------------------
# 2. 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EquipMaterialSlot:
    """单个（装备类型 × 品质档）锻造材料快照。"""

    equip_type: str
    quality_code: str
    material_name: str = ""
    material_stock: int | None = None
    material_need: int = 40
    universal_stock: int | None = None
    gold_cost: int = 2_000
    duration_text: str = "0:30:00"
    unlocked: bool = True
    unlock_text: str = ""
    card_center: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "equipType": self.equip_type,
            "qualityCode": self.quality_code,
            "materialName": self.material_name,
            "materialStock": self.material_stock,
            "materialNeed": self.material_need,
            "universalStock": self.universal_stock,
            "goldCost": self.gold_cost,
            "durationText": self.duration_text,
            "unlocked": self.unlocked,
            "unlockText": self.unlock_text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EquipMaterialSlot | None":
        equip_type = str(data.get("equipType") or "").strip()
        quality_code = normalize_quality_code(data.get("qualityCode"))
        if equip_type not in EQUIP_TYPE_TAB_MAP or quality_code is None:
            return None
        spec = EQUIP_QUALITY_BY_CODE[quality_code]
        return cls(
            equip_type=equip_type,
            quality_code=quality_code,
            material_name=str(data.get("materialName") or "").strip(),
            material_stock=_opt_int(data.get("materialStock")),
            material_need=_opt_int(data.get("materialNeed")) or spec.material_need,
            universal_stock=_opt_int(data.get("universalStock")),
            gold_cost=_opt_int(data.get("goldCost")) or spec.gold_cost,
            duration_text=str(
                data.get("durationText") or spec.default_duration_text
            ).strip(),
            unlocked=bool(data.get("unlocked", True)),
            unlock_text=str(data.get("unlockText") or "").strip(),
        )


@dataclass(frozen=True)
class EquipPanelObservation:
    """装备厂面板单帧结构化观测。"""

    is_equip_panel: bool
    state: str  # "idle" | "forging" | "unknown"
    forge_level: int | None = None
    forge_exp_current: int | None = None
    forge_exp_total: int | None = None
    gold: int | None = None
    active_type: str | None = None
    active_quality: str | None = None
    material_name: str = ""
    dedicated_stock: int | None = None
    progress_stock: int | None = None
    material_need: int | None = None
    universal_stock: int | None = None
    universal_checked: bool = False
    gold_cost: int | None = None
    duration_text: str | None = None
    remaining_s: int | None = None
    card_fractions: dict[str, tuple[int | None, int, tuple[float, float]]] = field(
        default_factory=dict
    )
    raw_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class EquipForgeCandidate:
    """选中的可打造目标（装备类型 × 品质档 × 是否需勾选快速兑换）。"""

    equip_type: str
    quality_code: str
    needs_universal: bool
    material_stock: int
    material_need: int
    universal_stock: int
    gold_cost: int
    duration_text: str


@dataclass(frozen=True)
class EquipForgeResult:
    """单轮装备厂执行结果（供卡片投影、事件记录与调度唤醒使用）。"""

    verified: bool
    panel_state: str  # "forging" | "idle" | "blocked" | "unknown"
    collected_count: int = 0
    forged_count: int = 0
    forged_type: str | None = None
    forged_quality: str | None = None
    used_universal: bool = False
    active_forging_type: str | None = None
    active_forging_quality: str | None = None
    remaining_s: int | None = None
    next_due_at_ms: int | None = None
    forge_level: int | None = None
    forge_exp_current: int | None = None
    forge_exp_total: int | None = None
    gold: int | None = None
    material_slots: dict[tuple[str, str], EquipMaterialSlot] = field(
        default_factory=dict
    )
    skipped_reason: str = ""
    reward_text: str = ""
    recent_ops: tuple[dict[str, Any], ...] = ()
    weekly_score_delta: int = 0
    weekly_suppressed: bool = False
    weekly_summary: str = ""


# ---------------------------------------------------------------------------
# 3. 纯解析辅助（数字 / 金币 / 倒计时 / 品质 / 绿色对勾）
# ---------------------------------------------------------------------------

_GOLD_NUM_RE = re.compile(r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*([万亿])?")
_FRACTION_RE = re.compile(r"(\d+)?\s*[/／]\s*(\d+)")
_LEVEL_RE = re.compile(r"锻造等级\s*[:：]?\s*(\d+)")
_HMS_RE = re.compile(r"(\d{1,2})\s*[:： ]\s*(\d{2})\s*[:： ]\s*(\d{2})")
_MS_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)")
_INT_RE = re.compile(r"\d+")


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_quality_code(raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    upper = text.upper()
    if upper in EQUIP_QUALITY_BY_CODE:
        return upper
    if text in EQUIP_QUALITY_BY_LABEL:
        return EQUIP_QUALITY_BY_LABEL[text].code
    return None


def normalize_equip_types(raw: Sequence[Any] | None) -> tuple[str, ...]:
    if not raw:
        return ()
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text in EQUIP_TYPE_TAB_MAP and text not in out:
            out.append(text)
    return tuple(out)


def normalize_equip_qualities(raw: Sequence[Any] | None) -> tuple[str, ...]:
    if not raw:
        return ()
    out: list[str] = []
    for item in raw:
        code = normalize_quality_code(item)
        if code is not None and code not in out:
            out.append(code)
    out.sort(key=lambda c: EQUIP_QUALITIES_ASC.index(c))
    return tuple(out)


def parse_equip_gold(text: str | None) -> int | None:
    """解析装备厂金币文本（支持 `166.60万`、`10万`、`50万`、`2000`、`108,958`）。"""
    clean = str(text or "").strip().replace(" ", "")
    if not clean:
        return None
    m = _GOLD_NUM_RE.search(clean)
    if m is None:
        return None
    num_str = m.group(1).replace(",", "")
    unit = m.group(2)
    try:
        val = float(num_str)
    except ValueError:
        return None
    if unit == "万":
        val *= 10_000.0
    elif unit == "亿":
        val *= 100_000_000.0
    result = int(round(val))
    return result if result >= 0 else None


def parse_equip_countdown_s(text: str | None) -> int | None:
    """解析装备打造耗时或剩余倒计时（容错全角冒号与 OCR 丢冒号空格）。"""
    clean = str(text or "").strip()
    if not clean:
        return None
    m = _HMS_RE.search(clean)
    if m is not None:
        h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 0 <= mi < 60 and 0 <= s < 60:
            total = h * 3600 + mi * 60 + s
            return total if total > 0 else None
    m2 = _MS_RE.search(clean)
    if m2 is not None:
        mi, s = int(m2.group(1)), int(m2.group(2))
        if 0 <= s < 60:
            total = mi * 60 + s
            return total if total > 0 else None
    return None


_EQUIP_TYPE_OCR_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("枪械", ("枪械", "枪机", "枪城")),
    ("防具", ("防具", "防弹")),
    ("兵刃", ("兵刃", "兵刀", "兵力", "兵羽")),
)


def parse_equip_material_label(text: str | None) -> tuple[str | None, str | None]:
    """从材料标题（如 `稀有枪械材料` / `超凡防弹纤维` / OCR 误读 `稀有兵刀材料`）解析 `(equip_type, quality_code)`。"""
    clean = str(text or "").strip()
    if not clean:
        return None, None
    quality_code: str | None = None
    for spec in EQUIP_QUALITY_SPECS:
        if spec.label in clean:
            quality_code = spec.code
            break
    equip_type: str | None = None
    for canonical, aliases in _EQUIP_TYPE_OCR_ALIASES:
        if any(alias in clean for alias in aliases):
            equip_type = canonical
            break
    return equip_type, quality_code


def detect_active_equip_tab_by_brightness(frame_bgr: Any) -> str | None:
    """正交视觉兜底：按三页签背景亮度差识别当前激活页签（激活白底约 190 vs 未激活灰底约 95）。"""
    if frame_bgr is None or not hasattr(frame_bgr, "shape"):
        return None
    h, w = frame_bgr.shape[:2]
    if h < 900 or w < 850:
        return None
    sx = w / 894.0
    sy = h / 1674.0
    y1, y2 = int(round(810 * sy)), int(round(868 * sy))
    scores: list[tuple[float, str]] = []
    for tab_name, (cx, _cy) in EQUIP_TYPE_TABS:
        x1 = max(0, int(round((cx - 90.0) * sx)))
        x2 = min(w, int(round((cx + 90.0) * sx)))
        if x2 <= x1 or y2 <= y1:
            continue
        patch = frame_bgr[y1:y2, x1:x2]
        scores.append((float(patch.mean()), tab_name))
    if len(scores) < 2:
        return None
    scores.sort(key=lambda item: item[0], reverse=True)
    top_lum, top_name = scores[0]
    second_lum, _ = scores[1]
    if top_lum >= 150.0 and (top_lum - second_lum) >= 45.0:
        return top_name
    return None


def _count_bright_green_px(
    frame_bgr: np.ndarray, roi: tuple[int, int, int, int]
) -> int:
    if frame_bgr is None or frame_bgr.size == 0:
        return 0
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = roi
    x1 = max(0, min(w, int(x1)))
    x2 = max(0, min(w, int(x2)))
    y1 = max(0, min(h, int(y1)))
    y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return 0
    crop = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 85)
        & (hsv[:, :, 1] >= 100)
        & (hsv[:, :, 2] >= 100)
    )
    return int(np.count_nonzero(mask))


def is_universal_checkbox_checked(frame_bgr: np.ndarray) -> bool:
    """判断装备厂「快速兑换」万能图纸复选框是否已勾选。"""
    return (
        _count_bright_green_px(frame_bgr, EQUIP_UNIVERSAL_CHECKBOX_ROI)
        >= EQUIP_UNIVERSAL_CHECKED_MIN_GREEN_PX
    )


def has_equip_shortcut_ready_badge(frame_bgr: np.ndarray) -> bool:
    """判断干净主界面左侧快捷栏装备厂图标右上角是否挂有锻造完工亮绿勾。"""
    return (
        _count_bright_green_px(frame_bgr, EQUIP_SHORTCUT_BADGE_ROI)
        >= EQUIP_SHORTCUT_BADGE_MIN_GREEN_PX
    )


def default_material_name(equip_type: str, quality_code: str) -> str:
    spec = EQUIP_QUALITY_BY_CODE[quality_code]
    if equip_type == "防具" and quality_code == "RED":
        return "超凡防弹纤维"
    return f"{spec.label}{equip_type}材料"


# ---------------------------------------------------------------------------
# 4. 面板 OCR 观测与选单决策
# ---------------------------------------------------------------------------


def _line_center(
    line: OcrLine,
    roi: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> tuple[float, float]:
    """将 `ocr_roi` 返回的 ROI 局部 bbox 中心还原至 894×1674 全图基准坐标。"""
    x1, y1, x2, y2 = line.bbox
    return (
        float(roi[0]) + (float(x1) + float(x2)) * 0.5,
        float(roi[1]) + (float(y1) + float(y2)) * 0.5,
    )


def _format_duration_display(seconds: int | None, fallback: str) -> str:
    if seconds is None or seconds <= 0:
        return fallback
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def observe_equip_panel(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> EquipPanelObservation:
    """对当前帧执行多区域结构化 OCR，返回装备厂面板完整观测结果。"""
    title_lines = ocr_roi(ctx, frame, EQUIP_TITLE_ROI, roi_name="equip_title")
    header_lines = ocr_roi(ctx, frame, EQUIP_HEADER_ROI, roi_name="equip_header")
    tabs_lines = ocr_roi(ctx, frame, EQUIP_TABS_ROI, roi_name="equip_tabs")
    detail_name_lines = ocr_roi(
        ctx, frame, EQUIP_DETAIL_NAME_ROI, roi_name="equip_detail_name"
    )
    primary_btn_lines = ocr_roi(
        ctx, frame, EQUIP_PRIMARY_BTN_ROI, roi_name="equip_primary_btn"
    )

    title_text = " ".join(line.text for line in title_lines)
    header_text = " ".join(line.text for line in header_lines)
    tabs_text = " ".join(line.text for line in tabs_lines)
    primary_text = " ".join(line.text for line in primary_btn_lines)

    has_title = "装备厂" in title_text
    has_header = "锻造等级" in header_text
    has_tabs = sum(1 for kw in ("枪械", "防具", "兵刃") if kw in tabs_text) >= 2
    has_action = ("开始锻造" in primary_text) or ("加速" in primary_text)
    is_equip_panel = bool(
        (has_title and (has_header or has_tabs or has_action))
        or (has_header and has_tabs)
    )
    if not is_equip_panel:
        return EquipPanelObservation(
            is_equip_panel=False,
            state="unknown",
            raw_texts=tuple(
                t
                for t in (title_text.strip(), header_text.strip(), primary_text.strip())
                if t
            ),
        )

    # 锻造等级与经验
    forge_level: int | None = None
    forge_exp_current: int | None = None
    forge_exp_total: int | None = None
    m_lv = _LEVEL_RE.search(header_text)
    if m_lv is not None:
        forge_level = int(m_lv.group(1))
    m_exp = _FRACTION_RE.search(header_text)
    if m_exp is not None and m_exp.group(1) is not None:
        forge_exp_current = int(m_exp.group(1))
        forge_exp_total = int(m_exp.group(2))

    # 顶栏金币
    gold_lines = ocr_roi(ctx, frame, EQUIP_GOLD_ROI, roi_name="equip_gold")
    gold = parse_equip_gold(" ".join(line.text for line in gold_lines))

    # 当前选中详情名称
    material_name = ""
    active_type: str | None = None
    active_quality: str | None = None
    for line in detail_name_lines:
        et, qc = parse_equip_material_label(line.text)
        if et is not None or qc is not None:
            material_name = line.text.strip()
            active_type = et
            active_quality = qc
            break
    if active_type is None:
        active_type = detect_active_equip_tab_by_brightness(frame.frame_bgr)

    # 品质卡片行（识别已解锁档位与坐标）
    card_lines = ocr_roi(ctx, frame, EQUIP_CARD_ROW_ROI, roi_name="equip_card_row")
    card_fractions: dict[str, tuple[int | None, int, tuple[float, float]]] = {}
    for line in card_lines:
        m_frac = _FRACTION_RE.search(line.text)
        if m_frac is None:
            continue
        need = int(m_frac.group(2))
        spec = EQUIP_QUALITY_BY_NEED.get(need)
        if spec is None:
            continue
        stock_val = int(m_frac.group(1)) if m_frac.group(1) is not None else None
        cx, _cy = _line_center(line, EQUIP_CARD_ROW_ROI)
        card_fractions[spec.code] = (stock_val, need, (cx, 978.0))

    # 判定空闲 vs 锻造中
    forging_timer_lines = ocr_roi(
        ctx, frame, EQUIP_FORGING_TIMER_ROI, roi_name="equip_forging_timer"
    )
    remaining_s = parse_equip_countdown_s(
        " ".join(line.text for line in forging_timer_lines)
    )
    is_forging = ("加速" in primary_text) or (
        remaining_s is not None and "开始锻造" not in primary_text
    )

    if is_forging:
        return EquipPanelObservation(
            is_equip_panel=True,
            state="forging",
            forge_level=forge_level,
            forge_exp_current=forge_exp_current,
            forge_exp_total=forge_exp_total,
            gold=gold,
            active_type=active_type,
            active_quality=active_quality,
            material_name=material_name,
            remaining_s=remaining_s,
            card_fractions=card_fractions,
            raw_texts=tuple(
                t
                for t in (title_text.strip(), header_text.strip(), primary_text.strip())
                if t
            ),
        )

    # 空闲态：读取详情进度条、专属库存、万能库存、快速兑换勾选、打造耗时与金币花费
    progress_lines = ocr_roi(
        ctx, frame, EQUIP_DETAIL_PROGRESS_ROI, roi_name="equip_detail_progress"
    )
    dedicated_lines = ocr_roi(
        ctx, frame, EQUIP_DETAIL_DEDICATED_ROI, roi_name="equip_detail_dedicated"
    )
    universal_lines = ocr_roi(
        ctx, frame, EQUIP_UNIVERSAL_STOCK_ROI, roi_name="equip_universal_stock"
    )
    duration_lines = ocr_roi(
        ctx, frame, EQUIP_IDLE_DURATION_ROI, roi_name="equip_idle_duration"
    )

    progress_stock: int | None = None
    material_need: int | None = None
    for line in progress_lines:
        m_frac = _FRACTION_RE.search(line.text)
        if m_frac is not None:
            if m_frac.group(1) is not None:
                progress_stock = int(m_frac.group(1))
            material_need = int(m_frac.group(2))
            break

    if active_quality is None and material_need in EQUIP_QUALITY_BY_NEED:
        active_quality = EQUIP_QUALITY_BY_NEED[material_need].code

    universal_checked = is_universal_checkbox_checked(frame.frame_bgr)

    universal_stock: int | None = None
    for line in universal_lines:
        m_int = _INT_RE.search(line.text.replace(",", ""))
        if m_int is not None:
            universal_stock = int(m_int.group(0))
            break

    dedicated_stock: int | None = None
    for line in dedicated_lines:
        m_int = _INT_RE.search(line.text.replace(",", ""))
        if m_int is not None:
            dedicated_stock = int(m_int.group(0))
            break
    if dedicated_stock is None:
        if not universal_checked and progress_stock is not None:
            dedicated_stock = progress_stock
        elif (
            universal_checked
            and progress_stock is not None
            and universal_stock is not None
        ):
            dedicated_stock = max(0, progress_stock - universal_stock)
        elif (
            active_quality in card_fractions
            and card_fractions[active_quality][0] is not None
        ):
            dedicated_stock = card_fractions[active_quality][0]

    duration_s = parse_equip_countdown_s(" ".join(line.text for line in duration_lines))
    fallback_dur = (
        EQUIP_QUALITY_BY_CODE[active_quality].default_duration_text
        if active_quality in EQUIP_QUALITY_BY_CODE
        else "0:30:00"
    )
    duration_text = _format_duration_display(duration_s, fallback_dur)

    gold_cost: int | None = None
    for line in primary_btn_lines:
        if "开始锻造" in line.text:
            continue
        parsed_cost = parse_equip_gold(line.text)
        if parsed_cost is not None and parsed_cost > 0:
            gold_cost = parsed_cost
            break
    if gold_cost is None and active_quality in EQUIP_QUALITY_BY_CODE:
        gold_cost = EQUIP_QUALITY_BY_CODE[active_quality].gold_cost

    return EquipPanelObservation(
        is_equip_panel=True,
        state="idle",
        forge_level=forge_level,
        forge_exp_current=forge_exp_current,
        forge_exp_total=forge_exp_total,
        gold=gold,
        active_type=active_type,
        active_quality=active_quality,
        material_name=material_name,
        dedicated_stock=dedicated_stock,
        progress_stock=progress_stock,
        material_need=material_need,
        universal_stock=universal_stock,
        universal_checked=universal_checked,
        gold_cost=gold_cost,
        duration_text=duration_text,
        remaining_s=None,
        card_fractions=card_fractions,
        raw_texts=tuple(
            t
            for t in (title_text.strip(), header_text.strip(), primary_text.strip())
            if t
        ),
    )


def resolve_rotated_equip_types(
    make_types: Sequence[str] | None,
    *,
    last_forged_type: str | None = None,
) -> tuple[str, ...]:
    """按配置过滤并计算轮流打造顺序（不选 = 枪械/防具/兵刃依次轮换）。"""
    configured = normalize_equip_types(make_types)
    pool = configured if configured else EQUIP_TYPES
    if last_forged_type in pool and len(pool) > 1:
        idx = pool.index(last_forged_type)
        return tuple(pool[idx + 1 :] + pool[: idx + 1])
    return tuple(pool)


def resolve_ordered_equip_qualities(
    make_qualities: Sequence[str] | None,
    *,
    quality_order: str = "asc",
) -> tuple[str, ...]:
    """按配置过滤并按指定品质方向排序（`asc`：蓝→紫→橙→红；`desc`：红→橙→紫→蓝）。"""
    configured = normalize_equip_qualities(make_qualities)
    base = configured if configured else EQUIP_QUALITIES_ASC
    if str(quality_order or "asc").strip().lower() == "desc":
        return tuple(reversed(base))
    return base


def choose_equip_forge_candidate(
    slots: Mapping[tuple[str, str], EquipMaterialSlot],
    *,
    make_types: Sequence[str] | None,
    make_qualities: Sequence[str] | None,
    allow_universal: bool,
    gold: int | None,
    last_forged_type: str | None = None,
    quality_order: str | None = None,
) -> EquipForgeCandidate | None:
    """从已扫描的材料矩阵中挑选最优先的可打造 `(equip_type, quality_code)`。

    规则：
    1. 类型顺序：遵循 `makeTypes`（空=三类轮流，从 `last_forged_type` 下一类起）；
    2. 品质顺序：常规模式（`quality_order=None`）保持类型优先+低品质优先；
       周活动覆盖模式（`quality_order="asc"|"desc"`）品质优先、同品质内按类型轮换，
       防止高阶品质被其他类型的低阶品质遮蔽；
    3. 金币校验：若已观测到顶栏金币且低于该品质金币花费，跳过；
    4. 材料校验：专属库存 >= 需求时无需勾选万能图纸；仅当 `allow_universal=True` 且
       `专属库存 + 万能库存 >= 需求` 时允许勾选「快速兑换」补齐缺口。
    """
    ordered_types = resolve_rotated_equip_types(
        make_types, last_forged_type=last_forged_type
    )
    eff_order = (
        str(quality_order).strip().lower()
        if quality_order is not None
        else "asc"
    )
    ordered_qualities = resolve_ordered_equip_qualities(
        make_qualities, quality_order=eff_order
    )

    if quality_order is not None:
        search_pairs = (
            (equip_type, quality_code)
            for quality_code in ordered_qualities
            for equip_type in ordered_types
        )
    else:
        search_pairs = (
            (equip_type, quality_code)
            for equip_type in ordered_types
            for quality_code in ordered_qualities
        )

    for equip_type, quality_code in search_pairs:
        slot = slots.get((equip_type, quality_code))
        if slot is None or not slot.unlocked:
            continue
        if slot.material_stock is None or slot.material_need <= 0:
            continue
        if gold is not None and gold < slot.gold_cost:
            continue
        if slot.material_stock >= slot.material_need:
            return EquipForgeCandidate(
                equip_type=equip_type,
                quality_code=quality_code,
                needs_universal=False,
                material_stock=slot.material_stock,
                material_need=slot.material_need,
                universal_stock=slot.universal_stock or 0,
                gold_cost=slot.gold_cost,
                duration_text=slot.duration_text,
            )
        if (
            allow_universal
            and slot.universal_stock is not None
            and slot.material_stock + slot.universal_stock >= slot.material_need
        ):
            return EquipForgeCandidate(
                equip_type=equip_type,
                quality_code=quality_code,
                needs_universal=True,
                material_stock=slot.material_stock,
                material_need=slot.material_need,
                universal_stock=slot.universal_stock,
                gold_cost=slot.gold_cost,
                duration_text=slot.duration_text,
            )
    return None


def resolve_card_center(
    card_fractions: Mapping[str, tuple[int | None, int, tuple[float, float]]],
    quality_code: str,
) -> tuple[float, float] | None:
    """返回指定品质卡的点击坐标（优先使用本帧 OCR 实测中心，缺失时回退 S1/S2 默认几何）。"""
    hit = card_fractions.get(quality_code)
    if hit is not None:
        return hit[2]
    has_red = "RED" in card_fractions
    defaults = (
        EQUIP_DEFAULT_CARD_CENTERS_S2 if has_red else EQUIP_DEFAULT_CARD_CENTERS_S1
    )
    return defaults.get(quality_code)


def update_slots_from_obs(
    slots: dict[tuple[str, str], EquipMaterialSlot],
    obs: EquipPanelObservation,
    *,
    tab_type: str | None,
    detail_verified_keys: set[tuple[str, str]] | None = None,
) -> None:
    """将当前帧的卡面与详情观测合入材料矩阵（本轮详情栏优先于卡面数字，新帧卡面覆盖跨轮旧缓存）。"""
    effective_type = obs.active_type or tab_type
    if effective_type not in EQUIP_TYPE_TAB_MAP:
        return

    seen_qualities = set(obs.card_fractions.keys())
    if seen_qualities:
        for spec in EQUIP_QUALITY_SPECS:
            key = (effective_type, spec.code)
            existing = slots.get(key)
            if spec.code in obs.card_fractions:
                card_stock, card_need, card_center = obs.card_fractions[spec.code]
                keep_detail_stock = (
                    detail_verified_keys is not None
                    and key in detail_verified_keys
                    and existing is not None
                    and existing.material_stock is not None
                )
                resolved_stock = (
                    existing.material_stock
                    if keep_detail_stock
                    else (
                        card_stock
                        if card_stock is not None
                        else (existing.material_stock if existing is not None else None)
                    )
                )
                slots[key] = EquipMaterialSlot(
                    equip_type=effective_type,
                    quality_code=spec.code,
                    material_name=(
                        existing.material_name
                        if (existing and existing.material_name)
                        else default_material_name(effective_type, spec.code)
                    ),
                    material_stock=resolved_stock,
                    material_need=card_need or spec.material_need,
                    universal_stock=(
                        existing.universal_stock if existing is not None else None
                    ),
                    gold_cost=(
                        existing.gold_cost if existing is not None else spec.gold_cost
                    ),
                    duration_text=(
                        existing.duration_text
                        if existing is not None
                        else spec.default_duration_text
                    ),
                    unlocked=True,
                    unlock_text="",
                    card_center=card_center,
                )
            elif spec.code == "RED" and existing is None:
                slots[key] = EquipMaterialSlot(
                    equip_type=effective_type,
                    quality_code="RED",
                    material_name=default_material_name(effective_type, "RED"),
                    material_stock=0,
                    material_need=spec.material_need,
                    universal_stock=0,
                    gold_cost=spec.gold_cost,
                    duration_text=spec.default_duration_text,
                    unlocked=False,
                    unlock_text="S2解锁",
                    card_center=None,
                )

    if obs.active_quality in EQUIP_QUALITY_BY_CODE:
        q_code = obs.active_quality
        spec = EQUIP_QUALITY_BY_CODE[q_code]
        key = (effective_type, q_code)
        existing = slots.get(key)
        if detail_verified_keys is not None and obs.dedicated_stock is not None:
            detail_verified_keys.add(key)
        slots[key] = EquipMaterialSlot(
            equip_type=effective_type,
            quality_code=q_code,
            material_name=obs.material_name
            or (
                existing.material_name
                if existing
                else default_material_name(effective_type, q_code)
            ),
            material_stock=(
                obs.dedicated_stock
                if obs.dedicated_stock is not None
                else (existing.material_stock if existing else None)
            ),
            material_need=obs.material_need or spec.material_need,
            universal_stock=(
                obs.universal_stock
                if obs.universal_stock is not None
                else (existing.universal_stock if existing else None)
            ),
            gold_cost=obs.gold_cost or spec.gold_cost,
            duration_text=obs.duration_text or spec.default_duration_text,
            unlocked=True,
            unlock_text="",
            card_center=resolve_card_center(obs.card_fractions, q_code),
        )


def sync_universal_for_quality(
    slots: dict[tuple[str, str], EquipMaterialSlot],
    *,
    quality_code: str,
    universal_stock: int | None,
) -> None:
    """同一品质档的万能图纸在枪械/防具/兵刃之间共享，读取一次即可同步补齐。"""
    if universal_stock is None:
        return
    for equip_type in EQUIP_TYPES:
        key = (equip_type, quality_code)
        slot = slots.get(key)
        if slot is not None and slot.universal_stock is None:
            slots[key] = EquipMaterialSlot(
                equip_type=slot.equip_type,
                quality_code=slot.quality_code,
                material_name=slot.material_name,
                material_stock=slot.material_stock,
                material_need=slot.material_need,
                universal_stock=universal_stock,
                gold_cost=slot.gold_cost,
                duration_text=slot.duration_text,
                unlocked=slot.unlocked,
                unlock_text=slot.unlock_text,
                card_center=slot.card_center,
            )


def is_equip_level_up_overlay(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> bool:
    """检测当前帧是否为装备厂「锻造等级提升」全屏升级祝贺遮罩（高标题 ROI）。"""
    lines = ocr_roi(
        ctx,
        frame,
        MODAL_UPPER_HEADER_ROI,
        roi_name="modal_upper_header",
    )
    text = "".join(line.text.strip() for line in lines if line.text.strip())
    return any(kw in text for kw in EQUIP_LEVEL_UP_KEYWORDS)


__all__ = [
    "EQUIP_CARD_ROW_ROI",
    "EQUIP_CONGRATS_ROI",
    "EQUIP_COOLDOWN_KEY",
    "EQUIP_DEFAULT_CARD_CENTERS_S1",
    "EQUIP_DEFAULT_CARD_CENTERS_S2",
    "EQUIP_DEFAULT_RETRY_COOLDOWN_S",
    "EQUIP_DETAIL_DEDICATED_ROI",
    "EQUIP_DETAIL_NAME_ROI",
    "EQUIP_DETAIL_PROGRESS_ROI",
    "EQUIP_FORGE_FINISH_BUFFER_MS",
    "EQUIP_FORGING_TIMER_ROI",
    "EQUIP_FORGING_UNKNOWN_TIMER_COOLDOWN_S",
    "EQUIP_GOLD_ROI",
    "EQUIP_HEADER_ROI",
    "EQUIP_IDLE_DURATION_ROI",
    "EQUIP_LEVEL_UP_KEYWORDS",
    "EQUIP_PRIMARY_BTN_ROI",
    "EQUIP_QUALITIES_ASC",
    "EQUIP_QUALITY_BY_CODE",
    "EQUIP_QUALITY_BY_LABEL",
    "EQUIP_QUALITY_BY_NEED",
    "EQUIP_QUALITY_SPECS",
    "EQUIP_REWARD_DISMISS_PT",
    "EQUIP_SHORTCUT_BADGE_MIN_GREEN_PX",
    "EQUIP_SHORTCUT_BADGE_ROI",
    "EQUIP_SHORTCUT_PT",
    "EQUIP_START_FORGE_SAFE_PT",
    "EQUIP_TABS_ROI",
    "EQUIP_TITLE_ROI",
    "EQUIP_TYPES",
    "EQUIP_TYPE_TABS",
    "EQUIP_TYPE_TAB_MAP",
    "EQUIP_UNIVERSAL_CHECKBOX_PT",
    "EQUIP_UNIVERSAL_CHECKBOX_ROI",
    "EQUIP_UNIVERSAL_CHECKED_MIN_GREEN_PX",
    "EQUIP_UNIVERSAL_STOCK_ROI",
    "EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY",
    "EquipForgeCandidate",
    "EquipForgeResult",
    "EquipMaterialSlot",
    "EquipPanelObservation",
    "EquipQualitySpec",
    "choose_equip_forge_candidate",
    "default_material_name",
    "has_equip_shortcut_ready_badge",
    "is_equip_level_up_overlay",
    "is_universal_checkbox_checked",
    "normalize_equip_qualities",
    "normalize_equip_types",
    "normalize_quality_code",
    "observe_equip_panel",
    "parse_equip_countdown_s",
    "parse_equip_gold",
    "parse_equip_material_label",
    "resolve_card_center",
    "resolve_ordered_equip_qualities",
    "resolve_rotated_equip_types",
    "sync_universal_for_quality",
    "update_slots_from_obs",
]
