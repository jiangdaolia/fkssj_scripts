"""海兽培育室一期（`island.pet.breed:breed`）实机视觉常量、状态观测与选单策略。

基于 894×1674 基准坐标系实机标定（夹具目录 `data/runtime-artifacts/fixtures/pet_breed_live/`）：
- 左侧快捷栏海兽培育室入口 `PET_SHORTCUT_PT = (65.0, 775.0)`，完工绿勾角标位于 `(72, 715, 122, 768)`；
- 顶部右侧「可领取」卡片位于 `(700, 505, 885, 660)`，安全点击点取左偏走廊 `(730.0, 585.0)`，
  严格避开背景右侧商城列 `right_shop_and_packs_col`（`x1 = 755`）-25px，零命中黑名单；
- 3 个培育槽位位于 `y = 780..968`，通过底部倒计时条 OCR（`breeding`）与内部高光/锁孔像素特征
  精确区分 `breeding` / `empty`（白十字 `+`）/ `locked`（锁图标），绝不误点锁位；
- 品种标签栏位于 `y = 985..1065`（S1 含装甲鳌蟹/机械章鱼/铁炮鲨鱼/声波海豚，最右侧声波海豚取左偏安全点
  `(710.0, 1025.0)` 避让 `right_shop_and_packs_col`），品质卡位于 `y = 1110..1248`，详情栏位于 `y = 1320..1430`；
- 「快速兑换」（万能海兽图纸）复选框位于 `(535, 1335, 578, 1378)`（点击 `(556.0, 1356.0)`），勾选时呈现亮绿对勾；
- 「培育」主按钮安全点击点取右半区 `(525.0, 1575.0)`，严格避让全部付费硬黑名单区域；
- 严禁点击「自动培育」、「升级」、「兑换」、「海兽一览」、「喂养TA」及任何钻石弹窗。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island._equip_vision import (
    parse_equip_countdown_s,
    parse_equip_gold,
)
from backend.engine.modules.island._vision_helpers import ocr_roi
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# 1. 实机标定坐标与 ROI（894×1674 基准坐标系）
# ---------------------------------------------------------------------------

PET_SHORTCUT_PT: tuple[float, float] = (65.0, 775.0)
PET_SHORTCUT_BADGE_ROI: tuple[int, int, int, int] = (72, 715, 122, 768)

PET_CLAIM_CARD_ROI: tuple[int, int, int, int] = (700, 505, 885, 660)
PET_CLAIM_CARD_SAFE_PT: tuple[float, float] = (730.0, 585.0)
PET_REWARD_DISMISS_PT: tuple[float, float] = (447.0, 320.0)
PET_CONGRATS_ROI: tuple[int, int, int, int] = (180, 240, 720, 520)
PET_CONGRATS_FOOTER_ROI: tuple[int, int, int, int] = (260, 1480, 640, 1580)

PET_TITLE_ROI: tuple[int, int, int, int] = (280, 610, 610, 680)
PET_HEADER_ROI: tuple[int, int, int, int] = (45, 695, 620, 755)
PET_GOLD_ROI: tuple[int, int, int, int] = (145, 175, 315, 220)

PET_SPECIES_TABS_ROI: tuple[int, int, int, int] = (35, 985, 860, 1065)
PET_CARD_ROW_ROI: tuple[int, int, int, int] = (140, 1185, 780, 1248)
PET_DETAIL_NAME_ROI: tuple[int, int, int, int] = (185, 1320, 440, 1380)
PET_DETAIL_DEDICATED_ROI: tuple[int, int, int, int] = (95, 1380, 208, 1430)
PET_DETAIL_PROGRESS_ROI: tuple[int, int, int, int] = (335, 1380, 560, 1430)
PET_UNIVERSAL_CHECKBOX_ROI: tuple[int, int, int, int] = (535, 1335, 578, 1378)
PET_UNIVERSAL_CHECKBOX_PT: tuple[float, float] = (556.0, 1356.0)
PET_UNIVERSAL_STOCK_ROI: tuple[int, int, int, int] = (700, 1345, 835, 1395)
PET_BREEDING_TIMER_ROI: tuple[int, int, int, int] = (500, 1315, 810, 1365)
PET_IDLE_DURATION_ROI: tuple[int, int, int, int] = (365, 1465, 570, 1518)
PET_PRIMARY_BTN_ROI: tuple[int, int, int, int] = (310, 1515, 585, 1640)
PET_START_BREED_SAFE_PT: tuple[float, float] = (525.0, 1575.0)

PET_SPECIES_SAFE_MAX_X: float = 730.0
PET_SPECIES_SAFE_MIN_Y: float = 1015.0
PET_CARD_SAFE_MAX_X: float = 730.0
PET_CARD_SAFE_MIN_Y: float = 1140.0
PET_CARD_SAFE_MAX_Y: float = 1185.0

PET_SLOT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "index": 1,
        "roi": (70, 780, 240, 968),
        "icon_roi": (70, 800, 240, 925),
        "timer_roi": (85, 925, 225, 965),
        "center": (155.0, 868.0),
    },
    {
        "index": 2,
        "roi": (263, 780, 433, 968),
        "icon_roi": (263, 800, 433, 925),
        "timer_roi": (278, 925, 418, 965),
        "center": (348.0, 868.0),
    },
    {
        "index": 3,
        "roi": (456, 780, 626, 968),
        "icon_roi": (456, 800, 626, 925),
        "timer_roi": (471, 925, 611, 965),
        "center": (541.0, 868.0),
    },
)

PET_SPECIES_ALL: tuple[str, ...] = (
    "声波海豚",
    "铁炮鲨鱼",
    "机械章鱼",
    "装甲鳌蟹",
    "蓝血鲎",
    "铁甲人鱼",
)

# S1 四品种默认安全点击点（声波海豚取左偏 x=710 < 755 避开 right_shop_and_packs_col）
PET_DEFAULT_SPECIES_TABS: dict[str, tuple[float, float]] = {
    "装甲鳌蟹": (135.0, 1025.0),
    "机械章鱼": (340.0, 1025.0),
    "铁炮鲨鱼": (545.0, 1025.0),
    "声波海豚": (710.0, 1025.0),
}

# 基因名称简称映射（如「稀有海豚基因」->「声波海豚」）
_PET_SPECIES_ALIASES: tuple[tuple[str, str], ...] = (
    ("海豚", "声波海豚"),
    ("鲨鱼", "铁炮鲨鱼"),
    ("章鱼", "机械章鱼"),
    ("鳌蟹", "装甲鳌蟹"),
    ("蓝血鲎", "蓝血鲎"),
    ("鲎", "蓝血鲎"),
    ("人鱼", "铁甲人鱼"),
)

# S1 三卡默认中心坐标（S2 四卡出现时由卡面 `X/80 /400 /800 /1600` 动态定位覆盖）
PET_DEFAULT_CARD_CENTERS_S1: dict[str, tuple[float, float]] = {
    "BLUE": (275.0, 1175.0),
    "PURPLE": (470.0, 1175.0),
    "ORANGE": (615.0, 1175.0),
}
PET_DEFAULT_CARD_CENTERS_S2: dict[str, tuple[float, float]] = {
    "BLUE": (225.0, 1175.0),
    "PURPLE": (373.0, 1175.0),
    "ORANGE": (521.0, 1175.0),
    "RED": (669.0, 1175.0),
}

# 绿色对勾实测像素数：勾选约 556 px / 快捷栏绿勾约 525 px，未勾/无勾为 0 px
PET_UNIVERSAL_CHECKED_MIN_GREEN_PX = 120
PET_SHORTCUT_BADGE_MIN_GREEN_PX = 180

# 槽位三分类像素阈值（实测 empty: bright=1544..1555, c_bright=330..332; locked: bright=0, c_dark=396）
PET_SLOT_EMPTY_MIN_BRIGHT_PX = 500
PET_SLOT_EMPTY_MIN_CENTER_BRIGHT_PX = 120
PET_SLOT_LOCKED_MAX_BRIGHT_PX = 120
PET_SLOT_LOCKED_MIN_CENTER_DARK_PX = 180

# 物种标签栏选中态白色底板像素比例阈值（实测激活 tab 0.36..0.59，未选中 tab 0.00）
PET_ACTIVE_TAB_MIN_WHITE_RATIO = 0.20
PET_ACTIVE_TAB_MIN_MARGIN = 0.15

PET_BREED_COOLDOWN_KEY = "breed_next_due_at"
PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY = "weekly_aligned_due_at"
PET_BREED_DEFAULT_RETRY_COOLDOWN_S = 1800
PET_BREED_FINISH_BUFFER_MS = 3_000


@dataclass(frozen=True)
class PetQualitySpec:
    """海兽培育品质档元信息（与 `schema.json` 蓝→紫→橙→红一致）。"""

    code: str
    label: str
    color: str
    material_need: int
    gold_cost: int
    default_duration_text: str
    default_duration_s: int


PET_QUALITY_SPECS: tuple[PetQualitySpec, ...] = (
    PetQualitySpec("BLUE", "稀有", "blue", 80, 4_000, "04:00:00", 14_400),
    PetQualitySpec("PURPLE", "史诗", "purple", 400, 20_000, "12:00:00", 43_200),
    PetQualitySpec("ORANGE", "传说", "orange", 800, 250_000, "36:00:00", 129_600),
    PetQualitySpec("RED", "超凡", "red", 1600, 1_000_000, "72:00:00", 259_200),
)
PET_QUALITY_BY_CODE: dict[str, PetQualitySpec] = {
    spec.code: spec for spec in PET_QUALITY_SPECS
}
PET_QUALITY_BY_LABEL: dict[str, PetQualitySpec] = {
    spec.label: spec for spec in PET_QUALITY_SPECS
}
PET_QUALITY_BY_NEED: dict[int, PetQualitySpec] = {
    spec.material_need: spec for spec in PET_QUALITY_SPECS
}
PET_QUALITIES_ASC: tuple[str, ...] = tuple(spec.code for spec in PET_QUALITY_SPECS)


# ---------------------------------------------------------------------------
# 2. 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PetBreedSlotState:
    """单个培育槽位的实机状态观测。"""

    slot_index: int
    state: str  # "breeding" | "empty" | "locked" | "unknown"
    remaining_s: int | None = None
    center: tuple[float, float] = (155.0, 868.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slotIndex": self.slot_index,
            "state": self.state,
            "remainingS": self.remaining_s,
        }


@dataclass(frozen=True)
class PetGeneStockSlot:
    """单个（海兽品种 × 品质档）基因材料快照。"""

    species: str
    quality_code: str
    material_name: str = ""
    material_stock: int | None = None
    material_need: int = 80
    universal_stock: int | None = None
    gold_cost: int = 4_000
    duration_text: str = "04:00:00"
    card_center: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "species": self.species,
            "qualityCode": self.quality_code,
            "materialName": self.material_name,
            "materialStock": self.material_stock,
            "materialNeed": self.material_need,
            "universalStock": self.universal_stock,
            "goldCost": self.gold_cost,
            "durationText": self.duration_text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PetGeneStockSlot | None":
        species = normalize_pet_species_name(data.get("species"))
        quality_code = normalize_pet_quality_code(data.get("qualityCode"))
        if species is None or quality_code is None:
            return None
        spec = PET_QUALITY_BY_CODE[quality_code]
        return cls(
            species=species,
            quality_code=quality_code,
            material_name=str(data.get("materialName") or "").strip(),
            material_stock=_opt_int(data.get("materialStock")),
            material_need=_opt_int(data.get("materialNeed")) or spec.material_need,
            universal_stock=_opt_int(data.get("universalStock")),
            gold_cost=_opt_int(data.get("goldCost")) or spec.gold_cost,
            duration_text=str(data.get("durationText") or spec.default_duration_text).strip(),
        )


@dataclass(frozen=True)
class PetBreedPanelObservation:
    """海兽培育室面板单帧结构化观测。"""

    is_pet_breed_panel: bool
    has_claimable: bool = False
    view_mode: str = "unknown"  # "empty_slot" | "breeding_slot" | "unknown"
    breed_level: int | None = None
    breed_exp_current: int | None = None
    breed_exp_total: int | None = None
    gold: int | None = None
    slots: tuple[PetBreedSlotState, ...] = ()
    visible_species_tabs: dict[str, tuple[float, float]] = field(default_factory=dict)
    active_species: str | None = None
    active_quality: str | None = None
    material_name: str = ""
    dedicated_stock: int | None = None
    progress_stock: int | None = None
    material_need: int | None = None
    universal_stock: int | None = None
    universal_checked: bool = False
    gold_cost: int | None = None
    duration_text: str | None = None
    selected_remaining_s: int | None = None
    card_fractions: dict[str, tuple[int | None, int, tuple[float, float]]] = field(
        default_factory=dict
    )
    raw_texts: tuple[str, ...] = ()

    @property
    def shortest_breeding_remaining_s(self) -> int | None:
        times = [
            s.remaining_s
            for s in self.slots
            if s.state == "breeding" and s.remaining_s is not None and s.remaining_s > 0
        ]
        if self.selected_remaining_s is not None and self.selected_remaining_s > 0:
            times.append(self.selected_remaining_s)
        return min(times) if times else None

    @property
    def empty_slot_indices(self) -> tuple[int, ...]:
        return tuple(s.slot_index for s in self.slots if s.state == "empty")


@dataclass(frozen=True)
class PetBreedCandidate:
    """选中的可培育目标（海兽品种 × 品质档 × 是否需勾选快速兑换）。"""

    species: str
    quality_code: str
    needs_universal: bool
    material_stock: int
    material_need: int
    universal_stock: int
    gold_cost: int
    duration_text: str


@dataclass(frozen=True)
class PetBreedResult:
    """单轮海兽培育室执行结果（供卡片投影、事件记录与调度唤醒使用）。"""

    verified: bool
    panel_state: str  # "breeding" | "idle" | "blocked" | "unknown"
    claimed_count: int = 0
    bred_count: int = 0
    bred_entries: tuple[dict[str, Any], ...] = ()
    daily_breed_done: bool = False
    daily_breed_triggered: bool = False
    slots: tuple[PetBreedSlotState, ...] = ()
    shortest_remaining_s: int | None = None
    next_due_at_ms: int | None = None
    breed_level: int | None = None
    breed_exp_current: int | None = None
    breed_exp_total: int | None = None
    gold: int | None = None
    gene_slots: dict[tuple[str, str], PetGeneStockSlot] = field(default_factory=dict)
    skipped_reason: str = ""
    reward_text: str = ""
    recent_ops: tuple[dict[str, Any], ...] = ()
    weekly_score_delta: int = 0
    weekly_suppressed: bool = False
    weekly_summary: str = ""


# ---------------------------------------------------------------------------
# 3. 纯解析辅助（品质 / 品种 / 基因名 / 金币 / 倒计时 / 绿色对勾）
# ---------------------------------------------------------------------------

_FRACTION_RE = re.compile(r"(\d+)?\s*[/／]\s*(\d+)")
_LEVEL_RE = re.compile(r"培育等级\s*[:：]?\s*(\d+)")
_INT_RE = re.compile(r"\d+")
_DURATION_TOKEN_RE = re.compile(r"\d{1,2}:\d{2}:\d{2}")


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_pet_quality_code(raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    upper = text.upper()
    if upper in PET_QUALITY_BY_CODE:
        return upper
    if text in PET_QUALITY_BY_LABEL:
        return PET_QUALITY_BY_LABEL[text].code
    return None


def normalize_pet_species_name(raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text in PET_SPECIES_ALL:
        return text
    for alias, canonical in _PET_SPECIES_ALIASES:
        if alias in text:
            return canonical
    return None


def normalize_pet_species_list(raw: Sequence[Any] | None) -> tuple[str, ...]:
    if not raw:
        return ()
    out: list[str] = []
    for item in raw:
        name = normalize_pet_species_name(item)
        if name is not None and name not in out:
            out.append(name)
    return tuple(out)


def resolve_allowed_pet_qualities(
    breed_min_quality: Any,
    *,
    quality_order: str | None = None,
) -> tuple[str, ...]:
    """按 schema 语义解析「最低品质」：培育该品质及以下的海兽；默认蓝→紫→橙→红，支持 `desc` 高阶优先；不选则不培育。"""
    cap_code = normalize_pet_quality_code(breed_min_quality)
    if cap_code is None:
        return ()
    cap_idx = PET_QUALITIES_ASC.index(cap_code)
    base = PET_QUALITIES_ASC[: cap_idx + 1]
    if str(quality_order or "asc").strip().lower() == "desc":
        return tuple(reversed(base))
    return base


def parse_pet_gold(text: str | None) -> int | None:
    return parse_equip_gold(text)


def parse_pet_countdown_s(text: str | None) -> int | None:
    return parse_equip_countdown_s(text)


def parse_pet_gene_label(text: str | None) -> tuple[str | None, str | None]:
    """从「稀有海豚基因」「史诗章鱼基因」等基因名称反推 `(species, quality_code)`。"""
    clean = str(text or "").strip()
    if not clean:
        return (None, None)
    quality: str | None = None
    for spec in PET_QUALITY_SPECS:
        if spec.label in clean:
            quality = spec.code
            break
    species = normalize_pet_species_name(clean)
    return (species, quality)


def default_pet_gene_name(species: str, quality_code: str) -> str:
    spec = PET_QUALITY_BY_CODE.get(quality_code)
    label = spec.label if spec is not None else quality_code
    short = species[-2:] if len(species) >= 2 else species
    return f"{label}{short}基因"


def _parse_fraction(text: str | None) -> tuple[int | None, int] | None:
    clean = str(text or "").strip().replace(" ", "")
    m = _FRACTION_RE.search(clean)
    if m is None:
        return None
    cur = int(m.group(1)) if m.group(1) else None
    need = int(m.group(2))
    return (cur, need)


def _count_green_pixels(frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> int:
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
    mask = cv2.inRange(hsv, np.array([35, 100, 100]), np.array([85, 255, 255]))
    return int(np.count_nonzero(mask))


def has_pet_shortcut_ready_badge(frame_bgr: np.ndarray) -> bool:
    """检测干净主界面左侧海兽培育室快捷图标右上角是否存在绿色完工对勾。"""
    return _count_green_pixels(frame_bgr, PET_SHORTCUT_BADGE_ROI) >= PET_SHORTCUT_BADGE_MIN_GREEN_PX


def is_pet_universal_checkbox_checked(frame_bgr: np.ndarray) -> bool:
    """检测海兽培育室详情栏「快速兑换」复选框当前是否处于亮绿勾选状态。"""
    return (
        _count_green_pixels(frame_bgr, PET_UNIVERSAL_CHECKBOX_ROI)
        >= PET_UNIVERSAL_CHECKED_MIN_GREEN_PX
    )


def classify_pet_slot_visual(
    frame_bgr: np.ndarray,
    icon_roi: tuple[int, int, int, int],
    *,
    timer_s: int | None,
) -> str:
    """结合底部倒计时 OCR 与槽位中心像素特征，三分类培育槽状态：`breeding` / `empty` / `locked`。"""
    if timer_s is not None:
        return "breeding"
    if frame_bgr is None or frame_bgr.size == 0:
        return "unknown"
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = icon_roi
    x1 = max(0, min(w, int(x1)))
    x2 = max(0, min(w, int(x2)))
    y1 = max(0, min(h, int(y1)))
    y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return "unknown"
    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ch, cw = gray.shape
    bright = int(np.count_nonzero(gray > 235))
    center_bright = int(
        np.count_nonzero(gray[ch // 2 - 10 : ch // 2 + 10, cw // 2 - 10 : cw // 2 + 10] > 230)
    )
    center_dark = int(
        np.count_nonzero(gray[ch // 2 - 5 : ch // 2 + 25, cw // 2 - 12 : cw // 2 + 12] < 90)
    )
    if (
        bright >= PET_SLOT_EMPTY_MIN_BRIGHT_PX
        and center_bright >= PET_SLOT_EMPTY_MIN_CENTER_BRIGHT_PX
    ):
        return "empty"
    if (
        bright <= PET_SLOT_LOCKED_MAX_BRIGHT_PX
        and center_dark >= PET_SLOT_LOCKED_MIN_CENTER_DARK_PX
    ):
        return "locked"
    return "unknown"


def is_pet_congrats_modal(lines: Sequence[OcrLine]) -> bool:
    """判断当前是否为海兽领取后的「恭喜获得」结算层（容错艺术字 OCR 抖动）。"""
    joined = " ".join(str(line.text or "") for line in lines)
    return (
        "恭喜获得" in joined
        or "点击空白区域关闭" in joined
        or ("空白区域" in joined and "关闭" in joined)
    )


# ---------------------------------------------------------------------------
# 4. 面板结构化观测
# ---------------------------------------------------------------------------


def _extract_matched_species(text: str | None) -> tuple[str, ...]:
    clean = str(text or "").strip()
    if not clean:
        return ()
    matched: list[str] = []
    for alias, canonical in _PET_SPECIES_ALIASES:
        if alias in clean and canonical not in matched:
            matched.append(canonical)
    return tuple(matched)


def _detect_highlighted_species_tab(
    frame_bgr: np.ndarray,
    tab_centers: Mapping[str, tuple[float, float]],
) -> str | None:
    """当详情区基因名 OCR 抖动时，通过物种标签栏白色选中底板兜底识别当前激活品种。"""
    if frame_bgr is None or frame_bgr.size == 0 or not tab_centers:
        return None
    h, w = frame_bgr.shape[:2]
    scores: list[tuple[float, str]] = []
    for species, (tx, ty) in tab_centers.items():
        x1 = max(0, min(w, int(tx - 40)))
        x2 = max(0, min(w, int(tx + 20)))
        y1 = max(0, min(h, int(ty - 20)))
        y2 = max(0, min(h, int(ty + 20)))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        white_ratio = float(np.mean(gray > 210))
        scores.append((white_ratio, species))
    if not scores:
        return None
    scores.sort(key=lambda item: item[0], reverse=True)
    best_ratio, best_species = scores[0]
    second_ratio = scores[1][0] if len(scores) > 1 else 0.0
    if (
        best_ratio >= PET_ACTIVE_TAB_MIN_WHITE_RATIO
        and (best_ratio - second_ratio) >= PET_ACTIVE_TAB_MIN_MARGIN
    ):
        return best_species
    return None


def _roi_center(line: OcrLine, roi: tuple[int, int, int, int]) -> tuple[float, float]:
    bx1, by1, bx2, by2 = line.bbox
    return (float(roi[0] + (bx1 + bx2) * 0.5), float(roi[1] + (by1 + by2) * 0.5))


def _clamp_species_click_pt(x: float, y: float) -> tuple[float, float]:
    """夹紧动态品种标签点击点，严格避开 `right_shop_and_packs_col` (x>=755) 与 `material_selectable_pack_use` (y<=1005)。"""
    return (min(float(x), PET_SPECIES_SAFE_MAX_X), max(PET_SPECIES_SAFE_MIN_Y, float(y)))


def _clamp_card_click_pt(x: float, y: float) -> tuple[float, float]:
    """夹紧动态品质卡点击点，严格避开 `right_shop_and_packs_col` / `farm_auto_plant_vip` / `shortage_modal_buy_diamond`。"""
    return (
        min(float(x), PET_CARD_SAFE_MAX_X),
        min(PET_CARD_SAFE_MAX_Y, max(PET_CARD_SAFE_MIN_Y, float(y) - 35.0)),
    )


def resolve_pet_card_center(
    quality_code: str,
    card_fractions: Mapping[str, tuple[int | None, int, tuple[float, float]]],
) -> tuple[float, float]:
    if quality_code in card_fractions:
        return card_fractions[quality_code][2]
    has_red = "RED" in card_fractions or len(card_fractions) >= 4
    defaults = PET_DEFAULT_CARD_CENTERS_S2 if has_red else PET_DEFAULT_CARD_CENTERS_S1
    return defaults.get(quality_code, PET_DEFAULT_CARD_CENTERS_S1["BLUE"])


def observe_pet_breed_panel(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> PetBreedPanelObservation:
    """从单帧画面结构化解析海兽培育室状态、3 个槽位、品种栏、品质卡与详情栏。"""
    title_lines = ocr_roi(ctx, frame, PET_TITLE_ROI, roi_name="pet_breed_title")
    header_lines = ocr_roi(ctx, frame, PET_HEADER_ROI, roi_name="pet_breed_header")
    title_text = " ".join(line.text for line in title_lines)
    header_text = " ".join(line.text for line in header_lines)

    is_panel = (
        ("海兽培育室" in title_text)
        or ("海兽" in title_text and "培育" in title_text)
        or ("培育等级" in header_text)
    )
    if not is_panel:
        return PetBreedPanelObservation(
            is_pet_breed_panel=False,
            raw_texts=tuple(line.text for line in (*title_lines, *header_lines)),
        )

    # 1. 培育等级 & 经验
    breed_level: int | None = None
    breed_exp_cur: int | None = None
    breed_exp_total: int | None = None
    m_lv = _LEVEL_RE.search(header_text)
    if m_lv is not None:
        breed_level = int(m_lv.group(1))
    for line in header_lines:
        frac = _parse_fraction(line.text)
        if frac is not None and frac[1] >= 100:
            breed_exp_cur, breed_exp_total = frac
            break

    # 2. 金币
    gold_lines = ocr_roi(ctx, frame, PET_GOLD_ROI, roi_name="pet_breed_gold")
    gold: int | None = None
    for line in gold_lines:
        parsed_gold = parse_pet_gold(line.text)
        if parsed_gold is not None:
            gold = parsed_gold
            break

    # 3. 顶部右侧「可领取」卡片
    claim_lines = ocr_roi(ctx, frame, PET_CLAIM_CARD_ROI, roi_name="pet_breed_claim_card")
    claim_text = " ".join(line.text for line in claim_lines)
    has_claimable = "可领取" in claim_text or "领取" in claim_text

    # 4. 3 个培育槽位状态
    slot_states: list[PetBreedSlotState] = []
    for spec in PET_SLOT_SPECS:
        idx = int(spec["index"])
        timer_lines = ocr_roi(
            ctx,
            frame,
            spec["timer_roi"],
            roi_name=f"pet_breed_slot{idx}_timer",
        )
        slot_timer_s: int | None = None
        for line in timer_lines:
            parsed_s = parse_pet_countdown_s(line.text)
            if parsed_s is not None:
                slot_timer_s = parsed_s
                break
        st = classify_pet_slot_visual(
            frame.frame_bgr,
            spec["icon_roi"],
            timer_s=slot_timer_s,
        )
        slot_states.append(
            PetBreedSlotState(
                slot_index=idx,
                state=st,
                remaining_s=slot_timer_s,
                center=tuple(spec["center"]),
            )
        )

    # 5. 判断当前下方主面板视图：空槽培育页 vs 培育中喂养页
    primary_lines = ocr_roi(ctx, frame, PET_PRIMARY_BTN_ROI, roi_name="pet_breed_primary_btn")
    primary_text = " ".join(line.text for line in primary_lines)
    tabs_lines = ocr_roi(ctx, frame, PET_SPECIES_TABS_ROI, roi_name="pet_breed_species_tabs")
    tabs_text = " ".join(line.text for line in tabs_lines)

    visible_species_tabs: dict[str, tuple[float, float]] = {}
    for line in tabs_lines:
        matched_species = _extract_matched_species(line.text)
        if len(matched_species) == 1:
            cx, cy = _roi_center(line, PET_SPECIES_TABS_ROI)
            visible_species_tabs[matched_species[0]] = _clamp_species_click_pt(cx, cy)

    if "喂养" in primary_text or "所需食物" in tabs_text:
        breeding_timer_lines = ocr_roi(
            ctx,
            frame,
            PET_BREEDING_TIMER_ROI,
            roi_name="pet_breed_selected_timer",
        )
        selected_remaining_s: int | None = None
        for line in breeding_timer_lines:
            parsed_s = parse_pet_countdown_s(line.text)
            if parsed_s is not None:
                selected_remaining_s = parsed_s
                break
        return PetBreedPanelObservation(
            is_pet_breed_panel=True,
            has_claimable=has_claimable,
            view_mode="breeding_slot",
            breed_level=breed_level,
            breed_exp_current=breed_exp_cur,
            breed_exp_total=breed_exp_total,
            gold=gold,
            slots=tuple(slot_states),
            selected_remaining_s=selected_remaining_s,
            raw_texts=tuple(
                line.text
                for line in (*title_lines, *header_lines, *claim_lines, *primary_lines, *breeding_timer_lines)
            ),
        )

    # 6. 空槽培育页：解析品质卡行、详情栏、「快速兑换」复选框、耗时与金币消耗
    card_lines = ocr_roi(ctx, frame, PET_CARD_ROW_ROI, roi_name="pet_breed_cards")
    card_fractions: dict[str, tuple[int | None, int, tuple[float, float]]] = {}
    for line in card_lines:
        frac = _parse_fraction(line.text)
        if frac is None:
            continue
        cur_val, need_val = frac
        qspec = PET_QUALITY_BY_NEED.get(need_val)
        if qspec is None:
            continue
        cx, cy = _roi_center(line, PET_CARD_ROW_ROI)
        card_fractions[qspec.code] = (cur_val, need_val, _clamp_card_click_pt(cx, cy))

    detail_name_lines = ocr_roi(ctx, frame, PET_DETAIL_NAME_ROI, roi_name="pet_breed_detail_name")
    raw_material_name = " ".join(line.text.strip() for line in detail_name_lines if line.text.strip())
    active_species, active_quality = parse_pet_gene_label(raw_material_name)
    material_name = (
        raw_material_name if (active_species is not None or active_quality is not None) else ""
    )
    if active_species is None:
        tab_probe_centers: dict[str, tuple[float, float]] = dict(PET_DEFAULT_SPECIES_TABS)
        tab_probe_centers.update(visible_species_tabs)
        active_species = _detect_highlighted_species_tab(frame.frame_bgr, tab_probe_centers)

    dedicated_lines = ocr_roi(
        ctx, frame, PET_DETAIL_DEDICATED_ROI, roi_name="pet_breed_detail_dedicated"
    )
    dedicated_stock: int | None = None
    for line in dedicated_lines:
        m_int = _INT_RE.search(line.text.replace(",", ""))
        if m_int is not None:
            dedicated_stock = int(m_int.group(0))
            break

    progress_lines = ocr_roi(
        ctx, frame, PET_DETAIL_PROGRESS_ROI, roi_name="pet_breed_detail_progress"
    )
    progress_stock: int | None = None
    material_need: int | None = None
    for line in progress_lines:
        frac = _parse_fraction(line.text)
        if frac is not None and frac[1] in PET_QUALITY_BY_NEED:
            progress_stock, material_need = frac
            if active_quality is None:
                active_quality = PET_QUALITY_BY_NEED[frac[1]].code
            break

    universal_checked = is_pet_universal_checkbox_checked(frame.frame_bgr)
    if not universal_checked and progress_stock is not None:
        dedicated_stock = progress_stock

    universal_lines = ocr_roi(
        ctx, frame, PET_UNIVERSAL_STOCK_ROI, roi_name="pet_breed_universal_stock"
    )
    universal_stock: int | None = None
    for line in universal_lines:
        m_int = _INT_RE.search(line.text.replace(",", ""))
        if m_int is not None:
            universal_stock = int(m_int.group(0))
            break

    duration_lines = ocr_roi(ctx, frame, PET_IDLE_DURATION_ROI, roi_name="pet_breed_duration")
    duration_text: str | None = None
    for line in duration_lines:
        if parse_pet_countdown_s(line.text) is not None:
            m_dur = _DURATION_TOKEN_RE.search(line.text)
            duration_text = m_dur.group(0) if m_dur is not None else line.text.strip()
            break

    gold_cost: int | None = None
    for line in primary_lines:
        if "培育" in line.text:
            continue
        parsed_cost = parse_pet_gold(line.text)
        if parsed_cost is not None and parsed_cost >= 1000:
            gold_cost = parsed_cost
            break

    view_mode = "empty_slot" if ("培育" in primary_text or visible_species_tabs or card_fractions) else "unknown"
    return PetBreedPanelObservation(
        is_pet_breed_panel=True,
        has_claimable=has_claimable,
        view_mode=view_mode,
        breed_level=breed_level,
        breed_exp_current=breed_exp_cur,
        breed_exp_total=breed_exp_total,
        gold=gold,
        slots=tuple(slot_states),
        visible_species_tabs=visible_species_tabs,
        active_species=active_species,
        active_quality=active_quality,
        material_name=material_name,
        dedicated_stock=dedicated_stock,
        progress_stock=progress_stock,
        material_need=material_need,
        universal_stock=universal_stock,
        universal_checked=universal_checked,
        gold_cost=gold_cost,
        duration_text=duration_text,
        card_fractions=card_fractions,
        raw_texts=tuple(
            line.text
            for line in (
                *title_lines,
                *header_lines,
                *claim_lines,
                *tabs_lines,
                *card_lines,
                *detail_name_lines,
                *progress_lines,
                *primary_lines,
            )
        ),
    )


# ---------------------------------------------------------------------------
# 5. 纯领域选单策略（品种轮换 / 最低品质上限 / 每日养一只 / 万能图纸 / 金币校验）
# ---------------------------------------------------------------------------


def resolve_rotated_pet_species(
    configured_species: Sequence[str],
    last_bred_species: str | None,
) -> tuple[str, ...]:
    """按配置白名单生成轮换顺序（不选则空；若上次培育过其中某品种，从其后一位开始轮换）。"""
    ordered = normalize_pet_species_list(configured_species)
    if not ordered:
        return ()
    if last_bred_species in ordered and len(ordered) > 1:
        idx = ordered.index(last_bred_species)
        return ordered[idx + 1 :] + ordered[: idx + 1]
    return ordered


def choose_pet_breed_candidate(
    slots: Mapping[tuple[str, str], PetGeneStockSlot],
    *,
    configured_species: Sequence[str],
    breed_min_quality: Any,
    allow_universal: bool,
    current_gold: int | None,
    last_bred_species: str | None = None,
    daily_only: bool = False,
    quality_order: str | None = None,
) -> PetBreedCandidate | None:
    """从已扫描的基因矩阵中选出首个可培育目标。

    规则（严格对齐 `schema.json` 与 ADR-0035）：
    - `configured_species` 为空或 `breed_min_quality` 未选时，返回 `None`（不培育）；
    - 外层按允许品质顺序遍历（默认 `asc` 蓝→紫→橙→红；周二窗口可按 `quality_order="desc"` 覆盖为高阶优先）；
    - `daily_only=True`（每日养一只）始终锁定最低品质（蓝档），即使传入 `quality_order="desc"` 也绝不升档；
    - 内层按 `configured_species` 轮换顺序尝试；
    - 优先使用纯专属基因（`dedicated >= need`），不足时仅在 `allow_universal=True` 且
      `dedicated + universal >= need` 时启用快速兑换；
    - 若当前金币已知且低于该档 `gold_cost` 则跳过。
    """
    ordered_species = resolve_rotated_pet_species(configured_species, last_bred_species)
    allowed_qualities = resolve_allowed_pet_qualities(
        breed_min_quality, quality_order=quality_order
    )
    if not ordered_species or not allowed_qualities:
        return None

    qualities_to_try = (PET_QUALITIES_ASC[0],) if daily_only else allowed_qualities

    for quality_code in qualities_to_try:
        qspec = PET_QUALITY_BY_CODE[quality_code]
        for species in ordered_species:
            slot = slots.get((species, quality_code))
            if slot is None or slot.material_stock is None:
                continue
            need = slot.material_need if slot.material_need > 0 else qspec.material_need
            gold_cost = slot.gold_cost if slot.gold_cost > 0 else qspec.gold_cost
            if current_gold is not None and current_gold < gold_cost:
                continue
            dedicated = max(0, int(slot.material_stock))
            universal = max(0, int(slot.universal_stock or 0))
            if dedicated >= need:
                return PetBreedCandidate(
                    species=species,
                    quality_code=quality_code,
                    needs_universal=False,
                    material_stock=dedicated,
                    material_need=need,
                    universal_stock=universal,
                    gold_cost=gold_cost,
                    duration_text=slot.duration_text or qspec.default_duration_text,
                )
            if allow_universal and (dedicated + universal) >= need:
                return PetBreedCandidate(
                    species=species,
                    quality_code=quality_code,
                    needs_universal=True,
                    material_stock=dedicated,
                    material_need=need,
                    universal_stock=universal,
                    gold_cost=gold_cost,
                    duration_text=slot.duration_text or qspec.default_duration_text,
                )
    return None
