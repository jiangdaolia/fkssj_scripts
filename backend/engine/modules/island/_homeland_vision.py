"""家园工坊单帧纯图形感知管线（63 格五态分类、四变体滑窗订单识别、模态与弹窗解析、单点自学习）。

坐标基准：894×1674 归一化参考帧（与 ADR-0032 及实机探查坐标表严格一致）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Mapping, Sequence

import cv2
import numpy as np

from backend.engine.modules.island._homeland_chains import get_default_homeland_chains
from backend.engine.modules.island._homeland_templates import (
    HomelandIconMatch,
    HomelandIconStore,
    normalize_homeland_item_name,
)
from backend.engine.modules.island._homeland_web_cache import HomelandCobwebCache
from backend.vision.calibration import REF_WIN_W
from backend.vision.homeland_safety import (
    HOMELAND_BOTTOM_SELL_DELETE_RECT,
    HOMELAND_MODAL_BODY_ROI,
    HOMELAND_MODAL_OUTSIDE_SAFE_PT,
    HOMELAND_SHELTER_ANCHOR_ROI,
    HOMELAND_SHOP_DAILY_DIAMOND_RECT,
    HOMELAND_SHOP_HOT_SALE_RECT,
    HOMELAND_STAMINA_CASH_PACK_RECT,
    HOMELAND_STAMINA_DIAMOND_ROW_RECT,
    HOMELAND_TOP_DIAMOND_RECT,
    HOMELAND_VIP_AUTO_MERGE_RECT,
    HOMELAND_WAREHOUSE_ANCHOR_ROI,
    HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT,
    HomelandModalKind,
    detect_homeland_modal_from_ocr,
)
from backend.vision.ports import OcrLine

# ---------------------------------------------------------------------------
# 894×1674 基准几何与关键 ROI 常量（锚点/模态/Layer A 禁区统一引用 homeland_safety 单一真相源）
# ---------------------------------------------------------------------------

BOARD_X0: float = 61.0
BOARD_Y0: float = 446.0
CELL_W: float = 110.3
CELL_H: float = 109.2
ROWS: int = 9
COLS: int = 7

# 顶栏与工坊双锚点 ROI
WORKSHOP_ANCHOR_WAREHOUSE_ROI: tuple[int, int, int, int] = HOMELAND_WAREHOUSE_ANCHOR_ROI
WORKSHOP_ANCHOR_SHELTER_ROI: tuple[int, int, int, int] = HOMELAND_SHELTER_ANCHOR_ROI
WORKSHOP_STAMINA_ROI: tuple[int, int, int, int] = (118, 108, 228, 148)
WORKSHOP_COINS_ROI: tuple[int, int, int, int] = (285, 108, 395, 148)
WORKSHOP_DIAMOND_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_TOP_DIAMOND_RECT
WORKSHOP_READY_ORDER_ROI: tuple[int, int, int, int] = (30, 265, 860, 355)
WORKSHOP_REWARD_ZONE_ROI: tuple[int, int, int, int] = (20, 265, 120, 380)
WORKSHOP_DETAIL_BAR_ROI: tuple[int, int, int, int] = (130, 1480, 575, 1615)
WORKSHOP_SELL_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_BOTTOM_SELL_DELETE_RECT
WORKSHOP_AUTO_VIP_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_VIP_AUTO_MERGE_RECT
WORKSHOP_MODAL_BODY_ROI: tuple[int, int, int, int] = HOMELAND_MODAL_BODY_ROI
WORKSHOP_RECIPE_TITLE_ROI: tuple[int, int, int, int] = (200, 260, 700, 430)

# 商店免费宝箱 vs 钻石/热卖付费禁区
SHOP_CLOSE_X_PT: tuple[float, float] = (823.0, 304.0)
SHOP_FREE_CHEST_ROI: tuple[int, int, int, int] = (615, 635, 790, 760)
SHOP_FREE_CHEST_BTN_RECT: tuple[int, int, int, int] = (625, 680, 780, 748)
SHOP_FREE_CHEST_BTN_PT: tuple[float, float] = (700.0, 713.0)
SHOP_PAID_DAILY_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_SHOP_DAILY_DIAMOND_RECT
SHOP_PAID_HOT_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_SHOP_HOT_SALE_RECT

# 购买体力弹窗：上方免费 +100 行 vs 中间 100 钻与底部 3 元付费禁区
STAMINA_MODAL_CLOSE_X_PT: tuple[float, float] = (823.0, 445.0)
STAMINA_FREE_ROW_ROI: tuple[int, int, int, int] = (540, 680, 795, 860)
STAMINA_FREE_BTN_RECT: tuple[int, int, int, int] = (570, 775, 750, 850)
STAMINA_FREE_BTN_PT: tuple[float, float] = (657.0, 812.0)
STAMINA_PAID_DIAMOND_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_STAMINA_DIAMOND_ROW_RECT
STAMINA_PAID_CASH_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_STAMINA_CASH_PACK_RECT

# 仓库 500 钻扩格付费禁区
WAREHOUSE_EXPAND_HAZARD_RECT: tuple[int, int, int, int] = HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT

# 前 3 条可见工坊订单槽位几何（支持订单栏自由滑动动态相位追踪）
ORDER_ITEM_CENTER_Y: int = 340
ORDER_TRAY_PITCH: float = 287.5
ORDER_BASE_COIN_X: float = 171.0
ORDER_BAR_SCROLL_Y: float = 345.0
ORDER_BAR_SCROLL_LEFT_START_X: float = 700.0
ORDER_BAR_SCROLL_LEFT_END_X: float = 180.0
ORDER_BAR_SCROLL_RIGHT_START_X: float = 180.0
ORDER_BAR_SCROLL_RIGHT_END_X: float = 760.0


@dataclass(frozen=True)
class OrderTraySpec:
    tray_index: int
    x1: int
    x2: int
    reward_roi: tuple[int, int, int, int]
    reward_roi_name: str

    @property
    def left_x(self) -> int:
        return self.x1 + 68

    @property
    def mid_x(self) -> int:
        return self.x1 + 115

    @property
    def right_x(self) -> int:
        return self.x1 + 158

    @property
    def bonus_reward_roi(self) -> tuple[int, int, int, int]:
        rx1, ry1, rx2, _ = self.reward_roi
        return (rx1, max(0, ry1 - 44), rx2, max(1, ry1 - 4))

    @property
    def bonus_reward_roi_name(self) -> str:
        return f"homeland_order_bonus_reward_{self.tray_index}"


ORDER_TRAY_SPECS: tuple[OrderTraySpec, ...] = (
    OrderTraySpec(0, 15, 260, (170, 272, 265, 312), "homeland_order_reward_0"),
    OrderTraySpec(1, 298, 548, (455, 272, 550, 312), "homeland_order_reward_1"),
    OrderTraySpec(2, 585, 835, (740, 272, 838, 312), "homeland_order_reward_2"),
)

# 消耗品关键词（生成器权威 28 项词表统一从 get_default_homeland_chains().producer_names 读取）
_CONSUMABLE_NAME_KEYWORDS: tuple[str, ...] = ("体力瓶", "家园币")

CellKind = Literal[
    "EMPTY",
    "WOOD",
    "COBWEB",
    "NORMAL",
    "PRODUCER",
    "CONSUMABLE",
    "BUBBLE",
    "UNKNOWN",
]


@dataclass
class BoardCell:
    """7×9 家园工坊棋盘单格感知状态。"""

    row: int
    col: int
    kind: CellKind
    name: str = ""
    level: int = 0
    has_check: bool = False
    has_lightning: bool = False
    match_score: float = 0.0
    via: str = ""
    patch_sig: np.ndarray | None = field(default=None, repr=False)


@dataclass
class BoardScanStats:
    """单帧全盘扫描统计。"""

    graphic_hits: int = 0
    stable_reuses: int = 0
    cobweb_cache_hits: int = 0
    unknown_count: int = 0
    unlocked_cobwebs: int = 0


@dataclass
class BoardRecognitionResult:
    """单帧 7×9 共 63 格纯图形感知结果。"""

    cells: dict[tuple[int, int], BoardCell]
    unknown_coords: list[tuple[int, int]]
    unlocked_cobweb_coords: list[tuple[int, int]]
    flying_coins_active: bool
    stats: BoardScanStats


# ---------------------------------------------------------------------------
# 棋盘几何裁剪与基础视觉判别原语
# ---------------------------------------------------------------------------


def cell_center(row: int, col: int) -> tuple[float, float]:
    return (BOARD_X0 + (col + 0.5) * CELL_W, BOARD_Y0 + (row + 0.5) * CELL_H)


def full_cell_crop(img: np.ndarray, row: int, col: int) -> np.ndarray:
    x1 = int(round(BOARD_X0 + col * CELL_W))
    y1 = int(round(BOARD_Y0 + row * CELL_H))
    x2 = int(round(BOARD_X0 + (col + 1) * CELL_W))
    y2 = int(round(BOARD_Y0 + (row + 1) * CELL_H))
    return img[y1:y2, x1:x2]


def cell_crop(img: np.ndarray, row: int, col: int, pad: int = 18) -> np.ndarray:
    x1 = int(round(BOARD_X0 + col * CELL_W)) + pad
    y1 = int(round(BOARD_Y0 + row * CELL_H)) + pad
    x2 = int(round(BOARD_X0 + (col + 1) * CELL_W)) - pad
    y2 = int(round(BOARD_Y0 + (row + 1) * CELL_H)) - pad
    return img[y1:y2, x1:x2]


def is_empty_cell(img: np.ndarray, row: int, col: int) -> bool:
    patch = cell_crop(img, row, col, pad=22)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) < 14.0 or float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 30.0


def count_empty_board_cells(frame_bgr: np.ndarray) -> int:
    """快速统计 7×9 共 63 格工坊棋盘当前空位数量。"""
    empty = 0
    for r in range(ROWS):
        for c in range(COLS):
            if is_empty_cell(frame_bgr, r, c):
                empty += 1
    return empty


def _cell_corner_bmr(img: np.ndarray, row: int, col: int) -> tuple[float, float, float]:
    p = full_cell_crop(img, row, col)
    br = p[85:104, 85:104]
    tl = p[4:20, 4:20]
    bot = p[92:105, 15:95]
    return (
        float((br[:, :, 0].astype(float) - br[:, :, 2].astype(float)).mean()),
        float((tl[:, :, 0].astype(float) - tl[:, :, 2].astype(float)).mean()),
        float((bot[:, :, 0].astype(float) - bot[:, :, 2].astype(float)).mean()),
    )


def has_green_check(img: np.ndarray, row: int, col: int) -> bool:
    p = full_cell_crop(img, row, col)[52:-4, 15:-15]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 80)
        & (hsv[:, :, 1] >= 140)
        & (hsv[:, :, 2] >= 160)
    )
    return float(mask.mean()) > 0.14


def has_lightning_bolt(img: np.ndarray, row: int, col: int) -> bool:
    p = full_cell_crop(img, row, col)[64:-2, 68:-2]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 20)
        & (hsv[:, :, 0] <= 36)
        & (hsv[:, :, 1] >= 170)
        & (hsv[:, :, 2] >= 200)
    )
    return float(mask.mean()) > 0.08


def has_cobweb_visual(img: np.ndarray, row: int, col: int) -> bool:
    br_bmr, tl_bmr, bot_bmr = _cell_corner_bmr(img, row, col)
    return br_bmr < 0.0 and bot_bmr < 0.0 and tl_bmr >= 38.0


def has_wood_visual(
    img: np.ndarray,
    row: int,
    col: int,
    *,
    wood_ref_bgr: np.ndarray | None = None,
) -> bool:
    br_bmr, tl_bmr, bot_bmr = _cell_corner_bmr(img, row, col)
    if br_bmr < 0.0 and bot_bmr < 0.0 and tl_bmr < 38.0:
        return True
    if wood_ref_bgr is not None:
        search = cell_crop(img, row, col, pad=12)
        tpl = wood_ref_bgr
        sh, sw = search.shape[:2]
        th, tw = tpl.shape[:2]
        if sh >= th and sw >= tw:
            score = float(
                cv2.matchTemplate(
                    search.astype(np.float32),
                    tpl.astype(np.float32),
                    cv2.TM_CCOEFF_NORMED,
                ).max()
            )
            if score > 0.72:
                return True
    return False


def patch_diff_score(p1: np.ndarray, p2: np.ndarray) -> float:
    a = p1.astype(np.float32)
    b = p2.astype(np.float32)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(np.mean(np.abs(a - b)))


def detect_flying_coins_animation(img: np.ndarray) -> bool:
    """检测交单后蓝色飞币粒子动画（实测干净帧 <= 0.012，飞币期 >= 0.016）。"""
    flight = img[145:440, 220:660]
    hsv_f = cv2.cvtColor(flight, cv2.COLOR_BGR2HSV)
    c_flight = float(
        (
            (hsv_f[:, :, 0] >= 92)
            & (hsv_f[:, :, 0] <= 114)
            & (hsv_f[:, :, 1] >= 140)
            & (hsv_f[:, :, 2] >= 205)
        ).mean()
    )
    board_hsv = cv2.cvtColor(img[446:1100, 61:833], cv2.COLOR_BGR2HSV)
    c_board = float(
        (
            (board_hsv[:, :, 0] >= 92)
            & (board_hsv[:, :, 0] <= 114)
            & (board_hsv[:, :, 1] >= 140)
            & (board_hsv[:, :, 2] >= 205)
        ).mean()
    )
    return c_flight >= 0.0145 or c_board >= 0.0140


def _classify_piece_kind(name: str, *, has_lightning: bool) -> CellKind:
    clean = normalize_homeland_item_name(name)
    if has_lightning:
        return "PRODUCER"
    catalog = get_default_homeland_chains()
    lookup = catalog.lookup_item(clean)
    if lookup is not None:
        if lookup.role in ("consumable_stamina", "consumable_coin"):
            return "CONSUMABLE"
        if catalog.is_consumable_producer_name(clean):
            return "PRODUCER"
        return "NORMAL"
    if catalog.is_known_producer_name(clean):
        return "PRODUCER"
    if any(kw in clean for kw in _CONSUMABLE_NAME_KEYWORDS):
        return "CONSUMABLE"
    return "NORMAL"


def _match_board_cell_icon(
    frame_bgr: np.ndarray,
    row: int,
    col: int,
    *,
    has_check: bool,
    has_lightning: bool,
    icon_store: HomelandIconStore,
) -> HomelandIconMatch | None:
    """对单格棋盘非网状棋子执行四变体滑窗中心核匹配。"""
    search_roi = cell_crop(frame_bgr, row, col, pad=12)
    if has_check:
        return icon_store.match_variants(
            search_roi,
            preferred_variants=("board_checked", "board_clean"),
            core_size=52,
            min_score=0.72,
            fallback_upper_variants=("board_clean",),
            fallback_min_score=0.72,
        )
    if has_lightning:
        return icon_store.match_variants(
            search_roi,
            preferred_variants=("board_clean",),
            core_size=50,
            min_score=0.58,
        )
    return icon_store.match_variants(
        search_roi,
        preferred_variants=("board_clean",),
        core_size=52,
        min_score=0.72,
    )


def rematch_unknown_board_cells(
    frame_bgr: np.ndarray,
    board: BoardRecognitionResult,
    *,
    icon_store: HomelandIconStore,
) -> list[tuple[int, int]]:
    """自学习新图标落盘后，立即用更新后的模板库重匹配盘面上其余未识别非网状格。"""
    matched_coords: list[tuple[int, int]] = []
    remaining_unknowns: list[tuple[int, int]] = []

    for rc in board.unknown_coords:
        cell = board.cells.get(rc)
        if cell is None:
            continue
        if cell.kind == "COBWEB":
            if not cell.name:
                remaining_unknowns.append(rc)
            continue
        if cell.kind == "BUBBLE":
            continue
        if cell.kind != "UNKNOWN" and cell.name:
            continue

        r, c = rc
        chk = cell.has_check
        lgt = cell.has_lightning
        match = _match_board_cell_icon(
            frame_bgr,
            r,
            c,
            has_check=chk,
            has_lightning=lgt,
            icon_store=icon_store,
        )
        if match is not None:
            kind = _classify_piece_kind(match.name, has_lightning=lgt)
            board.cells[rc] = BoardCell(
                row=r,
                col=c,
                kind=kind,
                name=match.name,
                level=match.level,
                has_check=chk,
                has_lightning=lgt,
                match_score=match.score,
                via=f"rematch:{match.variant}({match.score:.2f})",
                patch_sig=cell.patch_sig,
            )
            board.stats.graphic_hits += 1
            matched_coords.append(rc)
        else:
            remaining_unknowns.append(rc)

    board.unknown_coords = remaining_unknowns
    board.stats.unknown_count = len(remaining_unknowns)
    return matched_coords


def recognize_board(
    frame_bgr: np.ndarray,
    *,
    icon_store: HomelandIconStore,
    cobweb_cache: HomelandCobwebCache | None = None,
    prev_board: Mapping[tuple[int, int], BoardCell] | None = None,
    wood_ref_bgr: np.ndarray | None = None,
    stable_diff_threshold: float = 12.0,
) -> BoardRecognitionResult:
    """单帧全盘纯图形感知 7×9 共 63 格五态、帧间像素稳定复用与网状格缓存协同。"""
    cells: dict[tuple[int, int], BoardCell] = {}
    unknowns: list[tuple[int, int]] = []
    unlocked_cobwebs: list[tuple[int, int]] = []
    stats = BoardScanStats()
    flying_coins = detect_flying_coins_animation(frame_bgr)
    effective_wood_ref = wood_ref_bgr if wood_ref_bgr is not None else icon_store.wood_tile_bgr
    prev_map = prev_board or {}

    for r in range(ROWS):
        for c in range(COLS):
            crop = cell_crop(frame_bgr, r, c, pad=18).copy()

            if is_empty_cell(frame_bgr, r, c):
                cells[(r, c)] = BoardCell(row=r, col=c, kind="EMPTY", via="empty", patch_sig=crop)
                if cobweb_cache is not None and not flying_coins and (r, c) in cobweb_cache:
                    if cobweb_cache.remove(r, c):
                        unlocked_cobwebs.append((r, c))
                        stats.unlocked_cobwebs += 1
                continue

            if has_wood_visual(frame_bgr, r, c, wood_ref_bgr=effective_wood_ref):
                cells[(r, c)] = BoardCell(row=r, col=c, kind="WOOD", via="wood", patch_sig=crop)
                continue

            chk = has_green_check(frame_bgr, r, c)
            lgt = has_lightning_bolt(frame_bgr, r, c)
            web = has_cobweb_visual(frame_bgr, r, c)

            # 网状格解锁前坐标永不移动：严禁宽松图形强猜，仅走精确坐标缓存
            if web and not lgt:
                cached = cobweb_cache.get(r, c) if cobweb_cache is not None else None
                if cached is not None:
                    nm, lv = cached
                    cells[(r, c)] = BoardCell(
                        row=r,
                        col=c,
                        kind="COBWEB",
                        name=nm,
                        level=lv,
                        via="cobweb_cache",
                        patch_sig=crop,
                    )
                    stats.cobweb_cache_hits += 1
                else:
                    cells[(r, c)] = BoardCell(
                        row=r,
                        col=c,
                        kind="COBWEB",
                        via="cobweb_unknown",
                        patch_sig=crop,
                    )
                    unknowns.append((r, c))
                    stats.unknown_count += 1
                continue

            # 原先在网状格缓存中的坐标若在非飞币帧不再呈网状格态，视为已解锁并自动清理缓存
            if cobweb_cache is not None and not flying_coins and (r, c) in cobweb_cache:
                if cobweb_cache.remove(r, c):
                    unlocked_cobwebs.append((r, c))
                    stats.unlocked_cobwebs += 1

            # 帧间像素稳定复用：未变化棋子跳过模板匹配，仅重算绿勾与闪电标记
            prev = prev_map.get((r, c))
            if (
                prev is not None
                and prev.patch_sig is not None
                and prev.kind not in ("EMPTY", "WOOD", "UNKNOWN", "COBWEB")
                and prev.name
                and patch_diff_score(prev.patch_sig, crop) < stable_diff_threshold
            ):
                cells[(r, c)] = BoardCell(
                    row=r,
                    col=c,
                    kind=prev.kind,
                    name=prev.name,
                    level=prev.level,
                    has_check=chk,
                    has_lightning=lgt,
                    match_score=prev.match_score,
                    via="stable_reuse",
                    patch_sig=prev.patch_sig,
                )
                stats.stable_reuses += 1
                continue

            # 四变体滑窗中心核匹配
            match = _match_board_cell_icon(
                frame_bgr,
                r,
                c,
                has_check=chk,
                has_lightning=lgt,
                icon_store=icon_store,
            )

            if match is not None:
                kind = _classify_piece_kind(match.name, has_lightning=lgt)
                cells[(r, c)] = BoardCell(
                    row=r,
                    col=c,
                    kind=kind,
                    name=match.name,
                    level=match.level,
                    has_check=chk,
                    has_lightning=lgt,
                    match_score=match.score,
                    via=f"{match.variant}({match.score:.2f})",
                    patch_sig=crop,
                )
                stats.graphic_hits += 1
            else:
                # 飞币粒子覆盖期间若先前帧该格为空或已知，保留稳定态防止误把飞币粒子当未知新棋子
                if flying_coins and prev is not None:
                    cells[(r, c)] = BoardCell(
                        row=r,
                        col=c,
                        kind=prev.kind,
                        name=prev.name,
                        level=prev.level,
                        has_check=prev.has_check,
                        has_lightning=prev.has_lightning,
                        match_score=prev.match_score,
                        via="flying_coins_preserve",
                        patch_sig=prev.patch_sig,
                    )
                    stats.stable_reuses += 1
                else:
                    kind = "PRODUCER" if lgt else "UNKNOWN"
                    cells[(r, c)] = BoardCell(
                        row=r,
                        col=c,
                        kind=kind,
                        has_check=chk,
                        has_lightning=lgt,
                        via="unmatched",
                        patch_sig=crop,
                    )
                    unknowns.append((r, c))
                    stats.unknown_count += 1

    return BoardRecognitionResult(
        cells=cells,
        unknown_coords=unknowns,
        unlocked_cobweb_coords=unlocked_cobwebs,
        flying_coins_active=flying_coins,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# OCR 读数、绿色「完成」按钮、工坊订单四变体滑窗识别与模态解析
# ---------------------------------------------------------------------------

OcrRoiCallable = Callable[
    [np.ndarray, tuple[int, int, int, int], str],
    Sequence[OcrLine],
]

_DETAIL_TITLE_RE = re.compile(r"(.+?)[(（]\s*等级\s*(\d+)\s*[)）]")
_INT_RE = re.compile(r"\+?\s*(\d+)")
_BONUS_PLUS_RE = re.compile(r"\+\s*\d+")
_SHOP_LIMIT_RE = re.compile(r"日限购\s*(\d+)\s*/\s*(\d+)")
_ANNOUNCEMENT_NOISE_KEYWORDS: tuple[str, ...] = (
    "招募",
    "恭喜",
    "品质",
    "英雄",
    "传说",
    "神话",
    "史诗",
    "系统",
    "公告",
    "抽中",
    "玩家",
)
_ITEM_NAME_FORBIDDEN_CHARS: tuple[str, ...] = ("+", "【", "】", "[", "]", ":", "：", "!", "！", "，", "。", "·")


def is_plausible_homeland_item_name(raw_name: str) -> bool:
    """校验 OCR 识别的工坊物品名是否合法，拦截世界公告跑马灯等噪声文本污染热覆盖图标库。"""
    clean = normalize_homeland_item_name(raw_name)
    if not clean or len(clean) > 10:
        return False
    if any(ch in clean for ch in _ITEM_NAME_FORBIDDEN_CHARS):
        return False
    if any(kw in clean for kw in _ANNOUNCEMENT_NOISE_KEYWORDS):
        return False
    return True

ModalKind = HomelandModalKind


@dataclass(frozen=True)
class DetailBarInfo:
    """底部选中棋子详情条解析结果。"""

    name: str
    level: int
    description: str
    raw_title: str = ""
    has_sell_button: bool = False


@dataclass(frozen=True)
class WorkshopOrderItem:
    """工坊订单槽位中的单个需求成品。"""

    name: str
    level: int
    checked: bool
    slot_x: int
    slot_y: int
    match_score: float
    via: str


@dataclass(frozen=True)
class UnmatchedOrderSlot:
    """图形库未命中的工坊订单槽位（供按需单点一次学习）。"""

    tray_index: int
    slot_x: int
    slot_y: int
    checked: bool


@dataclass(frozen=True)
class WorkshopOrder:
    """单条可见工坊订单感知结果。"""

    tray_index: int
    reward: int
    items: tuple[WorkshopOrderItem, ...]
    unmatched_slots: tuple[UnmatchedOrderSlot, ...] = ()
    has_bonus_reward: bool = False
    tray_x1: int = 0
    tray_x2: int = 0


@dataclass(frozen=True)
class ShopFreeChestState:
    """商店每日特惠右上免费宝箱解析结果。"""

    available: bool
    already_claimed: bool
    button_center: tuple[float, float]
    button_rect: tuple[int, int, int, int]
    limit_text: str = ""
    green_ratio: float = 0.0


@dataclass(frozen=True)
class StaminaFreeRowState:
    """购买体力弹窗免费 +100 行与下方 100 钻 / 3 元付费禁区分离解析结果。"""

    available: bool
    already_claimed: bool
    amount: int
    button_center: tuple[float, float]
    button_rect: tuple[int, int, int, int]
    diamond_paid_row_detected: bool
    cash_paid_row_detected: bool
    green_ratio: float = 0.0


@dataclass(frozen=True)
class WorkshopModalState:
    """工坊内模态遮挡分类、安全关闭点与专属付费禁区。"""

    is_open: bool
    kind: ModalKind
    top_v: float
    bot_v: float
    summary_text: str = ""
    close_pt: tuple[float, float] = (100.0, 180.0)
    paid_hazard_rects: tuple[tuple[int, int, int, int], ...] = ()
    shop_free_chest: ShopFreeChestState | None = None
    stamina_free_row: StaminaFreeRowState | None = None


@dataclass
class WorkshopFrameSnapshot:
    """单帧家园工坊完整视觉快照。"""

    in_workshop: bool
    has_warehouse_anchor: bool
    has_shelter_anchor: bool
    stamina: int | None
    coins: int | None
    ready_order_button: tuple[float, float] | None
    flying_coins_active: bool
    modal: WorkshopModalState
    board: BoardRecognitionResult | None
    orders: tuple[WorkshopOrder, ...]


def _run_ocr(
    ocr_roi_fn: OcrRoiCallable | None,
    img: np.ndarray,
    roi: tuple[int, int, int, int],
    roi_name: str,
) -> Sequence[OcrLine]:
    if ocr_roi_fn is None:
        return ()
    return ocr_roi_fn(img, roi, roi_name)


def _green_button_ratio(img: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = rect
    crop = img[max(0, y1) : min(img.shape[0], y2), max(0, x1) : min(img.shape[1], x2)]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 85)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 120)
    )
    return float(mask.mean())


def check_workshop_anchors(
    img: np.ndarray,
    *,
    ocr_roi_fn: OcrRoiCallable | None,
) -> tuple[bool, bool]:
    """验真工坊左下「仓库」与右下「庇护所」双正交锚点。"""
    bl = " ".join(
        ln.text for ln in _run_ocr(ocr_roi_fn, img, WORKSHOP_ANCHOR_WAREHOUSE_ROI, "homeland_anchor_warehouse")
    )
    br = " ".join(
        ln.text for ln in _run_ocr(ocr_roi_fn, img, WORKSHOP_ANCHOR_SHELTER_ROI, "homeland_anchor_shelter")
    )
    return ("仓库" in bl), ("庇护" in br or "所" in br)


def parse_stamina_from_ocr_lines(lines: Sequence[OcrLine]) -> int | None:
    """从工坊体力 ROI 的 OCR 行中解析数值（0..999），过滤回体倒计时并兼容 X/Y 分数格式。"""
    for ln in lines:
        raw = str(ln.text or "").strip()
        if not raw or ":" in raw or "：" in raw:
            continue
        if "/" in raw:
            raw = raw.split("/", 1)[0]
        digits = "".join(ch for ch in raw if ch.isdigit())
        if digits:
            val = int(digits)
            if 0 <= val <= 999:
                return val
    return None


def read_stamina(img: np.ndarray, *, ocr_roi_fn: OcrRoiCallable | None) -> int | None:
    """读取顶部工坊体力数值（0..999），过滤回体倒计时（含冒号）并兼容 X/Y 分数格式。"""
    return parse_stamina_from_ocr_lines(
        _run_ocr(ocr_roi_fn, img, WORKSHOP_STAMINA_ROI, "homeland_stamina")
    )


def read_coins(img: np.ndarray, *, ocr_roi_fn: OcrRoiCallable | None) -> int | None:
    """读取顶部家园币数值。"""
    for ln in _run_ocr(ocr_roi_fn, img, WORKSHOP_COINS_ROI, "homeland_coins"):
        digits = "".join(ch for ch in ln.text if ch.isdigit())
        if digits:
            return int(digits)
    return None


def read_detail_bar(img: np.ndarray, *, ocr_roi_fn: OcrRoiCallable | None) -> DetailBarInfo:
    """解析底部选中棋子详情条名称、等级、说明与底部「卖出」禁区是否在场。"""
    lines = _run_ocr(ocr_roi_fn, img, WORKSHOP_DETAIL_BAR_ROI, "homeland_detail_bar")
    title_parts: list[str] = []
    desc_parts: list[str] = []
    for ln in lines:
        if ln.bbox[1] < 55:
            title_parts.append(ln.text.strip())
        else:
            desc_parts.append(ln.text.strip())
    raw_title = "".join(title_parts).strip()
    desc = " ".join(p for p in desc_parts if p).strip()

    sell_lines = _run_ocr(ocr_roi_fn, img, WORKSHOP_SELL_HAZARD_RECT, "homeland_sell_hazard")
    sell_txt = " ".join(ln.text for ln in sell_lines)
    has_sell = ("卖出" in sell_txt) or ("删除" in sell_txt)

    m = _DETAIL_TITLE_RE.search(raw_title)
    if m:
        return DetailBarInfo(
            name=normalize_homeland_item_name(m.group(1)),
            level=int(m.group(2)),
            description=desc,
            raw_title=raw_title,
            has_sell_button=has_sell,
        )
    return DetailBarInfo(
        name=normalize_homeland_item_name(raw_title),
        level=0,
        description=desc,
        raw_title=raw_title,
        has_sell_button=has_sell,
    )


def _green_button_pixel_count(img: np.ndarray, rect: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = rect
    crop = img[max(0, y1) : min(img.shape[0], y2), max(0, x1) : min(img.shape[1], x2)]
    if crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 85)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 120)
    )
    return int(mask.sum())


def detect_ready_order_button(
    img: np.ndarray,
    *,
    ocr_roi_fn: OcrRoiCallable | None,
) -> tuple[float, float] | None:
    """检出顶部订单栏就绪绿色「完成」交单按钮中心坐标（先以绿色按钮像素门禁短路，无绿按钮免 OCR）。"""
    roi = WORKSHOP_READY_ORDER_ROI
    # 按钮复核要求 90×40=3600px 内绿像素占比 > 0.25（> 900 像素），整条 ROI 连 300 绿像素都不足时必无就绪按钮
    if _green_button_pixel_count(img, roi) < 300:
        return None
    for ln in _run_ocr(ocr_roi_fn, img, roi, "homeland_ready_order"):
        if "完成" not in ln.text:
            continue
        bx1, by1, bx2, by2 = ln.bbox
        cx = roi[0] + (bx1 + bx2) / 2.0
        cy = roi[1] + (by1 + by2) / 2.0
        green_ratio = _green_button_ratio(
            img,
            (int(cx) - 45, int(cy) - 20, int(cx) + 45, int(cy) + 20),
        )
        if green_ratio > 0.25:
            return (cx, cy)
    return None


def _gray_button_ratio(img: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = rect
    crop = img[max(0, y1) : min(img.shape[0], y2), max(0, x1) : min(img.shape[1], x2)]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] <= 30) & (hsv[:, :, 2] >= 75) & (hsv[:, :, 2] <= 185)
    return float(mask.mean())


def _parse_shop_free_chest(
    img: np.ndarray,
    *,
    ocr_roi_fn: OcrRoiCallable | None,
) -> ShopFreeChestState:
    lines = _run_ocr(ocr_roi_fn, img, SHOP_FREE_CHEST_ROI, "homeland_shop_free_chest")
    joined = " ".join(ln.text for ln in lines)
    green_ratio = _green_button_ratio(img, SHOP_FREE_CHEST_BTN_RECT)
    gray_ratio = _gray_button_ratio(img, SHOP_FREE_CHEST_BTN_RECT)
    limit_m = _SHOP_LIMIT_RE.search(joined)
    limit_text = f"日限购{limit_m.group(1)}/{limit_m.group(2)}" if limit_m else ""
    rem_zero = bool(limit_m and int(limit_m.group(1)) == 0)
    rem_positive = bool(limit_m and int(limit_m.group(1)) > 0)
    claimed_kw = any(kw in joined for kw in ("已售", "已领", "已领取", "已领完", "已售罄", "明日"))
    has_free_text = "免费" in joined
    available = has_free_text and not (rem_zero or claimed_kw) and green_ratio > 0.20
    explicit_gray_disabled = (
        not rem_positive and green_ratio <= 0.05 and gray_ratio >= 0.45 and bool(joined)
    )
    already_claimed = (rem_zero or claimed_kw or explicit_gray_disabled) and not available
    return ShopFreeChestState(
        available=available,
        already_claimed=already_claimed,
        button_center=SHOP_FREE_CHEST_BTN_PT,
        button_rect=SHOP_FREE_CHEST_BTN_RECT,
        limit_text=limit_text,
        green_ratio=round(green_ratio, 4),
    )


def _parse_stamina_free_row(
    img: np.ndarray,
    *,
    ocr_roi_fn: OcrRoiCallable | None,
) -> StaminaFreeRowState:
    free_lines = _run_ocr(ocr_roi_fn, img, STAMINA_FREE_ROW_ROI, "homeland_stamina_free_row")
    free_text = " ".join(ln.text for ln in free_lines)
    diamond_lines = _run_ocr(
        ocr_roi_fn, img, STAMINA_PAID_DIAMOND_HAZARD_RECT, "homeland_stamina_paid_diamond_row"
    )
    diamond_text = " ".join(ln.text for ln in diamond_lines)
    cash_lines = _run_ocr(
        ocr_roi_fn, img, STAMINA_PAID_CASH_HAZARD_RECT, "homeland_stamina_paid_cash_row"
    )
    cash_text = " ".join(ln.text for ln in cash_lines)

    green_ratio = _green_button_ratio(img, STAMINA_FREE_BTN_RECT)
    amount = 100 if "100" in free_text else 0
    has_free_word = "免费" in free_text
    already_claimed = ("已领" in free_text) or ("已售" in free_text) or (not has_free_word and green_ratio <= 0.20)
    available = has_free_word and amount == 100 and green_ratio > 0.20
    diamond_detected = bool(_INT_RE.search(diamond_text))
    cash_detected = ("元" in cash_text) or ("礼包" in cash_text) or ("限购" in cash_text)

    return StaminaFreeRowState(
        available=available,
        already_claimed=already_claimed and not available,
        amount=amount or 100,
        button_center=STAMINA_FREE_BTN_PT,
        button_rect=STAMINA_FREE_BTN_RECT,
        diamond_paid_row_detected=diamond_detected,
        cash_paid_row_detected=cash_detected,
        green_ratio=round(green_ratio, 4),
    )


def detect_modal(
    img: np.ndarray,
    *,
    ocr_roi_fn: OcrRoiCallable | None = None,
) -> WorkshopModalState:
    """检测工坊内模态暗化态并解析商店免费宝箱、购买体力免费 +100 与付费禁区（复用 homeland_safety 单一真相源）。"""
    is_open, modal_kind, summary, top_v, bot_v = detect_homeland_modal_from_ocr(
        img,
        ocr_roi_fn=ocr_roi_fn,
    )
    if not is_open:
        return WorkshopModalState(is_open=False, kind="none", top_v=top_v, bot_v=bot_v)

    if modal_kind == "buy_stamina":
        stamina_state = _parse_stamina_free_row(img, ocr_roi_fn=ocr_roi_fn)
        return WorkshopModalState(
            is_open=True,
            kind="buy_stamina",
            top_v=top_v,
            bot_v=bot_v,
            summary_text=summary,
            close_pt=STAMINA_MODAL_CLOSE_X_PT,
            paid_hazard_rects=(
                WORKSHOP_DIAMOND_HAZARD_RECT,
                STAMINA_PAID_DIAMOND_HAZARD_RECT,
                STAMINA_PAID_CASH_HAZARD_RECT,
            ),
            stamina_free_row=stamina_state,
        )

    if modal_kind == "shop":
        shop_state = _parse_shop_free_chest(img, ocr_roi_fn=ocr_roi_fn)
        return WorkshopModalState(
            is_open=True,
            kind="shop",
            top_v=top_v,
            bot_v=bot_v,
            summary_text=summary,
            close_pt=SHOP_CLOSE_X_PT,
            paid_hazard_rects=(
                WORKSHOP_DIAMOND_HAZARD_RECT,
                SHOP_PAID_DAILY_HAZARD_RECT,
                SHOP_PAID_HOT_HAZARD_RECT,
            ),
            shop_free_chest=shop_state,
        )

    if modal_kind == "warehouse":
        return WorkshopModalState(
            is_open=True,
            kind="warehouse",
            top_v=top_v,
            bot_v=bot_v,
            summary_text=summary,
            close_pt=SHOP_CLOSE_X_PT,
            paid_hazard_rects=(WORKSHOP_DIAMOND_HAZARD_RECT, WAREHOUSE_EXPAND_HAZARD_RECT),
        )

    return WorkshopModalState(
        is_open=True,
        kind=modal_kind,
        top_v=top_v,
        bot_v=bot_v,
        summary_text=summary,
        close_pt=HOMELAND_MODAL_OUTSIDE_SAFE_PT,
        paid_hazard_rects=(WORKSHOP_DIAMOND_HAZARD_RECT,),
    )


def _order_slot_has_icon(img: np.ndarray, px: int) -> bool:
    cy = ORDER_ITEM_CENTER_Y
    crop = img[cy - 28 : cy + 28, max(0, px - 28) : min(REF_WIN_W, px + 28)]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) > 160.0


def _order_slot_has_green_check(img: np.ndarray, px: int) -> bool:
    sc = img[306:376, max(0, px - 36) : min(REF_WIN_W, px + 36)]
    if sc.size == 0:
        return False
    hsv = cv2.cvtColor(sc, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 80)
        & (hsv[:, :, 1] >= 140)
        & (hsv[:, :, 2] >= 160)
    )
    return float(mask.mean()) > 0.10


def resolve_visible_order_tray_specs(frame_bgr: np.ndarray) -> tuple[OrderTraySpec, ...]:
    """基于蓝币图标 + 右侧深色胶囊周期（287.5px）定位当前视野内完整可见订单托盘。

    未滑动帧或离线合成测试帧直接回退默认 `ORDER_TRAY_SPECS`，保证零回归。
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 320 or frame_bgr.shape[1] < 600:
        return ORDER_TRAY_SPECS

    strip = frame_bgr[272:312, :]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    blue = (
        (hsv[:, :, 0] >= 96)
        & (hsv[:, :, 0] <= 116)
        & (hsv[:, :, 1] >= 145)
        & (hsv[:, :, 2] >= 155)
    ).mean(axis=0).astype(np.float32)
    dark = (hsv[:, :, 2] <= 95).mean(axis=0).astype(np.float32)

    w = int(strip.shape[1])
    coin_score = np.zeros(w, dtype=np.float32)
    for cx in range(18, w - 35):
        b = float(blue[cx - 14 : cx + 14].mean())
        if b < 0.30:
            continue
        r_end = min(w, cx + 82)
        r_start = min(r_end - 1, cx + 22)
        d = float(dark[r_start:r_end].mean())
        if d < 0.25:
            continue
        coin_score[cx] = b * d

    best_off = 0
    best_total = 0.0
    for off in range(-140, 148):
        tot = 0.0
        for k in (-1, 0, 1, 2, 3):
            cx = int(round(ORDER_BASE_COIN_X + k * ORDER_TRAY_PITCH + off))
            if 110 <= cx <= w - 45:
                tot += float(coin_score[cx])
        if tot > best_total:
            best_total = tot
            best_off = off

    # 低分（合成测试帧）或偏移 <= 4px（默认初始位）回退静态基准表
    if best_total < 0.35 or abs(best_off) <= 4:
        return ORDER_TRAY_SPECS

    # 按周期生成当前视野内所有完整可见托盘（即便其中某条变绿「完成」挡住蓝币，其余蓝币仍锁定整排相位）
    visible_cxs: list[int] = []
    for k in (-1, 0, 1, 2, 3):
        cx = int(round(ORDER_BASE_COIN_X + k * ORDER_TRAY_PITCH + best_off))
        if 156 <= cx <= w - 58:
            visible_cxs.append(cx)
    if not visible_cxs:
        return ORDER_TRAY_SPECS

    specs: list[OrderTraySpec] = []
    for idx, cx in enumerate(visible_cxs[:3]):
        x1 = max(0, cx - 156)
        x2 = min(w, cx + 89)
        rx1 = max(0, cx - 1)
        rx2 = min(w, cx + 94)
        specs.append(
            OrderTraySpec(
                tray_index=idx,
                x1=x1,
                x2=x2,
                reward_roi=(rx1, 272, rx2, 312),
                reward_roi_name=f"homeland_order_reward_{idx}",
            )
        )
    return tuple(specs)


def detect_order_bonus_reward(
    frame_bgr: np.ndarray,
    spec: OrderTraySpec,
    *,
    ocr_roi_fn: OcrRoiCallable | None = None,
) -> bool:
    """物品无关检测订单是否带有额外第二报酬（不限制额外物品类型，优先零 OCR 视觉判定）。

    - 通道 1（零 OCR）：检测金币胶囊正上方第二行暖金棕色额外报酬胶囊（正样本 warm≈0.60~0.70 / col_warm=1.00，
      历史 20 帧单报酬负样本最大 warm<=0.034 / col_warm<=0.041）。
    - 通道 2（通用皮肤兜底）：若未来活动使用非金棕色胶囊（如深黑/紫/绿胶囊），当存在明显胶囊底板与白字
      结构特征时触发一次局部 OCR 匹配 `+N`。
    """
    if frame_bgr is None or frame_bgr.ndim != 3:
        return False
    bx1, by1, bx2, by2 = spec.bonus_reward_roi
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr[max(0, by1) : min(h, by2), max(0, bx1) : min(w, bx2)]
    if crop.size == 0:
        return False

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    warm = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 28)
        & (hsv[:, :, 1] >= 90)
        & (hsv[:, :, 2] >= 80)
        & (hsv[:, :, 2] <= 235)
    )
    warm_ratio = float(warm.mean())
    col_warm = float((warm.mean(axis=0) > 0.25).mean())
    if warm_ratio >= 0.30 and col_warm >= 0.65:
        return True

    if ocr_roi_fn is None:
        return False

    # 仅在存在胶囊级白字与暗/高饱和胶囊底板（或极低方差离线测试帧）时才允许 OCR 兜底，避免平时多余 OCR
    white_ratio = float(((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 205)).mean())
    capsule_bg = (hsv[:, :, 2] <= 95) | (
        (hsv[:, :, 1] >= 110) & ((hsv[:, :, 0] < 90) | (hsv[:, :, 0] > 130))
    )
    bg_ratio = float(capsule_bg.mean())
    col_bg = float((capsule_bg.mean(axis=0) > 0.30).mean())
    is_capsule_candidate = (
        (0.025 <= white_ratio <= 0.28 and bg_ratio >= 0.30 and col_bg >= 0.55)
        or float(np.std(crop)) < 5.0
    )
    if not is_capsule_candidate:
        return False

    for ln in _run_ocr(ocr_roi_fn, frame_bgr, spec.bonus_reward_roi, spec.bonus_reward_roi_name):
        if _BONUS_PLUS_RE.search(ln.text):
            return True
    return False


def recognize_orders(
    frame_bgr: np.ndarray,
    *,
    icon_store: HomelandIconStore,
    ocr_roi_fn: OcrRoiCallable | None = None,
) -> list[WorkshopOrder]:
    """零点击四变体滑窗识别当前视野内可见工坊订单货物、双报酬标记与托盘几何（支持订单栏滑动）。"""
    orders: list[WorkshopOrder] = []
    cy = ORDER_ITEM_CENTER_Y
    specs = resolve_visible_order_tray_specs(frame_bgr)

    for spec in specs:
        reward = 0
        for ln in _run_ocr(ocr_roi_fn, frame_bgr, spec.reward_roi, spec.reward_roi_name):
            m = _INT_RE.search(ln.text)
            if m:
                reward = int(m.group(1))
                break
        has_bonus = detect_order_bonus_reward(frame_bgr, spec, ocr_roi_fn=ocr_roi_fn)

        has_left = _order_slot_has_icon(frame_bgr, spec.left_x)
        has_right = _order_slot_has_icon(frame_bgr, spec.right_x)
        if has_left and has_right:
            candidate_xs = (spec.left_x, spec.right_x)
        elif _order_slot_has_icon(frame_bgr, spec.mid_x):
            candidate_xs = (spec.mid_x,)
        else:
            candidate_xs = (spec.left_x, spec.mid_x, spec.right_x)

        items_found: list[WorkshopOrderItem] = []
        unmatched: list[UnmatchedOrderSlot] = []
        seen: set[tuple[str, int]] = set()

        for px in candidate_xs:
            if not _order_slot_has_icon(frame_bgr, px):
                continue
            checked = _order_slot_has_green_check(frame_bgr, px)
            search_roi = frame_bgr[298:382, max(0, px - 42) : min(REF_WIN_W, px + 42)]
            target_var = "order_checked" if checked else "order_clean"
            match = icon_store.match_variants(
                search_roi,
                preferred_variants=(target_var, "order_clean", "order_checked", "board_clean"),
                core_size=44,
                min_score=0.68,
                fallback_upper_variants=("board_clean", "order_clean") if checked else (),
                fallback_min_score=0.66,
            )
            if match is not None:
                key = (match.name, match.level)
                if key not in seen:
                    seen.add(key)
                    items_found.append(
                        WorkshopOrderItem(
                            name=match.name,
                            level=match.level,
                            checked=checked,
                            slot_x=px,
                            slot_y=cy,
                            match_score=match.score,
                            via=f"{match.variant}({match.score:.2f})",
                        )
                    )
            else:
                unmatched.append(
                    UnmatchedOrderSlot(
                        tray_index=spec.tray_index,
                        slot_x=px,
                        slot_y=cy,
                        checked=checked,
                    )
                )

        # 单商品居中托盘纠偏：宽图标贴于 mid_x 时可能同时擦亮 left_x/right_x 边缘，
        # 若按双槽位未完整命中（< 2 项）且 mid_x 滑窗直接高置信命中，则归位为单商品居中订单。
        if (
            candidate_xs == (spec.left_x, spec.right_x)
            and len(items_found) < 2
            and _order_slot_has_icon(frame_bgr, spec.mid_x)
        ):
            mid_px = spec.mid_x
            mid_checked = _order_slot_has_green_check(frame_bgr, mid_px)
            mid_roi = frame_bgr[298:382, max(0, mid_px - 42) : min(REF_WIN_W, mid_px + 42)]
            mid_var = "order_checked" if mid_checked else "order_clean"
            mid_match = icon_store.match_variants(
                mid_roi,
                preferred_variants=(mid_var, "order_clean", "order_checked", "board_clean"),
                core_size=44,
                min_score=0.78,
                fallback_upper_variants=("board_clean", "order_clean") if mid_checked else (),
                fallback_min_score=0.76,
            )
            best_existing = max((it.match_score for it in items_found), default=0.0)
            if mid_match is not None and mid_match.score > best_existing:
                items_found = [
                    WorkshopOrderItem(
                        name=mid_match.name,
                        level=mid_match.level,
                        checked=mid_checked,
                        slot_x=mid_px,
                        slot_y=cy,
                        match_score=mid_match.score,
                        via=f"{mid_match.variant}({mid_match.score:.2f})",
                    )
                ]
                unmatched = []

        orders.append(
            WorkshopOrder(
                tray_index=spec.tray_index,
                reward=reward,
                items=tuple(items_found),
                unmatched_slots=tuple(unmatched),
                has_bonus_reward=has_bonus,
                tray_x1=spec.x1,
                tray_x2=spec.x2,
            )
        )
    return orders


def inspect_workshop_frame(
    frame_bgr: np.ndarray,
    *,
    icon_store: HomelandIconStore,
    ocr_roi_fn: OcrRoiCallable | None = None,
    cobweb_cache: HomelandCobwebCache | None = None,
    prev_board: Mapping[tuple[int, int], BoardCell] | None = None,
    include_board: bool = True,
    include_orders: bool = True,
    preverified_anchors: tuple[bool, bool] | None = None,
) -> WorkshopFrameSnapshot:
    """单帧全量感知工坊双锚点、工坊体力、家园币、完成按钮、飞币动画、模态弹窗、棋盘与前 3 订单。"""
    if preverified_anchors is not None:
        has_wh, has_sh = bool(preverified_anchors[0]), bool(preverified_anchors[1])
    else:
        has_wh, has_sh = check_workshop_anchors(frame_bgr, ocr_roi_fn=ocr_roi_fn)
    in_workshop = has_wh and has_sh
    stamina = read_stamina(frame_bgr, ocr_roi_fn=ocr_roi_fn)
    coins = read_coins(frame_bgr, ocr_roi_fn=ocr_roi_fn)
    modal = detect_modal(frame_bgr, ocr_roi_fn=ocr_roi_fn)
    flying_coins = False if modal.is_open else detect_flying_coins_animation(frame_bgr)
    ready_btn = None if modal.is_open else detect_ready_order_button(frame_bgr, ocr_roi_fn=ocr_roi_fn)

    board_res: BoardRecognitionResult | None = None
    orders: tuple[WorkshopOrder, ...] = ()
    if not modal.is_open:
        if include_board:
            board_res = recognize_board(
                frame_bgr,
                icon_store=icon_store,
                cobweb_cache=cobweb_cache,
                prev_board=prev_board,
            )
        if include_orders:
            orders = tuple(
                recognize_orders(
                    frame_bgr,
                    icon_store=icon_store,
                    ocr_roi_fn=ocr_roi_fn,
                )
            )

    return WorkshopFrameSnapshot(
        in_workshop=in_workshop,
        has_warehouse_anchor=has_wh,
        has_shelter_anchor=has_sh,
        stamina=stamina,
        coins=coins,
        ready_order_button=ready_btn,
        flying_coins_active=flying_coins,
        modal=modal,
        board=board_res,
        orders=orders,
    )


# ---------------------------------------------------------------------------
# 未知新图标与未知网状格单点自学习落盘（防双击误触生成器/消耗品）
# ---------------------------------------------------------------------------


@dataclass
class CellLearnResult:
    """未知棋子或未知网状格单点自学习结果。"""

    cell: BoardCell
    after_frame: np.ndarray = field(repr=False)
    last_selected: tuple[int, int] | None
    skipped_for_double_tap_safety: bool = False
    persisted_icon_path: Path | None = None
    persisted_cobweb: bool = False


def learn_unknown_cell_once(
    frame_bgr: np.ndarray,
    board_cells: dict[tuple[int, int], BoardCell],
    target_rc: tuple[int, int],
    *,
    icon_store: HomelandIconStore,
    cobweb_cache: HomelandCobwebCache | None,
    last_selected: tuple[int, int] | None,
    click_cell_fn: Callable[[int, int], None],
    capture_frame_fn: Callable[[], np.ndarray],
    ocr_roi_fn: OcrRoiCallable | None,
) -> CellLearnResult:
    """单点一次读出未知棋子/网状格名称等级并自动落盘，严格避免双击触发已选中生成器或消耗品。"""
    r, c = target_rc
    cur_selected = last_selected
    existing_cell = board_cells.get(target_rc)

    # 防双击护栏：若目标格恰好为当前选中格，先点盘面空格取消选中；无空格且带闪电时拒绝双击
    if cur_selected == target_rc:
        empty_candidates = [rc for rc, ci in board_cells.items() if ci.kind == "EMPTY"]
        if empty_candidates:
            er, ec = empty_candidates[0]
            click_cell_fn(er, ec)
            cur_selected = (er, ec)
        else:
            fallback_cell = existing_cell or BoardCell(row=r, col=c, kind="UNKNOWN")
            return CellLearnResult(
                cell=fallback_cell,
                after_frame=frame_bgr,
                last_selected=cur_selected,
                skipped_for_double_tap_safety=True,
            )

    click_cell_fn(r, c)
    cur_selected = (r, c)
    after_frame = capture_frame_fn()

    detail = read_detail_bar(after_frame, ocr_roi_fn=ocr_roi_fn)
    crop = cell_crop(frame_bgr, r, c, pad=18).copy()
    chk = has_green_check(frame_bgr, r, c)
    lgt = has_lightning_bolt(frame_bgr, r, c)
    web = has_cobweb_visual(frame_bgr, r, c)

    if "泡泡" in detail.name or "泡泡" in detail.description or "钻石" in detail.description:
        cell = BoardCell(
            row=r,
            col=c,
            kind="BUBBLE",
            name=detail.name,
            level=detail.level,
            via="single_tap_bubble",
            patch_sig=crop,
        )
        board_cells[target_rc] = cell
        return CellLearnResult(cell=cell, after_frame=after_frame, last_selected=cur_selected)

    if detail.name and detail.level > 0 and is_plausible_homeland_item_name(detail.name):
        if web and not lgt:
            cell = BoardCell(
                row=r,
                col=c,
                kind="COBWEB",
                name=detail.name,
                level=detail.level,
                via="single_tap_cobweb",
                patch_sig=crop,
            )
            board_cells[target_rc] = cell
            if cobweb_cache is not None:
                cobweb_cache.set(r, c, detail.name, detail.level)
            return CellLearnResult(
                cell=cell,
                after_frame=after_frame,
                last_selected=cur_selected,
                persisted_cobweb=cobweb_cache is not None,
            )

        if "点击以生成" in detail.description or lgt:
            kind: CellKind = "PRODUCER"
        elif "点击收集" in detail.description:
            kind = "CONSUMABLE"
        else:
            kind = _classify_piece_kind(detail.name, has_lightning=False)

        variant = "board_checked" if chk else "board_clean"
        saved_path = icon_store.persist_override(
            detail.name, detail.level, variant, crop, overwrite=True
        )
        cell = BoardCell(
            row=r,
            col=c,
            kind=kind,
            name=detail.name,
            level=detail.level,
            has_check=chk,
            has_lightning=lgt,
            match_score=1.0,
            via=f"single_tap_learned:{variant}",
            patch_sig=crop,
        )
        board_cells[target_rc] = cell
        return CellLearnResult(
            cell=cell,
            after_frame=after_frame,
            last_selected=cur_selected,
            persisted_icon_path=saved_path,
        )

    fallback = existing_cell or BoardCell(
        row=r,
        col=c,
        kind="PRODUCER" if lgt else "UNKNOWN",
        has_check=chk,
        has_lightning=lgt,
        via="single_tap_unparsed",
        patch_sig=crop,
    )
    board_cells[target_rc] = fallback
    return CellLearnResult(cell=fallback, after_frame=after_frame, last_selected=cur_selected)


def learn_order_slot_once(
    frame_bgr: np.ndarray,
    slot: UnmatchedOrderSlot,
    *,
    icon_store: HomelandIconStore,
    click_pt_fn: Callable[[float, float], None],
    capture_frame_fn: Callable[[], np.ndarray],
    ocr_roi_fn: OcrRoiCallable | None,
) -> WorkshopOrderItem | None:
    """单点未命中订单槽位打开合成树弹窗，读出名称等级并持久化 `order_clean`/`order_checked` 变体。"""
    click_pt_fn(float(slot.slot_x), float(slot.slot_y))
    modal_frame = capture_frame_fn()
    modal_state = detect_modal(modal_frame, ocr_roi_fn=ocr_roi_fn)
    if not modal_state.is_open:
        return None

    title_lines = _run_ocr(ocr_roi_fn, modal_frame, WORKSHOP_RECIPE_TITLE_ROI, "homeland_recipe_title")
    item_name = ""
    item_level = 0
    candidate_names: list[str] = []
    for ln in title_lines:
        lm = re.search(r"等级\s*(\d+)", ln.text)
        if lm:
            item_level = int(lm.group(1))
        elif ln.bbox[1] < 90 and len(ln.text.strip()) >= 1 and "X" not in ln.text:
            cand = normalize_homeland_item_name(ln.text)
            if is_plausible_homeland_item_name(cand):
                candidate_names.append(cand)

    if candidate_names:
        catalog = get_default_homeland_chains()
        known = next(
            (
                cand
                for cand in candidate_names
                if catalog.lookup_item(cand) is not None or catalog.is_known_producer_name(cand)
            ),
            "",
        )
        item_name = known or candidate_names[0]

    click_pt_fn(*modal_state.close_pt)

    if not item_name or item_level <= 0:
        return None

    cy = slot.slot_y
    px = slot.slot_x
    crop = frame_bgr[cy - 32 : cy + 32, max(0, px - 32) : min(REF_WIN_W, px + 32)].copy()
    variant = "order_checked" if slot.checked else "order_clean"
    icon_store.persist_override(item_name, item_level, variant, crop, overwrite=True)
    return WorkshopOrderItem(
        name=item_name,
        level=item_level,
        checked=slot.checked,
        slot_x=px,
        slot_y=cy,
        match_score=1.0,
        via=f"order_popup_learned:{variant}",
    )
