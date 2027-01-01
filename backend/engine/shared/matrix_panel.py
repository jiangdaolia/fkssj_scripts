"""装备打造与海兽培育共享的视觉原语、轮换候选评分与矩阵卡面构建深模块（Spec #356 / #370 / ADR-0040）。

坚持组合优先、不建立跨玩法任务继承树：
- 视觉原语：亮绿像素计数与复选框/快捷角标激活判定、中文金币解析、HH:MM:SS 倒计时解析、
  库存分数 `cur/need` 解析、ROI 中心还原及 S1/S2 品质卡中心回退；
- 轮换评分：类别轮换池、品质升/降序排列、支持「类别优先 / 品质优先」双主轴与金币/专属/万能图纸
  补齐校验的统一矩阵候选选择器，以及扣减库存计算；
- 矩阵卡面：基于 `CardBuilder` 的 `EventMaterialMatrix` 行构造、周活动门控积分头标/KV 行、
  缓存槽位恢复与表格追加原语。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import re
from typing import Any, Literal, Protocol, TypeVar

import cv2
import numpy as np

from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.module_state import read_module_cooldown_ms
from backend.engine.shared.time_utils import parse_duration_seconds_detail
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    format_weekly_score_display,
)
from backend.vision.ports import OcrLine

T = TypeVar("T")

_CN_GOLD_RE = re.compile(r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*([万亿])?")
_STOCK_FRACTION_RE = re.compile(r"(\d+)?\s*[/／]\s*(\d+)")


# ---------------------------------------------------------------------------
# 1. 通用数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityTierSpec:
    """通用四阶品质档（蓝→紫→橙→红）元信息。"""

    code: str
    label: str
    color: str
    material_need: int
    gold_cost: int
    default_duration_text: str
    default_duration_s: int


class MatrixSlotLike(Protocol):
    """材料矩阵单个 `(category, quality_code)` 槽位的结构化只读契约。"""

    @property
    def material_name(self) -> str: ...

    @property
    def material_stock(self) -> int | None: ...

    @property
    def material_need(self) -> int: ...

    @property
    def universal_stock(self) -> int | None: ...

    @property
    def gold_cost(self) -> int: ...

    @property
    def duration_text(self) -> str: ...


@dataclass(frozen=True)
class MatrixCandidateSelection:
    """统一矩阵选单器产出的最优候选目标（类别 × 品质 × 是否需万能图纸）。"""

    category: str
    quality_code: str
    needs_universal: bool
    material_stock: int
    material_need: int
    universal_stock: int
    gold_cost: int
    duration_text: str


# ---------------------------------------------------------------------------
# 2. 亮绿像素 / 复选框 / 快捷角标视觉原语与通用解析
# ---------------------------------------------------------------------------


def count_bright_green_pixels(
    frame_bgr: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    h_min: int = 35,
    h_max: int = 85,
    s_min: int = 100,
    v_min: int = 100,
) -> int:
    """统计指定 ROI 内高饱和亮绿像素数量（用于复选框对勾与快捷栏完工绿勾）。"""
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
        (hsv[:, :, 0] >= h_min)
        & (hsv[:, :, 0] <= h_max)
        & (hsv[:, :, 1] >= s_min)
        & (hsv[:, :, 2] >= v_min)
    )
    return int(np.count_nonzero(mask))


def is_green_roi_active(
    frame_bgr: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    min_green_px: int,
    h_min: int = 35,
    h_max: int = 85,
    s_min: int = 100,
    v_min: int = 100,
) -> bool:
    """判断 ROI 内亮绿像素数是否达到阈值（勾选态 / 完工绿勾）。"""
    return (
        count_bright_green_pixels(
            frame_bgr,
            roi,
            h_min=h_min,
            h_max=h_max,
            s_min=s_min,
            v_min=v_min,
        )
        >= int(min_green_px)
    )


def parse_cn_gold(text: str | None) -> int | None:
    """解析中文简写金币文本（支持 `166.60万`、`10万`、`1.5亿`、`2,000`）。"""
    clean = str(text or "").strip().replace(" ", "")
    if not clean:
        return None
    m = _CN_GOLD_RE.search(clean)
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


def parse_hms_countdown_s(text: str | None) -> int | None:
    """解析 `HH:MM:SS` / `H:MM:SS` 打造/培育耗时或倒计时（>0 有效，否则返回 `None`）。"""
    parsed, _ = parse_duration_seconds_detail(
        text,
        allow_cn_units=False,
        allow_en_units=False,
    )
    return parsed if (parsed is not None and parsed > 0) else None


def parse_stock_fraction(text: str | None) -> tuple[int | None, int] | None:
    """解析卡面或进度条库存分数 `cur/need`（允许缺省分子如 `/160`）。"""
    clean = str(text or "").strip().replace(" ", "")
    if not clean:
        return None
    m = _STOCK_FRACTION_RE.search(clean)
    if m is None:
        return None
    cur = int(m.group(1)) if m.group(1) else None
    need = int(m.group(2))
    return (cur, need)


def roi_line_center(
    line: OcrLine,
    roi: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> tuple[float, float]:
    """将 `ocr_roi` 返回的 ROI 局部 bbox 中心还原至 894×1674 基准绝对坐标。"""
    x1, y1, x2, y2 = line.bbox
    return (
        float(roi[0]) + (float(x1) + float(x2)) * 0.5,
        float(roi[1]) + (float(y1) + float(y2)) * 0.5,
    )


def resolve_quality_card_center(
    quality_code: str,
    card_fractions: Mapping[str, tuple[int | None, int, tuple[float, float]]],
    *,
    default_centers_s1: Mapping[str, tuple[float, float]],
    default_centers_s2: Mapping[str, tuple[float, float]],
    treat_four_cards_as_s2: bool = False,
    fallback_key: str | None = None,
) -> tuple[float, float] | None:
    """返回品质卡点击坐标：优先使用本帧 OCR 实测中心，缺失时回退 S1/S2 默认几何坐标。"""
    hit = card_fractions.get(quality_code)
    if hit is not None:
        return hit[2]
    has_red = "RED" in card_fractions or (
        treat_four_cards_as_s2 and len(card_fractions) >= 4
    )
    defaults = default_centers_s2 if has_red else default_centers_s1
    if quality_code in defaults:
        return defaults[quality_code]
    if fallback_key is not None:
        return default_centers_s1.get(fallback_key)
    return None


# ---------------------------------------------------------------------------
# 3. 类别轮换、品质排序、矩阵候选评分与库存扣减
# ---------------------------------------------------------------------------


def rotate_after_last(
    pool: Sequence[str],
    last_item: str | None,
) -> tuple[str, ...]:
    """基于上次命中项对候选类别池做循环轮换（从 `last_item` 的下一位起优先尝试）。"""
    ordered = tuple(pool)
    if not ordered:
        return ()
    if last_item in ordered and len(ordered) > 1:
        idx = ordered.index(last_item)
        return ordered[idx + 1 :] + ordered[: idx + 1]
    return ordered


def order_quality_codes(
    qualities: Sequence[str],
    *,
    quality_order: str | None = "asc",
) -> tuple[str, ...]:
    """按指定方向（`asc` 低→高 / `desc` 高→低）排列品质档列表。"""
    base = tuple(qualities)
    if str(quality_order or "asc").strip().lower() == "desc":
        return tuple(reversed(base))
    return base


def select_matrix_candidate(
    slots: Mapping[tuple[str, str], Any],
    *,
    categories: Sequence[str],
    qualities: Sequence[str],
    allow_universal: bool,
    current_gold: int | None,
    quality_specs_by_code: Mapping[str, QualityTierSpec],
    primary_axis: Literal["category", "quality"] = "quality",
    require_unlocked: bool = True,
    require_positive_slot_need: bool = False,
    require_explicit_universal: bool = False,
) -> MatrixCandidateSelection | None:
    """从 `(category, quality_code)` 材料矩阵中选择最优先的可执行目标。

    规则：
    - `primary_axis="category"`：外层遍历类别（轮换后）、内层遍历品质；
    - `primary_axis="quality"`：外层遍历品质（正/逆序）、内层遍历类别（轮换后）；
    - 校验解锁态、库存已知、金币足够；优先纯专属库存满足，不足时在允许万能图纸且
      `dedicated + universal >= need` 时返回 `needs_universal=True`。
    """
    if not categories or not qualities:
        return None

    if primary_axis == "category":
        search_pairs = (
            (category, quality_code)
            for category in categories
            for quality_code in qualities
        )
    else:
        search_pairs = (
            (category, quality_code)
            for quality_code in qualities
            for category in categories
        )

    for category, quality_code in search_pairs:
        slot = slots.get((category, quality_code))
        if slot is None:
            continue
        if require_unlocked and not bool(getattr(slot, "unlocked", True)):
            continue
        raw_stock = getattr(slot, "material_stock", None)
        if raw_stock is None:
            continue
        raw_need = int(getattr(slot, "material_need", 0) or 0)
        if require_positive_slot_need and raw_need <= 0:
            continue
        spec = quality_specs_by_code.get(quality_code)
        need = raw_need if raw_need > 0 else (spec.material_need if spec else 0)
        if need <= 0:
            continue
        raw_gold_cost = int(getattr(slot, "gold_cost", 0) or 0)
        gold_cost = (
            raw_gold_cost
            if raw_gold_cost > 0
            else (spec.gold_cost if spec is not None else 0)
        )
        if current_gold is not None and current_gold < gold_cost:
            continue

        dedicated = max(0, int(raw_stock))
        raw_univ = getattr(slot, "universal_stock", None)
        universal = max(0, int(raw_univ or 0))
        dur_text = (
            str(getattr(slot, "duration_text", "") or "").strip()
            or (spec.default_duration_text if spec is not None else "")
        )

        if dedicated >= need:
            return MatrixCandidateSelection(
                category=category,
                quality_code=quality_code,
                needs_universal=False,
                material_stock=dedicated,
                material_need=need,
                universal_stock=universal,
                gold_cost=gold_cost,
                duration_text=dur_text,
            )
        if allow_universal:
            if require_explicit_universal and raw_univ is None:
                continue
            if dedicated + universal >= need:
                return MatrixCandidateSelection(
                    category=category,
                    quality_code=quality_code,
                    needs_universal=True,
                    material_stock=dedicated,
                    material_need=need,
                    universal_stock=universal,
                    gold_cost=gold_cost,
                    duration_text=dur_text,
                )
    return None


def compute_deducted_stock(
    *,
    material_stock: int,
    material_need: int,
    universal_stock: int | None,
    used_universal: bool,
) -> tuple[int, int | None]:
    """计算一次打造/培育消耗后的 `(new_material_stock, new_universal_stock)`。"""
    ded_used = min(max(0, int(material_stock)), max(0, int(material_need)))
    new_stock = max(0, int(material_stock) - ded_used)
    if not used_universal:
        return new_stock, universal_stock
    univ_used = max(0, int(material_need) - ded_used)
    new_univ = (
        max(0, int(universal_stock) - univ_used)
        if universal_stock is not None
        else None
    )
    return new_stock, new_univ


# ---------------------------------------------------------------------------
# 4. 基于 CardBuilder 的矩阵卡面与周活动门控组合原语
# ---------------------------------------------------------------------------


def restore_cached_matrix_slots(
    runtime_state: Mapping[str, Any] | None,
    *,
    snapshot_key: str,
    slots_field: str,
    parse_slot: Callable[[Mapping[str, Any]], tuple[tuple[str, str], T] | None],
) -> tuple[dict[tuple[str, str], T], dict[str, Any]]:
    """从 `runtime_state[snapshot_key]` 恢复历史材料矩阵槽位与快照元信息。"""
    if not isinstance(runtime_state, Mapping):
        return {}, {}
    raw = runtime_state.get(snapshot_key)
    if not isinstance(raw, Mapping):
        return {}, {}
    slots: dict[tuple[str, str], T] = {}
    raw_slots = raw.get(slots_field)
    if isinstance(raw_slots, list):
        for item in raw_slots:
            if not isinstance(item, Mapping):
                continue
            parsed = parse_slot(item)
            if parsed is not None:
                key, slot = parsed
                slots[key] = slot
    return slots, dict(raw)


def build_material_matrix_rows(
    *,
    categories: Sequence[str],
    quality_specs: Sequence[QualityTierSpec],
    slots: Mapping[tuple[str, str], Any],
    gold: int | None,
    default_name_fn: Callable[[str, str], str],
    is_selected_fn: Callable[[str, str], bool],
    skip_missing_qualities: frozenset[str] = frozenset(),
    default_unlock_fn: Callable[[str], tuple[bool, str]] | None = None,
) -> list[dict[str, Any]]:
    """构造前端 `EventMaterialMatrix` 标准行数组，供装备厂与海兽培育室卡片共享。"""
    rows: list[dict[str, Any]] = []
    gold_str = str(gold) if gold is not None else "--"
    for category in categories:
        for spec in quality_specs:
            slot = slots.get((category, spec.code))
            if slot is None and spec.code in skip_missing_qualities:
                continue
            mat_name = (
                str(getattr(slot, "material_name", "") or "").strip()
                if slot is not None
                else ""
            ) or default_name_fn(category, spec.code)
            stock = getattr(slot, "material_stock", None) if slot is not None else None
            need = (
                int(getattr(slot, "material_need", spec.material_need))
                if slot is not None
                else spec.material_need
            )
            gold_cost = (
                int(getattr(slot, "gold_cost", spec.gold_cost))
                if slot is not None
                else spec.gold_cost
            )
            dur_text = (
                str(getattr(slot, "duration_text", "") or "").strip()
                if slot is not None
                else ""
            ) or spec.default_duration_text
            raw_univ = (
                getattr(slot, "universal_stock", None) if slot is not None else None
            )
            universal = int(raw_univ) if raw_univ is not None else 0
            if slot is not None:
                unlocked = bool(getattr(slot, "unlocked", True))
                unlock_text = str(getattr(slot, "unlock_text", "") or "")
            elif default_unlock_fn is not None:
                unlocked, unlock_text = default_unlock_fn(spec.code)
            else:
                unlocked, unlock_text = True, ""
            stock_str = str(stock) if stock is not None else "--"
            rows.append(
                {
                    "type": category,
                    "quality": spec.label,
                    "color": spec.color,
                    "materials": f"{mat_name} {stock_str}/{need}、金币 {gold_str}/{gold_cost}",
                    "time": dur_text,
                    "universal": universal,
                    "materialStock": int(stock) if stock is not None else 0,
                    "materialNeed": need,
                    "selected": bool(is_selected_fn(category, spec.code)),
                    "unlocked": unlocked,
                    "unlockText": unlock_text,
                }
            )
    return rows


def build_weekly_gating_score_stat(
    weekly_decision: WeeklyGatingDecision,
) -> dict[str, Any]:
    """生成周活动面板/估算积分标准头部指标项。"""
    score_label_title = (
        "周活动面板积分"
        if weekly_decision.score_source == "panel_truth"
        else "周活动估算积分"
    )
    score_value = (
        f"{weekly_decision.effective_score}/{weekly_decision.target_score}"
        if weekly_decision.target_score is not None
        else str(weekly_decision.effective_score)
    )
    return {
        "label": score_label_title,
        "value": score_value,
        "color": "green" if weekly_decision.score_reached else "blue",
    }


def build_weekly_gating_kv_items(
    weekly_decision: WeeklyGatingDecision,
) -> list[dict[str, Any]]:
    """生成周活动门控摘要与积分展示标准 KV 列表项。"""
    return [
        {"label": "活动日门控", "value": weekly_decision.summary},
        {
            "label": "周活动积分",
            "value": format_weekly_score_display(weekly_decision),
        },
    ]


def append_matrix_card_tables(
    builder: CardBuilder,
    *,
    matrix_rows: Sequence[Mapping[str, Any]],
    recent_ops: Sequence[Mapping[str, Any]],
    matrix_table_meta: Mapping[str, Any],
    recent_ops_meta: Mapping[str, Any],
    include_empty_matrix: bool = True,
    include_empty_recent_ops: bool = True,
    max_recent_ops: int = 10,
) -> CardBuilder:
    """向 `CardBuilder` 追加标准材料矩阵表与最近操作表（保留调用方契约元数据）。"""
    if include_empty_matrix or matrix_rows:
        builder.add_table({**dict(matrix_table_meta), "rows": list(matrix_rows)})
    if include_empty_recent_ops or recent_ops:
        builder.add_table(
            {**dict(recent_ops_meta), "rows": list(recent_ops[:max_recent_ops])}
        )
    return builder


def read_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    *,
    cooldown_key: str,
    snapshot_key: str,
) -> int | None:
    """读取周活动门控跨日/跨周对齐的下次执行时刻（优先冷却键，其次运行快照镜像）。"""
    from_cd = read_module_cooldown_ms(runtime_state, module_id, cooldown_key)
    if from_cd is not None:
        return from_cd
    if not isinstance(runtime_state, Mapping):
        return None
    raw_snap = runtime_state.get(snapshot_key)
    if not isinstance(raw_snap, Mapping):
        return None
    raw = raw_snap.get("weeklyGatingAlignedDueAt")
    if not isinstance(raw, bool) and raw is not None:
        try:
            val = int(raw)
            return val if val > 0 else None
        except (TypeError, ValueError):
            return None
    return None


def sync_universal_for_quality(
    slots: dict[tuple[str, str], Any],
    *,
    quality_code: str,
    universal_stock: int | None,
    categories: Sequence[str] | None = None,
) -> None:
    """同一品质档的万能图纸在同族类别/品种间共享，读取一次后同步补齐缺失槽位。"""
    if universal_stock is None:
        return
    keys = (
        [(cat, quality_code) for cat in categories]
        if categories is not None
        else [key for key in list(slots.keys()) if key[1] == quality_code]
    )
    for key in keys:
        slot = slots.get(key)
        if slot is not None and slot.universal_stock is None:
            slots[key] = replace(slot, universal_stock=universal_stock)


__all__ = [
    "MatrixCandidateSelection",
    "MatrixSlotLike",
    "QualityTierSpec",
    "append_matrix_card_tables",
    "build_material_matrix_rows",
    "build_weekly_gating_kv_items",
    "build_weekly_gating_score_stat",
    "compute_deducted_stock",
    "count_bright_green_pixels",
    "is_green_roi_active",
    "order_quality_codes",
    "parse_cn_gold",
    "parse_hms_countdown_s",
    "parse_stock_fraction",
    "read_weekly_aligned_due_ms",
    "resolve_quality_card_center",
    "restore_cached_matrix_slots",
    "roi_line_center",
    "rotate_after_last",
    "select_matrix_candidate",
    "sync_universal_for_quality",
]
