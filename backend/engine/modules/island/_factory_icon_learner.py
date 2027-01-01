"""工厂左下角高清预览框透明底 RGBA 物品图标提取与运行时自动增量自学习模块。

职责：
1. 从生产建筑左下角高清预览框 `(70, 1272, 224, 1426)`（无右下角库存数字角标、无选中发光框）
   精准剥离工厂双色斜切绿底（`BGR=(117,241,166)` / `(143,224,140)`）与右上角切角框线，
   同时完整保留绿色系物品本体（如海藻酒、海藻汁、卷心菜种子、睡袋、钙片），输出 `142×142` 4 通道 BGRA PNG；
2. 在工厂日常巡检发现新解锁物品尚未收录进 `VisionTemplateStore` 时，自动落盘至本机热覆盖目录
   `data/vision-overrides/items/<官方中文物品名>.png` 并即时热注册入内存，供贸易港口、联盟募兵、
   居民订单等全模块跨底色 0 点击复用（干跑、离线夹具或缺失绿底特征的合成帧一律安全跳过）。
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.vision.calibration import crop_ref
from backend.vision.templates import DEFAULT_OVERRIDE_DIR

# 工厂详情区左下角大预览框（基准 894×1674，含 6px 外框裕量，内缩 6px 后为 142×142 完整内容）
FACTORY_PREVIEW_ICON_ROI: tuple[int, int, int, int] = (70, 1272, 224, 1426)

# 实机 14 座生产建筑左下角预览框双色斜切绿底精确均值（std = 0.0）
_FACTORY_BG_TL_BGR = np.array([117.0, 241.0, 166.0], dtype=np.float32)
_FACTORY_BG_BR_BGR = np.array([143.0, 224.0, 140.0], dtype=np.float32)
_FACTORY_BG_VEC = _FACTORY_BG_BR_BGR - _FACTORY_BG_TL_BGR
_FACTORY_BG_VEC_NORM2 = float(np.dot(_FACTORY_BG_VEC, _FACTORY_BG_VEC)) + 1e-6


def extract_factory_preview_rgba(frame_bgr: np.ndarray | None) -> np.ndarray | None:
    """从工厂整帧左下角预览框提取 142×142 去绿底 4 通道 BGRA 图标；非真实绿底预览帧返回 `None`。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return None
    patch = crop_ref(frame_bgr, *FACTORY_PREVIEW_ICON_ROI)
    if patch is None or patch.shape[0] < 154 or patch.shape[1] < 154:
        return None

    inner = patch[6:148, 6:148].copy()
    h, w = inner.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    bevel_corner = (xx - yy) >= (w - 18)

    f = inner.astype(np.float32)
    t = np.clip(
        np.sum((f - _FACTORY_BG_TL_BGR) * _FACTORY_BG_VEC, axis=2) / _FACTORY_BG_VEC_NORM2,
        0.0,
        1.0,
    )
    proj = _FACTORY_BG_TL_BGR + t[:, :, None] * _FACTORY_BG_VEC
    d_seg = np.linalg.norm(f - proj, axis=2)

    # 校验是否为真实工厂双色绿底（至少 20% 像素精确命中绿底线段，防止纯色合成测试帧误写入）
    exact_green_ratio = float(np.mean(d_seg <= 30.0))
    if exact_green_ratio < 0.20:
        return None

    exact_bg = (d_seg <= 28.0) | bevel_corner
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    loose_green = (
        (d_seg <= 55.0)
        | bevel_corner
        | (
            (hsv[:, :, 0] >= 40)
            & (hsv[:, :, 0] <= 74)
            & (hsv[:, :, 1] >= 55)
            & (hsv[:, :, 2] >= 165)
            & (
                inner[:, :, 1].astype(np.int16)
                - np.maximum(inner[:, :, 0], inner[:, :, 2]).astype(np.int16)
                >= 35
            )
        )
    )
    _num_lbl, labels = cv2.connectedComponents(loose_green.astype(np.uint8), connectivity=4)
    touching_labels = set(np.unique(labels[exact_bg])) - {0}
    bg_mask = np.isin(labels, list(touching_labels))

    dil1 = cv2.dilate(bg_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    fringe_green = (
        dil1
        & (~bg_mask)
        & (inner[:, :, 1].astype(np.int16) > inner[:, :, 2].astype(np.int16) + 20)
        & (inner[:, :, 1].astype(np.int16) > inner[:, :, 0].astype(np.int16) + 15)
        & (hsv[:, :, 2] >= 120)
    )
    bg_mask = bg_mask | fringe_green | bevel_corner

    fg_mask = (~bg_mask).astype(np.uint8) * 255
    n_fg, fg_lbl, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    for idx in range(1, n_fg):
        if stats[idx, cv2.CC_STAT_AREA] < 16:
            fg_mask[fg_lbl == idx] = 0

    fg_ratio = float(np.mean(fg_mask > 0))
    if not (0.04 <= fg_ratio <= 0.80):
        return None

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = inner
    rgba[:, :, 3] = fg_mask
    rgba[fg_mask == 0, :3] = 0
    return rgba


def _resolve_template_store(ctx: TaskExecutionContext | CycleContext) -> Any | None:
    ports = getattr(ctx, "ports", None)
    vision = getattr(ports, "vision", None) if ports is not None else None
    return getattr(vision, "template_store", None) if vision is not None else None


def is_item_icon_missing(
    ctx: TaskExecutionContext | CycleContext,
    item_name: str,
) -> bool:
    """判断指定官方物品名是否缺失工厂高清透明底 RGBA 图标（含允许覆盖升级来自居民面板的低清模板）。"""
    clean_name = str(item_name or "").strip()
    if not clean_name or clean_name not in DEFAULT_RECIPE_CATALOG:
        return False
    store = _resolve_template_store(ctx)
    if store is None or not hasattr(store, "has_item_template"):
        return False
    if not store.has_item_template(clean_name):
        return True
    try:
        tpl = store.get_item_template(clean_name)
    except Exception:
        return True
    if getattr(tpl, "alpha_mask", None) is None:
        return True
    return str(getattr(tpl, "reference_panel", "factory")) == "resident"


def _should_persist_factory_template(
    ctx: TaskExecutionContext | CycleContext,
    store: Any,
) -> bool:
    """隔离覆盖目录允许落盘校验；默认覆盖目录在离线夹具下禁止落盘以免污染宿主机目录。"""
    override_dir = getattr(store, "override_dir", None)
    if override_dir is not None:
        try:
            if override_dir.resolve() != DEFAULT_OVERRIDE_DIR.resolve():
                return True
        except Exception:
            pass
    ports = getattr(ctx, "ports", None)
    is_offline_fixture = bool(
        ports is not None
        and (
            hasattr(ports.window, "_frames")
            or bool(getattr(getattr(ports, "clock", None), "is_virtual", False))
        )
    )
    return not is_offline_fixture


def maybe_learn_factory_item_icon(
    ctx: TaskExecutionContext | CycleContext,
    frame_bgr: np.ndarray | None,
    item_name: str,
) -> bool:
    """当工厂详情卡已选中 `item_name` 且图标库尚未收录其工厂高清 RGBA 模板时，安全抽取并热注册。"""
    if getattr(ctx, "dry_run", False):
        return False
    clean_name = str(item_name or "").strip()
    if not is_item_icon_missing(ctx, clean_name):
        return False
    store = _resolve_template_store(ctx)
    if store is None or not hasattr(store, "register_learned_item_template"):
        return False
    rgba = extract_factory_preview_rgba(frame_bgr)
    if rgba is None:
        return False
    try:
        store.register_learned_item_template(
            clean_name,
            rgba,
            reference_panel="factory",
            persist=_should_persist_factory_template(ctx, store),
        )
    except Exception:
        return False
    return True


__all__ = [
    "FACTORY_PREVIEW_ICON_ROI",
    "extract_factory_preview_rgba",
    "is_item_icon_missing",
    "maybe_learn_factory_item_icon",
]
