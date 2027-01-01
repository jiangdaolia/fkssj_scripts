"""居民订单未知物品图标一次性安全点查、浅灰白底去底与热入库自学习模块（ADR-0038 / #328）。

职责边界：
1. 从居民订单槽位浅灰白/浅紫白卡片底色精准去底提取 4 通道透明底 BGRA 图标（保留白色系物品内部），
   严守纯色无图案占位帧返回 `None`；
2. 仅当居民订单槽位出现模板库未收录的真实渲染图标时，在零付费安全围栏下点击图标底缘零黑名单点查带
   `(sx, 1362.0)` 打开物品详情浮层 → 仅 OCR 顶部官方中文名区 `(285, 730, 740, 910)` 并严格校验命中
   官方配方词典 → 立即经 `VisionTemplateStore` 热写入本机覆盖库（同步落盘 `manifest.yaml` 记录
   `reference_panel="resident"`；干跑与默认目录离线夹具绝不污染宿主机持久化目录）并热注册入内存；
3. 点击浮层上方安全空白区 `(447.0, 500.0)` 幂等关闭浮层，全程点击轨迹 100% 避开浮层下方黄色钻石购买
   禁区 `(196, 1086, 438, 1208)`、绿色前往获取区与全部 10 类付费硬黑名单；
4. 若浮层未弹出或无法解析出合法官方中文名，立即安全关闭浮层并将未知图标裁图按内容哈希去重留存至
   待核查目录，返回失败槽位交由主循环安全免费刷新，不阻断主循环、不触发安全熔断。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island._resident_vision import (
    RESIDENT_ITEM_INSPECT_CLICK_RADIUS_PX,
    RESIDENT_ITEM_INSPECT_CLICK_Y,
    RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
    RESIDENT_ITEM_POPUP_DISMISS_PT,
    RESIDENT_ITEM_POPUP_TITLE_ROI,
    RESIDENT_ITEM_XS_BY_COUNT,
    ResidentOrderSnapshot,
    identify_resident_item_in_roi,
    orange_pixel_ratio,
    resident_item_icon_roi,
)
from backend.engine.modules.island._shortage_modal import save_unknown_item_crop_best_effort
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    frame_mad,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import DEFAULT_OVERRIDE_DIR

RESIDENT_POPUP_BUY_ORANGE_THRESHOLD: float = 0.25
RESIDENT_SLOT_RENDERED_STD_MIN: float = 8.0
_POPUP_STRIP_CHARS = " \t\r\n:：·•-—()（）【】[]《》\"'“”‘’,，.。!！?？"


@dataclass(frozen=True)
class ResidentItemLearnOutcome:
    """单次居民订单未知物品点查自学习结果。"""

    snapshot: ResidentOrderSnapshot
    frame: CapturedFrame
    learned_items: tuple[str, ...] = ()
    failed_slots: tuple[int, ...] = ()
    popup_inspected_count: int = 0


def has_rendered_resident_slot_icon(
    frame_bgr: np.ndarray | None,
    icon_roi: tuple[int, int, int, int],
) -> bool:
    """判定居民槽位 ROI 内是否存在可见渲染图标（纯色空白占位合成帧返回 False）。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return False
    patch = crop_ref(frame_bgr, *icon_roi)
    if patch is None or patch.shape[0] < 32 or patch.shape[1] < 32:
        return False
    inner = patch[12:-12, 12:-12]
    if inner.size == 0 or float(inner.std()) < RESIDENT_SLOT_RENDERED_STD_MIN:
        return False
    border = np.concatenate(
        [
            patch[:4, :, :].reshape(-1, 3),
            patch[-4:, :, :].reshape(-1, 3),
            patch[:, :4, :].reshape(-1, 3),
            patch[:, -4:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border.astype(np.float32), axis=0)
    dist = np.linalg.norm(inner.astype(np.float32) - bg_med, axis=2)
    return float(np.mean(dist > 20.0)) >= 0.03


def extract_resident_slot_rgba(
    frame_bgr: np.ndarray | None,
    icon_roi: tuple[int, int, int, int],
) -> np.ndarray | None:
    """从居民订单槽位浅灰白/浅紫白卡片背景剥离外连通背景，输出 4 通道透明底 BGRA 图标。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return None
    patch = crop_ref(frame_bgr, *icon_roi)
    if patch is None or patch.shape[0] < 32 or patch.shape[1] < 32:
        return None

    h, w = patch.shape[:2]
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:4, :] = True
    border_mask[-4:, :] = True
    border_mask[:, :4] = True
    border_mask[:, -4:] = True

    border_pixels = patch[border_mask].astype(np.float32)
    bg_bgr = np.median(border_pixels, axis=0)
    # 居民卡片槽位固定为浅灰白/浅紫白亮底，拒绝极暗或杂乱背景帧防止污染覆盖库
    if float(np.mean(bg_bgr)) < 140.0:
        return None

    border_dist = np.linalg.norm(border_pixels - bg_bgr, axis=1)
    if float(np.mean(border_dist <= 28.0)) < 0.75:
        return None

    f = patch.astype(np.float32)
    dist = np.linalg.norm(f - bg_bgr, axis=2)

    exact_border_seed = border_mask & (dist <= 22.0)
    if not bool(exact_border_seed.any()):
        return None

    # 仅移除与外边框 4 连通的背景区域，确保白色系物品（如卷纸/钙片/淡水）内部完整保留
    loose_bg = dist <= 38.0
    _n_lbl, labels = cv2.connectedComponents(loose_bg.astype(np.uint8), connectivity=4)
    touching_labels = set(np.unique(labels[exact_border_seed])) - {0}
    bg_mask = np.isin(labels, list(touching_labels))

    # 去除紧贴外背景边缘 1px 的抗锯齿淡色毛边
    dil1 = cv2.dilate(bg_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    fringe_bg = dil1 & (~bg_mask) & (dist <= 52.0)
    bg_mask = bg_mask | fringe_bg

    fg_mask = (~bg_mask).astype(np.uint8) * 255
    n_fg, fg_lbl, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    for idx in range(1, n_fg):
        if stats[idx, cv2.CC_STAT_AREA] < 16:
            fg_mask[fg_lbl == idx] = 0

    fg_ratio = float(np.mean(fg_mask > 0))
    if not (0.04 <= fg_ratio <= 0.85):
        return None

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = patch
    rgba[:, :, 3] = fg_mask
    rgba[fg_mask == 0, :3] = 0
    return rgba


def is_resident_item_popup_open(frame_bgr: np.ndarray | None) -> bool:
    """判定居民物品详情浮层是否在场（正交检测底部黄色钻石购买禁区像素占比）。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return False
    buy_roi = crop_ref(frame_bgr, *RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI)
    return orange_pixel_ratio(buy_roi) >= RESIDENT_POPUP_BUY_ORANGE_THRESHOLD


def parse_resident_popup_item_name(
    lines: Sequence[OcrLine],
    *,
    catalog: Mapping[str, Any] = DEFAULT_RECIPE_CATALOG,
) -> str | None:
    """从物品详情浮层顶部标题 ROI OCR 结果中提取并校验命中官方配方词典的中文物品名。"""
    if not lines:
        return None
    ordered = sorted(
        lines,
        key=lambda ln: (
            int(ln.bbox[1]) if ln.bbox is not None and len(ln.bbox) >= 2 else 0,
            int(ln.bbox[0]) if ln.bbox is not None and len(ln.bbox) >= 1 else 0,
        ),
    )
    for line in ordered:
        raw = str(line.text or "").strip()
        if not raw:
            continue
        if raw.startswith(("拥有", "持有", "库存", "购买", "前往")):
            continue
        cleaned = raw.strip(_POPUP_STRIP_CHARS)
        if not cleaned:
            continue
        if cleaned in catalog:
            return cleaned
        # 兼容 OCR 将「物品名 拥有:N」合并在同一行的场景
        if "拥有" in cleaned:
            prefix = cleaned.split("拥有", 1)[0].strip(_POPUP_STRIP_CHARS)
            if prefix in catalog:
                return prefix
        for token in cleaned.split():
            tok = token.strip(_POPUP_STRIP_CHARS)
            if tok and tok in catalog:
                return tok
    return None


def _has_popup_ocr_signal(lines: Sequence[OcrLine]) -> bool:
    for line in lines:
        text = str(line.text or "").strip()
        if "拥有" in text or "持有" in text:
            return True
    return False


def dismiss_resident_item_popup(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label_prefix: str = "task:resident:dismiss_item_popup",
    wait_s: float = 0.0,
) -> CapturedFrame:
    """点击浮层上方安全空白区 `(447.0, 500.0)` 幂等关闭物品详情浮层（零触碰付费区）。"""
    current = frame
    for attempt in range(2):
        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            RESIDENT_ITEM_POPUP_DISMISS_PT[0],
            RESIDENT_ITEM_POPUP_DISMISS_PT[1],
            label=label_prefix if attempt == 0 else f"{label_prefix}_retry",
            safe_radius_px=6.0,
            settle_s=wait_s,
        )
        current = capture_frame(ctx)
        if not is_resident_item_popup_open(current.frame_bgr):
            return current
    return current


def _should_persist_override_template(
    ctx: TaskExecutionContext | CycleContext,
    store: Any,
) -> bool:
    """决定自学习模板是否落盘：隔离覆盖目录始终落盘；默认目录在干跑或离线夹具下禁止落盘。"""
    if getattr(ctx, "dry_run", False):
        return False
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


def _resolve_slot_x(snap: ResidentOrderSnapshot, idx: int) -> int:
    if idx < len(snap.item_xs):
        return int(snap.item_xs[idx])
    xs = RESIDENT_ITEM_XS_BY_COUNT.get(len(snap.items))
    if xs is not None and idx < len(xs):
        return int(xs[idx])
    return 431


def learn_unknown_resident_items(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    snap: ResidentOrderSnapshot,
    *,
    tab_idx: int,
    wait_s: float,
) -> ResidentItemLearnOutcome:
    """对居民订单中未命中模板库的渲染图标执行一次性安全点查、热入库与失败降级留图。"""
    if snap.in_cooldown or not snap.items:
        return ResidentItemLearnOutcome(snapshot=snap, frame=frame)

    ports = require_ports(ctx)
    vision = getattr(ports, "vision", None)
    store = getattr(vision, "template_store", None) if vision is not None else None
    catalog = ctx.recipes if getattr(ctx, "recipes", None) else DEFAULT_RECIPE_CATALOG

    updated_items = list(snap.items)
    current_frame = frame
    learned_items: list[str] = []
    failed_slots: list[int] = []
    inspected_count = 0

    for idx, (item_name, owned, need, red) in enumerate(snap.items):
        if item_name is not None:
            continue
        if owned is None or need is None or need <= 0:
            continue

        sx = _resolve_slot_x(snap, idx)
        icon_roi = resident_item_icon_roi(sx)

        # 若本单前置槽位刚学完同一物品，先用已更新的内存模板库 0 点击复认，避免重复点查
        if learned_items:
            re_matched = identify_resident_item_in_roi(ports, current_frame.frame_bgr, icon_roi)
            if re_matched is not None:
                updated_items[idx] = (re_matched, owned, need, red)
                continue

        if not has_rendered_resident_slot_icon(current_frame.frame_bgr, icon_roi):
            continue

        raise_if_interrupted(ctx)
        card_frame = current_frame
        inspected_count += 1
        safe_click(
            ctx,
            float(sx),
            RESIDENT_ITEM_INSPECT_CLICK_Y,
            label=f"task:resident:inspect_unknown_tab{tab_idx}_slot{idx}",
            safe_radius_px=RESIDENT_ITEM_INSPECT_CLICK_RADIUS_PX,
            settle_s=wait_s,
        )
        popup_frame = capture_frame(ctx)
        popup_open = is_resident_item_popup_open(popup_frame.frame_bgr)
        mad = frame_mad(card_frame.frame_bgr, popup_frame.frame_bgr)

        title_lines: list[OcrLine] = []
        learned_name: str | None = None
        if popup_open or mad >= 2.0:
            title_lines = ocr_roi(
                ctx,
                popup_frame,
                RESIDENT_ITEM_POPUP_TITLE_ROI,
                roi_name="resident_item_popup_title",
            )
            learned_name = parse_resident_popup_item_name(title_lines, catalog=catalog)

        need_dismiss = popup_open or learned_name is not None or _has_popup_ocr_signal(title_lines)
        if need_dismiss:
            current_frame = dismiss_resident_item_popup(
                ctx,
                popup_frame,
                label_prefix=f"task:resident:dismiss_item_popup_tab{tab_idx}_slot{idx}",
                wait_s=wait_s,
            )
        else:
            current_frame = popup_frame

        if learned_name is not None:
            rgba = extract_resident_slot_rgba(card_frame.frame_bgr, icon_roi)
            if (
                rgba is not None
                and not getattr(ctx, "dry_run", False)
                and store is not None
                and hasattr(store, "register_learned_item_template")
            ):
                should_persist = _should_persist_override_template(ctx, store)
                try:
                    store.register_learned_item_template(
                        learned_name,
                        rgba,
                        reference_panel="resident",
                        persist=should_persist,
                    )
                except Exception:
                    pass
            updated_items[idx] = (learned_name, owned, need, red)
            learned_items.append(learned_name)
        else:
            save_unknown_item_crop_best_effort(
                card_frame.frame_bgr,
                icon_roi,
                tag=f"resident_tab{tab_idx}_slot{idx}",
            )
            failed_slots.append(idx)

    updated_snap = ResidentOrderSnapshot(
        items=tuple(updated_items),
        green_btn=snap.green_btn,
        blue_btn=snap.blue_btn,
        active_tab=snap.active_tab,
        progress=snap.progress,
        in_cooldown=snap.in_cooldown,
        cooldown_remaining_s=snap.cooldown_remaining_s,
        item_xs=snap.item_xs,
    )
    return ResidentItemLearnOutcome(
        snapshot=updated_snap,
        frame=current_frame,
        learned_items=tuple(learned_items),
        failed_slots=tuple(failed_slots),
        popup_inspected_count=inspected_count,
    )


__all__ = [
    "RESIDENT_POPUP_BUY_ORANGE_THRESHOLD",
    "RESIDENT_SLOT_RENDERED_STD_MIN",
    "ResidentItemLearnOutcome",
    "dismiss_resident_item_popup",
    "extract_resident_slot_rgba",
    "has_rendered_resident_slot_icon",
    "is_resident_item_popup_open",
    "learn_unknown_resident_items",
    "parse_resident_popup_item_name",
]
