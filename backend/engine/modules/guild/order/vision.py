"""联盟募兵推荐城市定位、任意槽位分数 OCR、图标核验与缺货弹窗解析（`guild.order`，#369）。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.pipeline_types import GuildSlotSnapshot
from backend.engine.shared.modals import (
    close_shortage_modal_verified,
    dismiss_shortage_modal_if_present,
    read_shortage_modal_deficits,
)
from backend.engine.shared.vision_io import ocr_roi, require_ports
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import (
    green_pixel_ratio,
    has_red_numerator,
    parse_fraction,
)
from backend.vision.ports import CapturedFrame

ALLIANCE_BOTTOM_TAB_PT: tuple[float, float] = (643.0, 1610.0)
ALLIANCE_CITIES_ENTRY_PT: tuple[float, float] = (290.0, 480.0)
ALLIANCE_CITIES_CLOSE_X_PT: tuple[float, float] = (826.0, 334.0)
ALLIANCE_CITIES_TITLE_ROI: tuple[int, int, int, int] = (200, 300, 700, 420)
ALLIANCE_REC_CITY_CARD_PT: tuple[float, float] = (185.0, 550.0)
ALLIANCE_REC_BADGE_ROI: tuple[int, int, int, int] = (55, 570, 115, 630)
ALLIANCE_CITY_GRID_CELLS: tuple[tuple[tuple[float, float], tuple[int, int, int, int]], ...] = (
    ((185.0, 550.0), (55, 570, 115, 630)),
    ((447.0, 550.0), (323, 570, 383, 630)),
    ((710.0, 550.0), (591, 570, 651, 630)),
    ((185.0, 870.0), (55, 890, 115, 950)),
    ((447.0, 870.0), (323, 890, 383, 950)),
    ((710.0, 870.0), (591, 890, 651, 950)),
    ((185.0, 1190.0), (55, 1210, 115, 1270)),
    ((447.0, 1190.0), (323, 1210, 383, 1270)),
    ((710.0, 1190.0), (591, 1210, 651, 1270)),
)
GUILD_DEMAND_HEADER_ROI: tuple[int, int, int, int] = (70, 900, 830, 960)
GUILD_FRACTION_ROW_ROI: tuple[int, int, int, int] = (70, 1070, 825, 1140)
GUILD_SUBMIT_BTN_ROI: tuple[int, int, int, int] = (300, 1315, 595, 1425)
GUILD_SLOT_XS: tuple[int, int, int] = (256, 447, 634)
GUILD_ICON_CY = 1020
GUILD_SUBMIT_BTN_PT: tuple[float, float] = (447.0, 1380.0)
GUILD_TEMPLATE_CCOEFF_MIN: float = 0.45

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
DEFAULT_GUILD_DAILY_LIMIT = 5

_FRACTION_TOKEN_RE = re.compile(r"(\d[\d,，]*)\s*[/／]\s*(\d[\d,，]*)")


def resolve_guild_settings(view_or_ctx: Any) -> dict[str, Any]:
    """解析联盟募兵生效配置与安全熔断兜底上限。"""
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and getattr(proj, "guild_recruitment", None) is not None:
        gr = proj.guild_recruitment
        return {
            "enabled": bool(gr.enabled),
            "effective_daily_limit": max(1, int(gr.effective_daily_limit)),
            "require_recommended_city": bool(gr.require_recommended_city),
            "decompose_shortage_to_factory": bool(gr.decompose_shortage_to_factory),
            "shortage_action": str(gr.shortage_action),
        }
    gcfg = view_or_ctx.get_config_slice("guild")
    if not isinstance(gcfg, Mapping):
        return {
            "enabled": False,
            "effective_daily_limit": DEFAULT_GUILD_DAILY_LIMIT,
            "require_recommended_city": True,
            "decompose_shortage_to_factory": True,
            "shortage_action": "produce",
        }
    enabled = bool(gcfg.get("enabled", False)) and bool(gcfg.get("order", False))
    try:
        raw_lim = int(gcfg.get("orderDailyLimit", 0) or 0)
    except (TypeError, ValueError):
        raw_lim = 0
    eff_lim = raw_lim if raw_lim > 0 else DEFAULT_GUILD_DAILY_LIMIT
    shortage_action = str(gcfg.get("orderShortage") or "produce").strip()
    return {
        "enabled": enabled,
        "effective_daily_limit": max(1, eff_lim),
        "require_recommended_city": bool(gcfg.get("orderRecommendedOnly", True)),
        "decompose_shortage_to_factory": shortage_action != "aid",
        "shortage_action": shortage_action,
    }


def identify_verified_guild_item(
    ports: Any,
    frame_bgr: np.ndarray,
    icon_roi: tuple[int, int, int, int],
) -> str | None:
    """尽力匹配募兵槽位图标，并用中心 70% 核 `TM_CCOEFF_NORMED >= 0.45` 复核防误匹配。"""
    vision = getattr(ports, "vision", None)
    if vision is None:
        return None
    match = vision.identify_item_in_roi(
        frame_bgr, icon_roi, panel="guild", min_margin=0.06
    )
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
    if not np.isfinite(float(max_val)) or float(max_val) < GUILD_TEMPLATE_CCOEFF_MIN:
        return None
    return match.item_name


def read_guild_slots(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> list[GuildSlotSnapshot]:
    """自适应读取联盟募兵 1/2/3/4+ 任意数量槽位的 `<拥有>/<需求>`、红字缺货态与尽力图标名。"""
    ports = require_ports(ctx)
    row_lines = ocr_roi(
        ctx, frame, GUILD_FRACTION_ROW_ROI, roi_name="guild_fraction_row"
    )
    row_tokens: list[tuple[float, tuple[int, int, int, int], int, int]] = []
    rx1, ry1, rx2, ry2 = GUILD_FRACTION_ROW_ROI
    for line_idx, line in enumerate(row_lines):
        text = line.text or ""
        matches = list(_FRACTION_TOKEN_RE.finditer(text))
        if not matches:
            continue
        bbox = line.bbox
        if bbox is not None and len(matches) == 1:
            abs_x1 = max(rx1, rx1 + int(bbox[0]))
            abs_y1 = max(ry1, ry1 + int(bbox[1]))
            abs_x2 = min(rx2, rx1 + int(bbox[2]))
            abs_y2 = min(ry2, ry1 + int(bbox[3]))
            if abs_x2 <= abs_x1:
                abs_x1, abs_x2 = rx1, rx2
            if abs_y2 <= abs_y1:
                abs_y1, abs_y2 = ry1, ry2
            x_center_ref = (float(abs_x1) + float(abs_x2)) / 2.0
            row_tokens.append(
                (
                    x_center_ref,
                    (abs_x1, abs_y1, abs_x2, abs_y2),
                    int(matches[0].group(1).replace(",", "").replace("，", "")),
                    int(matches[0].group(2).replace(",", "").replace("，", "")),
                )
            )
        else:
            line_x1 = rx1 + int(bbox[0]) if bbox is not None else rx1
            line_x2 = rx1 + int(bbox[2]) if bbox is not None else rx2
            line_y1 = max(ry1, ry1 + int(bbox[1])) if bbox is not None else ry1
            line_y2 = min(ry2, ry1 + int(bbox[3])) if bbox is not None else ry2
            span_w = max(1.0, float(line_x2 - line_x1))
            seg_w = span_w / float(len(matches))
            for m_idx, m in enumerate(matches):
                seg_x1 = int(round(line_x1 + m_idx * seg_w))
                seg_x2 = int(round(line_x1 + (m_idx + 1) * seg_w))
                x_center_ref = (float(seg_x1) + float(seg_x2)) / 2.0
                row_tokens.append(
                    (
                        x_center_ref + line_idx * 0.01,
                        (max(rx1, seg_x1), line_y1, min(rx2, max(seg_x1 + 1, seg_x2)), line_y2),
                        int(m.group(1).replace(",", "").replace("，", "")),
                        int(m.group(2).replace(",", "").replace("，", "")),
                    )
                )

    if row_tokens:
        row_tokens.sort(key=lambda item: item[0])
        slots: list[GuildSlotSnapshot] = []
        for idx, (cx_ref, abs_box, owned, need) in enumerate(row_tokens):
            sx = int(round(max(70.0, min(824.0, cx_ref))))
            icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
            item_name = identify_verified_guild_item(ports, frame.frame_bgr, icon_roi)
            red = has_red_numerator(crop_ref(frame.frame_bgr, *abs_box))
            sufficient = bool(need > 0 and owned >= need and not red)
            slots.append(
                GuildSlotSnapshot(
                    slot_index=idx,
                    item_name=item_name,
                    owned=owned,
                    need=need,
                    sufficient=sufficient,
                    red_numerator=red,
                )
            )
        return slots

    fallback_slots: list[GuildSlotSnapshot] = []
    for idx, sx in enumerate(GUILD_SLOT_XS):
        icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
        item_name = identify_verified_guild_item(ports, frame.frame_bgr, icon_roi)
        frac_roi_box = (sx - 65, 1075, sx + 65, 1135)
        frac_lines = ocr_roi(ctx, frame, frac_roi_box, roi_name=f"guild_slot_{idx}")
        frac = parse_fraction("".join(line.text for line in frac_lines))
        red = has_red_numerator(crop_ref(frame.frame_bgr, *frac_roi_box))
        owned = frac[0] if frac is not None else None
        need = frac[1] if frac is not None else None
        sufficient = bool(
            owned is not None
            and need is not None
            and need > 0
            and owned >= need
            and not red
        )
        fallback_slots.append(
            GuildSlotSnapshot(
                slot_index=idx,
                item_name=item_name,
                owned=owned,
                need=need,
                sufficient=sufficient,
                red_numerator=red,
            )
        )
    return fallback_slots


def find_recommended_city(
    ctx: TaskExecutionContext | CycleContext,
    cities_frame: CapturedFrame,
) -> tuple[bool, tuple[float, float], str]:
    """扫描联盟城市列表可见 3×3 网格，定位带推荐绿标/「推荐」字样的城市卡片坐标。"""
    first_card_pt, first_badge_roi = ALLIANCE_CITY_GRID_CELLS[0]
    first_crop = crop_ref(cities_frame.frame_bgr, *first_badge_roi)
    badge_ocr = "".join(
        line.text
        for line in ocr_roi(
            ctx, cities_frame, first_badge_roi, roi_name="guild_recommended_badge"
        )
    )
    if (green_pixel_ratio(first_crop) > 0.10) or ("推荐" in badge_ocr):
        return True, first_card_pt, badge_ocr

    for card_pt, badge_roi in ALLIANCE_CITY_GRID_CELLS[1:]:
        cell_crop = crop_ref(cities_frame.frame_bgr, *badge_roi)
        if green_pixel_ratio(cell_crop) > 0.10:
            return True, card_pt, badge_ocr

    return False, first_card_pt, badge_ocr


def parse_and_close_shortage_modal(
    ctx: TaskExecutionContext | CycleContext,
    modal_frame: CapturedFrame,
    *,
    close_label: str,
) -> tuple[dict[str, int], list[str], bool]:
    """解析「所需产品不足」弹窗全部缺口官方物品名并安全关闭弹窗。"""
    deficits, invalid_entries = read_shortage_modal_deficits(
        ctx,
        modal_frame,
        roi_name="guild_shortage_list",
        save_crop_tag="guild_shortage",
    )
    closed = close_shortage_modal_verified(ctx, modal_frame, label=close_label)
    if not closed:
        closed = dismiss_shortage_modal_if_present(ctx, modal_frame, label=close_label)
    return deficits, invalid_entries, closed


def slots_signature(
    slots: list[GuildSlotSnapshot],
) -> tuple[tuple[str | None, int | None, int | None], ...]:
    return tuple((s.item_name, s.owned, s.need) for s in slots)


__all__ = [
    "ALLIANCE_BOTTOM_TAB_PT",
    "ALLIANCE_CITIES_CLOSE_X_PT",
    "ALLIANCE_CITIES_ENTRY_PT",
    "ALLIANCE_CITIES_TITLE_ROI",
    "ALLIANCE_CITY_GRID_CELLS",
    "ALLIANCE_REC_BADGE_ROI",
    "ALLIANCE_REC_CITY_CARD_PT",
    "DEFAULT_GUILD_DAILY_LIMIT",
    "FACT_FACTORY_SNAPSHOT",
    "GUILD_DEMAND_HEADER_ROI",
    "GUILD_FRACTION_ROW_ROI",
    "GUILD_ICON_CY",
    "GUILD_SLOT_XS",
    "GUILD_SUBMIT_BTN_PT",
    "GUILD_SUBMIT_BTN_ROI",
    "GUILD_TEMPLATE_CCOEFF_MIN",
    "find_recommended_city",
    "identify_verified_guild_item",
    "parse_and_close_shortage_modal",
    "read_guild_slots",
    "resolve_guild_settings",
    "slots_signature",
]
