"""贸易港口视觉原语、ROI 坐标、泊位四态分类与「所需产品不足」解析纯领域模块（ADR-0022）。"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island._supply_helpers import parse_duration_seconds
from backend.engine.modules.island._vision_helpers import (
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import green_pixel_ratio, parse_fraction
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# 贸易港口专属 ROI 与安全点击坐标（基准 894×1674，100% 规避 10 类付费硬黑名单）
# ---------------------------------------------------------------------------

TRADE_PORT_SHORTCUT_PT: tuple[float, float] = (65.0, 1010.0)
TRADE_PORT_GO_BADGE_ROI: tuple[int, int, int, int] = (75, 955, 120, 1005)
TRADE_PORT_GO_BADGE_GREEN_THRESHOLD: float = 0.08
TRADE_CLOSE_X_PT: tuple[float, float] = (830.0, 255.0)
TRADE_PORT_TITLE_ROI: tuple[int, int, int, int] = (220, 195, 680, 290)

# 「恭喜获得」领奖全屏遮罩判定与安全空白关闭位（规避 factory_auto_produce_vip y=1515..1620）
TRADE_CONGRATS_TITLE_ROI: tuple[int, int, int, int] = (200, 220, 700, 420)
TRADE_CONGRATS_HINT_ROI: tuple[int, int, int, int] = (260, 1470, 640, 1580)
TRADE_CONGRATS_DISMISS_PT: tuple[float, float] = (447.0, 1000.0)

# 「所需产品不足」缺口清单解析区（严格位于底部黄色购买按钮 y1=1215 上方）
TRADE_SHORTAGE_LIST_ROI: tuple[int, int, int, int] = (80, 460, 820, 1180)

# 高优预留回退单箱详情卡安全坐标（装货按钮取上半区 y=1185，与 shortage_modal_buy_diamond 留 30px 净空）
TRADE_CRATE_LOAD_BTN_PT: tuple[float, float] = (454.0, 1185.0)
TRADE_CRATE_CARD_DISMISS_PT: tuple[float, float] = (447.0, 350.0)
TRADE_CRATE_DETAIL_ROI: tuple[int, int, int, int] = (290, 510, 740, 690)
TRADE_CRATE_XS: tuple[int, int, int, int] = (240, 378, 515, 653)

# 3 个泊位整行 OCR 区域（覆盖居中「返回时间：HH:MM:SS」、右下按钮及锁态文案）
TRADE_BERTH_BAND_ROIS: dict[int, tuple[int, int, int, int]] = {
    1: (80, 300, 820, 715),
    2: (80, 720, 820, 1130),
    3: (80, 1135, 820, 1545),
}

# (berth_idx, icon_cy, click_y, num_y1, num_y2, action_pt, btn_roi)
# 1/2/3 号泊位按钮统一点击左半安全区 x=640：
# - 泊位 1 x=640 避开 trial_sweep_diamond_btn (x1=675)
# - 泊位 2 x=640 避开 material_selectable_pack_use (x1=650) 与 right_shop_and_packs_col (x1=755)
# - 泊位 3 click_y=1200 避开 shortage_modal_buy_diamond (y1=1215)，x=640 避开 resource_storage_fill_all (x1=655)
TRADE_BERTH_SPECS: tuple[
    tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]], ...
] = (
    (1, 412, 412.0, 455, 492, (640.0, 634.0), (590, 598, 810, 670)),
    (2, 823, 823.0, 866, 903, (640.0, 1045.0), (590, 1009, 810, 1081)),
    (3, 1234, 1200.0, 1277, 1314, (640.0, 1456.0), (590, 1420, 810, 1492)),
)

_CRATE_CHECKED_TEMPLATE_PATH: Path = (
    Path(__file__).resolve().parents[3]
    / "assets"
    / "vision"
    / "ui_anchors"
    / "trade_crate_checked.png"
)
_UNKNOWN_ITEM_ARTIFACT_DIR: Path = Path("data/runtime-artifacts/unknown-items")

_SHORTAGE_INLINE_RE = re.compile(r"^([^\d:：]+?)\s*还需\s*[:：]?\s*(\d+)\s*$")
_SHORTAGE_HEADER_RE = re.compile(r"^([^\d:：]+?)\s*还需\s*[:：]?\s*$")
_SHORTAGE_INT_RE = re.compile(r"^(\d+)$")
_SHORTAGE_NOISE_TOKENS: frozenset[str] = frozenset({"所需产品不足", "获取", "购买"})


# ---------------------------------------------------------------------------
# 标准化大绿勾双判、主界面 GO! 绿勾检测与缺口弹窗 179 词典解析
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_crate_checked_template() -> tuple[np.ndarray, np.ndarray] | None:
    """加载去底 RGBA 大绿勾前景模板，返回 `(tmpl_bgr, alpha_mask)`。"""
    if not _CRATE_CHECKED_TEMPLATE_PATH.exists():
        return None
    raw = cv2.imread(str(_CRATE_CHECKED_TEMPLATE_PATH), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
        return None
    bgr = np.ascontiguousarray(raw[:, :, :3])
    alpha = np.ascontiguousarray(raw[:, :, 3])
    if int((alpha > 0).sum()) < 50:
        return None
    return bgr, alpha


def _bright_checkmark_green_mask(bgr: np.ndarray) -> np.ndarray:
    """提取已装船大绿勾专属亮绿高饱和 HSV 掩码（H∈[35,85], S≥110, V≥130）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([35, 110, 130]), np.array([85, 255, 255]))


def is_trade_crate_checked(icon_roi_bgr: np.ndarray) -> bool:
    """标准化大绿勾前景模板 + 亮绿高饱和核心双判货箱是否已装船（杜绝绿色物品图标误判）。"""
    if icon_roi_bgr is None or icon_roi_bgr.size == 0 or icon_roi_bgr.ndim != 3:
        return False
    loaded_tpl = _load_crate_checked_template()
    if loaded_tpl is None:
        return False
    tmpl_bgr, tmpl_alpha = loaded_tpl
    th, tw = tmpl_alpha.shape[:2]
    rh, rw = icon_roi_bgr.shape[:2]
    if rh < th or rw < tw:
        return False
    res = cv2.matchTemplate(icon_roi_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tmpl_alpha)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if not math.isfinite(float(max_val)) or float(max_val) < 0.60:
        return False
    bx, by = int(max_loc[0]), int(max_loc[1])
    sub = icon_roi_bgr[by : by + th, bx : bx + tw]
    sub_green = _bright_checkmark_green_mask(sub)
    fg = tmpl_alpha > 0
    bg = ~fg
    fg_green_ratio = float((sub_green[fg] > 0).mean())
    bg_green_ratio = float((sub_green[bg] > 0).mean()) if bool(bg.any()) else 0.0
    return fg_green_ratio >= 0.70 and bg_green_ratio <= 0.60


def count_checked_crates(frame_bgr: np.ndarray, icon_cy: int) -> set[int]:
    """统计指定泊位当前命中大绿勾双判的已装船货箱槽位索引集合（0..3）。"""
    checked: set[int] = set()
    for c_idx, cx in enumerate(TRADE_CRATE_XS):
        roi = crop_ref(frame_bgr, cx - 42, icon_cy - 42, cx + 42, icon_cy + 42)
        if is_trade_crate_checked(roi):
            checked.add(c_idx)
    return checked


def has_trade_port_go_badge(hud_frame_bgr: np.ndarray) -> bool:
    """零点击检测干净 HUD 左侧 `GO!` 贸易港口快捷图标右上角亮绿勾角标。"""
    if hud_frame_bgr is None or hud_frame_bgr.size == 0:
        return False
    roi = crop_ref(hud_frame_bgr, *TRADE_PORT_GO_BADGE_ROI)
    return green_pixel_ratio(roi) >= TRADE_PORT_GO_BADGE_GREEN_THRESHOLD


def parse_shortage_modal_deficits(
    lines: Sequence[OcrLine],
    *,
    valid_items: Collection[str] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """解析「所需产品不足」弹窗内所有 `<物品名>还需: <净缺口>` 并严格校验 179 项官方词典。

    兼容实机同行（`面包还需: 2`）与换行（`面包还需:` + 下一行 `2`）两种版式；
    非法/非官方物品名绝不写入账本，仅汇总至 `invalid_entries` 供脱敏留证。
    """
    catalog = valid_items if valid_items is not None else DEFAULT_RECIPE_CATALOG.keys()
    ordered = sorted(
        (
            (
                int(line.bbox[1]) if line.bbox is not None else idx * 100,
                int(line.bbox[0]) if line.bbox is not None else 0,
                idx,
                line.text.strip(),
            )
            for idx, line in enumerate(lines)
            if line.text and line.text.strip()
        ),
        key=lambda row: (row[0], row[1], row[2]),
    )

    deficits: dict[str, int] = {}
    invalid_entries: list[str] = []
    pending_name: str | None = None
    pending_y: int | None = None

    def _commit(raw_name: str, qty: int, raw_text: str) -> None:
        clean_name = re.sub(r"[\s:：]+", "", raw_name)
        if clean_name in catalog and qty > 0:
            deficits[clean_name] = deficits.get(clean_name, 0) + qty
        else:
            invalid_entries.append(raw_text)

    for y_pos, _x_pos, _idx, txt in ordered:
        if txt in _SHORTAGE_NOISE_TOKENS or "💎" in txt or "购买" in txt:
            continue
        m_inline = _SHORTAGE_INLINE_RE.match(txt)
        if m_inline:
            if pending_name is not None:
                invalid_entries.append(f"{pending_name}还需:<缺失数字>")
                pending_name = None
                pending_y = None
            _commit(m_inline.group(1), int(m_inline.group(2)), txt)
            continue

        m_header = _SHORTAGE_HEADER_RE.match(txt)
        if m_header:
            if pending_name is not None:
                invalid_entries.append(f"{pending_name}还需:<缺失数字>")
            pending_name = m_header.group(1)
            pending_y = y_pos
            continue

        m_int = _SHORTAGE_INT_RE.match(txt)
        if m_int and pending_name is not None:
            # 同一条目内名称与下方红字数量垂直间距约 50~90px，放宽至 160px 防轻微缩放漂移
            if pending_y is None or abs(y_pos - pending_y) <= 160:
                _commit(pending_name, int(m_int.group(1)), f"{pending_name}还需:{m_int.group(1)}")
                pending_name = None
                pending_y = None
                continue
        if "还需" in txt:
            invalid_entries.append(txt)

    if pending_name is not None:
        invalid_entries.append(f"{pending_name}还需:<缺失数字>")

    return deficits, invalid_entries


def _save_unknown_item_crop_best_effort(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    *,
    tag: str,
) -> None:
    """对未知/异常缺口行或详情卡局部裁图做去重脱敏留存（不含聊天栏/ID，失败静默忽略）。"""
    try:
        crop = crop_ref(frame_bgr, *roi)
        if crop is None or crop.size == 0:
            return
        digest = hashlib.sha256(crop.tobytes()).hexdigest()[:12]
        _UNKNOWN_ITEM_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = _UNKNOWN_ITEM_ARTIFACT_DIR / f"{tag}_{digest}.png"
        if not out_path.exists():
            cv2.imwrite(str(out_path), crop)
    except Exception:
        return


def _ship_depart_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.ship_depart_settle_s))
    return max(0.0, float(getattr(ctx, "ship_depart_settle_s", 0.0)))


def _load_all_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    """点击「全部交货」后的落稳等待（实机 >=1.2s 越过 EXP/金币飞字；离线测试随 settle_s 置 0）。"""
    wait_s = _settle_s(ctx)
    if wait_s <= 0.0:
        return 0.0
    return max(wait_s, 1.2)


def _is_shortage_modal_open(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    ports = require_ports(ctx)
    try:
        triggered, _ = ports.vision.detect_shortage_modal(
            frame.frame_bgr, frame_id=frame.frame_id
        )
        return bool(triggered)
    except RuntimeError:
        return False


def _close_shortage_modal_verified(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "task:trade:shortage_modal_close",
) -> bool:
    return click_verified_modal_control(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
        settle_s=_settle_s(ctx),
    )


def _dismiss_shortage_modal(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "task:trade:shortage_modal_close",
) -> bool:
    return dismiss_shortage_modal_if_present(ctx, frame, label=label)


def _is_congrats_modal(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> bool:
    """检测「恭喜获得」全屏领奖遮罩（标题或底部「点击空白区域关闭」命中即成立）。"""
    title_lines = ocr_roi(ctx, frame, TRADE_CONGRATS_TITLE_ROI, roi_name="trade_congrats_title")
    title_text = "".join(line.text.strip() for line in title_lines)
    if "恭喜" in title_text or "获得" in title_text:
        return True
    hint_lines = ocr_roi(ctx, frame, TRADE_CONGRATS_HINT_ROI, roi_name="trade_congrats_hint")
    hint_text = "".join(line.text.strip() for line in hint_lines)
    return "空白区域关闭" in hint_text or "点击空白" in hint_text


def _dismiss_congrats_modal_if_present(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label_prefix: str = "task:trade:dismiss_congrats",
) -> tuple[bool, CapturedFrame]:
    """若处于「恭喜获得」全屏遮罩，则经安全空白位 `(447, 1000)` 幂等关闭并返回最新港口帧。"""
    wait_s = _settle_s(ctx)
    cur = frame
    dismissed = False
    for attempt in range(2):
        raise_if_interrupted(ctx)
        # 既检查「恭喜获得」显式文案，也检查收货后遮罩导致港口关闭 X 临时被盖住（且非干净主界面）
        congrats_hit = _is_congrats_modal(ctx, cur)
        if not congrats_hit:
            if attempt == 0 and not _is_clean_hud(ctx, cur) and not _match_anchor(ctx, cur, "trade_close_x"):
                congrats_hit = True
            else:
                break
        safe_click(
            ctx,
            TRADE_CONGRATS_DISMISS_PT[0],
            TRADE_CONGRATS_DISMISS_PT[1],
            label=f"{label_prefix}_{attempt}" if attempt > 0 else label_prefix,
            safe_radius_px=8.0,
            settle_s=wait_s,
        )
        dismissed = True
        cur = capture_frame(ctx)
        if _match_anchor(ctx, cur, "trade_close_x") or _is_clean_hud(ctx, cur):
            break
    return dismissed, cur


def _is_trade_enabled(view_or_ctx: Any) -> bool:
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and getattr(proj, "trade", None) is not None:
        return bool(proj.trade.enabled)
    raw_island = view_or_ctx.get_config_slice("island")
    if isinstance(raw_island, Mapping):
        if "cargo" in raw_island:
            return bool(raw_island.get("cargo"))
        trade_sub = raw_island.get("trade")
        if isinstance(trade_sub, Mapping) and "enabled" in trade_sub:
            return bool(trade_sub.get("enabled"))
    return False


def _resolve_daily_load_limit(ctx: TaskExecutionContext | CycleContext) -> int:
    proj = getattr(ctx, "projection", None)
    if proj is not None and getattr(proj, "trade", None) is not None:
        return max(0, int(proj.trade.daily_load_limit))
    raw_island = ctx.get_config_slice("island")
    if isinstance(raw_island, Mapping):
        val = raw_island.get("cargoDailyLoadLimit", 0)
        try:
            return max(0, int(val or 0))
        except (TypeError, ValueError):
            return 0
    return 0


def _parse_trade_crate_card(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> tuple[str, int | None, int | None]:
    lines = ocr_roi(ctx, frame, TRADE_CRATE_DETAIL_ROI, roi_name="trade_crate_detail")
    item_name = ""
    owned: int | None = None
    need: int | None = None
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        frac = parse_fraction(txt)
        if frac is not None:
            owned, need = frac
        elif not item_name and "需要" not in txt:
            item_name = txt
    return item_name, owned, need


def _parse_berth_idx(task_id: str) -> int:
    try:
        idx = int(str(task_id).rsplit("_", 1)[-1])
    except ValueError as exc:
        raise ValueError(f"非法贸易泊位 task_id: {task_id!r}") from exc
    if idx not in (1, 2, 3):
        raise ValueError(f"非法贸易泊位编号: {idx!r}")
    return idx


def _classify_berth_state(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    spec: tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]],
    *,
    cached_btn_text: str = "",
) -> tuple[str, str, int]:
    """对单个泊位执行整行 + 右下按钮 OCR 综合四态识别，返回 `(state, combined_text, remaining_secs)`。

    state ∈ {"returning", "claim", "docked", "locked", "unknown"}。
    """
    berth_idx, _icon_cy, _click_y, _ny1, _ny2, _action_pt, btn_roi = spec
    if cached_btn_text:
        btn_text = cached_btn_text
    else:
        btn_lines = ocr_roi(ctx, frame, btn_roi, roi_name=f"trade_berth_{berth_idx}_btn")
        btn_text = "".join(line.text.strip() for line in btn_lines if line.text.strip())

    band_roi = TRADE_BERTH_BAND_ROIS[berth_idx]
    band_lines = ocr_roi(ctx, frame, band_roi, roi_name=f"trade_berth_{berth_idx}_band")
    band_text = " ".join(line.text.strip() for line in band_lines if line.text.strip())
    combined = f"{btn_text} {band_text}".strip()

    if "收货" in btn_text or ("收货" in band_text and "全部交货" not in btn_text):
        return "claim", combined, 0
    if "全部交货" in btn_text or "交货" in btn_text or "全部交货" in band_text:
        urgency = parse_duration_seconds(combined)
        return "docked", combined, urgency
    if "返回" in combined or (":" in combined and "解锁" not in combined):
        rem_secs = parse_duration_seconds(combined)
        return "returning", combined, rem_secs
    if any(kw in combined for kw in ("解锁", "开启", "未解锁")):
        return "locked", combined, 0
    return "unknown", combined, 0
