"""跨玩法域共享的通用弹窗识别、缺口解析、验真关闭与恭喜领奖消解原语（ADR-0022 / ADR-0031 / ADR-0039）。"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import hashlib
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.engine.shared.vision_io import (
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame, OcrLine

# 「所需产品不足」缺口清单完整裁图区（严格位于底部黄色购买按钮 y1=1215 上方，用于留证）
SHORTAGE_LIST_ROI: tuple[int, int, int, int] = (80, 460, 820, 1180)
# 「所需产品不足」纯文本 OCR 列（剔除左侧物品图标 x=80..210 与右侧「获取」按钮 x=620..820）
SHORTAGE_TEXT_ROI: tuple[int, int, int, int] = (210, 460, 620, 1180)

# 「恭喜获得」领奖全屏遮罩判定与安全空白关闭位（规避 factory_auto_produce_vip y=1515..1620）
CONGRATS_TITLE_ROI: tuple[int, int, int, int] = (200, 220, 700, 420)
CONGRATS_HINT_ROI: tuple[int, int, int, int] = (260, 1470, 640, 1580)
CONGRATS_DISMISS_PT: tuple[float, float] = (447.0, 1000.0)

_UNKNOWN_ITEM_ARTIFACT_DIR: Path = Path("data/runtime-artifacts/unknown-items")

_SHORTAGE_INLINE_RE = re.compile(r"^([^\d:：]+?)\s*还需\s*[:：]?\s*(\d+)\s*$")
_SHORTAGE_HEADER_RE = re.compile(r"^([^\d:：]+?)\s*还需\s*[:：]?\s*$")
_SHORTAGE_INT_RE = re.compile(r"^[^\w\u4e00-\u9fff]*(\d+)[^\w\u4e00-\u9fff]*$")
_SHORTAGE_NOISE_TOKENS: frozenset[str] = frozenset({"所需产品不足", "获取", "购买"})

SHORTAGE_TRAD_TO_SIMP = str.maketrans(
    {
        "箏": "筝",
        "風": "风",
        "紙": "纸",
        "魚": "鱼",
        "網": "网",
        "濾": "滤",
        "繩": "绳",
        "熱": "热",
        "綿": "棉",
        "膠": "胶",
        "湯": "汤",
        "餅": "饼",
        "醬": "酱",
        "鮮": "鲜",
        "薩": "萨",
        "褲": "裤",
        "連": "连",
        "線": "线",
        "機": "机",
        "鐵": "铁",
        "銅": "铜",
        "銀": "银",
        "鋁": "铝",
        "鈦": "钛",
        "鍋": "锅",
        "燈": "灯",
        "櫃": "柜",
        "鹽": "盐",
        "麵": "面",
        "藥": "药",
        "鈣": "钙",
        "電": "电",
        "磚": "砖",
        "彈": "弹",
        "槍": "枪",
        "護": "护",
        "滅": "灭",
        "麥": "麦",
        "種": "种",
    }
)
_SHORTAGE_TRAD_TO_SIMP = SHORTAGE_TRAD_TO_SIMP


def parse_shortage_modal_deficits(
    lines: Sequence[OcrLine],
    *,
    valid_items: Collection[str] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """解析「所需产品不足」弹窗内所有 `<物品名>还需: <净缺口>` 并严格校验官方词典。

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
        clean_name = re.sub(r"[\s:：]+", "", raw_name).translate(_SHORTAGE_TRAD_TO_SIMP)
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
            if pending_y is None or abs(y_pos - pending_y) <= 160:
                _commit(
                    pending_name,
                    int(m_int.group(1)),
                    f"{pending_name}还需:{m_int.group(1)}",
                )
                pending_name = None
                pending_y = None
                continue
        if "还需" in txt:
            invalid_entries.append(txt)

    if pending_name is not None:
        invalid_entries.append(f"{pending_name}还需:<缺失数字>")

    return deficits, invalid_entries


def read_shortage_modal_deficits(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    roi_name: str,
    save_crop_tag: str | None = None,
    valid_items: Collection[str] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """对「所需产品不足」弹窗纯文本列执行 OCR 并按词典解析净缺口（异常自动留存完整裁图）。"""
    lines = ocr_roi(ctx, frame, SHORTAGE_TEXT_ROI, roi_name=roi_name)
    deficits, invalid_rows = parse_shortage_modal_deficits(lines, valid_items=valid_items)
    if not deficits and not lines:
        fallback_lines = ocr_roi(ctx, frame, SHORTAGE_LIST_ROI, roi_name=f"{roi_name}_full")
        if fallback_lines:
            deficits, invalid_rows = parse_shortage_modal_deficits(
                fallback_lines, valid_items=valid_items
            )
    if invalid_rows and save_crop_tag:
        save_unknown_item_crop_best_effort(
            frame.frame_bgr,
            SHORTAGE_LIST_ROI,
            tag=save_crop_tag,
        )
    return deficits, invalid_rows


def save_unknown_item_crop_best_effort(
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


def detect_shortage_modal_on_vision(
    vision: Any,
    frame_ref: np.ndarray,
    *,
    frame_id: str | None = None,
) -> tuple[bool, str]:
    """通过共享弹窗原语查询底层视觉管线是否命中「所需产品不足」缺货弹窗。"""
    return vision.detect_shortage_modal(frame_ref, frame_id=frame_id)


def is_shortage_modal_open(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> bool:
    """判定当前帧是否已打开「所需产品不足」弹窗。"""
    ports = require_ports(ctx)
    try:
        triggered, _ = detect_shortage_modal_on_vision(
            ports.vision, frame.frame_bgr, frame_id=frame.frame_id
        )
        return bool(triggered)
    except RuntimeError:
        return False


def close_shortage_modal_verified(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "task:shortage_modal_close",
    settle_s: float | None = None,
) -> bool:
    """基于实时帧签发 `VerifiedAnchorProof` 后安全点击右上角 `shortage_modal_close_x` 关闭弹窗。"""
    eff_settle = post_click_settle_s(ctx) if settle_s is None else max(0.0, float(settle_s))
    return click_verified_modal_control(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
        settle_s=eff_settle,
    )


def dismiss_shortage_modal_if_present(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "stage_shortage_modal_close",
    settle_s: float | None = None,
) -> bool:
    """实时防误触熔断：若检测到「所需产品不足」标题，立即签发锚点证明点击右上角安全 ✕ 关闭。"""
    if not is_shortage_modal_open(ctx, frame):
        return False
    return close_shortage_modal_verified(ctx, frame, label=label, settle_s=settle_s)


def is_congrats_modal(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    title_roi_name: str = "congrats_title",
    hint_roi_name: str = "congrats_hint",
) -> bool:
    """检测「恭喜获得」全屏领奖遮罩（标题或底部「点击空白区域关闭」命中即成立）。"""
    title_lines = ocr_roi(ctx, frame, CONGRATS_TITLE_ROI, roi_name=title_roi_name)
    title_text = "".join(line.text.strip() for line in title_lines)
    if "恭喜" in title_text or "获得" in title_text:
        return True
    hint_lines = ocr_roi(ctx, frame, CONGRATS_HINT_ROI, roi_name=hint_roi_name)
    hint_text = "".join(line.text.strip() for line in hint_lines)
    return "空白区域关闭" in hint_text or "点击空白" in hint_text


def dismiss_congrats_modal_if_present(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    return_anchor_name: str,
    label_prefix: str = "task:dismiss_congrats",
    title_roi_name: str = "congrats_title",
    hint_roi_name: str = "congrats_hint",
) -> tuple[bool, CapturedFrame]:
    """若处于「恭喜获得」全屏遮罩，则经安全空白位 `(447, 1000)` 幂等关闭并返回最新画面帧。"""
    wait_s = post_click_settle_s(ctx)
    cur = frame
    dismissed = False
    for attempt in range(2):
        raise_if_interrupted(ctx)
        congrats_hit = is_congrats_modal(
            ctx, cur, title_roi_name=title_roi_name, hint_roi_name=hint_roi_name
        )
        if not congrats_hit:
            if (
                attempt == 0
                and not is_clean_hud_frame(ctx, cur)
                and not match_ui_anchor(ctx, cur, return_anchor_name)
            ):
                congrats_hit = True
            else:
                break
        safe_click(
            ctx,
            CONGRATS_DISMISS_PT[0],
            CONGRATS_DISMISS_PT[1],
            label=f"{label_prefix}_{attempt}" if attempt > 0 else label_prefix,
            safe_radius_px=8.0,
            settle_s=wait_s,
        )
        dismissed = True
        cur = capture_frame(ctx)
        if match_ui_anchor(ctx, cur, return_anchor_name) or is_clean_hud_frame(ctx, cur):
            break
    return dismissed, cur


__all__ = [
    "CONGRATS_DISMISS_PT",
    "CONGRATS_HINT_ROI",
    "CONGRATS_TITLE_ROI",
    "SHORTAGE_LIST_ROI",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "SHORTAGE_TEXT_ROI",
    "SHORTAGE_TRAD_TO_SIMP",
    "close_shortage_modal_verified",
    "detect_shortage_modal_on_vision",
    "dismiss_congrats_modal_if_present",
    "dismiss_shortage_modal_if_present",
    "is_congrats_modal",
    "is_shortage_modal_open",
    "parse_shortage_modal_deficits",
    "read_shortage_modal_deficits",
    "save_unknown_item_crop_best_effort",
]
