"""基地上游产供与校准模块（Ticket #50）领域专属解析与黑板库存同步辅助。

共享视觉捕获、安全点击与模态关闭原语统一收敛于 `_vision_helpers.py`，本模块仅保留基地上游
专属辅助并原样重导出共享符号以保持调用方 100% 向后兼容。
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import re
from typing import Mapping

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.recipe_dag import (
    FACTORY_OFFICIAL_TO_SHORT,
    normalize_factory_to_official,
)
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    SAFE_MODAL_DISMISS_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
    sleep_preemptible,
)
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import OcrLine

# 基地左侧快捷栏装备厂坐标（用于阶段 1 单次视口复位，零重叠 9 类付费硬黑名单）
EQUIP_SHORTCUT_PT: tuple[float, float] = (65.0, 895.0)
FACTORY_TITLE_ROI: tuple[int, int, int, int] = (200, 710, 700, 795)
FARM_WAVE_STATE_KEY = "island.farm:_wave_state"

_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"
_FARM_CAMERA_PAN_DONE_KEY = "_island_farm_camera_pan_done"
_EQUIP_REWARD_SAFE_DISMISS_PT: tuple[float, float] = (447.0, 320.0)


def live_now_ms(ctx: CycleContext) -> int:
    """读取实时推进的平台时钟毫秒时间戳（避免被中间快照检查点的 `now_ms_override` 冻结）。"""
    if ctx.ports is not None:
        return int(ctx.ports.clock.now_ms())
    return ctx.now_ms()


def format_shanghai_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def pause_instant_craft(ctx: CycleContext) -> None:
    ports = require_ports(ctx)
    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.pause_instant_craft()
    else:
        raise_if_interrupted(ctx)


def reset_stage1_equip_camera(
    ctx: TaskExecutionContext | CycleContext,
    *,
    click_fn: Callable[..., None],
    base_settle: float,
    dismiss_pt: tuple[float, float] = _EQUIP_REWARD_SAFE_DISMISS_PT,
) -> None:
    """点击左侧装备厂快捷栏完成镜头复位并安全退回干净主界面。

    实机防误触：若装备厂锻造完工带绿勾角标，点快捷栏会先弹出「恭喜获得」覆盖装备厂面板；
    严禁在干净主界面盲点 `RED_BACK_PT (75, 1565)`（主界面该位置为「闯关」按钮）。
    离线 `_frames` 夹具保持原始 2 次点击序列（不额外消费帧）。
    """
    is_live_settle = base_settle > 0.0
    click_fn(
        ctx,
        EQUIP_SHORTCUT_PT[0],
        EQUIP_SHORTCUT_PT[1],
        label="stage1:equip_camera_reset",
        settle_s=max(1.2, base_settle) if is_live_settle else base_settle,
    )
    ports = getattr(ctx, "ports", None)
    if (
        is_live_settle
        and ports is not None
        and not hasattr(ports.window, "_frames")
    ):
        closed_once = False
        retried_focus_click = False
        for _step_idx in range(10):
            check_frame = capture_frame(ctx)  # type: ignore[arg-type]
            try:
                hud = ports.vision.check_clean_hud(check_frame.frame_bgr)
            except RuntimeError:
                hud = None
            if hud is not None and hud.is_clean_hud:
                if not closed_once and not retried_focus_click:
                    # 首次点击被未聚焦窗口吞掉，或带绿勾收装备点完奖励暗区回到主城：补点一次装备厂快捷栏完成归位
                    retried_focus_click = True
                    click_fn(
                        ctx,
                        EQUIP_SHORTCUT_PT[0],
                        EQUIP_SHORTCUT_PT[1],
                        label="stage1:equip_camera_reset_retry",
                        settle_s=max(1.2, base_settle),
                    )
                    continue
                break
            if hud is not None and hud.has_red_back_button:
                click_fn(
                    ctx,
                    RED_BACK_PT[0],
                    RED_BACK_PT[1],
                    label=(
                        "stage1:equip_reset_back_retry"
                        if closed_once
                        else "stage1:equip_reset_back"
                    ),
                    settle_s=max(0.5, base_settle),
                )
                closed_once = True
            else:
                click_fn(
                    ctx,
                    dismiss_pt[0],
                    dismiss_pt[1],
                    label="stage1:equip_reset_dismiss_reward",
                    settle_s=max(0.8, base_settle),
                )
    else:
        click_fn(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="stage1:equip_reset_back",
            settle_s=max(0.5, base_settle) if is_live_settle else base_settle,
        )
    ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)
    ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, False)


def ensure_stage1_camera_reset(ctx: CycleContext) -> None:
    """在阶段 1 首次访问基地地面设施前，通过左侧快捷栏装备厂执行单次视口复位（同轮幂等）。"""
    if ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY):
        return
    safe_click(ctx, EQUIP_SHORTCUT_PT[0], EQUIP_SHORTCUT_PT[1], label="stage1:equip_camera_reset")
    safe_click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage1:equip_reset_back")
    ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)
    ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, False)


def extract_free_working_stock(ctx: TaskExecutionContext | CycleContext) -> dict[str, int]:
    """从 `SharedResourceLedger` 提取可供补采、补种与排产支配的自由库存（严格保护高优库存预留）。"""
    ledger = getattr(ctx, "ledger", None)
    if ledger is None:
        return {}
    plan = getattr(ledger, "gap_plan", None)
    reserved_map = plan.total_reserved if plan is not None else {}
    stock_map = getattr(ledger, "stock", {}) or {}
    all_keys = set(stock_map.keys()) | set(reserved_map.keys())
    out: dict[str, int] = {}
    for key in all_keys:
        clean_k = str(key)
        reserved = max(0, int(reserved_map.get(clean_k, 0)))
        out[clean_k] = max(0, int(stock_map.get(clean_k, 0)) - reserved)
    return out


def sync_working_stock_to_context(
    ctx: TaskExecutionContext | CycleContext,
    free_stock: Mapping[str, int],
) -> None:
    """将更新后的自由库存合并预留额度回写至 `SharedResourceLedger`（维持 `stock = free + reserved` 不变量）。"""
    ledger = getattr(ctx, "ledger", None)
    if ledger is None:
        return
    plan = getattr(ledger, "gap_plan", None)
    reserved_map = plan.total_reserved if plan is not None else {}
    all_keys = set(free_stock.keys()) | set(reserved_map.keys())
    merged_stock = dict(getattr(ledger, "stock", {}) or {})
    for key in all_keys:
        clean_k = str(key)
        free_qty = max(0, int(free_stock.get(clean_k, 0)))
        reserved_qty = max(0, int(reserved_map.get(clean_k, 0)))
        merged_stock[clean_k] = free_qty + reserved_qty
    ledger.set_inventory_snapshot(stock=merged_stock)


def parse_duration_seconds_optional(text: str) -> int | None:
    """解析中文或冒号格式时长文本为秒数；未命中任何合法时长片段时返回 None（区分 `00:00` -> `0` 与不可读 -> `None`）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None

    colon_match = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", cleaned)
    if colon_match:
        g1 = int(colon_match.group(1))
        g2 = int(colon_match.group(2))
        g3 = colon_match.group(3)
        if g3 is not None:
            return g1 * 3600 + g2 * 60 + int(g3)
        return g1 * 60 + g2

    total = 0
    matched_any = False
    for hr_m in re.finditer(r"(\d+)\s*(?:小时|时|h)", cleaned, flags=re.IGNORECASE):
        total += int(hr_m.group(1)) * 3600
        matched_any = True
    for min_m in re.finditer(r"(\d+)\s*(?:分钟|分|m(?!s))", cleaned, flags=re.IGNORECASE):
        total += int(min_m.group(1)) * 60
        matched_any = True
    for sec_m in re.finditer(r"(\d+)\s*(?:秒钟|秒|s)", cleaned, flags=re.IGNORECASE):
        total += int(sec_m.group(1))
        matched_any = True
    return total if matched_any else None


def parse_duration_seconds(text: str) -> int:
    """解析中文或冒号格式时长文本为秒数（如 `12分钟` -> 720, `1小时30分` -> 5400, `00:00:04` -> 4）。"""
    parsed = parse_duration_seconds_optional(text)
    return parsed if parsed is not None else 0


def parse_named_counts(lines: list[OcrLine]) -> dict[str, int]:
    """从 `物品名: 数量`、`物品名 x3` 或 `物品名 14/50` 风格 OCR 行中解析物品数量映射。"""
    result: dict[str, int] = {}
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        mul_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s*[xX×]\s*(\d+)$", txt)
        if mul_m:
            name = mul_m.group(1).strip()
            result[name] = result.get(name, 0) + int(mul_m.group(2))
            continue
        kv_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s*[:：]\s*(\d+)(?:\s*/\s*\d+)?$", txt)
        if kv_m:
            name = kv_m.group(1).strip()
            if name not in ("库存", "空地", "成熟", "需要"):
                result[name] = int(kv_m.group(2))
                continue
        sp_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s+(\d+)\s*/\s*\d+$", txt)
        if sp_m:
            name = sp_m.group(1).strip()
            if name not in ("库存", "需要"):
                result[name] = int(sp_m.group(2))
                continue
    return result


def _edit_distance_le_one(a: str, b: str) -> bool:
    """判断两字符串编辑距离是否恰好为 1（用于工厂标题 N 级单字 OCR 抖动唯一容错）。"""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for ca, cb in zip(a, b) if ca != cb) == 1
    shorter, longer = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


_FACTORY_TITLE_TRAD_TO_SIMP: dict[int, int | str | None] = str.maketrans(
    {
        "級": "级",
        "廠": "厂",
        "選": "选",
        "種": "种",
        "農": "农",
        "廚": "厨",
        "屬": "属",
        "魚": "鱼",
        "漁": "鱼",
        "產": "产",
        "裝": "装",
        "傢": "家",
        "飾": "饰",
        "藥": "药",
        "軍": "军",
    }
)
_FACTORY_TITLE_NOISE_RE = re.compile(
    r"[/\\」『「』·•・|_~`^!！?？,，.。:：;；'\"“”‘’()（）\[\]【】<>《》\-—–+]+"
)
_FACTORY_TITLE_LEVEL_RE = re.compile(
    r"(?:LV\.?\s*(\d+)|(\d+)\s*级)", flags=re.IGNORECASE
)
_TOAST_QTY_RE = re.compile(r"[xX×]\s*\d+")


def _build_unambiguous_factory_2char_prefixes() -> dict[str, str]:
    """基于 `FACTORY_OFFICIAL_TO_SHORT`（含正式名与简称）静态派生无歧义 2 字前缀映射表。

    任何对应多座生产建筑的 2 字前缀（如 `食品` 同时对应 `农作物厨房` 与 `海产厨房`）一律排除。
    """
    buckets: dict[str, set[str]] = {}
    for official, short in FACTORY_OFFICIAL_TO_SHORT.items():
        for name in (official, short):
            cleaned = str(name or "").strip()
            if len(cleaned) >= 2:
                buckets.setdefault(cleaned[:2], set()).add(official)
    return {
        prefix: next(iter(officials))
        for prefix, officials in buckets.items()
        if len(officials) == 1
    }


_UNAMBIGUOUS_FACTORY_2CHAR_PREFIXES: dict[str, str] = (
    _build_unambiguous_factory_2char_prefixes()
)
# 实机 macOS Vision OCR 高频 2 字形近误识白名单（仅在显式识别到等级后生效，避免开放 2 字通配编辑距离误判）
_FACTORY_TITLE_2CHAR_OCR_ALIASES: dict[str, str] = {
    "选神": "选种厂",
    "选钟": "选种厂",
}


def _clean_factory_title_noise(text: str) -> str:
    """清洗工厂标题与尾词中常见的 OCR 噪声标点符号（保留空格以便按词切分）。"""
    return _FACTORY_TITLE_NOISE_RE.sub("", text).strip()


def _match_factory_title_token(clean_tok: str) -> str | None:
    """按精确正式/简称 -> 无歧义 2 字前缀精确命中 -> 2 字实机形近白名单 -> 3+ 字编辑距离 <= 1 唯一容错顺序匹配。"""
    if len(clean_tok) < 2:
        return None
    tok_official = normalize_factory_to_official(clean_tok)
    if tok_official in FACTORY_OFFICIAL_TO_SHORT:
        return tok_official
    prefix_hit = _UNAMBIGUOUS_FACTORY_2CHAR_PREFIXES.get(clean_tok)
    if prefix_hit is not None:
        return prefix_hit
    alias_hit = _FACTORY_TITLE_2CHAR_OCR_ALIASES.get(clean_tok)
    if alias_hit is not None:
        return alias_hit
    if len(clean_tok) >= 3:
        tok_cands = [
            cand
            for cand in FACTORY_OFFICIAL_TO_SHORT
            if _edit_distance_le_one(clean_tok, cand)
        ]
        if len(tok_cands) == 1:
            return tok_cands[0]
    return None


def _match_factory_title_segment(segment: str) -> str | None:
    """在已识别等级的标题片段中优先剥离浮字数量前缀并逆序匹配尾词。"""
    cleaned_seg = _clean_factory_title_noise(segment)
    if not cleaned_seg:
        return None
    whole_hit = _match_factory_title_token(cleaned_seg)
    if whole_hit is not None:
        return whole_hit
    compact_seg = re.sub(r"\s+", "", cleaned_seg)
    sub_matches = [
        cand for cand in FACTORY_OFFICIAL_TO_SHORT if cand in compact_seg
    ]
    if len(sub_matches) == 1:
        return sub_matches[0]
    qty_matches = list(_TOAST_QTY_RE.finditer(segment))
    if qty_matches:
        after_qty = segment[qty_matches[-1].end() :].strip()
        if after_qty:
            for tail_tok in reversed(after_qty.split()):
                hit = _match_factory_title_token(_clean_factory_title_noise(tail_tok))
                if hit is not None:
                    return hit
            compact_after = re.sub(r"\s+", "", _clean_factory_title_noise(after_qty))
            hit = _match_factory_title_token(compact_after)
            if hit is not None:
                return hit
        return None
    for token in reversed(segment.split()):
        hit = _match_factory_title_token(_clean_factory_title_noise(token))
        if hit is not None:
            return hit
    return None


def parse_factory_title(lines: list[OcrLine]) -> tuple[str | None, int | None, str]:
    """解析生产建筑面板标题（如 `玩具厂 1级` / `军工厂 1级`），返回 `(official_name | None, level, raw_text)`。"""
    raw = " ".join(line.text.strip() for line in lines if line.text.strip()).strip()
    if not raw:
        return None, None, ""
    norm_raw = raw.translate(_FACTORY_TITLE_TRAD_TO_SIMP)
    level: int | None = None
    lv_m = _FACTORY_TITLE_LEVEL_RE.search(norm_raw)
    if lv_m:
        level = int(lv_m.group(1) or lv_m.group(2))
    name_part = _FACTORY_TITLE_LEVEL_RE.sub("", norm_raw).strip()
    official = normalize_factory_to_official(name_part)
    if official in FACTORY_OFFICIAL_TO_SHORT:
        return official, level, raw
    # 浮窗收获提示重叠标题区容错（如 `中急救包×1 切鱼5级`、`日海藻汁X7 建材/3级`、`海藻泥x3 选种」 5级`、`相纸X1 家具作坊 4級`）：
    # 仅在显式匹配到等级的前提下启用噪声清洗、无歧义 2 字前缀精确命中与 3+ 字编辑距离 <= 1 唯一容错
    if level is not None and lv_m is not None and name_part:
        before_level = norm_raw[: lv_m.start()].strip()
        if before_level:
            hit = _match_factory_title_segment(before_level)
            if hit is not None:
                return hit, level, raw
        after_level = norm_raw[lv_m.end() :].strip()
        if after_level:
            hit = _match_factory_title_segment(after_level)
            if hit is not None:
                return hit, level, raw
    return None, level, raw


__all__ = [
    "EQUIP_SHORTCUT_PT",
    "FACTORY_TITLE_ROI",
    "FARM_WAVE_STATE_KEY",
    "RED_BACK_PT",
    "SAFE_MODAL_DISMISS_PT",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "capture_frame",
    "click_verified_modal_control",
    "dismiss_shortage_modal_if_present",
    "ensure_stage1_camera_reset",
    "extract_free_working_stock",
    "format_shanghai_hhmmss",
    "live_now_ms",
    "ocr_roi",
    "parse_duration_seconds",
    "parse_duration_seconds_optional",
    "parse_factory_title",
    "parse_named_counts",
    "pause_instant_craft",
    "raise_if_interrupted",
    "require_ports",
    "safe_click",
    "safe_drag",
    "sleep_interruptible",
    "sleep_preemptible",
    "sync_working_stock_to_context",
]
