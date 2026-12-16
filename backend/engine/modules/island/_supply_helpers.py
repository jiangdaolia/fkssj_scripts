"""基地上游产供与校准模块（Ticket #50）领域专属解析与黑板库存同步辅助。

共享视觉捕获、安全点击与模态关闭原语统一收敛于 `_vision_helpers.py`，本模块仅保留基地上游
专属辅助并原样重导出共享符号以保持调用方 100% 向后兼容。
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Mapping

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.mock_engine import SHANGHAI_TZ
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
FARM_WAVE_STATE_KEY = "island.farm:_wave_state"

_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"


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


def ensure_stage1_camera_reset(ctx: CycleContext) -> None:
    """在阶段 1 首次访问基地地面设施前，通过左侧快捷栏装备厂执行单次视口复位（同轮幂等）。"""
    if ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY):
        return
    safe_click(ctx, EQUIP_SHORTCUT_PT[0], EQUIP_SHORTCUT_PT[1], label="stage1:equip_camera_reset")
    safe_click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage1:equip_reset_back")
    ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)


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


def sync_context_from_shared_ledger(ctx: TaskExecutionContext | CycleContext) -> None:
    """共享账本单真值源模式下的空操作兼容入口（旧黑板镜像字段已彻底退役）。"""
    _ = ctx
    return None


def parse_duration_seconds(text: str) -> int:
    """解析中文或冒号格式时长文本为秒数（如 `12分钟` -> 720, `1小时30分` -> 5400, `00:00:04` -> 4）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return 0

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
    return total if matched_any else 0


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


__all__ = [
    "EQUIP_SHORTCUT_PT",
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
    "parse_named_counts",
    "pause_instant_craft",
    "raise_if_interrupted",
    "require_ports",
    "safe_click",
    "safe_drag",
    "sleep_interruptible",
    "sleep_preemptible",
    "sync_context_from_shared_ledger",
    "sync_working_stock_to_context",
]
