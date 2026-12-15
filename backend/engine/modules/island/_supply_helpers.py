"""基地上游产供与校准模块（Ticket #50）领域专属解析与黑板库存同步辅助。

共享视觉捕获、安全点击与模态关闭原语统一收敛于 `_vision_helpers.py`，本模块仅保留基地上游
专属辅助并原样重导出共享符号以保持调用方 100% 向后兼容。
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Mapping

from backend.engine.core.context import CycleContext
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


def extract_free_working_stock(ctx: CycleContext) -> dict[str, int]:
    """提取可供阶段 3/4 补采、补种与排产支配的自由库存（严格保护阶段 2 高优库存预留）。"""
    all_keys = set(ctx.stock.keys()) | set(ctx.free_inventory.keys())
    out: dict[str, int] = {}
    for key in all_keys:
        clean_k = str(key)
        if ctx.fulfillment_ledger_initialized and clean_k in ctx.free_inventory:
            out[clean_k] = max(0, int(ctx.free_inventory[clean_k]))
        else:
            reserved = max(0, int(ctx.reserved_inventory.get(clean_k, 0)))
            out[clean_k] = max(0, int(ctx.stock.get(clean_k, 0)) - reserved)
    return out


def sync_working_stock_to_context(
    ctx: CycleContext,
    free_stock: Mapping[str, int],
) -> None:
    """将阶段 3/4 更新后的自由库存写回黑板，严格维持 `stock = free_inventory + reserved_inventory` 不变量。"""
    all_keys = set(free_stock.keys()) | set(ctx.reserved_inventory.keys())
    for key in all_keys:
        clean_k = str(key)
        free_qty = max(0, int(free_stock.get(clean_k, 0)))
        reserved_qty = max(0, int(ctx.reserved_inventory.get(clean_k, 0)))
        ctx.free_inventory[clean_k] = free_qty
        ctx.stock[clean_k] = free_qty + reserved_qty


def sync_context_from_shared_ledger(ctx: CycleContext) -> None:
    """将共享资源账本（SharedResourceLedger）的最新库存、预留、自由库存与四层 DAG 净缺口同步回 CycleContext 黑板。"""
    ledger = ctx.ledger
    if ledger is None:
        return
    ctx.stock = dict(ledger.stock)
    ctx.in_progress = dict(ledger.in_progress)
    if ledger.free_slots_by_building:
        ctx.free_slots_by_building.update(ledger.free_slots_by_building)

    plan = ledger.gap_plan
    if plan is None:
        return

    ctx.gap_plan = plan
    ctx.reservations_by_source = {
        str(k): dict(v) for k, v in plan.reservations_by_source.items()
    }
    ctx.reserved_inventory = dict(plan.total_reserved)
    ctx.free_inventory = {
        str(k): max(0, int(ctx.stock.get(str(k), 0)) - int(plan.total_reserved.get(str(k), 0)))
        for k in (set(ctx.stock.keys()) | set(plan.total_reserved.keys()))
    }
    ctx.fulfillment_ledger_initialized = True

    instant_set = ctx.effective_instant_items
    inst_gaps: dict[str, int] = {}
    inst_by_bldg: dict[str, dict[str, int]] = {}
    long_gaps: dict[str, int] = {}
    long_by_bldg: dict[str, dict[str, int]] = {}
    for bldg, bldg_gaps in plan.factory_gaps_by_building.items():
        for item_name, qty in bldg_gaps.items():
            if item_name in instant_set:
                inst_gaps[item_name] = inst_gaps.get(item_name, 0) + qty
                bmap = inst_by_bldg.setdefault(bldg, {})
                bmap[item_name] = bmap.get(item_name, 0) + qty
            else:
                long_gaps[item_name] = long_gaps.get(item_name, 0) + qty
                bmap = long_by_bldg.setdefault(bldg, {})
                bmap[item_name] = bmap.get(item_name, 0) + qty

    ctx.instant_craft_gaps = inst_gaps
    ctx.instant_craft_gaps_by_building = inst_by_bldg
    ctx.long_craft_gaps = long_gaps
    ctx.long_craft_gaps_by_building = long_by_bldg
    ctx.farm_crop_gaps = dict(plan.farm_crop_gaps)
    ctx.gatherable_net_gaps = dict(plan.gatherable_net_gaps)
    ctx.restricted_raw_needs = dict(plan.restricted_raw_needs)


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
