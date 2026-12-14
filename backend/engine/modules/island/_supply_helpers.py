"""基地上游产供与校准模块（Ticket #50）内部共享安全视觉交互、解析与黑板库存同步辅助。

严格零外部旧巨石流水线依赖（不导入 `stage0_2_pipeline` / `stage3_6_pipeline` / `real_projection`），
全部平台能力经 `CycleContext.ports` 与 `CycleContext.safety` 安全调用，且所有静态点击点避开 9 类付费硬黑名单。
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Mapping

from backend.engine.core.context import CycleContext
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import (
    CapturedFrame,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)

# 公共安全导航与弹窗关闭坐标（894×1674 基准坐标系，零重叠 9 类付费硬黑名单）
RED_BACK_PT: tuple[float, float] = (75.0, 1565.0)
SAFE_MODAL_DISMISS_PT: tuple[float, float] = (447.0, 1480.0)
SHORTAGE_MODAL_CLOSE_X_PT: tuple[float, float] = (782.0, 425.0)
EQUIP_SHORTCUT_PT: tuple[float, float] = (65.0, 895.0)

_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"


def require_ports(ctx: CycleContext) -> PlatformPorts:
    if ctx.ports is None:
        raise RuntimeError("CycleContext 未注入 PlatformPorts，无法执行实机视觉阶段")
    return ctx.ports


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


def raise_if_interrupted(ctx: CycleContext) -> None:
    if ctx.safety is None:
        return
    reason = ctx.safety.check_interrupt()
    if reason is not None:
        raise OperationInterruptedError(reason, signal_kind=reason)


def sleep_interruptible(ctx: CycleContext, duration_s: float) -> None:
    if duration_s <= 0.0:
        raise_if_interrupted(ctx)
        return
    ports = require_ports(ctx)
    interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else (lambda: None)
    ports.clock.sleep_interruptible(
        duration_s,
        interrupt_check=interrupt_fn,
        slice_s=0.05,
    )


def safe_click(
    ctx: CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    ports.input_driver.click(x, y, safe_radius_px=safe_radius_px, label=label)
    wait_s = max(0.0, float(ctx.post_click_settle_s)) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)


def safe_drag(
    ctx: CycleContext,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label: str,
    settle_s: float | None = None,
) -> None:
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    ports.input_driver.drag(x1, y1, x2, y2, label=label)
    wait_s = max(0.0, float(ctx.post_click_settle_s)) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)


def click_verified_modal_control(
    ctx: CycleContext,
    frame: CapturedFrame,
    *,
    anchor_name: str,
    expected_pt: tuple[float, float] | None,
    panel_verified: bool,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> bool:
    """基于当前实时帧签发不可伪造的 `VerifiedAnchorProof` 后再点击覆盖右侧商城列的合法模态/面板控件。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    issuer = getattr(ports.vision, "issue_modal_control_proof", None)
    if not callable(issuer):
        return False
    proof = issuer(
        frame.frame_bgr,
        frame_id=frame.frame_id,
        anchor_name=anchor_name,
        expected_pt=expected_pt,
        panel_verified=panel_verified,
    )
    if proof is None:
        return False
    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.click_verified_anchor(
            proof,
            safe_radius_px=safe_radius_px,
            label=label,
        )
    else:
        record_verified = getattr(driver, "record_verified_click", None)
        if callable(record_verified):
            record_verified(proof.x, proof.y, proof=proof, label=label)
        else:
            driver.click(
                proof.x,
                proof.y,
                safe_radius_px=safe_radius_px,
                label=f"verified_anchor:{proof.anchor_name}:{proof.frame_id}|{label}",
            )
    wait_s = max(0.0, float(ctx.post_click_settle_s)) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)
    return True


def pause_instant_craft(ctx: CycleContext) -> None:
    ports = require_ports(ctx)
    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.pause_instant_craft()
    else:
        raise_if_interrupted(ctx)


def capture_frame(ctx: CycleContext) -> CapturedFrame:
    raise_if_interrupted(ctx)
    return require_ports(ctx).window.capture_frame()


def ocr_roi(
    ctx: CycleContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
) -> list[OcrLine]:
    ports = require_ports(ctx)
    try:
        return ports.vision.ocr_roi(
            frame.frame_bgr,
            roi,
            frame_id=frame.frame_id,
            roi_name=roi_name,
        )
    except RuntimeError:
        return []


def dismiss_shortage_modal_if_present(
    ctx: CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "stage_shortage_modal_close",
) -> bool:
    """第三层防误触实时熔断：若检测到「所需产品不足」标题，立即签发锚点证明点击右上角安全 ✕ 关闭。"""
    ports = require_ports(ctx)
    try:
        triggered, _ = ports.vision.detect_shortage_modal(
            frame.frame_bgr, frame_id=frame.frame_id
        )
    except RuntimeError:
        triggered = False
    if not triggered:
        return False
    return click_verified_modal_control(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
    )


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
