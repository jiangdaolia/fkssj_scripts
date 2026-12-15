"""基地深海基础原料「潜水」独立一等主动补采模块（`island.gather.diving`，Ticket #64）。

职责边界：
- 归属 `island` 域、挂载于 `StageSlot.GATHER`（`priority=30`）、定向贡献「资源」卡片，负责废金属、玻璃、海藻三类深海基础原料；
- 先判 `gather.diving` 开关（关闭零截屏跳过 `switch_disabled`），再懒加载共享水位并按全满仓或 `>= 80%` 且无需求缺口判定触发；
- 无论缺口来自废金属、玻璃还是海藻，一律固定点击「资源储量」第 6 行玻璃 `(718, 1144)`（`DIVING_NAV_SPEC`）走 4 步确定性导航并点击居中潜水船坞右圆钮 `打捞` `(523, 1005)`（严禁触碰左圆钮 `升级` 与全部付费硬黑名单）；
- 正交进场锚点：顶部 ROI `(310, 215, 580, 355)` 命中 `氧`/`剩余` 或 `HH:MM:SS` 倒计时且干净 HUD 四锚点未命中；
- 第 0 秒满仓/耗氧短路 + `250 ms MAD` 双帧齿轮旋转判别（记忆态不反关停；无内置自动安全退回干净 HUD 后本会话单模块局部降级）；
- 每 60 秒截帧解析顶部氧气倒计时与 `y ∈ [385, 455]` 三枚无字胶囊（真实左中右顺序：左废金属 `cx < 375` / 中海藻 `375..570` / 右玻璃 `cx > 570`，兼容气泡前导噪点如 `。已满仓` 与 `满仓` 子串）；
- 多趟水底开箱或过场幕布致顶部锚点瞬时不可见时，等待 `2.5 s` 可中断睡眠复拍 1 帧确认，不误判脱轨，全程零点击水底 `藏品宝箱` 气泡；
- 三胶囊全满仓、氧气归零（`00:00:00` 或右下 `自动` 隐去且中央出现 `返回`）或达到 `gather_max_dwell_s`（默认 300 秒）驻留上限时，一律点击左下红返回 `(65, 1515)`（绝不点中央 `返回` 大圆钮），兼容 2 步关闭 `恭喜获得` `(560, 1545)` 与 0 收获 1 步直退，过干净 HUD 门禁后零点击复采真实库存差额回写。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    ModuleDescriptor,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
    require_ports,
    sleep_interruptible,
)
from backend.engine.modules.island.gather.materials import (
    GATHER_WATERMARK_THRESHOLD,
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    ensure_basic_material_statuses,
    evaluate_scene_trigger,
)
from backend.engine.modules.island.gather.subscene import (
    DIVING_NAV_SPEC,
    GatherPollDecision,
    run_gather_subscene,
)
from backend.engine.pipeline_types import GatherSceneRun
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# 潜水子场景专属 ROI 与实机标定阈值（894×1674 基准坐标系）
# ---------------------------------------------------------------------------

DIVING_TOP_ANCHOR_ROI: tuple[int, int, int, int] = (310, 215, 580, 355)
# 取全画布横宽 x1=0..894，使真实 Apple Vision OCR 的 ROI-local cx 与全画布 cx 完全一致
DIVING_CAPSULE_ROI: tuple[int, int, int, int] = (0, 385, 894, 455)
DIVING_BOTTOM_AUTO_ROI: tuple[int, int, int, int] = (710, 1440, 870, 1585)
# 只读 OCR 区域（与 shortage_modal_buy_diamond 重叠，严禁在此 ROI 内执行任何点击）
DIVING_CENTER_RETURN_ROI: tuple[int, int, int, int] = (320, 1140, 565, 1380)

# 潜水三枚无字胶囊真实左中右顺序（与「资源储量」第 5/6/7 行顺序不同）
DIVING_CAPSULE_ORDER: tuple[str, str, str] = ("废金属", "海藻", "玻璃")
DIVING_CAPSULE_LEFT_MAX_X: float = 375.0
DIVING_CAPSULE_MID_MAX_X: float = 570.0

# 水底开箱/过场幕布瞬时遮挡复拍等待时长（秒，经 50 ms 可中断虚拟时钟分片睡眠）
DIVING_TRANSITION_RETRY_WAIT_S: float = 2.5

_HHMMSS_RE = re.compile(r"(\d{2})\s*[:：]\s*(\d{2})\s*[:：]\s*(\d{2})")

_STOP_REASON_LABELS: dict[str, str] = {
    "full": "三项全满仓主动撤回",
    "oxygen_depleted": "氧气耗尽安全撤回",
    "max_dwell_reached": "达到驻留上限安全撤回",
}

_SKIP_REASON_LABELS: dict[str, str] = {
    "switch_disabled": "网页配置未开启潜水主动补采",
    "warehouse_full": "废金属、玻璃、海藻均已满仓，跳过潜水",
    "above_threshold_and_no_gap": "废金属、玻璃、海藻水位均达到 80% 且无需求缺口，跳过潜水",
}


@dataclass(frozen=True)
class DivingCapsuleSnapshot:
    """潜水子场景 `y ∈ [385, 455]` 三枚无字胶囊单帧解析快照。"""

    values: dict[str, int]
    full_materials: frozenset[str]

    @property
    def all_full(self) -> bool:
        return frozenset(DIVING_CAPSULE_ORDER).issubset(self.full_materials)


def parse_diving_top_anchor(lines: list[OcrLine]) -> tuple[bool, int | None, bool]:
    """解析潜水顶部 ROI `(310, 215, 580, 355)`：返回 `(anchor_present, oxygen_seconds, oxygen_explicit_zero)`。"""
    anchor_present = False
    oxygen_seconds: int | None = None
    oxygen_explicit_zero = False

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue

        if "氧" in txt or "剩余" in txt:
            anchor_present = True

        m = _HHMMSS_RE.search(txt)
        if m:
            anchor_present = True
            secs = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            oxygen_seconds = secs
            if secs == 0:
                oxygen_explicit_zero = True

        if "耗尽" in txt or "已空" in txt:
            anchor_present = True
            oxygen_seconds = 0
            oxygen_explicit_zero = True

    return anchor_present, oxygen_seconds, oxygen_explicit_zero


def _resolve_capsule_material(
    line: OcrLine,
    *,
    roi_x1: int,
    assigned: set[str],
) -> str | None:
    txt = line.text.strip()
    if line.bbox != (0, 0, 0, 0):
        cx = float(roi_x1) + (float(line.bbox[0]) + float(line.bbox[2])) / 2.0
        if cx < DIVING_CAPSULE_LEFT_MAX_X:
            return "废金属"
        if cx <= DIVING_CAPSULE_MID_MAX_X:
            return "海藻"
        return "玻璃"

    for mat_name in DIVING_CAPSULE_ORDER:
        if mat_name in txt:
            return mat_name
    for mat_name in DIVING_CAPSULE_ORDER:
        if mat_name not in assigned:
            return mat_name
    return None


def parse_diving_capsules(
    lines: list[OcrLine],
    *,
    roi_x1: int = DIVING_CAPSULE_ROI[0],
) -> DivingCapsuleSnapshot:
    """按真实左中右分区解析三枚无字胶囊（左废金属 `cx < 375` / 中海藻 `375..570` / 右玻璃 `cx > 570`）。"""
    values: dict[str, int] = {}
    full_materials: set[str] = set()
    assigned: set[str] = set()

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if any(marker in txt for marker in (":", "：", "小时")):
            continue

        is_full = "满仓" in txt
        cleaned_digits = re.sub(r"^[^\d]+|[^\d]+$", "", txt)
        has_int = bool(cleaned_digits) and bool(re.fullmatch(r"\d+", cleaned_digits))
        if not is_full and not has_int:
            continue

        mat_name = _resolve_capsule_material(line, roi_x1=roi_x1, assigned=assigned)
        if mat_name is None:
            continue
        assigned.add(mat_name)

        if is_full:
            full_materials.add(mat_name)
        elif has_int:
            values[mat_name] = int(cleaned_digits)

    return DivingCapsuleSnapshot(
        values=values,
        full_materials=frozenset(full_materials),
    )


def verify_diving_entry(ctx: CycleContext, frame: CapturedFrame) -> bool:
    """潜水正交进场锚点验真：干净 HUD 四锚点未命中，且顶部 ROI 命中 `氧`/`剩余` 或 `HH:MM:SS`。"""
    ports = require_ports(ctx)
    if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
        return False
    top_lines = ocr_roi(ctx, frame, DIVING_TOP_ANCHOR_ROI, roi_name="diving_top_anchor")
    anchor_present, _o2_secs, _o2_zero = parse_diving_top_anchor(top_lines)
    return anchor_present


def _is_center_return_oxygen_depleted(ctx: CycleContext, frame: CapturedFrame) -> bool:
    """判定氧气归零次级视觉锚点：中央出现 `返回` 且右下 `自动` 按钮隐去（只读 OCR，严禁点击中央区域）。"""
    center_lines = ocr_roi(
        ctx, frame, DIVING_CENTER_RETURN_ROI, roi_name="diving_center_return"
    )
    center_text = "".join(line.text.strip() for line in center_lines)
    if "返回" not in center_text:
        return False
    auto_lines = ocr_roi(ctx, frame, DIVING_BOTTOM_AUTO_ROI, roi_name="diving_auto_btn")
    auto_text = "".join(line.text.strip() for line in auto_lines)
    return "自动" not in auto_text


def _inspect_diving_immediate_stop(ctx: CycleContext, frame: CapturedFrame) -> str | None:
    """第 0 秒满仓/耗氧即时短路检查（命中三胶囊全满返回 `full`，氧气归零返回 `oxygen_depleted`）。"""
    capsule_lines = ocr_roi(ctx, frame, DIVING_CAPSULE_ROI, roi_name="diving_capsules")
    capsules = parse_diving_capsules(capsule_lines, roi_x1=DIVING_CAPSULE_ROI[0])
    if capsules.all_full:
        return "full"

    top_lines = ocr_roi(ctx, frame, DIVING_TOP_ANCHOR_ROI, roi_name="diving_top_anchor")
    _anchor_present, _o2_secs, o2_zero = parse_diving_top_anchor(top_lines)
    if o2_zero or _is_center_return_oxygen_depleted(ctx, frame):
        return "oxygen_depleted"
    return None


def _evaluate_diving_poll(
    ctx: CycleContext,
    frame: CapturedFrame,
    poll_index: int,
) -> GatherPollDecision:
    """每 60 秒低频截帧判停：过场幕布 2.5s 复拍容忍 -> 三胶囊全满主动撤回 -> 氧气归零撤回。"""
    _ = poll_index
    active_frame = frame
    top_lines = ocr_roi(
        ctx, active_frame, DIVING_TOP_ANCHOR_ROI, roi_name="diving_top_anchor"
    )
    anchor_present, _o2_secs, o2_zero = parse_diving_top_anchor(top_lines)

    # 多趟水底开箱或深色过场幕布致顶部锚点瞬时不可见：等待 2.5s 复拍 1 帧确认，零点击宝箱气泡
    if not anchor_present:
        sleep_interruptible(ctx, DIVING_TRANSITION_RETRY_WAIT_S)
        active_frame = capture_frame(ctx)
        top_lines = ocr_roi(
            ctx, active_frame, DIVING_TOP_ANCHOR_ROI, roi_name="diving_top_anchor"
        )
        anchor_present, _o2_secs, o2_zero = parse_diving_top_anchor(top_lines)

    capsule_lines = ocr_roi(
        ctx, active_frame, DIVING_CAPSULE_ROI, roi_name="diving_capsules"
    )
    capsules = parse_diving_capsules(capsule_lines, roi_x1=DIVING_CAPSULE_ROI[0])
    if capsules.all_full:
        return GatherPollDecision(
            should_stop=True,
            stop_reason="full",
            detail="废金属、海藻、玻璃三胶囊均已满仓",
        )

    if o2_zero or _is_center_return_oxygen_depleted(ctx, active_frame):
        return GatherPollDecision(
            should_stop=True,
            stop_reason="oxygen_depleted",
            detail="潜水氧气已耗尽，立即经左下红返回安全撤回",
        )

    return GatherPollDecision(
        should_stop=False,
        detail="normal" if anchor_present else "transition_overlay_tolerated",
    )


class IslandDivingModule(BaseGameplayModule):
    """基地深海原料（废金属 / 玻璃 / 海藻）独立一等主动补采模块（`island.gather.diving`）。"""

    descriptor = ModuleDescriptor(
        module_id="island.gather.diving",
        domain="island",
        target_card="资源",
        stage_slots=(StageSlot.GATHER,),
        priority=30,
    )

    def __init__(
        self,
        *,
        watermark_threshold: float = GATHER_WATERMARK_THRESHOLD,
        exit_settle_s: float = 0.5,
    ) -> None:
        self.watermark_threshold = float(watermark_threshold)
        self.exit_settle_s = max(0.0, float(exit_settle_s))

    @staticmethod
    def _is_enabled(ctx: CycleContext) -> bool:
        gather_cfg = ctx.get_config_slice("gather")
        if not isinstance(gather_cfg, Mapping):
            return False
        return bool(gather_cfg.get(DIVING_NAV_SPEC.config_key, False))

    def _record_skipped_run(self, ctx: CycleContext, skip_code: str) -> None:
        run_record = GatherSceneRun(
            scene=DIVING_NAV_SPEC.scene,
            config_key=DIVING_NAV_SPEC.config_key,
            materials=DIVING_NAV_SPEC.materials,
            triggered=False,
            entered=False,
            skipped_reason=skip_code,
        )
        ctx.set_module_output(self.descriptor.module_id, run_record)
        existing = [
            r for r in ctx.gather_scene_runs if r.config_key != DIVING_NAV_SPEC.config_key
        ]
        ctx.gather_scene_runs = (*existing, run_record)

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        if not self._is_enabled(ctx):
            self._record_skipped_run(ctx, "switch_disabled")
            return False, _SKIP_REASON_LABELS["switch_disabled"]

        statuses = ensure_basic_material_statuses(ctx, label_prefix="gather:diving")
        should_trigger, skip_code = evaluate_scene_trigger(
            statuses,
            DIVING_NAV_SPEC.materials,
            watermark_threshold=self.watermark_threshold,
        )
        if not should_trigger:
            self._record_skipped_run(ctx, skip_code)
            return False, _SKIP_REASON_LABELS.get(skip_code, skip_code)

        return True, ""

    async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
        ensure_basic_material_statuses(ctx, label_prefix="gather:diving")
        result = await run_gather_subscene(
            ctx,
            DIVING_NAV_SPEC,
            verify_entry=verify_diving_entry,
            poll_evaluator=_evaluate_diving_poll,
            initial_full_check=_inspect_diving_immediate_stop,
            post_retry_full_check=_inspect_diving_immediate_stop,
            exit_settle_s=self.exit_settle_s,
        )
        ctx.set_module_output(self.descriptor.module_id, result.run)

        stop_label = _STOP_REASON_LABELS.get(
            result.run.stop_reason, result.run.stop_reason or "自动补采完成"
        )
        gained_desc = (
            "、".join(f"{k}+{v}" for k, v in result.real_gained.items() if v > 0)
            or "无新增入库"
        )
        return StageModuleOutcome(
            event=StageEventContribution(
                module="资源",
                status="success",
                title=f"潜水主动补采完成（{stop_label}）",
                desc=f"补采成果：{gained_desc} · 轮询 {result.run.polls_executed} 次",
                priority=self.descriptor.priority,
                meta={
                    "scene": DIVING_NAV_SPEC.scene,
                    "moduleId": self.descriptor.module_id,
                    "stopReason": result.run.stop_reason,
                    "pollsExecuted": result.run.polls_executed,
                    "autoEnabled": result.run.auto_enabled,
                    "gained": dict(result.real_gained),
                    "settlementDismissed": result.settlement_dismissed,
                },
            ),
            busy_work=True,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_out = ctx.get_module_output(self.descriptor.module_id)
        run_rec = raw_out if isinstance(raw_out, GatherSceneRun) else None
        skip_msg = ctx.skipped_modules.get(self.descriptor.module_id, "")
        is_degraded = ctx.degradation.is_module_degraded(self.descriptor.module_id)

        header_stats = build_resource_card_base_header_stats(
            ctx, include_floater_fallback=False
        )
        grid = build_basic_material_grid(ctx.material_statuses)

        if is_degraded:
            deg_rec = ctx.degradation.get_degraded_module(self.descriptor.module_id)
            deg_reason = (
                deg_rec.reason if deg_rec is not None else "潜水子模块异常已局部降级"
            )
            diving_stat_val = "局部降级"
            kv_val = f"局部降级：{deg_reason}"
            latest_status = "warning"
            latest_title = "潜水主动补采已局部降级"
            latest_desc = deg_reason
        elif run_rec is not None and run_rec.entered:
            stop_label = _STOP_REASON_LABELS.get(
                run_rec.stop_reason, run_rec.stop_reason or "已完成"
            )
            gained_text = (
                "、".join(f"{k}+{v}" for k, v in run_rec.gained.items() if v > 0)
                or "无新增入库"
            )
            diving_stat_val = (
                f"已补采({gained_text})"
                if any(v > 0 for v in run_rec.gained.values())
                else f"已撤回({run_rec.stop_reason or 'done'})"
            )
            kv_val = f"{stop_label} · {gained_text} · 轮询 {run_rec.polls_executed} 次"
            latest_status = "success"
            latest_title = f"潜水主动补采完成（{stop_label}）"
            latest_desc = f"采集入库：{gained_text} · 轮询 {run_rec.polls_executed} 次"
        elif run_rec is not None and run_rec.skipped_reason:
            code = run_rec.skipped_reason
            human_desc = skip_msg or _SKIP_REASON_LABELS.get(code, code)
            diving_stat_val = f"已跳过({code})"
            kv_val = f"已跳过({code}) · {human_desc}"
            latest_status = "info"
            latest_title = f"潜水本轮已跳过（{code}）"
            latest_desc = human_desc
        elif skip_msg:
            diving_stat_val = "已跳过"
            kv_val = f"已跳过 · {skip_msg}"
            latest_status = "info"
            latest_title = f"潜水本轮已跳过：{skip_msg}"
            latest_desc = skip_msg
        else:
            diving_stat_val = "待命"
            kv_val = "待命（废金属 / 玻璃 / 海藻）"
            latest_status = "info"
            latest_title = "潜水主动补采子模块待命"
            latest_desc = "负责废金属、玻璃、海藻自动潜水补采"

        header_stats.append(
            {
                "label": "潜水",
                "value": diving_stat_val,
                **({"color": "amber"} if is_degraded else {}),
            }
        )
        kv_list: list[dict[str, Any]] = [
            {"label": "潜水状态", "value": kv_val},
        ]

        return CardContribution(
            card_name="资源",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            kv_list=kv_list,
            grid=grid,
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
        )


__all__ = [
    "DIVING_BOTTOM_AUTO_ROI",
    "DIVING_CAPSULE_LEFT_MAX_X",
    "DIVING_CAPSULE_MID_MAX_X",
    "DIVING_CAPSULE_ORDER",
    "DIVING_CAPSULE_ROI",
    "DIVING_CENTER_RETURN_ROI",
    "DIVING_NAV_SPEC",
    "DIVING_TOP_ANCHOR_ROI",
    "DIVING_TRANSITION_RETRY_WAIT_S",
    "DivingCapsuleSnapshot",
    "IslandDivingModule",
    "parse_diving_capsules",
    "parse_diving_top_anchor",
    "verify_diving_entry",
]
