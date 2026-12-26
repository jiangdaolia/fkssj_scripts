"""基地深海基础原料「潜水」独立一等主动补采模块（`island.gather.diving`，Ticket #64）。

职责边界：
- 归属 `island` 域、声明扁平调度主动补采任务 `island.gather.diving:collect`、定向贡献「资源」卡片，负责废金属、玻璃、海藻三类深海基础原料；
- 先判 `gather.diving` 开关（关闭零截屏跳过 `switch_disabled`），再懒加载共享水位并按 ADR-0025 / ADR-0027 80% 低水位补采判定触发（彻底脱离模块需求表与旧库存预留）；
- 无论缺口来自废金属、玻璃还是海藻，一律固定点击「资源储量」第 6 行玻璃 `(718, 1144)`（`DIVING_NAV_SPEC`）走 4 步确定性导航并点击居中潜水船坞右圆钮 `打捞` `(523, 1005)`（严禁触碰左圆钮 `升级` 与全部付费硬黑名单）；
- 正交进场锚点：顶部 ROI `(310, 215, 580, 355)` 命中 `氧`/`剩余` 或 `HH:MM:SS` 倒计时且干净 HUD 四锚点未命中；
- 第 0 秒满仓/耗氧短路 + `250 ms MAD` 双帧齿轮旋转判别（记忆态不反关停；无内置自动安全退回干净 HUD 后本会话单模块局部降级）；
- 每 10 秒截帧解析顶部氧气倒计时与 `y ∈ [385, 455]` 三枚无字胶囊（真实左中右顺序：左废金属 `cx < 375` / 中海藻 `375..570` / 右玻璃 `cx > 570`，兼容气泡前导噪点如 `。已满仓` 与 `满仓` 子串）；
- 多趟水底开箱或过场幕布致顶部锚点瞬时不可见时，等待 `2.5 s` 可中断睡眠复拍 1 帧确认，不误判脱轨，全程零点击水底 `藏品宝箱` 气泡；
- 三胶囊全满仓、氧气归零（`00:00:00` 或右下 `自动` 隐去且中央出现 `返回`）或达到 `gather_max_dwell_s`（默认 300 秒）驻留上限时，一律点击左下红返回 `(65, 1515)`（绝不点中央 `返回` 大圆钮），兼容 2 步关闭 `恭喜获得` `(560, 1545)` 与 0 收获 1 步直退，过干净 HUD 门禁后零点击复采真实库存差额回写。
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskRole,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
    require_ports,
    sleep_interruptible,
)
from backend.engine.modules.island.gather.materials import (
    extract_clean_integer_token,
)
from backend.engine.modules.island.gather.subscene import (
    DIVING_NAV_SPEC,
    BaseActiveGatherModule,
    GatherPollDecision,
    GatherSubsceneCallbacks,
)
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

_HHMMSS_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?:\s*[:：]\s*(\d{2})\s*[:：.\s]\s*|\s+(\d{2})\s*[:：]\s*)(\d{2})(?!\d)"
)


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
            raw_min = m.group(2) if m.group(2) is not None else m.group(3)
            secs = int(m.group(1)) * 3600 + int(raw_min) * 60 + int(m.group(4))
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
        val = None if is_full else extract_clean_integer_token(txt, allow_fraction=False)
        if not is_full and val is None:
            continue

        mat_name = _resolve_capsule_material(line, roi_x1=roi_x1, assigned=assigned)
        if mat_name is None:
            continue
        assigned.add(mat_name)

        if is_full:
            full_materials.add(mat_name)
        elif val is not None:
            values[mat_name] = val

    return DivingCapsuleSnapshot(
        values=values,
        full_materials=frozenset(full_materials),
    )


def verify_diving_entry(ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame) -> bool:
    """潜水正交进场锚点验真：干净 HUD 四锚点未命中，且顶部 ROI 命中 `氧`/`剩余` 或 `HH:MM:SS`。"""
    ports = require_ports(ctx)
    if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
        return False
    top_lines = ocr_roi(ctx, frame, DIVING_TOP_ANCHOR_ROI, roi_name="diving_top_anchor")
    anchor_present, _o2_secs, _o2_zero = parse_diving_top_anchor(top_lines)
    return anchor_present


def _is_center_return_oxygen_depleted(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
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


def _inspect_diving_immediate_stop(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> str | None:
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
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    poll_index: int,
) -> GatherPollDecision:
    """每 10 秒低频截帧判停：过场幕布 2.5s 复拍容忍 -> 三胶囊全满主动撤回 -> 氧气归零撤回。"""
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


class IslandDivingModule(BaseActiveGatherModule):
    """基地深海原料（废金属 / 玻璃 / 海藻）独立一等主动补采模块（`island.gather.diving`）。"""

    descriptor = ModuleDescriptor(
        module_id="island.gather.diving",
        domain="island",
        target_card="资源",
        priority=30,
    )
    tasks: tuple[TaskDescriptor, ...] = (
        TaskDescriptor(
            task_id="island.gather.diving:collect",
            display_name="潜水主动补采",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=120,
            finish_scope=FinishScope.CYCLE,
            supplies_categories=("gatherable",),
            gather_method="潜水",
            supplies_items=("废金属", "玻璃", "海藻"),
            preemptible=True,
            min_dwell_s=15.0,
            idle_fill_before_quiescence=True,
            watched_config_paths=(("gather", "diving"),),
            implemented_config_paths=("gather.diving",),
            requires_facts=(
                FactRequirement(
                    fact_key=FACT_HUD_BASIC_MATERIALS,
                    hard=True,
                    description="主界面 7 行基础原料水位（零点击内置事实）",
                ),
            ),
            leaves_clean_hud=True,
        ),
    )
    nav_spec = DIVING_NAV_SPEC

    def _build_subscene_callbacks(
        self,
        ctx: TaskExecutionContext | CycleContext,
    ) -> GatherSubsceneCallbacks:
        _ = ctx
        return GatherSubsceneCallbacks(
            verify_entry=verify_diving_entry,
            poll_evaluator=_evaluate_diving_poll,
            initial_full_check=_inspect_diving_immediate_stop,
            post_retry_full_check=_inspect_diving_immediate_stop,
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
