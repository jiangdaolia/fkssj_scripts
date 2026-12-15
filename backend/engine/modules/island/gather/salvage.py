"""拾荒主动补采一等玩法模块（`island.gather.salvage`，Ticket #63 / ADR-0009）。

职责边界：
- 挂载于 `StageSlot.GATHER`（`priority=10`），负责木材、塑料、碎布三类基础原料；
- `should_run(ctx)` 优先检查 `gather.salvage` 开关（关闭零截屏跳过 `switch_disabled`），
  再幂等懒加载共享 7 行基础原料水位（`ensure_basic_material_statuses`）并按满仓或 `>= 80%` 且无缺口决定是否触发；
- 经 4 步零冲突导航固定走「资源储量」第 3 行木材左中安全点 `(720, 724)` 与居中拾荒船右圆钮 `(525, 1010)` 进入子场景；
- 以正交锚点（顶部 ROI `(310, 190, 570, 275)` 命中 `拾荒收` 或底部同框 `升级` + `自动` 且无 `图鉴`，且干净 HUD 四锚点未命中）作为硬门槛；
- 第 0 秒满仓短路 + `250 ms MAD` 记忆态双帧判别防反关停；每 60 秒截帧按横坐标分区解析顶部 `y ∈ [340, 400]`
  三枚无字胶囊（左木材 `< 395` / 中塑料 `395..565` / 右碎布 `> 565`）与中部 `返航`/`全部满仓`，
  命中全满仓、明确达标或 300 秒驻留上限后，统一走左下红返回 `(65, 1515)` + 结算层 `(560, 1545)` 安全撤回，
  并在干净 HUD 门禁通过后零点击复采真实库存差额回写。
"""

from __future__ import annotations

from collections.abc import Mapping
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
    extract_free_working_stock,
    ocr_roi,
    require_ports,
)
from backend.engine.modules.island.gather.materials import (
    GATHER_WATERMARK_THRESHOLD,
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    ensure_basic_material_statuses,
    evaluate_scene_trigger,
)
from backend.engine.modules.island.gather.subscene import (
    SALVAGE_NAV_SPEC,
    GatherPollDecision,
    run_gather_subscene,
)
from backend.engine.pipeline_types import BasicMaterialStatus, GatherSceneRun
from backend.vision.ports import CapturedFrame, OcrLine

# 拾荒子场景专属视觉 ROI（894×1674 基准坐标系）
SALVAGE_HEADER_ROI: tuple[int, int, int, int] = (310, 190, 570, 275)
SALVAGE_BOTTOM_ROI: tuple[int, int, int, int] = (420, 1450, 860, 1600)
# 保持 x1=0 使 ROI 局部 cx 与 894 基准全画布 cx 完全一致，兼容实机 Vision OCR 与离线测试标注
SALVAGE_CAPSULES_ROI: tuple[int, int, int, int] = (0, 340, 894, 400)
SALVAGE_CENTER_ROI: tuple[int, int, int, int] = (260, 1080, 620, 1370)

SALVAGE_CAPSULE_WOOD_MAX_CX: float = 395.0
SALVAGE_CAPSULE_PLASTIC_MAX_CX: float = 565.0
SALVAGE_CAPSULE_Y_MIN: int = 340
SALVAGE_CAPSULE_Y_MAX: int = 400

SALVAGE_HEADER_KEYWORD: str = "拾荒收"
SALVAGE_CENTER_FULL_KEYWORDS: tuple[str, ...] = ("返航", "全部满仓")

_SKIP_REASON_LABELS: dict[str, str] = {
    "switch_disabled": "开关未开启",
    "warehouse_full": "木材/塑料/碎布已满仓",
    "above_threshold_and_no_gap": "水位已达 80% 且无缺口",
}

_STOP_REASON_LABELS: dict[str, str] = {
    "full": "满仓撤回",
    "target_met": "达标撤回",
    "max_dwell_reached": "达驻留上限撤回",
}


def _resolve_capsule_material_by_cx(cx: float) -> str:
    if cx < SALVAGE_CAPSULE_WOOD_MAX_CX:
        return "木材"
    if cx <= SALVAGE_CAPSULE_PLASTIC_MAX_CX:
        return "塑料"
    return "碎布"


def _extract_capsule_count(text: str) -> int | None:
    txt = str(text or "").strip()
    if not txt or any(marker in txt for marker in ("小时", ":", "：")):
        return None
    cleaned = re.sub(r"^[^\d]+|[^\d]+$", "", txt)
    if not cleaned:
        return None
    frac_m = re.match(r"^(\d+)\s*/\s*(\d+)$", cleaned)
    if frac_m:
        return int(frac_m.group(1))
    if re.match(r"^\d+$", cleaned):
        return int(cleaned)
    return None


def parse_salvage_capsules(
    lines: list[OcrLine],
    *,
    capsules_roi: tuple[int, int, int, int] = SALVAGE_CAPSULES_ROI,
) -> tuple[dict[str, int], set[str]]:
    """按中心横坐标 `cx` 解析拾荒顶部 `y ∈ [340, 400]` 三枚无字胶囊（左木材 `< 395` / 中塑料 `395..565` / 右碎布 `> 565`）。"""
    rx1, ry1, _rx2, ry2 = capsules_roi
    roi_h = max(1, ry2 - ry1)
    visible_gained: dict[str, int] = {}
    full_materials: set[str] = set()
    unnamed_no_bbox: list[tuple[bool, int | None]] = []

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue

        is_full_token = ("满仓" in txt) or ("已满" in txt)
        count_val = None if is_full_token else _extract_capsule_count(txt)
        if not is_full_token and count_val is None:
            continue

        matched_mat = ""
        for mat_name in SALVAGE_NAV_SPEC.materials:
            if mat_name in txt:
                matched_mat = mat_name
                break

        if not matched_mat and line.bbox != (0, 0, 0, 0):
            bx1, by1, bx2, by2 = line.bbox
            # 同时兼容 ROI 局部 y (0..60) 与全画布基准 y (340..400)
            if by2 <= roi_h + 4:
                cy = ry1 + (by1 + by2) / 2.0
            else:
                cy = (by1 + by2) / 2.0
            if not (SALVAGE_CAPSULE_Y_MIN <= cy <= SALVAGE_CAPSULE_Y_MAX):
                continue
            cx = (bx1 + bx2) / 2.0 + (rx1 if rx1 > 0 and bx2 <= (_rx2 - rx1) + 4 else 0.0)
            matched_mat = _resolve_capsule_material_by_cx(cx)

        if matched_mat:
            if is_full_token:
                full_materials.add(matched_mat)
            elif count_val is not None:
                visible_gained[matched_mat] = max(visible_gained.get(matched_mat, 0), count_val)
        else:
            unnamed_no_bbox.append((is_full_token, count_val))

    if unnamed_no_bbox:
        remaining = [
            m
            for m in SALVAGE_NAV_SPEC.materials
            if m not in full_materials and m not in visible_gained
        ]
        for mat_name, (is_full_token, count_val) in zip(remaining, unnamed_no_bbox):
            if is_full_token:
                full_materials.add(mat_name)
            elif count_val is not None:
                visible_gained[mat_name] = count_val

    return visible_gained, full_materials


def verify_salvage_entry(ctx: CycleContext, frame: CapturedFrame) -> bool:
    """拾荒正交进场验真：干净 HUD 四锚点未命中，且顶部命中 `拾荒收` 或底部同框 `升级` + `自动`（且无 `图鉴`）。"""
    ports = require_ports(ctx)
    if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
        return False

    header_lines = ocr_roi(ctx, frame, SALVAGE_HEADER_ROI, roi_name="salvage_header")
    header_text = "".join(line.text.strip() for line in header_lines)
    if SALVAGE_HEADER_KEYWORD in header_text:
        return True

    bottom_lines = ocr_roi(ctx, frame, SALVAGE_BOTTOM_ROI, roi_name="salvage_bottom")
    bottom_text = "".join(line.text.strip() for line in bottom_lines)
    return ("升级" in bottom_text) and ("自动" in bottom_text) and ("图鉴" not in bottom_text)


def _check_salvage_center_full(ctx: CycleContext, frame: CapturedFrame) -> bool:
    center_lines = ocr_roi(ctx, frame, SALVAGE_CENTER_ROI, roi_name="salvage_center")
    center_text = "".join(line.text.strip() for line in center_lines)
    return any(kw in center_text for kw in SALVAGE_CENTER_FULL_KEYWORDS)


class IslandSalvageModule(BaseGameplayModule):
    """基地「拾荒」主动补采一等模块（`island.gather.salvage`，负责木材 / 塑料 / 碎布）。"""

    descriptor = ModuleDescriptor(
        module_id="island.gather.salvage",
        target_card="资源",
        domain="island",
        stage_slots=(StageSlot.GATHER,),
        priority=10,
    )

    def __init__(
        self,
        *,
        watermark_threshold: float = GATHER_WATERMARK_THRESHOLD,
        exit_settle_s: float = 0.6,
    ) -> None:
        self.watermark_threshold = float(watermark_threshold)
        self.exit_settle_s = max(0.0, float(exit_settle_s))

    @staticmethod
    def _is_enabled(ctx: CycleContext) -> bool:
        gather_cfg = ctx.get_config_slice("gather")
        if not isinstance(gather_cfg, Mapping):
            return False
        return bool(gather_cfg.get(SALVAGE_NAV_SPEC.config_key, False))

    def _record_skipped_run(self, ctx: CycleContext, reason: str) -> GatherSceneRun:
        run = GatherSceneRun(
            scene=SALVAGE_NAV_SPEC.scene,
            config_key=SALVAGE_NAV_SPEC.config_key,
            materials=SALVAGE_NAV_SPEC.materials,
            triggered=False,
            entered=False,
            skipped_reason=reason,
        )
        ctx.set_module_output(self.descriptor.module_id, run)
        ctx.gather_scene_runs = (
            *(r for r in ctx.gather_scene_runs if r.config_key != SALVAGE_NAV_SPEC.config_key),
            run,
        )
        return run

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        if not self._is_enabled(ctx):
            self._record_skipped_run(ctx, "switch_disabled")
            return False, "switch_disabled"

        statuses = ensure_basic_material_statuses(ctx, label_prefix="salvage")
        should_trigger, skip_reason = evaluate_scene_trigger(
            statuses,
            SALVAGE_NAV_SPEC.materials,
            watermark_threshold=self.watermark_threshold,
        )
        if not should_trigger:
            self._record_skipped_run(ctx, skip_reason)
            return False, skip_reason
        return True, ""

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage != StageSlot.GATHER:
            return None

        if not ctx.material_statuses_sampled:
            ensure_basic_material_statuses(ctx, label_prefix="salvage")

        before_statuses: dict[str, BasicMaterialStatus] = {
            mat: ctx.material_statuses[mat]
            for mat in SALVAGE_NAV_SPEC.materials
            if mat in ctx.material_statuses
        }
        working_stock = extract_free_working_stock(ctx)

        def _evaluate_salvage_frame(
            c: CycleContext,
            frame: CapturedFrame,
            *,
            check_target_met: bool,
        ) -> GatherPollDecision:
            if _check_salvage_center_full(c, frame):
                return GatherPollDecision(
                    should_stop=True,
                    stop_reason="full",
                    detail="center_return_full",
                )

            cap_lines = ocr_roi(c, frame, SALVAGE_CAPSULES_ROI, roi_name="salvage_capsules")
            visible_gained, full_mats = parse_salvage_capsules(cap_lines)

            if all(mat in full_mats for mat in SALVAGE_NAV_SPEC.materials):
                return GatherPollDecision(
                    should_stop=True,
                    stop_reason="full",
                    detail="all_three_capsules_full",
                )

            all_full = True
            all_targets_met = True
            for mat in SALVAGE_NAV_SPEC.materials:
                st = before_statuses.get(mat)
                gained_m = visible_gained.get(mat, 0)
                rsv_m = max(0, int(c.reserved_inventory.get(mat, 0)))
                if st is not None and st.owned is not None:
                    base_owned: int | None = st.owned
                elif mat in working_stock:
                    base_owned = working_stock[mat] + rsv_m
                else:
                    base_owned = None

                cap_m = st.cap if st is not None else None
                projected = (base_owned + gained_m) if base_owned is not None else None

                is_m_full = (
                    (mat in full_mats)
                    or (st is not None and st.is_full)
                    or (
                        projected is not None
                        and cap_m is not None
                        and cap_m > 0
                        and projected >= cap_m
                    )
                )
                if not is_m_full:
                    all_full = False

                if check_target_met:
                    gap_m = st.gap_demand if st is not None else 0
                    if is_m_full:
                        mat_target_ok = True
                    elif projected is not None and cap_m is not None and cap_m > 0:
                        watermark_ok = (projected / cap_m) >= self.watermark_threshold
                        gap_ok = gained_m >= gap_m if gap_m > 0 else True
                        mat_target_ok = watermark_ok and gap_ok
                    else:
                        mat_target_ok = False
                    if not mat_target_ok:
                        all_targets_met = False

            if all_full:
                return GatherPollDecision(
                    should_stop=True,
                    stop_reason="full",
                    detail="projected_all_full",
                )
            if check_target_met and all_targets_met:
                return GatherPollDecision(
                    should_stop=True,
                    stop_reason="target_met",
                    detail="salvage_target_met",
                )
            return GatherPollDecision(should_stop=False)

        def _initial_full_check(c: CycleContext, entry_frame: CapturedFrame) -> str | None:
            decision = _evaluate_salvage_frame(c, entry_frame, check_target_met=False)
            return decision.stop_reason if decision.should_stop else None

        def _poll_evaluator(
            c: CycleContext, poll_frame: CapturedFrame, _poll_idx: int
        ) -> GatherPollDecision:
            return _evaluate_salvage_frame(c, poll_frame, check_target_met=True)

        result = await run_gather_subscene(
            ctx,
            SALVAGE_NAV_SPEC,
            verify_entry=verify_salvage_entry,
            poll_evaluator=_poll_evaluator,
            initial_full_check=_initial_full_check,
            exit_settle_s=self.exit_settle_s,
        )
        ctx.set_module_output(self.descriptor.module_id, result.run)

        gained_desc = (
            "、".join(f"{k}+{v}" for k, v in result.real_gained.items() if v > 0)
            or "已完成拾荒补采"
        )
        stop_label = _STOP_REASON_LABELS.get(result.run.stop_reason, result.run.stop_reason)
        return StageModuleOutcome(
            event=StageEventContribution(
                module="资源",
                status="success",
                title=f"拾荒主动补采完成（{stop_label}）",
                desc=f"拾荒入库：{gained_desc}",
                meta={
                    "scenesEntered": list(ctx.gather_scenes_entered),
                    "gained": dict(ctx.gained_materials),
                    "salvageGained": dict(result.real_gained),
                    "salvageStopReason": result.run.stop_reason,
                    "salvagePolls": result.run.polls_executed,
                },
                priority=self.descriptor.priority,
            ),
            busy_work=True,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_out = ctx.get_module_output(self.descriptor.module_id)
        run = raw_out if isinstance(raw_out, GatherSceneRun) else None
        is_degraded = ctx.degradation.is_module_degraded(self.descriptor.module_id)
        skip_reason = (
            run.skipped_reason
            if (run is not None and run.skipped_reason)
            else ctx.skipped_modules.get(self.descriptor.module_id, "")
        )

        if is_degraded:
            deg_rec = ctx.degradation.get_degraded_module(self.descriptor.module_id)
            deg_reason = deg_rec.reason if deg_rec is not None else "拾荒模块局部降级"
            status_badge = "局部降级"
            detail_text = f"局部降级：{deg_reason}"
            latest_status = "warning"
            latest_title = "拾荒子模块已局部降级"
            latest_desc = deg_reason
        elif run is not None and run.entered:
            stop_label = _STOP_REASON_LABELS.get(run.stop_reason, run.stop_reason or "已完成")
            gained_text = (
                "、".join(f"{k}+{v}" for k, v in run.gained.items() if v > 0)
                or "无净增量"
            )
            status_badge = stop_label
            detail_text = f"{gained_text}（{run.stop_reason}）"
            latest_status = "success"
            latest_title = f"拾荒主动补采完成（{stop_label}）"
            latest_desc = f"拾荒入库：{gained_text}"
        elif skip_reason:
            skip_label = _SKIP_REASON_LABELS.get(skip_reason, skip_reason)
            status_badge = f"已跳过({skip_reason})"
            detail_text = f"{skip_label}（{skip_reason}）"
            latest_status = "info"
            latest_title = f"拾荒本轮已跳过（{skip_reason}）"
            latest_desc = f"拾荒：{skip_label}（{skip_reason}）"
        else:
            status_badge = "待巡检"
            detail_text = "待采样木材/塑料/碎布水位"
            latest_status = "info"
            latest_title = "拾荒补采子模块待命"
            latest_desc = "负责木材、塑料、碎布主动补采"

        header_stats: list[dict[str, Any]] = [
            *build_resource_card_base_header_stats(ctx, include_floater_fallback=False),
            {"label": "拾荒", "value": status_badge},
        ]
        kv_list: list[dict[str, Any]] = [
            {"label": "库存上限基准", "value": str(ctx.projection.native_stock_cap)},
            {
                "label": "淡水优先补仓水位",
                "value": str(ctx.projection.factory.fresh_water.effective_stock),
            },
            {
                "label": "本轮主动补采场景",
                "value": (
                    "、".join(ctx.gather_scenes_entered)
                    if ctx.gather_scenes_entered
                    else "未触发"
                ),
            },
            {"label": "拾荒补采", "value": detail_text},
        ]

        return CardContribution(
            card_name="资源",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            kv_list=kv_list,
            grid=build_basic_material_grid(ctx.material_statuses),
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
        )


# 兼容别名（对应收敛决议 #60 命名）
IslandGatherSalvageModule = IslandSalvageModule

__all__ = [
    "IslandGatherSalvageModule",
    "IslandSalvageModule",
    "SALVAGE_BOTTOM_ROI",
    "SALVAGE_CAPSULES_ROI",
    "SALVAGE_CAPSULE_PLASTIC_MAX_CX",
    "SALVAGE_CAPSULE_WOOD_MAX_CX",
    "SALVAGE_CAPSULE_Y_MAX",
    "SALVAGE_CAPSULE_Y_MIN",
    "SALVAGE_CENTER_FULL_KEYWORDS",
    "SALVAGE_CENTER_ROI",
    "SALVAGE_HEADER_KEYWORD",
    "SALVAGE_HEADER_ROI",
    "parse_salvage_capsules",
    "verify_salvage_entry",
]
