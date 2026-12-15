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

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    StageSlot,
    TaskDescriptor,
    TaskRole,
)
from backend.engine.modules.island._supply_helpers import (
    extract_free_working_stock,
    ocr_roi,
    require_ports,
)
from backend.engine.modules.island.gather.materials import (
    extract_clean_integer_token,
)
from backend.engine.modules.island.gather.subscene import (
    SALVAGE_NAV_SPEC,
    BaseActiveGatherModule,
    GatherPollDecision,
    GatherSubsceneCallbacks,
)
from backend.engine.pipeline_types import BasicMaterialStatus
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


def _resolve_capsule_material_by_cx(cx: float) -> str:
    if cx < SALVAGE_CAPSULE_WOOD_MAX_CX:
        return "木材"
    if cx <= SALVAGE_CAPSULE_PLASTIC_MAX_CX:
        return "塑料"
    return "碎布"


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
        count_val = None if is_full_token else extract_clean_integer_token(txt)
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


class IslandSalvageModule(BaseActiveGatherModule):
    """基地「拾荒」主动补采一等模块（`island.gather.salvage`，负责木材 / 塑料 / 碎布）。"""

    descriptor = ModuleDescriptor(
        module_id="island.gather.salvage",
        target_card="资源",
        domain="island",
        stage_slots=(StageSlot.GATHER,),
        priority=10,
    )
    tasks: tuple[TaskDescriptor, ...] = (
        TaskDescriptor(
            task_id="island.gather.salvage:collect",
            display_name="拾荒主动补采",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=100,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=True,
            supplies_categories=("gatherable",),
            gather_method="拾荒",
            supplies_items=("木材", "塑料", "碎布"),
            preemptible=True,
            min_dwell_s=15.0,
            idle_fill_before_quiescence=True,
        ),
    )
    nav_spec = SALVAGE_NAV_SPEC

    def _build_subscene_callbacks(
        self,
        ctx: CycleContext,
        *,
        full_only_mode: bool = False,
    ) -> GatherSubsceneCallbacks:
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
            return _evaluate_salvage_frame(
                c, poll_frame, check_target_met=(not full_only_mode)
            )

        return GatherSubsceneCallbacks(
            verify_entry=verify_salvage_entry,
            poll_evaluator=_poll_evaluator,
            initial_full_check=_initial_full_check,
        )


__all__ = [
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
