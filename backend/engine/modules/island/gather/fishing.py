"""钓鱼主动补采一等玩法模块（`island.gather.fishing`，Ticket #63 / ADR-0009）。

职责边界：
- 挂载于 `StageSlot.GATHER`（`priority=20`），负责鱼类基础原料；
- `should_run(ctx)` 优先检查 `gather.fishing` 开关（关闭零截屏跳过 `switch_disabled`），
  再幂等懒加载共享 7 行基础原料水位（`ensure_basic_material_statuses`）并按满仓或 `>= 80%` 且无缺口决定是否触发；
- 经 4 步零冲突导航固定走「资源储量」第 1 行鱼左中安全点 `(720, 444)` 与居中钓鱼椅右圆钮 `(520, 1008)` 进入子场景；
- 以底部 ROI `(420, 1450, 860, 1600)` 同时命中 `图鉴` 与 `自动` 且干净 HUD 四锚点未命中作为 `entered=True` 硬门槛（顶部无标题）；
- 第 0 秒满仓短路 + `250 ms MAD` 齿轮旋转判别：若单次点击 `自动` 后复测仍 `MAD < 3.0` 且中央常驻 `甩杆`
  （进场瞬间被动产出满仓），判定正常 `stop_reason="full"` 撤回而不触发局部降级；
- 每 60 秒截帧读取左上角纯数字区 ROI `(88, 132, 205, 182)`（避开鱼头图标误识）追踪单调累计鱼获，
  满足预计满仓、达标（`>= 80%` 且补齐 `gap_demand`）、或「齿轮停转（`250 ms MAD < 1.5`）+ 中央 ROI
  `(340, 1200, 540, 1315)` 常驻 `甩杆`」或 300 秒驻留上限时，统一走左下红返回 `(65, 1515)` 撤回
  （一步直退且兼容门禁兜底），并在干净 HUD 门禁通过后零点击复采真实库存差额回写。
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
    FISHING_NAV_SPEC,
    BaseActiveGatherModule,
    GatherPollDecision,
    GatherSubsceneCallbacks,
    measure_auto_gear_mad,
)
from backend.engine.pipeline_types import BasicMaterialStatus
from backend.vision.ports import CapturedFrame, OcrLine

# 钓鱼子场景专属视觉 ROI（894×1674 基准坐标系）
FISHING_BOTTOM_ROI: tuple[int, int, int, int] = (420, 1450, 860, 1600)
FISHING_FISH_COUNT_ROI: tuple[int, int, int, int] = (88, 132, 205, 182)
FISHING_CAST_BTN_ROI: tuple[int, int, int, int] = (340, 1200, 540, 1315)
FISHING_GEAR_STOPPED_MAD_THRESHOLD: float = 1.5


def parse_fishing_fish_count(lines: list[OcrLine]) -> tuple[int | None, bool]:
    """解析钓鱼左上角纯数字区 ROI `(88, 132, 205, 182)` 的累计鱼获，过滤鱼头图标噪点（如 `'1◎'` / `'TO'`）。"""
    best_count: int | None = None
    is_full_text = False

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if "满仓" in txt or "已满" in txt:
            is_full_text = True
            continue
        val = extract_clean_integer_token(
            txt,
            reject_markers=("小时", ":", "：", "◎"),
            reject_ascii_letters=True,
        )
        if val is None:
            continue
        best_count = val if best_count is None else max(best_count, val)

    return best_count, is_full_text


def verify_fishing_entry(ctx: CycleContext, frame: CapturedFrame) -> bool:
    """钓鱼正交进场验真：干净 HUD 四锚点未命中，且底部 ROI `(420, 1450, 860, 1600)` 同时命中 `图鉴` 与 `自动`。"""
    ports = require_ports(ctx)
    if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
        return False

    bottom_lines = ocr_roi(ctx, frame, FISHING_BOTTOM_ROI, roi_name="fishing_bottom")
    bottom_text = "".join(line.text.strip() for line in bottom_lines)
    return ("图鉴" in bottom_text) and ("自动" in bottom_text)


def _read_fishing_cast_signals(ctx: CycleContext, frame: CapturedFrame) -> tuple[bool, bool]:
    """读取中央 ROI `(340, 1200, 540, 1315)`，返回 `(has_cast_prompt, has_explicit_full)`。"""
    cast_lines = ocr_roi(ctx, frame, FISHING_CAST_BTN_ROI, roi_name="fishing_cast_btn")
    cast_text = "".join(line.text.strip() for line in cast_lines)
    has_cast = "甩杆" in cast_text
    has_full = ("满仓" in cast_text) or ("已满" in cast_text)
    return has_cast, has_full


class IslandFishingModule(BaseActiveGatherModule):
    """基地「钓鱼」主动补采一等模块（`island.gather.fishing`，负责鱼类基础原料）。"""

    descriptor = ModuleDescriptor(
        module_id="island.gather.fishing",
        target_card="资源",
        domain="island",
        stage_slots=(StageSlot.GATHER,),
        priority=20,
    )
    tasks: tuple[TaskDescriptor, ...] = (
        TaskDescriptor(
            task_id="island.gather.fishing:collect",
            display_name="钓鱼主动补采",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=110,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=True,
            supplies_categories=("gatherable",),
            gather_method="钓鱼",
            supplies_items=("鱼",),
            preemptible=True,
            min_dwell_s=15.0,
            idle_fill_before_quiescence=True,
        ),
    )
    nav_spec = FISHING_NAV_SPEC

    def _build_subscene_callbacks(
        self,
        ctx: CycleContext,
        *,
        full_only_mode: bool = False,
    ) -> GatherSubsceneCallbacks:
        fish_status: BasicMaterialStatus | None = ctx.material_statuses.get("鱼")
        working_stock = extract_free_working_stock(ctx)
        rsv_fish = max(0, int(ctx.reserved_inventory.get("鱼", 0)))
        if fish_status is not None and fish_status.owned is not None:
            base_owned: int | None = fish_status.owned
        elif "鱼" in working_stock:
            base_owned = working_stock["鱼"] + rsv_fish
        else:
            base_owned = None

        fish_cap: int | None = fish_status.cap if fish_status is not None else None
        fish_gap: int = fish_status.gap_demand if fish_status is not None else 0
        monotonic_state = {"max_gained": 0}

        def _check_count_and_full_projection(
            c: CycleContext,
            frame: CapturedFrame,
        ) -> GatherPollDecision:
            count_lines = ocr_roi(
                c, frame, FISHING_FISH_COUNT_ROI, roi_name="fishing_fish_count"
            )
            parsed_count, is_full_text = parse_fishing_fish_count(count_lines)
            if parsed_count is not None:
                monotonic_state["max_gained"] = max(
                    monotonic_state["max_gained"], parsed_count
                )
            if is_full_text:
                return GatherPollDecision(
                    should_stop=True,
                    stop_reason="full",
                    detail="fish_count_full_text",
                )

            gained_now = monotonic_state["max_gained"]
            if base_owned is not None and fish_cap is not None and fish_cap > 0:
                projected = base_owned + gained_now
                if projected >= fish_cap:
                    return GatherPollDecision(
                        should_stop=True,
                        stop_reason="full",
                        detail=f"projected_full={projected}/{fish_cap}",
                    )
            return GatherPollDecision(should_stop=False)

        def _evaluate_target_met() -> GatherPollDecision:
            gained_now = monotonic_state["max_gained"]
            if base_owned is not None and fish_cap is not None and fish_cap > 0:
                projected = base_owned + gained_now
                watermark_ok = (projected / fish_cap) >= self.watermark_threshold
                gap_ok = gained_now >= fish_gap if fish_gap > 0 else True
                if watermark_ok and gap_ok:
                    return GatherPollDecision(
                        should_stop=True,
                        stop_reason="target_met",
                        detail=f"target_met={projected}/{fish_cap}",
                    )
            return GatherPollDecision(should_stop=False)

        def _initial_full_check(c: CycleContext, entry_frame: CapturedFrame) -> str | None:
            decision = _check_count_and_full_projection(c, entry_frame)
            if decision.should_stop:
                return decision.stop_reason
            _has_cast, has_full = _read_fishing_cast_signals(c, entry_frame)
            if has_full:
                return "full"
            return None

        def _post_retry_full_check(
            c: CycleContext, recheck_frame: CapturedFrame
        ) -> str | None:
            """单次点击自动后复测仍 MAD < 3.0：若中央常驻「甩杆」或满仓信号，则按正常满仓退出而不降级。"""
            decision = _check_count_and_full_projection(c, recheck_frame)
            if decision.should_stop:
                return decision.stop_reason
            has_cast, has_full = _read_fishing_cast_signals(c, recheck_frame)
            if has_cast or has_full:
                return "full"
            return None

        def _poll_evaluator(
            c: CycleContext, poll_frame: CapturedFrame, _poll_idx: int
        ) -> GatherPollDecision:
            # 1. 先检查计数区的明确满仓与预计满仓（并更新单调累计鱼获）
            full_count_decision = _check_count_and_full_projection(c, poll_frame)
            if full_count_decision.should_stop:
                return full_count_decision

            # 2. 检查中央满仓 / 齿轮停转 (MAD < 1.5) + 常驻「甩杆」（优先于 target_met，避免被动产出满仓被误归为达标）
            has_cast, has_full = _read_fishing_cast_signals(c, poll_frame)
            if has_full:
                return GatherPollDecision(
                    should_stop=True,
                    stop_reason="full",
                    detail="center_explicit_full",
                )
            if has_cast:
                mad, _f1, f2 = measure_auto_gear_mad(c, first_frame=poll_frame)
                if mad < FISHING_GEAR_STOPPED_MAD_THRESHOLD:
                    has_cast_f2, has_full_f2 = _read_fishing_cast_signals(c, f2)
                    if has_cast_f2 or has_full_f2:
                        return GatherPollDecision(
                            should_stop=True,
                            stop_reason="full",
                            detail=f"gear_stopped_mad={mad:.2f}_persistent_cast",
                        )

            # 3. 非满仓时：新版扁平调度单趟统一补满（废除 <80% target_met）；旧 7 阶段过渡保留 target_met
            if full_only_mode:
                return GatherPollDecision(should_stop=False)
            return _evaluate_target_met()

        return GatherSubsceneCallbacks(
            verify_entry=verify_fishing_entry,
            poll_evaluator=_poll_evaluator,
            initial_full_check=_initial_full_check,
            post_retry_full_check=_post_retry_full_check,
        )


__all__ = [
    "FISHING_BOTTOM_ROI",
    "FISHING_CAST_BTN_ROI",
    "FISHING_FISH_COUNT_ROI",
    "FISHING_GEAR_STOPPED_MAD_THRESHOLD",
    "IslandFishingModule",
    "parse_fishing_fish_count",
    "verify_fishing_entry",
]
