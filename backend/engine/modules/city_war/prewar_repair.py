"""城战前（19:45）大世界舰队满血维修自治任务（`cityWar.core:prewar_repair`）。

实机标定（894×1674，夹具 `data/runtime-artifacts/fixtures/fleet_repair_live/`）：
- 大世界左下角三支舰队肖像：`(65, 1365)` / `(195, 1365)` / `(314, 1365)`；
- 点肖像后地图居中出现「查看」圆钮：`(447, 955)`；
- 舰队详情弹窗内出现普通汽油「维修」蓝钮（实机 bbox `x=[323..570], y=[1207..1296]`）时，
  点击上沿安全点 `(446, 1210)`（严格 `< shortage_modal_buy_diamond y1=1215`，零命中黑名单、零钻石加速）；
- 复采帧核验出现「正在维修中」/「停止维修」作为正交证据，随后点击左侧空白 `(25, 800)` 关闭详情并切回基地。
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
from typing import Any

from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.city_war.loop_logic import (
    is_within_prewar_repair_window,
    next_prewar_repair_window_start_ms,
    resolve_enabled_fleet_indices,
)
from backend.engine.modules.world import _io
from backend.engine.modules.world.navigator import WorldNavigator
from backend.vision.ports import CapturedFrame

CITY_WAR_PREWAR_REPAIR_TASK_ID = "cityWar.core:prewar_repair"
CITY_WAR_MODULE_ID = "cityWar.core"
CITY_WAR_TARGET_CARD = "世界"

logger = logging.getLogger(__name__)

# 实机标定坐标（894×1674 基准坐标系，全部零命中黑名单）
WORLD_FLEET_PORTRAIT_PTS: tuple[tuple[float, float], ...] = (
    (65.0, 1365.0),
    (195.0, 1365.0),
    (314.0, 1365.0),
)
WORLD_FLEET_VIEW_BTN_PT: tuple[float, float] = (447.0, 955.0)
FLEET_DETAIL_OCR_ROI: tuple[int, int, int, int] = (200, 410, 740, 1320)
FLEET_DETAIL_AFTER_OCR_ROI: tuple[int, int, int, int] = (200, 900, 740, 1320)
# 蓝色「维修」按钮上沿安全点（bbox y=[1207..1296]，严格避开 shortage_modal_buy_diamond y1=1215）
FLEET_DETAIL_REPAIR_SAFE_PT: tuple[float, float] = (446.0, 1210.0)
FLEET_DETAIL_SAFE_DISMISS_PT: tuple[float, float] = (25.0, 800.0)


def _fleet_cfg(source: Any) -> Mapping[str, Any]:
    if isinstance(source, EligibilityView):
        raw = source.get_config_slice("world", "fleet", default={})
    elif isinstance(source, TaskExecutionContext):
        raw = source.get_config_slice("world", "fleet", default={})
    else:
        raw = {}
    return raw if isinstance(raw, Mapping) else {}


def _city_war_cfg(source: Any) -> Mapping[str, Any]:
    if isinstance(source, EligibilityView):
        raw = source.get_config_slice("world", "cityWar", default={})
    elif isinstance(source, TaskExecutionContext):
        raw = source.get_config_slice("world", "cityWar", default={})
    else:
        raw = {}
    return raw if isinstance(raw, Mapping) else {}


def is_prewar_repair_enabled(source: Any) -> bool:
    """城战前满血维修开关：`world.fleet.repair` 与 `world.cityWar.enabled` 均开启且至少启用 1 支舰队。"""
    fleet = _fleet_cfg(source)
    cw = _city_war_cfg(source)
    if not bool(fleet.get("repair", True)):
        return False
    if not bool(cw.get("enabled", False)):
        return False
    return bool(resolve_enabled_fleet_indices(cw))


class CityWarPrewarRepairTask(BaseAutonomousTask):
    """每日 19:45 城战前大世界舰队满血维修自治任务（只要出现普通维修按钮即花汽油修满）。"""

    descriptor = TaskDescriptor(
        task_id=CITY_WAR_PREWAR_REPAIR_TASK_ID,
        display_name="城战前舰队满血维修",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=2,
        priority_group="cityWar.core:battle",
        finish_scope=FinishScope.DAILY,
        leaves_clean_hud=True,
        implemented_config_paths=(
            "world.fleet.repair",
            "world.cityWar.enabled",
            "world.cityWar.fleets.0.enabled",
            "world.cityWar.fleets.1.enabled",
            "world.cityWar.fleets.2.enabled",
        ),
    )

    def __init__(self, *, navigator: WorldNavigator | None = None) -> None:
        self._nav = navigator or WorldNavigator()

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_prewar_repair_enabled(view):
            return TaskEligibility.disabled("未启用自动维修或城战舰队")
        if not is_within_prewar_repair_window(view.now_ms):
            return TaskEligibility.waiting_schedule(
                next_prewar_repair_window_start_ms(view.now_ms),
                reason="等待每日 19:45 城战前舰队满血维修窗口",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def enter(
        self, ctx: TaskExecutionContext, *, session: Any = None
    ) -> EntryVerificationResult:
        _ = session
        return self._nav.enter_world_map(ctx).result

    def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult | None = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        cw = _city_war_cfg(ctx)
        enabled_fleets = resolve_enabled_fleet_indices(cw)
        if not enabled_fleets:
            return TaskExecutionDraft.waiting_schedule(
                next_prewar_repair_window_start_ms(ctx.now_ms()),
                persistent=True,
                verified_noop=True,
                verified_noop_reason="未启用城战舰队",
            )

        repaired_fleets: list[int] = []
        full_fleets: list[int] = []
        evidences: list[ActionEvidence] = []

        for idx in enabled_fleets:
            _io.raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return TaskExecutionDraft.preempted(
                    claimed_made_progress=bool(repaired_fleets),
                    action_evidences=tuple(evidences),
                )
            if idx < 0 or idx >= len(WORLD_FLEET_PORTRAIT_PTS):
                continue

            _io.click(
                ctx,
                WORLD_FLEET_PORTRAIT_PTS[idx],
                label=f"city_war_prewar:select_fleet_{idx + 1}",
            )
            _io.click(
                ctx,
                WORLD_FLEET_VIEW_BTN_PT,
                label=f"city_war_prewar:view_fleet_{idx + 1}",
            )
            detail_frame = _io.capture(ctx)
            lines = _io.ocr_lines(
                ctx,
                detail_frame,
                FLEET_DETAIL_OCR_ROI,
                roi_name=f"prewar_fleet_{idx + 1}_detail",
            )
            texts = [ln.compact for ln in lines]
            has_detail = any("耐久度" in t for t in texts)
            has_repair_btn = any(t == "维修" for t in texts)
            already_repairing = any("正在维修" in t or "加速" in t for t in texts)

            if has_detail and has_repair_btn and not already_repairing:
                _io.click(
                    ctx,
                    FLEET_DETAIL_REPAIR_SAFE_PT,
                    label=f"city_war_prewar:repair_fleet_{idx + 1}",
                )
                after_frame = _io.capture(ctx)
                after_lines = _io.ocr_lines(
                    ctx,
                    after_frame,
                    FLEET_DETAIL_AFTER_OCR_ROI,
                    roi_name=f"prewar_fleet_{idx + 1}_after",
                )
                after_texts = [ln.compact for ln in after_lines]
                verified_repairing = any(
                    "正在维修" in t or "停止维修" in t or "亭止维修" in t
                    for t in after_texts
                )
                if verified_repairing:
                    repaired_fleets.append(idx + 1)
                    evidences.append(
                        ActionEvidence(
                            kind="city_war_prewar_repair",
                            summary=f"城战前启动舰队 {idx + 1} 普通汽油满血维修",
                            before="damaged_idle",
                            after="repairing",
                            verified=True,
                            frame_id=after_frame.frame_id,
                        )
                    )
            elif has_detail:
                full_fleets.append(idx + 1)

            if has_detail:
                _io.click(
                    ctx,
                    FLEET_DETAIL_SAFE_DISMISS_PT,
                    label=f"city_war_prewar:close_fleet_{idx + 1}",
                )

        if repaired_fleets:
            summary = f"19:45 城战前满血维修：已启动舰队 {repaired_fleets} 普通维修" + (
                f"（舰队 {full_fleets} 已满血）" if full_fleets else ""
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=tuple(evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="prewar_repair_daily_done",
                    observed_text=summary,
                    remaining=0,
                    verified_on_target=True,
                ),
                event=TaskEventContribution(
                    module=CITY_WAR_TARGET_CARD,
                    title="城战前舰队满血维修完成",
                    desc=summary,
                    status="success",
                ),
            )

        summary = "19:45 城战前巡检：所选舰队均已满血或正在维修中，无需额外操作"
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.DAILY,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="prewar_fleets_already_full",
            daily_exhaustion=DailyExhaustionEvidence(
                kind="prewar_repair_daily_done",
                observed_text=summary,
                remaining=0,
                verified_on_target=True,
            ),
            event=TaskEventContribution(
                module=CITY_WAR_TARGET_CARD,
                title="城战前舰队状态巡检完成",
                desc=summary,
                status="info",
            ),
        )

    def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        cur: CapturedFrame = _io.capture(ctx)
        lines = _io.ocr_lines(
            ctx, cur, FLEET_DETAIL_OCR_ROI, roi_name="prewar_withdraw_detail_check"
        )
        if any("耐久度" in ln.compact for ln in lines):
            _io.click(
                ctx,
                FLEET_DETAIL_SAFE_DISMISS_PT,
                label="city_war_prewar:withdraw_close_detail",
            )
        self._nav.withdraw(ctx)


__all__ = [
    "CITY_WAR_PREWAR_REPAIR_TASK_ID",
    "CityWarPrewarRepairTask",
    "FLEET_DETAIL_REPAIR_SAFE_PT",
    "FLEET_DETAIL_SAFE_DISMISS_PT",
    "WORLD_FLEET_PORTRAIT_PTS",
    "WORLD_FLEET_VIEW_BTN_PT",
    "is_prewar_repair_enabled",
]
