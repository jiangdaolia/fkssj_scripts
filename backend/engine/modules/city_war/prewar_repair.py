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
from backend.engine.shared.world_fleet.fleet_repair import (
    FLEET_DETAIL_REPAIR_SAFE_PT,
    FLEET_DETAIL_SAFE_DISMISS_PT,
    WORLD_FLEET_PORTRAIT_PTS,
    WORLD_FLEET_VIEW_BTN_PT,
    close_world_fleet_detail_if_open,
    repair_world_fleets_on_map,
)
from backend.engine.shared.world_fleet.navigator import WorldNavigator

CITY_WAR_PREWAR_REPAIR_TASK_ID = "cityWar.core:prewar_repair"
CITY_WAR_MODULE_ID = "cityWar.core"
CITY_WAR_TARGET_CARD = "世界"

logger = logging.getLogger(__name__)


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

        batch = repair_world_fleets_on_map(
            ctx,
            enabled_fleets,
            label_prefix="city_war_prewar",
            evidence_kind="city_war_prewar_repair",
            evidence_summary_prefix="城战前",
        )
        if batch.preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=bool(batch.repaired_fleets),
                action_evidences=batch.evidences,
            )

        repaired_fleets = list(batch.repaired_fleets)
        full_fleets = list(batch.full_fleets)
        evidences = list(batch.evidences)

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
        close_world_fleet_detail_if_open(
            ctx,
            label="city_war_prewar:withdraw_close_detail",
            roi_name="prewar_withdraw_detail_check",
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
