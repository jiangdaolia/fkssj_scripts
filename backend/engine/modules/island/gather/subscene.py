"""基地主动补采子场景公共驱动薄门面（`island.gather.subscene`，Spec #330 / #353）。

内部严格单向三层拆分：
- `subscene_nav.py`：4 步进场导航、80% 低水位补采滞回门槛、红返回与结算层退出；
- `subscene_polling.py`：250ms MAD 双帧齿轮旋转判别、共享低频轮询循环与一站式子场景执行；
- `subscene_task.py`：`ActiveGatherTaskUnit` 自治任务契约与 `BaseActiveGatherModule` 模块基类。

本文件保持既有 `backend.engine.modules.island.gather.subscene` 全部公开导出完全兼容。
"""

from __future__ import annotations

from backend.engine.modules.island.gather.subscene_nav import (
    CENTERED_FACILITY_PT,
    DEFAULT_GATHER_EXIT_SETTLE_S,
    DEFAULT_GATHER_STOP_REASON_LABELS,
    DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    DIVING_NAV_SPEC,
    FISHING_NAV_SPEC,
    GATHER_SETTLEMENT_DISMISS_PT,
    GATHER_SETTLEMENT_KEYWORDS,
    GATHER_SUBSCENE_RED_BACK_PT,
    GO_GET_BTN_ROI,
    GO_GET_FIRST_ROW_PT,
    GO_GET_TITLE_ROI,
    MAX_GATHER_SETTLEMENT_DISMISS_CLICKS,
    SALVAGE_NAV_SPEC,
    EntryVerifier,
    FullCheckCallback,
    GatherModuleDegradedError,
    GatherPollDecision,
    GatherSubsceneCallbacks,
    GatherSubsceneNavSpec,
    PollEvaluator,
    exit_gather_subscene_to_clean_hud,
    navigate_for_unit_entry,
    navigate_to_gather_subscene,
    poll_and_dismiss_gather_settlement,
    should_trigger_gather_for_spec,
)
from backend.engine.modules.island.gather.subscene_polling import (
    DEFAULT_GATHER_ENTRY_STABILIZE_S,
    DEFAULT_GATHER_MAX_DWELL_S,
    DEFAULT_GATHER_POLL_INTERVAL_S,
    GATHER_AUTO_CONSECUTIVE_FAILURES_KEY,
    GATHER_AUTO_GEAR_ROI,
    GATHER_AUTO_TOGGLE_PT,
    GATHER_GEAR_SAMPLE_INTERVAL_S,
    GATHER_GEAR_SPIN_MAD_THRESHOLD,
    GATHER_MAX_DWELL_S_PARAM,
    GATHER_POLL_INTERVAL_S_PARAM,
    GATHER_TRIGGER_RATIO_THRESHOLD_PARAM,
    GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES,
    GATHER_VERIFY_HUD_ON_RETURN_PARAM,
    AutoToggleOutcome,
    GatherPollLoopOutcome,
    GatherSubsceneExecutionResult,
    compute_roi_mad,
    ensure_subscene_auto_enabled,
    measure_auto_gear_mad,
    resolve_gather_max_dwell_s,
    resolve_gather_poll_interval_s,
    resolve_verify_hud_on_gather_return,
    run_gather_poll_loop,
    run_gather_subscene,
)
from backend.engine.modules.island.gather.subscene_task import (
    ActiveGatherTaskUnit,
    BaseActiveGatherModule,
)

# 兼容既有回归测试对结算轮询 helper 的直接导入
_poll_and_dismiss_gather_settlement = poll_and_dismiss_gather_settlement
_navigate_for_unit_entry = navigate_for_unit_entry

__all__ = [
    "ActiveGatherTaskUnit",
    "AutoToggleOutcome",
    "BaseActiveGatherModule",
    "CENTERED_FACILITY_PT",
    "DEFAULT_GATHER_ENTRY_STABILIZE_S",
    "DEFAULT_GATHER_EXIT_SETTLE_S",
    "DEFAULT_GATHER_MAX_DWELL_S",
    "DEFAULT_GATHER_POLL_INTERVAL_S",
    "DEFAULT_GATHER_STOP_REASON_LABELS",
    "DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD",
    "DIVING_NAV_SPEC",
    "EntryVerifier",
    "FISHING_NAV_SPEC",
    "FullCheckCallback",
    "GATHER_AUTO_CONSECUTIVE_FAILURES_KEY",
    "GATHER_AUTO_GEAR_ROI",
    "GATHER_AUTO_TOGGLE_PT",
    "GATHER_GEAR_SAMPLE_INTERVAL_S",
    "GATHER_GEAR_SPIN_MAD_THRESHOLD",
    "GATHER_MAX_DWELL_S_PARAM",
    "GATHER_POLL_INTERVAL_S_PARAM",
    "GATHER_SETTLEMENT_DISMISS_PT",
    "GATHER_SETTLEMENT_KEYWORDS",
    "GATHER_SUBSCENE_RED_BACK_PT",
    "GATHER_TRIGGER_RATIO_THRESHOLD_PARAM",
    "GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES",
    "GATHER_VERIFY_HUD_ON_RETURN_PARAM",
    "GO_GET_BTN_ROI",
    "GO_GET_FIRST_ROW_PT",
    "GO_GET_TITLE_ROI",
    "GatherModuleDegradedError",
    "GatherPollDecision",
    "GatherPollLoopOutcome",
    "GatherSubsceneCallbacks",
    "GatherSubsceneExecutionResult",
    "GatherSubsceneNavSpec",
    "MAX_GATHER_SETTLEMENT_DISMISS_CLICKS",
    "PollEvaluator",
    "SALVAGE_NAV_SPEC",
    "compute_roi_mad",
    "ensure_subscene_auto_enabled",
    "exit_gather_subscene_to_clean_hud",
    "measure_auto_gear_mad",
    "navigate_for_unit_entry",
    "navigate_to_gather_subscene",
    "poll_and_dismiss_gather_settlement",
    "resolve_gather_max_dwell_s",
    "resolve_gather_poll_interval_s",
    "resolve_verify_hud_on_gather_return",
    "run_gather_poll_loop",
    "run_gather_subscene",
    "should_trigger_gather_for_spec",
]
