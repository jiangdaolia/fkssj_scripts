"""农田子包基础常量、状态键、任务描述符与配置解析（Layer 0，零子包内部依赖）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    FactProvision,
    FactRequirement,
    FactScope,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskRole,
)
from backend.engine.scheduling_projector import project_scheduling_config

FACT_FARM_PLOTS: str = "island.farm:plots"
FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
SEED_FACTORY_OFFICIAL_NAME: str = "选种厂"

_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"
_FARM_CAMERA_PAN_DONE_KEY = "_island_farm_camera_pan_done"

# 农田单块镰刀收割与种子播种快拖节拍（贴近人工快划速度：镰刀 25ms / 3 步，种子 35ms / 3 步）
FARM_SICKLE_DRAG_DURATION_S: float = 0.025
FARM_PLANT_DRAG_DURATION_S: float = 0.035
FARM_DRAG_STEPS: int = 3
FARM_POST_DRAG_SETTLE_CAP_S: float = 0.06

_FARM_LAST_FRAME_KEY = "island.farm:_last_frame"
_FARM_SKIP_GATE_KEY = "island.farm:_skip_gate_state"
_FARM_FRESH_PLANTED_META_KEY = "island.farm:_fresh_planted_meta"

FARM_COOLDOWN_NEXT_MATURE_AT_KEY = "nextMatureAt"
# 单茬作物成熟倒计时合理上限（12 小时）：防止 OCR 粘连数字（如 500 小时）污染成熟时刻
FARM_MAX_VALID_MATURE_REMAINING_S: int = 12 * 3600
# 农田单查最长休眠上限（30 分钟）：无论作物生长多久，最多隔 30 分钟必复查一次防漏收
FARM_MAX_SINGLE_CHECK_WAIT_S: int = 30 * 60
FARM_COOLDOWN_NEXT_WAKE_AT_KEY = "nextWakeAt"
FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY = "nextWakeCfgSig"

_WRONG_BUILDING_TITLE_KEYWORDS: tuple[str, ...] = (
    "装备",
    "仓库",
    "大厅",
    "英雄",
    "商店",
    "招募",
    "训练营",
    "冶炼厂",
    "研发",
    "医院",
    "码头",
    "指挥",
)

_STRATEGY_LABELS: dict[str, str] = {
    "single_pass_in_place": "单趟随收随种",
    "mixed_per_plot": "逐块精准混种",
    "single_crop_z_sweep": "同种 Z 字全扫",
    "short_circuit": "零点击短路",
}

_SEED_MODE_LABELS: dict[str, str] = {
    "reuse_fresh_fact": "复用波次工厂前置事实",
    "disabled": "独立耕种（选种厂归口工厂）",
}

# 内部收割阶段描述符（不再作为独立 BOOTSTRAP 任务注册至调度器，由原子任务 `island.farm:replant` 统一托管）
_FARM_HARVEST_DESCRIPTOR = TaskDescriptor(
    task_id="island.farm:harvest",
    display_name="农田收割",
    role=TaskRole.BOOTSTRAP,
    default_order=30,
    finish_scope=FinishScope.CYCLE,
    preemptible=True,
    watched_config_paths=(
        ("island", "farm", "enabled"),
        ("island", "farm", "harvest"),
    ),
    implemented_config_paths=(
        "island.farm.enabled",
        "island.farm.harvest",
    ),
    provides_facts=(
        FactProvision(
            fact_key=FACT_FARM_PLOTS,
            scope=FactScope.WAVE,
            description="农田空地、熟田、作物库存、红条满仓标记与台账在田产额快照",
        ),
    ),
    leaves_clean_hud=True,
)

# 农田唯一一等原子独立循环任务描述符：单次进出连续完成「收割建账 + 三模式精准补种」，
# 控制台「自动收割（island.farm.harvest）」与「开启种植（island.farm.plantingEnabled）」双开关保持联动。
_FARM_REPLANT_DESCRIPTOR = TaskDescriptor(
    task_id="island.farm:replant",
    display_name="农田收割与补种",
    role=TaskRole.PRODUCER,
    default_tier=PriorityTier.P3,
    default_order=100,
    finish_scope=FinishScope.CYCLE,
    supplies_categories=("crop",),
    preemptible=True,
    watched_config_paths=(
        ("island", "farm", "enabled"),
        ("island", "farm", "harvest"),
        ("island", "farm", "plantingEnabled"),
        ("island", "farm", "plantMode"),
        ("island", "farm", "seedFactory"),
        ("island", "farm", "cropSettings"),
        ("island", "farm", "demandPriority"),
    ),
    implemented_config_paths=(
        "island.farm.enabled",
        "island.farm.harvest",
        "island.farm.plantingEnabled",
        "island.farm.plantMode",
        "island.farm.demandPriority",
        "island.farm.cropSettings",
        "island.farm.seedFactory",
    ),
    provides_facts=(
        FactProvision(
            fact_key=FACT_FARM_PLOTS,
            scope=FactScope.WAVE,
            description="农田收割与补种原子闭环产出的空地、熟田、作物库存、红条满仓标记与台账在田产额快照",
        ),
    ),
    requires_facts=(
        FactRequirement(
            fact_key=FACT_FACTORY_SNAPSHOT,
            hard=False,
            description="同波次工厂前置事实（软依赖：新鲜时零点击复用选种厂种子库存与动态上限，缺失时自给自足读取空地托盘）",
        ),
    ),
    leaves_clean_hud=True,
)


def _post_click_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    if hasattr(ctx, "post_click_settle_s"):
        return max(0.0, float(getattr(ctx, "post_click_settle_s")))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(getattr(tuning, "post_click_settle_s", 0.0)))
    return 0.0


def _is_live_rhythm_farm(ctx: TaskExecutionContext | CycleContext) -> bool:
    """真机节奏判定：存在真实点击后 settle 且非离线 `_frames` 帧序列窗口。"""
    ports = getattr(ctx, "ports", None)
    return (
        _post_click_settle_s(ctx) > 0.0
        and ports is not None
        and not hasattr(ports.window, "_frames")
    )


def _resolve_projection_farm(ctx_or_view: Any) -> Any:
    proj = getattr(ctx_or_view, "projection", None)
    if proj is not None:
        return proj
    cfg = getattr(ctx_or_view, "desired_config", None)
    return project_scheduling_config(cfg or {})


def _resolve_farm_cfg(ctx_or_view: Any) -> Any:
    return _resolve_projection_farm(ctx_or_view).farm


__all__ = [
    "FACT_FACTORY_SNAPSHOT",
    "FACT_FARM_PLOTS",
    "FARM_COOLDOWN_NEXT_MATURE_AT_KEY",
    "FARM_COOLDOWN_NEXT_WAKE_AT_KEY",
    "FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY",
    "FARM_DRAG_STEPS",
    "FARM_MAX_SINGLE_CHECK_WAIT_S",
    "FARM_MAX_VALID_MATURE_REMAINING_S",
    "FARM_PLANT_DRAG_DURATION_S",
    "FARM_POST_DRAG_SETTLE_CAP_S",
    "FARM_SICKLE_DRAG_DURATION_S",
    "SEED_FACTORY_OFFICIAL_NAME",
    "_FARM_CAMERA_PAN_DONE_KEY",
    "_FARM_FRESH_PLANTED_META_KEY",
    "_FARM_HARVEST_DESCRIPTOR",
    "_FARM_LAST_FRAME_KEY",
    "_FARM_REPLANT_DESCRIPTOR",
    "_FARM_SKIP_GATE_KEY",
    "_SEED_MODE_LABELS",
    "_STAGE1_CAMERA_RESET_KEY",
    "_STRATEGY_LABELS",
    "_WRONG_BUILDING_TITLE_KEYWORDS",
    "_is_live_rhythm_farm",
    "_post_click_settle_s",
    "_resolve_farm_cfg",
    "_resolve_projection_farm",
]
