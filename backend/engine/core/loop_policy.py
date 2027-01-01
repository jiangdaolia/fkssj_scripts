"""单模块独立循环策略与默认模块白名单定义（ADR-0024 / ADR-0025 / ADR-0039）。

本模块属于调度内核纯策略层（`backend/engine/core/`），严禁导入任何具体玩法业务模块实现，
仅维护通用模块/任务白名单常量与 `CycleLoopPolicy` 工厂函数。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from backend.engine.core.contracts import CycleLoopPolicy
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS

DEFAULT_LOOP_FALLBACK_COOLDOWN_S: float = 300.0
DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD: float = (
    0.80  # 工厂后置基础原料采补占比触发门槛（严格 < 80%）
)
GATHER_TRIGGER_RATIO_THRESHOLD_PARAM_KEY: str = "island.gather.trigger_ratio_threshold"

# 声明式全量装配默认排除集（排除硬编码坐标的资源收集器及非默认放行的每日校准建账任务）
DEFAULT_EXCLUDED_TASK_IDS: tuple[str, ...] = (
    "island.basic:calibration",
    "island.building:collector",
)

# 基地核心经济基础白名单（农作物 + 生产建筑 + 工厂后置三类基础原料补采）
CORE_ECONOMY_ALLOWED_MODULE_IDS: tuple[str, ...] = (
    "island.farm",
    "island.factory",
    "island.gather.salvage",
    "island.gather.fishing",
    "island.gather.diving",
)

# 5 个常驻激励广告自治模块（ADR-0023）：控制台默认放行，受 `welfare.rewardedAd.enabled` 与当日 `DAILY` 持久化门控
REWARDED_AD_ALLOWED_MODULE_IDS: tuple[str, ...] = (
    "welfare.adShop",
    "hero.adRecruit",
    "antique.adRecruit",
    "battle.trial.adSweep",
    "battle.stage.adAfk",
)

# 博物馆 4 小时循环探宝派遣模块：受 `island.museum.enabled` 与 4h/返航倒计时持久化冷却门控
MUSEUM_ALLOWED_MODULE_IDS: tuple[str, ...] = ("island.museum",)

# 装备厂自动领取与自动打造模块：受 `island.equip.enabled` 与实测锻造倒计时持久化冷却门控
EQUIP_ALLOWED_MODULE_IDS: tuple[str, ...] = ("island.equip",)

# 海兽培育室一期自动领取、自动培育与每日养一只模块：受 `island.pet.enabled` 与最短槽位倒计时持久化冷却门控
PET_BREED_ALLOWED_MODULE_IDS: tuple[str, ...] = ("island.pet.breed",)

# 搁浅的货轮一期抢船模块：受 `world.treasureLoot.enabled` 与刷新/整点倒计时持久化冷却门控
TREASURE_LOOT_ALLOWED_MODULE_IDS: tuple[str, ...] = ("world.treasureLoot",)

# 家园工坊 10 小时固定持久化周期模块（ADR-0032）：受 `island.homeland.enabled && workshop.enabled` 与 10h 持久化冷却门控
HOMELAND_ALLOWED_MODULE_IDS: tuple[str, ...] = ("island.homeland",)

# 联盟情报循环模块（ADR-0013 / ADR-0025）：受 `world.radar.enabled` 与带正向随机抖动的刷新周期持久化冷却门控
RADAR_ALLOWED_MODULE_IDS: tuple[str, ...] = ("world.radar",)

# 基地外海漂浮物 3 小时环海平移打捞模块（ADR-0033）：受 `gather.floater` 与 3h 持久化冷却门控
FLOATER_ALLOWED_MODULE_IDS: tuple[str, ...] = ("island.floater",)

# 城战自动出征与在线宝箱模块：受 `world.cityWar.enabled`、`online` / 舰队开关与 20:00–21:00 时间窗门控
CITY_WAR_ALLOWED_MODULE_IDS: tuple[str, ...] = ("cityWar.core",)

# 英雄 & 藏品纯免费倒计时领取模块：受各自纯免费开关与实测倒计时持久化冷却门控（Issue #196）
FREE_RECRUIT_ALLOWED_MODULE_IDS: tuple[str, ...] = (
    "hero.recruit",
    "antique.recruit",
)

# 藏品核心培养模块（零万能碎片升星/激活 + 周三小步迭代省券闭环，ADR-0037 / Issue #322）
ANTIQUE_CORE_ALLOWED_MODULE_IDS: tuple[str, ...] = ("antique.core",)

# 英雄自动升星与周日英雄培育模块：受 `hero.starUp` 与周活动日门控/持久化冷却门控（Issue #321）
HERO_GROWTH_ALLOWED_MODULE_IDS: tuple[str, ...] = ("hero.growth",)

# 竞技场定时扫荡（每 9 小时扫荡完所有挑战券）：受 `battle.arena.enabled && battle.arena.sweep` 门控
ARENA_ALLOWED_MODULE_IDS: tuple[str, ...] = ("battle.arena",)

# 跨服积分赛挂机奖励（5h±20% 固定周期冷却）：受 `battle.league.enabled && battle.league.hangupReward` 门控
LEAGUE_ALLOWED_MODULE_IDS: tuple[str, ...] = ("battle.league",)

# 主线闯关免费挂机奖励（5h±20% 固定周期冷却）：按任务级白名单放行
STAGE_AFK_ALLOWED_TASK_IDS: tuple[str, ...] = ("welfare.daily:idle_chest",)

# 试炼副本纯免费扫荡模块：受 `battle.trial.enabled` 与每日 `FinishScope.DAILY` 持久化门控
TRIAL_ALLOWED_MODULE_IDS: tuple[str, ...] = ("battle.trial",)

# 订单/消费类独立循环模块（贸易港口、居民订单、联盟募兵、不差钱商人）：均受各自控制台开关门控，缺料时写模块需求表协同工厂/农田
ORDER_MODULES_ALLOWED_MODULE_IDS: tuple[str, ...] = (
    "island.cargo",
    "island.resident",
    "guild.order",
    "activity.weekOrder",
)

# 基地设施经验气泡模块（任务级白名单）：受 `island.building.enabled` 门控（绝不连带放行硬编码坐标的 collector）
BUILDING_BUBBLES_ALLOWED_TASK_IDS: tuple[str, ...] = (
    "island.building:facility_bubbles",
)

# 晚间任务领奖与兑换码核销（任务级白名单）：分别受任务开关与待核销兑换码门控
DAILY_TASKS_ALLOWED_TASK_IDS: tuple[str, ...] = (
    "welfare.daily:evening_tasks",
    "welfare.daily:redeem_codes",
)

CORE_ECONOMY_WITH_REWARDED_AD_ALLOWED_MODULE_IDS: tuple[str, ...] = (
    *CORE_ECONOMY_ALLOWED_MODULE_IDS,
    *REWARDED_AD_ALLOWED_MODULE_IDS,
)

CORE_ECONOMY_ORDERED_STAGES: tuple[tuple[str, ...], ...] = (
    ("island.factory:produce",),
    (
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    ),
)

FARM_LOOP_GROUP_ID: str = "island.farm"
FACTORY_LOOP_GROUP_ID: str = "island.factory"

# 农田已演进为单任务原子持久化独立循环（由 `island.farm:replant` 自管理 `WAITING_SCHEDULE(persistent=True)`），
# 仅保留工厂内存独立循环组用于触发工厂后置 `< 80%` 低水位补采。
SINGLE_MODULE_LOOP_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (FACTORY_LOOP_GROUP_ID, ("island.factory:produce",)),
)

FACTORY_POST_COMPLETION_TRIGGERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        FACTORY_LOOP_GROUP_ID,
        (
            "island.gather.salvage:collect",
            "island.gather.fishing:collect",
            "island.gather.diving:collect",
        ),
    ),
)

FACTORY_ANCHOR_STAGE_INDEX: int = 0


def build_single_module_loop_policy(
    *,
    fallback_cooldown_s: float = DEFAULT_LOOP_FALLBACK_COOLDOWN_S,
    allowed_module_ids: Sequence[str] | None = None,
    allowed_task_ids: Sequence[str] = (),
    excluded_module_ids: Sequence[str] = (),
    excluded_task_ids: Sequence[str] = DEFAULT_EXCLUDED_TASK_IDS,
    extra_allowed_module_ids: Sequence[str] = (),
    extra_allowed_task_ids: Sequence[str] = (),
    module_params: Mapping[str, Any] | None = None,
    gather_trigger_ratio_threshold: float | None = DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    independent_module_loops: bool = True,
) -> CycleLoopPolicy:
    """构造单模块独立循环声明式策略（ADR-0024 / ADR-0025 / ADR-0040）。

    - 默认声明式全量/排除集模式：不传 `allowed_module_ids` / `extra_allowed_*` 时，
      `allowed_module_ids=()` 自动放行 `ModuleRegistry` 中全部已注册玩法模块（含未来新增模块），
      仅屏蔽 `excluded_module_ids` 与 `excluded_task_ids`（默认排除 `DEFAULT_EXCLUDED_TASK_IDS`）；
    - 显式白名单子集模式：传入 `allowed_module_ids`（或历史 `extra_allowed_*`）时仅放行指定子集。
    """
    resolved_allowed_mods: list[str] = []
    resolved_allowed_tasks: list[str] = []
    if allowed_module_ids is not None or allowed_task_ids:
        for raw_id in allowed_module_ids or ():
            clean_id = str(raw_id or "").strip()
            if clean_id and clean_id not in resolved_allowed_mods:
                resolved_allowed_mods.append(clean_id)
        for raw_tid in allowed_task_ids:
            clean_tid = str(raw_tid or "").strip()
            if clean_tid and clean_tid not in resolved_allowed_tasks:
                resolved_allowed_tasks.append(clean_tid)
    elif extra_allowed_module_ids or extra_allowed_task_ids:
        resolved_allowed_mods.extend(CORE_ECONOMY_ALLOWED_MODULE_IDS)

    for raw_id in extra_allowed_module_ids:
        clean_id = str(raw_id or "").strip()
        if clean_id and clean_id not in resolved_allowed_mods:
            resolved_allowed_mods.append(clean_id)
    for raw_tid in extra_allowed_task_ids:
        clean_tid = str(raw_tid or "").strip()
        if clean_tid and clean_tid not in resolved_allowed_tasks:
            resolved_allowed_tasks.append(clean_tid)

    resolved_excluded_mods = tuple(
        dict.fromkeys(str(m or "").strip() for m in excluded_module_ids if str(m or "").strip())
    )
    resolved_excluded_tasks = tuple(
        dict.fromkeys(str(t or "").strip() for t in excluded_task_ids if str(t or "").strip())
    )

    merged_params: dict[str, Any] = {}
    if gather_trigger_ratio_threshold is not None:
        merged_params[GATHER_TRIGGER_RATIO_THRESHOLD_PARAM_KEY] = float(
            gather_trigger_ratio_threshold
        )
    if module_params:
        for k, v in module_params.items():
            clean_k = str(k or "").strip()
            if clean_k:
                merged_params[clean_k] = v

    return CycleLoopPolicy(
        allowed_module_ids=tuple(resolved_allowed_mods),
        allowed_task_ids=tuple(resolved_allowed_tasks),
        excluded_module_ids=resolved_excluded_mods,
        excluded_task_ids=resolved_excluded_tasks,
        ordered_task_stages=CORE_ECONOMY_ORDERED_STAGES,
        fallback_cooldown_s=max(1.0, float(fallback_cooldown_s)),
        use_shortest_production_wakeup=True,
        wakeup_anchor_stage_index=FACTORY_ANCHOR_STAGE_INDEX,
        strict_stage_soft_facts=True,
        allow_idle_fill_recheck=False,
        independent_module_loops=bool(independent_module_loops),
        independent_loop_groups=SINGLE_MODULE_LOOP_GROUPS
        if independent_module_loops
        else (),
        post_completion_triggers=FACTORY_POST_COMPLETION_TRIGGERS
        if independent_module_loops
        else (),
        post_completion_invalidate_facts=(
            (FACT_HUD_BASIC_MATERIALS,) if independent_module_loops else ()
        ),
        module_params=merged_params,
    )


__all__ = [
    "ANTIQUE_CORE_ALLOWED_MODULE_IDS",
    "ARENA_ALLOWED_MODULE_IDS",
    "BUILDING_BUBBLES_ALLOWED_TASK_IDS",
    "CITY_WAR_ALLOWED_MODULE_IDS",
    "CORE_ECONOMY_ALLOWED_MODULE_IDS",
    "CORE_ECONOMY_ORDERED_STAGES",
    "CORE_ECONOMY_WITH_REWARDED_AD_ALLOWED_MODULE_IDS",
    "DAILY_TASKS_ALLOWED_TASK_IDS",
    "DEFAULT_EXCLUDED_TASK_IDS",
    "DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD",
    "DEFAULT_LOOP_FALLBACK_COOLDOWN_S",
    "EQUIP_ALLOWED_MODULE_IDS",
    "FACTORY_ANCHOR_STAGE_INDEX",
    "FACTORY_LOOP_GROUP_ID",
    "FACTORY_POST_COMPLETION_TRIGGERS",
    "FARM_LOOP_GROUP_ID",
    "FLOATER_ALLOWED_MODULE_IDS",
    "FREE_RECRUIT_ALLOWED_MODULE_IDS",
    "HERO_GROWTH_ALLOWED_MODULE_IDS",
    "HOMELAND_ALLOWED_MODULE_IDS",
    "LEAGUE_ALLOWED_MODULE_IDS",
    "MUSEUM_ALLOWED_MODULE_IDS",
    "ORDER_MODULES_ALLOWED_MODULE_IDS",
    "PET_BREED_ALLOWED_MODULE_IDS",
    "RADAR_ALLOWED_MODULE_IDS",
    "REWARDED_AD_ALLOWED_MODULE_IDS",
    "SINGLE_MODULE_LOOP_GROUPS",
    "STAGE_AFK_ALLOWED_TASK_IDS",
    "TREASURE_LOOT_ALLOWED_MODULE_IDS",
    "TRIAL_ALLOWED_MODULE_IDS",
    "build_single_module_loop_policy",
]
