"""单模块独立循环编排策略、工厂后置 80% 低水位补采绑定与独立最短生成时间唤醒计算（ADR-0024 / ADR-0025）。

核心契约：
- 核心基地经济模块按「模块独立循环」运行，各单模块维护独立到期时刻、到点仅唤醒自身，撞车时按优先级依次执行：
  1. 农作物持久化独立循环（`island.farm:replant`，「农田收割与补种」）：单任务原子完成收割建账与补种收敛，
     自管理持久化 `WAITING_SCHEDULE`（第 1 波作物最早成熟时间 + 2 分钟，无在田作物保底 5 分钟），
     脱离旧三模块阶段序与跨模块软依赖，同博物馆/家园/联盟情报/漂浮物一致按自身优先级独立唤醒；
  2. 生产建筑独立循环（`island.factory`）：`island.factory:produce`（单一原子任务：单次 HUD 进出完成收货建账与排产闭环），
     下次唤醒 = `max(全厂最早在产完工时间, 5 分钟最低循环底线)`（无在产队列保底 5 分钟）；
  3. 工厂后置低水位补采（`island.gather.salvage:collect` -> `island.gather.fishing:collect` ->
     `island.gather.diving:collect`）：仅在工厂循环正常结束后激活，强制重采工厂消耗后的 7 行基础原料实时水位，
     按子场景独立判定任一负责基础原料占比严格 `< 80%` 才进场补满。
- 博物馆探宝（`island.museum`）、家园工坊（`island.homeland`）、联盟情报（`world.radar`）、外海漂浮物（`island.floater`）与 5 个每日激励广告继续作为各自独立的定时/每日单模块保留在控制台默认白名单中。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CycleLoopPolicy
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.modules.island.factory_unified.skip_gate import (
    compute_earliest_factory_wakeup_ms,
)

DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S: float = 300.0
DEFAULT_FARM_WAKEUP_DELAY_S: float = 120.0  # 农田第 1 波成熟后再延迟 2 分钟启动
DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S: float = (
    1800.0  # 农田单次复查最长等待上限（30 分钟）
)
DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S: float = (
    1800.0  # 工厂单次复查最长等待上限（30 分钟）
)
DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD: float = (
    0.80  # 工厂后置基础原料采补占比触发门槛（严格 < 80%）
)


def compute_farm_wakeup_at_ms(
    earliest_mature_at_ms: int | None,
    *,
    delay_s: float = DEFAULT_FARM_WAKEUP_DELAY_S,
) -> int | None:
    """按「第 1 波成熟后再过 2 分钟启动」单源计算农田独立唤醒时间戳（禁止重复叠加）。"""
    if earliest_mature_at_ms is None or isinstance(earliest_mature_at_ms, bool):
        return None
    base_ms = int(earliest_mature_at_ms)
    if base_ms <= 0:
        return None
    return base_ms + int(round(max(0.0, float(delay_s)) * 1000.0))


THREE_MODULE_ALLOWED_MODULE_IDS: tuple[str, ...] = (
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

THREE_MODULE_WITH_REWARDED_AD_ALLOWED_MODULE_IDS: tuple[str, ...] = (
    *THREE_MODULE_ALLOWED_MODULE_IDS,
    *REWARDED_AD_ALLOWED_MODULE_IDS,
)

THREE_MODULE_ORDERED_STAGES: tuple[tuple[str, ...], ...] = (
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
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    extra_allowed_module_ids: Sequence[str] = (),
    extra_allowed_task_ids: Sequence[str] = (),
    gather_trigger_ratio_threshold: float
    | None = DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    independent_module_loops: bool = True,
) -> CycleLoopPolicy:
    """构造单模块独立循环策略（农场独立循环 + 工厂独立循环 + 工厂后置 `< 80%` 低水位补采，ADR-0024）。

    `extra_allowed_module_ids` / `extra_allowed_task_ids` 为空时严格保持基础经济模块白名单；若显式传入附加模块或任务
    （例如 `REWARDED_AD_ALLOWED_MODULE_IDS`、`MUSEUM_ALLOWED_MODULE_IDS`、`STAGE_AFK_ALLOWED_TASK_IDS`），
    这些单元同样作为各自独立的定时/每日任务运行。
    """
    allowed: list[str] = list(THREE_MODULE_ALLOWED_MODULE_IDS)
    for raw_id in extra_allowed_module_ids:
        clean_id = str(raw_id or "").strip()
        if clean_id and clean_id not in allowed:
            allowed.append(clean_id)
    allowed_tasks: list[str] = []
    for raw_tid in extra_allowed_task_ids:
        clean_tid = str(raw_tid or "").strip()
        if clean_tid and clean_tid not in allowed_tasks:
            allowed_tasks.append(clean_tid)
    return CycleLoopPolicy(
        allowed_module_ids=tuple(allowed),
        allowed_task_ids=tuple(allowed_tasks),
        ordered_task_stages=THREE_MODULE_ORDERED_STAGES,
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
        gather_trigger_ratio_threshold=gather_trigger_ratio_threshold,
    )


def build_three_module_loop_policy(
    *,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    extra_allowed_module_ids: Sequence[str] = (),
    extra_allowed_task_ids: Sequence[str] = (),
    gather_trigger_ratio_threshold: float
    | None = DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    independent_module_loops: bool = True,
) -> CycleLoopPolicy:
    """兼容旧入口名，默认构造单模块独立循环 + 工厂后置 `< 80%` 低水位补采策略（ADR-0024）。"""
    return build_single_module_loop_policy(
        fallback_cooldown_s=fallback_cooldown_s,
        extra_allowed_module_ids=extra_allowed_module_ids,
        extra_allowed_task_ids=extra_allowed_task_ids,
        gather_trigger_ratio_threshold=gather_trigger_ratio_threshold,
        independent_module_loops=independent_module_loops,
    )


def _extract_positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def resolve_earliest_factory_claim_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
) -> int | None:
    """从工厂进度账本、当轮排产输出与模块冷却状态汇总全厂最早完工时间戳 `min(next_claim_at_ms)`。"""
    candidates: list[int] = []

    if ctx is not None:
        state = getattr(ctx, "factory_progress_state", None)
        if state is None and getattr(ctx, "factory_progress_store", None) is not None:
            state = resolve_factory_progress_state(ctx)
        if state is not None:
            ledger_min = compute_earliest_factory_wakeup_ms(state)
            if ledger_min is not None and ledger_min > 0:
                candidates.append(int(ledger_min))

        if not candidates:
            produce_out = ctx.get_output("island.factory:produce")
            if isinstance(produce_out, Mapping):
                out_wake = _extract_positive_int(produce_out.get("nextWakeupMs"))
                if out_wake is not None:
                    candidates.append(out_wake)

    if not candidates:
        rt_map = runtime_state
        if (
            rt_map is None
            and ctx is not None
            and isinstance(ctx.runtime_state, Mapping)
        ):
            rt_map = ctx.runtime_state
        if isinstance(rt_map, Mapping):
            mod_cds = rt_map.get("moduleCooldowns")
            if isinstance(mod_cds, Mapping):
                fac_cd = mod_cds.get("island.factory")
                if isinstance(fac_cd, Mapping):
                    cd_wake = _extract_positive_int(fac_cd.get("nextClaimAt"))
                    if cd_wake is not None:
                        candidates.append(cd_wake)

    return min(candidates) if candidates else None


def resolve_earliest_farm_mature_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """从农田波次晶格快照、`farmPlots` 台账与 `island.farm:nextMatureAt` 汇总最早作物成熟时间戳。"""
    candidates: list[int] = []

    if ctx is not None:
        wave_state = ctx.get_output(FARM_WAVE_STATE_KEY)
        if isinstance(wave_state, Mapping):
            lattice = wave_state.get("farm_lattice")
            if lattice is not None and hasattr(lattice, "earliest_mature_at_ms"):
                lat_min = _extract_positive_int(lattice.earliest_mature_at_ms())
                if lat_min is not None:
                    candidates.append(lat_min)
            if not candidates:
                wave_next = _extract_positive_int(wave_state.get("next_mature_at_ms"))
                if wave_next is not None:
                    candidates.append(wave_next)

        if not candidates:
            skip_gate = ctx.get_output("island.farm:_skip_gate_state")
            if isinstance(skip_gate, Mapping) and not skip_gate.get("invalidated"):
                gate_next = _extract_positive_int(skip_gate.get("next_mature_at_ms"))
                if gate_next is not None:
                    candidates.append(gate_next)

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state
    if not candidates and isinstance(rt_map, Mapping):
        farm_plots = rt_map.get("farmPlots")
        if isinstance(farm_plots, Mapping):
            for entry in farm_plots.values():
                if not isinstance(entry, Mapping):
                    continue
                m_ts = _extract_positive_int(entry.get("matureAt"))
                if m_ts is not None:
                    candidates.append(m_ts)
        if not candidates:
            mod_cds = rt_map.get("moduleCooldowns")
            if isinstance(mod_cds, Mapping):
                farm_cd = mod_cds.get("island.farm")
                if isinstance(farm_cd, Mapping):
                    cd_ts = _extract_positive_int(farm_cd.get("nextMatureAt"))
                    if cd_ts is not None:
                        candidates.append(cd_ts)
        if not candidates:
            flat_cds = rt_map.get("cooldowns")
            if isinstance(flat_cds, Mapping):
                flat_ts = _extract_positive_int(
                    flat_cds.get("island.farm:nextMatureAt")
                )
                if flat_ts is not None:
                    candidates.append(flat_ts)

    if not candidates:
        return None
    if now_ms is not None:
        delay_ms = int(round(DEFAULT_FARM_WAKEUP_DELAY_S * 1000.0))
        pending_wake = [ts for ts in candidates if (ts + delay_ms) > int(now_ms)]
        if pending_wake:
            return min(pending_wake)
    return min(candidates)


def is_farm_linked_cycle_enabled(desired_config: Mapping[str, Any] | None) -> bool:
    """判定农田模块总开关及「自动收割/开启种植」双向联动开关是否处于启用态。"""
    if not isinstance(desired_config, Mapping):
        return False
    island_cfg = desired_config.get("island")
    farm_cfg = island_cfg.get("farm") if isinstance(island_cfg, Mapping) else None
    if not isinstance(farm_cfg, Mapping) or not bool(farm_cfg.get("enabled", False)):
        return False
    has_h = "harvest" in farm_cfg
    has_p = "plantingEnabled" in farm_cfg
    if has_h and has_p:
        return bool(farm_cfg.get("harvest", True)) and bool(
            farm_cfg.get("plantingEnabled", True)
        )
    if has_h:
        return bool(farm_cfg.get("harvest", True))
    if has_p:
        return bool(farm_cfg.get("plantingEnabled", True))
    return True


def resolve_earliest_farm_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取农田持久化独立循环下次唤醒时间戳（与 `farm.resolve_stored_farm_wake_at_ms` 同源校验配置指纹，合并取严格未来最小值）。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping) and not is_farm_linked_cycle_enabled(cfg):
        return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    farm_proj: Any = None
    if ctx is not None and getattr(ctx, "projection", None) is not None:
        farm_proj = getattr(ctx.projection, "farm", None)
    elif isinstance(cfg, Mapping):
        from backend.engine.scheduling_projector import project_scheduling_config

        farm_proj = project_scheduling_config(cfg).farm

    from backend.engine.modules.island.farm import resolve_stored_farm_wake_at_ms

    now_i = int(now_ms) if now_ms is not None else 0
    stored_wake, stored_tag = resolve_stored_farm_wake_at_ms(
        rt_map,
        now_ms=now_i,
        farm_cfg=farm_proj,
    )
    if stored_tag == "cfg_changed":
        return None

    candidates: list[int] = []
    if stored_wake is not None and (now_ms is None or stored_wake > now_i):
        candidates.append(int(stored_wake))

    mature_ms = resolve_earliest_farm_mature_ms(
        ctx, runtime_state=rt_map, now_ms=now_ms
    )
    mature_wake = compute_farm_wakeup_at_ms(mature_ms)
    if mature_wake is not None and (now_ms is None or mature_wake > now_i):
        clamped_mature_wake = int(mature_wake)
        if now_ms is not None:
            max_wait_ms = now_i + int(
                round(DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S * 1000.0)
            )
            clamped_mature_wake = min(clamped_mature_wake, max_wait_ms)
        candidates.append(clamped_mature_wake)

    return min(candidates) if candidates else None


def _resolve_module_cooldown_due_ms(
    ctx: CycleContext | None,
    *,
    module_id: str,
    output_key: str,
    cooldown_key: str,
    runtime_state: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取单模块单一冷却键的最新到期时间戳（合并模块输出与 `cooldowns`/`moduleCooldowns` 双源）。"""
    candidates: list[int] = []
    if ctx is not None:
        raw_out = ctx.get_module_output(output_key)
        due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        if due_out is not None:
            candidates.append(due_out)

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state
    if isinstance(rt_map, Mapping):
        rt_candidates: list[int] = []
        flat_cds = rt_map.get("cooldowns")
        if isinstance(flat_cds, Mapping):
            cd_ts = _extract_positive_int(flat_cds.get(f"{module_id}:{cooldown_key}"))
            if cd_ts is not None:
                rt_candidates.append(cd_ts)
        mod_cds = rt_map.get("moduleCooldowns")
        if isinstance(mod_cds, Mapping):
            m_cd = mod_cds.get(module_id)
            if isinstance(m_cd, Mapping):
                cd_ts = _extract_positive_int(m_cd.get(cooldown_key))
                if cd_ts is not None:
                    rt_candidates.append(cd_ts)
        if rt_candidates:
            # 同冷却键在扁平/嵌套双源并存时取最新值 max，避免滞留旧值覆盖新冷却
            candidates.append(max(rt_candidates))

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        if future:
            return min(future)
        return None
    return min(candidates)


def resolve_earliest_museum_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取博物馆探宝下一次计划唤醒时间戳（含缺料 5 分钟重试与 4 小时返航到期；仅在开关开启时生效）。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        island_cfg = cfg.get("island")
        museum_cfg = (
            island_cfg.get("museum") if isinstance(island_cfg, Mapping) else None
        )
        if not (
            isinstance(museum_cfg, Mapping) and bool(museum_cfg.get("enabled", False))
        ):
            return None

    return _resolve_module_cooldown_due_ms(
        ctx,
        module_id="island.museum",
        output_key="island.museum:explore",
        cooldown_key="explore_next_due_at",
        runtime_state=runtime_state,
        now_ms=now_ms,
    )


def resolve_earliest_equip_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取装备厂（`island.equip:forge`）下一次计划唤醒时间戳（含周活动日门控对齐、锻造完工倒计时与缺料复检；仅在开关开启时生效）。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        island_cfg = cfg.get("island")
        equip_cfg = island_cfg.get("equip") if isinstance(island_cfg, Mapping) else None
        if not (
            isinstance(equip_cfg, Mapping)
            and bool(equip_cfg.get("enabled", False))
            and (
                bool(equip_cfg.get("collect", True))
                or bool(equip_cfg.get("make", False))
            )
        ):
            return None

    weekly_decision = None
    if now_ms is not None and (isinstance(cfg, Mapping) or ctx is not None):
        from backend.engine.modules.activity.weekly_policy import evaluate_weekly_gating

        weekly_decision = evaluate_weekly_gating(
            "equipment",
            now_ms=int(now_ms),
            desired_config=cfg if isinstance(cfg, Mapping) else None,
            ctx=ctx,
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            return (
                int(weekly_decision.wake_at_ms)
                if weekly_decision.wake_at_ms is not None
                and int(weekly_decision.wake_at_ms) > int(now_ms)
                else None
            )

    raw_due = _resolve_module_cooldown_due_ms(
        ctx,
        module_id="island.equip",
        output_key="island.equip:forge",
        cooldown_key="forge_next_due_at",
        runtime_state=runtime_state,
        now_ms=now_ms,
    )
    if raw_due is not None:
        rt_map = runtime_state
        if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
            rt_map = ctx.runtime_state
        aligned_due = _resolve_module_cooldown_due_ms(
            ctx,
            module_id="island.equip",
            output_key="",
            cooldown_key="weekly_aligned_due_at",
            runtime_state=rt_map,
            now_ms=None,
        )
        if aligned_due is not None and raw_due == aligned_due:
            return None
        if (
            weekly_decision is not None
            and weekly_decision.gating_active
            and weekly_decision.window_end_ms is not None
            and weekly_decision.next_window_start_ms is not None
            and raw_due >= int(weekly_decision.window_end_ms)
        ):
            return int(weekly_decision.next_window_start_ms)
    return raw_due


def resolve_earliest_pet_breed_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取海兽培育室（`island.pet.breed:breed`）下一次计划唤醒时间戳（含周活动日门控、每日养一只跨日唤醒与最短成熟倒计时）。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    pet_cfg: Mapping[str, Any] | None = None
    if isinstance(cfg, Mapping):
        island_cfg = cfg.get("island")
        raw_pet = island_cfg.get("pet") if isinstance(island_cfg, Mapping) else None
        pet_cfg = raw_pet if isinstance(raw_pet, Mapping) else None
        if not (
            pet_cfg is not None
            and bool(pet_cfg.get("enabled", False))
            and (
                bool(pet_cfg.get("claim", True))
                or bool(pet_cfg.get("breed", False))
                or bool(pet_cfg.get("dailyBreed", False))
            )
        ):
            return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    weekly_decision = None
    daily_breed_enabled = bool(pet_cfg.get("dailyBreed", False)) if pet_cfg is not None else False
    daily_done = False

    if now_ms is not None and (isinstance(cfg, Mapping) or ctx is not None):
        from backend.engine.modules.activity.weekly_policy import evaluate_weekly_gating
        from backend.engine.modules.island._pet_breed_state import (
            compute_pet_post_window_wake_ms,
            compute_pet_weekly_suppressed_wake_ms,
            is_pet_daily_breed_done_today,
        )

        weekly_decision = evaluate_weekly_gating(
            "pet",
            now_ms=int(now_ms),
            desired_config=cfg if isinstance(cfg, Mapping) else None,
            ctx=ctx,
        )
        daily_done = is_pet_daily_breed_done_today(
            rt_map,
            "island.pet.breed",
            int(now_ms),
            daily_ledger=getattr(ctx, "daily_ledger", None) if ctx is not None else None,
            ctx=ctx,
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            suppressed_wake = compute_pet_weekly_suppressed_wake_ms(
                now_ms=int(now_ms),
                weekly_decision=weekly_decision,
                daily_breed_enabled=daily_breed_enabled,
            )
            if not daily_breed_enabled or daily_done:
                return suppressed_wake if suppressed_wake > int(now_ms) else None

            raw_sup_due = _resolve_module_cooldown_due_ms(
                ctx,
                module_id="island.pet.breed",
                output_key="island.pet.breed:breed",
                cooldown_key="breed_next_due_at",
                runtime_state=rt_map,
                now_ms=now_ms,
            )
            if raw_sup_due is None:
                return None
            aligned_due = _resolve_module_cooldown_due_ms(
                ctx,
                module_id="island.pet.breed",
                output_key="",
                cooldown_key="weekly_aligned_due_at",
                runtime_state=rt_map,
                now_ms=None,
            )
            snap = (
                rt_map.get("petBreedSnapshot")
                if isinstance(rt_map, Mapping)
                else None
            )
            aligned_mode = (
                str(snap.get("weeklyAlignedMode") or "").strip()
                if isinstance(snap, Mapping)
                else ""
            )
            if (
                aligned_due is not None
                and raw_sup_due == aligned_due
                and aligned_mode == "suppressed_idle"
            ):
                return None
            return min(raw_sup_due, suppressed_wake)

    raw_due = _resolve_module_cooldown_due_ms(
        ctx,
        module_id="island.pet.breed",
        output_key="island.pet.breed:breed",
        cooldown_key="breed_next_due_at",
        runtime_state=rt_map,
        now_ms=now_ms,
    )
    if raw_due is not None:
        aligned_due = _resolve_module_cooldown_due_ms(
            ctx,
            module_id="island.pet.breed",
            output_key="",
            cooldown_key="weekly_aligned_due_at",
            runtime_state=rt_map,
            now_ms=None,
        )
        if aligned_due is not None and raw_due == aligned_due:
            return None
        if (
            weekly_decision is not None
            and now_ms is not None
            and weekly_decision.gating_active
            and not (daily_breed_enabled and not daily_done)
            and weekly_decision.window_end_ms is not None
            and raw_due >= int(weekly_decision.window_end_ms)
        ):
            from backend.engine.modules.island._pet_breed_state import (
                compute_pet_post_window_wake_ms,
            )

            post_wake = compute_pet_post_window_wake_ms(
                now_ms=int(now_ms),
                weekly_decision=weekly_decision,
                daily_breed_enabled=daily_breed_enabled,
            )
            if post_wake is not None:
                return post_wake
    return raw_due


def resolve_earliest_treasure_loot_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取搁浅的货轮（`world.treasureLoot:loot`）下一次计划唤醒时间戳（含冷启动时段外整点唤醒）。"""
    from backend.engine.modules.world.treasure_loot_vision import (
        align_loot_wake_to_allowed_hours,
        compute_next_allowed_hour_ms,
        is_hour_allowed_for_plan,
        parse_fleet_loot_plans,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    active_plans = ()
    if isinstance(cfg, Mapping):
        plans = parse_fleet_loot_plans(cfg)
        active_plans = tuple(
            p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
        )
        if not active_plans:
            return None

    stored_due = _resolve_module_cooldown_due_ms(
        ctx,
        module_id="world.treasureLoot",
        output_key="world.treasureLoot:loot",
        cooldown_key="loot_next_due_at",
        runtime_state=runtime_state,
        now_ms=now_ms,
    )
    if stored_due is not None and active_plans:
        stored_due = align_loot_wake_to_allowed_hours(stored_due, active_plans)
    repair_due = _resolve_module_cooldown_due_ms(
        ctx,
        module_id="world.treasureLoot",
        output_key="world.treasureLoot:repair",
        cooldown_key="loot_repair_due_at",
        runtime_state=runtime_state,
        now_ms=now_ms,
    )
    candidates = [ts for ts in (stored_due, repair_due) if ts is not None]
    if candidates:
        return min(candidates)

    # 冷启动无持久化冷却且当前不在任何启用舰队允许整点内时，给出下个允许整点唤醒时刻
    if (
        active_plans
        and now_ms is not None
        and not any(is_hour_allowed_for_plan(p, int(now_ms)) for p in active_plans)
    ):
        return compute_next_allowed_hour_ms(active_plans, int(now_ms))
    return None


def resolve_earliest_free_recruit_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
    allowed_module_ids: Sequence[str] | None = None,
) -> int | None:
    """读取英雄/藏品纯免费倒计时下一次最早计划唤醒时间戳（仅计入已启用且被白名单放行的模块）。"""
    from backend.engine.modules.activity.weekly_policy import evaluate_weekly_gating
    from backend.engine.modules.antique.free_recruit import (
        ANTIQUE_FREE_RECRUIT_MODULE_ID,
        ANTIQUE_FREE_RECRUIT_TASK_ID,
        is_antique_free_recruit_enabled,
    )
    from backend.engine.modules.hero.batch_recruit import (
        ANTIQUE_BATCH_RECRUIT_TASK_ID,
        HERO_BATCH_RECRUIT_TASK_ID,
        is_antique_paid_recruit_enabled,
        is_hero_paid_recruit_enabled,
        read_batch_recruit_next_due_ms,
        read_batch_recruit_weekly_aligned_due_ms,
    )
    from backend.engine.modules.hero.free_recruit import (
        HERO_FREE_RECRUIT_MODULE_ID,
        HERO_FREE_RECRUIT_TASK_ID,
        is_hero_free_recruit_enabled,
        read_free_recruit_next_due_ms,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    allowed_set = (
        {str(m).strip() for m in allowed_module_ids if str(m).strip()}
        if allowed_module_ids is not None
        else None
    )

    module_specs = (
        (
            HERO_FREE_RECRUIT_MODULE_ID,
            HERO_FREE_RECRUIT_TASK_ID,
            is_hero_free_recruit_enabled,
            HERO_BATCH_RECRUIT_TASK_ID,
            is_hero_paid_recruit_enabled,
            "hero",
        ),
        (
            ANTIQUE_FREE_RECRUIT_MODULE_ID,
            ANTIQUE_FREE_RECRUIT_TASK_ID,
            is_antique_free_recruit_enabled,
            ANTIQUE_BATCH_RECRUIT_TASK_ID,
            is_antique_paid_recruit_enabled,
            "antique",
        ),
    )
    candidates: list[int] = []

    for (
        mod_id,
        task_id,
        is_enabled_fn,
        paid_task_id,
        is_paid_enabled_fn,
        weekly_sub_key,
    ) in module_specs:
        if allowed_set is not None and mod_id not in allowed_set:
            continue
        if not isinstance(cfg, Mapping) or is_enabled_fn(cfg):
            if ctx is not None:
                raw_out = ctx.get_module_output(task_id)
                due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
                if due_out is not None:
                    candidates.append(due_out)

            stored_due = read_free_recruit_next_due_ms(rt_map, mod_id)
            if stored_due is not None:
                candidates.append(stored_due)

        if isinstance(cfg, Mapping) and is_paid_enabled_fn(cfg):
            weekly_suppressed = False
            if now_ms is not None:
                weekly_decision = evaluate_weekly_gating(
                    weekly_sub_key,
                    now_ms=int(now_ms),
                    desired_config=cfg,
                    ctx=ctx,
                )
                if weekly_decision.gating_active and weekly_decision.suppressed:
                    weekly_suppressed = True
                    if weekly_decision.wake_at_ms is not None:
                        candidates.append(int(weekly_decision.wake_at_ms))
                elif weekly_decision.gating_active and weekly_sub_key == "hero":
                    from backend.engine.modules.hero.sunday_cultivation import (
                        read_sunday_hero_daily_state,
                    )

                    sunday_state = read_sunday_hero_daily_state(
                        day_key=weekly_decision.day_key,
                        desired_config=cfg,
                        ctx=ctx,
                    )
                    if sunday_state is not None and (
                        sunday_state.target_reached or sunday_state.stop_loss_skipped
                    ):
                        weekly_suppressed = True
                        if weekly_decision.next_window_start_ms is not None:
                            candidates.append(int(weekly_decision.next_window_start_ms))

            if not weekly_suppressed:
                if ctx is not None:
                    raw_paid_out = ctx.get_module_output(paid_task_id)
                    paid_due_out = _extract_positive_int(
                        getattr(raw_paid_out, "next_due_at_ms", None)
                    )
                    if paid_due_out is not None:
                        candidates.append(paid_due_out)
                stored_paid_due = read_batch_recruit_next_due_ms(rt_map, mod_id)
                if stored_paid_due is not None:
                    aligned_paid_due = read_batch_recruit_weekly_aligned_due_ms(
                        rt_map, mod_id
                    )
                    if aligned_paid_due is None or stored_paid_due != aligned_paid_due:
                        candidates.append(stored_paid_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        if future:
            return min(future)
        return None
    return min(candidates)


def resolve_earliest_antique_cultivation_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取藏品培养与周三藏品活动（`antique.core:cultivate`）下一次最早唤醒时间戳。"""
    from backend.engine.modules.antique._cultivation_policy import (
        resolve_antique_cultivation_due_ms,
    )

    return resolve_antique_cultivation_due_ms(
        ctx,
        runtime_state=runtime_state,
        desired_config=desired_config,
        now_ms=now_ms,
    )


def resolve_earliest_hero_growth_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取英雄自动升星（`hero.growth:star_up`）下一次计划唤醒时间戳；感知周活动日门控、降档止损与冷却并取 min(...)。"""
    from backend.engine.modules.activity.weekly_policy import evaluate_weekly_gating
    from backend.engine.modules.hero.star_up import (
        HERO_STARUP_TASK_ID,
        is_hero_starup_enabled,
        read_hero_starup_next_due_ms,
        read_hero_starup_weekly_aligned_due_ms,
    )
    from backend.engine.modules.hero.sunday_cultivation import (
        read_sunday_hero_daily_state,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping) and not is_hero_starup_enabled(cfg):
        return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    candidates: list[int] = []
    weekly_suppressed = False
    if now_ms is not None and isinstance(cfg, Mapping):
        decision = evaluate_weekly_gating(
            "hero",
            now_ms=int(now_ms),
            desired_config=cfg,
            ctx=ctx,
        )
        if decision.gating_active and decision.suppressed:
            weekly_suppressed = True
            if decision.wake_at_ms is not None:
                candidates.append(int(decision.wake_at_ms))
        elif decision.gating_active:
            sunday_state = read_sunday_hero_daily_state(
                day_key=decision.day_key,
                desired_config=cfg,
                ctx=ctx,
            )
            if sunday_state is not None and (
                sunday_state.target_reached or sunday_state.stop_loss_skipped
            ):
                weekly_suppressed = True
                if decision.next_window_start_ms is not None:
                    candidates.append(int(decision.next_window_start_ms))

    if not weekly_suppressed:
        if ctx is not None:
            raw_out = ctx.get_module_output(HERO_STARUP_TASK_ID)
            due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
            if due_out is not None:
                candidates.append(due_out)
        stored_due = read_hero_starup_next_due_ms(rt_map)
        if stored_due is not None:
            aligned_due = read_hero_starup_weekly_aligned_due_ms(rt_map)
            if aligned_due is None or stored_due != aligned_due:
                candidates.append(stored_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


def resolve_earliest_idle_chest_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取主线闯关挂机奖励（`welfare.daily:idle_chest`，5h±20% 冷却）下一次计划唤醒时间戳；仅在开关开启时生效。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        battle_cfg = cfg.get("battle")
        stage_cfg = battle_cfg.get("stage") if isinstance(battle_cfg, Mapping) else None
        afk_cfg = stage_cfg.get("afk") if isinstance(stage_cfg, Mapping) else None
        welfare_cfg = cfg.get("welfare")
        afk_on = isinstance(afk_cfg, Mapping) and bool(afk_cfg.get("enabled", False))
        other_on = isinstance(welfare_cfg, Mapping) and bool(
            welfare_cfg.get("otherRewards", False)
        )
        if not (afk_on or other_on):
            return None

    candidates: list[int] = []
    if ctx is not None:
        raw_out = ctx.get_module_output("welfare.daily")
        idle_out = getattr(raw_out, "idle_chest", None)
        due_out = _extract_positive_int(getattr(idle_out, "next_due_at_ms", None))
        if due_out is not None:
            candidates.append(due_out)

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state
    if isinstance(rt_map, Mapping):
        rt_due = _extract_positive_int(rt_map.get("idleChestNextDueAt"))
        if rt_due is not None:
            candidates.append(rt_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        if future:
            return min(future)
        return None
    return min(candidates)


def resolve_earliest_league_hangup_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取跨服积分赛挂机奖励（`battle.league:hangup_reward`，5h±20% 冷却）下一次计划唤醒时间戳；仅在开关开启时生效。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        battle_cfg = cfg.get("battle")
        league_cfg = (
            battle_cfg.get("league") if isinstance(battle_cfg, Mapping) else None
        )
        if not (
            isinstance(league_cfg, Mapping)
            and bool(league_cfg.get("enabled", False))
            and bool(league_cfg.get("hangupReward", True))
        ):
            return None

    return _resolve_module_cooldown_due_ms(
        ctx,
        module_id="battle.league",
        output_key="battle.league",
        cooldown_key="hangup_next_due_at",
        runtime_state=runtime_state,
        now_ms=now_ms,
    )


def resolve_earliest_league_challenge_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取跨服积分赛自动挑战（`battle.league:challenge`，9h±10% + 每日 23:00 前清票保底）下次唤醒时刻；仅在开关开启时生效。"""
    from backend.engine.modules.battle.league_challenge import (
        LEAGUE_CHALLENGE_TASK_ID,
        compute_league_challenge_effective_due_ms,
        is_league_challenge_enabled,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping) and not is_league_challenge_enabled(cfg):
        return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    if now_ms is None:
        return _resolve_module_cooldown_due_ms(
            ctx,
            module_id="battle.league",
            output_key=LEAGUE_CHALLENGE_TASK_ID,
            cooldown_key="challenge_next_due_at",
            runtime_state=rt_map,
            now_ms=None,
        )

    candidates: list[int] = []
    if ctx is not None:
        raw_out = ctx.get_module_output(LEAGUE_CHALLENGE_TASK_ID)
        due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        if due_out is not None and due_out > int(now_ms):
            candidates.append(due_out)

    eff_due = compute_league_challenge_effective_due_ms(int(now_ms), rt_map)
    if eff_due is not None and eff_due > int(now_ms):
        candidates.append(eff_due)

    return min(candidates) if candidates else None


def resolve_earliest_arena_sweep_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取竞技场定时扫荡（`battle.arena:sweep`，每 9 小时冷却）下一次计划唤醒时间戳；仅在开关开启时生效。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        battle_cfg = cfg.get("battle")
        arena_cfg = battle_cfg.get("arena") if isinstance(battle_cfg, Mapping) else None
        if not (
            isinstance(arena_cfg, Mapping)
            and bool(arena_cfg.get("enabled", False))
            and bool(arena_cfg.get("sweep", False))
        ):
            return None

    return _resolve_module_cooldown_due_ms(
        ctx,
        module_id="battle.arena",
        output_key="battle.arena",
        cooldown_key="sweep_next_due_at",
        runtime_state=runtime_state,
        now_ms=now_ms,
    )


def resolve_earliest_homeland_workshop_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取家园工坊（`island.homeland:workshop`，10 小时固定持久化周期）下一次计划唤醒时间戳；仅在总开关与工坊开关均开启时生效。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        island_cfg = cfg.get("island")
        homeland_cfg = (
            island_cfg.get("homeland") if isinstance(island_cfg, Mapping) else None
        )
        workshop_cfg = (
            homeland_cfg.get("workshop") if isinstance(homeland_cfg, Mapping) else None
        )
        if not (
            isinstance(homeland_cfg, Mapping)
            and bool(homeland_cfg.get("enabled", False))
            and isinstance(workshop_cfg, Mapping)
            and bool(workshop_cfg.get("enabled", False))
        ):
            return None

    return _resolve_module_cooldown_due_ms(
        ctx,
        module_id="island.homeland",
        output_key="island.homeland:workshop",
        cooldown_key="workshop_next_due_at",
        runtime_state=runtime_state,
        now_ms=now_ms,
    )


def resolve_earliest_radar_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取联盟情报（`world.radar`）下一次计划唤醒时间戳（含在途返航、汽油恢复与带正向随机抖动的周期刷新）；仅在开关开启时生效。"""
    from backend.engine.modules.world.radar_wait import (
        compute_radar_config_sig,
        read_radar_next_refresh_cfg_sig,
        read_radar_next_refresh_due_ms,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        world_cfg = cfg.get("world")
        radar_cfg = world_cfg.get("radar") if isinstance(world_cfg, Mapping) else None
        if not (
            isinstance(radar_cfg, Mapping) and bool(radar_cfg.get("enabled", False))
        ):
            return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    cur_sig = compute_radar_config_sig(cfg) if isinstance(cfg, Mapping) else None
    stored_due = read_radar_next_refresh_due_ms(rt_map, module_id="world.radar")
    stored_sig = read_radar_next_refresh_cfg_sig(rt_map, module_id="world.radar")

    candidates: list[int] = []
    if ctx is not None:
        raw_out = ctx.get_module_output("world.radar")
        due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        out_sig = getattr(raw_out, "config_sig", None)
        if due_out is not None and (
            cur_sig is None or out_sig is None or int(out_sig) == cur_sig
        ):
            candidates.append(due_out)
    if stored_due is not None and (
        cur_sig is None or stored_sig is None or stored_sig == cur_sig
    ):
        candidates.append(stored_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


def resolve_earliest_floater_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """读取基地外海漂浮物打捞（`island.floater:scan`，3 小时冷却，优先按上次巡海时间推算并对齐至小时后半小时）下一次计划唤醒时间戳；仅在 `gather.floater` 开启时生效。"""
    from backend.engine.modules.island.floater import (
        FLOATER_COOLDOWN_MS,
        align_floater_due_to_second_half_hour_ms,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping):
        gather_cfg = cfg.get("gather")
        if not (
            isinstance(gather_cfg, Mapping) and bool(gather_cfg.get("floater", False))
        ):
            return None

    candidates: list[int] = []
    if ctx is not None:
        raw_out = ctx.get_module_output("island.floater:scan")
        if raw_out is None:
            raw_out = ctx.get_module_output("island.floater")
        due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        if due_out is not None:
            candidates.append(due_out)

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state
    if isinstance(rt_map, Mapping):
        last_scanned = _extract_positive_int(rt_map.get("floaterLastScannedAt"))
        if last_scanned is not None:
            rt_due: int | None = align_floater_due_to_second_half_hour_ms(
                last_scanned + FLOATER_COOLDOWN_MS
            )
        else:
            raw_due = _extract_positive_int(rt_map.get("floaterNextDueAt"))
            rt_due = (
                align_floater_due_to_second_half_hour_ms(raw_due)
                if raw_due is not None
                else None
            )
        if rt_due is not None:
            candidates.append(rt_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


def compute_shortest_production_wake_at_ms(
    *,
    now_ms: int,
    earliest_production_ms: int | None,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    anchor_stage_completed_at_ms: int | None = None,
    earliest_farm_ms: int | None = None,
    farm_stage_completed_at_ms: int | None = None,
    farm_wakeup_delay_s: float = DEFAULT_FARM_WAKEUP_DELAY_S,
    factory_min_next_visit_at_ms: int | None = None,
    earliest_museum_ms: int | None = None,
    earliest_equip_ms: int | None = None,
    earliest_pet_breed_ms: int | None = None,
    earliest_treasure_loot_ms: int | None = None,
    earliest_free_recruit_ms: int | None = None,
    earliest_antique_cultivation_ms: int | None = None,
    earliest_hero_growth_ms: int | None = None,
    earliest_idle_chest_ms: int | None = None,
    earliest_league_hangup_ms: int | None = None,
    earliest_league_challenge_ms: int | None = None,
    earliest_arena_sweep_ms: int | None = None,
    earliest_homeland_workshop_ms: int | None = None,
    earliest_radar_ms: int | None = None,
    earliest_floater_ms: int | None = None,
) -> tuple[int, str]:
    """根据工厂最短剩余生成时间（含最低 5 分钟循环底线）、农田独立成熟唤醒（第 1 波成熟 + 2 分钟）与保底时长计算下次循环唤醒时刻。

    返回 `(next_wake_at_ms, source_tag)`：
    - 工厂候选：若有 `factory_min_next_visit_at_ms` 下界则先取 `max(earliest_production_ms, factory_min_next_visit_at_ms)`；
      - 若未到期（`target_ms > now_ms`），纳入 `(target_ms, "factory_shortest")`；
      - 若在工厂阶段执行完后、后续阶段期间刚刚到期（`anchor_stage_completed_at_ms < target_ms <= now_ms`），
        纳入立即唤醒候选 `(now_ms, "factory_due_now")`；
    - 农田候选（完全独立于工厂 5 分钟底线）：对真实最早成熟时刻单源加 `farm_wakeup_delay_s`（默认 120s / 2 分钟）得到 `farm_target_ms`；
      - 若未到期（`farm_target_ms > now_ms`），纳入 `(farm_target_ms, "farm_shortest")`；
      - 若在农田阶段执行完后、后续阶段期间刚刚到达启动时刻（`farm_stage_completed_at_ms < farm_target_ms <= now_ms`），
        纳入立即唤醒候选 `(now_ms, "farm_due_now")`；
    - 在全部有效候选中取最早时刻唤醒；若均无有效候选，回退至保底 `fallback_cooldown_s`（默认 5 分钟）。
    """
    fallback_ms = int(now_ms) + int(
        round(max(1.0, float(fallback_cooldown_s)) * 1000.0)
    )
    now_i = int(now_ms)

    candidates: list[tuple[int, str]] = []

    if earliest_production_ms is not None:
        fac_target_ms = int(earliest_production_ms)
        if factory_min_next_visit_at_ms is not None and not isinstance(
            factory_min_next_visit_at_ms, bool
        ):
            fac_target_ms = max(fac_target_ms, int(factory_min_next_visit_at_ms))
        if fac_target_ms > now_i:
            candidates.append((fac_target_ms, "factory_shortest"))
        elif anchor_stage_completed_at_ms is not None and fac_target_ms > int(
            anchor_stage_completed_at_ms
        ):
            candidates.append((now_i, "factory_due_now"))

    farm_target_ms = compute_farm_wakeup_at_ms(
        earliest_farm_ms, delay_s=farm_wakeup_delay_s
    )
    if farm_target_ms is not None:
        if farm_target_ms > now_i:
            candidates.append((farm_target_ms, "farm_shortest"))
        elif farm_stage_completed_at_ms is not None and farm_target_ms > int(
            farm_stage_completed_at_ms
        ):
            candidates.append((now_i, "farm_due_now"))

    if earliest_museum_ms is not None and not isinstance(earliest_museum_ms, bool):
        museum_target_ms = int(earliest_museum_ms)
        if museum_target_ms > now_i:
            candidates.append((museum_target_ms, "museum_due"))

    if earliest_equip_ms is not None and not isinstance(earliest_equip_ms, bool):
        equip_target_ms = int(earliest_equip_ms)
        if equip_target_ms > now_i:
            candidates.append((equip_target_ms, "equip_due"))

    if earliest_pet_breed_ms is not None and not isinstance(
        earliest_pet_breed_ms, bool
    ):
        pet_target_ms = int(earliest_pet_breed_ms)
        if pet_target_ms > now_i:
            candidates.append((pet_target_ms, "pet_breed_due"))

    if earliest_treasure_loot_ms is not None and not isinstance(
        earliest_treasure_loot_ms, bool
    ):
        loot_target_ms = int(earliest_treasure_loot_ms)
        if loot_target_ms > now_i:
            candidates.append((loot_target_ms, "treasure_loot_due"))

    if earliest_free_recruit_ms is not None and not isinstance(
        earliest_free_recruit_ms, bool
    ):
        recruit_target_ms = int(earliest_free_recruit_ms)
        if recruit_target_ms > now_i:
            candidates.append((recruit_target_ms, "free_recruit_due"))

    if earliest_antique_cultivation_ms is not None and not isinstance(
        earliest_antique_cultivation_ms, bool
    ):
        antique_cult_target_ms = int(earliest_antique_cultivation_ms)
        if antique_cult_target_ms > now_i:
            candidates.append((antique_cult_target_ms, "antique_cultivation_due"))

    if earliest_hero_growth_ms is not None and not isinstance(
        earliest_hero_growth_ms, bool
    ):
        hero_growth_target_ms = int(earliest_hero_growth_ms)
        if hero_growth_target_ms > now_i:
            candidates.append((hero_growth_target_ms, "hero_growth_due"))

    if earliest_idle_chest_ms is not None and not isinstance(
        earliest_idle_chest_ms, bool
    ):
        idle_target_ms = int(earliest_idle_chest_ms)
        if idle_target_ms > now_i:
            candidates.append((idle_target_ms, "idle_chest_due"))

    if earliest_league_hangup_ms is not None and not isinstance(
        earliest_league_hangup_ms, bool
    ):
        league_target_ms = int(earliest_league_hangup_ms)
        if league_target_ms > now_i:
            candidates.append((league_target_ms, "league_hangup_due"))

    if earliest_league_challenge_ms is not None and not isinstance(
        earliest_league_challenge_ms, bool
    ):
        league_chal_target_ms = int(earliest_league_challenge_ms)
        if league_chal_target_ms > now_i:
            candidates.append((league_chal_target_ms, "league_challenge_due"))

    if earliest_arena_sweep_ms is not None and not isinstance(
        earliest_arena_sweep_ms, bool
    ):
        arena_target_ms = int(earliest_arena_sweep_ms)
        if arena_target_ms > now_i:
            candidates.append((arena_target_ms, "arena_sweep_due"))

    if earliest_homeland_workshop_ms is not None and not isinstance(
        earliest_homeland_workshop_ms, bool
    ):
        homeland_target_ms = int(earliest_homeland_workshop_ms)
        if homeland_target_ms > now_i:
            candidates.append((homeland_target_ms, "homeland_workshop_due"))

    if earliest_radar_ms is not None and not isinstance(earliest_radar_ms, bool):
        radar_target_ms = int(earliest_radar_ms)
        if radar_target_ms > now_i:
            candidates.append((radar_target_ms, "radar_due"))

    if earliest_floater_ms is not None and not isinstance(earliest_floater_ms, bool):
        floater_target_ms = int(earliest_floater_ms)
        if floater_target_ms > now_i:
            candidates.append((floater_target_ms, "floater_due"))

    if not candidates:
        return fallback_ms, "fallback_5m"

    return min(candidates, key=lambda item: item[0])


def compute_farm_independent_wake_at_ms(
    *,
    now_ms: int,
    earliest_farm_ms: int | None,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    farm_wakeup_delay_s: float = DEFAULT_FARM_WAKEUP_DELAY_S,
    max_single_check_wait_s: float = DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S,
) -> tuple[int, str]:
    """计算农作物单模块独立下次唤醒时刻：min(第 1 波成熟 + 2 分钟, 30 分钟单查上限)，无在田作物或已过期回退保底 5 分钟。"""
    now_i = int(now_ms)
    fallback_ms = now_i + int(round(max(1.0, float(fallback_cooldown_s)) * 1000.0))
    max_wait_ms = now_i + int(round(max(1.0, float(max_single_check_wait_s)) * 1000.0))
    farm_target_ms = compute_farm_wakeup_at_ms(
        earliest_farm_ms, delay_s=farm_wakeup_delay_s
    )
    if farm_target_ms is not None and farm_target_ms > now_i:
        return min(farm_target_ms, max_wait_ms), "farm_shortest"
    return min(fallback_ms, max_wait_ms), "farm_fallback_5m"


def compute_factory_independent_wake_at_ms(
    *,
    now_ms: int,
    earliest_production_ms: int | None,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    factory_min_next_visit_at_ms: int | None = None,
    max_single_check_wait_s: float = DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S,
) -> tuple[int, str]:
    """计算工厂单模块独立下次唤醒时刻：`min(max(全厂最早在产完工, 5 分钟底线), 30 分钟单查上限)`，无在产或已过期回退保底 5 分钟。"""
    now_i = int(now_ms)
    fallback_ms = now_i + int(round(max(1.0, float(fallback_cooldown_s)) * 1000.0))
    max_wait_ms = now_i + int(round(max(1.0, float(max_single_check_wait_s)) * 1000.0))
    if earliest_production_ms is not None and not isinstance(
        earliest_production_ms, bool
    ):
        fac_target_ms = int(earliest_production_ms)
        if factory_min_next_visit_at_ms is not None and not isinstance(
            factory_min_next_visit_at_ms, bool
        ):
            fac_target_ms = max(fac_target_ms, int(factory_min_next_visit_at_ms))
        if fac_target_ms > now_i:
            return min(fac_target_ms, max_wait_ms), "factory_shortest"
    return min(fallback_ms, max_wait_ms), "factory_fallback_5m"


def resolve_default_independent_group_wake_ms(
    group_id: str,
    ctx: CycleContext | None,
    *,
    now_ms: int,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
) -> tuple[int, str]:
    """默认独立循环组下一次唤醒时间解析器（供独立 TaskScheduler 场景直接复用）。"""
    clean_gid = str(group_id or "").strip()
    rt_state = (
        ctx.runtime_state
        if ctx is not None and isinstance(ctx.runtime_state, Mapping)
        else None
    )
    if clean_gid == FARM_LOOP_GROUP_ID:
        earliest_farm_ms = resolve_earliest_farm_mature_ms(
            ctx, runtime_state=rt_state, now_ms=now_ms
        )
        return compute_farm_independent_wake_at_ms(
            now_ms=now_ms,
            earliest_farm_ms=earliest_farm_ms,
            fallback_cooldown_s=fallback_cooldown_s,
        )
    if clean_gid == FACTORY_LOOP_GROUP_ID:
        earliest_factory_ms = resolve_earliest_factory_claim_ms(
            ctx, runtime_state=rt_state
        )
        factory_min_next_visit_ms: int | None = None
        if ctx is not None:
            f_state = getattr(ctx, "factory_progress_state", None)
            f_dyn = getattr(f_state, "dynamic", None) if f_state is not None else None
            if (
                f_dyn is not None
                and getattr(f_dyn, "calibrated", False) is True
                and not getattr(f_dyn, "dirty_reason", None)
            ):
                raw_min_v = getattr(f_dyn, "min_next_visit_at_ms", None)
                if raw_min_v is not None and not isinstance(raw_min_v, bool):
                    factory_min_next_visit_ms = int(raw_min_v)
        return compute_factory_independent_wake_at_ms(
            now_ms=now_ms,
            earliest_production_ms=earliest_factory_ms,
            fallback_cooldown_s=fallback_cooldown_s,
            factory_min_next_visit_at_ms=factory_min_next_visit_ms,
        )
    fallback_ms = int(now_ms) + int(
        round(max(1.0, float(fallback_cooldown_s)) * 1000.0)
    )
    return fallback_ms, "fallback_5m"


__all__ = [
    "ANTIQUE_CORE_ALLOWED_MODULE_IDS",
    "ARENA_ALLOWED_MODULE_IDS",
    "BUILDING_BUBBLES_ALLOWED_TASK_IDS",
    "CITY_WAR_ALLOWED_MODULE_IDS",
    "DAILY_TASKS_ALLOWED_TASK_IDS",
    "DEFAULT_FARM_WAKEUP_DELAY_S",
    "DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD",
    "DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S",
    "EQUIP_ALLOWED_MODULE_IDS",
    "PET_BREED_ALLOWED_MODULE_IDS",
    "TREASURE_LOOT_ALLOWED_MODULE_IDS",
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
    "RADAR_ALLOWED_MODULE_IDS",
    "REWARDED_AD_ALLOWED_MODULE_IDS",
    "SINGLE_MODULE_LOOP_GROUPS",
    "STAGE_AFK_ALLOWED_TASK_IDS",
    "THREE_MODULE_ALLOWED_MODULE_IDS",
    "THREE_MODULE_ORDERED_STAGES",
    "THREE_MODULE_WITH_REWARDED_AD_ALLOWED_MODULE_IDS",
    "TRIAL_ALLOWED_MODULE_IDS",
    "build_single_module_loop_policy",
    "build_three_module_loop_policy",
    "compute_factory_independent_wake_at_ms",
    "compute_farm_independent_wake_at_ms",
    "compute_farm_wakeup_at_ms",
    "compute_shortest_production_wake_at_ms",
    "resolve_default_independent_group_wake_ms",
    "resolve_earliest_antique_cultivation_due_ms",
    "resolve_earliest_arena_sweep_due_ms",
    "resolve_earliest_equip_due_ms",
    "resolve_earliest_pet_breed_due_ms",
    "resolve_earliest_treasure_loot_due_ms",
    "resolve_earliest_factory_claim_ms",
    "resolve_earliest_farm_due_ms",
    "resolve_earliest_farm_mature_ms",
    "resolve_earliest_floater_due_ms",
    "resolve_earliest_free_recruit_due_ms",
    "resolve_earliest_hero_growth_due_ms",
    "resolve_earliest_homeland_workshop_due_ms",
    "resolve_earliest_idle_chest_due_ms",
    "resolve_earliest_league_challenge_due_ms",
    "resolve_earliest_league_hangup_due_ms",
    "resolve_earliest_museum_due_ms",
    "resolve_earliest_radar_due_ms",
]
