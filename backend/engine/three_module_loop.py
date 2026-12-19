"""三模块受控循环编排策略与工厂/农田联合最短生成时间唤醒计算。

核心契约：
- 仅运行三大基地经济循环模块，并按严格阶段顺序执行：
  1. 农作物模块：`island.farm:harvest` -> `island.farm:replant`
  2. 工厂模块：`island.factory:collect` -> `island.factory:produce`
  3. 基础原料采补模块（主动补采三件套）：`island.gather.salvage:collect` ->
     `island.gather.fishing:collect` -> `island.gather.diving:collect`
- 每轮排空进入轮间冷却后，下次唤醒时刻取工厂在产最短剩余生成时间（`min(next_claim_at_ms)`）
  与农田在田作物最早成熟时间（`min(mature_at_ms)`）中的更早者；仅当两者均无有效在产/生长
  完工时刻时，回退至保底 5 分钟（300 秒）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CycleLoopPolicy
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.modules.island.factory_unified.skip_gate import (
    compute_earliest_factory_wakeup_ms,
)

DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S: float = 300.0

THREE_MODULE_ALLOWED_MODULE_IDS: tuple[str, ...] = (
    "island.farm",
    "island.factory",
    "island.gather.salvage",
    "island.gather.fishing",
    "island.gather.diving",
)

THREE_MODULE_ORDERED_STAGES: tuple[tuple[str, ...], ...] = (
    ("island.farm:harvest", "island.farm:replant"),
    ("island.factory:collect", "island.factory:produce"),
    (
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    ),
)

FACTORY_ANCHOR_STAGE_INDEX: int = 1


def build_three_module_loop_policy(
    *,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
) -> CycleLoopPolicy:
    """构造「农作物 -> 工厂 -> 基础原料采补（拾荒/钓鱼/潜水）」三模块循环策略。"""
    return CycleLoopPolicy(
        allowed_module_ids=THREE_MODULE_ALLOWED_MODULE_IDS,
        ordered_task_stages=THREE_MODULE_ORDERED_STAGES,
        fallback_cooldown_s=max(1.0, float(fallback_cooldown_s)),
        use_shortest_production_wakeup=True,
        wakeup_anchor_stage_index=FACTORY_ANCHOR_STAGE_INDEX,
        strict_stage_soft_facts=True,
        allow_idle_fill_recheck=False,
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
        if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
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
                flat_ts = _extract_positive_int(flat_cds.get("island.farm:nextMatureAt"))
                if flat_ts is not None:
                    candidates.append(flat_ts)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        if future:
            return min(future)
    return min(candidates)


def compute_shortest_production_wake_at_ms(
    *,
    now_ms: int,
    earliest_production_ms: int | None,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    anchor_stage_completed_at_ms: int | None = None,
    earliest_farm_ms: int | None = None,
    farm_stage_completed_at_ms: int | None = None,
) -> tuple[int, str]:
    """根据工厂最短剩余生成时间、农田最早成熟时间与保底时长计算下次循环唤醒时刻。

    返回 `(next_wake_at_ms, source_tag)`：
    - 分别评估工厂（`earliest_production_ms`）与农田（`earliest_farm_ms`）：
      - 若未到期（`target_ms > now_ms`），纳入候选 `(target_ms, "<src>_shortest")`；
      - 若在其阶段执行完后、后续阶段期间刚刚到期（`stage_completed_ms < target_ms <= now_ms`），
        纳入立即唤醒候选 `(now_ms, "<src>_due_now")`；
      - 若在对应阶段结束前已过期（未能消化），视为陈旧过期时间忽略防 0ms 空转；
    - 在全部有效候选中取最早时刻唤醒；若均无有效候选，回退至保底 `fallback_cooldown_s`（默认 5 分钟）。
    """
    fallback_ms = int(now_ms) + int(round(max(1.0, float(fallback_cooldown_s)) * 1000.0))
    now_i = int(now_ms)

    candidates: list[tuple[int, str]] = []
    sources: tuple[tuple[int | None, int | None, str], ...] = (
        (earliest_production_ms, anchor_stage_completed_at_ms, "factory"),
        (earliest_farm_ms, farm_stage_completed_at_ms, "farm"),
    )
    for raw_ms, stage_done_ms, tag in sources:
        if raw_ms is None:
            continue
        target_ms = int(raw_ms)
        if target_ms > now_i:
            candidates.append((target_ms, f"{tag}_shortest"))
        elif stage_done_ms is not None and target_ms > int(stage_done_ms):
            candidates.append((now_i, f"{tag}_due_now"))

    if not candidates:
        return fallback_ms, "fallback_5m"

    return min(candidates, key=lambda item: item[0])


__all__ = [
    "DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S",
    "FACTORY_ANCHOR_STAGE_INDEX",
    "THREE_MODULE_ALLOWED_MODULE_IDS",
    "THREE_MODULE_ORDERED_STAGES",
    "build_three_module_loop_policy",
    "compute_shortest_production_wake_at_ms",
    "resolve_earliest_factory_claim_ms",
    "resolve_earliest_farm_mature_ms",
]
