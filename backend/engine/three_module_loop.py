"""三模块受控循环编排策略与工厂最短生成时间唤醒计算。

核心契约：
- 仅运行三大基地经济循环模块，并按严格阶段顺序执行：
  1. 农作物模块：`island.farm:harvest` -> `island.farm:replant`
  2. 工厂模块：`island.factory:collect` -> `island.factory:produce`
  3. 基础原料采补模块（主动补采三件套）：`island.gather.salvage:collect` ->
     `island.gather.fishing:collect` -> `island.gather.diving:collect`
- 每轮排空进入轮间冷却后，下次唤醒时刻优先取工厂模块所有在产生产建筑的
  最短剩余生成时间（`min(next_claim_at_ms)`）；仅当无在产队列或无法获取
  有效完工时刻时，回退至保底 5 分钟（300 秒）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CycleLoopPolicy
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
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


def compute_shortest_production_wake_at_ms(
    *,
    now_ms: int,
    earliest_production_ms: int | None,
    fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    anchor_stage_completed_at_ms: int | None = None,
) -> tuple[int, str]:
    """根据工厂最短剩余生成时间与保底时长计算下次循环唤醒时刻。

    返回 `(next_wake_at_ms, source_tag)`：
    - 若存在未到期最短生成时间（`earliest_production_ms > now_ms`），严格按该时刻唤醒
      （即使短于保底 5 分钟或长于 5 分钟）；
    - 若在工厂阶段执行完之后、后续采补期间刚刚到期
      （`anchor_stage_completed_at_ms < earliest_production_ms <= now_ms`），立即于 `now_ms`
      开始下一轮收菜排产；
    - 若无在产队列、无法获取时间，或该过期时间戳在工厂阶段结束时就未能消化（防 0ms 空转），
      回退至保底 `fallback_cooldown_s`（默认 5 分钟）。
    """
    fallback_ms = int(now_ms) + int(round(max(1.0, float(fallback_cooldown_s)) * 1000.0))
    if earliest_production_ms is None:
        return fallback_ms, "fallback_5m"

    target_ms = int(earliest_production_ms)
    if target_ms > int(now_ms):
        return target_ms, "factory_shortest"

    if (
        anchor_stage_completed_at_ms is not None
        and target_ms > int(anchor_stage_completed_at_ms)
    ):
        return int(now_ms), "factory_due_now"

    return fallback_ms, "fallback_5m"


__all__ = [
    "DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S",
    "FACTORY_ANCHOR_STAGE_INDEX",
    "THREE_MODULE_ALLOWED_MODULE_IDS",
    "THREE_MODULE_ORDERED_STAGES",
    "build_three_module_loop_policy",
    "compute_shortest_production_wake_at_ms",
    "resolve_earliest_factory_claim_ms",
]
