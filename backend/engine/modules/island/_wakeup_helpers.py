"""基地玩法域内部共享只读唤醒解析辅助（供 `backend/engine/modules/island/` 各模块复用）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.contracts import WakeupQueryView

DEFAULT_ISLAND_FALLBACK_COOLDOWN_S: float = 300.0
DEFAULT_FARM_WAKEUP_DELAY_S: float = 120.0
DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S: float = 1800.0
DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S: float = 1800.0


def extract_positive_int(raw: Any) -> int | None:
    """将输入值归一化为严格正整数毫秒时间戳（拒绝 `bool`、非数值与 `<= 0`）。"""
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def resolve_module_cooldown_due_ms(
    view: WakeupQueryView,
    *,
    module_id: str,
    output_key: str,
    cooldown_key: str,
    filter_future: bool = True,
) -> int | None:
    """只读读取单模块单一冷却键的最新到期时间戳（合并模块输出与 `cooldowns`/`moduleCooldowns` 双源）。

    行为约束：
    - 扁平 `cooldowns["{module_id}:{cooldown_key}"]` 与嵌套 `moduleCooldowns[module_id][cooldown_key]`
      同键并存时取 `max(...)`，防止滞留旧值覆盖新写入冷却；
    - 与当轮模块输出 `next_due_at_ms` 合并后取有效（严格未来，当 `filter_future=True`）最小值 `min(...)`。
    """
    candidates: list[int] = []
    if output_key:
        raw_out = view.get_module_output(output_key)
        due_out = extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        if due_out is not None:
            candidates.append(due_out)

    rt_map = view.runtime_state
    if isinstance(rt_map, Mapping):
        rt_candidates: list[int] = []
        flat_cds = rt_map.get("cooldowns")
        if isinstance(flat_cds, Mapping):
            cd_ts = extract_positive_int(flat_cds.get(f"{module_id}:{cooldown_key}"))
            if cd_ts is not None:
                rt_candidates.append(cd_ts)
        mod_cds = rt_map.get("moduleCooldowns")
        if isinstance(mod_cds, Mapping):
            m_cd = mod_cds.get(module_id)
            if isinstance(m_cd, Mapping):
                cd_ts = extract_positive_int(m_cd.get(cooldown_key))
                if cd_ts is not None:
                    rt_candidates.append(cd_ts)
        if rt_candidates:
            candidates.append(max(rt_candidates))

    if not candidates:
        return None
    if filter_future:
        future = [ts for ts in candidates if ts > int(view.now_ms)]
        return min(future) if future else None
    return min(candidates)


__all__ = [
    "DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S",
    "DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S",
    "DEFAULT_FARM_WAKEUP_DELAY_S",
    "DEFAULT_ISLAND_FALLBACK_COOLDOWN_S",
    "extract_positive_int",
    "resolve_module_cooldown_due_ms",
]
