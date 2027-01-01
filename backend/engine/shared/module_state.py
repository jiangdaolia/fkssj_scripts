"""跨玩法域共享的模块冷却与当日台账持久化深模块（ADR-0039 / ADR-0040 / #368）。

职责边界：
- 单一真值源收口全仓所有玩法模块对 `runtime_state["cooldowns"]` / `runtime_state["moduleCooldowns"]`
  与 `daily_ledger["moduleStates"]` 的读取、跨日隔离、原子双写与 `EngineSink` 持久化同步；
- 独立于周活动策略（`weekly_policy.py`），仅依赖标准库与 `backend.engine.shared.time_utils`，
  确保 `backend/engine/shared/` 严格无环 DAG。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import inspect
from typing import Any

from backend.engine.shared.time_utils import (
    format_shanghai_day,
    normalize_shanghai_day_token,
)


def extract_positive_int(raw: Any) -> int | None:
    """将输入值归一化为严格正整数（拒绝 `bool`、`None`、非数值与 `<= 0`）。"""
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def read_module_cooldown_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    cooldown_key: str,
) -> int | None:
    """兼容扁平 `cooldowns` 与嵌套 `moduleCooldowns` 读取模块持久化冷却正整数（ms）。

    双源并存时取 `max(...)`，防止滞留旧值覆盖新写入的更晚冷却到期时刻。
    """
    if not isinstance(runtime_state, Mapping):
        return None
    clean_mod = str(module_id or "").strip()
    clean_key = str(cooldown_key or "").strip()
    if not clean_mod or not clean_key:
        return None

    candidates: list[int] = []
    flat_cds = runtime_state.get("cooldowns")
    if isinstance(flat_cds, Mapping):
        val = extract_positive_int(flat_cds.get(f"{clean_mod}:{clean_key}"))
        if val is not None:
            candidates.append(val)

    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        m_cd = mod_cds.get(clean_mod)
        if isinstance(m_cd, Mapping):
            val = extract_positive_int(m_cd.get(clean_key))
            if val is not None:
                candidates.append(val)

    return max(candidates) if candidates else None


def read_module_cooldown_value(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    cooldown_key: str,
    *,
    pick_max_numeric: bool = False,
) -> Any:
    """兼容扁平 `cooldowns` 与嵌套 `moduleCooldowns` 读取通用模块冷却/状态标量键。

    - 当 `pick_max_numeric=True` 且双源均为非布尔数值时返回较大者；
    - 否则若双源存在任一非 `None` 值，优先返回扁平视图，缺失时回退嵌套视图。
    """
    if not isinstance(runtime_state, Mapping):
        return None
    clean_mod = str(module_id or "").strip()
    clean_key = str(cooldown_key or "").strip()
    if not clean_mod or not clean_key:
        return None

    flat_cds = runtime_state.get("cooldowns")
    mod_cds = runtime_state.get("moduleCooldowns")
    m_cd = mod_cds.get(clean_mod) if isinstance(mod_cds, Mapping) else None

    flat_val = flat_cds.get(f"{clean_mod}:{clean_key}") if isinstance(flat_cds, Mapping) else None
    nested_val = m_cd.get(clean_key) if isinstance(m_cd, Mapping) else None

    flat_is_num = isinstance(flat_val, (int, float)) and not isinstance(flat_val, bool)
    nested_is_num = isinstance(nested_val, (int, float)) and not isinstance(nested_val, bool)
    if pick_max_numeric and flat_is_num and nested_is_num:
        return max(flat_val, nested_val)
    if flat_val is not None:
        return flat_val
    return nested_val


def read_module_cooldown_day_token(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    cooldown_key: str,
) -> str | None:
    """兼容双源读取并归一化为 `YYYY-MM-DD` 自然日标记（双源并存取最新自然日 `max`）。"""
    if not isinstance(runtime_state, Mapping):
        return None
    clean_mod = str(module_id or "").strip()
    clean_key = str(cooldown_key or "").strip()
    if not clean_mod or not clean_key:
        return None

    candidates: list[str] = []
    flat_cds = runtime_state.get("cooldowns")
    if isinstance(flat_cds, Mapping):
        norm = normalize_shanghai_day_token(flat_cds.get(f"{clean_mod}:{clean_key}"))
        if norm is not None:
            candidates.append(norm)

    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        m_cd = mod_cds.get(clean_mod)
        if isinstance(m_cd, Mapping):
            norm = normalize_shanghai_day_token(m_cd.get(clean_key))
            if norm is not None:
                candidates.append(norm)

    return max(candidates) if candidates else None


def _normalize_cooldown_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return int(val)
    return val


def _can_persist_to_sink_cooldowns(updates: Mapping[str, Any]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for k, v in updates.items():
        if v is None:
            out[str(k)] = None
        elif isinstance(v, bool):
            out[str(k)] = int(v)
        elif isinstance(v, int):
            out[str(k)] = int(v)
        else:
            try:
                out[str(k)] = int(v)
            except (TypeError, ValueError):
                # 非整型标记跳过 SQLite 整型表写，仅在内存视图双写（兼容既有测试桩）
                continue
    return out


async def persist_module_cooldowns(
    ctx: Any,
    module_id: str,
    updates: Mapping[str, Any],
    *,
    runtime_extras: Mapping[str, Any] | None = None,
    remove_runtime_keys: Sequence[str] = (),
    replace: bool = False,
) -> None:
    """将模块冷却补丁原子持久化至 `EngineSink` 并同步双写 `ctx.runtime_state` 扁平与嵌套视图。

    关键不变量：
    1. 先落盘至 `ctx.update_module_cooldowns`（若 `ctx` 与 `sink` 支持），防止后续 `sink.get_runtime_state()`
       覆盖掉尚未刷入的 `runtime_extras` 或内存镜像；
    2. 再基于最新 `ctx.runtime_state` 同步更新 `cooldowns["{module_id}:{key}"]` 与
       `moduleCooldowns[module_id][key]`，并合并 `runtime_extras` / 移除 `remove_runtime_keys`。
    """
    clean_mod = str(module_id or "").strip()
    if not clean_mod:
        return
    normalized_updates = {str(k): _normalize_cooldown_value(v) for k, v in updates.items()}

    if normalized_updates and hasattr(ctx, "update_module_cooldowns"):
        sink = getattr(ctx, "sink", None)
        if sink is None or hasattr(sink, "update_module_cooldowns"):
            sink_patch = _can_persist_to_sink_cooldowns(normalized_updates)
            if sink_patch or replace:
                if replace:
                    await ctx.update_module_cooldowns(clean_mod, sink_patch, replace=True)
                else:
                    await ctx.update_module_cooldowns(clean_mod, sink_patch)

    raw_rt = getattr(ctx, "runtime_state", None)
    updated_rt: dict[str, Any] = dict(raw_rt) if isinstance(raw_rt, Mapping) else {}

    cooldowns = dict(updated_rt.get("cooldowns") or {})
    if replace:
        prefix = f"{clean_mod}:"
        for existing_key in list(cooldowns.keys()):
            if str(existing_key).startswith(prefix):
                cooldowns.pop(existing_key, None)

    mod_cds_raw = updated_rt.get("moduleCooldowns")
    mod_cds = dict(mod_cds_raw) if isinstance(mod_cds_raw, Mapping) else {}
    cur_mod_cd = (
        {}
        if replace
        else (
            dict(mod_cds.get(clean_mod) or {})
            if isinstance(mod_cds.get(clean_mod), Mapping)
            else {}
        )
    )

    for key, val in normalized_updates.items():
        ns_key = f"{clean_mod}:{key}"
        if val is None:
            cooldowns.pop(ns_key, None)
            cur_mod_cd.pop(key, None)
        else:
            cooldowns[ns_key] = val
            cur_mod_cd[key] = val

    mod_cds[clean_mod] = cur_mod_cd
    updated_rt["cooldowns"] = cooldowns
    updated_rt["moduleCooldowns"] = mod_cds

    if runtime_extras:
        for ek, ev in runtime_extras.items():
            updated_rt[str(ek)] = ev
    for rk in remove_runtime_keys:
        updated_rt.pop(str(rk), None)

    ctx.runtime_state = updated_rt


def _extract_module_state_from_ledger(
    ledger: Any,
    module_id: str,
    *,
    day_key: str,
    require_exact_day_when_present: bool = False,
) -> Mapping[str, Any] | None:
    if not isinstance(ledger, Mapping):
        return None
    ledger_day = str(ledger.get("dayKey") or "").strip()
    if day_key:
        if require_exact_day_when_present:
            if ledger_day != day_key:
                return None
        elif ledger_day and ledger_day != day_key:
            return None
    mod_states = ledger.get("moduleStates")
    if isinstance(mod_states, Mapping):
        raw = mod_states.get(module_id)
        if isinstance(raw, Mapping):
            return raw
    return None


def read_module_daily_state(
    module_id: str,
    *,
    day_key: str = "",
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
    runtime_state: Mapping[str, Any] | None = None,
    allow_store_fallback: bool = False,
) -> Mapping[str, Any]:
    """按 `daily_ledger` → `view` → `ctx`（可选 `store` 兜底）→ `runtime_state` 顺序读取指定模块当日持久化状态。

    当 `day_key` 与数据源 `dayKey` 均非空且不一致时严格返回 `{}`，防止跨自然日脏数据串联。
    """
    clean_mod = str(module_id or "").strip()
    clean_day = str(day_key or "").strip()
    if not clean_mod:
        return {}

    found = _extract_module_state_from_ledger(daily_ledger, clean_mod, day_key=clean_day)
    if found is not None:
        return found

    if view is not None:
        v_day = str(getattr(view, "day_key", "") or "").strip()
        if not clean_day or not v_day or v_day == clean_day:
            getter = getattr(view, "get_module_daily_state", None)
            if callable(getter):
                raw = getter(clean_mod)
                if isinstance(raw, Mapping) and raw:
                    return raw
        found = _extract_module_state_from_ledger(
            getattr(view, "daily_ledger", None), clean_mod, day_key=clean_day
        )
        if found is not None:
            return found

    if ctx is not None:
        c_ledger = getattr(ctx, "daily_ledger", None)
        if allow_store_fallback and clean_day:
            found = _extract_module_state_from_ledger(
                c_ledger, clean_mod, day_key=clean_day, require_exact_day_when_present=True
            )
            if found is not None:
                return found
            sink = getattr(ctx, "sink", None)
            store = getattr(sink, "store", None) if sink is not None else None
            if store is not None and hasattr(store, "get_module_daily_state"):
                try:
                    raw = store.get_module_daily_state(
                        int(getattr(ctx, "account_id", 0)),
                        clean_mod,
                        day_key=clean_day,
                    )
                    if isinstance(raw, Mapping) and raw:
                        return raw
                except Exception:
                    pass
            if isinstance(c_ledger, Mapping) and not str(c_ledger.get("dayKey") or "").strip():
                found = _extract_module_state_from_ledger(c_ledger, clean_mod, day_key="")
                if found is not None:
                    return found
        else:
            found = _extract_module_state_from_ledger(c_ledger, clean_mod, day_key=clean_day)
            if found is not None:
                return found

    if isinstance(runtime_state, Mapping):
        ds = runtime_state.get("daily_state")
        if isinstance(ds, Mapping):
            raw = ds.get(clean_mod)
            if isinstance(raw, Mapping) and raw:
                return raw

    return {}


def _filter_supported_kwargs(fn: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """按目标可调用对象签名过滤关键字参数，兼容精简测试桩与完整 `EngineSink`。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


async def persist_module_daily_state(
    ctx: Any,
    module_id: str,
    patch: Mapping[str, Any],
    *,
    day_key: str | None = None,
    now_ms: int | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    """将模块当日状态补丁持久化写入 SQLite 日台账，并同步刷新 `ctx.daily_ledger` 与 `ctx.day_key`。"""
    clean_mod = str(module_id or "").strip()
    clean_patch = copy.deepcopy(dict(patch))

    resolved_now = (
        int(now_ms)
        if now_ms is not None
        else (int(ctx.now_ms()) if callable(getattr(ctx, "now_ms", None)) else 0)
    )
    resolved_day = (
        str(day_key).strip()
        if day_key is not None and str(day_key).strip()
        else (
            format_shanghai_day(resolved_now)
            if resolved_now > 0
            else str(getattr(ctx, "day_key", "") or "").strip()
        )
    )

    sink = getattr(ctx, "sink", None)
    if sink is not None and hasattr(sink, "update_module_daily_state"):
        sink_kwargs: dict[str, Any] = {}
        if resolved_day:
            sink_kwargs["day_key"] = resolved_day
        if resolved_now > 0:
            sink_kwargs["now_ms"] = resolved_now
        if replace:
            sink_kwargs["replace"] = True
        updated = await sink.update_module_daily_state(
            int(getattr(ctx, "account_id", 0)),
            clean_mod,
            clean_patch,
            **_filter_supported_kwargs(sink.update_module_daily_state, sink_kwargs),
        )
        if hasattr(sink, "get_daily_ledger"):
            get_kwargs: dict[str, Any] = {}
            if resolved_day:
                get_kwargs["day_key"] = resolved_day
            if resolved_now > 0:
                get_kwargs["now_ms"] = resolved_now
            refreshed = await sink.get_daily_ledger(
                int(getattr(ctx, "account_id", 0)),
                **_filter_supported_kwargs(sink.get_daily_ledger, get_kwargs),
            )
            if resolved_day:
                ctx.day_key = resolved_day
            ctx.daily_ledger = dict(refreshed) if isinstance(refreshed, Mapping) else refreshed
        else:
            ledger = dict(getattr(ctx, "daily_ledger", None) or {})
            if resolved_day:
                ledger["dayKey"] = resolved_day
            mod_states = dict(ledger.get("moduleStates") or {})
            cur = {} if replace else copy.deepcopy(dict(mod_states.get(clean_mod) or {}))
            cur.update(clean_patch)
            mod_states[clean_mod] = cur
            ledger["moduleStates"] = mod_states
            ctx.daily_ledger = ledger
        if isinstance(updated, Mapping):
            return copy.deepcopy(dict(updated))
        cur_after = read_module_daily_state(clean_mod, day_key=resolved_day, ctx=ctx)
        return copy.deepcopy(dict(cur_after))

    if hasattr(ctx, "update_module_daily_state"):
        if replace:
            updated = await ctx.update_module_daily_state(clean_mod, clean_patch, replace=True)
        else:
            updated = await ctx.update_module_daily_state(clean_mod, clean_patch)
        if resolved_day and isinstance(getattr(ctx, "daily_ledger", None), dict):
            ctx.daily_ledger.setdefault("dayKey", resolved_day)
        if isinstance(updated, Mapping):
            return copy.deepcopy(dict(updated))
        cur_after = read_module_daily_state(clean_mod, day_key=resolved_day, ctx=ctx)
        return copy.deepcopy(dict(cur_after))

    ledger = dict(getattr(ctx, "daily_ledger", None) or {})
    existing_day = str(ledger.get("dayKey") or "").strip()
    if resolved_day and existing_day and existing_day != resolved_day:
        ledger["moduleStates"] = {}
    if resolved_day:
        ledger["dayKey"] = resolved_day
        if hasattr(ctx, "day_key"):
            ctx.day_key = resolved_day
    mod_states = dict(ledger.get("moduleStates") or {})
    cur = {} if replace else copy.deepcopy(dict(mod_states.get(clean_mod) or {}))
    cur.update(clean_patch)
    mod_states[clean_mod] = cur
    ledger["moduleStates"] = mod_states
    ctx.daily_ledger = ledger
    return copy.deepcopy(cur)


__all__ = [
    "extract_positive_int",
    "persist_module_cooldowns",
    "persist_module_daily_state",
    "read_module_cooldown_day_token",
    "read_module_cooldown_ms",
    "read_module_cooldown_value",
    "read_module_daily_state",
]
