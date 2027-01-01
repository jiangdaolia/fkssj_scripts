"""农田持久化冷却、独立循环唤醒计算、跳过门禁与事实/账本读写模块（Layer 3）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import WakeupCandidate, WakeupQueryView
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.modules.island._wakeup_helpers import (
    DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S,
    DEFAULT_FARM_WAKEUP_DELAY_S,
    DEFAULT_ISLAND_FALLBACK_COOLDOWN_S,
    extract_positive_int,
)
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FarmHarvestSnapshot,
)
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    DEFAULT_CROP_YIELD_PER_PLOT,
    DEFAULT_NATIVE_STOCK_CAP,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.vision_io import (
    sync_daily_ledger_to_ctx,
    sync_runtime_state_to_ctx,
)

from . import grid as _farm_grid
from .layout import (
    FACT_FACTORY_SNAPSHOT,
    FACT_FARM_PLOTS,
    FARM_COOLDOWN_NEXT_MATURE_AT_KEY,
    FARM_COOLDOWN_NEXT_WAKE_AT_KEY,
    FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY,
    FARM_MAX_SINGLE_CHECK_WAIT_S,
    FARM_MAX_VALID_MATURE_REMAINING_S,
    SEED_FACTORY_OFFICIAL_NAME,
    _FARM_FRESH_PLANTED_META_KEY,
    _FARM_SKIP_GATE_KEY,
    _resolve_projection_farm,
)
from .vision import compute_dynamic_crop_caps


async def _load_farm_runtime_state(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, Any]:
    if ctx.sink is not None:
        rs = dict(await ctx.sink.get_runtime_state(ctx.account_id))
        sync_runtime_state_to_ctx(ctx, rs)
        return rs
    return dict(ctx.runtime_state or {})


async def _persist_farm_plots(
    ctx: TaskExecutionContext | CycleContext,
    upsert_map: Mapping[int, Mapping[str, Any]],
    *,
    remove_plots: Sequence[int] | None = None,
    now_ms: int,
) -> dict[str, Any]:
    if ctx.sink is not None:
        saved = dict(
            await ctx.sink.upsert_farm_plots(
                ctx.account_id,
                dict(upsert_map),
                remove_plots=list(remove_plots) if remove_plots else None,
                now_ms=now_ms,
            )
        )
    else:
        saved = dict(ctx.runtime_state or {})
        plots = dict(saved.get("farmPlots") or {})
        if remove_plots:
            for ridx in remove_plots:
                plots.pop(str(ridx), None)
        for pidx, payload in upsert_map.items():
            plots[str(pidx)] = dict(payload)
        saved["farmPlots"] = plots
    sync_runtime_state_to_ctx(ctx, saved)
    return saved


def invalidate_farm_progress_on_human_yield(
    ctx: TaskExecutionContext | CycleContext | None,
    *,
    reason: str = "human_yield",
) -> None:
    """人工退让或引擎重启后失效农田 0 点击跳过门禁，确保下轮重新巡检农田状态。"""
    if ctx is None:
        return
    gate = ctx.get_module_output(_FARM_SKIP_GATE_KEY)
    if isinstance(gate, dict):
        gate = dict(gate)
        gate["invalidated"] = True
        gate["invalidated_reason"] = str(reason or "human_yield")
        ctx.set_module_output(_FARM_SKIP_GATE_KEY, gate)
    else:
        ctx.set_module_output(
            _FARM_SKIP_GATE_KEY,
            {"invalidated": True, "invalidated_reason": str(reason or "human_yield")},
        )
    ctx.set_module_output(_FARM_FRESH_PLANTED_META_KEY, {})


def _load_observed_crop_durations_s(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    """从 `island.farm` 当日状态读取已自动观测学习的作物真实生长耗时（秒）。"""
    out: dict[str, int] = {}
    if ctx.sink is not None and hasattr(ctx.sink, "store"):
        daily = ctx.get_module_daily_state("island.farm")
    else:
        dl = ctx.daily_ledger if isinstance(ctx.daily_ledger, Mapping) else {}
        ms = dl.get("moduleStates") if isinstance(dl, Mapping) else None
        daily = ms.get("island.farm") if isinstance(ms, Mapping) else {}
    raw = daily.get("observedCropDurationsS") if isinstance(daily, Mapping) else None
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            clean_k = str(k or "").strip()
            if not clean_k or isinstance(v, bool) or v is None:
                continue
            try:
                sec = int(round(float(v)))
            except (TypeError, ValueError):
                continue
            if sec > 0:
                out[clean_k] = sec
    return out


async def _persist_observed_crop_durations_s(
    ctx: TaskExecutionContext | CycleContext,
    durations: Mapping[str, int],
) -> None:
    clean = {
        str(k).strip(): int(v)
        for k, v in durations.items()
        if str(k).strip() and int(v) > 0
    }
    if not clean:
        return
    if ctx.sink is not None and hasattr(ctx.sink, "update_module_daily_state"):
        await ctx.update_module_daily_state(
            "island.farm", {"observedCropDurationsS": clean}
        )
        return
    dl = dict(ctx.daily_ledger or {})
    ms = dict(dl.get("moduleStates") or {})
    farm_st = dict(ms.get("island.farm") or {})
    farm_st["observedCropDurationsS"] = clean
    ms["island.farm"] = farm_st
    dl["moduleStates"] = ms
    sync_daily_ledger_to_ctx(ctx, dl)


def _compute_farm_cfg_sig(farm_cfg: Any) -> int:
    """计算农田关键种植参数配置指纹（正整数，与 `update_module_cooldowns` 整数契约一致），供持久化独立冷却检测热更穿透。"""
    targets = [
        (
            str(getattr(c, "item_id", "")),
            int(getattr(c, "priority", 0)),
            int(getattr(c, "stock", 0)),
            bool(getattr(c, "stock_to_cap", False)),
        )
        for c in (getattr(farm_cfg, "crop_targets", ()) or ())
    ]
    payload = {
        "plantMode": str(getattr(farm_cfg, "plant_mode", "automatic") or "automatic"),
        "seedFactory": bool(getattr(farm_cfg, "use_seed_factory_on_shortage", False)),
        "demandPriority": [
            str(x) for x in (getattr(farm_cfg, "active_demand_priority", ()) or ())
        ],
        "cropTargets": targets,
    }
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = int.from_bytes(hashlib.blake2b(raw, digest_size=6).digest(), "big")
    return digest if digest > 0 else 1


def _read_farm_cooldown_value(
    runtime_state: Mapping[str, Any] | None,
    key: str,
    *,
    pick_max: bool = True,
) -> Any:
    """合并读取扁平 `cooldowns` 与嵌套 `moduleCooldowns['island.farm']` 冷却键。"""
    if not isinstance(runtime_state, Mapping):
        return None
    flat_cds = runtime_state.get("cooldowns")
    mod_cds = runtime_state.get("moduleCooldowns")
    farm_cd = mod_cds.get("island.farm") if isinstance(mod_cds, Mapping) else None
    flat_val = (
        flat_cds.get(f"island.farm:{key}") if isinstance(flat_cds, Mapping) else None
    )
    nested_val = farm_cd.get(key) if isinstance(farm_cd, Mapping) else None
    flat_is_num = isinstance(flat_val, (int, float)) and not isinstance(flat_val, bool)
    nested_is_num = isinstance(nested_val, (int, float)) and not isinstance(
        nested_val, bool
    )
    if not pick_max:
        if flat_is_num:
            return int(flat_val)
        if nested_is_num:
            return int(nested_val)
        return flat_val if flat_val is not None else nested_val
    if flat_is_num:
        if nested_is_num:
            return max(int(flat_val), int(nested_val))
        return int(flat_val)
    if nested_is_num:
        return int(nested_val)
    return nested_val if nested_val is not None else flat_val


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


def _read_farm_output_from_source(source: Any, key: str) -> Any:
    if source is None:
        return None
    task_getter = getattr(source, "get_task_output", None)
    if callable(task_getter):
        return task_getter(key)
    out_getter = getattr(source, "get_output", None)
    if callable(out_getter):
        return out_getter(key)
    return None


def resolve_earliest_farm_mature_ms(
    source: Any,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """从农田波次晶格快照、`farmPlots` 台账与 `island.farm:nextMatureAt` 汇总最早作物成熟时间戳。"""
    candidates: list[int] = []

    if source is not None:
        wave_state = _read_farm_output_from_source(source, FARM_WAVE_STATE_KEY)
        if isinstance(wave_state, Mapping):
            lattice = wave_state.get("farm_lattice")
            if lattice is not None and hasattr(lattice, "earliest_mature_at_ms"):
                lat_min = extract_positive_int(lattice.earliest_mature_at_ms())
                if lat_min is not None:
                    candidates.append(lat_min)
            if not candidates:
                wave_next = extract_positive_int(wave_state.get("next_mature_at_ms"))
                if wave_next is not None:
                    candidates.append(wave_next)

        if not candidates:
            skip_gate = _read_farm_output_from_source(source, _FARM_SKIP_GATE_KEY)
            if isinstance(skip_gate, Mapping) and not skip_gate.get("invalidated"):
                gate_next = extract_positive_int(skip_gate.get("next_mature_at_ms"))
                if gate_next is not None:
                    candidates.append(gate_next)

    rt_map = runtime_state
    if (
        rt_map is None
        and source is not None
        and isinstance(getattr(source, "runtime_state", None), Mapping)
    ):
        rt_map = source.runtime_state
    if not candidates and isinstance(rt_map, Mapping):
        farm_plots = rt_map.get("farmPlots")
        if isinstance(farm_plots, Mapping):
            for entry in farm_plots.values():
                if not isinstance(entry, Mapping):
                    continue
                m_ts = extract_positive_int(entry.get("matureAt"))
                if m_ts is not None:
                    candidates.append(m_ts)
        if not candidates:
            mod_cds = rt_map.get("moduleCooldowns")
            if isinstance(mod_cds, Mapping):
                farm_cd = mod_cds.get("island.farm")
                if isinstance(farm_cd, Mapping):
                    cd_ts = extract_positive_int(farm_cd.get("nextMatureAt"))
                    if cd_ts is not None:
                        candidates.append(cd_ts)
        if not candidates:
            flat_cds = rt_map.get("cooldowns")
            if isinstance(flat_cds, Mapping):
                flat_ts = extract_positive_int(flat_cds.get("island.farm:nextMatureAt"))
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


def compute_farm_independent_wake_at_ms(
    *,
    now_ms: int,
    earliest_farm_ms: int | None,
    fallback_cooldown_s: float = DEFAULT_ISLAND_FALLBACK_COOLDOWN_S,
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


def resolve_stored_farm_wake_at_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    now_ms: int,
    farm_cfg: Any = None,
) -> tuple[int | None, str]:
    """从持久化冷却读取农田独立循环下次唤醒时刻（配置指纹变化即时穿透；多源取更早未来时刻）。"""
    if not isinstance(runtime_state, Mapping):
        return None, ""
    if farm_cfg is not None:
        stored_sig = _read_farm_cooldown_value(
            runtime_state, FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY, pick_max=False
        )
        if isinstance(stored_sig, int) and stored_sig > 0:
            if stored_sig != _compute_farm_cfg_sig(farm_cfg):
                return None, "cfg_changed"

    now_i = int(now_ms)
    max_valid_wake_ms = now_i + (FARM_MAX_VALID_MATURE_REMAINING_S + 600) * 1000
    max_single_check_ms = now_i + FARM_MAX_SINGLE_CHECK_WAIT_S * 1000
    candidates: list[tuple[int, str]] = []
    raw_mature = _read_farm_cooldown_value(
        runtime_state, FARM_COOLDOWN_NEXT_MATURE_AT_KEY
    )
    if isinstance(raw_mature, int) and raw_mature > 0:
        mature_wake = compute_farm_wakeup_at_ms(raw_mature)
        if mature_wake is not None and now_i < mature_wake <= max_valid_wake_ms:
            candidates.append(
                (min(int(mature_wake), max_single_check_ms), "farm_shortest")
            )
    raw_wake = _read_farm_cooldown_value(runtime_state, FARM_COOLDOWN_NEXT_WAKE_AT_KEY)
    if isinstance(raw_wake, int) and now_i < raw_wake <= max_valid_wake_ms:
        candidates.append((min(int(raw_wake), max_single_check_ms), "farm_fallback_5m"))
    if not candidates:
        return None, ""
    return min(candidates, key=lambda item: item[0])


def _format_farm_wait_summary(
    wake_at_ms: int,
    wake_tag: str,
    *,
    has_planted_crops: bool = False,
) -> str:
    hhmm = format_shanghai_hhmmss(int(wake_at_ms))
    if wake_tag == "farm_shortest":
        return f"等待作物成熟（{hhmm} 启动）"
    if has_planted_crops:
        return f"已补种作物待采样成熟时长，5 分钟后复检（{hhmm}）"
    return f"农田暂无在田作物，5 分钟后复检（{hhmm}）"


async def _apply_farm_cooldown_updates(
    ctx: TaskExecutionContext | CycleContext,
    updates: Mapping[str, int | None],
) -> None:
    """统一将农田模块冷却键值写入 `sink` 或内存 `runtime_state`（扁平/嵌套双视图同步）。"""
    if ctx.sink is not None and hasattr(ctx.sink, "update_module_cooldowns"):
        await ctx.update_module_cooldowns("island.farm", dict(updates))
        return
    rt = dict(ctx.runtime_state or {})
    mod_cds = dict(rt.get("moduleCooldowns") or {})
    farm_cd = dict(mod_cds.get("island.farm") or {})
    cds_flat = dict(rt.get("cooldowns") or {})
    for k, v in updates.items():
        flat_key = f"island.farm:{k}"
        if v is None:
            farm_cd.pop(k, None)
            cds_flat.pop(flat_key, None)
        else:
            farm_cd[k] = v
            cds_flat[flat_key] = v
    mod_cds["island.farm"] = farm_cd
    rt["moduleCooldowns"] = mod_cds
    rt["cooldowns"] = cds_flat
    sync_runtime_state_to_ctx(ctx, rt)


async def _persist_farm_cooldowns(
    ctx: TaskExecutionContext | CycleContext,
    *,
    next_mature_at_ms: int | None,
    next_wake_at_ms: int | None,
    cfg_sig: int | None = None,
) -> None:
    """将农田独立循环冷却键（`nextMatureAt`、`nextWakeAt`、`nextWakeCfgSig`）同步持久化至 `island.farm`。"""
    mature_val = (
        int(next_mature_at_ms)
        if (next_mature_at_ms is not None and int(next_mature_at_ms) > 0)
        else None
    )
    wake_val = (
        int(next_wake_at_ms)
        if (next_wake_at_ms is not None and int(next_wake_at_ms) > 0)
        else None
    )
    # 统一将持久化唤醒时间钳制在「单查上限 30 分钟」内
    now_cap_ms = live_now_ms(ctx) + FARM_MAX_SINGLE_CHECK_WAIT_S * 1000
    if wake_val is not None and wake_val > now_cap_ms:
        wake_val = now_cap_ms
    updates: dict[str, int | None] = {
        FARM_COOLDOWN_NEXT_MATURE_AT_KEY: mature_val,
        FARM_COOLDOWN_NEXT_WAKE_AT_KEY: wake_val,
    }
    if cfg_sig is not None:
        updates[FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY] = (
            int(cfg_sig) if int(cfg_sig) > 0 else None
        )
    await _apply_farm_cooldown_updates(ctx, updates)


async def _persist_farm_next_mature_at(
    ctx: TaskExecutionContext | CycleContext,
    next_mature_at_ms: int | None,
    *,
    now_ms: int | None = None,
) -> None:
    """将农田最早成熟时间戳同步写入 `island.farm` 模块冷却 `nextMatureAt`。"""
    _ = now_ms
    val = (
        int(next_mature_at_ms)
        if (next_mature_at_ms is not None and int(next_mature_at_ms) > 0)
        else None
    )
    await _apply_farm_cooldown_updates(ctx, {FARM_COOLDOWN_NEXT_MATURE_AT_KEY: val})


def _can_skip_farm_harvest_via_gate(
    ctx: TaskExecutionContext | CycleContext,
    *,
    now_ms: int,
) -> dict[str, Any] | None:
    """判断本轮农田是否可凭在田成熟倒计时 0 点击跳过（全田均在生长中且尚未到达「最早成熟 + 2 分钟」启动时刻）。"""
    if getattr(ctx, "is_manual_trigger", False):
        return None
    if not _farm_grid.is_live_lattice_walk_supported(ctx):
        return None
    gate = ctx.get_module_output(_FARM_SKIP_GATE_KEY)
    if not isinstance(gate, Mapping):
        return None
    if gate.get("invalidated"):
        return None
    if str(gate.get("epoch") or "") != str(ctx.epoch or ""):
        return None
    if not bool(gate.get("all_plots_known_growing", False)):
        return None
    raw_next = gate.get("next_mature_at_ms")
    if isinstance(raw_next, bool) or raw_next is None:
        return None
    try:
        next_ms = int(raw_next)
    except (TypeError, ValueError):
        return None
    wake_ms = compute_farm_wakeup_at_ms(next_ms)
    if wake_ms is None or wake_ms <= int(now_ms):
        return None
    result = dict(gate)
    result["wake_at_ms"] = wake_ms
    return result


def _resolve_farm_plots_fact(
    ctx: TaskExecutionContext | CycleContext,
    farm_cfg: Any,
) -> FarmHarvestSnapshot:
    raw_fact: Any = None
    if ctx.fact_store is not None and hasattr(ctx.fact_store, "get_value"):
        raw_fact = ctx.fact_store.get_value(FACT_FARM_PLOTS)
    if isinstance(raw_fact, FarmHarvestSnapshot):
        return raw_fact
    if isinstance(raw_fact, Mapping):
        return FarmHarvestSnapshot(
            enabled=bool(raw_fact.get("enabled", farm_cfg.enabled)),
            harvested_plots=int(
                raw_fact.get("harvested_plots", raw_fact.get("harvestedPlots", 0)) or 0
            ),
            empty_plots=int(
                raw_fact.get("empty_plots", raw_fact.get("emptyPlots", 0)) or 0
            ),
            crop_stock=dict(
                raw_fact.get("crop_stock", raw_fact.get("cropStock", {})) or {}
            ),
            seed_stock=dict(
                raw_fact.get("seed_stock", raw_fact.get("seedStock", {})) or {}
            ),
            growing_crop_yield_from_ledger=dict(
                raw_fact.get("growing_crop_yield_from_ledger", {}) or {}
            ),
            degraded=bool(raw_fact.get("degraded", False)),
            crop_full_flags={
                str(k): bool(v)
                for k, v in (
                    raw_fact.get("crop_full_flags", raw_fact.get("cropFullFlags", {}))
                    or {}
                ).items()
            },
            locked_plots_skipped=int(
                raw_fact.get(
                    "locked_plots_skipped", raw_fact.get("lockedPlotsSkipped", 0)
                )
                or 0
            ),
            seed_tray_observed=bool(
                raw_fact.get(
                    "seed_tray_observed", raw_fact.get("seedTrayObserved", False)
                )
            ),
        )
    out_snap = ctx.get_module_output("island.farm:harvest")
    if isinstance(out_snap, FarmHarvestSnapshot):
        return out_snap
    return FarmHarvestSnapshot(enabled=farm_cfg.enabled)


def _resolve_fresh_factory_seed_fact(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, Any] | None:
    """检查同波次 FactStore 是否有新鲜 FACT_FACTORY_SNAPSHOT 并零点击提取选种厂种子事实。"""
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is None:
        return None
    is_fresh_fn = getattr(fact_store, "is_fresh", None)
    if callable(is_fresh_fn):
        if not is_fresh_fn(
            FACT_FACTORY_SNAPSHOT,
            now_ms=live_now_ms(ctx),  # type: ignore[arg-type]
            day_key=ctx.day_key,
        ):
            return None
    raw_snap = (
        fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if hasattr(fact_store, "get_value")
        else None
    )
    if not isinstance(raw_snap, Mapping):
        return None

    seed_stock: dict[str, int] = {}
    stock_cap: int | None = None
    unlocked_seeds: tuple[str, ...] = ()

    factories_map = raw_snap.get("factories")
    if isinstance(factories_map, Mapping):
        sf_entry = factories_map.get(SEED_FACTORY_OFFICIAL_NAME)
        if isinstance(sf_entry, FactoryBuildingSnapshot):
            seed_stock.update(
                {str(k): max(0, int(v)) for k, v in sf_entry.stock.items()}
            )
            if sf_entry.stock_cap is not None and int(sf_entry.stock_cap) > 0:
                stock_cap = int(sf_entry.stock_cap)
        elif isinstance(sf_entry, Mapping):
            raw_s = sf_entry.get("stock")
            if isinstance(raw_s, Mapping):
                seed_stock.update({str(k): max(0, int(v)) for k, v in raw_s.items()})
            raw_cap = sf_entry.get("stock_cap", sf_entry.get("stockCap"))
            if raw_cap is not None and int(raw_cap) > 0:
                stock_cap = int(raw_cap)

    raw_caps_map = raw_snap.get("stock_cap_by_building")
    if isinstance(raw_caps_map, Mapping):
        sf_cap = raw_caps_map.get(SEED_FACTORY_OFFICIAL_NAME)
        if sf_cap is not None and int(sf_cap) > 0:
            stock_cap = int(sf_cap)
    raw_seed_cap = raw_snap.get("seed_stock_cap", raw_snap.get("seedStockCap"))
    if raw_seed_cap is not None and int(raw_seed_cap) > 0:
        stock_cap = int(raw_seed_cap)

    raw_unlocked = raw_snap.get("unlocked_items_by_building")
    if isinstance(raw_unlocked, Mapping):
        sf_unlocked = raw_unlocked.get(SEED_FACTORY_OFFICIAL_NAME)
        if sf_unlocked:
            cleaned = [str(s).strip() for s in sf_unlocked if str(s).strip()]
            if isinstance(sf_unlocked, (set, frozenset)):
                canonical_seed_order = tuple(f"{c}种子" for c in CANONICAL_CROP_ORDER)
                cleaned.sort(
                    key=lambda s: (
                        canonical_seed_order.index(s)
                        if s in canonical_seed_order
                        else 999,
                        s,
                    )
                )
            unlocked_seeds = tuple(cleaned)

    return {
        "fresh": True,
        "seed_stock": seed_stock,
        "stock_cap": stock_cap,
        "unlocked_seeds": unlocked_seeds,
    }


def _observe_live_stocks_to_ledger(
    ctx: TaskExecutionContext | CycleContext,
    *stock_maps: Mapping[str, Any] | None,
) -> None:
    """将农田界面实测农作物/作物种子原始余量回写共享账本（隔离预留不二次扣减，CODING_STANDARDS #2）。"""
    if ctx.ledger is None:
        return
    for stock_map in stock_maps:
        if not stock_map:
            continue
        for item_name, qty in stock_map.items():
            clean_name = str(item_name).strip()
            if clean_name:
                ctx.ledger.observe_live_stock(clean_name, max(0, int(qty)))


def _resolve_ledger_seed_stock_cap(
    ctx: TaskExecutionContext | CycleContext,
) -> int | None:
    """从共享账本读取最近已知的选种厂动态种子上限（供本轮无工厂快照时回退）。"""
    if ctx.ledger is None:
        return None
    ledger_cap = getattr(ctx.ledger, "seed_stock_cap", None)
    return int(ledger_cap) if (isinstance(ledger_cap, int) and ledger_cap > 0) else None


def _resolve_dynamic_crop_cap(
    ctx: TaskExecutionContext | CycleContext,
    *,
    seed_stock_cap: int | None = None,
) -> int:
    proj = _resolve_projection_farm(ctx)
    yield_per_plot = max(
        1, int(proj.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
    )
    eff_seed_cap = seed_stock_cap
    if eff_seed_cap is None:
        fac_fact = _resolve_fresh_factory_seed_fact(ctx)
        if fac_fact is not None and fac_fact.get("stock_cap"):
            eff_seed_cap = int(fac_fact["stock_cap"])
    if eff_seed_cap is None:
        eff_seed_cap = _resolve_ledger_seed_stock_cap(ctx)
    caps = compute_dynamic_crop_caps(
        eff_seed_cap,
        yield_per_plot=yield_per_plot,
        default_seed_stock_cap=max(
            1, int(proj.native_stock_cap or DEFAULT_NATIVE_STOCK_CAP)
        ),
    )
    return next(iter(caps.values()), DEFAULT_NATIVE_STOCK_CAP * yield_per_plot)


def resolve_farm_next_wakeup(
    view: WakeupQueryView,
    *,
    task_id: str,
) -> WakeupCandidate | None:
    """农田模块自治唤醒查询（供 `FarmReplantTask.resolve_next_wakeup` 委托调用）。"""
    if not view.is_task_allowed("island.farm", task_id):
        return None
    if view.is_building_degraded("农田"):
        return None
    if not is_farm_linked_cycle_enabled(view.desired_config):
        return None

    now_i = int(view.now_ms)
    rt_map = view.runtime_state if isinstance(view.runtime_state, Mapping) else None

    if view.independent_module_loops:
        farm_proj: Any = None
        if view.projection is not None:
            farm_proj = getattr(view.projection, "farm", None)
        elif isinstance(view.desired_config, Mapping):
            farm_proj = project_scheduling_config(view.desired_config).farm
        stored_wake, stored_tag = resolve_stored_farm_wake_at_ms(
            rt_map,
            now_ms=now_i,
            farm_cfg=farm_proj,
        )
        if stored_tag == "cfg_changed":
            return None

        indep_candidates: list[tuple[int, str]] = []
        if stored_wake is not None and stored_wake > now_i:
            indep_candidates.append((int(stored_wake), stored_tag or "farm_shortest"))

        mature_ms = resolve_earliest_farm_mature_ms(
            view,
            runtime_state=rt_map,
            now_ms=now_i,
        )
        mature_wake = compute_farm_wakeup_at_ms(mature_ms)
        if mature_wake is not None and mature_wake > now_i:
            max_wait_ms = now_i + int(
                round(DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S * 1000.0)
            )
            indep_candidates.append(
                (min(int(mature_wake), max_wait_ms), "farm_shortest")
            )

        if not indep_candidates:
            return None
        wake_ts, wake_src = min(indep_candidates, key=lambda item: item[0])
        return WakeupCandidate(
            wake_at_ms=wake_ts,
            source=wake_src,
            reason="农田持久化独立循环下次唤醒",
            module_id="island.farm",
            task_id=task_id,
        )

    policy = view.cycle_loop_policy
    is_shortest_mode = bool(
        policy is not None and policy.use_shortest_production_wakeup
    )
    farm_completed_at_ms = view.get_task_completed_at_ms(task_id)
    mature_ms = resolve_earliest_farm_mature_ms(
        view,
        runtime_state=rt_map,
        now_ms=now_i,
    )
    if (
        is_shortest_mode
        and mature_ms is None
        and farm_completed_at_ms is not None
    ):
        mature_ms = resolve_earliest_farm_mature_ms(
            view,
            runtime_state=rt_map,
            now_ms=int(farm_completed_at_ms),
        )
    farm_target_ms = compute_farm_wakeup_at_ms(mature_ms)
    if farm_target_ms is None:
        return None
    if farm_target_ms > now_i:
        return WakeupCandidate(
            wake_at_ms=int(farm_target_ms),
            source="farm_shortest",
            reason="农田第1波作物成熟延迟唤醒",
            module_id="island.farm",
            task_id=task_id,
        )
    if (
        is_shortest_mode
        and farm_completed_at_ms is not None
        and farm_target_ms > int(farm_completed_at_ms)
    ):
        return WakeupCandidate(
            wake_at_ms=now_i,
            source="farm_due_now",
            reason="农田阶段结束后作物已到期，立即唤醒",
            module_id="island.farm",
            task_id=task_id,
            allow_immediate=True,
        )
    return None


__all__ = [
    "DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S",
    "DEFAULT_FARM_WAKEUP_DELAY_S",
    "DEFAULT_ISLAND_FALLBACK_COOLDOWN_S",
    "_apply_farm_cooldown_updates",
    "_can_skip_farm_harvest_via_gate",
    "_compute_farm_cfg_sig",
    "_format_farm_wait_summary",
    "_load_farm_runtime_state",
    "_load_observed_crop_durations_s",
    "_observe_live_stocks_to_ledger",
    "_persist_farm_cooldowns",
    "_persist_farm_next_mature_at",
    "_persist_farm_plots",
    "_persist_observed_crop_durations_s",
    "_read_farm_cooldown_value",
    "_read_farm_output_from_source",
    "_resolve_dynamic_crop_cap",
    "_resolve_farm_plots_fact",
    "_resolve_fresh_factory_seed_fact",
    "_resolve_ledger_seed_stock_cap",
    "compute_farm_independent_wake_at_ms",
    "compute_farm_wakeup_at_ms",
    "invalidate_farm_progress_on_human_yield",
    "is_farm_linked_cycle_enabled",
    "resolve_earliest_farm_mature_ms",
    "resolve_farm_next_wakeup",
    "resolve_stored_farm_wake_at_ms",
]
