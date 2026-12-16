"""作用域前置事实账本 `FactStore` 与内置零点击主界面观测提供者（ADR-0014）。

核心职责：
1. 管理带显式失效作用域（`FactScope.WAVE` / `FactScope.DAILY`）的结构化状态真值；
   - `WAVE`：随轮间休眠、外层护栏恢复与跨 `Asia/Shanghai 00:00` 自动标脏；
   - `DAILY`：随跨 `Asia/Shanghai 00:00` 自动标脏，同日内跨波次与护栏恢复保持有效；
2. 支持声明式硬/软依赖校验（提供者关闭、不可用或任务降级时，硬依赖安全阻塞/降级，软依赖按保守默认继续）；
3. 将零点击主界面顶栏（`hud.top_bar`）与 7 行基础原料水位（`hud.basic_materials`）正式收编为内置 `FactProvider`，
   直接复用 `entry_gate` / `SafetyRuntime.last_clean_hud_frame` 干净帧按需自动补齐，严禁额外点击。
"""

from __future__ import annotations

import copy
import inspect
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Protocol,
    Sequence,
    runtime_checkable,
)

from backend.engine.core.contracts import (
    FactProvision,
    FactRecord,
    FactRequirement,
    FactScope,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.vision.ports import CapturedFrame

FACT_HUD_TOP_BAR: str = "hud.top_bar"
FACT_HUD_BASIC_MATERIALS: str = "hud.basic_materials"
BUILTIN_HUD_BASELINE_PROVIDER_ID: str = "builtin.hud_baseline"


@runtime_checkable
class FactProvider(Protocol):
    """前置事实提供者统一协议（支持同步或异步零点击产出多条事实）。"""

    @property
    def provider_id(self) -> str: ...

    @property
    def provides(self) -> tuple[FactProvision, ...]: ...

    def provide(
        self,
        ctx: Any,
        *,
        hud_frame: CapturedFrame | None = None,
        fact_store: FactStore | None = None,
        force: bool = False,
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any] | None] | None: ...


@dataclass(frozen=True)
class CallableFactProvider:
    """将普通函数/协程快速包装为 `FactProvider` 的便利适配器。"""

    provider_id: str
    provides: tuple[FactProvision, ...]
    fn: Callable[..., Any]

    def __post_init__(self) -> None:
        clean_id = str(self.provider_id or "").strip()
        if not clean_id:
            raise ValueError("CallableFactProvider.provider_id 不能为空")
        object.__setattr__(self, "provider_id", clean_id)
        object.__setattr__(self, "provides", tuple(self.provides))

    async def provide(
        self,
        ctx: Any,
        *,
        hud_frame: CapturedFrame | None = None,
        fact_store: FactStore | None = None,
        force: bool = False,
    ) -> Mapping[str, Any] | None:
        try:
            res = self.fn(ctx, hud_frame=hud_frame, fact_store=fact_store, force=force)
        except TypeError:
            res = self.fn(ctx)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, Mapping):
            return dict(res)
        return None


class HudBaselineFactProvider:
    """内置零点击主界面顶栏与 7 行基础原料水位观测提供者（复用干净 HUD 帧，不修改玩法模块）。"""

    provider_id: str = BUILTIN_HUD_BASELINE_PROVIDER_ID
    provides: tuple[FactProvision, ...] = (
        FactProvision(
            fact_key=FACT_HUD_TOP_BAR,
            scope=FactScope.WAVE,
            description="主界面顶栏零点击观测（金币/电力/等级等）",
        ),
        FactProvision(
            fact_key=FACT_HUD_BASIC_MATERIALS,
            scope=FactScope.WAVE,
            description="主界面右侧 7 行基础原料水位零点击观测",
        ),
    )

    def provide(
        self,
        ctx: Any,
        *,
        hud_frame: CapturedFrame | None = None,
        fact_store: FactStore | None = None,
        force: bool = False,
    ) -> Mapping[str, Any] | None:
        _ = fact_store
        if ctx is None:
            return None

        legacy_ctx = (
            ctx.as_legacy_cycle_context()
            if hasattr(ctx, "as_legacy_cycle_context")
            and callable(getattr(ctx, "as_legacy_cycle_context"))
            else None
        )
        effective_legacy = legacy_ctx if legacy_ctx is not None else (
            ctx if hasattr(ctx, "material_statuses_sampled") else None
        )

        resolved_frame = hud_frame
        if resolved_frame is None:
            resolved_frame = getattr(ctx, "last_clean_hud_frame", None)
        if resolved_frame is None:
            safety = getattr(ctx, "safety", None)
            if safety is not None:
                resolved_frame = getattr(safety, "last_clean_hud_frame", None)

        if effective_legacy is not None:
            from backend.engine.modules.island.basic import observe_clean_hud_baseline

            if getattr(effective_legacy, "ports", None) is None:
                out: dict[str, Any] = {}
                if getattr(effective_legacy, "top_bar", None) is not None:
                    out[FACT_HUD_TOP_BAR] = effective_legacy.top_bar
                if getattr(effective_legacy, "material_statuses_sampled", False):
                    out[FACT_HUD_BASIC_MATERIALS] = dict(
                        getattr(effective_legacy, "material_statuses", {}) or {}
                    )
                return out or None

            top_bar, statuses = observe_clean_hud_baseline(
                effective_legacy,
                hud_frame=resolved_frame,
                force=bool(force),
            )
            return {
                FACT_HUD_TOP_BAR: top_bar,
                FACT_HUD_BASIC_MATERIALS: dict(statuses),
            }

        # 独立 TaskExecutionContext 零点击路径（无旧 CycleContext 黑板）
        ports = getattr(ctx, "ports", None)
        if ports is None:
            return None

        from backend.engine.modules.island._vision_helpers import (
            capture_frame,
            ocr_roi,
            raise_if_interrupted,
        )
        from backend.engine.modules.island.basic import TOP_BAR_ROI, parse_top_bar_lines
        from backend.engine.modules.island.gather.materials import (
            RAW_MATERIAL_BAR_ROI,
            parse_basic_material_bar,
        )

        raise_if_interrupted(ctx)
        active_frame = resolved_frame if resolved_frame is not None else capture_frame(ctx)

        top_lines = ocr_roi(ctx, active_frame, TOP_BAR_ROI, roi_name="top_bar")
        top_bar = parse_top_bar_lines(top_lines)

        ledger = getattr(ctx, "ledger", None)
        fallback_stock: dict[str, int] = dict(ledger.stock) if ledger is not None else {}
        gap_plan = getattr(ledger, "gap_plan", None) if ledger is not None else None
        gatherable_gaps: dict[str, int] = (
            dict(gap_plan.gatherable_net_gaps) if gap_plan is not None else {}
        )

        bar_lines = ocr_roi(
            ctx, active_frame, RAW_MATERIAL_BAR_ROI, roi_name="basic_materials_bar"
        )
        cap_cache = getattr(ctx, "material_cap_cache", None)
        cached_caps = (
            cap_cache.get_caps(epoch=str(getattr(ctx, "epoch", "")))
            if cap_cache is not None
            else {}
        )
        statuses = parse_basic_material_bar(
            bar_lines,
            fallback_stock=fallback_stock,
            gatherable_gaps=gatherable_gaps,
            frame_bgr=active_frame.frame_bgr,
            cached_caps=cached_caps,
        )

        if ledger is not None:
            for mat_name, st in statuses.items():
                if st.owned is not None and hasattr(ledger, "observe_live_stock"):
                    ledger.observe_live_stock(mat_name, st.owned)
                if st.is_full and hasattr(ledger, "mark_stock_capped"):
                    ledger.mark_stock_capped(mat_name, is_raw_full=True)

        return {
            FACT_HUD_TOP_BAR: top_bar,
            FACT_HUD_BASIC_MATERIALS: dict(statuses),
        }


@dataclass(frozen=True)
class FactCheckResult:
    """一组声明式 `FactRequirement` 在当前 `FactStore` 与提供者可用性下的结构化评估结果。"""

    fresh_facts: tuple[str, ...] = ()
    missing_hard_runnable: tuple[str, ...] = ()
    missing_hard_blocked: dict[str, str] = field(default_factory=dict)
    missing_soft: tuple[str, ...] = ()
    soft_unavailable: dict[str, str] = field(default_factory=dict)

    @property
    def all_hard_fresh(self) -> bool:
        return not self.missing_hard_runnable and not self.missing_hard_blocked

    @property
    def is_hard_blocked(self) -> bool:
        return bool(self.missing_hard_blocked)

    @property
    def can_proceed_now(self) -> bool:
        return self.all_hard_fresh


class FactStore:
    """单角色会话内作用域前置事实账本（ADR-0014）。"""

    def __init__(
        self,
        *,
        day_key: str = "",
        epoch: str = "",
        clock_fn: Callable[[], int] | None = None,
        providers: Iterable[FactProvider] = (),
    ) -> None:
        self._clock_fn = clock_fn
        self._current_day_key = str(day_key or "").strip()
        self._epoch = str(epoch or "").strip()
        self._records: dict[str, FactRecord] = {}
        self._revisions: dict[str, int] = {}
        self._providers: dict[str, FactProvider] = {}
        self._fact_to_provider_ids: dict[str, list[str]] = {}
        self._fact_provisions: dict[str, FactProvision] = {}
        self._unavailable_providers: dict[str, str] = {}
        for prov in providers:
            self.register_provider(prov)

    @classmethod
    def with_builtin_providers(
        cls,
        *,
        day_key: str = "",
        epoch: str = "",
        clock_fn: Callable[[], int] | None = None,
        extra_providers: Iterable[FactProvider] = (),
    ) -> FactStore:
        """构造已注册内置零点击主界面观测提供者（`hud.top_bar` / `hud.basic_materials`）的 `FactStore`。"""
        store = cls(day_key=day_key, epoch=epoch, clock_fn=clock_fn)
        store.register_provider(HudBaselineFactProvider())
        for prov in extra_providers:
            store.register_provider(prov)
        return store

    @property
    def current_day_key(self) -> str:
        return self._current_day_key

    @property
    def epoch(self) -> str:
        return self._epoch

    def _now_ms(self, now_ms: int | None = None) -> int:
        if now_ms is not None:
            return int(now_ms)
        if self._clock_fn is not None:
            return int(self._clock_fn())
        return int(time.time() * 1000)

    def _resolve_day_key(
        self,
        *,
        now_ms: int | None = None,
        day_key: str | None = None,
    ) -> str:
        if day_key is not None and str(day_key).strip():
            return str(day_key).strip()
        if now_ms is not None:
            return format_shanghai_day(int(now_ms))
        if self._clock_fn is not None:
            return format_shanghai_day(int(self._clock_fn()))
        if self._current_day_key:
            return self._current_day_key
        return format_shanghai_day(int(time.time() * 1000))

    # ------------------------------------------------------------------
    # Provider Registry & Availability
    # ------------------------------------------------------------------

    def register_provider(self, provider: FactProvider) -> None:
        if not isinstance(provider, FactProvider):
            raise TypeError(f"provider 必须实现 FactProvider 协议: {provider!r}")
        pid = str(provider.provider_id or "").strip()
        if not pid:
            raise ValueError("FactProvider.provider_id 不能为空")
        self._providers[pid] = provider
        for prov in provider.provides:
            self._fact_provisions[prov.fact_key] = prov
            owners = self._fact_to_provider_ids.setdefault(prov.fact_key, [])
            if pid not in owners:
                owners.append(pid)

    def unregister_provider(self, provider_id: str) -> FactProvider | None:
        pid = str(provider_id or "").strip()
        removed = self._providers.pop(pid, None)
        if removed is not None:
            for prov in removed.provides:
                owners = self._fact_to_provider_ids.get(prov.fact_key, [])
                if pid in owners:
                    owners.remove(pid)
                if not owners:
                    self._fact_to_provider_ids.pop(prov.fact_key, None)
        self._unavailable_providers.pop(pid, None)
        return removed

    def providers_for_fact(self, fact_key: str) -> tuple[FactProvider, ...]:
        clean_key = str(fact_key or "").strip()
        pids = self._fact_to_provider_ids.get(clean_key, ())
        return tuple(self._providers[pid] for pid in pids if pid in self._providers)

    def get_provider_for_fact(self, fact_key: str) -> FactProvider | None:
        provs = self.providers_for_fact(fact_key)
        return provs[0] if provs else None

    def mark_provider_unavailable(
        self,
        provider_id: str,
        reason: str = "provider_unavailable",
    ) -> None:
        clean_pid = str(provider_id or "").strip()
        if clean_pid:
            self._unavailable_providers[clean_pid] = str(reason or "provider_unavailable").strip()

    def clear_provider_unavailable(self, provider_id: str) -> None:
        clean_pid = str(provider_id or "").strip()
        if clean_pid:
            self._unavailable_providers.pop(clean_pid, None)

    def is_provider_unavailable(self, provider_id: str) -> bool:
        return str(provider_id or "").strip() in self._unavailable_providers

    def provider_unavailable_reason(self, provider_id: str) -> str:
        return self._unavailable_providers.get(str(provider_id or "").strip(), "")

    # ------------------------------------------------------------------
    # Fact Read / Write / Scoped Invalidation
    # ------------------------------------------------------------------

    def set_fact(
        self,
        fact_key: str,
        value: Any,
        *,
        scope: FactScope | str = FactScope.WAVE,
        producer_task_id: str = "",
        observed_at_ms: int | None = None,
        day_key: str | None = None,
        epoch: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> FactRecord:
        clean_key = str(fact_key or "").strip()
        scope_val = scope if isinstance(scope, FactScope) else FactScope(str(scope))
        ts = self._now_ms(observed_at_ms)
        resolved_day = self._resolve_day_key(now_ms=observed_at_ms, day_key=day_key)
        if not self._current_day_key:
            self._current_day_key = resolved_day
        rev = self._revisions.get(clean_key, 0) + 1
        self._revisions[clean_key] = rev
        record = FactRecord(
            fact_key=clean_key,
            scope=scope_val,
            value=value,
            producer_task_id=producer_task_id,
            observed_at_ms=ts,
            day_key=resolved_day,
            epoch=str(epoch if epoch is not None else self._epoch),
            revision=rev,
            meta=dict(meta or {}),
        )
        self._records[clean_key] = record
        return record

    def _is_record_valid(
        self,
        rec: FactRecord,
        *,
        now_ms: int | None = None,
        day_key: str | None = None,
    ) -> bool:
        if rec.scope is FactScope.DAILY and rec.day_key:
            effective_day = self._resolve_day_key(now_ms=now_ms, day_key=day_key)
            if effective_day and rec.day_key != effective_day:
                return False
        return True

    def get_fact(
        self,
        fact_key: str,
        *,
        now_ms: int | None = None,
        day_key: str | None = None,
    ) -> FactRecord | None:
        clean_key = str(fact_key or "").strip()
        rec = self._records.get(clean_key)
        if rec is None:
            return None
        if not self._is_record_valid(rec, now_ms=now_ms, day_key=day_key):
            return None
        return rec

    def get_value(
        self,
        fact_key: str,
        default: Any = None,
        *,
        now_ms: int | None = None,
        day_key: str | None = None,
    ) -> Any:
        rec = self.get_fact(fact_key, now_ms=now_ms, day_key=day_key)
        return rec.value if rec is not None else default

    def is_fresh(
        self,
        fact_key: str,
        *,
        now_ms: int | None = None,
        day_key: str | None = None,
    ) -> bool:
        return self.get_fact(fact_key, now_ms=now_ms, day_key=day_key) is not None

    def invalidate_fact(self, fact_key: str) -> bool:
        return self._records.pop(str(fact_key or "").strip(), None) is not None

    def invalidate_scope(self, scope: FactScope | str) -> tuple[str, ...]:
        """按显式作用域标脏事实（`WAVE` 仅清波次级；`DAILY` 仅清自然日级）。"""
        scope_val = scope if isinstance(scope, FactScope) else FactScope(str(scope))
        removed = [
            key
            for key, rec in list(self._records.items())
            if rec.scope is scope_val
        ]
        for key in removed:
            self._records.pop(key, None)
        return tuple(sorted(removed))

    def invalidate_for_day(self, new_day_key: str) -> tuple[str, ...]:
        """跨 `Asia/Shanghai 00:00` 同步标脏全部 `WAVE` 事实及旧日 `DAILY` 事实。"""
        clean_day = str(new_day_key or "").strip()
        self._current_day_key = clean_day
        removed: list[str] = []
        for key, rec in list(self._records.items()):
            if rec.scope is FactScope.WAVE or (
                rec.scope is FactScope.DAILY and rec.day_key != clean_day
            ):
                self._records.pop(key, None)
                removed.append(key)
        return tuple(sorted(removed))

    def snapshot_records(
        self,
        *,
        now_ms: int | None = None,
        day_key: str | None = None,
    ) -> dict[str, FactRecord]:
        """导出当前全部新鲜 `FactRecord` 只读拷贝（供 `EligibilityView.from_context` 使用）。"""
        out: dict[str, FactRecord] = {}
        for key, rec in self._records.items():
            if self._is_record_valid(rec, now_ms=now_ms, day_key=day_key):
                out[key] = rec
        return out

    # ------------------------------------------------------------------
    # On-Demand Provider Fulfillment & Hard/Soft Requirement Checking
    # ------------------------------------------------------------------

    async def ensure_fact(
        self,
        fact_key: str,
        ctx: Any,
        *,
        hud_frame: CapturedFrame | None = None,
        force: bool = False,
    ) -> FactRecord | None:
        """按需通过已注册的内置/自定义 `FactProvider` 自动补齐指定前置事实。"""
        clean_key = str(fact_key or "").strip()
        ctx_now_ms = (
            int(ctx.now_ms())
            if (ctx is not None and callable(getattr(ctx, "now_ms", None)))
            else None
        )
        ctx_day_key = str(getattr(ctx, "day_key", "") or "").strip() or None
        if not force:
            existing = self.get_fact(clean_key, now_ms=ctx_now_ms, day_key=ctx_day_key)
            if existing is not None:
                return existing

        providers = self.providers_for_fact(clean_key)
        if not providers:
            return None

        for provider in providers:
            if self.is_provider_unavailable(provider.provider_id):
                continue
            raw_res = provider.provide(
                ctx,
                hud_frame=hud_frame,
                fact_store=self,
                force=force,
            )
            produced = await raw_res if inspect.isawaitable(raw_res) else raw_res
            if isinstance(produced, Mapping):
                prov_by_key = {p.fact_key: p for p in provider.provides}
                ctx_epoch = str(getattr(ctx, "epoch", "") or self._epoch)
                for p_key, p_val in produced.items():
                    decl = prov_by_key.get(p_key)
                    scope = decl.scope if decl is not None else FactScope.WAVE
                    self.set_fact(
                        p_key,
                        p_val,
                        scope=scope,
                        producer_task_id=provider.provider_id,
                        observed_at_ms=ctx_now_ms,
                        day_key=ctx_day_key,
                        epoch=ctx_epoch,
                    )
            resolved = self.get_fact(clean_key, now_ms=ctx_now_ms, day_key=ctx_day_key)
            if resolved is not None:
                return resolved
        return None

    async def ensure_facts(
        self,
        fact_keys: Iterable[str],
        ctx: Any,
        *,
        hud_frame: CapturedFrame | None = None,
        force: bool = False,
    ) -> dict[str, FactRecord | None]:
        out: dict[str, FactRecord | None] = {}
        for key in fact_keys:
            clean_key = str(key or "").strip()
            if not clean_key:
                continue
            out[clean_key] = await self.ensure_fact(
                clean_key,
                ctx,
                hud_frame=hud_frame,
                force=force,
            )
        return out

    def check_requirements(
        self,
        requirements: Sequence[FactRequirement],
        *,
        now_ms: int | None = None,
        day_key: str | None = None,
        task_provider_status_fn: Callable[[str], tuple[bool, str]] | None = None,
    ) -> FactCheckResult:
        """评估一组声明式前置事实依赖（区分硬依赖可补齐/硬阻塞与软依赖降级放行）。

        Args:
            task_provider_status_fn: 可选回调 `fact_key -> (is_runnable, block_reason)`，
                由调度器或独立运行器注入以查询基于任务（`provides_facts`）的提供者是否可运行或已关闭/降级。
        """
        fresh: list[str] = []
        missing_hard_runnable: list[str] = []
        missing_hard_blocked: dict[str, str] = {}
        missing_soft: list[str] = []
        soft_unavailable: dict[str, str] = {}

        for req in requirements:
            key = req.fact_key
            if self.is_fresh(key, now_ms=now_ms, day_key=day_key):
                fresh.append(key)
                continue

            # 检查内置/注册 FactProvider 是否存在且可用
            builtin_runnable = False
            builtin_block_reason = ""
            provs = self.providers_for_fact(key)
            if provs:
                for p in provs:
                    if not self.is_provider_unavailable(p.provider_id):
                        builtin_runnable = True
                        break
                    if not builtin_block_reason:
                        builtin_block_reason = (
                            self.provider_unavailable_reason(p.provider_id)
                            or "provider_unavailable"
                        )

            task_runnable = False
            task_block_reason = ""
            if not builtin_runnable and task_provider_status_fn is not None:
                task_runnable, task_block_reason = task_provider_status_fn(key)

            can_produce = builtin_runnable or task_runnable
            block_reason = (
                task_block_reason
                or builtin_block_reason
                or "fact_provider_unavailable"
            )

            if req.hard:
                if can_produce:
                    missing_hard_runnable.append(key)
                else:
                    missing_hard_blocked[key] = block_reason
            else:
                missing_soft.append(key)
                if not can_produce:
                    soft_unavailable[key] = block_reason

        return FactCheckResult(
            fresh_facts=tuple(fresh),
            missing_hard_runnable=tuple(missing_hard_runnable),
            missing_hard_blocked=copy.deepcopy(missing_hard_blocked),
            missing_soft=tuple(missing_soft),
            soft_unavailable=copy.deepcopy(soft_unavailable),
        )


__all__ = [
    "BUILTIN_HUD_BASELINE_PROVIDER_ID",
    "CallableFactProvider",
    "FACT_HUD_BASIC_MATERIALS",
    "FACT_HUD_TOP_BAR",
    "FactCheckResult",
    "FactProvider",
    "FactStore",
    "HudBaselineFactProvider",
]
