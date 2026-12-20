"""真实执行引擎复合卡片合成器与实机 `role_card` 投影（ADR-0007 / ADR-0009 / ADR-0012）。

核心不变量：
1. 单模块直通 & 多对一复合卡片合并：按 `ModuleRegistry.modules_for_card(card_name)` 的确定性顺序
   合并各已注册子模块贡献的 `sections`、`headerStats`、`kvList`、`tables` 与 `grid`，
   自动配合能力聚合在 `partial` 与 `connected` 间无缝切换。
2. 严禁输出任何 `unimplemented` 日志卡片键，严禁保留废弃的 `layout.metrics`。
3. 统一门控跳过原因与局部降级告警自动投射：记录到 `ctx.skipped_modules` 的模块自动在卡片 `latest`
   呈现跳过原因；记入 `EpochDegradationRegistry` 的子任务、模块或建筑局部降级自动挂载 `layout.alert`。
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Iterable, Mapping

from backend.engine.capabilities import (
    CapabilityStatus,
    resolve_account_card_capabilities,
)
from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    CardContribution,
    GameplayModule,
)
from backend.engine.core.fact_store import FACT_HUD_TOP_BAR
from backend.engine.core.registry import ModuleRegistry
from backend.engine.mock_engine import format_shanghai_datetime
from backend.engine.safety_runtime import (
    CircuitBreakerTrippedError,
    EpochDegradationRegistry,
)
from backend.vision.macos.runtime import MacOSPlatformError
from backend.vision.ports import (
    ForbiddenClickError,
    OperationInterruptedError,
    WindowGeometryInvalidError,
)

logger = logging.getLogger(__name__)

_COMPOSITE_DEFAULT_OVERVIEW_KINDS: dict[str, str] = {
    "联盟": "guild",
    "海兽": "pet",
}

_REAL_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
    "error": "安全熔断停机",
    "stopped": "已停止托管",
}

_LATEST_STATUS_RANK: dict[str, int] = {
    "error": 60,
    "warning": 50,
    "success": 40,
    "running": 30,
    "waiting": 20,
    "info": 10,
}

FATAL_PASSTHROUGH_EXCEPTIONS = (
    OperationInterruptedError,
    CircuitBreakerTrippedError,
    ForbiddenClickError,
    WindowGeometryInvalidError,
    MacOSPlatformError,
)


def _resolve_degradation_alert(
    degradation: EpochDegradationRegistry | None,
    card_name: str,
) -> dict[str, str] | None:
    if degradation is None:
        return None
    direct = degradation.build_module_alert(card_name)
    if direct is not None:
        return direct
    if card_name == "建筑":
        records = degradation.list_degraded_buildings()
        if records:
            names = "、".join(r.building_name for r in records)
            return {
                "type": "warning",
                "message": (
                    f"当前会话检测到基地建筑定位异常并局部降级跳过：{names}"
                    "（HUD 直达玩法继续正常运行，新会话自动复检）"
                ),
            }
    return None


def _ensure_skip_reason_in_contribution(
    contrib: CardContribution,
    *,
    card_name: str,
    skip_reason: str,
    now_ms: int,
) -> None:
    if not skip_reason:
        return
    if contrib.latest is None:
        contrib.latest = {
            "ts": now_ms,
            "status": "info",
            "title": f"{card_name}本轮已跳过：{skip_reason}",
            "desc": skip_reason,
        }
    else:
        title_txt = str(contrib.latest.get("title") or "")
        desc_txt = str(contrib.latest.get("desc") or "")
        if skip_reason not in title_txt and skip_reason not in desc_txt:
            contrib.latest["title"] = f"{card_name}本轮已跳过：{skip_reason}"
            contrib.latest["desc"] = (
                f"{skip_reason} · {desc_txt}" if desc_txt else skip_reason
            )
            contrib.latest.setdefault("ts", now_ms)
            contrib.latest.setdefault("status", "info")

    for sec in contrib.sections:
        sec_status = str(sec.get("status") or "")
        if skip_reason not in sec_status:
            sec["status"] = (
                f"本轮跳过：{skip_reason}"
                if not sec_status
                else f"本轮跳过：{skip_reason}（{sec_status}）"
            )


class CardAssembler:
    """将已注册玩法模块的 `CardContribution` 合成为前端 25 类 `LogModuleCard` 原生运行快照载荷。"""

    def __init__(
        self,
        registry: ModuleRegistry,
        *,
        engine_type: str = "wechat_vision",
    ) -> None:
        self._registry = registry
        self._engine_type = str(engine_type or "wechat_vision")

    @property
    def registry(self) -> ModuleRegistry:
        return self._registry

    def active_card_capabilities(self) -> dict[str, CapabilityStatus]:
        raw_caps = self._registry.derive_capabilities()
        derived_paths = self._registry.derive_implemented_config_paths()
        all_cards = resolve_account_card_capabilities(
            self._engine_type,
            raw_caps,
            implemented_config_paths=derived_paths or None,
        )
        return {
            card: st
            for card, st in all_cards.items()
            if st in ("connected", "partial")
        }

    def _collect_module_contribution(
        self,
        module: GameplayModule,
        ctx: CycleContext,
        *,
        now_ms: int,
    ) -> CardContribution | None:
        desc = module.descriptor
        mod_id = desc.module_id
        card_name = desc.target_card
        if not card_name:
            return None

        skip_reason = ctx.skipped_modules.get(mod_id, "")
        is_degraded = ctx.degradation.is_module_degraded(mod_id)

        try:
            contrib = module.build_card(ctx)
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            raise
        except Exception as exc:
            logger.warning(
                "Module card projection degraded (module_id=%s card_name=%s account_id=%s): %s",
                mod_id,
                card_name,
                ctx.account_id,
                exc,
                exc_info=True,
            )
            ctx.degradation.mark_module_degraded(
                mod_id,
                module_card=card_name,
                reason=f"卡片投影异常：{exc}",
                stage="card_projection",
                recorded_at_ms=now_ms,
                exception_type=type(exc).__name__,
            )
            is_degraded = True
            contrib = None

        if contrib is None:
            if skip_reason:
                return CardContribution(
                    card_name=card_name,
                    module_id=mod_id,
                    updated_at=now_ms,
                    latest={
                        "ts": now_ms,
                        "status": "info",
                        "title": f"{card_name}本轮已跳过：{skip_reason}",
                        "desc": skip_reason,
                    },
                    header_stats=[{"label": "本轮状态", "value": "已跳过"}],
                )
            if is_degraded:
                deg_rec = ctx.degradation.get_degraded_module(mod_id)
                deg_reason = deg_rec.reason if deg_rec is not None else "模块执行异常已局部降级"
                return CardContribution(
                    card_name=card_name,
                    module_id=mod_id,
                    updated_at=now_ms,
                    latest={
                        "ts": now_ms,
                        "status": "warning",
                        "title": f"{card_name}子模块已局部降级",
                        "desc": deg_reason,
                    },
                    header_stats=[{"label": "运行状态", "value": "局部降级", "color": "amber"}],
                )
            degraded_tasks = ctx.degradation.list_degraded_tasks(module_id=mod_id)
            if degraded_tasks:
                deg_summary = "；".join(
                    f"{(r.display_name or r.task_id)}：{r.reason}" for r in degraded_tasks
                )
                return CardContribution(
                    card_name=card_name,
                    module_id=mod_id,
                    updated_at=now_ms,
                    latest={
                        "ts": now_ms,
                        "status": "warning",
                        "title": f"{card_name}部分子任务已局部降级",
                        "desc": deg_summary,
                    },
                    header_stats=[{"label": "运行状态", "value": "部分降级", "color": "amber"}],
                )
            return None

        if not contrib.module_id:
            contrib.module_id = mod_id
        if not contrib.card_name:
            contrib.card_name = card_name

        if skip_reason:
            _ensure_skip_reason_in_contribution(
                contrib,
                card_name=card_name,
                skip_reason=skip_reason,
                now_ms=now_ms,
            )
        return contrib

    def _assemble_single_card(
        self,
        card_name: str,
        contrib: CardContribution,
        *,
        now_ms: int,
        degradation: EpochDegradationRegistry | None,
    ) -> dict[str, Any]:
        layout: dict[str, Any] = (
            copy.deepcopy(contrib.raw_layout)
            if contrib.raw_layout is not None
            else {"schemaVersion": 2}
        )
        layout.setdefault("schemaVersion", 2)
        layout.pop("metrics", None)

        if contrib.timeline is not None and "timeline" not in layout:
            layout["timeline"] = bool(contrib.timeline)
        if contrib.header_stats and "headerStats" not in layout:
            layout["headerStats"] = copy.deepcopy(contrib.header_stats)
        if contrib.kv_list and "kvList" not in layout:
            layout["kvList"] = copy.deepcopy(contrib.kv_list)
        if contrib.grid is not None and "grid" not in layout:
            layout["grid"] = copy.deepcopy(contrib.grid)
        if contrib.tables and "tables" not in layout:
            layout["tables"] = copy.deepcopy(contrib.tables)
        if contrib.meta:
            existing_meta = layout.get("meta")
            if isinstance(existing_meta, Mapping):
                layout["meta"] = {**existing_meta, **copy.deepcopy(contrib.meta)}
            else:
                layout["meta"] = copy.deepcopy(contrib.meta)

        if contrib.overview is not None:
            ov = copy.deepcopy(contrib.overview)
            if contrib.sections and "sections" not in ov:
                ov["sections"] = copy.deepcopy(contrib.sections)
            layout["overview"] = ov
        elif contrib.sections:
            kind = contrib.overview_kind or _COMPOSITE_DEFAULT_OVERVIEW_KINDS.get(
                card_name, "composite"
            )
            layout["overview"] = {
                "schemaVersion": 1,
                "kind": kind,
                "serverTime": now_ms // 1000,
                "sections": copy.deepcopy(contrib.sections),
            }

        deg_alert = _resolve_degradation_alert(degradation, card_name)
        alert = deg_alert or contrib.alert
        if alert is not None:
            layout["alert"] = dict(alert)

        latest = (
            copy.deepcopy(contrib.latest)
            if contrib.latest is not None
            else {
                "ts": now_ms,
                "status": "info",
                "title": f"{card_name}模块已同步",
                "desc": "",
            }
        )
        latest.setdefault("ts", now_ms)
        return {
            "updatedAt": contrib.updated_at if contrib.updated_at is not None else now_ms,
            "latest": latest,
            "layout": layout,
        }

    def _assemble_composite_card(
        self,
        card_name: str,
        contribs: list[CardContribution],
        *,
        now_ms: int,
        degradation: EpochDegradationRegistry | None,
    ) -> dict[str, Any]:
        merged_sections: list[dict[str, Any]] = []
        seen_section_ids: set[str] = set()
        merged_headers: list[dict[str, Any]] = []
        merged_kv: list[dict[str, Any]] = []
        merged_tables: list[dict[str, Any]] = []
        seen_table_ids: set[str] = set()
        merged_grid_items: list[dict[str, Any]] = []
        seen_grid_ids: set[str] = set()
        grid_columns = 3
        grid_label = ""
        merged_meta: dict[str, Any] = {}
        merged_projection: dict[str, Any] = {}
        base_overview: dict[str, Any] | None = None
        overview_kind = ""
        timeline_flag: bool | None = None
        explicit_alerts: list[dict[str, str]] = []
        updated_at = now_ms

        for c in contribs:
            if c.updated_at is not None:
                updated_at = max(updated_at, int(c.updated_at))
            if c.timeline is not None:
                timeline_flag = bool(timeline_flag or c.timeline)
            if c.overview_kind and not overview_kind:
                overview_kind = c.overview_kind
            if c.overview is not None and base_overview is None:
                base_overview = copy.deepcopy(c.overview)
                if not overview_kind and base_overview.get("kind"):
                    overview_kind = str(base_overview["kind"])

            cand_sections = list(c.sections)
            if not cand_sections and c.overview and isinstance(c.overview.get("sections"), list):
                cand_sections = [
                    dict(s) for s in c.overview["sections"] if isinstance(s, Mapping)
                ]
            for sec in cand_sections:
                sec_id = str(sec.get("id") or "")
                if sec_id and sec_id in seen_section_ids:
                    continue
                if sec_id:
                    seen_section_ids.add(sec_id)
                merged_sections.append(copy.deepcopy(sec))

            for h in c.header_stats:
                h_label = str(h.get("label") or "")
                if h_label and any(str(ex.get("label") or "") == h_label for ex in merged_headers):
                    continue
                merged_headers.append(copy.deepcopy(h))
            for kv in c.kv_list:
                kv_label = str(kv.get("label") or "")
                if kv_label and any(str(ex.get("label") or "") == kv_label for ex in merged_kv):
                    continue
                merged_kv.append(copy.deepcopy(kv))
            for tbl in c.tables:
                tbl_id = str(tbl.get("id") or "")
                if tbl_id and tbl_id in seen_table_ids:
                    continue
                if tbl_id:
                    seen_table_ids.add(tbl_id)
                merged_tables.append(copy.deepcopy(tbl))
            if c.grid is not None:
                if c.grid.get("columns"):
                    grid_columns = int(c.grid["columns"])
                if c.grid.get("label") and not grid_label:
                    grid_label = str(c.grid["label"])
                for item in c.grid.get("items") or ():
                    if isinstance(item, Mapping):
                        item_id = str(item.get("id") or "")
                        if item_id and item_id in seen_grid_ids:
                            continue
                        if item_id:
                            seen_grid_ids.add(item_id)
                        merged_grid_items.append(copy.deepcopy(dict(item)))
            if c.meta:
                merged_meta.update(copy.deepcopy(c.meta))
            if isinstance(c.raw_layout, Mapping) and isinstance(c.raw_layout.get("projection"), Mapping):
                for pk, pv in c.raw_layout["projection"].items():
                    if isinstance(pv, Mapping) and isinstance(merged_projection.get(pk), Mapping):
                        merged_projection[pk] = {**merged_projection[pk], **copy.deepcopy(dict(pv))}
                    else:
                        merged_projection[pk] = copy.deepcopy(pv)
            if c.alert is not None:
                explicit_alerts.append(dict(c.alert))

        layout: dict[str, Any] = {"schemaVersion": 2}
        if timeline_flag is not None:
            layout["timeline"] = timeline_flag
        if merged_headers:
            layout["headerStats"] = merged_headers

        if merged_sections or base_overview is not None:
            ov = copy.deepcopy(base_overview) if base_overview is not None else {
                "schemaVersion": 1,
                "kind": overview_kind
                or _COMPOSITE_DEFAULT_OVERVIEW_KINDS.get(card_name, "composite"),
                "serverTime": now_ms // 1000,
            }
            if merged_sections:
                ov["sections"] = merged_sections
            layout["overview"] = ov

        if merged_kv:
            layout["kvList"] = merged_kv
        if merged_grid_items:
            grid_obj: dict[str, Any] = {"columns": grid_columns, "items": merged_grid_items}
            if grid_label:
                grid_obj["label"] = grid_label
            layout["grid"] = grid_obj
        if merged_tables:
            layout["tables"] = merged_tables
        if merged_meta:
            layout["meta"] = merged_meta
        if merged_projection:
            layout["projection"] = merged_projection

        deg_alert = _resolve_degradation_alert(degradation, card_name)
        if deg_alert is not None:
            layout["alert"] = deg_alert
        elif explicit_alerts:
            layout["alert"] = explicit_alerts[0]

        latests = [c.latest for c in contribs if isinstance(c.latest, Mapping)]
        if latests:
            best_latest = max(
                latests,
                key=lambda item: _LATEST_STATUS_RANK.get(str(item.get("status") or "info"), 10),
            )
            desc_parts = [
                str(item.get("desc") or item.get("title") or "").strip()
                for item in latests
                if str(item.get("desc") or item.get("title") or "").strip()
            ]
            dedup_desc: list[str] = []
            for p in desc_parts:
                if p not in dedup_desc:
                    dedup_desc.append(p)
            latest_out = copy.deepcopy(dict(best_latest))
            latest_out.setdefault("ts", now_ms)
            if len(dedup_desc) > 1:
                latest_out["desc"] = " · ".join(dedup_desc)
        else:
            latest_out = {
                "ts": now_ms,
                "status": "info",
                "title": f"{card_name}复合模块已同步",
                "desc": f"已聚合 {len(contribs)} 个子模块",
            }

        return {
            "updatedAt": updated_at,
            "latest": latest_out,
            "layout": layout,
        }

    def assemble_cards_for_targets(
        self,
        ctx: CycleContext,
        target_cards: Iterable[str],
    ) -> dict[str, dict[str, Any]]:
        """仅针对指定的 `target_cards` 子集增量组装活跃日志卡片载荷（严格过滤 unimplemented）。"""
        now_ms = ctx.now_ms()
        if not ctx.registered_module_ids and len(self._registry) > 0:
            ctx.registered_module_ids = frozenset(self._registry.module_ids)
        active_cards = self.active_card_capabilities()
        wanted = {str(c).strip() for c in target_cards if str(c).strip()}
        modules_out: dict[str, dict[str, Any]] = {}

        for card_name in self._registry.target_cards():
            if card_name not in wanted or card_name not in active_cards:
                continue
            card_modules = self._registry.modules_for_card(card_name)
            raw_contribs: list[CardContribution] = []
            for mod in card_modules:
                contrib = self._collect_module_contribution(mod, ctx, now_ms=now_ms)
                if contrib is not None and contrib.card_name == card_name:
                    raw_contribs.append(contrib)

            if not raw_contribs:
                continue

            primary_contribs = [c for c in raw_contribs if not c.is_fallback]
            effective_contribs = primary_contribs if primary_contribs else raw_contribs

            if len(effective_contribs) == 1:
                modules_out[card_name] = self._assemble_single_card(
                    card_name,
                    effective_contribs[0],
                    now_ms=now_ms,
                    degradation=ctx.degradation,
                )
            else:
                modules_out[card_name] = self._assemble_composite_card(
                    card_name,
                    effective_contribs,
                    now_ms=now_ms,
                    degradation=ctx.degradation,
                )

        return modules_out

    def assemble_cards(self, ctx: CycleContext) -> dict[str, dict[str, Any]]:
        """按已注册模块与能力真值表合成当前全部活跃（`connected` / `partial`）日志卡片载荷。"""
        return self.assemble_cards_for_targets(ctx, self._registry.target_cards())

    def build_role_card(
        self,
        ctx: CycleContext,
        *,
        account_row: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构建实机可观测 role_card；未实现域严格固定为 '--' / 0 / '仅同步已实现模块'。"""
        now_ms = ctx.now_ms()
        server_name = str((account_row or {}).get("serverName", "") or "") or "S1"
        status_label = _REAL_STATUS_LABELS.get(ctx.run_status, ctx.run_status)
        tb = None
        if ctx.fact_store is not None and hasattr(ctx.fact_store, "get_value"):
            tb = ctx.fact_store.get_value(FACT_HUD_TOP_BAR)
        if tb is None:
            basic_out = ctx.get_module_output("island.basic")
            if basic_out is not None and hasattr(basic_out, "top_bar"):
                tb = getattr(basic_out, "top_bar", None)
        if tb is None:
            tb = ctx.get_module_output(FACT_HUD_TOP_BAR)

        guild_orders_today = int(ctx.daily_ledger.get("guildOrdersCompleted", 0))
        guild_out = ctx.get_module_output("guild.order")
        if guild_out is not None and hasattr(guild_out, "orders_completed_today"):
            guild_orders_today = max(
                guild_orders_today, int(getattr(guild_out, "orders_completed_today") or 0)
            )

        cargo_loads_today = int(ctx.daily_ledger.get("cargoLoadsCompleted", 0))
        if cargo_loads_today > 0 or ctx.projection.trade.enabled:
            limit = ctx.projection.trade.daily_load_limit
            cargo_text = (
                f"今日装货 {cargo_loads_today}/{limit}"
                if limit > 0
                else f"今日装货 {cargo_loads_today} 次"
            )
        else:
            cargo_text = "--"

        arena_out = ctx.get_module_output("battle.arena")
        arena_rank_raw = (
            str(getattr(arena_out, "rank_text", "") or "").strip()
            if arena_out is not None
            else ""
        )
        arena_rank: int | str = int(arena_rank_raw) if arena_rank_raw.isdigit() else "--"

        league_challenge_out = ctx.get_module_output("battle.league:challenge")
        league_out = ctx.get_module_output("battle.league")

        def _pick_league_field(attr: str) -> str:
            for obj in (league_challenge_out, league_out):
                val = str(getattr(obj, attr, "") or "").strip() if obj is not None else ""
                if val:
                    return val
            return "--"

        league_rank_text = _pick_league_field("rank_text")
        league_score_text = _pick_league_field("score_text")
        league_dan_text = _pick_league_field("dan_text")

        return {
            "level": int(tb.level) if (tb is not None and tb.level is not None) else 0,
            "powerText": (tb.power_text if (tb and tb.power_text) else "--"),
            "diamondText": (tb.diamond_text if (tb and tb.diamond_text) else "--"),
            "goldText": (tb.gold_text if (tb and tb.gold_text) else "--"),
            "guildName": "--",
            "arenaRank": arena_rank,
            "leagueRankText": league_rank_text,
            "leagueScoreText": league_score_text,
            "leagueDanText": league_dan_text,
            "cargoRemainingText": cargo_text,
            "worldBossText": "--",
            "guildAidTimes": 0,
            "guildOrderTimes": guild_orders_today,
            "season": server_name,
            "seasonRemainingText": "仅同步已实现模块",
            "chipMineText": f"{ctx.window_title or '本机真实视觉引擎'} · {status_label}",
            "updatedAtText": format_shanghai_datetime(now_ms),
            "configRevision": int(ctx.config_revision),
        }


__all__ = [
    "CardAssembler",
    "FATAL_PASSTHROUGH_EXCEPTIONS",
]
