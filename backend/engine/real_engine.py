"""后端真实执行引擎适配器（RealExecutionEngine / WeChatVisionEngine）。

职责边界：
1. 显式实现 ExecutionEngine 异步协议并声明全量 CapabilityModuleId 的实现状态
   （默认首批 MVP 10 类已实现子模块为 connected，其余全部显式标为 unimplemented）。
2. 启动（start）时生成全新唯一 epoch、清空旧代际缓存，按只读排产投影器生成角色排产计划，
   并严格只向 EngineSink 推送已实现（connected）模块的快照与事件——绝不写入任何 unimplemented
   模块、绝不混入任何 MockEngine 模拟数据。
3. 运行态收到期望配置更新（on_config_updated，来自手动保存、回滚或批量 patch）时，
   即时在原 epoch 内重算排产投影、重评托管时间窗（running / resting）并刷新已实现模块快照。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    MVP_CONNECTED_REAL_MODULES,
    CapabilityStatus,
    resolve_account_card_capabilities,
)
from backend.engine.mock_engine import format_shanghai_datetime, is_within_hosting_window
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import (
    DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT,
    DEFAULT_NATIVE_STOCK_CAP,
    SchedulingProjection,
    project_scheduling_config,
)


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class _RealAccountSession:
    account_id: int
    epoch: str
    config_revision: int
    desired_config: dict[str, Any]
    projection: SchedulingProjection
    projection_version: int
    run_status: str
    started_at_ms: int


class RealExecutionEngine:
    """本机真实视觉执行引擎适配器（显式能力声明 + 只读排产投影 + 零 Mock 污染快照）。"""

    def __init__(
        self,
        sink: EngineSink,
        *,
        connected_modules: Iterable[str] | None = None,
        clock: Callable[[], int] | None = None,
        native_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
        default_guild_daily_limit: int = DEFAULT_GUILD_ORDER_DAILY_LIMIT,
        default_guild_slot_quantity_limit: int = DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT,
    ) -> None:
        self._sink = sink
        self._clock = clock or _default_clock_ms
        self._native_stock_cap = max(1, int(native_stock_cap))
        self._default_guild_daily_limit = max(1, int(default_guild_daily_limit))
        self._default_guild_slot_quantity_limit = max(1, int(default_guild_slot_quantity_limit))

        connected_set = (
            frozenset(connected_modules)
            if connected_modules is not None
            else MVP_CONNECTED_REAL_MODULES
        )
        self._capabilities: dict[str, CapabilityStatus] = {
            mod_id: ("connected" if mod_id in connected_set else "unimplemented")
            for mod_id in ALL_CAPABILITY_MODULE_IDS
        }
        # 允许扩展声明额外自定义模块 ID
        for extra_mod in connected_set:
            if extra_mod not in self._capabilities:
                self._capabilities[extra_mod] = "connected"

        self._sessions: dict[int, _RealAccountSession] = {}
        self._epoch_seq: int = 0
        self._redeem_refresh_count: int = 0

    def get_capabilities(self) -> Mapping[str, CapabilityStatus]:
        return dict(self._capabilities)

    def get_scheduling_projection(self, account_id: int) -> SchedulingProjection | None:
        session = self._sessions.get(account_id)
        return session.projection if session is not None else None

    def get_active_epoch(self, account_id: int) -> str | None:
        session = self._sessions.get(account_id)
        return session.epoch if session is not None else None

    def get_config_revision(self, account_id: int) -> int | None:
        session = self._sessions.get(account_id)
        return session.config_revision if session is not None else None

    def get_projection_version(self, account_id: int) -> int:
        session = self._sessions.get(account_id)
        return session.projection_version if session is not None else 0

    @property
    def redeem_refresh_count(self) -> int:
        return self._redeem_refresh_count

    def _next_epoch(self, account_id: int, now_ms: int) -> str:
        self._epoch_seq += 1
        return f"real-{account_id}-{now_ms}-{self._epoch_seq}"

    def _project_for_config(self, desired_config: Mapping[str, Any]) -> SchedulingProjection:
        return project_scheduling_config(
            desired_config,
            capabilities=self._capabilities,
            native_stock_cap=self._native_stock_cap,
            default_guild_daily_limit=self._default_guild_daily_limit,
            default_guild_slot_quantity_limit=self._default_guild_slot_quantity_limit,
        )

    def _build_connected_modules_snapshot(
        self,
        session: _RealAccountSession,
        *,
        now_ms: int,
        window_title: str,
        pending_redeem_codes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """仅构建能力为 connected 的日志卡片载荷，绝不写入任何 unimplemented 模块。"""
        card_caps = resolve_account_card_capabilities("wechat_vision", self._capabilities)
        proj = session.projection
        proj_summary = proj.to_summary_dict()
        modules: dict[str, Any] = {}

        if card_caps.get("登录与连接") == "connected":
            modules["登录与连接"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "running" if session.run_status == "running" else "waiting",
                    "title": (
                        "真实执行引擎已就绪"
                        if session.run_status == "running"
                        else "托管休息待命中（真实执行引擎）"
                    ),
                    "desc": f"绑定窗口：{window_title or '未指定窗口'} · 配置修订 #v{session.config_revision}",
                },
                "layout": {
                    "schemaVersion": 2,
                    "metrics": [
                        {"label": "执行引擎", "value": "本机真实视觉引擎"},
                        {"label": "运行状态", "value": "运行中" if session.run_status == "running" else "托管休息"},
                        {"label": "配置修订", "value": f"#v{session.config_revision}"},
                        {"label": "投影版本", "value": f"p{session.projection_version}"},
                    ],
                },
            }

        if card_caps.get("资源") == "connected":
            modules["资源"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "info",
                    "title": "等待实机采集同步",
                    "desc": "已接入基础原料采集与收集器子模块，待实机窗口首帧 OCR 刷新库存。",
                },
                "layout": {
                    "schemaVersion": 2,
                    "metrics": [
                        {"label": "库存上限基准", "value": str(proj.native_stock_cap)},
                        {"label": "淡水优先补仓", "value": str(proj.factory.fresh_water.effective_stock)},
                    ],
                },
            }

        if card_caps.get("工厂") == "connected":
            active_prio_text = (
                " > ".join(proj.factory.active_demand_priority)
                if proj.factory.active_demand_priority
                else "无激活需求源"
            )
            modules["工厂"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "running" if proj.factory.enabled else "waiting",
                    "title": "内部排产投影已加载" if proj.factory.enabled else "工厂排产未开启",
                    "desc": f"生效需求源：{active_prio_text} · 备货上限 {proj.factory.effective_keep_stock}",
                },
                "layout": {
                    "schemaVersion": 2,
                    "metrics": [
                        {"label": "生效备货水位", "value": str(proj.factory.effective_keep_stock)},
                        {"label": "选种厂模式", "value": proj.factory.seed_factory.mode},
                        {"label": "兵工厂模式", "value": proj.factory.arsenal_factory.mode},
                        {"label": "收货开关", "value": "开启" if proj.factory.gain_enabled else "关闭"},
                    ],
                    "meta": {"schedulingProjection": proj_summary["factory"]},
                },
            }

        if card_caps.get("农田") == "connected":
            modules["农田"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "running" if proj.farm.enabled else "waiting",
                    "title": f"农田种植模式：{proj.farm.plant_mode}",
                    "desc": (
                        "允许缺种借用选种厂"
                        if proj.farm.use_seed_factory_on_shortage
                        else "不借用选种厂"
                    ),
                },
                "layout": {
                    "schemaVersion": 2,
                    "metrics": [
                        {"label": "种植模式", "value": proj.farm.plant_mode},
                        {"label": "自动收割", "value": "开启" if proj.farm.harvest_enabled else "关闭"},
                        {"label": "缺种借选种厂", "value": "开启" if proj.farm.use_seed_factory_on_shortage else "关闭"},
                    ],
                    "meta": {"schedulingProjection": proj_summary["farm"]},
                },
            }

        if card_caps.get("居民需求") == "connected":
            modules["居民需求"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "running" if proj.resident.enabled else "waiting",
                    "title": "居民订单已接入" if proj.resident.enabled else "居民订单未开启",
                    "desc": (
                        "仅消耗扣除预留后的自由库存"
                        if proj.resident.skip_production_required_orders
                        else "允许按优先级排产补缺"
                    ),
                },
                "layout": {"schemaVersion": 2},
            }

        if card_caps.get("贸易港口") == "connected":
            modules["贸易港口"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "running" if proj.trade.enabled else "waiting",
                    "title": "贸易订单已接入" if proj.trade.enabled else "贸易订单未开启",
                    "desc": (
                        f"每日装货上限：{proj.trade.daily_load_limit} 次"
                        if proj.trade.daily_load_limit > 0
                        else "每日装货上限：不限"
                    ),
                },
                "layout": {"schemaVersion": 2},
            }

        if card_caps.get("联盟") == "connected":
            gr = proj.guild_recruitment
            modules["联盟"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "running" if gr.enabled else "waiting",
                    "title": "联盟募兵子模块已接入" if gr.enabled else "联盟募兵未开启",
                    "desc": (
                        f"每日封顶 {gr.effective_daily_limit} 次"
                        + (
                            f"（默认安全熔断，单槽≤{gr.slot_quantity_limit}）"
                            if gr.using_default_circuit_breaker
                            else "（按网页设定）"
                        )
                    ),
                },
                "layout": {
                    "schemaVersion": 2,
                    "metrics": [
                        {"label": "每日募兵上限", "value": str(gr.effective_daily_limit)},
                        {"label": "上限来源", "value": "安全熔断兜底" if gr.using_default_circuit_breaker else "网页设定"},
                        {"label": "缺货策略", "value": gr.shortage_action},
                    ],
                    "meta": {"schedulingProjection": proj_summary["guildRecruitment"]},
                },
            }

        if card_caps.get("建筑") == "connected":
            modules["建筑"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "info",
                    "title": "基地建筑收取与经验气泡已接入",
                    "desc": "建筑建造/升级需求源尚未实现，已自动从排产需求优先级中安全跳过。",
                },
                "layout": {"schemaVersion": 2},
            }

        if card_caps.get("试炼副本") == "connected":
            modules["试炼副本"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "info",
                    "title": "免费经验试炼扫荡子模块已接入",
                    "desc": "仅执行零钻石免费扫荡，严禁触碰付费或广告按钮。",
                },
                "layout": {"schemaVersion": 2},
            }

        if card_caps.get("福利") == "connected":
            modules["福利"] = {
                "updatedAt": now_ms,
                "latest": {
                    "ts": now_ms,
                    "status": "info",
                    "title": "免费奖励与游戏兑换码子模块已接入",
                    "desc": f"当前待实机兑换口令：{len(pending_redeem_codes)} 条",
                },
                "layout": {
                    "schemaVersion": 2,
                    "metrics": [
                        {"label": "待兑换口令", "value": str(len(pending_redeem_codes))},
                    ],
                },
            }

        return modules

    def _build_role_card(
        self,
        account_row: Mapping[str, Any] | None,
        *,
        now_ms: int,
        window_title: str,
        session: _RealAccountSession,
    ) -> dict[str, Any]:
        server_name = str((account_row or {}).get("serverName", "")) or "S1"
        return {
            "level": 1,
            "powerText": "--",
            "diamondText": "--",
            "goldText": "--",
            "guildName": "等待实机同步",
            "arenaRank": "--",
            "leagueRankText": "--",
            "leagueScoreText": "--",
            "leagueDanText": "--",
            "cargoRemainingText": "--",
            "worldBossText": "--",
            "guildAidTimes": 0,
            "guildOrderTimes": 0,
            "season": server_name,
            "seasonRemainingText": "真实执行引擎待同步",
            "chipMineText": window_title or "本机真实执行引擎",
            "updatedAtText": format_shanghai_datetime(now_ms),
            "configRevision": session.config_revision,
        }

    async def _push_session_snapshot(self, session: _RealAccountSession, *, now_ms: int) -> None:
        acc = self._sink.store.get_account(session.account_id)
        window_title = str((acc or {}).get("engineBinding", {}).get("windowTitle", "") or "")
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            session.account_id
        )
        modules = self._build_connected_modules_snapshot(
            session,
            now_ms=now_ms,
            window_title=window_title,
            pending_redeem_codes=pending_codes,
        )
        role_card = self._build_role_card(
            acc,
            now_ms=now_ms,
            window_title=window_title,
            session=session,
        )
        await self._sink.push_snapshot(
            session.account_id,
            epoch=session.epoch,
            online=True,
            limited=False,
            stale=False,
            run_status=session.run_status,
            role_card=role_card,
            role_entities=None,
            modules=modules,
            chat_state={},
            updated_at=now_ms,
        )

    @staticmethod
    def _extract_hosting_time(desired_config: Mapping[str, Any]) -> str:
        basic = desired_config.get("basic")
        if isinstance(basic, Mapping):
            return str(basic.get("hostingTime", "") or "")
        return ""

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        now_ms = self._clock()
        cfg_copy = copy.deepcopy(desired_config)
        epoch = self._next_epoch(account_id, now_ms)
        projection = self._project_for_config(cfg_copy)
        run_status = (
            "running"
            if is_within_hosting_window(self._extract_hosting_time(cfg_copy), now_ms)
            else "resting"
        )

        session = _RealAccountSession(
            account_id=account_id,
            epoch=epoch,
            config_revision=int(config_revision),
            desired_config=cfg_copy,
            projection=projection,
            projection_version=1,
            run_status=run_status,
            started_at_ms=now_ms,
        )
        self._sessions[account_id] = session
        await self._push_session_snapshot(session, now_ms=now_ms)

        active_sources = list(projection.factory.active_demand_priority)
        await self._sink.append_event(
            account_id,
            epoch=epoch,
            ts=now_ms,
            module="登录与连接",
            status="success" if run_status == "running" else "waiting",
            title="真实执行引擎已启动并生成排产投影",
            desc=(
                f"分配新代际 {epoch} · 配置修订 #v{config_revision} · "
                f"生效需求源：{', '.join(active_sources) if active_sources else '无'}"
            ),
            meta={
                "epoch": epoch,
                "configRevision": int(config_revision),
                "activeDemandPriority": active_sources,
            },
        )

    async def stop(self, account_id: int) -> None:
        session = self._sessions.pop(account_id, None)
        now_ms = self._clock()
        await self._sink.freeze_snapshot(account_id)
        if session is not None:
            await self._sink.append_event(
                account_id,
                epoch=session.epoch,
                ts=now_ms,
                module="登录与连接",
                status="info",
                title="真实执行引擎已停止托管",
                desc="已冻结最后一份已实现模块运行快照并清理活动排产会话。",
            )

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        session = self._sessions.get(account_id)
        if session is None:
            return None

        now_ms = self._clock()
        cfg_copy = copy.deepcopy(desired_config)
        session.desired_config = cfg_copy
        session.config_revision = int(config_revision)
        session.projection = self._project_for_config(cfg_copy)
        session.projection_version += 1
        session.run_status = (
            "running"
            if is_within_hosting_window(self._extract_hosting_time(cfg_copy), now_ms)
            else "resting"
        )

        await self._push_session_snapshot(session, now_ms=now_ms)
        active_sources = list(session.projection.factory.active_demand_priority)
        await self._sink.append_event(
            account_id,
            epoch=session.epoch,
            ts=now_ms,
            module="登录与连接",
            status="info",
            title=f"配置热更新已重算排产投影 (#v{config_revision})",
            desc=(
                f"生效需求源：{', '.join(active_sources) if active_sources else '无'} · "
                f"当前状态：{'运行中' if session.run_status == 'running' else '托管休息'}"
            ),
            meta={
                "configRevision": int(config_revision),
                "projectionVersion": session.projection_version,
                "activeDemandPriority": active_sources,
            },
        )

    async def on_redeem_codes_updated(self) -> None:
        self._redeem_refresh_count += 1
        now_ms = self._clock()
        for session in list(self._sessions.values()):
            await self._push_session_snapshot(session, now_ms=now_ms)


WeChatVisionEngine = RealExecutionEngine

__all__ = [
    "RealExecutionEngine",
    "WeChatVisionEngine",
]
