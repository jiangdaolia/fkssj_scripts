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

import asyncio
import copy
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    LOG_CARD_TO_CAPABILITY_MODULE,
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
from backend.store.database import EngineWindowConflictError
from backend.vision.ports import OverlayState, PlatformPorts


def default_platform_ports_factory() -> PlatformPorts:
    """按当前运行平台延迟装配真实视觉执行端口（模块导入期零 PyObjC 依赖）。"""
    from backend.vision.macos.factory import build_macos_platform_ports

    return build_macos_platform_ports()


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


@dataclass(frozen=True)
class RealModuleExecutionContext:
    session: _RealAccountSession
    now_ms: int
    window_title: str
    pending_redeem_codes: tuple[dict[str, Any], ...]
    projection_summary: Mapping[str, Any]


RealModuleHandler = Callable[[RealModuleExecutionContext], dict[str, Any] | None]

MODULE_ID_TO_PRIMARY_CARD: dict[str, str] = {
    **{mod_id: card_name for card_name, mod_id in LOG_CARD_TO_CAPABILITY_MODULE.items()},
    "island.basic": "登录与连接",
    "island.gather": "资源",
    "island.building": "建筑",
    "island.factory": "工厂",
    "island.farm": "农田",
    "island.resident": "居民需求",
    "island.cargo": "贸易港口",
    "guild.order": "联盟",
    "battle.trial": "试炼副本",
    "welfare.daily": "福利",
}


REAL_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
}


def _handle_island_basic(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    session = ctx.session
    status_label = REAL_STATUS_LABELS.get(session.run_status, "运行中")
    title_map = {
        "running": "真实执行引擎已就绪",
        "cooling": "轮间冷却休眠中（真实执行引擎）",
        "yielding": "检测到人工活动，静默退让中",
        "paused": "真实执行引擎已手动暂停",
        "resting": "托管休息待命中（真实执行引擎）",
    }
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
            "status": "running" if session.run_status == "running" else "waiting",
            "title": title_map.get(session.run_status, "真实执行引擎已就绪"),
            "desc": f"绑定窗口：{ctx.window_title or '未指定窗口'} · 配置修订 #v{session.config_revision}",
        },
        "layout": {
            "schemaVersion": 2,
            "headerStats": [
                {"label": "执行引擎", "value": "本机真实视觉引擎"},
                {"label": "运行状态", "value": status_label},
                {"label": "配置修订", "value": f"#v{session.config_revision}"},
                {"label": "投影版本", "value": f"p{session.projection_version}"},
            ],
            "metrics": [
                {"label": "执行引擎", "value": "本机真实视觉引擎"},
                {"label": "运行状态", "value": status_label},
                {"label": "配置修订", "value": f"#v{session.config_revision}"},
                {"label": "投影版本", "value": f"p{session.projection_version}"},
            ],
        },
    }


def _handle_island_gather(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    proj = ctx.session.projection
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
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


def _handle_island_factory(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    proj = ctx.session.projection
    active_prio_text = (
        " > ".join(proj.factory.active_demand_priority)
        if proj.factory.active_demand_priority
        else "无激活需求源"
    )
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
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
            "meta": {"schedulingProjection": ctx.projection_summary["factory"]},
        },
    }


def _handle_island_farm(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    proj = ctx.session.projection
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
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
            "meta": {"schedulingProjection": ctx.projection_summary["farm"]},
        },
    }


def _handle_island_resident(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    proj = ctx.session.projection
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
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


def _handle_island_cargo(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    proj = ctx.session.projection
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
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


def _handle_guild_order(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    gr = ctx.session.projection.guild_recruitment
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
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
            "meta": {"schedulingProjection": ctx.projection_summary["guildRecruitment"]},
        },
    }


def _handle_island_building(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
            "status": "info",
            "title": "基地建筑收取与经验气泡已接入",
            "desc": "建筑建造/升级需求源尚未实现，已自动从排产需求优先级中安全跳过。",
        },
        "layout": {"schemaVersion": 2},
    }


def _handle_battle_trial(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
            "status": "info",
            "title": "免费经验试炼扫荡子模块已接入",
            "desc": "仅执行零钻石免费扫荡，严禁触碰付费或广告按钮。",
        },
        "layout": {"schemaVersion": 2},
    }


def _handle_welfare_daily(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
            "status": "info",
            "title": "免费奖励与游戏兑换码子模块已接入",
            "desc": f"当前待实机兑换口令：{len(ctx.pending_redeem_codes)} 条",
        },
        "layout": {
            "schemaVersion": 2,
            "metrics": [
                {"label": "待兑换口令", "value": str(len(ctx.pending_redeem_codes))},
            ],
        },
    }


def _handle_generic_custom_module(ctx: RealModuleExecutionContext) -> dict[str, Any]:
    return {
        "updatedAt": ctx.now_ms,
        "latest": {
            "ts": ctx.now_ms,
            "status": "info",
            "title": "自定义子模块处理器已挂载",
            "desc": "等待实机上报模块详情。",
        },
        "layout": {"schemaVersion": 2},
    }


def build_default_mvp_module_handlers() -> dict[str, RealModuleHandler]:
    """返回首批 MVP 10 类已实现子模块处理器注册表。"""
    return {
        "island.basic": _handle_island_basic,
        "island.gather": _handle_island_gather,
        "island.building": _handle_island_building,
        "island.factory": _handle_island_factory,
        "island.farm": _handle_island_farm,
        "island.resident": _handle_island_resident,
        "island.cargo": _handle_island_cargo,
        "guild.order": _handle_guild_order,
        "battle.trial": _handle_battle_trial,
        "welfare.daily": _handle_welfare_daily,
    }


class RealExecutionEngine:
    """本机真实视觉执行引擎适配器（从实际挂载的 module_handlers 动态派生能力 + 只读排产投影 + 零 Mock 污染快照）。"""

    def __init__(
        self,
        sink: EngineSink,
        *,
        module_handlers: Mapping[str, RealModuleHandler] | None = None,
        connected_modules: Iterable[str] | None = None,
        engine_type: str = "wechat_vision",
        clock: Callable[[], int] | None = None,
        platform_ports: PlatformPorts | None = None,
        platform_ports_factory: Callable[[], PlatformPorts] | None = None,
        auto_bind_platform_ports: bool = False,
        native_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
        default_guild_daily_limit: int = DEFAULT_GUILD_ORDER_DAILY_LIMIT,
        default_guild_slot_quantity_limit: int = DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT,
    ) -> None:
        self._sink = sink
        self._engine_type = str(engine_type or "wechat_vision")
        self._clock = clock or _default_clock_ms
        self._platform_ports: PlatformPorts | None = platform_ports
        self._platform_ports_factory: Callable[[], PlatformPorts] = (
            default_platform_ports_factory
            if platform_ports_factory is None
            else platform_ports_factory
        )
        self._auto_bind_platform_ports = bool(auto_bind_platform_ports)
        self._native_stock_cap = max(1, int(native_stock_cap))
        self._default_guild_daily_limit = max(1, int(default_guild_daily_limit))
        self._default_guild_slot_quantity_limit = max(1, int(default_guild_slot_quantity_limit))

        default_handlers = build_default_mvp_module_handlers()
        if module_handlers is not None:
            self._module_handlers: dict[str, RealModuleHandler] = dict(module_handlers)
        elif connected_modules is not None:
            self._module_handlers = {
                str(mod_id): default_handlers.get(str(mod_id), _handle_generic_custom_module)
                for mod_id in connected_modules
            }
        else:
            self._module_handlers = default_handlers

        self._capabilities: dict[str, CapabilityStatus] = {}
        self._refresh_capabilities()

        self._sessions: dict[int, _RealAccountSession] = {}
        self._window_lock = asyncio.Lock()
        self._epoch_seq: int = 0
        self._redeem_refresh_count: int = 0

    def _refresh_capabilities(self) -> None:
        mounted = set(self._module_handlers.keys())
        caps: dict[str, CapabilityStatus] = {
            mod_id: ("connected" if mod_id in mounted else "unimplemented")
            for mod_id in ALL_CAPABILITY_MODULE_IDS
        }
        for extra_mod in mounted:
            if extra_mod not in caps:
                caps[extra_mod] = "connected"
        self._capabilities = caps
        self._sink.store.upsert_engine_capabilities(
            self._engine_type, self._capabilities, updated_at=self._clock()
        )

    def register_module_handler(self, module_id: str, handler: RealModuleHandler) -> None:
        clean_id = str(module_id or "").strip()
        if not clean_id:
            raise ValueError("module_id 不能为空")
        self._module_handlers[clean_id] = handler
        self._refresh_capabilities()

    def unregister_module_handler(self, module_id: str) -> None:
        clean_id = str(module_id or "").strip()
        if clean_id in self._module_handlers:
            self._module_handlers.pop(clean_id, None)
            self._refresh_capabilities()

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

    def get_run_status(self, account_id: int) -> str | None:
        session = self._sessions.get(account_id)
        return session.run_status if session is not None else None

    @property
    def redeem_refresh_count(self) -> int:
        return self._redeem_refresh_count

    @property
    def platform_ports(self) -> PlatformPorts | None:
        """返回已注入或已延迟装配的平台端口容器（未触发装配时返回 None，零 PyObjC 导入）。"""
        return self._platform_ports

    def resolve_platform_ports(self) -> PlatformPorts:
        """延迟装配并缓存六端口 PlatformPorts；显式注入时直接返回注入实例。"""
        if self._platform_ports is None:
            self._platform_ports = self._platform_ports_factory()
        return self._platform_ports

    def _sync_overlay_state(
        self,
        *,
        status: str,
        account_name: str = "",
        show: bool = True,
    ) -> None:
        ports = self._platform_ports
        if ports is None:
            return
        if not show:
            ports.overlay_bar.hide()
            return
        label = REAL_STATUS_LABELS.get(status, status)
        ports.overlay_bar.show()
        ports.overlay_bar.update(
            OverlayState(
                status=status,
                label=label,
                account_name=account_name,
                paused=(status == "paused"),
            )
        )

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
        """仅执行已挂载的 module_handlers 构建活跃（connected / partial）日志卡片载荷，绝不写入任何 unimplemented 模块。"""
        card_caps = resolve_account_card_capabilities(self._engine_type, self._capabilities)
        proj_summary = session.projection.to_summary_dict()
        ctx = RealModuleExecutionContext(
            session=session,
            now_ms=now_ms,
            window_title=window_title,
            pending_redeem_codes=tuple(pending_redeem_codes),
            projection_summary=proj_summary,
        )
        modules: dict[str, Any] = {}

        for mod_id, handler in self._module_handlers.items():
            payload = handler(ctx)
            if not isinstance(payload, dict):
                continue
            target_card = MODULE_ID_TO_PRIMARY_CARD.get(mod_id)
            if target_card and ("updatedAt" in payload or "latest" in payload or "layout" in payload):
                if card_caps.get(target_card) in ("connected", "partial"):
                    modules[target_card] = payload
            else:
                for card_key, card_val in payload.items():
                    if isinstance(card_val, dict) and card_caps.get(card_key) in (
                        "connected",
                        "partial",
                    ):
                        modules[card_key] = card_val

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
        await self._sink.push_scheduling_projection(
            session.account_id,
            engine_type=self._engine_type,
            epoch=session.epoch,
            config_revision=session.config_revision,
            projection_version=session.projection_version,
            projection=session.projection.to_summary_dict(),
            updated_at=now_ms,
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
        async with self._window_lock:
            for other_id in list(self._sessions.keys()):
                if other_id == account_id:
                    continue
                other_acc = self._sink.store.get_account(other_id)
                if other_acc is None or not other_acc.get("isStarted"):
                    self._sessions.pop(other_id, None)
                    continue
                other_name = str(other_acc.get("nickname") or f"角色#{other_id}")
                other_status = str(other_acc.get("runStatus") or self._sessions[other_id].run_status)
                raise EngineWindowConflictError(
                    f"单机单微信窗口互斥：进程内真实视觉引擎当前已被角色「{other_name}」(#{other_id}，状态：{other_status})占用。",
                    conflicting_account_id=other_id,
                    conflicting_nickname=other_name,
                    conflicting_status=other_status,
                )

            now_ms = self._clock()
            cfg_copy = copy.deepcopy(desired_config)
            epoch = self._next_epoch(account_id, now_ms)
            await self._sink.activate_epoch(account_id, epoch)

            if self._platform_ports is None and self._auto_bind_platform_ports:
                from backend.vision.macos.runtime import (
                    MacOSPermissionError,
                    MacOSPlatformError,
                )

                try:
                    self.resolve_platform_ports()
                except (MacOSPermissionError, MacOSPlatformError) as exc:
                    is_perm = isinstance(exc, MacOSPermissionError)
                    await self._sink.trip_circuit_breaker(
                        account_id,
                        epoch=epoch,
                        reason=str(exc),
                        fault_code="PERMISSION_DENIED" if is_perm else "PLATFORM_UNAVAILABLE",
                        stage="preflight",
                        module="登录与连接",
                        title="缺少 macOS 权限，已安全停机" if is_perm else "macOS 视觉适配层不可用，已安全停机",
                        ts=now_ms,
                    )
                    return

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
            acc_row = self._sink.store.get_account(account_id)
            self._sync_overlay_state(
                status=run_status,
                account_name=str((acc_row or {}).get("nickname") or ""),
                show=True,
            )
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
        async with self._window_lock:
            session = self._sessions.pop(account_id, None)
            now_ms = self._clock()
            self._sync_overlay_state(status="stopped", show=False)
            await self._sink.clear_scheduling_projection(account_id)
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

    async def pause(self, account_id: int) -> None:
        async with self._window_lock:
            session = self._sessions.get(account_id)
            if session is None or session.run_status == "paused":
                return
            now_ms = self._clock()
            session.run_status = "paused"
            acc_row = self._sink.store.get_account(account_id)
            self._sync_overlay_state(
                status="paused",
                account_name=str((acc_row or {}).get("nickname") or ""),
                show=True,
            )
            await self._push_session_snapshot(session, now_ms=now_ms)
            await self._sink.append_event(
                account_id,
                epoch=session.epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting",
                title="真实执行引擎已手动暂停",
                desc="已立即停止游戏操作并释放窗口焦点，保留当前会话上下文，等待手动继续。",
                wait_reason="玩家主动触发手动暂停",
            )

    async def resume(self, account_id: int) -> None:
        async with self._window_lock:
            session = self._sessions.get(account_id)
            if session is None or session.run_status != "paused":
                return
            now_ms = self._clock()
            next_status = (
                "running"
                if is_within_hosting_window(
                    self._extract_hosting_time(session.desired_config), now_ms
                )
                else "resting"
            )
            session.run_status = next_status
            acc_row = self._sink.store.get_account(account_id)
            self._sync_overlay_state(
                status=next_status,
                account_name=str((acc_row or {}).get("nickname") or ""),
                show=True,
            )
            await self._push_session_snapshot(session, now_ms=now_ms)
            await self._sink.append_event(
                account_id,
                epoch=session.epoch,
                ts=now_ms,
                module="登录与连接",
                status="info" if next_status == "running" else "waiting",
                title=(
                    "真实执行引擎已恢复运行"
                    if next_status == "running"
                    else "已解除手动暂停（当前位于托管休息时间窗）"
                ),
                desc=(
                    "已解除手动暂停，下一轮巡检将从基地干净 HUD 门禁重新起步。"
                    if next_status == "running"
                    else "已解除手动暂停，因当前处于托管时间窗之外自动进入托管休息待命。"
                ),
                wait_reason="" if next_status == "running" else "位于托管时间窗之外",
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
        if session.run_status != "paused":
            session.run_status = (
                "running"
                if is_within_hosting_window(self._extract_hosting_time(cfg_copy), now_ms)
                else "resting"
            )

        await self._push_session_snapshot(session, now_ms=now_ms)
        active_sources = list(session.projection.factory.active_demand_priority)
        status_label = REAL_STATUS_LABELS.get(session.run_status, "运行中")
        await self._sink.append_event(
            account_id,
            epoch=session.epoch,
            ts=now_ms,
            module="登录与连接",
            status="info",
            title=f"配置热更新已重算排产投影 (#v{config_revision})",
            desc=(
                f"生效需求源：{', '.join(active_sources) if active_sources else '无'} · "
                f"当前状态：{status_label}"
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
    "RealModuleExecutionContext",
    "RealModuleHandler",
    "WeChatVisionEngine",
    "build_default_mvp_module_handlers",
    "default_platform_ports_factory",
]
