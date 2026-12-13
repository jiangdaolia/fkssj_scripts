"""异步执行引擎生命周期适配、托管时间窗判定与服务启动安全恢复策略。"""

from __future__ import annotations

import copy
import secrets
import time
from datetime import datetime
from typing import Any, Callable, Mapping
from zoneinfo import ZoneInfo

from backend.engine.protocol import CapabilityStatus, EngineSink, ExecutionEngine
from backend.store.database import StateStore

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


def _format_shanghai_time(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%Y/%m/%d %H:%M:%S")


def _parse_hhmm_to_minutes(token: str, *, allow_24: bool = False) -> int | None:
    parts = token.strip().split(":")
    if len(parts) != 2:
        return None
    if not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    hour = int(parts[0])
    minute = int(parts[1])
    if allow_24 and hour == 24 and minute == 0:
        return 1440
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return hour * 60 + minute
    return None


def is_within_hosting_window(hosting_time: str, now_ms: int) -> bool:
    """按 Asia/Shanghai 判定当前时刻是否落在 basic.hostingTime 托管活跃时间窗内。

    空字符串代表 1440 分钟全天启用；支持多段逗号分隔区间与跨午夜区间（如 20:00-02:00）。
    """
    cleaned = (hosting_time or "").strip()
    if not cleaned:
        return True

    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    cur_min = dt.hour * 60 + dt.minute

    valid_segments: list[tuple[int, int]] = []
    for raw_seg in cleaned.split(","):
        seg = raw_seg.strip()
        if not seg or "-" not in seg:
            continue
        left, right = seg.split("-", 1)
        start_min = _parse_hhmm_to_minutes(left, allow_24=False)
        end_min = _parse_hhmm_to_minutes(right, allow_24=True)
        if start_min is None or end_min is None:
            continue
        valid_segments.append((start_min, end_min))

    if not valid_segments:
        return True

    for start_min, end_min in valid_segments:
        if start_min == end_min:
            return True
        if start_min < end_min:
            if start_min <= cur_min < end_min:
                return True
        else:
            # 跨午夜段（左闭右开）：[start_min, 1440) ∪ [0, end_min)
            if cur_min >= start_min or cur_min < end_min:
                return True
    return False


class LocalMockEngine:
    """内置模拟执行引擎：通过 EngineSink 推送快照、事件、托管休息流转与兑换码核销。"""

    def __init__(
        self,
        sink: EngineSink,
        *,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self._sink = sink
        self._clock = clock or _default_clock_ms
        self._sessions: dict[int, dict[str, Any]] = {}

    def get_capabilities(self) -> Mapping[str, CapabilityStatus]:
        return {"default": "mock"}

    def _allocate_epoch(self, account_id: int, now_ms: int) -> str:
        return f"mock-{account_id}-{now_ms}-{secrets.token_hex(4)}"

    def _build_mock_role_card(
        self,
        account_id: int,
        existing_card: dict[str, Any] | None,
        *,
        server_name: str,
        run_status: str,
        now_ms: int,
    ) -> dict[str, Any]:
        base = copy.deepcopy(existing_card) if existing_card else {}
        is_uninitialized = base.get("powerText") in (None, "--")
        level = int(base.get("level") or 1)
        if is_uninitialized or level <= 1:
            level = 20 + (account_id % 15)
        return {
            "level": level,
            "powerText": base.get("powerText")
            if not is_uninitialized
            else f"{68 + account_id * 12}.5万",
            "diamondText": base.get("diamondText")
            if not is_uninitialized
            else f"{1200 + account_id * 300}",
            "goldText": base.get("goldText")
            if not is_uninitialized
            else f"{15 + account_id * 3}.2万",
            "guildName": base.get("guildName")
            if base.get("guildName") not in (None, "未同步")
            else "沧澜同盟",
            "arenaRank": base.get("arenaRank") if not is_uninitialized else 50 + account_id,
            "leagueRankText": base.get("leagueRankText")
            if not is_uninitialized
            else str(100 + account_id),
            "leagueScoreText": base.get("leagueScoreText") if not is_uninitialized else "2160",
            "leagueDanText": base.get("leagueDanText") if not is_uninitialized else "钻石III",
            "cargoRemainingText": base.get("cargoRemainingText")
            if not is_uninitialized
            else "剩余 2/3",
            "worldBossText": base.get("worldBossText") if not is_uninitialized else "待挑战",
            "guildAidTimes": int(base.get("guildAidTimes") or 8),
            "guildOrderTimes": int(base.get("guildOrderTimes") or 2),
            "season": base.get("season") or server_name or "S1",
            "seasonRemainingText": "托管休息待命中" if run_status == "resting" else "模拟托管运行中",
            "chipMineText": "内置模拟运行（当前为模拟数据）",
            "updatedAtText": _format_shanghai_time(now_ms),
        }

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        now_ms = self._clock()
        epoch = self._allocate_epoch(account_id, now_ms)
        hosting_time = str(desired_config.get("basic", {}).get("hostingTime", "") or "")
        run_status = "running" if is_within_hosting_window(hosting_time, now_ms) else "resting"

        acc = self._sink.store.get_account(account_id)
        prev_snap = self._sink.store.get_runtime_snapshot(account_id)
        server_name = str(acc["serverName"]) if acc else "S1"
        role_card = self._build_mock_role_card(
            account_id,
            prev_snap["roleCard"] if prev_snap else None,
            server_name=server_name,
            run_status=run_status,
            now_ms=now_ms,
        )
        modules = copy.deepcopy(prev_snap["modules"]) if prev_snap else {}

        self._sessions[account_id] = {
            "epoch": epoch,
            "desiredConfig": copy.deepcopy(desired_config),
            "configRevision": config_revision,
            "runStatus": run_status,
        }

        await self._sink.push_snapshot(
            account_id,
            epoch=epoch,
            online=True,
            run_status=run_status,
            role_card=role_card,
            role_entities=prev_snap["roleEntities"] if prev_snap else None,
            modules=modules,
            chat_state=prev_snap["chatState"] if prev_snap else {},
            updated_at=now_ms,
        )
        await self._sink.append_event(
            account_id,
            epoch=epoch,
            ts=now_ms,
            module="登录与连接",
            status="waiting" if run_status == "resting" else "info",
            title="进入托管休息待命" if run_status == "resting" else "模拟托管会话已启动",
            desc=(
                f"当前时刻位于托管时间窗 ({hosting_time}) 之外，保持在线待命并暂停业务操作。"
                if run_status == "resting"
                else f"已分配新会话 {epoch} 并同步期望配置修订 #v{config_revision}。"
            ),
        )

        if run_status == "running":
            await self._consume_pending_redeem_codes_for_account(account_id, desired_config)

    async def stop(self, account_id: int) -> None:
        session = self._sessions.pop(account_id, None)
        now_ms = self._clock()
        snap = self._sink.store.get_runtime_snapshot(account_id)
        epoch = (
            str(session["epoch"])
            if session is not None
            else (str(snap["epoch"]) if snap else "ep-0")
        )
        await self._sink.freeze_snapshot(account_id)
        await self._sink.append_event(
            account_id,
            epoch=epoch,
            ts=now_ms,
            module="登录与连接",
            status="info",
            title="托管已安全停止",
            desc="已停止自动化调度并冻结保留最后一份运行快照。",
        )

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        session = self._sessions.get(account_id)
        if session is None:
            return
        now_ms = self._clock()
        epoch = str(session["epoch"])
        hosting_time = str(desired_config.get("basic", {}).get("hostingTime", "") or "")
        next_status = "running" if is_within_hosting_window(hosting_time, now_ms) else "resting"
        prev_status = str(session["runStatus"])

        session["desiredConfig"] = copy.deepcopy(desired_config)
        session["configRevision"] = config_revision
        session["runStatus"] = next_status

        snap = self._sink.store.get_runtime_snapshot(account_id)
        acc = self._sink.store.get_account(account_id)
        server_name = str(acc["serverName"]) if acc else "S1"
        role_card = self._build_mock_role_card(
            account_id,
            snap["roleCard"] if snap else None,
            server_name=server_name,
            run_status=next_status,
            now_ms=now_ms,
        )
        await self._sink.push_snapshot(
            account_id,
            epoch=epoch,
            online=True,
            run_status=next_status,
            role_card=role_card,
            role_entities=snap["roleEntities"] if snap else None,
            modules=snap["modules"] if snap else {},
            chat_state=snap["chatState"] if snap else {},
            updated_at=now_ms,
        )
        if next_status != prev_status:
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting" if next_status == "resting" else "info",
                title="切入托管休息" if next_status == "resting" else "结束托管休息恢复运行",
                desc=f"已应用新期望配置修订 #v{config_revision}。",
            )
        if next_status == "running":
            await self._consume_pending_redeem_codes_for_account(account_id, desired_config)

    async def on_redeem_codes_updated(self) -> None:
        for account_id in sorted(list(self._sessions.keys())):
            session = self._sessions.get(account_id)
            if session is None or session.get("runStatus") != "running":
                continue
            await self._consume_pending_redeem_codes_for_account(
                account_id, session["desiredConfig"]
            )

    async def _consume_pending_redeem_codes_for_account(
        self, account_id: int, desired_config: dict[str, Any]
    ) -> None:
        if not bool(desired_config.get("welfare", {}).get("redeemCode", True)):
            return
        get_pending = getattr(self._sink.store, "list_pending_active_redeem_codes_for_account", None)
        if get_pending is None:
            return
        session = self._sessions.get(account_id)
        epoch = str(session["epoch"]) if session else "ep-0"
        for item in get_pending(account_id):
            code_id = int(item["codeId"])
            raw_code = str(item["code"])
            now_ms = self._clock()
            if raw_code.upper().startswith("EXPIRED_"):
                msg = f"游戏返回：兑换码 {raw_code} 已过期或不存在"
                await self._sink.report_redeem_result(
                    account_id,
                    code_id,
                    status="skipped_expired",
                    message=msg,
                    is_global_expired=True,
                )
                await self._sink.append_event(
                    account_id,
                    epoch=epoch,
                    ts=now_ms,
                    module="福利",
                    status="warning",
                    title="游戏兑换码全局过期熔断",
                    desc=f"{msg}，已自动跳过其余未兑角色。",
                )
            else:
                reward = "钻石×288、招募卡×2"
                await self._sink.report_redeem_result(
                    account_id,
                    code_id,
                    status="redeemed",
                    message=reward,
                    is_global_expired=False,
                )
                await self._sink.append_event(
                    account_id,
                    epoch=epoch,
                    ts=now_ms,
                    module="福利",
                    status="success",
                    title=f"成功兑换礼包口令 {raw_code}",
                    desc=f"获得奖励：{reward}",
                )


async def recover_accounts_on_startup(
    store: StateStore,
    sink: EngineSink,
    engines: Mapping[str, ExecutionEngine],
    *,
    clock: Callable[[], int] | None = None,
) -> None:
    """FastAPI 服务进程启动恢复策略：

    - `is_started = true` 且绑定 `mock` 的角色：自动调用引擎重新分配新 `epoch` 恢复运行；
    - `is_started = true` 且绑定真实执行引擎（非 `mock`）的角色：一律强制复位 `is_started = false`，
      完整保留停机前最后一份 `runtime_snapshots` 并写入一条服务重启安全暂停事件到 `evt_history`。
    """
    now_fn = clock or _default_clock_ms
    accounts = store.list_accounts()
    for acc in accounts:
        if not acc["isStarted"]:
            continue
        account_id = int(acc["id"])
        engine_type = str(acc["engineBinding"].get("engineType", "mock"))
        if engine_type == "mock":
            cfg = store.get_account_config(account_id)
            if cfg is None:
                continue
            mock_engine = engines["mock"]
            await mock_engine.start(
                account_id,
                cfg["desiredConfig"],
                int(cfg["configRevision"]),
            )
        else:
            prev_snap = store.get_runtime_snapshot(account_id)
            store.set_account_started(account_id, False)
            epoch = (
                str(prev_snap["epoch"])
                if prev_snap and prev_snap["epoch"] != "ep-0"
                else "system-restart"
            )
            await sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_fn(),
                module="登录与连接",
                status="info",
                title="服务重启，已安全暂停等待手动启动",
                desc="检测到角色绑定真实执行引擎，为防止服务重启突然抢占本机输入焦点，已自动复位为已停止状态并完整保留停机前最后一份运行快照。",
            )
