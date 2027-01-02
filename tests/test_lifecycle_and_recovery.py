"""后端公开接缝测试（Ticket #22）：两阶段异步启停、五态状态对账、引擎分发与服务启动恢复策略。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import httpx
import pytest

from backend.app import create_app
from backend.engine.mock_engine import MockEngine as LocalMockEngine

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


class AsyncVisionAdapterStub:
    """模拟真实视觉引擎适配器：受控延迟推送快照以验证两阶段启停「待同步 / 运行中 / 离线」流转。"""

    def __init__(self) -> None:
        self.started_calls: list[tuple[int, int]] = []
        self.stopped_ids: list[int] = []

    def get_capabilities(self) -> Mapping[str, str]:
        return {"island.basic": "connected", "world": "unimplemented"}

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        self.started_calls.append((account_id, config_revision))

    async def stop(self, account_id: int) -> None:
        self.stopped_ids.append(account_id)

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        return None

    async def on_redeem_codes_updated(self) -> None:
        return None


@pytest.mark.asyncio
async def test_two_phase_start_stop_dispatches_by_engine_binding_and_reconciles_five_runtime_states(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    # 固定上海时间 2026-12-13 14:30:00（处于跨午夜窗 20:00-02:00 之外，处于 12:00-18:00 之内）
    clock_now = [_ts_ms(2026, 12, 13, 14, 30, 0)]
    vision_stub = AsyncVisionAdapterStub()

    app = create_app(
        db_path=db_path,
        engines={"wechat_vision": vision_stub},
        clock=lambda: clock_now[0],
    )

    async with app.router.lifespan_context(app):
        sink = app.state.sink
        store = app.state.store
        mock_engine = app.state.engines["mock"]
        assert isinstance(mock_engine, LocalMockEngine)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. 创建三个角色：全天运行的 Mock 角色、时间窗外托管休息的 Mock 角色、绑定真实引擎的角色
            r_mock = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟全天号",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            r_rest = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟作息号",
                        "channel": "微信小游戏",
                        "serverName": "102服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            r_real = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机视觉号",
                        "channel": "微信小游戏",
                        "serverName": "103服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]

            id_mock, id_rest, id_real = r_mock["id"], r_rest["id"], r_real["id"]

            # 为模拟作息号设置跨午夜托管时间窗 20:00-02:00（14:30 位于窗外 -> 应进入托管休息）
            cfg_rest = store.get_account_config(id_rest)
            assert cfg_rest is not None
            cfg_rest["desiredConfig"]["basic"]["hostingTime"] = "20:00-02:00"
            store.save_account_desired_config(
                id_rest,
                cfg_rest["desiredConfig"],
                source="manual_save",
                note="设置晚间跨午夜托管时间窗",
            )

            # 2. 启动模拟全天号 -> 分配新 epoch，进入 running，幂等重复 start 不重置 epoch
            s1 = await client.post(f"/api/game-accounts/{id_mock}/start", json={})
            assert s1.status_code == 200
            assert s1.json()["data"]["isStarted"] is True

            rec1 = (
                await client.get(f"/api/game-accounts/player_records?ids={id_mock}")
            ).json()["data"]["results"][0]
            assert rec1["isStarted"] is True
            assert rec1["isOnline"] is True
            assert rec1["status"] == "running"
            assert rec1["runtime"]["status"] == "running"
            first_epoch = rec1["runtime"]["epoch"]
            assert isinstance(first_epoch, str) and len(first_epoch) > 0
            assert rec1["record"]["roleCard"]["updatedAtText"] != "尚未启动"

            # 幂等重复启动保持同一 epoch
            s1_dup = await client.post(f"/api/game-accounts/{id_mock}/start", json={})
            assert s1_dup.status_code == 200
            rec1_dup = (
                await client.get(f"/api/game-accounts/player_records?ids={id_mock}")
            ).json()["data"]["results"][0]
            assert rec1_dup["runtime"]["epoch"] == first_epoch

            # 停止模拟全天号 -> 冻结最后快照（online=False, stopped），重新启动分配全新 epoch
            stop1 = await client.post(f"/api/game-accounts/{id_mock}/stop", json={})
            assert stop1.status_code == 200
            assert stop1.json()["data"]["isStarted"] is False

            state_stopped = (
                await client.get(f"/api/game-accounts/evt-state?id={id_mock}")
            ).json()["data"]
            assert state_stopped["protocol"] == 2
            assert state_stopped["online"] is False
            assert state_stopped["epoch"] == first_epoch

            clock_now[0] += 5_000
            await client.post(f"/api/game-accounts/{id_mock}/start", json={})
            rec1_restarted = (
                await client.get(f"/api/game-accounts/player_records?ids={id_mock}")
            ).json()["data"]["results"][0]
            assert rec1_restarted["runtime"]["epoch"] != first_epoch

            # 3. 启动模拟作息号（14:30 在 20:00-02:00 窗外）-> online=True 且 status="resting"（托管休息）
            await client.post(f"/api/game-accounts/{id_rest}/start", json={})
            rec_rest = (
                await client.get(f"/api/game-accounts/player_records?ids={id_rest}")
            ).json()["data"]["results"][0]
            assert rec_rest["isStarted"] is True
            assert rec_rest["isOnline"] is True
            assert rec_rest["status"] == "resting"
            assert rec_rest["runtime"]["status"] == "resting"

            # 热更新托管时间窗涵盖 14:30 -> 即时切换回 running
            cfg_rest["desiredConfig"]["basic"]["hostingTime"] = "12:00-18:00"
            await mock_engine.on_config_updated(id_rest, cfg_rest["desiredConfig"], 3)
            rec_awake = (
                await client.get(f"/api/game-accounts/player_records?ids={id_rest}")
            ).json()["data"]["results"][0]
            assert rec_awake["status"] == "running"
            assert rec_awake["runtime"]["status"] == "running"

            # 4. 启动真机视觉号：第一阶段立即置 isStarted=True，引擎尚未推送在线快照时呈现 starting（待同步）
            s_real = await client.post(f"/api/game-accounts/{id_real}/start", json={})
            assert s_real.status_code == 200
            assert vision_stub.started_calls == [(id_real, 1)]

            rec_real_phase1 = (
                await client.get(f"/api/game-accounts/player_records?ids={id_real}")
            ).json()["data"]["results"][0]
            assert rec_real_phase1["isStarted"] is True
            assert rec_real_phase1["isOnline"] is False
            assert rec_real_phase1["status"] == "starting"
            assert rec_real_phase1["runtime"]["status"] == "starting"

            # 第二阶段：引擎通过 EngineSink 推送在线快照 -> 对账为 running 并更新卡片摘要
            await sink.push_snapshot(
                id_real,
                epoch="vision-ep-1",
                online=True,
                run_status="running",
                role_card={
                    "level": 42,
                    "powerText": "185.6万",
                    "diamondText": "1.2万",
                    "goldText": "56.0万",
                    "guildName": "深海先锋团",
                    "arenaRank": 19,
                    "leagueRankText": "32",
                    "leagueScoreText": "2450",
                    "leagueDanText": "大师I",
                    "cargoRemainingText": "剩余 1/3",
                    "worldBossText": "已打",
                    "guildAidTimes": 15,
                    "guildOrderTimes": 5,
                    "season": "S1",
                    "seasonRemainingText": "剩余 12 天",
                    "chipMineText": "WeChat.app · 疯狂水世界",
                    "updatedAtText": "14:30:05",
                },
            )
            rec_real_phase2 = (
                await client.get(f"/api/game-accounts/player_records?ids={id_real}")
            ).json()["data"]["results"][0]
            assert rec_real_phase2["isStarted"] is True
            assert rec_real_phase2["isOnline"] is True
            assert rec_real_phase2["status"] == "running"
            assert rec_real_phase2["record"]["roleCard"]["level"] == 42
            assert rec_real_phase2["record"]["roleCard"]["powerText"] == "185.6万"

            # 引擎运行中途窗口失联推送 online=False -> 对账为 offline（离线）
            await sink.push_snapshot(
                id_real,
                epoch="vision-ep-1",
                online=False,
                run_status="running",
                role_card=rec_real_phase2["record"]["roleCard"],
            )
            rec_real_offline = (
                await client.get(f"/api/game-accounts/player_records?ids={id_real}")
            ).json()["data"]["results"][0]
            assert rec_real_offline["isStarted"] is True
            assert rec_real_offline["isOnline"] is False
            assert rec_real_offline["status"] == "offline"
            assert rec_real_offline["runtime"]["status"] == "offline"

            # 删除处于启用状态的真机视觉号 -> 先同步调用 vision_stub.stop 再级联硬删除
            del_real = await client.delete(f"/api/game-accounts/{id_real}")
            assert del_real.status_code == 200
            assert vision_stub.stopped_ids == [id_real]


@pytest.mark.asyncio
async def test_startup_recovery_resumes_mock_with_new_epoch_pauses_real_engine_and_handles_engine_rebind(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    clock_now = [_ts_ms(2026, 12, 13, 15, 0, 0)]
    vision_stub_1 = AsyncVisionAdapterStub()

    app1 = create_app(
        db_path=db_path,
        engines={"wechat_vision": vision_stub_1},
        clock=lambda: clock_now[0],
    )

    async with app1.router.lifespan_context(app1):
        sink1 = app1.state.sink
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://testserver"
        ) as client:
            mock_started = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "重启恢复模拟号",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            mock_stopped = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "保持停止模拟号",
                        "channel": "微信小游戏",
                        "serverName": "102服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            real_started = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "重启安全暂停真机号",
                        "channel": "微信小游戏",
                        "serverName": "103服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]

            id_mock_on = mock_started["id"]
            id_mock_off = mock_stopped["id"]
            id_real_on = real_started["id"]

            # 启动模拟号与真机号
            await client.post(f"/api/game-accounts/{id_mock_on}/start", json={})
            mock_hist_before = (
                await client.get(f"/api/game-accounts/evt-history?id={id_mock_on}")
            ).json()["data"]
            epoch_mock_before = mock_hist_before["epoch"]
            stale_mock_cursor = mock_hist_before["liveCursor"]
            assert stale_mock_cursor is not None

            await client.post(f"/api/game-accounts/{id_real_on}/start", json={})
            snapshot_ts = _ts_ms(2026, 12, 13, 15, 2, 30)
            await sink1.push_snapshot(
                id_real_on,
                epoch="vision-ep-77",
                online=True,
                run_status="running",
                role_card={
                    "level": 55,
                    "powerText": "320.8万",
                    "diamondText": "4.5万",
                    "goldText": "88.0万",
                    "guildName": "深渊同盟",
                    "arenaRank": 8,
                    "leagueRankText": "12",
                    "leagueScoreText": "2890",
                    "leagueDanText": "王者",
                    "cargoRemainingText": "剩余 0/3",
                    "worldBossText": "已打",
                    "guildAidTimes": 20,
                    "guildOrderTimes": 6,
                    "season": "S1",
                    "seasonRemainingText": "剩余 10 天",
                    "chipMineText": "5级硅矿采集中",
                    "updatedAtText": "2026/12/13 15:02:30",
                },
                modules={"工厂": {"slots": 6}, "资源": {"wood": 9800}},
                updated_at=snapshot_ts,
            )
            await sink1.append_event(
                id_real_on,
                epoch="vision-ep-77",
                ts=snapshot_ts,
                module="工厂",
                status="success",
                title="收取材料厂完成",
                desc="收取铁板×4",
            )

    # 模拟服务进程重启（基于同一 SQLite WAL 库启动新实例 app2）
    clock_now[0] = _ts_ms(2026, 12, 13, 15, 10, 0)
    vision_stub_2 = AsyncVisionAdapterStub()
    app2 = create_app(
        db_path=db_path,
        engines={"wechat_vision": vision_stub_2},
        clock=lambda: clock_now[0],
    )

    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://testserver"
        ) as client:
            # 1. 验证重启后三个角色的状态分流
            recs = (
                await client.get(
                    f"/api/game-accounts/player_records?ids={id_mock_on},{id_mock_off},{id_real_on}"
                )
            ).json()["data"]["results"]
            rec_by_id = {r["id"]: r for r in recs}

            # Mock 启用角色自动分配新 epoch 恢复运行
            assert rec_by_id[id_mock_on]["isStarted"] is True
            assert rec_by_id[id_mock_on]["isOnline"] is True
            assert rec_by_id[id_mock_on]["status"] == "running"
            epoch_mock_after = rec_by_id[id_mock_on]["runtime"]["epoch"]
            assert epoch_mock_after is not None and epoch_mock_after != epoch_mock_before

            # 跨 epoch 的旧游标请求 evt-history 必须返回 410 Gone
            gone_resp = await client.get(
                f"/api/game-accounts/evt-history?id={id_mock_on}&cursor={stale_mock_cursor}"
            )
            assert gone_resp.status_code == 410

            # 原未启动的 Mock 角色保持未启动
            assert rec_by_id[id_mock_off]["isStarted"] is False
            assert rec_by_id[id_mock_off]["runtime"]["status"] == "stopped"

            # 真机视觉引擎角色一律强制复位 is_started = false，绝不自动调用 vision_stub_2.start
            assert vision_stub_2.started_calls == []
            assert rec_by_id[id_real_on]["isStarted"] is False
            assert rec_by_id[id_real_on]["isOnline"] is False
            assert rec_by_id[id_real_on]["runtime"]["status"] == "stopped"
            # 首页卡片依然完整保留停机前最后一份快照摘要
            assert rec_by_id[id_real_on]["record"]["roleCard"]["level"] == 55
            assert rec_by_id[id_real_on]["record"]["roleCard"]["powerText"] == "320.8万"
            assert rec_by_id[id_real_on]["record"]["roleCard"]["guildName"] == "深渊同盟"

            # 2. 通过公开 evt-state 验证真机角色停机前完整模块快照与时间戳零丢失
            real_state = (
                await client.get(f"/api/game-accounts/evt-state?id={id_real_on}")
            ).json()["data"]
            assert real_state["online"] is False
            assert real_state["epoch"] == "vision-ep-77"
            assert real_state["updatedAt"] == snapshot_ts
            assert real_state["modules"] == {"工厂": {"slots": 6}, "资源": {"wood": 9800}}

            # 同 revision 请求返回 unchanged=True 且省略重复 modules
            unchanged_state = (
                await client.get(
                    f"/api/game-accounts/evt-state?id={id_real_on}&stateVersion={real_state['revision']}"
                )
            ).json()["data"]
            assert unchanged_state["unchanged"] is True
            assert unchanged_state["modules"] == {}

            # 3. 通过公开 evt-history 验证真机角色写入了服务重启安全暂停事件，且支持游标向后翻页
            hist_page1 = (
                await client.get(f"/api/game-accounts/evt-history?id={id_real_on}&limit=1")
            ).json()["data"]
            assert hist_page1["hasMore"] is True
            latest_evt = hist_page1["events"][0]
            assert latest_evt["module"] == "登录与连接"
            assert latest_evt["status"] == "info"
            assert "服务重启" in latest_evt["title"]
            assert "暂停" in latest_evt["title"]

            hist_page2 = (
                await client.get(
                    f"/api/game-accounts/evt-history?id={id_real_on}&limit=5&cursor={hist_page1['nextCursor']}"
                )
            ).json()["data"]
            assert [e["title"] for e in hist_page2["events"]] == ["收取材料厂完成"]

            # 4. 运行中角色切换 engineBinding 类型时：必须先停止旧引擎、安全复位 isStarted=False、
            #    分配新 epoch 清空旧快照与事件，且绝不自动启动新引擎（等待用户显式点击启动）
            rebind_resp = await client.patch(
                f"/api/game-accounts/{id_mock_on}",
                json={
                    "engineBinding": {
                        "engineType": "wechat_vision",
                        "windowTitle": "WeChat.app · 切换真机",
                    }
                },
            )
            assert rebind_resp.status_code == 200
            assert rebind_resp.json()["data"]["isStarted"] is False
            assert vision_stub_2.started_calls == []

            rec_rebound = (
                await client.get(f"/api/game-accounts/player_records?ids={id_mock_on}")
            ).json()["data"]["results"][0]
            assert rec_rebound["isStarted"] is False
            assert rec_rebound["runtime"]["status"] == "stopped"

            # 用户显式调用 start 后才真正启动新绑定的真实引擎
            explicit_start = await client.post(f"/api/game-accounts/{id_mock_on}/start", json={})
            assert explicit_start.status_code == 200
            assert vision_stub_2.started_calls == [(id_mock_on, 1)]
            rec_started = (
                await client.get(f"/api/game-accounts/player_records?ids={id_mock_on}")
            ).json()["data"]["results"][0]
            assert rec_started["isStarted"] is True
            assert rec_started["status"] == "starting"


@pytest.mark.asyncio
async def test_active_epoch_write_gate_rejects_late_stale_pushes_and_async_start_stop_exposes_transitional_sync_states(
    tmp_path: Path,
) -> None:
    import asyncio

    class GatedAsyncEngine:
        """用于验证 POST /start 与 POST /stop 立即返回过渡态、后台任务收敛与异常容错。"""

        def __init__(self, sink: Any) -> None:
            self._sink = sink
            self.start_entered = asyncio.Event()
            self.start_release = asyncio.Event()
            self.stop_entered = asyncio.Event()
            self.stop_release = asyncio.Event()
            self.fail_on_start = False

        def get_capabilities(self) -> Mapping[str, str]:
            return {"island.basic": "connected"}

        async def start(
            self, account_id: int, desired_config: dict[str, Any], config_revision: int
        ) -> None:
            self.start_entered.set()
            await self.start_release.wait()
            if self.fail_on_start:
                raise RuntimeError("模拟窗口句柄捕获失败")
            ep = f"gated-ep-{account_id}-{config_revision}"
            await self._sink.activate_epoch(account_id, ep)
            await self._sink.push_snapshot(
                account_id,
                epoch=ep,
                online=True,
                run_status="running",
                role_card={"level": 50, "powerText": "200.0万"},
            )

        async def stop(self, account_id: int) -> None:
            self.stop_entered.set()
            await self.stop_release.wait()
            await self._sink.freeze_snapshot(account_id)

        async def on_config_updated(
            self, account_id: int, desired_config: dict[str, Any], config_revision: int
        ) -> None:
            return None

        async def on_redeem_codes_updated(self) -> None:
            return None

    db_path = tmp_path / "epoch_gate" / "console.db"
    clock_now = [_ts_ms(2026, 12, 13, 16, 0, 0)]
    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        enable_mock_background_loop=False,
    )
    gated_engine = GatedAsyncEngine(app.state.sink)
    app.state.engines["wechat_vision"] = gated_engine

    async with app.router.lifespan_context(app):
        sink = app.state.sink
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # Part A: 跨引擎换绑后的迟到推送写门禁（push_chat_delta / push_snapshot / append_event / append_events_batch）
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "代际门禁测试号",
                        "channel": "微信小游戏",
                        "serverName": "501服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid = role["id"]

            await client.post(f"/api/game-accounts/{aid}/start", json={})
            await app.state.lifecycle.drain()

            mock_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            stale_mock_epoch = mock_state["epoch"]
            assert stale_mock_epoch.startswith("mock-")

            # 切换至真实引擎 -> isStarted 复位 False、分配新 rebind epoch、清空快照与事件
            clock_now[0] += 5_000
            patch_resp = await client.patch(
                f"/api/game-accounts/{aid}",
                json={"engineBinding": {"engineType": "wechat_vision"}},
            )
            assert patch_resp.status_code == 200
            assert patch_resp.json()["data"]["isStarted"] is False

            clean_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            rebind_epoch = clean_state["epoch"]
            assert rebind_epoch != stale_mock_epoch
            assert clean_state["modules"] == {}

            # 模拟旧 MockEngine 后台异步任务的迟到推送（携带已淘汰的 stale_mock_epoch）
            await sink.push_chat_delta(
                aid,
                epoch=stale_mock_epoch,
                chat_state={
                    "epoch": stale_mock_epoch,
                    "chatSeq": 99,
                    "cursor": f"chat:{stale_mock_epoch}:99",
                    "messages": [{"id": "leak-1", "channel": "world", "text": "迟到模拟污染", "timestamp": clock_now[0]}],
                },
            )
            await sink.push_snapshot(
                aid,
                epoch=stale_mock_epoch,
                online=True,
                run_status="running",
                modules={"世界": {"polluted": True}},
            )
            await sink.append_event(
                aid,
                epoch=stale_mock_epoch,
                ts=clock_now[0],
                module="世界",
                status="info",
                title="迟到模拟事件",
                desc="绝不应写入数据库",
            )
            await sink.append_events_batch(
                aid,
                [
                    {
                        "epoch": stale_mock_epoch,
                        "ts": clock_now[0],
                        "module": "工厂",
                        "status": "info",
                        "title": "迟到批量事件",
                        "desc": "绝不应写入数据库",
                        "payload": {},
                    }
                ],
            )

            # 断言所有旧代际迟到写入被 100% 静默拒绝，epoch、modules、聊天与事件历史零污染
            after_late_state = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert after_late_state["epoch"] == rebind_epoch
            assert after_late_state["online"] is False
            assert after_late_state["modules"] == {}
            after_late_hist = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}")
            ).json()["data"]
            assert after_late_hist["events"] == []

            # Part B: 两阶段异步启停过渡态（POST /start 与 POST /stop 不阻塞等待引擎完成，player_records 可观测过渡态收敛）
            start_accept = await client.post(f"/api/game-accounts/{aid}/start", json={})
            assert start_accept.status_code == 200
            assert start_accept.json()["data"]["isStarted"] is True
            assert start_accept.json()["data"]["runStatus"] == "starting"
            assert gated_engine.start_entered.is_set()

            rec_starting = (
                await client.get(f"/api/game-accounts/player_records?ids={aid}")
            ).json()["data"]["results"][0]
            assert rec_starting["isStarted"] is True
            assert rec_starting["status"] == "starting"
            assert rec_starting["runtime"]["status"] == "starting"
            assert rec_starting["runtime"]["syncing"] is True

            # 放行后台 start 任务 -> 收敛为 running
            gated_engine.start_release.set()
            await app.state.lifecycle.drain()

            rec_running = (
                await client.get(f"/api/game-accounts/player_records?ids={aid}")
            ).json()["data"]["results"][0]
            assert rec_running["isStarted"] is True
            assert rec_running["isOnline"] is True
            assert rec_running["status"] == "running"
            assert rec_running["runtime"]["status"] == "running"
            assert rec_running["runtime"]["syncing"] is False

            # POST /stop 同样立即持久化 isStarted=False 与 stopping 过渡态并返回，不阻塞于慢速 stop
            stop_accept = await client.post(f"/api/game-accounts/{aid}/stop", json={})
            assert stop_accept.status_code == 200
            assert stop_accept.json()["data"]["isStarted"] is False
            assert stop_accept.json()["data"]["runStatus"] == "stopping"
            assert gated_engine.stop_entered.is_set()

            rec_stopping = (
                await client.get(f"/api/game-accounts/player_records?ids={aid}")
            ).json()["data"]["results"][0]
            assert rec_stopping["isStarted"] is False
            assert rec_stopping["status"] == "stopping"
            assert rec_stopping["runtime"]["status"] == "stopping"
            assert rec_stopping["runtime"]["syncing"] is True

            # 放行后台 stop 任务 -> 收敛为 stopped
            gated_engine.stop_release.set()
            await app.state.lifecycle.drain()

            rec_stopped = (
                await client.get(f"/api/game-accounts/player_records?ids={aid}")
            ).json()["data"]["results"][0]
            assert rec_stopped["isStarted"] is False
            assert rec_stopped["runtime"]["status"] == "stopped"
            assert rec_stopped["runtime"]["syncing"] is False

            # 启动失败时后台任务收敛为 error 状态而不遗留未处理异常
            gated_engine.start_entered = asyncio.Event()
            gated_engine.start_release = asyncio.Event()
            gated_engine.fail_on_start = True
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            gated_engine.start_release.set()
            await app.state.lifecycle.drain()

            rec_err = (
                await client.get(f"/api/game-accounts/player_records?ids={aid}")
            ).json()["data"]["results"][0]
            assert rec_err["status"] == "error"
            assert rec_err["runtime"]["status"] == "error"
            assert rec_err["runtime"]["syncing"] is False


