"""后端公开接缝测试（Ticket #26）：MockEngine 确定性虚拟时钟、托管休息、protocol:2 增量快照与游标 GC。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from backend.app import create_app
from backend.engine.mock_engine import MockEngine

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

EXPECTED_25_DEFAULT_CARD_MODULES: tuple[str, ...] = (
    "登录与连接",
    "资源",
    "世界",
    "聊天",
    "活动",
    "海商王",
    "联盟商船",
    "工厂",
    "农田",
    "居民需求",
    "联盟",
    "建筑",
    "贸易港口",
    "博物馆探宝",
    "闯关",
    "装备厂",
    "海兽",
    "英雄",
    "藏品",
    "试炼副本",
    "福利",
    "钻石统计",
    "竞技场",
    "积分赛",
    "远征副本",
)

EXPECTED_9_WORLD_SECTIONS: tuple[str, ...] = (
    "fleet",
    "reports",
    "cargo",
    "chipMine",
    "boss",
    "pirate",
    "radar",
    "resField",
    "cityWar",
)


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


async def _run_deterministic_scenario_in_isolated_app(db_path: Path, seed: int) -> dict[str, Any]:
    t0 = _ts_ms(2026, 12, 13, 10, 0, 0)
    t1 = _ts_ms(2026, 12, 13, 10, 0, 15)
    t2 = _ts_ms(2026, 12, 13, 10, 0, 30)
    clock_now = [t0]

    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        mock_seed=seed,
        enable_mock_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        mock_engine = app.state.engines["mock"]
        assert isinstance(mock_engine, MockEngine)
        store = app.state.store

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "确定性基准号",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid = created["id"]

            # 开启海商王与联盟商船开关，登记普通兑换码与 EXPIRED_ 熔断码
            cfg = store.get_account_config(aid)
            assert cfg is not None
            cfg["desiredConfig"]["world"]["trade"]["enabled"] = True
            cfg["desiredConfig"]["guild"]["merchant"]["enabled"] = True
            cfg["desiredConfig"]["activity"]["ultraTrial"]["enabled"] = True
            store.save_account_desired_config(aid, cfg["desiredConfig"], note="开启海商王与商船")

            await client.post(
                "/api/console/redeem-codes",
                json={"codes": ["WATER888", "EXPIRED_OLD2025"], "note": "确定性测试礼包"},
            )

            # 启动并分两步手工拨钟推进虚拟时钟（零 sleep 毫秒级执行）
            await client.post(f"/api/game-accounts/{aid}/start", json={})

            clock_now[0] = t1
            await mock_engine.advance_to(t1)

            clock_now[0] = t2
            await mock_engine.advance_to(t2)

            evt_state = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            evt_history = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=100")
            ).json()["data"]
            redeem_pool = (await client.get("/api/console/redeem-codes")).json()["data"]

            return {
                "state": evt_state,
                "history": evt_history,
                "redeem": redeem_pool,
            }


@pytest.mark.asyncio
async def test_mock_engine_advance_to_is_deterministic_across_instances_and_projects_all_25_modules_9_world_sections_4_chat_channels_and_redeem_codes(
    tmp_path: Path,
) -> None:
    run_a = await _run_deterministic_scenario_in_isolated_app(
        tmp_path / "inst_a" / "console.db", seed=20261213
    )
    run_b = await _run_deterministic_scenario_in_isolated_app(
        tmp_path / "inst_b" / "console.db", seed=20261213
    )

    # 1. 跨独立实例 (seed, target_timestamp) 100% 幂等确定性
    assert run_a["state"] == run_b["state"]
    assert run_a["history"] == run_b["history"]

    state = run_a["state"]
    assert state["protocol"] == 2
    assert state["online"] is True
    assert state["runStatus"] == "running"

    # 2. 全部 25 类默认模块卡片 100% 驱动且含运行状态总投影
    modules = state["modules"]
    for card_name in EXPECTED_25_DEFAULT_CARD_MODULES:
        assert card_name in modules, f"缺少默认模块卡片投影: {card_name}"

    projection = modules["运行状态"]["layout"]["projection"]
    assert projection["activities"]["seaKing"]["status"] == "open"
    assert projection["guildShipOpen"] is True
    assert "海商王" in projection["cardPolicy"]["standaloneModules"]
    assert "联盟商船" in projection["cardPolicy"]["standaloneModules"]
    assert isinstance(projection["activities"]["ultraTrial"]["raidId"], int)
    assert projection["activities"]["ultraTrial"]["raidId"] > 0

    # 3. roleEntities 完整投射英雄、海兽、6套预设与当前队伍（对接 #24 子编辑器）
    role_entities = state["roleEntities"]
    assert role_entities is not None
    assert len(role_entities["presets"]) == 6
    assert len(role_entities["heroes"]) >= 5
    assert len(role_entities["pets"]) >= 1
    assert len(role_entities["currentTeams"]) >= 1

    # 4. 世界卡片完整覆盖 9 个世界子面板与 map 点位图层（对接 #27 SVG 世界地图画布）
    world = projection["world"]
    assert world["schemaVersion"] == 1
    assert world["resources"]["known"] is True
    assert world["resources"]["data"]["seed"] > 0
    for sec_key in EXPECTED_9_WORLD_SECTIONS:
        assert sec_key in world, f"世界投影缺少子面板: {sec_key}"
        assert world[sec_key]["known"] is True
        assert isinstance(world[sec_key]["data"], dict) and len(world[sec_key]["data"]) > 0
    assert world["map"]["visible"] is True
    assert world["map"]["scenarioId"] == 1
    assert len(world["map"]["cities"]) > 0
    assert len(world["map"]["fleets"]) > 0

    # 5. 聊天模块覆盖世界/系统/私聊/联盟 4 频道消息与独立 chatCursor
    chat = modules["聊天"]["layout"]["chat"]
    assert isinstance(chat["cursor"], str) and chat["cursor"].startswith("chat:")
    channels_present = {m["channel"] for m in chat["messages"]}
    assert channels_present == {"world", "system", "private", "guild"}
    assert len(chat["peers"]) >= 1

    # 6. 自动消费全局游戏兑换码：WATER888 成功投射至福利卡片，EXPIRED_OLD2025 触发全局过期熔断
    by_code = {item["code"]: item for item in run_a["redeem"]["items"]}
    assert by_code["WATER888"]["globalStatus"] == "active"
    assert by_code["WATER888"]["summary"]["redeemed"] == 1
    assert by_code["EXPIRED_OLD2025"]["globalStatus"] == "expired"
    assert by_code["EXPIRED_OLD2025"]["summary"]["skipped_expired"] == 1

    welfare_rows = modules["福利"]["layout"]["tables"][0]["rows"]
    assert any(r["code"] == "WATER888" for r in welfare_rows)


@pytest.mark.asyncio
async def test_cross_midnight_hosting_window_transitions_resting_freezes_evolution_hot_reloads_and_background_loop_advances(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hosting" / "console.db"
    # 2026-12-13 21:50:00 (Asia/Shanghai)，处于跨午夜窗口 22:00-02:00 之外
    clock_now = [_ts_ms(2026, 12, 13, 21, 50, 0)]

    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        mock_seed=8801,
        enable_mock_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        mock_engine = app.state.engines["mock"]
        assert isinstance(mock_engine, MockEngine)
        store = app.state.store

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "跨午夜作息舰长",
                        "channel": "微信小游戏",
                        "serverName": "105服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid = role["id"]

            cfg = store.get_account_config(aid)
            assert cfg is not None
            cfg["desiredConfig"]["basic"]["hostingTime"] = "22:00-02:00"
            cfg["desiredConfig"]["world"]["trade"]["enabled"] = True
            cfg["desiredConfig"]["guild"]["merchant"]["enabled"] = True
            store.save_account_desired_config(aid, cfg["desiredConfig"], note="跨午夜作息")

            await client.post(
                "/api/console/redeem-codes",
                json={"codes": ["NIGHTGIFT2026"], "note": "夜间礼包"},
            )

            # 1. 21:50 启动：窗外 -> online=True, runStatus='resting'，且暂停核销兑换码
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            st_rest_0 = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert st_rest_0["online"] is True
            assert st_rest_0["runStatus"] == "resting"
            rev_at_rest = st_rest_0["revision"]

            # 21:55 拨钟：仍在窗外 -> 业务快照完全冻结（revision 不增加），礼包仍未核销
            clock_now[0] = _ts_ms(2026, 12, 13, 21, 55, 0)
            await mock_engine.advance_to(clock_now[0])
            st_rest_1 = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert st_rest_1["online"] is True
            assert st_rest_1["runStatus"] == "resting"
            assert st_rest_1["revision"] == rev_at_rest

            pool_during_rest = (await client.get("/api/console/redeem-codes")).json()["data"]
            assert pool_during_rest["items"][0]["summary"]["pending"] == 1
            assert pool_during_rest["items"][0]["summary"]["redeemed"] == 0

            # 2. 22:05 拨钟跨入 22:00-02:00 活跃窗：自动恢复 running、演进业务并消费兑换码
            clock_now[0] = _ts_ms(2026, 12, 13, 22, 5, 0)
            await mock_engine.advance_to(clock_now[0])
            st_run = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert st_run["online"] is True
            assert st_run["runStatus"] == "running"
            assert st_run["revision"] > rev_at_rest

            pool_after_wake = (await client.get("/api/console/redeem-codes")).json()["data"]
            assert pool_after_wake["items"][0]["summary"]["redeemed"] == 1

            # 3. 跨午夜至次日 01:50 仍保持 running，拨钟至 02:05 自动切入托管休息
            clock_now[0] = _ts_ms(2026, 12, 14, 1, 50, 0)
            await mock_engine.advance_to(clock_now[0])
            st_midnight = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert st_midnight["runStatus"] == "running"

            clock_now[0] = _ts_ms(2026, 12, 14, 2, 5, 0)
            await mock_engine.advance_to(clock_now[0])
            st_after_2am = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert st_after_2am["online"] is True
            assert st_after_2am["runStatus"] == "resting"

            hist = (await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")).json()["data"]
            titles = [e["title"] for e in hist["events"]]
            assert any("切入托管休息" in t for t in titles)
            assert any("恢复运行" in t for t in titles)

            # 4. 热更新期望配置：改为全天托管并关闭海商王/联盟商船开关 -> 即时恢复运行且更新独立卡片激活态
            cfg["desiredConfig"]["basic"]["hostingTime"] = ""
            cfg["desiredConfig"]["world"]["trade"]["enabled"] = False
            cfg["desiredConfig"]["guild"]["merchant"]["enabled"] = False
            saved_cfg = store.save_account_desired_config(aid, cfg["desiredConfig"], note="热改配全天")
            assert saved_cfg is not None
            await mock_engine.on_config_updated(
                aid, saved_cfg["desiredConfig"], int(saved_cfg["configRevision"])
            )

            st_hot = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert st_hot["runStatus"] == "running"
            proj_hot = st_hot["modules"]["运行状态"]["layout"]["projection"]
            assert proj_hot["activities"]["seaKing"]["status"] == "closed"
            assert proj_hot["guildShipOpen"] is False
            assert proj_hot["cardPolicy"]["standaloneModules"] == []

            # 5. 停止托管 -> online=False 冻结保留最后已知快照
            await client.post(f"/api/game-accounts/{aid}/stop", json={})
            st_stopped = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert st_stopped["online"] is False
            assert st_stopped["runStatus"] == "stopped"
            for card_name in EXPECTED_25_DEFAULT_CARD_MODULES:
                assert card_name in st_stopped["modules"]

    # 6. 验证开启后台协程模式可在运行态自动推进虚拟时钟，且 lifespan 退出时安全回收任务
    bg_clock = [_ts_ms(2026, 12, 14, 10, 0, 0)]

    def _ticking_clock() -> int:
        bg_clock[0] += 5_000
        return bg_clock[0]

    app_bg = create_app(
        db_path=tmp_path / "bg_loop" / "console.db",
        clock=_ticking_clock,
        mock_seed=9901,
        enable_mock_background_loop=True,
        mock_tick_interval_seconds=0.05,
    )
    async with app_bg.router.lifespan_context(app_bg):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_bg), base_url="http://testserver"
        ) as client:
            r_bg = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "后台协程角色", "channel": "微信小游戏"},
                )
            ).json()["data"]
            await client.post(f"/api/game-accounts/{r_bg['id']}/start", json={})
            rev0 = (
                await client.get(f"/api/game-accounts/evt-state?id={r_bg['id']}")
            ).json()["data"]["revision"]
            import asyncio

            await asyncio.sleep(0.16)
            rev1 = (
                await client.get(f"/api/game-accounts/evt-state?id={r_bg['id']}")
            ).json()["data"]["revision"]
            assert rev1 > rev0


@pytest.mark.asyncio
async def test_protocol2_chat_cursor_lightweight_delta_bidirectional_history_and_72h_or_10000_gc_410_gone(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "proto2" / "console.db"
    # 选择偶数槽起点：10:00:00 (ts % 10000 == 0 -> slot 为偶数，+5s 后 slot 为奇数触发纯聊天增量)
    t0 = _ts_ms(2026, 12, 13, 10, 0, 0)
    clock_now = [t0]

    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        mock_seed=20260026,
        enable_mock_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        mock_engine = app.state.engines["mock"]
        assert isinstance(mock_engine, MockEngine)
        sink = app.state.sink

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "协议二号", "channel": "微信小游戏", "serverName": "201服"},
                )
            ).json()["data"]
            aid = role["id"]
            await client.post(f"/api/game-accounts/{aid}/start", json={})

            # 1. 首次拉取全量快照
            s_full = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            rev0 = s_full["revision"]
            chat0 = s_full["modules"]["聊天"]["layout"]["chat"]
            cursor0 = chat0["cursor"]
            assert chat0["reset"] is True
            assert len(chat0["messages"]) == 4

            # 2. 同 revision + 同 chatCursor -> unchanged=True 且 modules={}
            s_same = (
                await client.get(
                    f"/api/game-accounts/evt-state?id={aid}&stateVersion={rev0}&chatCursor={cursor0}"
                )
            ).json()["data"]
            assert s_same["unchanged"] is True
            assert s_same["modules"] == {}

            # 3. 推进 +5s 到奇数槽 -> 仅聊天变化：revision 不变，返回轻量聊天增量 upsert 载荷
            clock_now[0] = t0 + 5_000
            await mock_engine.advance_to(clock_now[0])
            s_chat_only = (
                await client.get(
                    f"/api/game-accounts/evt-state?id={aid}&stateVersion={rev0}&chatCursor={cursor0}"
                )
            ).json()["data"]
            assert s_chat_only["unchanged"] is False
            assert s_chat_only["revision"] == rev0
            assert list(s_chat_only["modules"].keys()) == ["聊天"]
            chat_delta = s_chat_only["modules"]["聊天"]["layout"]["chat"]
            assert chat_delta["reset"] is False
            assert chat_delta["unchanged"] is False
            assert len(chat_delta["upsert"]) == 1
            assert len(chat_delta["order"]) == 5
            cursor1 = chat_delta["cursor"]
            assert cursor1 != cursor0

            # 用新 chatCursor1 再次请求 -> 回到 unchanged=True
            s_same_after_chat = (
                await client.get(
                    f"/api/game-accounts/evt-state?id={aid}&stateVersion={rev0}&chatCursor={cursor1}"
                )
            ).json()["data"]
            assert s_same_after_chat["unchanged"] is True
            assert s_same_after_chat["modules"] == {}

            # 4. 连续推进产生多条不同模块事件，测试 evt-history 双向分页与按模块过滤
            hist_init = (await client.get(f"/api/game-accounts/evt-history?id={aid}")).json()["data"]
            live_cur_0 = hist_init["liveCursor"]
            assert live_cur_0 is not None

            for step in range(2, 15):
                clock_now[0] = t0 + step * 5_000
                await mock_engine.advance_to(clock_now[0])

            # direction=newer 增量拉取新到达的事件
            newer_page = (
                await client.get(
                    f"/api/game-accounts/evt-history?id={aid}&direction=newer&cursor={live_cur_0}"
                )
            ).json()["data"]
            assert len(newer_page["events"]) >= 5

            # direction=older 小页回翻
            older_p1 = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&direction=older&limit=3")
            ).json()["data"]
            assert len(older_p1["events"]) == 3
            assert older_p1["hasMore"] is True
            older_p2 = (
                await client.get(
                    f"/api/game-accounts/evt-history?id={aid}&direction=older&limit=3&cursor={older_p1['nextCursor']}"
                )
            ).json()["data"]
            assert len(older_p2["events"]) == 3
            assert {e["id"] for e in older_p1["events"]}.isdisjoint(
                {e["id"] for e in older_p2["events"]}
            )

            # 按模块过滤
            target_mod = older_p1["modules"][0]["module"]
            mod_filtered = (
                await client.get(
                    f"/api/game-accounts/evt-history?id={aid}&module={target_mod}&limit=50"
                )
            ).json()["data"]
            assert len(mod_filtered["events"]) > 0
            assert all(e["module"] == target_mod for e in mod_filtered["events"])

            # 5. 72 小时惰性 GC 与过期游标 410 Gone
            old_72h_cursor = older_p2["nextCursor"]
            assert old_72h_cursor is not None
            clock_now[0] = clock_now[0] + (73 * 3600 * 1000)
            # 读取触发惰性 72h 清理，持 73h 前的旧游标访问必须返回 410 Gone
            resp_72h_gone = await client.get(
                f"/api/game-accounts/evt-history?id={aid}&cursor={old_72h_cursor}"
            )
            assert resp_72h_gone.status_code == 410

            # 6. 单角色 10,000 条上限 GC 与被挤出游标 410 Gone
            active_epoch = s_full["epoch"]
            base_ts = clock_now[0]
            batch_events = [
                {
                    "epoch": active_epoch,
                    "ts": base_ts + idx,
                    "module": "工厂",
                    "status": "success",
                    "title": f"批量压力事件 #{idx}",
                    "desc": "验证 10000 条滚动上限裁剪",
                    "payload": {"kv": [], "gains": [], "meta": {}},
                }
                for idx in range(1, 10_051)
            ]
            inserted_seqs = await sink.append_events_batch(aid, batch_events)
            assert len(inserted_seqs) == 10_050

            evicted_seq = inserted_seqs[10]
            evicted_ts = base_ts + 11
            evicted_cursor = f"v2:{active_epoch}:{evicted_ts}:{evicted_seq}"

            kept_seq = inserted_seqs[-5]
            kept_ts = base_ts + 10_046
            kept_cursor = f"v2:{active_epoch}:{kept_ts}:{kept_seq}"

            resp_evicted = await client.get(
                f"/api/game-accounts/evt-history?id={aid}&cursor={evicted_cursor}"
            )
            assert resp_evicted.status_code == 410

            resp_kept = await client.get(
                f"/api/game-accounts/evt-history?id={aid}&cursor={kept_cursor}&limit=5"
            )
            assert resp_kept.status_code == 200

            health = (await client.get("/api/health")).json()["data"]
            assert health["database"]["counts"]["events"] == 10_000


@pytest.mark.asyncio
async def test_real_engine_zero_mock_pollution_on_rebind_capabilities_and_card_prefs_persistence(
    tmp_path: Path,
) -> None:
    class PartialRealVisionEngine:
        def get_capabilities(self) -> dict[str, str]:
            return {
                "island.basic": "connected",
                "island.gather": "connected",
                "island.factory": "connected",
                "island.farm": "connected",
                "welfare.free": "connected",
            }

        async def start(
            self, account_id: int, desired_config: dict[str, Any], config_revision: int
        ) -> None:
            return None

        async def stop(self, account_id: int) -> None:
            return None

        async def on_config_updated(
            self, account_id: int, desired_config: dict[str, Any], config_revision: int
        ) -> None:
            return None

        async def on_redeem_codes_updated(self) -> None:
            return None

    db_path = tmp_path / "zero_pollution" / "console.db"
    clock_now = [_ts_ms(2026, 12, 13, 16, 0, 0)]
    app = create_app(
        db_path=db_path,
        engines={"wechat_vision": PartialRealVisionEngine()},
        clock=lambda: clock_now[0],
        enable_mock_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. 先创建并运行模拟角色，产生完整 25 类模拟快照
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "跨引擎隔离号", "channel": "微信小游戏", "serverName": "301服"},
                )
            ).json()["data"]
            aid = role["id"]
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            mock_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            mock_epoch = mock_state["epoch"]
            assert len(mock_state["modules"]) >= 25
            assert all(v == "mock" for v in mock_state["capabilities"].values())

            # 2. 停止并切换引擎类型为真实视觉引擎 wechat_vision -> 必须分配新 epoch 且彻底清空全部 Mock 假数据
            await client.post(f"/api/game-accounts/{aid}/stop", json={})
            clock_now[0] += 5_000
            await client.patch(
                f"/api/game-accounts/{aid}",
                json={
                    "engineBinding": {
                        "engineType": "wechat_vision",
                        "windowTitle": "WeChat.app · 真实窗口",
                    }
                },
            )

            real_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert real_state["epoch"] != mock_epoch
            assert real_state["engineType"] == "wechat_vision"
            assert real_state["modules"] == {}
            assert real_state["roleEntities"] is None

            caps_resp = (
                await client.get(f"/api/game-accounts/{aid}/capabilities")
            ).json()["data"]
            caps = caps_resp["capabilities"]
            assert len(caps) == 25
            assert caps["登录与连接"] == "connected"
            assert caps["资源"] == "connected"
            assert caps["工厂"] == "connected"
            assert caps["农田"] == "connected"
            assert caps["福利"] == "connected"
            assert caps["世界"] == "unimplemented"
            assert caps["聊天"] == "unimplemented"
            assert caps["英雄"] == "unimplemented"
            assert caps["海商王"] == "unimplemented"

            # 3. 保存卡片拖拽排序与显隐偏好（含排除旧名与重复项清洗，且确保 25 类全量保留）
            put_prefs = (
                await client.put(
                    f"/api/game-accounts/{aid}/card-prefs",
                    json={
                        "version": 1,
                        "order": ["工厂", "农田", "全部", "硅矿", "工厂", "  ", "世界"],
                        "hidden": ["钻石统计", "竞技场", "全部", "不存在卡片"],
                    },
                )
            ).json()["data"]
            assert put_prefs["order"][:3] == ["工厂", "农田", "世界"]
            assert len(put_prefs["order"]) == 25
            assert set(put_prefs["order"]) == set(EXPECTED_25_DEFAULT_CARD_MODULES)
            assert put_prefs["hidden"] == ["钻石统计", "竞技场"]

            get_prefs = (
                await client.get(f"/api/game-accounts/{aid}/card-prefs")
            ).json()["data"]
            assert get_prefs == put_prefs


async def _run_segmented_advance_scenario(
    db_path: Path, *, seed: int, t0: int, step_targets: list[int]
) -> dict[str, Any]:
    clock_now = [t0]
    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        mock_seed=seed,
        enable_mock_background_loop=False,
    )
    async with app.router.lifespan_context(app):
        mock_engine = app.state.engines["mock"]
        assert isinstance(mock_engine, MockEngine)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "分段步进幂等号",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid = created["id"]
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            await app.state.lifecycle.drain()

            for target in step_targets:
                clock_now[0] = target
                await mock_engine.advance_to(target)

            state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            history = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=200")
            ).json()["data"]
            return {"state": state, "history": history}


@pytest.mark.asyncio
async def test_mock_engine_advance_to_is_chunk_invariant_across_10m_vs_two_5m_and_uneven_substeps(
    tmp_path: Path,
) -> None:
    """回归测试：同一会话一次推进 10 分钟与分两次各推进 5 分钟（及非对齐子步进）产出一模一样的快照、聊天游标与事件历史，且舰队行军 progress 与起止时间戳公式严格自洽。"""
    t0 = _ts_ms(2026, 12, 13, 10, 0, 0)
    t_end = t0 + 600_000  # +10 分钟

    one_shot = await _run_segmented_advance_scenario(
        tmp_path / "one_10m" / "console.db",
        seed=20268899,
        t0=t0,
        step_targets=[t_end],
    )
    two_halves = await _run_segmented_advance_scenario(
        tmp_path / "two_5m" / "console.db",
        seed=20268899,
        t0=t0,
        step_targets=[t0 + 300_000, t_end],
    )
    uneven_substeps = await _run_segmented_advance_scenario(
        tmp_path / "uneven" / "console.db",
        seed=20268899,
        t0=t0,
        step_targets=[t0 + 7_300, t0 + 185_000, t0 + 412_900, t_end],
    )

    assert one_shot["state"] == two_halves["state"]
    assert one_shot["state"] == uneven_substeps["state"]
    assert one_shot["history"] == two_halves["history"]
    assert one_shot["history"] == uneven_substeps["history"]

    # 校验世界舰队 route.progress 与 (serverTime - startAt) / (endAt - startAt) 严格一致，零切换跳变
    world_proj = one_shot["state"]["modules"]["运行状态"]["layout"]["projection"]["world"]
    server_sec = world_proj["serverTime"]
    marching_fleet = next(f for f in world_proj["map"]["fleets"] if f["route"] is not None)
    route = marching_fleet["route"]
    expected_progress = (server_sec - route["startAt"]) / (route["endAt"] - route["startAt"])
    assert route["progress"] == pytest.approx(expected_progress, abs=1e-9)
    assert route["remainingSeconds"] == route["endAt"] - server_sec


@pytest.mark.asyncio
async def test_evt_history_enforces_24h_display_window_while_retaining_72h_storage_gc(
    tmp_path: Path,
) -> None:
    """回归测试：evt-history 抽屉查询（首屏、游标分页与模块计数）严格过滤近 24 小时展示窗口，同时保留状态仓 72h 存储与 GC 边界。"""
    t_now = _ts_ms(2026, 12, 16, 12, 0, 0)
    clock_now = [t_now]
    app = create_app(
        db_path=tmp_path / "window_24h" / "console.db",
        clock=lambda: clock_now[0],
        enable_mock_background_loop=False,
    )
    async with app.router.lifespan_context(app):
        sink = app.state.sink
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "24h窗口测试号", "channel": "微信小游戏"},
                )
            ).json()["data"]
            aid = role["id"]
            ep = "win24-ep-1"
            await sink.activate_epoch(aid, ep)

            # 分别写入 80h 前（应被 72h GC 物理删除）、48h 前（保留在库中但超出 24h 展示窗）、23h 前与 1h 前事件
            ts_80h = t_now - 80 * 3600 * 1000
            ts_48h = t_now - 48 * 3600 * 1000
            ts_23h = t_now - 23 * 3600 * 1000
            ts_1h = t_now - 1 * 3600 * 1000

            seqs = await sink.append_events_batch(
                aid,
                [
                    {"epoch": ep, "ts": ts_80h, "module": "工厂", "status": "info", "title": "80小时前超期事件"},
                    {"epoch": ep, "ts": ts_48h, "module": "农田", "status": "info", "title": "48小时前存储保留事件"},
                    {"epoch": ep, "ts": ts_23h, "module": "工厂", "status": "success", "title": "23小时前窗口内事件"},
                    {"epoch": ep, "ts": ts_1h, "module": "贸易港口", "status": "success", "title": "1小时前最新事件"},
                ],
            )
            assert len(seqs) == 4
            seq_48h = seqs[1]

            hist = (await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")).json()["data"]
            titles = [e["title"] for e in hist["events"]]
            assert titles == ["1小时前最新事件", "23小时前窗口内事件"]
            assert hist["availableFrom"] == ts_23h
            assert hist["retainedFrom"] == ts_48h
            mod_counts = {m["module"]: m["count"] for m in hist["modules"]}
            assert mod_counts == {"工厂": 1, "贸易港口": 1}
            assert "农田" not in mod_counts

            # 游标回翻第一页（limit=1）到第二页后，hasMore 必须为 False（绝不翻出 48h 前的事件）
            p1 = (await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=1")).json()["data"]
            assert [e["title"] for e in p1["events"]] == ["1小时前最新事件"]
            assert p1["hasMore"] is True
            p2 = (
                await client.get(
                    f"/api/game-accounts/evt-history?id={aid}&limit=1&cursor={p1['nextCursor']}"
                )
            ).json()["data"]
            assert [e["title"] for e in p2["events"]] == ["23小时前窗口内事件"]
            assert p2["hasMore"] is False

            # 持超出 24h 窗口的 48h 游标请求返回 410 Gone
            cursor_48h = f"v2:{ep}:{ts_48h}:{seq_48h}"
            gone_48h = await client.get(
                f"/api/game-accounts/evt-history?id={aid}&cursor={cursor_48h}"
            )
            assert gone_48h.status_code == 410

            # 状态仓底层仍保留 72h 内的 3 条记录（48h、23h、1h），80h 记录已被 GC 清理
            health = (await client.get("/api/health")).json()["data"]
            assert health["database"]["counts"]["events"] == 3


