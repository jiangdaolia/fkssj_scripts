"""后端公开接缝测试（Slice 2~4）：本地角色档案 CRUD、排序、外置引擎绑定与事务级联删除。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import httpx
import pytest

from backend.app import create_app

EXPECTED_12_CONFIG_NAMESPACES = {
    "basic",
    "island",
    "gather",
    "hero",
    "antique",
    "battle",
    "world",
    "guild",
    "activity",
    "welfare",
    "shop",
    "proxy",
}

EXPECTED_DEFAULT_DEMAND_PRIORITY = [
    "trade",
    "museum",
    "guildShip",
    "heroRaid",
    "guild",
    "resident",
    "weekOrder",
    "building",
    "refugee",
    "petAdvance",
    "petFeed",
    "factory",
]


@pytest.mark.asyncio
async def test_create_role_initializes_673_default_config_isolates_engine_binding_and_persists_across_restart(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app1 = create_app(db_path=db_path)

    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://testserver"
        ) as client:
            empty_resp = await client.get("/api/game-accounts/list")
            assert empty_resp.status_code == 200
            assert empty_resp.json() == {"code": 200, "success": True, "data": []}

            create_mock = await client.post(
                "/api/game-accounts",
                json={
                    "nickname": "深海开拓者_一号",
                    "channel": "微信小游戏",
                    "serverName": "110服",
                    "accountCode": "profile_alpha",
                    "engineBinding": {"engineType": "mock"},
                },
            )
            assert create_mock.status_code == 201
            role1 = create_mock.json()["data"]
            assert role1["nickname"] == "深海开拓者_一号"
            assert role1["channel"] == "微信小游戏"
            assert role1["serverName"] == "110服"
            assert role1["accountCode"] == "profile_alpha"
            assert role1["isStarted"] is False
            assert role1["configRevision"] == 1
            assert role1["engineBinding"] == {"engineType": "mock"}

            create_real = await client.post(
                "/api/game-accounts",
                json={
                    "nickname": "黑潮先锋_二号",
                    "channel": "微信小游戏",
                    "serverName": "112服",
                    "engineBinding": {
                        "engineType": "wechat_vision",
                        "windowTitle": "WeChat.app · 疯狂水世界",
                        "note": "副屏左上窗口",
                    },
                },
            )
            assert create_real.status_code == 201
            role2 = create_real.json()["data"]
            assert role2["configRevision"] == 1
            assert role2["engineBinding"] == {
                "engineType": "wechat_vision",
                "windowTitle": "WeChat.app · 疯狂水世界",
                "note": "副屏左上窗口",
            }

            cfg_resp = await client.get(f"/api/game-accounts/{role2['id']}/config")
            assert cfg_resp.status_code == 200
            cfg_payload = cfg_resp.json()["data"]
            assert cfg_payload["configRevision"] == 1
            desired = cfg_payload["desiredConfig"]
            assert set(desired.keys()) == EXPECTED_12_CONFIG_NAMESPACES
            assert "engine_binding" not in desired
            assert "engineBinding" not in desired
            assert desired["basic"]["hostingTime"] == ""
            assert desired["island"]["factory"]["demandPriority"] == EXPECTED_DEFAULT_DEMAND_PRIORITY
            assert desired["island"]["farm"]["demandPriority"] == EXPECTED_DEFAULT_DEMAND_PRIORITY
            assert desired["world"]["cityWar"]["mapScenarioId"] == 1
            assert desired["activity"]["ultraTrial"]["manual"]["maxAttempts"] == 20

            rev_resp = await client.get(f"/api/game-accounts/{role2['id']}/config/revisions")
            assert rev_resp.status_code == 200
            revisions = rev_resp.json()["data"]["revisions"]
            assert len(revisions) == 1
            assert revisions[0]["revision"] == 1

            invalid_engine = await client.post(
                "/api/game-accounts",
                json={
                    "nickname": "非法引擎角色",
                    "channel": "微信小游戏",
                    "serverName": "101服",
                    "engineBinding": {"engineType": "cloud_remote"},
                },
            )
            assert invalid_engine.status_code == 422

    # 模拟服务进程重启，重新基于同一 SQLite WAL 库构建应用实例
    app2 = create_app(db_path=db_path)
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://testserver"
        ) as client:
            list_resp = await client.get("/api/game-accounts/list")
            assert list_resp.status_code == 200
            items = list_resp.json()["data"]
            assert [item["nickname"] for item in items] == ["深海开拓者_一号", "黑潮先锋_二号"]
            assert items[0]["engineBinding"] == {"engineType": "mock"}
            assert items[1]["engineBinding"]["engineType"] == "wechat_vision"
            assert items[1]["engineBinding"]["windowTitle"] == "WeChat.app · 疯狂水世界"
            assert items[1]["configRevision"] == 1


@pytest.mark.asyncio
async def test_update_reorder_and_player_records_projection_persist_across_restart(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app1 = create_app(db_path=db_path)

    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://testserver"
        ) as client:
            ids: list[int] = []
            for idx, name in enumerate(["角色A", "角色B", "角色C"], start=1):
                res = await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": name,
                        "channel": "微信小游戏",
                        "serverName": f"{100 + idx}服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
                assert res.status_code == 201
                ids.append(res.json()["data"]["id"])

            # 编辑角色B：修改名称、渠道、区服、排序权重与引擎绑定，不影响期望配置与修订号
            patch_resp = await client.patch(
                f"/api/game-accounts/{ids[1]}",
                json={
                    "nickname": "角色B_已改名",
                    "channel": "抖音小游戏",
                    "serverName": "208服",
                    "accountCode": "douyin_208",
                    "engineBinding": {
                        "engineType": "wechat_vision",
                        "windowTitle": "抖音桌面版 · 疯狂水世界",
                    },
                },
            )
            assert patch_resp.status_code == 200
            patched = patch_resp.json()["data"]
            assert patched["nickname"] == "角色B_已改名"
            assert patched["channel"] == "抖音小游戏"
            assert patched["serverName"] == "208服"
            assert patched["accountCode"] == "douyin_208"
            assert patched["configRevision"] == 1
            assert patched["engineBinding"] == {
                "engineType": "wechat_vision",
                "windowTitle": "抖音桌面版 · 疯狂水世界",
            }

            missing_patch = await client.patch(
                "/api/game-accounts/9999",
                json={"nickname": "不存在"},
            )
            assert missing_patch.status_code == 404

            # 批量重排顺序为 [角色C, 角色A, 角色B_已改名]
            reorder_resp = await client.post(
                "/api/game-accounts/reorder",
                json={"orderedIds": [ids[2], ids[0], ids[1]]},
            )
            assert reorder_resp.status_code == 200
            reordered_list = reorder_resp.json()["data"]
            assert [r["id"] for r in reordered_list] == [ids[2], ids[0], ids[1]]
            assert [r["sortOrder"] for r in reordered_list] == [0, 10, 20]

            # player_records 同构投影查询（含去重与跳过不存在的 ID）
            rec_resp = await client.get(
                f"/api/game-accounts/player_records?ids={ids[1]},{ids[2]},{ids[1]},9999"
            )
            assert rec_resp.status_code == 200
            rec_body = rec_resp.json()
            assert rec_body["code"] == 200
            results = rec_body["data"]["results"]
            assert [item["id"] for item in results] == [ids[1], ids[2]]
            assert results[0]["isStarted"] is False
            assert results[0]["isOnline"] is False
            assert results[0]["runtime"]["status"] == "stopped"
            assert "roleCard" in results[0]["record"]
            assert results[0]["record"]["roleEntities"] is None

    # 重启服务后验证排序与编辑均持久化
    app2 = create_app(db_path=db_path)
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://testserver"
        ) as client:
            after_restart = (await client.get("/api/game-accounts/list")).json()["data"]
            assert [r["id"] for r in after_restart] == [ids[2], ids[0], ids[1]]
            assert after_restart[2]["nickname"] == "角色B_已改名"
            assert after_restart[2]["channel"] == "抖音小游戏"
            assert after_restart[2]["serverName"] == "208服"


class RecordingExecutionEngine:
    """实现公开 ExecutionEngine 协议的边界测试桩，记录启停调用顺序。"""

    def __init__(self) -> None:
        self.started_ids: list[int] = []
        self.stopped_ids: list[int] = []

    def get_capabilities(self) -> Mapping[str, str]:
        return {"island.basic": "mock"}

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        self.started_ids.append(account_id)

    async def stop(self, account_id: int) -> None:
        self.stopped_ids.append(account_id)

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        return None

    async def on_redeem_codes_updated(self) -> None:
        return None


@pytest.mark.asyncio
async def test_delete_running_account_stops_engine_and_atomically_cascades_all_child_tables(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    mock_engine = RecordingExecutionEngine()
    app = create_app(db_path=db_path, engines={"mock": mock_engine})

    async with app.router.lifespan_context(app):
        sink = app.state.sink
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            r1 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "运行中待删角色",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            r2 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "保留对照角色",
                        "channel": "微信小游戏",
                        "serverName": "102服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]

            id1, id2 = r1["id"], r2["id"]

            # 启动角色 1
            start_resp = await client.post(f"/api/game-accounts/{id1}/start", json={})
            assert start_resp.status_code == 200
            assert mock_engine.started_ids == [id1]

            # 通过公开 EngineSink 端口为两个角色写入运行快照、事件历史及全局兑换码分角色台账
            code_entry = await sink.register_redeem_code("VIP2026WATER", note="测试礼包")
            for aid in (id1, id2):
                await sink.push_snapshot(
                    aid,
                    epoch=f"ep-{aid}",
                    online=True,
                    run_status="running",
                    role_card={"level": 35, "powerText": "120万"},
                    modules={"资源": {"gold": 1000}},
                )
                await sink.append_event(
                    aid,
                    epoch=f"ep-{aid}",
                    ts=1_760_000_000_000,
                    module="工厂",
                    status="success",
                    title="收取建材厂完成",
                )
                await sink.report_redeem_result(
                    aid,
                    code_entry["id"],
                    status="redeemed",
                    message="兑换成功",
                )
                await sink.increment_guild_orders_completed(aid, delta=1)
                await sink.upsert_farm_plots(
                    aid,
                    {0: {"crop": "小麦", "plantedAt": 1_760_000_000_000}},
                )

            before_counts = (await client.get("/api/health")).json()["data"]["database"]["counts"]
            assert before_counts == {
                "accounts": 2,
                "configRevisions": 2,
                "runtimeSnapshots": 2,
                "events": 2,
                "redeemCodes": 1,
                "redeemLedgerEntries": 2,
                "realEngineDailyLedgers": 2,
                "realEngineRuntimeStates": 2,
            }

            # 删除运行中的角色 1：必须先同步调用引擎 stop，再单事务级联清理所有子表记录
            del_resp = await client.delete(f"/api/game-accounts/{id1}")
            assert del_resp.status_code == 200
            assert del_resp.json()["success"] is True
            assert mock_engine.stopped_ids == [id1]

            # 再次删除或查询已删角色应返回 404
            assert (await client.delete(f"/api/game-accounts/{id1}")).status_code == 404
            assert (await client.get(f"/api/game-accounts/{id1}/config")).status_code == 404

            remaining = (await client.get("/api/game-accounts/list")).json()["data"]
            assert [item["id"] for item in remaining] == [id2]

            after_counts = (await client.get("/api/health")).json()["data"]["database"]["counts"]
            assert after_counts == {
                "accounts": 1,
                "configRevisions": 1,
                "runtimeSnapshots": 1,
                "events": 1,
                "redeemCodes": 1,
                "redeemLedgerEntries": 1,
                "realEngineDailyLedgers": 1,
                "realEngineRuntimeStates": 1,
            }




@pytest.mark.asyncio
async def test_legacy_runtime_snapshot_migration_preserves_role_data(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "console.db"
    app = create_app(db_path=db_path, enable_mock_background_loop=False)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            account = (await client.post("/api/game-accounts", json={"nickname": "存量角色"})).json()["data"]
            aid = account["id"]
            await client.post(f"/api/game-accounts/{aid}/start")
            await app.state.lifecycle.drain()
            snapshot = app.state.store.get_runtime_snapshot(aid)
            assert snapshot["online"]

    with sqlite3.connect(db_path) as conn:
        conn.execute("ALTER TABLE runtime_snapshots DROP COLUMN runtime_metadata_json")

    from backend.store.database import StateStore

    for now_ms in (1_800_000_000_000, 1_800_000_001_000):
        store = StateStore(db_path, clock=lambda now_ms=now_ms: now_ms)
        migrated = store.get_runtime_snapshot(aid)
        assert migrated["epoch"] == snapshot["epoch"]
        assert migrated["roleCard"] == snapshot["roleCard"]
        assert migrated["modules"] == snapshot["modules"]
        assert migrated["serverNowMs"] == now_ms
        assert all(migrated[key] is None for key in (
            "startupReadyAtMs", "yieldReason", "yieldSource", "yieldForegroundApp",
        ))
