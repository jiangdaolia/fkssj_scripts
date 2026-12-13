"""后端公开接缝测试（Ticket #27）：世界地图静态几何、S2 缺省降级与本地扩展几何按需加载。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from backend.app import create_app


@pytest.mark.asyncio
async def test_world_map_s1_returns_builtin_geometry_97_cities_and_6272_runs(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/game-config/world-map", params={"scenarioId": 1})

    assert resp.status_code == 200
    body = resp.json()
    assert body["code"] == 200
    assert body["success"] is True

    data = body["data"]
    assert data["id"] == 1
    assert data["scenarioId"] == 1
    assert data["name"] == "疯狂水世界"
    assert data["geometryAvailable"] is True
    assert data["source"] == "builtin"
    assert data["mapInfo"] == {
        "width": 240,
        "height": 640,
        "tileWidth": 100,
        "tileHeight": 75,
    }
    assert len(data["cities"]) == 97
    city_1 = next(c for c in data["cities"] if c["id"] == 1)
    assert city_1["name"] == "太阳岛"
    assert isinstance(city_1["neighbors"], list) and len(city_1["neighbors"]) >= 1
    assert city_1["position"] == {"x": 1250, "y": 1200}

    assert len(data["territoryRuns"]) == 6272
    assert sum(int(run[2]) for run in data["territoryRuns"]) == 240 * 640

    assert len(data["layers"]) == 11
    layer_keys = [layer["key"] for layer in data["layers"]]
    assert "territory" in layer_keys
    assert "marches" in layer_keys
    assert "names" in layer_keys

    scenarios = {s["id"]: s for s in data["availableScenarios"]}
    assert scenarios[1]["geometryAvailable"] is True
    assert scenarios[1]["cityCount"] == 97
    assert scenarios[2]["geometryAvailable"] is False
    assert scenarios[2]["cityCount"] == 281


@pytest.mark.asyncio
async def test_world_map_s2_degrades_gracefully_with_281_cities_when_geometry_missing(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/game-config/world-map", params={"scenarioId": 2})

    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["id"] == 2
    assert data["scenarioId"] == 2
    assert data["name"] == "黑潮侵袭"
    assert data["geometryAvailable"] is False
    assert data["source"] == "catalog_fallback"
    assert data["fallbackReason"]
    assert data["territoryRuns"] == []
    assert data["mapInfo"]["width"] == 408
    assert data["mapInfo"]["height"] == 1088
    assert len(data["cities"]) == 281

    city_1 = next(c for c in data["cities"] if c["id"] == 1)
    assert city_1["name"] == "净水城A0"
    assert isinstance(city_1["neighbors"], list) and len(city_1["neighbors"]) >= 1
    assert len(data["layers"]) == 11


@pytest.mark.asyncio
async def test_world_map_s2_hot_loads_local_extension_geometry_and_recovers_if_corrupted(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    world_maps_dir = tmp_path / "data" / "world-maps"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. 初始无本地扩展文件：降级
            r0 = await client.get("/api/game-config/world-map", params={"scenarioId": 2})
            assert r0.status_code == 200
            assert r0.json()["data"]["geometryAvailable"] is False

            # 2. 写入标准命名 scenario-2.json（免重启热加载）
            world_maps_dir.mkdir(parents=True, exist_ok=True)
            ext_file = world_maps_dir / "scenario-2.json"
            ext_payload = {
                "code": 200,
                "data": {
                    "id": 2,
                    "name": "黑潮侵袭（本地扩展）",
                    "mapInfo": {"width": 10, "height": 10, "tileWidth": 100, "tileHeight": 75},
                    "territoryRuns": [
                        [1, 0, 50],
                        [2, 50, 50],
                    ],
                },
            }
            ext_file.write_text(json.dumps(ext_payload, ensure_ascii=False), encoding="utf-8")

            r1 = await client.get("/api/game-config/world-map", params={"scenarioId": 2})
            assert r1.status_code == 200
            d1 = r1.json()["data"]
            assert d1["geometryAvailable"] is True
            assert d1["source"] == "local_extension"
            assert d1["name"] == "黑潮侵袭（本地扩展）"
            assert d1["mapInfo"]["width"] == 10
            assert d1["territoryRuns"] == [[1, 0, 50], [2, 50, 50]]
            # 未提供 cities 时自动从内置 281 城目录补齐
            assert len(d1["cities"]) == 281

            # 3. 兼容命名 world-map-scenario-3.json（全新自定义赛季）
            ext3_file = world_maps_dir / "world-map-scenario-3.json"
            ext3_payload = {
                "id": 3,
                "name": "极地风暴",
                "mapInfo": {"width": 20, "height": 20, "tileWidth": 100, "tileHeight": 75},
                "cities": [
                    {
                        "id": 1,
                        "name": "冰原港",
                        "level": 3,
                        "position": {"x": 500, "y": 500},
                        "neighbors": [],
                    }
                ],
                "territoryRuns": [[1, 0, 400]],
            }
            ext3_file.write_text(json.dumps(ext3_payload, ensure_ascii=False), encoding="utf-8")

            r3 = await client.get("/api/game-config/world-map", params={"scenarioId": 3})
            assert r3.status_code == 200
            d3 = r3.json()["data"]
            assert d3["geometryAvailable"] is True
            assert d3["source"] == "local_extension"
            assert d3["name"] == "极地风暴"
            assert len(d3["cities"]) == 1

            # 4. 损坏外部扩展文件时安全降级回目录视图而非 500
            ext_file.write_text("{invalid json", encoding="utf-8")
            r_broken = await client.get("/api/game-config/world-map", params={"scenarioId": 2})
            assert r_broken.status_code == 200
            d_broken = r_broken.json()["data"]
            assert d_broken["geometryAvailable"] is False
            assert d_broken["source"] == "catalog_fallback"
            assert len(d_broken["cities"]) == 281


@pytest.mark.asyncio
async def test_world_map_infers_scenario_from_account_and_returns_404_for_unknown(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            created = await client.post(
                "/api/game-accounts",
                json={"nickname": "S2测试舰长", "channel": "wechat", "serverName": "黑潮1区"},
            )
            assert created.status_code in (200, 201)
            acc_id = created.json()["data"]["id"]

            cfg_resp = await client.get(f"/api/game-accounts/{acc_id}/config")
            cfg = cfg_resp.json()["data"]["desiredConfig"]
            cfg["world"]["cityWar"]["mapScenarioId"] = 2
            save_resp = await client.put(
                f"/api/game-accounts/{acc_id}/config",
                json={"desiredConfig": cfg, "note": "切换 S2 赛季"},
            )
            assert save_resp.status_code == 200

            # 仅传 accountId 不传 scenarioId：自动推断为 S2
            inferred = await client.get("/api/game-config/world-map", params={"accountId": acc_id})
            assert inferred.status_code == 200
            inferred_data = inferred.json()["data"]
            assert inferred_data["scenarioId"] == 2
            assert inferred_data["geometryAvailable"] is False
            assert len(inferred_data["cities"]) == 281

            # 未知赛季且无本地扩展文件：404
            missing = await client.get("/api/game-config/world-map", params={"scenarioId": 999})
            assert missing.status_code == 404
