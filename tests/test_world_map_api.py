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


@pytest.mark.asyncio
async def test_world_map_reflects_catalog_city_name_hot_overrides_for_s1_s2_and_local_extension(
    tmp_path: Path,
) -> None:
    """候选词典热覆写城池名后，世界地图接口对 S1 内置几何、S2 目录降级与本地扩展几何均即时返回最新名称。"""
    db_path = tmp_path / "data" / "console.db"
    world_maps_dir = tmp_path / "data" / "world-maps"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. 热覆写 S1 城池 #1 与 S2 城池 #1 名称
            put_resp = await client.put(
                "/api/console/options-overrides",
                json={
                    "dynamicSubCatalogs": {
                        "cityWar": {
                            "maps": [
                                {"id": 1, "cities": [{"id": 1, "name": "炽阳新港"}]},
                                {"id": 2, "cities": [{"id": 1, "name": "黑潮枢纽A0"}]},
                            ]
                        }
                    }
                },
            )
            assert put_resp.status_code == 200

            # 2. S1 内置几何立即返回最新覆写名称（同时保留原有坐标与拓扑）
            r_s1 = await client.get("/api/game-config/world-map", params={"scenarioId": 1})
            assert r_s1.status_code == 200
            s1_city_1 = next(c for c in r_s1.json()["data"]["cities"] if c["id"] == 1)
            assert s1_city_1["name"] == "炽阳新港"
            assert s1_city_1["position"] == {"x": 1250, "y": 1200}

            # 3. S2 目录降级视图立即返回最新覆写名称
            r_s2 = await client.get("/api/game-config/world-map", params={"scenarioId": 2})
            assert r_s2.status_code == 200
            s2_city_1 = next(c for c in r_s2.json()["data"]["cities"] if c["id"] == 1)
            assert s2_city_1["name"] == "黑潮枢纽A0"

            # 4. S2 本地扩展几何自带旧城池名时，也叠加候选词典热覆写最新名称
            world_maps_dir.mkdir(parents=True, exist_ok=True)
            ext_file = world_maps_dir / "scenario-2.json"
            ext_file.write_text(
                json.dumps(
                    {
                        "id": 2,
                        "name": "黑潮扩展",
                        "mapInfo": {"width": 10, "height": 10, "tileWidth": 100, "tileHeight": 75},
                        "cities": [
                            {
                                "id": 1,
                                "name": "旧净水城A0",
                                "level": 3,
                                "position": {"x": 100, "y": 100},
                                "neighbors": [],
                            }
                        ],
                        "territoryRuns": [[1, 0, 100]],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            r_s2_ext = await client.get("/api/game-config/world-map", params={"scenarioId": 2})
            assert r_s2_ext.status_code == 200
            ext_city_1 = next(c for c in r_s2_ext.json()["data"]["cities"] if c["id"] == 1)
            assert ext_city_1["name"] == "黑潮枢纽A0"

            # 5. 二次 PATCH 热覆写免重启立即刷新
            patch_resp = await client.patch(
                "/api/console/options-overrides",
                json={
                    "dynamicSubCatalogs": {
                        "cityWar": {
                            "maps": [{"id": 1, "cities": [{"id": 1, "name": "灯塔圣岛"}]}]
                        }
                    }
                },
            )
            assert patch_resp.status_code == 200
            r_s1_next = await client.get("/api/game-config/world-map", params={"scenarioId": 1})
            assert r_s1_next.status_code == 200
            assert next(c for c in r_s1_next.json()["data"]["cities"] if c["id"] == 1)["name"] == "灯塔圣岛"


def test_world_map_service_loads_scenarios_independently_of_http_layer(tmp_path: Path) -> None:
    """抽离后的 WorldMapService 可独立于 FastAPI 提供赛季解析、热覆写合并与未知场景报错。"""
    from backend.catalog.provider import CatalogProvider
    from backend.catalog.world_map import WorldMapScenarioNotFoundError, WorldMapService
    from backend.schema.assets import load_static_asset_bundle

    assets = load_static_asset_bundle()
    catalog = CatalogProvider(assets.seed_catalog, overrides_path=tmp_path / "options-overrides.json")
    service = WorldMapService(assets=assets, catalog=catalog, world_maps_dir=tmp_path / "world-maps")

    catalog.save_overrides(
        {
            "dynamicSubCatalogs": {
                "cityWar": {"maps": [{"id": 1, "cities": [{"id": 1, "name": "服务层覆写岛"}]}]}
            }
        }
    )

    s1_payload = service.get_world_map(scenario_id=1)
    assert s1_payload["source"] == "builtin"
    assert next(c for c in s1_payload["cities"] if c["id"] == 1)["name"] == "服务层覆写岛"

    assert service.resolve_scenario_id(None, {"world": {"cityWar": {"mapScenarioId": 2}}}) == 2
    assert service.resolve_scenario_id(None, None) == 1

    with pytest.raises(WorldMapScenarioNotFoundError):
        service.get_world_map(scenario_id=999)


def test_all_http_routes_reuse_shared_dependency_accessors_without_raw_app_state_access() -> None:
    """全部 HTTP 路由统一复用 backend.routes.deps 共享依赖访问器，消除重复 _get_* 定义与裸 request.app.state 访问。"""
    import ast

    routes_dir = Path(__file__).resolve().parents[1] / "backend" / "routes"
    deps_file = routes_dir / "deps.py"
    assert deps_file.is_file(), "缺少跨路由共享依赖访问器 backend/routes/deps.py"

    forbidden_helper_names = {
        "_get_store",
        "_get_assets",
        "_get_catalog",
        "_get_engine",
        "_get_engines",
        "_get_lifecycle",
        "_get_world_maps_dir",
        "_get_runtime_artifacts_dir",
    }

    route_files = [
        p for p in sorted(routes_dir.glob("*.py")) if p.name not in ("__init__.py", "deps.py")
    ]
    assert len(route_files) >= 7

    for path in route_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        imports_deps = any(
            isinstance(node, ast.ImportFrom) and node.module == "backend.routes.deps"
            for node in ast.walk(tree)
        )
        assert imports_deps, f"{path.name} 未从 backend.routes.deps 导入共享依赖访问器"

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in forbidden_helper_names:
                raise AssertionError(f"{path.name}:{node.lineno} 仍存在重复依赖访问器 {node.name}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "state"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "app"
            ):
                raise AssertionError(f"{path.name}:{node.lineno} 存在裸 request.app.state 访问")

