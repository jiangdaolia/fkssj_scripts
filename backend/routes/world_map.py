"""离线世界地图静态几何、跨赛季城池名录与本地扩展几何热加载路由。"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, HTTPException, Query, Request

from backend.schema.assets import StaticAssetBundle
from backend.store.database import StateStore

router = APIRouter(prefix="/api/game-config", tags=["world-map"])

_EXT_FILENAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^scenario-(\d+)\.json$"),
    re.compile(r"^world-map-scenario-(\d+)\.json$"),
)


def _get_assets(request: Request) -> StaticAssetBundle:
    return request.app.state.assets


def _get_store(request: Request) -> StateStore:
    return request.app.state.store


def _get_world_maps_dir(request: Request) -> Path:
    configured = getattr(request.app.state, "world_maps_dir", None)
    if isinstance(configured, Path):
        return configured
    store: StateStore = request.app.state.store
    return store.db_path.parent / "world-maps"


def _parse_valid_map_info(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, Mapping):
        return None
    try:
        width = int(raw["width"])
        height = int(raw["height"])
        tile_width = int(raw["tileWidth"])
        tile_height = int(raw["tileHeight"])
    except (KeyError, TypeError, ValueError):
        return None
    if width <= 0 or height <= 0 or tile_width <= 0 or tile_height <= 0:
        return None
    return {
        "width": width,
        "height": height,
        "tileWidth": tile_width,
        "tileHeight": tile_height,
    }


def _parse_valid_territory_runs(raw: Any) -> list[list[int]] | None:
    if not isinstance(raw, list) or len(raw) == 0:
        return None
    cleaned: list[list[int]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            return None
        try:
            city_id = int(item[0])
            start_idx = int(item[1])
            length = int(item[2])
        except (TypeError, ValueError):
            return None
        if start_idx < 0 or length <= 0:
            return None
        cleaned.append([city_id, start_idx, length])
    return cleaned


def _get_catalog_scenario_map(
    assets: StaticAssetBundle, scenario_id: int
) -> dict[str, Any] | None:
    maps = (
        assets.seed_catalog.get("dynamicSubCatalogs", {})
        .get("cityWar", {})
        .get("maps", [])
    )
    if not isinstance(maps, list):
        return None
    for item in maps:
        if isinstance(item, Mapping) and int(item.get("id", -1)) == scenario_id:
            return copy.deepcopy(dict(item))
    return None


def _merge_s1_friendly_city_names(
    s1_cities: list[dict[str, Any]],
    catalog_map: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """使用内置离线词典中的正式城池名称补全 S1 几何城池列表。"""
    name_by_id: dict[int, str] = {}
    if isinstance(catalog_map, Mapping):
        for city in catalog_map.get("cities", []):
            if isinstance(city, Mapping) and "id" in city and city.get("name"):
                name_by_id[int(city["id"])] = str(city["name"])

    merged: list[dict[str, Any]] = []
    for city in s1_cities:
        cloned = copy.deepcopy(city)
        cid = int(cloned.get("id", 0))
        if cid in name_by_id:
            cloned["name"] = name_by_id[cid]
        merged.append(cloned)
    return merged


def _load_local_extension(
    world_maps_dir: Path, scenario_id: int
) -> dict[str, Any] | None:
    """按需探测本地扩展地图几何文件（支持 scenario-<id>.json 与 world-map-scenario-<id>.json）。"""
    if not world_maps_dir.is_dir():
        return None
    candidates = (
        world_maps_dir / f"scenario-{scenario_id}.json",
        world_maps_dir / f"world-map-scenario-{scenario_id}.json",
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, Mapping):
            continue
        payload = raw.get("data") if isinstance(raw.get("data"), Mapping) else raw
        if not isinstance(payload, Mapping):
            continue
        map_info = _parse_valid_map_info(payload.get("mapInfo"))
        runs = _parse_valid_territory_runs(payload.get("territoryRuns"))
        if map_info is None or runs is None:
            continue
        cities = payload.get("cities")
        return {
            "id": scenario_id,
            "name": str(payload.get("name") or f"自定义赛季 S{scenario_id}"),
            "mapInfo": map_info,
            "cities": copy.deepcopy(cities) if isinstance(cities, list) and len(cities) > 0 else None,
            "territoryRuns": runs,
            "fileName": candidate.name,
        }
    return None


def _list_available_scenarios(
    assets: StaticAssetBundle, world_maps_dir: Path
) -> list[dict[str, Any]]:
    scenarios: dict[int, dict[str, Any]] = {}
    catalog_maps = (
        assets.seed_catalog.get("dynamicSubCatalogs", {})
        .get("cityWar", {})
        .get("maps", [])
    )
    if isinstance(catalog_maps, list):
        for item in catalog_maps:
            if not isinstance(item, Mapping) or "id" not in item:
                continue
            sid = int(item["id"])
            ext = _load_local_extension(world_maps_dir, sid)
            cities = item.get("cities", [])
            has_builtin_geom = sid == 1
            scenarios[sid] = {
                "id": sid,
                "name": str(ext["name"] if ext else item.get("name") or f"S{sid}"),
                "cityCount": len(ext["cities"]) if (ext and ext["cities"]) else (
                    len(cities) if isinstance(cities, list) else 0
                ),
                "geometryAvailable": bool(ext is not None or has_builtin_geom),
            }

    if world_maps_dir.is_dir():
        for entry in sorted(world_maps_dir.iterdir()):
            if not entry.is_file():
                continue
            matched_id: int | None = None
            for pattern in _EXT_FILENAME_PATTERNS:
                m = pattern.match(entry.name)
                if m:
                    matched_id = int(m.group(1))
                    break
            if matched_id is None or matched_id in scenarios:
                continue
            ext = _load_local_extension(world_maps_dir, matched_id)
            if ext is None:
                continue
            scenarios[matched_id] = {
                "id": matched_id,
                "name": str(ext["name"]),
                "cityCount": len(ext["cities"] or []),
                "geometryAvailable": True,
            }

    return [scenarios[sid] for sid in sorted(scenarios.keys())]


def _resolve_requested_scenario_id(
    store: StateStore,
    scenario_id: int | None,
    account_id: int | None,
) -> int:
    if scenario_id is not None:
        return scenario_id
    if account_id is not None:
        acc_cfg = store.get_account_config(account_id)
        if acc_cfg is not None:
            cfg = acc_cfg.get("desiredConfig") or {}
            raw_sid = cfg.get("world", {}).get("cityWar", {}).get("mapScenarioId")
            try:
                parsed = int(raw_sid)
                if parsed >= 1:
                    return parsed
            except (TypeError, ValueError):
                pass
    return 1


@router.get("/world-map")
async def get_world_map_config(
    request: Request,
    scenarioId: int | None = Query(default=None, ge=1, description="赛季地图场景 ID，如 1(S1) / 2(S2)"),
    accountId: int | None = Query(default=None, gt=0, description="可选角色 ID，未传 scenarioId 时用于推断赛季"),
) -> dict[str, Any]:
    assets = _get_assets(request)
    store = _get_store(request)
    world_maps_dir = _get_world_maps_dir(request)

    resolved_sid = _resolve_requested_scenario_id(store, scenarioId, accountId)
    layers = copy.deepcopy(assets.module_projections.get("worldMapLayers", []))
    available_scenarios = _list_available_scenarios(assets, world_maps_dir)
    catalog_map = _get_catalog_scenario_map(assets, resolved_sid)

    # 1. 优先尝试按需热加载本地扩展地图几何文件
    local_ext = _load_local_extension(world_maps_dir, resolved_sid)
    if local_ext is not None:
        cities = local_ext["cities"]
        if cities is None and catalog_map is not None:
            cities = copy.deepcopy(catalog_map.get("cities", []))
        return {
            "code": 200,
            "msg": "ok",
            "success": True,
            "data": {
                "id": resolved_sid,
                "scenarioId": resolved_sid,
                "name": local_ext["name"],
                "geometryAvailable": True,
                "source": "local_extension",
                "fallbackReason": None,
                "mapInfo": local_ext["mapInfo"],
                "cities": cities or [],
                "territoryRuns": local_ext["territoryRuns"],
                "layers": layers,
                "availableScenarios": available_scenarios,
            },
        }

    # 2. S1 默认返回内置 240×640 地图参数、97 城拓扑与 6,272 条领地游程
    if resolved_sid == 1:
        s1_data = assets.world_map_scenario_1["data"]
        s1_cities = _merge_s1_friendly_city_names(s1_data.get("cities", []), catalog_map)
        return {
            "code": 200,
            "msg": "ok",
            "success": True,
            "data": {
                "id": 1,
                "scenarioId": 1,
                "name": str(s1_data.get("name") or "疯狂水世界"),
                "geometryAvailable": True,
                "source": "builtin",
                "fallbackReason": None,
                "mapInfo": copy.deepcopy(s1_data["mapInfo"]),
                "cities": s1_cities,
                "territoryRuns": copy.deepcopy(s1_data["territoryRuns"]),
                "layers": layers,
                "availableScenarios": available_scenarios,
            },
        }

    # 3. S2 等内置城池名录但无领地游程几何的场景：优雅返回 geometryAvailable: false + 完整拓扑
    if catalog_map is not None:
        cities = copy.deepcopy(catalog_map.get("cities", []))
        map_info = _parse_valid_map_info(catalog_map.get("mapInfo")) or {
            "width": 240,
            "height": 640,
            "tileWidth": 100,
            "tileHeight": 75,
        }
        return {
            "code": 200,
            "msg": "ok",
            "success": True,
            "data": {
                "id": resolved_sid,
                "scenarioId": resolved_sid,
                "name": str(catalog_map.get("name") or f"S{resolved_sid}"),
                "geometryAvailable": False,
                "source": "catalog_fallback",
                "fallbackReason": (
                    f"本地未放置 S{resolved_sid} 领地网格几何扩展文件"
                    f"（可放置 data/world-maps/scenario-{resolved_sid}.json 启用离线 SVG 地形）"
                ),
                "mapInfo": map_info,
                "cities": cities,
                "territoryRuns": [],
                "layers": layers,
                "availableScenarios": available_scenarios,
            },
        }

    raise HTTPException(
        status_code=404,
        detail=f"未找到赛季地图 scenarioId={resolved_sid}（既不在内置名录中，也未放置本地扩展几何文件）",
    )
