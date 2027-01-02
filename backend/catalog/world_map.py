"""世界地图离线几何、跨赛季城池名录、本地扩展热加载与候选词典热覆写服务层。"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Mapping

from backend.catalog.provider import CatalogProvider
from backend.schema.assets import StaticAssetBundle

_EXT_FILENAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^scenario-(\d+)\.json$"),
    re.compile(r"^world-map-scenario-(\d+)\.json$"),
)


class WorldMapScenarioNotFoundError(LookupError):
    """未在候选词典或本地扩展几何目录中找到指定赛季地图。"""


def parse_valid_map_info(raw: Any) -> dict[str, int] | None:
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


def parse_valid_territory_runs(raw: Any) -> list[list[int]] | None:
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
    catalog_data: Mapping[str, Any], scenario_id: int
) -> dict[str, Any] | None:
    maps = (
        catalog_data.get("dynamicSubCatalogs", {})
        .get("cityWar", {})
        .get("maps", [])
    )
    if not isinstance(maps, list):
        return None
    for item in maps:
        if isinstance(item, Mapping) and int(item.get("id", -1)) == scenario_id:
            return copy.deepcopy(dict(item))
    return None


def _merge_friendly_city_names(
    cities: list[dict[str, Any]],
    catalog_map: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """使用候选词典（含本地热覆写）中的最新城池名称补全/覆盖几何城池列表。"""
    name_by_id: dict[int, str] = {}
    if isinstance(catalog_map, Mapping):
        for city in catalog_map.get("cities", []):
            if isinstance(city, Mapping) and "id" in city and city.get("name"):
                name_by_id[int(city["id"])] = str(city["name"])

    merged: list[dict[str, Any]] = []
    for city in cities:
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
        map_info = parse_valid_map_info(payload.get("mapInfo"))
        runs = parse_valid_territory_runs(payload.get("territoryRuns"))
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
    catalog_data: Mapping[str, Any], world_maps_dir: Path
) -> list[dict[str, Any]]:
    scenarios: dict[int, dict[str, Any]] = {}
    catalog_maps = (
        catalog_data.get("dynamicSubCatalogs", {})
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
                "cityCount": len(ext["cities"])
                if (ext and ext["cities"])
                else (len(cities) if isinstance(cities, list) else 0),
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


class WorldMapService:
    """整合静态几何、候选词典热覆写城池名与本地扩展几何的世界地图领域服务。"""

    def __init__(
        self,
        *,
        assets: StaticAssetBundle,
        catalog: CatalogProvider,
        world_maps_dir: Path,
    ) -> None:
        self._assets = assets
        self._catalog = catalog
        self._world_maps_dir = Path(world_maps_dir)

    @staticmethod
    def resolve_scenario_id(
        requested_scenario_id: int | None,
        desired_config: Mapping[str, Any] | None = None,
    ) -> int:
        if requested_scenario_id is not None:
            return int(requested_scenario_id)
        if isinstance(desired_config, Mapping):
            raw_sid = (
                desired_config.get("world", {})
                .get("cityWar", {})
                .get("mapScenarioId")
            )
            try:
                parsed = int(raw_sid)
                if parsed >= 1:
                    return parsed
            except (TypeError, ValueError):
                pass
        return 1

    def get_world_map(
        self,
        *,
        scenario_id: int | None = None,
        desired_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        resolved_sid = self.resolve_scenario_id(scenario_id, desired_config)
        catalog_data = self._catalog.get_catalog()
        layers = copy.deepcopy(self._assets.module_projections.get("worldMapLayers", []))
        available_scenarios = _list_available_scenarios(catalog_data, self._world_maps_dir)
        catalog_map = _get_catalog_scenario_map(catalog_data, resolved_sid)

        # 1. 优先尝试按需热加载本地扩展地图几何文件
        local_ext = _load_local_extension(self._world_maps_dir, resolved_sid)
        if local_ext is not None:
            ext_cities = local_ext["cities"]
            if ext_cities is None and catalog_map is not None:
                cities = copy.deepcopy(catalog_map.get("cities", []))
            elif ext_cities is not None:
                cities = _merge_friendly_city_names(ext_cities, catalog_map)
            else:
                cities = []
            return {
                "id": resolved_sid,
                "scenarioId": resolved_sid,
                "name": local_ext["name"],
                "geometryAvailable": True,
                "source": "local_extension",
                "fallbackReason": None,
                "mapInfo": local_ext["mapInfo"],
                "cities": cities,
                "territoryRuns": local_ext["territoryRuns"],
                "layers": layers,
                "availableScenarios": available_scenarios,
            }

        # 2. S1 默认返回内置 240×640 地图参数、97 城拓扑与 6,272 条领地游程，叠加候选词典热覆写城池名
        if resolved_sid == 1:
            s1_data = self._assets.world_map_scenario_1["data"]
            s1_cities = _merge_friendly_city_names(s1_data.get("cities", []), catalog_map)
            return {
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
            }

        # 3. S2 等内置城池名录但无领地游程几何的场景：优雅返回 geometryAvailable: false + 完整拓扑
        if catalog_map is not None:
            cities = copy.deepcopy(catalog_map.get("cities", []))
            map_info = parse_valid_map_info(catalog_map.get("mapInfo")) or {
                "width": 240,
                "height": 640,
                "tileWidth": 100,
                "tileHeight": 75,
            }
            return {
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
            }

        raise WorldMapScenarioNotFoundError(
            f"未找到赛季地图 scenarioId={resolved_sid}（既不在内置名录中，也未放置本地扩展几何文件）"
        )


__all__ = [
    "WorldMapScenarioNotFoundError",
    "WorldMapService",
    "parse_valid_map_info",
    "parse_valid_territory_runs",
]
