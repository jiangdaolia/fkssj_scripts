"""离线世界地图静态几何、跨赛季城池名录与本地扩展几何热加载路由。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from backend.catalog.world_map import WorldMapScenarioNotFoundError, WorldMapService
from backend.routes.deps import get_assets, get_catalog, get_store, get_world_maps_dir

router = APIRouter(prefix="/api/game-config", tags=["world-map"])


@router.get("/world-map")
async def get_world_map_config(
    request: Request,
    scenarioId: int | None = Query(default=None, ge=1, description="赛季地图场景 ID，如 1(S1) / 2(S2)"),
    accountId: int | None = Query(default=None, gt=0, description="可选角色 ID，未传 scenarioId 时用于推断赛季"),
) -> dict[str, Any]:
    desired_config: dict[str, Any] | None = None
    if scenarioId is None and accountId is not None:
        acc_cfg = get_store(request).get_account_config(accountId)
        if acc_cfg is not None:
            raw_cfg = acc_cfg.get("desiredConfig")
            if isinstance(raw_cfg, dict):
                desired_config = raw_cfg

    service = WorldMapService(
        assets=get_assets(request),
        catalog=get_catalog(request),
        world_maps_dir=get_world_maps_dir(request),
    )
    try:
        payload = service.get_world_map(
            scenario_id=scenarioId,
            desired_config=desired_config,
        )
    except WorldMapScenarioNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "code": 200,
        "msg": "ok",
        "success": True,
        "data": payload,
    }
