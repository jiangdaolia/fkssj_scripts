"""同构运行快照 evt-state 与复合游标事件历史 evt-history 直读查询路由（零引擎阻塞）。"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request

from backend.store.database import StateStore

router = APIRouter(prefix="/api/game-accounts", tags=["runtime-state"])


def _get_store(request: Request) -> StateStore:
    return request.app.state.store


@router.get("/evt-state")
async def get_account_evt_state(
    request: Request,
    id: int = Query(..., gt=0, description="角色档案正整数 ID"),
    stateVersion: int | None = Query(default=None, description="上次收到的快照 revision"),
    chatCursor: str | None = Query(default=None, description="聊天频道游标"),
) -> dict[str, Any]:
    del chatCursor
    store = _get_store(request)
    snap = store.get_runtime_snapshot(id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{id} 不存在")

    unchanged = stateVersion is not None and stateVersion == snap["revision"]
    return {
        "code": 200,
        "msg": "ok",
        "success": True,
        "data": {
            "success": True,
            "protocol": 2,
            "revision": snap["revision"],
            "epoch": snap["epoch"],
            "online": snap["online"],
            "limited": snap["limited"],
            "stale": snap["stale"],
            "runStatus": snap["runStatus"],
            "updatedAt": snap["updatedAt"],
            "unchanged": unchanged,
            "roleCard": snap["roleCard"],
            "roleEntities": snap["roleEntities"],
            "modules": {} if unchanged else snap["modules"],
        },
    }


@router.get("/evt-history")
async def get_account_evt_history(
    request: Request,
    id: int = Query(..., gt=0, description="角色档案正整数 ID"),
    direction: Literal["older", "newer"] = Query(default="older"),
    limit: int = Query(default=200, ge=1, le=500),
    cursor: str | None = Query(default=None),
    module: str | None = Query(default=None),
) -> dict[str, Any]:
    store = _get_store(request)
    try:
        result = store.query_evt_history(
            id,
            direction=direction,
            limit=limit,
            cursor=cursor,
            module=module,
        )
    except LookupError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc

    if result is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{id} 不存在")

    return {
        "code": 200,
        "msg": "ok",
        "success": True,
        "data": result,
    }
