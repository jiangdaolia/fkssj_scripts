"""期望配置中心、静态 Schema/候选词典、角色能力声明与 20 版修订回滚路由。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from backend.catalog.provider import CatalogProvider
from backend.engine.capabilities import resolve_account_capabilities
from backend.engine.protocol import ExecutionEngine
from backend.engine.real_engine import RealExecutionEngine
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import StaticAssetBundle
from backend.schema.normalizer import (
    ConfigValidationError,
    normalize_desired_config,
    validate_and_finalize_desired_config,
)
from backend.store.database import StateStore

router = APIRouter(tags=["desired-config"])


class SaveAccountConfigPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    desiredConfig: dict[str, Any]
    source: str = Field(default="manual_save", min_length=1, max_length=32)
    note: str = Field(default="", max_length=200)


class RollbackAccountConfigPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(..., ge=1)
    note: str = Field(default="", max_length=200)


def _get_store(request: Request) -> StateStore:
    return request.app.state.store


def _get_assets(request: Request) -> StaticAssetBundle:
    return request.app.state.assets


def _get_catalog(request: Request) -> CatalogProvider:
    return request.app.state.catalog


def _get_engine(request: Request, engine_type: str) -> ExecutionEngine:
    engines: dict[str, ExecutionEngine] = request.app.state.engines
    return engines.get(engine_type) or engines["mock"]


@router.get("/api/game-config/schema")
async def get_game_config_schema(request: Request) -> dict[str, Any]:
    assets = _get_assets(request)
    return {
        "code": 200,
        "success": True,
        "data": assets.schema,
    }


@router.get("/api/game-config/options")
async def get_game_config_options(
    request: Request,
    accountId: int | None = Query(default=None),
) -> dict[str, Any]:
    _ = accountId
    catalog = _get_catalog(request)
    return {
        "code": 200,
        "success": True,
        "data": catalog.get_catalog(),
    }


@router.get("/api/game-accounts/{account_id}/capabilities")
async def get_game_account_capabilities(
    account_id: int, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)
    account = store.get_account(account_id)
    if account is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    engine_type = str(account["engineBinding"].get("engineType", "mock"))
    engine = _get_engine(request, engine_type)
    resolved = resolve_account_capabilities(assets, engine, engine_type)
    return {
        "code": 200,
        "success": True,
        "data": resolved,
    }


@router.get("/api/game-accounts/{account_id}/scheduling-projection")
async def get_game_account_scheduling_projection(
    account_id: int, request: Request
) -> dict[str, Any]:
    """返回单个角色当前的只读内部排产裁剪投影（绝不修改持久化期望配置）。"""
    store = _get_store(request)
    account = store.get_account(account_id)
    cfg = store.get_account_config(account_id)
    if account is None or cfg is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    engine_type = str(account["engineBinding"].get("engineType", "mock"))
    engine = _get_engine(request, engine_type)

    live_projection = (
        engine.get_scheduling_projection(account_id)
        if isinstance(engine, RealExecutionEngine)
        else None
    )
    if live_projection is not None:
        projection = live_projection
        active_epoch = engine.get_active_epoch(account_id)
        projection_version = engine.get_projection_version(account_id)
    else:
        projection = project_scheduling_config(
            cfg["desiredConfig"],
            capabilities=engine.get_capabilities(),
        )
        snap = store.get_runtime_snapshot(account_id)
        active_epoch = str(snap["epoch"]) if snap is not None else None
        projection_version = 0

    return {
        "code": 200,
        "success": True,
        "data": {
            "accountId": account_id,
            "engineType": engine_type,
            "isStarted": bool(account["isStarted"]),
            "configRevision": int(cfg["configRevision"]),
            "epoch": active_epoch,
            "projectionVersion": projection_version,
            "projection": projection.to_summary_dict(),
        },
    }


@router.put("/api/game-accounts/{account_id}/config")
async def put_game_account_config(
    account_id: int, payload: SaveAccountConfigPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)
    catalog_data = _get_catalog(request).get_catalog()

    current = store.get_account_config(account_id)
    if current is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    normalized = normalize_desired_config(
        payload.desiredConfig,
        assets,
        catalog_data,
        previous_config=current["desiredConfig"],
    )
    try:
        finalized, unknown_refs = validate_and_finalize_desired_config(
            normalized, assets, catalog_data
        )
    except ConfigValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    saved = store.save_account_config(
        account_id,
        desired_config=finalized,
        source=payload.source,
        note=payload.note or "手动保存期望配置",
    )
    if saved is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    if saved["isStarted"]:
        engine_type = str(saved["engineBinding"].get("engineType", "mock"))
        engine = _get_engine(request, engine_type)
        await engine.on_config_updated(
            account_id, saved["desiredConfig"], int(saved["configRevision"])
        )

    return {
        "code": 200,
        "success": True,
        "data": {
            "accountId": saved["accountId"],
            "configRevision": saved["configRevision"],
            "desiredConfig": saved["desiredConfig"],
            "updatedAt": saved["updatedAt"],
            "unknownCatalogRefs": unknown_refs,
        },
    }


@router.get("/api/game-accounts/{account_id}/config/revisions/{revision}")
async def get_game_account_config_revision_detail(
    account_id: int, revision: int, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    if store.get_account(account_id) is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    detail = store.get_config_revision_detail(account_id, revision)
    if detail is None:
        raise HTTPException(
            status_code=404,
            detail=f"角色 #{account_id} 的历史修订 #v{revision} 不存在或已被 20 版回滚环裁剪",
        )
    return {
        "code": 200,
        "success": True,
        "data": detail,
    }


@router.post("/api/game-accounts/{account_id}/config/rollback")
async def rollback_game_account_config(
    account_id: int, payload: RollbackAccountConfigPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)
    catalog_data = _get_catalog(request).get_catalog()

    if store.get_account(account_id) is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    target_rev = store.get_config_revision_detail(account_id, payload.revision)
    if target_rev is None:
        raise HTTPException(
            status_code=404,
            detail=f"角色 #{account_id} 的历史修订 #v{payload.revision} 不存在或已被 20 版回滚环裁剪",
        )

    normalized = normalize_desired_config(
        target_rev["desiredConfig"],
        assets,
        catalog_data,
    )
    finalized, unknown_refs = validate_and_finalize_desired_config(
        normalized, assets, catalog_data
    )

    saved = store.save_account_config(
        account_id,
        desired_config=finalized,
        source="rollback",
        note=payload.note or f"一键回滚至历史修订 #v{payload.revision}",
    )
    if saved is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    if saved["isStarted"]:
        engine_type = str(saved["engineBinding"].get("engineType", "mock"))
        engine = _get_engine(request, engine_type)
        await engine.on_config_updated(
            account_id, saved["desiredConfig"], int(saved["configRevision"])
        )

    return {
        "code": 200,
        "success": True,
        "data": {
            "accountId": saved["accountId"],
            "configRevision": saved["configRevision"],
            "rolledBackFrom": payload.revision,
            "desiredConfig": saved["desiredConfig"],
            "updatedAt": saved["updatedAt"],
            "unknownCatalogRefs": unknown_refs,
        },
    }
