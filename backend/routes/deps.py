"""跨 HTTP 路由共享的应用依赖访问器（单一真相入口，替代各路由重复 `_get_*` 与裸 `request.app.state`）。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from fastapi import Request

from backend.catalog.provider import CatalogProvider
from backend.engine.lifecycle import AccountLifecycleScheduler
from backend.engine.protocol import ExecutionEngine
from backend.schema.assets import StaticAssetBundle
from backend.store.database import StateStore


def get_store(request: Request) -> StateStore:
    return request.app.state.store


def get_assets(request: Request) -> StaticAssetBundle:
    return request.app.state.assets


def get_optional_assets(request: Request) -> StaticAssetBundle | None:
    return getattr(request.app.state, "assets", None)


def get_catalog(request: Request) -> CatalogProvider:
    return request.app.state.catalog


def get_engines(request: Request) -> dict[str, ExecutionEngine]:
    return request.app.state.engines


def get_optional_engines(request: Request) -> Mapping[str, ExecutionEngine] | None:
    engines = getattr(request.app.state, "engines", None)
    return engines if isinstance(engines, Mapping) else None


def get_engine(request: Request, engine_type: str) -> ExecutionEngine:
    engines = get_engines(request)
    return engines.get(engine_type) or engines["mock"]


def get_lifecycle(request: Request) -> AccountLifecycleScheduler:
    return request.app.state.lifecycle


def get_world_maps_dir(request: Request) -> Path:
    configured = getattr(request.app.state, "world_maps_dir", None)
    if isinstance(configured, Path):
        return configured
    return get_store(request).db_path.parent / "world-maps"


def get_runtime_artifacts_dir(request: Request) -> Path:
    return Path(request.app.state.runtime_artifacts_dir)


__all__ = [
    "get_assets",
    "get_catalog",
    "get_engine",
    "get_engines",
    "get_lifecycle",
    "get_optional_assets",
    "get_optional_engines",
    "get_runtime_artifacts_dir",
    "get_store",
    "get_world_maps_dir",
]
