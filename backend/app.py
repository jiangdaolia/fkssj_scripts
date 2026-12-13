"""《疯狂水世界》本地 Web 托管控制台一体化 FastAPI 入口。"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

from backend.catalog.provider import CatalogProvider
from backend.engine.lifecycle import LocalMockEngine, recover_accounts_on_startup
from backend.engine.protocol import EngineSink, ExecutionEngine, PlaceholderExecutionEngine
from backend.routes.catalog_overrides import router as catalog_overrides_router
from backend.routes.desired_config import router as desired_config_router
from backend.routes.game_accounts import router as game_accounts_router
from backend.routes.redeem_codes import router as redeem_codes_router
from backend.routes.runtime_state import router as runtime_state_router
from backend.schema.assets import DEFAULT_ASSETS_DIR, load_static_asset_bundle
from backend.store.database import StateStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "console.db"
DEFAULT_FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"


def create_app(
    *,
    db_path: Path | None = None,
    assets_dir: Path | None = None,
    frontend_dist_dir: Path | None = None,
    engines: Mapping[str, ExecutionEngine] | None = None,
    clock: Callable[[], int] | None = None,
) -> FastAPI:
    resolved_db_path = (
        Path(db_path)
        if db_path is not None
        else Path(os.environ.get("FKSSJ_CONSOLE_DB_PATH", str(DEFAULT_DB_PATH)))
    )
    resolved_assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
    resolved_dist_dir = (
        Path(frontend_dist_dir) if frontend_dist_dir is not None else DEFAULT_FRONTEND_DIST_DIR
    )

    assets = load_static_asset_bundle(resolved_assets_dir)
    store = StateStore(resolved_db_path)
    sink = EngineSink(store)
    catalog = CatalogProvider(
        assets.seed_catalog,
        overrides_path=resolved_db_path.parent / "options-overrides.json",
    )
    resolved_engines: dict[str, ExecutionEngine] = {
        "mock": LocalMockEngine(sink, clock=clock),
        "wechat_vision": PlaceholderExecutionEngine("unimplemented"),
    }
    if engines is not None:
        resolved_engines.update(engines)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await recover_accounts_on_startup(store, sink, resolved_engines, clock=clock)
        yield

    application = FastAPI(
        title="疯狂水世界本地托管控制台",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.assets = assets
    application.state.store = store
    application.state.sink = sink
    application.state.catalog = catalog
    application.state.engines = resolved_engines
    application.state.frontend_dist_dir = resolved_dist_dir

    @application.get("/api/health")
    async def get_health() -> dict[str, Any]:
        index_exists = (resolved_dist_dir / "index.html").is_file()
        return {
            "code": 200,
            "success": True,
            "data": {
                "status": "ok",
                "frontendHosted": index_exists,
                "database": store.get_database_health(),
                "assets": assets.health_summary,
            },
        }

    application.include_router(game_accounts_router)
    application.include_router(desired_config_router)
    application.include_router(catalog_overrides_router)
    application.include_router(runtime_state_router)
    application.include_router(redeem_codes_router)

    @application.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_or_static(full_path: str) -> Response:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")

        dist_root = resolved_dist_dir.resolve()
        index_file = dist_root / "index.html"
        if not index_file.is_file():
            return JSONResponse(
                status_code=200,
                content={
                    "code": 200,
                    "success": True,
                    "msg": "后端 API 已就绪；请先执行 npm --prefix frontend run build 构建前端产物。",
                },
            )

        if full_path:
            candidate = (dist_root / full_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(candidate)

        return FileResponse(index_file)

    return application


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
