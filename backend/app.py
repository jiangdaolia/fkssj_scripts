"""《疯狂水世界》本地 Web 托管控制台一体化 FastAPI 入口。"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

from backend.catalog.provider import CatalogProvider
from backend.engine.lifecycle import AccountLifecycleScheduler, recover_accounts_on_startup
from backend.engine.mock_engine import MockEngine
from backend.engine.protocol import EngineSink, ExecutionEngine
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.routes.catalog_overrides import router as catalog_overrides_router
from backend.routes.config_share import router as config_share_router
from backend.routes.desired_config import router as desired_config_router
from backend.routes.game_accounts import router as game_accounts_router
from backend.routes.redeem_codes import router as redeem_codes_router
from backend.routes.runtime_state import (
    artifacts_router as runtime_artifacts_router,
    router as runtime_state_router,
)
from backend.routes.world_map import router as world_map_router
from backend.runtime_version import RuntimeVersionTracker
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
    runtime_artifacts_dir: Path | None = None,
    engines: Mapping[str, ExecutionEngine] | None = None,
    clock: Callable[[], int] | None = None,
    mock_seed: int = 20260420,
    enable_mock_background_loop: bool | None = None,
    mock_tick_interval_seconds: float = 5.0,
    real_scheduler_config: RealSchedulerConfig | None = None,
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
    resolved_bg_loop = (
        enable_mock_background_loop
        if enable_mock_background_loop is not None
        else (clock is None)
    )
    runtime_tracker = RuntimeVersionTracker(
        REPO_ROOT / "backend",
        resolved_dist_dir,
        repo_root=REPO_ROOT,
    )

    assets = load_static_asset_bundle(resolved_assets_dir)
    store = StateStore(resolved_db_path, clock=clock)
    sink = EngineSink(store)
    lifecycle = AccountLifecycleScheduler(store, sink)
    catalog = CatalogProvider(
        assets.seed_catalog,
        overrides_path=resolved_db_path.parent / "options-overrides.json",
    )
    default_mock_engine = MockEngine(
        sink,
        assets=assets,
        seed=mock_seed,
        clock=clock,
        enable_background_loop=resolved_bg_loop,
        tick_interval_seconds=mock_tick_interval_seconds,
    )
    resolved_artifacts_dir = (
        Path(runtime_artifacts_dir)
        if runtime_artifacts_dir is not None
        else resolved_db_path.parent / "runtime-artifacts"
    )
    resolved_real_scheduler_config = (
        real_scheduler_config
        if real_scheduler_config is not None
        else RealSchedulerConfig.for_single_module_loop(
            include_rewarded_ad=True,
            include_museum=True,
            include_equip=True,
            include_pet_breed=True,
            include_treasure_loot=True,
            include_free_recruit=True,
            include_antique_core=True,
            include_hero_growth=True,
            include_stage_afk=True,
            include_league=True,
            include_arena=True,
            include_homeland=True,
            include_radar=True,
            include_floater=True,
            include_city_war=True,
            include_trial=True,
            include_order_modules=True,
            include_building=True,
            include_daily_tasks=True,
        )
    )
    default_real_engine = RealExecutionEngine(
        sink,
        clock=clock,
        scheduler_config=resolved_real_scheduler_config,
        runtime_artifacts_dir=resolved_artifacts_dir,
        auto_bind_platform_ports=True,
        enable_background_loop=True,
    )
    resolved_engines: dict[str, ExecutionEngine] = {
        "mock": default_mock_engine,
        "wechat_vision": default_real_engine,
    }
    if engines is not None:
        resolved_engines.update(engines)

    def _sync_engine_capability_projections() -> None:
        for eng_type, eng in resolved_engines.items():
            store.upsert_engine_capabilities(eng_type, eng.get_capabilities())

    _sync_engine_capability_projections()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _sync_engine_capability_projections()
        await recover_accounts_on_startup(store, sink, resolved_engines, clock=clock)
        active_mock = resolved_engines.get("mock")
        if isinstance(active_mock, MockEngine):
            await active_mock.start_background_loop()
        try:
            yield
        finally:
            await lifecycle.shutdown()
            if isinstance(active_mock, MockEngine):
                await active_mock.stop_background_loop()
            active_real = resolved_engines.get("wechat_vision")
            if isinstance(active_real, RealExecutionEngine):
                await active_real.shutdown()

    application = FastAPI(
        title="疯狂水世界本地托管控制台",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.assets = assets
    application.state.store = store
    application.state.sink = sink
    application.state.lifecycle = lifecycle
    application.state.catalog = catalog
    application.state.engines = resolved_engines
    application.state.frontend_dist_dir = resolved_dist_dir
    application.state.world_maps_dir = resolved_db_path.parent / "world-maps"
    application.state.runtime_artifacts_dir = resolved_artifacts_dir
    application.state.runtime_version_tracker = runtime_tracker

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
                "runtime": runtime_tracker.evaluate(),
            },
        }

    application.include_router(game_accounts_router)
    application.include_router(desired_config_router)
    application.include_router(catalog_overrides_router)
    application.include_router(config_share_router)
    application.include_router(runtime_state_router)
    application.include_router(runtime_artifacts_router)
    application.include_router(redeem_codes_router)
    application.include_router(world_map_router)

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
