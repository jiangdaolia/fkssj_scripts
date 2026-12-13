"""离线配置分享码 (fkssj1.)、可读 JSON 导入导出、单角色差异预览与多角色隔离批量 patch 路由。"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from backend.catalog.provider import CatalogProvider
from backend.engine.protocol import ExecutionEngine
from backend.schema.assets import StaticAssetBundle
from backend.schema.normalizer import ConfigValidationError
from backend.schema.share_codec import (
    ParsedShareInput,
    ShareValidationError,
    build_copy_from_parsed_input,
    export_config_share,
    parse_share_input,
    prepare_sanitized_import_payload,
    preview_apply_to_target,
)
from backend.store.database import StateStore

router = APIRouter(tags=["config-share"])


class ShareExportPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accountId: int | None = Field(default=None, ge=1)
    desiredConfig: dict[str, Any] | None = None
    tabs: list[str] | None = None


class SharePreviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    targetAccountId: int | None = Field(default=None, ge=1)
    currentConfig: dict[str, Any] | None = None
    shareText: str | None = None
    jsonPayload: dict[str, Any] | None = None
    sourceAccountId: int | None = Field(default=None, ge=1)
    tabs: list[str] | None = None
    mergeMode: Literal["tabs_replace", "patch"] = "tabs_replace"


class BatchPatchPreviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    targetAccountIds: list[int] = Field(..., min_length=1, max_length=100)
    shareText: str | None = None
    jsonPayload: dict[str, Any] | None = None
    sourceAccountId: int | None = Field(default=None, ge=1)
    sourceConfig: dict[str, Any] | None = None
    tabs: list[str] | None = None
    mergeMode: Literal["tabs_replace", "patch"] = "tabs_replace"


class BatchPatchExecutePayload(BatchPatchPreviewPayload):
    source: Literal["share_import", "copy_from"] | None = None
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


def _resolve_import_source(
    *,
    share_text: str | None,
    json_payload: dict[str, Any] | None,
    source_account_id: int | None,
    source_config: dict[str, Any] | None,
    tabs: list[str] | None,
    store: StateStore,
    assets: StaticAssetBundle,
    catalog_data: dict[str, Any],
) -> tuple[ParsedShareInput, dict[str, Any], list[str], list[str], str | None]:
    """统一解析分享码 / JSON / 跨角色复制来源并执行安全校验与清洗。"""
    source_label: str | None = None

    if source_config is not None:
        parsed, scoped, stripped, ignored = build_copy_from_parsed_input(
            source_config, tabs, assets, catalog_data
        )
        return parsed, scoped, stripped, ignored, source_label

    if source_account_id is not None:
        src_acc = store.get_account(source_account_id)
        src_cfg = store.get_account_config(source_account_id)
        if src_acc is None or src_cfg is None:
            raise HTTPException(
                status_code=404, detail=f"源角色档案 #{source_account_id} 不存在"
            )
        source_label = str(src_acc["nickname"])
        parsed, scoped, stripped, ignored = build_copy_from_parsed_input(
            src_cfg["desiredConfig"], tabs, assets, catalog_data
        )
        return parsed, scoped, stripped, ignored, source_label

    parsed = parse_share_input(
        share_text=share_text,
        json_payload=json_payload,
        requested_tabs=tabs,
        share_schema=assets.share_schema,
    )
    scoped, stripped, ignored = prepare_sanitized_import_payload(
        parsed, assets, catalog_data
    )
    return parsed, scoped, stripped, ignored, source_label


@router.post("/api/console/share/export")
async def post_console_share_export(
    payload: ShareExportPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)
    catalog_data = _get_catalog(request).get_catalog()

    if payload.desiredConfig is not None:
        source_cfg = payload.desiredConfig
    elif payload.accountId is not None:
        acc_cfg = store.get_account_config(payload.accountId)
        if acc_cfg is None:
            raise HTTPException(
                status_code=404, detail=f"角色档案 #{payload.accountId} 不存在"
            )
        source_cfg = acc_cfg["desiredConfig"]
    else:
        raise HTTPException(
            status_code=422, detail="导出分享码需提供 accountId 或 desiredConfig"
        )

    try:
        exported = export_config_share(
            source_cfg, assets, catalog_data, tabs=payload.tabs
        )
    except (ShareValidationError, ConfigValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "code": 200,
        "success": True,
        "data": exported,
    }


@router.post("/api/console/share/preview")
async def post_console_share_preview(
    payload: SharePreviewPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)
    catalog_data = _get_catalog(request).get_catalog()

    if payload.currentConfig is not None:
        target_cfg = payload.currentConfig
    elif payload.targetAccountId is not None:
        acc_cfg = store.get_account_config(payload.targetAccountId)
        if acc_cfg is None:
            raise HTTPException(
                status_code=404, detail=f"目标角色档案 #{payload.targetAccountId} 不存在"
            )
        target_cfg = acc_cfg["desiredConfig"]
    else:
        target_cfg = assets.clone_default_desired_config()

    try:
        parsed, scoped, stripped, ignored, _ = _resolve_import_source(
            share_text=payload.shareText,
            json_payload=payload.jsonPayload,
            source_account_id=payload.sourceAccountId,
            source_config=None,
            tabs=payload.tabs,
            store=store,
            assets=assets,
            catalog_data=catalog_data,
        )
        preview = preview_apply_to_target(
            target_cfg,
            parsed,
            scoped,
            stripped,
            ignored,
            assets,
            catalog_data,
            merge_mode=payload.mergeMode,
        )
    except (ShareValidationError, ConfigValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "code": 200,
        "success": True,
        "data": preview,
    }


@router.post("/api/console/batch-patch/preview")
async def post_console_batch_patch_preview(
    payload: BatchPatchPreviewPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)
    catalog_data = _get_catalog(request).get_catalog()

    try:
        parsed, scoped, stripped, ignored, source_label = _resolve_import_source(
            share_text=payload.shareText,
            json_payload=payload.jsonPayload,
            source_account_id=payload.sourceAccountId,
            source_config=payload.sourceConfig,
            tabs=payload.tabs,
            store=store,
            assets=assets,
            catalog_data=catalog_data,
        )
    except (ShareValidationError, ConfigValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    unique_ids = list(dict.fromkeys(int(i) for i in payload.targetAccountIds))
    results: list[dict[str, Any]] = []
    ready_count = 0
    conflict_count = 0
    unchanged_count = 0

    for aid in unique_ids:
        acc = store.get_account(aid)
        acc_cfg = store.get_account_config(aid)
        if acc is None or acc_cfg is None:
            conflict_count += 1
            results.append(
                {
                    "accountId": aid,
                    "nickname": f"未知角色 #{aid}",
                    "currentRevision": 0,
                    "status": "not_found",
                    "changeCount": 0,
                    "groups": [],
                    "unknownCatalogRefs": [],
                    "error": f"角色档案 #{aid} 不存在",
                }
            )
            continue

        try:
            prev = preview_apply_to_target(
                acc_cfg["desiredConfig"],
                parsed,
                scoped,
                stripped,
                ignored,
                assets,
                catalog_data,
                merge_mode=payload.mergeMode,
            )
            ready_count += 1
            if prev["changeCount"] == 0:
                unchanged_count += 1
            results.append(
                {
                    "accountId": aid,
                    "nickname": acc["nickname"],
                    "currentRevision": acc_cfg["configRevision"],
                    "status": "ready",
                    "changeCount": prev["changeCount"],
                    "groups": prev["groups"],
                    "unknownCatalogRefs": prev["unknownCatalogRefs"],
                    "error": "",
                }
            )
        except (ShareValidationError, ConfigValidationError) as exc:
            conflict_count += 1
            results.append(
                {
                    "accountId": aid,
                    "nickname": acc["nickname"],
                    "currentRevision": acc_cfg["configRevision"],
                    "status": "conflict",
                    "changeCount": 0,
                    "groups": [],
                    "unknownCatalogRefs": [],
                    "error": str(exc),
                }
            )

    return {
        "code": 200,
        "success": True,
        "data": {
            "format": parsed.format,
            "schemaVersion": parsed.schema_version,
            "tabs": parsed.tabs,
            "mergeMode": payload.mergeMode,
            "sourceNickname": source_label,
            "strippedPaths": stripped,
            "ignoredPaths": ignored,
            "summary": {
                "total": len(unique_ids),
                "readyCount": ready_count,
                "conflictCount": conflict_count,
                "unchangedCount": unchanged_count,
            },
            "results": results,
        },
    }


@router.post("/api/console/batch-patch")
async def post_console_batch_patch(
    payload: BatchPatchExecutePayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)
    catalog_data = _get_catalog(request).get_catalog()

    try:
        parsed, scoped, stripped, ignored, source_label = _resolve_import_source(
            share_text=payload.shareText,
            json_payload=payload.jsonPayload,
            source_account_id=payload.sourceAccountId,
            source_config=payload.sourceConfig,
            tabs=payload.tabs,
            store=store,
            assets=assets,
            catalog_data=catalog_data,
        )
    except (ShareValidationError, ConfigValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    rev_source = payload.source or (
        "copy_from" if parsed.format == "copy_from" else "share_import"
    )
    tabs_text = "、".join(parsed.tabs)
    default_note = (
        f"从角色「{source_label}」复制配置（{tabs_text}）"
        if rev_source == "copy_from" and source_label
        else f"批量应用分享配置（{tabs_text}）"
    )
    resolved_note = payload.note or default_note

    unique_ids = list(dict.fromkeys(int(i) for i in payload.targetAccountIds))
    results: list[dict[str, Any]] = []
    success_count = 0
    failed_count = 0

    for aid in unique_ids:
        acc = store.get_account(aid)
        acc_cfg = store.get_account_config(aid)
        if acc is None or acc_cfg is None:
            failed_count += 1
            results.append(
                {
                    "accountId": aid,
                    "nickname": f"未知角色 #{aid}",
                    "success": False,
                    "previousRevision": 0,
                    "configRevision": 0,
                    "changeCount": 0,
                    "unknownCatalogRefs": [],
                    "notifiedEngine": False,
                    "error": f"角色档案 #{aid} 不存在",
                }
            )
            continue

        prev_rev = int(acc_cfg["configRevision"])
        try:
            prev = preview_apply_to_target(
                acc_cfg["desiredConfig"],
                parsed,
                scoped,
                stripped,
                ignored,
                assets,
                catalog_data,
                merge_mode=payload.mergeMode,
            )
        except (ShareValidationError, ConfigValidationError) as exc:
            failed_count += 1
            results.append(
                {
                    "accountId": aid,
                    "nickname": acc["nickname"],
                    "success": False,
                    "previousRevision": prev_rev,
                    "configRevision": prev_rev,
                    "changeCount": 0,
                    "unknownCatalogRefs": [],
                    "notifiedEngine": False,
                    "error": str(exc),
                }
            )
            continue

        saved = store.save_account_config(
            aid,
            desired_config=prev["mergedConfig"],
            source=rev_source,
            note=resolved_note,
        )
        if saved is None:
            failed_count += 1
            results.append(
                {
                    "accountId": aid,
                    "nickname": acc["nickname"],
                    "success": False,
                    "previousRevision": prev_rev,
                    "configRevision": prev_rev,
                    "changeCount": 0,
                    "unknownCatalogRefs": [],
                    "notifiedEngine": False,
                    "error": f"角色档案 #{aid} 写入期间不存在",
                }
            )
            continue

        notified_engine = False
        if saved["isStarted"]:
            engine_type = str(saved["engineBinding"].get("engineType", "mock"))
            engine = _get_engine(request, engine_type)
            await engine.on_config_updated(
                aid, saved["desiredConfig"], int(saved["configRevision"])
            )
            notified_engine = True

        success_count += 1
        results.append(
            {
                "accountId": aid,
                "nickname": acc["nickname"],
                "success": True,
                "previousRevision": prev_rev,
                "configRevision": int(saved["configRevision"]),
                "changeCount": prev["changeCount"],
                "unknownCatalogRefs": prev["unknownCatalogRefs"],
                "notifiedEngine": notified_engine,
                "error": "",
            }
        )

    return {
        "code": 200,
        "success": True,
        "data": {
            "format": parsed.format,
            "schemaVersion": parsed.schema_version,
            "tabs": parsed.tabs,
            "source": rev_source,
            "mergeMode": payload.mergeMode,
            "strippedPaths": stripped,
            "ignoredPaths": ignored,
            "summary": {
                "total": len(unique_ids),
                "successCount": success_count,
                "failedCount": failed_count,
            },
            "results": results,
        },
    }
