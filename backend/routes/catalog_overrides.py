"""全局离线候选词典本地热扩展路由（独立于单角色 20 版配置修订环）。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.catalog.provider import CatalogOverrideValidationError, CatalogProvider

router = APIRouter(prefix="/api/console", tags=["catalog-overrides"])


def _get_catalog(request: Request) -> CatalogProvider:
    return request.app.state.catalog


def _build_overrides_response(catalog: CatalogProvider) -> dict[str, Any]:
    overrides = catalog.get_overrides()
    merged = catalog.get_catalog()
    option_override_count = sum(
        len(items)
        for items in overrides.get("options", {}).values()
        if isinstance(items, list)
    )
    sub_catalog_override_keys = sorted(list(overrides.get("dynamicSubCatalogs", {}).keys()))
    return {
        "overrides": overrides,
        "stats": {
            "optionGroupCount": len(merged.get("options", {})),
            "subCatalogCount": len(merged.get("dynamicSubCatalogs", {})),
            "overriddenOptionEntries": option_override_count,
            "overriddenSubCatalogs": sub_catalog_override_keys,
        },
        "catalog": merged,
    }


@router.get("/options-overrides")
async def get_options_overrides(request: Request) -> dict[str, Any]:
    catalog = _get_catalog(request)
    return {
        "code": 200,
        "success": True,
        "data": _build_overrides_response(catalog),
    }


@router.put("/options-overrides")
async def put_options_overrides(
    payload: dict[str, Any], request: Request
) -> dict[str, Any]:
    catalog = _get_catalog(request)
    raw_doc = (
        payload["overrides"]
        if "overrides" in payload
        and isinstance(payload.get("overrides"), dict)
        and set(payload.keys()) <= {"overrides"}
        else payload
    )
    try:
        catalog.save_overrides(raw_doc)
    except CatalogOverrideValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "code": 200,
        "success": True,
        "data": _build_overrides_response(catalog),
    }


@router.patch("/options-overrides")
async def patch_options_overrides(
    payload: dict[str, Any], request: Request
) -> dict[str, Any]:
    catalog = _get_catalog(request)
    try:
        catalog.patch_overrides(payload)
    except CatalogOverrideValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "code": 200,
        "success": True,
        "data": _build_overrides_response(catalog),
    }
