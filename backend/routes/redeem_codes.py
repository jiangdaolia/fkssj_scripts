"""全局游戏兑换码池管理、五态分角色台账、过期熔断重激活与单角色重试路由。"""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.engine.protocol import ExecutionEngine
from backend.store.database import StateStore

router = APIRouter(prefix="/api/console/redeem-codes", tags=["redeem-codes"])

_BATCH_SPLIT_RE = re.compile(r"[\r\n,;，；]+")


class BatchRegisterRedeemCodesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    codes: list[str] | None = Field(default=None, max_length=500)
    rawText: str | None = Field(default=None, max_length=32768)
    code: str | None = Field(default=None, max_length=128)
    note: str = Field(default="", max_length=200)
    enabled: bool = True

    def extract_tokens(self) -> list[str]:
        tokens: list[str] = []
        if self.codes:
            for item in self.codes:
                trimmed = item.strip()
                if trimmed:
                    tokens.append(trimmed)
        if self.rawText:
            for part in _BATCH_SPLIT_RE.split(self.rawText):
                trimmed = part.strip()
                if trimmed:
                    tokens.append(trimmed)
        if self.code:
            trimmed = self.code.strip()
            if trimmed:
                tokens.append(trimmed)
        return tokens

    @model_validator(mode="after")
    def validate_has_at_least_one_code(self) -> "BatchRegisterRedeemCodesPayload":
        tokens = self.extract_tokens()
        if not tokens:
            raise ValueError("请至少输入一个非空的游戏兑换码")
        if any(len(tok) > 128 for tok in tokens):
            raise ValueError("单个游戏兑换码长度不能超过 128 个字符")
        return self


class UpdateRedeemCodePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str | None = Field(default=None, max_length=200)
    enabled: bool | None = None
    reactivate: bool = False


def _get_store(request: Request) -> StateStore:
    return request.app.state.store


async def _notify_engines_redeem_updated(request: Request) -> None:
    engines: dict[str, ExecutionEngine] = request.app.state.engines
    seen_ids: set[int] = set()
    for engine in engines.values():
        obj_id = id(engine)
        if obj_id in seen_ids:
            continue
        seen_ids.add(obj_id)
        await engine.on_redeem_codes_updated()


@router.get("")
async def list_redeem_codes(request: Request) -> dict[str, Any]:
    store = _get_store(request)
    return {
        "code": 200,
        "success": True,
        "data": store.list_redeem_codes_with_ledgers(),
    }


@router.post("", status_code=status.HTTP_201_CREATED)
async def batch_register_redeem_codes(
    payload: BatchRegisterRedeemCodesPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    result = store.batch_register_redeem_codes(
        payload.extract_tokens(),
        note=payload.note,
        enabled=payload.enabled,
    )
    if payload.enabled and result["createdCount"] > 0:
        await _notify_engines_redeem_updated(request)
        # 重新读取包含引擎即时核销结果的新增条目详情
        refreshed_created = []
        for item in result["created"]:
            detail = store.get_redeem_code_detail(int(item["id"]))
            if detail is not None:
                refreshed_created.append(detail)
        result["created"] = refreshed_created

    return {
        "code": 200,
        "success": True,
        "data": result,
    }


@router.patch("/{code_id}")
async def update_redeem_code(
    code_id: int, payload: UpdateRedeemCodePayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    updated = store.update_redeem_code(
        code_id,
        note=payload.note,
        enabled=payload.enabled,
        reactivate=payload.reactivate,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"游戏兑换码 #{code_id} 不存在")

    if updated["enabled"] and (
        updated["globalStatus"] == "active"
        or updated.get("realStatus") == "active"
        or updated.get("mockStatus") == "active"
    ):
        await _notify_engines_redeem_updated(request)
        refreshed = store.get_redeem_code_detail(code_id)
        if refreshed is not None:
            updated = refreshed

    return {
        "code": 200,
        "success": True,
        "data": updated,
    }


@router.post("/{code_id}/accounts/{account_id}/retry")
async def retry_redeem_code_for_account(
    code_id: int, account_id: int, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    try:
        updated = store.retry_account_redeem_code(code_id, account_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if updated["enabled"] and (
        updated["globalStatus"] == "active"
        or updated.get("realStatus") == "active"
        or updated.get("mockStatus") == "active"
    ):
        await _notify_engines_redeem_updated(request)
        refreshed = store.get_redeem_code_detail(code_id)
        if refreshed is not None:
            updated = refreshed

    return {
        "code": 200,
        "success": True,
        "data": updated,
    }


@router.delete("/{code_id}")
async def delete_redeem_code(code_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    deleted = store.delete_redeem_code(code_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"游戏兑换码 #{code_id} 不存在")
    return {
        "code": 200,
        "success": True,
        "data": {"deletedId": code_id},
    }
