"""本地角色档案 CRUD、排序与状态查询路由（免商业鉴权）。"""

from __future__ import annotations

import asyncio
import copy
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.catalog.provider import CatalogProvider
from backend.engine.core.task_control import TaskControlConflictError
from backend.engine.lifecycle import AccountLifecycleScheduler
from backend.engine.protocol import ExecutionEngine
from backend.schema.assets import StaticAssetBundle
from backend.schema.normalizer import (
    collect_unknown_catalog_refs,
    enforce_locked_schema_fields,
)
from backend.store.database import EngineWindowConflictError, StateStore

router = APIRouter(prefix="/api/game-accounts", tags=["game-accounts"])

EngineType = Literal["mock", "wechat_vision"]


class EngineBindingPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engineType: EngineType = "mock"
    windowTitle: str | None = None
    windowId: str | int | None = None
    note: str | None = None

    def to_clean_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"engineType": self.engineType}
        if self.windowTitle is not None and self.windowTitle.strip():
            result["windowTitle"] = self.windowTitle.strip()
        if self.windowId is not None and str(self.windowId).strip():
            result["windowId"] = self.windowId
        if self.note is not None and self.note.strip():
            result["note"] = self.note.strip()
        return result


class CreateAccountPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nickname: str = Field(..., min_length=1, max_length=64)
    channel: str = Field(default="微信小游戏", min_length=1, max_length=48)
    platform: str | None = Field(default=None, max_length=48)
    serverName: str = Field(default="", max_length=48)
    server_name: str | None = Field(default=None, max_length=48)
    serverNo: str = Field(default="", max_length=48)
    server_no: str | None = Field(default=None, max_length=48)
    accountCode: str = Field(default="", max_length=64)
    account_code: str | None = Field(default=None, max_length=64)
    sortOrder: int | None = None
    sort_order: int | None = None
    engineBinding: EngineBindingPayload | None = None
    engine_binding: EngineBindingPayload | None = None

    @field_validator("nickname")
    @classmethod
    def validate_nickname_non_blank(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("角色展示名称不能为空")
        return trimmed

    @model_validator(mode="after")
    def validate_channel_non_blank(self) -> "CreateAccountPayload":
        resolved_channel = (self.platform if self.platform is not None else self.channel).strip()
        if not resolved_channel:
            raise ValueError("渠道标识不能为空")
        self.channel = resolved_channel
        return self


class UpdateAccountPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nickname: str | None = Field(default=None, max_length=64)
    channel: str | None = Field(default=None, max_length=48)
    platform: str | None = Field(default=None, max_length=48)
    serverName: str | None = Field(default=None, max_length=48)
    server_name: str | None = Field(default=None, max_length=48)
    serverNo: str | None = Field(default=None, max_length=48)
    server_no: str | None = Field(default=None, max_length=48)
    accountCode: str | None = Field(default=None, max_length=64)
    account_code: str | None = Field(default=None, max_length=64)
    sortOrder: int | None = None
    sort_order: int | None = None
    engineBinding: EngineBindingPayload | None = None
    engine_binding: EngineBindingPayload | None = None

    @field_validator("nickname")
    @classmethod
    def validate_optional_nickname(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("角色展示名称不能为空")
        return trimmed

    @field_validator("channel", "platform")
    @classmethod
    def validate_optional_channel(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("渠道标识不能为空")
        return trimmed


class ReorderAccountsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orderedIds: list[int] = Field(..., min_length=0, max_length=500)

    @field_validator("orderedIds")
    @classmethod
    def validate_positive_unique_ids(cls, ids: list[int]) -> list[int]:
        if any(aid <= 0 for aid in ids):
            raise ValueError("角色档案 ID 必须为正整数")
        if len(set(ids)) != len(ids):
            raise ValueError("orderedIds 包含重复的角色档案 ID")
        return ids



class CardPreferencesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    order: list[str] = Field(default_factory=list, max_length=200)
    hidden: list[str] = Field(default_factory=list, max_length=200)


class TaskPausePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    targetId: str | None = Field(default=None, min_length=1, max_length=128)
    taskId: str | None = Field(default=None, min_length=1, max_length=128)
    paused: bool

    @model_validator(mode="after")
    def validate_target_id(self) -> "TaskPausePayload":
        raw = self.targetId if self.targetId is not None else self.taskId
        clean = str(raw or "").strip()
        if not clean:
            raise ValueError("targetId 不能为空")
        self.targetId = clean
        return self


class ClearTaskDegradationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    taskId: str | None = Field(default=None, min_length=1, max_length=128)
    targetId: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_task_id(self) -> "ClearTaskDegradationPayload":
        raw = self.taskId if self.taskId is not None else self.targetId
        clean = str(raw or "").strip()
        if not clean:
            raise ValueError("taskId 不能为空")
        self.taskId = clean
        return self


class TriggerTaskPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    taskId: str | None = Field(default=None, min_length=1, max_length=128)
    targetId: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_task_id(self) -> "TriggerTaskPayload":
        raw = self.taskId if self.taskId is not None else self.targetId
        clean = str(raw or "").strip()
        if not clean:
            raise ValueError("taskId 不能为空")
        self.taskId = clean
        return self


def _get_store(request: Request) -> StateStore:
    return request.app.state.store


def _get_assets(request: Request) -> StaticAssetBundle:
    return request.app.state.assets


def _get_engine(request: Request, engine_type: str) -> ExecutionEngine:
    engines: dict[str, ExecutionEngine] = request.app.state.engines
    return engines.get(engine_type) or engines["mock"]


def _get_lifecycle(request: Request) -> AccountLifecycleScheduler:
    return request.app.state.lifecycle


@router.get("")
@router.get("/list")
async def list_game_accounts(request: Request) -> dict[str, Any]:
    store = _get_store(request)
    return {
        "code": 200,
        "success": True,
        "data": store.list_accounts(),
    }


@router.get("/player_records")
async def get_player_records(
    request: Request,
    ids: str = Query(default="", description="逗号分隔的角色档案正整数 ID（最多 100 个）"),
) -> dict[str, Any]:
    store = _get_store(request)
    parsed_ids: list[int] = []
    seen: set[int] = set()
    for token in ids.split(","):
        part = token.strip()
        if not part:
            continue
        if not part.isdigit():
            raise HTTPException(status_code=422, detail=f"非法角色档案 ID: {part}")
        val = int(part)
        if val <= 0 or val > 9_007_199_254_740_991:
            raise HTTPException(status_code=422, detail=f"角色档案 ID 越界: {part}")
        if val not in seen:
            seen.add(val)
            parsed_ids.append(val)
        if len(parsed_ids) >= 100:
            break

    return {
        "code": 200,
        "msg": "ok",
        "success": True,
        "data": {
            "results": store.get_player_records(parsed_ids),
        },
    }


@router.post("/reorder")
async def reorder_game_accounts(
    payload: ReorderAccountsPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    try:
        updated = store.reorder_accounts(payload.orderedIds)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "code": 200,
        "success": True,
        "data": updated,
    }


@router.get("/{account_id:int}")
async def get_game_account(account_id: int, request: Request) -> dict[str, Any]:
    account = _get_store(request).get_account(account_id)
    if account is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    return {"code": 200, "success": True, "data": account}


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_game_account(payload: CreateAccountPayload, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    assets = _get_assets(request)

    binding_model = payload.engineBinding or payload.engine_binding or EngineBindingPayload()
    server_name = (
        payload.server_name if payload.server_name is not None else payload.serverName
    ).strip()
    server_no = (payload.server_no if payload.server_no is not None else payload.serverNo).strip()
    account_code = (
        payload.account_code if payload.account_code is not None else payload.accountCode
    ).strip()
    sort_order = payload.sort_order if payload.sort_order is not None else payload.sortOrder

    created = store.create_account(
        nickname=payload.nickname,
        channel=payload.channel,
        server_name=server_name,
        server_no=server_no,
        account_code=account_code,
        sort_order=sort_order,
        engine_binding=binding_model.to_clean_dict(),
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    return {
        "code": 200,
        "success": True,
        "data": created,
    }


@router.patch("/{account_id}")
async def update_game_account(
    account_id: int, payload: UpdateAccountPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    channel = payload.platform if payload.platform is not None else payload.channel
    server_name_raw = (
        payload.server_name if payload.server_name is not None else payload.serverName
    )
    server_no_raw = payload.server_no if payload.server_no is not None else payload.serverNo
    account_code_raw = (
        payload.account_code if payload.account_code is not None else payload.accountCode
    )
    sort_order = payload.sort_order if payload.sort_order is not None else payload.sortOrder
    binding_model = payload.engineBinding or payload.engine_binding
    clean_binding = binding_model.to_clean_dict() if binding_model is not None else None

    old_engine_type = str(existing["engineBinding"].get("engineType", "mock"))
    new_engine_type = (
        str(clean_binding.get("engineType", old_engine_type))
        if clean_binding is not None
        else old_engine_type
    )
    engine_type_changed = new_engine_type != old_engine_type
    was_started = bool(existing["isStarted"])

    if engine_type_changed:
        await _get_lifecycle(request).stop_and_wait(
            account_id,
            _get_engine(request, old_engine_type),
            was_started=was_started,
        )

    updated = store.update_account(
        account_id,
        nickname=payload.nickname,
        channel=channel,
        server_name=server_name_raw.strip() if server_name_raw is not None else None,
        server_no=server_no_raw.strip() if server_no_raw is not None else None,
        account_code=account_code_raw.strip() if account_code_raw is not None else None,
        sort_order=sort_order,
        engine_binding=clean_binding,
    )
    assert updated is not None

    if engine_type_changed:
        rebind_epoch = f"rebind-{new_engine_type}-{account_id}-{updated['updatedAt']}"
        store.reset_runtime_snapshot_for_rebind(account_id, new_epoch=rebind_epoch)
        updated = store.get_account(account_id)

    return {
        "code": 200,
        "success": True,
        "data": updated,
    }


@router.post("/{account_id}/start")
async def start_game_account(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    if existing["isStarted"] and existing.get("runStatus") != "error":
        return {"code": 200, "success": True, "data": existing}

    cfg = store.get_account_config(account_id)
    assert cfg is not None
    try:
        accepted = store.begin_account_start(account_id)
    except EngineWindowConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    _get_lifecycle(request).schedule_start(
        account_id,
        engine,
        cfg["desiredConfig"],
        int(cfg["configRevision"]),
    )
    # 让出一次事件循环微步使后台任务启动至首个真实异步挂起点，但不等待慢速 I/O 完成
    await asyncio.sleep(0)
    return {"code": 200, "success": True, "data": store.get_account(account_id) or accepted}


@router.post("/{account_id}/stop")
async def stop_game_account(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    if not existing["isStarted"] and not existing.get("syncing"):
        updated = store.set_account_started(account_id, False)
        return {"code": 200, "success": True, "data": updated}

    accepted = store.begin_account_stop(account_id)
    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    _get_lifecycle(request).schedule_stop(account_id, engine)
    await asyncio.sleep(0)
    return {"code": 200, "success": True, "data": accepted}


@router.post("/{account_id}/pause")
async def pause_game_account(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    if not existing["isStarted"] or existing.get("runStatus") in ("stopped", "stopping", "error"):
        raise HTTPException(
            status_code=409,
            detail=f"角色档案「{existing['nickname']}」当前未处于活跃托管状态，无法暂停",
        )
    if existing.get("syncing") or existing.get("runStatus") == "starting":
        raise HTTPException(
            status_code=409,
            detail=f"角色档案「{existing['nickname']}」正在启动同步中，请稍后再暂停",
        )

    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    await _get_lifecycle(request).pause_and_wait(account_id, engine)
    updated = store.get_account(account_id)
    assert updated is not None
    return {"code": 200, "success": True, "data": updated}


@router.post("/{account_id}/resume")
async def resume_game_account(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    if not existing["isStarted"] or existing.get("runStatus") in ("stopped", "stopping", "error"):
        raise HTTPException(
            status_code=409,
            detail=f"角色档案「{existing['nickname']}」当前未处于活跃托管状态，无法继续",
        )
    if existing.get("syncing") or existing.get("runStatus") == "starting":
        raise HTTPException(
            status_code=409,
            detail=f"角色档案「{existing['nickname']}」正在启动同步中，请稍后再继续",
        )

    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    await _get_lifecycle(request).resume_and_wait(account_id, engine)
    updated = store.get_account(account_id)
    assert updated is not None
    return {"code": 200, "success": True, "data": updated}


@router.post("/{account_id}/tasks/pause")
async def set_game_account_task_paused(
    account_id: int, payload: TaskPausePayload, request: Request
) -> dict[str, Any]:
    """单任务/折叠分组轻量暂停与恢复（不修改期望配置、不递增配置修订号、停机/休眠/休息期均可预设）。"""
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    assert payload.targetId is not None
    try:
        result = await _get_lifecycle(request).set_task_paused_and_wait(
            account_id,
            engine,
            payload.targetId,
            payload.paused,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"code": 200, "success": True, "data": result}


@router.post("/{account_id}/tasks/clear-degradation")
async def clear_game_account_task_degradation(
    account_id: int, payload: ClearTaskDegradationPayload, request: Request
) -> dict[str, Any]:
    """解除当前会话内指定子任务（含单个贸易泊位、整组或 bootstrap）的任务降级（不修改期望配置）。"""
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    assert payload.taskId is not None
    try:
        result = await _get_lifecycle(request).clear_task_degradation_and_wait(
            account_id,
            engine,
            payload.taskId,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"code": 200, "success": True, "data": result}


@router.post("/{account_id}/tasks/trigger")
async def trigger_game_account_task_now(
    account_id: int, payload: TriggerTaskPayload, request: Request
) -> dict[str, Any]:
    """活跃调度队列单任务一键直接启动（仅执行该单任务及必要前置建账，倒计时按本次执行结果重算，不修改期望配置）。"""
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    if not existing["isStarted"] or existing.get("runStatus") in ("stopped", "stopping", "error"):
        raise HTTPException(
            status_code=409,
            detail=f"角色档案「{existing['nickname']}」当前未处于活跃托管状态，请先启动托管后再直接启动单任务",
        )
    if existing.get("syncing") or existing.get("runStatus") == "starting":
        raise HTTPException(
            status_code=409,
            detail=f"角色档案「{existing['nickname']}」正在启动同步中，请稍后再直接启动单任务",
        )
    if existing.get("runStatus") == "paused":
        raise HTTPException(
            status_code=409,
            detail=f"角色档案「{existing['nickname']}」当前处于手动暂停状态，请先继续运行后再直接启动单任务",
        )

    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    assert payload.taskId is not None
    try:
        result = await _get_lifecycle(request).trigger_task_now_and_wait(
            account_id,
            engine,
            payload.taskId,
        )
    except TaskControlConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"code": 200, "success": True, "data": result}


@router.delete("/{account_id}")
async def delete_game_account(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    existing = store.get_account(account_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    engine = _get_engine(request, str(existing["engineBinding"].get("engineType", "mock")))
    await _get_lifecycle(request).stop_and_wait(
        account_id,
        engine,
        was_started=bool(existing["isStarted"]),
    )

    deleted = store.delete_account(account_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")

    return {
        "code": 200,
        "success": True,
        "data": {"deletedId": account_id},
    }


@router.get("/{account_id}/config")
async def get_game_account_config(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    cfg = store.get_account_config(account_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    assets = _get_assets(request)
    catalog_provider: CatalogProvider = request.app.state.catalog
    desired_cfg = copy.deepcopy(cfg["desiredConfig"])
    enforce_locked_schema_fields(desired_cfg, assets)
    unknown_refs = collect_unknown_catalog_refs(
        desired_cfg, assets, catalog_provider.get_catalog()
    )
    return {
        "code": 200,
        "success": True,
        "data": {
            **cfg,
            "desiredConfig": desired_cfg,
            "unknownCatalogRefs": unknown_refs,
        },
    }


@router.get("/{account_id}/config/revisions")
async def list_game_account_config_revisions(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    revs = store.list_config_revisions(account_id)
    if revs is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    return {
        "code": 200,
        "success": True,
        "data": revs,
    }


@router.get("/{account_id}/card-prefs")
async def get_game_account_card_prefs(account_id: int, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    prefs = store.get_account_card_prefs(account_id)
    if prefs is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    return {
        "code": 200,
        "success": True,
        "data": prefs,
    }


@router.put("/{account_id}/card-prefs")
async def update_game_account_card_prefs(
    account_id: int, payload: CardPreferencesPayload, request: Request
) -> dict[str, Any]:
    store = _get_store(request)
    saved = store.save_account_card_prefs(
        account_id,
        {
            "version": payload.version,
            "order": payload.order,
            "hidden": payload.hidden,
        },
    )
    if saved is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{account_id} 不存在")
    return {
        "code": 200,
        "success": True,
        "data": saved,
    }
