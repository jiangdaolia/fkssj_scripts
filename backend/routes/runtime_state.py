"""同构运行快照 evt-state 与复合游标事件历史 evt-history 直读查询路由（零引擎阻塞）。"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Literal, Mapping

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from backend.engine.assembly import get_default_module_registry
from backend.engine.capabilities import (
    extract_engine_implemented_config_paths,
    resolve_account_card_capabilities,
)
from backend.engine.core.task_control import build_static_scheduler_snapshot
from backend.store.database import StateStore

router = APIRouter(prefix="/api/game-accounts", tags=["runtime-state"])
artifacts_router = APIRouter(prefix="/api/runtime-artifacts", tags=["runtime-artifacts"])

_SAFE_SNAPSHOT_FILENAME_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.(png|webp|jpg|jpeg)$",
    re.IGNORECASE,
)
_SNAPSHOT_MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def _get_store(request: Request) -> StateStore:
    return request.app.state.store


def _resolve_capabilities_for_account(
    store: StateStore,
    acc: Mapping[str, Any],
    *,
    capabilities_asset: Mapping[str, Any] | None = None,
    schema_asset: Mapping[str, Any] | None = None,
    engines: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    engine_type = str(acc.get("engineBinding", {}).get("engineType", "mock"))
    raw_caps = store.get_engine_capabilities(engine_type)
    implemented_paths: frozenset[str] | None = None
    if engine_type != "mock" and isinstance(engines, Mapping):
        implemented_paths = extract_engine_implemented_config_paths(engines.get(engine_type))
    return dict(
        resolve_account_card_capabilities(
            engine_type,
            raw_caps,
            capabilities_asset=capabilities_asset,
            schema_asset=schema_asset,
            implemented_config_paths=implemented_paths,
        )
    )


def _parse_client_chat_cursor(cursor: str | None, active_epoch: str) -> int | None:
    """解析格式为 chat:<epoch>:<seq> 的客户端聊天游标；跨 epoch 或格式不匹配时返回 None。"""
    if not cursor or not cursor.startswith("chat:"):
        return None
    parts = cursor.split(":")
    if len(parts) < 3:
        return None
    try:
        seq = int(parts[-1])
    except ValueError:
        return None
    cur_epoch = ":".join(parts[1:-1])
    if cur_epoch != active_epoch or seq < 0:
        return None
    return seq


def _build_chat_projection(
    chat_state: Mapping[str, Any],
    *,
    active_epoch: str,
    client_chat_cursor: str | None,
) -> tuple[dict[str, Any] | None, bool]:
    """根据服务端 chat_state 与客户端 chatCursor 构造全量或轻量增量聊天载荷。

    返回 `(chat_payload, chat_changed)`。
    """
    if not chat_state:
        return None, False

    current_seq = int(chat_state.get("chatSeq", 0))
    server_cursor = str(chat_state.get("cursor") or f"chat:{active_epoch}:{current_seq}")
    all_messages: list[dict[str, Any]] = list(chat_state.get("messages", []))
    order = [str(m.get("id")) for m in all_messages if m.get("id")]
    peers = copy.deepcopy(list(chat_state.get("peers", [])))
    loaded = copy.deepcopy(
        dict(
            chat_state.get(
                "loaded", {"world": True, "system": True, "private": True, "guild": True}
            )
        )
    )

    client_seq = _parse_client_chat_cursor(client_chat_cursor, active_epoch)
    if client_seq is None or client_seq > current_seq:
        # 首次拉取或跨 epoch：返回全量消息并标记 reset=True
        return (
            {
                "cursor": server_cursor,
                "unchanged": False,
                "reset": True,
                "messages": copy.deepcopy(all_messages),
                "upsert": copy.deepcopy(all_messages),
                "order": order,
                "peers": peers,
                "loaded": loaded,
            },
            client_chat_cursor is not None,
        )

    if client_seq == current_seq:
        return (
            {
                "cursor": server_cursor,
                "unchanged": True,
                "reset": False,
                "upsert": [],
                "order": order,
                "peers": peers,
                "loaded": loaded,
            },
            False,
        )

    # 同 epoch 且 client_seq < current_seq：仅下发新增/更新的 upsert 消息与最新 order
    delta_msgs = [
        copy.deepcopy(m)
        for m in all_messages
        if int(m.get("msgSeq", current_seq)) > client_seq
    ]
    return (
        {
            "cursor": server_cursor,
            "unchanged": False,
            "reset": False,
            "upsert": delta_msgs,
            "order": order,
            "peers": peers,
            "loaded": loaded,
        },
        True,
    )


@router.get("/evt-state")
async def get_account_evt_state(
    request: Request,
    id: int = Query(..., gt=0, description="角色档案正整数 ID"),
    stateVersion: int | None = Query(default=None, description="上次收到的快照 revision"),
    chatCursor: str | None = Query(default=None, description="聊天频道游标"),
) -> dict[str, Any]:
    store = _get_store(request)
    acc = store.get_account(id)
    snap = store.get_runtime_snapshot(id)
    if acc is None or snap is None:
        raise HTTPException(status_code=404, detail=f"角色档案 #{id} 不存在")

    active_epoch = str(snap["epoch"])
    assets = getattr(request.app.state, "assets", None)
    engines = getattr(request.app.state, "engines", None)
    capabilities = _resolve_capabilities_for_account(
        store,
        acc,
        capabilities_asset=getattr(assets, "capabilities", None),
        schema_asset=getattr(assets, "schema", None),
        engines=engines if isinstance(engines, Mapping) else None,
    )
    chat_payload, chat_changed = _build_chat_projection(
        snap["chatState"],
        active_epoch=active_epoch,
        client_chat_cursor=chatCursor,
    )

    same_state_revision = stateVersion is not None and stateVersion == snap["revision"]

    if same_state_revision and not chat_changed:
        unchanged = True
        response_modules: dict[str, Any] = {}
    elif same_state_revision and chat_changed and chat_payload is not None:
        # 仅聊天发生增量变化：仅返回轻量聊天增量模块，省去其余 24 个大模块传输
        unchanged = False
        response_modules = {
            "聊天": {
                "updatedAt": snap["updatedAt"],
                "layout": {
                    "schemaVersion": 2,
                    "chat": chat_payload,
                },
            }
        }
    else:
        unchanged = False
        response_modules = copy.deepcopy(snap["modules"])
        if chat_payload is not None:
            chat_mod = response_modules.get("聊天")
            if not isinstance(chat_mod, dict):
                chat_mod = {"updatedAt": snap["updatedAt"], "layout": {"schemaVersion": 2}}
            chat_layout = chat_mod.get("layout")
            if not isinstance(chat_layout, dict):
                chat_layout = {"schemaVersion": 2}
            chat_layout["chat"] = chat_payload
            chat_mod["layout"] = chat_layout
            response_modules["聊天"] = chat_mod

    response_data: dict[str, Any] = {
        "success": True,
        "protocol": 2,
        "revision": snap["revision"],
        "epoch": active_epoch,
        "online": snap["online"],
        "limited": snap["limited"],
        "stale": snap["stale"],
        "runStatus": snap["runStatus"],
        "startupReadyAtMs": snap["startupReadyAtMs"],
        "startupGraceWaiting": snap["startupGraceWaiting"],
        "serverNowMs": snap["serverNowMs"],
        "yieldReason": snap["yieldReason"],
        "yieldSource": snap["yieldSource"],
        "yieldForegroundApp": snap["yieldForegroundApp"],
        "updatedAt": snap["updatedAt"],
        "unchanged": unchanged,
        "engineType": str(acc["engineBinding"].get("engineType", "mock")),
        "capabilities": capabilities,
        "cardPrefs": acc["cardPrefs"],
        "roleCard": snap["roleCard"],
        "roleEntities": snap["roleEntities"],
        "modules": response_modules,
    }
    if not same_state_revision:
        scheduler_payload = snap.get("scheduler")
        if scheduler_payload is not None:
            response_data["scheduler"] = copy.deepcopy(scheduler_payload)
        else:
            cfg_rec = store.get_account_config(id)
            desired_cfg = cfg_rec["desiredConfig"] if cfg_rec is not None else {}
            now_ms = int(snap["serverNowMs"])
            daily_ledger = store.get_real_engine_daily_ledger(id, now_ms=now_ms)
            runtime_state = store.get_real_engine_runtime_state(id)
            pending_codes = store.list_pending_active_redeem_codes_for_account(
                id, include_failed=True
            )
            if not snap["online"] or snap["runStatus"] in ("stopped", "error"):
                fallback_q = "idle"
            elif snap["runStatus"] in ("cooling", "resting", "paused", "yielding"):
                fallback_q = "quiescent"
            else:
                fallback_q = "draining"
            response_data["scheduler"] = build_static_scheduler_snapshot(
                desired_config=desired_cfg,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                now_ms=now_ms,
                queue_state=fallback_q,
                registry=get_default_module_registry(),
                pending_redeem_codes=pending_codes,
            )

    return {
        "code": 200,
        "msg": "ok",
        "success": True,
        "data": response_data,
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


@router.get("/wave-logs")
async def get_account_wave_logs(
    request: Request,
    id: int = Query(..., gt=0, description="角色档案正整数 ID"),
    direction: Literal["older", "newer"] = Query(default="older"),
    limit: int = Query(default=50, ge=1, le=200),
    cursor: str | None = Query(default=None),
    module: str | None = Query(default=None),
    issuesOnly: bool = Query(default=False),
) -> dict[str, Any]:
    store = _get_store(request)
    try:
        result = store.query_wave_logs(
            id,
            direction=direction,
            limit=limit,
            cursor=cursor,
            module=module,
            issues_only=issuesOnly,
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


@artifacts_router.get("/snapshots/{account_id}/{filename:path}")
async def get_runtime_snapshot_artifact(
    account_id: int,
    filename: str,
    request: Request,
) -> FileResponse:
    """受限只读脱敏异常截图预览接口：严格校验角色 ID、安全文件名与目录边界，防止路径穿越与跨角色读取。"""
    if account_id <= 0:
        raise HTTPException(status_code=400, detail="非法角色档案 ID")

    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
        or not _SAFE_SNAPSHOT_FILENAME_RE.match(filename)
    ):
        raise HTTPException(status_code=400, detail="非法脱敏截图文件名")

    artifacts_root = Path(request.app.state.runtime_artifacts_dir)
    snapshots_root = (artifacts_root / "snapshots").resolve()
    account_dir = (snapshots_root / str(account_id)).resolve()
    if not account_dir.is_relative_to(snapshots_root):
        raise HTTPException(status_code=400, detail="非法角色截图目录路径")

    candidate = (account_dir / filename).resolve()
    if not candidate.is_relative_to(account_dir):
        raise HTTPException(status_code=400, detail="拒绝访问目录边界之外的文件")

    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="脱敏现场截图不存在或已过期清理")

    media_type = _SNAPSHOT_MEDIA_TYPES.get(candidate.suffix.lower(), "application/octet-stream")
    return FileResponse(
        candidate,
        media_type=media_type,
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )
