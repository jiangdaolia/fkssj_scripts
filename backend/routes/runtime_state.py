"""同构运行快照 evt-state 与复合游标事件历史 evt-history 直读查询路由（零引擎阻塞）。"""

from __future__ import annotations

import copy
from typing import Any, Literal, Mapping

from fastapi import APIRouter, HTTPException, Query, Request

from backend.engine.capabilities import resolve_account_card_capabilities
from backend.engine.protocol import ExecutionEngine
from backend.store.database import StateStore

router = APIRouter(prefix="/api/game-accounts", tags=["runtime-state"])


def _get_store(request: Request) -> StateStore:
    return request.app.state.store


def _resolve_capabilities_for_account(
    request: Request, acc: Mapping[str, Any]
) -> dict[str, str]:
    engine_type = str(acc.get("engineBinding", {}).get("engineType", "mock"))
    engines: dict[str, ExecutionEngine] = request.app.state.engines
    engine = engines.get(engine_type)
    raw_caps = engine.get_capabilities() if engine is not None else {"default": "unimplemented"}
    return dict(resolve_account_card_capabilities(engine_type, raw_caps))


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
    capabilities = _resolve_capabilities_for_account(request, acc)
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

    return {
        "code": 200,
        "msg": "ok",
        "success": True,
        "data": {
            "success": True,
            "protocol": 2,
            "revision": snap["revision"],
            "epoch": active_epoch,
            "online": snap["online"],
            "limited": snap["limited"],
            "stale": snap["stale"],
            "runStatus": snap["runStatus"],
            "updatedAt": snap["updatedAt"],
            "unchanged": unchanged,
            "engineType": str(acc["engineBinding"].get("engineType", "mock")),
            "capabilities": capabilities,
            "cardPrefs": acc["cardPrefs"],
            "roleCard": snap["roleCard"],
            "roleEntities": snap["roleEntities"],
            "modules": response_modules,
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
