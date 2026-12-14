"""后端公开接缝端到端测试（Ticket #32）：
五活跃子态透传、原子安全熔断、统一 pause/resume、单微信窗口 409 互斥与受限脱敏截图预览。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from backend.app import create_app
from backend.engine.real_engine import RealExecutionEngine
from backend.vision.testing import build_offline_platform_ports


def _bind_offline_real_engine(app, *, clock=None) -> RealExecutionEngine:
    bundle = build_offline_platform_ports(frames=[])
    real_eng = RealExecutionEngine(
        app.state.sink,
        clock=clock,
        platform_ports=bundle.ports,
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_eng
    return real_eng

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


@pytest.mark.asyncio
async def test_five_active_substates_and_atomic_circuit_breaker_via_http_seams(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    clock_now = [_ts_ms(2026, 12, 13, 14, 0, 0)]
    app = create_app(db_path=db_path, clock=lambda: clock_now[0])
    _bind_offline_real_engine(app, clock=lambda: clock_now[0])

    async with app.router.lifespan_context(app):
        sink = app.state.sink
        store = app.state.store
        lifecycle = app.state.lifecycle

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机主号",
                        "channel": "微信小游戏",
                        "serverName": "201服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            account_id = created["id"]

            # 启动真实引擎角色并排空两阶段同步
            start_resp = await client.post(f"/api/game-accounts/{account_id}/start")
            assert start_resp.status_code == 200
            await lifecycle.drain()

            snap_before = store.get_runtime_snapshot(account_id)
            assert snap_before is not None
            epoch = snap_before["epoch"]
            original_modules = snap_before["modules"]
            assert "工厂" in original_modules
            assert store.get_scheduling_projection(account_id) is not None

            # 依次推送五种活跃子态，确认 list / player_records / evt-state 均精准透传，不被误归一为 running
            for substate in ("running", "cooling", "yielding", "paused", "resting"):
                clock_now[0] += 5_000
                await sink.push_snapshot(
                    account_id,
                    epoch=epoch,
                    online=True,
                    run_status=substate,
                    role_card=snap_before["roleCard"],
                    modules=original_modules,
                    updated_at=clock_now[0],
                )

                list_items = (await client.get("/api/game-accounts/list")).json()["data"]
                acc_item = next(x for x in list_items if x["id"] == account_id)
                assert acc_item["isStarted"] is True
                assert acc_item["isOnline"] is True
                assert acc_item["runStatus"] == substate

                pr_items = (
                    await client.get(f"/api/game-accounts/player_records?ids={account_id}")
                ).json()["data"]["results"]
                assert len(pr_items) == 1
                assert pr_items[0]["isStarted"] is True
                assert pr_items[0]["isOnline"] is True
                assert pr_items[0]["status"] == substate
                assert pr_items[0]["runtime"]["status"] == substate

                evt_state = (
                    await client.get(f"/api/game-accounts/evt-state?id={account_id}")
                ).json()["data"]
                assert evt_state["online"] is True
                assert evt_state["runStatus"] == substate

            # 触发原子安全熔断：单事务内复位 is_started=False、置 run_status="error"、
            # 100% 保留停机前快照与已实现模块数据、清空活动排产投影、追加带 errorReason 与 meta.snapshotPath 的 error 事件
            clock_now[0] += 10_000
            breaker_res = await sink.trip_circuit_breaker(
                account_id,
                epoch,
                reason="检测到未知全屏弹窗遮挡，已触发安全熔断停止",
                snapshot_path="20261213-140035-unknown-modal.png",
                fault_code="UNKNOWN_BLOCKING_MODAL",
                stage="hud_gate",
            )
            assert breaker_res is not None

            # 1. 账号列表与 player_records 反映 isStarted=False, isOnline=False, status="error"
            acc_after = store.get_account(account_id)
            assert acc_after is not None
            assert acc_after["isStarted"] is False
            assert acc_after["isOnline"] is False
            assert acc_after["runStatus"] == "error"

            pr_after = (
                await client.get(f"/api/game-accounts/player_records?ids={account_id}")
            ).json()["data"]["results"][0]
            assert pr_after["isStarted"] is False
            assert pr_after["isOnline"] is False
            assert pr_after["status"] == "error"
            assert pr_after["runtime"]["status"] == "error"

            # 2. 停机前最后快照与模块数据 100% 完整保留，活动排产投影已清空
            evt_after = (
                await client.get(f"/api/game-accounts/evt-state?id={account_id}")
            ).json()["data"]
            assert evt_after["online"] is False
            assert evt_after["runStatus"] == "error"
            assert evt_after["modules"] == original_modules
            assert store.get_scheduling_projection(account_id) is None

            # 3. 追加了携带 errorReason 与 meta.snapshotPath / faultCode / stage 的 error 事件
            hist = (
                await client.get(f"/api/game-accounts/evt-history?id={account_id}&limit=10")
            ).json()["data"]["events"]
            err_ev = hist[0]
            assert err_ev["status"] == "error"
            assert err_ev["errorReason"] == "检测到未知全屏弹窗遮挡，已触发安全熔断停止"
            assert err_ev["meta"]["snapshotPath"] == "20261213-140035-unknown-modal.png"
            assert err_ev["meta"]["faultCode"] == "UNKNOWN_BLOCKING_MODAL"
            assert err_ev["meta"]["stage"] == "hud_gate"


@pytest.mark.asyncio
async def test_unified_pause_and_resume_for_mock_and_real_engines(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "console.db"
    clock_now = [_ts_ms(2026, 12, 13, 14, 0, 0)]
    app = create_app(db_path=db_path, clock=lambda: clock_now[0])
    _bind_offline_real_engine(app, clock=lambda: clock_now[0])

    async with app.router.lifespan_context(app):
        lifecycle = app.state.lifecycle
        mock_engine = app.state.engines["mock"]
        real_engine = app.state.engines["wechat_vision"]

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            mock_acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟测试号",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            real_acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机测试号",
                        "channel": "微信小游戏",
                        "serverName": "102服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            mock_id, real_id = mock_acc["id"], real_acc["id"]

            # 1. 不存在角色 -> 404；未启动角色调用 pause / resume -> 409 Conflict
            assert (await client.post("/api/game-accounts/99999/pause")).status_code == 404
            assert (await client.post("/api/game-accounts/99999/resume")).status_code == 404
            assert (await client.post(f"/api/game-accounts/{mock_id}/pause")).status_code == 409
            assert (await client.post(f"/api/game-accounts/{mock_id}/resume")).status_code == 409
            assert (await client.post(f"/api/game-accounts/{real_id}/pause")).status_code == 409
            assert (await client.post(f"/api/game-accounts/{real_id}/resume")).status_code == 409

            # 2. 启动模拟角色 -> pause 冻结虚拟时钟推进 -> resume 恢复推进
            assert (await client.post(f"/api/game-accounts/{mock_id}/start")).status_code == 200
            await lifecycle.drain()

            pause_mock = await client.post(f"/api/game-accounts/{mock_id}/pause")
            assert pause_mock.status_code == 200
            assert pause_mock.json()["data"]["isStarted"] is True
            assert pause_mock.json()["data"]["isOnline"] is True
            assert pause_mock.json()["data"]["runStatus"] == "paused"

            snap_paused = (
                await client.get(f"/api/game-accounts/evt-state?id={mock_id}")
            ).json()["data"]
            assert snap_paused["runStatus"] == "paused"
            rev_when_paused = snap_paused["revision"]

            # 暂停期间拨动虚拟时钟 60 秒：MockEngine 必须冻结推进，快照 revision 不增长
            clock_now[0] += 60_000
            await mock_engine.advance_to(clock_now[0], account_id=mock_id)
            snap_still_paused = (
                await client.get(f"/api/game-accounts/evt-state?id={mock_id}")
            ).json()["data"]
            assert snap_still_paused["runStatus"] == "paused"
            assert snap_still_paused["revision"] == rev_when_paused

            # 恢复运行后状态切回 running 且后续虚拟时钟恢复推进
            clock_now[0] += 5_000
            resume_mock = await client.post(f"/api/game-accounts/{mock_id}/resume")
            assert resume_mock.status_code == 200
            assert resume_mock.json()["data"]["runStatus"] == "running"

            rev_after_resume = (
                await client.get(f"/api/game-accounts/evt-state?id={mock_id}")
            ).json()["data"]["revision"]
            clock_now[0] += 30_000
            await mock_engine.advance_to(clock_now[0], account_id=mock_id)
            rev_after_advance = (
                await client.get(f"/api/game-accounts/evt-state?id={mock_id}")
            ).json()["data"]["revision"]
            assert rev_after_advance > rev_after_resume

            # 3. 启动真实引擎角色 -> pause -> 热更新配置仍保持 paused -> resume 恢复 running
            assert (await client.post(f"/api/game-accounts/{real_id}/start")).status_code == 200
            await lifecycle.drain()

            pause_real = await client.post(f"/api/game-accounts/{real_id}/pause")
            assert pause_real.status_code == 200
            assert pause_real.json()["data"]["runStatus"] == "paused"
            assert real_engine.get_run_status(real_id) == "paused"

            # 暂停期间热更新期望配置，不应自动解除手动暂停
            cfg_resp = (await client.get(f"/api/game-accounts/{real_id}/config")).json()["data"]
            cfg_body = cfg_resp["desiredConfig"]
            cfg_body["basic"]["hostingTime"] = "00:00-23:59"
            put_resp = await client.put(
                f"/api/game-accounts/{real_id}/config",
                json={"desiredConfig": cfg_body, "note": "暂停中热更"},
            )
            assert put_resp.status_code == 200
            assert real_engine.get_run_status(real_id) == "paused"
            assert (
                await client.get(f"/api/game-accounts/evt-state?id={real_id}")
            ).json()["data"]["runStatus"] == "paused"

            # 手动 resume 后恢复 running，并写入恢复事件
            resume_real = await client.post(f"/api/game-accounts/{real_id}/resume")
            assert resume_real.status_code == 200
            assert resume_real.json()["data"]["runStatus"] == "running"
            assert real_engine.get_run_status(real_id) == "running"

            hist_real = (
                await client.get(f"/api/game-accounts/evt-history?id={real_id}&limit=10")
            ).json()["data"]["events"]
            titles = [e["title"] for e in hist_real]
            assert any("暂停" in t for t in titles)
            assert any("恢复" in t for t in titles)


@pytest.mark.asyncio
async def test_single_wechat_window_409_conflict_across_all_active_substates_and_mock_isolation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    clock_now = [_ts_ms(2026, 12, 13, 14, 0, 0)]
    app = create_app(db_path=db_path, clock=lambda: clock_now[0])
    _bind_offline_real_engine(app, clock=lambda: clock_now[0])

    async with app.router.lifespan_context(app):
        sink = app.state.sink
        store = app.state.store
        lifecycle = app.state.lifecycle
        real_engine = app.state.engines["wechat_vision"]

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            real_a = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机大号A",
                        "channel": "微信小游戏",
                        "serverName": "301服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            mock_c = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟伴随号C",
                        "channel": "微信小游戏",
                        "serverName": "302服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            real_b = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机小号B",
                        "channel": "微信小游戏",
                        "serverName": "303服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]

            id_a, id_c, id_b = real_a["id"], mock_c["id"], real_b["id"]

            # 1. 角色 A 刚受理启动（starting 态）即触发互斥拒绝角色 B
            store.begin_account_start(id_a)
            assert store.get_account(id_a)["runStatus"] == "starting"
            conflict_starting = await client.post(f"/api/game-accounts/{id_b}/start")
            assert conflict_starting.status_code == 409
            assert "真机大号A" in conflict_starting.json()["detail"]
            assert store.get_account(id_b)["isStarted"] is False

            # 先复位角色 A 再走正常 HTTP 启动完成，获得合法 epoch
            store.set_account_started(id_a, False)
            assert (await client.post(f"/api/game-accounts/{id_a}/start")).status_code == 200
            await lifecycle.drain()

            # 模拟角色 C 即使在真机角色 A 运行期间也能照常启动，互不干扰
            assert (await client.post(f"/api/game-accounts/{id_c}/start")).status_code == 200
            await lifecycle.drain()
            assert store.get_account(id_c)["isStarted"] is True
            assert store.get_account(id_c)["runStatus"] == "running"

            snap_a = store.get_runtime_snapshot(id_a)
            assert snap_a is not None
            epoch_a = snap_a["epoch"]

            # 2. 角色 A 在全部 5 个活跃子态下，启动角色 B 均返回 409 且角色 A 毫发无损
            for active_substate in ("running", "cooling", "yielding", "paused", "resting"):
                clock_now[0] += 5_000
                await sink.push_snapshot(
                    id_a,
                    epoch=epoch_a,
                    online=True,
                    run_status=active_substate,
                    role_card=snap_a["roleCard"],
                    modules=snap_a["modules"],
                    updated_at=clock_now[0],
                )
                conflict_resp = await client.post(f"/api/game-accounts/{id_b}/start")
                assert conflict_resp.status_code == 409
                assert "真机大号A" in conflict_resp.json()["detail"]

                # 原运行角色不受任何影响，角色 B 保持停机
                cur_a = store.get_account(id_a)
                cur_b = store.get_account(id_b)
                assert cur_a["isStarted"] is True
                assert cur_a["runStatus"] == active_substate
                assert cur_a["epoch"] == epoch_a
                assert cur_b["isStarted"] is False
                assert cur_b["runStatus"] == "stopped"

            # 3. 进程内二次防御：直接调用 real_engine.start(id_b) 也会被互斥锁拒绝且不破坏 A
            cfg_b = store.get_account_config(id_b)
            assert cfg_b is not None
            with pytest.raises(RuntimeError, match="互斥"):
                await real_engine.start(id_b, cfg_b["desiredConfig"], cfg_b["configRevision"])
            assert real_engine.get_active_epoch(id_a) == epoch_a
            assert real_engine.get_active_epoch(id_b) is None

            # 4. 角色 A 触发安全熔断（或停止）释放窗口后，角色 B 可正常启动
            await sink.trip_circuit_breaker(
                id_a,
                epoch_a,
                reason="测试熔断释放微信窗口占用",
                fault_code="TEST_RELEASE",
                stage="test",
            )
            await real_engine.stop(id_a)
            start_b = await client.post(f"/api/game-accounts/{id_b}/start")
            assert start_b.status_code == 200
            await lifecycle.drain()
            assert store.get_account(id_b)["isStarted"] is True
            assert store.get_account(id_b)["runStatus"] == "running"


@pytest.mark.asyncio
async def test_restricted_runtime_snapshot_artifact_endpoint_and_traversal_guards(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"
    snap_dir_1 = artifacts_dir / "snapshots" / "1"
    snap_dir_2 = artifacts_dir / "snapshots" / "2"
    snap_dir_1.mkdir(parents=True, exist_ok=True)
    snap_dir_2.mkdir(parents=True, exist_ok=True)

    # 1x1 最小有效 PNG 字节头与外置敏感文件
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake-sanitized-png"
    webp_bytes = b"RIFF\x10\x00\x00\x00WEBPVP8 fake-webp"
    secret_bytes = b"SECRET_OTHER_ACCOUNT"

    (snap_dir_1 / "20261213-143000-unknown-modal.png").write_bytes(png_bytes)
    (snap_dir_1 / "20261213-143001-degraded.webp").write_bytes(webp_bytes)
    (snap_dir_1 / "notes.txt").write_bytes(b"plain text not allowed")
    (snap_dir_2 / "other-account.png").write_bytes(secret_bytes)

    outside_file = tmp_path / "outside.png"
    outside_file.write_bytes(b"OUTSIDE_SECRET")
    symlink_path = snap_dir_1 / "escape-link.png"
    symlink_path.symlink_to(outside_file)

    app = create_app(db_path=db_path, runtime_artifacts_dir=artifacts_dir)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. 合法 PNG / WebP 读取成功
            ok_png = await client.get(
                "/api/runtime-artifacts/snapshots/1/20261213-143000-unknown-modal.png"
            )
            assert ok_png.status_code == 200
            assert ok_png.content == png_bytes
            assert ok_png.headers["content-type"].startswith("image/png")
            assert ok_png.headers.get("x-content-type-options") == "nosniff"

            ok_webp = await client.get(
                "/api/runtime-artifacts/snapshots/1/20261213-143001-degraded.webp"
            )
            assert ok_webp.status_code == 200
            assert ok_webp.content == webp_bytes
            assert ok_webp.headers["content-type"].startswith("image/webp")

            # 2. 跨角色文件访问返回 404
            cross_acc = await client.get(
                "/api/runtime-artifacts/snapshots/1/other-account.png"
            )
            assert cross_acc.status_code == 404

            # 3. 路径穿越、斜杠、反斜杠、非法后缀、隐藏文件与目录外符号链接全部拒绝（400/404）
            blocked_urls = [
                "/api/runtime-artifacts/snapshots/1/..%2F2%2Fother-account.png",
                "/api/runtime-artifacts/snapshots/1/..%5C2%5Cother-account.png",
                "/api/runtime-artifacts/snapshots/1/sub/file.png",
                "/api/runtime-artifacts/snapshots/1/notes.txt",
                "/api/runtime-artifacts/snapshots/1/.hidden.png",
                "/api/runtime-artifacts/snapshots/1/escape-link.png",
                "/api/runtime-artifacts/snapshots/0/20261213-143000-unknown-modal.png",
            ]
            for url in blocked_urls:
                resp = await client.get(url)
                assert resp.status_code in (400, 404), f"{url} unexpectedly returned {resp.status_code}"
                assert resp.content != secret_bytes
                assert resp.content != b"OUTSIDE_SECRET"



