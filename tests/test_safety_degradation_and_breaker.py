"""公共接缝测试（Ticket #35 Slice 4）：强制引导/未知遮挡原子熔断落库与当前 epoch 建筑位移局部降级。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest

from backend.app import create_app
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


def _make_frame_with_sensitive_top_bar(color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    # 顶栏头像/昵称隐私色块与钻石栏色块
    frame[105:200, 30:260] = (15, 235, 250)
    frame[155:215, 325:500] = (240, 30, 230)
    return frame


@pytest.mark.asyncio
async def test_forced_tutorial_trips_atomic_circuit_breaker_preserves_snapshot_saves_redacted_png_and_notifies(
    tmp_path: Path,
) -> None:
    """非 前往获取 上下文检出 NPC 对白引导时，原子触发熔断、保留停机前快照、落盘可预览脱敏截图并发送本地通知。"""
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore

    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"
    wall_ms = _ts_ms(2026, 12, 13, 15, 0, 0)
    from backend.engine.real_engine import RealExecutionEngine

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=lambda: wall_ms,
    )
    app.state.engines["wechat_vision"] = RealExecutionEngine(
        app.state.sink,
        clock=lambda: wall_ms,
        runtime_artifacts_dir=artifacts_dir,
        platform_ports=build_offline_platform_ports(frames=[], start_wall_ms=wall_ms).ports,
        enable_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        store = app.state.store
        sink = app.state.sink
        lifecycle = app.state.lifecycle

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "熔断集成号",
                        "channel": "微信小游戏",
                        "serverName": "301服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            account_id = created["id"]

            assert (await client.post(f"/api/game-accounts/{account_id}/start")).status_code == 200
            await lifecycle.drain()

            snap_before = store.get_runtime_snapshot(account_id)
            assert snap_before is not None
            epoch = snap_before["epoch"]
            modules_before = snap_before["modules"]
            assert "工厂" in modules_before

            # 注入升级 NPC 强制引导帧
            npc_frame = _make_frame_with_sensitive_top_bar((80, 95, 115))
            bundle = build_offline_platform_ports(
                frames=[("npc_upgrade", npc_frame)],
                template_store=VisionTemplateStore(),
                jitter_scale=0.0,
                start_wall_ms=wall_ms + 5_000,
            )
            bundle.ocr.register(
                "npc_upgrade",
                "npc_dialogue",
                [OcrLine("指挥官，点击建造新建筑解锁更多玩法", 0.99)],
            )

            snap_store = SanitizedSnapshotStore(artifacts_root=artifacts_dir, clock=bundle.clock)
            traj_logger = RollingJsonlTrajectoryLogger(
                artifacts_root=artifacts_dir, clock=bundle.clock
            )
            runtime = SafetyRuntime(
                ports=bundle.ports,
                account_id=account_id,
                epoch=epoch,
                account_name="熔断集成号",
                sink=sink,
                snapshot_store=snap_store,
                trajectory_logger=traj_logger,
            )

            passed, breaker = await runtime.resolve_connectivity_and_hud(in_go_get_context=False)
            assert passed is False
            assert breaker is not None
            assert breaker.fault_code == FaultCode.FORCED_TUTORIAL_GUIDE
            assert breaker.snapshot_path is not None
            assert bundle.raw_input.actions == []  # 零盲点点击

            # 1. SQLite 状态原子复位 is_started=False, run_status="error"，保留停机前快照
            acc_after = store.get_account(account_id)
            assert acc_after is not None
            assert acc_after["isStarted"] is False
            assert acc_after["runStatus"] == "error"

            evt_state = (
                await client.get(f"/api/game-accounts/evt-state?id={account_id}")
            ).json()["data"]
            assert evt_state["runStatus"] == "error"
            assert evt_state["modules"] == modules_before

            # 2. 事件历史携带 errorReason 与 meta.snapshotPath，且脱敏截图可通过受限路由直接预览
            events = (
                await client.get(f"/api/game-accounts/evt-history?id={account_id}&limit=5")
            ).json()["data"]["events"]
            assert events[0]["status"] == "error"
            assert events[0]["meta"]["faultCode"] == "FORCED_TUTORIAL_GUIDE"
            assert events[0]["meta"]["snapshotPath"] == breaker.snapshot_path

            img_resp = await client.get(
                f"/api/runtime-artifacts/snapshots/{account_id}/{breaker.snapshot_path}"
            )
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"].startswith("image/png")

            # 3. 发送了桌面本地通知并更新悬浮状态条为 error
            assert len(bundle.notifier.notifications) == 1
            assert bundle.notifier.notifications[0].level == "error"
            assert bundle.notifier.notifications[0].account_id == account_id
            assert bundle.overlay.states[-1].status == "error"


@pytest.mark.asyncio
async def test_building_location_failure_degrades_only_within_current_epoch_and_resets_on_new_epoch(
    tmp_path: Path,
) -> None:
    """建筑定位失败仅将其加入当前 epoch 局部降级集合、上报 warning 事件与卡片 alert，不熔断且新 epoch 自动清零。"""
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.vision.artifacts import SanitizedSnapshotStore

    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"
    wall_ms = _ts_ms(2026, 12, 13, 16, 0, 0)
    from backend.engine.real_engine import RealExecutionEngine

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=lambda: wall_ms,
    )
    app.state.engines["wechat_vision"] = RealExecutionEngine(
        app.state.sink,
        clock=lambda: wall_ms,
        runtime_artifacts_dir=artifacts_dir,
        platform_ports=build_offline_platform_ports(frames=[], start_wall_ms=wall_ms).ports,
        enable_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        store = app.state.store
        sink = app.state.sink
        lifecycle = app.state.lifecycle

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "降级测试号",
                        "channel": "微信小游戏",
                        "serverName": "302服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            account_id = created["id"]

            assert (await client.post(f"/api/game-accounts/{account_id}/start")).status_code == 200
            await lifecycle.drain()
            snap = store.get_runtime_snapshot(account_id)
            assert snap is not None
            epoch_1 = snap["epoch"]

            frame = _make_frame_with_sensitive_top_bar((120, 135, 150))
            bundle = build_offline_platform_ports(
                frames=[("moved_building", frame)],
                template_store=VisionTemplateStore(),
                jitter_scale=0.0,
                start_wall_ms=wall_ms + 3_000,
            )
            snap_store = SanitizedSnapshotStore(artifacts_root=artifacts_dir, clock=bundle.clock)
            runtime = SafetyRuntime(
                ports=bundle.ports,
                account_id=account_id,
                epoch=epoch_1,
                account_name="降级测试号",
                sink=sink,
                snapshot_store=snap_store,
            )

            rec = await runtime.report_building_degraded(
                "材料厂",
                module_card="工厂",
                reason="建筑坐标位移导致未检出气泡或面板标题",
                stage="stage1_factory_scan",
                frame_bgr=frame,
            )

            # 1. 受影响建筑加入当前 epoch 局部降级集合，其他建筑/HUD 模块不受影响
            assert runtime.degradation.is_building_degraded("材料厂") is True
            assert runtime.degradation.is_building_degraded("建材厂") is False
            assert rec.snapshot_path is not None

            # 2. 不触发全局安全熔断，账号仍处于 is_started=True 运行态
            acc_mid = store.get_account(account_id)
            assert acc_mid is not None
            assert acc_mid["isStarted"] is True
            assert acc_mid["runStatus"] == "running"
            assert bundle.notifier.notifications == []

            # 3. 卡片降级告警 layout.alert 格式符合 LogModuleCard.vue 契约
            alert = runtime.degradation.build_module_alert("工厂")
            assert alert is not None
            assert alert["type"] == "warning"
            assert "材料厂" in alert["message"]
            assert runtime.degradation.build_module_alert("居民需求") is None

            # 4. 上报了携带脱敏截图的 warning 聚合事件
            events = (
                await client.get(f"/api/game-accounts/evt-history?id={account_id}&limit=5")
            ).json()["data"]["events"]
            assert events[0]["status"] == "warning"
            assert events[0]["module"] == "工厂"
            assert events[0]["meta"]["snapshotPath"] == rec.snapshot_path
            assert events[0]["meta"]["faultCode"] == "BUILDING_LOCATION_DEGRADED"

            # 5. 切换至新 epoch 时局部降级集合自动清零
            runtime.reset_for_epoch("ep-new-session-2")
            assert runtime.degradation.is_building_degraded("材料厂") is False
            assert runtime.degradation.build_module_alert("工厂") is None


def test_real_engine_duty_loop_converts_forbidden_click_to_circuit_breaker() -> None:
    """实机回归（15:08 现场）：后台 _duty_loop 遇到穿透的 ForbiddenClickError 时必须用 FaultCode.FORBIDDEN_CLICK_BLOCKED 触发安全熔断与会话清理，绝不静默假死。"""
    import asyncio
    from types import SimpleNamespace
    from typing import Any
    from backend.engine.real_engine import RealExecutionEngine
    from backend.vision.hud_gate import FaultCode
    from backend.vision.ports import ForbiddenClickError

    engine = RealExecutionEngine.__new__(RealExecutionEngine)
    engine._scheduler_config = SimpleNamespace(idle_poll_s=0.01)  # type: ignore[assignment]
    triggered: list[dict[str, Any]] = []
    cleaned: list[int] = []

    class _FakeSafety:
        async def trigger_circuit_breaker(self, **kwargs: Any) -> Any:
            triggered.append(kwargs)
            return SimpleNamespace(**kwargs)

    fake_session = SimpleNamespace(epoch="ep-test", safety=_FakeSafety())
    engine._sessions = {2: fake_session}  # type: ignore[assignment]

    async def _boom_step(_account_id: int) -> str:
        raise ForbiddenClickError(
            zone_name="shortage_modal_buy_diamond",
            x=446.0,
            y=1216.0,
            original_x=446.0,
            original_y=1210.0,
            stage="post_jitter",
            label="treasure_loot_repair:repair_fleet_1",
        )

    async def _fake_cleanup(account_id: int) -> None:
        cleaned.append(account_id)
        engine._sessions.pop(account_id, None)

    engine.step_duty_cycle = _boom_step  # type: ignore[method-assign]
    engine._cleanup_after_circuit_breaker = _fake_cleanup  # type: ignore[method-assign]

    asyncio.run(engine._duty_loop(2, "ep-test"))
    assert len(triggered) == 1
    assert triggered[0]["fault_code"] is FaultCode.FORBIDDEN_CLICK_BLOCKED
    assert "shortage_modal_buy_diamond" in triggered[0]["reason"]
    assert cleaned == [2]
