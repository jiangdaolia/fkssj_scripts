"""工单 #79 公开接缝测试：
1. SQLite `paused_tasks_json` 与 `runtime_snapshots.scheduler_json` 幂等迁移、级联删除与停机保留；
2. 单任务轻量控制（`set_task_paused` / `clear_task_degradation`）HTTP 全栈接缝（`RealExecutionEngine` 与 `MockEngine`）；
3. 冷启动水合边界（忽略停机前残留短休眠、水合未跨日 `finished(daily)` / 长冷却 `waiting_schedule` / `manual_paused`）；
4. `evt-state.scheduler` 顶层载荷、仅输出已启用任务与 `stateVersion` 去重；
5. macOS 悬浮状态条低频一行调度摘要与防高频重绘去重。
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


def _create_sample_account(store: StateStore, *, engine_type: str = "wechat_vision") -> dict:
    assets = load_static_asset_bundle()
    return store.create_account(
        nickname="测试角色",
        channel="微信小游戏",
        server_name="101服",
        server_no="101",
        account_code="",
        sort_order=None,
        engine_binding={"engineType": engine_type},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )


def test_sqlite_paused_tasks_and_scheduler_snapshot_migration_persistence_and_cascade(
    tmp_path: Path,
) -> None:
    """旧库无 paused_tasks_json / scheduler_json 列时幂等升级；持久化读写、停机冻结保留与删除角色级联清理。"""
    db_path = tmp_path / "legacy.db"
    clock_now = [_ts_ms(2026, 12, 15, 10, 0, 0)]

    # 1. 先构造不含新列的旧版表结构，验证 init_schema 幂等 ALTER TABLE 迁移
    raw_conn = sqlite3.connect(str(db_path))
    raw_conn.executescript(
        """
        CREATE TABLE game_accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nickname TEXT NOT NULL,
            account_code TEXT NOT NULL DEFAULT '',
            channel TEXT NOT NULL,
            server_name TEXT NOT NULL DEFAULT '',
            server_no TEXT NOT NULL DEFAULT '',
            sort_order INTEGER NOT NULL DEFAULT 0,
            is_started INTEGER NOT NULL DEFAULT 0,
            sync_state TEXT NOT NULL DEFAULT 'idle',
            active_epoch TEXT NOT NULL DEFAULT 'ep-0',
            epoch_awaiting_bind INTEGER NOT NULL DEFAULT 1,
            retired_epochs_json TEXT NOT NULL DEFAULT '[]',
            engine_binding_json TEXT NOT NULL,
            event_card_prefs_json TEXT NOT NULL,
            desired_config_json TEXT NOT NULL,
            config_revision INTEGER NOT NULL DEFAULT 1,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE runtime_snapshots (
            account_id INTEGER PRIMARY KEY REFERENCES game_accounts(id) ON DELETE CASCADE,
            epoch TEXT NOT NULL,
            revision INTEGER NOT NULL DEFAULT 0,
            online INTEGER NOT NULL DEFAULT 0,
            limited INTEGER NOT NULL DEFAULT 0,
            stale INTEGER NOT NULL DEFAULT 0,
            run_status TEXT NOT NULL DEFAULT 'stopped',
            role_card_json TEXT NOT NULL,
            role_entities_json TEXT,
            modules_json TEXT NOT NULL,
            chat_state_json TEXT NOT NULL,
            runtime_metadata_json TEXT,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE real_engine_runtime_state (
            account_id INTEGER PRIMARY KEY REFERENCES game_accounts(id) ON DELETE CASCADE,
            idle_chest_last_claimed_at INTEGER,
            idle_chest_next_due_at INTEGER,
            training_bubble_last_claimed_at INTEGER,
            training_bubble_next_due_at INTEGER,
            floater_last_scanned_at INTEGER,
            floater_next_due_at INTEGER,
            last_cooldown_tier TEXT NOT NULL DEFAULT '',
            next_wake_min_at INTEGER,
            next_wake_max_at INTEGER,
            next_wake_at INTEGER,
            farm_plots_json TEXT NOT NULL DEFAULT '{}',
            cooldowns_json TEXT NOT NULL DEFAULT '{}',
            updated_at INTEGER NOT NULL
        );
        """
    )
    raw_conn.commit()
    raw_conn.close()

    store = StateStore(db_path, clock=lambda: clock_now[0])
    # 再次初始化验证幂等无异常
    store._init_schema()

    acc = _create_sample_account(store)
    aid = acc["id"]

    # 2. 初始 pausedTasks 为空列表，写入后排序去重持久化
    assert store.get_real_engine_runtime_state(aid)["pausedTasks"] == []
    assert store.get_paused_tasks(aid) == []

    saved = store.set_paused_tasks(aid, ["island.floater:scan", "island.cargo", "island.cargo"])
    assert saved == ["island.cargo", "island.floater:scan"]
    assert store.get_paused_tasks(aid) == ["island.cargo", "island.floater:scan"]

    # 更新模块冷却不应覆盖 paused_tasks_json
    store.update_module_cooldowns(aid, "island.floater", {"nextDueAt": clock_now[0] + 900_000})
    assert store.get_paused_tasks(aid) == ["island.cargo", "island.floater:scan"]

    # 3. 写入 runtime_snapshots.scheduler_json（即使未启动也可预设刷新并递增 revision）
    sample_scheduler = {
        "queueState": "idle",
        "runningTaskId": None,
        "runningDisplayName": None,
        "ledgerFreshness": "stale",
        "nextWakeAtMs": None,
        "nextWakeKind": None,
        "tasks": [
            {
                "taskId": "island.cargo:berth_1",
                "groupId": "island.cargo",
                "displayName": "贸易订单 · 1号泊位",
                "state": "suspended",
                "reason": "manual_paused",
                "configuredTier": "P1",
                "effectiveTier": "P1",
                "inheritedFrom": None,
                "waitSummary": "",
                "wakeAtMs": None,
                "canPause": True,
                "canClearDegraded": False,
            }
        ],
        "bootstrapTasks": [],
    }
    rev1 = store.update_runtime_snapshot_scheduler(aid, sample_scheduler, updated_at=clock_now[0])
    assert rev1 == 1
    snap1 = store.get_runtime_snapshot(aid)
    assert snap1 is not None
    assert snap1["revision"] == 1
    assert snap1["online"] is False
    assert snap1["runStatus"] == "stopped"
    assert snap1["scheduler"] == sample_scheduler

    # 模拟服务重启：新开 StateStore 实例，pausedTasks 与 scheduler 快照均完整保留
    store_restarted = StateStore(db_path, clock=lambda: clock_now[0] + 5_000)
    assert store_restarted.get_paused_tasks(aid) == ["island.cargo", "island.floater:scan"]
    snap_after_restart = store_restarted.get_runtime_snapshot(aid)
    assert snap_after_restart is not None
    assert snap_after_restart["scheduler"] == sample_scheduler

    # 冻结快照必须完整保留最后已知 scheduler 载荷
    rev_frozen = store_restarted.freeze_runtime_snapshot(aid)
    assert rev_frozen == 2
    snap_frozen = store_restarted.get_runtime_snapshot(aid)
    assert snap_frozen is not None
    assert snap_frozen["scheduler"] == sample_scheduler

    # 4. 删除角色时同库外键级联清理 real_engine_runtime_state 与 runtime_snapshots
    assert store_restarted.delete_account(aid) is True
    assert store_restarted.get_paused_tasks(aid) == []
    assert store_restarted.get_runtime_snapshot(aid) is None


@pytest.mark.asyncio
async def test_http_task_pause_across_substates_restart_persistence_and_cold_start_hydration(
    tmp_path: Path,
) -> None:
    """HTTP 全栈接缝：停机/冷却/休息/手动暂停/运行态暂停与恢复、bootstrap 拒停、island.cargo 整组联动、
    不递增 configRevision、服务重启保护停机保留暂停、冷启动忽略旧短休眠并水合 daily/长冷却/manual_paused。"""
    import httpx
    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine
    from backend.vision.testing import build_offline_platform_ports

    db_path = tmp_path / "data" / "console.db"
    # 14:00 处于默认 08:00-23:00 托管时间窗内
    clock_now = [_ts_ms(2026, 12, 15, 14, 0, 0)]

    def _make_app():
        app = create_app(db_path=db_path, clock=lambda: clock_now[0])
        bundle = build_offline_platform_ports(frames=[], start_wall_ms=clock_now[0])
        real_eng = RealExecutionEngine(
            app.state.sink,
            clock=lambda: clock_now[0],
            platform_ports=bundle.ports,
            enable_background_loop=False,
        )
        app.state.engines["wechat_vision"] = real_eng
        return app, real_eng, bundle

    app, real_eng, bundle = _make_app()
    async with app.router.lifespan_context(app):
        store = app.state.store
        lifecycle = app.state.lifecycle
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "调度主号",
                        "channel": "微信小游戏",
                        "serverName": "201服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            aid = acc["id"]

            # 明确开启部分玩法并关闭 island.floater（验证关闭玩法绝不进入 evt-state.scheduler）
            cfg_resp = await client.get(f"/api/game-accounts/{aid}/config")
            cfg = cfg_resp.json()["data"]["desiredConfig"]
            cfg["basic"]["hostingTime"] = "08:00-23:00"
            cfg["island"]["cargo"] = True
            cfg["island"]["resident"]["enabled"] = True
            cfg["island"]["farm"]["enabled"] = True
            cfg["island"]["farm"]["harvest"] = True
            cfg["island"]["farm"]["plantingEnabled"] = True
            cfg["island"]["factory"]["enabled"] = True
            cfg["island"]["factory"]["gain"] = True
            cfg["island"]["factory"]["produce"] = True
            cfg["island"]["building"]["enabled"] = True
            cfg["island"]["building"]["collect"] = True
            cfg["battle"]["trial"]["enabled"] = True
            cfg["welfare"]["dailyTask"] = True
            cfg["welfare"]["otherRewards"] = True
            cfg["gather"]["floater"] = False
            cfg["gather"]["salvage"] = True

            save_resp = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg, "note": "初始化测试开关"},
            )
            assert save_resp.status_code == 200
            rev_before_controls = save_resp.json()["data"]["configRevision"]
            revs_before = (
                await client.get(f"/api/game-accounts/{aid}/config/revisions")
            ).json()["data"]["revisions"]

            # 1. 停机态预设暂停：禁止暂停 4 项 bootstrap 任务
            for boot_id in (
                "island.basic:calibration",
                "island.building:collector",
                "island.farm:harvest",
                "island.factory:collect",
            ):
                bad_resp = await client.post(
                    f"/api/game-accounts/{aid}/tasks/pause",
                    json={"targetId": boot_id, "paused": True},
                )
                assert bad_resp.status_code == 422
                assert "bootstrap" in bad_resp.json()["detail"]

            # 2. 停机态传入单个泊位 island.cargo:berth_2 -> 按 island.cargo 折叠分组整组联动暂停
            pause_cargo = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.cargo:berth_2", "paused": True},
            )
            assert pause_cargo.status_code == 200
            pc_data = pause_cargo.json()["data"]
            assert pc_data["targetId"] == "island.cargo"
            assert pc_data["paused"] is True
            assert pc_data["affectedTaskIds"] == [
                "island.cargo:berth_1",
                "island.cargo:berth_2",
                "island.cargo:berth_3",
            ]
            assert pc_data["pausedTasks"] == ["island.cargo"]
            assert pc_data["scheduler"]["queueState"] == "idle"
            # 关闭的 island.floater:scan 绝不出现在 tasks 中
            task_map = {t["taskId"]: t for t in pc_data["scheduler"]["tasks"]}
            assert "island.floater:scan" not in task_map
            for bid in ("island.cargo:berth_1", "island.cargo:berth_2", "island.cargo:berth_3"):
                assert task_map[bid]["groupId"] == "island.cargo"
                assert task_map[bid]["state"] == "suspended"
                assert task_map[bid]["reason"] == "manual_paused"
                assert task_map[bid]["canPause"] is True
            # 确认所有 bootstrap 项 canPause=False
            boot_map = {b["taskId"]: b for b in pc_data["scheduler"]["bootstrapTasks"]}
            assert "island.basic:calibration" in boot_map
            assert all(b["canPause"] is False for b in pc_data["scheduler"]["bootstrapTasks"])

            # 停机预设绝对不修改期望配置、不递增 configRevision、不拉起账号
            acc_stopped = (await client.get(f"/api/game-accounts/{aid}")).json()["data"]
            assert acc_stopped["isStarted"] is False
            assert acc_stopped["configRevision"] == rev_before_controls
            revs_after = (
                await client.get(f"/api/game-accounts/{aid}/config/revisions")
            ).json()["data"]["revisions"]
            assert len(revs_after) == len(revs_before)

            # 3. 写入 SQLite 每日台账（当日完结）、长冷却与残留短休眠（模拟上次停机前留下的短休眠）
            store.update_real_engine_daily_ledger(
                aid,
                now_ms=clock_now[0],
                fixed_reduction_calibrated=True,
                evening_tasks_claimed=True,
                trials_exhausted_patch={"heroExp": True, "forge": True, "petExp": True},
            )
            long_cd_due = clock_now[0] + 3 * 3600 * 1000
            stale_short_wake = clock_now[0] + 7 * 60 * 1000
            store.update_real_engine_runtime_state(
                aid,
                now_ms=clock_now[0],
                idle_chest_next_due_at=long_cd_due,
                last_cooldown_tier="busy",
                next_wake_at=stale_short_wake,
            )

            # 4. 手动启动新会话：忽略旧 5~10 分钟短休眠立刻进入 running/draining，并一次性水合 SQLite 台账
            start_resp = await client.post(f"/api/game-accounts/{aid}/start")
            assert start_resp.status_code == 200
            await lifecycle.drain()

            evt_started = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert evt_started["online"] is True
            assert evt_started["runStatus"] == "running"
            sched_started = evt_started["scheduler"]
            assert sched_started["queueState"] == "draining"
            assert sched_started["nextWakeAtMs"] is None
            started_tasks = {t["taskId"]: t for t in sched_started["tasks"]}
            started_boots = {b["taskId"]: b for b in sched_started["bootstrapTasks"]}
            # 水合持久化 manual_paused
            assert started_tasks["island.cargo:berth_1"]["state"] == "suspended"
            assert started_tasks["island.cargo:berth_1"]["reason"] == "manual_paused"
            # 水合未跨日 finished(daily)
            assert started_tasks["battle.trial:sweep"]["state"] == "finished"
            assert started_tasks["battle.trial:sweep"]["reason"] == "daily"
            assert started_tasks["welfare.daily:evening_tasks"]["state"] == "finished"
            assert started_tasks["welfare.daily:evening_tasks"]["reason"] == "daily"
            assert started_boots["island.basic:calibration"]["state"] == "finished"
            assert started_boots["island.basic:calibration"]["reason"] == "daily"
            # 水合未到期长冷却 waiting_schedule
            assert started_tasks["welfare.daily:idle_chest"]["state"] == "waiting"
            assert started_tasks["welfare.daily:idle_chest"]["reason"] == "waiting_schedule"
            assert started_tasks["welfare.daily:idle_chest"]["wakeAtMs"] == long_cd_due

            # 5. 验证 evt-state 的 stateVersion 去重机制
            rev_s = evt_started["revision"]
            evt_same = (
                await client.get(
                    f"/api/game-accounts/evt-state?id={aid}&stateVersion={rev_s}"
                )
            ).json()["data"]
            assert evt_same["unchanged"] is True
            assert evt_same["modules"] == {}
            assert "scheduler" not in evt_same

            # 6. 轮间冷却期预设暂停/恢复：更新写库与快照 revision，绝不打破当前 cooling 休眠
            session = real_eng._sessions[aid]
            cool_wake_at = clock_now[0] + 6 * 60 * 1000
            session.run_status = "cooling"
            session.set_wake_window(
                cooldown_tier="regular",
                next_wake_min_at=clock_now[0] + 5 * 60 * 1000,
                next_wake_max_at=clock_now[0] + 10 * 60 * 1000,
                next_wake_at=cool_wake_at,
            )
            await real_eng._push_session_snapshot(session, now_ms=clock_now[0])
            session.wake_event.clear()

            cool_evt_before = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert cool_evt_before["runStatus"] == "cooling"
            assert cool_evt_before["scheduler"]["queueState"] == "quiescent"
            assert cool_evt_before["scheduler"]["nextWakeAtMs"] == cool_wake_at
            assert cool_evt_before["scheduler"]["nextWakeKind"] == "regular"

            pause_in_cool = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.gather.salvage:collect", "paused": True},
            )
            assert pause_in_cool.status_code == 200
            assert session.run_status == "cooling"
            assert session.next_wake_at == cool_wake_at
            assert session.wake_event.is_set() is False
            cool_evt_after = (
                await client.get(
                    f"/api/game-accounts/evt-state?id={aid}&stateVersion={cool_evt_before['revision']}"
                )
            ).json()["data"]
            assert cool_evt_after["unchanged"] is False
            assert cool_evt_after["runStatus"] == "cooling"
            assert cool_evt_after["scheduler"]["nextWakeAtMs"] == cool_wake_at
            cool_tasks = {t["taskId"]: t for t in cool_evt_after["scheduler"]["tasks"]}
            assert cool_tasks["island.gather.salvage:collect"]["state"] == "suspended"
            assert cool_tasks["island.gather.salvage:collect"]["reason"] == "manual_paused"

            # 7. 手动暂停态与托管休息态预设解除：同样绝不打破 paused / resting
            assert (await client.post(f"/api/game-accounts/{aid}/pause")).status_code == 200
            session.wake_event.clear()
            unpause_cargo = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.cargo", "paused": False},
            )
            assert unpause_cargo.status_code == 200
            assert session.run_status == "paused"
            assert session.paused is True
            assert session.wake_event.is_set() is False
            assert unpause_cargo.json()["data"]["pausedTasks"] == [
                "island.gather.salvage:collect"
            ]

            # 切入托管休息态再预设暂停
            session.paused = False
            session.run_status = "resting"
            rest_wake_at = clock_now[0] + 9 * 3600 * 1000
            session.set_wake_window(
                cooldown_tier="resting",
                next_wake_min_at=rest_wake_at,
                next_wake_max_at=rest_wake_at,
                next_wake_at=rest_wake_at,
            )
            await real_eng._push_session_snapshot(session, now_ms=clock_now[0])
            session.wake_event.clear()

            pause_in_rest = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.cargo", "paused": True},
            )
            assert pause_in_rest.status_code == 200
            assert session.run_status == "resting"
            assert session.next_wake_at == rest_wake_at
            assert session.wake_event.is_set() is False

            # 验证既有只读排产投影与能力接口零破坏且职责纯净不混杂 scheduler
            proj_resp = await client.get(f"/api/game-accounts/{aid}/scheduling-projection")
            assert proj_resp.status_code == 200
            proj_data = proj_resp.json()["data"]
            assert isinstance(proj_data["projection"], dict)
            assert "scheduler" not in proj_data

            # 验证首页 list / player_records 携带极简 schedulerSummary（供下游 #82 首页一行简报）
            list_items = (await client.get("/api/game-accounts/list")).json()["data"]
            acc_item = next(x for x in list_items if x["id"] == aid)
            assert acc_item["schedulerSummary"]["queueState"] == "quiescent"
            assert acc_item["schedulerSummary"]["nextWakeAtMs"] == rest_wake_at
            pr_items = (
                await client.get(f"/api/game-accounts/player_records?ids={aid}")
            ).json()["data"]["results"]
            assert pr_items[0]["runtime"]["schedulerSummary"]["queueState"] == "quiescent"

            # 确认整个过程中 configRevision 始终未递增
            assert (
                await client.get(f"/api/game-accounts/{aid}/config")
            ).json()["data"]["configRevision"] == rev_before_controls

    # 8. 模拟服务重启：新开 FastAPI 应用 + lifespan 恢复策略 -> 保持 is_started=False，持久化暂停集与最后调度快照完整保留
    clock_now[0] += 30_000
    app2, _real_eng2, _bundle2 = _make_app()
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://testserver"
        ) as client2:
            acc_restarted = (await client2.get(f"/api/game-accounts/{aid}")).json()["data"]
            assert acc_restarted["isStarted"] is False
            assert app2.state.store.get_paused_tasks(aid) == [
                "island.cargo",
                "island.gather.salvage:collect",
            ]
            evt_after_restart = (
                await client2.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert evt_after_restart["online"] is False
            restarted_tasks = {
                t["taskId"]: t for t in evt_after_restart["scheduler"]["tasks"]
            }
            assert restarted_tasks["island.cargo:berth_1"]["reason"] == "manual_paused"
            assert (
                restarted_tasks["island.gather.salvage:collect"]["reason"]
                == "manual_paused"
            )


@pytest.mark.asyncio
async def test_http_clear_task_degradation_subtask_berth_bootstrap_and_running_pause_preempt(
    tmp_path: Path,
) -> None:
    """HTTP 全栈接缝：单泊位/整组/bootstrap 精准解除降级并刷新卡片 layout.alert，
    运行中任务被暂停立刻触发安全检查点抢占信号并撤销账本预留，且 configRevision 零递增。"""
    import httpx
    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine
    from backend.vision.testing import build_offline_platform_ports

    db_path = tmp_path / "data" / "console.db"
    clock_now = [_ts_ms(2026, 12, 15, 15, 0, 0)]
    app = create_app(db_path=db_path, clock=lambda: clock_now[0])
    bundle = build_offline_platform_ports(frames=[], start_wall_ms=clock_now[0])
    real_eng = RealExecutionEngine(
        app.state.sink,
        clock=lambda: clock_now[0],
        platform_ports=bundle.ports,
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_eng

    async with app.router.lifespan_context(app):
        lifecycle = app.state.lifecycle
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "降级控制号",
                        "channel": "微信小游戏",
                        "serverName": "202服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            aid = acc["id"]

            cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"][
                "desiredConfig"
            ]
            cfg["basic"]["hostingTime"] = "08:00-23:00"
            cfg["island"]["cargo"] = True
            cfg["island"]["factory"]["enabled"] = True
            cfg["island"]["factory"]["produce"] = True
            save_r = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg, "note": "enable cargo"},
            )
            cfg_rev = save_r.json()["data"]["configRevision"]

            # 停机态解除降级返回清晰提示且不报错
            stop_clear = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "island.cargo:berth_1"},
            )
            assert stop_clear.status_code == 200
            assert stop_clear.json()["data"]["cleared"] is False
            assert stop_clear.json()["data"]["clearedTaskIds"] == []
            assert stop_clear.json()["data"]["message"]

            # 启动会话
            assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
            await lifecycle.drain()

            scheduler = real_eng.get_task_scheduler(aid)
            assert scheduler is not None
            session = real_eng._sessions[aid]
            assert session.modular_ctx is not None

            # 模拟 1 号泊位、2 号泊位与 bootstrap 减时校准发生局部任务降级
            scheduler.mark_task_degraded(
                "island.cargo:berth_1",
                reason="1号泊位OCR异常",
                ctx=session.modular_ctx,
                now_ms=clock_now[0],
            )
            scheduler.mark_task_degraded(
                "island.cargo:berth_2",
                reason="2号泊位装箱异常",
                ctx=session.modular_ctx,
                now_ms=clock_now[0],
            )
            scheduler.mark_task_degraded(
                "island.basic:calibration",
                reason="藏品弹窗识别异常",
                ctx=session.modular_ctx,
                now_ms=clock_now[0],
            )
            await real_eng._push_session_snapshot(session, now_ms=clock_now[0])

            evt_deg = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            tmap = {t["taskId"]: t for t in evt_deg["scheduler"]["tasks"]}
            bmap = {b["taskId"]: b for b in evt_deg["scheduler"]["bootstrapTasks"]}
            assert tmap["island.cargo:berth_1"]["canClearDegraded"] is True
            assert tmap["island.cargo:berth_2"]["canClearDegraded"] is True
            assert bmap["island.basic:calibration"]["canClearDegraded"] is True
            assert evt_deg["modules"]["贸易港口"]["layout"]["alert"] is not None

            # 1. 精确解除单个泊位 island.cargo:berth_1，不影响 berth_2
            c1 = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "island.cargo:berth_1"},
            )
            assert c1.status_code == 200
            c1_data = c1.json()["data"]
            assert c1_data["cleared"] is True
            assert c1_data["clearedTaskIds"] == ["island.cargo:berth_1"]
            tmap1 = {t["taskId"]: t for t in c1_data["scheduler"]["tasks"]}
            assert tmap1["island.cargo:berth_1"]["state"] == "ready"
            assert tmap1["island.cargo:berth_1"]["canClearDegraded"] is False
            assert tmap1["island.cargo:berth_2"]["state"] == "suspended"
            assert tmap1["island.cargo:berth_2"]["reason"] == "degraded"

            # 2. 对未降级的 berth_1 再次调用 -> 返回清晰状态提示
            c1_again = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "island.cargo:berth_1"},
            )
            assert c1_again.status_code == 200
            assert c1_again.json()["data"]["cleared"] is False
            assert c1_again.json()["data"]["message"]

            # 3. 整组一键解除 island.cargo -> 解除剩余已降级 berth_2 并清空贸易港口卡片 alert
            c_grp = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "island.cargo"},
            )
            assert c_grp.status_code == 200
            assert c_grp.json()["data"]["cleared"] is True
            assert c_grp.json()["data"]["clearedTaskIds"] == ["island.cargo:berth_2"]
            evt_after_grp = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert evt_after_grp["modules"]["贸易港口"]["layout"].get("alert") is None

            # 4. 解除 bootstrap 任务降级
            c_boot = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "island.basic:calibration"},
            )
            assert c_boot.status_code == 200
            assert c_boot.json()["data"]["cleared"] is True
            assert c_boot.json()["data"]["clearedTaskIds"] == ["island.basic:calibration"]
            bmap_after = {
                b["taskId"]: b for b in c_boot.json()["data"]["scheduler"]["bootstrapTasks"]
            }
            assert bmap_after["island.basic:calibration"]["state"] == "ready"
            assert bmap_after["island.basic:calibration"]["canClearDegraded"] is False

            # 5. 运行中任务被暂停：立即触发软抢占信号并撤销共享资源账本预留
            slot_b1 = scheduler._slots["island.cargo:berth_1"]
            slot_b1.is_running = True
            slot_b1.running_started_at_ms = clock_now[0]
            if scheduler.ledger is not None:
                scheduler.ledger.set_inventory_snapshot(stock={"布匹": 5}, in_progress={})
                scheduler.ledger.set_task_demands(
                    "island.cargo:berth_1", {"布匹": 3}, require_full_completion=True
                )
                assert scheduler.ledger.gap_plan.reservations_by_source.get(
                    "island.cargo:berth_1"
                ) == {"布匹": 3}

            pause_running = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.cargo", "paused": True},
            )
            assert pause_running.status_code == 200
            assert scheduler.should_preempt_running(now_ms=clock_now[0]) is True
            if scheduler.ledger is not None:
                assert (
                    "island.cargo:berth_1"
                    not in scheduler.ledger.gap_plan.reservations_by_source
                )
            slot_b1.is_running = False

            # 未知 taskId 返回 422
            bad_clear = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "nonexistent.task:x"},
            )
            assert bad_clear.status_code == 422

            # 校验全程未改动期望配置与修订号
            assert (
                await client.get(f"/api/game-accounts/{aid}/config")
            ).json()["data"]["configRevision"] == cfg_rev


@pytest.mark.asyncio
async def test_mock_engine_task_control_protocol_parity_and_evt_state_dedup(
    tmp_path: Path,
) -> None:
    """MockEngine 完整兼容 set_task_paused / clear_task_degradation 与 evt-state.scheduler，
    路由层零引擎类型分支，且 stateVersion 去重与聊天增量均不破坏 scheduler。"""
    import httpx
    from backend.app import create_app

    db_path = tmp_path / "data" / "console.db"
    clock_now = [_ts_ms(2026, 12, 15, 14, 0, 0)]
    app = create_app(db_path=db_path, clock=lambda: clock_now[0])

    async with app.router.lifespan_context(app):
        lifecycle = app.state.lifecycle
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟调度号",
                        "channel": "微信小游戏",
                        "serverName": "S1",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid = acc["id"]

            assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
            await lifecycle.drain()

            evt0 = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert isinstance(evt0["scheduler"], dict)
            assert evt0["scheduler"]["queueState"] in ("draining", "quiescent", "idle")
            assert isinstance(evt0["scheduler"]["tasks"], list)
            assert isinstance(evt0["scheduler"]["bootstrapTasks"], list)

            # 通过同一 HTTP 路由暂停贸易分组（禁停 bootstrap）
            bad_boot = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.farm:harvest", "paused": True},
            )
            assert bad_boot.status_code == 422

            p_resp = await client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.cargo", "paused": True},
            )
            assert p_resp.status_code == 200
            p_data = p_resp.json()["data"]
            assert p_data["targetId"] == "island.cargo"
            assert p_data["pausedTasks"] == ["island.cargo"]
            assert p_data["revision"] > evt0["revision"]

            # 解除降级协议兼容（无降级时返回清晰提示）
            c_resp = await client.post(
                f"/api/game-accounts/{aid}/tasks/clear-degradation",
                json={"taskId": "island.cargo:berth_1"},
            )
            assert c_resp.status_code == 200
            assert c_resp.json()["data"]["cleared"] is False
            assert c_resp.json()["data"]["message"]

            # stateVersion 去重校验
            evt1 = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            evt1_same = (
                await client.get(
                    f"/api/game-accounts/evt-state?id={aid}&stateVersion={evt1['revision']}"
                )
            ).json()["data"]
            assert evt1_same["unchanged"] is True
            assert "scheduler" not in evt1_same

            # 停机后保留最后已知调度态
            assert (await client.post(f"/api/game-accounts/{aid}/stop")).status_code == 200
            await lifecycle.drain()
            evt_stopped = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert evt_stopped["online"] is False
            assert evt_stopped["scheduler"] is not None
            assert evt_stopped["scheduler"]["queueState"] == "idle"


def test_macos_overlay_bar_low_frequency_scheduler_summary_and_redraw_dedup() -> None:
    """macOS 桌面悬浮状态条单测：极简一行调度摘要仅在子状态切换、当前运行任务切换或进入休眠倒计时分钟变化时刷新，杜绝高频重绘。"""
    from backend.vision.macos.overlay_bar import (
        MacOSOverlayBar,
        format_overlay_scheduler_label,
    )
    from backend.vision.ports import OverlayState

    renders: list[tuple[str, str, str]] = []

    class CountingPanelDriver:
        def show(self) -> None:
            pass

        def hide(self) -> None:
            pass

        def set_frame(self, quartz_rect: tuple[float, float, float, float]) -> None:
            pass

        def render(self, *, text: str, button_title: str, color_hex: str) -> None:
            renders.append((text, button_title, color_hex))

    bar = MacOSOverlayBar(panel_driver=CountingPanelDriver())
    base_ms = _ts_ms(2026, 12, 15, 14, 0, 0)

    # 1. 运行中 + 任务名
    assert (
        format_overlay_scheduler_label("running", running_task_name="贸易订单")
        == "运行中 · 贸易订单"
    )
    bar.update_scheduler_summary(
        status="running",
        account_name="主号",
        running_task_name="贸易订单",
        now_ms=base_ms,
    )
    assert len(renders) == 1
    assert renders[-1][0] == "[主号] 运行中 · 贸易订单"
    assert renders[-1][1] == "暂停"

    # 2. 内部原子步骤高频重复调用（子状态与运行任务未变）-> 零额外重绘
    for step in range(20):
        bar.update_scheduler_summary(
            status="running",
            account_name="主号",
            running_task_name="贸易订单",
            now_ms=base_ms + step * 500,
        )
    assert len(renders) == 1

    # 3. 当前 running 任务切换 -> 触发 1 次刷新
    bar.update_scheduler_summary(
        status="running",
        account_name="主号",
        running_task_name="工厂排产",
        now_ms=base_ms + 15_000,
    )
    assert len(renders) == 2
    assert renders[-1][0] == "[主号] 运行中 · 工厂排产"

    # 4. 进入轮间冷却（6 分钟后唤醒）-> 触发 1 次刷新
    wake_at = base_ms + 6 * 60 * 1000
    bar.update_scheduler_summary(
        status="cooling",
        account_name="主号",
        next_wake_at_ms=wake_at,
        next_wake_kind="regular",
        now_ms=base_ms + 5_000,
    )
    assert len(renders) == 3
    assert renders[-1][0] == "[主号] 轮间冷却 · 约 6 分钟后唤醒"

    # 5. 同一分钟档内多次推进时钟 -> 零额外重绘
    for offset_s in (10, 25, 45, 55):
        bar.update_scheduler_summary(
            status="cooling",
            account_name="主号",
            next_wake_at_ms=wake_at,
            next_wake_kind="regular",
            now_ms=base_ms + offset_s * 1000,
        )
    assert len(renders) == 3

    # 6. 跨过分钟档进入 5 分钟倒计时 -> 触发 1 次刷新
    bar.update_scheduler_summary(
        status="cooling",
        account_name="主号",
        next_wake_at_ms=wake_at,
        next_wake_kind="regular",
        now_ms=base_ms + 65 * 1000,
    )
    assert len(renders) == 4
    assert renders[-1][0] == "[主号] 轮间冷却 · 约 5 分钟后唤醒"

    # 7. 手动暂停子状态切换 -> 触发 1 次刷新；同态重复 update 不重绘
    bar.update(OverlayState(status="paused", label="手动暂停中", account_name="主号", paused=True))
    bar.update(OverlayState(status="paused", label="手动暂停中", account_name="主号", paused=True))
    assert len(renders) == 5
    assert renders[-1][0] == "[主号] 手动暂停中"
    assert renders[-1][1] == "继续"


@pytest.mark.asyncio
async def test_real_engine_overlay_summary_refreshes_only_on_substate_task_or_minute_change(
    tmp_path: Path,
) -> None:
    """RealExecutionEngine 集成 MacOSOverlayBar：仅在子状态、运行任务切换或冷却倒计时跨分钟档时刷新悬浮条。"""
    from dataclasses import replace
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine
    from backend.vision.macos.overlay_bar import MacOSOverlayBar
    from backend.vision.testing import build_offline_platform_ports

    renders: list[tuple[str, str, str]] = []

    class CountingPanelDriver:
        def show(self) -> None:
            pass

        def hide(self) -> None:
            pass

        def set_frame(self, quartz_rect: tuple[float, float, float, float]) -> None:
            pass

        def render(self, *, text: str, button_title: str, color_hex: str) -> None:
            renders.append((text, button_title, color_hex))

    db_path = tmp_path / "overlay_engine.db"
    clock_now = [_ts_ms(2026, 12, 15, 14, 0, 0)]
    store = StateStore(db_path, clock=lambda: clock_now[0])
    sink = EngineSink(store)
    acc = _create_sample_account(store)
    aid = acc["id"]
    cfg = store.get_account_config(aid)["desiredConfig"]
    cfg["basic"]["hostingTime"] = "08:00-23:00"

    bar = MacOSOverlayBar(panel_driver=CountingPanelDriver())
    bundle = build_offline_platform_ports(frames=[], start_wall_ms=clock_now[0])
    ports = replace(bundle.ports, overlay_bar=bar)
    eng = RealExecutionEngine(
        sink,
        clock=lambda: clock_now[0],
        platform_ports=ports,
        enable_background_loop=False,
    )

    await eng.start(aid, cfg, 1)
    assert len(renders) == 1

    # 切入运行中任务「贸易订单」并重复同步多次 -> 仅增 1 次渲染
    for _ in range(10):
        eng.sync_overlay_for_scheduler(aid, running_task_name="贸易订单")
    assert len(renders) == 2
    assert renders[-1][0] == "[测试角色] 运行中 · 贸易订单"

    # 切入轮间冷却（6 分钟后唤醒）并在同分钟内多次推进 step_duty_cycle -> 仅增 1 次渲染
    session = eng._sessions[aid]
    wake_at = clock_now[0] + 6 * 60 * 1000
    session.run_status = "cooling"
    session.set_wake_window(
        cooldown_tier="regular",
        next_wake_min_at=clock_now[0] + 5 * 60 * 1000,
        next_wake_max_at=clock_now[0] + 10 * 60 * 1000,
        next_wake_at=wake_at,
        next_wake_kind="regular",
    )
    for sec in (5, 20, 40):
        clock_now[0] = wake_at - 6 * 60 * 1000 + sec * 1000
        assert await eng.step_duty_cycle(aid) == "cooling_wait"
    assert len(renders) == 3
    assert renders[-1][0] == "[测试角色] 轮间冷却 · 约 6 分钟后唤醒"

    # 跨过分钟边界进入 5 分钟档 -> 再触发 1 次刷新
    clock_now[0] = wake_at - 5 * 60 * 1000 + 5_000
    assert await eng.step_duty_cycle(aid) == "cooling_wait"
    assert len(renders) == 4
    assert renders[-1][0] == "[测试角色] 轮间冷却 · 约 5 分钟后唤醒"

    await eng.stop(aid)


@pytest.mark.asyncio
async def test_task_control_and_task_priorities_hot_reload_unified_scheduler_synergy(
    tmp_path: Path,
) -> None:
    """跨工单协同（#79 + #80）：bind_active_scheduler 与单任务暂停/解除降级/on_config_updated 共用同一调度器与上下文，
    休眠期（cooling）修改 basic.taskPriorities 与开关时静默刷新 evt-state.scheduler 档位且保留 manual_paused 与休眠窗口。"""
    import copy
    from backend.engine.core import CycleContext, SharedResourceLedger, TaskScheduler
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.vision.testing import build_offline_platform_ports

    db_path = tmp_path / "synergy_79_80.db"
    clock_now = [_ts_ms(2026, 12, 15, 14, 0, 0)]
    store = StateStore(db_path, clock=lambda: clock_now[0])
    sink = EngineSink(store)
    acc = _create_sample_account(store)
    aid = int(acc["id"])
    cfg = copy.deepcopy(store.get_account_config(aid)["desiredConfig"])
    cfg["basic"]["hostingTime"] = "08:00-23:00"
    cfg["island"]["cargo"] = True
    cfg["gather"]["floater"] = False

    bundle = build_offline_platform_ports(frames=[], start_wall_ms=clock_now[0])
    eng = RealExecutionEngine(
        sink,
        clock=lambda: clock_now[0],
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, resume_delay_s=0.0),
    )

    await eng.start(aid, cfg, 1)
    session = eng._sessions[aid]
    assert not hasattr(session, "scheduler_ctx")

    # 验证 bind_active_scheduler 显式绑定后与 set_task_paused / clear_task_degradation / on_config_updated 共用同一实例
    eff_reg = eng._effective_task_registry()
    bound_ledger = SharedResourceLedger(
        registry=eff_reg,
        projection=session.projection,
        desired_config=cfg,
    )
    bound_scheduler = TaskScheduler(
        registry=eff_reg,
        ledger=bound_ledger,
        clock_fn=lambda: clock_now[0],
    )
    bound_ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch=session.epoch,
        desired_config=cfg,
        projection=session.projection,
        sink=sink,
        now_ms=clock_now[0],
        safety=session.safety,
        clock_fn=lambda: clock_now[0],
    )
    await bound_scheduler.hydrate(bound_ctx)
    eng.bind_active_scheduler(aid, bound_scheduler, bound_ctx)

    assert eng.get_task_scheduler(aid) is bound_scheduler
    assert session.modular_ctx is bound_ctx
    assert session.modular_ctx.ledger is bound_ledger

    # 单任务暂停与局部降级解除直接作用于已绑定的同一调度器实例
    pause_res = await eng.set_task_paused(aid, "island.cargo", True)
    assert pause_res["pausedTasks"] == ["island.cargo"]
    assert bound_scheduler.get_task_view("island.cargo:berth_1").reason == "manual_paused"

    bound_scheduler.mark_task_degraded(
        "island.cargo:berth_2",
        reason="泊位识别异常",
        ctx=bound_ctx,
        now_ms=clock_now[0],
    )
    clear_res = await eng.clear_task_degradation(aid, "island.cargo:berth_2")
    assert clear_res["cleared"] is True
    assert clear_res["clearedTaskIds"] == ["island.cargo:berth_2"]
    assert bound_scheduler.get_task_view("island.cargo:berth_2").reason == "manual_paused"

    # 进入 cooling 休眠后热更新 basic.taskPriorities (P0) 与开启 gather.floater：
    # 绝不唤醒后台循环打破休眠，同时静默同步 evt-state.scheduler 新档位并保持 manual_paused
    wake_at = clock_now[0] + 420_000
    session.run_status = "cooling"
    if session.safety is not None:
        session.safety.run_status = "cooling"
    session.set_wake_window(
        cooldown_tier="regular",
        next_wake_min_at=clock_now[0] + 300_000,
        next_wake_max_at=clock_now[0] + 600_000,
        next_wake_at=wake_at,
    )
    session.wake_event.clear()

    cfg_v2 = copy.deepcopy(cfg)
    cfg_v2["basic"]["taskPriorities"] = {"P0": ["island.cargo"]}
    cfg_v2["gather"]["floater"] = True
    await eng.on_config_updated(aid, cfg_v2, config_revision=2)

    assert session.run_status == "cooling"
    assert session.next_wake_at == wake_at
    assert session.wake_event.is_set() is False

    snap = store.get_runtime_snapshot(aid)
    assert snap is not None and snap["scheduler"] is not None
    assert snap["scheduler"]["queueState"] == "quiescent"
    assert snap["scheduler"]["nextWakeAtMs"] == wake_at
    snap_tasks = {t["taskId"]: t for t in snap["scheduler"]["tasks"]}
    assert "island.floater:scan" in snap_tasks
    assert snap_tasks["island.cargo:berth_1"]["configuredTier"] == "P0"
    assert snap_tasks["island.cargo:berth_1"]["state"] == "suspended"
    assert snap_tasks["island.cargo:berth_1"]["reason"] == "manual_paused"

    await eng.stop(aid)




