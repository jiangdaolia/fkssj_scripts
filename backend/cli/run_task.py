"""子命令 `run-task`：单任务独立运行、隔离沙盒、跨进程单窗口互斥与全量安全护栏。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from backend.cli.common import (
    acquire_live_macos_ports,
    emit_output,
    format_missing_window_suggestions,
    load_offline_captured_frame,
    summarize_forbidden_zones,
)
from backend.vision.macos.runtime import MacOSPermissionError, MacOSPlatformError
from backend.vision.ports import PlatformPorts
from backend.vision.templates import (
    DEFAULT_OVERRIDE_DIR,
    DEFAULT_SEED_DIR,
    VisionTemplateStore,
)


def _parse_int_mapping_args(raw_items: Sequence[str] | None) -> dict[str, int]:
    """解析 `--inject-stock` 参数：支持 JSON 对象或逗号分隔 `物品=数量` 列表。"""
    out: dict[str, int] = {}
    if not raw_items:
        return out
    for raw in raw_items:
        text = str(raw or "").strip()
        if not text:
            continue
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"JSON 注入参数必须为对象: {text!r}")
            for k, v in parsed.items():
                ck = str(k).strip()
                if ck:
                    out[ck] = int(v)
        else:
            for part in text.split(","):
                seg = part.strip()
                if not seg:
                    continue
                if "=" not in seg:
                    raise ValueError(f"键值注入格式必须为 item=qty，收到: {seg!r}")
                k, v = seg.split("=", 1)
                ck = k.strip()
                if ck:
                    out[ck] = int(v.strip())
    return out


def _parse_demands_args(raw_items: Sequence[str] | None) -> dict[str, Any]:
    """解析 `--inject-demands` 参数：支持 `{item: qty}`、`{task_id: {item: qty}}` 或 `item=qty`。"""
    out: dict[str, Any] = {}
    if not raw_items:
        return out
    for raw in raw_items:
        text = str(raw or "").strip()
        if not text:
            continue
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"--inject-demands JSON 必须为对象: {text!r}")
            for k, v in parsed.items():
                ck = str(k).strip()
                if not ck:
                    continue
                if isinstance(v, Mapping):
                    out[ck] = {str(ik).strip(): int(iv) for ik, iv in v.items() if str(ik).strip()}
                else:
                    out[ck] = int(v)
        else:
            for part in text.split(","):
                seg = part.strip()
                if not seg:
                    continue
                if "=" not in seg:
                    raise ValueError(f"--inject-demands 格式必须为 JSON 或 item=qty，收到: {seg!r}")
                k, v = seg.split("=", 1)
                ck = k.strip()
                if ck:
                    out[ck] = int(v.strip())
    return out


def _parse_facts_args(raw_items: Sequence[str] | None) -> dict[str, Any]:
    """解析 `--inject-facts` 参数：支持 JSON 对象或 `fact_key=json_or_str`。"""
    out: dict[str, Any] = {}
    if not raw_items:
        return out
    for raw in raw_items:
        text = str(raw or "").strip()
        if not text:
            continue
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"--inject-facts JSON 必须为对象: {text!r}")
            for k, v in parsed.items():
                ck = str(k).strip()
                if ck:
                    out[ck] = v
        else:
            if "=" not in text:
                raise ValueError(f"--inject-facts 格式必须为 JSON 或 key=value，收到: {text!r}")
            k, v = text.split("=", 1)
            ck = k.strip()
            raw_v = v.strip()
            if not ck:
                continue
            try:
                out[ck] = json.loads(raw_v)
            except Exception:
                out[ck] = raw_v
    return out


def _clone_sqlite_readonly_to_sandbox(src_db: Path, dst_db: Path) -> None:
    """通过 SQLite 只读 URI + 原生 `.backup()` 克隆生产库至临时沙盒（源库零写入、零 WAL 污染）。"""
    src_conn = sqlite3.connect(f"file:{src_db.resolve()}?mode=ro", uri=True, timeout=2.0)
    try:
        dst_conn = sqlite3.connect(str(dst_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


def _ensure_humanized_input_guard(
    active_ports: PlatformPorts,
    *,
    template_store: VisionTemplateStore,
) -> PlatformPorts:
    """强制确保 `PlatformPorts.input_driver` 受 `HumanizedInputDriver`（10 类付费硬黑名单）保护。"""
    from backend.vision.calibration import LayerAHazardBoard
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver

    if isinstance(active_ports.input_driver, HumanizedInputDriver):
        return active_ports
    shared_board = getattr(active_ports.vision, "hazard_board", None)
    wrapped_driver = HumanizedInputDriver(
        inner=active_ports.input_driver,
        clock=active_ports.clock,
        calibration=template_store.calibration,
        config=HumanizedInputConfig(jitter_scale=0.0),
        activity_monitor=active_ports.activity_monitor,
        hazard_board=shared_board if isinstance(shared_board, LayerAHazardBoard) else None,
    )
    return PlatformPorts(
        window=active_ports.window,
        input_driver=wrapped_driver,
        activity_monitor=active_ports.activity_monitor,
        overlay_bar=active_ports.overlay_bar,
        vision=active_ports.vision,
        clock=active_ports.clock,
        notifier=active_ports.notifier,
    )


def _resolve_default_console_db_path() -> Path:
    """解析托管控制台默认 SQLite 数据库路径（优先 FKSSJ_CONSOLE_DB_PATH，回退 data/console.db）。"""
    env_val = os.environ.get("FKSSJ_CONSOLE_DB_PATH", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return Path(__file__).resolve().parents[2] / "data" / "console.db"


def register_run_task_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_run = subparsers.add_parser(
        "run-task",
        help="单任务独立运行器：强制挂接 10 类付费硬黑名单、干净 HUD 门禁、50ms 人工退让、急停热键与跨进程单窗口互斥锁",
    )
    p_run.add_argument("task_id", type=str, help="目标调度任务规范 ID（如 island.farm:replant）")
    p_run.add_argument("--dry-run", action="store_true", help="仅走到目标界面正交验真后即走规范撤退，零业务点击")
    p_run.add_argument(
        "--persist",
        action="store_true",
        help="显式写回真实 SQLite 角色库（默认使用隔离临时沙盒，零污染生产库）",
    )
    p_run.add_argument("--no-deps", action="store_true", help="禁止自动补跑缺失硬前置提供者，缺失即精准诊断拒跑")
    p_run.add_argument(
        "--inject-stock",
        action="append",
        default=None,
        help="注入模拟库存（JSON 或 item=qty,item2=qty2，可多次传入）",
    )
    p_run.add_argument(
        "--inject-demands",
        action="append",
        default=None,
        help="注入模拟需求（JSON `{item: qty}` / `{task_id: {item: qty}}` 或 item=qty）",
    )
    p_run.add_argument(
        "--inject-facts",
        action="append",
        default=None,
        help="注入前置事实覆写（JSON 对象或 key=json_or_str）",
    )
    p_run.add_argument("--account-id", type=int, default=1, help="目标角色 ID（默认 1）")
    p_run.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="生产 SQLite 路径（默认模式仅只读克隆进沙盒，不写回原库）",
    )
    p_run.add_argument("--frame", type=str, default=None, help="离线截图路径（零 PyObjC 离线回放模式）")
    p_run.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_run.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_run.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_run.add_argument("--lock-path", type=str, default=None, help="跨进程单窗口互斥锁文件路径")
    p_run.add_argument("--artifacts-dir", type=str, default=None, help="异常脱敏截图输出目录")
    p_run.add_argument(
        "--progress-state-dir",
        type=str,
        default=None,
        help="工厂进度账本落盘目录（默认：真机且存在 db-path 时落 db 同目录 runtime_cache，离线测试仅内存）",
    )
    p_run.add_argument("--skip-preflight", action="store_true", help="跳过纯内存资格预检强制进入门禁与目标界面")
    p_run.add_argument(
        "--max-ads",
        type=int,
        default=None,
        help="单跑激励广告条数上限（未传默认豁免波次预算即不限；0=不限；正整数 N 限流至 N 条）",
    )
    p_run.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出完整阶段耗时、证据裁决与动作审计诊断报告",
    )


def run_task_command(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
    window_lock_probe: Any | None = None,
    registry: Any | None = None,
    store: Any | None = None,
) -> int:
    from backend.engine.assembly import (
        build_default_fact_store,
        build_default_module_registry,
    )
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.demand_table import ModuleDemandTable
    from backend.engine.core.ledger import SharedResourceLedger
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.runtime.window_mutex import (
        FileWindowLockProbe,
        WindowOccupancyConflictError,
        default_window_lock_path,
    )
    from backend.engine.factory_progress_bridge import (
        build_factory_progress_consumer,
        init_factory_progress_store,
        set_factory_progress_store,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.rewarded_ad_ledger import (
        RewardedAdSessionLedger,
        set_rewarded_ad_ledger,
    )
    from backend.engine.safety_runtime import (
        CircuitBreakerTrippedError,
        SafetyRuntime,
    )
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.artifacts import (
        RollingJsonlTrajectoryLogger,
        SanitizedSnapshotStore,
        TrajectoryContextClickAuditSink,
    )
    from backend.vision.ports import ForbiddenClickError, OperationInterruptedError

    task_id = str(args.task_id or "").strip()
    dry_run = bool(args.dry_run)
    no_deps = bool(args.no_deps)
    persist = bool(args.persist)
    sandboxed = not persist
    account_id = int(args.account_id)
    seed_dir = Path(args.seed_dir) if args.seed_dir else DEFAULT_SEED_DIR
    override_dir = Path(args.override_dir) if args.override_dir else DEFAULT_OVERRIDE_DIR

    # 1. 校验 10 类付费硬黑名单完整性（绝不裸奔）
    template_store = VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)
    forbidden_summary = summarize_forbidden_zones(template_store)
    guards_meta: dict[str, Any] = {
        "forbiddenZonesComplete": bool(forbidden_summary["complete"]),
        "forbiddenZoneCount": int(forbidden_summary["count"]),
        "requiredForbiddenZoneCount": int(forbidden_summary["requiredCount"]),
        "hudGateEnforced": True,
        "humanYieldEnabled": True,
        "emergencyStopEnabled": True,
        "windowMutexAcquired": False,
    }
    if not forbidden_summary["complete"]:
        err_msg = (
            f"付费硬黑名单不完整，缺失：{', '.join(forbidden_summary['missingZones'])}，拒绝执行任务。"
        )
        emit_output(
            {
                "command": "run-task",
                "ok": False,
                "taskId": task_id,
                "errorCode": "FORBIDDEN_ZONES_INCOMPLETE",
                "error": err_msg,
                "guards": guards_meta,
            },
            as_json=bool(args.json),
            human_lines=[f"[run-task] 拒绝运行：{err_msg}"],
        )
        return 2

    # 2. 解析显式注入参数与任务注册表
    raw_max_ads = getattr(args, "max_ads", None)
    if raw_max_ads is not None and (isinstance(raw_max_ads, bool) or int(raw_max_ads) < 0):
        err_msg = f"--max-ads 必须为非负整数，收到：{raw_max_ads!r}"
        emit_output(
            {
                "command": "run-task",
                "ok": False,
                "taskId": task_id,
                "errorCode": "INVALID_ARGS",
                "error": err_msg,
                "guards": guards_meta,
            },
            as_json=bool(args.json),
            human_lines=[f"[run-task] 参数错误：{err_msg}"],
        )
        return 2
    max_ads_override: int | None = int(raw_max_ads) if raw_max_ads is not None else None
    guards_meta["maxAdsOverride"] = max_ads_override

    try:
        inject_stock = _parse_int_mapping_args(args.inject_stock)
        inject_demands = _parse_demands_args(args.inject_demands)
        inject_facts = _parse_facts_args(args.inject_facts)
    except Exception as exc:
        emit_output(
            {
                "command": "run-task",
                "ok": False,
                "taskId": task_id,
                "errorCode": "INVALID_ARGS",
                "error": f"注入参数解析失败：{exc}",
                "guards": guards_meta,
            },
            as_json=bool(args.json),
            human_lines=[f"[run-task] 参数错误：{exc}"],
        )
        return 2

    active_registry = registry if registry is not None else build_default_module_registry()
    if active_registry.get_task_unit(task_id) is None:
        err_msg = f"未知的调度任务 ID：{task_id!r}"
        emit_output(
            {
                "command": "run-task",
                "ok": False,
                "taskId": task_id,
                "errorCode": "UNKNOWN_TASK",
                "error": err_msg,
                "availableTasks": [t.task_id for t in active_registry.all_tasks()],
                "guards": guards_meta,
            },
            as_json=bool(args.json),
            human_lines=[f"[run-task] 失败：{err_msg}"],
        )
        return 2

    # 3. 跨进程单窗口互斥锁探测与抢占（先锁再操作，严禁双进程争抢同一窗口）
    db_path_arg = Path(args.db_path).expanduser() if args.db_path else None
    source_db_path: Path | None = (
        Path(store.db_path) if (store is not None and getattr(store, "db_path", None)) else db_path_arg
    )
    active_probe = window_lock_probe
    if active_probe is None:
        probe_db_path: Path | None = source_db_path
        if probe_db_path is None:
            default_db = _resolve_default_console_db_path()
            if default_db.is_file():
                probe_db_path = default_db
        lock_path = (
            Path(args.lock_path).expanduser()
            if args.lock_path
            else default_window_lock_path(probe_db_path)
        )
        active_probe = FileWindowLockProbe(
            lock_path=lock_path,
            db_path=probe_db_path,
            check_sqlite=probe_db_path is not None,
        )

    try:
        lock_handle = active_probe.acquire(
            owner=f"cli:run-task:{task_id}",
            metadata={"taskId": task_id, "accountId": account_id, "dryRun": dry_run},
        )
    except WindowOccupancyConflictError as conflict:
        payload = {
            "command": "run-task",
            "ok": False,
            "taskId": task_id,
            "dryRun": dry_run,
            "noDeps": no_deps,
            "persisted": persist,
            "sandboxed": sandboxed,
            "errorCode": "WINDOW_OCCUPIED",
            "error": str(conflict),
            "windowConflict": conflict.to_dict(),
            "guards": guards_meta,
        }
        emit_output(
            payload,
            as_json=bool(args.json),
            human_lines=[
                f"[run-task] 互斥拒跑（WINDOW_OCCUPIED）：{conflict}",
                "  请先在托管控制台停止当前运行中的角色会话，再执行命令行单任务运行。",
            ],
        )
        return 3

    guards_meta["windowMutexAcquired"] = True
    temp_dir_ctx = tempfile.TemporaryDirectory(prefix="fkssj_run_task_sandbox_")
    monitor_started = False
    active_ports: PlatformPorts | None = None

    try:
        temp_root = Path(temp_dir_ctx.name)

        # 4. 装配端口（支持注入 ports、--frame 纯离线模式或真机延迟加载 macOS 端口）
        if ports is not None:
            active_ports = _ensure_humanized_input_guard(ports, template_store=template_store)
        elif args.frame:
            from backend.vision.testing import build_offline_platform_ports

            captured = load_offline_captured_frame(Path(args.frame))
            bundle = build_offline_platform_ports(
                frames=[(captured.frame_id or "cli_frame", captured.frame_bgr)],
                template_store=template_store,
            )
            active_ports = bundle.ports
        else:
            try:
                live_ports = acquire_live_macos_ports(
                    title_keyword=args.title,
                    seed_dir=seed_dir,
                    override_dir=override_dir,
                    check_permissions=True,
                )
            except (MacOSPermissionError, MacOSPlatformError) as exc:
                suggestions = format_missing_window_suggestions(args.title)
                emit_output(
                    {
                        "command": "run-task",
                        "ok": False,
                        "taskId": task_id,
                        "errorCode": "PLATFORM_UNAVAILABLE",
                        "error": str(exc),
                        "suggestions": suggestions,
                        "guards": guards_meta,
                    },
                    as_json=bool(args.json),
                    human_lines=[
                        f"[run-task] 无法连接 macOS 窗口：{exc}",
                        *(f"  [建议] {s}" for s in suggestions),
                    ],
                )
                return 2
            active_ports = _ensure_humanized_input_guard(live_ports, template_store=template_store)
            if active_ports.window.locate_window(args.title) is None:
                suggestions = format_missing_window_suggestions(args.title)
                emit_output(
                    {
                        "command": "run-task",
                        "ok": False,
                        "taskId": task_id,
                        "errorCode": "WINDOW_NOT_FOUND",
                        "error": f"未找到标题包含「{args.title}」的微信小游戏窗口。",
                        "suggestions": suggestions,
                        "guards": guards_meta,
                    },
                    as_json=bool(args.json),
                    human_lines=[
                        f"[run-task] 未找到标题包含「{args.title}」的微信小游戏窗口。",
                        *(f"  [建议] {s}" for s in suggestions),
                    ],
                )
                return 1

        # 5. 准备隔离沙盒（默认）或真实持久化角色库（--persist）
        assets = load_static_asset_bundle()
        if persist:
            if store is not None:
                active_store = store
            else:
                target_db = (
                    source_db_path
                    if source_db_path is not None
                    else _resolve_default_console_db_path()
                )
                active_store = StateStore(target_db)
        else:
            sandbox_db = temp_root / "sandbox_console.db"
            if source_db_path is not None and source_db_path.is_file():
                _clone_sqlite_readonly_to_sandbox(source_db_path, sandbox_db)
            active_store = StateStore(sandbox_db)

        acc_row = active_store.get_account(account_id)
        if acc_row is None:
            if persist and (store is not None or (source_db_path is not None and source_db_path.is_file())):
                err_msg = f"角色 #{account_id} 在持久化数据库中不存在，无法以 --persist 写回。"
                emit_output(
                    {
                        "command": "run-task",
                        "ok": False,
                        "taskId": task_id,
                        "errorCode": "ACCOUNT_NOT_FOUND",
                        "error": err_msg,
                        "guards": guards_meta,
                    },
                    as_json=bool(args.json),
                    human_lines=[f"[run-task] 失败：{err_msg}"],
                )
                return 2
            created = active_store.create_account(
                nickname=f"CLI沙盒角色#{account_id}",
                channel="微信",
                server_name="沙盒",
                server_no="0",
                account_code=f"cli-sandbox-{account_id}",
                sort_order=1,
                engine_binding={"engineType": "wechat_vision", "windowTitle": args.title},
                default_desired_config=assets.clone_default_desired_config(),
                default_card_prefs=assets.default_card_preferences(),
            )
            account_id = int(created["id"])
            acc_row = created

        cfg_entry = active_store.get_account_config(account_id)
        desired_config = (
            cfg_entry["desiredConfig"]
            if (cfg_entry is not None and isinstance(cfg_entry.get("desiredConfig"), Mapping))
            else assets.clone_default_desired_config()
        )
        now_ms = int(active_ports.clock.now_ms())
        epoch = f"cli-{task_id}-{now_ms}"
        account_name = str(acc_row.get("nickname") or "")
        window_title = str((acc_row.get("engineBinding") or {}).get("windowTitle") or args.title)

        active_sink = EngineSink(active_store)
        artifacts_dir = (
            Path(args.artifacts_dir).expanduser()
            if args.artifacts_dir
            else (temp_root / "artifacts")
        )
        snapshot_store = SanitizedSnapshotStore(
            artifacts_root=artifacts_dir,
            clock=active_ports.clock,
        )
        trajectory_logger = RollingJsonlTrajectoryLogger(
            artifacts_root=artifacts_dir,
            clock=active_ports.clock,
        )
        # ADR-0013：单任务 CLI 运行同样强制绑定强上下文证明点击 JSONL 轨迹审计接收端
        bind_audit_sink = getattr(active_ports.input_driver, "set_context_click_audit_sink", None)
        if callable(bind_audit_sink):
            bind_audit_sink(
                TrajectoryContextClickAuditSink(
                    trajectory_logger,
                    account_id=account_id,
                    epoch=epoch,
                )
            )
            guards_meta["contextClickAuditBound"] = True
        safety = SafetyRuntime(
            ports=active_ports,
            account_id=account_id,
            epoch=epoch,
            account_name=account_name,
            sink=active_sink,
            snapshot_store=snapshot_store,
            trajectory_logger=trajectory_logger,
        )

        # 非 dry-run 实机单跑前自动将微信小游戏窗口激活置前，避免左侧快捷栏被终端/浏览器遮挡
        if not dry_run and not hasattr(active_ports.window, "_frames"):
            cur_geom = active_ports.window.locate_window(args.title)
            if cur_geom is not None:
                is_front_fn = getattr(active_ports.window, "is_game_window_frontmost", None)
                need_raise = True
                if callable(is_front_fn):
                    try:
                        need_raise = not bool(is_front_fn(cur_geom))
                    except TypeError:
                        need_raise = not bool(is_front_fn())
                if need_raise:
                    active_ports.window.raise_window(cur_geom)
                    active_ports.clock.sleep_interruptible(0.35)

        # 启动键鼠人工退让与全局急停监控
        active_ports.activity_monitor.start()
        monitor_started = True

        daily_ledger = active_store.get_real_engine_daily_ledger(account_id, now_ms=now_ms)
        runtime_state = active_store.get_real_engine_runtime_state(account_id)
        pending_codes = active_store.list_pending_active_redeem_codes_for_account(account_id)
        projection = project_scheduling_config(
            desired_config,
            module_registry=active_registry,
        )

        ledger = SharedResourceLedger()
        demand_table = ModuleDemandTable(
            registry=active_registry,
            epoch=epoch,
            day_key=daily_ledger.get("dayKey", ""),
        )
        fact_store = build_default_fact_store(
            day_key=daily_ledger.get("dayKey", ""),
            epoch=epoch,
            clock_fn=lambda: int(active_ports.clock.now_ms()),
            registry=active_registry,
        )

        rewarded_ad_ledger = RewardedAdSessionLedger(
            epoch=epoch,
            override_max_ads=max_ads_override,
            exempt_wave_budget=(max_ads_override is None),
        )

        task_ctx = TaskExecutionContext.standalone(
            account_id=account_id,
            epoch=epoch,
            desired_config=desired_config,
            projection=projection,
            sink=active_sink,
            ports=active_ports,
            safety=safety,
            fact_store=fact_store,
            ledger=ledger,
            demand_table=demand_table,
            daily_ledger=daily_ledger,
            runtime_state=runtime_state,
            pending_redeem_codes=pending_codes,
            clock_fn=lambda: int(active_ports.clock.now_ms()),
            window_title=window_title,
        )
        set_rewarded_ad_ledger(task_ctx, rewarded_ad_ledger)

        # ADR-0016：按持久化隔离边界初始化工厂进度账本并绑定同引擎消耗同步回调
        factory_progress_store = init_factory_progress_store(
            progress_state_dir=getattr(args, "progress_state_dir", None),
            ports=active_ports,
            db_path=source_db_path,
            is_live_run=(
                ports is None
                and not getattr(args, "frame", None)
                and not getattr(args, "dry_run", False)
            ),
        )
        set_factory_progress_store(task_ctx, factory_progress_store)
        ledger.bind_factory_progress_consumer(
            build_factory_progress_consumer(task_ctx)
        )

        runner = StandaloneTaskRunner(registry=active_registry)

        try:
            run_report = asyncio.run(
                runner.run_task(
                    task_id,
                    task_ctx,
                    dry_run=dry_run,
                    no_deps=no_deps,
                    inject_stock=inject_stock or None,
                    inject_demands=inject_demands or None,
                    inject_facts=inject_facts or None,
                    skip_preflight=bool(args.skip_preflight),
                    persisted=persist,
                )
            )
        except ForbiddenClickError as exc:
            payload = {
                "command": "run-task",
                "ok": False,
                "taskId": task_id,
                "dryRun": dry_run,
                "noDeps": no_deps,
                "persisted": persist,
                "sandboxed": sandboxed,
                "errorCode": "FORBIDDEN_CLICK",
                "error": str(exc),
                "guards": guards_meta,
            }
            emit_output(
                payload,
                as_json=bool(args.json),
                human_lines=[f"[run-task] 付费硬黑名单强拦（FORBIDDEN_CLICK）：{exc}"],
            )
            return 4
        except OperationInterruptedError as exc:
            payload = {
                "command": "run-task",
                "ok": False,
                "taskId": task_id,
                "dryRun": dry_run,
                "noDeps": no_deps,
                "persisted": persist,
                "sandboxed": sandboxed,
                "errorCode": "INTERRUPTED",
                "signalKind": getattr(exc, "signal_kind", ""),
                "error": str(exc),
                "guards": guards_meta,
            }
            emit_output(
                payload,
                as_json=bool(args.json),
                human_lines=[f"[run-task] 外层硬中断（INTERRUPTED，零额外点击）：{exc}"],
            )
            return 5
        except CircuitBreakerTrippedError as exc:
            breaker = exc.breaker
            snaps: list[str] = []
            if breaker is not None and breaker.snapshot_path:
                raw_snap = Path(breaker.snapshot_path)
                if raw_snap.is_file():
                    snaps.append(str(raw_snap))
                else:
                    matched = list(snapshot_store.snapshots_root.rglob(raw_snap.name))
                    snaps.append(str(matched[0]) if matched else str(breaker.snapshot_path))
            fault_val = (
                str(getattr(breaker.fault_code, "value", breaker.fault_code))
                if breaker is not None
                else "CIRCUIT_BREAKER"
            )
            payload = {
                "command": "run-task",
                "ok": False,
                "taskId": task_id,
                "dryRun": dry_run,
                "noDeps": no_deps,
                "persisted": persist,
                "sandboxed": sandboxed,
                "errorCode": "CIRCUIT_BREAKER",
                "faultCode": fault_val,
                "error": str(exc),
                "anomalySnapshotPaths": snaps,
                "guards": guards_meta,
            }
            emit_output(
                payload,
                as_json=bool(args.json),
                human_lines=[f"[run-task] 触发安全熔断（{fault_val}）：{exc}"],
            )
            return 6

        report_dict = run_report.to_dict()
        payload = {
            "command": "run-task",
            "sandboxed": sandboxed,
            "accountId": account_id,
            "guards": guards_meta,
            "errorCode": (
                "MISSING_DEPENDENCIES"
                if run_report.missing_dependencies is not None
                else ("" if run_report.ok else "TASK_DEGRADED")
            ),
            **report_dict,
        }
        outcome_status = (
            payload["outcome"]["status"] if isinstance(payload.get("outcome"), Mapping) else "blocked"
        )
        human_lines = [
            f"[run-task] 任务={task_id} · 结果={'通过 (OK)' if run_report.ok else '失败 (FAILED)'} · 状态={outcome_status}",
            f"  模式：{'dry-run' if dry_run else 'live'} · 存储={'持久化(--persist)' if persist else '隔离沙盒(零修改生产库)'} · 耗时={run_report.total_duration_ms}ms",
            f"  动作审计：总点击={run_report.action_audit.click_count}（业务点击={run_report.action_audit.business_click_count}）· 总拖拽={run_report.action_audit.drag_count}",
        ]
        if run_report.auto_ran_dependencies:
            human_lines.append(
                f"  自动补跑前置：{', '.join(run_report.auto_ran_dependencies)}"
            )
        if run_report.missing_dependencies is not None:
            human_lines.append(
                f"  缺失硬前置：{', '.join(run_report.missing_dependencies.missing_hard_facts)}"
            )
        if run_report.error:
            human_lines.append(f"  诊断：{run_report.error}")

        emit_output(payload, as_json=bool(args.json), human_lines=human_lines)
        return 0 if run_report.ok else 1
    finally:
        if active_ports is not None:
            if active_ports.window.is_streaming():
                active_ports.window.stop_stream()
            if monitor_started:
                active_ports.activity_monitor.stop()
        lock_handle.release()
        temp_dir_ctx.cleanup()
