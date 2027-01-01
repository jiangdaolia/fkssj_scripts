"""单任务独立运行会话构造器：封装模板护栏、窗口互斥、沙盒克隆、安全运行态与资源确定性清理。"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from backend.cli.common import (
    acquire_live_macos_ports,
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


def clone_sqlite_readonly_to_sandbox(src_db: Path, dst_db: Path) -> None:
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


def ensure_humanized_input_guard(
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


def resolve_default_console_db_path() -> Path:
    """解析托管控制台默认 SQLite 数据库路径（优先 FKSSJ_CONSOLE_DB_PATH，回退 data/console.db）。"""
    env_val = os.environ.get("FKSSJ_CONSOLE_DB_PATH", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return Path(__file__).resolve().parents[2] / "data" / "console.db"


def load_and_verify_template_guards(
    *,
    task_id: str,
    seed_dir: Path | None = None,
    override_dir: Path | None = None,
) -> tuple[VisionTemplateStore, dict[str, Any]]:
    """加载模板仓并强制校验 10 类付费硬黑名单完整性；不完整时抛出结构化中断异常。"""
    resolved_seed = seed_dir if seed_dir is not None else DEFAULT_SEED_DIR
    resolved_override = override_dir if override_dir is not None else DEFAULT_OVERRIDE_DIR
    template_store = VisionTemplateStore(seed_dir=resolved_seed, override_dir=resolved_override)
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
        raise StandaloneSessionAbortError(
            exit_code=2,
            error_code="FORBIDDEN_ZONES_INCOMPLETE",
            message=err_msg,
            task_id=task_id,
            guards=guards_meta,
            human_lines=[f"[run-task] 拒绝运行：{err_msg}"],
        )
    return template_store, guards_meta


class StandaloneSessionAbortError(RuntimeError):
    """单任务会话装配阶段的结构化可预期中止异常（承载退出码、错误码与诊断载荷）。"""

    def __init__(
        self,
        *,
        exit_code: int,
        error_code: str,
        message: str,
        task_id: str,
        guards: Mapping[str, Any],
        human_lines: list[str],
        extra_payload: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)
        self.error_code = str(error_code)
        self.message = str(message)
        self.task_id = str(task_id)
        self.guards = dict(guards)
        self.human_lines = list(human_lines)
        self.extra_payload = dict(extra_payload or {})

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "command": "run-task",
            "ok": False,
            "taskId": self.task_id,
            "errorCode": self.error_code,
            "error": self.message,
            "guards": self.guards,
        }
        payload.update(self.extra_payload)
        return payload


@dataclass(frozen=True)
class StandaloneTaskSessionConfig:
    """单任务独立会话构造参数（解耦 argparse，供 CLI 适配层与编程调用共用）。"""

    task_id: str
    dry_run: bool = False
    no_deps: bool = False
    persist: bool = False
    account_id: int = 1
    db_path: Path | None = None
    frame_path: Path | None = None
    title: str = "疯狂水世界"
    seed_dir: Path | None = None
    override_dir: Path | None = None
    lock_path: Path | None = None
    artifacts_dir: Path | None = None
    progress_state_dir: str | None = None
    skip_preflight: bool = False
    max_ads: int | None = None
    inject_stock: Mapping[str, int] = field(default_factory=dict)
    inject_demands: Mapping[str, Any] = field(default_factory=dict)
    inject_facts: Mapping[str, Any] = field(default_factory=dict)

    @property
    def sandboxed(self) -> bool:
        return not self.persist


class StandaloneTaskSession:
    """已完成全部安全护栏与依赖装配的单任务运行会话（支持 with 上下文管理确定性清理）。"""

    def __init__(
        self,
        *,
        config: StandaloneTaskSessionConfig,
        task_id: str,
        account_id: int,
        epoch: str,
        window_title: str,
        guards_meta: dict[str, Any],
        registry: Any,
        store: Any,
        ports: PlatformPorts,
        task_ctx: Any,
        snapshot_store: Any,
        runner: Any,
        lock_handle: Any,
        temp_dir_ctx: tempfile.TemporaryDirectory[str],
        monitor_started: bool,
    ) -> None:
        self.config = config
        self.task_id = task_id
        self.account_id = account_id
        self.epoch = epoch
        self.window_title = window_title
        self.guards_meta = guards_meta
        self.registry = registry
        self.store = store
        self.ports = ports
        self.task_ctx = task_ctx
        self.snapshot_store = snapshot_store
        self.runner = runner
        self._lock_handle = lock_handle
        self._temp_dir_ctx = temp_dir_ctx
        self._monitor_started = monitor_started
        self._closed = False

    @property
    def temp_root(self) -> Path:
        return Path(self._temp_dir_ctx.name)

    async def run_async(self) -> Any:
        return await self.runner.run_task(
            self.task_id,
            self.task_ctx,
            dry_run=self.config.dry_run,
            no_deps=self.config.no_deps,
            inject_stock=dict(self.config.inject_stock) or None,
            inject_demands=dict(self.config.inject_demands) or None,
            inject_facts=dict(self.config.inject_facts) or None,
            skip_preflight=self.config.skip_preflight,
            persisted=self.config.persist,
        )

    def run(self) -> Any:
        return asyncio.run(self.run_async())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.ports.window.is_streaming():
                self.ports.window.stop_stream()
            if self._monitor_started:
                self.ports.activity_monitor.stop()
        finally:
            self._lock_handle.release()
            self._temp_dir_ctx.cleanup()

    def __enter__(self) -> StandaloneTaskSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class StandaloneTaskSessionBuilder:
    """可复用的单任务独立会话构造器：依次完成护栏核验、窗口抢锁、端口/存储与上下文装配。"""

    def __init__(
        self,
        config: StandaloneTaskSessionConfig,
        *,
        ports: PlatformPorts | None = None,
        window_lock_probe: Any | None = None,
        registry: Any | None = None,
        store: Any | None = None,
        template_store: VisionTemplateStore | None = None,
        guards_meta: dict[str, Any] | None = None,
    ) -> None:
        self._config = config
        self._ports = ports
        self._window_lock_probe = window_lock_probe
        self._registry = registry
        self._store = store
        self._preloaded_template_store = template_store
        self._preloaded_guards_meta = dict(guards_meta) if guards_meta is not None else None

    def _resolve_template_guards(self, task_id: str) -> tuple[VisionTemplateStore, dict[str, Any]]:
        if self._preloaded_template_store is not None and self._preloaded_guards_meta is not None:
            return self._preloaded_template_store, dict(self._preloaded_guards_meta)
        return load_and_verify_template_guards(
            task_id=task_id,
            seed_dir=self._config.seed_dir,
            override_dir=self._config.override_dir,
        )

    def _validate_max_ads(self, task_id: str, guards_meta: dict[str, Any]) -> int | None:
        raw_max_ads = self._config.max_ads
        if raw_max_ads is not None and (isinstance(raw_max_ads, bool) or int(raw_max_ads) < 0):
            err_msg = f"--max-ads 必须为非负整数，收到：{raw_max_ads!r}"
            raise StandaloneSessionAbortError(
                exit_code=2,
                error_code="INVALID_ARGS",
                message=err_msg,
                task_id=task_id,
                guards=guards_meta,
                human_lines=[f"[run-task] 参数错误：{err_msg}"],
            )
        max_ads_override: int | None = int(raw_max_ads) if raw_max_ads is not None else None
        guards_meta["maxAdsOverride"] = max_ads_override
        return max_ads_override

    def _resolve_registry(self, task_id: str, guards_meta: dict[str, Any]) -> Any:
        from backend.engine.assembly import build_default_module_registry

        active_registry = (
            self._registry if self._registry is not None else build_default_module_registry()
        )
        if active_registry.get_task_unit(task_id) is None:
            err_msg = f"未知的调度任务 ID：{task_id!r}"
            raise StandaloneSessionAbortError(
                exit_code=2,
                error_code="UNKNOWN_TASK",
                message=err_msg,
                task_id=task_id,
                guards=guards_meta,
                human_lines=[f"[run-task] 失败：{err_msg}"],
                extra_payload={
                    "availableTasks": [t.task_id for t in active_registry.all_tasks()],
                },
            )
        return active_registry

    def _resolve_source_db_path(self) -> Path | None:
        if self._store is not None and getattr(self._store, "db_path", None):
            return Path(self._store.db_path)
        return self._config.db_path.expanduser() if self._config.db_path is not None else None

    def _acquire_window_lock(
        self,
        task_id: str,
        source_db_path: Path | None,
        guards_meta: dict[str, Any],
    ) -> Any:
        from backend.engine.runtime.window_mutex import (
            FileWindowLockProbe,
            WindowOccupancyConflictError,
            default_window_lock_path,
        )

        active_probe = self._window_lock_probe
        if active_probe is None:
            probe_db_path: Path | None = source_db_path
            if probe_db_path is None:
                default_db = resolve_default_console_db_path()
                if default_db.is_file():
                    probe_db_path = default_db
            lock_path = (
                self._config.lock_path.expanduser()
                if self._config.lock_path is not None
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
                metadata={
                    "taskId": task_id,
                    "accountId": int(self._config.account_id),
                    "dryRun": self._config.dry_run,
                },
            )
        except WindowOccupancyConflictError as conflict:
            raise StandaloneSessionAbortError(
                exit_code=3,
                error_code="WINDOW_OCCUPIED",
                message=str(conflict),
                task_id=task_id,
                guards=guards_meta,
                human_lines=[
                    f"[run-task] 互斥拒跑（WINDOW_OCCUPIED）：{conflict}",
                    "  请先在托管控制台停止当前运行中的角色会话，再执行命令行单任务运行。",
                ],
                extra_payload={
                    "dryRun": self._config.dry_run,
                    "noDeps": self._config.no_deps,
                    "persisted": self._config.persist,
                    "sandboxed": self._config.sandboxed,
                    "windowConflict": conflict.to_dict(),
                },
            ) from conflict

        guards_meta["windowMutexAcquired"] = True
        return lock_handle

    def _resolve_ports(
        self,
        task_id: str,
        template_store: VisionTemplateStore,
        guards_meta: dict[str, Any],
    ) -> PlatformPorts:
        if self._ports is not None:
            return ensure_humanized_input_guard(self._ports, template_store=template_store)

        if self._config.frame_path is not None:
            from backend.vision.testing import build_offline_platform_ports

            captured = load_offline_captured_frame(self._config.frame_path)
            bundle = build_offline_platform_ports(
                frames=[(captured.frame_id or "cli_frame", captured.frame_bgr)],
                template_store=template_store,
            )
            return bundle.ports

        seed_dir = self._config.seed_dir if self._config.seed_dir is not None else DEFAULT_SEED_DIR
        override_dir = (
            self._config.override_dir
            if self._config.override_dir is not None
            else DEFAULT_OVERRIDE_DIR
        )
        try:
            live_ports = acquire_live_macos_ports(
                title_keyword=self._config.title,
                seed_dir=seed_dir,
                override_dir=override_dir,
                check_permissions=True,
            )
        except (MacOSPermissionError, MacOSPlatformError) as exc:
            suggestions = format_missing_window_suggestions(self._config.title)
            raise StandaloneSessionAbortError(
                exit_code=2,
                error_code="PLATFORM_UNAVAILABLE",
                message=str(exc),
                task_id=task_id,
                guards=guards_meta,
                human_lines=[
                    f"[run-task] 无法连接 macOS 窗口：{exc}",
                    *(f"  [建议] {s}" for s in suggestions),
                ],
                extra_payload={"suggestions": suggestions},
            ) from exc

        active_ports = ensure_humanized_input_guard(live_ports, template_store=template_store)
        if active_ports.window.locate_window(self._config.title) is None:
            suggestions = format_missing_window_suggestions(self._config.title)
            raise StandaloneSessionAbortError(
                exit_code=1,
                error_code="WINDOW_NOT_FOUND",
                message=f"未找到标题包含「{self._config.title}」的微信小游戏窗口。",
                task_id=task_id,
                guards=guards_meta,
                human_lines=[
                    f"[run-task] 未找到标题包含「{self._config.title}」的微信小游戏窗口。",
                    *(f"  [建议] {s}" for s in suggestions),
                ],
                extra_payload={"suggestions": suggestions},
            )
        return active_ports

    def _prepare_store_and_account(
        self,
        task_id: str,
        source_db_path: Path | None,
        temp_root: Path,
        guards_meta: dict[str, Any],
    ) -> tuple[Any, int, dict[str, Any], dict[str, Any]]:
        from backend.schema.assets import load_static_asset_bundle
        from backend.store.database import StateStore

        assets = load_static_asset_bundle()
        if self._config.persist:
            if self._store is not None:
                active_store = self._store
            else:
                target_db = (
                    source_db_path
                    if source_db_path is not None
                    else resolve_default_console_db_path()
                )
                active_store = StateStore(target_db)
        else:
            sandbox_db = temp_root / "sandbox_console.db"
            if source_db_path is not None and source_db_path.is_file():
                clone_sqlite_readonly_to_sandbox(source_db_path, sandbox_db)
            active_store = StateStore(sandbox_db)

        account_id = int(self._config.account_id)
        acc_row = active_store.get_account(account_id)
        if acc_row is None:
            if self._config.persist and (
                self._store is not None
                or (source_db_path is not None and source_db_path.is_file())
            ):
                err_msg = f"角色 #{account_id} 在持久化数据库中不存在，无法以 --persist 写回。"
                raise StandaloneSessionAbortError(
                    exit_code=2,
                    error_code="ACCOUNT_NOT_FOUND",
                    message=err_msg,
                    task_id=task_id,
                    guards=guards_meta,
                    human_lines=[f"[run-task] 失败：{err_msg}"],
                )
            created = active_store.create_account(
                nickname=f"CLI沙盒角色#{account_id}",
                channel="微信",
                server_name="沙盒",
                server_no="0",
                account_code=f"cli-sandbox-{account_id}",
                sort_order=1,
                engine_binding={"engineType": "wechat_vision", "windowTitle": self._config.title},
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
        return active_store, account_id, acc_row, desired_config

    def _maybe_raise_live_game_window(self, active_ports: PlatformPorts) -> None:
        if self._config.dry_run or hasattr(active_ports.window, "_frames"):
            return
        cur_geom = active_ports.window.locate_window(self._config.title)
        if cur_geom is None:
            return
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

    def build(self) -> StandaloneTaskSession:
        """装配完整的单任务运行会话；任意中间步骤失败均自动释放已持有的锁、监控与临时沙盒。"""
        from backend.engine.assembly import build_default_fact_store
        from backend.engine.core.context import TaskExecutionContext
        from backend.engine.core.demand_table import ModuleDemandTable
        from backend.engine.core.ledger import SharedResourceLedger
        from backend.engine.core.runner import StandaloneTaskRunner
        from backend.engine.factory_progress_bridge import (
            build_factory_progress_consumer,
            init_factory_progress_store,
            set_factory_progress_store,
        )
        from backend.engine.protocol import EngineSink
        from backend.engine.rewarded_ad_ledger import (
            REWARDED_AD_LEDGER_SERVICE_KEY,
            RewardedAdSessionLedger,
        )
        from backend.engine.safety_runtime import SafetyRuntime
        from backend.engine.scheduling_projector import project_scheduling_config
        from backend.vision.artifacts import (
            RollingJsonlTrajectoryLogger,
            SanitizedSnapshotStore,
            TrajectoryContextClickAuditSink,
        )

        task_id = str(self._config.task_id or "").strip()
        template_store, guards_meta = self._resolve_template_guards(task_id)
        max_ads_override = self._validate_max_ads(task_id, guards_meta)
        active_registry = self._resolve_registry(task_id, guards_meta)
        source_db_path = self._resolve_source_db_path()
        lock_handle = self._acquire_window_lock(task_id, source_db_path, guards_meta)

        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="fkssj_run_task_sandbox_")
        active_ports: PlatformPorts | None = None
        monitor_started = False

        try:
            temp_root = Path(temp_dir_ctx.name)
            active_ports = self._resolve_ports(task_id, template_store, guards_meta)
            active_store, account_id, acc_row, desired_config = self._prepare_store_and_account(
                task_id, source_db_path, temp_root, guards_meta
            )

            now_ms = int(active_ports.clock.now_ms())
            epoch = f"cli-{task_id}-{now_ms}"
            account_name = str(acc_row.get("nickname") or "")
            window_title = str(
                (acc_row.get("engineBinding") or {}).get("windowTitle") or self._config.title
            )

            active_sink = EngineSink(active_store)
            artifacts_dir = (
                self._config.artifacts_dir.expanduser()
                if self._config.artifacts_dir is not None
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
            bind_audit_sink = getattr(
                active_ports.input_driver, "set_context_click_audit_sink", None
            )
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

            self._maybe_raise_live_game_window(active_ports)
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
                module_services={
                    REWARDED_AD_LEDGER_SERVICE_KEY: rewarded_ad_ledger,
                },
            )

            factory_progress_store = init_factory_progress_store(
                progress_state_dir=self._config.progress_state_dir,
                ports=active_ports,
                db_path=source_db_path,
                is_live_run=(
                    self._ports is None
                    and self._config.frame_path is None
                    and not self._config.dry_run
                ),
            )
            set_factory_progress_store(task_ctx, factory_progress_store)
            ledger.bind_factory_progress_consumer(build_factory_progress_consumer(task_ctx))

            runner = StandaloneTaskRunner(registry=active_registry)
            return StandaloneTaskSession(
                config=self._config,
                task_id=task_id,
                account_id=account_id,
                epoch=epoch,
                window_title=window_title,
                guards_meta=guards_meta,
                registry=active_registry,
                store=active_store,
                ports=active_ports,
                task_ctx=task_ctx,
                snapshot_store=snapshot_store,
                runner=runner,
                lock_handle=lock_handle,
                temp_dir_ctx=temp_dir_ctx,
                monitor_started=monitor_started,
            )
        except Exception:
            if active_ports is not None:
                if active_ports.window.is_streaming():
                    active_ports.window.stop_stream()
                if monitor_started:
                    active_ports.activity_monitor.stop()
            lock_handle.release()
            temp_dir_ctx.cleanup()
            raise


__all__ = [
    "StandaloneSessionAbortError",
    "StandaloneTaskSession",
    "StandaloneTaskSessionBuilder",
    "StandaloneTaskSessionConfig",
    "clone_sqlite_readonly_to_sandbox",
    "ensure_humanized_input_guard",
    "load_and_verify_template_guards",
    "resolve_default_console_db_path",
]
