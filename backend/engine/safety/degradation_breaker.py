"""分级局部降级台账与全局安全熔断上报协作者（Spec #330 / #349）。

职责：
1. 维护绑定当前 epoch 的建筑/模块/子任务三级局部降级台账（`EpochDegradationRegistry`）
   与基础原料精确库存上限缓存（`EpochMaterialCapCache`）；
2. 提供 `DegradationBreakerReporter`，统一执行脱敏留证截图、分级降级事件/波次记录
   以及原子安全熔断（停流、落库复位、悬浮条更新、本地通知与元数据过滤）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from backend.engine.protocol import (
    EngineSink,
    filter_circuit_breaker_extra_meta,
    merge_circuit_breaker_meta,
)
from backend.engine.safety.models import (
    CircuitBreakerReport,
    format_shanghai_day,
    log_safety_trajectory,
    run_sync_with_ports,
)
from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import NotificationPayload, OverlayState, PlatformPorts


@dataclass(frozen=True)
class DegradedBuildingRecord:
    """当前 epoch 内因位移或定位失败被局部降级跳过的建筑记录。"""

    building_name: str
    module_card: str
    reason: str
    stage: str
    recorded_at_ms: int
    snapshot_path: str | None = None


@dataclass(frozen=True)
class DegradedModuleRecord:
    """当前 epoch 内因可恢复异常被局部降级的玩法模块记录（按 module_id 命名空间隔离）。"""

    module_id: str
    module_card: str
    reason: str
    stage: str
    recorded_at_ms: int
    exception_type: str = ""
    snapshot_path: str | None = None


@dataclass(frozen=True)
class DegradedTaskRecord:
    """当前 epoch 内因可恢复异常被局部降级的子任务记录（按 task_id 独立隔离，不连坐同模块兄弟任务）。"""

    task_id: str
    module_id: str
    module_card: str
    reason: str
    stage: str
    recorded_at_ms: int
    day_key: str = ""
    display_name: str = ""
    exception_type: str = ""
    snapshot_path: str | None = None


class EpochMaterialCapCache:
    """绑定会话 epoch 生命周期的「资源储量」基础原料精确库存上限缓存，新 epoch 自动失效。"""

    def __init__(self, epoch: str) -> None:
        self._epoch = str(epoch)
        self._caps: dict[str, int] = {}
        self._probed: bool = False

    @property
    def epoch(self) -> str:
        return self._epoch

    def reset_for_epoch(self, new_epoch: str) -> None:
        clean = str(new_epoch)
        if clean != self._epoch:
            self._epoch = clean
            self._caps.clear()
            self._probed = False

    def ensure_epoch(self, epoch: str) -> None:
        self.reset_for_epoch(epoch)

    def is_probed(self, *, epoch: str | None = None) -> bool:
        if epoch is not None:
            self.ensure_epoch(epoch)
        return self._probed

    def mark_probed(self, *, epoch: str | None = None) -> None:
        if epoch is not None:
            self.ensure_epoch(epoch)
        self._probed = True

    def get_caps(self, *, epoch: str | None = None) -> dict[str, int]:
        if epoch is not None:
            self.ensure_epoch(epoch)
        return dict(self._caps)

    def set_caps(self, caps: Mapping[str, int], *, epoch: str | None = None) -> None:
        if epoch is not None:
            self.ensure_epoch(epoch)
        cleaned = {str(k): int(v) for k, v in caps.items() if int(v) > 0}
        if cleaned:
            self._caps.update(cleaned)
            self._probed = True


class EpochDegradationRegistry:
    """严格绑定当前 epoch 内存的建筑位移与子任务/单模块局部降级注册表，新 epoch 自动清零。"""

    def __init__(self, epoch: str) -> None:
        self._epoch = str(epoch)
        self._records: dict[str, DegradedBuildingRecord] = {}
        self._module_records: dict[str, DegradedModuleRecord] = {}
        self._task_records: dict[str, DegradedTaskRecord] = {}
        self._task_degraded_listeners: list[Callable[[str], None]] = []
        self._module_degraded_listeners: list[Callable[[str], None]] = []
        self._epoch_reset_listeners: list[Callable[[str], None]] = []

    def add_degradation_listeners(
        self,
        *,
        on_task_degraded: Callable[[str], None] | None = None,
        on_module_degraded: Callable[[str], None] | None = None,
        on_epoch_reset: Callable[[str], None] | None = None,
    ) -> None:
        """注册降级/代际切换只读通知钩子（用于模块需求表等防饿死自动清理，幂等去重）。"""
        if on_task_degraded is not None and on_task_degraded not in self._task_degraded_listeners:
            self._task_degraded_listeners.append(on_task_degraded)
        if (
            on_module_degraded is not None
            and on_module_degraded not in self._module_degraded_listeners
        ):
            self._module_degraded_listeners.append(on_module_degraded)
        if on_epoch_reset is not None and on_epoch_reset not in self._epoch_reset_listeners:
            self._epoch_reset_listeners.append(on_epoch_reset)

    @property
    def epoch(self) -> str:
        return self._epoch

    def reset_for_epoch(self, new_epoch: str) -> None:
        clean = str(new_epoch)
        if clean != self._epoch:
            self._epoch = clean
            self._records.clear()
            self._module_records.clear()
            self._task_records.clear()
            for cb in list(self._epoch_reset_listeners):
                cb(clean)

    def reset_for_day(self, new_day_key: str) -> tuple[str, ...]:
        """跨 Asia/Shanghai 00:00 自然日时自动清除前一日已记录的子任务降级状态以便新日复检。"""
        clean_day = str(new_day_key or "").strip()
        if not clean_day:
            return ()
        cleared: list[str] = []
        for tid, rec in list(self._task_records.items()):
            if rec.day_key and rec.day_key != clean_day:
                self._task_records.pop(tid, None)
                cleared.append(tid)
        return tuple(cleared)

    def mark_degraded(self, record: DegradedBuildingRecord) -> None:
        self._records[record.building_name] = record

    def is_building_degraded(self, building_name: str) -> bool:
        return building_name in self._records

    def clear_building_degraded(self, building_name: str) -> DegradedBuildingRecord | None:
        return self._records.pop(str(building_name or "").strip(), None)

    def clear_buildings_for_card(self, module_card: str) -> tuple[DegradedBuildingRecord, ...]:
        """清除指定业务卡片下的全部建筑级局部降级记录，不影响其他卡片。"""
        clean_card = str(module_card or "").strip()
        if not clean_card:
            return ()
        removed: list[DegradedBuildingRecord] = []
        for bname, rec in list(self._records.items()):
            if rec.module_card == clean_card:
                self._records.pop(bname, None)
                removed.append(rec)
        return tuple(removed)

    def list_degraded_buildings(self) -> tuple[DegradedBuildingRecord, ...]:
        return tuple(self._records.values())

    def mark_task_degraded(
        self,
        record_or_task_id: DegradedTaskRecord | str,
        *,
        module_id: str = "",
        module_card: str = "",
        display_name: str = "",
        reason: str = "",
        stage: str = "task_execution",
        recorded_at_ms: int = 0,
        day_key: str = "",
        exception_type: str = "",
        snapshot_path: str | None = None,
    ) -> DegradedTaskRecord:
        if isinstance(record_or_task_id, DegradedTaskRecord):
            record = record_or_task_id
        else:
            clean_tid = str(record_or_task_id or "").strip()
            if not clean_tid:
                raise ValueError("task_id 不能为空")
            inferred_mod = str(module_id or "").strip() or clean_tid.split(":", 1)[0]
            record = DegradedTaskRecord(
                task_id=clean_tid,
                module_id=inferred_mod,
                module_card=str(module_card or ""),
                display_name=str(display_name or ""),
                reason=str(reason or "子任务可恢复异常"),
                stage=str(stage or "task_execution"),
                recorded_at_ms=int(recorded_at_ms),
                day_key=str(day_key or ""),
                exception_type=str(exception_type or ""),
                snapshot_path=snapshot_path,
            )
        self._task_records[record.task_id] = record
        for cb in list(self._task_degraded_listeners):
            cb(record.task_id)
        return record

    def is_task_degraded(self, task_id: str) -> bool:
        return str(task_id or "").strip() in self._task_records

    def get_degraded_task(self, task_id: str) -> DegradedTaskRecord | None:
        return self._task_records.get(str(task_id or "").strip())

    def clear_task_degraded(self, task_id: str) -> DegradedTaskRecord | None:
        return self._task_records.pop(str(task_id or "").strip(), None)

    def list_degraded_tasks(
        self,
        *,
        module_id: str | None = None,
        module_card: str | None = None,
    ) -> tuple[DegradedTaskRecord, ...]:
        items = list(self._task_records.values())
        if module_id is not None:
            clean_mod = str(module_id).strip()
            items = [r for r in items if r.module_id == clean_mod]
        if module_card is not None:
            clean_card = str(module_card).strip()
            items = [r for r in items if r.module_card == clean_card]
        return tuple(items)

    def mark_module_degraded(
        self,
        record_or_module_id: DegradedModuleRecord | str,
        *,
        module_card: str = "",
        reason: str = "",
        stage: str = "module_execution",
        recorded_at_ms: int = 0,
        exception_type: str = "",
        snapshot_path: str | None = None,
    ) -> DegradedModuleRecord:
        if isinstance(record_or_module_id, DegradedModuleRecord):
            record = record_or_module_id
        else:
            clean_id = str(record_or_module_id or "").strip()
            if not clean_id:
                raise ValueError("module_id 不能为空")
            record = DegradedModuleRecord(
                module_id=clean_id,
                module_card=str(module_card or ""),
                reason=str(reason or "模块可恢复异常"),
                stage=str(stage or "module_execution"),
                recorded_at_ms=int(recorded_at_ms),
                exception_type=str(exception_type or ""),
                snapshot_path=snapshot_path,
            )
        self._module_records[record.module_id] = record
        for cb in list(self._module_degraded_listeners):
            cb(record.module_id)
        return record

    def is_module_degraded(self, module_id: str) -> bool:
        return str(module_id or "").strip() in self._module_records

    def get_degraded_module(self, module_id: str) -> DegradedModuleRecord | None:
        return self._module_records.get(str(module_id or "").strip())

    def list_degraded_modules(self) -> tuple[DegradedModuleRecord, ...]:
        return tuple(self._module_records.values())

    def build_module_alert(self, module_card: str) -> dict[str, str] | None:
        """生成符合 LogModuleCard.vue layout.alert 契约的局部降级警告横幅载荷（聚合子任务粒、模块粒与建筑粒降级）。"""
        matched_buildings = [r for r in self._records.values() if r.module_card == module_card]
        matched_modules = [
            r for r in self._module_records.values() if r.module_card == module_card
        ]
        matched_tasks = [
            r for r in self._task_records.values() if r.module_card == module_card
        ]
        if not matched_buildings and not matched_modules and not matched_tasks:
            return None

        unit_entries: list[str] = []
        for tr in matched_tasks:
            label = f"{tr.display_name}[{tr.task_id}]" if tr.display_name else tr.task_id
            unit_entries.append(f"{label}（{tr.reason}）")
        for mr in matched_modules:
            unit_entries.append(f"{mr.module_id}（{mr.reason}）")

        if matched_buildings and not unit_entries:
            names = "、".join(r.building_name for r in matched_buildings)
            return {
                "type": "warning",
                "message": f"当前会话已局部降级跳过定位异常建筑：{names}（其余 HUD 直达玩法不受影响，新会话自动复检）",
            }
        unit_summaries = "；".join(unit_entries)
        if matched_buildings:
            names = "、".join(r.building_name for r in matched_buildings)
            return {
                "type": "warning",
                "message": (
                    f"当前会话已局部降级子任务：{unit_summaries}；"
                    f"同时跳过定位异常建筑：{names}（其余玩法继续正常运行，新会话自动复检）"
                ),
            }
        noun = "异常子任务" if matched_tasks else "异常子模块"
        return {
            "type": "warning",
            "message": f"当前会话已局部降级{noun}：{unit_summaries}（其余玩法继续正常运行，新会话自动复检）",
        }


class DegradationBreakerReporter:
    """分级局部降级台账管理与全局安全熔断原子上报协作者。"""

    def __init__(
        self,
        *,
        ports: PlatformPorts,
        account_id: int,
        epoch: str,
        account_name: str = "",
        sink: EngineSink | None = None,
        snapshot_store: SanitizedSnapshotStore | None = None,
        trajectory_logger: RollingJsonlTrajectoryLogger | None = None,
        degradation: EpochDegradationRegistry | None = None,
        material_cap_cache: EpochMaterialCapCache | None = None,
        fallback_frame_provider: Callable[[], np.ndarray | None] | None = None,
        on_circuit_breaker_tripped: Callable[[], None] | None = None,
    ) -> None:
        self.ports = ports
        self.account_id = int(account_id)
        self.epoch = str(epoch)
        self.account_name = str(account_name)
        self.sink = sink
        self.snapshot_store = snapshot_store
        self.trajectory_logger = trajectory_logger
        self.degradation = (
            EpochDegradationRegistry(self.epoch) if degradation is None else degradation
        )
        self.material_cap_cache = (
            EpochMaterialCapCache(self.epoch)
            if material_cap_cache is None
            else material_cap_cache
        )
        self._fallback_frame_provider = fallback_frame_provider
        self._on_circuit_breaker_tripped = on_circuit_breaker_tripped
        self._wave_observer: Any = None

    def set_wave_observer(self, observer: Any | None) -> None:
        """绑定/解绑当前波次日志追踪观察者。"""
        self._wave_observer = observer

    def reset_for_epoch(self, new_epoch: str) -> None:
        """切换会话 epoch 并清空当前代际局部降级台账与材料上限缓存。"""
        self.epoch = str(new_epoch)
        self.degradation.reset_for_epoch(self.epoch)
        self.material_cap_cache.reset_for_epoch(self.epoch)

    def save_sanitized_snapshot(
        self,
        *,
        fault_code: str,
        stage: str,
        frame_bgr: np.ndarray | None = None,
    ) -> str | None:
        """保存脱敏现场截图；若未提供帧且游戏窗口仍在则尝试现场抓取一帧。"""
        if self.snapshot_store is None:
            return None
        target_frame = frame_bgr
        if target_frame is None and self.ports.activity_monitor.is_window_present():
            try:
                target_frame = self.ports.window.capture_frame().frame_bgr
            except (RuntimeError, TimeoutError):
                target_frame = None
        if target_frame is None:
            return None
        saved = self.snapshot_store.save_snapshot(
            self.account_id,
            target_frame,
            fault_code=fault_code,
            stage=stage,
        )
        return saved.filename

    async def report_building_degraded(
        self,
        building_name: str,
        *,
        module_card: str = "建筑",
        reason: str,
        stage: str = "building_locate",
        frame_bgr: np.ndarray | None = None,
    ) -> DegradedBuildingRecord:
        """建筑定位失败局部降级：仅记录当前 epoch 降级集合、落盘脱敏截图并上报 warning 事件，绝不触发全局熔断。"""
        now_ms = self.ports.clock.now_ms()
        snapshot_path = self.save_sanitized_snapshot(
            fault_code=FaultCode.BUILDING_LOCATION_DEGRADED.value,
            stage=stage,
            frame_bgr=frame_bgr,
        )
        record = DegradedBuildingRecord(
            building_name=building_name,
            module_card=module_card,
            reason=reason,
            stage=stage,
            recorded_at_ms=now_ms,
            snapshot_path=snapshot_path,
        )
        self.degradation.mark_degraded(record)

        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage=stage,
            action="building_degraded",
            outcome="warning",
            detail=f"{building_name}: {reason}",
            meta={"building": building_name, "snapshotPath": snapshot_path},
        )

        if self.sink is not None:
            meta: dict[str, Any] = {
                "faultCode": FaultCode.BUILDING_LOCATION_DEGRADED.value,
                "stage": stage,
                "building": building_name,
            }
            if snapshot_path:
                meta["snapshotPath"] = snapshot_path
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=now_ms,
                module=module_card,
                status="warning",
                title=f"建筑「{building_name}」定位失败，已在当前会话局部降级跳过",
                desc=reason,
                error_reason=reason,
                meta=meta,
            )

        if self._wave_observer is not None:
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="warning",
                category="building_degraded",
                module=module_card or "建筑",
                title=f"建筑「{building_name}」定位失败，已局部降级跳过",
                detail=reason,
                fault_code=FaultCode.BUILDING_LOCATION_DEGRADED.value,
                snapshot_path=snapshot_path,
            )

        return record

    async def report_module_degraded(
        self,
        module_id: str,
        *,
        module_card: str = "登录与连接",
        reason: str,
        stage: str = "module_execution",
        exception_type: str = "",
        frame_bgr: np.ndarray | None = None,
    ) -> DegradedModuleRecord:
        """单模块可恢复异常局部降级：按 module_id 记录当前 epoch 降级集合并上报 warning 事件，绝不触发全局熔断。"""
        now_ms = self.ports.clock.now_ms()
        fallback_frame = (
            frame_bgr
            if frame_bgr is not None
            else (
                self._fallback_frame_provider()
                if self._fallback_frame_provider is not None
                else None
            )
        )
        snapshot_path = (
            self.save_sanitized_snapshot(
                fault_code="MODULE_RECOVERABLE_DEGRADED",
                stage=stage,
                frame_bgr=fallback_frame,
            )
            if fallback_frame is not None
            else None
        )
        record = self.degradation.mark_module_degraded(
            module_id,
            module_card=module_card,
            reason=reason,
            stage=stage,
            recorded_at_ms=now_ms,
            exception_type=exception_type,
            snapshot_path=snapshot_path,
        )

        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage=stage,
            action="module_degraded",
            outcome="warning",
            detail=f"{module_id}: {reason}",
            meta={
                "moduleId": module_id,
                "moduleCard": module_card,
                "exceptionType": exception_type,
                "snapshotPath": snapshot_path,
            },
        )

        if self.sink is not None:
            meta: dict[str, Any] = {
                "faultCode": "MODULE_RECOVERABLE_DEGRADED",
                "stage": stage,
                "moduleId": module_id,
            }
            if exception_type:
                meta["exceptionType"] = exception_type
            if snapshot_path:
                meta["snapshotPath"] = snapshot_path
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=now_ms,
                module=module_card or "登录与连接",
                status="warning",
                title=f"子模块「{module_id}」出现可恢复异常，已在当前会话局部降级",
                desc=reason,
                error_reason=reason,
                meta=meta,
            )

        if self._wave_observer is not None:
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="warning",
                category="module_degraded",
                module=module_card or "登录与连接",
                title=f"子模块「{module_id}」局部降级",
                detail=reason,
                fault_code="MODULE_RECOVERABLE_DEGRADED",
                snapshot_path=snapshot_path,
            )

        return record

    async def report_task_degraded(
        self,
        task_id: str,
        *,
        module_id: str = "",
        module_card: str = "登录与连接",
        display_name: str = "",
        reason: str,
        stage: str = "task_execution",
        exception_type: str = "",
        frame_bgr: np.ndarray | None = None,
        snapshot_path: str | None = None,
    ) -> DegradedTaskRecord:
        """单子任务可恢复异常局部降级：按 task_id 独立隔离记录并上报 warning 事件，不连坐同模块兄弟任务，绝不触发全局熔断。"""
        now_ms = self.ports.clock.now_ms()
        day_key = format_shanghai_day(now_ms)
        clean_tid = str(task_id or "").strip()
        resolved_mod = str(module_id or "").strip() or clean_tid.split(":", 1)[0]
        resolved_snapshot_path = snapshot_path
        if resolved_snapshot_path is None:
            live_frame = frame_bgr
            if live_frame is None:
                try:
                    captured = await run_sync_with_ports(
                        self.ports, self.ports.window.capture_frame
                    )
                    live_frame = getattr(captured, "frame_bgr", None)
                except Exception:
                    live_frame = None
            resolved_snapshot_path = (
                self.save_sanitized_snapshot(
                    fault_code="TASK_RECOVERABLE_DEGRADED",
                    stage=stage,
                    frame_bgr=live_frame,
                )
                if live_frame is not None
                else None
            )
        snapshot_path = resolved_snapshot_path
        record = self.degradation.mark_task_degraded(
            clean_tid,
            module_id=resolved_mod,
            module_card=module_card,
            display_name=display_name,
            reason=reason,
            stage=stage,
            recorded_at_ms=now_ms,
            day_key=day_key,
            exception_type=exception_type,
            snapshot_path=snapshot_path,
        )

        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage=stage,
            action="task_degraded",
            outcome="warning",
            detail=f"{clean_tid}: {reason}",
            meta={
                "taskId": clean_tid,
                "moduleId": resolved_mod,
                "moduleCard": module_card,
                "exceptionType": exception_type,
                "snapshotPath": snapshot_path,
            },
        )

        if self.sink is not None:
            meta: dict[str, Any] = {
                "faultCode": "TASK_RECOVERABLE_DEGRADED",
                "stage": stage,
                "taskId": clean_tid,
                "moduleId": resolved_mod,
            }
            if exception_type:
                meta["exceptionType"] = exception_type
            if snapshot_path:
                meta["snapshotPath"] = snapshot_path
            label = display_name or clean_tid
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=now_ms,
                module=module_card or "登录与连接",
                status="warning",
                title=f"任务「{label}」发生可恢复异常，已在当前会话局部降级",
                desc=reason,
                error_reason=reason,
                meta=meta,
            )

        if self._wave_observer is not None:
            label = display_name or clean_tid
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="warning",
                category="task_degraded",
                module=module_card or "登录与连接",
                task_id=clean_tid,
                title=f"任务「{label}」局部降级",
                detail=reason,
                fault_code="TASK_RECOVERABLE_DEGRADED",
                snapshot_path=snapshot_path,
            )

        return record

    async def trigger_circuit_breaker(
        self,
        *,
        fault_code: FaultCode | str,
        reason: str,
        stage: str,
        frame_bgr: np.ndarray | None = None,
        module: str = "登录与连接",
        title: str = "触发安全熔断，已保护性停机",
        meta: Mapping[str, Any] | None = None,
        overlay_label: str | None = None,
    ) -> CircuitBreakerReport:
        """原子触发安全熔断：停止截帧流、保存脱敏现场截图、落库复位 is_started=0 + run_status='error' 并推送本地通知。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()

        fc_str = str(getattr(fault_code, "value", fault_code))
        now_ms = self.ports.clock.now_ms()
        snapshot_path = self.save_sanitized_snapshot(
            fault_code=fc_str,
            stage=stage,
            frame_bgr=frame_bgr,
        )
        if self._on_circuit_breaker_tripped is not None:
            self._on_circuit_breaker_tripped()

        extra_meta = filter_circuit_breaker_extra_meta(meta)
        traj_meta = merge_circuit_breaker_meta(
            extra_meta,
            fault_code=fc_str,
            snapshot_path=snapshot_path,
            stage=stage,
            omit_empty=False,
        )

        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage=stage,
            action="trip_circuit_breaker",
            outcome="error",
            detail=reason,
            meta=traj_meta,
        )

        if self.sink is not None:
            await self.sink.trip_circuit_breaker(
                self.account_id,
                self.epoch,
                reason,
                snapshot_path=snapshot_path,
                fault_code=fc_str,
                stage=stage,
                module=module,
                title=title,
                ts=now_ms,
                meta=extra_meta or None,
            )

        self.ports.overlay_bar.update(
            OverlayState(
                status="error",
                label=(
                    overlay_label
                    if overlay_label is not None
                    else f"安全熔断：{fc_str}"
                ),
                account_name=self.account_name,
                paused=False,
            )
        )
        self.ports.notifier.notify(
            NotificationPayload(
                title=title,
                message=reason,
                level="error",
                account_id=self.account_id,
            )
        )
        if self._wave_observer is not None:
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="error",
                category="circuit_breaker",
                module=module or "登录与连接",
                title=title,
                detail=reason,
                fault_code=fc_str,
                snapshot_path=snapshot_path,
            )

        return CircuitBreakerReport(
            fault_code=fault_code,
            reason=reason,
            stage=stage,
            snapshot_path=snapshot_path,
            tripped_at_ms=now_ms,
            notified=True,
        )
