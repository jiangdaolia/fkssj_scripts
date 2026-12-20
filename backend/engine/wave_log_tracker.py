"""波次执行日志追踪器（WaveLogTracker）：聚合单波次内的任务明细、实际/总耗时、中断重开与异常问题。"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from backend.engine.core.contracts import (
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
)

if TYPE_CHECKING:
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.scheduler import TaskStepRecord


def _extract_raw_event_fields(
    raw_ev: TaskEventContribution | Mapping[str, Any] | None,
) -> dict[str, Any]:
    if raw_ev is None:
        return {}
    if isinstance(raw_ev, TaskEventContribution):
        return {
            "module": str(raw_ev.module or "").strip(),
            "status": str(raw_ev.status or "").strip(),
            "title": str(raw_ev.title or "").strip(),
            "desc": str(raw_ev.desc or "").strip(),
            "waitReason": str(raw_ev.wait_reason or "").strip(),
            "errorReason": str(raw_ev.error_reason or "").strip(),
            "gains": [],
            "kv": [],
            "meta": dict(raw_ev.meta or {}),
        }
    if isinstance(raw_ev, Mapping):
        raw_meta = raw_ev.get("meta")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        raw_gains = raw_ev.get("gains")
        gains = [dict(g) for g in raw_gains if isinstance(g, Mapping)] if isinstance(raw_gains, list) else []
        raw_kv = raw_ev.get("kv")
        kv = [dict(k) for k in raw_kv if isinstance(k, Mapping)] if isinstance(raw_kv, list) else []
        return {
            "module": str(raw_ev.get("module") or "").strip(),
            "status": str(raw_ev.get("status") or "").strip(),
            "title": str(raw_ev.get("title") or "").strip(),
            "desc": str(raw_ev.get("desc") or "").strip(),
            "waitReason": str(raw_ev.get("waitReason") or raw_ev.get("wait_reason") or "").strip(),
            "errorReason": str(raw_ev.get("errorReason") or raw_ev.get("error_reason") or "").strip(),
            "gains": gains,
            "kv": kv,
            "meta": meta,
        }
    return {}


def _extract_positive_count_items(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Mapping):
        return []
    pairs: list[tuple[str, int]] = []
    for k, v in raw.items():
        name = str(k or "").strip()
        if not name or isinstance(v, bool):
            continue
        try:
            cnt = int(v)
        except (TypeError, ValueError):
            continue
        if cnt > 0:
            pairs.append((name, cnt))
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return [{"name": name, "count": cnt} for name, cnt in pairs]


def _extract_detail_groups_from_meta(meta: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """从玩法模块事件 meta 中提炼可读的物资/作物/采补明细分组（按数量降序）。"""
    if not isinstance(meta, Mapping):
        return []
    groups: list[dict[str, Any]] = []

    instant_items = _extract_positive_count_items(meta.get("instantCrafted"))
    if instant_items:
        groups.append({"label": "秒产", "items": instant_items})

    queued_items = _extract_positive_count_items(meta.get("longQueued"))
    if queued_items:
        groups.append({"label": "入队", "items": queued_items})

    planted_items = _extract_positive_count_items(meta.get("plantedByCrop"))
    if planted_items:
        groups.append({"label": "补种", "items": planted_items})

    # 优先读取单场景实测增量 (*Gained)，避免同波多采集子场景串显周期累计 gained
    gained_raw = (
        meta.get("fishingGained")
        or meta.get("salvageGained")
        or meta.get("divingGained")
        or meta.get("gained")
    )
    gained_items = _extract_positive_count_items(gained_raw)
    if gained_items:
        groups.append({"label": "采集", "items": gained_items})

    collector_items = _extract_positive_count_items(meta.get("stockDeltas"))
    if collector_items:
        groups.append({"label": "收取", "items": collector_items})

    return groups


def _resolve_interrupt_label(kind: str, raw_reason: str = "") -> tuple[str, str]:
    clean_reason = str(raw_reason or "").strip()
    if kind == "yield":
        return "yield", clean_reason or "检测到人工操作，触发人工退让"
    if kind == "pause":
        return "pause", clean_reason or "用户手动暂停"
    if kind == "reconnect":
        return "reconnect", clean_reason or "网络波动或顶号重连"
    if kind == "hosting_window":
        return "hosting_window_ended", clean_reason or "超出托管时间窗"
    if kind == "stopped":
        return "stopped", clean_reason or "用户停止托管"
    if kind in ("emergency", "circuit_breaker"):
        return "circuit_breaker", clean_reason or "触发安全熔断"
    return kind or "yield", clean_reason or "中断重开"


class WaveLogTracker:
    """单波次运行日志聚合器：严格区分实际执行耗时与退让/暂停等待耗时。"""

    def __init__(
        self,
        *,
        account_id: int,
        epoch: str,
        wave_no: int,
        wake_kind: str,
        started_at_ms: int,
        wave_id: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.account_id = int(account_id)
        self.epoch = str(epoch)
        self.wave_no = max(1, int(wave_no))
        self.wave_id = str(wave_id or "").strip() or f"{self.epoch}:w{self.wave_no}"
        self.wake_kind = str(wake_kind or "regular")
        self.started_at_ms = int(started_at_ms)
        self.ended_at_ms: int | None = None
        self.status: str = "running"

        self.rounds_started: int = 0
        self.hud_gate_runs: int = 0
        self.yield_count: int = 0
        self.pause_count: int = 0
        self.reconnect_count: int = 0

        self._hud_gate_duration_ms: int = 0
        self._active_work_ms: int = 0
        self._wait_duration_ms: int = 0
        self._active_hud_start_ms: int | None = None
        self._active_round_start_ms: int | None = None
        self._active_interrupt_start_ms: int | None = None
        self._current_round_index: int = 0
        self._current_running_task_name: str = ""
        self._interrupted_task_name: str = ""

        self.tasks: list[dict[str, Any]] = []
        self.issues: list[dict[str, Any]] = []
        self.interrupts: list[dict[str, Any]] = []
        self.next_state: str = ""
        self.next_wake_at: int | None = None
        self.next_wake_kind: str | None = None

    @property
    def is_finalized(self) -> bool:
        with self._lock:
            return self.ended_at_ms is not None

    # ------------------------------------------------------------------
    # Lifecycle & Phase Hooks
    # ------------------------------------------------------------------

    def set_running_task(self, display_name: str) -> None:
        self._current_running_task_name = str(display_name or "").strip()

    def clear_running_task(self) -> None:
        self._current_running_task_name = ""

    def on_hud_gate_start(self, ts_ms: int) -> None:
        self.hud_gate_runs += 1
        self._active_hud_start_ms = int(ts_ms)

    def on_hud_gate_end(self, ts_ms: int) -> None:
        if self._active_hud_start_ms is not None:
            elapsed = max(0, int(ts_ms) - self._active_hud_start_ms)
            self._hud_gate_duration_ms += elapsed
            self._active_work_ms += elapsed
            self._active_hud_start_ms = None

    def on_round_start(self, round_index: int, ts_ms: int) -> None:
        self._current_round_index = max(1, int(round_index))
        self.rounds_started = max(self.rounds_started, self._current_round_index)
        self._active_round_start_ms = int(ts_ms)

    def on_round_end(self, ts_ms: int) -> None:
        if self._active_round_start_ms is not None:
            elapsed = max(0, int(ts_ms) - self._active_round_start_ms)
            self._active_work_ms += elapsed
            self._active_round_start_ms = None
        self._current_running_task_name = ""

    def on_interrupt_start(self, ts_ms: int) -> None:
        self._interrupted_task_name = self._current_running_task_name
        # 中断前先封账当前进行中的 HUD 或 round 活跃耗时
        if self._active_hud_start_ms is not None:
            self.on_hud_gate_end(ts_ms)
        if self._active_round_start_ms is not None:
            self.on_round_end(ts_ms)
        self._active_interrupt_start_ms = int(ts_ms)

    def on_interrupt_end(
        self,
        *,
        kind: str,
        stage: str,
        reason: str,
        ts_ms: int,
        interrupted_task_name: str = "",
    ) -> None:
        end_ms = int(ts_ms)
        wait_ms = 0
        if self._active_interrupt_start_ms is not None:
            wait_ms = max(0, end_ms - self._active_interrupt_start_ms)
            self._wait_duration_ms += wait_ms
            self._active_interrupt_start_ms = None

        norm_kind, norm_reason = _resolve_interrupt_label(kind, reason)
        if norm_kind == "yield":
            self.yield_count += 1
        elif norm_kind == "pause":
            self.pause_count += 1
        elif norm_kind == "reconnect":
            self.reconnect_count += 1

        entry: dict[str, Any] = {
            "ts": end_ms,
            "kind": norm_kind,
            "stage": str(stage or ""),
            "reason": norm_reason,
            "waitDurationMs": wait_ms,
            "roundIndex": self._current_round_index if self._current_round_index > 0 else 0,
        }
        task_label = str(
            interrupted_task_name
            or self._interrupted_task_name
            or self._current_running_task_name
            or ""
        ).strip()
        self._interrupted_task_name = ""
        if task_label:
            entry["interruptedTaskName"] = task_label
        self.interrupts.append(entry)

    # ------------------------------------------------------------------
    # Issue Collection & Deduplication
    # ------------------------------------------------------------------

    def record_issue(
        self,
        *,
        ts: int,
        severity: str,
        category: str,
        module: str,
        title: str,
        detail: str,
        task_id: str = "",
        fault_code: str = "",
        snapshot_path: str | None = None,
    ) -> None:
        clean_sev = "error" if str(severity).lower() == "error" else "warning"
        clean_cat = str(category or "task_degraded").strip()
        clean_mod = str(module or "登录与连接").strip() or "登录与连接"
        clean_title = str(title or "").strip() or "执行异常告警"
        clean_detail = str(detail or "").strip()
        clean_tid = str(task_id or "").strip()
        clean_fc = str(fault_code or "").strip()
        clean_snap = str(snapshot_path).strip() if snapshot_path else None

        # 同波次内去重合并：若 SafetyRuntime.report_task_degraded 与 TaskStepRecord 均触发，合并并保留脱敏截图
        cur_round = self._current_round_index
        with self._lock:
            if self.ended_at_ms is not None:
                return
            for existing in reversed(self.issues):
                same_task_deg = (
                    clean_cat == "task_degraded"
                    and existing.get("category") == "task_degraded"
                    and clean_tid
                    and existing.get("taskId") == clean_tid
                    and existing.get("roundIndex") == cur_round
                )
                same_exact = (
                    existing.get("category") == clean_cat
                    and existing.get("module") == clean_mod
                    and existing.get("title") == clean_title
                    and existing.get("detail") == clean_detail
                )
                if same_task_deg or same_exact:
                    if clean_snap and not existing.get("snapshotPath"):
                        existing["snapshotPath"] = clean_snap
                    if clean_fc and not existing.get("faultCode"):
                        existing["faultCode"] = clean_fc
                    if clean_detail and not existing.get("detail"):
                        existing["detail"] = clean_detail
                    if clean_sev == "error":
                        existing["severity"] = "error"
                    return

            item: dict[str, Any] = {
                "ts": int(ts),
                "severity": clean_sev,
                "category": clean_cat,
                "module": clean_mod,
                "title": clean_title,
                "detail": clean_detail,
                "roundIndex": cur_round,
            }
            if clean_tid:
                item["taskId"] = clean_tid
            if clean_fc:
                item["faultCode"] = clean_fc
            if clean_snap:
                item["snapshotPath"] = clean_snap
            self.issues.append(item)

    # ------------------------------------------------------------------
    # Task Step Recording
    # ------------------------------------------------------------------

    def record_task_step(
        self,
        record: TaskStepRecord,
        *,
        registry: ModuleRegistry,
        now_ms: int,
    ) -> None:
        self._current_running_task_name = ""
        emitted_by_task: dict[str, dict[str, Any]] = {}
        raw_emitted = (
            record.emitted_events
            if record.emitted_events
            else ((record.emitted_event,) if record.emitted_event is not None else ())
        )
        for ev in raw_emitted:
            if not isinstance(ev, Mapping):
                continue
            ev_meta = ev.get("meta")
            tid = (
                str(ev_meta.get("taskId") or "").strip()
                if isinstance(ev_meta, Mapping)
                else ""
            )
            key = tid or record.task_id
            if key not in emitted_by_task:
                emitted_by_task[key] = dict(ev)

        self._append_single_task_outcome(
            task_id=record.task_id,
            display_name=record.display_name,
            module_card=record.module_card,
            outcome=record.outcome,
            started_at_ms=record.started_at_ms or now_ms,
            ended_at_ms=record.ended_at_ms or now_ms,
            duration_ms=record.duration_ms,
            emitted_event=emitted_by_task.get(record.task_id),
            preempt_timed_out=record.preempt_timed_out,
            preempt_withdrawal_ms=record.preempt_withdrawal_ms,
            pipeline_report=record.pipeline_report,
            registry=registry,
            now_ms=now_ms,
        )

        for peer_tid, peer_outcome in record.outcome.peer_outcomes.items():
            clean_ptid = str(peer_tid).strip()
            if not clean_ptid:
                continue
            self._append_single_task_outcome(
                task_id=clean_ptid,
                display_name="",
                module_card="",
                outcome=peer_outcome,
                started_at_ms=record.ended_at_ms or now_ms,
                ended_at_ms=record.ended_at_ms or now_ms,
                duration_ms=0,
                emitted_event=emitted_by_task.get(clean_ptid),
                preempt_timed_out=False,
                preempt_withdrawal_ms=None,
                pipeline_report=None,
                registry=registry,
                now_ms=now_ms,
                bundled_peer=True,
            )

    def _append_single_task_outcome(
        self,
        *,
        task_id: str,
        display_name: str,
        module_card: str,
        outcome: TaskExecutionOutcome,
        started_at_ms: int,
        ended_at_ms: int,
        duration_ms: int,
        emitted_event: Mapping[str, Any] | None,
        preempt_timed_out: bool,
        preempt_withdrawal_ms: int | None,
        pipeline_report: Any,
        registry: ModuleRegistry,
        now_ms: int,
        bundled_peer: bool = False,
    ) -> None:
        tdesc = registry.get_task(task_id)
        mod = registry.module_for_task(task_id)
        resolved_name = (
            str(display_name or "").strip()
            or (tdesc.display_name if tdesc is not None else "")
            or task_id
        )
        ev_info = _extract_raw_event_fields(emitted_event if emitted_event is not None else outcome.event)
        resolved_module = (
            str(ev_info.get("module") or "").strip()
            or str(module_card or "").strip()
            or (mod.descriptor.target_card if mod is not None else "")
            or "登录与连接"
        )

        evidence = getattr(pipeline_report, "evidence", None)
        verified_noop_reason = str(getattr(evidence, "verified_noop_reason", "") or "").strip()
        no_change_limit_hit = bool(getattr(evidence, "no_change_limit_hit", False))
        unmet_no_progress = bool(getattr(evidence, "unmet_goal_without_progress", False))
        judge_rejected_daily = bool(getattr(evidence, "judge_rejected_daily", False))
        judge_notes = tuple(getattr(evidence, "judge_notes", ()) or ())

        ev_status = str(ev_info.get("status") or "").strip().lower()
        is_degraded = outcome.status is TaskOutcomeStatus.DEGRADED
        is_event_issue = ev_status in ("warning", "error", "failed")
        is_no_progress_issue = (
            not is_degraded
            and (no_change_limit_hit or unmet_no_progress or judge_rejected_daily)
        )
        is_issue = bool(is_degraded or preempt_timed_out or is_event_issue or is_no_progress_issue)

        has_substantive_action = bool(
            not is_issue
            and (
                outcome.made_progress
                or (
                    emitted_event is not None
                    and ev_status not in ("warning", "error", "failed")
                )
            )
        )
        kind = "issue" if is_issue else ("action" if has_substantive_action else "noop")

        ev_meta = ev_info.get("meta") if isinstance(ev_info.get("meta"), Mapping) else {}
        snapshot_path = (
            str(ev_meta.get("snapshotPath")).strip()
            if isinstance(ev_meta, Mapping) and ev_meta.get("snapshotPath")
            else None
        )
        error_reason = (
            str(outcome.error_reason or "").strip()
            or str(ev_info.get("errorReason") or "").strip()
        )
        wait_summary = (
            str(outcome.wait_summary or "").strip()
            or str(ev_info.get("waitReason") or "").strip()
        )

        title = str(ev_info.get("title") or "").strip()
        summary = str(ev_info.get("desc") or "").strip()
        if not title:
            if is_degraded:
                title = f"{resolved_name}发生可恢复异常（已降级）"
            elif kind == "action":
                title = f"{resolved_name}完成"
            else:
                title = f"{resolved_name}检视无事"
        if not summary:
            if is_degraded:
                summary = error_reason or "子任务执行异常"
            elif verified_noop_reason:
                summary = verified_noop_reason
            elif wait_summary:
                summary = wait_summary
            elif judge_notes:
                summary = "；".join(str(n) for n in judge_notes if str(n).strip())
            elif kind == "noop":
                summary = "已验真当前无事可做"

        # 若为异常类任务，同步归口到本波 issues 清单
        if is_degraded:
            self.record_issue(
                ts=ended_at_ms or now_ms,
                severity="warning",
                category="task_degraded",
                module=resolved_module,
                task_id=task_id,
                title=f"任务「{resolved_name}」局部降级",
                detail=error_reason or summary or "子任务可恢复异常",
                fault_code=str(ev_meta.get("faultCode") or "TASK_RECOVERABLE_DEGRADED"),
                snapshot_path=snapshot_path,
            )
        elif preempt_timed_out:
            timeout_detail = (
                f"收到软抢占信号后耗时 {preempt_withdrawal_ms / 1000.0:.1f}s 才退回干净主界面"
                if preempt_withdrawal_ms is not None
                else "软抢占撤回超时"
            )
            self.record_issue(
                ts=ended_at_ms or now_ms,
                severity="warning",
                category="preempt_timeout",
                module=resolved_module,
                task_id=task_id,
                title=f"任务「{resolved_name}」软抢占撤回超时",
                detail=timeout_detail,
                fault_code="PREEMPT_WITHDRAWAL_TIMEOUT",
                snapshot_path=snapshot_path,
            )
        elif is_no_progress_issue:
            detail_text = (
                "；".join(str(n) for n in judge_notes if str(n).strip())
                or summary
                or "存在目标但连续无进展"
            )
            self.record_issue(
                ts=ended_at_ms or now_ms,
                severity="warning",
                category="no_progress",
                module=resolved_module,
                task_id=task_id,
                title=f"任务「{resolved_name}」无进展收敛告警",
                detail=detail_text,
                snapshot_path=snapshot_path,
            )
        elif is_event_issue:
            self.record_issue(
                ts=ended_at_ms or now_ms,
                severity="error" if ev_status in ("error", "failed") else "warning",
                category="task_degraded",
                module=resolved_module,
                task_id=task_id,
                title=title,
                detail=error_reason or summary,
                fault_code=str(ev_meta.get("faultCode") or ""),
                snapshot_path=snapshot_path,
            )

        detail_groups = _extract_detail_groups_from_meta(ev_meta)
        polls_executed = ev_meta.get("pollsExecuted") if isinstance(ev_meta, Mapping) else None
        if (
            isinstance(polls_executed, int)
            and not isinstance(polls_executed, bool)
            and polls_executed > 0
            and summary
            and "轮询" not in summary
        ):
            summary = f"{summary}（轮询 {polls_executed} 次）"

        task_item: dict[str, Any] = {
            "taskId": task_id,
            "displayName": resolved_name,
            "module": resolved_module,
            "roundIndex": max(1, self._current_round_index),
            "startedAt": int(started_at_ms),
            "endedAt": int(ended_at_ms),
            "durationMs": max(0, int(duration_ms)),
            "outcomeStatus": outcome.status.value,
            "kind": kind,
            "title": title,
            "summary": summary,
        }
        if detail_groups:
            task_item["detailGroups"] = detail_groups
        if wait_summary:
            task_item["waitSummary"] = wait_summary
        if error_reason:
            task_item["errorReason"] = error_reason
        if ev_info.get("gains"):
            task_item["gains"] = list(ev_info["gains"])
        if ev_info.get("kv"):
            task_item["kv"] = list(ev_info["kv"])
        if snapshot_path:
            task_item["snapshotPath"] = snapshot_path
        if bundled_peer:
            task_item["bundledPeer"] = True
        with self._lock:
            if self.ended_at_ms is not None:
                return
            self.tasks.append(task_item)

    # ------------------------------------------------------------------
    # Finalization & Serialization
    # ------------------------------------------------------------------

    def finalize(
        self,
        *,
        ended_at_ms: int,
        outcome_status: str,
        rounds_started: int | None = None,
        hud_gate_runs: int | None = None,
        yield_count: int | None = None,
        pause_count: int | None = None,
        reconnect_count: int | None = None,
        breaker: Any = None,
        next_state: str = "",
        next_wake_at: int | None = None,
        next_wake_kind: str | None = None,
    ) -> bool:
        with self._lock:
            if self.ended_at_ms is not None:
                return False
            end_ms = max(self.started_at_ms, int(ended_at_ms))
            if self._active_hud_start_ms is not None:
                self.on_hud_gate_end(end_ms)
            if self._active_round_start_ms is not None:
                self.on_round_end(end_ms)
            if self._active_interrupt_start_ms is not None:
                self._wait_duration_ms += max(0, end_ms - self._active_interrupt_start_ms)
                self._active_interrupt_start_ms = None

            if rounds_started is not None:
                self.rounds_started = max(self.rounds_started, int(rounds_started))
            if hud_gate_runs is not None:
                self.hud_gate_runs = max(self.hud_gate_runs, int(hud_gate_runs))
            if yield_count is not None:
                self.yield_count = max(self.yield_count, int(yield_count))
            if pause_count is not None:
                self.pause_count = max(self.pause_count, int(pause_count))
            if reconnect_count is not None:
                self.reconnect_count = max(self.reconnect_count, int(reconnect_count))

            self.next_state = str(next_state or "")
            self.next_wake_at = int(next_wake_at) if next_wake_at is not None else None
            self.next_wake_kind = str(next_wake_kind) if next_wake_kind else None

            if breaker is not None:
                fc_val = str(getattr(breaker, "fault_code", "") or "")
                if hasattr(getattr(breaker, "fault_code", None), "value"):
                    fc_val = str(breaker.fault_code.value)
                self.record_issue(
                    ts=int(getattr(breaker, "tripped_at_ms", None) or end_ms),
                    severity="error",
                    category="circuit_breaker",
                    module="登录与连接",
                    title="触发安全熔断，已保护性停机",
                    detail=str(getattr(breaker, "reason", "") or "触发安全熔断保护性停机"),
                    fault_code=fc_val,
                    snapshot_path=getattr(breaker, "snapshot_path", None),
                )

            self.ended_at_ms = end_ms
            if outcome_status == "circuit_breaker":
                self.status = "circuit_breaker"
            elif outcome_status == "stopped":
                self.status = "interrupted_stopped"
            elif len(self.issues) > 0:
                self.status = "completed_with_issues"
            elif outcome_status == "restarted_and_completed" or self.yield_count > 0 or self.pause_count > 0:
                self.status = "restarted_completed"
            else:
                self.status = "completed"
            return True

    def _compute_durations(self, now_ms: int) -> tuple[int, int, int, int]:
        ref_end = self.ended_at_ms if self.ended_at_ms is not None else max(self.started_at_ms, int(now_ms))
        total_ms = max(0, ref_end - self.started_at_ms)

        live_hud_ms = self._hud_gate_duration_ms
        live_active_ms = self._active_work_ms
        live_wait_ms = self._wait_duration_ms

        if self.ended_at_ms is None:
            if self._active_hud_start_ms is not None:
                delta = max(0, ref_end - self._active_hud_start_ms)
                live_hud_ms += delta
                live_active_ms += delta
            if self._active_round_start_ms is not None:
                live_active_ms += max(0, ref_end - self._active_round_start_ms)
            if self._active_interrupt_start_ms is not None:
                live_wait_ms += max(0, ref_end - self._active_interrupt_start_ms)

        has_wait = live_wait_ms > 0 or self.yield_count > 0 or self.pause_count > 0
        if not has_wait:
            # 无退让/暂停等待时，实际执行耗时直接对齐总耗时（避免 1ms 缝隙造成读数困惑）
            active_ms = total_ms
            wait_ms = 0
        else:
            wait_ms = min(total_ms, max(0, live_wait_ms))
            if live_active_ms > 0:
                active_ms = min(total_ms, live_active_ms)
            else:
                active_ms = max(0, total_ms - wait_ms)
            if wait_ms == 0 and total_ms > active_ms:
                wait_ms = total_ms - active_ms

        return active_ms, total_ms, wait_ms, min(active_ms, max(0, live_hud_ms))

    def to_store_kwargs(self, *, now_ms: int) -> dict[str, Any]:
        with self._lock:
            active_ms, total_ms, wait_ms, hud_ms = self._compute_durations(now_ms)
            action_count = sum(1 for t in self.tasks if t.get("kind") == "action")
            noop_count = sum(1 for t in self.tasks if t.get("kind") == "noop")
            issue_count = len(self.issues)

            modules: list[str] = []
            seen_mod: set[str] = set()
            for item in self.tasks:
                m = str(item.get("module") or "").strip()
                if m and m not in seen_mod:
                    seen_mod.add(m)
                    modules.append(m)
            for iss in self.issues:
                m = str(iss.get("module") or "").strip()
                if m and m not in seen_mod:
                    seen_mod.add(m)
                    modules.append(m)

            return {
                "wave_id": self.wave_id,
                "epoch": self.epoch,
                "wave_no": self.wave_no,
                "wake_kind": self.wake_kind,
                "status": self.status,
                "started_at": self.started_at_ms,
                "ended_at": self.ended_at_ms,
                "updated_at": int(now_ms),
                "active_duration_ms": active_ms,
                "total_duration_ms": total_ms,
                "wait_duration_ms": wait_ms,
                "hud_gate_duration_ms": hud_ms,
                "rounds_started": self.rounds_started,
                "yield_count": self.yield_count,
                "pause_count": self.pause_count,
                "action_count": action_count,
                "noop_count": noop_count,
                "issue_count": issue_count,
                "modules": modules,
                "payload": {
                    "reconnectCount": self.reconnect_count,
                    "hudGateRuns": self.hud_gate_runs,
                    "tasks": list(self.tasks),
                    "issues": list(self.issues),
                    "interrupts": list(self.interrupts),
                    "nextState": self.next_state,
                    "nextWakeAt": self.next_wake_at,
                    "nextWakeKind": self.next_wake_kind,
                },
            }


def build_incident_wave_kwargs(
    *,
    epoch: str,
    wave_no: int = 0,
    ts_ms: int,
    module: str,
    title: str,
    detail: str,
    fault_code: str = "",
    snapshot_path: str | None = None,
) -> dict[str, Any]:
    """构造波次外突发熔断/权限失败的独立异常记录（不占用正常按日波次编号）。"""
    clean_mod = str(module or "登录与连接").strip() or "登录与连接"
    issue: dict[str, Any] = {
        "ts": int(ts_ms),
        "severity": "error",
        "category": "circuit_breaker",
        "module": clean_mod,
        "title": str(title or "触发安全熔断，已保护性停机"),
        "detail": str(detail or ""),
        "roundIndex": 0,
    }
    if fault_code:
        issue["faultCode"] = str(fault_code)
    if snapshot_path:
        issue["snapshotPath"] = str(snapshot_path)

    return {
        "wave_id": f"{epoch}:incident-{int(ts_ms)}-{max(0, int(wave_no))}",
        "epoch": str(epoch),
        "wave_no": 0,
        "wake_kind": "incident",
        "status": "circuit_breaker",
        "started_at": int(ts_ms),
        "ended_at": int(ts_ms),
        "updated_at": int(ts_ms),
        "active_duration_ms": 0,
        "total_duration_ms": 0,
        "wait_duration_ms": 0,
        "hud_gate_duration_ms": 0,
        "rounds_started": 0,
        "yield_count": 0,
        "pause_count": 0,
        "action_count": 0,
        "noop_count": 0,
        "issue_count": 1,
        "modules": [clean_mod],
        "payload": {
            "reconnectCount": 0,
            "hudGateRuns": 0,
            "tasks": [],
            "issues": [issue],
            "interrupts": [],
            "nextState": "error",
            "nextWakeAt": None,
            "nextWakeKind": None,
        },
        "allow_bind_epoch": True,
    }


def build_mock_wave_kwargs(
    *,
    epoch: str,
    wave_seq: int,
    daily_wave_no: int,
    gameplay_events: Sequence[Mapping[str, Any]],
    next_state: str,
) -> dict[str, Any]:
    """从 MockEngine 批量刷新事件构造轻量确定性波次日志载荷。"""
    recent_slice = list(gameplay_events[-8:])
    started_at = int(recent_slice[0].get("ts") or 0)
    ended_at = int(recent_slice[-1].get("ts") or started_at)
    active_ms = max(1_200, min(180_000, ended_at - started_at + 1_200))
    wave_tasks: list[dict[str, Any]] = []
    wave_issues: list[dict[str, Any]] = []
    wave_modules: list[str] = []
    per_task_ms = max(300, active_ms // max(1, len(recent_slice)))

    for idx, ev in enumerate(recent_slice):
        mod_name = str(ev.get("module") or "资源")
        if mod_name not in wave_modules:
            wave_modules.append(mod_name)
        ev_st = str(ev.get("status") or "success").lower()
        ev_payload = ev.get("payload") if isinstance(ev.get("payload"), Mapping) else {}
        is_iss = ev_st in ("warning", "error", "failed")
        t_ts = int(ev.get("ts") or ended_at)
        task_item: dict[str, Any] = {
            "taskId": f"mock:{mod_name}:{idx}",
            "displayName": mod_name,
            "module": mod_name,
            "roundIndex": 1,
            "startedAt": max(started_at, t_ts - per_task_ms),
            "endedAt": t_ts,
            "durationMs": per_task_ms,
            "outcomeStatus": "degraded" if is_iss else "completed",
            "kind": "issue" if is_iss else "action",
            "title": str(ev.get("title") or f"{mod_name}执行完成"),
            "summary": str(ev.get("desc") or ""),
        }
        if ev_payload.get("gains"):
            task_item["gains"] = list(ev_payload["gains"])
        if ev_payload.get("kv"):
            task_item["kv"] = list(ev_payload["kv"])
        if ev_payload.get("errorReason"):
            task_item["errorReason"] = str(ev_payload["errorReason"])
        wave_tasks.append(task_item)
        if is_iss:
            wave_issues.append(
                {
                    "ts": t_ts,
                    "severity": "error" if ev_st in ("error", "failed") else "warning",
                    "category": "task_degraded",
                    "module": mod_name,
                    "title": str(ev.get("title") or f"{mod_name}异常"),
                    "detail": str(ev_payload.get("errorReason") or ev.get("desc") or ""),
                    "roundIndex": 1,
                }
            )

    end_ts = max(started_at + active_ms, ended_at)
    return {
        "wave_id": f"{epoch}:mock-w{wave_seq}",
        "epoch": str(epoch),
        "wave_no": max(1, int(daily_wave_no)),
        "wake_kind": "regular" if wave_seq > 1 else "cold_start",
        "status": "completed_with_issues" if wave_issues else "completed",
        "started_at": started_at,
        "ended_at": end_ts,
        "updated_at": end_ts,
        "active_duration_ms": active_ms,
        "total_duration_ms": active_ms,
        "wait_duration_ms": 0,
        "hud_gate_duration_ms": 0,
        "rounds_started": 1,
        "yield_count": 0,
        "pause_count": 0,
        "action_count": sum(1 for t in wave_tasks if t["kind"] == "action"),
        "noop_count": 0,
        "issue_count": len(wave_issues),
        "modules": wave_modules,
        "payload": {
            "reconnectCount": 0,
            "hudGateRuns": 1,
            "tasks": wave_tasks,
            "issues": wave_issues,
            "interrupts": [],
            "nextState": str(next_state or "running"),
            "nextWakeAt": None,
            "nextWakeKind": None,
        },
    }
