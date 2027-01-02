"""子命令 `run-task`：单任务独立运行薄命令行适配层（参数解析、退出码与诊断报告格式化）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from backend.cli.common import emit_output
from backend.cli.task_session_builder import (
    StandaloneSessionAbortError,
    StandaloneTaskSession,
    StandaloneTaskSessionBuilder,
    StandaloneTaskSessionConfig,
    clone_sqlite_readonly_to_sandbox as _clone_sqlite_readonly_to_sandbox,
    ensure_humanized_input_guard as _ensure_humanized_input_guard,
    load_and_verify_template_guards,
    resolve_default_console_db_path as _resolve_default_console_db_path,
)
from backend.vision.ports import PlatformPorts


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


def _format_report_output(
    session: StandaloneTaskSession,
    run_report: Any,
) -> tuple[dict[str, Any], list[str], int]:
    cfg = session.config
    report_dict = run_report.to_dict()
    payload = {
        "command": "run-task",
        "sandboxed": cfg.sandboxed,
        "accountId": session.account_id,
        "guards": session.guards_meta,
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
        f"[run-task] 任务={session.task_id} · 结果={'通过 (OK)' if run_report.ok else '失败 (FAILED)'} · 状态={outcome_status}",
        f"  模式：{'dry-run' if cfg.dry_run else 'live'} · 存储={'持久化(--persist)' if cfg.persist else '隔离沙盒(零修改生产库)'} · 耗时={run_report.total_duration_ms}ms",
        f"  动作审计：总点击={run_report.action_audit.click_count}（业务点击={run_report.action_audit.business_click_count}）· 总拖拽={run_report.action_audit.drag_count}",
    ]
    if run_report.auto_ran_dependencies:
        human_lines.append(f"  自动补跑前置：{', '.join(run_report.auto_ran_dependencies)}")
    if run_report.missing_dependencies is not None:
        human_lines.append(
            f"  缺失硬前置：{', '.join(run_report.missing_dependencies.missing_hard_facts)}"
        )
    if run_report.error:
        human_lines.append(f"  诊断：{run_report.error}")
    return payload, human_lines, (0 if run_report.ok else 1)


def _format_runtime_failure(
    session: StandaloneTaskSession,
    *,
    error_code: str,
    error: str,
    human_line: str,
    exit_code: int,
    extra: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str], int]:
    cfg = session.config
    payload: dict[str, Any] = {
        "command": "run-task",
        "ok": False,
        "taskId": session.task_id,
        "dryRun": cfg.dry_run,
        "noDeps": cfg.no_deps,
        "persisted": cfg.persist,
        "sandboxed": cfg.sandboxed,
        "errorCode": error_code,
        "error": error,
        "guards": session.guards_meta,
    }
    if extra:
        payload.update(extra)
    return payload, [human_line], exit_code


def _resolve_breaker_snapshots(session: StandaloneTaskSession, breaker: Any) -> list[str]:
    snaps: list[str] = []
    if breaker is not None and breaker.snapshot_path:
        raw_snap = Path(breaker.snapshot_path)
        if raw_snap.is_file():
            snaps.append(str(raw_snap))
        else:
            matched = list(session.snapshot_store.snapshots_root.rglob(raw_snap.name))
            snaps.append(str(matched[0]) if matched else str(breaker.snapshot_path))
    return snaps


def run_task_command(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
    window_lock_probe: Any | None = None,
    registry: Any | None = None,
    store: Any | None = None,
) -> int:
    from backend.engine.safety_runtime import CircuitBreakerTrippedError
    from backend.vision.ports import ForbiddenClickError, OperationInterruptedError

    task_id = str(args.task_id or "").strip()
    as_json = bool(args.json)
    seed_dir = Path(args.seed_dir) if args.seed_dir else None
    override_dir = Path(args.override_dir) if args.override_dir else None

    try:
        template_store, guards_meta = load_and_verify_template_guards(
            task_id=task_id,
            seed_dir=seed_dir,
            override_dir=override_dir,
        )
    except StandaloneSessionAbortError as abort:
        emit_output(abort.to_payload(), as_json=as_json, human_lines=abort.human_lines)
        return abort.exit_code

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
            as_json=as_json,
            human_lines=[f"[run-task] 参数错误：{err_msg}"],
        )
        return 2
    guards_meta["maxAdsOverride"] = int(raw_max_ads) if raw_max_ads is not None else None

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
            as_json=as_json,
            human_lines=[f"[run-task] 参数错误：{exc}"],
        )
        return 2

    config = StandaloneTaskSessionConfig(
        task_id=task_id,
        dry_run=bool(args.dry_run),
        no_deps=bool(args.no_deps),
        persist=bool(args.persist),
        account_id=int(args.account_id),
        db_path=Path(args.db_path).expanduser() if args.db_path else None,
        frame_path=Path(args.frame) if args.frame else None,
        title=str(args.title),
        seed_dir=seed_dir,
        override_dir=override_dir,
        lock_path=Path(args.lock_path).expanduser() if args.lock_path else None,
        artifacts_dir=Path(args.artifacts_dir).expanduser() if args.artifacts_dir else None,
        progress_state_dir=getattr(args, "progress_state_dir", None),
        skip_preflight=bool(args.skip_preflight),
        max_ads=guards_meta["maxAdsOverride"],
        inject_stock=inject_stock,
        inject_demands=inject_demands,
        inject_facts=inject_facts,
    )

    builder = StandaloneTaskSessionBuilder(
        config,
        ports=ports,
        window_lock_probe=window_lock_probe,
        registry=registry,
        store=store,
        template_store=template_store,
        guards_meta=guards_meta,
    )

    try:
        session = builder.build()
    except StandaloneSessionAbortError as abort:
        emit_output(abort.to_payload(), as_json=as_json, human_lines=abort.human_lines)
        return abort.exit_code

    with session:
        try:
            run_report = session.run()
        except ForbiddenClickError as exc:
            payload, lines, rc = _format_runtime_failure(
                session,
                error_code="FORBIDDEN_CLICK",
                error=str(exc),
                human_line=f"[run-task] 付费硬黑名单强拦（FORBIDDEN_CLICK）：{exc}",
                exit_code=4,
            )
            emit_output(payload, as_json=as_json, human_lines=lines)
            return rc
        except OperationInterruptedError as exc:
            payload, lines, rc = _format_runtime_failure(
                session,
                error_code="INTERRUPTED",
                error=str(exc),
                human_line=f"[run-task] 外层硬中断（INTERRUPTED，零额外点击）：{exc}",
                exit_code=5,
                extra={"signalKind": getattr(exc, "signal_kind", "")},
            )
            emit_output(payload, as_json=as_json, human_lines=lines)
            return rc
        except CircuitBreakerTrippedError as exc:
            breaker = exc.breaker
            fault_val = (
                str(getattr(breaker.fault_code, "value", breaker.fault_code))
                if breaker is not None
                else "CIRCUIT_BREAKER"
            )
            payload, lines, rc = _format_runtime_failure(
                session,
                error_code="CIRCUIT_BREAKER",
                error=str(exc),
                human_line=f"[run-task] 触发安全熔断（{fault_val}）：{exc}",
                exit_code=6,
                extra={
                    "faultCode": fault_val,
                    "anomalySnapshotPaths": _resolve_breaker_snapshots(session, breaker),
                },
            )
            emit_output(payload, as_json=as_json, human_lines=lines)
            return rc

        payload, lines, rc = _format_report_output(session, run_report)
        emit_output(payload, as_json=as_json, human_lines=lines)
        return rc


__all__ = [
    "_clone_sqlite_readonly_to_sandbox",
    "_ensure_humanized_input_guard",
    "_parse_demands_args",
    "_parse_facts_args",
    "_parse_int_mapping_args",
    "_resolve_default_console_db_path",
    "register_run_task_parser",
    "run_task_command",
]
