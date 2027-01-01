"""顶层调试 CLI 参数解析器构建与主分发入口（`python -m backend.cli`）。"""

from __future__ import annotations

import argparse
from typing import Any, Sequence

from backend.cli.capture_fixture import register_capture_fixture_parser, run_capture_fixture
from backend.cli.doctor import register_doctor_parser, run_doctor
from backend.cli.run_task import register_run_task_parser, run_task_command
from backend.cli.scan_factory import register_scan_factory_parser, run_scan_factory
from backend.cli.verify_anchors import register_verify_anchors_parser, run_verify_anchors
from backend.vision.ports import PlatformPorts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.cli",
        description="《疯狂水世界》macOS 视觉只读体检、配方中心核录入、脱敏离线测试集抓取与单任务独立调试工具",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    register_doctor_parser(sub)
    register_verify_anchors_parser(sub)
    register_scan_factory_parser(sub)
    register_capture_fixture_parser(sub)
    register_run_task_parser(sub)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    ports: PlatformPorts | None = None,
    window_lock_probe: Any | None = None,
    registry: Any | None = None,
    store: Any | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "doctor":
        return run_doctor(args, ports=ports)
    if args.subcommand == "verify-anchors":
        return run_verify_anchors(args, ports=ports)
    if args.subcommand == "scan-factory":
        return run_scan_factory(args, ports=ports)
    if args.subcommand == "capture-fixture":
        return run_capture_fixture(args, ports=ports)
    if args.subcommand == "run-task":
        return run_task_command(
            args,
            ports=ports,
            window_lock_probe=window_lock_probe,
            registry=registry,
            store=store,
        )
    parser.error(f"Unknown subcommand: {args.subcommand}")
    return 2
