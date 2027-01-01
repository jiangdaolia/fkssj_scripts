"""《疯狂水世界》顶层调试与运维 CLI 包（`python -m backend.cli`）。

零 PyObjC 强制导入：
- 在离线模式（`--frame` / `--frames` / `--offline` 或注入 `PlatformPorts`）下，完全不导入任何 macOS 私有框架，
  可在 Linux CI 与无权限 macOS 环境中 100% 端到端运行；
- 仅在真机模式（未提供离线帧且未注入端口）下按需延迟调用 `backend.vision.macos` 适配层。

支持子命令（按子模块拆分）：
- `doctor`          （`backend.cli.doctor`）— 综合体检平台/依赖/权限/双层模板/付费硬黑名单与窗口可达性
- `verify-anchors`  （`backend.cli.verify_anchors`）— 零点击只读体检窗口几何、干净 HUD 四锚点+红返回、双层模板与硬黑名单
- `scan-factory`    （`backend.cli.scan_factory`）— 裁剪生产建筑面板产品 114×114 中心核图标并按官方中文配方名写入本机热覆盖目录
- `capture-fixture` （`backend.cli.capture_fixture`）— 抓取脱敏测试帧序列与坐标/锚点元数据，可直接喂给 CI 离线回放基座
- `run-task`        （`backend.cli.run_task`）— 单任务独立运行、隔离沙盒、跨进程单窗口互斥与全量安全护栏
"""

from __future__ import annotations

from backend.cli.capture_fixture import (
    FIXTURE_REDACTION_RECTS_REF,
    load_captured_fixture,
    run_capture_fixture,
)
from backend.cli.doctor import run_doctor
from backend.cli.entrypoint import build_parser, main
from backend.cli.run_task import run_task_command
from backend.cli.scan_factory import (
    FACTORY_DETAIL_NAME_ROI,
    FACTORY_ITEM_ICON_ROI,
    FACTORY_TITLE_ROI,
    normalize_official_item_name,
    run_scan_factory,
)
from backend.cli.verify_anchors import run_verify_anchors

__all__ = [
    "FACTORY_DETAIL_NAME_ROI",
    "FACTORY_ITEM_ICON_ROI",
    "FACTORY_TITLE_ROI",
    "FIXTURE_REDACTION_RECTS_REF",
    "build_parser",
    "load_captured_fixture",
    "main",
    "normalize_official_item_name",
    "run_capture_fixture",
    "run_doctor",
    "run_scan_factory",
    "run_task_command",
    "run_verify_anchors",
]
