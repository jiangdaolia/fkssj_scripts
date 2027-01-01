"""DegradationBreakerReporter 独立协作者单元测试（Spec #330 / #349）。

测试接缝：`DegradationBreakerReporter` 公开接口
- 捕获：建筑/模块/子任务三级局部降级台账隔离、脱敏留证截图回退策略、代际与自然日清零、
  全局安全熔断原子停流/告警/通知/元数据过滤及波次观察者联动。
- 不测：SafetyRuntime 门面或私有内部字段。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.safety.degradation_breaker import (
    DegradationBreakerReporter,
    EpochDegradationRegistry,
)
from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


def _solid_frame(color: tuple[int, int, int] = (70, 90, 110)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)


@dataclass
class _RecordingSink:
    events: list[dict[str, Any]] = field(default_factory=list)
    breakers: list[dict[str, Any]] = field(default_factory=list)

    async def append_event(self, account_id: int, **kwargs: Any) -> None:
        self.events.append({"account_id": account_id, **kwargs})

    async def trip_circuit_breaker(
        self, account_id: int, epoch: str, reason: str, **kwargs: Any
    ) -> None:
        self.breakers.append(
            {"account_id": account_id, "epoch": epoch, "reason": reason, **kwargs}
        )


@dataclass
class _RecordingWaveObserver:
    issues: list[dict[str, Any]] = field(default_factory=list)

    def record_issue(self, **kwargs: Any) -> None:
        self.issues.append(dict(kwargs))


@pytest.mark.asyncio
async def test_degradation_reporter_isolates_building_module_and_task_levels_and_resets_by_epoch(
    tmp_path: Path,
) -> None:
    """建筑、模块与子任务三级局部降级各自独立记录、留证并触发警告上报，绝不触发全局熔断且新 epoch 自动清零。"""
    wall_ms = _ts_ms(2026, 12, 20, 10, 30, 0)
    frame_live = _solid_frame((45, 65, 85))
    frame_fallback = _solid_frame((120, 110, 100))
    bundle = build_offline_platform_ports(
        frames=[("live", frame_live)],
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    sink = _RecordingSink()
    observer = _RecordingWaveObserver()
    snap_store = SanitizedSnapshotStore(artifacts_root=tmp_path, clock=bundle.clock)
    traj_logger = RollingJsonlTrajectoryLogger(artifacts_root=tmp_path, clock=bundle.clock)

    degraded_task_hooks: list[str] = []
    degraded_mod_hooks: list[str] = []
    reset_hooks: list[str] = []

    reporter = DegradationBreakerReporter(
        ports=bundle.ports,
        account_id=7,
        epoch="ep-1",
        account_name="测试号",
        sink=sink,
        snapshot_store=snap_store,
        trajectory_logger=traj_logger,
        fallback_frame_provider=lambda: frame_fallback,
    )
    reporter.set_wave_observer(observer)
    reporter.degradation.add_degradation_listeners(
        on_task_degraded=degraded_task_hooks.append,
        on_module_degraded=degraded_mod_hooks.append,
        on_epoch_reset=reset_hooks.append,
    )

    # 1. 建筑级局部降级（未传 frame_bgr 时自动抓取当前帧留证）
    b_rec = await reporter.report_building_degraded(
        "材料厂",
        module_card="工厂",
        reason="连续两次定位未命中建筑锚点",
        stage="building_locate",
    )
    assert b_rec.building_name == "材料厂"
    assert b_rec.snapshot_path is not None
    assert reporter.degradation.is_building_degraded("材料厂") is True
    assert reporter.degradation.is_building_degraded("建材厂") is False

    # 2. 模块级局部降级（未传 frame_bgr 时回退使用 fallback_frame_provider）
    m_rec = await reporter.report_module_degraded(
        "island.museum",
        module_card="博物馆",
        reason="界面未出现预期按钮",
        exception_type="RuntimeError",
    )
    assert m_rec.module_id == "island.museum"
    assert m_rec.snapshot_path is not None
    assert reporter.degradation.is_module_degraded("island.museum") is True
    assert degraded_mod_hooks == ["island.museum"]

    # 3. 子任务级局部降级（保留上海自然日 day_key，不连坐同模块兄弟任务）
    t_rec = await reporter.report_task_degraded(
        "island.factory:produce",
        module_card="工厂",
        display_name="工厂排产",
        reason="单次 OCR 校验异常",
        exception_type="ValueError",
    )
    assert t_rec.task_id == "island.factory:produce"
    assert t_rec.module_id == "island.factory"
    assert t_rec.day_key == "2026-12-20"
    assert t_rec.snapshot_path is not None
    assert reporter.degradation.is_task_degraded("island.factory:produce") is True
    assert reporter.degradation.is_task_degraded("island.factory:harvest") is False
    assert degraded_task_hooks == ["island.factory:produce"]

    # 聚合告警横幅同时涵盖子任务与建筑降级，且未触发任何全局熔断或桌面通知
    factory_alert = reporter.degradation.build_module_alert("工厂")
    assert factory_alert is not None
    assert "工厂排产[island.factory:produce]" in factory_alert["message"]
    assert "材料厂" in factory_alert["message"]
    assert sink.breakers == []
    assert bundle.notifier.notifications == []
    assert [evt["status"] for evt in sink.events] == ["warning", "warning", "warning"]
    assert [issue["category"] for issue in observer.issues] == [
        "building_degraded",
        "module_degraded",
        "task_degraded",
    ]

    # 跨自然日仅清除前一日子任务降级，不影响建筑与模块记录
    cleared_tasks = reporter.degradation.reset_for_day("2026-12-21")
    assert cleared_tasks == ("island.factory:produce",)
    assert reporter.degradation.is_task_degraded("island.factory:produce") is False
    assert reporter.degradation.is_building_degraded("材料厂") is True

    # 新 epoch 彻底清零降级台账与材料上限缓存
    reporter.material_cap_cache.set_caps({"木材": 1200})
    assert reporter.material_cap_cache.get_caps() == {"木材": 1200}
    reporter.reset_for_epoch("ep-2")
    assert reporter.epoch == "ep-2"
    assert reset_hooks == ["ep-2"]
    assert reporter.degradation.is_building_degraded("材料厂") is False
    assert reporter.degradation.is_module_degraded("island.museum") is False
    assert reporter.material_cap_cache.get_caps() == {}


@pytest.mark.asyncio
async def test_degradation_reporter_trips_atomic_circuit_breaker_and_filters_extra_meta(
    tmp_path: Path,
) -> None:
    """触发安全熔断时原子停流、脱敏留证、过滤保留键后落库、推送通知并触发状态回调。"""
    wall_ms = _ts_ms(2026, 12, 20, 14, 15, 0)
    frame_paid = _solid_frame((90, 40, 40))
    bundle = build_offline_platform_ports(
        frames=[("paid", frame_paid)],
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    bundle.window.start_stream()
    assert bundle.window.is_streaming() is True

    sink = _RecordingSink()
    observer = _RecordingWaveObserver()
    tripped_callbacks: list[str] = []
    snap_store = SanitizedSnapshotStore(artifacts_root=tmp_path, clock=bundle.clock)
    traj_logger = RollingJsonlTrajectoryLogger(artifacts_root=tmp_path, clock=bundle.clock)

    reporter = DegradationBreakerReporter(
        ports=bundle.ports,
        account_id=9,
        epoch="ep-cb-1",
        account_name="熔断单测号",
        sink=sink,
        snapshot_store=snap_store,
        trajectory_logger=traj_logger,
        on_circuit_breaker_tripped=lambda: tripped_callbacks.append("tripped"),
    )
    reporter.set_wave_observer(observer)

    report = await reporter.trigger_circuit_breaker(
        fault_code=FaultCode.PAID_HAZARD_SUBCARD,
        reason="命中充值弹窗红线，保护性停机",
        stage="hud_gate",
        frame_bgr=frame_paid,
        module="登录与连接",
        title="命中付费弹窗红线，已熔断",
        meta={"faultCode": "SHOULD_BE_STRIPPED", "matchedKeyword": "首充特惠"},
        overlay_label="安全熔断：付费弹窗",
    )

    assert bundle.window.is_streaming() is False
    assert tripped_callbacks == ["tripped"]
    assert report.fault_code == FaultCode.PAID_HAZARD_SUBCARD
    assert report.tripped_at_ms == wall_ms
    assert report.snapshot_path is not None
    assert report.notified is True

    # Sink 接收的 extra meta 已剔除保留字段，保留业务诊断字段
    assert len(sink.breakers) == 1
    assert sink.breakers[0]["fault_code"] == FaultCode.PAID_HAZARD_SUBCARD.value
    assert sink.breakers[0]["meta"] == {"matchedKeyword": "首充特惠"}
    assert sink.breakers[0]["snapshot_path"] == report.snapshot_path

    # 悬浮条、桌面通知与波次观察者同步收到告警
    assert bundle.overlay.states[-1].status == "error"
    assert bundle.overlay.states[-1].label == "安全熔断：付费弹窗"
    assert len(bundle.notifier.notifications) == 1
    assert bundle.notifier.notifications[0].level == "error"
    assert bundle.notifier.notifications[0].account_id == 9
    assert len(observer.issues) == 1
    assert observer.issues[0]["severity"] == "error"
    assert observer.issues[0]["category"] == "circuit_breaker"


def test_epoch_degradation_registry_allows_targeted_card_and_task_clears() -> None:
    """EpochDegradationRegistry 支持按卡片精准清除建筑降级且不波及其他卡片。"""
    reg = EpochDegradationRegistry("ep-clear")
    reg.mark_task_degraded("island.farm:replant", module_card="农田", reason="异常")
    reg.mark_module_degraded("island.equip", module_card="装备", reason="异常")
    assert reg.clear_task_degraded("island.farm:replant") is not None
    assert reg.is_task_degraded("island.farm:replant") is False
    assert reg.is_module_degraded("island.equip") is True


def test_safety_subpackage_is_acyclic_and_has_zero_reverse_imports() -> None:
    """`backend/engine/safety/` 内部依赖严格无环（DAG）且零反向导入门面、业务模块、共享层与上层路由/存储。"""
    from tests.test_engine_layered_architecture_guard import (
        REPO_ROOT,
        _module_name_for_path,
        find_prefix_import_violations,
        find_shared_import_cycles,
    )

    safety_root = REPO_ROOT / "backend" / "engine" / "safety"
    py_files = sorted(safety_root.rglob("*.py"))
    assert {p.name for p in py_files} >= {
        "__init__.py",
        "models.py",
        "degradation_breaker.py",
        "takeover_yield.py",
        "connectivity_hud.py",
    }

    forbidden_prefixes = (
        "backend.engine.safety_runtime",
        "backend.engine.real_engine",
        "backend.engine.modules",
        "backend.engine.shared",
        "backend.engine.mock_engine",
        "backend.store",
        "backend.routes",
        "backend.api",
        "backend.app",
        "backend.cli",
    )

    violations: list[str] = []
    sources: dict[str, tuple[str, bool]] = {}
    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        mod_name = _module_name_for_path(py_path)
        is_init = py_path.name == "__init__.py"
        sources[mod_name] = (src, is_init)
        violations.extend(
            find_prefix_import_violations(
                src,
                module_name=mod_name,
                forbidden_prefixes=forbidden_prefixes,
                is_package_init=is_init,
                filename=py_path.relative_to(REPO_ROOT).as_posix(),
            )
        )
    assert violations == [], "backend/engine/safety 反向导入违例：\n" + "\n".join(violations)
    assert find_shared_import_cycles(sources) == []
