"""ConnectivityHudRecovery 独立协作者单元测试（Spec #330 / #349）。

测试接缝：`ConnectivityHudRecovery` 公开接口
- 捕获：网络状态 OCR 分类优先级（顶号 > 断线 > 加载）、顶号冷却与手动恢复首轮跳过、
  黑屏自动重载、非硬红线 HUD 故障有界自愈与硬安全红线（强制引导/付费弹窗）零重载直达熔断。
- 不测：SafetyRuntime 门面与人工退让/接管守卫状态机。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.safety.connectivity_hud import ConnectivityHudRecovery
from backend.engine.safety.models import (
    RECONNECT_CONFIRM_SAFE_PT,
    CircuitBreakerReport,
    SafetyRuntimeConfig,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode, HudGateConfig
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x1 = cx - tw // 2
        y1 = cy - th // 2
        frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr
    return frame


def _make_black_screen_frame() -> np.ndarray:
    frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    frame[:88, :] = (235, 235, 235)
    return frame


def test_connectivity_recovery_classifies_kickoff_before_disconnect_and_normalizes_loading() -> None:
    """顶号关键词优先级高于断线关键词，且支持繁体加载文案归一化。"""
    wall_ms = _ts_ms(2026, 12, 22, 12, 0, 0)
    f = np.full((REF_WIN_H, REF_WIN_W, 3), (60, 60, 60), dtype=np.uint8)
    bundle = build_offline_platform_ports(
        frames=[("kick", f), ("disc", f), ("load", f)],
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "kick", "network_status", [OcrLine("账号已在其他设备登录，请重新连接", 0.99)]
    )
    bundle.ocr.register("disc", "network_status", [OcrLine("网络异常，连接已断开", 0.99)])
    bundle.ocr.register("load", "network_status", [OcrLine("資源加載中 80%", 0.99)])

    recovery = ConnectivityHudRecovery(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-ocr",
    )

    k = recovery.detect_connectivity_issue(bundle.ports.window.capture_frame())
    d = recovery.detect_connectivity_issue(bundle.ports.window.capture_frame())
    l_issue = recovery.detect_connectivity_issue(bundle.ports.window.capture_frame())

    assert k is not None and k[0] == "kickoff"
    assert d is not None and d[0] == "disconnect"
    assert l_issue is not None and l_issue[0] == "loading"


@pytest.mark.asyncio
async def test_connectivity_recovery_handles_kickoff_cooldown_and_manual_resume_bypass() -> None:
    """顶号消费配置冷却后点击安全重连点并回调干净 HUD 达成；手动恢复标记可跳过首轮冷却立即重连。"""
    store = VisionTemplateStore()
    f_kick = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 50, 60), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)
    wall_ms = _ts_ms(2026, 12, 22, 12, 35, 0)

    bundle = build_offline_platform_ports(
        frames=[("kick1", f_kick), ("clean1", f_clean), ("kick2", f_kick), ("clean2", f_clean)],
        template_store=store,
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    bundle.ocr.register("kick1", "network_status", [OcrLine("您的账号在其他设备登录", 0.99)])
    bundle.ocr.register("kick2", "network_status", [OcrLine("您的账号在其他设备登录", 0.99)])

    cooldown_updates: list[dict[str, Any] | None] = []
    clean_passed_count = 0

    def _on_clean() -> None:
        nonlocal clean_passed_count
        clean_passed_count += 1

    recovery = ConnectivityHudRecovery(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-kickoff",
        config=SafetyRuntimeConfig(
            reconnect_jitter_ratio=0.0,
            post_reconnect_settle_s=0.05,
            periodic_reload_interval_s=0.0,
        ),
        on_kickoff_cooldown_change=lambda info: cooldown_updates.append(info),
        on_clean_hud_passed=_on_clean,
    )

    # 1. 常规顶号：等待 30s 冷却后点击安全重连坐标并恢复干净 HUD
    t0 = bundle.clock.monotonic()
    ok1, brk1 = await recovery.resolve_connectivity_and_hud(
        desired_config={"basic": {"reconnectInterval": 30_000}}
    )
    elapsed1 = bundle.clock.monotonic() - t0
    assert ok1 is True and brk1 is None
    assert 29.9 <= elapsed1 <= 30.5
    assert recovery.kickoff_attempts == 0
    assert clean_passed_count == 1
    assert any(item is not None and item.get("attempt") == 1 for item in cooldown_updates)
    assert cooldown_updates[-1] is None
    click_actions = [a for a in bundle.raw_input.actions if a.kind == "click"]
    assert click_actions[-1].label == "connectivity:kickoff_reconnect"
    assert click_actions[-1].x == pytest.approx(RECONNECT_CONFIRM_SAFE_PT[0], abs=2.0)
    assert click_actions[-1].y == pytest.approx(RECONNECT_CONFIRM_SAFE_PT[1], abs=2.0)

    # 2. 手动恢复首轮跳过顶号冷却：几乎零等待立即点击重连
    recovery.on_manual_resume(skip_next_kickoff_cooldown=True)
    t1 = bundle.clock.monotonic()
    ok2, brk2 = await recovery.resolve_connectivity_and_hud(
        desired_config={"basic": {"reconnectInterval": 600_000}}
    )
    elapsed2 = bundle.clock.monotonic() - t1
    assert ok2 is True and brk2 is None
    assert elapsed2 < 1.0
    assert recovery.skip_next_kickoff_cooldown is False
    assert clean_passed_count == 2


@pytest.mark.asyncio
async def test_connectivity_recovery_reloads_unknown_modal_once_but_never_reloads_hard_redline() -> None:
    """非硬红线未知遮挡允许有界自动重载自愈；强制引导/付费硬红线严禁自动重载并直达安全熔断。"""
    store = VisionTemplateStore()
    f_unknown = np.full((REF_WIN_H, REF_WIN_W, 3), (85, 85, 95), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)
    wall_ms = _ts_ms(2026, 12, 22, 13, 40, 0)

    # 场景 A：非硬红线未知遮挡 -> 自动重载一次后恢复干净 HUD
    bundle_ok = build_offline_platform_ports(
        frames=[("u1", f_unknown), ("u2", f_unknown), ("clean", f_clean)],
        template_store=store,
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    recovery_ok = ConnectivityHudRecovery(
        ports=bundle_ok.ports,
        account_id=3,
        epoch="ep-unknown-heal",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.02,
            black_screen_reload_poll_s=0.02,
            black_screen_reload_wait_s=0.2,
            periodic_reload_interval_s=0.0,
        ),
        hud_gate_config=HudGateConfig(debounce_delay_s=0.0, post_click_settle_s=0.0),
    )
    ok, brk = await recovery_ok.resolve_connectivity_and_hud()
    assert ok is True and brk is None
    assert recovery_ok.unknown_modal_reload_attempts == 0
    assert len(bundle_ok.raw_input.actions) >= 2  # 点击右上角胶囊与「重新进入小程序」

    # 场景 B：强制引导硬安全红线 -> 绝不重载、零额外点击、立即触发熔断
    f_npc = np.full((REF_WIN_H, REF_WIN_W, 3), (75, 90, 110), dtype=np.uint8)
    bundle_red = build_offline_platform_ports(
        frames=[("npc", f_npc)],
        template_store=store,
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    bundle_red.ocr.register(
        "npc", "npc_dialogue", [OcrLine("指挥官，点击建造新建筑解锁更多玩法", 0.99)]
    )
    tripped: list[dict[str, Any]] = []

    async def _fake_breaker(**kwargs: Any) -> CircuitBreakerReport:
        tripped.append(dict(kwargs))
        return CircuitBreakerReport(
            fault_code=kwargs["fault_code"],
            reason=kwargs["reason"],
            stage=kwargs["stage"],
            snapshot_path=None,
            tripped_at_ms=bundle_red.clock.now_ms(),
        )

    recovery_red = ConnectivityHudRecovery(
        ports=bundle_red.ports,
        account_id=4,
        epoch="ep-redline",
        config=SafetyRuntimeConfig(max_unknown_modal_reloads=1, periodic_reload_interval_s=0.0),
        hud_gate_config=HudGateConfig(debounce_delay_s=0.0, post_click_settle_s=0.0),
        trigger_breaker=_fake_breaker,
    )
    ok_red, brk_red = await recovery_red.resolve_connectivity_and_hud()
    assert ok_red is False
    assert brk_red is not None
    assert brk_red.fault_code == FaultCode.FORCED_TUTORIAL_GUIDE
    assert bundle_red.raw_input.actions == []
    assert len(tripped) == 1


@pytest.mark.asyncio
async def test_connectivity_recovery_reloads_black_screen_and_try_recover_hud_gate_failure() -> None:
    """黑屏防抖后自动重载恢复；try_recover_hud_gate_failure 遇未知遮挡自动重载并返回恢复标记。"""
    store = VisionTemplateStore()
    f_black = _make_black_screen_frame()
    f_unknown = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 95, 105), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)
    wall_ms = _ts_ms(2026, 12, 22, 14, 40, 0)

    bundle = build_offline_platform_ports(
        frames=[("b1", f_black), ("b2", f_black), ("c1", f_clean), ("c2", f_clean)],
        template_store=store,
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    recovery = ConnectivityHudRecovery(
        ports=bundle.ports,
        account_id=5,
        epoch="ep-black",
        config=SafetyRuntimeConfig(
            black_screen_debounce_s=0.02,
            black_screen_menu_settle_s=0.02,
            black_screen_reload_poll_s=0.02,
            black_screen_reload_wait_s=0.2,
            periodic_reload_interval_s=0.0,
        ),
    )
    ok, brk = await recovery.resolve_connectivity_and_hud()
    assert ok is True and brk is None
    assert recovery.black_screen_reload_attempts == 0

    # try_recover_hud_gate_failure 独立入口自愈
    bundle_exit = build_offline_platform_ports(
        frames=[("u1", f_unknown), ("u2", f_unknown), ("c_after", f_clean), ("c_after2", f_clean)],
        template_store=store,
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    recovery_exit = ConnectivityHudRecovery(
        ports=bundle_exit.ports,
        account_id=6,
        epoch="ep-exit-heal",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.02,
            black_screen_reload_poll_s=0.02,
            black_screen_reload_wait_s=0.2,
            periodic_reload_interval_s=0.0,
        ),
        hud_gate_config=HudGateConfig(debounce_delay_s=0.0, post_click_settle_s=0.0),
    )
    failed = recovery_exit.hud_gate.ensure_clean_hud(
        account_id=6, epoch="ep-exit-heal", stage="exit_gate"
    )
    assert failed.passed is False
    recovered = await recovery_exit.try_recover_hud_gate_failure(failed, stage="exit_gate")
    assert recovered.passed is True
    assert recovered.recovery_kind == "unknown_modal_reload"
