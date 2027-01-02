"""PR #233 双轴代码审查闭环回归测试（安全黑名单零绕过、通用付费词拦截、浮标防穿透与 SCStream 诊断日志）。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.assembly import build_default_fact_store
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.floater.geometry import (
    PatrolClickConfig as _PatrolClickConfig,
)
from backend.engine.modules.island.floater.overlay import (
    handle_non_hud_overlay_after_click as _handle_non_hud_overlay_after_click,
    safe_retreat_to_clean_hud as _safe_retreat_to_clean_hud,
)
from backend.engine.modules.island.floater.patrol import (
    attempt_single_target_click as _attempt_single_target_click,
)
from backend.engine.modules.island.floater import IslandFloaterModule
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.macos.window_session import MacOSWindowSession
from backend.vision.ports import CapturedFrame, FloaterDetection, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame, synthesize_non_hud_frame

_T0_MS = 1_765_605_600_000


def _make_sea_hud(tpl_store: VisionTemplateStore) -> np.ndarray:
    hsv_px = np.uint8([[[106, 130, 186]]])
    bgr_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)[0, 0]
    return synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(int(bgr_px[0]), int(bgr_px[1]), int(bgr_px[2])))


def _make_ctx(
    tmp_path: Path,
    *,
    frames: list[tuple[str, np.ndarray]],
    ocr_resolver: Any = None,
) -> tuple[TaskExecutionContext, Any]:
    store = StateStore(tmp_path / "pr233_closure.db")
    assets = load_static_asset_bundle()
    cfg = {"gather": {"floater": True}}
    acc = store.create_account(
        nickname="PR233审查",
        channel="微信",
        server_name="1服",
        server_no="1",
        account_code="pr233-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    acc_id = int(acc["id"])
    store.begin_account_start(acc_id)
    sink = EngineSink(store)
    mod = IslandFloaterModule()
    reg = ModuleRegistry([mod])
    proj = project_scheduling_config(cfg, module_registry=reg)
    tpl_store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=_T0_MS,
        repeat_last=True,
    )
    if ocr_resolver is not None:
        bundle.ocr._resolver = ocr_resolver
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-pr233", sink=sink)
    ctx = TaskExecutionContext.standalone(
        account_id=acc_id,
        epoch="ep-pr233",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        fact_store=build_default_fact_store(
            day_key="2026-12-20", epoch="ep-pr233", clock_fn=bundle.clock.now_ms
        ),
        ledger=SharedResourceLedger(),
        daily_ledger={},
        runtime_state={},
        clock_fn=bundle.clock.now_ms,
    )
    return ctx, bundle


def test_unknown_panel_retreat_never_blind_clicks_right_shop_column(tmp_path: Path) -> None:
    """高危安全回归：未知非 HUD 帧（无红返回、无 modal_close_x 模板命中）绝不向右侧商城列签发盲点证明。"""
    tpl_store = VisionTemplateStore()
    f_unknown = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(50, 56, 70))
    f_clean = _make_sea_hud(tpl_store)
    ctx, bundle = _make_ctx(tmp_path, frames=[("unknown_0", f_unknown), ("clean_1", f_clean)])

    ok, final = _safe_retreat_to_clean_hud(
        ctx,
        CapturedFrame(frame_bgr=f_unknown, timestamp_s=1.0, frame_id="unknown_0"),
        settle_s=0.0,
    )
    assert ok is True
    assert final.frame_id == "clean_1"
    # 严禁任何点击落入右侧商城/礼包黑名单列 (x >= 755)
    assert all(float(c.x) < 755.0 for c in bundle.raw_input.clicks)


@pytest.mark.parametrize(
    "hazard_text",
    ["50钻石直接领取", "20钻石双倍领取", "¥6 立即领取", "花费100购买"],
)
def test_compound_paid_hazard_buttons_are_blocked_and_never_clicked(
    tmp_path: Path, hazard_text: str
) -> None:
    """安全回归：含通用付费词（钻石/¥/花费/购买）的复合按钮必须拦截并安全退出，严禁点击按钮本体。"""
    tpl_store = VisionTemplateStore()
    f_modal = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(50, 56, 70))
    f_clean = _make_sea_hud(tpl_store)

    def _resolver(_bgr: Any, _fid: Any, roi_name: Any, _roi: Any) -> list[OcrLine]:
        if roi_name == "floater_overlay_body":
            return [OcrLine(hazard_text, 0.99, (250, 420, 480, 480))]
        return []

    ctx, bundle = _make_ctx(
        tmp_path,
        frames=[("modal_0", f_modal), ("clean_1", f_clean)],
        ocr_resolver=_resolver,
    )
    kind, ev, _final = _handle_non_hud_overlay_after_click(
        ctx,
        CapturedFrame(frame_bgr=f_modal, timestamp_s=1.0, frame_id="modal_0"),
        click_pt=(440.0, 700.0),
        settle_s=0.0,
    )
    assert kind == "paid_hazard_aborted"
    assert ev is None
    # 绝不点击按钮坐标 (90+365=455, 260+450=710)
    assert not any("claim" in c.label or "trigger_rewarded_ad" in c.label for c in bundle.raw_input.clicks)


def test_buoy_second_click_blocked_or_missing_after_frame_never_falls_through_to_collected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """状态机回归：检出浮标 `👋 打捞` 圆钮后若圆钮落入付费禁区或无后帧，须立即返回失败，严禁穿透态 1 误报成功。"""
    tpl_store = VisionTemplateStore()
    f_before = _make_sea_hud(tpl_store)
    f_after_buoy_popup = _make_sea_hud(tpl_store)
    # 在落点附近画出明显像素变化（模拟刚弹出 `👋 打捞` 圆钮产生的 patch_mad >= 3.0）
    cv2.circle(f_after_buoy_popup, (440, 1210), 45, (92, 62, 42), -1)

    ctx, bundle = _make_ctx(
        tmp_path,
        frames=[("before_0", f_before), ("after_1", f_after_buoy_popup)],
    )
    # 模拟浮标圆钮中心正好落在 shortage_modal_buy_diamond (440, 1250) 内
    monkeypatch.setattr(
        bundle.ports.vision,
        "detect_buoy_salvage_button",
        lambda *_a, **_kw: (440.0, 1250.0),
    )
    det = FloaterDetection(
        cx=440, cy=1180, bbox=(415, 1155, 465, 1205), area=1500, score=0.9, ripple_ratio=0.1, sat_p90=140.0
    )
    cfg = _PatrolClickConfig(
        sample_owned_fn=lambda _c, _f: {},
        prefer_stream=False,
        stream_timeout_s=0.2,
        click_settle_s=0.0,
    )
    ok, kind, ev, _nf, _owned = _attempt_single_target_click(
        ctx,
        CapturedFrame(frame_bgr=f_before, timestamp_s=1.0, frame_id="before_0"),
        det,
        before_owned={},
        click_cfg=cfg,
    )
    assert ok is False
    assert kind == "buoy_btn_forbidden"
    assert ev is None

    # 场景 2：圆钮在安全区但二段点击后抓帧返回 None -> 同样必须返回失败，绝不穿透态 1
    monkeypatch.setattr(
        bundle.ports.vision,
        "detect_buoy_salvage_button",
        lambda *_a, **_kw: (440.0, 760.0),
    )
    capture_calls = {"n": 0}
    frames_seq = [
        CapturedFrame(frame_bgr=f_after_buoy_popup, timestamp_s=2.0, frame_id="after_1"),
        None,
    ]

    def _fake_capture() -> CapturedFrame:
        idx = capture_calls["n"]
        capture_calls["n"] += 1
        item = frames_seq[idx]
        if item is None:
            raise RuntimeError("no_frame")
        return item

    monkeypatch.setattr(bundle.ports.window, "capture_frame", _fake_capture)
    det2 = FloaterDetection(
        cx=440, cy=690, bbox=(415, 665, 465, 715), area=1500, score=0.9, ripple_ratio=0.1, sat_p90=140.0
    )
    ok2, kind2, ev2, _nf2, _owned2 = _attempt_single_target_click(
        ctx,
        CapturedFrame(frame_bgr=f_before, timestamp_s=1.0, frame_id="before_0"),
        det2,
        before_owned={},
        click_cfg=cfg,
    )
    assert ok2 is False
    assert kind2 == "buoy_no_after_frame"
    assert ev2 is None


def test_macos_window_session_logs_and_exposes_stream_callback_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Spec #229 回归：SCStream 回调异常须写入 warning 日志并通过公开只读属性可观测。"""
    session = MacOSWindowSession(title_keyword="疯狂水世界", frameworks={})
    assert session.last_stream_callback_error is None
    with caplog.at_level(logging.WARNING):
        session._record_stream_callback_error(RuntimeError("decode_stride_err"))
    assert session.last_stream_callback_error == "RuntimeError: decode_stride_err"
    assert any("decode_stride_err" in rec.message for rec in caplog.records)


def test_inworld_scavenger_bubble_retreats_via_open_sea_blank_point(tmp_path: Path) -> None:
    """Issue #242 回归：误触拾荒船等世界内气泡仅遮挡左侧快捷栏时，优先点击纯海水最大空白中心安全消隐。"""
    from backend.vision.calibration import check_forbidden_click
    from backend.vision.floater_vision import find_open_sea_blank_point

    tpl_store = VisionTemplateStore()
    f_clean = _make_sea_hud(tpl_store)
    # 模拟拾荒船气泡遮盖左侧 equip 快捷栏，并在中央偏左画一块建筑障碍物，测试能自动绕开障碍选纯海空白中心
    f_bubble = f_clean.copy()
    cv2.rectangle(f_bubble, (0, 820), (140, 1020), (35, 45, 70), -1)
    cv2.rectangle(f_bubble, (240, 480), (420, 900), (60, 120, 190), -1)

    pt = find_open_sea_blank_point(f_bubble)
    assert pt is not None
    assert 240.0 <= pt[0] <= 640.0 and 480.0 <= pt[1] <= 1150.0
    assert check_forbidden_click(pt[0], pt[1]) is None
    # 绝不能落在建筑障碍物矩形内
    assert not (240.0 <= pt[0] <= 420.0 and 480.0 <= pt[1] <= 900.0)

    # 蒙暗全屏弹窗无纯海水区域 -> 返回 None，继续回退 SAFE_MODAL_DISMISS_PT
    f_dimmed = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(40, 45, 55))
    assert find_open_sea_blank_point(f_dimmed) is None

    # 端到端退回 1：仅缺失 hud_shortcut_equip 时点击纯海空白（非聊天栏 y=1480）并 1 步恢复干净 HUD
    ctx, bundle = _make_ctx(tmp_path, frames=[("clean_1", f_clean)])
    ok, final = _safe_retreat_to_clean_hud(
        ctx,
        CapturedFrame(frame_bgr=f_bubble, timestamp_s=1.0, frame_id="bubble_0"),
        settle_s=0.0,
    )
    assert ok is True
    assert final.frame_id == "clean_1"
    assert len(bundle.raw_input.clicks) == 1
    assert "retreat_sea_blank" in bundle.raw_input.clicks[0].label
    assert 480.0 <= float(bundle.raw_input.clicks[0].y) <= 1150.0

    # 端到端退回 2：首步纯海空白点击未关闭时，次步回退 SAFE_MODAL_DISMISS_PT (447, 1480)
    sub2 = tmp_path / "fallback_step1"
    sub2.mkdir(parents=True, exist_ok=True)
    ctx2, bundle2 = _make_ctx(sub2, frames=[("bubble_again", f_bubble), ("clean_2", f_clean)])
    ok2, final2 = _safe_retreat_to_clean_hud(
        ctx2,
        CapturedFrame(frame_bgr=f_bubble, timestamp_s=1.0, frame_id="bubble_0"),
        settle_s=0.0,
    )
    assert ok2 is True and final2.frame_id == "clean_2"
    assert len(bundle2.raw_input.clicks) == 2
    assert bundle2.raw_input.clicks[0].label == "floater:retreat_sea_blank_0"
    assert bundle2.raw_input.clicks[1].label == "floater:retreat_blank_1"
    assert float(bundle2.raw_input.clicks[1].y) == pytest.approx(1480.0, abs=1.0)

    # 端到端退回 3：蒙暗全屏弹窗首步即走 SAFE_MODAL_DISMISS_PT（绝不误走纯海空白）
    sub3 = tmp_path / "dimmed_modal"
    sub3.mkdir(parents=True, exist_ok=True)
    ctx3, bundle3 = _make_ctx(sub3, frames=[("clean_3", f_clean)])
    ok3, final3 = _safe_retreat_to_clean_hud(
        ctx3,
        CapturedFrame(frame_bgr=f_dimmed, timestamp_s=1.0, frame_id="dimmed_0"),
        settle_s=0.0,
    )
    assert ok3 is True and final3.frame_id == "clean_3"
    assert len(bundle3.raw_input.clicks) == 1
    assert bundle3.raw_input.clicks[0].label == "floater:retreat_blank_0"
    assert float(bundle3.raw_input.clicks[0].x) == pytest.approx(447.0, abs=1.0)
    assert float(bundle3.raw_input.clicks[0].y) == pytest.approx(1480.0, abs=1.0)

    # 边界保护：仅左上 HUD 禁区 (0,0,340,520) 内为海水、其余区域均被建筑占满时必须返回 None
    f_hud_only_sea = f_clean.copy()
    f_hud_only_sea[520:1150, 240:640] = (60, 120, 190)
    f_hud_only_sea[480:520, 340:640] = (60, 120, 190)
    assert find_open_sea_blank_point(f_hud_only_sea) is None
