"""工单 #363 视觉子系统拆解、共享基础设施收口与行为等价契约测试。

覆盖四个正交拆解接缝：
1. macOS 平台层共享框架懒加载器（MacOSFrameworkLoader）、单一带签名鼠标事件投递
   （post_signed_mouse_event）以及 MacOSWindowSession 三正交协作者（几何枚举 / 三级置前 / 采集流）；
2. calibration.py 拆分为几何标定、进程内强上下文证明机构（context_proofs）与实时风险公告板（hazard_board）；
3. hud_gate 拆分为几何探测、分级分类器与状态机循环，消除硬编码 VIP 像素禁区与防抖复检重复分支；
4. rewarded_ad/player.py 按阶段拆分为清晰状态步进器（stepper），彻底清零视觉层全部包内环。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import WindowGeometry

REPO_ROOT = Path(__file__).resolve().parents[1]
VISION_ROOT = REPO_ROOT / "backend" / "vision"
MACOS_ROOT = VISION_ROOT / "macos"


# ---------------------------------------------------------------------------
# Slice 1: macOS 共享框架懒加载器、带签名鼠标事件与 window_session 三协作者
# ---------------------------------------------------------------------------


def test_macos_shared_framework_loader_and_signed_mouse_event_helper() -> None:
    """MacOSFrameworkLoader 统一缓存与首次 Quartz 初始化，post_signed_mouse_event 统一写入脚本签名。"""
    from backend.vision.macos.runtime import (
        SCRIPT_EVENT_USER_DATA_TAG,
        MacOSFrameworkLoader,
        post_signed_mouse_event,
    )

    init_calls: list[str] = []
    posted: list[tuple[int, float, float, int]] = []

    class _FakeQuartz:
        kCGMouseButtonLeft = 0
        kCGEventSourceUserData = 42
        kCGHIDEventTap = 0
        kCGEventLeftMouseDown = 1

        def CGMainDisplayID(self) -> int:
            init_calls.append("main_display")
            return 1

        def CGPointMake(self, x: float, y: float) -> tuple[float, float]:
            return (x, y)

        def CGEventCreateMouseEvent(
            self, _src: object, ev_type: int, pt: tuple[float, float], _btn: int
        ) -> dict[str, object]:
            return {"type": ev_type, "pt": pt, "tag": 0}

        def CGEventSetIntegerValueField(
            self, ev: dict[str, object], field: int, val: int
        ) -> None:
            if field == self.kCGEventSourceUserData:
                ev["tag"] = val

        def CGEventPost(self, _tap: int, ev: dict[str, object]) -> None:
            pt = ev["pt"]
            assert isinstance(pt, tuple)
            posted.append((int(ev["type"]), float(pt[0]), float(pt[1]), int(ev["tag"])))

    fake_q = _FakeQuartz()
    loader = MacOSFrameworkLoader(frameworks={"Quartz": fake_q})

    # 多次 get("Quartz") 仅触发一次 CGMainDisplayID 懒初始化
    assert loader.get("Quartz") is fake_q
    assert loader.get("Quartz") is fake_q
    assert init_calls == ["main_display"]

    post_signed_mouse_event(fake_q, fake_q.kCGEventLeftMouseDown, 123.5, 456.0)
    assert posted == [(1, 123.5, 456.0, SCRIPT_EVENT_USER_DATA_TAG)]


def test_macos_window_session_composes_three_orthogonal_collaborators() -> None:
    """MacOSWindowSession 显式组合几何枚举器、三级置前器与采集流，且 macOS 层无重复框架懒加载与鼠标投递实现。"""
    from backend.vision.macos.window_capture import MacOSScreenCaptureStream
    from backend.vision.macos.window_geometry import MacOSWindowEnumerator
    from backend.vision.macos.window_raiser import MacOSWindowRaiser
    from backend.vision.macos.window_session import MacOSWindowSession

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGMainDisplayID=lambda: 1,
        CGWindowListCopyWindowInfo=lambda *_args: [],
    )
    session = MacOSWindowSession(frameworks={"Quartz": fake_quartz})
    assert isinstance(session.enumerator, MacOSWindowEnumerator)
    assert isinstance(session.raiser, MacOSWindowRaiser)
    assert isinstance(session.capture_stream, MacOSScreenCaptureStream)

    # 验证三个协作者共享同一底层框架懒加载器实例
    assert session.enumerator._frameworks is session._frameworks
    assert session.raiser._frameworks is session._frameworks
    assert session.capture_stream._frameworks is session._frameworks

    # AST 核验：macOS 适配模块中不再出现重复的 _fw/_quartz 懒加载方法或重复 CGEventCreateMouseEvent 手写投递
    for fname in ("input_driver.py", "ocr.py", "activity_monitor.py", "window_session.py"):
        tree = ast.parse((MACOS_ROOT / fname).read_text(encoding="utf-8"), filename=fname)
        loaded_call_names = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_fw"
        ]
        assert loaded_call_names == [], f"{fname} 不应重复定义私有 _fw 懒加载器，应复用 MacOSFrameworkLoader"

    mouse_create_files: list[str] = []
    for py_path in sorted(MACOS_ROOT.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        if "CGEventCreateMouseEvent" in src:
            mouse_create_files.append(py_path.name)
    assert mouse_create_files == ["runtime.py"], (
        f"带签名鼠标事件投递应仅收口于 runtime.py，发现多处实现：{mouse_create_files}"
    )


def test_macos_window_session_collaborators_preserve_geometry_and_frame_contract() -> None:
    """拆分后的枚举器、置前器与采集流协同工作，保持 locate_window 与 push_stream_frame_bgr 行为等价。"""
    import numpy as np

    from backend.vision.macos.window_session import MacOSWindowSession

    cg_list = [
        {
            "kCGWindowLayer": 0,
            "kCGWindowOwnerPID": 7788,
            "kCGWindowOwnerName": "WeChat",
            "kCGWindowName": "疯狂水世界",
            "kCGWindowNumber": 9001,
            "kCGWindowBounds": {"X": 100.0, "Y": 80.0, "Width": 447.0, "Height": 837.0},
        }
    ]
    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGMainDisplayID=lambda: 1,
        CGWindowListCopyWindowInfo=lambda *_args: cg_list,
    )
    session = MacOSWindowSession(frameworks={"Quartz": fake_quartz})
    geom = session.locate_window()
    assert isinstance(geom, WindowGeometry)
    assert geom.window_id == 9001
    assert session.last_geometry is geom

    raw = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    frame = session.push_stream_frame_bgr(raw, timestamp_s=12.5)
    assert frame.frame_bgr.shape == (REF_WIN_H, REF_WIN_W, 3)
    assert frame.geometry is not None
    assert frame.geometry.w_px == REF_WIN_W
    assert frame.geometry.h_px == REF_WIN_H


# ---------------------------------------------------------------------------
# Slice 2: calibration.py 拆分为几何标定、强上下文证明机构与实时风险公告板
# ---------------------------------------------------------------------------


def test_calibration_splits_context_proofs_authority_and_hazard_board() -> None:
    """强上下文证明机构与实时风险公告板各自独立成深模块，calibration 保持兼容透出且零循环。"""
    from backend.vision import calibration, context_proofs, hazard_board

    assert calibration.StrongContextProof is context_proofs.StrongContextProof
    assert calibration.VerifiedAnchorProof is context_proofs.VerifiedAnchorProof
    assert calibration.StrongContextRule is context_proofs.StrongContextRule
    assert calibration.ContextProofRejectedError is context_proofs.ContextProofRejectedError
    assert calibration.redeem_strong_context_proof is context_proofs.redeem_strong_context_proof
    assert calibration.forbidden_zone_layer is context_proofs.forbidden_zone_layer
    assert calibration.LiveLayerAHazard is hazard_board.LiveLayerAHazard
    assert calibration.LayerAHazardBoard is hazard_board.LayerAHazardBoard

    assert context_proofs.StrongContextProof.__module__ == "backend.vision.context_proofs"
    assert context_proofs.VerifiedAnchorProof.__module__ == "backend.vision.context_proofs"
    assert hazard_board.LayerAHazardBoard.__module__ == "backend.vision.hazard_board"
    assert calibration.VisionCalibration.__module__ == "backend.vision.calibration"

    # 验证单次消费签发与核销语义完整保留（导入 homeland_safety 触发声明式规则注册）
    import backend.vision.homeland_safety  # noqa: F401

    proof = context_proofs._issue_strong_context_proof(
        context_kind="homeland_workshop",
        frame_id="f_363_1",
        x=400.0,
        y=800.0,
        anchor_scores={"warehouse": 0.99},
        exempted_zones=frozenset({"right_shop_and_packs_col"}),
    )
    assert context_proofs.is_authentic_strong_context_proof(proof)
    assert context_proofs.redeem_strong_context_proof(proof) is proof

    # 实时风险公告板发布与命中检测独立运行
    board = hazard_board.LayerAHazardBoard()
    board.publish(
        "f_363_1",
        [hazard_board.LiveLayerAHazard("homeland_top_diamond_bar", 385, 95, 540, 175, "f_363_1")],
    )
    hit = board.check(420.0, 130.0)
    assert hit is not None and hit.kind == "homeland_top_diamond_bar"
    assert board.check(100.0, 500.0) is None


# ---------------------------------------------------------------------------
# Slice 3: hud_gate 子包拆解、动态禁区避让与消除防抖复检重复分支
# ---------------------------------------------------------------------------


def test_hud_gate_subpackage_dynamic_vip_avoidance_and_single_assessment_seam() -> None:
    """hud_gate 拆分为 probes/classifier/gate 子包，VIP 避让读取标定真源且无防抖重复分支。"""
    from backend.vision import hud_gate, ports, primitives
    from backend.vision.calibration import (
        DEFAULT_FORBIDDEN_CLICK_ZONES,
        ForbiddenClickZone,
        VisionCalibration,
    )
    from backend.vision.hud_gate.classifier import HudOcclusionClassifier
    from backend.vision.hud_gate.probes import clamp_cross_day_checkbox_outside_vip_zone

    assert (VISION_ROOT / "hud_gate").is_dir()
    assert not (VISION_ROOT / "hud_gate.py").exists()
    assert hud_gate.FaultCode is ports.FaultCode
    assert ports.FaultCode.__module__ == "backend.vision.ports"
    assert hud_gate.CONGRATS_SAFE_BLANK_PT == primitives.CONGRATS_SAFE_BLANK_PT

    # 1. 验证 VIP 避让动态读取标定禁区，而非写死 (232..488, 1507..1628)
    shifted_zones = tuple(
        ForbiddenClickZone("factory_auto_produce_vip", 500, 1400, 620, 1500, "shifted vip")
        if z.name == "factory_auto_produce_vip"
        else z
        for z in DEFAULT_FORBIDDEN_CLICK_ZONES
    )
    shifted_cal = VisionCalibration(forbidden_zones=shifted_zones)
    # 在自定义标定下，旧坐标 (350, 1560) 不在 shifted VIP 区内，应保持原值不被硬编码拦截
    assert clamp_cross_day_checkbox_outside_vip_zone(350.0, 1560.0, calibration=shifted_cal) == (
        350.0,
        1560.0,
    )
    # 命中 shifted VIP 区（含 8px 边距）则推出该禁区下沿外
    out_x, out_y = clamp_cross_day_checkbox_outside_vip_zone(550.0, 1450.0, calibration=shifted_cal)
    assert out_x == 550.0
    assert out_y > 1508.0

    # 2. 验证分类器独立成类且 gate.py 中无防抖复检重复分支（check_clean_hud 与 detect_forced_tutorial 均收口至单一帧评估方法）
    assert HudOcclusionClassifier.__module__ == "backend.vision.hud_gate.classifier"
    gate_tree = ast.parse(
        (VISION_ROOT / "hud_gate" / "gate.py").read_text(encoding="utf-8"),
        filename="backend/vision/hud_gate/gate.py",
    )
    check_clean_calls = [
        node.lineno
        for node in ast.walk(gate_tree)
        if isinstance(node, ast.Attribute) and node.attr == "check_clean_hud"
    ]
    detect_tutorial_calls = [
        node.lineno
        for fn in ast.walk(gate_tree)
        if isinstance(fn, ast.FunctionDef) and fn.name != "detect_forced_tutorial"
        for node in ast.walk(fn)
        if isinstance(node, ast.Attribute) and node.attr == "detect_forced_tutorial"
    ]
    assert len(check_clean_calls) == 1, (
        f"gate.py 中 check_clean_hud 应仅在统一帧评估入口调用 1 次：{check_clean_calls}"
    )
    assert len(detect_tutorial_calls) == 1, (
        f"gate.py 中 detect_forced_tutorial 应仅在统一帧评估入口调用 1 次：{detect_tutorial_calls}"
    )


# ---------------------------------------------------------------------------
# Slice 4: rewarded_ad 状态步进器拆解与全视觉层零包内环
# ---------------------------------------------------------------------------


def test_rewarded_ad_player_uses_stage_stepper_and_vision_has_zero_cycles() -> None:
    """激励广告播放器拆解为清晰状态步进器，且全视觉层 backend/vision/ 彻底零 SCC / 零环。"""
    import inspect

    from backend.vision.rewarded_ad.player import RewardedAdPlayerService
    from backend.vision.rewarded_ad.stepper import RewardedAdWatchStepper, WatchSessionState
    from tests.helpers.ast_architecture import (
        find_module_import_cycles,
        find_module_import_sccs,
        load_package_sources,
    )

    assert RewardedAdWatchStepper.__module__ == "backend.vision.rewarded_ad.stepper"
    assert WatchSessionState.__module__ == "backend.vision.rewarded_ad.stepper"

    watch_src_lines = inspect.getsource(RewardedAdPlayerService.watch_rewarded_ad).splitlines()
    assert len(watch_src_lines) <= 100, (
        f"watch_rewarded_ad 应委托给状态步进器控制在 100 行以内，当前 {len(watch_src_lines)} 行"
    )

    vision_sources = load_package_sources(VISION_ROOT)
    sccs = find_module_import_sccs(vision_sources, ignore_self_edges=True)
    cycles = find_module_import_cycles(vision_sources, ignore_self_edges=True)
    assert sccs == [] and cycles == [], (
        f"backend/vision/ 仍存在包内循环依赖：\nSCCs={sccs}\nCycles={cycles}"
    )



