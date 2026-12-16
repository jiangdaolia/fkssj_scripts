"""公共接缝测试（Slice 1）：零 PyObjC 六端口 Protocol、PlatformPorts 与基准画布/9 类硬黑名单标定。"""

from __future__ import annotations

import builtins
import importlib
import sys

import numpy as np
import pytest


MACOS_PRIVATE_MODULES = (
    "objc",
    "Quartz",
    "Vision",
    "ScreenCaptureKit",
    "AppKit",
    "ApplicationServices",
    "Cocoa",
    "CoreMedia",
)


def test_vision_core_imports_without_pyobjc_or_macos_frameworks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """核心视觉与端口模块在完全无 PyObjC 的纯 Python/Linux 环境中必须零依赖导入。"""
    real_import = builtins.__import__

    def guarded_import(name: str, *args, **kwargs):
        root = name.split(".", 1)[0]
        if root in MACOS_PRIVATE_MODULES:
            raise ImportError(f"Blocked macOS framework import in pure core test: {name}")
        return real_import(name, *args, **kwargs)

    for mod_name in list(sys.modules):
        if mod_name == "backend.vision" or mod_name.startswith("backend.vision."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    pkg_mod = importlib.import_module("backend.vision")
    ports_mod = importlib.import_module("backend.vision.ports")
    cal_mod = importlib.import_module("backend.vision.calibration")
    importlib.import_module("backend.vision.templates")
    importlib.import_module("backend.vision.pipeline")
    importlib.import_module("backend.vision.humanized_input")
    importlib.import_module("backend.vision.testing")

    for proto_name in (
        "WindowSession",
        "InputDriver",
        "HumanActivityMonitor",
        "OverlayBar",
        "VisionPipeline",
        "OcrBackend",
        "RuntimeClock",
        "Notifier",
        "PlatformPorts",
    ):
        assert hasattr(ports_mod, proto_name), f"Missing public symbol: {proto_name}"
        assert hasattr(pkg_mod, proto_name), f"Missing package export: {proto_name}"

    assert cal_mod.REF_WIN_W == 894
    assert cal_mod.REF_WIN_H == 1674
    assert cal_mod.REF_TITLE_H == 88
    assert cal_mod.REF_CANVAS_W == 894
    assert cal_mod.REF_CANVAS_H == 1586
    assert cal_mod.REF_SIDEBAR_W == 828


def test_window_geometry_maps_collapsed_and_expanded_sidebar_to_logical_screen_points() -> None:
    """收起侧栏态与展开福利侧栏态窗口均须零偏移映射 894×1674 基准坐标与归一化帧。"""
    from backend.vision.calibration import (
        REF_CANVAS_H,
        REF_CANVAS_W,
        REF_SIDEBAR_W,
        REF_TITLE_H,
        REF_WIN_H,
        REF_WIN_W,
        normalize_to_ref_frame,
    )
    from backend.vision.ports import WindowGeometry

    collapsed = WindowGeometry(
        window_id=101,
        pid=2001,
        owner="WeChat",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=447.0,
        h_pt=837.0,
        w_px=REF_WIN_W,
        h_px=REF_WIN_H,
        sidebar_expanded=False,
    )
    assert collapsed.canvas_roi_px() == (0, REF_TITLE_H, REF_WIN_W, REF_WIN_H)
    assert collapsed.ref_px_to_screen_pt(50, 45) == pytest.approx((125.0, 72.5))
    assert collapsed.ref_px_to_screen_pt(447, 881) == pytest.approx((323.5, 490.5))

    expanded = WindowGeometry(
        window_id=102,
        pid=2001,
        owner="WeChat",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=861.0,
        h_pt=837.0,
        w_px=REF_WIN_W + REF_SIDEBAR_W,
        h_px=REF_WIN_H,
        sidebar_expanded=True,
    )
    assert expanded.canvas_roi_px() == (REF_SIDEBAR_W, REF_TITLE_H, REF_WIN_W + REF_SIDEBAR_W, REF_WIN_H)
    # 展开侧栏时，游戏画布 x=447 对应整窗 x = 828 + 447 = 1275 px => 637.5 pt + 100.0 = 737.5 pt
    assert expanded.ref_px_to_screen_pt(447, 881) == pytest.approx((737.5, 490.5))

    expanded_img = np.zeros((REF_WIN_H, REF_WIN_W + REF_SIDEBAR_W, 3), dtype=np.uint8)
    # 在右侧画布左上角标记特征色块，确认归一化裁取的是右侧 9:16 区域而非左侧福利边栏
    expanded_img[REF_TITLE_H : REF_TITLE_H + 40, REF_SIDEBAR_W : REF_SIDEBAR_W + 40] = (10, 200, 30)
    norm, was_expanded = normalize_to_ref_frame(expanded_img)
    assert was_expanded is True
    assert norm.shape == (REF_WIN_H, REF_WIN_W, 3)
    assert tuple(int(v) for v in norm[REF_TITLE_H + 10, 10]) == (10, 200, 30)
    assert REF_CANVAS_W == 894 and REF_CANVAS_H == 1586


def test_default_calibration_enforces_all_nine_empirical_forbidden_click_zones() -> None:
    """默认标定必须完整覆盖全部 9 类高危付费/特权坐标硬黑名单并准确判定边界内外。"""
    from backend.vision.calibration import (
        DEFAULT_FORBIDDEN_CLICK_ZONES,
        DEFAULT_PANEL_ITEM_SCALES,
        check_forbidden_click,
    )

    expected_zones = {
        "top_diamond_bar": (300, 145, 520, 235),
        "right_shop_and_packs_col": (755, 210, 894, 1465),
        "shortage_modal_buy_diamond": (315, 1215, 585, 1350),
        "factory_slot1_speedup": (130, 910, 225, 985),
        "factory_auto_produce_vip": (240, 1515, 480, 1620),
        "farm_auto_plant_vip": (740, 1190, 885, 1285),
        "resident_active_refresh": (730, 1515, 845, 1615),
        "trial_sweep_diamond_btn": (675, 595, 855, 705),
        "material_selectable_pack_use": (650, 910, 825, 1005),
        "resource_storage_fill_all": (655, 1390, 820, 1462),
    }

    actual_zones = {z.name: (z.x1, z.y1, z.x2, z.y2) for z in DEFAULT_FORBIDDEN_CLICK_ZONES}
    assert actual_zones == expected_zones

    for _name, (x1, y1, x2, y2) in expected_zones.items():
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        hit = check_forbidden_click(cx, cy)
        assert hit is not None
        # 当两个矩形存在局部重叠时（例如右侧商城列与部分按钮），均必须命中合法硬黑名单名
        assert hit in expected_zones
        # 单独校验对应矩形的边界角点必然被拦截
        assert check_forbidden_click(x1, y1) is not None
        assert check_forbidden_click(x2, y2) is not None

    # 安全坐标（如左侧快捷栏装备厂 [65, 895]、居民满意提交绿按钮中心 [442, 1480] 外侧）不得误拦
    assert check_forbidden_click(65, 895) is None
    assert check_forbidden_click(447, 881) is None

    assert DEFAULT_PANEL_ITEM_SCALES == {
        "factory": 1.00,
        "resident": 0.85,
        "cargo": 0.80,
        "guild": 0.85,
    }
