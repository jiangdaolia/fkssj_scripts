"""公共接缝测试（Slice 2）：双层数据驱动视觉模板与标定加载器（只读种子 + 本机热覆盖）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml


def test_builtin_seed_template_store_loads_all_three_subdomains_and_validates_calibration() -> None:
    """内置只读种子目录必须完整加载 ui_anchors、items、calibration 三类子域并通过合法性校验。"""
    from backend.vision.templates import VisionTemplateStore

    store = VisionTemplateStore()

    # 1. Calibration: 9 类付费硬黑名单 + 跨面板缩放索引 + 外海多边形与 HUD 禁区 (y>=695)
    cal = store.calibration
    assert len(cal.forbidden_zones) == 10
    assert cal.get_panel_scale("factory") == pytest.approx(1.00)
    assert cal.get_panel_scale("resident") == pytest.approx(0.85)
    assert cal.get_panel_scale("cargo") == pytest.approx(0.80)
    assert cal.get_panel_scale("guild") == pytest.approx(0.85)
    assert any(r.y1 == 695 and r.x1 == 0 for r in cal.hud_exclusion_rects)

    raw_mask, safe_mask = cal.build_sea_mask("open_sea")
    assert raw_mask.shape == (1674, 894)
    assert safe_mask.shape == (1674, 894)
    # 禁区像素绝不可出现在安全带内
    assert int(safe_mask[750, 50]) == 0  # 左侧快捷栏 y>=695
    assert int(safe_mask[600, 820]) == 0  # 右侧商城列 x>=755
    assert int(safe_mask[1000, 500]) == 255  # 外海中心安全区

    # 2. UI Anchors: 干净 HUD 四锚点 + 红返回 + 弹窗关闭按钮
    clean_hud_names = store.clean_hud_anchor_names
    assert len(clean_hud_names) == 4
    for anchor_name in (*clean_hud_names, "red_back_btn", "hud_return_to_base", "shortage_modal_close_x"):
        anchor = store.get_ui_anchor(anchor_name)
        assert anchor.source == "seed"
        assert anchor.image_bgr.ndim == 3
        assert anchor.image_bgr.shape[0] > 0 and anchor.image_bgr.shape[1] > 0
        assert 0.0 < anchor.threshold <= 1.0

    # 3. Items: 官方中文物品中心核模板
    for item_name in ("衣服", "酒精", "海藻酒"):
        item = store.get_item_template(item_name)
        assert item.source == "seed"
        assert item.image_bgr.ndim == 3
        assert item.image_bgr.shape[0] >= 40 and item.image_bgr.shape[1] >= 40

    # 4. Calibration bubbles: 建筑/资源收集器气泡模板
    bubble = store.get_bubble_template("building_bubble")
    assert bubble.source == "seed"
    assert bubble.image_bgr.ndim == 3


def test_dual_layer_override_replaces_same_name_entries_and_falls_back_to_seed(
    tmp_path: Path,
) -> None:
    """本机热覆盖目录同名项必须覆盖内置种子，未覆盖项自动回退至种子，并支持零改代码增量新物品。"""
    from backend.vision.templates import VisionTemplateStore

    override_dir = tmp_path / "vision-overrides"
    (override_dir / "items").mkdir(parents=True)
    (override_dir / "ui_anchors").mkdir(parents=True)
    (override_dir / "calibration").mkdir(parents=True)

    # 同名覆盖已有物品 '衣服.png'（纯紫红特征色块用于区分种子图）
    override_clothes = np.full((64, 64, 3), (222, 11, 211), dtype=np.uint8)
    assert cv2.imwrite(str(override_dir / "items" / "衣服.png"), override_clothes)

    # 零改代码新增解锁配方物品 '珍珠手环.png'（不写 manifest 也应自动加载）
    new_item = np.full((64, 64, 3), (15, 190, 240), dtype=np.uint8)
    assert cv2.imwrite(str(override_dir / "items" / "珍珠手环.png"), new_item)

    # 同名覆盖 UI 锚点清单中的阈值（仅覆写单个锚点阈值，其余锚点保留种子配置）
    (override_dir / "ui_anchors" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "anchors": {
                    "hud_shortcut_equip": {
                        "threshold": 0.91,
                    }
                }
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    store = VisionTemplateStore(override_dir=override_dir)

    # 同名物品命中覆盖层
    clothes = store.get_item_template("衣服")
    assert clothes.source == "override"
    assert tuple(int(v) for v in clothes.image_bgr[10, 10]) == (222, 11, 211)

    # 未覆盖物品自动回退至种子层
    alcohol = store.get_item_template("酒精")
    assert alcohol.source == "seed"

    # 新增物品直接可用
    bracelet = store.get_item_template("珍珠手环")
    assert bracelet.source == "override"
    assert tuple(int(v) for v in bracelet.image_bgr[10, 10]) == (15, 190, 240)

    # UI 锚点元数据热覆盖生效，图片仍自动回退至种子 PNG
    equip_anchor = store.get_ui_anchor("hud_shortcut_equip")
    assert equip_anchor.threshold == pytest.approx(0.91)
    assert equip_anchor.source == "seed"  # 图片仍来自种子

    # 其他未覆盖锚点完全不受影响
    world_anchor = store.get_ui_anchor("hud_bottom_world")
    assert world_anchor.source == "seed"


def test_template_store_rejects_invalid_calibration_or_missing_forbidden_zones(
    tmp_path: Path,
) -> None:
    """标定缺失 9 类硬黑名单之一、非法缩放系数或越界 ROI 必须在加载期立即抛出 ValueError。"""
    from backend.vision.templates import VisionTemplateStore

    # Case 1: 覆盖层删除了一个必选硬黑名单区域
    bad_cal_override = tmp_path / "bad_cal"
    (bad_cal_override / "calibration").mkdir(parents=True)
    (bad_cal_override / "calibration" / "calibration.yaml").write_text(
        yaml.safe_dump(
            {
                "forbidden_click_zones": [
                    {"name": "top_diamond_bar", "x1": 300, "y1": 145, "x2": 520, "y2": 235}
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden click zones"):
        VisionTemplateStore(override_dir=bad_cal_override)

    # Case 2: 非法跨面板缩放系数
    bad_scale_override = tmp_path / "bad_scale"
    (bad_scale_override / "calibration").mkdir(parents=True)
    (bad_scale_override / "calibration" / "calibration.yaml").write_text(
        yaml.safe_dump(
            {
                "panel_item_scales": {
                    "factory": 1.0,
                    "resident": -0.5,
                    "cargo": 0.8,
                    "guild": 0.85,
                }
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid item scale"):
        VisionTemplateStore(override_dir=bad_scale_override)

    # Case 3: UI 锚点 ROI 越界或阈值非法
    bad_anchor_override = tmp_path / "bad_anchor"
    (bad_anchor_override / "ui_anchors").mkdir(parents=True)
    (bad_anchor_override / "ui_anchors" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "anchors": {
                    "hud_shortcut_equip": {
                        "roi": [0, 0, 9999, 100],
                    }
                }
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid rect x bounds"):
        VisionTemplateStore(override_dir=bad_anchor_override)
