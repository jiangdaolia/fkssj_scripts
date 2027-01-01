"""公共接缝测试（Slice 3）：真实 OpenCV 混合视觉识别管线（UI 锚点、跨面板中心核匹配、OCR、外海漂浮物）。"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _make_clean_base_frame(store) -> np.ndarray:
    """用内置种子锚点合成一张 894×1674 基准干净基地 HUD 画面。"""
    frame = np.full((1674, 894, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x1 = cx - tw // 2
        y1 = cy - th // 2
        frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr
    return frame


def _make_sea_frame_bgr() -> np.ndarray:
    """生成基准 894×1674 纯海面帧（对应实测海水 HSV: H=106, S=150, V=198）。"""
    hsv = np.zeros((1674, 894, 3), dtype=np.uint8)
    hsv[:, :, 0] = 106
    hsv[:, :, 1] = 150
    hsv[:, :, 2] = 198
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _draw_white_wave(frame: np.ndarray, cx: int, cy: int) -> None:
    """绘制纯白无黑描边浪花干扰（必须 0 误报）。"""
    cv2.ellipse(frame, (cx, cy), (26, 9), 0, 0, 360, (250, 248, 245), -1)
    cv2.ellipse(frame, (cx + 12, cy + 8), (18, 6), 10, 0, 360, (242, 244, 248), -1)


def _draw_underwater_shadow(frame: np.ndarray, cx: int, cy: int) -> None:
    """绘制水下冷蓝沉车暗影干扰（V>=135，无卡通黑描边，必须 0 误报）。"""
    shadow_hsv = np.uint8([[[107, 140, 165]]])
    shadow_bgr = tuple(int(c) for c in cv2.cvtColor(shadow_hsv, cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(frame, (cx - 32, cy - 22), (cx + 32, cy + 22), shadow_bgr, -1)


def _draw_cartoon_floater(frame: np.ndarray, cx: int, cy: int, color_bgr: tuple[int, int, int]) -> None:
    """绘制带卡通深色描边、异色本体与底部浅白波纹环的真实漂浮物。"""
    # 底部浅白波纹环
    cv2.ellipse(frame, (cx, cy + 16), (28, 10), 0, 0, 360, (245, 245, 245), 3)
    # 卡通主体
    cv2.circle(frame, (cx, cy), 18, color_bgr, -1)
    # 卡通黑描边（V < 105）
    cv2.circle(frame, (cx, cy), 18, (18, 18, 22), 3)


def test_opencv_pipeline_matches_clean_hud_anchors_and_rejects_red_back_button() -> None:
    """干净 HUD 四锚点全部命中且无红返回按钮方通过门禁；出现红返回或缺失锚点必须判 False。"""
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.templates import VisionTemplateStore

    store = VisionTemplateStore()
    pipeline = OpenCVVisionPipeline(template_store=store)

    clean_frame = _make_clean_base_frame(store)
    res = pipeline.check_clean_hud(clean_frame)
    assert res.is_clean_hud is True
    assert res.has_red_back_button is False
    assert set(res.matched_anchors) == set(store.clean_hud_anchor_names)
    assert res.missing_anchors == ()
    for name in store.clean_hud_anchor_names:
        assert res.anchor_scores[name] >= 0.95

    # 在左下角叠加红返回按钮 -> 绝不可误判为干净基地 HUD
    subpanel_frame = clean_frame.copy()
    red_btn = store.get_ui_anchor("red_back_btn")
    rh, rw = red_btn.image_bgr.shape[:2]
    rcx, rcy = red_btn.roi.center
    subpanel_frame[rcy - rh // 2 : rcy - rh // 2 + rh, rcx - rw // 2 : rcx - rw // 2 + rw] = (
        red_btn.image_bgr
    )
    res_sub = pipeline.check_clean_hud(subpanel_frame)
    assert res_sub.has_red_back_button is True
    assert res_sub.is_clean_hud is False

    # 遮挡一个干净 HUD 锚点（模拟弹窗覆盖左侧快捷栏） -> 门禁必须不通过
    occluded_frame = clean_frame.copy()
    equip_roi = store.get_ui_anchor("hud_shortcut_equip").roi
    occluded_frame[equip_roi.y1 : equip_roi.y2, equip_roi.x1 : equip_roi.x2] = (30, 30, 30)
    res_occ = pipeline.check_clean_hud(occluded_frame)
    assert res_occ.is_clean_hud is False
    assert "hud_shortcut_equip" in res_occ.missing_anchors


def test_opencv_pipeline_identifies_cross_panel_scaled_items_with_core_mask() -> None:
    """内缩中心核掩码匹配必须在 0.85x（居民/募兵）与 0.80x（贸易货轮）跨面板缩放及变色外框下准确识别物品。"""
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.templates import VisionTemplateStore

    store = VisionTemplateStore()
    pipeline = OpenCVVisionPipeline(template_store=store)

    frame = np.full((1674, 894, 3), (60, 50, 40), dtype=np.uint8)

    def paste_scaled_item_with_different_border(
        item_name: str,
        scale: float,
        center: tuple[int, int],
        border_bgr: tuple[int, int, int],
    ) -> None:
        tmpl = store.get_item_template(item_name).image_bgr
        th, tw = tmpl.shape[:2]
        rw, rh = int(round(tw * scale)), int(round(th * scale))
        resized = cv2.resize(tmpl, (rw, rh), interpolation=cv2.INTER_AREA)
        # 故意把外圈 12% 涂成完全不同的面板底色（模拟居民/货轮不同槽位框色与角标）
        pad = max(4, int(min(rw, rh) * 0.12))
        resized[:pad, :] = border_bgr
        resized[-pad:, :] = border_bgr
        resized[:, :pad] = border_bgr
        resized[:, -pad:] = border_bgr
        cx, cy = center
        x1, y1 = cx - rw // 2, cy - rh // 2
        frame[y1 : y1 + rh, x1 : x1 + rw] = resized

    # 模拟居民/募兵面板（0.85x）槽位放置 '衣服'
    paste_scaled_item_with_different_border("衣服", 0.85, (330, 1020), (20, 180, 230))
    # 模拟贸易港口货箱（0.80x）槽位放置 '酒精'
    paste_scaled_item_with_different_border("酒精", 0.80, (530, 620), (210, 80, 190))

    match_resident = pipeline.identify_item_in_roi(
        frame,
        roi=(250, 940, 410, 1100),
        panel="resident",
    )
    assert match_resident is not None
    assert match_resident.matched is True
    assert match_resident.item_name == "衣服"
    assert match_resident.similarity >= 0.85
    assert math.hypot(match_resident.center[0] - 330, match_resident.center[1] - 1020) <= 3.0

    match_cargo = pipeline.identify_item_in_roi(
        frame,
        roi=(450, 540, 610, 700),
        panel="cargo",
    )
    assert match_cargo is not None
    assert match_cargo.matched is True
    assert match_cargo.item_name == "酒精"
    assert match_cargo.similarity >= 0.85
    assert math.hypot(match_cargo.center[0] - 530, match_cargo.center[1] - 620) <= 3.0


def test_opencv_pipeline_matches_multiscale_building_bubble_and_pluggable_ocr() -> None:
    """多尺度气泡匹配应准确追踪轻微镜头缩放（0.93x/1.07x），可插拔 OCR 后端应准确触发所需产品不足熔断。"""
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore

    class StubOcr:
        def recognize(self, roi_bgr, *, frame_id=None, roi_name=None, roi_bbox=None):
            if frame_id == "shortage_frame" and roi_name == "shortage_modal_title":
                return [OcrLine(text="所需产品不足", confidence=0.99, bbox=(10, 10, 200, 50))]
            return [OcrLine(text="材料厂 4级", confidence=0.98, bbox=(10, 10, 150, 40))]

    store = VisionTemplateStore()
    pipeline = OpenCVVisionPipeline(template_store=store, ocr_backend=StubOcr())

    # 1. 多尺度气泡匹配
    bub = store.get_bubble_template("building_bubble").image_bgr
    bh, bw = bub.shape[:2]
    scaled_w, scaled_h = int(round(bw * 1.06)), int(round(bh * 1.06))
    scaled_bub = cv2.resize(bub, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    scene = np.full((1674, 894, 3), (120, 150, 110), dtype=np.uint8)
    cx, cy = 495, 855
    x1, y1 = cx - scaled_w // 2, cy - scaled_h // 2
    scene[y1 : y1 + scaled_h, x1 : x1 + scaled_w] = scaled_bub

    bub_match = pipeline.match_bubble(scene, "building_bubble", roi=(350, 720, 650, 1000))
    assert bub_match.matched is True
    assert bub_match.score >= 0.85
    assert math.hypot(bub_match.center[0] - cx, bub_match.center[1] - cy) <= 4.0

    # 2. 可插拔 OCR 熔断检测
    triggered, text = pipeline.detect_shortage_modal(scene, frame_id="shortage_frame")
    assert triggered is True
    assert "所需产品不足" in text

    triggered_ok, _ = pipeline.detect_shortage_modal(scene, frame_id="normal_frame")
    assert triggered_ok is False


def test_floater_detector_zero_false_positives_on_waves_and_deduplicates_with_cooldown() -> None:
    """外海漂浮物检测器在纯白浪花、水下暗影与禁区干扰帧上必须 0 误报，并正确检出安全带内漂浮物与时空去重。"""
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.templates import VisionTemplateStore

    class ManualClock:
        def __init__(self) -> None:
            self.t = 100.0

        def monotonic(self) -> float:
            return self.t

        def now_ms(self) -> int:
            return int(self.t * 1000)

        def sleep_interruptible(self, duration_s: float, *, interrupt_check=None, slice_s: float = 0.05) -> float:
            self.t += duration_s
            return duration_s

    clock = ManualClock()
    store = VisionTemplateStore()
    pipeline = OpenCVVisionPipeline(template_store=store, clock=clock)

    # 帧 1：多处纯白浪花 + 水下沉车冷蓝暗影 + 位于右侧高危商城列/安全带外的漂浮物 -> 必须 0 检出
    noise_frame = _make_sea_frame_bgr()
    for wx, wy in ((420, 960), (540, 1020), (620, 900), (480, 1110)):
        _draw_white_wave(noise_frame, wx, wy)
    _draw_underwater_shadow(noise_frame, 500, 980)
    # 故意在右侧高危商城列 (x=810) 与安全多边形外 (x=100, y=900) 放卡通物体 -> 严禁检出
    _draw_cartoon_floater(noise_frame, 810, 950, (40, 120, 235))
    _draw_cartoon_floater(noise_frame, 100, 900, (40, 210, 90))
    assert pipeline.detect_floaters(noise_frame, anchor="open_sea") == []

    # 帧 2：安全带内放置 2 个真实漂浮物 + 纯白浪花干扰 -> 精准检出 2 个，且均在安全带内、不命中黑名单
    floater_frame = noise_frame.copy()
    _draw_cartoon_floater(floater_frame, 460, 1010, (35, 130, 240))
    _draw_cartoon_floater(floater_frame, 610, 940, (60, 200, 95))

    detections = pipeline.detect_floaters(floater_frame, anchor="open_sea")
    assert len(detections) == 2
    centers = [(d.cx, d.cy) for d in detections]
    assert any(math.hypot(cx - 460, cy - 1010) <= 12.0 for cx, cy in centers)
    assert any(math.hypot(cx - 610, cy - 940) <= 12.0 for cx, cy in centers)
    for det in detections:
        assert store.calibration.check_forbidden_click(det.cx, det.cy) is None

    # 时空冷却与漂移补偿：点击 (460, 1010) 后 1.0s，漂移至 (470, 1010) 的目标必须被去重过滤
    pipeline.record_floater_clicked(460, 1010, vx=10.0, vy=0.0)
    clock.t += 1.0
    drifted_frame = _make_sea_frame_bgr()
    _draw_cartoon_floater(drifted_frame, 470, 1010, (35, 130, 240))
    _draw_cartoon_floater(drifted_frame, 610, 940, (60, 200, 95))
    after_click = pipeline.detect_floaters(drifted_frame, anchor="open_sea")
    assert len(after_click) == 1
    assert math.hypot(after_click[0].cx - 610, after_click[0].cy - 940) <= 12.0

    # 超过冷却 TTL (3.0s) 后，原位置漂浮物恢复可检出
    clock.t += 3.5
    after_ttl = pipeline.detect_floaters(drifted_frame, anchor="open_sea")
    assert len(after_ttl) == 2


def test_clean_hud_anchor_survives_top_right_status_badge_and_rejects_popup() -> None:
    """干净 HUD 锚点右上角叠上绿对勾/红感叹号角标时仍稳定命中，弹窗遮挡依然拒放行。"""
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.templates import VisionTemplateStore

    store = VisionTemplateStore()
    pipeline = OpenCVVisionPipeline(template_store=store)
    anchor = store.get_ui_anchor("hud_shortcut_equip")
    th, tw = anchor.image_bgr.shape[:2]

    frame = np.full((1674, 894, 3), 24, dtype=np.uint8)
    x0 = anchor.roi.x1 + 12
    y0 = anchor.roi.y1 + 12
    frame[y0 : y0 + th, x0 : x0 + tw] = anchor.image_bgr

    # 叠上模拟游戏装备完工的亮绿色右上角对勾角标（压低无遮罩模板匹配分）
    bx1 = x0 + int(tw * 0.58)
    by2 = y0 + int(th * 0.42)
    cv2.rectangle(frame, (bx1, y0), (x0 + tw - 1, by2), (40, 235, 60), thickness=-1)
    cv2.line(frame, (bx1 + 6, y0 + 18), (bx1 + 15, y0 + 27), (255, 255, 255), 3)
    cv2.line(frame, (bx1 + 15, y0 + 27), (x0 + tw - 5, y0 + 10), (255, 255, 255), 3)

    matched = pipeline.match_ui_anchor(frame, "hud_shortcut_equip")
    assert matched.matched is True
    assert matched.score >= anchor.threshold

    # 模拟整块被首充推广弹窗遮挡：绝不误放行
    blocked = np.full((1674, 894, 3), 220, dtype=np.uint8)
    cv2.rectangle(blocked, (x0, y0), (x0 + tw, y0 + th), (40, 90, 210), thickness=-1)
    cv2.putText(blocked, "VIP", (x0 + 10, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    blocked_res = pipeline.match_ui_anchor(blocked, "hud_shortcut_equip")
    assert blocked_res.matched is False
    assert blocked_res.score < anchor.threshold


def test_fast_badge_masked_ccoeff_matches_opencv_reference_and_uniform_roi(tmp_path) -> None:
    """快速 FFT+积分图角标遮罩匹配与 OpenCV 原生 mask 匹配数值等价，且配方缓存随文件变更立即失效。"""
    from backend.engine.recipe_dag import load_and_validate_recipe_catalog
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.templates import VisionTemplateStore

    store = VisionTemplateStore()
    pipeline = OpenCVVisionPipeline(template_store=store)
    rng = np.random.default_rng(2026)

    for anchor_name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(anchor_name)
        th, tw = anchor.image_bgr.shape[:2]
        roi = anchor.roi
        roi_h = roi.y2 - roi.y1
        roi_w = roi.x2 - roi.x1
        badge_mask = np.full((th, tw), 255, dtype=np.uint8)
        badge_mask[0 : int(th * 0.42), int(tw * 0.58) :] = 0

        # 场景 1：噪声背景 + 嵌模板 + 右上角角标遮挡
        roi_img = rng.integers(0, 256, size=(roi_h, roi_w, 3), dtype=np.uint8)
        oy, ox = min(10, roi_h - th), min(12, roi_w - tw)
        roi_img[oy : oy + th, ox : ox + tw] = anchor.image_bgr
        roi_img[oy : oy + int(th * 0.42), ox + int(tw * 0.58) : ox + tw] = rng.integers(
            0, 256, size=(int(th * 0.42), tw - int(tw * 0.58), 3), dtype=np.uint8
        )
        ref = cv2.matchTemplate(
            roi_img, anchor.image_bgr, cv2.TM_CCOEFF_NORMED, mask=badge_mask
        )
        ref = np.clip(np.nan_to_num(ref, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        _, ref_val, _, ref_loc = cv2.minMaxLoc(ref)

        fast_val, fast_loc = pipeline._match_badge_masked_ccoeff(roi_img, anchor.image_bgr)
        assert abs(fast_val - float(ref_val)) < 1e-5
        assert fast_loc == (int(ref_loc[0]), int(ref_loc[1]))

        # 场景 2：纯色无方差帧（快速短路路径）
        uniform_frame = np.full((1674, 894, 3), (18, 32, 46), dtype=np.uint8)
        u_res = pipeline.match_ui_anchor(uniform_frame, anchor_name)
        assert u_res.matched is False
        assert u_res.score == 0.0

    # 配方缓存元信息失效校验
    recipe_file = tmp_path / "recipes.yaml"
    recipe_file.write_text(
        "schemaVersion: 1\nitems:\n  木材:\n    category: gatherable\n    gatherMethod: 拾荒\n",
        encoding="utf-8",
    )
    cat1 = load_and_validate_recipe_catalog(recipe_file)
    assert set(cat1.keys()) == {"木材"}

    recipe_file.write_text(
        "schemaVersion: 1\nitems:\n  木材:\n    category: gatherable\n    gatherMethod: 拾荒\n"
        "  鱼:\n    category: gatherable\n    gatherMethod: 钓鱼\n",
        encoding="utf-8",
    )
    cat2 = load_and_validate_recipe_catalog(recipe_file)
    assert set(cat2.keys()) == {"木材", "鱼"}


def test_detect_shortage_modal_reuses_same_frame_ocr_cache_and_skips_when_resolver_present() -> None:
    """同帧重复 detect_shortage_modal 仅调 1 次底层 OCR；跨帧或 _resolver 存在时正常重算。"""
    from backend.engine.core.context import CycleContext
    from backend.engine.shared.modals import dismiss_shortage_modal_if_present
    from backend.engine.shared.vision_io import ocr_roi
    from backend.engine.modules.island.factory import _dismiss_shortage_modal_fac
    from backend.vision.pipeline import SHORTAGE_MODAL_TITLE_ROI, OpenCVVisionPipeline
    from backend.vision.ports import CapturedFrame, OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import FixtureOcrBackend, build_offline_platform_ports

    class CountingOcr:
        def __init__(self) -> None:
            self.calls: list[tuple[str | None, str | None]] = []

        def recognize(
            self,
            roi_bgr: np.ndarray,
            *,
            frame_id: str | None = None,
            roi_name: str | None = None,
            roi_bbox: tuple[int, int, int, int] | None = None,
        ) -> list[OcrLine]:
            _ = (roi_bgr, roi_bbox)
            self.calls.append((frame_id, roi_name))
            if frame_id == "shortage_f":
                return [OcrLine(text="所需产品不足", confidence=0.99, bbox=(10, 10, 200, 50))]
            return [OcrLine(text="正常标题", confidence=0.98, bbox=(10, 10, 120, 40))]

    store = VisionTemplateStore()
    counting_ocr = CountingOcr()
    pipeline = OpenCVVisionPipeline(template_store=store, ocr_backend=counting_ocr)

    bundle = build_offline_platform_ports(frames=[], start_wall_ms=1_766_000_000_000)
    # 替换 bundle.ports.vision 为带无状态 CountingOcr 的管线
    from dataclasses import replace

    ports = replace(bundle.ports, vision=pipeline)
    from backend.engine.scheduling_projector import project_scheduling_config

    ctx = CycleContext(
        account_id=1,
        epoch="ep_shortage_cache",
        day_key="2026-12-20",
        desired_config={},
        projection=project_scheduling_config({}),
        sink=None,
        ports=ports,
    )

    img1 = np.full((1674, 894, 3), (80, 90, 100), dtype=np.uint8)
    img2 = np.full((1674, 894, 3), (80, 90, 100), dtype=np.uint8)
    frame1 = CapturedFrame(frame_bgr=img1, timestamp_s=1.0, frame_id="normal_f")
    frame2 = CapturedFrame(frame_bgr=img2, timestamp_s=2.0, frame_id="shortage_f")

    # 1. 同帧依次经 pipeline.detect_shortage_modal / dismiss_shortage_modal_if_present /
    #    _dismiss_shortage_modal_fac / _vision_helpers.ocr_roi 调用，仅触发 1 次底层 OCR
    assert pipeline.detect_shortage_modal(frame1.frame_bgr, frame_id=frame1.frame_id) == (
        False,
        "正常标题",
    )
    assert dismiss_shortage_modal_if_present(ctx, frame1) is False
    assert _dismiss_shortage_modal_fac(ctx, frame1) is False
    cached_lines = ocr_roi(
        ctx, frame1, SHORTAGE_MODAL_TITLE_ROI, roi_name="shortage_modal_title"
    )
    assert [line.text for line in cached_lines] == ["正常标题"]
    assert len(counting_ocr.calls) == 1

    # 2. 跨帧（新 frame_id 或新 ndarray）正常重算
    assert pipeline.detect_shortage_modal(frame2.frame_bgr, frame_id=frame2.frame_id) == (
        True,
        "所需产品不足",
    )
    assert len(counting_ocr.calls) == 2
    # 同 ndarray 不同 frame_id 亦严格隔离重算
    assert pipeline.detect_shortage_modal(frame1.frame_bgr, frame_id="shortage_f") == (
        True,
        "所需产品不足",
    )
    assert len(counting_ocr.calls) == 3

    # 3. 底层 ocr_backend 带 _resolver 回调时严格跳过缓存，每次都正常重算
    resolver_calls = {"n": 0}

    def _resolver(
        _roi_bgr: np.ndarray,
        _fid: str | None,
        _roi_name: str | None,
        _bbox: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        resolver_calls["n"] += 1
        return (
            [OcrLine(text="所需产品不足", confidence=0.99)]
            if resolver_calls["n"] >= 2
            else []
        )

    resolver_pipeline = OpenCVVisionPipeline(
        template_store=store,
        ocr_backend=FixtureOcrBackend(resolver=_resolver),
    )
    assert resolver_pipeline.detect_shortage_modal(img1, frame_id="same_id") == (False, "")
    assert resolver_pipeline.detect_shortage_modal(img1, frame_id="same_id") == (
        True,
        "所需产品不足",
    )
    assert resolver_calls["n"] == 2



