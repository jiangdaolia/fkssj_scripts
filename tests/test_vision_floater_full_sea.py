"""子工单 #229 视觉层测试：SCStream 回调修复与全海面孤立漂浮物/绿勾/浮标圆钮检测（ADR-0033）。"""

from __future__ import annotations

import cv2
import numpy as np

from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.floater_vision import (
    detect_full_sea_floaters,
    has_green_checkmark_near,
    locate_buoy_salvage_button,
)
from backend.vision.macos.window_session import (
    _get_or_create_stream_output_class,
    _read_pixel_buffer_bytes,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore


def _make_sea_frame() -> np.ndarray:
    """构造 894×1674 基准尺寸纯蓝海水合成帧（HSV≈(106,130,190)）。"""
    hsv = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    hsv[:, :, 0] = 106
    hsv[:, :, 1] = 130
    hsv[:, :, 2] = 190
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _draw_synthetic_floater(
    frame: np.ndarray,
    cx: int,
    cy: int,
    *,
    body_bgr: tuple[int, int, int] = (40, 210, 240),
    radius_x: int = 24,
    radius_y: int = 18,
) -> None:
    """绘制带浅白水面波纹环、深色卡通描边与非海色本体的合成漂浮物。"""
    cv2.ellipse(frame, (cx, cy + 4), (radius_x + 10, radius_y + 7), 0, 0, 360, (245, 240, 230), 2)
    cv2.ellipse(frame, (cx, cy), (radius_x, radius_y), 0, 0, 360, body_bgr, -1)
    cv2.ellipse(frame, (cx, cy), (radius_x, radius_y), 0, 0, 360, (35, 35, 45), 3)


def _draw_green_checkmark(frame: np.ndarray, cx: int, cy: int) -> None:
    """在指定中心绘制鲜绿色圆圈对勾 ✔（模拟已点击待基地打捞员收集状态）。"""
    # HSV(50, 210, 225) -> BGR 亮黄绿
    cv2.circle(frame, (cx, cy), 18, (40, 225, 110), -1)
    cv2.circle(frame, (cx, cy), 18, (30, 50, 35), 2)
    cv2.line(frame, (cx - 8, cy), (cx - 2, cy + 6), (250, 250, 250), 3)
    cv2.line(frame, (cx - 2, cy + 6), (cx + 9, cy - 6), (250, 250, 250), 3)


def _draw_buoy_salvage_button(frame: np.ndarray, bx: int, by: int) -> None:
    """绘制点击白杆浮标后下方弹出的深蓝圆钮 `👋 打捞`（深蓝圆底 + 肉色手掌）。"""
    cv2.circle(frame, (bx, by), 50, (92, 62, 42), -1)  # 深海军蓝圆底 (HSV≈108,138,92)
    cv2.circle(frame, (bx, by), 50, (28, 22, 18), 3)
    # 肉色手掌中心（BGR=(128, 178, 232) -> HSV≈15, 114, 232）
    cv2.ellipse(frame, (bx, by - 6), (22, 18), -20, 0, 360, (128, 178, 232), -1)
    cv2.ellipse(frame, (bx, by - 6), (22, 18), -20, 0, 360, (30, 30, 35), 2)


def test_read_pixel_buffer_bytes_supports_pyobjc_varlist_as_buffer() -> None:
    """真机 PyObjC `objc.varlist` 不可直接切片，须优先经 `as_buffer(n)` 读取字节。"""

    class _FakeVarList:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __getitem__(self, item: object) -> object:
            raise TypeError("varlist slice unsupported on PyObjC")

        def as_buffer(self, count: int) -> memoryview:
            return memoryview(self._payload[:count])

    raw = b"\x01\x02\x03\x04" * 16
    assert _read_pixel_buffer_bytes(_FakeVarList(raw), 24) == raw[:24]
    assert _read_pixel_buffer_bytes(raw, 12) == raw[:12]
    assert _read_pixel_buffer_bytes(bytearray(raw), 8) == raw[:8]


def test_stream_output_class_attaches_scstream_output_protocol_and_records_errors() -> None:
    """真实 PyObjC 存在 `SCStreamOutput` 协议时须挂接协议，且回调异常写入诊断字段而非静默丢失。"""
    recorded_protocols: list[object] = []

    class _FakeNSObjectMeta(type):
        def __new__(mcls, name: str, bases: tuple[type, ...], ns: dict[str, object], **kwargs: object) -> type:
            if "protocols" in kwargs:
                recorded_protocols.append(kwargs["protocols"])
            return super().__new__(mcls, name, bases, ns)

    class _FakeNSObject(metaclass=_FakeNSObjectMeta):
        @classmethod
        def alloc(cls) -> _FakeNSObject:
            return cls()

        def init(self) -> _FakeNSObject:
            return self

    sentinel_proto = object()

    class _FakeObjc:
        @staticmethod
        def protocolNamed(name: str) -> object:
            assert name == "SCStreamOutput"
            return sentinel_proto

    out_cls = _get_or_create_stream_output_class(_FakeNSObject, objc_mod=_FakeObjc())
    assert recorded_protocols == [[sentinel_proto]]

    # 验证异常不静默消失而是回调 session._record_stream_callback_error
    captured_errors: list[Exception] = []

    class _FakeSession:
        def _record_stream_callback_error(self, exc: Exception) -> None:
            captured_errors.append(exc)

    class _BadCoreMedia:
        @staticmethod
        def CMSampleBufferGetImageBuffer(_sb: object) -> object:
            raise RuntimeError("boom_decode")

    handler = out_cls.alloc().init()
    handler.session_ref = _FakeSession()
    handler._core_media = _BadCoreMedia()
    handler._quartz = object()
    handler.stream_didOutputSampleBuffer_ofType_(None, object(), 0)
    assert len(captured_errors) == 1
    assert "boom_decode" in str(captured_errors[0])


def test_full_sea_detector_finds_floaters_skips_green_checks_structures_waves_and_marquee() -> None:
    """全海面检测器须检出安全区与黑名单区漂浮物，同时过滤绿勾目标、大块基地建筑、跑马灯与纯白浪花。"""
    frame = _make_sea_frame()

    # 1. 安全中心区漂浮物 -> 应检出且 forbidden_zone is None
    _draw_synthetic_floater(frame, 450, 720, body_bgr=(40, 215, 240))
    # 2. 落入 shortage_modal_buy_diamond (315..585, 1215..1350) 投影区的漂浮物 -> 应检出并标注 forbidden_zone
    _draw_synthetic_floater(frame, 440, 1270, body_bgr=(50, 70, 225))
    # 3. 已标绿色 ✔ 的漂浮物 -> 必须跳过并计入 skipped_green
    _draw_synthetic_floater(frame, 290, 720, body_bgr=(60, 195, 80))
    _draw_green_checkmark(frame, 290, 680)
    # 4. 大块基地建筑（右下/左中大面积多色建筑块）-> 必须整体排除
    cv2.rectangle(frame, (160, 820), (540, 1120), (75, 120, 195), -1)
    cv2.rectangle(frame, (160, 820), (540, 1120), (35, 35, 45), 4)
    # 5. 顶部系统跑马灯深蓝灰横幅 (y=320..370) + 亮黄文字 -> 必须整条排除
    cv2.rectangle(frame, (140, 320), (750, 372), (75, 58, 46), -1)
    cv2.putText(frame, "WIN STREAK 10", (240, 356), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 210, 245), 3)
    # 6. 纯白孤立海浪花（无深色描边）-> 必须过滤
    cv2.ellipse(frame, (600, 520), (24, 6), 0, 0, 360, (245, 242, 238), -1)
    # 7. HUD 禁区内的假目标（左侧快捷栏内）-> 必须过滤
    _draw_synthetic_floater(frame, 70, 900, body_bgr=(40, 200, 240))

    dets, skipped_green = detect_full_sea_floaters(
        frame, calibration=DEFAULT_CALIBRATION, include_forbidden_candidates=True
    )
    assert skipped_green >= 1
    assert len(dets) == 2

    # 直接可点击目标优先排在第一位
    safe_det, forb_det = dets[0], dets[1]
    assert safe_det.forbidden_zone is None
    assert abs(safe_det.cx - 450) <= 10 and abs(safe_det.cy - 720) <= 10
    assert safe_det.sea_ring_ratio >= 0.45

    assert forb_det.forbidden_zone == "shortage_modal_buy_diamond"
    assert abs(forb_det.cx - 440) <= 10 and abs(forb_det.cy - 1270) <= 10

    # include_forbidden_candidates=False 时仅返回直接安全可点击目标
    safe_only, _ = detect_full_sea_floaters(
        frame, calibration=DEFAULT_CALIBRATION, include_forbidden_candidates=False
    )
    assert len(safe_only) == 1
    assert safe_only[0].forbidden_zone is None


def test_green_checkmark_and_buoy_salvage_button_detectors() -> None:
    """验证绿勾存在判别器与白杆浮标下方深蓝圆钮 `👋 打捞` 的视觉+OCR 双重定位。"""
    frame = _make_sea_frame()
    _draw_synthetic_floater(frame, 520, 680, body_bgr=(230, 230, 240))
    assert has_green_checkmark_near(frame, 520, 680) is False

    # 在浮标正下方绘制深蓝圆钮 `👋 打捞`
    _draw_buoy_salvage_button(frame, 532, 742)
    pt_no_ocr = locate_buoy_salvage_button(frame, 520, 680)
    assert pt_no_ocr is not None
    assert abs(pt_no_ocr[0] - 532.0) <= 12.0
    assert abs(pt_no_ocr[1] - 742.0) <= 12.0

    # 带 OCR 验明：含 `打捞` 通过，不含则拒放
    pt_ok = locate_buoy_salvage_button(
        frame, 520, 680, ocr_fn=lambda _img, _roi: [OcrLine("打捞", 0.99)]
    )
    assert pt_ok is not None
    pt_reject = locate_buoy_salvage_button(
        frame, 520, 680, ocr_fn=lambda _img, _roi: [OcrLine("升级", 0.99)]
    )
    assert pt_reject is None

    # 出现绿勾后 has_green_checkmark_near 返回 True
    _draw_green_checkmark(frame, 520, 638)
    assert has_green_checkmark_near(frame, 520, 680) is True


def test_pipeline_exposes_full_sea_and_buoy_helpers() -> None:
    """OpenCVVisionPipeline 须支持 `anchor='full_sea'` 及绿勾/浮标按钮辅助接口并保持 `open_sea` 兼容。"""
    pipe = OpenCVVisionPipeline(template_store=VisionTemplateStore())
    frame = _make_sea_frame()
    _draw_synthetic_floater(frame, 480, 660, body_bgr=(45, 200, 240))

    dets = pipe.detect_floaters(
        frame,
        anchor="full_sea",
        apply_cooldown=False,
        include_forbidden_candidates=True,
    )
    assert len(dets) == 1
    assert abs(dets[0].cx - 480) <= 10 and abs(dets[0].cy - 660) <= 10
    assert pipe.has_floater_green_check(frame, 480, 660) is False

    _draw_green_checkmark(frame, 480, 620)
    assert pipe.has_floater_green_check(frame, 480, 660) is True

    # open_sea 仍正常可用不报错
    _ = pipe.detect_floaters(frame, anchor="open_sea", apply_cooldown=False)
