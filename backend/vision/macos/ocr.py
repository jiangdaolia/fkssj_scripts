"""Apple Vision 零落盘内存 CGImage 中文 OCR 后端（ADR-0001 / ADR-0007）。

严格锁定全进程唯一语言集 `("zh-Hans", "en-US")` 与 `VNRequestTextRecognitionLevelAccurate`
（`usesLanguageCorrection=False`），杜绝运行时切换语言集导致的 30 秒 Apple Neural Engine 冷编译；
模块加载期零 PyObjC 导入，支持注入伪 Quartz/Vision 对象进行离线单元测试。
"""

from __future__ import annotations

import unicodedata
from typing import Any, Mapping

import cv2
import numpy as np

from backend.vision.macos.runtime import load_macos_framework
from backend.vision.ports import OcrLine

LOCKED_RECOGNITION_LANGUAGES: tuple[str, ...] = ("zh-Hans", "en-US")


class AppleVisionOcrBackend:
    """实现 OcrBackend Protocol 的 Apple Vision 内存零落盘中文 OCR 后端。"""

    def __init__(
        self,
        *,
        language_correction: bool = False,
        frameworks: Mapping[str, Any] | None = None,
    ) -> None:
        self._language_correction = bool(language_correction)
        self._injected: dict[str, Any] = dict(frameworks) if frameworks is not None else {}
        self._loaded: dict[str, Any] = {}
        self._quartz_initialized = False

    def _fw(self, name: str) -> Any:
        if name in self._injected:
            mod = self._injected[name]
        elif name in self._loaded:
            mod = self._loaded[name]
        else:
            mod = load_macos_framework(name)
            self._loaded[name] = mod
        if name == "Quartz" and not self._quartz_initialized:
            # 触发 CoreGraphics 窗口服务器懒初始化，避开独立 Python 进程中的 CGS_REQUIRE_INIT 断言
            if hasattr(mod, "CGMainDisplayID"):
                mod.CGMainDisplayID()
            self._quartz_initialized = True
        return mod

    def _bgr_to_cgimage(self, bgr: np.ndarray) -> tuple[Any, bytes]:
        quartz = self._fw("Quartz")
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        rgba = np.ascontiguousarray(rgba)
        h, w = rgba.shape[:2]
        bytes_per_row = w * 4
        raw_bytes = rgba.tobytes()
        provider = quartz.CGDataProviderCreateWithCFData(raw_bytes)
        color_space = quartz.CGColorSpaceCreateDeviceRGB()
        bitmap_info = quartz.kCGImageAlphaPremultipliedLast | quartz.kCGBitmapByteOrder32Big
        cg_img = quartz.CGImageCreate(
            w,
            h,
            8,
            32,
            bytes_per_row,
            color_space,
            bitmap_info,
            provider,
            None,
            False,
            quartz.kCGRenderingIntentDefault,
        )
        return cg_img, raw_bytes

    def recognize(
        self,
        roi_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[OcrLine]:
        _ = (frame_id, roi_name, roi_bbox)
        if roi_bgr is None or roi_bgr.size == 0:
            return []

        vision = self._fw("Vision")
        cg_img, _keepalive = self._bgr_to_cgimage(roi_bgr)
        h, w = roi_bgr.shape[:2]

        request = vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(vision.VNRequestTextRecognitionLevelAccurate)
        request.setRecognitionLanguages_(list(LOCKED_RECOGNITION_LANGUAGES))
        request.setUsesLanguageCorrection_(self._language_correction)

        handler = vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_img, None)
        ok, err = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Apple Vision OCR 识别失败：{err}")

        lines: list[OcrLine] = []
        for obs in request.results() or ():
            candidates = obs.topCandidates_(1)
            if not candidates:
                continue
            top = candidates[0]
            box = obs.boundingBox()
            # Vision 归一化坐标系原点在左下角，转换为左上角像素 bbox
            x1 = int(round(float(box.origin.x) * w))
            x2 = int(round((float(box.origin.x) + float(box.size.width)) * w))
            y1 = int(round((1.0 - (float(box.origin.y) + float(box.size.height))) * h))
            y2 = int(round((1.0 - float(box.origin.y)) * h))
            lines.append(
                OcrLine(
                    text=unicodedata.normalize("NFKC", str(top.string())),
                    confidence=float(top.confidence()),
                    bbox=(
                        max(0, min(w, x1)),
                        max(0, min(h, y1)),
                        max(0, min(w, x2)),
                        max(0, min(h, y2)),
                    ),
                )
            )
        lines.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return lines
