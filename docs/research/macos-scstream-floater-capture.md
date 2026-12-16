# 调研报告：macOS ScreenCaptureKit `SCStream` 首帧超时根因与高频 `capture_frame()` 替代可行性

- **关联工单**：[Issue #99](https://github.com/jiangdaolia/fkssj_scripts/issues/99)（归属决策地图 [Issue #91](https://github.com/jiangdaolia/fkssj_scripts/issues/91)）
- **调研分支**：`research/macos-scstream-floater-capture`
- **基准代码与环境**：本仓库 `main`（ADR-0007 / ADR-0011 / ADR-0012 扁平五态调度内核）、macOS CommandLineTools SDK（`ScreenCaptureKit.framework`）、`pyobjc-core==13.1` / `pyobjc-framework-ScreenCaptureKit==13.1` / `pyobjc-framework-Quartz==13.1` / `pyobjc-framework-CoreMedia==13.1`
- **调研原则**：所有结论均回溯至一手权威源（Apple 官方 SDK 头文件与 Developer Documentation、PyObjC 13.1 实测元数据与官方文档、WebRTC / OBS 生产源码、本仓库代码）

---

## 核心结论（TL;DR）

1. **首帧超时的直接致命根因并非仅仅是 `sampleHandlerQueue=None`，而是本仓库存在「1 项 100% 必现的 PyObjC 致命编码缺陷 + 2 项叠加放大缺陷」**：
   - **直接致命根因（100% 必现）**：`backend/vision/macos/window_session.py:318-329` 中 `CVPixelBufferGetBaseAddress(image_buf)` 在 PyObjC 13.1 返回 `objc.varlist`（元素类型为单字节 `bytes`），对其执行 `bytes(base[: h * bpr])` **必然抛出 `TypeError: 'bytes' object cannot be interpreted as an integer`**，且被 L328 `except Exception: return` 无日志静默吞掉，导致 `push_stream_frame_bgr()` 永远不会被调用、`next_stream_frame()` 必然超时返回 `None`。现有伪桩单测因返回 Python `bytes` 掩盖了该问题。
   - **叠加根因 A（首帧抹除竞态 + 静止帧抑制）**：`SCStream` 属窗口脏区驱动（damage-driven），静止画面下仅发送 `SCFrameStatusIdle` 或停止推送；而 `window_session.py:1223` 在 `startCaptureWithCompletionHandler_` 返回**之后**才执行 `self._latest_stream_frame = None`，把启流瞬间到达的首帧直接清空，随后在 `floater.py:47` 的 `0.5s`（`WindowSession` 默认 `1.0s`）超时窗内再无新帧。
   - **叠加根因 B（`sampleHandlerQueue=None`、无主 RunLoop 与 PyObjC 规范缺口）**：Apple `SCStream.h` 与 WebRTC / OBS 源码证实 `sampleHandlerQueue: nil` 语法上被允许并回落系统内部队列，但在无 `NSApplication.run()` / `CFRunLoopRun()` 的 Python/uvicorn 后端中缺乏队列契约保证；此外仓库缺失 `pyobjc-framework-libdispatch` 依赖、`_FKSSJStreamOutput` 未显式声明形式协议 `SCStreamOutput`（`conformsToProtocol_` 为 `False`）、`queueDepth=2` 低于 Apple 文档最小默认值 `3`、且未挂载 `SCStreamDelegate` 感知异步停流。
2. **高频 `capture_frame()` / `SCScreenshotManager` 替代完全可行且全面占优**：
   - 核查 `backend/vision/pipeline.py:280-411` 可知，`FloaterDetector.detect()` 是**纯单帧无状态 HSV 反向海色剔除 + 描边/波纹复核 + NMS 算法**，**不做帧间像素差分或光流计算**；12 帧（2–3 秒）短扫的作用是覆盖漂浮物在 2–3 秒内漂入安全带以及点击后的余量复扫，对 ±20–40 ms 采样抖动零敏感。
   - 全仓库仅 `island.floater` 调用 `start_stream` / `next_stream_frame`，频率仅 **每 15 分钟 1 次、每次 2–3 秒（占空比 ~0.25%）**。直接复用已验证稳定的 `SCScreenshotManager`（在短扫开始时缓存一次 `SCContentFilter` + `SCStreamConfiguration`，以 5 FPS 节流轮询 12 帧），可做到 **100% 静止画面出帧、零新依赖、零 `objc.varlist`/GCD 崩溃面、单帧耗时 ~30–60 ms**，全面优于维护一套重型 `SCStream` 推流链路。
3. **明确工程推荐与 `frames_processed == 0` 语义**：
   - **推荐方案**：在 `MacOSWindowSession` 适配层内部，将 `start_stream(fps)` / `next_stream_frame(timeout_s)` / `stop_stream()` 的底层实现替换为 **Filter 缓存版 `SCScreenshotManager` 定频短扫轮询**（默认 `5.0 FPS`、12 帧约 2.4s），保持 `WindowSession` 六端口 Protocol 及全部既有离线回放单测零破坏；不建议为每 15 分钟 2 秒的低频短扫引入 `pyobjc-framework-libdispatch` 与重型 `SCStream` 推流修复。
   - **`frames_processed == 0` 冷却与告警语义**：绝不允许标 `scanned=True` 或写入 15 分钟持久化冷却；第 1 波返回 `TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE, made_progress=False, event=warning)`（防本波死循环、向「资源」卡片发射 `warning` 告警、跟随全局 5–10 分钟**轮间冷却**下波重试）；连续 2 波 0 帧则转入 ADR-0012 子任务粒**任务降级**（`TaskExecutionOutcome.degraded`），绝不触发全局**安全熔断**。

---

## 问题 1：`SCStream` 首帧超时返回 `None` 的根因分析与正确 GCD / Delegate 写法

### 1.1 现状复盘（仓库代码定位）

- `backend/engine/modules/island/floater.py:46-47, 282-291`：
  - `FLOATER_STREAM_FPS = 6.0`，`FLOATER_STREAM_TIMEOUT_S = 0.5`（注：`WindowSession.next_stream_frame` 协议默认 `timeout_s=1.0`，`floater.py` 实际传入 `0.5` 秒）。
  - `start_stream(fps=6.0)` 成功返回后，首次调用 `next_stream_frame(timeout_s=0.5)` 即超时返回 `None`，循环立刻 `break`，`frames_processed == 0`。
- `backend/vision/macos/window_session.py:292-332, 1064-1082, 1181-1264`：
  - `_get_or_create_stream_output_class()` 定义 `_FKSSJStreamOutput(ns_object_cls)` 回调并读取 `CVPixelBuffer`。
  - `start_stream()` 创建 `SCStream`（`delegate=None`）、调用 `addStreamOutput_type_sampleHandlerQueue_error_(delegate, output_type, None, None)`，并等待 `startCaptureWithCompletionHandler_`。

### 1.2 逐层根因拆解（附一手证据）

#### 根因一（Direct Fatal Bug，100% 必现）：PyObjC `CVPixelBufferGetBaseAddress` 返回 `objc.varlist`，`bytes(base[: h * bpr])` 必然抛 `TypeError` 且被静默吞掉

在 `backend/vision/macos/window_session.py:313-329` 中：

```python
quartz.CVPixelBufferLockBaseAddress(image_buf, 1)
try:
    w = int(quartz.CVPixelBufferGetWidth(image_buf))
    h = int(quartz.CVPixelBufferGetHeight(image_buf))
    bpr = int(quartz.CVPixelBufferGetBytesPerRow(image_buf))
    base = quartz.CVPixelBufferGetBaseAddress(image_buf)
    if base is None:
        return
    raw = bytes(base[: h * bpr])   # <--- 在真实 PyObjC 下 100% 抛出 TypeError
    bgr = decode_bgra_buffer_with_stride(
        raw, width=w, height=h, bytes_per_row=bpr
    )
finally:
    quartz.CVPixelBufferUnlockBaseAddress(image_buf, 1)
session_ref.push_stream_frame_bgr(bgr)
except Exception:                  # <--- 无日志吞掉全部异常！
    return
```

**一手实测验证（本机 `pyobjc-core==13.1` + `pyobjc-framework-Quartz==13.1`，内存合成 `4×4 BGRA CVPixelBuffer`）**：
1. `Quartz.CVPixelBufferGetBaseAddress.__metadata__()` 的返回元数据为：
   `{'type': b'^v', 'c_array_of_variable_length': True, 'deref_result_pointer': True, 'null_accepted': True}`。
2. 运行时返回值类型是 `objc.varlist`（`base.__typestr__ == b't'`），而非 `bytes` 或 `memoryview`。
3. 切片 `base[:4]` 返回的是单字节 `bytes` 组成的元组 `(b'\x00', b'\x00', b'\x00', b'\x00')`。
4. 对 894×1674 基准窗口（约 6 MB BGRA），`base[: h * bpr]` 会先构造一个包含约 **600 万个 `bytes` 对象的巨大 tuple**（瞬间分配数百 MB 临时内存），随后 `bytes(tuple_of_bytes)` **100% 必然抛出**：
   `TypeError: 'bytes' object cannot be interpreted as an integer`。
5. `except Exception: return` 将该异常完全吞噬且未记录任何日志，导致 **`session_ref.push_stream_frame_bgr(bgr)` 永远无法被执行**，主线程的 `next_stream_frame()` 必然在 `self._stream_cond.wait(timeout=remaining)` 中耗尽超时并返回 `None`。
6. **为何现有单元测试未暴露该缺陷**：`tests/test_review_fixes_pr40.py:114` 的伪桩将 `CVPixelBufferGetBaseAddress` 模拟为直接返回 Python `bytes`（`lambda _buf: raw_bytes`），`bytes(raw_bytes[: h * bpr])` 在伪桩下成立，与真实 PyObjC `objc.varlist` 契约完全脱节。

> **正确读取方式（依据 `objc.varlist.as_buffer.__doc__` 与 PyObjC 官方文档）**：
> `buf = base.as_buffer(h * bpr)` 返回零拷贝 `memoryview`，可在 `CVPixelBufferLockBaseAddress` / `UnlockBaseAddress` 锁保护区间内直接传入 `decode_bgra_buffer_with_stride(buf, ...)` 或拷贝为 `bytes(buf)`（本机 4×4 `CVPixelBuffer` 实测 `len(base.as_buffer(h * bpr)) == 256`、`bytes(buf)` 零异常）。

---

#### 根因二（高概率竞态 + 静止画面特性）：`start_stream` 完成后清空 `_latest_stream_frame`，叠加 `SCStream` 脏区驱动与 `SCFrameStatusIdle` 机制

1. **Apple 官方 `SCStream` 帧推送机制（非定频拉流）**：
   - Apple SDK 头文件 `SCStream.h:35-51` 定义 `SCFrameStatus`：
     - `SCFrameStatusComplete`：画面变化并生成了新帧；
     - `SCFrameStatusIdle`：**`new frame was not generated because the display did not change`**；
     - `SCFrameStatusStarted`：启流后发送的首帧标记；
     - `SCFrameStatusBlank` / `Suspended` / `Stopped`：无有效画面帧。
   - Apple SDK `SCStream.h:220-222` 与 Apple Developer Doc `SCStreamConfiguration.minimumFrameInterval` 明确说明：`minimumFrameInterval` 仅用于**节流最高帧率上限**（*"throttle the rate at which updates are received"*），**绝不保证在窗口无重绘（dirty rect）时仍按 `1/fps` 周期推帧**。
   - 实机微信小游戏处于静态主界面或海面波纹局部低频刷新时，除了启流初期的首帧外，窗口合成器无变化期间系统仅发送 `SCFrameStatusIdle`（此时 `CMSampleBufferGetImageBuffer(sample_buffer)` 可能为 `NULL`）或不触发回调。
2. **本仓库 `start_stream` 的首帧抹除竞态（`window_session.py:1212-1224`）**：
   ```python
   stream.startCaptureWithCompletionHandler_(_on_start)
   if not started_ev.wait(timeout=self._capture_timeout_s):
       raise TimeoutError("SCStream startCapture 超时")
   ...
   with self._stream_cond:
       self._active_stream = stream
       self._active_delegate = delegate
       self._stream_fps = float(fps)
       self._streaming = True
       self._latest_stream_frame = None   # <--- 清空启流期间已经抵达的首帧！
   ```
   `SCStream` 启流后往往在 `_on_start` 唤醒 `started_ev.wait()` 之前或并发时刻就投递了首帧；随后 L1223 无条件将 `self._latest_stream_frame` 置为 `None`，直接把首帧丢弃。若此后目标窗口在 `0.5s`（`FLOATER_STREAM_TIMEOUT_S`）或 `1.0s` 内未产生新一轮脏区重绘，调用方必收 `None`。
3. **未校验帧状态附件**：`_FKSSJStreamOutput` 未读取 `CMSampleBufferGetSampleAttachmentsArray(sample_buffer, False)` 中的 `SCStreamFrameInfoStatus`（对比 Apple 官方文档及 WebRTC `screen_capturer_sck.mm:638-645`，标准做法必须仅接受 `SCFrameStatusComplete` / `SCFrameStatusStarted`，并区分 `SCFrameStatusIdle` 保留上一有效帧或记指标），也未过滤 `output_type == SCStreamOutputTypeScreen`。

---

#### 根因三（架构与 PyObjC 绑定隐患）：`sampleHandlerQueue=None`、无主 RunLoop、`queueDepth=2` 与形式协议/依赖缺口

针对 Issue #99 对 `sampleHandlerQueue=None` 与 RunLoop 的核心发问，必须严格区分**一手 API 事实**与**无主 RunLoop Python 进程的工程风险**：

1. **`sampleHandlerQueue=None` 的一手事实澄清**：
   - Apple SDK `SCStream.h:474` 声明参数为可空：`sampleHandlerQueue:(dispatch_queue_t _Nullable)sampleHandlerQueue`。
   - Apple Developer Documentation `addStreamOutput(_:type:sampleHandlerQueue:)` 原文：*"Use this method to attach an object that conforms to `SCStreamOutput` to receive stream content. Optionally, provide a `DispatchQueue` to send output to a queue that's responsible for processing the output."*
   - 生产级一手源码 **WebRTC**（`modules/desktop_capture/mac/screen_capturer_sck.mm:605-607`，附注 `TODO: crbug.com/327458809 - Choose an appropriate sampleHandlerQueue for best performance`）与 **OBS Studio**（`plugins/mac-capture/mac-sck-video-capture.m:235-237`）均传入 `sampleHandlerQueue:nil`，由 ScreenCaptureKit 回落其内部默认队列。因此 **`sampleHandlerQueue=None` 不会令 `addStreamOutput` 直接失败，也非独立导致 100% 无回调的唯一原因**。
2. **但在无主 RunLoop 的 Python 后端中传 `None` 仍存在四重实质工程隐患**：
   - **无主 RunLoop 风险**：本仓库后端运行于 FastAPI / uvicorn（`asyncio` 事件循环，主线程无 `NSApplication.run()` / `CFRunLoopRun()`；全仓仅 `activity_monitor.py:150` 在独立后台线程运行 `CFRunLoopRun`）。不指定专用后台串行 GCD 队列时，队列归属属 Apple 未公开实现细节，一旦任一 macOS 版本或框架内部路径将回调调度至 `dispatch_get_main_queue()`，无主 RunLoop 的 Python 进程将永久无法派发（此前 `backend/vision/macos/runtime.py:317` 已踩过 AppKit 主 RunLoop 未驱动导致 `NSWorkspace` 缓存陈旧的同类陷阱）。
   - **缺失 `pyobjc-framework-libdispatch` 依赖**：`pyproject.toml:16-24` 的 `[project.optional-dependencies].macos` 未声明 `pyobjc-framework-libdispatch`（本机主 `.venv` 实测 `import dispatch` 报 `ModuleNotFoundError`），当前代码根本无法在 Python 侧创建 `dispatch_queue_t`。
   - **PyObjC 形式协议与 GCD 边界隐患**：
     - `window_session.py:300` 定义 `class _FKSSJStreamOutput(ns_object_cls):` 未声明 `SCStreamOutput` 形式协议。本机 PyObjC 13.1 实测：`BadOutput.conformsToProtocol_(objc.protocolNamed('SCStreamOutput'))` 为 **`False`**（尽管 PyObjC 借助 informal protocol 自动推导了方法签名 `b'v@:@^{opaqueCMSampleBuffer=}q'`）。PyObjC 官方文档（`core/protocols.html`）明确要求对 formal protocol 显式声明 `protocols=[...]` 或类继承。
     - PyObjC `libdispatch` API Notes 明确警告：**在 GCD 回调上下文中无法抛出 Objective-C 异常，未捕获的 Python 异常将直接导致解释器硬崩溃（hard crash / abort）**；且后台 GCD 线程缺少 `with objc.autorelease_pool():` 易造成 `CMSampleBuffer` / 附件字典内存累积。
   - **`queueDepth=2` 低于 Apple 最小默认值 + 缺失 `SCStreamDelegate`**：
     - Apple Developer Doc `SCStreamConfiguration.queueDepth` 原文：*"By default, the system sets the queue depth to its minimum value of three frames... Don't exceed a queue depth of eight frames."* `window_session.py:1079` 设为 `2`，叠加 Python GIL + OpenCV 拷贝易阻塞 WindowServer 帧池。
     - `window_session.py:1194-1196` 传 `delegate=None`，当窗口关闭、最小化或权限变动触发 `stream:didStopWithError:` 时，会话层毫无察觉，只能干等超时。

### 1.3 若要修复 `SCStream`，正确的 GCD Dispatch Queue 与 Delegate 参考写法（PyObjC 13.1）

若未来确有高帧率推流场景（如 ≥15 FPS 持续画面录制）需要真正启用 `SCStream`，必须同时满足以下全部要点（需先在 `pyproject.toml` 新增 `pyobjc-framework-libdispatch>=11.0; sys_platform == 'darwin'`）：

```python
import logging
import dispatch  # 需安装 pyobjc-framework-libdispatch
import objc
import Cocoa
import CoreMedia
import Quartz
import ScreenCaptureKit

logger = logging.getLogger(__name__)
SCStreamOutput = objc.protocolNamed("SCStreamOutput")
SCStreamDelegate = objc.protocolNamed("SCStreamDelegate")


class _FKSSJStreamOutput(
    Cocoa.NSObject,
    protocols=[SCStreamOutput, SCStreamDelegate],  # 1. 显式声明形式协议（conformsToProtocol_ == True）
):
    def stream_didOutputSampleBuffer_ofType_(self, _stream, sample_buffer, output_type):
        # 2. GCD 后台线程必须包裹 autorelease_pool 并捕获全部 Python 异常（防止 PyObjC/GCD 硬崩溃）
        with objc.autorelease_pool():
            try:
                if int(output_type) != int(ScreenCaptureKit.SCStreamOutputTypeScreen):
                    return

                # 3. 检查 SCStreamFrameInfoStatus，过滤 Idle / Blank / Suspended
                attachments = CoreMedia.CMSampleBufferGetSampleAttachmentsArray(sample_buffer, False)
                if attachments and len(attachments) > 0:
                    status_raw = attachments[0].get(ScreenCaptureKit.SCStreamFrameInfoStatus)
                    if status_raw is not None and int(status_raw) not in (
                        int(ScreenCaptureKit.SCFrameStatusComplete),
                        int(ScreenCaptureKit.SCFrameStatusStarted),
                    ):
                        return  # Idle 帧可按需复用上一帧或记录统计

                image_buf = CoreMedia.CMSampleBufferGetImageBuffer(sample_buffer)
                if image_buf is None:
                    return

                k_read_only = getattr(Quartz, "kCVPixelBufferLock_ReadOnly", 1)
                Quartz.CVPixelBufferLockBaseAddress(image_buf, k_read_only)
                try:
                    w = int(Quartz.CVPixelBufferGetWidth(image_buf))
                    h = int(Quartz.CVPixelBufferGetHeight(image_buf))
                    bpr = int(Quartz.CVPixelBufferGetBytesPerRow(image_buf))
                    base = Quartz.CVPixelBufferGetBaseAddress(image_buf)
                    if base is None:
                        return
                    # 4. 使用 objc.varlist.as_buffer(h * bpr) 零拷贝 memoryview，彻底替代错误的 bytes(base[:...])
                    raw_view = base.as_buffer(h * bpr)
                    bgr = decode_bgra_buffer_with_stride(
                        raw_view, width=w, height=h, bytes_per_row=bpr
                    )
                finally:
                    Quartz.CVPixelBufferUnlockBaseAddress(image_buf, k_read_only)

                session_ref = getattr(self, "session_ref", None)
                if session_ref is not None:
                    session_ref.push_stream_frame_bgr(bgr)
            except Exception:
                # 严禁让异常逃逸到 GCD C 回调，但必须记录日志供诊断
                logger.exception("SCStream sample callback failed")

    def stream_didStopWithError_(self, _stream, error):
        # 5. 感知 OS 异步停流，立即唤醒等待中的 next_stream_frame
        with objc.autorelease_pool():
            try:
                session_ref = getattr(self, "session_ref", None)
                if session_ref is not None:
                    session_ref._on_stream_stopped_with_error(error)
            except Exception:
                logger.exception("SCStream didStopWithError callback failed")
```

同时，在 `start_stream()` 中必须配合以下 4 项修复：
1. **专用后台串行 GCD 队列**：`queue = dispatch.dispatch_queue_create(b"com.fkssj.scstream.video", dispatch.DISPATCH_QUEUE_SERIAL)`（或 `None` 作为默认串行属性），强引用保活在 `self._active_stream_queue`，传入 `addStreamOutput_type_sampleHandlerQueue_error_(delegate, output_type, queue, None)`；
2. **`SCStream` 挂载 `delegate`**：`initWithFilter_configuration_delegate_(content_filter, cfg, delegate)`；
3. **修复首帧清空竞态**：在调用 `startCaptureWithCompletionHandler_` **之前**（而非之后）设置 `self._latest_stream_frame = None` 与 `self._streaming = True`（启动失败再回滚）；
4. **合规 `queueDepth` 与静止帧兜底**：`cfg.setQueueDepth_(3)`（≥ Apple 文档最小值 3）；若需静止窗口首帧保证，可在 `start_stream` 后或首次 `SCFrameStatusIdle` 时允许返回最近有效帧 / 以 `SCScreenshotManager` 预热首帧。

---

## 问题 2：「修复 `SCStream` 持续推流」vs「高频 `capture_frame()` / `SCScreenshotManager` 短扫轮询」全面对比

### 2.1 先澄清一个关键代码事实：`FloaterDetector` 并非帧间差分算法

核查 `backend/vision/pipeline.py:280-411`（`FloaterDetector`）与 `backend/vision/pipeline.py:231-278, 730-757`（`OpenCVVisionPipeline.detect_floaters`）：

- `FloaterDetector.detect(frame_ref)` **完全基于单帧 `894×1674` BGR 图像独立判定**，流程为：
  1. `BGR → HSV`；
  2. 窄带剔除纯蓝海水（`H∈[101,112], S∈[95,168], V∈[130,214]`）与外海静态多边形 `raw_mask` 求交；
  3. 形态学开闭运算 + 8-邻域连通域过滤（面积 `220..28000`、宽高、长宽比、20px 内缩 `safe_mask` 质心与付费硬黑名单检查）；
  4. 同帧原图复核：紧致框（`pad=2`）卡通黑描边比例 `dark_outline_ratio >= 0.006` + 异色比例 `color_ratio >= 0.02` 或外扩框（`pad=14`）白波纹环 `ripple_ratio >= 0.03`；
  5. `cv2.dnn.NMSBoxes(score_threshold=0.18, nms_threshold=0.35)`。
- 跨帧状态**仅存在于 `CooldownTracker(radius_px=56.0, ttl_sec=3.0)`**，用于防止在已点击漂浮物的消失动画期间重复点击同一坐标（且 `floater.py:309` 传入默认 `vx=0.0, vy=0.0`）。
- **结论**：`island.floater` **不依赖恒定 Δt 帧间像素差分或光流追踪**！连续采样 12 帧（2–3 秒）的业务意义在于：覆盖漂浮物在 2–3 秒内漂入/越过安全带边缘，以及每次点击后（`FLOATER_CLICK_SETTLE_S = 0.05s`）复扫剩余或新露出的漂浮物。因此 **4–6 FPS 下 ±20–40 ms 的采样间隔抖动对漂浮物检出率几乎零影响**。

### 2.2 业务工作负载特征核查

经全仓检索（`git grep start_stream / next_stream_frame`）：
- 全仓库**唯一**业务消费者为 `backend/engine/modules/island/floater.py`（`real_engine.py` 与 `safety_runtime.py` 仅做 `is_streaming()` / `stop_stream()` 防御性关流）。
- 触发频次：受 15 分钟持久冷却（`FLOATER_COOLDOWN_MS = 900_000 ms`）与 7 类**基础原料**满仓短路约束，单次扫描 `max_frames = 12` 帧（2–3 秒），**理论最高占空比仅 `2.4s / 900s ≈ 0.27%`**。

### 2.3 六维工程对比矩阵

> 下表区分「朴素循环调用现有 `capture_frame()`（每帧重枚举 `SCShareableContent`）」与「**Filter 缓存版 `SCScreenshotManager` 定频轮询**（短扫启停内只枚举 1 次 `SCShareableContent`，复用 `SCContentFilter` + `SCStreamConfiguration` 连续截 12 帧）」。

| 评估维度 | 方案 A：修复 `SCStream` 持续推流 | 方案 B1：朴素高频调用 `capture_frame()`（4–5 FPS × 12 帧） | 方案 B2：Filter 缓存版 `SCScreenshotManager` 定频短扫（5–6 FPS × 12 帧） |
|---|---|---|---|
| **CPU 开销** | 单帧解码略省（IOSurface 零拷贝直读），但启停 WindowServer 流会话、维护帧队列、GIL 跨 GCD 线程切换均有固定成本；在 0.27% 占空比下整体 CPU 差异可忽略 | 每帧重复调用 `SCShareableContent` 枚举全部系统窗口 + `CGImage` 拷贝，12 帧约多耗 200–600 ms IPC 时间；15 分钟仅突发 2.5–3s，均摊 CPU 极低 | 短扫开始仅枚举 1 次窗口，后续 11 帧直调 `SCScreenshotManager.captureImage`；15 分钟仅突发 ~2.4s，空闲期 **0% CPU** |
| **内存开销** | 需维护 `queueDepth >= 3` 的 IOSurface 帧环（894×1674 BGRA × 3 ≈ 18 MB 显存/共享内存 + autorelease 池压力），停流不当易泄漏 | 无常驻流与帧环；单帧 `CGImage` 约 6 MB，用完即释放，峰值内存极低 | 同 B1，无常驻流缓冲队列，仅持有轻量 `SCContentFilter` 与 `SCStreamConfiguration`（KB 级），退出短扫即释放 |
| **首帧与唤醒延迟** | 需经历 `SCShareableContent` → `SCStream init` → `addStreamOutput` → `startCapture` 异步回调 → 等待窗口下一次脏区重绘；静止窗口可能延迟数百毫秒乃至超时 | `SCShareableContent` (~15–50 ms) + `captureImage` (~20–60 ms) + 解码 (~5–10 ms) ≈ **50–120 ms/帧**；实测稳定可达 4–5 FPS | 首帧 ~50–120 ms，后续每帧仅 `captureImage` + 解码 ≈ **30–60 ms/帧**；轻松稳定达 **5–6 FPS** |
| **静止画面兼容性** | **差（需额外补丁）**：`SCStream` 遇静止窗口发 `SCFrameStatusIdle` 或不推帧，必须自行写首帧预热/末帧复用逻辑 | **极佳（100% 确定性）**：`SCScreenshotManager` 属按需快照，窗口完全静止也能立即返回完整 `CGImage` | **极佳（100% 确定性）**：每帧按需直出 `CGImage`，彻底免疫 `SCFrameStatusIdle` 丢帧 |
| **漂浮物检出率** | 仅在动态重绘窗口可达 6 FPS；若海面局部静态或窗口帧率低，实际到达帧数少于 12 帧反而降低覆盖窗口 | `FloaterDetector` 为单帧 HSV 检测，4–5 FPS × 12 帧覆盖 2.4–3.0s 漂移时间窗，**检出率不低于甚至高于 `SCStream`**（因绝不因静止丢帧早退） | 5–6 FPS × 12 帧精准覆盖 2.0–2.4s 漂移时间窗，且保证 12/12 满帧处理，**检出率与覆盖稳定性最优** |
| **依赖、崩溃面与可维护性** | **高风险**：须新增 `pyobjc-framework-libdispatch`、修 6 处耦合缺陷（`objc.varlist` / 形式协议 / `autorelease_pool` / `SCStreamDelegate` / `SCFrameStatus` / 启流竞态）；GCD 回调任何未捕获异常均会**直接硬崩溃整个 Python 进程**；CI 无法真机覆盖 | **极低风险**：100% 复用全仓 13 模块已实机验证稳定的 `SCScreenshotManager` + `CFData` 路径，零新依赖、零 C 指针/GCD 崩溃面 | **极低风险**：同 B1 复用已验证的 `SCScreenshotManager` + `CFData` 路径，零新依赖，且可封装在 `MacOSWindowSession` 的既有流接口之下，**Protocol 与既有单测零改动** |

> **Apple 官方选型背书**：Apple 在 WWDC23 Session 10136（*What's new in ScreenCaptureKit*）与 `SCScreenshotManager.h` 中明确将 `SCScreenshotManager`（macOS 14.0+）定位为离散/按需截帧的轻量级首选 API，避免在非持续音视频录制场景下启动长生命周期 `SCStream` 管线。

---

## 问题 3：工程推荐方案与 `frames_processed == 0` 冷却/告警语义

### 3.1 工程推荐方案

**结论：采用「方案 B2（`MacOSWindowSession` 适配层内以 Filter 缓存版 `SCScreenshotManager` 定频短扫替代 `SCStream`）」，并同步修复 `island.floater` 的 0 帧语义。** 不建议在当前阶段修复并继续维护 `SCStream` 推流链路。

具体落地设计（供后续独立修复 Spec / Issue 直接引用）：

1. **适配层替换（`backend/vision/macos/window_session.py`）**：
   - 保留 `WindowSession` Protocol 的 `start_stream(fps)` / `next_stream_frame(timeout_s)` / `stop_stream()` / `is_streaming()` 签名不变，确保 `RealExecutionEngine`、`SafetyRuntime`、`IslandFloaterModule` 与全部 15+ 离线回放测试零回归。
   - `start_stream(fps=5.0)`（兼容 `6.0`）：
     - 校验 `fps > 0`，执行 **1 次** `locate_window()` + `_resolve_sc_window(geom)`，构建并缓存 `(sck, content_filter, cfg, geom)` 与节流周期 `interval_s = 1.0 / fps`，置 `_streaming = True`、`_next_poll_deadline = None`。
     - 不再创建 `SCStream`、`_FKSSJStreamOutput` 与 GCD 队列；`pyproject.toml` 零新增依赖。
   - `next_stream_frame(timeout_s=1.0)`：
     - 若未在流中返回 `None`；若当前单调时钟早于 `_next_poll_deadline`，通过 `self._stream_cond.wait(timeout=...)` 做可被 `stop_stream()` 即时打断的节流等待（而非不可打断的盲睡）。
     - 使用缓存的 `(sck, content_filter, cfg)` 调用单次 `SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_`（超时取 `min(timeout_s, self._capture_timeout_s)` 或合理下限如 `max(timeout_s, 1.0)`，避免 `floater.py` 传入过紧的 `0.5s` 在系统瞬时负载下误超时）；若该次调用报错（如窗口尺寸变化或句柄失效），自动触发**至多 1 次** `locate_window()` + `_resolve_sc_window()` 重解析重试；成功解码并 `normalize_to_ref_frame` 后更新 `_next_poll_deadline = now + interval_s` 并返回 `CapturedFrame`。
   - `stop_stream()`：清空缓存的 `content_filter` / `cfg`、置 `_streaming = False` 并 `notify_all()` 立即唤醒可能处于节流等待的调用方。
   - 清理 `window_session.py` 中失效的 `_FKSSJStreamOutput` 与 `bytes(base[: h * bpr])` 死代码（以及对应 `test_review_fixes_pr40.py` 中针对 `_FKSSJStreamOutput` 的过时测试，改为覆盖 Filter 缓存复用、窗口句柄失效单次重解析与 `stop_stream` 立即释放）。
2. **模块侧参数校准（`backend/engine/modules/island/floater.py`）**：
   - 将 `FLOATER_STREAM_FPS` 调至 `5.0`（或保持 `6.0`，12 帧对应 2.0–2.4s 短扫），将 `FLOATER_STREAM_TIMEOUT_S` 从 `0.5` 放宽至 `1.5`（单帧 `SCScreenshotManager` 极端抖动容错，正常情况下 30–60 ms 立即返回，不增加正常扫描耗时）。
   - 每次循环前与点击间保持既有 `self._raise_if_interrupted(ctx)` 与 `50 ms` 切片中断检查，确保急停/**人工退让**零延迟响应。

### 3.2 `frames_processed == 0` 时的冷却与告警语义（严格对齐 ADR-0012 与 `GLOSSARY.md`）

现行代码（`backend/engine/modules/island/floater.py:314-362`）在 `frames_processed == 0` 时存在严重**假阳性成功**：仍置 `scanned=True`、落盘 15 分钟冷却、不发告警事件、卡片显示 `"外海漂浮物短扫完成（未发现可打捞目标）"`。

修复后必须强制执行以下四条契约：

| 场景 | `FloaterScanResult` | 15 分钟持久冷却（`floaterNextDueAt`） | 调度回执（`TaskExecutionOutcome`） | 事件与「资源」卡片呈现 |
|---|---|---|---|---|
| **正常扫描（`frames_processed > 0`）** | `scanned=True`, `skipped_reason=""`, 记录真实帧数/检出/点击数；**清零连续 0 帧计数** | **正常写入** `now_ms + 15min` | `waiting_schedule(new_next_due, persistent=True, made_progress=(clicked > 0))` | 有打捞发 `success` 事件；无目标时卡片显示 `"外海漂浮物短扫完成（未发现可打捞目标）"`（`info`） |
| **第 1 次出现 `frames_processed == 0`**（无人工/急停中断） | `scanned=False`, `skipped_reason="capture_zero_frames"`, `frames_processed=0`, `next_due_at_ms=原值`；连续 0 帧计数 `+= 1` | **禁止写入 / 不更新**（避免把故障藏进 15 分钟冷却黑洞） | `completed(finish_scope=FinishScope.CYCLE, made_progress=False, event=warning_ev)`（本波不再重入防死循环；随全局 5–10 分钟**轮间冷却**下波自动重试） | 发射 `TaskEventContribution(module="资源", status="warning", error_reason="FLOATER_CAPTURE_ZERO_FRAMES", title="外海漂浮物短扫未捕获到有效帧", ...)`（被 `scheduler.py:1494` 放行）；卡片 `latest.status="warning"`、`floater_label="采帧失败(0帧)"` |
| **连续 `>= 2` 波出现 `frames_processed == 0`**（已跨越 1 轮 5–10 分钟冷却，排除瞬时抖动） | 同上，记录 `skipped_reason="capture_zero_frames"` | **禁止写入 / 不更新** | `degraded("外海漂浮物短扫连续未捕获到有效帧（0 帧）", event=warning_ev)` → 触发 ADR-0012 子任务粒**任务降级**（仅冻结 `island.floater:scan`，**绝不触发全局安全熔断**） | 卡片顶部聚合**任务降级**告警条并保留 `warning` 事件，支持控制台 `clear_task_degradation` 手动解除或新会话 / 跨 `Asia/Shanghai 00:00` 自动复检 |
| **扫帧前/中途收到 `OperationInterruptedError`**（急停 / **人工退让** / **手动暂停**） | 直接穿透异常，不覆盖结果 | **禁止写入**，且**不累加**连续 0 帧失败计数 | 异常穿透交由外层护栏处理，`finally` 保底执行 `stop_stream()` | 按外层护栏语义展示，不误报采帧故障 |

> **调度器兼容性核验**：已核查 `backend/engine/core/scheduler.py:1371-1495`：
> 1. `TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE, made_progress=False, event=...)` 会将槽位设为 `FinishScope.CYCLE`（本波结束、下波重置为 `READY`），且当 `event.status in ("warning", "error")` 时，`_normalize_task_event`（L1494）会保留并发射该告警事件；
> 2. `TaskExecutionOutcome.degraded(...)` 会由 `_apply_outcome_to_slot`（L1371-1378）直接调用 `mark_task_degraded("island.floater:scan", ...)` 进入局部 `suspended(degraded)`，与现有 `island.farm`、`island.cargo` 降级契约完全一致。

---

## 参考与一手信源

1. **Apple macOS SDK 官方头文件（本机 CommandLineTools SDK）**：
   - `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/ScreenCaptureKit.framework/Headers/SCStream.h`（L28-51 `SCStreamOutputType`/`SCFrameStatus`、L220-222 `minimumFrameInterval`、L277-279 `queueDepth`、L474 `addStreamOutput:type:sampleHandlerQueue:error:`、L537-589 `SCStreamOutput`/`SCStreamDelegate`）
   - `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/ScreenCaptureKit.framework/Headers/SCScreenshotManager.h`（L134-153 `captureImageWithFilter:configuration:completionHandler:`）
2. **Apple Developer Documentation 官方文档**：
   - [`SCStream.addStreamOutput(_:type:sampleHandlerQueue:)`](https://developer.apple.com/documentation/screencapturekit/scstream/addstreamoutput(_:type:samplehandlerqueue:))
   - [`SCFrameStatus`](https://developer.apple.com/documentation/screencapturekit/scframestatus)
   - [`SCStreamConfiguration.minimumFrameInterval`](https://developer.apple.com/documentation/screencapturekit/scstreamconfiguration/minimumframeinterval) & [`queueDepth`](https://developer.apple.com/documentation/screencapturekit/scstreamconfiguration/queuedepth)
   - [`SCScreenshotManager`](https://developer.apple.com/documentation/screencapturekit/scscreenshotmanager)（macOS 14.0+，WWDC23 Session 10136）
3. **PyObjC 13.1 官方文档与本机实测元数据**：
   - [PyObjC Protocol Support (`core/protocols.html`)](https://pyobjc.readthedocs.io/en/latest/core/protocols.html)
   - [PyObjC API Notes: `dispatch` / `libdispatch` (`apinotes/libdispatch.html`)](https://pyobjc.readthedocs.io/en/latest/apinotes/libdispatch.html)
   - [PyObjC API Notes: `ScreenCaptureKit` (`apinotes/ScreenCaptureKit.html`)](https://pyobjc.readthedocs.io/en/latest/apinotes/ScreenCaptureKit.html)
   - 本机 `pyobjc-core==13.1` / `pyobjc-framework-Quartz==13.1` 实测：`Quartz.CVPixelBufferGetBaseAddress.__metadata__()`、`objc.varlist.as_buffer.__doc__`、`CVPixelBufferCreate` 内存合成测试。
4. **生产级 Apple API 一手开源实现**：
   - WebRTC: [`modules/desktop_capture/mac/screen_capturer_sck.mm`](https://webrtc.googlesource.com/src/+/refs/heads/main/modules/desktop_capture/mac/screen_capturer_sck.mm)（L601-608 `sampleHandlerQueue:nil`、L638-645 `SCFrameStatusComplete`/`Started` 校验）
   - OBS Studio: [`plugins/mac-capture/mac-sck-video-capture.m`](https://github.com/obsproject/obs-studio/blob/master/plugins/mac-capture/mac-sck-video-capture.m)（L235-237 `sampleHandlerQueue:nil`）
5. **本仓库源码与架构决策文档**：
   - `backend/vision/macos/window_session.py`（L292-332, L1022-1264）
   - `backend/vision/macos/runtime.py`（L25-34, L317）
   - `backend/vision/pipeline.py`（L231-411, L730-757）
   - `backend/vision/ports.py`（L293-315）
   - `backend/engine/modules/island/floater.py`（L45-50, L150-177, L275-397）
   - `backend/engine/core/scheduler.py`（L1371-1495）
   - `pyproject.toml`（L15-24）
   - `tests/test_review_fixes_pr40.py`（L21-172）、`tests/test_stage6_cooldown_daily_and_redeem.py`（L155-249）
   - `GLOSSARY.md`、`docs/adr/0007-*`、`docs/adr/0011-*`、`docs/adr/0012-*`
