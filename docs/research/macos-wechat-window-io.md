# macOS WeChat.app 小游戏窗口捕获、Retina 坐标映射与键鼠/全局热键注入调研报告

- **关联工单**：[调研 macOS WeChat.app 小游戏窗口捕获、Retina 坐标映射与键鼠/全局热键注入方案](https://github.com/jiangdaolia/fkssj_scripts/issues/2)（隶属主地图 Issue #1）
- **实测基准环境**：
  - 操作系统：`macOS 27.0.1`（Build `26A434`，Darwin Kernel `27.0.0` `arm64` Apple Silicon）
  - 系统 SDK：`/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`（`CanonicalName: macosx26.5`）
  - Python 运行时：`CPython 3.14.4`（`arm64`）+ `uv 0.11.32`
  - 目标宿主客户端：`/Applications/WeChat.app` `4.1.13`（Build `269602`）

---

## 一、执行摘要与推荐技术选型组合

针对微信小游戏《疯狂水世界》日常自动化（涵盖**生产建筑**收取与排产、**制作材料**在**库存上限**约束下的收取、**农作物**收割补种、海面**漂浮物**点击打捞、**拾荒**/**钓鱼**/**潜水**定时收取续派以及**经验收取**），经核查 Apple 一手 SDK 头文件、PyPI 官方元数据及本机只读实测，给出如下确定性选型决议：

| 能力维度 | 推荐主选方案 | 备选 / 协同方案 | 明确淘汰方案及原因 |
| :--- | :--- | :--- | :--- |
| **1. 窗口枚举与定位** | `ScreenCaptureKit.SCShareableContent`（标题与进程族匹配）+ `Quartz.CGWindowListCopyWindowInfo`（`< 1 ms` 同步几何与前台 Z 序遮挡校验） | — | 仅按单一 `com.tencent.xinWeChat` 过滤（会漏掉 `WeChatAppEx` / `WeApp` 独立小游戏进程窗口） |
| **2. 画面帧捕获** | **`pyobjc-framework-ScreenCaptureKit` (`13.1`)**：常规状态巡检用 `SCScreenshotManager` 按需单帧捕获（`~15–35 ms`）；高频动态**漂浮物**扫描可选启用 `SCStream` 限帧流（5–10 FPS，最新帧读取 `< 3 ms`） | `SCScreenshotConfiguration`（macOS 26.0+ 原生无阴影原始分辨率配置） | `CGWindowListCreateImage`（macOS 14 废弃、**macOS 15.0 标记 `obsoleted=15.0`**，且在 macOS 15+ 触发周期性系统隐私复授权弹窗） |
| **3. Retina 坐标换算** | **全链路统一采用 Quartz 左上角逻辑点坐标系**；开启 `ignoreShadowsSingleWindow = True` 消除窗口阴影边框，通过 `s_x = W_px / W_pt, s_y = H_px / H_pt` 动态自校准缩放比 | `SCShareableContent.infoForFilter_(filter).pointPixelScale()` | 混用 `NSScreen.frame` 左下角原点坐标系（未翻转 Y 轴）、或误用 `CGDisplayPixelsWide` 计算缩放比（HiDPI 下返回逻辑点而非物理像素） |
| **4. 键鼠输入注入** | **前台可见模式 + `Quartz.CGEvent` (`CGEventCreateMouseEvent` + `CGEventPost`)**（单击、长按、`kCGEventLeftMouseDragged` 视口拖拽平移） | 执行前通过 `NSRunningApplication` 置顶窗口并做 Z 序遮挡门禁检测 | `CGEventPostToPid` 与 `AXUIElementPerformAction` **后台无焦点点击**（受限于 WMPF 多进程架构、AppKit 非焦点鼠标路由及 WebGL/Metal 单画布无 AX 子节点，架构上不可行） |
| **5. 全局急停热键** | **原生 `Quartz.CGEventTapCreate`（独立后台线程 `CFRunLoop`，仅比较虚拟键码 `keycode` + 修饰键 `flags`，含超时自动重激活）**；或主线程跑 `NSApplication` 事件循环时配合 **Carbon `RegisterEventHotKey`（`quickmachotkey`）** 双保险 | — | **`pynput` (`1.8.2`)**：后台线程调用非线程安全的 `TISCopyCurrentKeyboardInputSource`，在 Apple Silicon + Cocoa 宿主或中文输入法下易触发 `SIGTRAP` 崩溃 |
| **6. 必需 TCC 权限** | **屏幕录制（Screen Recording）** + **辅助功能（Accessibility）**（共 2 项；若使用 `kCGEventTapOptionListenOnly` 被动监听且未授辅助功能才需“输入监控”，已授辅助功能并用 `kCGEventTapOptionDefault` 或用 Carbon 热键则无需额外开启输入监控） | 启动阶段执行 `CGPreflightScreenCaptureAccess()` 与 `AXIsProcessTrusted()` 门禁自检 | 无权限静默盲跑（会导致窗口标题为 `None`、截图失败及鼠标事件被系统静默丢弃） |

---

## 二、分项深度调研与一手证据

### 1. 窗口枚举与帧捕获：`CGWindowListCreateImage` vs `ScreenCaptureKit`

#### 1.1 `CGWindowListCreateImage` 在 macOS 15 / 26 / 27 中的废弃与可用现状

1. **SDK 编译期状态（macOS 15.0 起正式标记 `obsoleted`）**：
   在本机 `MacOSX.sdk` 的 `CoreGraphics.framework/Headers/CGWindow.h`（第 223–224、271–283 行）中，Apple 定义了如下可用性宏：
   ```c
   #define SCREEN_CAPTURE_OBSOLETE(x,y,z) \
       __attribute__((availability(macos,introduced=x,deprecated=y,obsoleted=z,message="Please use ScreenCaptureKit instead.")));

   CG_EXTERN CGImageRef __nullable CGWindowListCreateImage(CGRect screenBounds,
       CGWindowListOption listOption, CGWindowID windowID,
       CGWindowImageOption imageOption)
       SCREEN_CAPTURE_OBSOLETE(10.5, 14.0, 15.0);
   ```
   - **结论**：`CGWindowListCreateImage` 与 `CGWindowListCreateImageFromArray` 自 **macOS 14.0 废弃（`deprecated=14.0`）**，自 **macOS 15.0 起正式淘汰（`obsoleted=15.0`）**。任何以 `-mmacosx-version-min=15.0`（或当前 SDK 默认部署目标 `26.5`）编译的原生 C/Objective-C/Swift 代码调用该 API 均会直接产生编译错误。
2. **Python 3.14 动态运行时实测现状与淘汰理由**：
   - 由于 `pyobjc-framework-Quartz==13.1` 发布的预编译 wheel 基于 `macosx_10_15_universal2` 构建并通过动态符号表绑定 `CoreGraphics`，本机 `macOS 27.0.1` + `Python 3.14.4` 实测 `Quartz.CGWindowListCreateImage` 的二进制符号仍未从系统动态库物理移除（对 `10x10` 逻辑区域调用在 2.0x Retina 屏上仍返回 `20x20` 的 `CGImage`）。
   - **但严禁将其作为自动化主方案**：
     1. Apple 已将其列入 `obsoleted=15.0`，后续系统小版本随时可对新进程返回 `NULL`；
     2. 在 macOS 15+（含 macOS 26/27）中，调用旧版 `CGWindowListCreateImage` 绕过系统选择器会触发 macOS 周期性（按月）弹出的“正在绕过系统专用窗口选择器访问屏幕”隐私复确认拦截；
     3. `CGWindowListCreateImage` 走 WindowServer 同步跨进程读回，单次耗时约 `15–40 ms` 且无法复用 GPU `IOSurface` 管线。
3. **`CGWindowListCopyWindowInfo` 仍为现行有效 API（未废弃）**：
   - 同一头文件 `CGWindow.h` 第 170–172 行声明：
     ```c
     CG_EXTERN CFArrayRef __nullable CGWindowListCopyWindowInfo(CGWindowListOption option,
         CGWindowID relativeToWindow) API_AVAILABLE(macos(10.5));
     ```
   - 该函数**没有任何废弃或淘汰标记**。本机无屏幕录制权限条件下实测：调用耗时 `< 1 ms`，可同步返回所有窗口的 `kCGWindowNumber`、`kCGWindowOwnerPID`、`kCGWindowOwnerName`、`kCGWindowLayer`、`kCGWindowBounds` 与 `kCGWindowIsOnscreen`（仅 `kCGWindowName` 窗口标题在未授予屏幕录制权限时被系统脱敏为 `None`）。非常适合在每次点击前做低开销的**窗口位置变更追踪与前台 Z 序遮挡校验**。

#### 1.2 `ScreenCaptureKit` 在 Python 3.14 `arm64` 下的包可用性与实测验证

1. **PyPI 官方 Python 3.14 预编译 Wheel 完备性**：
   通过查询 PyPI 官方 JSON API（`https://pypi.org/pypi/<package>/json`）并在本机 `Python 3.14.4 (arm64)` 下通过 `uv` 实测安装加载，`PyObjC 13.1` 已原生提供 CPython 3.14（含标准 ABI `cp314` 与自由线程 `cp314t`）的 `universal2` 预编译二进制包，零编译依赖：
   - `pyobjc-core==13.1`：`pyobjc_core-13.1-cp314-cp314-macosx_10_15_universal2.whl`
   - `pyobjc-framework-Cocoa==13.1`：`pyobjc_framework_cocoa-13.1-cp314-cp314-macosx_10_15_universal2.whl`
   - `pyobjc-framework-Quartz==13.1`：`pyobjc_framework_quartz-13.1-cp314-cp314-macosx_10_15_universal2.whl`
   - `pyobjc-framework-ScreenCaptureKit==13.1`：`pyobjc_framework_screencapturekit-13.1-cp314-cp314-macosx_10_15_universal2.whl`
   - `pyobjc-framework-ApplicationServices==13.1`：`pyobjc_framework_applicationservices-13.1-cp314-cp314-macosx_10_15_universal2.whl`
2. **PyObjC 异步 Completion Handler 线程行为实测**：
   在本机 `Python 3.14.4` 中实测调用 `SCShareableContent` 的 Objective-C block 异步接口：
   - `ScreenCaptureKit` 内部由 GCD 后台队列（Python 侧表现为 `Dummy-1` 线程）直接触发 `completionHandler` 回调，**不依赖主线程运行 `NSRunLoop`**。
   - 因此在普通同步 Python 自动化主循环中，可直接使用 `threading.Event().wait(timeout=...)` 将异步捕获封装为干净的同步调用，不会发生主线程死锁。
   - 本机已完整导出以下核心类与方法（见 `ScreenCaptureKit.framework/Headers/SCScreenshotManager.h` 与 `SCStream.h`）：
     - `SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_`（macOS 12.3+）
     - `SCShareableContent.infoForFilter_`（macOS 14.0+，直接读取 `pointPixelScale` 与 `contentRect`）
     - `SCContentFilter.alloc().initWithDesktopIndependentWindow_(sc_window)`（macOS 12.3+，独立窗口捕获，即使窗口被其他窗口遮挡也能从其独立 backing buffer 截出无遮挡画面；注意窗口不可最小化至程序坞）
     - `SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_`（macOS 14.0+）
     - `SCScreenshotManager.captureScreenshotWithFilter_configuration_completionHandler_` + `SCScreenshotConfiguration`（macOS 26.0+ 新增）
     - `SCStream` + `SCStreamConfiguration`（macOS 12.3+ 持续流式捕获）

#### 1.3 单帧按需捕获（`SCScreenshotManager`）vs 连续流式捕获（`SCStream`）对比

| 对比维度 | `SCScreenshotManager`（按需单帧） | `SCStream`（限帧持续流，如 5–10 FPS） |
| :--- | :--- | :--- |
| **单次获取画面延迟** | `~15–35 ms`（内部按次建立瞬时快照管线） | **`< 1–3 ms`**（后台回调持续更新最新 `CMSampleBuffer` / `CVPixelBuffer`，主循环零等待读取最新帧） |
| **空闲期资源开销** | **0**（两次动作间隔期零 GPU/CPU 占用） | 极低（通过 `minimumFrameInterval = CMTimeMake(1, 5)` 限频至 5 FPS，`queueDepth = 3`） |
| **菜单栏隐私指示器** | 仅捕获瞬间触发，不常驻 | 捕获流开启期间，macOS 菜单栏常驻紫色屏幕共享指示图标 |
| **适用《疯狂水世界》场景** | **生产建筑**队列巡检、**农作物**收割补种、**拾荒**/**钓鱼**/**潜水**定时收取、**经验收取**弹窗处理（0.5–2 Hz 足够） | 海面动态移动的**漂浮物**实时检测与低延迟点击打捞 |

- **工程建议**：封装统一的 `WindowFrameGrabber` 接口，默认使用 `SCScreenshotManager` 按需单帧捕获（简洁、无常驻流状态）；保留可选的 `SCStream`（`pixelFormat = kCVPixelFormatType_32BGRA`）上下文管理器供高频**漂浮物**打捞阶段按需开启。
- **`SCStreamConfiguration` 关键默认宽高陷阱（必读）**：
  根据 `SCStream.h` 第 210–217 行注释，`SCStreamConfiguration.width` 与 `height` **默认固定为 `1920 × 1080`**！若不显式设置为 `round(contentRect.width * pointPixelScale)` 与 `round(contentRect.height * pointPixelScale)`，捕获竖屏或非 16:9 的小游戏窗口时会被强制缩放或留黑边，直接破坏像素到点击坐标的比例关系。同时必须显式设置：
  - `config.setShowsCursor_(False)`（避免鼠标指针遮挡模板匹配特征）
  - `config.setIgnoreShadowsSingleWindow_(True)`（macOS 14.0+，剥离 macOS 窗口四周不对称阴影留白，使截图边界与 `SCWindow.frame` 严格 1:1 对齐）
  - `config.setCaptureResolution_(ScreenCaptureKit.SCCaptureResolutionBest)`（获取原生 Retina 物理像素分辨率）

#### 1.4 本机 `WeChat.app`（4.1.13）小游戏多进程与双生窗口架构发现

对本机 `/Applications/WeChat.app` 包结构与活跃进程树进行只读探测，查明现代 macOS 微信（4.x）并非由主进程直接渲染小游戏，而是内置了基于 Chromium 的 **WMPF（WeChat Mini-Program Framework）多进程架构**：

1. **三层 Bundle 与进程族**：
   - 微信主客户端：`/Applications/WeChat.app`（`CFBundleIdentifier = com.tencent.xinWeChat`，`localizedName = "微信"`）
   - WMPF 宿主进程：`/Applications/WeChat.app/Contents/MacOS/WeChatAppEx.app`（`CFBundleIdentifier = com.tencent.flue.WeChatAppEx`，`WMPFMainBundle = true`，`kCGWindowOwnerName` 同样显示为 `"微信"`）
   - 小程序/小游戏独立实例与渲染进程：`.../WeChatAppEx Framework.framework/Versions/C/Helpers/WeApp.app`（`CFBundleIdentifier = com.tencent.flue.WeApp`，`localizedName = "小程序"`，启动参数携带 `--wmpf-render-type=4 --wmpf-appid=...`）及 `WeChatAppEx Helper (GPU).app`（搭载 `libEGL.dylib` + `libGLESv2.dylib` ANGLE Metal 渲染层）。
2. **窗口表特征与定位规则**：
   本机通过 `CGWindowListCopyWindowInfo` 实测观察到，`WeChat` 主进程与 `WeChatAppEx` 进程会创建**坐标与尺寸完全重合的同位置 `layer == 0` 窗口对**（例如主进程 `pid=76506` 与扩展宿主 `pid=76513` 同时持有相同的 `bounds`），同时主进程还存在若干 `Height = 30.0, Width = 1920.0` 的辅助条窗口及 `layer = 8 / 21` 浮层。
   因此，**定位《疯狂水世界》小游戏独立子窗口的精确过滤准则**应为：
   1. **进程族白名单**：匹配 `owningApplication.bundleIdentifier` 属于 `{"com.tencent.xinWeChat", "com.tencent.flue.WeChatAppEx", "com.tencent.flue.WeApp"}`（或进程树父进程为 `WeChat`）；
   2. **层级与尺寸过滤**：限定 `windowLayer == 0`（标准应用窗口层）、`isOnScreen == True` 且 `frame.width >= 300 and frame.height >= 300`（剔除顶部状态辅助条与悬浮气泡）；
   3. **标题精确匹配与同框窗口择优**：在授予屏幕录制权限后，优先匹配 `SCWindow.title`（或 `kCGWindowName`）包含 `"疯狂水世界"` 的窗口；若存在 `WeChat` 与 `WeChatAppEx`/`WeApp` 同 `frame` 叠合窗口对，优先选取携带小游戏标题或拥有实际渲染画面的 `SCWindow`（可在启动绑定时做一次非全透明/非纯色像素方差校验，或使用 `SCContentFilter(display:includingWindows:)` 包含该同框窗口对）。

---

### 2. Retina / HiDPI 坐标转换：物理像素与 `CGEvent` 逻辑坐标点精确换算

#### 2.1 三套坐标系的原点方向与常见陷阱

| 坐标系 / API | 原点 `(0, 0)` 位置 | Y 轴正方向 | 单位 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **截图图像数组（`CGImage` / NumPy / OpenCV）** | 截图**左上角** | **向下 (`+Y` down)** | **物理像素 (`px`)** | 形状为 `(H_px, W_px, 4)`，像素坐标记为 `(u_px, v_px)` |
| **Quartz 全局桌面（`CGEvent` / `SCWindow.frame` / `kCGWindowBounds` / `CGDisplayBounds`）** | **主显示器左上角** | **向下 (`+Y` down)** | **逻辑点 (`pt`)** | 副屏位于主屏左侧或上方时，`X` 或 `Y` 为**负数** |
| **AppKit 屏幕（`NSScreen.frame` / `NSWindow.frame`）** | **主显示器左下角** | **向上 (`+Y` up)** | **逻辑点 (`pt`)** | **高危陷阱**：与 `CGEvent` Y 轴相反，换算需做 `Y_quartz = H_main_pt - Y_appkit - H_rect` |

- **核心设计原则**：全链路（窗口定位 `SCWindow.frame` / `kCGWindowBounds` -> 图像识别 `(u_px, v_px)` -> 鼠标注入 `CGEventCreateMouseEvent`）**全部停留在 Quartz 左上角坐标系**，完全不经过 `NSScreen.frame` 转换坐标，从根源上杜绝主副屏 Y 轴翻转错误。
- **`CGDisplayPixelsWide` 缩放比陷阱（本机实测证实）**：
  在本机 4K 显示器开启 HiDPI 2.0x 缩放（“看起来像 1920×1080”）环境下实测：
  - `NSScreen.backingScaleFactor()` = `2.0`
  - `SCShareableContent.infoForFilter_(filter).pointPixelScale()` = `2.0`
  - `CGDisplayModeGetPixelWidth(mode)` = `3840`（真实物理像素），`CGDisplayModeGetWidth(mode)` = `1920`（逻辑点）
  - **但 `Quartz.CGDisplayPixelsWide(displayID)` 返回的是 `1920`（逻辑点）而非 `3840`！** 若误用 `CGDisplayPixelsWide(id) / CGDisplayBounds(id).size.width` 计算缩放因子，在 Retina 屏上会错误得出 `1.0`，导致所有点击位置向左上角偏移 50%。

#### 2.2 精确坐标换算公式（兼容主副屏异构 DPI 与标题栏偏移）

设目标小游戏窗口在 Quartz 全局逻辑坐标系下的当前几何矩形（由 `SCWindow.frame` 或点击前实时查询 `kCGWindowBounds` 获得）为：

$$\text{WindowRect}_{\text{pt}} = (X_{\text{win}},\ Y_{\text{win}},\ W_{\text{win}},\ H_{\text{win}})$$

开启无阴影整窗捕获（`ignoreShadowsSingleWindow = True`）后，设实际截得的 `CGImage` 物理像素尺寸为 $(W_{\text{px}}, H_{\text{px}})$。

1. **自校准动态缩放因子 $(s_x, s_y)$**：
   直接由当帧图像物理像素尺寸与窗口逻辑尺寸求比（天然兼容主屏 `2.0x` Retina、副屏 `1.0x` 普通屏，以及运行中途将窗口拖到另一台显示器）：
   $$s_x = \frac{W_{\text{px}}}{W_{\text{win}}}, \qquad s_y = \frac{H_{\text{px}}}{H_{\text{win}}}$$
   *(在标准 Retina 屏上 $s_x = s_y = \text{pointPixelScale} = 2.0$；普通外接屏上 $s_x = s_y = 1.0$。)*

2. **情形 A：基于无阴影整窗截图直接识别（推荐，标题栏偏移自动抵消）**
   由于整窗截图包含了顶部窗口标题栏，截图左上角 `(0, 0)` 与窗口逻辑左上角 `(X_win, Y_win)` 严格重合。图像识别在整窗截图中定位到的目标中心物理像素 $(u_{\text{px}}, v_{\text{px}})$ 换算为 `CGEvent` 全局逻辑坐标 $(X_{\text{event}}, Y_{\text{event}})$ 的精确公式为：
   $$X_{\text{event}} = X_{\text{win}} + \frac{u_{\text{px}}}{s_x}, \qquad Y_{\text{event}} = Y_{\text{win}} + \frac{v_{\text{px}}}{s_y}$$
   > **优势**：无需硬编码微信小游戏顶部标题栏高度（无论是 28 pt 标准栏还是 32–42 pt 自定义胶囊标题栏），标题栏在像素域与逻辑点域的偏移量严格相等并自动抵消。

3. **情形 B：基于裁剪后游戏画布（Canvas ROI）或归一化视口坐标 $(\hat{x}, \hat{y}) \in [0, 1]^2$ 点击**
   若视觉流水线先裁掉顶部标题栏（设标题栏逻辑高度为 $T_{\text{top}}$，对应物理像素高度 $v_{\text{top\_px}} = T_{\text{top}} \cdot s_y$；左右下内边距在现代无边框阴影剥离后均为 $0$），在裁剪后的纯游戏画布图像中识别到局部像素坐标 $(u_{\text{roi}}, v_{\text{roi}})$，或按画布归一化比例 $(\hat{x}, \hat{y})$ 点击固定 HUD 按钮/视口拖拽起点，则换算公式为：
   $$X_{\text{event}} = X_{\text{win}} + \frac{u_{\text{roi}}}{s_x}, \qquad Y_{\text{event}} = Y_{\text{win}} + T_{\text{top}} + \frac{v_{\text{roi}}}{s_y}$$
   或按归一化画布比例 $(\hat{x}, \hat{y})$：
   $$X_{\text{event}} = X_{\text{win}} + \hat{x} \cdot W_{\text{win}}, \qquad Y_{\text{event}} = Y_{\text{win}} + T_{\text{top}} + \hat{y} \cdot (H_{\text{win}} - T_{\text{top}})$$
   *(注：$T_{\text{top}}$ 可在初始化时通过检测整窗截图顶部标题栏纯色/分界线像素行 $v_{\text{top\_px}}$ 自动测出 $T_{\text{top}} = v_{\text{top\_px}} / s_y$，无需写死魔数。)*

---

### 3. 输入事件注入与焦点特性：前台 `Quartz.CGEvent` vs 后台无焦点可行性核查

#### 3.1 前台可见模式下的 `Quartz.CGEvent` 注入规范

依据 `CoreGraphics.framework/Headers/CGEvent.h` 与 `CGEventTypes.h`，在前台可见模式下使用 `Quartz.CGEvent` 驱动小游戏 WebGL/Canvas 视图具有极高可靠性，但需遵守以下贴合游戏引擎帧循环的事件时序：

1. **前置激活与遮挡校验**：
   - 每次注入动作序列前，用 `CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID)` 校验目标点击点 `(X_event, Y_event)` 所在的最顶层 `layer == 0` 窗口确属微信小游戏进程族；若小游戏不在前台，通过 `NSRunningApplication.runningApplicationWithProcessIdentifier_(pid).activateWithOptions_(NSApplicationActivateAllWindows)` 激活并等待 `50–100 ms`。
2. **单击（Single Click）**：
   - 使用 `src = CGEventSourceCreate(kCGEventSourceStateHIDSystemState)` 创建独立事件源；
   - 先发送 `kCGEventMouseMoved` 至 `(X_event, Y_event)` 并短暂停顿 `8–15 ms`（让 Chromium/WebGL 画布更新指针悬停坐标）；
   - 发送 `kCGEventLeftMouseDown`，显式设置 `CGEventSetIntegerValueField(ev, kCGMouseEventClickState, 1)`；
   - **按压保持 `35–65 ms`**（小游戏渲染循环通常为 60 FPS = `16.7 ms/帧`，0 延迟瞬发 Down+Up 可能落在同一渲染帧内被游戏引擎漏检）；
   - 发送 `kCGEventLeftMouseUp`（同样设置 `kCGMouseEventClickState = 1`），通过 `CGEventPost(kCGHIDEventTap, ev)`（或 `kCGSessionEventTap`）投递。
3. **长按（Long Press）**：
   - 在 `kCGEventLeftMouseDown` 与 `kCGEventLeftMouseUp` 之间保持按压指定时长（如 `600–1000 ms`）。
4. **拖拽平移基地视口（Viewport Drag / Pan，用于切换海面、农田与生产建筑区域）**：
   - **关键事件类型约束**：按住左键移动期间，中间插值步**必须发送 `kCGEventLeftMouseDragged`（`CGEventTypes.h` 第 112 行），绝不能发送 `kCGEventMouseMoved`**，否则 AppKit/Chromium 不会将其转换为拖动手势（`pointermove` with `buttons=1` / `touchmove`）；
   - 建议拆分为 `15–25` 个缓动插值步（总耗时 `250–400 ms`），每步同步写入 `kCGMouseEventDeltaX` 与 `kCGMouseEventDeltaY`；
   - **消除惯性滑行关键技巧**：到达终点坐标后，**先在终点静止悬停按住 `50–80 ms` 再发送 `kCGEventLeftMouseUp`**，可将游戏相机的松手惯性速度归零，确保基地视口平移距离精确可复现。

#### 3.2 `CGEventPostToPid` 与 Accessibility API 后台无焦点点击可行性结论：**不可行**

经核查 Apple SDK 文档、Chromium/AppKit 事件分发机制与本机 `WeChat.app` 4.1.13 架构，**对微信小游戏实施后台无焦点点击在技术原理上不可行**，事实依据如下：

1. **`CGEventPostToPid` 对非焦点 Chromium/WMPF 鼠标点击失效**：
   - `CGEventPostToPid(pid, event)`（`CGEvent.h` 第 372 行）绕过 macOS `WindowServer` 的屏幕命中测试（Hit-Testing），直接将原始事件写入单一目标 PID 的 Mach 端口。这虽可用于向部分后台原生应用发送**键盘按键**，但对**鼠标点击**存在双重阻断：
     - **多进程拆分阻断**：如 1.4 节实测，微信小游戏跨 `WeChat`（主壳）、`WeChatAppEx`（WMPF Browser 进程）、`WeApp`（Renderer/AppShim）与 `Helper (GPU)` 协同工作，绕过 `WindowServer` 投递的裸 `CGEvent` 缺失 `WindowServer` 填充的窗口上下文元数据；
     - **AppKit / Chromium 焦点与光标位置校验**：Chromium 的 `RenderWidgetHostViewCocoa` 在处理鼠标点击时会校验窗口焦点状态与系统真实鼠标位置（`[NSEvent mouseLocation]`）。当窗口处于后台非激活状态时，投递的 `LeftMouseDown` 要么被吞没/仅触发窗口抢夺前台焦点（破坏“后台无感”前提），要么因系统真实光标不在窗口内而导致坐标映射错乱。
2. **Accessibility API (`AXUIElement`) 对小游戏画布内部元素完全不可见**：
   - 本机核查 `WeChatAppEx Framework.framework/Versions/C/Libraries/` 证实，小游戏通过 `libEGL.dylib` + `libGLESv2.dylib`（ANGLE -> Metal）将整幅游戏画面直接光栅化在单一 `<canvas>` GPU 纹理表面上。
   - 游戏内的**生产建筑**、**农作物**、**漂浮物**、**拾荒**/**钓鱼**/**潜水**设施及各类领奖按钮均为游戏引擎自绘像素，**不存在任何独立的 Cocoa `NSView` 或 DOM 无障碍子节点**，且 `AXUIElementPerformAction(element, kAXPressAction)`（`AXUIElement.h` 第 331 行）仅针对语义对象触发动作，不支持传入 `(x, y)` 坐标点击。
3. **工程架构决策**：
   - 自动化执行期（需要点击/拖拽时）**必须采用前台可见模式（`Quartz.CGEventPost`）**，不再在后台无焦点点击上消耗试错成本；
   - 但由于 `ScreenCaptureKit` 支持对“未最小化、仅被其他窗口遮挡在后方”的独立窗口（`initWithDesktopIndependentWindow:`）进行无遮挡静默截图，未来若做“后台静默倒计时监控 -> 到点提示用户或短暂切回前台执行一轮收菜”的半后台调度则是完全可行的。

---

### 4. 全局急停热键与 macOS TCC 系统权限清单

#### 4.1 Python 3.14 `arm64` 下三种全局热键方案对比与实测

| 方案 | Python 3.14 `arm64` 兼容性 | 底层机制 | 额外 TCC 权限要求 | 稳定性与风险评估 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 原生 `Quartz.CGEventTapCreate`（纯 PyObjC）** | **原生支持**（`pyobjc-framework-Quartz==13.1`） | 独立后台守护线程运行 `CFRunLoop`，回调中仅读取整型 `kCGKeyboardEventKeycode` 与 `CGEventGetFlags` | 复用脚本已必需的**辅助功能**（`kCGEventTapOptionDefault`，可拦截吞掉热键）或**输入监控**（`ListenOnly`） | **高可靠**：完全不调用 `TextInputSources` 字符翻译 API，兼容中文输入法与任意线程；需处理 `kCGEventTapDisabledByTimeout` 自动重启用 | **推荐主选（CLI 纯后台线程模型最简）** |
| **B. Carbon `RegisterEventHotKey`（`quickmachotkey==2025.7.28` 或 PyObjC 直调 `HIToolbox`）** | **实测通过**（纯 Python + PyObjC 动态桥接 `HIToolbox.framework`，本机 `OSStatus=0`） | 向 WindowServer 注册精确全局热键组合（如 `⌃⌥⌘F12`），按键时由系统派发 `kEventHotKeyPressed` | **零 TCC 权限**（本机无任何 TCC 授权下实测注册/注销均返回 `noErr = 0`） | 无超时断连风险、由系统级直接吞掉热键；**但要求主线程泵送 AppKit/HIToolbox 事件循环（`NSApplication` / `AppHelper.runEventLoop`）** | **推荐并列/GUI 模式主选** |
| **C. `pynput` (`1.8.2`)** | Wheel 可安装，但**运行时存在致命线程崩溃隐患** | 后台线程 `CGEventTap` + `ctypes` 调 Carbon `TISCopyCurrentKeyboardInputSource` | 辅助功能 / 输入监控 | **高危**：违反 Apple `TextInputSources.h` 主线程约束，在 Apple Silicon + Cocoa 进程或中文输入法下易触发 `SIGTRAP` (`Trace/BPT trap: 5`) | **明确淘汰** |

- **淘汰 `pynput` 的一手源码与 SDK 证据**：
  1. 本机检视 `pynput 1.8.2` 源码 `pynput/_util/darwin.py` 证实，`keyboard.Listener._run()` 在后台 `threading.Thread` 启动时无条件执行 `with keycode_context():`，内部调用 `CarbonExtra.TISCopyCurrentKeyboardInputSource()` 与 `TISGetInputSourceProperty(..., kTISPropertyUnicodeKeyLayoutData)`。
  2. 本机 `MacOSX.sdk` 的 `HIToolbox.framework/Headers/TextInputSources.h` 第 103–106 行明确警告：
     > `Mac OS X threading: TextInputSources API is not thread safe. If you are a UI application, you must call TextInputSources API on the main thread.`
  3. 一旦同一 Python 进程加载了 `Cocoa` / `ScreenCaptureKit`（使进程注册为 UI 客户端）或系统当前处于中文拼音等复杂输入法状态，后台线程调用 `TISCopyCurrentKeyboardInputSource` 即可能在 `arm64` 上触发主队列断言 `SIGTRAP` 崩溃或空指针异常。
- **原生 `Quartz.CGEventTapCreate` 急停实现要点**：
  - 在独立 `daemon=True` 线程中创建 `CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap, kCGEventTapOptionDefault, CGEventMaskBit(kCGEventKeyDown), callback, None)`；
  - 回调中**严禁做任何键盘布局字符转换**，仅做整数位运算：例如检测 `keycode == kVK_F12 (0x6F)`（或 `kVK_Escape (0x35)`）且修饰键掩码包含指定组合（如 `⌃⌥`），命中即置位全局 `stop_event.set()` 并返回 `None` 吞掉该按键；
  - 必须处理超时恢复（`CGEventTypes.h` 第 130 行）：当 `event_type in (kCGEventTapDisabledByTimeout, kCGEventTapDisabledByUserInput)` 时，立即调用 `Quartz.CGEventTapEnable(tap, True)` 防止 Python 偶发停顿导致热键失效。

#### 4.2 macOS TCC 权限清单与启动自检（Preflight）机制

在终端（如 `Terminal.app`、`iTerm2.app`、编辑器内置终端或 Paseo 宿主终端）中通过 `uv run` 启动 Python 3.14 脚本时，**macOS TCC 权限归属于启动该脚本的终端/宿主 `.app` 应用**，而非裸 `python3.14` 二进制文件。

| 系统设置隐私权限项 | 系统 TCC 服务标识 | 用途（对应 API） | 是否必需 | 启动前只读自检 API（SDK 头文件依据） | 引导申请 API |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **屏幕与系统音频录制**（Screen Recording） | `kTCCServiceScreenCapture` | 1. `ScreenCaptureKit` 枚举并捕获小游戏窗口画面<br>2. `CGWindowListCopyWindowInfo` 读取未脱敏的窗口标题 `kCGWindowName` | **必需** | `Quartz.CGPreflightScreenCaptureAccess()`<br>（`CGWindow.h:295`） | `Quartz.CGRequestScreenCaptureAccess()`<br>（`CGWindow.h:298`） |
| **辅助功能**（Accessibility） | `kTCCServiceAccessibility` | 1. `Quartz.CGEventPost` 前台鼠标点击与拖拽注入<br>2. `Quartz.CGEventTapCreate(..., kCGEventTapOptionDefault, ...)` 主动式全局急停热键监听<br>3. `NSRunningApplication` / `AXUIElement` 窗口置顶辅助 | **必需** | `HIServices.AXIsProcessTrusted()`<br>（`AXUIElement.h:67`） | `HIServices.AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})`<br>（`AXUIElement.h:55`） |
| **输入监控**（Input Monitoring） | `kTCCServiceListenEvent` | 仅在使用被动式 `kCGEventTapOptionListenOnly` 且未授予辅助功能时需要 | **非必需**（已授“辅助功能”并使用 `kCGEventTapOptionDefault` 或 Carbon `RegisterEventHotKey` 时无需重复开启） | `Quartz.CGPreflightListenEventAccess()`<br>（`CGEvent.h:399`） | `Quartz.CGRequestListenEventAccess()`<br>（`CGEvent.h:402`） |

> **启动门禁规范建议**：脚本启动进入自动化循环前，必须先执行一次无副作用的 TCC Preflight 检查（`CGPreflightScreenCaptureAccess()` 与 `AXIsProcessTrusted()`）。若任一返回 `False`，立即打印当前宿主应用名称及“系统设置 -> 隐私与安全性 -> 屏幕录制 / 辅助功能”开启指引并安全退出，绝不在缺权限状态下盲跑点击循环。

---

## 三、最小参考架构骨架（Python 3.14 + PyObjC 13.1）

以下为综合上述结论的无第三方 C 扩展依赖（仅依赖 `pyobjc-framework-ScreenCaptureKit`、`pyobjc-framework-Quartz`、`pyobjc-framework-ApplicationServices`、`pyobjc-framework-Cocoa`）核心数据流示意：

```python
# 依赖（Python 3.14 arm64 已验证预编译 wheel）：
# pyobjc-framework-ScreenCaptureKit>=13.1
# pyobjc-framework-Quartz>=13.1
# pyobjc-framework-ApplicationServices>=13.1
# pyobjc-framework-Cocoa>=13.1

WECHAT_BUNDLE_IDS = frozenset({
    "com.tencent.xinWeChat",
    "com.tencent.flue.WeChatAppEx",
    "com.tencent.flue.WeApp",
})


def pixel_to_cgevent_point(
    u_px: float,
    v_px: float,
    win_frame_pt: tuple[float, float, float, float],
    img_size_px: tuple[int, int],
    roi_offset_pt: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """将无阴影窗口截图（或裁剪后画布 ROI）内的物理像素坐标换算为 Quartz CGEvent 全局逻辑点坐标。"""
    x_win, y_win, w_win, h_win = win_frame_pt
    w_px, h_px = img_size_px
    ox_pt, oy_pt = roi_offset_pt
    sx = w_px / (w_win - ox_pt)
    sy = h_px / (h_win - oy_pt)
    return (x_win + ox_pt + u_px / sx, y_win + oy_pt + v_px / sy)
```

---

## 四、一手参考来源清单

1. **Apple Developer Documentation — ScreenCaptureKit**：
   - `SCScreenshotManager`（macOS 14.0+ / macOS 26.0+）：https://developer.apple.com/documentation/screencapturekit/scscreenshotmanager
   - `SCShareableContent` & `SCShareableContentInfo`（`pointPixelScale` / `contentRect`）：https://developer.apple.com/documentation/screencapturekit/scshareablecontent
   - `SCContentFilter(desktopIndependentWindow:)`：https://developer.apple.com/documentation/screencapturekit/sccontentfilter/3944909-init
   - `SCStreamConfiguration`（默认 `1920x1080`、`ignoreShadowsSingleWindow`、`showsCursor`）：https://developer.apple.com/documentation/screencapturekit/scstreamconfiguration
2. **Apple Developer Documentation — Quartz / CoreGraphics & AppKit**：
   - `CGWindowListCreateImage`（Deprecated 14.0 / Obsoleted 15.0）：https://developer.apple.com/documentation/coregraphics/1454852-cgwindowlistcreateimage
   - `CGWindowListCopyWindowInfo`：https://developer.apple.com/documentation/coregraphics/1455137-cgwindowlistcopywindowinfo
   - `CGEventCreateMouseEvent`：https://developer.apple.com/documentation/coregraphics/1454356-cgeventcreatemouseevent
   - `CGEventPost` / `CGEventPostToPid`：https://developer.apple.com/documentation/coregraphics/1456527-cgeventpost
   - `CGEventTapCreate`：https://developer.apple.com/documentation/coregraphics/1454426-cgeventtapcreate
   - `NSScreen.backingScaleFactor`：https://developer.apple.com/documentation/appkit/nsscreen/1388389-backingscalefactor
3. **本机 macOS SDK 一手头文件（`/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`）**：
   - `System/Library/Frameworks/CoreGraphics.framework/Headers/CGWindow.h`（L170 `CGWindowListCopyWindowInfo`, L223 `SCREEN_CAPTURE_OBSOLETE(10.5,14.0,15.0)`, L271 `CGWindowListCreateImage`, L295 `CGPreflightScreenCaptureAccess`）
   - `System/Library/Frameworks/ScreenCaptureKit.framework/Headers/SCScreenshotManager.h` & `SCShareableContent.h` & `SCStream.h`
   - `System/Library/Frameworks/CoreGraphics.framework/Headers/CGEvent.h` & `CGEventTypes.h`（L112 `kCGEventLeftMouseDragged`, L130 `kCGEventTapDisabledByTimeout`, L148 `kCGMouseEventClickState`, L399 `CGPreflightListenEventAccess`, L405 `CGPreflightPostEventAccess`）
   - `System/Library/Frameworks/CoreGraphics.framework/Headers/CGDirectDisplay.h`（L121 `CGDisplayPixelsWide` vs L224 `CGDisplayModeGetPixelWidth`）
   - `System/Library/Frameworks/ApplicationServices.framework/Frameworks/HIServices.framework/Headers/AXUIElement.h` & `AXError.h`
   - `System/Library/Frameworks/Carbon.framework/Frameworks/HIToolbox.framework/Headers/CarbonEvents.h`（L15484 `RegisterEventHotKey`）& `TextInputSources.h`（L103–106 主线程安全约束）
4. **Python 3.14 `arm64` 包生态与源码（PyPI 官方元数据及源码检视）**：
   - `pyobjc-framework-ScreenCaptureKit`（`13.1`，支持 `cp314` / `cp314t` `universal2`）：https://pypi.org/project/pyobjc-framework-ScreenCaptureKit/
   - `pyobjc-framework-Quartz`（`13.1`）：https://pypi.org/project/pyobjc-framework-Quartz/
   - `pyobjc-framework-ApplicationServices`（`13.1`）：https://pypi.org/project/pyobjc-framework-ApplicationServices/
   - `quickmachotkey`（`2025.7.28`，纯 PyObjC Carbon HotKey 封装）：https://pypi.org/project/quickmachotkey/
   - `pynput`（`1.8.2`，检视 `pynput/_util/darwin.py` `keycode_context()`）：https://pypi.org/project/pynput/
5. **本机 `WeChat.app`（`4.1.13`）只读探测证据**：
   - `/Applications/WeChat.app/Contents/Info.plist`（`com.tencent.xinWeChat`）
   - `/Applications/WeChat.app/Contents/MacOS/WeChatAppEx.app/Contents/Info.plist`（`com.tencent.flue.WeChatAppEx`, `WMPFMainBundle = true`）
   - `.../WeChatAppEx Framework.framework/Versions/C/Helpers/WeApp.app/Contents/Info.plist`（`com.tencent.flue.WeApp`）及 `Libraries/libEGL.dylib`、`libGLESv2.dylib`
