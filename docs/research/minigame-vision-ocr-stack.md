# Python 端微信小游戏《疯狂水世界》视觉识别与轻量本地 OCR 选型调研

- **关联工单**：[调研 Python 端小游戏视觉识别（多尺度匹配、动态漂浮物检测与轻量本地中文/数字 OCR）选型](https://github.com/jiangdaolia/fkssj_scripts/issues/3)（归属主地图 [Issue #1](https://github.com/jiangdaolia/fkssj_scripts/issues/1)）
- **调研环境（本机一手实测）**：Apple Silicon `arm64`（macOS 27.0.1）、`cpython-3.14.4-macos-aarch64`、`uv 0.11.32`
- **核查时间**：2026-12-12

---

## 1. 核心决策结论（Executive Summary）

针对 Apple Silicon macOS + Python 3.14（`uv` 管理）环境下的《疯狂水世界》Canvas 画面感知需求，推荐采用 **「`opencv-python-headless` + `numpy` + `pyobjc-framework-Vision`」全预编译轻量原生技术栈**，无需编译任何 C/C++ 源码，亦无需携带数十兆第三方深度学习推理引擎与 OCR 模型权重：

| 感知场景 | 领域覆盖范围（对齐 `GLOSSARY.md`） | 首选技术方案 | 本机 Python 3.14 arm64 实测耗时 | 弃用/备选方案及原因 |
| :--- | :--- | :--- | :--- | :--- |
| **静态 UI 控件识别** | 弹窗关闭/确认按钮、底部导航、**拾荒** / **钓鱼** / **潜水** / **经验收取**固定界面入口 | 局部 ROI + 单尺度 `cv2.matchTemplate`（`TM_CCOEFF_NORMED`，启动时按窗口客户端宽度校准一次全局缩放比） | 单次 ROI `< 3 ms`（全屏 `750×1334` 灰度单尺度 `~13.3 ms`） | 无需特征点匹配或多尺度遍历，避免无谓算力消耗 |
| **半透明建筑/农田产出气泡** | 基地镜头轻微缩放（`±8%~10%`）下，**生产建筑**上方的**制作材料**待收取气泡、农田成熟**农作物**收割气泡 | **0.5x 降采样 5 尺度粗搜 + 局部 `96×96` 原图精搜**的中心核掩码 `cv2.TM_SQDIFF_NORMED`（配合 `np.nan_to_num` 防除零）；高对比轮廓图标备选 `Canny` 边缘无掩码多尺度 `TM_CCOEFF_NORMED` | 粗到精 5 尺度掩码匹配 **`25.18 ms`**（定位误差 `0 px`）；全图 Canny 5 尺度 **`62.45 ms`** | **弃用 `ORB`/`AKAZE`/`SIFT`**：`56×56` 卡通气泡默认 `ORB`/`AKAZE` 特征点为 `0`；**规避全图直接跑带 `mask` 的 `TM_CCOEFF_NORMED`**（5 尺度高达 `931.6 ms` 且平坦色块易出 `NaN`） |
| **水面动态目标检测** | 基地周边海面水波动画背景上缓慢漂移、可直接点击打捞的**漂浮物** | **海面水域静态多边形掩码 + HSV 水色/波峰高光反向剔除 + `connectedComponentsWithStats` 面积/长宽比过滤 + 局部轻量模板/色彩复核 + `cv2.dnn.NMSBoxes` 空间去重 + 漂移速度补偿时空冷却表（TTL `2.5~4.0s`）** | 水波粗筛 + 连通域 + `NMSBoxes` 仅 **`0.89 ms`/帧**（局部模板复核 `< 5 ms`） | **弃用纯帧差法 / `MOG2` 背景减除**：周期性水波与高光闪烁在本机 `750×800` 水域实测触发 **`176` 个伪前景框/帧**，且镜头微动即全屏雪崩 |
| **轻量本地中文与数字 OCR** | **库存上限**浮动提示/弹窗、**制作材料**容量与队列数字（如 `120/120`）、**拾荒**/**钓鱼**/**潜水**/**经验收取**剩余免费次数（如 `2/3`）及按钮文字 | **`pyobjc-framework-Vision`**（`VNRecognizeTextRequest` Revision 3，`Accurate` 级别 + `["zh-Hans", "en-US"]` + `usesLanguageCorrection=False`，内存 `RGBA -> CGImage` 零落盘直传，按需在局部裁剪 ROI 触发） | 进程冷启动 **`141.9 ms`**（系统 ANE 缓存就绪后），常驻单次裁剪均值 **`23.5~24.2 ms`**（p50 `22.2 ms`） | **备选 `rapidocr>=3.10` + `onnxruntime>=1.32`**：虽已有 `cp314` `arm64` Wheel，但完整流水线均值 `262.6 ms`（慢 10.9 倍）且引入 20 个依赖与 `~47.5 MiB` 体积；**严禁使用已停更的 `rapidocr-onnxruntime`（锁 `<3.13`）与无 `cp314` Wheel 的 `paddlepaddle`** |

---

## 2. Python 3.14 macOS arm64 预编译 Wheel 一手兼容性核查

通过直连 PyPI 官方 JSON API（`https://pypi.org/pypi/<package>/json`）与本机 `uv pip compile --python 3.14 --only-binary :all:`、临时虚拟环境实际拉取导入测试，各候选包在 `cpython-3.14.4-macos-aarch64` 下的真实二进制支持现状如下：

| Python 包名 | PyPI 最新版本（核查日） | `requires_python` | Python 3.14 macOS arm64 预编译 Wheel 文件名（大小） | `uv --only-binary :all:` 实测结论 |
| :--- | :--- | :--- | :--- | :--- |
| [`numpy`](https://pypi.org/pypi/numpy/json) | `2.5.5` (2026-11-15) | `>=3.12` | `numpy-2.5.5-cp314-cp314-macosx_14_0_arm64.whl`（另含 `macosx_11_0_arm64` 与自由线程 `cp314t`） | **原生就绪**：零编译直接安装运行 |
| [`opencv-python-headless`](https://pypi.org/pypi/opencv-python-headless/json) | `5.1.0.95` (2026-11-17) / `4.13.0.x` | `>=3.6` | `opencv_python_headless-5.1.0.95-cp37-abi3-macosx_15_0_arm64.whl` (`24.63 MiB`) | **原生就绪**：基于 CPython Stable ABI (`cp37-abi3`)，本机 Python 3.14.4 实测 `4.13.0` 与 `5.1.0` 均正常导入 |
| [`pyobjc-framework-Vision`](https://pypi.org/pypi/pyobjc-framework-Vision/json) | `13.1` (2026-11-24) | `>=3.11` | `pyobjc_framework_vision-13.1-cp314-cp314-macosx_10_15_universal2.whl` (`0.01 MiB`，连同 `pyobjc-core` / `Cocoa` / `Quartz` / `CoreML` 共 5 个包全部提供原生 `cp314` `universal2` Wheel) | **原生就绪**：总解析仅 5 个 PyObjC 包，复用 macOS 系统框架零模型体积 |
| [`onnxruntime`](https://pypi.org/pypi/onnxruntime/json) | `1.32.0` (2026-11-13) | `>=3.11` | `onnxruntime-1.32.0-cp314-cp314-macosx_14_0_arm64.whl` (`21.48 MiB`) | **原生就绪**：官方已发布 `cp314` `macosx_14_0_arm64` Wheel，本机实测 `ort.get_available_providers()` 含 `CoreMLExecutionProvider` 与 `CPUExecutionProvider` |
| [`rapidocr`](https://pypi.org/pypi/rapidocr/json) | `3.10.1` (2026-12-08) | `<4,>=3.8` | `rapidocr-3.10.1-py3-none-any.whl` (`26.03 MiB`，传递依赖 `shapely-2.2.0` 与 `pyclipper-1.4.0` 均已提供 `cp314` Wheel) | **可用但偏重**：`rapidocr` + `onnxruntime` 全栈共解析出 20 个包，安装包净下载体积约 `49+ MiB` |
| [`rapidocr-onnxruntime`](https://pypi.org/pypi/rapidocr-onnxruntime/json) | `1.4.4` (2025-01-17) | **`<3.13,>=3.6`** | `rapidocr_onnxruntime-1.4.4-py3-none-any.whl`（旧 1.x 分支，已停止维护并入 `rapidocr` v3） | **不兼容（严禁选用）**：元数据硬锁 `<3.13` 且强依赖带 GUI 的 `opencv-python`，在声明 `requires-python = ">=3.14"` 的 `uv` 工程中直接触发版本冲突 |
| [`paddlepaddle`](https://pypi.org/pypi/paddlepaddle/json) | `3.3.1` (2026-03-26) | 未声明上限 | 仅提供 `cp39` ~ `cp313` `macosx_11_0_arm64.whl`，**无 `cp314` Wheel** | **不可用**：Python 3.14 下无预编译包，无法直接安装 `PaddleOCR` 本地推理底座 |

> **工程约束提示**：务必统一依赖无头包 `opencv-python-headless`，禁止混装 `opencv-python`。后者在 macOS 下打包了 Cocoa HighGUI 动态库，与 `pyobjc-framework-Cocoa` / `Quartz` 同进程混用或在后台工作线程调用时极易引发 macOS 主线程 UI 事件循环断言冲突。

---

## 3. 静态/半静态 UI 与建筑产出气泡识别方案对比

### 3.1 适用目标拆分

1. **纯静态 HUD 与弹窗控件**（关闭 `×`、确认弹窗、底部入口、**拾荒** / **钓鱼** / **潜水**派遣面板按钮、**经验收取**领奖按钮）：
   - 控件相对于微信小游戏客户端视口的比例位置恒定，且自身不透明。
   - **最佳实践**：脚本附着小游戏窗口后，根据窗口客户区像素宽度 $W_{\text{client}}$ 与制作模板时的基准宽度 $W_{\text{ref}}$ 计算一次全局刚性缩放比 $s_0 = W_{\text{client}} / W_{\text{ref}}$，预先将静态 UI 模板按 $s_0$ 重采样缓存；运行时仅在对应局部 ROI（如右上角关闭区、底部按钮带）执行单尺度无掩码 `cv2.matchTemplate(roi_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)`，单次匹配耗时 `< 3 ms`。
2. **半静态基地场景气泡**（**生产建筑**制造完成后的**制作材料**待收取气泡、农田成熟**农作物**收割气泡）：
   - 存在两大干扰：① 玩家手动滚轮/触控板可能导致基地镜头存在轻微缩放漂移（如 `0.90x ~ 1.10x`）；② 气泡外圈通常带有半透明圆环或阴影羽化，叠加在不同**生产建筑**屋顶、农田或水面背景上时边缘像素会发生 Alpha 混合偏移。

### 3.2 特征点匹配 vs 多尺度/带掩码 `cv2.matchTemplate` 一手实测边界

基于 [OpenCV 官方 Template Matching 文档 (`cv::matchTemplate` / `cv::TemplateMatchModes`)](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html) 与本机 Python 3.14 `750×1334` 画布 + `56×56` 半透明气泡（中心 Alpha `0.78`、背景完全切换且叠加 `1.05x` 缩放）实测对比：

| 方案 | 本机 `750×1334` 5 尺度 (`0.92~1.08`) 耗时 | 缩放 + 换背景定位结果 | 工程边界与一手实测发现 |
| :--- | :--- | :--- | :--- |
| **特征点匹配（`ORB` / `AKAZE` / `SIFT`）** | 不适用（特征提取阶段即退化） | **失败 / 极不稳定** | **尺寸下限硬伤**：`56×56` 扁平卡通气泡图标缺乏自然图像高频角点，本机实测默认 `ORB` 与 `AKAZE` 检出关键点均为 **`0` 个**，`SIFT` 仅 **`11` 个**（强行调低 FAST 阈值虽能提取边缘点，但气泡外沿受背景透出干扰导致描述子误配率极高）。特征点匹配仅适用于 `>200×200` 的基地大地图锚点对齐，不适合小尺寸气泡。 |
| **全图原分辨率 BGR 5 尺度带掩码 `TM_CCOEFF_NORMED`** | **`931.62 ms`**（单尺度 `182.86 ms`） | **存在 `NaN` 崩溃隐患** | **两大实测陷阱**：① OpenCV 4.7+/5.1 虽已支持全部 6 种模式的 `mask` 参数，但带 `mask` 的 `TM_CCOEFF_NORMED` 需额外执行多通道掩码均值与方差交叉卷积，全图 5 尺度耗时近 1 秒；② 当窗口滑过游戏内大面积纯色平坦区域（局部方差为 0）时，归一化分母会产生 `NaN`/`Inf`（本机实测复现 `score=nan`），直接污染 `cv2.minMaxLoc`。 |
| **全图灰度 `Canny` 边缘 + 5 尺度无掩码 `TM_CCOEFF_NORMED`** | **`62.45 ms`**（限定基地 ROI 后 `< 20 ms`） | 成功（`score=0.8736`，误差 `1 px`） | `Canny(60, 150)` + `3×3` 高斯模糊松弛边缘后直接走**无掩码** FFT 快速相关路径，既剥离了半透明背景底色，又彻底规避了 `mask` 分母 `NaN` 问题；适合内部线条清晰的气泡与图标。 |
| **首选：粗到精（0.5x 灰度粗搜 + 局部 BGR 精搜）中心核掩码 `TM_SQDIFF_NORMED`** | **`25.18 ms`** | **精准命中**（`sqdiff=0.0045`，误差 `0 px`） | **最优平衡**：掩码仅保留气泡内部高不透明度图标核（裁掉外圈半透明羽化环）；先在 `0.5x` 缩放画布上跑 5 尺度 `TM_SQDIFF_NORMED` 粗定位（并锁定当前基地镜头实际缩放因子 $s^*$），再对峰值周围 `96×96` 原始 BGR 区域做一次精匹配，全程包裹 `np.nan_to_num(res, nan=1.0, posinf=1.0)`。一旦首帧锁死基地当前镜头缩放因子 $s^*$，后续巡检帧直接退化为单尺度 $s^*$ 匹配，耗时进一步压至 **`< 10 ms`**。 |

---

## 4. 水面动态漂浮物目标检测与防重复点击方案权衡

### 4.1 场景难点剖析

基地周边海面上的**漂浮物**（木箱、塑料、物资包等）具有三个显著视觉特征：
1. **非静止周期性动态背景**：海面持续播放水波纹平移、波峰白色高光闪烁与岸边浪花动画；
2. **慢速漂移与局部聚集**：**漂浮物**沿水流缓慢移动（或在拦截区附近缓速停滞），多个**漂浮物**可能紧邻出现；
3. **点击反馈存在动画滞后**：发出点击指令后，**漂浮物**往往播放 `0.5~2.0s` 的打捞表现或飞入收集动画才从画面消失，若每帧无状态重检会造成对同一目标的高频无效连点。

### 4.2 帧差/背景减除 vs HSV 水体反向分割 + 轻量复核 + 时空去重对比

基于 [OpenCV `cv::BackgroundSubtractorMOG2` 官方文档](https://docs.opencv.org/4.x/d7/df6/classcv_1_1BackgroundSubtractor.html) 与 [OpenCV `cv::dnn::NMSBoxes` 官方文档](https://docs.opencv.org/4.x/d6/d0f/group__dnn.html)，我们在本机 `750×800` 模拟水波高光动画水域 + 4 个缓速移动（含局部重叠）**漂浮物**序列上进行了实测验证：

| 方案维度 | 帧差法 (`absdiff`) / 背景减除 (`MOG2` / `KNN`) | HSV 水色与高光反向剔除 + 连通域 + 局部模板/色彩复核 + 空间/时间去重（推荐） |
| :--- | :--- | :--- |
| **抗水波与高光闪烁能力** | **极差**：波峰高光与正弦水纹在像素时间轴上呈非高斯双峰剧烈跳变；本机 25 帧预热后 `MOG2` 单帧仍爆出 **`176` 个伪前景连通域**（面积 `100~2500 px²`），完全淹没真实的 4 个**漂浮物** | **极强**：海面水体色相集中（青蓝区间 $H \in [85, 130]$），白色浪花/反光集中在低饱和高明度区（$S < 45, V > 200$）；通过 `cv2.inRange` 反向掩码剔除水色与高光后，本机实测仅保留真实非水体色块（`0` 个水波误报） |
| **对慢速/静止漂浮物的召回** | **差**：移动极慢或被拦截停滞的**漂浮物**在 `absdiff` 中仅剩断裂细边，在 `MOG2` 中几十帧后会被同化吸收进背景模型而漏检 | **高**：单帧静态颜色与纹理判别不依赖目标运动速度，无论**漂浮物**正在漂移还是静止堆积均可稳定召回 |
| **抗镜头微动与弹窗干扰** | **脆弱**：基地镜头一旦平移/缩放或弹出系统提示框，背景模型瞬间全局失效，需数十帧重新收敛 | **无状态鲁棒**：单帧空间掩码即算即得，弹窗关闭后下一帧立即恢复正常检测 |
| **单帧计算耗时（`750×800`）** | `0.84 ms`（但后续过滤 176 个伪框代价极高） | 粗筛 + `connectedComponentsWithStats` + `NMSBoxes` 仅 **`0.89 ms`**，对 `3~8` 个候选框做小窗口模板/直方图复核总计 **`< 5 ms`** |

### 4.3 推荐的四级流水线设计

1. **静态海面 ROI 多边形掩码**：预先将基地中央陆地建筑群（**生产建筑**、农田**农作物**、**拾荒**船、**钓鱼**椅、**潜水**船坞）及四周固定 HUD 全部置零遮罩，仅保留外围纯净海面区域，从源头杜绝误点建筑设施。
2. **HSV 反向水色/反光剔除 + 连通域几何过滤**：在海面 ROI 内剔除水体青蓝色相与高光白斑，经 `5×5` 形态学闭运算弥合内部纹理裂隙后，调用 `cv2.connectedComponentsWithStats` 仅保留面积与宽高比符合**漂浮物**物理尺寸的候选框 $[x, y, w, h]$。
3. **局部轻量特征复核 + `cv2.dnn.NMSBoxes` 空间去重**：仅在每个候选框裁剪区上执行已知**漂浮物**小模板匹配（或前景颜色直方图相似度校验）生成置信度得分 `score`，再调用 `cv2.dnn.NMSBoxes(bboxes, scores, score_threshold, nms_threshold=0.3)` 合并紧邻/重叠的**漂浮物**碎片框（本机实测将紧邻聚团目标稳定合并去重），每轮巡检按置信度最多点击 Top-$K$（建议 $K=3\sim 5$）个目标。
4. **时空运动补偿冷却表（Temporal Cooldown Tracker）**：
   - 维护内存队列 `recent_clicks: deque[tuple[float, float, float]]` 记录 `(x_click, y_click, timestamp)`，默认冷却生存期 `TTL = 3.0s`；
   - 若水面存在恒定方向洋流漂移（可通过连续两帧匹配点估算平均漂移速度矢量 $\vec{v} = (v_x, v_y)$，无显著定向流时取 $\vec{v} = (0, 0)$），对当前帧候选中心 $(x, y)$ 计算其与所有未过期历史点击预期位置 $(x_i + v_x(t - t_i), y_i + v_y(t - t_i))$ 的欧氏距离；凡距离小于抑制半径 $R_{\text{cool}}$（建议 `48~64 px`）者直接跳过点击，彻底消除打捞动画期间的重复点击。

---

## 5. 轻量级本地中文与数字 OCR 选型对比

### 5.1 核心识别诉求

小游戏自动化对 OCR 的调用集中在**低频、局部裁剪、短文本/数字**三类场景，而非整屏密集文档排版识别：
- **库存上限**状态识别：收取**制作材料**或向**生产建筑**排产时触发的居中浮动 Toast 或提示文字（如 `库存已达上限`、`仓库存储已满`）；
- 容量与配额数字识别：仓库容量、`120/120` 队列槽位，以及**拾荒** / **钓鱼** / **潜水** / **经验收取**试炼扫荡面板上的剩余免费次数（如 `剩余免费次数: 2/3`、`免费`）；
- 状态按钮文字核验：校验动态按钮当前处于 `一键收取`、`领取` 还是 `前往` / `加速` 状态。

### 5.2 Apple 原生 `Vision` vs `RapidOCR` + `onnxruntime` 一手实测对比

依据 [Apple Developer 官方文档 `VNRecognizeTextRequest`](https://developer.apple.com/documentation/vision/vnrecognizetextrequest)、[`VNRequestTextRecognitionLevel`](https://developer.apple.com/documentation/vision/vnrequesttextrecognitionlevel)、[ONNX Runtime 官方 `CoreMLExecutionProvider` 文档](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) 及 [RapidAI/RapidOCR 官方仓库](https://github.com/RapidAI/RapidOCR)，我们在本机 Python 3.14.4 (`arm64`) 下对典型深色底游戏 UI 裁剪图（`320×64`，含 `库存已达上限`、`制作材料 120/120`、`剩余免费次数: 2/3`、`一键收取`）进行了同场基准实测：

| 评估维度 | `pyobjc-framework-Vision` (`VNRecognizeTextRequest`) | `rapidocr==3.10.1` + `onnxruntime==1.32.0` |
| :--- | :--- | :--- |
| **Python 3.14 arm64 Wheel 状态** | 原生 `cp314` `universal2` Wheel（`13.1`），仅 5 个轻量 PyObjC 桥接包 | 原生 `cp314` `macosx_14_0_arm64` Wheel（`onnxruntime 1.32.0`）+ `rapidocr 3.10.1`（`py3-none-any`），**注意旧包 `rapidocr-onnxruntime 1.4.4` 锁 `<3.13` 已废弃** |
| **额外安装包与模型体积** | **`< 6 MiB`**（纯桥接层，模型内置于 macOS 系统框架） | **`~49+ MiB`**（`onnxruntime` `21.48 MiB` + `rapidocr` 内置 `PP-OCRv6_small` 模型 `26.03 MiB` + `shapely`/`pillow`/`omegaconf` 等共 20 个依赖包） |
| **简体中文 (`zh-Hans`) 支持边界** | **一手核实关键限制**：本机实查默认 `Revision 3` 下，**仅 `Accurate` 模式支持 `zh-Hans` / `zh-Hant`（共 33 种语言）**；`Fast` 模式仅支持 6 种拉丁语言（**中文列表为空**）。因此必须配置 `VNRequestTextRecognitionLevelAccurate` + `["zh-Hans", "en-US"]` | 默认内置 `PP-OCRv6_det_small.onnx` + `PP-OCRv6_rec_small.onnx`，原生支持中英数字混排 |
| **硬件加速机制** | macOS 系统级直调 Apple Silicon **ANE（神经网络引擎）/ GPU** | 默认走 `CPUExecutionProvider`（虽含 `CoreMLExecutionProvider`，但对动态变长宽度 CRNN 输入易触发算子回退与子图切分开销） |
| **首次启动耗时（本机实测）** | 系统 ANE 缓存就绪后的新 Python 进程首帧 **`141.90 ms`**（注：全新 macOS 版本首次触发系统 `ANECompilerService` 编译语言模型缓存时可能有一次性数十秒预编译，进程启动做一次预热即可） | 引擎初始化 `3.79 ms` + 首帧模型加载推理 **`382.46 ms`** |
| **常驻单次裁剪耗时（`320×64` 含检测+识别）** | **均值 `24.19 ms`（p50 `22.22 ms`，p95 `39.92 ms`）**；开启 `usesLanguageCorrection=True` 均值 `23.54 ms` | 完整流水线（`det + cls + rec`）**均值 `262.63 ms`（p50 `266.12 ms`）**，比 Apple Vision 慢 **10.9 倍**；仅在强制关闭检测（`use_det=False, use_cls=False`）输入严格单行文字框时纯 `rec` 均值可降至 **`3.90 ms`** |
| **本机短文本识别质量** | **4 组样本 100% 整行完整命中**：`库存已达上限`、`制作材料 120/120`、`剩余免费次数：2/3`（自动将半角冒号标准化为全角 `：`）、`一键收取` | 完整流水线开启 `det` 时易发生短词切分或重叠框：`库存已达上限` 被切为 `['库存已达', '上限']`，`一键收取` 输出 `['一', '一键收取']`；关闭 `det` 单行直喂时 4 组样本 100% 准确 |

### 5.3 OCR 最终选型与工程落地规范

1. **首选方案锁定 `pyobjc-framework-Vision`**：
   - 在本项目的 macOS Apple Silicon 运行环境中，`pyobjc-framework-Vision` 以近乎为零的依赖体积提供了 **`~24 ms`** 的端到端（自带文本行定位 + 中英数字识别）硬件加速推理能力，完美适配浮动位置不完全固定的**库存上限** Toast 提示、免费次数与按钮文字读取。
   - **架构解耦**：在代码层定义统一的 `TextRecognizer` 协议（输入 `np.ndarray` BGR 局部裁剪图，输出 `list[RecognizedSpan]`），默认注入 `AppleVisionRecognizer`；若未来确有跨 Linux/Windows 移植诉求，仅需新增一个 `RapidOCRRecognizer` 实现类而无需改动任何业务状态机。
2. **`AppleVisionRecognizer` 必守的四项实现细节**：
   - **强制使用 `Accurate` 级别**：必须显式设置 `request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)` 与 `request.setRecognitionLanguages_(["zh-Hans", "en-US"])`，严禁对中文提示切换 `Fast` 级别；
   - **默认关闭自然语言纠错**：设置 `request.setUsesLanguageCorrection_(False)`，防止语言模型将游戏内特定数值格式（如 `120/120`、`2/3`）或短促术语误纠为日常词汇；
   - **零磁盘 I/O 内存直传**：通过 `cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGBA)` + `Quartz.CGDataProviderCreateWithData` 在内存中直接构造 `CGImageRef` 传入 `VNImageRequestHandler`，避免每次 OCR 读写临时 PNG 文件；注意在 `performRequests_error_` 返回前保持底层 Python `bytes` 对象引用存活，防止悬垂指针；
   - **标点归一化与艺术描边预处理**：解析结果前统一做 `unicodedata.normalize("NFKC", text)`（将 Vision 输出的全角 `：`、`/` 归一为半角以便正则提取 `(\d+)\s*/\s*(\d+)`）；若个别小游戏炫彩描边数字直接识别置信度偏低，先对小裁剪框按文字主色做一次二值提取反色（黑字白底）再送入 Vision。

---

## 6. 推荐 `pyproject.toml` 视觉与 OCR 依赖基线

在 Python 3.14（`uv` 管理）工程中，视觉与 OCR 层仅需声明以下三个直接依赖即可获得 100% 预编译二进制安装体验：

```toml
requires-python = ">=3.14"
dependencies = [
    "numpy>=2.4,<3",
    "opencv-python-headless>=4.13",
    "pyobjc-framework-Vision>=13.1; sys_platform == 'darwin'",
]
```

---

## 7. 一手参考资料索引（Primary Sources）

1. **PyPI 官方包元数据与 Wheel 发布清单 JSON API**：
   - `numpy`：`https://pypi.org/pypi/numpy/json`
   - `opencv-python-headless`：`https://pypi.org/pypi/opencv-python-headless/json`
   - `pyobjc-framework-Vision`：`https://pypi.org/pypi/pyobjc-framework-Vision/json`
   - `onnxruntime`：`https://pypi.org/pypi/onnxruntime/json`
   - `rapidocr`（v3 统一包）：`https://pypi.org/pypi/rapidocr/json`
   - `rapidocr-onnxruntime`（旧版 1.x，停更于 `<3.13`）：`https://pypi.org/pypi/rapidocr-onnxruntime/json`
   - `paddlepaddle`：`https://pypi.org/pypi/paddlepaddle/json`
2. **Apple Developer Vision 框架官方文档**：
   - `VNRecognizeTextRequest`：`https://developer.apple.com/documentation/vision/vnrecognizetextrequest`
   - `VNRequestTextRecognitionLevel`（`accurate` vs `fast`）：`https://developer.apple.com/documentation/vision/vnrequesttextrecognitionlevel`
3. **OpenCV 官方算法参考文档**：
   - Object Detection (`cv::matchTemplate` & `cv::TemplateMatchModes` 掩码与公式规范)：`https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html`
   - Motion Analysis (`cv::BackgroundSubtractorMOG2`)：`https://docs.opencv.org/4.x/d7/df6/classcv_1_1BackgroundSubtractor.html`
   - DNN Non-Maximum Suppression (`cv::dnn::NMSBoxes`)：`https://docs.opencv.org/4.x/d6/d0f/group__dnn.html`
4. **ONNX Runtime & RapidOCR 官方文档**：
   - ONNX Runtime `CoreMLExecutionProvider`：`https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html`
   - RapidAI / RapidOCR 官方仓库：`https://github.com/RapidAI/RapidOCR`
