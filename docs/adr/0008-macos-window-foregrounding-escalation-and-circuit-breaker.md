# macOS 游戏窗口三级前置升级链与前置失败安全熔断边界

自 macOS 14 起系统废弃 `NSApplicationActivateIgnoringOtherApps` 并限制后台进程跨应用抢焦，单一 `NSRunningApplication.activateWithOptions_` + `AXRaise` 无法保证将微信小游戏《疯狂水世界》切至系统前台，而旧实现将前置失败归入禁用后台空闲恢复的**人工退让**又会导致无人操作时静默永久卡死。为此，**执行引擎**在获得合法接管授权（**启动缓冲**结束空闲 ≥ 3s，或**轮间冷却**/**托管休息**唤醒后后台空闲 ≥ 60s）时锁定三项边界：(1) 坚持严格前台门禁（`frontmostApplication` 为微信且小游戏窗口无 Z 序遮挡）；(2) `MacOSWindowSession.raise_window` 按「① 已前台短路 → `AXFrontmost=True` + `activateWithOptions_` + `AXRaise`/`AXMain` + `50ms` 短轮询（上限 `0.6s`）→ ② 系统级激活 `com.tencent.xinWeChat` 后立即 `AXRaise`/`AXMain` 压回微信主聊天窗 → ③ 仅当顶部 `44pt` 白色标题栏安全中段在**点击点级**无其他层-0 窗口遮挡时，发送带 `SCRIPT_EVENT_USER_DATA_TAG` 签名与脚本输入窗口期标记的模拟点击兜底」三级顺序前置；(3) 完整前置失败后最多短退避复试 1 次（`0.8s`；期间一旦检出非脚本人类键鼠活动立即让位于**人工退让**），两次全失败则以独立错误码 `WINDOW_FOREGROUND_FAILED` 触发**安全熔断**（置 `error`、复位开关、发送 macOS 系统通知），底层分层诊断记入 JSONL 轨迹与事件 `meta`，前端**托管控制台**与系统通知仅展示简明中文原因与引导。

## Considered Options

- **仅使用纯 OS/AX API 且禁止标题栏安全点击兜底**：在 macOS 14+/27 的后台进程焦点限制下，部分场景（如从 Chrome 终端托管服务启动）纯 API 仍可能被 WindowServer 静默拦截，导致无人值守启动直接失败；点级无遮挡校验配合脚本签名可安全避开游戏画布与标题栏左右按钮，不触碰付费红线且不自触发**人工退让**。
- **窗口并排无 Z 序遮挡时放宽前台门禁，允许后台直接点击**：非前台状态下 AppKit 可能吞掉首击作为激活点击、引发失焦监测抖动，且**游戏兑换码**等键盘输入必须聚焦微信窗口；把自动前置本身做稳比削弱前台不变量更一致安全。
- **将前置失败保留在**人工退让**中无限静默等待（或每 60s 无限后台重试）**：既违背**人工退让**“本机被人工占用、空闲必可自动恢复”的领域语义，又在全屏视频等硬阻断场景下造成静默卡死或周期性抢焦干扰，违背 ADR-0005 不反复抢焦原则。

## Consequences

- `GLOSSARY.md` 中**人工退让**保持纯“人工占用 + 空闲自动恢复”语义，**安全熔断**明确涵盖“无法前置游戏窗口”。
- `FaultCode` 新增 `WINDOW_FOREGROUND_FAILED`，`SafetyRuntime` 需移除 `wait_while_yielding` 中针对 `raise_window_failed` 的永久禁用恢复分支，并在 `stage0` 消除已前台时的冗余 `raise_window` 调用。
- Layer 3 标题栏点击兜底强依赖点级 `kCGWindowLayer == 0` 遮挡检测与 `MacOSHumanActivityMonitor.mark_script_input_window` 协同，单测需覆盖三层降级、标题栏点被遮挡拒点、重试中人工输入优先转**人工退让**与二次失败触发**安全熔断**。
