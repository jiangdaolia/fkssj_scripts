# ADR-0033：基地大地图海面漂浮物零缩放环海平移打捞、浮标两段点与 SCStream 回调修复

- **状态**：已采纳（2026-12-20）
- **关联工单**：#228（子工单 #229 / #230 / #231）、#239（左上到右下小步幅 S 型全图覆盖演进）
- **修订边界**：局部演进 [ADR-0001](./0001-deterministic-panel-navigation-and-hybrid-vision-gates.md)（外海漂浮物由单一固定 `open_sea` 静态多边形升级为全海面孤立目标检测 + 环海平移）与 [ADR-0011](./0011-split-gather-modules-conflict-free-navigation-and-mad-auto-detection.md)（`island.floater:scan` 改为 3 小时无条件巡海打捞全量目标，不再因 7 行基础原料满仓跳过，以免遗漏特殊漂浮物/宝箱/广告漂浮物；持久化记录上次完成时间 `floaterLastScannedAt` 并以此推算下次巡海时间）。

## 背景与实机根因

在 macOS `WeChat.app`《疯狂水世界》实机验收既有 `island.floater:scan` 时，发现四项阻塞性实机缺陷：

1. **`SCStream` 实机 0 帧静默失效**：`MacOSWindowSession._get_or_create_stream_output_class` 未在 PyObjC `NSObject` 子类声明 `SCStreamOutput` protocol，且直接对 `CVPixelBufferGetBaseAddress` 返回的 `objc.varlist` 执行切片 `base[: h * bpr]` 触发异常并被 `except Exception: return` 静默吞掉；上层 `floater.py` 在 `frames_processed == 0` 时仍返回 `verified_noop_reason="no_floater_detected"`，将采流失效伪装为海面无目标。
2. **游戏基地大地图不提供缩放，旧实现无视口复位且 `open_sea` 掩码过窄**：实机确认基地视角比例恒定不可缩放；既有实现进场后直接套用右下角窄多边形 `open_sea`，在基地建筑群视角下掩码直接盖在装备厂和训练营上，即便手动拖到外海也裁掉了大部分刷新海域。
3. **未建模实机真实漂浮物交互机制**：
   - 点击普通海面漂浮物（塑料瓶、易拉罐、木板、汽车门、衣物、渔网、珊瑚、海藻等）后，目标及紧邻同群漂浮物正上方立刻冒出**绿色圆圈对勾 `✔`**，由基地小人/木筏随后自动收集；
   - 点击**白杆球形浮标**后，浮标正下方弹出深蓝圆钮 **`👋 打捞`**，需二次点击该圆钮后才冒出绿色 **`✔`**；
   - 特殊漂浮物可能弹出免费奖励或激励广告弹窗，需在严禁花钻的前提下自动播完激励广告并领奖。
4. **满仓跳过漏捞特殊目标**：既有满仓短路会导致基础原料满仓后长期跳过巡海，错失非基础原料的宝箱、浮标与激励广告漂浮物。

## 决策

1. **修复 `SCStream` 协议与缓冲区解码**（`backend/vision/macos/window_session.py`）：
   - 在真实 PyObjC 环境下通过 `objc.protocolNamed("SCStreamOutput")` 为 `_FKSSJStreamOutput` 显式声明协议（离线伪框架单测无协议时平滑降级）；
   - 新增 `_read_pixel_buffer_bytes` 优先调用 `base.as_buffer(h * bpr)` 读取 `objc.varlist`，兼容测试替身 `bytes`/`memoryview`；
   - 回调异常写入 `_last_stream_callback_error` 留痕，杜绝静默吞错。
2. **全海面孤立漂浮物、绿勾与浮标圆钮检测**（`backend/vision/floater_vision.py`）：
   - 保留 `open_sea` 锚点向后兼容，新增 `anchor="full_sea"` 全海面模式：
     - 严格扣除 `hud_exclusion_rects` 与画布左右极边缘（`22px`），动态遮蔽顶部系统跑马灯深蓝灰横幅；
     - 在全画布构建大块基地建筑/浮桥/待扩建地块/海兽池连通域隔离掩码（`solid > 24000` 或 `w > 340 and h > 340`，再向外膨胀），同时完整保留紧密成群的漂浮物；
     - 通过外圈纯蓝海水环绕度（`sea_ring_ratio >= 0.45`）、卡通深描边（`V < 145`）与水面波纹/非海色本体复核，过滤白色浪花与水下沉船/汽车/鱼影；
     - 识别目标正上方鲜绿圆圈对勾 `✔` 自动跳过已标记目标；
     - 落入全局 10 类付费硬黑名单投影区的海面目标不放开黑名单，仅标注 `forbidden_zone` 供上层巡航器微平移入中心安全区后再点击；
     - 提供 `locate_buoy_salvage_button`（深蓝圆底 + 肉色手掌 + ROI OCR 正向验明 `打捞`）精准定位浮标二段按钮。
3. **零缩放环海平移巡航与四态点击闭环**（`backend/engine/modules/island/floater.py`）：
   - **3 小时无条件触发（按上次完成时间推算 + 仅限后半小时）**：开启 `gather.floater` 后每 3 小时冷却到期即巡海打捞全量目标，不再因基础原料全满仓跳过；完成巡海后持久化记录 `floaterLastScannedAt`，后续优先按 `floaterLastScannedAt + 3h` 动态计算下次巡海时间，并严格限制在每小时后半小时（`Asia/Shanghai` `:30~:59`）执行（若落在前半小时 `:00~:29` 则自动顺延至本小时 `:30:00`，避开整点万吨抢船）；
   - **确定性视口复位 + 左上到右下小步幅 S 型全图覆盖（#239 演进）**：先走装备厂快捷栏归位至干净 HUD，随后严禁滚轮缩放，快速归位至西北角（左上角：先抵北墙再抵西墙），再自左上角出发按小步幅 S 型（蛇形往复行：偶数行从左到右、奇数行从右到左，每行触墙后向下小步换行直至确认抵达南墙覆盖完底行）扫遍全图；水平单步拖拽 `280px`、垂直换行拖拽 `380px`（`duration_s=0.18, steps=8, settle_s=0.20`），相对窗口四边 HUD 图标遮挡区保有 `>= 45~65%` 高重叠率（宁可重复覆盖、绝不少覆盖），每滑一步即截一帧判别；边界收敛改用 `(21, 21)` 高斯平滑后中央海面灰度 MAD（阈值 `2.45`、连续 2 步确认）抑制开阔海面细浪闪烁误判；任何退出路径统一调用 `invalidate_stage1_camera_reset(ctx)`，防止后续工厂/农田任务视口错位；
   - **微平移避黑名单与自动回正**：对标注 `forbidden_zone`（或预判浮标下方 `👋 打捞` 圆钮会撞上 10 类付费黑名单/底栏）的目标，先执行安全微平移将其拉近屏幕中央绝对安全区再重检点击；本视口清空后按累计净位移反向回正，保证 S 型行轨不偏移漏扫；
   - **四态点击闭环**：
     1. 点击后目标上方出现绿色 `✔` 或局部像素/原料净增且保持 `clean_hud` → 记为成功并自动跳过同群已出 `✔` 目标；
     2. 点击后检测到下方 `👋 打捞` 圆钮 → 安全二段点击并确认冒出 `✔` 或进入弹窗；
     3. 点击后离开 `clean_hud` 进入免费/奖励/激励广告弹窗 → 严格拦截钻石付费按钮；免费/恭喜获得安全收下，激励广告弹窗接入共享 `RewardedAdPlayerService` 自动播完领奖并退回 `clean_hud`；
     4. 误触非预期建筑/皮肤/扩建面板 → 立即安全关闭/红返回退回 `clean_hud` 并记入当前视口坐标黑名单；
   - 全轮有效处理帧数为 0 时严禁误报 `verified_noop_reason="no_floater_detected"`，确保采帧故障可被显式观测。

## 影响与验证

- 离线合成帧 + 40+ 张脱敏实机样本回放测试覆盖视觉检测、绿勾去重、大建筑隔离、跑马灯过滤、浮标两段点、微平移避黑名单与激励广告领奖闭环；
- 保持 `island.floater` 一等能力键、`P3` 可软抢占优先级及全量 `scripts/verify_gates.sh` 零回归通过。
