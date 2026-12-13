# 六端口离线可测试接缝、单窗口互斥扩展契约与十模块原生快照投影

为确保真实视觉**执行引擎**在不依赖 `WeChat.app` 与 macOS 权限的 CI 环境中具备 100% 确定性回归能力，同时以最小必要增量无缝挂载至本机 Web **托管控制台**，锁定四项工程架构边界：(1) **六端口纯核心编排接缝**：7 阶段巡检流水线、干净 HUD 门禁、分级容错状态机、拟人化输入装饰器与双档冷却调度器实现为零 `PyObjC` 依赖的纯 Python 核心，仅通过 `WindowSession` / `InputDriver` / `HumanActivityMonitor` / `OverlayBar` / `VisionPipeline` / `RuntimeClock & Notifier` 六个 Protocol 注入底层实现，所有 macOS 绑定延迟导入于独立适配层，CI 支持「静态截图帧序列 + 真实 OpenCV + `FixtureOcrBackend` + 虚拟时钟 + `jitter_scale=0` + 虚拟输入记录器」端到端确定性回放；(2) **无破坏扩展的引擎生命周期与单窗口互斥护栏**：`StateStore` 将 `is_started=True` 活跃态扩展为五子态（`running` / `cooling` / `yielding` / `paused` / `resting`），`ExecutionEngine` 协议统一新增 `pause(account_id)` / `resume(account_id)` 并提供对应 HTTP 端点（悬浮状态条与 Web 控制台共以进程内 `RealExecutionEngine` 会话状态机为单一真值源），`EngineSink.trip_circuit_breaker` 原子执行 `is_started=0 + run_status="error"` 并保留停机前快照，多份真实引擎**角色档案**同时启动采用「`StateStore` 事务级 HTTP `409 Conflict` 硬拒绝 + 引擎单窗口锁」双重互斥且严禁自动抢停现有会话；(3) **同库级联台账与数据驱动资产水合**：真实引擎跨轮次状态作为 `real_engine_daily_ledgers`（按 `Asia/Shanghai` 日期键存募兵计数、试炼/晚间任务标记、减时档案与实测**秒产**清单）与 `real_engine_runtime_state`（跨日冷却时间戳与农田播种地块台账）两张 `ON DELETE CASCADE` 表归属 `StateStore`，`backend/assets/recipes.yaml` 从参考站样本批量水合全部 158 项常驻配方（剔除限时活动工坊，允许高级未采样配方 `durationSeconds/slot` 为 `null` 并由实机自校准动态补全），视觉模板与付费硬黑名单采用 `backend/assets/vision/` 只读种子 + `data/vision-overrides/` 本机热覆盖并配套 `scan-factory` / `verify-anchors` / `capture-fixture` 只读体检与录入 CLI；(4) **十模块原生快照投影与受限脱敏现场预览**：首批 10 类 `connected` 子模块严格复写 `LogModuleCard.vue` 原生渲染区块（`headerStats` / `overview` / `kvList` / `grid` / `tables` / `alert`，废弃未渲染的 `layout.metrics`），仅在 4 个阶段检查点推送快照、每阶段最多写 1 条聚合业务事件（严格限定 10 类模块名、零 `unimplemented` 写入与零假数据），并配套受限只读截图接口与轻量前端视图以展示五子态、暂停/继续控制、降级 `alert` 与异常 `meta.snapshotPath` 脱敏截图。

## Considered Options

- **直接对 `ScreenCaptureKit` / `Quartz` 函数打 `monkeypatch`，并将真实引擎台账另建独立 SQLite 文件**：函数级打桩易与 macOS 框架私有签名耦合且无法在 Linux CI 导入执行；拆成两个 SQLite 文件会破坏删除**角色档案**时的外键级联一致性并增加并发锁协调成本。
- **第二个真实引擎角色启动时自动抢停前一个正在运行的真实角色**：在首页批量启动或误触卡片时极易无预警打断正在挂机排产的主角色，严格 `409 Conflict` 硬拒绝并给出明确冲突提示更安全可控。
- **跳过未实测原始耗时的 109 项高级常驻配方，待账号升级后再手工补录 `recipes.yaml`**：会导致离线拓扑算账对高阶订单缺口盲区；允许 `durationSeconds/slot` 缺省且仅凭精确 `ingredients` 参与 DAG 拆解，同时把**秒产**预判保守交由实机 `≤ 5s` 动态自校准，兼顾零假数据与全周期可扩展性。

## Consequences

- `ExecutionEngine` 协议新增 `pause/resume` 后，`MockEngine` 同步补齐轻量暂停冻结实现，路由层保持无引擎类型分支的统一调度契约。
- `LogModuleCard.vue`、`LogDrawer.vue` 与 `HomeView.vue` 仅需最小增量适配（识别 `paused/yielding/cooling/error`、暂停/继续按钮、`layout.alert` 降级条与 `GET /api/runtime-artifacts/snapshots/{account_id}/{filename}` 只读截图预览），既有 672 项**期望配置**与 25 类卡片主契约零破坏。
