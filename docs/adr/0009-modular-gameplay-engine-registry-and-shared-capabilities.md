# 真实执行引擎模块化注册表、阶段槽位编排与前后端单一能力真值源

为使后端真实**执行引擎**与前端按 `CapabilityModuleId` 组织的模块化配置中心和日志抽屉 1:1 对齐，同时消除 `stage0_2_pipeline.py`、`stage3_6_pipeline.py`、`real_projection.py`、`scheduling_projector.py` 与 `database.py` 的巨石膨胀和每扩一玩法跨改 5～6 处文件的瓶颈，锁定五项模块化架构契约：(1) **一等注册单元与显式注册表**：真实玩法模块以 `CapabilityModuleId` 为一等注册单元、按九大玩法域分目录组织，由显式集中清单 `ModuleRegistry` 注册，不采用隐式目录扫描；(2) **混合阶段槽位与共享黑板编排**：引擎内核统一托管单窗口互斥、`SafetyRuntime`、HUD 门禁与本轮共享黑板 `CycleContext`，参与基地经济闭环的模块按需挂入固定周期槽位（校准 / 观测 / 需求履约 / 采集 / 生产 / 回溯）以守住 ADR-0002 与 [ADR-0006](./0006-instant-craft-pipeline-adaptive-cooldown-and-humanized-input.md) 的统一**库存预留**、四层 DAG 净**需求缺口**与两趟**秒产**/排产闭环（`SchedulingProjection` 改为动态读取已注册消费模块的 `demand_source`），独立低频/外围玩法模块则通过 `priority + should_run(ctx) -> (bool, reason)` 契约平铺插拔并直接消费 `CycleContext.desired_config` 自身切片；(3) **模块自包含视觉坐标、故障隔离与复合卡片合成**：全局共享锚点与 9 类付费硬黑名单保留于 `calibration.yaml` 与公共视觉层，玩法专属 ROI/点击点就近内聚于模块内且强制走黑名单校验；模块内可恢复异常由引擎按 `module_id` 记入 `EpochDegradationRegistry` 仅降级自身而不连带触发全局**安全熔断**；各模块自报 `CardContribution`（含跳过原因），由公共 `CardAssembler` 在 [ADR-0007](./0007-real-engine-testing-seams-lifecycle-guard-and-projection-contract.md) 规定的 4 个检查点合成单模块与多对一复合**运行快照**卡片；(4) **免迁移扩展台账与薄门面仓储**：`real_engine_daily_ledgers` 增补按 `module_id` 隔离的 `module_states_json`（与既有 `cooldowns_json` 经 `CycleContext` 统一读写，首批 10 模块既有列保持向后兼容），`backend/store/database.py` 保留稳定外部薄门面 `StateStore` 并将内部实现按领域拆分子仓储；(5) **单一静态能力资产与动态能力推导**：67 分组 / 12 需求源 / 25 日志卡片与 `CapabilityModuleId` 的映射收敛至唯一共享文件 `backend/assets/capabilities.json`（前端经 `@assets/capabilities.json` 同源消费），`RealExecutionEngine.get_capabilities()` 由 `ModuleRegistry` 自动推导，废弃硬编码 `MVP_CONNECTED_REAL_MODULES` 与前端重复映射表。

## Considered Options

- **照搬参考站协议直连模式，取消固定阶段流水线改全平铺独立插件**：参考站基于云端协议包直连与内存全量状态树，可在重连后 1.5 秒内无切屏成本地并发扫完所有模块；本机纯外部视觉操作受单窗口互斥与切屏开销约束，全平铺会破坏跨模块**库存预留**、四层拓扑净缺口与两趟工厂排产闭环。
- **双轨制（仅将阶段 6 及外围玩法插件化，阶段 0–5 经济闭环继续留在硬编码大流水线）**：后续接入博物馆、联盟商船、不差钱商人等同样参与**需求缺口**与**库存预留**的消费型玩法时，仍须侵入修改巨型流水线与硬编码 `SchedulingProjection`。
- **同步重写 `MockEngine`、全量外置所有模块坐标至 YAML 或永久保留旧流水线兼容壳**：`MockEngine` 为稳定且无扩展痛点的纯确定性模拟器，重写徒增回归面；全量坐标外置 YAML 会放大纯等价重构范围；永久保留 `stage0_2_pipeline.py` / `stage3_6_pipeline.py` 包装层会留下双套入口误导后续维护。

## Consequences

- 本次改造严格定位为纯等价重构（零外部契约与行为变更），代码实施安排在 `#31` 实机视觉主线合入 `main` 后的独立集成分支上渐进落地；过渡期可短暂兼容以保证每工单全绿，收尾工单彻底删除 `stage0_2_pipeline.py`、`stage3_6_pipeline.py` 与 `real_projection.py` 并将对应单元测试迁至新编排器与模块契约。
- 后续接入任何新玩法模块（消费型或独立型）均无需修改主循环、SQLite 表结构、`EngineSink` 协议或前端能力映射表：新增单模块文件并在 `ModuleRegistry` 显式注册后，前端**托管控制台**对应配置分组徽标与日志卡片状态自动联动更新（复合卡片自动聚合 `partial` / `connected`）。
- 本次决策聚焦工程模块化边界，未新增或修改业务领域词汇，`GLOSSARY.md` 保持纯净不变。
- **后续演进修订（单向分层护栏、组合优先共享层与 `FactStore` 反转注入，Spec #330 / [ADR-0039](./0039-layered-engine-seams-shared-primitives-and-module-owned-wakeups.md)）**：在既有 `ModuleRegistry` 与九大玩法域目录之上，正式确立 `backend/engine/shared/` 作为跨模块唯一公开共享基础层，将原寄生于 `island/_*` 与跨包私有基类的通用视觉交互、弹窗、需求履约、时间解析及同族招募能力统一收口；`FactStore` 改为 `register_provider(...)` 注入以斩断 `core/` 对业务模块的反向导入，`backend/vision/cli.py` 提升至顶层 `backend/cli/`，并以 AST 静态架构守护测试持续固化单向分层边界。
