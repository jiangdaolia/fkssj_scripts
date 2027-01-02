# 执行引擎单向分层护栏、组合优先共享层、模块自治唤醒与单向子包解耦

为根治**执行引擎**与视觉层在多轮玩法演进后累积的跨业务域寄生依赖（如 `island/_vision_helpers.py` 被 57 处跨包引用且遭内核 `core/fact_store.py` 反向导入、`backend/vision/cli.py` 反向导入 14 个引擎与存储模块）、历史遗留中央唤醒大杂烩（`three_module_loop.py` 硬编码 16 个玩法模块唤醒计算，偏离**模块独立循环**模型）、工厂子系统 46 处 `_fac_module()` 函数内延迟反向回环，以及核心引擎三大神类与超长业务单文件耦合，锁定五项长期架构边界（对应 Spec #330，全程严格行为等价渐进落地）：

1. **单向依赖分层与 AST 静态架构护栏**：确立严格单向依赖链 `cli / app / routes` → `engine` → `engine.core` / `engine.modules` → `engine.shared` → `vision`；新增 `backend/engine/shared/` 作为跨玩法域唯一允许共享的公开基础层（按职责拆分为纯时间解析、视觉交互原语、通用弹窗、**模块需求表**履约、面板**规范撤退**导航、卡片构建器及跨页签共享玩法底座），保持 `backend/engine/core/` 零业务 UI 依赖；`FactStore` 改为 `register_provider(...)` 反转注入，顶层调试 CLI 从 `backend/vision/cli.py` 迁升至 `backend/cli/`；通过 `tests/` 中的 AST 分层架构守护测试强制禁止 `vision/` → `engine/`|`store/`、`core/` → `modules/`、跨业务域导入 `_private` 符号以及子包内函数级延迟反向导入入口模块。
2. **组合优先（Deep Helper）的跨任务复用**：30+ **调度任务**之间的进出场门禁、红返回键**规范撤退**与卡面拼装重复，优先通过 `backend/engine/shared/` 的可组合深模块消除，不引入大而全的万能 `BaseGameplayTask` 继承树；仅对结构真同构的同族任务（如英雄与藏品招募）在 `shared/` 暴露显式公开基类，并清除历史 `_legacy_ctx*` 适配残留。
3. **模块自治唤醒契约并彻底退役 `three_module_loop.py`**：将「申报下次最早唤醒时刻」收敛为 `TaskUnit` / `GameplayModule` 的标准只读接口钩子（`GameplayModule` 默认聚合下属任务取 `min(...)`），把 `three_module_loop.py` 中 16 个模块的 `resolve_earliest_*_due_ms` 全部下沉回各业务模块；`RealExecutionEngine` 进入**轮间冷却**时遍历已注册模块统一取 `min(...)`，不再硬编码具体玩法模块名，彻底删除 `three_module_loop.py` 与 `for_three_module_loop` 残余。
4. **严格单向 DAG 业务子包与规划器解环**：将 `island/factory.py` + `factory_unified/` + `_factory_*.py` 合并重组为严格单向分层的 `island/factory/` 子包（`layout` → `vision` → `navigation` → `ledger_sync` → `produce_ops`/`seed_factory` → 各波次编排 → `task`/`card`），消灭全部 `_fac_module()` 双向回环；同步解开 `factory_production_planner.py` ↔ `factory_wave2_planner.py` 的双向循环与跨文件私有引用；按既有 `island/gather/` 范例将超大单文件（`farm.py`、`radar.py`、`treasure_loot.py`、`gather/subscene.py`、`_homeland_batch.py`）与 `island/` 平铺多文件集群（`homeland/`、`resident/`、`cargo/`）收拢为单向子包。
5. **稳定外部门面 + 内部协作深模块拆解三大核心神类**：`RealExecutionEngine`、`SafetyRuntime`、`TaskScheduler` 对外保留兼容门面以保护既有集成契约，内部按正交职责拆出独立协作者（平台资源/悬浮条桥接、快照与**波次日志**推流、值守循环驱动；降级与**安全熔断**上报、**人工退让**与接管守卫、重连与 HUD 恢复；优先级抢占策略、**前置事实**与独立组唤醒协调）。

## Considered Options

- **不新建 `backend/engine/shared/`，将跨模块公共工具直接塞入 `backend/engine/core/`**：会导致纯调度内核混入缺料弹窗、红返回键、招募与周活动等游戏具体 UI 语义，破坏内核测试的纯净性与可移植性。
- **抽取万能 `BaseGameplayTask` 父类让 30+ 调度任务统一继承**：各玩法模块的进出场、抢占与退场条件差异显著，强制深继承会让模板方法钩子迅速膨胀、子类互相牵制，违背深模块原则。
- **保留集中式唤醒注册表文件（仅重命名 `three_module_loop.py`）**：每新增或调整一个**模块独立循环**玩法仍需修改中央清单与 `real_engine.py`，无法消除跨模块发散式修改。
- **将 `recipe_dag.py`、`factory_progress_ledger.py`、`rewarded_ad_ledger.py` 等顶层纯领域模块全部搬家，并同步重写 `MockEngine`**：上述纯领域模块已被内核、投影器与数十份测试稳定共享且本身无循环腐化，强搬徒增噪音；`MockEngine` 与真实**执行引擎**解耦良好，不纳入本轮主线重构以控风险。

## Consequences

- 本次重构聚焦 `backend/engine/` 与 `backend/vision/`，分 5 个串行依赖子工单（Spec #330）渐进合入，全过程坚持行为等价、`scripts/verify_gates.sh` 全绿与零长期双轨兼容壳。
- AST 分层守护测试落地后，任何新增玩法模块若试图跨包寄生导入私有 helper、反向穿透 `vision/`/`core/` 或引入 `_fac_module()` 式延迟循环，将在本地与 CI 门禁阶段直接拦截。
- 演进并局部收口 [ADR-0009](./0009-modular-gameplay-engine-registry-and-shared-capabilities.md)（补充 `backend/engine/shared/` 共享层、单向依赖守卫与 `FactStore` 注入接缝）与 [ADR-0025](./0025-single-module-independent-loops-and-post-factory-gather-threshold.md)（唤醒计算由集中式 `three_module_loop.py` 下沉至 `TaskUnit`/`GameplayModule` 标准接口并退役旧文件）。
- 本次决策聚焦工程分层与模块接缝，未新增或变更业务领域概念，`GLOSSARY.md` 保持纯净不变。
- **后续演进修订（全仓单向分层、资产驱动跨栈真相源与视觉显式组合，[ADR-0040](./0040-full-stack-unidirectional-layering-asset-sot-and-vision-composition.md)）**：将本 ADR 确立的单向分层守卫由 `engine`/`vision` 扩展至全后端（清零 `store`/`schema`/`core`/`runtime` 越层与 `core/registry.py` 白名单，并抽离 `world_fleet` 共享底座）、退役 `as_legacy_cycle_context()` 与 19 个 `include_*` 开关、收口 `backend/assets/*.json` 作为跨栈静态注册表唯一真相源，并将 `OpenCVVisionPipeline` 4,177 行 Mixin 树拆解为显式组合协作者。
