# 全仓单向分层依赖、资产驱动跨栈单一真相源与视觉显式组合接缝

为彻底闭合 [ADR-0039](./0039-layered-engine-seams-shared-primitives-and-module-owned-wakeups.md) 落地后仍残留的跨层寄生依赖（`store → engine`、`schema → engine`、`core → store/mock_engine/vision.macos`、`runtime → modules/mock_engine`、`modules → vision._private`、`core/registry.py` 装配白名单及 `city_war/` 9 处直连 `world/`）、前后端静态注册表双写漂移（新增一个**调度任务**须改 11–14 处，且前端已出现 24/42 任务漏映**任务降级**与展示文案偏离 [GLOSSARY.md](../../GLOSSARY.md)）、以及 `OpenCVVisionPipeline` 4,177 行多重继承 Mixin 巨石耦合，锁定五项全栈长期架构边界：

1. **全后端严格单向分层拓扑与共享世界底座**：确立 `app / routes / cli` → `engine`（`assembly` → `runtime` / `modules` → `core` / `shared`）→ `store` / `catalog` → `schema` → `assets` 单向依赖链，且 `vision` 独立处于底层、零依赖任何上层业务或存储；将 `card_prefs` 与 `recipes.yaml` 纯校验归入 `backend/schema/`、`window_mutex` 运行时探针迁至 `backend/engine/runtime/`（`core/` 仅留 `WindowLockProbe` 协议）、`build_default_module_registry()` 迁至 `backend/engine/assembly.py` 并撤销 `core/registry.py` 白名单；将世界大地图导航与**舰队**服务/维修/状态抽为单向共享底座（`backend/engine/shared/world_fleet/`），供**联盟情报**、**搁浅的货轮**与**联盟城战**共同依赖，禁止平级业务域直连；将公共时间与托管窗口工具收口至 `core/time_window.py`，彻底切断生产代码对 `MockEngine` 的反向依赖。
2. **内核零业务硬编码与声明式生命周期反转**：退役 `as_legacy_cycle_context()` 双写同步并将 `CycleContext` / `TaskExecutionContext` 收敛为单一核心上下文（具体玩法调优参数与会话态移入命名空间化 `module_params` / `module_services`）；撤销 `app.py` / `session.py` 的 19 个 `include_*` 布尔装配开关，改为基于 `ModuleRegistry` 的声明式全量/排除集装配；将**人工退让**清理、**任务降级**恢复清理、角色卡摘要贡献与独占时间窗声明（替代硬编码 `city_war`）统一反转至 `GameplayModule` / `TaskDescriptor` 标准钩子。
3. **`backend/assets/*.json` 作为前后端唯一静态注册表真相源**：复用前端已静态打包导入 `backend/assets/*.json` 的机制，在 `capabilities.json` 统一收口任务前缀/模块到日志卡片的映射、25 卡清单与别称、需求源规范展示名（严格对齐 [GLOSSARY.md](../../GLOSSARY.md) 的**生产建筑**、**贸易订单**）及零钻石红线字段清单；彻底删除 `backend/schema/task_priorities.py` 中硬编码的 `_FALLBACK_DEFAULT_GROUPS`，以 `editors.json` 为唯一真源并由自动化测试锁死其与 `ModuleRegistry` 全部 `TaskDescriptor` 一致；保留前端用于零延迟交互的轻量本地校验/同步逻辑，通过跨栈契约测试强制保障 Python 与 TypeScript 行为一致。
4. **视觉层显式组合替代 Mixin（零根类透传）**：拆解 `OpenCVVisionPipeline` 的 4,177 行多重继承 Mixin 树，收敛为聚焦截帧、OCR、模板匹配与安全点击的底层深模块，业务安全上下文验真与右侧活动栏入口验真（统一参数化 `RightColumnEntryVerifier` 取代「**搁浅的货轮**」与「**不差钱商人**」重复实现）转为显式组合协作者；调用方直接访问具体子验真器（如 `pipeline.world_safety` / `pipeline.right_col`），不在 `OpenCVVisionPipeline` 根类上永久堆砌透传方法；单玩法专属视觉识别器与强上下文规格从 `vision/` 与 `calibration.py` 解耦。
5. **务实冻结 `StateStore` 旧门面与全仓统一架构守卫**：鉴于 `StateStore` 既有门面被 600+ 历史测试直接依赖，保留其现有兼容方法不强拆，仅消除仓储层真实重复（合并 `configs.py` 双保存事务、拆分 `store/real_engine.py`、抽离 `runtime_events.py` 与 `wave_logs.py` 共用复合游标分页引擎），并约定新增仓储能力一律直调显式子仓储、不再向 `database.py` 追加透传；同族玩法去重（周培育、装备/海兽）坚持组合优先、不建跨玩法任务继承树；收口 `tests/_arch_guard_helpers.py` 统一 AST 守卫，覆盖全后端分层、`vision/`/`core/`/`hero/`/`engine/` 顶层零包内环、动态 `ModuleRegistry` 唤醒禁区及前端 Vitest 架构/漂移契约守卫。

## Considered Options

- **将前端校验、迁移与能力聚合全部下沉至后端 HTTP API，前端完全删除本地计算引擎**：虽可彻底消除 TS/Python 逻辑镜像，但**期望配置**编辑器的即时联动、**配置分享码**预览与离线单测均需依赖后端往返，破坏离线可用性与编辑流畅度；故仅把易漂移的声明式注册表统一收口至 `backend/assets/*.json`，以跨栈契约测试守住交互逻辑一致性。
- **保留 `OpenCVVisionPipeline` 根类全部 40+ `verify_*` 透传方法以零改动兼容历史调用点**：虽可省去约 114 处调用迁移，但根类仍会持续充当高耦合浅透传上帝门面，削弱组合拆解的局部性与导航收益。
- **直接删除 `StateStore` 门面方法，强制全仓直调子仓储**：会导致 608 处历史测试与 145 处后端调用产生大面积机械翻修，收益远低于消除仓储内部重复 SQL 与分页引擎。
- **同步大改 `MockEngine`（3,201 行）内部静态卡面构造器，并为装备/海兽或周日英雄/周三藏品抽取统一 `BaseTask` 继承父类**：`MockEngine` 抽离时间工具后已与生产引擎完全解耦，重写风险大于收益；跨玩法深继承会在单一游戏界面改版时引发子类互相牵制，违背组合优先的深模块原则。

## Consequences

- 演进并扩展 [ADR-0039](./0039-layered-engine-seams-shared-primitives-and-module-owned-wakeups.md)（单向分层守卫从 `engine/vision` 扩展至全后端、消除 `core/registry.py` 白名单与包内环、视觉层由 Mixin 转为显式组合）与 [ADR-0009](./0009-modular-gameplay-engine-registry-and-shared-capabilities.md)（以 `backend/assets/*.json` 进一步收口跨栈任务与卡片注册表、正式冻结 `StateStore` 旧门面不扩写）。
- 后续全部改造按 4 个独立波次渐进落地，每波通过独立 worktree 交付并严守行为等价与 `scripts/verify_gates.sh` 全绿（含后端 pytest + AST 架构守卫 + 前端 Vitest 跨栈契约守卫）。
- 本次决策聚焦全栈工程分层与模块接缝，未新增或修改业务领域概念（仅将既有偏离展示文案对齐回 [GLOSSARY.md](../../GLOSSARY.md) 的**生产建筑**与**贸易订单**），`GLOSSARY.md` 与 `CODING_STANDARDS.md` 保持纯净不变。
