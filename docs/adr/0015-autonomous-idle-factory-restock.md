# 独立自治的闲时全厂拓扑补库任务、零对外依赖边界与库存上限多轮交错收敛

为支持在闲时将基地所有常规**生产建筑**内低于目标水位（默认 `50`）的**制作材料**按配方依赖由低到高反复补产与消耗至满载，同时确保该能力完全独立可并行开发、绝不向外部传递依赖且可随时被高优任务打断，待 [ADR-0014](./0014-autonomous-gameplay-task-contract-and-evidence-gates.md) 平台改造合入后无缝接入，锁定三项架构契约并显式声明对 [ADR-0002](./0002-priority-inventory-reservation-and-topological-net-gap-scheduling.md) 与 [ADR-0006](./0006-instant-craft-pipeline-adaptive-cooldown-and-humanized-input.md) 工厂空闲兜底策略的局部演进：(1) **职责正交拆分与最低优先级随时可打断契约**：将**闲时补库**从 `island.factory:produce` 的旧逐厂兜底逻辑中拆出，作为归属 `island.factory` 模块的一等自治**调度任务** `island.factory:idle_restock`（与 `island.factory:collect` / `island.factory:produce` 共享「工厂」卡片与既有 `island.factory.enabled` / `produce` / `keepStock` / `disabledFactories` 配置，`schema.json` 零新增字段），让 `island.factory:produce` 专注订单刚性**需求缺口**；任务声明 `role = STANDALONE`（永不触发**优先级继承**抬档）、`default_tier = P3`、`default_order = 130`（排在三大主动补采之后，先消费已补满的底料再由调度器静止前兜底复检自然回补，零显式耦合）、`preemptible = True`、`min_dwell_s = 0`，任意 `P0/P1/P2` 任务就绪即在下一个**安全检查点**打断并经**规范撤退**回干净主界面保留已补进度，且天然支持 `cli.py run-task island.factory:idle_restock` 独立单跑；(2) **零对外依赖传递、自给自足盘点与集成态单向只读礼让**：作用范围严格收敛为未禁用且已解锁常规**生产建筑**的**制作材料**（次级资源仅指上游**制作材料**；对**基础原料**、**农作物**与**绿洲原种**只读不驱，缺料即跳过，绝不发射**资源请求**、绝不建立**库存预留**、绝不驱动农田或主动补采）；任务自带从干净主界面进厂 `< / >` 遍历盘点能力以保证零硬依赖独立运行，集成调度同波次内已有新鲜 `island.factory:collect` **前置事实**快照时可作为软优化复用；在完整调度器内运行时，仅对共享账本已有的高优**库存预留**与存在挂起刚性缺口工厂的最后 `1` 个空闲队列槽实行单向只读礼让，独立单跑无预留时则全力补满；(3) **级联次级需求展开、`50` 库存上限多轮交错双轨执行与有界收敛**：目标水位复用 `min(keepStock, stockCap)`（默认 `50`；淡水位于深度 `0` 天然最优先，开启 `freshWaterStock` 时取 `min(max(freshWaterStock, 目标水位), 50)`），**选种厂**与**兵工厂**即便移出 `disabledFactories` 也绝不盲补 `50`，继续严格遵循其专属 `seedStock` / `arsenalStock` 水位保护**绿洲原种**与军工品；算法每圈先从所有低于目标水位的**制作材料**出发自顶向下递归展开上游次级**制作材料**的级联总需求，再受游戏原生**库存上限**（`50`）约束自底向上按拓扑深度（`0 → 5`）分圈交错补产与消耗——同深度内优先补被下游依赖的次级瓶颈料（按级联缺口降序），再补末端成品（按当前库存升序），单次进厂顺路批量完成该厂当前可达的低层/同层缺口以降低 `< / >` 切厂开销；执行实行双轨制——**秒产**材料废除旧 `MAX_IDLE_INSTANT_PER_BUILDING = 10` 单厂节流并多轮原地补满，**非秒产**材料绝不原地干等倒计时，仅按上述优先级填满空闲生产队列槽（至多 `6` 槽）即止；通过「单品阻塞剪枝 + 整圈零净增量即停 + 默认 `max_rounds = 6` 有界圈数 + 动作/切厂级安全检查点」确保确定性收敛。

## Considered Options

- **继续把全厂拓扑补库留在 `island.factory:produce` 内部或保留单厂 `10` 件秒产节流**：`island.factory:produce` 承担订单刚性**需求缺口**并可能被**优先级继承**抬升至 `P1`，将耗时的全厂补 50 混在其中既会导致闲时补库错误占用 `P1/P2` 阻挡其他任务，又无法单独暂停或通过 `run-task` 零依赖独立执行；保留 `10` 件节流则会让大量**秒产**次级材料在单波内无法把高层成品补齐至 `50`。
- **允许闲时补库对外发射资源请求驱动农田/主动补采，或将选种厂/兵工厂纳入盲补 `50`**：向外发**资源请求**会把最低优先级的闲时囤货扩散为跨子场景的重度联动，破坏独立性与可随时打断的低侵入目标；将**选种厂**盲补 `50` 会迅速烧干赛季受限的**绿洲原种**，违背既有双轨保护原则。
- **将任务角色设为 `TaskRole.PRODUCER` 或在 `schema.json` 新增专属表单开关**：`PRODUCER` 会被调度内核纳入**优先级继承**而脱离最低档；新增表单字段会造成 `schema.json` 与前后端编辑器膨胀，直接复用既有 `island.factory` 配置与 `basic.taskPriorities` / `set_task_paused` 即可完整控制。
- **不计算下游级联次级需求（仅按当前库存升序贪心），或对非秒产配方原地等待倒计时**：不展开级联次级需求会在 `6` 个有限队列槽中让无下游依赖的末端品挤占关键半成品（如粗铁、木板、布匹）的排产槽位；非秒产原地等待数十分钟则会阻塞单核窗口并破坏自然节律。

## Consequences

- **对既有 ADR 的局部演进边界（既有文件保留）**：
  - [ADR-0002](./0002-priority-inventory-reservation-and-topological-net-gap-scheduling.md)：继续保留高优**库存预留**、四层配方 DAG 与挂起刚性缺口工厂最后 `1` 个空槽保护；**闲时补库**在集成模式下以单向只读方式遵守上述约束，不反向写入账本。
  - [ADR-0006](./0006-instant-craft-pipeline-adaptive-cooldown-and-humanized-input.md)：继续保留**秒产**耗时校准与拟人化操作；废除旧逐厂空闲兜底的 `MAX_IDLE_INSTANT_PER_BUILDING = 10` 单厂节流，改由本 ADR 的独立**闲时补库**任务以拓扑多轮有界循环承接。
  - [ADR-0014](./0014-autonomous-gameplay-task-contract-and-evidence-gates.md)：`island.factory:idle_restock` 原生按一等自治任务单元实现六阶段管线、三档**正交证据**与 6 项离线契约测试矩阵，零内核硬编码接入。
- **领域术语已同步沉淀**：仓库根目录 [GLOSSARY.md](../../GLOSSARY.md) 已新增**闲时补库**并精化**需求缺口**交叉引用。
- **并行开发与接入节奏**：可立即在基于 ADR-0014 契约的独立 worktree 中并行落地纯 Python 拓扑多轮补库规划器与 `island.factory:idle_restock` 任务单元（含 6 项离线契约测试）；待平台改造（Spec `#107` / PR `#115`）合入 `main` 后，rebase 并无缝接入注册表与「工厂」卡片投影，同步从 `island.factory:produce` 移除旧常规厂逐厂空闲兜底路径。
