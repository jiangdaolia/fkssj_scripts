# 居民订单提交后剩余保护阈值、四槽脏集刷新闭环与缺货弹窗写表（ADR-0031）

经实机样本验证与需求对齐，《疯狂水世界》基地居民广场（`island.resident`）在主流程上存在四项与旧实现不符的核心事实：① 面板物品区仅展示物品图标与单行 `<拥有>/<需求>` 分数文字（不显示中文名），仅靠 4 项离线模板匹配不仅会导致绝大多数真实订单因 `unidentified_item` 拒交，且浅灰白卡片背景下 `TM_SQDIFF_NORMED` 还会将生鱼片/木板/卷纸等无关图标误判为「衣服」污染库存；② 提交绿色「满足TA」后当前槽位零冷却刷新新订单且游戏选中态可能自动跳往另一已齐备页签，单趟固定扫描 `0..3` 会漏检刚刷新出的新订单；③ 居民订单缺货态点击蓝色「获取物品」会打开与贸易港口同款的「所需产品不足」弹窗，一屏给出全部缺失物品的 179 词典官方中文名与精确净缺口（`<物品名>还需: <数量>`），并可经 `shortage_modal_close_x` 安全关闭；④ 顶部 `? Take Away` 里程碑外卖袋达标时变为高饱和亮红色并挂红感叹号，点击后弹出全屏「恭喜获得」遮罩。为彻底打通居民订单实机闭环并与 [ADR-0022](./0022-trade-port-two-phase-load-all-and-net-deficit-baseline.md)、[ADR-0027](./0027-module-demand-table-and-decoupled-priority-yielding.md) 保持单一契约，锁定五项演进规则：

1. **「提交后剩余严格大于阈值」判定与不排产边界（复用 `island.resident.stockThreshold`，默认 `10`）**：
   - 将 `island.resident.stockThreshold` 统一为**提交后剩余库存必须严格大于此值**（`owned - need > stock_threshold`，例如默认 `10` 表示提交后至少剩余 `11`；`0` 表示不额外限制，够交即提交），并同步更新 `schema.json` 默认值与提示文案。
   - 齐备订单（绿按钮「满足TA」、无红字）直接基于屏幕单行 OCR 读出的 `<拥有>/<需求>`（叠加 `ModuleDemandTable` 按表高优禁耗品礼让）裁决是否提交，不再要求所有物品均命中本地图标模板库；图标匹配增加 70% 中心核 `TM_CCOEFF_NORMED >= 0.45` 二次防误匹配护栏。
   - 物理齐备但提交后剩余 `<= stock_threshold` 的订单标记 `below_stock_threshold`，留待玩家手动提交，**绝不点击物品图标查名，也不写入 `ModuleDemandTable`**。
2. **四页签 `dirty_tabs` 脏集刷新闭环（直至 4 单全部无法提交才停止）**：
   - 零点击检测 4 个居民页签顶部浅灰白底托（选中亮度 `~183` vs 未选中 `~74`）定位当前活跃页签；维护待复检脏集 `dirty_tabs = {0, 1, 2, 3}`。
   - 每提交 1 单且经**正交证据**（订单签名变化或画面 `MAD >= 3.0`）验真后，保留刚提交槽位在 `dirty_tabs` 待复检；若游戏自动切签至另一脏页签则就地评估（0 额外点击），直至 `dirty_tabs` 清空（全部 4 个居民订单最新态均无法提交）或达到 `dailyCap` / 软抢占上限才结束阶段 1。
3. **阶段 2 物理缺货「获取物品 -> 所需产品不足」一等感知与模块需求表写表（协同 [ADR-0027](./0027-module-demand-table-and-decoupled-priority-yielding.md)）**：
   - 阶段 1 结束后，仅对最终 4 单中存在物理缺货（红字 / `owned < need` / 蓝按钮「获取物品」）的槽位逐一点击安全右半区 `(505, 1557)` 打开「所需产品不足」弹窗，复用共享 `_shortage_modal.py` 的 179 词典解析器读取 `<物品名>还需: <净缺口>` 并经 `VerifiedAnchorProof`（`shortage_modal_close_x`）立即安全关闭，全程严禁触碰底部黄色钻石购买区与物品图标浮层。
   - 缺口按与贸易港口一致的过渡总需量口径（`known_stock + deficit` 若已知物理库存 `> 0`，否则 `deficit`）单向写入 `ModuleDemandTable`，并经 `build_demand_recheck_waiting_draft` 复用 `basic.reconnectInterval` 进入非持久化 `waiting_schedule` 独立重检。
4. **顶部外卖袋里程碑领奖与软依赖独立单跑（局部演进 [ADR-0014](./0014-autonomous-gameplay-task-contract-and-evidence-gates.md)）**：
   - 当 `island.resident.orderReward` 开启且顶部 `? Take Away` 外卖袋 ROI `(460, 645, 595, 755)` 亮红占比 `>= 0.08` 时，点击 `(520, 705)` 免费领奖并经安全空白区 `(447, 1000)` 幂等关闭「恭喜获得」遮罩。
   - 将 `island.factory:snapshot` 降级为软依赖（`hard=False`），支持独立单跑；`dailyCap == 0` 严格遵循 `schema.json`「不限制」语义（仍受单次安全上限 `MAX_RESIDENT_SUBMISSIONS_PER_VISIT = 80` 约束）。
5. **共享弹窗原语去重与职责拆包**：
   - 抽取 `backend/engine/modules/island/_shortage_modal.py` 供 `island.cargo` 与 `island.resident` 单源复用，拆出 `backend/engine/modules/island/_resident_vision.py` 隔离纯视觉 ROI 与状态判类。

## Considered Options

- **对 `below_stock_threshold` 订单点击物品图标弹详情浮层读中文名并补产至 `need + 11`**：会频繁触发左下带黄色 `购买 💎 10` 的物品浮层，且与玩家「够交但剩 `<= 10` 留给我手动提交，只把所缺物品排到待产表」的明确偏好冲突，已否决。
- **每次提交后固定重跑完整 `0..3` 四槽循环**：会对已确认不可提交且库存未增加的旧槽位产生大量重复切签点击；改用 `dirty_tabs` 脏集追踪既保证所有刚刷新槽位 100% 复检，又将无效点击降至最低。

## Consequences

- `island.resident:deliver` 与 `island.cargo` 共享 `_shortage_modal.py` 及 `ModuleDemandTable` 写表/冷却契约，消除双份解析与关窗漂移。
- `schema.json` 中 `island.resident.stockThreshold` 默认值由 `0` 升级为 `10`；历史角色按自身存档配置运行，新角色默认享有「提交后剩余 `> 10`」保护。
