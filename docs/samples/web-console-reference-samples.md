# 参考站已登录态离线静态种子词典、运行快照样例与核心页面脱敏视觉样本清单

- **关联任务工单**：[采集参考站已登录态动态候选词典与核心页面脱敏视觉样本](https://github.com/jiangdaolia/fkssj_scripts/issues/15)（隶属 [《疯狂水世界》本地 Web 托管控制台决策地图](https://github.com/jiangdaolia/fkssj_scripts/issues/12)）
- **前置静态调研基线**：
  - [解构参考站九大玩法期望配置 Schema、联动校验与 sea-salt 视觉主题规范](https://github.com/jiangdaolia/fkssj_scripts/issues/13)（`research/web-console-config-schema` 分支，Commit `37e8cff`）
  - [解构参考站角色启停状态机、跨模块运行快照协议与事件日志面板结构](https://github.com/jiangdaolia/fkssj_scripts/issues/14)（`research/web-console-state-and-events` 分支，Commit `49e5f1c`）
- **采样环境与隐私/只读审计**：
  - **严格只读熔断**：在浏览器页面主世界（Main World）挂载 `XMLHttpRequest` / `fetch` / `sendBeacon` 非 `GET` 硬拦截器（[`scripts/in_page_readonly_tap.js`](web-console-reference/scripts/in_page_readonly_tap.js)），物理阻断一切 `POST / PUT / PATCH / DELETE` 业务写请求；采样全程未触发任何启停、配置保存或导入操作。
  - **零凭据触碰**：采集器仅对白名单 `GET` 响应体与页面可见文本节点在**浏览器内存闭包内先行脱敏**，绝不读取、打印或落盘 `document.cookie`、`localStorage` Token、`Authorization` 请求头或原始角色/账号 ID。
  - **确定性脱敏映射与双重审计**：个人角色昵称统一映射为 `深海开拓者`，平台标识映射为 `local_profile_01`，角色/玩家 ID 映射为 `10001` / `uid_1001..`，区服映射为 `101服`，所属联盟映射为 `沧澜同盟`，同服其他玩家与联盟按首次出现顺序确定性映射为 `海风猎手_01..` 与 `潮汐同盟_01..`。全部 **6 份 JSON 样本**与 **25 张 `2122 × 1606 px`（2.0x Retina 纯网页内视口裁剪，不含任何浏览器标签栏与地址栏）`.webp` 截图**均通过 [`scripts/audit_privacy.py`](web-console-reference/scripts/audit_privacy.py) 递归键/值正则扫描与 macOS `VNRecognizeTextRequest`（`Accurate`, `zh-Hans` + `en-US`）全图 OCR 审计，确认零凭据、零真实账号 ID、零真实玩家/联盟名及零浏览器 URL 残留。

---

## 一、离线静态种子词典样本（`docs/samples/web-console-reference/seed-dictionaries/`）

针对公开前端构建中置空或依赖登录后服务端下发的动态候选目录，本次完整导出原始脱敏响应并生成可直接内置于**托管控制台**的一体化离线静态种子词典 [`merged-offline-seed-catalog.json`](web-console-reference/seed-dictionaries/merged-offline-seed-catalog.json)（合成脚本见 [`scripts/build_merged_seed_catalog.py`](web-console-reference/scripts/build_merged_seed_catalog.py)）：

| 样本文件 | 来源接口与处理规则 | 核心规模与关键实测结论 |
| :--- | :--- | :--- |
| [`merged-offline-seed-catalog.json`](web-console-reference/seed-dictionaries/merged-offline-seed-catalog.json) | 融合公开构建 `82` 组基础候选 + `/api/game-config/options` 动态词典 + 世界地图场景元数据 + 阵型/英雄/海兽通用实体目录 | **共 `82` 组表单 `options`（空置候选集由 2 组降至 `0` 组）** + `6` 组子编辑器结构化目录（`homeland`、`discountShop`、`heroSupply`、`cityWar`、`ultraTrial`、`formationAndEntities`），可直接作为本地**托管控制台**开箱即用的离线种子词典。 |
| [`options-global.json`](web-console-reference/seed-dictionaries/options-global.json) / [`options-scoped.json`](web-console-reference/seed-dictionaries/options-scoped.json) | `GET /api/game-config/options`（无参全局 vs 带 `accountId` 角色域） | **关键事实**：无参请求与带 `accountId` 请求在服务端返回**字节级完全一致**的 `21` 类全量游戏词典，不含任何账号私有差异；补齐了静态构建置空的 **`antiqueSuits`（31 套藏品套装，含品质色与加成描述）** 与 **`treasureLootRewards` / `cargoRewards`（47 项搁浅货轮奖励）**，以及 **`disabledBuildings`（51 类建筑）**、**`orderMaterials`（152 项物资/农作物）**、**`seedStockItems`（13 类作物种子及 `min/max/default/step`）**、**`uniqueLotteryRewards`（22 项带赛季编号大奖）**、**`discountShop`（5 档折扣 × 27 项商品）**、**`homeland`（含 3 档额外体力钻石阶梯价）**、**`heroSupply`（5 类补给袋 / 18 项属性 / 10 档等级与解锁条件）**、**`cityWar`（双地图：S1 `疯狂水世界` 97 城 + S2 `黑潮侵袭` 281 城 + 角色/目标模式/默认指令）**、**`ultraTrial`（基础分 + 13 个 `raidId` 关卡难度组映射 + 31 组星级词条效果与分值）**。 |
| [`world-map-scenario-1.json`](web-console-reference/seed-dictionaries/world-map-scenario-1.json) | `GET /api/game-config/world-map?scenarioId=1` | 完整包含 `疯狂水世界`（`id: 1`）静态大地图几何：地图边界 `mapInfo`、**`97` 座城池坐标与等级元数据**，以及 **`6,272` 条按行游程编码的 `territoryRuns` 领地矩形数据**（无任何玩家动态归属字段）。注：S2 `黑潮侵袭` 的 `281` 座城池 ID 与名称清单已完整收录于 `cityWar.maps[1].cities`。 |
| [`role-entity-catalog.json`](web-console-reference/seed-dictionaries/role-entity-catalog.json) | 从 `player_records` 角色同步响应中仅剥离通用游戏实体定义，彻底丢弃个人账号/战力/在线状态 | 收录 `maxHeroes: 5`、**`6` 套阵型预设（如 `默认阵型` 等，含每套 5 个槽位的精确 `(x, y)` 棋盘坐标）**、**`20` 名种子英雄实体**（`heroId` + 中文名）及 **`2` 类战备室海兽品种**（实例 `uid` 已替换为静态种子占位符 `pet_seed_1..2`）。本地**托管控制台**可在此种子基础上合并全量英雄名录并支持玩家在离线态自主扩展新英雄/海兽词条。 |

---

## 二、真实运行快照与事件历史脱敏样例（`docs/samples/web-console-reference/runtime-samples/`）

为校准内置 `MockEngine` 的真实度与字段完备性，采集了在线运行态角色的 `protocol: 2` 双路轮询脱敏基准：

| 样本文件 | 接口与协议版本 | 覆盖广度与 `MockEngine` 校准要点 |
| :--- | :--- | :--- |
| [`evt-state.sanitized.json`](web-console-reference/runtime-samples/evt-state.sanitized.json) | `GET /api/game-accounts/evt-state` (`protocol: 2`) | 单次完整快照覆盖 **20 个活跃业务模块**（`运行状态`、`资源`、`登录与连接`、`工厂`、`农田`、`居民需求`、`贸易港口`、`建筑`、`海兽`、`装备厂`、`世界`、`世界BOSS`、`搁浅的货轮`、`海商王`、`博物馆探宝`、`不差钱商人`、`周活动`、`采集`、`兑换码领取`、`钻石统计`）。<br>**实测校准发现**：<br>1. **增量轮询差异**：首次无 `stateVersion` 请求下发 20 模块全量版式；后续 60s 携带 `stateVersion` 轮询仅下发本轮发生变化的 `5~14` 个模块子集。<br>2. **`资源` 卡头部统计结构**：实际采用 `layout.schemaVersion: 2` + `timeline: false` + `headerStats[]`（7 项：`角色 / 战力 / 金币 / 钻石 / 人口 / 加速器 / 招募卡`，带 `color: "blue"` 及大数 `rawValue`）。<br>3. **`工厂` 与 `农田` 多表复合版式**：`工厂` 同时携带结构化队列槽位（区分在产倒计时、`等待排产`、`空闲` 及建筑 `已禁用` 徽章）与多组 `tables[]`（配方库存/目标/解锁等级/原料红绿校验 + 跨需求源缺口表 + 最近排产操作表）；`农田` 同时携带 13 类作物备货状态表、6 块田块实时生长表与收割记录表。<br>4. **世界大地图 `visible` 开关**：线上 `projection.world.map` 实测默认下发 `visible: false`（默认仅渲染 3 舰队状态条、联盟兵线筛选图例与动态进度条兵线列表，隐藏 SVG 地图画布）；当 `visible: true` 时前端立即拉取 `world-map` 并渲染 SVG 领地栅格。本地 `MockEngine` 建议默认开启 `visible: true` 以直接展示完整 SVG 世界地图交互。 |
| [`evt-history.sanitized.json`](web-console-reference/runtime-samples/evt-history.sanitized.json) | `GET /api/game-accounts/evt-history?direction=older&limit=200` (`protocol: 2`) | 包含最新 **200 条跨模块结构化事件**与 **23 个模块的近 24h 计数汇总 `modules[]`**（如 `工厂: 2717`、`建筑: 323`、`不差钱商人: 78`、`采集: 67`、`世界: 65`、`登录与连接: 64`、`搁浅的货轮: 58` 等），完整涵盖 `availableFrom`、`liveCursor`、`nextCursor`、`hasMore`、`status`、`gains[].{name, count}`、`kv[].{label, value}` 与 `meta` 字段。 |

---

## 三、核心视图与五大专用可视化子编辑器脱敏截图清单（`docs/samples/assets/issue-15/`）

全部截图均为 `2122 × 1606 px`（`2.0x` Retina，`sea-salt` 浅海蓝皮肤），供 UI 原型（[原型验证 Vue 3 + Ant Design Vue 浅海蓝控制台骨架、Schema 表单渲染器与模块化日志抽屉](https://github.com/jiangdaolia/fkssj_scripts/issues/18)）与前端 1:1 还原逐项对照：

### 3.1 首页角色档案总览与批量控制（2 张）

| 序号 | 视觉样本资产 | 对照要点 |
| :---: | :--- | :--- |
| 01 | [`01-home-role-profile-grid.webp`](assets/issue-15/01-home-role-profile-grid.webp) | `sea-salt` 浅海蓝背景与底部双层海浪（`#eaf3f8` / `#d4e7f1` / `#c4dfe9`）、**角色档案**卡片 3 列统计明细、绿点运行态标识、`启动 / 停止 / 查看日志 / 修改配置` 四按钮栅格、右侧虚线「添加游戏账号」卡及左下/右下悬浮操作入口 |
| 02 | [`02-home-batch-actions-modal.webp`](assets/issue-15/02-home-batch-actions-modal.webp) | 左下悬浮「批量」展开菜单（`停止再启动全部`、`启动全部`、`停止全部`；注：商业配额项在本地**托管控制台**中按 ADR-0003 剥离） |

### 3.2 九大玩法期望配置页签、跨页签搜索与分享导入（11 张）

| 序号 | 视觉样本资产 | 对应页签 / 弹窗与对照要点 |
| :---: | :--- | :--- |
| 03 | [`03-config-tab-01-island.webp`](assets/issue-15/03-config-tab-01-island.webp) | **基地（`island`）**：顶栏返回 + 角色名 + `分享/导入` + `保存`、九大页签栏、页签内模块快速跳转框、`全部展开 / 全部收起`、基础设置（重连间隔、24h 托管时间网格）与建筑开关组 |
| 04 | [`04-config-tab-02-hero.webp`](assets/issue-15/04-config-tab-02-hero.webp) | **英雄（`hero`）**：英雄招募、英雄升级与英雄补给分组表单布局 |
| 05 | [`05-config-tab-03-antique.webp`](assets/issue-15/05-config-tab-03-antique.webp) | **藏品（`antique`）**：藏品寻宝与动态加载的 31 套藏品套装选择器 |
| 06 | [`06-config-tab-04-battle.webp`](assets/issue-15/06-config-tab-04-battle.webp) | **挑战（`battle`）**：队伍阵型设置入口、主线闯关（`Lv.6 解锁` 红字标注）、竞技场、试炼副本、积分赛与远征副本分组 |
| 07 | [`07-config-tab-05-world.webp`](assets/issue-15/07-config-tab-05-world.webp) | **世界（`world`）**：战报奖励、搁浅的货轮（含 47 项动态奖励筛选）、硅矿、世界 BOSS、海盗与雷达情报分组 |
| 08 | [`08-config-tab-06-guild.webp`](assets/issue-15/08-config-tab-06-guild.webp) | **联盟（`guild`）**：联盟募兵、联盟互助（两人/三人互刷联动）、联盟商船与不差钱商人分组 |
| 09 | [`09-config-tab-07-activity.webp`](assets/issue-15/09-config-tab-07-activity.webp) | **活动（`activity`）**：海商王跑船策略、周活动、极限试炼、走江踏浪等周期活动分组 |
| 10 | [`10-config-tab-08-welfare.webp`](assets/issue-15/10-config-tab-08-welfare.webp) | **福利（`welfare`）**：每日免费福利、特惠商店（5 档折扣 × 27 项商品多选）与每周/专属抽奖大奖选择 |
| 11 | [`11-config-tab-09-citywar.webp`](assets/issue-15/11-config-tab-09-citywar.webp) | **城战（`cityWar`）**：地图场景选择（`疯狂水世界` / `黑潮侵袭`）与三支舰队独立折叠开关 |
| 12 | [`12-config-cross-tab-search-modal.webp`](assets/issue-15/12-config-cross-tab-search-modal.webp) | **跨页签搜索弹窗**：右下悬浮 `🔍 搜索` 唤出的全页签关键词检索弹窗（输入 `货轮` 实时列出所属页签/分组命中项，点击跳转并高亮定位） |
| 13 | [`13-config-share-export-import-modal.webp`](assets/issue-15/13-config-share-export-import-modal.webp) | **配置分享与导入弹窗**：顶栏 `分享/导入` 弹窗（支持跨账号分享/导入与同网页跨角色复制，按 9 大页签勾选局部导出范围及隐私提示框） |

### 3.3 五大专用可视化子编辑器展开态（5 张）

| 序号 | 视觉样本资产 | 子编辑器路径与交互形态 |
| :---: | :--- | :--- |
| 14 | [`14-editor-01-hosting-time-window.webp`](assets/issue-15/14-editor-01-hosting-time-window.webp) | **精确托管时间窗（`basic.hostingTime`）**：`0..23` 共 24 小时双行点选网格 + 跨午夜区间文本输入框（示例中取消 `3` 点自动归并序列化为 `04:00-03:00（共23小时，北京时间）`）+ `恢复全天` 按钮 |
| 15 | [`15-editor-02-formation-plans.webp`](assets/issue-15/15-editor-02-formation-plans.webp) | **队伍阵型编辑器（`battle.formationPlans`）**：`队伍阵型设置` 独立模态框（最多 10 套方案管理、6 套解锁阵型预设切换、5 槽位棋盘站位编辑、已同步英雄与战备室海兽选择） |
| 16 | [`16-editor-03-hero-supply-puzzle.webp`](assets/issue-15/16-editor-03-hero-supply-puzzle.webp) | **英雄补给属性拼图（`hero.supply.puzzle`）**：`读取英雄名单` 同步按钮、多选英雄优先级列表、单英雄 18 项属性需求勾选与属性阈值设置、排除属性选择器及可折叠 `拼图补位规则` 说明 |
| 17 | [`17-editor-04-citywar-fleet-orders.webp`](assets/issue-15/17-editor-04-citywar-fleet-orders.webp) | **城战三舰队指令编排（`world.cityWar.fleets[0..2].orders`）**：确认启用新版编排后的有序指令卡片列表（支持 `进攻 / 防守 / 集结` 角色、`条件筛选 / 指定城市 / 跟随玩家` 目标模式、多选目标城/排除城、队列与守军阈值） |
| 18 | [`18-editor-05-ultra-trial-affixes.webp`](assets/issue-15/18-editor-05-ultra-trial-affixes.webp) | **极限试炼分难度词条评分（`activity.ultraTrial.manual.difficulties`）**：`简单 / 普通 / 困难` 三档难度独立页签、`按词条顺序递增星数挑战` 开关、实时总评分预览条，以及 31 组词条 `0星..5星` 分值点选与优先级排序行 |

### 3.4 「查看日志」分模块运行快照与事件历史抽屉（7 张）

| 序号 | 视觉样本资产 | 覆盖模块与版式特征 |
| :---: | :--- | :--- |
| 19 | [`19-logs-01-connection-and-resources.webp`](assets/issue-15/19-logs-01-connection-and-resources.webp) | 全屏抽屉顶栏（角色名 + `60秒自动刷新` + 可左右滚动的 24+ 模块分类胶囊栏 + 已加载事件统计条）、`登录与连接` 卡片与 `资源` 7 项头部统计卡片 |
| 20 | [`20-logs-02-factory-queues-and-gaps.webp`](assets/issue-15/20-logs-02-factory-queues-and-gaps.webp) | **`[工厂]` 结构化概览卡**：`工厂显示管理` 按钮、全局摘要徽章、逐座**生产建筑**（`选种厂 Lv.2 已禁用`、`海水提取厂 Lv.3`）的 6 槽队列状态卡与配方库存/目标/原料齐备度明细行 |
| 21 | [`21-logs-03-resident-orders-overview.webp`](assets/issue-15/21-logs-03-resident-orders-overview.webp) | **`[居民需求]` 状态卡**：**居民订单**交付统计、需求物资概览与经验/金币区间分布表 |
| 22 | [`22-logs-04-world-map-svg-and-fleets.webp`](assets/issue-15/22-logs-04-world-map-svg-and-fleets.webp) | **`[世界]` 城战与各方兵线面板**：联盟兵线彩色图例胶囊（含 `（我盟）` 标识）与带实时行军进度条、战力、起止点及剩余秒数的动态兵线列表（全部玩家与联盟名均已脱敏） |
| 23 | [`23-logs-05-seaking-market-and-ranking.webp`](assets/issue-15/23-logs-05-seaking-market-and-ranking.webp) | **`[海商王]` 独立活动卡**：船只航行概览、联盟/玩家累计利润排行榜与各港口商品实时报价/价差多表布局 |
| 24a | [`24a-logs-06-structured-event-timeline.webp`](assets/issue-15/24a-logs-06-structured-event-timeline.webp) | **`[建筑]` 82 座基地设施网格与最新事件摘要**：展示绿色收益标签（`英雄经验 ×2169`）、资源变化前后对比与 6 列响应式建筑等级卡片网格 |
| 24b | [`24b-logs-07-card-manager-modal.webp`](assets/issue-15/24b-logs-07-card-manager-modal.webp) | **`卡片管理` 模态框**：右下悬浮 `卡片管理` 唤出的分类显隐开关、拖拽手柄 + 上下箭头排序与 `恢复默认` 弹窗 |
