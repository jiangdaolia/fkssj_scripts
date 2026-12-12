# 九大玩法期望配置与浅海蓝主题调研

参考站的表单包含 **672 条字段描述**，其中 **624 条参加跨页签搜索、48 条标为隐藏**。表单描述、持久默认树、分享白名单分别由不同数据结构定义。托管控制台可以在本地使用同一份字段描述渲染和搜索，用独立白名单校验导入，并保留执行引擎和运行快照的契约边界。

## 一手资料与机器可读附件

本次只读取了公开首页、首页直接引用的 JavaScript 和 CSS。通过静态语法树提取字段表、默认树、候选和分享类型，计算字符串表旋转来定位混淆符号，再按调用链对照渲染、规范化、校验和导入。附件附有资源 SHA-256。业务服务的持久化、动态候选实时值及执行引擎实际行为仅能从客户端契约推断。本文出现的符号均指同一份 JavaScript 构建。 [公开首页](https://fkssj.aigame360.com/) · [index-BZvY-Wkg.js](https://fkssj.aigame360.com/assets/index-BZvY-Wkg.js) · [index-CoLK0HHZ.css](https://fkssj.aigame360.com/assets/index-CoLK0HHZ.css)

| 附件 | 内容 |
| --- | --- |
| [schema.json](web-console-config-schema/schema.json) | 672 条字段、分组、展示顺序、初始默认树、显隐表达式、静态搜索索引 |
| [options-catalog.json](web-console-config-schema/options-catalog.json) | 82 个公开候选集合，含三组由基础目录派生的候选 |
| [share-schema.json](web-console-config-schema/share-schema.json) | 当前分享与兼容导入白名单、页签归属、载荷和大小限制 |
| [migrations.json](web-console-config-schema/migrations.json) | 旧路径和旧字面值映射、兼容形态、证据符号 |
| [editors.json](web-console-config-schema/editors.json) | 五个专用子编辑器的类型树、默认形态、约束与候选依赖 |
| [sea-salt.json](web-console-config-schema/sea-salt.json) | 配色值、选择器、断点及布局声明 |

## 九大玩法 Schema

`e_e` 以 JSON 字面量声明字段，`U_e` 暴露表单数据，`q_e` 给出页签次序，`X_e` 深拷贝 `hbe` 生成初始期望配置。表内顺序按 `q_e` 和各字段的原始出现位置保留。

| 页签 | 源键 | 条目 | 隐藏 |
| --- | --- | ---: | ---: |
| 基地 | `island` | 168 | 16 |
| 英雄 | `hero` | 40 | 3 |
| 藏品 | `antique` | 12 | 2 |
| 挑战 | `battle` | 42 | 0 |
| 世界 | `world` | 167 | 0 |
| 联盟 | `guild` | 48 | 0 |
| 活动 | `activity` | 145 | 20 |
| 福利 | `welfare` | 18 | 0 |
| 城战 | `cityWar` | 32 | 7 |
| 合计 | | 672 | 48 |

- **字段描述。** `tab → section → collapseGroup` 是展示层级。字段可附带 `sectionNote`、`notice`、`hint`、`tooltip`、`companionPath`、`companionLabel`、`fixedItems`、`maxItemsPath`、`nullable` 等属性。附件原样保留源键、数值范围、单位和候选键，用 `ordinal` 提供稳定源顺序。`referenceLine` 来自字段数据，表示参考定位信息。城战字段实际存于 `world.cityWar`，基地同样会渲染 `basic` 和 `gather`；页签键与存储根独立。证据为 `e_e`、`q_e`、`ConfigFieldControl`。
- **默认值与存储。** 668 条描述可从 `hbe` 直接取值。`@recruit`、`@supplyRetained` 与 `@guildAid` 是三条派生展示项。`activity.ultraTrial.manual.difficulties` 初始缺失，编辑器提供旧难度回退。保留缺失、`null`、空数组和空字符串的语义，尤其是新版城战与试炼方案。兼容路径可以存在于导入白名单中而没有表单项，例如 `activity.extremeTrial`。证据为 `hbe`、`Y_e`、`Lxt`、`Jbe`。
- **显隐。** `Z_e` 先排除 `hidden`，再对全部 `when` 条件取 AND。无冒号时把路径值转为布尔；冒号后按 `|` 枚举，标量做字符串严格相等，数组做成员判断；`!` 对整项结果取反。例如 `world.cityWar.fleets.0.roles:goto` 表示旧角色列表包含 `goto`。
- **派生开关。** `@recruit` 取碎片与常规招募任一开启，`@guildAid` 取互助与求助任一开启，`@guildHelpActive` 还需要互助或接力帮助。三组 `@cargoAvoid0..2` 各自读取对应货轮舰队，跟踪其避战联盟数值或规范化后的玩家名单。`@supplyRetained` 取英雄属性并集，任一英雄空选则返回 `null`，表示不限属性。证据为 `Y_e`、`Rxe`、`uye`。
- **动态规则。** `Q_e` 在三人互刷把指定昵称字段显示为「帮助谁」，并可重排联盟互助领奖字段；`ewe` 可给货轮固定奖励加锁定提示、按当队奖励数量调整匹配上限，给水位和钻石条件加上下文提示。设置写入函数还会联动需求优先级以及三人互刷的求助和帮助状态。范围元数据给出表单初始约束，联动后仍需走保存校验。证据为 `Q_e`、`ewe`、`hwe`、`xwe`、`Qye`。
- **搜索。** `kht` 建立全页签静态索引，排除隐藏字段，保留暂因 `when` 而不可见的字段。索引包含主/伴随标题、页签/分组/折叠组、提示、点路径、静态候选标签，并给联盟指定昵称字段添入「帮助谁」。查询先做 NFKC、区域小写、折叠空白和去首尾空白；分词全部命中才入选，标题命中全部词的结果优先，同档保留源序。跳转会打开所属页签并定位；字段尚不可见时用 `Sht` 显示不满足的可编辑前置字段，`@guildHelpActive` 拆成 `@guildAid`、`guild.help`、`guild.continueHelp`。证据为 `wht`、`kht`、`Sht` 和搜索弹窗。

## 跨角色复制和分享导入

### 复制与私有字段

复制从源角色档案的已保存设置读取，检查响应对象和 `basic.reconnectInterval`，用 `hwe` 规范化并执行 `xwe` 等校验。运行时会注入当前角色线路设置以完成表单规范化，再由 `Obe` 删除整个 `proxy` 后提交。单目标当前页复制提交规范化设置，批量复制使用 `mode: "patch"` 和同一份剔除私有字段后的设置。成功和失败按角色反馈，失败目标可以重试。未保存编辑需要先保存才能成为复制源。账号登录信息和角色档案元数据在期望配置树之外，好友及成员名单等仍可随分享传递。证据为配置页「复制到其他号」两个分支、`Obe`、`Ixt.schema`。

已知私有叶子是 `proxy.fishManager.baseUrl` 和 `proxy.fishManager.fishApiBase`。线路校验 `Ibe` 要求 HTTP(S)，拒绝含用户名、密码、查询或片段的地址。分享白名单在整个 `proxy` 根上排除该分支。

### 分享载荷与页签归属

```json
{
  "format": 1,
  "project": "fkssj",
  "schemaVersion": 1,
  "config": {
    "world": {
      "cityWar": {"enabled": false}
    }
  }
}
```

- `dxt` 将基地映射到 `basic/island/gather`，活动映射到 `activity/world.trade/world.weekOrder`，福利映射到 `welfare/shop`，城战映射到 `world.cityWar`，其余各取同名根。最长点路径前缀赢得归属，因此选世界不会附带单独城战页签，也不会附带分属活动的海商王和周订单。全量用同一格式联合九个页签；选择缺省等于全选，空选择及未知键报错。数组整体归属到其所在叶子。证据为 `dxt`、`bxt`、`xxt`。
- 外层传递支持 16 位 `[A-Za-z0-9_-]` 短码或六段完整文本 `杰尼龟~疯狂水世界~生成:{时间}~有效期:24小时~到期:{时间}(UTC+8)~{短码}`。显示时间使用 UTC+8，过期时间来自解析后的记录。该参考站短码依赖其服务，按 ADR-0003 实施时，本地托管控制台可直接消费上面的离线 JSON 载荷。证据为 `Jmt`、`lbt`、`ubt`、分享弹窗。
- `tbt` 检查 UTF-8 JSON 最大 48 KiB、深度 12、节点 12000、单数组 1024 项、单对象 512 键、键长 100、字符串长 256，数字需有限且绝对值不超过 `10^12`。禁止原型相关键，并在白名单处理时排除登录凭据类键名。`nbt` 收窄到白名单类型并记录忽略项，支持普通对象、数组、有限数字、布尔、字符串、可空类型、受键正则约束的 `record` 和 `json`。`Lxt` 接受兼容输入，`Ixt` 定义当前字段。

### 局部导入与批量 patch

1. **预览。** `Rxt.preview` 先检查体积与形状，迁移旧键，再校验 `format/project/schemaVersion` 并筛选白名单。对象递归合并，非对象叶子整体替换，显式 `false`、`0`、空字符串及允许的 `null` 都有意义。随后与目标角色档案期望配置合并，规范化并运行跨字段校验，返回变化分组、项数、忽略路径和 `batchPatch`。单角色弹窗应用到当前草稿，仍需点击保存。
2. **兼容合并。** 硅矿、货轮、城战与玄龟舰队数组在预览阶段先按目标舰队索引拼合，保留条目内缺省字段。极限试炼按难度递归合并；新难度先填三项默认字段。若规范化会改变分享范围之外的字段，预览报关联冲突。源码允许补入两个随载荷发生变化的关联项：种子备货与水位对应的 `island.factory.seedStockMin`，以及农田需求优先级对应的 `island.farm.demandSpeedUpSources`。最后用 `abt` 投影规范化值，生成只涵盖导入范围的 patch。证据为 `Rxt`、`obt`、`abt`。
3. **批量导入。** 前端校验目标 ID 是角色列表里的正整数并去重，检查短码过期时间。有批量适配器时发送 `{accountIds, mode:"patch", patch, replacePaths, deletePaths, expiresAt}`，轮询逐角色结果。`hbt` 标出对象形态的 `record/json` 替换路径，普通 Schema 对象递归，数组整段替换。无批量适配器时可逐角色读取当前设置、预览/合并、保存，记录成功和失败，登录失效或短码过期后停止继续保存。证据为 `hbt`、`vbt`、`gbt`、批量导入弹窗。
4. **保存校验。** `xwe` 检查开启功能所需的时间、互刷、候选和阈值。周活动时段在当天结束，允许 `24:00` 且须晚于起点；精准托管时间使用另一套跨午夜规则。三人互刷要求帮助、求助和接力物品；货轮固定奖励不可同时位于排除项，匹配多个奖励时有效项数至少 2，命中数须落在 `2..min(20,候选数)`。追杀、跟随及避战名单使用英文逗号或换行，最长 256 字符，去空白与重复后以英文逗号连接。分享预览走 `Rxt` 内列出的专用校验组，其入口与整页保存不同。证据为 `xwe`、`cye`、`Zme`、`Bxe`、`Xxe`。

### 旧字段兼容

迁移表记录新字段优先、按索引复制、移除旧字段及字面值转换。例如 `island.factory.keepBusy → produce`，`world.treasureLoot.hours` 向三支舰队补齐各自缺少的 `hours`，`guild.merchant.minWaterCoinRed/Orange/Purple` 折入 `minCoins.large/medium/small`。联盟互助对象会铺平成控件字段，`activity.extremeTrial` 转入 `activity.ultraTrial`。英雄补给包含原属性、等级、垃圾袋品质编号等字面值迁移。读取时 `hwe` 会对明确支持的空值和旧布尔模块形态归一，再依据默认树回填。证据为 `hwe`、`xxe`、`zxe`、`b_e`、`c_e`、`Fye`、`T_e`、`z_e`。 [迁移表](web-console-config-schema/migrations.json)

## 五个专用子编辑器

| 编辑器 | 持久化结构与约束 | 候选和证据 |
| --- | --- | --- |
| 精确托管时间窗 | `basic.hostingTime` 是字符串。空字符串代表全天。每段 `HH:mm-HH:mm`，用英文逗号分隔，开始是 00:00–23:59，结束可为 24:00，起止不可相等。结束早于开始时跨午夜，按北京时间使用包含起点、排除终点的分钟掩码合并并序列化；编辑器不能保存零分钟。 | 无候选。解析 `Xme`，序列化 `Jme`，校验 `Zme`。 |
| 队伍阵型 | `battle.formationPlans[] = {id,name,formation:{presetId,petUid,heroPositions:[{heroId,pos:{x,y}}]}}`，最多十套。ID 唯一，名称 1–80 字符，至少一名英雄，英雄与坐标不可重复。候选可用时校验阵型解锁、最大人数、可用槽位、已拥有英雄和海兽；`petUid:"0"` 可留空海兽。主线另存 `battle.stage.formationPlanIds`（缺省为 `"all"`，也可给有序 ID 数组）和 `battle.stage.useFormationPlans`。 | 按角色同步的阵型上下文 `presets`、`slots`、`heroes`、`pets`、`maxHeroes`；`Yxe`、`Xxe`、`Gxe`。 |
| 英雄补给属性拼图 | `hero.supply.puzzle.heroes[] = {heroId,attributes:number[],thresholds?:{[属性ID]:number}}`。英雄和属性的数组顺序即优先级。阈值只允许已选择的属性，0–100000，0 为不限。空属性列表表示无偏好。合成另外读取 `retainMinLevel/retainMaxLevel`、`targetLevel` 和派生保留属性，保留区间双端须有效且首端不得大于末端。 | `supplyAttributes`、`supplyMinLevels`、`supplyRetainLevels`、`supplyMergeLevels`；角色同步英雄名单；`Lxe`、`Rxe`、`Bxe`、`Dxe`。 |
| 城战三舰队指令 | `world.cityWar.fleets[0..2].orders[]` 保存有序指令，第一条符合条件的优先。缺失走旧 `roles/gotoCityId/reattack` 语义，空数组启用新版且无城市指令。指令包含 `role`、`targetMode`、城市列表、队列/守军筛选、跟随玩家和舰队、复攻及最低己方守卫数。支持进攻、防守、集结跟随；防守的指定城市会保留旧值，通常编辑为条件或跟随。整数边界和各字段默认值在附件。 | `cityWarMaps`、`cityWarR4Slots`、`cityWarR4Ranks`、旧 `roles/cities`。新版目录 `maps[].cities`、`roles`、`targetModes`、`orderDefaults`；`tge`、`lge`、`sge`、`cge`、`Wht`。 |
| 极限试炼分难度词条 | `activity.ultraTrial.manual.difficulties["0"|"1"|"2"] = {affixIds,incremental,affixPriority}`。词条 ID 对应星级，优先序存词条组 ID。按 `raidId` 与难度限定可用词条组，每组只能选一星级；有效评分为 `baseScore + Σlevel.score`，无匹配难度、非法词条或组冲突时预览不可用。手选方案独立保存，旧 `difficulty/affixIds` 可转换为初始方案。 | `ultraTrialModes`、`ultraTrialDifficulties`；动态 `ultraTrial.baseScore/groups[].levels/stages[].difficulties[].groupIds`；`ldt`、`Ybe`、`Jbe`。 |

角色同步候选用于解释选择及校验上下文。离线时仍可保留已保存的英雄、城市、阵型或词条 ID，待相应目录可用时补齐显示。公开构建中的静态默认目录见 [候选附件](web-console-config-schema/options-catalog.json)。

## sea-salt 色板与响应式布局

入口 `index.html` 直接声明 `data-skin="sea-salt"`。专属规则以 `html[data-skin=sea-salt]` 覆盖基础外观，主要使用色值字面量。构建中的状态色取自角色卡基础组件。 [公开首页](https://fkssj.aigame360.com/) · [index-CoLK0HHZ.css](https://fkssj.aigame360.com/assets/index-CoLK0HHZ.css)

| 部位 | 参数 |
| --- | --- |
| 首页背景 | `#eaf3f8`，底部双层波形颜色 `#d4e7f1` 和 `#c4dfe9`，尺寸 `100% 240px`，底部居中固定、不平铺，容器最低 `100dvh` |
| 顶栏 | 背景 `#fcfeff`，边框 `#d3e3ed`，阴影 `0 2px 10px #234e6808`，标题强调色 `#287eae` |
| 角色卡 | 卡面 `#fcfeff`，边框 `#d3e3ed`，名称 `#263d4b`，常态/悬浮阴影 `0 4px 16px #234e6810` / `0 8px 24px #234e681a`，圆角 16px |
| 新增卡 | 背景 `#fcfeff80`，虚线边 `#9bbdcc`，文字 `#497b96`；悬浮时实色卡面与强调色边框 |
| 状态 | 活跃 `#4ade80`，停止或不活跃 `#94a3b8`，错误 `#ff6b6b`，缺失配置提示 `#cf1322` |
| 配置页 | 基础背景 `#f0f2f5`，按页签、分组标题和可折叠组组织 |

- **导航。** `wst/kst` 对应作用域 `data-v-0d4e5a36`，高 56px。左侧放标题和水平菜单，含首页、条件展示的福利入口和转移配额，更多入口可折入菜单。右侧余额和用户菜单提供个人中心及退出。到 768px 时左右间距收紧，菜单项横向内边距 8px；到 374px 时为 4px、字号 13px。配额、余额及平台账号菜单是参考站结构，依据 ADR-0003 的领域范围取舍。证据为 `wst/kst`、`.navbar`、`.nav-menu`。
- **角色卡栅格。** `.accounts-grid[data-v-3ef07c0e]` 使用 `repeat(auto-fill,minmax(min(100%,400px),1fr))`，卡间距 12px，内容容器外层内边距 20px。到 768px 强制单列，到 480px 卡片内边距收至 `12px 8px`、内容容器收至 `16px 8px`。悬浮角色操作入口底距基准 48px，批量入口 100px，更新日志入口 36px，均在基准上加 `env(safe-area-inset-bottom)`。公开入口 viewport 未声明 `viewport-fit=cover`，CSS 中这些值依赖设备提供的安全区环境值。
- **分组表单。** 配置页作用域 `data-v-82288bfa`。Ant 表单横排，标签左对齐，标签与控件按 8/16 列，常规表单项间距 16px。宽控件整行堆叠，标签底部留 8px。到 600px 顶栏左侧变为两行（返回按钮跨两行）；到 576px，移动端标签/控件按 36%/64%，标签可换行，组标题分隔线允许换行，特定长选择器和宽控件切为上下 100% 布局。折叠控制按钮可换行，按钮间距 8px。 [样式附件](web-console-config-schema/sea-salt.json)

## 交付校验与边界

附件以同一构建的源数据为基准校验总条数、各页签与隐藏数、字段原序、默认值、静态候选引用、搜索条目、分享白名单及五个编辑器的结构。浏览器会话、私有角色资料和业务 API 未参与取样。实际部署时，托管控制台的离线候选、配置落盘与运行快照仍按 [ADR-0003](../adr/0003-decoupled-web-console-and-pluggable-engine-contract.md) 定义实现。
