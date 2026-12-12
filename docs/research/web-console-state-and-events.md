# 参考站角色启停、运行快照与事件历史

工单 [解构参考站角色启停状态机、跨模块运行快照协议与事件日志面板结构](https://github.com/jiangdaolia/fkssj_scripts/issues/14) 的调研，供 [ADR 0003](../adr/0003-decoupled-web-console-and-pluggable-engine-contract.md) 定义本地**托管控制台**与**执行引擎**契约时使用。字段、卡片与世界子面板可从 [机器可读目录](web-console-state-and-events/module-projections.json) 导入。目录覆盖 25 个默认类别和 9 个世界子面板，并记录各专用结构、公共布局及源码定位。

参考站将**角色档案**的启停意图、运行详情和事件历史分开同步。同一次启动可以先显示「已启用」，再收到运行详情。事件页的快照和历史是并行的两次 GET，共用默认开启的 60 秒轮询。启停批处理严格串行，汇总为成功、跳过、失败、取消四类，同一组件的配额分支才有「待核对」。

## 证据范围

2026 年 12 月 13 日从公开首页下载 HTML、JS 和 CSS。首页第 171–172 行引用 `index-BZvY-Wkg.js` 和 `index-CoLK0HHZ.css`。用 AST 解析 JS，对字符串表的轮转校验式做静态求值，再定位解码后的属性访问、分支和渲染调用。下文的字节位置从 JS 原始 UTF-8 文件的第 0 字节起算。JSON 附件包含两份 bundle 的 SHA-256 和定位符。调研只读取这些公开静态资源，没有运行 bundle、访问本机浏览器会话、读取参考站私有会话数据或请求参考站业务 API。所列字段是浏览器读取或发送的证据，服务端的完整 Schema、持久化、鉴权和 HTTP 返回实例仍需由本仓库定义或验证。 [公开首页][html] · [JS bundle][js] · [CSS bundle][css]

## 角色档案与启停

### 列表与玩家同步投影

| 读取路径 | 前端消费与合并 |
| --- | --- |
| `GET /api/game-accounts/list` | 首先要求 `response.data.success`，从 `response.data.data` 取数组。按 `id` 合并运行记录。展示代码使用 `id`、`username`、`nickname`、`platform`、`server_name`、`server_id`、`expire_time`、`created_at` 和角色卡的可选 `roleCard`。 |
| `GET /api/game-accounts/player_records?ids=<逗号分隔标识>` | 原始响应体读取 `code === 200` 和 `data.results[]`。合格条目需有十进制 `id`、布尔 `isStarted`，`status` 转小写后排除 `error`、`failed`、`failure`。结果按请求的角色标识关联，缺项保留该角色上次记录。 |
| 角色档案卡片 | `isStarted` 表示托管启用，仅合格运行记录才显示已启用或未启用。已启用且 `runtime.status` 或 `status` 为 `resting` 时显示「托管休息中」。休息窗口的起止字段未从这条投影读路得到证实。连接状态另外取 `record.isOnline ?? isOnline`，外层 `status === "offline"` 或内层 `record === null` 时按离线处理。 |
| 卡片角色明细 | 取投影条目的 `record.roleCard ?? projection.roleCard`，昵称还可来自 `record.player.nickName/nickname` 或列表字段。角色卡读取 `nickname/nickName`、`serverName/serverNo`、`updatedAt`、`season`、`chipMine`、`level`、`power`、`gold`、`diamond`、`guildName`、`arenaRank`、`leagueRank/leagueScore/leagueDan`、`treasureLootRemaining/Total/Today`、`worldBossFought/Times`、`guildAidTimes`、`guildOrderTimes`。离线时角色卡统计留空，事件页有独立的快照保留机制。 |

`dWe` 先去重并截取前 100 个标识。最多三次读取，只补未匹配项，后两次等待 500 和 1000 毫秒。遇到 HTTP 4xx、取消或登录失效即停止重试。若指定 `expectedStarted`，优先收集匹配布尔值的记录，结束后仍会把最后一份合格但不匹配的记录回填。返回 `success, records, total, successCount, errorCount, reason`。因此「详情读取返回成功」只能证明收到了合格投影，不能证明都达到目标状态。

角色列表定时同步为 10 秒，跳过操作中的角色和正在处理的批量任务。页面隐藏、失去当前会话上下文或过期代际的响应不回写。列表代际与每个角色的更新序号防止迟到响应覆盖操作后的新记录。启动已接受后另安排约 2 秒间隔、至多三轮的可见页同步，观察到停止或用完次数时移出队列。 [JS bundle，`jHe` 3593723、`cWe/dWe` 3636579、`Pe` 3676030、角色控制与定时器][js]

### 单角色请求与过渡态

启动先重读角色状态。如果已启用，提示跳过；如果状态未知，终止。随后读取 `GET /api/game-accounts/{id}/expired`，要求 `success` 和 `data.isExpired` 布尔值，过期则阻止启动。停止直接走提交路径。两者均提交 `POST /api/game-accounts/{id}/{start|stop}`，请求体为空对象 `{}`，业务结果读 `success`，失败提示读 `message` 与 `data.msg`，特定 `code` 进入渠道再认证流程。启动响应或异常响应中匹配「账号已在运行」时作为幂等分支，更新已启用并重读。每个角色有独立的操作中标记，防止同角色重复提交。

`success` 后即用 `Ce` 就地更新现有记录的 `isStarted`，先提示启停成功，停止额外等 1000 毫秒再核对。随后 `Se(id, expectedStarted)` 补读 `player_records`。没有合格记录时提示「操作已完成，运行状态详情暂未同步，请稍后刷新」，保留就地更新的标记。承载这一过渡的是本地标记、成功响应与补读结果，没有观察到单独的运行快照枚举。补读若回填了相反的合格记录，随后显示服务端投影。 [JS bundle，`Ct` 3699817、`cWe/dWe` 3636579][js]

```mermaid
stateDiagram-v2
    [*] --> 待读取
    待读取 --> 待下发: 读取到合格角色状态
    待下发 --> 启动预检: 点击启动
    启动预检 --> 待下发: 已启用或预检未通过
    启动预检 --> 已提交: 未启用且未过期
    待下发 --> 已提交: 点击停止
    已提交 --> 待下发: 失败或需要再认证
    已提交 --> 已接受待同步: success 或启动已在运行
    已接受待同步 --> 待下发: 按合格投影更新
    已接受待同步 --> 待下一次同步: 未收到合格投影
    待下一次同步 --> 待下发: 自动或手动同步
```

### 顶部批量队列

`BatchAccountActions` 打开确认框时冻结可用目标 `{id, label}`，执行只取正安全整数标识并保留首次出现顺序。动作有 `start`、`stop`、`restart`。每项结果是 `{id, label, status, reason}`。进度由 `onProgress(done, total)` 更新，组件同时跟踪当前角色、写请求是否已提交与取消余项标记。每个角色顺序执行：重读 `isStarted`，必要时校验配额，提交目标动作，再排下一个。重启时先停止已启用角色，再启动同一角色。停止失败时本项结束。

| 结果 | 判定 |
| --- | --- |
| `success` | 最终启停响应 `success === true`。发出 `started(id, boolean)`，更新本地标记。 |
| `skipped` | 单向动作已达到目标状态，或启动/重启预检发现配额过期。 |
| `failed` | 状态或配额未知、业务拒绝、异常或重启的停止失败。HTTP 401/403 或 `Token invalid` 会将后续项标为取消。 |
| `cancelled` | 在读前、读后或提交前发现取消。当前已提交的写请求继续完成；重启可在成功停止后取消启动，此时原因显示「已停止，取消后未启动」。 |
| `unknown` | 同组件的配额批处理可产生「待核对」，在无法确认分配结果时停止后续分配。启停循环默认异常结果仍为 `failed`。 |

队列结束发出 `finished`，页面刷新角色列表以对账。处理中的离页由 `beforeunload` 保护。前端业务错误文本和步骤标记可作设计依据，本地执行引擎对「写请求发出但结果未收到」若需要单独的待核对态，应在本地契约显式定义。 [JS bundle，`BatchAccountActions` 2026403、`Dde`、`Vde`][js]

```mermaid
stateDiagram-v2
    [*] --> 确认
    确认 --> 逐项预检: 确认执行
    确认 --> [*]: 取消确认
    逐项预检 --> 归档本项: 未知为失败或已达目标为跳过
    逐项预检 --> 已提交: 预检通过
    逐项预检 --> 取消余项: 尚未提交时取消
    已提交 --> 归档本项: 成功或失败
    已提交 --> 取消余项: 重启已停止且取消后续启动
    归档本项 --> 逐项预检: 有剩余目标
    归档本项 --> 汇总: 全部处理完成
    取消余项 --> 汇总: 标记剩余目标
```

## 运行快照 `evt-state`

`GET /api/game-accounts/evt-state` 查询包含 `id`、`chatCursor`，已加载或完成探测后加 `stateVersion: revision`。公共读路校验响应体 `code === 200` 和 `data.success`，快照消费要求 `data.protocol === 2`。 [JS bundle，`PBe.get/poll/applyState` 3439048–3454205][js]

| 层级 | 字段与行为 |
| --- | --- |
| 快照元数据 | `online`、`limited`、`stale` 都检查字面布尔值；世界投影的过期状态还把 `limited === true` 纳入。顶层 `updatedAt` 使用 `Number(value) \|\| 0`，快照模块的更新时间独立用于渲染。 |
| 版本 | `revision` 用于后续轮询；在同一代际中，已有相同非空 revision 且返回的模块键只有 `聊天` 或为空时，视为可合并的部分状态。两个非空 `epoch` 不同时清空模块当前态、世界、聊天合并器，历史事件继续由独立存储管理。 |
| 模块映射 | `modules[模块名] = {layout, updatedAt, latest}`。模块 `updatedAt` 可为日期字符串或数值，缺省取 `latest.ts`。完整非空更新会清掉缺席模块的当前版式；部分更新合并。空 `modules` 以及没有聊天内容的 `unchanged` 响应保留现存版式。 |
| 运行状态投影 | `modules.运行状态.layout.projection` 提供 `world`、`activityList`、`activities.seaKing.status`、`guildShipOpen`、`cardPolicy`，并可带 `online/isOnline/started/status/stale` 供世界卡片判断连接。休息标记来自角色同步读路；快照顶层没有观察到客户端消费 `resting`。 |
| 聊天增量 | `modules.聊天.layout.chat` 接受全量 `messages/peers/loaded` 或增量 `cursor, reset, unchanged, upsert, order, peers, loaded`。按消息 ID 合并并重排，`reset` 清旧队列，`unchanged` 只推进游标。任何 `order` 项缺少对应消息会报错，保留上次有效状态。 |

### 25 个卡片类别

默认顺序为登录与连接、资源、世界、聊天、活动、海商王、联盟商船、工厂、农田、居民需求、联盟、建筑、贸易港口、博物馆探宝、闯关、装备厂、海兽、英雄、藏品、试炼副本、福利、钻石统计、竞技场、积分赛、远征副本。同一卡片类别可对应多个模块。 `cardPolicy.order/aliases/groups/hiddenModules/standaloneModules`、已知独立活动和世界专用模块影响合并、可见性和排序。活动与联盟按子模块编组；海商王仅在有效在线投影的 `activities.seaKing.status === "open"` 时独立展示，联盟商船由 `guildShipOpen` 决定。 [JS bundle，`vTe` 3081305、`EventCardView` 3343497][js]

公共 `layout` 提供摘要、标签、键值表、网格、动态列、排行和统计网格。进度条要求有限 `current/total` 和正的 `total`。网格限制 1–6 列，向下取整后回退默认 3 列。只有有效更新时间才让数字倒计时递减，零时等待下次同步。表通过 `columns[].key` 和可选 `colorKey` 从 `rows[]` 查值，卡片允许同一模块在不同快照中提供不同列。农田、建筑、藏品、试炼副本、钻石统计和远征副本沿用这套通用消费路径，业务列名由收到的布局指定。资源卡仅保留角色、战力、金币、钻石、人口、加速器、招募卡七项头部统计。 [JS bundle，`EventOverviewTable` 3252413、`EventCardView` 3343497、`sMe/pMe` 3127070][js]

结构化概览走 `layout.overview`，要求 `schemaVersion === 1` 和已知 `kind`。生产建筑使用 `factory`，居民订单用 `resident`，贸易港口用 `cargo`。英雄、博物馆探宝、海商王、联盟、福利、闯关分别有 `hero/museum/trade/guild/welfare/stage`。生产建筑用 `buildingId` 关联 `tableGroups`；配方显示库存与目标，队列区分空槽、在产和待收取。装备厂和海兽材料表可按物种筛选。聊天用 `world/system/private/guild` 四频道，私聊按 `peerId` 分组。它在同一次快照请求里带单独游标。 [JS bundle，`EventModuleOverview` 3181687、`HPe` 3233158、`EventChat` 3240343、`EventMaterialMatrix` 3264715][js]

### 世界地图与子面板

`projection.world` 需 `schemaVersion === 1`。客户端读取 `serverTime`、`season` 和 `sections[]`。一节为已知 key 或 `{key,eventTitle,eventModule}`，未列出的已知节会补齐。九节固定为 `fleet/reports/cargo/chipMine/boss/pirate/radar/resField/cityWar`，各自承载 `{known,data,config}`。校验 `known === true` 且 `data != null` 后渲染结构。舰队分当前和上一份；战报奖励按 `createdAt` 降序最多显示 20 条；搁浅货轮区分实际与估算进度及占领者字段；硅矿读本轮计数、舰队矿位和奖励时间；世界 BOSS 读最高伤害、名次和奖励档；情报读需求和奖励，资源地读容量和分布。世界页头另读 `resources.data.{techPoint,seed,gasoline}` 的数字字符串及战报功勋同步摘要。城战根据 `phase` 决定只展示下次开场或完整宣战、任务、舰队和在线奖励。 [JS bundle，`Awe` 2834601、`Gwe` 2856045、`WorldCardView` 3095629][js]

地图由 `WorldMapCanvas` 以 SVG 分层绘制。动态投影取 `world.map` 的基地位置、城市、舰队与图层，地图几何在源码中另有 `GET /api/game-config/world-map` 调用，查询 `accountId, scenarioId`，校验 `id/mapInfo/cities/territoryRuns`。滑轮以指针为中心缩放、指针拖动平移，双指缩放，点击图标进入城市、舰队、矿位或货轮详情。静态 `territoryRuns` 按行拆成领地矩形，动态行军以运行快照的时间作基准。离线或过期时沿用快照时间、暂停预测；基地定位、图层选择和详情仍可操作。 [JS bundle，`WorldMapCanvas` 2958591、`WorldMapDetails` 3003390、`WorldMapOverview` 3027798][js] · [CSS bundle，`.wm-canvas`][css]

## 结构化事件历史 `evt-history`

`GET /api/game-accounts/evt-history` 的查询为 `id`、`direction: "older" | "newer"`、`limit: 200`，可带 `cursor` 和 `module`。响应体同样先经过 `code/success` 检查，且 `data.protocol === 2`、`data.events` 为数组。

| 字段 | 消费方式 |
| --- | --- |
| `availableFrom` | 转数值，非零才替换；按毫秒日期展示现存最早记录。它可以晚于 24 小时窗口起点。 |
| `modules[]` | `{module, count}`，模块名需为字符串，`count` 走数值转换。别名汇总优先取规范名的计数；别名之间取较大值。显示计数至少覆盖已加载的可见事件数。 |
| `liveCursor` | 初次全局 `older` 页之后保存为增量入口。 |
| `nextCursor, hasMore` | `newer` 推进优先 `nextCursor`，其次回复中的 `liveCursor`，最后沿用原游标。模块 `older` 只记录 `nextCursor`，且 `hasMore === true` 才视为可继续加载。 |
| `direction` | 客户端发送并按请求方向走流程。当前 build 没有读取响应 `direction` 的证据。 |
| `events[]` | 最小接收门槛为字符串 `id`、非空字符串 `module`、有限数值 `ts`，按毫秒时间处理。事件展示读 `status/title/desc/waitReason/errorReason`、`kv[].{label,value}`、`gains[].{icon,name,count}`；另消费 `silent` 与 `meta.logModule/cardHidden/layout.timeline`，以及 `meta` 的等待、错误和旧布局回退字段。 |

事件按规范模块与 ID 去重，按 `ts` 降序，再按 ID 降序。 `failure/error` 归一为 `failed`，其余已知的 `success/failed/warning/waiting/running` 保留，缺省 `info`。静默事件和超出客户端 24 小时窗口的事件会丢弃；`meta.layout.timeline === false` 不进时间线。当前态与历史的最新条目比较 `ts`，历史条目 `meta.cardHidden === true` 不作为卡片摘要。旧版允许从事件 `meta.layout` 合并状态，v2 以独立 `evt-state` 为准。 [JS bundle，`Fve` 2221547–2229053、`EvtTimeline` 2256116、`PBe.applyHistory` 3439048 起][js]

### 并行轮询、历史回翻与通知

1. 打开事件页即启动 `evt-state` 与无游标的全局 `older` 历史请求，走 `Promise.allSettled`，各路完成即可发布。历史初始化成功切到 v2。此后每轮仍并行，历史走全局 `newer`，最多读 5 页；`hasMore` 为假或游标未前进即停。
2. 默认自动刷新为 60 秒，取消勾选会清除定时器。隐藏页跳过轮询，重新可见且自动开启时立即刷新。隐藏逻辑没有主动取消当轮已发请求；关闭、角色或会话切换会 `abort` 并切代际，忽略晚到响应。手动刷新在 v2 复用当轮逻辑，探测或旧版状态下可重新探测。
3. 展开模块历史后走独立 `older`，带 `module`，随后使用该模块的 `nextCursor`。模块分页保存 `queryModule, loading, loaded, error, cursor, hasMore, count`，同模块只允许一个在途请求。游标请求遇到 400/410 会去掉游标重取头页；若原请求为 `newer`，改用回复的 `liveCursor` 结束本轮补页。
4. 任一探测读路返回 404/405/501 时可切换到旧版。旧读路为 `evt-stream-poll`，参数 `lastLine/streamId/stateVersion`；再不支持则显示不可用。v2 失败后保留已读取结果并在后续刷新重试。
5. 时间线距离顶端不超过 8 像素时自动纳入新记录。离开顶端时，用当前显示的第一条事件 ID 作锚点，缓冲新增条目并展示「N 条新记录」提示；点击纳入缓冲并回到顶端。更早记录按页追加到时间线，按钮提供加载和失败后重试。24 小时内的完整覆盖依赖服务端已有记录，升级前丢失的历史不会补回。

[JS bundle，`PBe.poll/history/loadOlder` 3439048–3454205、`LogViewModal` 3462058、`EvtTimeline` 2256116][js]

### 卡片显隐、排序与上次已知状态

「查看日志」打开全屏对话框 `events-page-wrap`，含顶部分类、自动刷新开关、卡片区与每卡片的可折叠历史；卡片管理另开面板。管理面板拖动手柄或点上下箭头排序，勾选切换显隐后需保存。存储键为 `fkssj:evt-cards:v1:<accountId>`，值为 `{"version":1,"order":["世界","聊天"],"hidden":["活动"]}`，数组保存类别名。只接受正安全整数角色标识，损坏或版本不符的存储落回空数组。读取时过滤空白、超过 80 字符或保留的类别名，去重并截取前 100 项。排序与默认分类合并；写入失败时当前页面仍应用变更。分类隐藏仅影响渲染。队列启停与**期望配置**走各自的读写路径。 [JS bundle，`Jze` 3422420、`EventCardManager` 3428266、`LogViewModal` 3462058][js] · [CSS bundle，`.events-page-wrap` 与 `.evt-history-scroller`][css]

同一角色、同一代际内，读路失败、离线、受限或过期可保留最后一份有效**运行快照**。世界卡片显示「离线 · 上次记录」或「数据过期 · 上次记录」，时间推演停在快照；若进入事件页时已有角色投影，可在 EVT 返回之前用它作初始世界投影。空响应或请求失败不会清空历史；历史读路可独立推进。收到新的非空、完整模块映射时，缺席模块的当前布局会被清除；切换角色、重建会话或 `epoch` 变化也可能清除对应当前态，防止误用旧角色、旧进程的数据。参考站在当前打开的事件页内存中保留快照。关闭后重开会重建存储，并可从角色投影重新初始化。**运行快照**跨刷新、跨进程的本地持久化由本仓库按 ADR 0003 定义。 [JS bundle，`Fve.replaceStates` 2221547 起、`Awe` 2834601、`WorldCardView` 3095629、`PBe` 3439048][js]

[html]: https://fkssj.aigame360.com/
[js]: https://fkssj.aigame360.com/assets/index-BZvY-Wkg.js
[css]: https://fkssj.aigame360.com/assets/index-CoLK0HHZ.css
