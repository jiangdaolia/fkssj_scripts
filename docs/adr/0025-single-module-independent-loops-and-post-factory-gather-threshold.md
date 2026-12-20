# 单模块独立循环与工厂后置 80% 滞回补采

原三模块受控循环在每次冷却到期唤醒时都会全局复位全部 `FinishScope.CYCLE` 任务，导致任意一个模块（如农作物成熟或博物馆到期）唤醒都会顺带把工厂与拾荒/钓鱼/潜水打包重跑一遍，且基础原料只要未 100% 满仓就会反复进场。我们决定将控制台默认循环重构为**模块独立循环**：**农作物**（`island.farm`）与**生产建筑**（`island.factory`）各自维护独立唤醒时刻，连同既有博物馆探宝与 5 个每日激励广告各自按开关与到期时刻独立唤醒、同窗撞车时按优先级依次执行；同时将**拾荒 / 钓鱼 / 潜水**改为仅在工厂循环正常结束后触发的**低水位补采**，强制刷新工厂后 7 行基础原料实时水位，按子场景独立判定负责的任一基础原料仓储占比 `< 80%`（精确有理数比较）才进场，进场后仍一次性补满退出形成滞回缓冲。

## Considered Options

- **保留三模块打包全量复位循环（已放弃）**：每次常规唤醒全局复位农田、工厂与采补，实现简单，但农场与工厂节奏天然不同步，导致大量跨模块空扫与无谓窗口驻留。
- **把基础原料采补也做成独立定时循环（已放弃）**：基础原料消耗主要来源于工厂排产；把采补挂到独立定时器既容易在工厂未消耗时无效巡检，也无法保证排产消耗后第一时间补齐。
- **触发阈值采用绝对数量 `< 80` 或超过 80% 即提前撤回（已放弃）**：实机基础原料上限达数千（如 `3800`），绝对值 `< 80` 仅剩约 2% 会导致工厂提前缺料；而在 80% 即停会失去滞回空间，导致下轮稍有消耗又频繁进出子场景。

## Consequences

- **唤醒隔离与同窗撞车**：各单模块循环组（农场、工厂）跑完后以非持久化 `WAITING_SCHEDULE` 写回自身独立下次唤醒时刻（农场 = 第 1 波成熟 + 2 分钟、无在田保底 5 分钟；工厂 = `max(最短在产完工, 5 分钟底线)`、无在产保底 5 分钟），冷却到期仅激活已到期模块；冷启动及护栏恢复（人工退让/手动暂停/托管休息）清场后首轮全部已启用模块就绪建账。
- **工厂后置采补与兜底边界**：仅工厂循环正常收尾且无降级时武装采补并失效 `FACT_HUD_BASIC_MATERIALS` 强迫重读最新水位；工厂关闭、暂停或降级时不触发采补。极端情况下某原料精确上限 `cap` 未知且未见满仓红条时，保守允许进场并依赖子场景第 0 秒满仓短路兜底。
- **配置与兼容性**：`80%`（`0.80`）先作为默认常量并支持内部策略覆盖，继续尊重 `gather.salvage / fishing / diving` 开关，不改动前端表单、`schema.json` 或配置分享码；既有全量扁平调度模式（`cycle_loop_policy=None`）与既有单模块离线回放契约保持兼容。
- **后续演进修订（任务级白名单与主线闯关挂机奖励 5h±20% 接入，Issue #195）**：`CycleLoopPolicy` 扩展 `allowed_task_ids` / `is_task_allowed(module_id, task_id)` 任务级白名单能力，控制台默认单模块独立循环经 `include_stage_afk=True` 精准放行 `welfare.daily:idle_chest`（不顺带放开同模块的 `evening_tasks` / `redeem_codes`）；该任务与 `battle.stage.adAfk` 共享 `_stage_afk_common.py` 实机标定弹窗坐标、完整 ROI、稳态重抓与 `RED_BACK_PT` 规范撤退链路，按 `5h ± 20%`（4~6 小时）固定持久化冷却周期直接领取免费挂机奖励（不点「升1级」）；当进场检测到挂机时长 `< 1 分钟` 或领奖提示无可领（如玩家刚手动收取）时，绝不盲点或触发降级报错，直接以 `claimed_made_progress=False` 的持久化 `WAITING_SCHEDULE` 顺延下一次 `5h ± 20%` 冷却（不改 `idle_chest_last_claimed_at`），并将 `idleChestNextDueAt` 纳入单模块独立循环的休眠唤醒候选 `min(...)` 计算。
- **后续演进修订（跨服积分赛挂机奖励 5h±20% 接入，Issue #199）**：新增 `battle.league`（`capability_status="partial"`，暴露一等短原子任务 `battle.league:hangup_reward`），经控制台默认单模块独立循环 `include_league=True` 放行并受 `battle.league.enabled && battle.league.hangupReward` 门控；进场经 `挑战 → 积分赛` 验真后解析「累积收益：`cur/cap`」，若 `cur == 0` 或点击蓝箱弹出「【奖励规则】」则不降级报错、直接顺延下一次 `5h ± 20%` 持久化冷却（`cooldowns_json["battle.league:hangup_next_due_at"]`）；领取成功观测到「恭喜获得」/ 累积收益下降 / 积分币增加后写入下一次 `5h ± 20%` 冷却，并将其纳入休眠唤醒候选 `min(...)` 计算（`league_hangup_due`）。
- **后续演进修订（竞技场每 9 小时定时扫荡接入，Issue #210）**：新增 `battle.arena`（`capability_status="partial"`，暴露一等可抢占自治任务 `battle.arena:sweep`），经控制台默认单模块独立循环 `include_arena=True` 放行并受 `battle.arena.enabled && battle.arena.sweep` 门控（遵守 `keepTickets`，默认 `0` 即扫荡完所有挑战券）；进场经 `挑战 → 竞技场` 验真后解析左上角票数 `cur/max`，若 `cur <= keepTickets` 则零点击直接写入下一次 9 小时持久化冷却（`cooldowns_json["battle.arena:sweep_next_due_at"]`，留票 `> 0` 时按 `min(9h, max(1h, (max - 1 - cur)h))` 防 10 票溢出）；扫荡时仅点击右侧「扫荡」按钮左侧零黑名单安全区并经 HSV 激活红态守卫（严禁点击灰色禁用态、「挑战」「刷新对手」或任何买票入口），以票数递减/飘字「扫荡成功」/按钮红转灰作为正交证据，扫完至目标留票线后写入下次冷却并纳入休眠唤醒候选 `min(...)` 计算（`arena_sweep_due`），OCR 异常、无扫荡行、无变化或被抢占未扫完时严禁写入冷却。
- **后续演进修订（跨服积分赛 9h±10% + 23:00 前清票保底自动挑战接入，Issue #200）**：在既有 `battle.league` 模块新增一等自治任务 `battle.league:challenge`（与 `battle.league:hangup_reward` 共享 `_league_common.py` 进出场门禁与规范撤退，遵循 `CODING_STANDARDS.md` #3），受 `battle.league.enabled && battle.league.challenge` 与 `keepTickets`（默认 `0`）门控，仅在 `Asia/Shanghai 06:00–23:59:30` 开放期内进场（休赛期零点击顺延至 `max(06:01, stored_due)`）；持久化维护常规 `9h ± 10%` 冷却（`battle.league:challenge_next_due_at`）与每日 `22:45` 23 点前清票保底标记（`battle.league:challenge_pre23_drained_day`），取两者最小值接入休眠唤醒候选 `min(...)` 计算（`league_challenge_due`）；每张票 OCR 4 名对手战力并选战力最低者，仅当 4 人战力全高于自身且「重新匹配」通过 OCR 无数字 + 底部代价带零白青像素双门禁验真免费时允许免费刷新一次，严守零钻石红线。
