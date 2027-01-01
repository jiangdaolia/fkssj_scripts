# 共享激励广告播放器、跨模块独立自治广告任务群与安全边界

面向 macOS `WeChat.app`（`894×1674` 基准窗口）《疯狂水世界》全游戏常驻**激励广告**自动领取能力，经全九大玩法实机盘点（确认 4 大玩法域共 12 个常驻领取点，均无次间冷却、每日 `Asia/Shanghai 00:00` 重置）、13 轮真实激励视频播放器压测（升级后 8/8 100% 通过、0 钻石/0 弹窗/0 外跳）及 4 大玩法域 22 个零黑名单点击点实机标定，确立衔接 [ADR-0005](./0005-non-intrusive-fault-recovery-human-yield-and-floating-pause-pill.md)、[ADR-0006](./0006-instant-craft-pipeline-adaptive-cooldown-and-humanized-input.md)、[ADR-0009](./0009-modular-gameplay-engine-registry-and-shared-capabilities.md)、ADR-0012、[ADR-0013](./0013-world-safety-context-proofs-and-shared-fleet-foundation.md) 与 [ADR-0014](./0014-autonomous-gameplay-task-contract-and-evidence-gates.md) 的五项核心架构契约：

1. **视觉安全层共享激励广告播放器契约与免广短路**：
   - 将纯 `PlatformPorts` + OpenCV/HSV/OCR 驱动的**激励广告播放器**沉淀于视觉安全层（`backend/vision/rewarded_ad.py`，零 `backend/engine/` 反向依赖），供主界面门禁（`HudGate`）与全部跨玩法广告任务复用；会话级广告池连败冷却与波次预算账本归属引擎运行会话（epoch）侧。
   - 播放器接管 `LOADING`（`14.0s` 硬超时，加载期严禁重击入口触发钮）→ `PLAYING_COUNTDOWN`（`75.0s` 硬超时，`~1.0s` 周期巡检且采用 `50ms` 可中断切片睡眠）→ `REWARD_READY` → `CLOSING`（最多 `3` 次关闭重试，间隔 `3.0s`）→ **关广后 `2.5~3.0s` 结算观察窗与通用 `点击任意区域关闭 / 恭喜获得` 模态层自动消解**，最终将画面交还调用方原入口面板（绝不越权退回干净 HUD）；入口导航、触发点击与入口专属**正交证据**（`已售完`、`(n/3)` 递增、紫色气泡消失等）由各独立**调度任务**自持。
   - 广告顶栏统一采用**紧致双胶囊裁切**（左上 `LEFT_PILL_ROI (18, 118, 460, 178)`、右上 `RIGHT_PILL_ROI (765, 118, 880, 178)`）+ **HSV 白字掩码（`S <= 55, V >= 195`）+ 原图双通道 OCR**，根治电商落地页高对比背景大字淹没顶栏文字；仅当左上胶囊正向验真广告顶栏 + `已获得奖励` 而右上胶囊瞬时噪点漏识 `关闭` 时，允许回退点击亚像素实证坐标 `(825, 148)`；播放期若意外触发原生 `暂未获得奖励` 挽留弹窗，默认点击精确按钮 **`继续`**（单条上限 `2` 次）保全已看进度，超限或显式撤退路径下点 **`放弃`** 安全退出。
   - **免广短路**双通道兼容：`LOADING` 窗内未见广告顶栏，但直接命中 `点击任意区域关闭 / 恭喜获得`（模态结算类），**或**经历 `>= 1.5s` 过渡稳定期后经调用方可选 `shortcut_probe(frame)` 连续 `2` 帧正向证实原入口面板已完成状态跃迁（无模态直接飘字类，如试炼副本），立即以 `AD_FREE_SHORTCUT` 短路返回并按正常领奖收口。
   - 播放器返回 6 态标准结果枚举：`REWARDED_COMPLETED`、`AD_FREE_SHORTCUT`、`AD_UNAVAILABLE`、`ABORTED_EARLY`、`FAILED_TIMEOUT`、`EXTERNAL_JUMP_DETECTED`；任何外层硬中断（50ms **人工退让**、**手动暂停**、停止托管、急停、跨出托管时间窗）严禁吞为普通结果码，一律零点击向上穿透 `OperationInterruptedError`。

2. **10 类付费硬黑名单零豁免、广告期三区域正向点击围栏与防外跳熔断**：
   - 播放器全部 3 类合法点击点——顶栏 `关闭 (825, 148)`、原生挽留按钮 `放弃 (308, 1006)` / `继续 (585, 1006)`、结算空白点 `CONGRATS_SAFE_BLANK_PT (560, 1545)`——与现行 10 类付费硬黑名单 **0 重叠**（最近净余量 `>= 45px`），因此播放器内部全程走普通 `input_driver.click()`，**绝不申请任何 `StrongContextProof` 黑名单豁免**。
   - 叠加广告期三区域正向白名单围栏（点击前硬校验，拟人抖动收紧至 `safe_radius_px <= 4px`）：(a) 顶栏安全关闭区 `x ∈ [750, 885], y ∈ [115, 200]`（须正向验真广告顶栏在场）；(b) 原生挽留按钮区 `x ∈ [200, 700], y ∈ [900, 1080]`（须正向验真 `暂未获得奖励` 弹窗且匹配 `len <= 6` 精确短文案，禁止全弹窗子串匹配以防误点标题 `继续试玩`）；(c) 结算空白点（须正向验真广告顶栏已消失且命中 `点击任意区域关闭 / 恭喜获得`）。广告正文与落地页 `y >= 220` 其余一切区域**绝对零点击禁入**。
   - 每次点击前实时复核前台应用仍为微信、无新增未知微信子窗且无硬中断信号；若在无近期人工键鼠输入（基于 `HumanActivityMonitor.seconds_since_last_human_input()` 与前台应用核验区分人工切窗与广告自动外跳）时切离微信或弹出未知落地子窗，零点击直接触发全局**安全熔断**（标准错误码 `AD_EXTERNAL_JUMP`）。
   - 4 大玩法域全部 22 个实机标定入口点击点均采用零黑名单安全坐标（含广告商店第 3 列左偏 `x = 695` 净余量 `60px`、英雄/藏品招募避让 `factory_auto_produce_vip` / `resident_active_refresh`、试炼紫色气泡 `(600, 600)` 净余量 `75px`、闯关挂机 2 小时紫色气泡 `(712, 1295)` 净余量 `>= 29.7px`），叠加单帧多锚点上下文证明（如广告商店第 2 标签激活饱和度差 `ΔS >= +50` + 底部免广特权文案 + 负向排斥折扣商店关键词）。

3. **外硬中断恢复态 `HudGate` 收敛与三层异常治理**：
   - `HudGate` 接入复用共享双胶囊探针的残留广告收敛原子步骤（独立委托、不消耗普通 `max_unchanged_steps = 2` 计数）：(a) 已完播残留页（`已获得奖励` + 顶栏）直接点击 `(825, 148)`，交由既有 `P1b` 与 `P3` 自然收口至干净 HUD；(b) 未完播残留页（仍在倒计时）采纳**限时等完播保奖励**策略，以 `50ms` 可中断切片等待剩余倒计时（封顶 `35s`）至 `已获得奖励` 后安全关闭，超时无推进或卡在原生挽留弹窗则点击 `放弃` 安全退回游戏；(c) 非微信广告顶栏的未知落地页 / H5 / 小程序跳转页零点击直接**安全熔断**。
   - 确立三层异常治理边界：(a) **退避跳过**：`AD_UNAVAILABLE` 单任务返回非持久 `WAITING_SCHEDULE`（冷却 `15 分钟`，不破**轮间冷却**）；运行会话内跨任务连续 `3` 次 `AD_UNAVAILABLE` 挂 `30 分钟` 共享广告池冷却（任一广告成功即归零）；单任务自身连续失败 `3` 次转本会话**任务降级**；(b) **局部隔离**：`FAILED_TIMEOUT` 走 `withdraw + exit_gate`（含 `HudGate` 兜底），能收敛回干净 HUD 记单任务本会话**任务降级**，无法收敛穿透全局**安全熔断**；(c) **全局停机**：`AD_EXTERNAL_JUMP` 与 `ForbiddenClickError` 立即零点击触发全局**安全熔断**。

4. **5 个跨模块独立细粒度自治调度任务群、试炼漂移受控修复与循环策略边界**：
   - 将 4 大玩法域 12 个常驻领取点拆分为 **5 个统一归口「福利」日志卡片的细粒度 `GameplayModule` 与一等自治调度任务**（默认全部归 `P3` 末尾、登记于 `basic.taskPriorities` 支持独立调档、支持独立**任务暂停** / **任务降级** / `cli.py run-task` 单跑）：
     - `welfare.adShop` → `welfare.adShop:claim`（广告商店 2×3 六项各 `1` 次/日，优先走贸易港口复位→拖拽 `(680,520)→(180,1040)`→点击 `SHOP` 地台 `(415,895)` 零任务板路径，保留任务板中继备选，支持 6 项细粒度勾选）；
     - `hero.adRecruit` → `hero.adRecruit:claim`（英雄视频招募 `3` 次/日）；
     - `antique.adRecruit` → `antique.adRecruit:claim`（藏品视频搜集 `3` 次/日）；
     - `battle.trial.adSweep` → `battle.trial.adSweep:claim`（试炼 3 副本紫色气泡 `[📺 免费]` 各 `1` 次/日，无模态飘字，不硬依赖 `battle.trial:sweep` 事实；遇未耗尽纯免费态严禁越权代点免费扫荡，免费扫荡启用时让权、未启用时跳过本副本）；
     - `battle.stage.adAfk` → `battle.stage.adAfk:claim`（闯关挂机 `< 00:01:00` 触发的 `[📺 2小时收益]`，`1` 次/日、无冷却、弹全屏「恭喜获得」；仅在总门禁与子开关均开启时显式授权先点击 1 次纯免费「领取奖励」清零挂机计时再重开领奖，不受 `battle.stage.afk.claimAfterHours` 门槛阻塞）。
   - **原生集中投影与零跨卡片特判**：5 个模块全部声明 `target_card="福利"` 并纳入 `capabilities.json` 的 `compositeLogCards["福利"]`，使 `CardAssembler` 与 `EpochDegradationRegistry` 原生将全部广告汇总、进度与降级告警集中投射在「福利」卡片内，零污染 `英雄 / 藏品 / 试炼副本 / 闯关` 卡片且英雄/藏品/主线闯关未实现本体继续准确标为 `unimplemented`。
   - **保留单模块 `panel_group` 不变量**：取消早期草案中 `hero.adRecruit` 与 `antique.adRecruit` 跨模块共享 `panel_group="hero_recruit_panel"` 的设想，二者各自独立进出 `英雄 → 英雄招募`（每日仅多约 2 次点击），完整守住 `ModuleRegistry` 单模块 `panel_group` 强校验并简化波次轮转与单条抢占撤退。
   - **对 `battle.trial:sweep` 的受控漂移修复边界**：实机标定发现既有纯免费任务 `battle.trial:sweep` 因游戏 UI 漂移导致 `(630, 650)` 落在绿色扫荡按钮左侧 `44px` 外且三页签旧坐标失效。本次明确在抽离只读布局常量后，对 `battle.trial:sweep` 仅修复三页签新安全坐标与同帧绿色按钮正向验真（`green_px >= 6000 && blue_px <= 500`）+ 左沿安全点 `(670.0, 650.0)`（`safe_radius_px = 2.0`），其零钻石/零广告红线与全部既有契约测试保持 100% 不变。
   - **保持 `three_module_loop.py` 三模块循环纯净**：5 个激励广告任务接入全量扁平调度内核（`cycle_loop_policy=None`）与 `cli.py run-task` 独立运行，不隐式改写 `create_app()` 默认的三模块专注循环白名单。

5. **双层打断语义、单任务软抢占超时覆盖、可选波次限流与集中配置契约**：
   - **外硬内软双层打断**：外层硬中断随时毫秒级零点击冻结；内层 `P0` 跨档软抢占绝不在单条广告播放中途点「放弃」浪费已看进度，而以「单条完播关闭并核验领奖后」作为**安全检查点**立即**规范撤退**让权。为避免单条广告正常播放（23～30s，硬上限 75s）误触调度器全局 `PREEMPT_WITHDRAWAL_TIMEOUT_MS = 15_000`，在 `TaskDescriptor` 新增可选字段 `preempt_withdrawal_timeout_ms: int | None = None`，5 个广告任务统一设为 `90_000`（90s），其余任务保持默认 15s 不变。
   - **默认一次排空 + 可选波次限流**：在「福利」页签下新增全新集中配置块 `welfare.rewardedAd`（同步落位 `schema.json`、`share-schema.json`、`editors.json`、`capabilities.json`）：总门禁 `enabled` 默认 `false`；`maxPerWake` 默认 `0`（不限条数，常规唤醒一次排空当日剩余广告）；5 个子开关默认 `true`（`adShop.enabled` + 6 项 `adShop.items` 默认全选、`heroRecruit.enabled`、`antiqueRecruit.enabled`、`trialSweep.enabled`、`stageAfkBonus.enabled`）。当 `maxPerWake > 0` 时，仅真实完播领奖（`REWARDED_COMPLETED`）扣 `1` 点预算（**免广短路**与失败/无广告不扣），会话内维护跨波次公平轮转游标防饥饿，配额耗尽后未当日耗尽的广告任务统一以 `FinishScope.CYCLE`（原因 `wave_ad_budget_exhausted`）让出——绝不误判 `FinishScope.DAILY` 且绝不破**轮间冷却**，待下次常规唤醒 `on_wake_tick(is_regular_wake=True)` 清零预算并恢复 `READY`（`P0` 轻唤醒不重置预算也不唤醒 `P3` 广告任务）；`cli.py run-task` 默认豁免波次预算并支持 `--max-ads N` 覆盖。
   - **历史混绑字段零惊喜纯免费收口**：`schema.json` 中历史混绑免费与视频的 `hero.recruit.enabled`、`antique.recruit.enabled`、`welfare.otherRewards` 统一收口为仅纯免费领奖并更新 tooltip，确保旧配置与**配置分享码**升级后绝不意外自动观看**激励广告**。

## Considered Options

- **将全游戏 12 个常驻激励广告合并为单个巨无霸任务（如 `welfare.rewardedAd:all`）**：虽可减少注册表条目，但单条改版失效会导致全量广告同时降级、无法按玩法在 `basic.taskPriorities` 独立调档或单独**任务暂停**，且无法通过 `cli.py run-task` 针对单个入口独立回归调试；拆分为 5 个按玩法域独立自治的小任务配合底层共享**激励广告播放器**，在隔离性与复用度之间取得最佳平衡。
- **将试炼广告扫荡保留在 `BattleTrialModule` 内（`battle.trial:ad_sweep`）并在 `CardAssembler` 增加任务级跨卡片路由**：需同步改造 `CardAssembler` 与 `EpochDegradationRegistry` 的模块级聚合模型以防污染「试炼副本」卡片；改为独立细粒度模块 `battle.trial.adSweep`（`target_card="福利"`）后，5 个广告模块 100% 架构一致且核心卡片合成器零特判。
- **放宽 `ModuleRegistry` 限制允许 `hero.adRecruit` 与 `antique.adRecruit` 跨模块共享 `panel_group="hero_recruit_panel"`**：每日仅节省约 2 次界面点击，却破坏既有的跨模块 `panel_group` 强拒绝不变量并增加 `maxPerWake > 0` 轮转与单条抢占交接复杂度；放弃跨模块 `panel_group` 收益更高。
- **通过 `StrongContextProof` 全局放宽广告播放期或第 3 列入口按钮的黑名单校验**：实机标定已证实播放器全部 3 类点击点及 4 大玩法域全部 22 个入口安全点均存在净余量充足的零黑名单坐标，坚持 10 类黑名单零豁免叠加三区域正向围栏能提供最高级别零误氪保障。
- **内层 `P0` 软抢占时立即点关闭 + 原生挽留弹窗「放弃」强退广告**：会白白浪费已观看的 15～25 秒广告进度；等待当前条完播关闭并领奖后立刻在**安全检查点**撤退（辅以单任务 `preempt_withdrawal_timeout_ms = 90_000`），既守住玩家奖励又不阻塞后续高优事件。
- **外硬中断恢复时 `HudGate` 一律直接点「放弃」或直接熔断**：直接熔断会因玩家短暂切窗而频繁打断挂机，直接点「放弃」会白丢快播完的奖励；限时 `35s` 等完播保奖励并在超时/卡挽留时点「放弃」、遇非微信广告落地页立即零点击熔断，兼顾体验与绝对安全。

## Consequences

- **对既有 ADR 的局部演进与协同边界（历史 ADR 保留原文件）**：
  - [ADR-0005](./0005-non-intrusive-fault-recovery-human-yield-and-floating-pause-pill.md)：`HudGate` 新增独立原子残留广告收敛步骤（不消耗 `max_unchanged_steps = 2`），`FaultCode` 新增 `AD_EXTERNAL_JUMP`。
  - [ADR-0009](./0009-modular-gameplay-engine-registry-and-shared-capabilities.md)：默认注册表由 14 模块 / 21 任务扩展至 19 模块 / 26 任务；`capabilities.json` 新增 5 个细粒度广告模块并统一挂载 `compositeLogCards["福利"]`。
  - ADR-0012：`TaskDescriptor` 新增可选 `preempt_withdrawal_timeout_ms` 覆盖；运行会话新增广告池连败冷却与 `maxPerWake` 跨波次公平轮转账本，严格绑定 `on_wake_tick(is_regular_wake=True)` 复位。
  - [ADR-0013](./0013-world-safety-context-proofs-and-shared-fleet-foundation.md)：10 类付费硬黑名单保持零放宽，新增广告期三区域正向白名单围栏与非人工外跳零点击熔断护栏。
  - [ADR-0014](./0014-autonomous-gameplay-task-contract-and-evidence-gates.md)：5 个激励广告任务全量遵守六阶段门禁、三档**正交证据**与幂等**规范撤退**契约；`battle.trial:sweep` 仅做实机坐标漂移与绿色按钮同帧验真修复，严守零钻石/零广告红线。
- **领域词典与离线夹具基线**：同步在 [GLOSSARY.md](../../GLOSSARY.md) 沉淀 **激励广告**、**激励广告播放器** 与 **免广短路** 3 项规范领域术语；离线回放基线涵盖 `prototype/rewarded-ad-player`（12 帧播放器实机帧）与 `samples/rewarded-ad-ui-calibration`（16 帧 4 域 UI 标定帧）共 28 帧脱敏夹具，遵循 `.gitignore` 主仓夹具目录 + 录制 Apple Vision 转录 JSON 双轨回归约定。

## 2026-12-20 局部演进：12 小时持久化循环复检与招募首帧 `absent` 防抖

- **背景**：实机运行发现在 `Asia/Shanghai 00:00` 刚跨日不久（如 `00:15`）巡检时，部分激励广告入口（如英雄招募、藏品搜集、闯关挂机 2 小时收益）可能尚未随客户端完成新一周期刷新或仍停留在前一周期已耗尽态；若沿用自然日一次性 `FinishScope.DAILY` 锁死整天，会导致当天后续时段完全漏看。
- **演进边界**：
  1. 全部 5 个常驻激励广告任务（`welfare.adShop:claim`、`hero.adRecruit:claim`、`antique.adRecruit:claim`、`battle.trial.adSweep:claim`、`battle.stage.adAfk:claim`）将 `TaskDescriptor.finish_scope` 演进为 `FinishScope.CYCLE`：正向验真本周期耗尽（并经 `withdraw + exit_gate` 完整通过后）不再锁死整个自然日，而是将 `ad_recheck_next_due_at = now_ms + 12h`（`AD_EXHAUSTED_RECHECK_COOLDOWN_MS = 12 * 3600 * 1000`，叠加 `P3` 轮间冷却自然约 12 小时）持久化写入 `real_engine_runtime_state.cooldowns_json` 并返回 `WAITING_SCHEDULE(persistent=True)`；
  2. 冷却到期后自动恢复 `READY` 重新巡检（其中 `battle.trial.adSweep` 重置上一周期 `dungeonsExhausted` 重扫全部 3 本试炼页签，`welfare.adShop` 保留玩家新增勾选商品可突破冷却立即重检的既有能力）；福利卡片在冷却期内展示「冷却复检 · 下次复检 HH:MM」，到期后回归「待巡检」；
  3. `hero.adRecruit:claim` 与 `antique.adRecruit:claim` 将进场首帧防抖由仅 `unknown` 扩展至 `unknown / absent`，首帧未见小电视时延迟重拍 1 帧复核，避免切页动画淡入竞态误判耗尽，且 0 次观看直接确认无小电视时不再将 `claimedCount` 虚报为 `3`。

## 2026-12-27 局部演进：点击激励广告 5 秒未弹出受控补点（最多 1 次）

- **背景**：实机点击各玩法激励广告触发按钮后存在偶发未拉起广告页（画面停留在原入口面板且无不可用提示）的情况，原 `LOADING` 阶段禁止重击会直接白等 `14.0s` 超时并退避 15 分钟。
- **演进边界**：
  1. `RewardedAdConfig` 新增 `loading_retry_after_s = 5.0` 与 `loading_retry_max = 1`，`RewardedAdPlayerService.watch_rewarded_ad` 新增可选回调 `retry_trigger: Callable[[CapturedFrame], bool] | None = None`（零 `backend.engine.*` 反向依赖）；
  2. `LOADING` 持续满 `5.0s` 仍未检出广告顶栏、结算层、挽留弹窗、不可用提示且未处于 `shortcut_probe` 确认连帧时，经硬中断与防外跳复核后调用 `retry_trigger(frame)`：调用方**必须先在当前帧正向验真仍处于原入口面板且触发按钮依然可点（未售完/计数未变/气泡仍在/无付费高危词）**，方可执行最多 `1` 次零黑名单安全坐标补点并重置本轮 `14.0s` 加载计时窗；若画面已切走或处于加载过渡态，`retry_trigger` 零点击返回 `False`，严禁盲点；
  3. 全部 6 处激励广告入口（`welfare.adShop`、`hero.adRecruit`、`antique.adRecruit`、`battle.trial.adSweep`、`battle.stage.adAfk`、`island.floater`）统一接入该正向验真补点回调；10 类付费硬黑名单零豁免与广告期三区域正向围栏保持不变。

## 2027-01-01 局部演进：激励广告统一仅在每小时后半小时（`:30~:59`）执行

- **背景**：与 [ADR-0033](./0033-island-floater-pan-salvage-and-scstream-fix.md) 外海漂浮物打捞与小游戏定期重载保持一致，每小时前半小时（`Asia/Shanghai :00~:29`）为整点万吨货轮抢船高峰期；单条激励广告持续约 25～35s 且中途不强退，若在前半小时发起会挤压整点抢船窗口。
- **演进边界**：
  1. 抽离共享时间窗纯领域工具 `backend/engine/core/time_window.py`（`align_to_second_half_hour_ms`、`is_in_second_half_hour`、`SECOND_HALF_HOUR_WINDOW_REASON`），由 `island.floater` 与全部 5 个常驻激励广告自治任务共同复用；
  2. 全部 5 个激励广告任务在资格评估（`evaluate_rewarded_ad_eligibility`）与执行期每次拉起广告前（`build_second_half_hour_wait_draft`）均执行后半小时门控：若当前时刻落在前半小时（`:00~:29`），零点击顺延至本小时 `:30:00`（返回 `WAITING_SCHEDULE(persistent=True, reason="second_half_hour_window")`）；若执行中跨入下一小时前半小时，则保留已完成进展与正交证据并停止新开下一条广告；
  3. 12 小时持久化复检冷却（`compute_ad_recheck_due_at_ms` / `read_ad_recheck_due_at_ms` / `persist_ad_recheck_due_at_ms`）以及 `AD_UNAVAILABLE`（15m）、共享广告池（30m）与试炼礼让退避时间戳均自动对齐至后半小时；控制台「一键直接启动」（`ctx.is_manual_trigger=True`）显式豁免后半小时限制；福利卡片在前半小时展示「等待后半小时 · 将于 XX:30 执行」。
