# Rewarded Ad 4-Domain UI Calibration Fixtures (Issue #166)

> **ARCHIVAL SAMPLE BRANCH — NEVER MERGE TO `main`.**
> 本分支为 Wayfinder 工单 #166（[全游戏激励广告自动领取能力决策地图 #149](https://github.com/jiangdaolia/fkssj_scripts/issues/149)）实机标定产出的 16 张 `894×1674` 脱敏离线夹具与机器可读真值表 `calibration_summary.json`。

## 隐私脱敏说明
全部 16 张 PNG 均按 `DEFAULT_REDACTION_RECTS_REF` 对顶栏左侧玩家头像/昵称/等级及顶部钻石/货币栏执行不可逆纯色打码，未包含任何敏感账号信息。

## 夹具清单（16 帧）
- **福利 · 广告商店**：`01_shop_nav_taskboard_goto.png`, `02_shop_nav_after_trade_drag.png`, `03_shop_tab1_discount_negative.png`, `04_shop_tab2_adshop_6of6_available.png`, `05_shop_tab2_adshop_6of6_sold_out.png`
- **英雄 & 藏品 · 视频招募/搜集**：`06_hero_main_recruit_entry.png`, `07_hero_recruit_0of3_available.png`, `08_antique_recruit_0of3_available.png`, `09_antique_recruit_3of3_exhausted.png`
- **挑战 · 试炼副本（三档正交态）**：`10_trial_state1_free_green_heroExp.png`, `11_trial_state1_free_green_petExp.png`, `12_trial_state2_purple_bubble_ready.png`, `13_trial_state3_diamond_exhausted.png`
- **挑战 · 主线闯关挂机 2 小时收益**：`14_stage_afk_before_claim_over1min.png`, `15_stage_afk_under1min_2h_bubble.png`, `16_stage_afk_exhausted_under1min.png`
