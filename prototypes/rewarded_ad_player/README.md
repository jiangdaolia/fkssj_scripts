# Throwaway Prototype: macOS 微信小游戏激励广告播放器实机探针（Issue #151）

> **THROWAWAY BRANCH — NEVER MERGE TO `main`.**
> 本分支为 Wayfinder 决策票 #151 的一次性实机原型与脱敏关键帧夹具一手存档。

## 目录内容

- `ad_player_prototype.py`：含纯可移植状态机（`AdPlayerStateMachine` / `analyze_ad_frame_signal`）与 macOS 受控实机探针（复用 `build_macos_platform_ports` + 10 类付费硬黑名单 + 50ms 人工退让 + 紧致双胶囊白字掩码 OCR）。
- `telemetry_summary.json`：13 轮实机测试（其中 Run 2 人工验证后接续完成，其余 12 轮完整落盘）的窗口遥测、关闭坐标、加载时长与终态汇总。
- `fixtures/`（12 张 `894×1674` 脱敏关键帧）：
  - `01_playable_countdown.png` / `02_playable_endcard_ready.png`：交互式试玩广告倒计时与完播落地页
  - `03_ecommerce_countdown.png` / `04_ecommerce_endcard_dwell.png`：微信小店电商短视频与 20s 静置落地卡
  - `05_landscape_brand_countdown.png` / `06_landscape_brand_endcard_ready.png`：横屏黑底品牌短视频与完播页
  - `07_retention_modal.png`：未满倒计时点击关闭触发的微信原生二次挽留弹窗（`暂未获得奖励 是否继续试玩` / `放弃` / `继续`）
  - `08_bg_text_interference_killer.png`：背景海报大字淹没全宽 RGB OCR 的典型缺陷复现帧（已由紧致双胶囊 + HSV 白字掩码根治）
  - `09_settlement_modal_congrats.png`：模态结算层（`恭喜获得` + `点击任意区域关闭`）
  - `10_settlement_direct_float_trial.png`：试炼副本无模态层直接飘字入账与紫色气泡消失
  - `11_collectible_exhausted_3of3.png`：藏品视频搜集 `3/3` 耗尽态（小电视消失）
  - `12_adshop_6of6_sold_out.png`：广告商店 6/6 全「已售完」耗尽态
