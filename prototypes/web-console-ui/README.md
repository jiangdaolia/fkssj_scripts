# 《疯狂水世界》本地托管控制台 · 抛弃式 UI 原型 (Issue #18)

> **PROTOTYPE ONLY — 抛弃式原型资产**：本目录仅用于 [原型验证 Vue 3 + Ant Design Vue 浅海蓝控制台骨架、Schema 表单渲染器与模块化日志抽屉](https://github.com/jiangdaolia/fkssj_scripts/issues/18) 的实机交互与视觉验收，最终保存在 `prototype/web-console-ui` 分支作为一手参考证据，不直接合入 `main`。

## 一键启动

在 worktree 根目录执行：

```bash
npm run prototype
```

或进入原型目录执行：

```bash
cd prototypes/web-console-ui
npm run dev
```

## 内置真实机器可读数据源（零空壳假数据）

- `src/data/schema.json` & `src/data/sea-salt.json` & `src/data/editors.json`（源自 `origin/research/web-console-config-schema`）：9 大玩法页签 672 项期望配置声明式 Schema、联动显隐表达式、搜索索引与 `sea-salt` 浅海蓝响应式参数。
- `src/data/module-projections.json`（源自 `origin/research/web-console-state-and-events`）：25 类默认运行卡片与 9 个世界子面板投影定义。
- `src/data/merged-offline-seed-catalog.json`、`world-map-scenario-1.json`、`role-entity-catalog.json`、`evt-state.sanitized.json`、`evt-history.sanitized.json`（源自 `origin/samples/web-console-reference`）：零空置 82 组离线候选词典、S1 大地图 97 城与 6,272 条领地几何、20 模块真实脱敏快照与 200+ 条 `protocol: 2` 结构化事件基准。

## 三套结构化 UI 布局变体（底部悬浮切换栏 / `?variant=A|B|C` / 键盘 `←` `→`）

- `?variant=A`（默认）：**1:1 浅海蓝经典复刻**（首页自适应角色卡片栅格 + 底部双层海浪 + 顶部串行可取消批量队列条 → 全屏九大页签 Schema 表单 → 全屏 25 模块日志抽屉）
- `?variant=B`：**左栏常驻双栏工作台**（左侧 280px 角色档案常驻轨 + 右侧总览/配置/日志热切换工作区，附配置分组大纲树与日志右侧常驻 24h 事件流）
- `?variant=C`：**高密度总控与多列看板**（首页多选勾选式总控表支持子集批量启停 + 配置页双列分组卡片网格 + 日志页双列看板与行内卡片直接拖拽换位）
