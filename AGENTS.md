## 语言
回复使用中文。

## GitHub 交付与多 Agent 编排规范

- 通过paseo派发subagent。
- **非交互命令与防挂起约束**：`gh issue` / `gh pr` 多行 Markdown 正文统一走单引号定界符 `--body-file - <<'EOF'`（动态 Commit SHA 等先读取为字面量再填入，严禁对含反引号的 Markdown 使用无引号 `<<EOF`）；非交互批处理命令显式携带 `GH_PROMPT_DISABLED=1 GIT_TERMINAL_PROMPT=0`（不消费标准输入时附加 `</dev/null`）；所有预期结束的非守护 `run_command` 调用必须设置 `NotificationTimeoutSeconds`（`60`–`180` 秒），超时唤醒后立即检查日志并回收挂起进程。
- **分支、Worktree 隔离与即时清理**：按规格（Spec）实施多工单任务图时，从 `main` 拉出集成分支（如 `spec/<id>-<slug>` 或 `integration`），每个子工单在基于集成分支最新提交的独立 worktree 与独立工单分支中开发。子工单一旦合入集成分支并通过门禁校验，**立即归档移除该 worktree 并删除已合并的工单分支**，保持工作树与分支列表零残留。
- **双层工单状态流转（子工单即时关闭 vs 父规格合入 `main` 后关闭）**：
  - **子工单（Sub-issues）**：开发完成并合入集成分支、门禁全绿后，**立即**在对应 Issue 评论合入 Commit SHA 与验证摘要，将标签切换为 `resolved`（同步移除 `ready-for-agent` 等活跃分诊标签）并关闭子工单，实时解锁 GitHub 原生 `blocked_by` 下游任务。
  - **父规格（Parent Spec）**：首个子工单合入集成分支后，立即推送集成分支并创建指向 `main` 的 **Draft PR**（正文包含 `Closes #<spec>`）；开发与审查全周期父规格保持 `OPEN`，**仅在 PR 正式合并入 `main` 分支后才关闭父规格**并切换为 `resolved` 标签。
- **基于 PR 的双轴审查与 CI 门禁合入**：全部子工单合入集成分支后，按 `pr` 技能模板（`Summary` / `Evidence` / `Merge Danger`，保留 `Closes #<spec>`）更新 PR 正文；对 PR 执行 `code-review` 双轴并行审查（`Standards` + `Spec`），将审查报告与具体文件/行级意见直接提交至 GitHub PR Review / Comments。审查发现的问题在独立修复 worktree 中通过 TDD 闭环后合入并推送到 PR 分支（随即删除修复 worktree 与分支），待本地门禁与 GitHub Actions 零费用 CI（`.github/workflows/ci.yml`）全绿后执行 `gh pr ready`（在 Paseo 中通过 `subscribe_change_request` 监听 PR 检查与评审动态），通过后方可合入 `main`。

## Agent skills

### Issue tracker

Issues and specs are tracked as GitHub Issues in `jiangdaolia/fkssj_scripts` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.
