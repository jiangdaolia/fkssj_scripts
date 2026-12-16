# GitHub 交付与多 Agent 编排规范

按规格（Spec）实施多工单任务图、创建/审查/合入 PR 时遵循以下交付契约：

- **分支、Worktree 隔离与即时清理**：
  - 从目标基线（常规为 `main`）拉出集成分支（如 `spec/<id>-<slug>`），每个子工单在基于集成分支最新提交的独立 worktree 与独立工单分支中开发。
  - 子工单一旦合入集成分支并通过门禁校验（`scripts/verify_gates.sh`），**立即归档移除该 worktree 并删除已合并的工单分支**，保持工作树与分支列表零残留。
- **双层工单状态流转（子工单即时关闭 vs 父规格合入 `main` 后关闭）**：
  - **子工单（Sub-issues）**：开发完成并合入集成分支、门禁全绿后，**立即**在对应 Issue 评论合入 Commit SHA 与验证摘要，将标签切换为 `resolved`（同步移除 `ready-for-agent` 等活跃分诊标签）并关闭子工单，实时解锁 GitHub 原生 `blocked_by` 下游任务。
  - **父规格（Parent Spec）**：首个子工单合入集成分支后，立即推送集成分支并创建指向 `main` 的 **Draft PR**（正文包含 `Closes #<spec>`）；开发与审查全周期父规格保持 `OPEN`，**仅在 PR 正式合并入 `main` 分支后才关闭父规格**并切换为 `resolved` 标签。
- **基于 PR 的双轴审查与 CI 门禁合入**：
  - 全部子工单合入集成分支后，按 `pr` 技能模板（`Summary` / `Evidence` / `Merge Danger`，保留 `Closes #<spec>`）更新 PR 正文。
  - 对 PR 执行 `code-review` 双轴并行审查（`Standards` + `Spec`，Standards 轴同步核查 `CODING_STANDARDS.md`），将审查报告与具体文件/行级意见直接提交至 GitHub PR Review / Comments。
  - 审查发现的问题在独立修复 worktree 中通过 TDD 闭环后合入并推送到 PR 分支（随即删除修复 worktree 与分支）。
  - 待本地门禁（`scripts/verify_gates.sh`）与 GitHub Actions 零费用 CI（`.github/workflows/ci.yml`）全绿后执行 `gh pr ready`（在 Paseo 中通过 `subscribe_change_request` 监听 PR 检查与评审动态），通过后方可合入 `main`。
- **只读探索笔记路径**：
  - 探索 subagent 将笔记写入自身会话 scratch 目录（或 `/tmp/` 共享路径）并回传绝对路径，规避跨会话写入父目录沙盒受阻。
- **实机脱敏夹具跨 worktree 定位**：
  - 实机夹具常驻主仓 `.gitignore` 的 `data/runtime-artifacts/fixtures/`；独立 worktree 统一复用 `tests/helpers/world_radar_fixtures.py`（基于 `git rev-parse --git-common-dir`）只读访问，保持工作树零拷贝。
  - CI 下合成帧与契约矩阵保持 0 skipped，本地门禁核实实机回放 0 skipped。
