## 语言
回复使用中文。

## 多 Agent 编排与交付

- 通过 paseo 派发 subagent。
- 新功能与文档变更均从基于目标基线的独立 worktree 出发；本地全量门禁统一运行 `scripts/verify_gates.sh`。
- 按 Spec 拆单、多 worktree 编排、创建/审查/合入 PR 时，遵循 `docs/agents/delivery-workflow.md`。
- 代码审查（`/code-review` Standards 轴）同步核查 `CODING_STANDARDS.md`。

## Agent skills

### Issue tracker

Issues and specs are tracked as GitHub Issues in `jiangdaolia/fkssj_scripts` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.
