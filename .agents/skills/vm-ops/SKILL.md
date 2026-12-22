---
name: vm-ops
description: >-
  fkssj_scripts macOS 虚拟机（UTM）远程运维与平滑重启手册。
  在需要 SSH 登录 UTM VM、向 VM 仓库拉取代码、平滑重启 VM 托管控制台、
  查看 VM 日志/数据库，或核验 VM macOS 屏幕录制/辅助功能 TCC 权限与
  /api/health 过期（stale）状态时使用。
---

# macOS 虚拟机（UTM）远程运维手册

仅适用于 `fkssj_scripts` 仓库对应的本机 UTM macOS 虚拟机。本 Skill 不包含真实 IP 与用户名，执行任何远程命令前先读取本地私有配置文件。

## 1. 读取本机私有参数（主仓与独立 worktree 通用）

在主仓或任意独立 worktree 中，通过 `git rev-parse --git-common-dir` 定位主仓未入库的 `.local/vm-ops.md`：

```bash
MAIN_REPO="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)"
cat "$MAIN_REPO/.local/vm-ops.md"
```

从该文件读取以下参数（若文件不存在则停止操作，请用户在主仓创建 `.local/vm-ops.md`，`.local/` 已在 `.gitignore` 中）：

- `<console_url>`：VM 控制台 HTTP 地址
- `<vm_user>@<vm_host>`：VM SSH 登录账号与主机（**必须**使用配置中的 VM 用户名并带 `-o BatchMode=yes`，严禁使用宿主机用户名）
- `<vm_repo_dir>`：VM 内独立 `git clone` 仓库路径（同步代码需手动 `git pull`）
- `<vm_venv_dir>`：VM 内 Python 虚拟环境路径
- `<vm_data_dir>`：VM 内数据与日志目录（包含 `console.db`、`console.log`、`perm_check.txt`、`start_console.command`）

**完成判据**：已从 `$MAIN_REPO/.local/vm-ops.md` 取得全部真实地址、用户名与路径，未做猜测。

## 2. 拉取代码并平滑重启控制台

按顺序执行以下 4 步；全部完成判据满足后才视为重启成功：

### 步骤 1：确认账号离开 `running` 并记录原运行态

请求 `GET <console_url>/api/game-accounts/list`：
- 记录重启前处于运行态的账号 ID 列表。
- **完成判据**：账号已不在 `running` 任务执行中（优先等待回到 `cooling` 状态再继续）。

### 步骤 2：在 VM 内拉取最新代码

```bash
ssh -o BatchMode=yes <vm_user>@<vm_host> \
  'cd <vm_repo_dir> && GIT_TERMINAL_PROMPT=0 git pull --ff-only && git rev-parse HEAD' </dev/null
```

- **完成判据**：`git pull --ff-only` 成功，并记录拉取后的最新 `HEAD` commit SHA。

### 步骤 3：经由 VM 内 `Terminal.app` 触发重启（硬约束）

必须通过 `open` 拉起 `start_console.command`，由 VM 桌面会话中的 `Terminal.app` 执行重启：

```bash
ssh -o BatchMode=yes <vm_user>@<vm_host> \
  'open <vm_data_dir>/start_console.command' </dev/null
```

> **严禁直接在 SSH 子进程中执行 `restart_console.sh`**。SSH 子进程不继承 macOS 屏幕录制（ScreenCapture）与辅助功能（Accessibility）TCC 授权，启动账号时会因权限缺失报错停机。

- **完成判据**：命令返回成功，控制台完成重启并恢复 HTTP 响应。

### 步骤 4：重启后双项核验与按需恢复托管

1. **核验 macOS TCC 权限**：
   ```bash
   ssh -o BatchMode=yes <vm_user>@<vm_host> 'cat <vm_data_dir>/perm_check.txt' </dev/null
   ```
   - **完成判据**：`ScreenCapture` 与 `Accessibility` 均为 `True`。
2. **核验控制台版本与健康状态**：
   ```bash
   curl -fsS <console_url>/api/health
   ```
   - **完成判据**：`bootGitHead` 等于步骤 2 拉取的最新 commit SHA，且 `stale` 为 `false`。
3. **按原态恢复账号托管**：
   - 对步骤 1 记录到的每个重启前处于运行态的账号 ID（参考 `.local/vm-ops.md` 中标注的主托管账号），逐一调用：
     ```bash
     curl -fsS -X POST <console_url>/api/game-accounts/<account_id>/start
     ```
   - 重启前本就未运行的账号保持停止，不额外启动。
   - **完成判据**：所有目标账号恢复请求返回成功。

## 3. 日常排查速查

- **日志查看**：`ssh -o BatchMode=yes <vm_user>@<vm_host> 'tail -n 200 <vm_data_dir>/console.log' </dev/null`
- **数据库位置**：`<vm_data_dir>/console.db`（只读排查优先使用只读查询，避免与运行中控制台竞争写锁）
- **Python 虚拟环境**：`<vm_venv_dir>`
