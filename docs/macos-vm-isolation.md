# macOS 虚拟机隔离部署指南（UTM + Apple Virtualization）

本文说明如何在 Apple Silicon Mac 上通过 **UTM（Apple Virtualization 后端）** 运行一台轻量 macOS 虚拟机，将微信与**执行引擎**整体隔离在 VM 内，从而在宿主机正常办公时实现 **100% 不抢鼠标、不抢键盘焦点** 的并发挂机。

## 为什么选 macOS VM 整机隔离

- **零核心代码重写**：macOS 微信小游戏（WeChatAppEx）不支持可靠的后台 `CGEventPostToPid` 点击与连续拖拽；将微信与现有**执行引擎**整体放入 macOS VM 后，视觉标定、Apple Vision OCR、**激励广告播放器**与双重付费硬黑名单均可原样运行。
- **零模拟器风控**：在微信视角下 VM 即为标准 Apple Silicon Mac，扫码登录即可。
- **微信多端说明**：同一微信号不能同时在宿主机和 VM 两台 macOS 桌面微信在线（VM 登录会顶掉宿主机桌面微信），手机微信不受影响；需要电脑回微信时直接切入 VM 窗口聊天，VM 内**人工退让**会自动暂停操作并在空闲后恢复。

## 1. 资源与磁盘建议

- **内存与 CPU**：建议分配 **6–8 GB RAM**、**4 核 CPU**。
- **磁盘空间**：安装期间（含 macOS IPSW 下载与解包）峰值需约 **55 GiB**，安装完成并删除 IPSW 后稳态约 **25–30 GiB**；建议把 UTM 虚拟机镜像目录存放在空间充裕的数据盘（如 `/Volumes/Disk`）。

## 2. 在宿主机安装并创建 UTM macOS VM

1. 安装 UTM（免费开源）：
   ```bash
   brew install --cask utm
   ```
2. 打开 UTM → 新建虚拟机 → 选择 **Virtualize** → **macOS**（Apple Virtualization 后端）。
3. 按向导下载或选用本机 macOS IPSW 完成系统安装，显示分辨率建议设为 `1440×900` 或以上（确保《疯狂水世界》9:16 画布满足最小像素门禁）。
4. 在该 VM 的设置 → **Sharing** 中启用目录共享（VirtioFS），添加宿主机本仓库目录（例如 `/Volumes/Disk/dev/fkssj_scripts`）。

## 3. VM 内一次性初始化

进入 VM 桌面后完成以下 4 步：

1. **安装并登录微信**：安装 macOS 版 `WeChat.app`，扫码登录并打开《疯狂水世界》小游戏，保持默认 9:16 竖屏窗口尺寸。
2. **关闭 VM 自动锁屏与休眠**：
   - 打开「系统设置 → 锁定屏幕」，将关闭显示器与启动屏幕保护程序均设为 **从不**，避免 VM 内部锁屏触发脚本暂停。
3. **授予系统权限**：
   - 在「系统设置 → 隐私与安全性」中，为 VM 内运行脚本的终端应用授予 **屏幕录制** 与 **辅助功能** 权限。
4. **建立 VM 本地独立虚拟环境与本地数据库目录**：
   - 不要复用宿主机共享目录里的 `.venv`（路径与软链接指向宿主机），也不要在 VirtioFS 共享目录上直接读写 SQLite（避免跨机文件锁风险）。
   ```bash
   # 按 VM 内 VirtioFS 实际挂载路径调整（通常位于 /Volumes/My Shared Files/ 下）
   export REPO_DIR="/Volumes/My Shared Files/fkssj_scripts"

   # 准备 VM 本地数据目录（可选：首次从宿主机迁移已有配置与数据库）
   mkdir -p "$HOME/fkssj-data"
   cp -n "$REPO_DIR/data/console.db" "$HOME/fkssj-data/console.db" 2>/dev/null || true
   cp -n "$REPO_DIR/data/options-overrides.json" "$HOME/fkssj-data/options-overrides.json" 2>/dev/null || true

   # 在 VM 本地安装 uv 并构建独立虚拟环境
   brew install uv
   UV_PROJECT_ENVIRONMENT="$HOME/fkssj-venv" uv sync --project "$REPO_DIR" --frozen
   ```

## 4. 启动服务并从宿主机浏览器访问托管控制台

在 VM 终端执行：

```bash
export REPO_DIR="/Volumes/My Shared Files/fkssj_scripts"

HOST=0.0.0.0 \
PORT=8000 \
VENV_DIR="$HOME/fkssj-venv" \
FKSSJ_CONSOLE_DB_PATH="$HOME/fkssj-data/console.db" \
LOG_FILE="$HOME/fkssj-data/console.log" \
"$REPO_DIR/scripts/restart_console.sh"
```

查看 VM 局域网 IP：

```bash
ipconfig getifaddr en0
```

在**宿主机浏览器**打开 `http://<vm-ip>:8000` 即可操作**托管控制台**。之后可将 UTM 窗口移至独立桌面或置于后台，宿主机正常办公、打字、切换窗口均不会被抢鼠标或抢焦点。

## 5. 日常维护与注意事项

- **单端写入 SQLite**：日常运行时请只在 VM 内启动后端，宿主机仅用浏览器访问，避免双端状态分叉。
- **代码同步**：宿主机修改 Python 代码后，直接通过 VirtioFS 生效，在 VM 内重跑第 4 节命令即可重启加载；若修改了前端代码，先在宿主机执行 `npm --prefix frontend run build` 再重启 VM 内后端。
- **宿主机息屏保活**：宿主机插电且未进入深度睡眠时，UTM 后台 VM 可持续运行；如需宿主机锁屏后长挂，可在宿主机终端按需运行 `caffeinate -s` 防止整机休眠。
