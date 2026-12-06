# Windows 版打包与使用说明

本目录包含「法律文书脱敏」Windows 10/11 (x64) 桌面版的完整启动器与一键构建脚本，与 macOS 版共享同一套 `legal-redactor` 脱敏核心、Web 工作台、PDF 旋转自动校正、PDF 转 Word 脱敏、直接 PDF 手动涂黑、RapidOCR 与本地 `qwen3:8b` 大模型能力。

## 为什么不能在 Mac 上直接生成 `.exe`？
Windows 版的底层包含 Windows 原生 `python.exe`、`ollama.exe`、`onnxruntime`、PyMuPDF 与 Edge WebView2 原生二进制组件，必须在 Windows 环境下打包（或在 GitHub Actions 的 Windows 云端构建机上自动出包）。

---

## 出包方式（二选一）

### 方式一：在任意 Windows 10 / 11 电脑上本地一键打包
1. 将整个项目文件夹拷贝到 Windows 电脑。
2. 右键「开始菜单」→ 打开 **PowerShell**，进入项目目录后执行：
   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\windows\build_windows.ps1
   ```
3. 脚本会自动下载嵌入式 Python 3.12、安装全部依赖、下载 `ollama-windows-amd64.zip` 并编译无黑框桌面启动器 `法律文书脱敏.exe`。
4. 完成后产物位于：
   - 免安装文件夹：`dist-win\法律文书脱敏\`
   - 可分发压缩包：`dist-win\法律文书脱敏-Windows-x64.zip`

> 如需把 `qwen3:8b`（约 4.9 GB）一并打进离线安装包，可先在 Windows 本机 `ollama pull qwen3:8b`，再执行 `.\windows\build_windows.ps1 -Full`。

### 方式二：使用 GitHub Actions 云端自动打包（无需本地 Windows 电脑）
1. 将本仓库推送到 GitHub。
2. 打开仓库页面的 **Actions** → 选择 **Build Windows Release** → 点击 **Run workflow**。
3. 等待约 3–5 分钟构建完成后，在页面底部 **Artifacts** 直接下载 `legal-redactor-windows-x64`（内含 `法律文书脱敏-Windows-x64.zip`）。

---

## Windows 端运行环境要求
- Windows 10（1809 及以上）或 Windows 11 64 位。
- 系统自带 Microsoft Edge WebView2 Runtime（Win11 默认已带；Win10 极少数精简版若提示缺少，安装微软官方 WebView2 Evergreen 引导程序即可）。
- 双击 `法律文书脱敏.exe` 即可运行，全程本地 `127.0.0.1` 闭环，无控制台黑框。
