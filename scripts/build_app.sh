#!/bin/bash
# 组装 法律文书脱敏.app —— 打包 legal-redactor + Ollama + 模型
set -euo pipefail

# --slim：不打包模型（约 700MB），模型由 app 首次启动时自动下载
SLIM_MODE=0
for arg in "$@"; do
  [ "$arg" = "--slim" ] && SLIM_MODE=1
done

APP_SRC=~/legal-redactor-app
APP_NAME="法律文书脱敏"
BUNDLE="$APP_SRC/dist/$APP_NAME.app"
CONTENTS="$BUNDLE/Contents"
MACOS="$CONTENTS/MacOS"
RES="$CONTENTS/Resources"

echo "== 清理旧包 =="
rm -rf "$BUNDLE"
mkdir -p "$MACOS" "$RES"

echo "== 1) 编译 Swift 启动器 =="
xcrun swiftc -target arm64-apple-macos14.0 -O -framework Cocoa -framework WebKit \
  -module-cache-path /tmp/clang-module-cache \
  -o "$MACOS/Launcher" "$APP_SRC/src/Launcher.swift"

echo "== 2) 写 Info.plist =="
cat > "$CONTENTS/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$APP_NAME</string>
  <key>CFBundleDisplayName</key><string>$APP_NAME</string>
  <key>CFBundleIdentifier</key><string>com.local.legalredactor</string>
  <key>CFBundleVersion</key><string>1.0.0</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>Launcher</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key>
  <dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict>
</plist>
PLIST

echo "== 3) 打包 Python 运行时（自包含，同事机器无需 Homebrew） =="
PYFW=/opt/homebrew/opt/python@3.12/Frameworks/Python.framework
mkdir -p "$RES/python-framework"
cp -R "$PYFW" "$RES/python-framework/Python.framework"
chmod -R u+w "$RES/python-framework"
BUNDLED_PY="$RES/python-framework/Python.framework/Versions/3.12/bin/python3.12"

echo "== 4) 用打包的 Python 重建 venv（全相对路径） =="
rm -rf "$RES/venv"
"$BUNDLED_PY" -m venv "$RES/venv"
VENV="$RES/venv"
# 把 venv 的 python 软链指向包内 framework，而非 /opt/homebrew
rm -f "$VENV/bin/python" "$VENV/bin/python3" "$VENV/bin/python3.12"
ln -sf "$BUNDLED_PY" "$VENV/bin/python3.12"
ln -sf python3.12 "$VENV/bin/python"
ln -sf python3.12 "$VENV/bin/python3"
# 修 pyvenv.cfg 指向包内
cat > "$VENV/pyvenv.cfg" <<CFG
home = $BUNDLED_PY/../..
include-system-site-packages = false
version = 3.12.16
executable = $BUNDLED_PY
CFG

echo "== 4b) 安装依赖到包内 venv =="
if ! "$VENV/bin/pip" install --quiet --no-warn-script-location \
  python-docx "pymupdf>=1.24,<2" lxml "cryptography>=42" "jsonschema>=4.18,<5" \
  "rapidocr-onnxruntime>=1.3" "opencv-python-headless>=4.8" "numpy>=1.24" 2>/dev/null; then
  echo "  离线环境：从开发 venv 复制预装依赖到包内 venv"
  cp -R "$APP_SRC/venv/lib/python3.12/site-packages/"* "$VENV/lib/python3.12/site-packages/"
fi
"$VENV/bin/pip" install --quiet --no-deps --no-build-isolation --no-warn-script-location "$APP_SRC/legal-redactor" 2>/dev/null || {
  rm -rf "$VENV/lib/python3.12/site-packages/legal_redactor"
  cp -R "$APP_SRC/legal-redactor/src/legal_redactor" "$VENV/lib/python3.12/site-packages/"
}

echo "== 5) 复制 Ollama 运行时 =="
mkdir -p "$RES/ollama/lib/ollama"
cp "$APP_SRC/ollama/bin/ollama" "$RES/ollama/ollama"
chmod +x "$RES/ollama/ollama"
# llama-server 是关键：ollama 运行时从 lib/ollama/ 查找，缺失则模型无法加载
cp "$APP_SRC/ollama/bin/ollama-dist/llama-server" "$RES/ollama/lib/ollama/llama-server"
chmod +x "$RES/ollama/lib/ollama/llama-server"
# Metal 加速库（Apple Silicon 用）
cp -R "$APP_SRC/ollama/bin/ollama-dist/mlx_metal_v3" "$RES/ollama/lib/ollama/" 2>/dev/null || true
echo "  ollama=$(du -sh "$RES/ollama" | cut -f1)"
# 自检：确认关键二进制都在
for f in "$RES/ollama/ollama" "$RES/ollama/lib/ollama/llama-server"; do
  [ -x "$f" ] || { echo "错误: 缺少 $f"; exit 1; }
done

echo "== 6) 复制模型 =="
if [ "$SLIM_MODE" = "1" ]; then
  mkdir -p "$RES/models"
  echo "  轻量模式：跳过模型（首次启动时自动下载）"
else
  if [ -d "$APP_SRC/models" ] && [ -n "$(ls -A "$APP_SRC/models" 2>/dev/null)" ]; then
    cp -R "$APP_SRC/models" "$RES/models"
    echo "  模型已打包: $(du -sh "$RES/models" | cut -f1)"
  else
    echo "  警告: 模型目录为空"
  fi
fi

echo "== 6a) 复制中文字体（仿宋/楷体/宋体） =="
if [ -d "$APP_SRC/resources/fonts" ] && [ -n "$(ls -A "$APP_SRC/resources/fonts" 2>/dev/null)" ]; then
  mkdir -p "$RES/fonts"
  cp "$APP_SRC"/resources/fonts/* "$RES/fonts/" 2>/dev/null || true
  echo "  字体: $(du -sh "$RES/fonts" | cut -f1) ($(ls "$RES/fonts" | tr '\n' ' '))"
else
  echo "  跳过（resources/fonts 为空）"
fi

echo "== 6b) 复制桥接层与许可文件 =="
cp "$APP_SRC/scripts/model_bridge.py" "$RES/model_bridge.py"
# Apache-2.0 要求随分发保留许可证原文
mkdir -p "$RES/licenses"
cp "$APP_SRC/legal-redactor/LICENSE" "$RES/licenses/legal-redactor-LICENSE.txt"
cp "$APP_SRC/dist/关于与许可.md" "$RES/关于与许可.md" 2>/dev/null || true
cp "$APP_SRC/dist/使用说明.md" "$RES/使用说明.md" 2>/dev/null || true
for f in "$RES/licenses/legal-redactor-LICENSE.txt" "$RES/关于与许可.md"; do
  [ -f "$f" ] || echo "警告: 缺少 $f"
done

echo "== 7) 自包含重定位、跨版本兼容与 ad-hoc 签名 =="
python3 "$APP_SRC/scripts/relocate_bundle.py" "$BUNDLE"

echo
echo "== 完成 =="
echo "产物: $BUNDLE  ($(du -sh "$BUNDLE" | cut -f1))  [模式: $( [ "$SLIM_MODE" = "1" ] && echo 轻量包 || echo 完整包 )]"
du -sh "$BUNDLE"
