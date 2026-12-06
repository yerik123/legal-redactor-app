<#
.SYNOPSIS
    一键打包 Windows 版「法律文书脱敏」绿色免安装分发包 (Windows 10/11 x64)。
.PARAMETER Full
    默认打轻量包（首次启动自动下载 qwen3:8b）；加 -Full 则把本机 Ollama 模型一并打包进安装包。
#>
param(
    [switch]$Full
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutRoot = Join-Path $Root "dist-win"
$AppDir = Join-Path $OutRoot "法律文书脱敏"
$ResDir = Join-Path $AppDir "resources"
$PyDir = Join-Path $ResDir "python"
$OllamaDir = Join-Path $ResDir "ollama"
$FontsDir = Join-Path $ResDir "fonts"
$CacheDir = Join-Path $Root ".win-build-cache"

$PyVer = "3.12.7"
$PyEmbedUrl = "https://www.python.org/ftp/python/$PyVer/python-$PyVer-embed-amd64.zip"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"
$OllamaZipUrl = "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"

Write-Host "== 1) 清理并初始化输出目录 ==" -ForegroundColor Cyan
if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
New-Item -ItemType Directory -Force -Path $PyDir, $OllamaDir, $FontsDir, $CacheDir | Out-Null

Write-Host "== 2) 下载并解压 Windows 嵌入式 Python $PyVer ==" -ForegroundColor Cyan
$PyZip = Join-Path $CacheDir "python-$PyVer-embed-amd64.zip"
if (!(Test-Path $PyZip)) {
    Invoke-WebRequest -Uri $PyEmbedUrl -OutFile $PyZip -UseBasicParsing
}
Expand-Archive -Path $PyZip -DestinationPath $PyDir -Force

# 启用 python312._pth 中的 import site，确保 Lib\site-packages 可被加载
$PthFile = Get-ChildItem -Path $PyDir -Filter "python*._pth" | Select-Object -First 1
if ($PthFile) {
    $PthText = Get-Content $PthFile.FullName -Raw
    $PthText = $PthText -replace "#import site", "import site"
    if ($PthText -notmatch "Lib\\site-packages") {
        $PthText += "`nLib\site-packages`n"
    }
    Set-Content -Path $PthFile.FullName -Value $PthText -Encoding ASCII
}

Write-Host "== 3) 安装 pip 与所有离线脱敏依赖 ==" -ForegroundColor Cyan
$GetPip = Join-Path $CacheDir "get-pip.py"
if (!(Test-Path $GetPip)) {
    Invoke-WebRequest -Uri $GetPipUrl -OutFile $GetPip -UseBasicParsing
}
$PyExe = Join-Path $PyDir "python.exe"
& $PyExe $GetPip --no-warn-script-location
& $PyExe -m pip install --upgrade pip --no-warn-script-location

$ReqPackages = @(
    "pymupdf>=1.24",
    "python-docx>=1.1",
    "lxml>=5,<7",
    "pyyaml>=6.0",
    "pdf2docx>=0.5.8",
    "rapidocr-onnxruntime>=1.3",
    "onnxruntime>=1.17",
    "opencv-python-headless>=4.9",
    "pillow>=10.0"
)
& $PyExe -m pip install @ReqPackages --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "pip install dependencies failed" }

$SitePkgs = Join-Path $PyDir "Lib\site-packages"
$PkgDest = Join-Path $SitePkgs "legal_redactor"
if (Test-Path $PkgDest) { Remove-Item -Recurse -Force $PkgDest }
Copy-Item -Recurse -Force (Join-Path $Root "legal-redactor\src\legal_redactor") $PkgDest

& $PyExe -c "import legal_redactor.web, pdf2docx, rapidocr_onnxruntime, cv2, pymupdf, docx; print('WIN BUNDLE IMPORTS OK')"
if ($LASTEXITCODE -ne 0) { throw "Windows bundle import check failed" }

Write-Host "== 4) 下载并内置 Ollama Windows 运行时 ==" -ForegroundColor Cyan
$OllamaZip = Join-Path $CacheDir "ollama-windows-amd64.zip"
if (!(Test-Path $OllamaZip)) {
    Invoke-WebRequest -Uri $OllamaZipUrl -OutFile $OllamaZip -UseBasicParsing
}
Expand-Archive -Path $OllamaZip -DestinationPath $OllamaDir -Force

Write-Host "== 5) 复制中文字体 ==" -ForegroundColor Cyan
$WinFonts = Join-Path $env:WINDIR "Fonts"
foreach ($f in @("simfang.ttf", "simkai.ttf", "simsun.ttc", "msyh.ttc", "simhei.ttf")) {
    $srcF = Join-Path $WinFonts $f
    if (Test-Path $srcF) {
        Copy-Item $srcF -Destination (Join-Path $FontsDir $f) -Force
    }
}

if ($Full) {
    Write-Host "== 5b) 全量模式：复制本机 qwen3:8b 模型 ==" -ForegroundColor Cyan
    $SrcModels = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE ".ollama\models" }
    if (Test-Path $SrcModels) {
        Copy-Item $SrcModels -Destination (Join-Path $ResDir "models") -Recurse -Force
    } else {
        Write-Warning "未在本机找到 Ollama 模型目录 $SrcModels，将回退为轻量包模式。"
    }
}

Write-Host "== 6) 编译无黑框桌面启动器 法律文书脱敏.exe ==" -ForegroundColor Cyan
$HostPy = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $HostPy) { $HostPy = $PyExe }
& $HostPy -m pip install --quiet pywebview pyinstaller
if ($LASTEXITCODE -ne 0) { throw "pip install pyinstaller/pywebview on host python failed" }

$LauncherPy = Join-Path $Root "windows\launcher_win.py"
$WorkPyI = Join-Path $CacheDir "pyi-build"
& $HostPy -m PyInstaller `
    --noconsole `
    --onefile `
    --name "LegalRedactor" `
    --distpath $AppDir `
    --workpath $WorkPyI `
    --specpath $CacheDir `
    --hidden-import webview `
    $LauncherPy
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
Move-Item -Force (Join-Path $AppDir "LegalRedactor.exe") (Join-Path $AppDir "法律文书脱敏.exe")

Write-Host "== 7) 打包分发 ZIP ==" -ForegroundColor Cyan
$ZipName = if ($Full) { "法律文书脱敏-Windows-x64-全量离线版.zip" } else { "法律文书脱敏-Windows-x64.zip" }
$ZipPath = Join-Path $OutRoot $ZipName
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
if (Get-Command 7z -ErrorAction SilentlyContinue) {
    Push-Location $OutRoot
    & 7z a -tzip $ZipName "法律文书脱敏" | Out-Null
    Pop-Location
    if ($LASTEXITCODE -ne 0) { throw "7z archive failed" }
} else {
    Compress-Archive -Path $AppDir -DestinationPath $ZipPath -CompressionLevel Optimal
}

Write-Host "`n完成！Windows 产物位于：" -ForegroundColor Green
Write-Host "  目录: $AppDir"
Write-Host "  ZIP : $ZipPath"
