<#
.SYNOPSIS
    One-click Windows USB deployment script for deploying stranger_detection to an ARM64 Android phone.

.DESCRIPTION
    Automates:
      1. Finding or downloading official Google Android platform-tools (adb).
      2. Optionally downloading & installing open-source Termux (arm64-v8a debug) and Android IP Camera (arm64-v8a).
      3. Downloading OpenCV YuNet + SFace ONNX models locally if missing.
      4. Packaging & pushing stranger_detection to Termux ($HOME/stranger_detection).
      5. Running scripts/setup_termux.sh inside Termux to install Python, OpenCV, Flask, Waitress, and shortcuts.
      6. Starting the 5050 Web UI and verifying LAN reachability.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\deploy_android.ps1 -InstallApps -CamUser admin -CamPass MyCamPass2026
#>
[CmdletBinding()]
param(
    [string]$AdbPath = "",
    [switch]$InstallApps,
    [string]$CamUser = "admin",
    [string]$CamPass = "change_me_cam_pass",
    [int]$CamPort = 4444,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$CacheDir = Join-Path $env:LOCALAPPDATA "stranger_detection_deploy"
$DownloadsDir = Join-Path $CacheDir "downloads"
New-Item -ItemType Directory -Force -Path $CacheDir, $DownloadsDir | Out-Null

function Resolve-Adb {
    if ($AdbPath -and (Test-Path $AdbPath)) { return $AdbPath }
    $cmd = Get-Command adb -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $candidates = @(
        (Join-Path $CacheDir "platform-tools\adb.exe"),
        "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
        "C:\platform-tools\adb.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }

    Write-Host "[ADB] 未找到 adb，正在下载 Google 官方 platform-tools..." -ForegroundColor Cyan
    $zipPath = Join-Path $DownloadsDir "platform-tools.zip"
    $urls = @(
        "https://googledownloads.cn/android/repository/platform-tools-latest-windows.zip",
        "https://dl.google.com/android/repository/platform-tools-latest-windows.zip"
    )
    $ok = $false
    foreach ($u in $urls) {
        & curl.exe -fL --connect-timeout 15 --max-time 60 -o $zipPath $u
        if ($LASTEXITCODE -eq 0 -and (Test-Path $zipPath) -and ((Get-Item $zipPath).Length -gt 1000000)) {
            $ok = $true
            break
        }
    }
    if (-not $ok) { throw "下载 platform-tools 失败，请手动安装 adb 并通过 -AdbPath 指定。" }
    Expand-Archive -Path $zipPath -DestinationPath $CacheDir -Force
    Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
    return (Join-Path $CacheDir "platform-tools\adb.exe")
}

function Get-LatestGitHubApkUrl([string]$Repo, [string]$AssetRegex) {
    $finalUrl = & curl.exe -sI -L --connect-timeout 15 -o NUL -w "%{url_effective}" "https://github.com/$Repo/releases/latest"
    if ($finalUrl -notmatch '/releases/tag/(.+)$') {
        throw "无法获取 $Repo 最新发布版本。"
    }
    $tag = $Matches[1]
    $html = & curl.exe -sL --connect-timeout 15 "https://github.com/$Repo/releases/expanded_assets/$tag"
    $match = [regex]::Matches($html, 'href="(/[^"]+\.apk)"') |
        ForEach-Object { "https://github.com" + $_.Groups[1].Value } |
        Where-Object { $_ -match $AssetRegex } |
        Select-Object -First 1
    if (-not $match) { throw "未在 $Repo ($tag) 中找到匹配 $AssetRegex 的 APK。" }
    return $match
}

$adb = Resolve-Adb
Write-Host "[1/6] 使用 ADB: $adb" -ForegroundColor Green

$devLines = (& $adb devices) -split "`n" | Where-Object { $_ -match "\tdevice$" }
if (-not $devLines) {
    & $adb devices -l
    throw "未检测到已授权的 Android 设备！请连接数据线、开启 USB 调试并在手机端点击允许。"
}

$model = (& $adb shell getprop ro.product.model).Trim()
$androidVer = (& $adb shell getprop ro.build.version.release).Trim()
$abi = (& $adb shell getprop ro.product.cpu.abi).Trim()
Write-Host "已连接设备: $model (Android $androidVer, ABI: $abi)" -ForegroundColor Green
if ($abi -notmatch "arm64") {
    Write-Warning "当前设备 ABI 为 $abi，本脚本默认针对 arm64-v8a 设备优化。"
}

# Keep screen awake during deployment
& $adb shell "svc power stayon usb" | Out-Null

try {
    if ($InstallApps) {
        Write-Host "[2/6] 下载并安装开源 Termux 与 Android IP Camera..." -ForegroundColor Cyan

        $termuxApk = Join-Path $DownloadsDir "termux-arm64-debug.apk"
        if (-not (Test-Path $termuxApk) -or (Get-Item $termuxApk).Length -lt 5000000) {
            $termuxUrl = Get-LatestGitHubApkUrl "termux/termux-app" "github-debug_arm64-v8a\.apk$"
            Write-Host "下载 Termux: $termuxUrl"
            & curl.exe -fL --connect-timeout 15 --max-time 180 -o $termuxApk $termuxUrl
        }
        Write-Host "安装 Termux（如手机弹出确认框请点继续安装）..."
        & $adb install -r $termuxApk
        if ($LASTEXITCODE -ne 0) {
            & $adb push $termuxApk /sdcard/Download/termux-arm64-debug.apk | Out-Null
            throw "USB 安装 Termux 被手机拦截，已将安装包推送至手机 /Download/termux-arm64-debug.apk，请手动点安装后重新运行脚本（不加 -InstallApps）。"
        }

        $camApk = Join-Path $DownloadsDir "androidipcamera-arm64.apk"
        if (-not (Test-Path $camApk) -or (Get-Item $camApk).Length -lt 2000000) {
            $camUrl = Get-LatestGitHubApkUrl "DigitallyRefined/android-ip-camera" "arm64-v8a-release\.apk$"
            Write-Host "下载 Android IP Camera: $camUrl"
            & curl.exe -fL --connect-timeout 15 --max-time 180 -o $camApk $camUrl
        }
        Write-Host "安装 Android IP Camera（如手机弹出确认框请点继续安装）..."
        & $adb install -r $camApk
        if ($LASTEXITCODE -ne 0) {
            & $adb push $camApk /sdcard/Download/androidipcamera-arm64.apk | Out-Null
            Write-Warning "USB 安装 Android IP Camera 被拦截，已推送至手机 /Download/androidipcamera-arm64.apk，请手动安装。"
        }

        & $adb shell "dumpsys deviceidle whitelist +com.termux; dumpsys deviceidle whitelist +com.github.digitallyrefined.androidipcamera; cmd appops set com.termux RUN_IN_BACKGROUND allow; cmd appops set com.termux RUN_ANY_IN_BACKGROUND allow; cmd appops set com.termux WAKE_LOCK allow" | Out-Null
        & $adb shell "am start -n com.termux/.HomeActivity" | Out-Null
        Write-Host "等待 Termux 首次初始化 bootstrap (8秒)..."
        Start-Sleep -Seconds 8
    } else {
        Write-Host "[2/6] 跳过 APK 安装（如需自动装 Termux/摄像头 App 请加 -InstallApps）" -ForegroundColor Yellow
    }

    # Verify Termux is installed & debuggable (run-as supported)
    $pkgCheck = (& $adb shell "pm list packages com.termux") -join ""
    if ($pkgCheck -notmatch "com\.termux") {
        throw "手机未安装 Termux，请加上 -InstallApps 参数或先手动安装 GitHub debug 版 Termux。"
    }

    Write-Host "[3/6] 检查本地 ONNX 人脸模型..." -ForegroundColor Cyan
    $modelsDir = Join-Path $ProjectRoot "models"
    New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null
    $yunet = Join-Path $modelsDir "face_detection_yunet_2023mar.onnx"
    $sface = Join-Path $modelsDir "face_recognition_sface_2021dec.onnx"
    if (-not (Test-Path $yunet) -or (Get-Item $yunet).Length -lt 100000) {
        & curl.exe -fL --connect-timeout 15 --max-time 120 -o $yunet "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    }
    if (-not (Test-Path $sface) -or (Get-Item $sface).Length -lt 10000000) {
        & curl.exe -fL --connect-timeout 15 --max-time 240 -o $sface "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
    }

    Write-Host "[4/6] 打包并推送项目到手机 Termux..." -ForegroundColor Cyan
    $tarPath = Join-Path $CacheDir "stranger_detection_deploy.tar.gz"
    $parentDir = Split-Path -Parent $ProjectRoot
    $folderName = Split-Path -Leaf $ProjectRoot
    & tar.exe -czf $tarPath `
        --exclude=".git" `
        --exclude="__pycache__" `
        --exclude="tests/.tmp" `
        --exclude="logs" `
        --exclude="config.yaml" `
        --exclude="data/*.db" `
        --exclude="data/*.db-*" `
        --exclude="snapshots/*.jpg" `
        --exclude="snapshots/*.jpeg" `
        --exclude="snapshots/*.png" `
        -C $parentDir $folderName

    & $adb push $tarPath /data/local/tmp/stranger_detection_deploy.tar.gz
    & $adb shell "cat /data/local/tmp/stranger_detection_deploy.tar.gz | run-as com.termux sh -c 'cat > /data/data/com.termux/files/home/stranger_detection_deploy.tar.gz'"
    & $adb shell "rm -f /data/local/tmp/stranger_detection_deploy.tar.gz"
    & $adb shell "run-as com.termux sh -c 'cd /data/data/com.termux/files/home && tar -xzf stranger_detection_deploy.tar.gz && rm -f stranger_detection_deploy.tar.gz && sed -i \"s/\r$//\" stranger_detection/scripts/setup_termux.sh && chmod +x stranger_detection/scripts/setup_termux.sh'"
    if ($LASTEXITCODE -ne 0) {
        throw "向 Termux 解压项目失败。请确认安装的是 GitHub debug 版 Termux APK（支持 run-as），或改用 ANDROID_DEPLOY.md 中的纯手机安装方式。"
    }

    Write-Host "[5/6] 在手机 Termux 内自动安装 Python/OpenCV 依赖并初始化服务..." -ForegroundColor Cyan
    $skipVal = if ($SkipTests) { "1" } else { "0" }
    $remoteCmd = "export CAM_USER='$CamUser' CAM_PASS='$CamPass' CAM_PORT='$CamPort' SKIP_TESTS='$skipVal'; /data/data/com.termux/files/usr/bin/bash /data/data/com.termux/files/home/stranger_detection/scripts/setup_termux.sh"
    $remoteCmd | & $adb shell "run-as com.termux /data/data/com.termux/files/usr/bin/bash"
    if ($LASTEXITCODE -ne 0) {
        throw "Termux 环境安装过程中出现错误，请查看上方日志。"
    }

    Write-Host "[6/6] 启动 5050 控制台并检查访问地址..." -ForegroundColor Cyan
    & $adb shell "run-as com.termux /data/data/com.termux/files/home/stranger_detection/start.sh"
    $phoneIp = (& $adb shell "run-as com.termux /data/data/com.termux/files/home/stranger_detection/get_ip.sh").Trim()
    if (-not $phoneIp) { $phoneIp = "<手机局域网IP>" }

    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host " 部署完成！" -ForegroundColor Green
    Write-Host " 1. 打开手机上的 Android IP Camera："
    Write-Host "    - 允许相机权限（选后置摄像头、分辨率 640x480）"
    Write-Host "    - 关闭 TLS/HTTPS，端口设为 $CamPort"
    Write-Host "    - 用户名/密码设为: $CamUser / $CamPass"
    Write-Host " 2. 浏览器打开: http://${phoneIp}:5050"
    Write-Host " 3. 拔线长期运行前，在手机 Termux 里运行一次 ~/start_all"
    Write-Host "==========================================================" -ForegroundColor Green
}
finally {
    & $adb shell "svc power stayon false" 2>$null | Out-Null
}
