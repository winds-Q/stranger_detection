# Android 闲置手机一键移植与部署指南

本项目已内置 **OpenCV YuNet + SFace 轻量人脸识别后端**（免编译 `dlib`）以及**零拷贝 HTTP MJPEG 摄像头读取 / 零积压预览**，可直接部署到闲置的 64 位 Android 手机上长期值守。

---

## 硬件与系统要求
- **手机**：64 位 ARM (`arm64-v8a`)、Android 8.0 及以上、建议 4GB+ 内存
- **摄像头**：建议使用**后置摄像头**（尤其带升降前置的机型，避免频繁弹出磨损）
- **无需 Root、无需解锁 Bootloader**

---

## 方式一：Windows 电脑连 USB 一键部署（最推荐，约 5 分钟）

1. 在新手机上开启 **开发者选项 → USB 调试**（小米/OPPO/vivo 等国产机建议同时打开 **USB 安装**）。
2. 用数据线连接电脑，手机弹窗点 **允许 USB 调试**，并让手机连上家里 Wi-Fi。
3. 在项目根目录打开 PowerShell，运行一键部署脚本（把 `你的摄像头密码` 换成自定义密码，避免包含 `@` 或 `:`）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_android.ps1 `
  -InstallApps `
  -CamUser admin `
  -CamPass 你的摄像头密码
```

脚本会自动完成：
- 自动下载/定位 Google 官方 `adb`
- 自动下载并安装开源版 **Termux**（GitHub `arm64-v8a` debug 版）与 **Android IP Camera**
- 自动下载 YuNet / SFace ONNX 模型并推送项目到手机
- 自动在手机 Termux 换国内镜像源、升级 `libc++`、安装预编译 OpenCV、Flask、Waitress、PyYAML，并运行单元测试验证
- 自动生成动态 IP 快捷命令（`~/start_all`、`~/stop_all`、`~/status_all`）与 Termux 中文启动菜单

*(若新手机已手动装好两个 App，去掉 `-InstallApps` 参数即可。)*

---

## 方式二：纯手机免电脑部署（直接在手机 Termux 内执行）

1. 在新手机上分别安装以下两款开源 App：
   - **Termux**：https://github.com/termux/termux-app/releases （选 `arm64-v8a` 版，不要用 Google Play 旧版）
   - **Android IP Camera**：https://github.com/DigitallyRefined/android-ip-camera/releases （选 `arm64-v8a-release.apk`）
2. 打开 Termux，拉取项目代码并执行一键安装脚本：

```bash
pkg install -y git
git clone <你的仓库地址> ~/stranger_detection
cd ~/stranger_detection
CAM_USER=admin CAM_PASS=你的摄像头密码 bash scripts/setup_termux.sh
```

---

## 配置手机摄像头（Android IP Camera）

打开手机上的 **Android IP Camera**：
1. 授予 **相机权限**，保持使用**后置摄像头**。
2. 进入 **Settings（设置）**：
   - **TLS / HTTPS**：关闭（走纯 `http://`，供本机无证书校验直连）
   - **Username / Password**：填写与部署脚本一致的账号密码（避免 `@` 与 `:`）
   - **端口**：默认 `4444`
   - **分辨率**：推荐 `640×480` 或 `800×600`（省电防发烫）
   - **Device Safety**：保留默认的 45°C 电池高温自动暂停保护
   - **Start on boot**：可选开启，方便重启手机后自动启动
3. 回到主界面确认推流已开启（可开启 App 自带的**息屏/黑屏推流模式**）。

---

## 配置告警邮箱授权码（不要提交到 Git）

出于安全设计，SMTP 授权码不会保存在 `config.yaml` 里，只从环境变量 `STRANGER_DETECTION_SMTP_PASSWORD` 读取：

1. 用电脑或主力手机浏览器打开 **`http://<手机IP>:5050`**，填写 SMTP 服务器（如 QQ 邮箱 `smtp.qq.com:587` 或 `465`）、发件邮箱与收件邮箱并保存。
2. 在被部署手机的 **Termux** 中写入授权码（注意使用**英文双引号** `"`，不要用中文全角引号）：

```bash
echo 'export STRANGER_DETECTION_SMTP_PASSWORD="你的16位授权码"' > ~/stranger_detection/.smtp_secret
chmod 600 ~/stranger_detection/.smtp_secret
~/start_stranger
```

3. 刷新 `5050` 网页，点击 **发送测试邮件** 确认可正常收到邮件。

---

## 日常使用与排障贴士

- **重启手机后启动**：打开 `Android IP Camera` → 打开 `Termux` → 输入 **`~/start_all`**（自动拉起后台并尝试自动开启人脸检测）。
- **停止服务**：在 `Termux` 输入 **`~/stop_all`**（同时可划掉 `Android IP Camera` 省电）。
- **更换 Wi-Fi**：无需手动改任何配置！重新打开 `Termux` 会自动探测并显示新 Wi-Fi 下的局域网 IP；摄像头采用 `127.0.0.1:4444` 本机回环拉流，换任何 Wi-Fi 都不断流。
- **防杀后台 / 防降频**：
  - 下拉通知栏点亮 Termux 的 **Acquire wakelock**；
  - 在手机系统设置里将 **Termux** 和 **Android IP Camera** 的省电策略设为 **无限制**，并在最近任务界面锁定两个应用。
- **长期插电电池安全**：建议使用智能插座定时充放电（例如每天充 2–3 小时断电数小时），去掉厚重手机壳帮助散热，避免 7×24 小时满电导致锂电池鼓包。
