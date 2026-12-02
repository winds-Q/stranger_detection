#!/data/data/com.termux/files/usr/bin/bash
# One-click Termux environment & service setup for stranger_detection (ARM64 Android)
# Usage:
#   bash scripts/setup_termux.sh
# Optional environment variables:
#   CAM_USER=admin CAM_PASS=your_cam_pass CAM_PORT=4444 SKIP_TESTS=0 bash scripts/setup_termux.sh

set -euo pipefail

export HOME="${HOME:-/data/data/com.termux/files/home}"
export PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"
export PATH="$PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$PREFIX/lib"
export TMPDIR="$PREFIX/tmp"
export DEBIAN_FRONTEND=noninteractive
mkdir -p "$TMPDIR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

CAM_USER="${CAM_USER:-admin}"
CAM_PASS="${CAM_PASS:-change_me_cam_pass}"
CAM_PORT="${CAM_PORT:-4444}"
SKIP_TESTS="${SKIP_TESTS:-0}"

echo "=========================================="
echo " stranger_detection · Termux 一键部署"
echo " 项目目录: $PROJECT_DIR"
echo "=========================================="

# 1. Configure fast mirror & IPv4 for apt
echo "[1/6] 配置 Termux 软件源..."
mkdir -p "$PREFIX/etc/apt/apt.conf.d"
echo 'Acquire::ForceIPv4 "true";' > "$PREFIX/etc/apt/apt.conf.d/99force-ipv4"

APT_MIRROR=""
for mirror in \
  "https://mirrors.ustc.edu.cn/termux/apt/termux-main" \
  "https://mirrors.bfsu.edu.cn/termux/apt/termux-main" \
  "https://packages-cf.termux.dev/apt/termux-main"; do
  echo "deb $mirror stable main" > "$PREFIX/etc/apt/sources.list"
  if apt-get update -y >/dev/null 2>&1; then
    APT_MIRROR="$mirror"
    echo "使用软件源: $APT_MIRROR"
    break
  fi
done
if [ -z "$APT_MIRROR" ]; then
  echo "错误: 无法连接任何 Termux 软件源，请检查手机网络。" >&2
  exit 1
fi

# 2. Install base runtime + upgrade libc++ (avoids ffmpeg/opencv symbol mismatch)
echo "[2/6] 安装 Python、NumPy、libc++、dbus 与 x11-repo..."
APT_OPTS='-o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold'
apt-get install -y $APT_OPTS libc++ python python-numpy dbus curl x11-repo

# Point x11-repo to matching mirror
X11_MIRROR="${APT_MIRROR/termux-main/termux-x11}"
if [ -f "$PREFIX/etc/apt/sources.list.d/x11.list" ]; then
  echo "deb $X11_MIRROR x11 main" > "$PREFIX/etc/apt/sources.list.d/x11.list"
fi
apt-get update -y >/dev/null 2>&1 || true

# 3. Install precompiled OpenCV (guard against xdg-utils CPAN postinst hang)
echo "[3/6] 安装预编译 OpenCV..."
if ! python3 -c "import cv2" >/dev/null 2>&1; then
  # Unpack first so we can safely neutralize xdg-utils Perl CPAN download hang if pulled in
  apt-get install -y --download-only $APT_OPTS opencv-python || true
  apt-get install -y $APT_OPTS opencv-python || {
    if [ -f "$PREFIX/var/lib/dpkg/info/xdg-utils.postinst" ]; then
      printf '#!/data/data/com.termux/files/usr/bin/sh\nexit 0\n' > "$PREFIX/var/lib/dpkg/info/xdg-utils.postinst"
      chmod +x "$PREFIX/var/lib/dpkg/info/xdg-utils.postinst"
    fi
    dpkg --configure -a
  }
fi

# 4. Install pure-Python web & YAML dependencies
echo "[4/6] 安装 PyYAML、Flask、Waitress..."
pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple pyyaml flask waitress \
  || pip install --no-cache-dir pyyaml flask waitress

python3 -c "import cv2, numpy, yaml, flask, waitress; assert hasattr(cv2, 'FaceDetectorYN') and hasattr(cv2, 'FaceRecognizerSF'); print('依赖校验通过: OpenCV', cv2.__version__)"

# 5. Download YuNet + SFace ONNX models if missing
echo "[5/6] 检查并下载 YuNet + SFace 人脸模型..."
mkdir -p "$PROJECT_DIR/models" "$PROJECT_DIR/data" "$PROJECT_DIR/known_faces" "$PROJECT_DIR/snapshots" "$PROJECT_DIR/logs"
YUNET="$PROJECT_DIR/models/face_detection_yunet_2023mar.onnx"
SFACE="$PROJECT_DIR/models/face_recognition_sface_2021dec.onnx"

if [ ! -f "$YUNET" ] || [ "$(wc -c < "$YUNET")" -lt 100000 ]; then
  curl -fL --connect-timeout 15 --max-time 120 -o "$YUNET" \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
fi
if [ ! -f "$SFACE" ] || [ "$(wc -c < "$SFACE")" -lt 10000000 ]; then
  curl -fL --connect-timeout 15 --max-time 240 -o "$SFACE" \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
fi

# 6. Create mobile config.yaml (only if not present) and helper scripts
echo "[6/6] 生成手机端配置与快捷管理命令..."
if [ ! -f "$PROJECT_DIR/config.yaml" ]; then
cat << EOF > "$PROJECT_DIR/config.yaml"
camera:
  # Android IP Camera 本机回环推流地址（换 Wi-Fi 也不用改）
  device_id: "http://${CAM_USER}:${CAM_PASS}@127.0.0.1:${CAM_PORT}/video/mjpeg"
  width: 640
  height: 480
  read_failure_threshold: 10
  reconnect_interval_seconds: 5

recognition:
  backend: "opencv"
  models_dir: "./models"
  score_threshold: 0.75
  # SFace 余弦距离阈值（官方默认对应 0.637，0.55 更严谨）
  tolerance: 0.55
  model: "hog"
  stranger_tolerance: 0.60
  stranger_retention_seconds: 3600
  stranger_max_samples: 5

processing:
  detect_every_n_frames: 2
  max_detection_fps: 3
  detection_scale: 0.5

detection_confirmation:
  window_seconds: 3
  required_hits: 3
  minimum_duration_seconds: 1

stranger_tracking:
  leave_timeout_seconds: 30

alert:
  enabled: true
  cooldown_seconds: 180
  smtp_server: "smtp.qq.com"
  smtp_port: 587
  sender_email: ""
  receiver_emails: []
  queue_size: 20
  retry_count: 2
  retry_backoff_seconds: 2

snapshot:
  save_to: "./snapshots/"
  max_snapshots: 200

database:
  path: "./data/alerts.db"
  face_cache_path: "./data/face_encodings.db"

retention:
  snapshots_days: 7
  logs_days: 14
  events_days: 30
  cleanup_interval_hours: 12

face_upload_validation:
  min_face_size: 60
  min_blur_score: 30
  min_brightness: 35
  max_brightness: 225
  duplicate_image_difference: 2.0

web:
  startup_timeout_seconds: 30

preview:
  enabled: true
  jpeg_quality: 65
  max_fps: 15
  max_width: 640
EOF
fi

# Dynamic LAN IP helper (works under Android 11+ SELinux)
cat << 'EOF' > "$PROJECT_DIR/get_ip.sh"
#!/data/data/com.termux/files/usr/bin/bash
export PATH="/data/data/com.termux/files/usr/bin:$PATH"
export LD_LIBRARY_PATH="/data/data/com.termux/files/usr/lib"
python3 - << 'PYEOF' 2>/dev/null || true
import socket
for target in ("223.5.5.5", "192.168.1.1", "10.0.0.1"):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target, 80))
        ip = s.getsockname()[0]
        if ip and not ip.startswith("127."):
            print(ip)
            break
    except OSError:
        pass
    finally:
        s.close()
PYEOF
EOF

cat << EOF > "$PROJECT_DIR/start.sh"
#!/data/data/com.termux/files/usr/bin/bash
export HOME=/data/data/com.termux/files/home
export PREFIX=/data/data/com.termux/files/usr
export PATH="\$PREFIX/bin:\$PATH"
export LD_LIBRARY_PATH="\$PREFIX/lib"
export STRANGER_DETECTION_WEB_HOST=0.0.0.0
export STRANGER_DETECTION_WEB_PORT=5050

if [ -f "$PROJECT_DIR/.smtp_secret" ]; then
  . "$PROJECT_DIR/.smtp_secret"
fi

cd "$PROJECT_DIR"
mkdir -p logs data known_faces snapshots
command -v termux-wake-lock >/dev/null 2>&1 && termux-wake-lock || true

pkill -f "stranger_detection/run_web.py" 2>/dev/null || true
pkill -f "python3 run_web.py" 2>/dev/null || true
sleep 1

nohup python3 "$PROJECT_DIR/run_web.py" > "$PROJECT_DIR/logs/web.log" 2>&1 < /dev/null &
sleep 3

IP=\$("$PROJECT_DIR/get_ip.sh")
SHOW_IP="\${IP:-127.0.0.1}"
echo "=========================================="
echo " 陌生人检测控制台已启动！"
echo " 浏览器访问: http://\${SHOW_IP}:5050"
echo "=========================================="
EOF

cat << 'EOF' > "$PROJECT_DIR/stop.sh"
#!/data/data/com.termux/files/usr/bin/bash
export PATH="/data/data/com.termux/files/usr/bin:$PATH"
pkill -f "stranger_detection/run_web.py" 2>/dev/null || true
pkill -f "python3 run_web.py" 2>/dev/null || true
command -v termux-wake-unlock >/dev/null 2>&1 && termux-wake-unlock || true
echo "陌生人检测服务已停止。"
EOF

cat << EOF > "$PROJECT_DIR/status.sh"
#!/data/data/com.termux/files/usr/bin/bash
export PATH="/data/data/com.termux/files/usr/bin:\$PATH"
IP=\$("$PROJECT_DIR/get_ip.sh")
SHOW_IP="\${IP:-未连接Wi-Fi}"
echo "当前局域网 IP: \$SHOW_IP"
if pgrep -f "run_web.py" >/dev/null 2>&1; then
  ST=\$(curl -s --max-time 2 "http://127.0.0.1:5050/api/status" 2>/dev/null || true)
  if echo "\$ST" | grep -Eq '"running":[[:space:]]*true'; then
    echo "[运行中] 5050 监控(检测中) -> http://\${SHOW_IP}:5050"
  else
    echo "[运行中] 5050 监控(待启动) -> http://\${SHOW_IP}:5050"
  fi
else
  echo "[已停止] 5050 监控后台"
fi
EOF

cat << EOF > "$HOME/start_all"
#!/data/data/com.termux/files/usr/bin/bash
export HOME=/data/data/com.termux/files/home
export PREFIX=/data/data/com.termux/files/usr
export PATH="\$PREFIX/bin:\$PATH"
export LD_LIBRARY_PATH="\$PREFIX/lib"

command -v termux-wake-lock >/dev/null 2>&1 && termux-wake-lock || true
if [ -x "\$HOME/nas/start.sh" ]; then
  "\$HOME/nas/start.sh"
fi
"$PROJECT_DIR/start.sh"

RES=\$(curl -s -X POST --max-time 15 "http://127.0.0.1:5050/api/detect/start" 2>/dev/null || true)
if echo "\$RES" | grep -Eq '"ok":[[:space:]]*true'; then
  echo ">>> 实时检测已自动开启！"
elif echo "\$RES" | grep -q '已在运行'; then
  echo ">>> 实时检测已在运行中！"
else
  echo ">>> 请先打开 Android IP Camera 开启推流，再在 5050 网页点启动检测"
fi
"$PROJECT_DIR/status.sh"
EOF

cat << EOF > "$HOME/stop_all"
#!/data/data/com.termux/files/usr/bin/bash
export HOME=/data/data/com.termux/files/home
export PATH="/data/data/com.termux/files/usr/bin:\$PATH"
if [ -x "\$HOME/nas/stop.sh" ]; then
  "\$HOME/nas/stop.sh"
fi
"$PROJECT_DIR/stop.sh"
EOF

chmod +x "$PROJECT_DIR/get_ip.sh" "$PROJECT_DIR/start.sh" "$PROJECT_DIR/stop.sh" "$PROJECT_DIR/status.sh" "$HOME/start_all" "$HOME/stop_all"
ln -sf "$PROJECT_DIR/start.sh" "$HOME/start_stranger"
ln -sf "$PROJECT_DIR/stop.sh" "$HOME/stop_stranger"
ln -sf "$PROJECT_DIR/status.sh" "$HOME/status_stranger"
ln -sf "$PROJECT_DIR/status.sh" "$HOME/status_all"

# Termux startup guide (dynamic IP)
touch "$HOME/.hushlogin"
cat << EOF > "$HOME/.bashrc"
_CUR_IP=\$("$PROJECT_DIR/get_ip.sh" 2>/dev/null || true)
_SHOW_IP="\${_CUR_IP:-未连接Wi-Fi}"
cat << GUIDE
==========================================
   stranger_detection · 手机端快捷指南
   当前 Wi-Fi IP: \${_SHOW_IP}
==========================================
【常用命令】
  ~/start_all       启动服务并尝试开启检测
  ~/stop_all        停止服务并释放防休眠锁
  ~/status_all      查看当前运行状态
  ~/start_stranger  仅启动 5050 监控后台
  ~/stop_stranger   仅停止 5050 监控后台

【访问地址】
  监控控制台: http://\${_SHOW_IP}:5050
  摄像头推流: http://\${_SHOW_IP}:${CAM_PORT}
  * 邮箱授权码请保存于:
    $PROJECT_DIR/.smtp_secret
==========================================
GUIDE
unset _CUR_IP _SHOW_IP
EOF

cat << 'EOF' > "$HOME/.bash_profile"
if [ -f "$HOME/.bashrc" ]; then
  . "$HOME/.bashrc"
fi
EOF

if [ "$SKIP_TESTS" != "1" ]; then
  echo "=== 运行单元测试验证 ==="
  cd "$PROJECT_DIR"
  python3 -m unittest discover -s tests -q
fi

echo "=========================================="
echo " 部署完成！重启手机后打开 Android IP Camera，"
echo " 再在 Termux 中运行 ~/start_all 即可。"
echo "=========================================="
