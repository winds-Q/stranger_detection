import json
import logging
import os
import queue
import re
import sys
import threading
import time
import unicodedata
import uuid

import cv2
import numpy as np
import yaml
from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera import Camera
from detector import FaceDetector
from recognizer import (
    FaceRecognizer,
    StrangerTracker,
    SUPPORTED_IMAGE_EXTENSIONS,
    person_name_from_filename,
)
from alerter import Alerter, AsyncAlertDispatcher
from config_loader import Config
from logger import setup_logger
from processing import FrameProcessingController, StrangerConfirmation
from events import StrangerEventManager
from visual import annotate_frame
from health import RuntimeHealth
from storage import AlertEventRepository
from cleanup import RetentionCleaner, RetentionWorker
from face_validation import FaceImageValidator

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

_detection_thread: threading.Thread | None = None
_stop_event = threading.Event()
_startup_event = threading.Event()
_log_queue: queue.Queue = queue.Queue(maxsize=200)
_known_faces_dir = os.path.join(PROJECT_ROOT, "known_faces")
_reload_event = threading.Event()  # 通知检测线程重新加载熟人库
_detection_error: str | None = None
_startup_phase = "idle"
_allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
_camera_operation_lock = threading.Lock()
_camera_scan_max_devices = 6
_health = RuntimeHealth()
_active_recognizer = None
_active_alerter = None
_active_alert_dispatcher = None
_event_repository = AlertEventRepository(os.path.join(PROJECT_ROOT, "data", "alerts.db"))
_face_cache_path = os.path.join(PROJECT_ROOT, "data", "face_encodings.db")
_preview_condition = threading.Condition()
_preview_jpeg = None
_preview_version = 0


_handler = None


def _init_sse_handler():
    global _handler
    if _handler is not None:
        return
    _handler = _SSELogHandler()
    _handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    logging.getLogger().addHandler(_handler)


class _SSELogHandler(logging.Handler):
    def emit(self, record):
        # Browser polling/access records are implementation noise, not runtime events.
        if record.name == "werkzeug":
            return
        try:
            entry = self.format(record)
            _log_queue.put_nowait(entry)
        except queue.Full:
            pass


def _publish_preview_jpeg(jpeg_bytes: bytes):
    global _preview_jpeg, _preview_version
    with _preview_condition:
        _preview_jpeg = jpeg_bytes
        _preview_version += 1
        _preview_condition.notify_all()


def _publish_preview(frame, jpeg_quality=75, max_width=800):
    preview_frame = frame
    if max_width and frame.shape[1] > max_width:
        scale = float(max_width) / float(frame.shape[1])
        preview_frame = cv2.resize(
            frame,
            (int(max_width), max(1, int(round(frame.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(
        ".jpg", preview_frame, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    )
    if not ok:
        return
    _publish_preview_jpeg(encoded.tobytes())


def _clear_preview():
    global _preview_jpeg, _preview_version
    with _preview_condition:
        _preview_jpeg = None
        _preview_version += 1
        _preview_condition.notify_all()


def _reload_recognizer(
    tolerance: float,
    backend: str = "auto",
    models_dir: str | None = None,
    score_threshold: float = 0.75,
) -> FaceRecognizer:
    """重新加载熟人库。"""
    return FaceRecognizer(
        known_faces_dir=_known_faces_dir,
        tolerance=tolerance,
        cache_path=_face_cache_path,
        backend=backend,
        models_dir=models_dir,
        score_threshold=score_threshold,
    )


def _detection_loop(config):
    global _detection_error, _active_recognizer, _active_alerter
    global _active_alert_dispatcher, _startup_phase
    _log = logging.getLogger(__name__)
    camera = None
    alert_dispatcher = None
    known_last_logged = {}
    preview_cfg = config.get("preview", {})
    preview_enabled = preview_cfg.get("enabled", True)
    preview_quality = preview_cfg.get("jpeg_quality", 65)
    preview_max_fps = float(preview_cfg.get("max_fps", 15))
    preview_min_interval = (1.0 / preview_max_fps) if preview_max_fps > 0 else 0.0
    preview_max_width = int(preview_cfg.get("max_width", 640))
    last_preview_time = 0.0
    annotation_lock = threading.Lock()
    last_annotations = []
    last_annotations_time = 0.0
    annotation_ttl_seconds = 1.0
    ai_frame_lock = threading.Lock()
    ai_frame_event = threading.Event()
    pending_ai_frame = None
    ai_thread = None
    rec_backend = config.recognition.get("backend", "auto")
    models_dir = config.resolve_path(
        config.recognition.get("models_dir", "./models")
    )
    score_threshold = float(config.recognition.get("score_threshold", 0.75))

    try:
        _startup_phase = "正在打开摄像头"
        camera = Camera(
            device_id=config.camera["device_id"],
            width=config.camera.get("width", 640),
            height=config.camera.get("height", 480),
            read_failure_threshold=config.camera.get(
                "read_failure_threshold", 10
            ),
            reconnect_interval_seconds=config.camera.get(
                "reconnect_interval_seconds", 5
            ),
        )
        _startup_phase = "正在初始化人脸检测器"
        detector = FaceDetector(
            model=config.recognition.get("model", "hog"),
            upsample=config.recognition.get("upsample", 1),
            backend=rec_backend,
            models_dir=models_dir,
            score_threshold=score_threshold,
        )
        _startup_phase = "正在加载熟人样本"
        recognizer = FaceRecognizer(
            known_faces_dir=_known_faces_dir,
            tolerance=config.recognition.get("tolerance", 0.5),
            cache_path=config.resolve_path(
                config.database.get("face_cache_path", "./data/face_encodings.db")
            ),
            backend=rec_backend,
            models_dir=models_dir,
            score_threshold=score_threshold,
        )
        stranger_tracker = StrangerTracker(
            tolerance=config.recognition.get("stranger_tolerance", 0.5),
            retention_seconds=config.recognition.get(
                "stranger_retention_seconds", 3600
            ),
            max_samples=config.recognition.get("stranger_max_samples", 5),
            backend=rec_backend,
        )
        _startup_phase = "正在初始化告警模块"
        alerter = Alerter(
            config,
            snapshot_callback=lambda event_id, path: (
                _event_repository.update_notification(
                    event_id, "pending", snapshot_path=path
                )
            ),
        )
        alert_dispatcher = AsyncAlertDispatcher(
            alerter,
            cooldown_seconds=config.alert.get("cooldown_seconds", 180),
            queue_size=config.alert.get("queue_size", 20),
            retry_count=config.alert.get("retry_count", 2),
            retry_backoff_seconds=config.alert.get(
                "retry_backoff_seconds", 2
            ),
            result_callback=lambda event_id, success: (
                _event_repository.update_notification(
                    event_id, "sent" if success else "failed"
                )
            ),
        )
        processor = FrameProcessingController(**config.processing)
        confirmation = StrangerConfirmation(**config.detection_confirmation)
        event_manager = StrangerEventManager(**config.stranger_tracking)
        _detection_error = None
        _active_recognizer = recognizer
        _active_alerter = alerter
        _active_alert_dispatcher = alert_dispatcher
        _health.reset()
        _health.set_camera_state(camera.state)
        _startup_event.set()
        _startup_phase = "running"
        _log.info("检测已启动")

        def _ai_worker():
            nonlocal recognizer, last_annotations, last_annotations_time, pending_ai_frame
            while not _stop_event.is_set():
                if _reload_event.is_set():
                    _reload_event.clear()
                    recognizer = _reload_recognizer(
                        tolerance=config.recognition.get("tolerance", 0.5),
                        backend=rec_backend,
                        models_dir=models_dir,
                        score_threshold=score_threshold,
                    )
                    _log.info("熟人库已重新加载 (%d 人)", recognizer.known_count)

                if not ai_frame_event.wait(timeout=0.2):
                    continue
                ai_frame_event.clear()
                with ai_frame_lock:
                    ai_frame = pending_ai_frame
                    pending_ai_frame = None
                if ai_frame is None:
                    continue

                detection_frame = processor.prepare_frame(ai_frame)
                _health.record_detection()
                face_locations = detector.detect(detection_frame)
                if not face_locations:
                    with annotation_lock:
                        last_annotations = []
                    for departed_id in event_manager.mark_departures():
                        confirmation.reset(departed_id)
                        _event_repository.mark_departed(departed_id)
                    continue

                face_encodings = detector.encode(detection_frame, face_locations)
                original_locations = processor.restore_locations(face_locations)
                annotations = []
                alert_event_ids = []
                for encoding, location in zip(face_encodings, original_locations):
                    known_name = recognizer.recognize(encoding)
                    if known_name is None:
                        stranger_id = stranger_tracker.identify(encoding)
                        annotations.append((location, stranger_id, True))
                        confirmed = confirmation.observe(stranger_id)
                        event_id = event_manager.observe(stranger_id, confirmed)
                        if event_id:
                            _event_repository.record_observation(event_id, stranger_id)
                            alert_event_ids.append(event_id)
                    else:
                        annotations.append((location, known_name, False))
                        now = time.monotonic()
                        if now - known_last_logged.get(known_name, 0) >= 30:
                            _log.info("检测到熟人：%s", known_name)
                            known_last_logged[known_name] = now

                with annotation_lock:
                    last_annotations = annotations
                    last_annotations_time = time.monotonic()

                if alert_event_ids:
                    alert_frame = annotate_frame(ai_frame, annotations)
                    for event_id in alert_event_ids:
                        if alert_dispatcher.submit(alert_frame, event_id):
                            _health.record_alert()

                confirmation.cleanup()
                for departed_id in event_manager.mark_departures():
                    confirmation.reset(departed_id)
                    _event_repository.mark_departed(departed_id)

        ai_thread = threading.Thread(
            target=_ai_worker,
            name="face-ai-worker",
            daemon=True,
        )
        ai_thread.start()

        while not _stop_event.is_set():
            raw_jpg = camera.get_latest_jpeg() if getattr(camera, "supports_raw_jpeg", False) else None
            if raw_jpg is not None:
                _health.set_camera_state(camera.state)
                _health.record_frame()
                now_mono = time.monotonic()
                need_ai = processor.should_process()
                with annotation_lock:
                    active_annotations = (
                        list(last_annotations)
                        if last_annotations
                        and (now_mono - last_annotations_time) <= annotation_ttl_seconds
                        else []
                    )
                decoded_frame = None
                if need_ai or active_annotations:
                    decoded_frame = cv2.imdecode(
                        np.frombuffer(raw_jpg, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                if need_ai and decoded_frame is not None:
                    with ai_frame_lock:
                        pending_ai_frame = decoded_frame
                    ai_frame_event.set()
                if (
                    preview_enabled
                    and (now_mono - last_preview_time) >= preview_min_interval
                ):
                    if active_annotations and decoded_frame is not None:
                        _publish_preview(
                            annotate_frame(decoded_frame, active_annotations),
                            preview_quality,
                            preview_max_width,
                        )
                    else:
                        # Zero-copy raw JPEG passthrough: 0ms decode, 0ms encode!
                        _publish_preview_jpeg(raw_jpg)
                    last_preview_time = now_mono
                continue

            if getattr(camera, "supports_raw_jpeg", False):
                _health.set_camera_state(camera.state)
                time.sleep(0.01)
                continue

            frame = camera.get_frame()
            _health.set_camera_state(camera.state)
            if frame is None:
                time.sleep(0.01)
                continue
            _health.record_frame()

            if processor.should_process():
                with ai_frame_lock:
                    pending_ai_frame = frame
                ai_frame_event.set()

            now_mono = time.monotonic()
            if (
                preview_enabled
                and (now_mono - last_preview_time) >= preview_min_interval
            ):
                with annotation_lock:
                    active_annotations = (
                        list(last_annotations)
                        if last_annotations
                        and (now_mono - last_annotations_time) <= annotation_ttl_seconds
                        else []
                    )
                preview_img = (
                    annotate_frame(frame, active_annotations)
                    if active_annotations
                    else frame
                )
                _publish_preview(preview_img, preview_quality, preview_max_width)
                last_preview_time = now_mono
    except Exception as exc:
        _detection_error = str(exc)
        _log.exception("检测线程异常退出: %s", exc)
    finally:
        _startup_event.set()
        ai_frame_event.set()
        if ai_thread is not None and ai_thread.is_alive():
            ai_thread.join(timeout=3)
        if camera is not None:
            camera.release()
        _health.set_camera_state("disconnected")
        if alert_dispatcher is not None:
            alert_dispatcher.close()
        _active_recognizer = None
        _active_alerter = None
        _active_alert_dispatcher = None
        _clear_preview()
        _startup_phase = "idle"
        _log.info("检测已停止")


# ── Routes ──────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    running = _detection_thread is not None and _detection_thread.is_alive()
    health = _health.snapshot(
        known_faces=_active_recognizer.known_count if _active_recognizer else 0,
        smtp_configured=_active_alerter.is_configured if _active_alerter else False,
        alert_queue_pending=(
            _active_alert_dispatcher.pending_count
            if _active_alert_dispatcher else 0
        ),
    )
    return jsonify({"running": running, "error": _detection_error, **health})


@app.route("/api/preview")
def api_preview():
    running = _detection_thread is not None and _detection_thread.is_alive()
    if not running:
        return jsonify({"ok": False, "message": "检测未运行"}), 409

    def generate():
        delivered_version = -1
        while _detection_thread and _detection_thread.is_alive():
            with _preview_condition:
                _preview_condition.wait_for(lambda: _preview_version != delivered_version, timeout=5)
                image = _preview_jpeg
                delivered_version = _preview_version
            if image:
                yield (
                    f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(image)}\r\n\r\n".encode("ascii")
                    + image
                    + b"\r\n"
                )

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-store"})


@app.route("/api/preview/snapshot")
def api_preview_snapshot():
    """Return the single latest preview JPEG (zero-queue pull mode for low latency)."""
    running = _detection_thread is not None and _detection_thread.is_alive()
    if not running:
        return jsonify({"ok": False, "message": "检测未运行"}), 409

    since = request.args.get("after", type=int)
    with _preview_condition:
        if since is not None and _preview_version == since:
            _preview_condition.wait_for(
                lambda: _preview_version != since
                or not (_detection_thread and _detection_thread.is_alive()),
                timeout=1.0,
            )
        elif _preview_jpeg is None:
            _preview_condition.wait_for(
                lambda: _preview_jpeg is not None
                or not (_detection_thread and _detection_thread.is_alive()),
                timeout=1.5,
            )
        image = _preview_jpeg
        version = _preview_version

    if not image:
        return ("", 204)
    return Response(
        image,
        mimetype="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "X-Frame-Version": str(version),
        },
    )


@app.route("/api/cameras")
def api_cameras():
    cfg = _load_yaml_config()
    camera_cfg = cfg.get("camera", {})
    return jsonify({
        "selected_device_id": camera_cfg.get("device_id", 0),
        "scan_max_devices": _camera_scan_max_devices,
    })


@app.route("/api/events")
def api_events():
    try:
        limit = int(request.args.get("limit", 50))
    except ValueError:
        return jsonify({"ok": False, "message": "limit 必须是整数"}), 400
    status = request.args.get("status") or None
    if status not in (None, "pending", "sent", "failed"):
        return jsonify({"ok": False, "message": "通知状态不合法"}), 400
    events = _event_repository.list_events(limit=limit, status=status)
    for event in events:
        event["handled"] = bool(event["handled"])
        event["has_snapshot"] = bool(event.pop("snapshot_path", None))
        event.pop("notification_error", None)
    return jsonify(events)


@app.route("/api/events/<int:event_id>/handled", methods=["POST"])
def api_event_handled(event_id):
    data = request.get_json(silent=True) or {}
    handled = bool(data.get("handled", True))
    if not _event_repository.set_handled(event_id, handled):
        return jsonify({"ok": False, "message": "告警事件不存在"}), 404
    return jsonify({"ok": True, "handled": handled})


@app.route("/api/events/<int:event_id>", methods=["DELETE"])
def api_delete_event(event_id):
    deleted = _event_repository.delete_event(event_id)
    if deleted is None:
        return jsonify({"ok": False, "message": "告警事件不存在"}), 404
    snapshot_path = deleted["snapshot_path"]
    if snapshot_path and request.args.get("delete_snapshot") == "1":
        _safe_delete_snapshot(snapshot_path)
    return jsonify({"ok": True})


@app.route("/api/events/<int:event_id>/snapshot")
def api_event_snapshot(event_id):
    event = _event_repository.get_event(event_id)
    if not event or not event.get("snapshot_path"):
        return jsonify({"ok": False, "message": "截图不存在"}), 404
    path = os.path.abspath(event["snapshot_path"])
    if not _is_allowed_snapshot_path(path):
        return jsonify({"ok": False, "message": "截图路径不合法"}), 400
    if not os.path.isfile(path):
        return jsonify({"ok": False, "message": "截图文件不存在"}), 404
    return send_file(path, mimetype="image/jpeg", conditional=True)


def _safe_delete_snapshot(snapshot_path):
    path = os.path.abspath(snapshot_path)
    try:
        if _is_allowed_snapshot_path(path) and os.path.isfile(path):
            os.remove(path)
    except (ValueError, OSError):
        logging.getLogger(__name__).warning("删除告警截图失败")


def _is_allowed_snapshot_path(path):
    """Accept canonical, legacy Web, and configured snapshot directories."""
    roots = [
        os.path.abspath(os.path.join(PROJECT_ROOT, "snapshots")),
        os.path.abspath(os.path.join(PROJECT_ROOT, "src", "web", "snapshots")),
    ]
    try:
        cfg = Config(_CONFIG_PATH)
        configured = cfg.resolve_path(cfg.snapshot.get("save_to", "./snapshots/"))
        roots.append(os.path.abspath(configured))
    except Exception:
        pass
    for root in roots:
        try:
            if os.path.commonpath([os.path.abspath(path), root]) == root:
                return True
        except ValueError:
            continue
    return False


@app.route("/api/cameras/scan", methods=["POST"])
def api_scan_cameras():
    if _detection_thread and _detection_thread.is_alive():
        return jsonify({
            "ok": False,
            "message": "请先停止检测，再扫描摄像头",
        }), 409

    data = request.get_json(silent=True) or {}
    try:
        max_devices = int(data.get("max_devices", _camera_scan_max_devices))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "message": "扫描数量必须是整数"}), 400
    if not 1 <= max_devices <= 10:
        return jsonify({"ok": False, "message": "扫描数量必须在 1-10 之间"}), 400

    if not _camera_operation_lock.acquire(blocking=False):
        return jsonify({"ok": False, "message": "摄像头操作正在进行中"}), 409

    devices = []
    try:
        for device_id in range(max_devices):
            cap = cv2.VideoCapture(device_id)
            try:
                if not cap.isOpened():
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                height, width = frame.shape[:2]
                devices.append({
                    "device_id": device_id,
                    "width": int(width),
                    "height": int(height),
                    "label": f"摄像头 {device_id} ({width}×{height})",
                })
            finally:
                cap.release()
    finally:
        _camera_operation_lock.release()

    return jsonify({"ok": True, "devices": devices})


@app.route("/api/cameras/select", methods=["POST"])
def api_select_camera():
    if _detection_thread and _detection_thread.is_alive():
        return jsonify({
            "ok": False,
            "message": "请先停止检测，再切换摄像头",
        }), 409

    data = request.get_json(silent=True) or {}
    raw_device_id = data.get("device_id")
    if isinstance(raw_device_id, str) and raw_device_id.strip().lower().startswith(
        ("http://", "https://", "rtsp://")
    ):
        device_id = raw_device_id.strip()
    else:
        try:
            device_id = int(raw_device_id)
        except (TypeError, ValueError):
            return jsonify({
                "ok": False,
                "message": "摄像头编号必须是 0-9 整数，或有效的 http/rtsp 视频流地址",
            }), 400
        if not 0 <= device_id <= 9:
            return jsonify({"ok": False, "message": "摄像头编号必须在 0-9 之间"}), 400

    cfg = _load_yaml_config()
    camera_cfg = cfg.setdefault("camera", {})
    camera_cfg["device_id"] = device_id
    _save_yaml_config(cfg)
    return jsonify({
        "ok": True,
        "message": f"已选择摄像头 {device_id}，下次启动检测时生效",
        "device_id": device_id,
    })


@app.route("/api/detect/start", methods=["POST"])
def api_start():
    global _detection_thread, _detection_error, _startup_phase

    if _detection_thread and _detection_thread.is_alive():
        return jsonify({"ok": False, "message": "检测已在运行中"}), 409
    if _camera_operation_lock.locked():
        return jsonify({
            "ok": False,
            "message": "摄像头扫描正在进行，请稍后再启动检测",
        }), 409

    _stop_event.clear()
    _startup_event.clear()
    _detection_error = None
    _startup_phase = "正在准备启动"

    config_path = os.environ.get(
        "STRANGER_DETECTION_CONFIG",
        os.path.join(PROJECT_ROOT, "config.yaml"),
    )
    config = Config(config_path)

    _detection_thread = threading.Thread(
        target=_detection_loop, args=(config,), daemon=True
    )
    _detection_thread.start()

    sample_count = sum(
        1 for name in os.listdir(_known_faces_dir)
        if os.path.splitext(name)[1].lower() in _allowed_extensions
    ) if os.path.isdir(_known_faces_dir) else 0
    configured_timeout = int(config.web.get("startup_timeout_seconds", 30))
    startup_timeout = max(5, min(600, max(configured_timeout, 10 + sample_count * 3)))
    if not _startup_event.wait(timeout=startup_timeout):
        _stop_event.set()
        return jsonify({
            "ok": False,
            "message": f"检测初始化超过 {startup_timeout} 秒（{_startup_phase}），请稍后重试或减少熟人样本",
        }), 503
    if _detection_error or not _detection_thread.is_alive():
        return jsonify({
            "ok": False,
            "message": f"检测启动失败: {_detection_error or '线程已退出'}",
        }), 503
    return jsonify({"ok": True, "message": "检测已启动"})


@app.route("/api/detect/stop", methods=["POST"])
def api_stop():
    global _detection_thread

    if not _detection_thread or not _detection_thread.is_alive():
        return jsonify({"ok": False, "message": "检测未在运行"}), 409

    _stop_event.set()
    _detection_thread.join(timeout=10)
    if _detection_thread.is_alive():
        return jsonify({"ok": False, "message": "停止超时，检测线程仍在运行"}), 503
    return jsonify({"ok": True, "message": "检测已停止"})


@app.route("/api/faces")
def api_faces():
    entries = []
    if os.path.isdir(_known_faces_dir):
        for fname in os.listdir(_known_faces_dir):
            path = os.path.join(_known_faces_dir, fname)
            extension = os.path.splitext(fname)[1].lower()
            if (
                os.path.isfile(path)
                and extension in SUPPORTED_IMAGE_EXTENSIONS
            ):
                entries.append({
                    "name": fname,
                    "person_name": person_name_from_filename(fname),
                    "size": os.path.getsize(path),
                })
    return jsonify(entries)


@app.route("/api/faces/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "未选择文件"}), 400

    file = request.files["file"]
    original_filename = secure_filename(file.filename or "")
    filename = original_filename
    if not filename:
        return jsonify({"ok": False, "message": "文件名为空"}), 400

    extension = os.path.splitext(filename)[1].lower()
    if extension not in _allowed_extensions:
        return jsonify({"ok": False, "message": "仅支持 jpg、jpeg、png、bmp 图片"}), 400

    image_data = file.read()
    image = cv2.imdecode(np.frombuffer(image_data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"ok": False, "message": "文件不是有效图片"}), 400

    person_name, error = _normalize_person_name(
        request.form.get("person_name") or os.path.splitext(original_filename)[0]
    )
    if error:
        return jsonify({"ok": False, "message": error}), 400
    filename = f"{person_name.replace(' ', '_')}__{uuid.uuid4().hex[:10]}{extension}"
    validation = FaceImageValidator(Config(_CONFIG_PATH), _known_faces_dir).validate(image)
    if not validation.ok:
        logging.getLogger(__name__).warning(
            "熟人照片上传被拒绝 (%s): %s", original_filename, validation.message
        )
        return jsonify({"ok": False, "message": validation.message}), 400

    os.makedirs(_known_faces_dir, exist_ok=True)
    save_path = os.path.join(_known_faces_dir, filename)
    with open(save_path, "wb") as output:
        output.write(image_data)
    _reload_event.set()  # 通知检测线程重新加载熟人库
    return jsonify({"ok": True, "message": f"{filename} 已上传"})


def _normalize_person_name(value):
    name = unicodedata.normalize("NFKC", str(value or "")).strip()
    if not name:
        return None, "请填写熟人姓名"
    if len(name) > 40:
        return None, "熟人姓名不能超过 40 个字符"
    if any(not (char.isalnum() or char in " _-") for char in name):
        return None, "熟人姓名只能包含中文、字母、数字、空格、下划线或短横线"
    return name, None


@app.route("/api/faces/<filename>", methods=["DELETE"])
def api_delete_face(filename):
    safe_name = os.path.basename(filename)
    if not safe_name or safe_name != filename or os.path.splitext(safe_name)[1].lower() not in _allowed_extensions:
        return jsonify({"ok": False, "message": "文件名不合法"}), 400
    path = os.path.join(_known_faces_dir, safe_name)
    if not os.path.isfile(path):
        return jsonify({"ok": False, "message": "文件不存在"}), 404
    os.remove(path)
    _reload_event.set()  # 通知检测线程重新加载熟人库
    return jsonify({"ok": True, "message": f"{filename} 已删除"})


@app.route("/api/faces/open-folder", methods=["POST"])
def api_open_faces_folder():
    if request.remote_addr not in ("127.0.0.1", "::1"):
        return jsonify({"ok": False, "message": "仅允许在运行程序的本机打开目录"}), 403
    os.makedirs(_known_faces_dir, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(_known_faces_dir)
        else:
            import subprocess
            command = ["open", _known_faces_dir] if sys.platform == "darwin" else ["xdg-open", _known_faces_dir]
            subprocess.Popen(command)
    except OSError:
        logging.getLogger(__name__).exception("打开熟人目录失败")
        return jsonify({"ok": False, "message": "无法打开熟人目录"}), 500
    return jsonify({"ok": True, "message": "已打开熟人目录"})


@app.route("/api/logs/stream")
def api_log_stream():
    def generate():
        yield "retry: 3000\n\n"
        while True:
            try:
                msg = _log_queue.get(timeout=1)
                yield f"data: {json.dumps({'msg': msg})}\n\n"
            except queue.Empty:
                yield f"data: {json.dumps({})}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


_CONFIG_PATH = os.environ.get(
    "STRANGER_DETECTION_CONFIG",
    os.path.join(PROJECT_ROOT, "config.yaml"),
)


def _load_yaml_config():
    if not os.path.isfile(_CONFIG_PATH):
        return {}
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_yaml_config(data):
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)


@app.route("/api/config")
def api_get_config():
    cfg = _load_yaml_config()
    alert_cfg = cfg.get("alert", {})
    env_password = os.environ.get("STRANGER_DETECTION_SMTP_PASSWORD")
    receiver_value = alert_cfg.get(
        "receiver_emails",
        alert_cfg.get("receiver_email", ""),
    )
    if isinstance(receiver_value, list):
        receiver_value = ", ".join(str(item) for item in receiver_value)

    return jsonify({
        "enabled": alert_cfg.get("enabled", True),
        "cooldown_seconds": alert_cfg.get("cooldown_seconds", 180),
        "smtp_server": alert_cfg.get("smtp_server", ""),
        "smtp_port": alert_cfg.get("smtp_port", 587),
        "sender_email": alert_cfg.get("sender_email", ""),
        "receiver_email": receiver_value,
        "has_env_password": bool(env_password),
    })


@app.route("/api/config", methods=["POST"])
def api_update_config():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"ok": False, "message": "请求数据为空"}), 400

    try:
        smtp_port = int(data.get("smtp_port", 587))
        cooldown = int(data.get("cooldown_seconds", 180))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "message": "端口和冷却时间必须是整数"}), 400
    if not 1 <= smtp_port <= 65535:
        return jsonify({"ok": False, "message": "SMTP 端口必须在 1-65535 之间"}), 400
    if cooldown < 0:
        return jsonify({"ok": False, "message": "冷却时间不能小于 0"}), 400

    cfg = _load_yaml_config()

    alert_cfg = cfg.setdefault("alert", {})
    if "enabled" in data:
        alert_cfg["enabled"] = bool(data["enabled"])
    if "cooldown_seconds" in data:
        alert_cfg["cooldown_seconds"] = cooldown
    if "smtp_server" in data:
        alert_cfg["smtp_server"] = str(data["smtp_server"])
    if "smtp_port" in data:
        alert_cfg["smtp_port"] = smtp_port
    if "sender_email" in data:
        alert_cfg["sender_email"] = str(data["sender_email"])
    # Never accept or persist SMTP secrets through the Web API.
    alert_cfg.pop("sender_password", None)
    if "receiver_email" in data:
        receiver_text = str(data["receiver_email"])
        receivers = Alerter._normalize_receivers(receiver_text)
        raw_receivers = [
            item.strip()
            for item in re.split(r"[,;\n]", receiver_text)
            if item.strip()
        ]
        if any(not Alerter._normalize_receivers(item) for item in raw_receivers):
            return jsonify({
                "ok": False,
                "message": "一个或多个收件邮箱格式不正确",
            }), 400
        alert_cfg["receiver_emails"] = receivers
        alert_cfg.pop("receiver_email", None)

    _save_yaml_config(cfg)
    return jsonify({"ok": True, "message": "配置已保存"})


@app.route("/api/config/test-email", methods=["POST"])
def api_test_email():
    try:
        sent = Alerter(Config(_CONFIG_PATH)).send_test_email()
    except Exception:
        logging.getLogger(__name__).exception("SMTP test failed")
        sent = False
    if not sent:
        return jsonify({
            "ok": False,
            "message": "测试邮件发送失败，请检查 SMTP 参数、收件邮箱和环境变量授权码",
        }), 503
    return jsonify({"ok": True, "message": "测试邮件已发送"})


def initialize_runtime():
    setup_logger(log_dir=os.path.join(PROJECT_ROOT, "logs"))
    logging.getLogger().setLevel(logging.INFO)
    _init_sse_handler()
    cleanup_config = Config(_CONFIG_PATH)
    cleaner = RetentionCleaner(
        _event_repository,
        snapshot_dir=os.path.join(PROJECT_ROOT, "snapshots"),
        log_dir=os.path.join(PROJECT_ROOT, "logs"),
        snapshots_days=cleanup_config.retention.get("snapshots_days", 7),
        logs_days=cleanup_config.retention.get("logs_days", 14),
        events_days=cleanup_config.retention.get("events_days", 30),
    )
    retention_worker = RetentionWorker(
        cleaner,
        interval_hours=cleanup_config.retention.get("cleanup_interval_hours", 12),
    )
    retention_worker.start()
    return retention_worker


def stop_runtime(retention_worker):
    if _detection_thread and _detection_thread.is_alive():
        _stop_event.set()
        _detection_thread.join(timeout=10)
    retention_worker.close()


def main():
    """Flask 开发服务器入口；生产环境请使用项目根目录 run_web.py。"""
    retention_worker = initialize_runtime()
    host = os.environ.get("STRANGER_DETECTION_WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("STRANGER_DETECTION_WEB_PORT", "5050"))
    try:
        app.run(host=host, port=port, debug=False, threaded=True)
    finally:
        stop_runtime(retention_worker)


if __name__ == "__main__":
    main()
