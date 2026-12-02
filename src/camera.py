import base64
import logging
import threading
import time
import urllib.request
from typing import Optional, Tuple, Union
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def normalize_device_id(device_id: Union[int, str]) -> Union[int, str]:
    if isinstance(device_id, int):
        return device_id
    text = str(device_id).strip()
    if text.isdigit():
        return int(text)
    return text


def _is_http_mjpeg_url(device_id: Union[int, str]) -> bool:
    if not isinstance(device_id, str):
        return False
    lower = device_id.lower()
    return lower.startswith(("http://", "https://")) and (
        "mjpeg" in lower or lower.endswith("/video")
    )


def _build_http_request(url: str) -> urllib.request.Request:
    parsed = urlsplit(url)
    auth_header = None
    clean_url = url
    if parsed.username is not None:
        user = parsed.username or ""
        pwd = parsed.password or ""
        token = base64.b64encode(f"{user}:{pwd}".encode("utf-8")).decode("ascii")
        auth_header = f"Basic {token}"
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parsed.port}" if parsed.port else host
        clean_url = urlunsplit(
            (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
        )
    req = urllib.request.Request(clean_url)
    if auth_header:
        req.add_header("Authorization", auth_header)
    return req


class _HttpMjpegStream:
    """Lightweight HTTP MJPEG reader that avoids FFmpeg probe hangs and keeps raw JPEG."""

    def __init__(self, url: str, timeout: float = 5.0):
        self._url = url
        self._timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._resp = None
        self._buf = bytearray()
        self._width = 0
        self._height = 0
        self._opened = False
        self._open()

    def _open(self) -> None:
        try:
            req = _build_http_request(self._url)
            self._resp = self._opener.open(req, timeout=self._timeout)
            self._opened = True
        except Exception as exc:
            logger.debug("打开 HTTP MJPEG 流失败: %s", exc)
            self.release()

    def isOpened(self) -> bool:
        return self._opened and self._resp is not None

    def read_jpeg(self) -> Optional[bytes]:
        if not self.isOpened():
            return None
        try:
            read_fn = getattr(self._resp, "read1", self._resp.read)
            while True:
                # If multiple complete JPEGs are already buffered, jump straight to the newest one.
                latest_jpg = None
                while True:
                    start = self._buf.find(b"\xff\xd8")
                    if start == -1:
                        if len(self._buf) > 2:
                            del self._buf[:-2]
                        break
                    if start > 0:
                        del self._buf[:start]
                    end = self._buf.find(b"\xff\xd9", 2)
                    if end == -1:
                        break
                    latest_jpg = bytes(self._buf[: end + 2])
                    del self._buf[: end + 2]
                if latest_jpg is not None:
                    return latest_jpg

                chunk = read_fn(16384)
                if not chunk:
                    self.release()
                    return None
                self._buf.extend(chunk)
                if len(self._buf) > 4 * 1024 * 1024:
                    self._buf.clear()
        except Exception:
            self.release()
            return None

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        jpg = self.read_jpeg()
        if not jpg:
            return False, None
        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return False, None
        self._height, self._width = frame.shape[:2]
        return True, frame

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        return 0.0

    def release(self) -> None:
        self._opened = False
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None
        self._buf.clear()


class Camera:
    def __init__(
        self,
        device_id: Union[int, str] = 0,
        width: int = 640,
        height: int = 480,
        read_failure_threshold: int = 10,
        reconnect_interval_seconds: float = 5,
        capture_factory=cv2.VideoCapture,
        clock=time.monotonic,
        async_stream_reader: Optional[bool] = None,
    ):
        self._device_id: Union[int, str] = normalize_device_id(device_id)
        self._width = width
        self._height = height
        self._read_failure_threshold = max(1, int(read_failure_threshold))
        self._reconnect_interval_seconds = max(
            0.1, float(reconnect_interval_seconds)
        )
        self._is_http_mjpeg = (
            capture_factory is cv2.VideoCapture
            and _is_http_mjpeg_url(self._device_id)
        )
        self._capture_factory = (
            _HttpMjpegStream if self._is_http_mjpeg else capture_factory
        )
        self._clock = clock
        self._cap = None
        self._consecutive_failures = 0
        self._next_reconnect_time = 0.0
        self._closed = False
        # For real network streams (MJPEG/RTSP), continuously drain frames in a
        # background thread so internal buffers never accumulate lag.
        self._use_async_reader = (
            isinstance(self._device_id, str)
            and capture_factory is cv2.VideoCapture
            if async_stream_reader is None
            else bool(async_stream_reader)
        )
        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_seq: int = 0
        self._last_delivered_seq: int = 0
        self._last_jpeg_seq: int = 0
        self._reader_thread: Optional[threading.Thread] = None

        self._open(raise_on_failure=True)
        if self._use_async_reader:
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                name="camera-stream-reader",
                daemon=True,
            )
            self._reader_thread.start()

    def _open(self, raise_on_failure: bool) -> bool:
        cap = self._capture_factory(self._device_id)
        if not cap.isOpened():
            cap.release()
            self._cap = None
            if raise_on_failure:
                raise RuntimeError(f"无法打开摄像头 (device_id={self._device_id})")
            logger.warning("摄像头重连失败，稍后重试 (device_id=%s)", self._device_id)
            self._next_reconnect_time = (
                self._clock() + self._reconnect_interval_seconds
            )
            return False

        self._cap = cap
        if isinstance(self._device_id, str):
            # Reduce network stream latency (MJPEG / RTSP) so frames stay fresh.
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)

        actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (
            not isinstance(self._device_id, str)
            and (actual_width != self._width or actual_height != self._height)
        ):
            logger.warning(
                "摄像头分辨率设置为 %dx%d，实际分辨率为 %dx%d",
                self._width, self._height, actual_width, actual_height
            )

        self._consecutive_failures = 0
        logger.info(
            "摄像头已打开 (device_id=%s, %dx%d)",
            self._device_id, actual_width, actual_height,
        )
        return True

    def _read_once(self) -> Optional[np.ndarray]:
        if self._closed:
            return None
        if self._cap is None:
            if self._clock() < self._next_reconnect_time:
                return None
            if not self._open(raise_on_failure=False):
                return None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            self._consecutive_failures += 1
            logger.warning(
                "读取摄像头帧失败 (%d/%d)",
                self._consecutive_failures,
                self._read_failure_threshold,
            )
            if self._consecutive_failures >= self._read_failure_threshold:
                logger.error("摄像头连续读取失败，准备自动重连")
                self._release_capture()
                self._next_reconnect_time = (
                    self._clock() + self._reconnect_interval_seconds
                )
            return None
        self._consecutive_failures = 0
        return frame

    def _read_jpeg_once(self) -> Optional[bytes]:
        if self._closed:
            return None
        if self._cap is None:
            if self._clock() < self._next_reconnect_time:
                return None
            if not self._open(raise_on_failure=False):
                return None

        jpg = self._cap.read_jpeg()
        if not jpg:
            self._consecutive_failures += 1
            logger.warning(
                "读取摄像头帧失败 (%d/%d)",
                self._consecutive_failures,
                self._read_failure_threshold,
            )
            if self._consecutive_failures >= self._read_failure_threshold:
                logger.error("摄像头连续读取失败，准备自动重连")
                self._release_capture()
                self._next_reconnect_time = (
                    self._clock() + self._reconnect_interval_seconds
                )
            return None
        self._consecutive_failures = 0
        return jpg

    def _reader_loop(self) -> None:
        while not self._closed:
            if self._is_http_mjpeg:
                jpg = self._read_jpeg_once()
                if jpg is None:
                    time.sleep(0.05)
                    continue
                with self._frame_cond:
                    self._latest_jpeg = jpg
                    self._latest_frame = None
                    self._latest_seq += 1
                    self._frame_cond.notify_all()
            else:
                frame = self._read_once()
                if frame is None:
                    time.sleep(0.05)
                    continue
                with self._frame_cond:
                    self._latest_frame = frame
                    self._latest_jpeg = None
                    self._latest_seq += 1
                    self._frame_cond.notify_all()

    def get_frame(self) -> Optional[np.ndarray]:
        if self._closed:
            return None
        if not self._use_async_reader:
            return self._read_once()

        with self._frame_cond:
            if self._latest_seq == self._last_delivered_seq:
                self._frame_cond.wait(timeout=0.2)
            if self._latest_seq == self._last_delivered_seq:
                return None
            self._last_delivered_seq = self._latest_seq
            frame = self._latest_frame
            jpg = self._latest_jpeg

        if frame is not None:
            return frame
        if jpg is not None:
            return cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        return None

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return latest raw MJPEG bytes without CPU decode/encode when available."""
        if not self._is_http_mjpeg or self._closed:
            return None
        with self._frame_cond:
            if self._latest_seq == self._last_jpeg_seq:
                self._frame_cond.wait(timeout=0.2)
            if self._latest_seq == self._last_jpeg_seq or self._latest_jpeg is None:
                return None
            self._last_jpeg_seq = self._latest_seq
            return self._latest_jpeg

    @property
    def supports_raw_jpeg(self) -> bool:
        return self._is_http_mjpeg

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def state(self) -> str:
        if self._closed:
            return "disconnected"
        if self.is_opened():
            return "connected"
        return "reconnecting"

    def _release_capture(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def release(self) -> None:
        was_opened = self.is_opened()
        self._closed = True
        with self._frame_cond:
            self._frame_cond.notify_all()
        if (
            self._reader_thread is not None
            and self._reader_thread.is_alive()
            and self._reader_thread is not threading.current_thread()
        ):
            self._reader_thread.join(timeout=2)
        self._release_capture()
        if was_opened:
            logger.info("摄像头已释放")

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
        return False

    def __del__(self) -> None:
        if hasattr(self, "_closed"):
            self.release()
