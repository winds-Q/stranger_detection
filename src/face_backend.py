import logging
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import face_recognition
except ImportError:
    face_recognition = None

logger = logging.getLogger(__name__)

FaceLocation = Tuple[int, int, int, int]

YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
DEFAULT_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)

_backend_lock = threading.Lock()
_cached_backends: Dict[Tuple[str, float], "OpenCVFaceBackend"] = {}


def resolve_backend(requested: Optional[str] = "auto") -> str:
    """Resolve face backend ('face_recognition' or 'opencv')."""
    name = (requested or "auto").strip().lower()
    if name in ("opencv", "yunet", "sface", "opencv_sface"):
        return "opencv"
    if name in ("face_recognition", "dlib"):
        if face_recognition is None:
            raise RuntimeError(
                "配置指定了 face_recognition 后端，但当前环境未安装 face_recognition/dlib；"
                "请安装依赖或将 recognition.backend 设为 'opencv'"
            )
        return "face_recognition"
    if name == "auto":
        return "face_recognition" if face_recognition is not None else "opencv"
    raise ValueError(f"不支持的人脸识别后端: {requested}")


def compute_face_distances(
    known_encodings: Sequence[np.ndarray],
    candidate_encoding: np.ndarray,
    backend: str = "face_recognition",
) -> np.ndarray:
    """Compute distances where smaller means more similar."""
    if not known_encodings:
        return np.empty((0,), dtype=np.float64)

    resolved = resolve_backend(backend)
    if resolved == "face_recognition":
        if face_recognition is not None:
            return face_recognition.face_distance(known_encodings, candidate_encoding)
        known_matrix = np.asarray(known_encodings, dtype=np.float64)
        candidate = np.asarray(candidate_encoding, dtype=np.float64)
        return np.linalg.norm(known_matrix - candidate, axis=1)

    # OpenCV SFace: cosine distance in [0, 2], where 0 = identical,
    # and official SFace cosine similarity >= 0.363 corresponds to distance <= 0.637.
    known_matrix = np.asarray(known_encodings, dtype=np.float64)
    candidate = np.asarray(candidate_encoding, dtype=np.float64).reshape(-1)
    cand_norm = float(np.linalg.norm(candidate))
    if cand_norm > 0.0:
        candidate = candidate / cand_norm

    known_norms = np.linalg.norm(known_matrix, axis=1, keepdims=True)
    safe_norms = np.where(known_norms > 0.0, known_norms, 1.0)
    normalized_known = known_matrix / safe_norms

    # Treat zero vectors as maximally distant unless both are zero.
    zero_known = (known_norms.reshape(-1) == 0.0)
    similarities = normalized_known @ candidate
    distances = np.clip(1.0 - similarities, 0.0, 2.0)
    if cand_norm == 0.0:
        distances = np.where(zero_known, 0.0, 1.0)
    else:
        distances = np.where(zero_known, 1.0, distances)
    return distances


def read_image_bgr(filepath: str) -> Optional[np.ndarray]:
    """Read image file safely even when the path contains non-ASCII characters."""
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _bbox_iou(a: FaceLocation, b: FaceLocation) -> float:
    top = max(a[0], b[0])
    right = min(a[1], b[1])
    bottom = min(a[2], b[2])
    left = max(a[3], b[3])
    if right <= left or bottom <= top:
        return 0.0
    inter = (right - left) * (bottom - top)
    area_a = max(0, a[1] - a[3]) * max(0, a[2] - a[0])
    area_b = max(0, b[1] - b[3]) * max(0, b[2] - b[0])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class OpenCVFaceBackend:
    """Lightweight face detection & 128-d recognition using OpenCV YuNet + SFace."""

    def __init__(
        self,
        models_dir: Optional[str] = None,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ):
        self._models_dir = os.path.abspath(models_dir or DEFAULT_MODELS_DIR)
        det_path = os.path.join(self._models_dir, YUNET_MODEL_FILENAME)
        rec_path = os.path.join(self._models_dir, SFACE_MODEL_FILENAME)

        missing = [p for p in (det_path, rec_path) if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(
                "缺少 OpenCV 人脸模型文件: "
                + ", ".join(missing)
                + "。请先下载 YuNet 与 SFace ONNX 模型到 models/ 目录。"
            )

        self._detector = cv2.FaceDetectorYN.create(
            det_path,
            "",
            (320, 320),
            float(score_threshold),
            float(nms_threshold),
            int(top_k),
        )
        self._recognizer = cv2.FaceRecognizerSF.create(rec_path, "")
        self._lock = threading.Lock()
        self._last_shape: Optional[Tuple[int, int]] = None
        self._last_rows: Dict[FaceLocation, np.ndarray] = {}
        logger.info(
            "OpenCV 人脸后端已初始化 (YuNet+SFace, models_dir=%s, score_threshold=%.2f)",
            self._models_dir,
            score_threshold,
        )

    def _detect_raw_locked(
        self, bgr_frame: np.ndarray
    ) -> List[Tuple[FaceLocation, np.ndarray]]:
        height, width = bgr_frame.shape[:2]
        if height <= 0 or width <= 0:
            return []
        self._detector.setInputSize((int(width), int(height)))
        _, faces = self._detector.detect(bgr_frame)
        if faces is None or len(faces) == 0:
            return []

        results: List[Tuple[FaceLocation, np.ndarray]] = []
        for row in faces:
            x, y, w, h = row[:4]
            left = max(0, min(width - 1, int(round(float(x)))))
            top = max(0, min(height - 1, int(round(float(y)))))
            right = max(left + 1, min(width, int(round(float(x + w)))))
            bottom = max(top + 1, min(height, int(round(float(y + h)))))
            loc: FaceLocation = (top, right, bottom, left)
            results.append((loc, row.copy()))
        return results

    def detect(self, bgr_frame: np.ndarray) -> List[FaceLocation]:
        with self._lock:
            raw = self._detect_raw_locked(bgr_frame)
            self._last_shape = bgr_frame.shape[:2]
            self._last_rows = {loc: row for loc, row in raw}
            return [loc for loc, _ in raw]

    def _feature_from_aligned_locked(self, aligned: np.ndarray) -> np.ndarray:
        feat = self._recognizer.feature(aligned).reshape(-1).astype(np.float64)
        norm = float(np.linalg.norm(feat))
        if norm > 0.0:
            feat = feat / norm
        return feat

    def encode(
        self, bgr_frame: np.ndarray, face_locations: Sequence[FaceLocation]
    ) -> List[np.ndarray]:
        if not face_locations:
            return []

        height, width = bgr_frame.shape[:2]
        with self._lock:
            rows_map = (
                self._last_rows
                if self._last_shape == (height, width)
                else {}
            )
            missing_any = any(loc not in rows_map for loc in face_locations)
            fresh_raw: Optional[List[Tuple[FaceLocation, np.ndarray]]] = None
            if missing_any:
                fresh_raw = self._detect_raw_locked(bgr_frame)
                rows_map = {loc: row for loc, row in fresh_raw}

            encodings: List[np.ndarray] = []
            for loc in face_locations:
                row = rows_map.get(loc)
                if row is None and fresh_raw:
                    best_iou = 0.0
                    for det_loc, det_row in fresh_raw:
                        iou = _bbox_iou(loc, det_loc)
                        if iou > best_iou:
                            best_iou = iou
                            row = det_row if iou >= 0.3 else row

                if row is not None:
                    aligned = self._recognizer.alignCrop(bgr_frame, row)
                else:
                    top, right, bottom, left = loc
                    crop = bgr_frame[
                        max(0, top):min(height, bottom),
                        max(0, left):min(width, right),
                    ]
                    if crop.size == 0:
                        continue
                    aligned = cv2.resize(crop, (112, 112))
                encodings.append(self._feature_from_aligned_locked(aligned))
            return encodings

    def load_and_encode_image(self, filepath: str) -> List[np.ndarray]:
        image = read_image_bgr(filepath)
        if image is None:
            raise OSError(f"无法读取图片: {filepath}")
        locations = self.detect(image)
        if not locations:
            return []
        return self.encode(image, locations)


def get_opencv_backend(
    models_dir: Optional[str] = None, score_threshold: float = 0.75
) -> OpenCVFaceBackend:
    resolved_dir = os.path.abspath(models_dir or DEFAULT_MODELS_DIR)
    key = (resolved_dir, round(float(score_threshold), 3))
    with _backend_lock:
        backend = _cached_backends.get(key)
        if backend is None:
            backend = OpenCVFaceBackend(
                models_dir=resolved_dir,
                score_threshold=score_threshold,
            )
            _cached_backends[key] = backend
        return backend
