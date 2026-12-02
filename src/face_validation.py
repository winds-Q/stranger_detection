import os
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import face_recognition
except ImportError:
    face_recognition = None

from face_backend import get_opencv_backend, read_image_bgr, resolve_backend
from recognizer import SUPPORTED_IMAGE_EXTENSIONS


@dataclass(frozen=True)
class FaceValidationResult:
    ok: bool
    message: str


class FaceImageValidator:
    """Validate a known-face image before it enters the recognition library."""

    def __init__(self, config, known_faces_dir: str):
        rules = config.get("face_upload_validation", {})
        rec_cfg = config.recognition
        self._known_faces_dir = known_faces_dir
        self._backend = resolve_backend(rec_cfg.get("backend", "auto"))
        models_dir = config.resolve_path(rec_cfg.get("models_dir", "./models"))
        self._score_threshold = float(rec_cfg.get("score_threshold", 0.75))
        self._opencv_backend = (
            get_opencv_backend(
                models_dir=models_dir,
                score_threshold=self._score_threshold,
            )
            if self._backend == "opencv"
            else None
        )
        self._min_face_size = int(rules.get("min_face_size", 80))
        self._min_blur_score = float(rules.get("min_blur_score", 40))
        self._min_brightness = float(rules.get("min_brightness", 35))
        self._max_brightness = float(rules.get("max_brightness", 225))
        self._duplicate_image_difference = float(
            rules.get("duplicate_image_difference", 2.0)
        )

    def validate(self, image: np.ndarray, target_filename: str = "") -> FaceValidationResult:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        if brightness < self._min_brightness:
            return FaceValidationResult(False, "照片过暗，请在光线充足处重新拍摄")
        if brightness > self._max_brightness:
            return FaceValidationResult(False, "照片过亮，请避免强光或过度曝光")

        if self._opencv_backend is not None:
            locations = self._opencv_backend.detect(image)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            locations = face_recognition.face_locations(rgb, model="hog")

        if not locations:
            return FaceValidationResult(False, "照片中未检测到人脸")
        if len(locations) != 1:
            return FaceValidationResult(False, "熟人照片必须只包含一张人脸")
        top, right, bottom, left = locations[0]
        if min(right - left, bottom - top) < self._min_face_size:
            return FaceValidationResult(False, "人脸区域过小，请上传距离更近的照片")
        face_gray = gray[max(0, top):min(gray.shape[0], bottom), max(0, left):min(gray.shape[1], right)]
        blur_score = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
        if blur_score < self._min_blur_score:
            return FaceValidationResult(
                False,
                f"人脸清晰度不足（当前 {blur_score:.0f}，最低 {self._min_blur_score:.0f}），请重新对焦拍摄",
            )

        if self._opencv_backend is not None:
            encodings = self._opencv_backend.encode(image, locations)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb, locations)

        if not encodings:
            return FaceValidationResult(False, "无法提取人脸特征，请更换正脸照片")
        duplicate = self._find_duplicate(image, target_filename)
        if duplicate:
            return FaceValidationResult(False, f"该图片与已有样本 {duplicate} 重复")
        return FaceValidationResult(True, "照片质量检查通过")

    def _find_duplicate(self, image: np.ndarray, target_filename: str) -> str | None:
        """Detect the same image, not merely another photo of the same person."""
        if not os.path.isdir(self._known_faces_dir):
            return None
        candidate = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        candidate = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for filename in os.listdir(self._known_faces_dir):
            if filename == target_filename:
                continue
            path = os.path.join(self._known_faces_dir, filename)
            if not os.path.isfile(path) or os.path.splitext(filename)[1].lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            try:
                known_image = read_image_bgr(path)
                if known_image is None:
                    continue
                known_image = cv2.resize(known_image, (64, 64), interpolation=cv2.INTER_AREA)
                known_image = cv2.cvtColor(known_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            except (OSError, ValueError, cv2.error):
                continue
            difference = float(np.mean(np.abs(candidate - known_image)))
            if difference <= self._duplicate_image_difference:
                return filename
        return None
