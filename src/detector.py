import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import face_recognition
except ImportError:
    face_recognition = None

from face_backend import get_opencv_backend, resolve_backend

logger = logging.getLogger(__name__)

FaceLocation = Tuple[int, int, int, int]
FaceEncoding = np.ndarray


class FaceDetector:
    def __init__(
        self,
        model: str = "hog",
        upsample: int = 1,
        backend: str = "auto",
        models_dir: Optional[str] = None,
        score_threshold: float = 0.75,
    ):
        self._model = model
        self._upsample = upsample
        self._backend = resolve_backend(backend)
        self._opencv_backend = (
            get_opencv_backend(
                models_dir=models_dir, score_threshold=score_threshold
            )
            if self._backend == "opencv"
            else None
        )
        logger.info(
            "人脸检测器已初始化 (backend=%s, model=%s, upsample=%d)",
            self._backend, model, upsample,
        )

    @property
    def backend(self) -> str:
        return self._backend

    def detect(self, frame: np.ndarray) -> List[FaceLocation]:
        if self._opencv_backend is not None:
            return self._opencv_backend.detect(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(
            rgb,
            number_of_times_to_upsample=self._upsample,
            model=self._model,
        )
        return locations

    def encode(
        self, frame: np.ndarray, face_locations: List[FaceLocation]
    ) -> List[FaceEncoding]:
        if not face_locations:
            return []
        if self._opencv_backend is not None:
            return self._opencv_backend.encode(frame, face_locations)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(
            rgb,
            known_face_locations=face_locations,
        )
        return encodings
