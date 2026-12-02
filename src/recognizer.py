import logging
import os
import sqlite3
import time
from collections import deque
from contextlib import closing
from typing import List, Optional

import numpy as np

try:
    import face_recognition
except ImportError:
    face_recognition = None

from face_backend import (
    compute_face_distances,
    get_opencv_backend,
    resolve_backend,
)

logger = logging.getLogger(__name__)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def person_name_from_filename(filename: str) -> str:
    """Read the display name from managed ``name__sample-id.jpg`` files."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.split("__", 1)[0] if "__" in stem else stem


class FaceRecognizer:
    def __init__(
        self,
        known_faces_dir: str,
        tolerance: float = 0.5,
        cache_path: str | None = None,
        backend: str = "auto",
        models_dir: str | None = None,
        score_threshold: float = 0.75,
    ):
        self._tolerance = tolerance
        self._backend = resolve_backend(backend)
        self._opencv_backend = (
            get_opencv_backend(
                models_dir=models_dir, score_threshold=score_threshold
            )
            if self._backend == "opencv"
            else None
        )
        self._known_encodings: List[np.ndarray] = []
        self._known_names: List[str] = []
        cache_namespace = "" if self._backend == "face_recognition" else f"{self._backend}::"
        self._cache = (
            FaceEncodingCache(cache_path, namespace=cache_namespace)
            if cache_path
            else None
        )
        cached_count = 0
        calculated_count = 0

        if not os.path.isdir(known_faces_dir):
            logger.warning("熟人照片目录不存在: %s", known_faces_dir)
            return

        for filename in os.listdir(known_faces_dir):
            filepath = os.path.join(known_faces_dir, filename)
            if not os.path.isfile(filepath):
                continue

            extension = os.path.splitext(filename)[1].lower()
            if extension not in SUPPORTED_IMAGE_EXTENSIONS:
                logger.debug("跳过非图片文件: %s", filename)
                continue

            try:
                encoding = self._cache.get(filepath) if self._cache else None
                if encoding is not None:
                    cached_count += 1
                    encodings = [encoding]
                elif self._opencv_backend is not None:
                    encodings = self._opencv_backend.load_and_encode_image(filepath)
                    calculated_count += 1
                else:
                    image = face_recognition.load_image_file(filepath)
                    encodings = face_recognition.face_encodings(image)
                    calculated_count += 1
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("无法读取熟人照片 %s，已跳过: %s", filename, exc)
                continue

            if not encodings:
                logger.warning("未在 %s 中检测到人脸，已跳过", filename)
                continue

            name = person_name_from_filename(filename)
            if len(encodings) > 1:
                logger.warning(
                    "在 %s 中检测到 %d 张人脸，取第一张",
                    filename, len(encodings)
                )

            self._known_encodings.append(encodings[0])
            self._known_names.append(name)
            if self._cache and encoding is None:
                self._cache.put(filepath, encodings[0])
            logger.info("已注册熟人: %s", name)

        logger.info(
            "熟人库加载完成: %d 个样本（backend=%s，缓存 %d，重新计算 %d，tolerance=%.2f）",
            len(self._known_names), self._backend, cached_count, calculated_count, tolerance
        )

    def recognize(self, face_encoding: np.ndarray) -> Optional[str]:
        if not self._known_encodings:
            return None

        distances = compute_face_distances(
            self._known_encodings, face_encoding, backend=self._backend
        )

        min_distance = np.min(distances)
        if min_distance <= self._tolerance:
            matched_index = np.argmin(distances)
            logger.debug(
                "匹配熟人 %s (距离=%.4f)", self._known_names[matched_index], min_distance
            )
            return self._known_names[matched_index]

        # New stranger identities are logged by StrangerTracker; per-frame misses are noisy.
        logger.debug("未匹配熟人 (最短距离=%.4f > tolerance=%.2f)", min_distance, self._tolerance)
        return None

    def is_stranger(self, face_encoding: np.ndarray) -> bool:
        return self.recognize(face_encoding) is None

    @property
    def known_count(self) -> int:
        return len(self._known_names)


class FaceEncodingCache:
    """SQLite cache invalidated automatically by file size and modification time."""

    def __init__(self, database_path: str, namespace: str = ""):
        self._database_path = os.path.abspath(database_path)
        self._namespace = namespace
        os.makedirs(os.path.dirname(self._database_path), exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS face_encodings (
                    path TEXT PRIMARY KEY,
                    mtime_ns INTEGER NOT NULL,
                    file_size INTEGER NOT NULL,
                    encoding BLOB NOT NULL
                )
            """)

    def _connect(self):
        return sqlite3.connect(self._database_path, timeout=5)

    def _key(self, path: str) -> str:
        return f"{self._namespace}{os.path.abspath(path)}"

    def get(self, path: str) -> np.ndarray | None:
        absolute = os.path.abspath(path)
        stat = os.stat(absolute)
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT mtime_ns, file_size, encoding FROM face_encodings WHERE path = ?",
                (self._key(absolute),),
            ).fetchone()
        if not row or row[0] != stat.st_mtime_ns or row[1] != stat.st_size:
            return None
        encoding = np.frombuffer(row[2], dtype=np.float64).copy()
        return encoding if encoding.shape == (128,) else None

    def put(self, path: str, encoding: np.ndarray) -> None:
        absolute = os.path.abspath(path)
        stat = os.stat(absolute)
        payload = np.asarray(encoding, dtype=np.float64).reshape(128).tobytes()
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                INSERT INTO face_encodings(path, mtime_ns, file_size, encoding)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    file_size = excluded.file_size,
                    encoding = excluded.encoding
            """, (self._key(absolute), stat.st_mtime_ns, stat.st_size, payload))


class StrangerTracker:
    """用人脸编码为陌生人分配临时 ID，供报警冷却区分不同人员。"""

    def __init__(
        self,
        tolerance: float = 0.5,
        retention_seconds: int = 3600,
        max_entries: int = 200,
        max_samples: int = 5,
        backend: str = "auto",
    ):
        self._tolerance = tolerance
        self._retention_seconds = retention_seconds
        self._max_entries = max_entries
        self._max_samples = max(1, int(max_samples))
        self._backend = resolve_backend(backend)
        self._entries = {}
        self._next_id = 1

    def identify(self, face_encoding: np.ndarray) -> str:
        now = time.time()
        self._remove_expired(now)

        if self._entries:
            sample_owners = []
            encodings = []
            for stranger_id, entry in self._entries.items():
                for sample in entry["encodings"]:
                    sample_owners.append(stranger_id)
                    encodings.append(sample)
            distances = compute_face_distances(
                encodings, face_encoding, backend=self._backend
            )
            matched_index = int(np.argmin(distances))
            if distances[matched_index] <= self._tolerance:
                stranger_id = sample_owners[matched_index]
                entry = self._entries[stranger_id]
                entry["encodings"].append(face_encoding.copy())
                entry["last_seen"] = now
                return stranger_id

        stranger_id = f"stranger-{self._next_id}"
        self._next_id += 1
        self._entries[stranger_id] = {
            "encodings": deque(
                [face_encoding.copy()], maxlen=self._max_samples
            ),
            "last_seen": now,
        }
        self._trim_oldest()
        logger.info("发现新的陌生人临时身份: %s", stranger_id)
        return stranger_id

    def _remove_expired(self, now: float) -> None:
        expired = [
            stranger_id
            for stranger_id, entry in self._entries.items()
            if now - entry["last_seen"] > self._retention_seconds
        ]
        for stranger_id in expired:
            del self._entries[stranger_id]

    def _trim_oldest(self) -> None:
        while len(self._entries) > self._max_entries:
            oldest_id = min(
                self._entries,
                key=lambda stranger_id: self._entries[stranger_id]["last_seen"],
            )
            del self._entries[oldest_id]

    def sample_count(self, stranger_id: str) -> int:
        entry = self._entries.get(stranger_id)
        return len(entry["encodings"]) if entry else 0
