from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

from .models import VideoSource, new_id


VIDEO_FILTERS = "Videos (*.mp4 *.mov *.avi *.mkv *.m4v);;All files (*)"


def inspect_video(path: str | Path) -> VideoSource:
    source = Path(path).expanduser().resolve()
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise ValueError(f"Video has invalid metadata: {source}")
        return VideoSource(
            new_id("video"),
            str(source),
            fps,
            frame_count,
            width,
            height,
            variable_frame_rate_warning=_has_vfr_warning(source),
        )
    finally:
        capture.release()


def _rate(value: str) -> float:
    try:
        numerator, denominator = value.split("/", 1)
        return float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _has_vfr_warning(path: Path) -> bool:
    """Use ffprobe when available; otherwise leave precision judgment to OpenCV."""
    executable = shutil.which("ffprobe")
    if not executable:
        return False
    try:
        completed = subprocess.run(
            [
                executable,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate,r_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        stream = json.loads(completed.stdout).get("streams", [{}])[0]
        average = _rate(str(stream.get("avg_frame_rate", "0/1")))
        nominal = _rate(str(stream.get("r_frame_rate", "0/1")))
        return average > 0 and nominal > 0 and abs(average - nominal) / nominal > 0.005
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        IndexError,
        json.JSONDecodeError,
    ):
        return False


class OpenCVVideoReader:
    """Small random-access frame cache shared by display and export semantics."""

    def __init__(self, cache_size: int = 12) -> None:
        self.cache_size = cache_size
        self._capture: cv2.VideoCapture | None = None
        self._path: str | None = None
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._next_frame_index = 0

    def open(self, path: str | Path) -> None:
        path_text = str(Path(path).expanduser().resolve())
        if path_text == self._path and self._capture is not None:
            return
        self.close()
        capture = cv2.VideoCapture(path_text)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Could not open video: {path_text}")
        self._capture = capture
        self._path = path_text
        self._next_frame_index = 0

    def read(self, frame_index: int) -> np.ndarray:
        if self._capture is None:
            raise RuntimeError("No video is open.")
        frame_index = max(0, int(frame_index))
        if frame_index in self._cache:
            frame = self._cache.pop(frame_index)
            self._cache[frame_index] = frame
            return frame.copy()
        # Nearby forward navigation is decoded sequentially. Random cap.set()
        # seeks are extremely expensive on compressed high-FPS video and were
        # the main source of the old buffered feeling.
        sequential = (
            self._next_frame_index <= frame_index
            and frame_index - self._next_frame_index <= 32
        )
        if not sequential:
            # Decode a short lead-in so reverse nudges immediately around a
            # newly selected frame are cached instead of causing another seek.
            seek_start = max(0, frame_index - min(8, self.cache_size - 1))
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, seek_start)
            self._next_frame_index = seek_start
        frame = None
        while self._next_frame_index <= frame_index:
            decoded_index = self._next_frame_index
            ok, decoded = self._capture.read()
            if not ok or decoded is None:
                raise IndexError(f"Could not decode frame {frame_index}.")
            self._next_frame_index += 1
            self._cache[decoded_index] = decoded
            self._cache.move_to_end(decoded_index)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            if decoded_index == frame_index:
                frame = decoded
        if frame is None:
            raise IndexError(f"Could not decode frame {frame_index}.")
        return frame.copy()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._path = None
        self._next_frame_index = 0
        self._cache.clear()

    def __del__(self) -> None:
        self.close()
