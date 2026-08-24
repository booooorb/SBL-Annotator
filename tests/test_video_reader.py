from __future__ import annotations

import cv2
import numpy as np

from sbl_annotator.video import OpenCVVideoReader


def test_random_exact_seek_prefetches_reverse_nudge_window(tmp_path) -> None:
    path = tmp_path / "frames.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 240, (64, 48))
    assert writer.isOpened()
    for index in range(100):
        writer.write(np.full((48, 64, 3), index, dtype=np.uint8))
    writer.release()

    reader = OpenCVVideoReader(cache_size=12)
    reader.open(path)
    reader.read(80)
    assert set(range(72, 81)).issubset(reader._cache)
    next_index_before = reader._next_frame_index
    reader.read(79)
    assert reader._next_frame_index == next_index_before
    reader.close()
