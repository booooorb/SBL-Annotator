"""Create the native offscreen QA screenshot used in the implementation review."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sbl_annotator.models import Bout, HardNegative, Project, VideoSource
from sbl_annotator.ui.main_window import MainWindow
from sbl_annotator.ui.theme import APP_STYLESHEET


def demo_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (960, 540))
    for frame_index in range(300):
        frame = np.full((540, 960, 3), (26, 29, 34), dtype=np.uint8)
        for rung in range(9):
            y = 70 + rung * 48
            cv2.line(frame, (350, y), (650, y), (115, 125, 137), 7)
        cv2.line(frame, (335, 45), (335, 500), (78, 87, 97), 12)
        cv2.line(frame, (665, 45), (665, 500), (78, 87, 97), 12)
        x = 470 + int(55 * np.sin(frame_index / 18))
        y = 270 + int(25 * np.cos(frame_index / 13))
        cv2.ellipse(frame, (x, y), (54, 31), -12, 0, 360, (118, 129, 143), -1)
        cv2.circle(frame, (x + 46, y - 8), 20, (128, 139, 152), -1)
        cv2.putText(
            frame,
            f"SOURCE FRAME {frame_index:04d}",
            (24, 510),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (185, 191, 201),
            1,
            cv2.LINE_AA,
        )
        writer.write(frame)
    writer.release()


def main() -> int:
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)
    video_path = Path(tempfile.gettempdir()) / "sbl_annotator_ui_demo.mp4"
    demo_video(video_path)
    source = VideoSource("demo", str(video_path), 60.0, 300, 960, 540)
    source.bouts = [
        Bout("slip1", "demo", "Slip", 68, 101),
        Bout("slip2", "demo", "Slip", 188, 210),
    ]
    source.hard_negatives = [HardNegative("hn1", "demo", "Slip", 232, 264, "manual")]
    window = MainWindow()
    window.project = Project(name="Mouse ladder V3", videos=[source])
    window.current_video_id = "demo"
    window._refresh_all()
    window.resize(1440, 900)
    window.show()
    app.processEvents()
    window.seek(82)
    window.timeline.select_bout("slip1")
    window._refresh_bouts()
    app.processEvents()
    output = ROOT / "docs" / "ui-qa.png"
    if not window.grab().save(str(output), "PNG"):
        raise RuntimeError("Could not save UI screenshot")
    window.dirty = False
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
