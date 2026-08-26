from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QContextMenuEvent, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QMenu, QWidget

from ..models import Bout, HardNegative, VideoSource


class TimelineWidget(QWidget):
    seekRequested = Signal(int)
    boutSelected = Signal(str)
    boutChanged = Signal(str, int, int)
    boutEditStarted = Signal()
    deleteRequested = Signal(str)
    scrubStarted = Signal()
    scrubFinished = Signal()
    zoomChanged = Signal(float)
    boundarySnapRequested = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.video: VideoSource | None = None
        self.current_frame = 0
        self.selected_bout_id: str | None = None
        self.class_colors: dict[str, str] = {}
        self.pixels_per_second = 90.0
        self.pending_start: int | None = None
        self.candidates: list[tuple[int, int]] = []
        self._drag: tuple[str, str] | None = None
        self._drag_anchor_frame = 0
        self._drag_original: tuple[int, int] | None = None
        self._scrubbing = False
        self.setMinimumHeight(116)
        self.setMouseTracking(True)

    def set_video(self, video: VideoSource | None) -> None:
        self.video = video
        self.current_frame = 0
        self.pending_start = None
        self.selected_bout_id = None
        self._update_width()
        self.update()

    def set_colors(self, colors: dict[str, str]) -> None:
        self.class_colors = colors
        self.update()

    def set_current_frame(self, frame: int) -> None:
        self.current_frame = frame
        self.update()

    def set_zoom(self, pixels_per_second: float) -> None:
        maximum = 2400.0
        if self.video:
            duration = self.video.frame_count / self.video.fps
            if duration > 0:
                maximum = min(maximum, (16_000_000 - 90) / duration)
        value = max(20.0, min(maximum, float(pixels_per_second)))
        if abs(value - self.pixels_per_second) < 0.01:
            return
        self.pixels_per_second = value
        self._update_width()
        self.update()
        self.zoomChanged.emit(value)

    def precision_zoom_value(self) -> float:
        """Aim for eight screen pixels per exact source frame."""
        if not self.video:
            return 1200.0
        return min(2400.0, max(600.0, self.video.fps * 8.0))

    def set_pending_start(self, frame: int | None) -> None:
        self.pending_start = frame
        self.update()

    def set_candidates(self, values: list[tuple[int, int]]) -> None:
        self.candidates = values
        self.update()

    def select_bout(self, bout_id: str | None) -> None:
        self.selected_bout_id = bout_id
        self.update()

    def _update_width(self) -> None:
        if self.video:
            duration = self.video.frame_count / self.video.fps
            self.setMinimumWidth(max(720, int(duration * self.pixels_per_second) + 90))
        else:
            self.setMinimumWidth(720)

    def frame_to_x(self, frame: int) -> float:
        if not self.video:
            return 70.0
        return 70.0 + (frame / self.video.fps) * self.pixels_per_second

    def x_to_frame(self, x: float) -> int:
        if not self.video:
            return 0
        value = round(((x - 70.0) / self.pixels_per_second) * self.video.fps)
        return max(0, min(self.video.frame_count - 1, value))

    def _bout_at(self, point: QPoint) -> tuple[Bout, str] | None:
        if not self.video:
            return None
        y0, height = 43.0, 34.0
        for bout in reversed(self.video.bouts):
            left, right = self.frame_to_x(bout.start_frame), self.frame_to_x(bout.end_frame_exclusive)
            if QRectF(left - 9, y0, max(18, right - left + 18), height).contains(point):
                if abs(point.x() - left) <= 10:
                    return bout, "start"
                if abs(point.x() - right) <= 10:
                    return bout, "end"
                return bout, "body"
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.video:
            return
        hit = self._bout_at(event.position().toPoint())
        if hit:
            bout, part = hit
            self.selected_bout_id = bout.id
            self.boutSelected.emit(bout.id)
            self._drag = (bout.id, part)
            self._drag_anchor_frame = self.x_to_frame(event.position().x())
            self._drag_original = (bout.start_frame, bout.end_frame_exclusive)
            self.boutEditStarted.emit()
            self.update()
        else:
            self._scrubbing = True
            self.scrubStarted.emit()
            frame = self.x_to_frame(event.position().x())
            self.current_frame = frame
            self.seekRequested.emit(frame)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._scrubbing and self.video:
            frame = self.x_to_frame(event.position().x())
            self.current_frame = frame
            self.seekRequested.emit(frame)
            return
        if not self._drag or not self.video or not self._drag_original:
            return
        bout_id, part = self._drag
        bout = next((item for item in self.video.bouts if item.id == bout_id), None)
        if not bout:
            return
        frame = self.x_to_frame(event.position().x())
        original_start, original_end = self._drag_original
        if part == "start":
            proposed_start, proposed_end = min(frame, original_end - 1), original_end
        elif part == "end":
            proposed_start, proposed_end = original_start, max(frame, original_start + 1)
        else:
            delta = frame - self._drag_anchor_frame
            duration = original_end - original_start
            proposed_start = max(0, min(self.video.frame_count - duration, original_start + delta))
            proposed_end = proposed_start + duration
        self.boutChanged.emit(bout.id, proposed_start, proposed_end)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        was_scrubbing = self._scrubbing
        self._drag = None
        self._drag_original = None
        self._scrubbing = False
        if was_scrubbing:
            self.scrubFinished.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
            self.set_zoom(self.pixels_per_second * factor)
            event.accept()
            return
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            direction = 1 if delta > 0 else -1
            self.seekRequested.emit(self.current_frame + direction * step)
            event.accept()
            return
        super().wheelEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        hit = self._bout_at(event.pos())
        if not hit:
            return
        bout, _ = hit
        self.selected_bout_id = bout.id
        self.boutSelected.emit(bout.id)
        menu = QMenu(self)
        snap_start = menu.addAction("Snap start to playhead")
        snap_end = menu.addAction("Snap end to playhead")
        menu.addSeparator()
        delete_action = menu.addAction("Delete bout")
        selected = menu.exec(event.globalPos())
        if selected == snap_start:
            self.boundarySnapRequested.emit(bout.id, "start")
        elif selected == snap_end:
            self.boundarySnapRequested.emit(bout.id, "end")
        elif selected == delete_action:
            self.deleteRequested.emit(bout.id)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#191c21"))
        if not self.video:
            painter.setPen(QColor("#7d8490"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Add a video to begin")
            return
        duration = self.video.frame_count / self.video.fps
        painter.setPen(QPen(QColor("#343943"), 1))
        painter.drawLine(70, 34, self.width() - 16, 34)
        tick = 0.0
        while tick <= duration:
            x = self.frame_to_x(round(tick * self.video.fps))
            painter.drawLine(int(x), 28, int(x), 84)
            painter.setPen(QColor("#858d9a"))
            painter.drawText(int(x + 4), 23, f"{tick:g}s")
            painter.setPen(QPen(QColor("#343943"), 1))
            tick += 1.0 if self.pixels_per_second >= 70 else 5.0
        pixels_per_frame = self.pixels_per_second / self.video.fps
        if pixels_per_frame >= 3.0:
            first = self.x_to_frame(max(70.0, event.rect().left()))
            last = self.x_to_frame(event.rect().right())
            label_every = max(1, math.ceil(55.0 / pixels_per_frame))
            painter.setPen(QPen(QColor("#4a505b"), 1))
            for frame in range(first, last + 1):
                x = self.frame_to_x(frame)
                painter.drawLine(int(x), 31, int(x), 34)
                if frame % label_every == 0:
                    painter.setPen(QColor("#a6adba"))
                    painter.drawText(int(x + 3), 32, f"f{frame}")
                    painter.setPen(QPen(QColor("#4a505b"), 1))
        painter.setPen(QColor("#f5a316"))
        painter.drawText(QRectF(7, 43, 58, 34), Qt.AlignmentFlag.AlignVCenter, "Behavior")
        painter.setPen(QColor("#99a1ae"))
        painter.drawText(QRectF(7, 80, 58, 24), Qt.AlignmentFlag.AlignVCenter, "No slip")
        painter.fillRect(QRectF(70, 43, self.width() - 86, 34), QColor("#23272e"))
        painter.fillRect(QRectF(70, 82, self.width() - 86, 18), QColor("#30343b"))
        for start, end in self.candidates:
            painter.fillRect(
                QRectF(self.frame_to_x(start), 84, max(3, self.frame_to_x(end) - self.frame_to_x(start)), 14),
                QColor("#a855f7"),
            )
        for item in self.video.hard_negatives:
            painter.fillRect(
                QRectF(
                    self.frame_to_x(item.start_frame),
                    86,
                    max(3, self.frame_to_x(item.end_frame_exclusive) - self.frame_to_x(item.start_frame)),
                    10,
                ),
                QColor("#506b80"),
            )
        for bout in self.video.bouts:
            left, right = self.frame_to_x(bout.start_frame), self.frame_to_x(bout.end_frame_exclusive)
            color = QColor(self.class_colors.get(bout.class_name, "#f59e0b"))
            painter.fillRect(QRectF(left, 45, max(2, right - left), 30), color)
            if bout.id == self.selected_bout_id:
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.drawRect(QRectF(left, 44, max(2, right - left), 32))
                painter.fillRect(QRectF(left - 5, 40, 10, 40), QColor("#ffffff"))
                painter.fillRect(QRectF(right - 5, 40, 10, 40), QColor("#ffffff"))
            painter.setPen(QColor("#14161a"))
            painter.drawText(QRectF(left + 5, 45, max(0, right - left - 10), 30), Qt.AlignmentFlag.AlignVCenter, bout.class_name)
        if self.pending_start is not None:
            x = self.frame_to_x(self.pending_start)
            painter.setPen(QPen(QColor("#f2d177"), 2, Qt.PenStyle.DashLine))
            painter.drawLine(int(x), 36, int(x), 106)
        playhead_x = self.frame_to_x(self.current_frame)
        painter.setPen(QPen(QColor("#43ced9"), 2))
        painter.drawLine(int(playhead_x), 27, int(playhead_x), 108)
