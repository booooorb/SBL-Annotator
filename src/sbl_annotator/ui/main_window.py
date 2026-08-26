from __future__ import annotations

import copy
from pathlib import Path

import cv2
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QCloseEvent, QImage, QKeySequence, QPixmap
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
    QInputDialog,
    QApplication,
)

from ..exporter import export_project
from ..inference_import import import_candidates
from ..merge import MergeReport, merge_projects
from ..models import Bout, HardNegative, Project, intervals_overlap
from ..project_store import PROJECT_SUFFIX, load_project, save_project
from ..sbl_project_merge import merge_sbl_projects
from ..video import VIDEO_FILTERS, OpenCVVideoReader, inspect_video
from .dialogs import CandidateReviewDialog, ExportDialog, SBLProjectMergeDialog
from .timeline import TimelineWidget


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SBL Annotator — Independent SBL-compatible tool")
        self.resize(1420, 900)
        self.project = Project()
        self.project_path: Path | None = None
        self.reader = OpenCVVideoReader()
        self.media_player = QMediaPlayer(self)
        self.current_video_id: str | None = None
        self.current_frame = 0
        self.pending_start: int | None = None
        self.playback_speed = 1.0
        self._scrubbing_preview = False
        self._resume_after_scrub = False
        self.dirty = False
        self._undo_states: list[dict] = []
        self._redo_states: list[dict] = []
        self._build_ui()
        self._build_actions()
        self._refresh_all()
        self._update_title()
        self.media_player.positionChanged.connect(self._media_position_changed)
        self.media_player.playbackStateChanged.connect(self._media_state_changed)
        self.media_player.mediaStatusChanged.connect(self._media_status_changed)
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(20_000)
        self.autosave_timer.timeout.connect(self._autosave)
        self.autosave_timer.start()

    @property
    def current_video(self):
        if self.current_video_id is None:
            return None
        try:
            return self.project.video(self.current_video_id)
        except KeyError:
            return None

    def _build_ui(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(12, 10, 12, 8)
        outer.setSpacing(8)
        splitter = QSplitter()
        splitter.setChildrenCollapsible(False)

        left = QWidget()
        self.video_panel = left
        left.setMinimumWidth(250)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        heading = QLabel("VIDEOS")
        heading.setObjectName("muted")
        left_layout.addWidget(heading)
        self.video_list = QListWidget()
        self.video_list.currentItemChanged.connect(self._video_selection_changed)
        left_layout.addWidget(self.video_list, 1)
        add_video = QPushButton("+ Add videos")
        add_video.clicked.connect(self.add_videos)
        left_layout.addWidget(add_video)
        self.relink_video_button = QPushButton("Relink selected…")
        self.relink_video_button.clicked.connect(self.relink_video)
        left_layout.addWidget(self.relink_video_button)
        self.remove_video_button = QPushButton("Remove video…")
        self.remove_video_button.setObjectName("dangerButton")
        self.remove_video_button.setToolTip(
            "Remove this video and its annotations from the project; the source file is never deleted."
        )
        self.remove_video_button.clicked.connect(self.remove_video)
        left_layout.addWidget(self.remove_video_button)
        splitter.addWidget(left)

        center = QWidget()
        center.setMinimumWidth(480)
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(6, 0, 6, 0)
        self.video_surface = QLabel("Add a video to begin")
        self.video_surface.setObjectName("videoSurface")
        self.video_surface.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_surface.setMinimumSize(480, 270)
        self.video_widget = QVideoWidget()
        self.video_widget.setStyleSheet("background: #090a0c;")
        self.video_stack = QStackedWidget()
        self.video_stack.addWidget(self.video_surface)
        self.video_stack.addWidget(self.video_widget)
        self.video_stack.setCurrentWidget(self.video_surface)
        self.media_player.setVideoOutput(self.video_widget)
        center_layout.addWidget(self.video_stack, 1)
        transport = QHBoxLayout()
        self.play_button = QPushButton("▶ Play")
        self.play_button.clicked.connect(self.toggle_play)
        transport.addWidget(self.play_button)
        for text, amount in (("−10", -10), ("−1", -1), ("+1", 1), ("+10", 10)):
            button = QPushButton(text)
            button.setToolTip(f"Move source cursor {amount:+d} frame(s)")
            button.clicked.connect(lambda checked=False, step=amount: self.nudge_cursor(step))
            transport.addWidget(button)
        transport.addStretch(1)
        transport.addWidget(QLabel("Playback"))
        self.speed = QComboBox()
        for value in (0.25, 0.5, 1.0, 2.0):
            self.speed.addItem(f"{value:g}×", value)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self._playback_speed_changed)
        transport.addWidget(self.speed)
        center_layout.addLayout(transport)

        seek_controls = QHBoxLayout()
        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.sliderPressed.connect(self._begin_slider_scrub)
        self.seek_slider.sliderMoved.connect(self._preview_slider_frame)
        self.seek_slider.sliderReleased.connect(self._finish_slider_scrub)
        seek_controls.addWidget(self.seek_slider, 1)
        self.time_label = QLabel("Frame —")
        self.time_label.setMinimumWidth(185)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        seek_controls.addWidget(self.time_label)
        center_layout.addLayout(seek_controls)
        splitter.addWidget(center)

        right = QWidget()
        self.annotation_panel = right
        right.setMinimumWidth(300)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        behavior_heading = QLabel("ACTIVE BEHAVIOR")
        behavior_heading.setObjectName("muted")
        right_layout.addWidget(behavior_heading)
        self.class_combo = QComboBox()
        right_layout.addWidget(self.class_combo)
        add_class = QPushButton("Add behavior class…")
        add_class.clicked.connect(self.add_class)
        right_layout.addWidget(add_class)
        self.start_button = QPushButton("S  Set start")
        self.start_button.clicked.connect(self.set_start)
        right_layout.addWidget(self.start_button)
        self.end_button = QPushButton("E  Set end (include frame)")
        self.end_button.clicked.connect(self.set_end)
        right_layout.addWidget(self.end_button)
        self.delete_button = QPushButton("Delete selected bout  [Del]")
        self.delete_button.setObjectName("dangerButton")
        self.delete_button.clicked.connect(self.delete_selected_bout)
        right_layout.addWidget(self.delete_button)
        hard_negative = QPushButton("Mark range No-slip hard negative")
        hard_negative.clicked.connect(self.mark_hard_negative)
        right_layout.addWidget(hard_negative)
        note = QLabel(
            "S stores a range start. E includes the currently shown source frame and stores the end internally as exclusive."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        right_layout.addWidget(note)
        right_layout.addSpacing(8)
        selected_heading = QLabel("SELECTED BOUT · SOURCE FRAMES")
        selected_heading.setObjectName("muted")
        right_layout.addWidget(selected_heading)
        selected_grid = QGridLayout()
        selected_grid.setHorizontalSpacing(5)
        selected_grid.addWidget(QLabel("Start"), 0, 0)
        self.selected_start = QSpinBox()
        self.selected_start.setRange(0, 0)
        self.selected_start.setKeyboardTracking(False)
        self.selected_start.editingFinished.connect(self._apply_selected_fields)
        selected_grid.addWidget(self.selected_start, 0, 1, 1, 2)
        start_minus = QPushButton("−1")
        start_minus.clicked.connect(lambda: self.nudge_selected_boundary("start", -1))
        selected_grid.addWidget(start_minus, 0, 3)
        start_plus = QPushButton("+1")
        start_plus.clicked.connect(lambda: self.nudge_selected_boundary("start", 1))
        selected_grid.addWidget(start_plus, 0, 4)
        selected_grid.addWidget(QLabel("End"), 1, 0)
        self.selected_end = QSpinBox()
        self.selected_end.setRange(0, 0)
        self.selected_end.setKeyboardTracking(False)
        self.selected_end.setToolTip("Inclusive last behavior frame")
        self.selected_end.editingFinished.connect(self._apply_selected_fields)
        selected_grid.addWidget(self.selected_end, 1, 1, 1, 2)
        end_minus = QPushButton("−1")
        end_minus.clicked.connect(lambda: self.nudge_selected_boundary("end", -1))
        selected_grid.addWidget(end_minus, 1, 3)
        end_plus = QPushButton("+1")
        end_plus.clicked.connect(lambda: self.nudge_selected_boundary("end", 1))
        selected_grid.addWidget(end_plus, 1, 4)
        go_start = QPushButton("Go start")
        go_start.clicked.connect(lambda: self.go_to_selected_boundary("start"))
        selected_grid.addWidget(go_start, 2, 0, 1, 2)
        go_end = QPushButton("Go end")
        go_end.clicked.connect(lambda: self.go_to_selected_boundary("end"))
        selected_grid.addWidget(go_end, 2, 2, 1, 3)
        self.snap_start_button = QPushButton("Start @ cursor")
        self.snap_start_button.setMinimumWidth(110)
        self.snap_start_button.setToolTip("Move the selected bout's first frame to the player cursor")
        self.snap_start_button.clicked.connect(lambda: self.snap_selected_boundary("start"))
        selected_grid.addWidget(self.snap_start_button, 3, 0, 1, 2)
        self.snap_end_button = QPushButton("End @ cursor")
        self.snap_end_button.setMinimumWidth(110)
        self.snap_end_button.setToolTip("Include the player cursor as the selected bout's last frame")
        self.snap_end_button.clicked.connect(lambda: self.snap_selected_boundary("end"))
        selected_grid.addWidget(self.snap_end_button, 3, 2, 1, 3)
        right_layout.addLayout(selected_grid)
        self._selected_controls = [
            self.selected_start,
            self.selected_end,
            start_minus,
            start_plus,
            end_minus,
            end_plus,
            go_start,
            go_end,
            self.snap_start_button,
            self.snap_end_button,
        ]
        bouts_heading = QLabel("BOUTS")
        bouts_heading.setObjectName("muted")
        right_layout.addWidget(bouts_heading)
        self.bout_list = QListWidget()
        self.bout_list.setMinimumHeight(80)
        self.bout_list.currentItemChanged.connect(self._bout_selection_changed)
        right_layout.addWidget(self.bout_list, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([250, 830, 315])
        outer.addWidget(splitter, 1)

        self.timeline = TimelineWidget()
        self.timeline.seekRequested.connect(self.seek)
        self.timeline.boutSelected.connect(self._select_bout_id)
        self.timeline.boutChanged.connect(self._change_bout)
        self.timeline.boutEditStarted.connect(self._checkpoint)
        self.timeline.deleteRequested.connect(self.delete_bout_by_id)
        self.timeline.boundarySnapRequested.connect(self.snap_bout_boundary)
        self.timeline.scrubStarted.connect(self._begin_timeline_scrub)
        self.timeline.scrubFinished.connect(self._finish_timeline_scrub)
        zoom_controls = QHBoxLayout()
        zoom_controls.setContentsMargins(4, 0, 4, 0)
        zoom_controls.addWidget(QLabel("Timeline zoom"))
        fit_zoom = QPushButton("Fit")
        fit_zoom.setToolTip("Fit the full video timeline in the window")
        fit_zoom.clicked.connect(self.fit_timeline_zoom)
        zoom_controls.addWidget(fit_zoom)
        self.precision_zoom_button = QPushButton("Precision")
        self.precision_zoom_button.setToolTip("Zoom to about eight pixels per source frame around the player cursor")
        self.precision_zoom_button.clicked.connect(self.enable_precision_zoom)
        zoom_controls.addWidget(self.precision_zoom_button)
        self.timeline_zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_zoom_slider.setRange(20, 2400)
        self.timeline_zoom_slider.setValue(round(self.timeline.pixels_per_second))
        self.timeline_zoom_slider.setToolTip("Adjust timeline magnification")
        self.timeline_zoom_slider.valueChanged.connect(self._timeline_zoom_slider_changed)
        zoom_controls.addWidget(self.timeline_zoom_slider, 1)
        self.timeline_zoom_label = QLabel("Overview")
        self.timeline_zoom_label.setMinimumWidth(105)
        zoom_controls.addWidget(self.timeline_zoom_label)
        outer.addLayout(zoom_controls)
        self.timeline.zoomChanged.connect(self._timeline_zoom_from_widget)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFixedHeight(140)
        scroll.setWidget(self.timeline)
        outer.addWidget(scroll)
        self.timeline_scroll = scroll
        footer = QLabel(
            "V3 precise profile · Label Slip only · Every unlabeled frame is No slip · Precision zoom centers on the player cursor · Ctrl+wheel also zooms"
        )
        footer.setWordWrap(True)
        footer.setObjectName("muted")
        outer.addWidget(footer)
        self.setCentralWidget(central)

    def _build_actions(self) -> None:
        toolbar = QToolBar()
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        actions = [
            ("New", QKeySequence.StandardKey.New, self.new_project),
            ("Open…", QKeySequence.StandardKey.Open, self.open_project),
            ("Save", QKeySequence.StandardKey.Save, self.save),
            ("Save As…", QKeySequence.StandardKey.SaveAs, self.save_as),
            ("Undo", QKeySequence.StandardKey.Undo, self.undo),
            ("Redo", QKeySequence.StandardKey.Redo, self.redo),
            ("Add videos…", None, self.add_videos),
            ("Merge projects…", None, self.merge_sbl_datasets),
            ("Import results…", None, self.import_false_positives),
            ("Export dataset…", QKeySequence("Ctrl+E"), self.export_dataset),
        ]
        for text, shortcut, callback in actions:
            action = QAction(text, self)
            if shortcut:
                action.setShortcut(shortcut)
            action.triggered.connect(callback)
            toolbar.addAction(action)
            if text.startswith("Export"):
                button = toolbar.widgetForAction(action)
                if button:
                    button.setObjectName("exportButton")
        shortcut_actions = [
            ("PlayPause", QKeySequence(Qt.Key.Key_Space), self.toggle_play),
            ("PreviousFrame", QKeySequence(Qt.Key.Key_Left), lambda: self.nudge_cursor(-1)),
            ("NextFrame", QKeySequence(Qt.Key.Key_Right), lambda: self.nudge_cursor(1)),
            ("Previous10Frames", QKeySequence("Shift+Left"), lambda: self.nudge_cursor(-10)),
            ("Next10Frames", QKeySequence("Shift+Right"), lambda: self.nudge_cursor(10)),
            ("SetStart", QKeySequence("S"), self.set_start),
            ("SetEnd", QKeySequence("E"), self.set_end),
            ("DeleteBout", QKeySequence(Qt.Key.Key_Delete), self.delete_selected_bout),
            ("DeleteBoutBackspace", QKeySequence(Qt.Key.Key_Backspace), self.delete_selected_bout),
            ("NudgeStartLeft", QKeySequence("Alt+Left"), lambda: self.nudge_selected_boundary("start", -1)),
            ("NudgeStartRight", QKeySequence("Alt+Right"), lambda: self.nudge_selected_boundary("start", 1)),
            ("NudgeEndLeft", QKeySequence("Alt+Shift+Left"), lambda: self.nudge_selected_boundary("end", -1)),
            ("NudgeEndRight", QKeySequence("Alt+Shift+Right"), lambda: self.nudge_selected_boundary("end", 1)),
        ]
        for name, shortcut, callback in shortcut_actions:
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            action.triggered.connect(callback)
            self.addAction(action)

    def _checkpoint(self) -> None:
        state = copy.deepcopy(self.project.to_dict())
        if not self._undo_states or self._undo_states[-1] != state:
            self._undo_states.append(state)
            self._undo_states = self._undo_states[-100:]
        self._redo_states.clear()

    def _restore_history_state(self, state: dict) -> None:
        selected_video = self.current_video_id
        self.reader.close()
        self.project = Project.from_dict(copy.deepcopy(state))
        available = {video.id for video in self.project.videos}
        self.current_video_id = selected_video if selected_video in available else None
        self.pending_start = None
        self.dirty = True
        self._refresh_all()
        self._update_title()

    def undo(self) -> None:
        if not self._undo_states:
            self.statusBar().showMessage("Nothing to undo.", 1800)
            return
        self._redo_states.append(copy.deepcopy(self.project.to_dict()))
        self._restore_history_state(self._undo_states.pop())
        self.statusBar().showMessage("Undid last annotation edit.", 1800)

    def redo(self) -> None:
        if not self._redo_states:
            self.statusBar().showMessage("Nothing to redo.", 1800)
            return
        self._undo_states.append(copy.deepcopy(self.project.to_dict()))
        state = self._redo_states.pop()
        self.reader.close()
        self.project = Project.from_dict(copy.deepcopy(state))
        self.pending_start = None
        self.dirty = True
        self._refresh_all()
        self._update_title()
        self.statusBar().showMessage("Redid annotation edit.", 1800)

    def _refresh_all(self) -> None:
        selected = self.current_video_id
        with QSignalBlocker(self.video_list):
            self.video_list.clear()
            for video in self.project.videos:
                text = video.filename
                if not Path(video.path).exists():
                    text += "  [missing]"
                item = QListWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, video.id)
                item.setToolTip(video.path)
                self.video_list.addItem(item)
                if video.id == selected:
                    self.video_list.setCurrentItem(item)
        self.class_combo.clear()
        self.class_combo.addItems(self.project.behavior_classes())
        self.timeline.set_colors({item.name: item.color for item in self.project.classes})
        if selected and self.current_video:
            self._open_current_video()
        elif self.project.videos:
            self.video_list.setCurrentRow(0)
        else:
            self.current_video_id = None
            self.media_player.stop()
            self.media_player.setSource(QUrl())
            self.timeline.set_video(None)
            self._refresh_bouts()
        has_video = self.current_video is not None
        self.relink_video_button.setEnabled(has_video)
        self.remove_video_button.setEnabled(has_video)
        self._update_timeline_zoom_label()

    def _video_selection_changed(self, current, previous) -> None:
        if not current:
            return
        self.current_video_id = str(current.data(Qt.ItemDataRole.UserRole))
        self.pending_start = None
        self.current_frame = 0
        self._open_current_video()

    def _open_current_video(self) -> None:
        video = self.current_video
        if not video:
            return
        self.timeline.set_video(video)
        self.seek_slider.setRange(0, max(0, video.frame_count - 1))
        self.media_player.stop()
        self.media_player.setSource(QUrl.fromLocalFile(str(Path(video.path).resolve())))
        self.media_player.setPlaybackRate(self.playback_speed)
        self.video_stack.setCurrentWidget(self.video_surface)
        try:
            self.reader.open(video.path)
            self.seek(0)
        except Exception as error:
            self.video_surface.setText(f"Video is unavailable\n{error}")
        if video.variable_frame_rate_warning:
            self.statusBar().showMessage(
                "Variable-frame-rate warning: convert this video to constant frame rate for exact SBL-compatible timing.",
                12000,
            )
        self._refresh_bouts()

    def _refresh_bouts(self) -> None:
        selected = self.timeline.selected_bout_id
        with QSignalBlocker(self.bout_list):
            self.bout_list.clear()
            video = self.current_video
            if not video:
                self._refresh_selected_editor()
                return
            for bout in sorted(video.bouts, key=lambda item: item.start_frame):
                duration = (bout.end_frame_exclusive - bout.start_frame) / video.fps
                item = QListWidgetItem(
                    f"{bout.class_name}  {bout.start_frame}–{bout.end_frame_exclusive - 1}  ({duration:.3f}s)"
                )
                item.setData(Qt.ItemDataRole.UserRole, bout.id)
                self.bout_list.addItem(item)
                if bout.id == selected:
                    self.bout_list.setCurrentItem(item)
        self.timeline.update()
        self._refresh_selected_editor()

    def _selected_bout(self):
        video = self.current_video
        bout_id = self.timeline.selected_bout_id
        if not video or not bout_id:
            return None
        return next((item for item in video.bouts if item.id == bout_id), None)

    def _refresh_selected_editor(self) -> None:
        video = self.current_video
        bout = self._selected_bout()
        maximum = max(0, video.frame_count - 1) if video else 0
        with QSignalBlocker(self.selected_start), QSignalBlocker(self.selected_end):
            self.selected_start.setRange(0, maximum)
            self.selected_end.setRange(0, maximum)
            if bout:
                self.selected_start.setValue(bout.start_frame)
                self.selected_end.setValue(bout.end_frame_exclusive - 1)
            else:
                self.selected_start.setValue(0)
                self.selected_end.setValue(0)
        for control in self._selected_controls:
            control.setEnabled(bout is not None)

    def _set_frame_state(self, frame: int) -> int | None:
        video = self.current_video
        if not video:
            return None
        frame = max(0, min(video.frame_count - 1, int(frame)))
        self.current_frame = frame
        with QSignalBlocker(self.seek_slider):
            self.seek_slider.setValue(frame)
        self.timeline.set_current_frame(frame)
        seconds = frame / video.fps
        self.time_label.setText(
            f"Frame {frame:,} / {video.frame_count - 1:,}  ·  {seconds:.3f}s"
        )
        self._keep_playhead_visible()
        return frame

    def _keep_playhead_visible(self) -> None:
        if not hasattr(self, "timeline_scroll") or not self.current_video:
            return
        pixels_per_frame = self.timeline.pixels_per_second / self.current_video.fps
        if pixels_per_frame < 1.5:
            return
        x = round(self.timeline.frame_to_x(self.current_frame))
        self.timeline_scroll.ensureVisible(x, 60, 140, 0)

    def _center_timeline_on_playhead(self) -> None:
        if not self.current_video:
            return
        x = round(self.timeline.frame_to_x(self.current_frame))

        def center() -> None:
            bar = self.timeline_scroll.horizontalScrollBar()
            bar.setValue(x - self.timeline_scroll.viewport().width() // 2)

        QTimer.singleShot(0, center)

    def _update_timeline_zoom_label(self) -> None:
        video = self.current_video
        if not video:
            self.timeline_zoom_label.setText("Overview")
            return
        pixels_per_frame = self.timeline.pixels_per_second / video.fps
        self.timeline_zoom_label.setText(f"{pixels_per_frame:.1f} px/frame")

    def _timeline_zoom_slider_changed(self, value: int) -> None:
        self.timeline.set_zoom(value)
        self._update_timeline_zoom_label()
        self._center_timeline_on_playhead()

    def _timeline_zoom_from_widget(self, value: float) -> None:
        with QSignalBlocker(self.timeline_zoom_slider):
            self.timeline_zoom_slider.setValue(round(value))
        self._update_timeline_zoom_label()
        self._center_timeline_on_playhead()

    def enable_precision_zoom(self) -> None:
        if not self.current_video:
            return
        self.timeline.set_zoom(self.timeline.precision_zoom_value())
        self._timeline_zoom_from_widget(self.timeline.pixels_per_second)

    def fit_timeline_zoom(self) -> None:
        video = self.current_video
        if not video:
            return
        duration = video.frame_count / video.fps
        available = max(1, self.timeline_scroll.viewport().width() - 90)
        self.timeline.set_zoom(max(20.0, available / duration))
        self._timeline_zoom_from_widget(self.timeline.pixels_per_second)
        self.timeline_scroll.horizontalScrollBar().setValue(0)

    def seek(self, frame: int) -> None:
        video = self.current_video
        frame = self._set_frame_state(frame)
        if not video or frame is None:
            return
        position_ms = self._position_for_frame(frame)
        if self._scrubbing_preview:
            self.video_stack.setCurrentWidget(self.video_widget)
            self.media_player.setPosition(position_ms)
            return
        if self.media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media_player.setPosition(position_ms)
            return
        self._show_exact_frame(frame)

    def _show_exact_frame(self, frame: int) -> None:
        try:
            bgr = self.reader.read(frame)
        except Exception as error:
            self.video_surface.setText(str(error))
            self.video_stack.setCurrentWidget(self.video_surface)
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data, width, height, channels * width, QImage.Format.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_surface.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_surface.setPixmap(pixmap)
        self.video_stack.setCurrentWidget(self.video_surface)

    def _position_for_frame(self, frame: int) -> int:
        video = self.current_video
        return round(frame / video.fps * 1000) if video else 0

    def _media_position_changed(self, position_ms: int) -> None:
        video = self.current_video
        if not video:
            return
        if (
            self.media_player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
            or self._scrubbing_preview
        ):
            self._set_frame_state(round(position_ms * video.fps / 1000))

    def _media_state_changed(self, state) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play_button.setText("Ⅱ Pause" if playing else "▶ Play")

    def _media_status_changed(self, status) -> None:
        if status == QMediaPlayer.MediaStatus.EndOfMedia and self.current_video:
            self._scrubbing_preview = False
            self._set_frame_state(self.current_video.frame_count - 1)
            self._show_exact_frame(self.current_frame)

    def _playback_speed_changed(self) -> None:
        self.playback_speed = float(self.speed.currentData())
        self.media_player.setPlaybackRate(self.playback_speed)

    def _begin_scrub_preview(self) -> None:
        self._resume_after_scrub = (
            self.media_player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        )
        self.media_player.pause()
        self._scrubbing_preview = True
        self.video_stack.setCurrentWidget(self.video_widget)
        self.media_player.setPosition(self._position_for_frame(self.current_frame))

    def _finish_scrub_preview(self, frame: int) -> None:
        resume = self._resume_after_scrub
        self._resume_after_scrub = False
        self._scrubbing_preview = False
        frame = self._set_frame_state(frame)
        if frame is None:
            return
        self.media_player.setPosition(self._position_for_frame(frame))
        if resume:
            self.video_stack.setCurrentWidget(self.video_widget)
            self.media_player.play()
        else:
            self.media_player.pause()
            self._show_exact_frame(frame)

    def _begin_slider_scrub(self) -> None:
        self._begin_scrub_preview()

    def _preview_slider_frame(self, frame: int) -> None:
        self.seek(frame)

    def _finish_slider_scrub(self) -> None:
        self._finish_scrub_preview(self.seek_slider.value())

    def _begin_timeline_scrub(self) -> None:
        self._begin_scrub_preview()

    def _finish_timeline_scrub(self) -> None:
        self._finish_scrub_preview(self.current_frame)

    def _pause_for_annotation(self) -> None:
        video = self.current_video
        if (
            video
            and self.media_player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        ):
            position = self.media_player.position()
            self.media_player.pause()
            frame = self._set_frame_state(round(position * video.fps / 1000))
            if frame is not None:
                self._show_exact_frame(frame)

    def nudge_cursor(self, amount: int) -> None:
        self._pause_for_annotation()
        self.seek(self.current_frame + amount)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.current_video and self.video_stack.currentWidget() == self.video_surface:
            self._show_exact_frame(self.current_frame)

    def toggle_play(self) -> None:
        video = self.current_video
        if not video:
            return
        if self.media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            position = self.media_player.position()
            self.media_player.pause()
            frame = self._set_frame_state(round(position * video.fps / 1000))
            if frame is not None:
                self._show_exact_frame(frame)
        else:
            if self.current_frame >= video.frame_count - 1:
                self._set_frame_state(0)
            self.media_player.setPosition(self._position_for_frame(self.current_frame))
            self.media_player.setPlaybackRate(self.playback_speed)
            self.video_stack.setCurrentWidget(self.video_widget)
            self.media_player.play()

    def set_start(self) -> None:
        if not self.current_video:
            return
        self._pause_for_annotation()
        self.pending_start = self.current_frame
        self.timeline.set_pending_start(self.pending_start)
        self.statusBar().showMessage(f"Start set at source frame {self.pending_start}. Press E on the last behavior frame.", 8000)

    def set_end(self) -> None:
        self._pause_for_annotation()
        video = self.current_video
        class_name = self.class_combo.currentText()
        if not video or self.pending_start is None or not class_name:
            self.statusBar().showMessage("Set a start frame first with S.", 5000)
            return
        end_exclusive = self.current_frame + 1
        if end_exclusive <= self.pending_start:
            self.statusBar().showMessage("The end must be after the start.", 5000)
            return
        if self._overlaps(video, self.pending_start, end_exclusive):
            QMessageBox.warning(self, "Overlapping behavior", "Behavior bouts are mutually exclusive and cannot overlap.")
            return
        self._checkpoint()
        bout = Bout.create(video.id, class_name, self.pending_start, end_exclusive)
        video.bouts.append(bout)
        self.pending_start = None
        self.timeline.set_pending_start(None)
        self.timeline.select_bout(bout.id)
        self._mark_dirty()
        self._refresh_bouts()

    def _overlaps(self, video, start: int, end: int, ignore_id: str | None = None) -> bool:
        return any(
            item.id != ignore_id
            and intervals_overlap(start, end, item.start_frame, item.end_frame_exclusive)
            for item in video.bouts
        )

    def _select_bout_id(self, bout_id: str) -> None:
        for row in range(self.bout_list.count()):
            item = self.bout_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == bout_id:
                with QSignalBlocker(self.bout_list):
                    self.bout_list.setCurrentItem(item)
                self.timeline.select_bout(bout_id)
                self._refresh_selected_editor()
                return

    def _bout_selection_changed(self, current, previous) -> None:
        if not current or not self.current_video:
            self.timeline.select_bout(None)
            return
        bout_id = str(current.data(Qt.ItemDataRole.UserRole))
        self.timeline.select_bout(bout_id)
        bout = next((item for item in self.current_video.bouts if item.id == bout_id), None)
        if bout:
            self.seek(bout.start_frame)
        self._refresh_selected_editor()

    def _change_bout(self, bout_id: str, start: int, end: int) -> None:
        video = self.current_video
        if not video or end > video.frame_count or self._overlaps(video, start, end, bout_id):
            self.statusBar().showMessage("That edit would overlap another behavior bout.", 3000)
            return
        bout = next((item for item in video.bouts if item.id == bout_id), None)
        if bout:
            bout.start_frame, bout.end_frame_exclusive = start, end
            self._mark_dirty()
            self._refresh_bouts()

    def _apply_selected_fields(self) -> None:
        video = self.current_video
        bout = self._selected_bout()
        if not video or not bout:
            return
        start = self.selected_start.value()
        end = self.selected_end.value() + 1
        if end <= start or self._overlaps(video, start, end, bout.id):
            self.statusBar().showMessage("That boundary edit is invalid or overlaps another Slip bout.", 4500)
            self._refresh_selected_editor()
            return
        if (start, end) == (bout.start_frame, bout.end_frame_exclusive):
            return
        self._checkpoint()
        bout.start_frame, bout.end_frame_exclusive = start, end
        self._mark_dirty()
        self._refresh_bouts()

    def nudge_selected_boundary(self, boundary: str, amount: int) -> None:
        video = self.current_video
        bout = self._selected_bout()
        if not video or not bout:
            return
        start, end = bout.start_frame, bout.end_frame_exclusive
        if boundary == "start":
            start += amount
        else:
            end += amount
        if start < 0 or end > video.frame_count or end <= start or self._overlaps(video, start, end, bout.id):
            self.statusBar().showMessage("Cannot move that boundary farther.", 2200)
            return
        self._checkpoint()
        bout.start_frame, bout.end_frame_exclusive = start, end
        self._mark_dirty()
        self._refresh_bouts()
        self.seek(start if boundary == "start" else end - 1)

    def go_to_selected_boundary(self, boundary: str) -> None:
        bout = self._selected_bout()
        if bout:
            self._pause_for_annotation()
            self.seek(bout.start_frame if boundary == "start" else bout.end_frame_exclusive - 1)

    def snap_selected_boundary(self, boundary: str) -> None:
        bout = self._selected_bout()
        if bout:
            self.snap_bout_boundary(bout.id, boundary)

    def snap_bout_boundary(self, bout_id: str, boundary: str) -> None:
        video = self.current_video
        bout = (
            next((item for item in video.bouts if item.id == bout_id), None)
            if video
            else None
        )
        if not video or not bout or boundary not in {"start", "end"}:
            return
        self._pause_for_annotation()
        start, end = bout.start_frame, bout.end_frame_exclusive
        if boundary == "start":
            start = self.current_frame
        else:
            end = self.current_frame + 1
        if (
            start < 0
            or end > video.frame_count
            or end <= start
            or self._overlaps(video, start, end, bout.id)
        ):
            self.statusBar().showMessage(
                "The player cursor cannot become that boundary because the bout would be empty or overlap another bout.",
                5000,
            )
            return
        if (start, end) == (bout.start_frame, bout.end_frame_exclusive):
            return
        self._checkpoint()
        bout.start_frame, bout.end_frame_exclusive = start, end
        self.timeline.select_bout(bout.id)
        self._mark_dirty()
        self._refresh_bouts()
        label = "first" if boundary == "start" else "last included"
        self.statusBar().showMessage(
            f"Bout {label} frame snapped to player frame {self.current_frame}.",
            3500,
        )

    def delete_selected_bout(self) -> None:
        video = self.current_video
        current = self.bout_list.currentItem()
        bout_id = (
            str(current.data(Qt.ItemDataRole.UserRole))
            if current
            else self.timeline.selected_bout_id
        )
        if not video or not bout_id:
            return
        self.delete_bout_by_id(bout_id)

    def delete_bout_by_id(self, bout_id: str) -> None:
        video = self.current_video
        if not video or not any(item.id == bout_id for item in video.bouts):
            return
        self._checkpoint()
        video.bouts = [item for item in video.bouts if item.id != bout_id]
        self.timeline.select_bout(None)
        self._mark_dirty()
        self._refresh_bouts()
        self.statusBar().showMessage("Bout deleted. Press Ctrl+Z to restore it.", 3500)

    def mark_hard_negative(self) -> None:
        video = self.current_video
        target = self.class_combo.currentText()
        if not video or self.pending_start is None or not target:
            self.statusBar().showMessage("Set the start of the No-slip region with S first.", 5000)
            return
        end = self.current_frame + 1
        if end <= self.pending_start or self._overlaps(video, self.pending_start, end):
            QMessageBox.warning(self, "Invalid hard negative", "The region must be No slip and cannot overlap a labeled behavior.")
            return
        self._checkpoint()
        video.hard_negatives.append(HardNegative.create(video.id, target, self.pending_start, end))
        self.pending_start = None
        self.timeline.set_pending_start(None)
        self._mark_dirty()
        self.timeline.update()

    def add_videos(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add source videos", "", VIDEO_FILTERS)
        if not paths:
            return
        failures: list[str] = []
        existing = {str(Path(video.path).resolve()) for video in self.project.videos}
        added = []
        for path in paths:
            try:
                resolved = str(Path(path).resolve())
                if resolved not in existing:
                    added.append(inspect_video(resolved))
                    existing.add(resolved)
            except Exception as error:
                failures.append(str(error))
        if added:
            self._checkpoint()
            self.project.videos.extend(added)
            self._mark_dirty()
            self._refresh_all()
        if failures:
            QMessageBox.warning(self, "Some videos could not be added", "\n".join(failures))

    def relink_video(self) -> None:
        video = self.current_video
        if not video:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Relink source video", "", VIDEO_FILTERS)
        if not path:
            return
        try:
            replacement = inspect_video(path)
        except Exception as error:
            QMessageBox.critical(self, "Relink failed", str(error))
            return
        if replacement.frame_count != video.frame_count or abs(replacement.fps - video.fps) > 0.05:
            answer = QMessageBox.question(
                self,
                "Metadata differs",
                "The replacement has different frame count or FPS. Existing source-frame labels may no longer line up. Relink anyway?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._checkpoint()
        video.path = replacement.path
        video.fps = replacement.fps
        video.frame_count = replacement.frame_count
        video.width = replacement.width
        video.height = replacement.height
        self._mark_dirty()
        self._refresh_all()

    def remove_video(self) -> None:
        """Remove the selected reference and annotations, never the source file."""
        video = self.current_video
        if not video:
            return
        bout_count = len(video.bouts)
        hard_negative_count = len(video.hard_negatives)
        annotation_summary = ""
        if bout_count or hard_negative_count:
            annotation_summary = (
                f"\n\nThis also removes {bout_count} behavior bout(s) and "
                f"{hard_negative_count} hard-negative region(s) from this project."
            )
        answer = QMessageBox.question(
            self,
            "Remove video from project?",
            f"Remove {video.filename!r} from this annotation project?"
            f"{annotation_summary}\n\nThe source video file will not be deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self._checkpoint()
        removed_index = self.project.videos.index(video)
        self.media_player.stop()
        self.media_player.setSource(QUrl())
        self.reader.close()
        self.project.videos.remove(video)
        self.pending_start = None
        self.current_frame = 0
        self.timeline.select_bout(None)
        if self.project.videos:
            next_index = min(removed_index, len(self.project.videos) - 1)
            self.current_video_id = self.project.videos[next_index].id
        else:
            self.current_video_id = None
        self._mark_dirty()
        self._refresh_all()
        self.statusBar().showMessage(
            "Video removed from the project. The source file was not deleted; press Ctrl+Z to restore the project entry.",
            6500,
        )

    def add_class(self) -> None:
        name, ok = QInputDialog.getText(self, "Add behavior", "Behavior name")
        name = name.strip()
        if not ok or not name:
            return
        if name in self.project.class_names():
            QMessageBox.warning(self, "Duplicate class", "That class already exists.")
            return
        from ..models import ClassDefinition

        palette = ["#22c55e", "#a855f7", "#ef4444", "#3b82f6", "#eab308"]
        self._checkpoint()
        self.project.classes.insert(-1, ClassDefinition(name, palette[len(self.project.classes) % len(palette)]))
        self._mark_dirty()
        self._refresh_all()

    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        self.project = Project()
        self.project_path = None
        self.current_video_id = None
        self.reader.close()
        self.dirty = False
        self._undo_states.clear()
        self._redo_states.clear()
        self._refresh_all()
        self._update_title()

    def open_project(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", f"SBL Annotator (*{PROJECT_SUFFIX});;JSON (*.json)")
        if not path:
            return
        try:
            self.project = load_project(path)
        except Exception as error:
            QMessageBox.critical(self, "Could not open project", str(error))
            return
        self.project_path = Path(path).resolve()
        self.current_video_id = None
        self.dirty = False
        self._undo_states.clear()
        self._redo_states.clear()
        self._refresh_all()
        self._update_title()

    def merge_annotation_projects(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Merge SBL Annotator annotation projects",
            "",
            f"SBL Annotator projects (*{PROJECT_SUFFIX});;JSON (*.json)",
        )
        if not paths:
            return
        merged = self.project
        combined = MergeReport()
        try:
            for path in paths:
                incoming = load_project(path)
                merged, report = merge_projects(merged, incoming)
                combined.absorb(report)
        except Exception as error:
            QMessageBox.critical(
                self,
                "Could not merge annotations",
                f"Nothing was changed.\n\n{error}",
            )
            return
        if combined.changed:
            self._checkpoint()
            self.reader.close()
            self.media_player.stop()
            self.project = merged
            self._mark_dirty()
            self._refresh_all()
        message = QMessageBox(self)
        message.setIcon(QMessageBox.Icon.Information)
        message.setWindowTitle("Annotation merge complete")
        message.setText(combined.summary())
        if combined.conflicts:
            message.setInformativeText(
                "Conflicting imported bouts were skipped. Current annotations were preserved."
            )
            message.setDetailedText(
                "\n".join(conflict.describe() for conflict in combined.conflicts)
            )
        elif not combined.changed:
            message.setInformativeText("The selected files contained only exact duplicates.")
        else:
            message.setInformativeText("No overlapping annotation conflicts were found.")
        message.exec()

    def merge_sbl_datasets(self) -> None:
        dialog = SBLProjectMergeDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        project_a, project_b, destination = dialog.paths()
        overwrite = False
        if destination.exists():
            answer = QMessageBox.question(
                self,
                "Replace merged destination?",
                f"The destination already exists:\n{destination}\n\n"
                "Replace it only after the new merged project validates successfully?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite = True

        progress = QProgressDialog("Checking both SBL projects…", "Cancel", 0, 1, self)
        progress.setWindowTitle("Merging SBL projects")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        def update(completed: int, total: int, detail: str) -> None:
            progress.setMaximum(max(1, total))
            progress.setValue(completed)
            progress.setLabelText(f"Combining datasets…\n{detail}")
            QApplication.processEvents()
            if progress.wasCanceled():
                raise InterruptedError("SBL project merge canceled.")

        try:
            result = merge_sbl_projects(
                project_a,
                project_b,
                destination,
                overwrite=overwrite,
                progress=update,
            )
        except InterruptedError:
            progress.close()
            self.statusBar().showMessage("SBL project merge canceled.", 3500)
            return
        except Exception as error:
            progress.close()
            QMessageBox.critical(
                self,
                "Could not merge SBL projects",
                f"Neither source project was changed, and no partial merged project "
                f"was kept.\n\n{error}",
            )
            return
        progress.setValue(progress.maximum())
        progress.close()
        QMessageBox.information(
            self,
            "SBL projects merged",
            f"Created:\n{destination}\n\n"
            f"Annotated clips: {result.clips}\n"
            f"Exact duplicate clips skipped: {result.duplicate_clips_skipped}\n"
            f"Raw videos copied: {result.raw_videos}\n\n"
            "Configuration compatibility was verified. Models were deliberately not "
            "merged; train a new model on this combined dataset.",
        )

    def save(self) -> bool:
        if not self.project_path:
            return self.save_as()
        try:
            save_project(self.project, self.project_path)
        except Exception as error:
            QMessageBox.critical(self, "Could not save project", str(error))
            return False
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage("Project saved.", 2500)
        return True

    def save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save project", "", f"SBL Annotator (*{PROJECT_SUFFIX})")
        if not path:
            return False
        if not path.endswith(PROJECT_SUFFIX):
            path += PROJECT_SUFFIX
        self.project_path = Path(path).resolve()
        return self.save()

    def _autosave(self) -> None:
        if self.dirty and self.project_path:
            try:
                save_project(self.project, self.project_path)
                self.dirty = False
                self._update_title()
                self.statusBar().showMessage("Autosaved.", 1500)
            except Exception as error:
                self.statusBar().showMessage(f"Autosave failed: {error}", 8000)

    def _mark_dirty(self) -> None:
        self.dirty = True
        self._update_title()

    def _update_title(self) -> None:
        marker = "*" if self.dirty else ""
        self.setWindowTitle(f"{self.project.name}{marker} — SBL Annotator")

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "Save changes before continuing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    def import_false_positives(self) -> None:
        if not self.project.videos:
            QMessageBox.information(self, "No videos", "Add the source videos before importing inference results.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import SBL inference results", "", "SBL inference results (inference_results.json);;JSON (*.json)")
        if not path:
            return
        target = self.class_combo.currentText() or (self.project.behavior_classes()[0] if self.project.behavior_classes() else "")
        try:
            candidates, warnings = import_candidates(self.project, path, target_class=target)
        except Exception as error:
            QMessageBox.critical(self, "Import failed", str(error))
            return
        if not candidates:
            QMessageBox.information(self, "No candidates", "No matching false-positive candidates passed the V2 thresholds." + (("\n\n" + "\n".join(warnings)) if warnings else ""))
            return
        dialog = CandidateReviewDialog(candidates, self)
        self.timeline.set_candidates(
            [(item.start_frame, item.end_frame_exclusive) for item in candidates if item.video_id == self.current_video_id]
        )
        if dialog.exec():
            accepted = dialog.accepted_candidates()
            if accepted:
                self._checkpoint()
            for candidate in accepted:
                self.project.video(candidate.video_id).hard_negatives.append(candidate.accept())
            if accepted:
                self._mark_dirty()
        self.timeline.set_candidates([])
        self.timeline.update()
        if warnings:
            QMessageBox.warning(self, "Import notes", "\n".join(warnings))

    def export_dataset(self) -> None:
        if not self.project.videos or not any(video.bouts for video in self.project.videos):
            QMessageBox.information(self, "Nothing to export", "Add videos and label at least one behavior bout first.")
            return
        dialog = ExportDialog(self.project.export_defaults, self)
        if not dialog.exec():
            return
        dialog.apply(self.project.export_defaults)
        destination = Path(dialog.destination.text()).expanduser().resolve()
        overwrite = False
        if destination.exists():
            answer = QMessageBox.question(self, "Replace export?", f"{destination.name} already exists. Replace it only after the new export validates successfully?")
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        self._mark_dirty()
        progress = QProgressDialog("Preparing export…", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        def update(done: int, total: int, name: str) -> None:
            if progress.wasCanceled():
                raise InterruptedError("Export canceled by user.")
            progress.setLabelText(f"Writing {name}")
            progress.setValue(round(done / max(1, total) * 100))
            QApplication.processEvents()

        try:
            stats = export_project(
                self.project,
                destination,
                overwrite=overwrite,
                copy_raw_videos=True,
                progress=update,
            )
        except InterruptedError:
            self.statusBar().showMessage("Export canceled; no partial dataset was left behind.", 6000)
            return
        except Exception as error:
            QMessageBox.critical(self, "Export failed", str(error))
            return
        finally:
            progress.close()
        QMessageBox.information(
            self,
            "Export complete",
            f"Validated {stats['clips']} clips and copied {stats['raw_videos']} source "
            f"video(s) into data/raw_videos.\n\n{destination}",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._confirm_discard():
            self.media_player.stop()
            self.reader.close()
            event.accept()
        else:
            event.ignore()
