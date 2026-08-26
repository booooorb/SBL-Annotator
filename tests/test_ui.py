from __future__ import annotations

import pytest
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QDialog, QMessageBox

from sbl_annotator.models import VideoSource
from sbl_annotator.models import Bout, HardNegative, Project
from sbl_annotator.project_store import save_project
from sbl_annotator.sbl_project_merge import SBLMergeResult
from sbl_annotator.ui.main_window import MainWindow


@pytest.fixture
def window(qtbot):
    value = MainWindow()
    value._confirm_discard = lambda: True
    qtbot.addWidget(value)
    value.show()
    yield value
    value.dirty = False
    value.close()


def test_shortcuts_create_and_delete_bout(window, qtbot, monkeypatch) -> None:
    video = VideoSource("v1", "/missing/fixture.mp4", 60, 100, 64, 48)
    window.project.videos = [video]
    window.current_video_id = "v1"
    window.timeline.set_video(video)
    window.current_frame = 10
    window.activateWindow()
    window.setFocus()
    qtbot.keyClick(window, Qt.Key.Key_S)
    window.current_frame = 19
    qtbot.keyClick(window, Qt.Key.Key_E)
    assert [(item.start_frame, item.end_frame_exclusive) for item in video.bouts] == [(10, 20)]
    window._refresh_bouts()
    window.bout_list.setCurrentRow(0)
    qtbot.keyClick(window, Qt.Key.Key_Delete)
    assert not video.bouts


def test_compact_window_keeps_primary_controls_visible(window, qtbot) -> None:
    window.resize(1100, 720)
    qtbot.wait(40)

    assert window.video_panel.width() >= 250
    assert window.annotation_panel.width() >= 300
    assert window.seek_slider.width() >= 250
    assert window.remove_video_button.sizeHint().width() <= window.remove_video_button.width()
    assert window.snap_start_button.width() >= 110
    assert window.snap_end_button.width() >= 110
    assert window.timeline_scroll.widgetResizable()
    assert window.timeline.width() >= window.timeline_scroll.viewport().width()


def test_overlapping_bout_is_not_created(window, monkeypatch) -> None:
    video = VideoSource("v1", "/missing/fixture.mp4", 60, 100, 64, 48)
    window.project.videos = [video]
    window.current_video_id = "v1"
    window.current_frame = 10
    window.set_start()
    window.current_frame = 19
    window.set_end()
    monkeypatch.setattr("sbl_annotator.ui.main_window.QMessageBox.warning", lambda *args: None)
    window.pending_start = 15
    window.current_frame = 25
    window.set_end()
    assert len(video.bouts) == 1


def test_boundary_nudging_delete_and_undo(window) -> None:
    video = VideoSource("v1", "/missing/fixture.mp4", 60, 100, 64, 48)
    window.project.videos = [video]
    window.current_video_id = "v1"
    window.current_frame = 10
    window.set_start()
    window.current_frame = 19
    window.set_end()
    bout_id = video.bouts[0].id
    window.timeline.select_bout(bout_id)
    window._refresh_bouts()

    window.nudge_selected_boundary("start", 1)
    assert (video.bouts[0].start_frame, video.bouts[0].end_frame_exclusive) == (11, 20)
    window.delete_bout_by_id(bout_id)
    assert not video.bouts
    window.undo()
    restored = window.current_video
    assert restored is not None
    assert [(item.start_frame, item.end_frame_exclusive) for item in restored.bouts] == [(11, 20)]


def test_remove_video_keeps_source_file_and_can_be_undone(
    window, monkeypatch, tmp_path
) -> None:
    source = tmp_path / "mouse.mp4"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"mp4v"), 60, (64, 48)
    )
    assert writer.isOpened()
    for value in range(4):
        writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    writer.release()
    original_bytes = source.read_bytes()
    video = VideoSource("v1", str(source), 60, 100, 64, 48)
    video.bouts = [Bout("bout", "v1", "Slip", 10, 20)]
    video.hard_negatives = [
        HardNegative("hard", "v1", "Slip", 30, 40)
    ]
    window.project.videos = [video]
    window.current_video_id = "v1"
    prompt = {}

    def confirm(*args):
        prompt["text"] = args[2]
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(
        "sbl_annotator.ui.main_window.QMessageBox.question", confirm
    )

    window.remove_video()

    assert not window.project.videos
    assert source.read_bytes() == original_bytes
    assert "1 behavior bout(s)" in prompt["text"]
    assert "1 hard-negative region(s)" in prompt["text"]
    assert not window.remove_video_button.isEnabled()

    window.undo()
    assert [item.id for item in window.project.videos] == ["v1"]


def test_remove_video_cancel_preserves_project(window, monkeypatch) -> None:
    video = VideoSource("v1", "/missing/mouse.mp4", 60, 100, 64, 48)
    window.project.videos = [video]
    window.current_video_id = "v1"
    monkeypatch.setattr(
        "sbl_annotator.ui.main_window.QMessageBox.question",
        lambda *args: QMessageBox.StandardButton.No,
    )

    window.remove_video()

    assert window.project.videos == [video]


def test_selected_frame_fields_use_inclusive_end(window) -> None:
    video = VideoSource("v1", "/missing/fixture.mp4", 60, 100, 64, 48)
    window.project.videos = [video]
    window.current_video_id = "v1"
    window.current_frame = 10
    window.set_start()
    window.current_frame = 19
    window.set_end()
    bout_id = video.bouts[0].id
    window.timeline.select_bout(bout_id)
    window._refresh_bouts()
    assert window.selected_start.value() == 10
    assert window.selected_end.value() == 19
    window.selected_end.setValue(21)
    window._apply_selected_fields()
    assert video.bouts[0].end_frame_exclusive == 22


def test_precision_zoom_gives_multiple_pixels_per_source_frame(window) -> None:
    video = VideoSource("v1", "/missing/fixture.mp4", 240, 2_400, 64, 48)
    window.project.videos = [video]
    window.current_video_id = "v1"
    window.timeline.set_video(video)

    window.enable_precision_zoom()

    assert window.timeline.pixels_per_second == 1_920
    assert window.timeline.frame_to_x(101) - window.timeline.frame_to_x(100) == 8
    assert window.timeline_zoom_label.text() == "8.0 px/frame"


def test_selected_bout_boundaries_snap_to_player_cursor(window) -> None:
    video = VideoSource("v1", "/missing/fixture.mp4", 240, 100, 64, 48)
    video.bouts = [Bout("bout", "v1", "Slip", 10, 30)]
    window.project.videos = [video]
    window.current_video_id = "v1"
    window.timeline.set_video(video)
    window.timeline.select_bout("bout")

    window.current_frame = 15
    window.snap_selected_boundary("start")
    assert (video.bouts[0].start_frame, video.bouts[0].end_frame_exclusive) == (
        15,
        30,
    )

    window.current_frame = 20
    window.snap_selected_boundary("end")
    assert (video.bouts[0].start_frame, video.bouts[0].end_frame_exclusive) == (
        15,
        21,
    )


def test_cursor_snap_rejects_overlap(window) -> None:
    video = VideoSource("v1", "/missing/fixture.mp4", 240, 100, 64, 48)
    video.bouts = [
        Bout("first", "v1", "Slip", 10, 20),
        Bout("second", "v1", "Slip", 25, 35),
    ]
    window.project.videos = [video]
    window.current_video_id = "v1"
    window.timeline.set_video(video)
    window.timeline.select_bout("first")
    window.current_frame = 28

    window.snap_selected_boundary("end")

    assert (video.bouts[0].start_frame, video.bouts[0].end_frame_exclusive) == (
        10,
        20,
    )


def test_real_media_playback_starts_and_stops_responsively(window, qtbot, tmp_path) -> None:
    path = tmp_path / "preview.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 240, (160, 90))
    assert writer.isOpened()
    for index in range(480):
        frame = np.full((90, 160, 3), index % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    video = VideoSource("v1", str(path), 240, 480, 160, 90)
    window.project.videos = [video]
    window.current_video_id = "v1"
    window._open_current_video()

    window.toggle_play()
    qtbot.waitUntil(
        lambda: window.media_player.playbackState()
        == QMediaPlayer.PlaybackState.PlayingState,
        timeout=3000,
    )
    qtbot.wait(250)
    assert window.media_player.position() > 0
    assert window.current_frame > 0

    window.toggle_play()
    assert (
        window.media_player.playbackState()
        != QMediaPlayer.PlaybackState.PlayingState
    )
    stopped_frame = window.current_frame
    qtbot.wait(120)
    assert window.current_frame == stopped_frame


def test_merge_annotations_option_combines_project_files(
    window, monkeypatch, tmp_path
) -> None:
    base_video = VideoSource("base", "/a/mouse.mp4", 60, 100, 64, 48)
    base_video.bouts = [Bout("first", "base", "Slip", 10, 20)]
    window.project = Project(videos=[base_video])
    window.current_video_id = "base"
    imported_video = VideoSource("imported", "/b/mouse.mp4", 60, 100, 64, 48)
    imported_video.bouts = [Bout("second", "imported", "Slip", 40, 50)]
    imported_path = save_project(
        Project(videos=[imported_video]), tmp_path / "second.sbla.json"
    )
    monkeypatch.setattr(
        "sbl_annotator.ui.main_window.QFileDialog.getOpenFileNames",
        lambda *args: ([str(imported_path)], ""),
    )
    monkeypatch.setattr(
        "sbl_annotator.ui.main_window.QMessageBox.exec", lambda *args: 0
    )

    window.merge_annotation_projects()
    assert [
        (bout.start_frame, bout.end_frame_exclusive)
        for bout in window.project.videos[0].bouts
    ] == [(10, 20), (40, 50)]


def test_complete_sbl_project_merge_option_uses_selected_folders(
    window, monkeypatch, tmp_path
) -> None:
    first, second, destination = (
        tmp_path / "First",
        tmp_path / "Second",
        tmp_path / "Combined",
    )

    class Dialog:
        def __init__(self, parent=None):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def paths(self):
            return first, second, destination

    called = {}

    def merge(project_a, project_b, output, **options):
        called.update(
            project_a=project_a,
            project_b=project_b,
            output=output,
            options=options,
        )
        return SBLMergeResult(12, 2, 1, "First", "Second")

    monkeypatch.setattr(
        "sbl_annotator.ui.main_window.SBLProjectMergeDialog", Dialog
    )
    monkeypatch.setattr("sbl_annotator.ui.main_window.merge_sbl_projects", merge)
    monkeypatch.setattr(
        "sbl_annotator.ui.main_window.QMessageBox.information", lambda *args: None
    )

    window.merge_sbl_datasets()

    assert called["project_a"] == first
    assert called["project_b"] == second
    assert called["output"] == destination
    assert called["options"]["overwrite"] is False
    assert callable(called["options"]["progress"])
