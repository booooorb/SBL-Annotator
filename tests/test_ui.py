from __future__ import annotations

import pytest
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QDialog

from sbl_annotator.models import VideoSource
from sbl_annotator.models import Bout, Project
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
