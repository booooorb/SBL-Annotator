from __future__ import annotations

import pytest

from sbl_annotator.merge import merge_projects
from sbl_annotator.models import (
    Bout,
    ClassDefinition,
    HardNegative,
    Project,
    VideoSource,
)


def source(video_id: str, path: str) -> VideoSource:
    return VideoSource(video_id, path, 239.76, 1_000, 640, 480)


def test_merge_matches_moved_video_and_combines_non_overlapping_bouts() -> None:
    base_video = source("base", "/first/location/mouse.mp4")
    base_video.bouts = [Bout("b1", "base", "Slip", 10, 20)]
    base = Project(videos=[base_video])

    imported_video = source("imported", "/moved/location/mouse.mp4")
    imported_video.bouts = [
        Bout("duplicate", "imported", "Slip", 10, 20),
        Bout("new", "imported", "Slip", 40, 55),
    ]
    imported_video.hard_negatives = [
        HardNegative("hn", "imported", "Slip", 80, 100)
    ]
    incoming = Project(videos=[imported_video])

    merged, report = merge_projects(base, incoming)
    assert len(merged.videos) == 1
    assert [(b.start_frame, b.end_frame_exclusive) for b in merged.videos[0].bouts] == [
        (10, 20),
        (40, 55),
    ]
    assert report.added_bouts == 1
    assert report.duplicate_bouts == 1
    assert report.added_hard_negatives == 1
    assert not report.conflicts


def test_merge_skips_overlapping_conflict_and_preserves_current_bout() -> None:
    base_video = source("base", "/a/mouse.mp4")
    base_video.bouts = [Bout("current", "base", "Slip", 10, 30)]
    imported_video = source("other", "/b/mouse.mp4")
    imported_video.bouts = [Bout("changed", "other", "Slip", 20, 40)]

    merged, report = merge_projects(
        Project(videos=[base_video]), Project(videos=[imported_video])
    )
    assert [(b.start_frame, b.end_frame_exclusive) for b in merged.videos[0].bouts] == [
        (10, 30)
    ]
    assert len(report.conflicts) == 1
    assert "overlaps" in report.conflicts[0].describe()


def test_merge_adds_classes_and_unmatched_video_without_id_collisions() -> None:
    base_video = source("shared", "/a/first.mp4")
    base = Project(videos=[base_video])
    imported_video = source("shared", "/b/second.mp4")
    imported_video.bouts = [Bout("bout", "shared", "Jump", 50, 70)]
    incoming = Project(
        classes=[
            ClassDefinition("Slip", "#f59e0b"),
            ClassDefinition("Jump", "#22c55e"),
            ClassDefinition("No slip", "#64748b", is_background=True),
        ],
        videos=[imported_video],
    )

    merged, report = merge_projects(base, incoming)
    assert len(merged.videos) == 2
    assert len({video.id for video in merged.videos}) == 2
    added = next(video for video in merged.videos if video.filename == "second.mp4")
    assert added.bouts[0].video_id == added.id
    assert "Jump" in merged.class_names()
    assert report.added_videos == 1
    assert report.added_classes == 1


def test_merge_rejects_different_background_classes() -> None:
    incoming = Project(
        classes=[
            ClassDefinition("Slip", "#f59e0b"),
            ClassDefinition("Background", "#64748b", is_background=True),
        ],
        background_class="Background",
    )
    with pytest.raises(ValueError, match="different background"):
        merge_projects(Project(), incoming)

