from __future__ import annotations

from collections import defaultdict

from sbl_annotator.models import Bout, Project, VideoSource
from sbl_annotator.sampling import frame_interval, plan_export_windows


def make_project() -> Project:
    video = VideoSource("v1", "/tmp/numbered.mp4", 239.76, 1_200, 64, 48)
    video.bouts = [Bout("bout1", "v1", "Slip", 400, 560)]
    return Project(videos=[video])


def test_239_76_to_60_uses_interval_four() -> None:
    assert frame_interval(239.76, 60) == 4


def test_every_boundary_position_and_exact_source_frames() -> None:
    project = make_project()
    windows = plan_export_windows(project)
    seen = defaultdict(set)
    for item in windows:
        if item.window_kind == "boundary":
            seen[item.boundary_type].add(item.boundary_position)
        assert item.source_frames == [
            (item.target_start + offset) * 4 for offset in range(8)
        ]
    assert seen["onset"] == set(range(1, 8))
    assert seen["offset"] == set(range(1, 8))


def test_windows_are_deduplicated_and_labels_never_disagree() -> None:
    project = make_project()
    windows = plan_export_windows(project)
    starts = [item.target_start for item in windows]
    assert len(starts) == len(set(starts))
    labels_by_source = {}
    for item in windows:
        for source_frame, label in zip(item.source_frames, item.frame_labels):
            if source_frame in labels_by_source:
                assert labels_by_source[source_frame] == label
            labels_by_source[source_frame] = label


def test_normal_sampling_is_deterministic() -> None:
    first = [(w.video_id, w.target_start, w.window_kind) for w in plan_export_windows(make_project())]
    second = [(w.video_id, w.target_start, w.window_kind) for w in plan_export_windows(make_project())]
    assert first == second


def test_v3_no_slip_ratio_uses_centered_slip_windows() -> None:
    project = make_project()
    windows = plan_export_windows(project)
    centered_starts = {
        item.target_start
        for item in windows
        if item.window_kind == "positive_center" and item.primary_label == "Slip"
    }
    # A centered window may be represented by a higher-priority boundary record,
    # so the successful V3 default is three requested centered examples and six
    # ordinary No-slip windows for this single long bout.
    normal_count = sum(item.window_kind == "normal" for item in windows)
    assert len(centered_starts) <= 3
    assert normal_count == 6
