from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from .models import Bout, ExportSettings, Project, VideoSource


@dataclass(slots=True)
class ExportWindow:
    video_id: str
    target_start: int
    source_start: int
    source_frames: list[int]
    frame_labels: list[str]
    primary_label: str
    window_kind: str
    boundary_type: str | None = None
    boundary_position: int | None = None
    bout_ids: list[str] = field(default_factory=list)
    hard_negative_ids: list[str] = field(default_factory=list)


def frame_interval(source_fps: float, target_fps: float) -> int:
    """Match SBL's observable FPS sampling rule."""
    return max(1, int(round(float(source_fps) / float(target_fps))))


def sampled_source_frames(target_start: int, clip_length: int, interval: int) -> list[int]:
    return [(target_start + offset) * interval for offset in range(clip_length)]


def class_at_source_frame(project: Project, video: VideoSource, source_frame: int) -> str:
    for bout in video.bouts:
        if bout.start_frame <= source_frame < bout.end_frame_exclusive:
            return bout.class_name
    return project.background_class


def primary_label(frame_labels: Iterable[str], background_class: str) -> str:
    counts = Counter(frame_labels)
    if not counts:
        return background_class
    maximum = max(counts.values())
    tied = [name for name, count in counts.items() if count == maximum]
    non_background = sorted(name for name in tied if name != background_class)
    if non_background:
        return non_background[0]
    return sorted(tied)[0]


def first_sample_on_or_after(source_frame: int, interval: int) -> int:
    return int(math.ceil(source_frame / interval))


def _window(
    project: Project,
    video: VideoSource,
    target_start: int,
    kind: str,
    *,
    boundary_type: str | None = None,
    boundary_position: int | None = None,
    bout_ids: list[str] | None = None,
    hard_negative_ids: list[str] | None = None,
) -> ExportWindow | None:
    settings = project.export_defaults
    interval = frame_interval(video.fps, settings.target_fps)
    frames = sampled_source_frames(target_start, settings.frames_per_clip, interval)
    if target_start < 0 or frames[-1] >= video.frame_count:
        return None
    labels = [class_at_source_frame(project, video, index) for index in frames]
    return ExportWindow(
        video_id=video.id,
        target_start=target_start,
        source_start=frames[0],
        source_frames=frames,
        frame_labels=labels,
        primary_label=primary_label(labels, project.background_class),
        window_kind=kind,
        boundary_type=boundary_type,
        boundary_position=boundary_position,
        bout_ids=bout_ids or [],
        hard_negative_ids=hard_negative_ids or [],
    )


def _boundary_windows(project: Project, video: VideoSource) -> list[ExportWindow]:
    settings = project.export_defaults
    interval = frame_interval(video.fps, settings.target_fps)
    windows: list[ExportWindow] = []
    for bout in video.bouts:
        transitions = (
            ("onset", first_sample_on_or_after(bout.start_frame, interval)),
            ("offset", first_sample_on_or_after(bout.end_frame_exclusive, interval)),
        )
        for boundary_type, first_after in transitions:
            for position in settings.boundary_positions:
                item = _window(
                    project,
                    video,
                    first_after - position,
                    "boundary",
                    boundary_type=boundary_type,
                    boundary_position=position,
                    bout_ids=[bout.id],
                )
                if item is not None:
                    windows.append(item)
    return windows


def _centered_positive_windows(project: Project, video: VideoSource) -> list[ExportWindow]:
    settings = project.export_defaults
    interval = frame_interval(video.fps, settings.target_fps)
    clip_length = settings.frames_per_clip
    windows: list[ExportWindow] = []
    for bout in video.bouts:
        first_target = first_sample_on_or_after(bout.start_frame, interval)
        last_target = (bout.end_frame_exclusive - 1) // interval
        center = (first_target + last_target) // 2
        base = center - (clip_length // 2)
        count = max(1, settings.centered_positive_windows)
        offsets = [index - (count // 2) for index in range(count)]
        for offset in offsets:
            item = _window(
                project,
                video,
                base + offset,
                "positive_center",
                bout_ids=[bout.id],
            )
            if item is None:
                continue
            behavior_count = sum(label == bout.class_name for label in item.frame_labels)
            if behavior_count >= math.ceil(clip_length * 0.625):
                windows.append(item)
    return windows


def _hard_negative_windows(project: Project, video: VideoSource) -> list[ExportWindow]:
    settings = project.export_defaults
    interval = frame_interval(video.fps, settings.target_fps)
    clip_length = settings.frames_per_clip
    windows: list[ExportWindow] = []
    margin = int(round(settings.hard_negative_margin_seconds * video.fps))
    for hard_negative in video.hard_negatives:
        first = first_sample_on_or_after(hard_negative.start_frame, interval)
        last = (hard_negative.end_frame_exclusive - 1) // interval
        start = ((first + last) // 2) - clip_length // 2
        item = _window(
            project,
            video,
            start,
            "hard_negative",
            hard_negative_ids=[hard_negative.id],
        )
        if (
            item
            and all(label == project.background_class for label in item.frame_labels)
            and not any(
                item.source_start < bout.end_frame_exclusive + margin
                and bout.start_frame - margin < item.source_frames[-1] + 1
                for bout in video.bouts
            )
        ):
            windows.append(item)
    return windows


def _normal_candidates(project: Project, video: VideoSource) -> list[int]:
    settings = project.export_defaults
    interval = frame_interval(video.fps, settings.target_fps)
    clip_length = settings.frames_per_clip
    maximum = ((video.frame_count - 1) // interval) - clip_length + 1
    margin = int(round(settings.normal_margin_seconds * video.fps))
    candidates: list[int] = []
    for start in range(max(0, maximum + 1)):
        source_frames = sampled_source_frames(start, clip_length, interval)
        window_start, window_end = source_frames[0], source_frames[-1] + 1
        if any(
            window_start < bout.end_frame_exclusive + margin
            and bout.start_frame - margin < window_end
            for bout in video.bouts
        ):
            continue
        candidates.append(start)
    return candidates


def plan_export_windows(project: Project) -> list[ExportWindow]:
    """Build a deterministic, deduplicated V3-style clip plan."""
    rng = random.Random(project.export_defaults.random_seed)
    all_windows: list[ExportWindow] = []
    for video in project.videos:
        boundary_windows = _boundary_windows(project, video)
        centered_windows = _centered_positive_windows(project, video)
        hard_negative_windows = _hard_negative_windows(project, video)
        essential = boundary_windows + centered_windows + hard_negative_windows
        dedup: dict[int, ExportWindow] = {}
        priority = {"hard_negative": 4, "boundary": 3, "positive_center": 2, "normal": 1}
        for item in essential:
            previous = dedup.get(item.target_start)
            if previous is None:
                dedup[item.target_start] = item
            else:
                previous.bout_ids = sorted(set(previous.bout_ids + item.bout_ids))
                previous.hard_negative_ids = sorted(
                    set(previous.hard_negative_ids + item.hard_negative_ids)
                )
                if priority[item.window_kind] > priority[previous.window_kind]:
                    item.bout_ids = previous.bout_ids
                    item.hard_negative_ids = previous.hard_negative_ids
                    dedup[item.target_start] = item
        # V3's 2:1 No-slip ratio is based on the three centered Slip windows,
        # even when one shares a start with a boundary window and is deduplicated.
        positive_count = len(
            {
                item.target_start
                for item in centered_windows
                if item.primary_label != project.background_class
            }
        )
        requested_normal = int(
            round(positive_count * project.export_defaults.normal_to_positive_ratio)
        )
        normal_candidates = [
            start for start in _normal_candidates(project, video) if start not in dedup
        ]
        rng.shuffle(normal_candidates)
        chosen: list[int] = []
        minimum_separation = project.export_defaults.frames_per_clip
        for start in normal_candidates:
            if all(abs(start - existing) >= minimum_separation for existing in chosen):
                chosen.append(start)
            if len(chosen) >= requested_normal:
                break
        for start in chosen:
            item = _window(project, video, start, "normal")
            if item is not None:
                dedup[start] = item
        all_windows.extend(sorted(dedup.values(), key=lambda item: item.target_start))
    return all_windows
