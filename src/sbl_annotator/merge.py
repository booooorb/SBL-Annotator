from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

from .models import Project, VideoSource, intervals_overlap, new_id


@dataclass(slots=True)
class MergeConflict:
    video: str
    imported_class: str
    imported_start: int
    imported_end_exclusive: int
    existing_class: str
    existing_start: int
    existing_end_exclusive: int

    def describe(self) -> str:
        return (
            f"{self.video}: imported {self.imported_class} "
            f"[{self.imported_start}, {self.imported_end_exclusive}) overlaps "
            f"existing {self.existing_class} "
            f"[{self.existing_start}, {self.existing_end_exclusive})"
        )


@dataclass(slots=True)
class MergeReport:
    added_videos: int = 0
    added_classes: int = 0
    added_bouts: int = 0
    added_hard_negatives: int = 0
    duplicate_bouts: int = 0
    duplicate_hard_negatives: int = 0
    conflicts: list[MergeConflict] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return any(
            (
                self.added_videos,
                self.added_classes,
                self.added_bouts,
                self.added_hard_negatives,
            )
        )

    def summary(self) -> str:
        lines = [
            f"Added videos: {self.added_videos}",
            f"Added behavior classes: {self.added_classes}",
            f"Added Slip/behavior bouts: {self.added_bouts}",
            f"Added hard negatives: {self.added_hard_negatives}",
            f"Collapsed exact duplicates: {self.duplicate_bouts + self.duplicate_hard_negatives}",
            f"Skipped conflicts: {len(self.conflicts)}",
        ]
        return "\n".join(lines)

    def absorb(self, other: "MergeReport") -> None:
        self.added_videos += other.added_videos
        self.added_classes += other.added_classes
        self.added_bouts += other.added_bouts
        self.added_hard_negatives += other.added_hard_negatives
        self.duplicate_bouts += other.duplicate_bouts
        self.duplicate_hard_negatives += other.duplicate_hard_negatives
        self.conflicts.extend(other.conflicts)


def _canonical(path: str) -> str:
    return str(Path(path).expanduser().resolve()).casefold()


def _find_matching_video(project: Project, incoming: VideoSource) -> VideoSource | None:
    incoming_path = _canonical(incoming.path)
    for video in project.videos:
        if _canonical(video.path) == incoming_path:
            return video
    filename = Path(incoming.path).name.casefold()
    matches = [
        video
        for video in project.videos
        if Path(video.path).name.casefold() == filename
        and video.frame_count == incoming.frame_count
        and abs(video.fps - incoming.fps) < 0.05
    ]
    return matches[0] if len(matches) == 1 else None


def merge_projects(base: Project, incoming: Project) -> tuple[Project, MergeReport]:
    """Merge an annotation project without guessing through overlapping conflicts."""
    if base.background_class != incoming.background_class:
        raise ValueError(
            "Projects use different background classes: "
            f"{base.background_class!r} and {incoming.background_class!r}."
        )
    merged = Project.from_dict(copy.deepcopy(base.to_dict()))
    report = MergeReport()
    known_classes = set(merged.class_names())
    for definition in incoming.classes:
        if definition.name not in known_classes:
            merged.classes.insert(
                max(0, len(merged.classes) - 1), copy.deepcopy(definition)
            )
            known_classes.add(definition.name)
            report.added_classes += 1

    used_video_ids = {video.id for video in merged.videos}
    used_bout_ids = {bout.id for video in merged.videos for bout in video.bouts}
    used_hard_ids = {
        item.id for video in merged.videos for item in video.hard_negatives
    }
    for incoming_video in incoming.videos:
        target = _find_matching_video(merged, incoming_video)
        if target is None:
            added = copy.deepcopy(incoming_video)
            if added.id in used_video_ids:
                added.id = new_id("video")
            used_video_ids.add(added.id)
            for bout in added.bouts:
                bout.video_id = added.id
                if bout.id in used_bout_ids:
                    bout.id = new_id("bout")
                used_bout_ids.add(bout.id)
            for item in added.hard_negatives:
                item.video_id = added.id
                if item.id in used_hard_ids:
                    item.id = new_id("hardneg")
                used_hard_ids.add(item.id)
            merged.videos.append(added)
            report.added_videos += 1
            report.added_bouts += len(added.bouts)
            report.added_hard_negatives += len(added.hard_negatives)
            continue

        for imported in incoming_video.bouts:
            exact = next(
                (
                    existing
                    for existing in target.bouts
                    if existing.class_name == imported.class_name
                    and existing.start_frame == imported.start_frame
                    and existing.end_frame_exclusive == imported.end_frame_exclusive
                ),
                None,
            )
            if exact:
                report.duplicate_bouts += 1
                continue
            overlapping = next(
                (
                    existing
                    for existing in target.bouts
                    if intervals_overlap(
                        existing.start_frame,
                        existing.end_frame_exclusive,
                        imported.start_frame,
                        imported.end_frame_exclusive,
                    )
                ),
                None,
            )
            if overlapping:
                report.conflicts.append(
                    MergeConflict(
                        target.filename,
                        imported.class_name,
                        imported.start_frame,
                        imported.end_frame_exclusive,
                        overlapping.class_name,
                        overlapping.start_frame,
                        overlapping.end_frame_exclusive,
                    )
                )
                continue
            added_bout = copy.deepcopy(imported)
            added_bout.video_id = target.id
            if added_bout.id in used_bout_ids:
                added_bout.id = new_id("bout")
            used_bout_ids.add(added_bout.id)
            target.bouts.append(added_bout)
            report.added_bouts += 1

        for imported in incoming_video.hard_negatives:
            key = (
                imported.target_class,
                imported.start_frame,
                imported.end_frame_exclusive,
            )
            if any(
                (
                    existing.target_class,
                    existing.start_frame,
                    existing.end_frame_exclusive,
                )
                == key
                for existing in target.hard_negatives
            ):
                report.duplicate_hard_negatives += 1
                continue
            if any(
                intervals_overlap(
                    bout.start_frame,
                    bout.end_frame_exclusive,
                    imported.start_frame,
                    imported.end_frame_exclusive,
                )
                for bout in target.bouts
            ):
                # A background hard negative cannot overwrite a behavior bout.
                continue
            added_hard = copy.deepcopy(imported)
            added_hard.video_id = target.id
            if added_hard.id in used_hard_ids:
                added_hard.id = new_id("hardneg")
            used_hard_ids.add(added_hard.id)
            target.hard_negatives.append(added_hard)
            report.added_hard_negatives += 1

        target.bouts.sort(key=lambda item: (item.start_frame, item.end_frame_exclusive))
        target.hard_negatives.sort(
            key=lambda item: (item.start_frame, item.end_frame_exclusive)
        )

    errors = merged.validate()
    if errors:
        raise ValueError("Merged project is invalid:\n" + "\n".join(errors))
    return merged, report
