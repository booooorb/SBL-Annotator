from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4


PROJECT_VERSION = 1


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


@dataclass(slots=True)
class ClassDefinition:
    name: str
    color: str
    is_background: bool = False

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ClassDefinition":
        return cls(**value)


@dataclass(slots=True)
class Bout:
    id: str
    video_id: str
    class_name: str
    start_frame: int
    end_frame_exclusive: int
    source: str = "manual"

    @classmethod
    def create(
        cls, video_id: str, class_name: str, start_frame: int, end_frame_exclusive: int
    ) -> "Bout":
        return cls(new_id("bout"), video_id, class_name, start_frame, end_frame_exclusive)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Bout":
        return cls(**value)


@dataclass(slots=True)
class HardNegative:
    id: str
    video_id: str
    target_class: str
    start_frame: int
    end_frame_exclusive: int
    source: str = "manual"
    score: float | None = None

    @classmethod
    def create(
        cls,
        video_id: str,
        target_class: str,
        start_frame: int,
        end_frame_exclusive: int,
        *,
        source: str = "manual",
        score: float | None = None,
    ) -> "HardNegative":
        return cls(
            new_id("hardneg"),
            video_id,
            target_class,
            start_frame,
            end_frame_exclusive,
            source,
            score,
        )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "HardNegative":
        return cls(**value)


@dataclass(slots=True)
class VideoSource:
    id: str
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    bouts: list[Bout] = field(default_factory=list)
    hard_negatives: list[HardNegative] = field(default_factory=list)
    variable_frame_rate_warning: bool = False

    @property
    def filename(self) -> str:
        return Path(self.path).name

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "VideoSource":
        value = dict(value)
        value["bouts"] = [Bout.from_dict(item) for item in value.get("bouts", [])]
        value["hard_negatives"] = [
            HardNegative.from_dict(item) for item in value.get("hard_negatives", [])
        ]
        return cls(**value)


@dataclass(slots=True)
class ExportSettings:
    target_fps: float = 60.0
    frames_per_clip: int = 8
    boundary_positions: list[int] = field(default_factory=lambda: list(range(1, 8)))
    centered_positive_windows: int = 3
    normal_to_positive_ratio: float = 2.0
    normal_margin_seconds: float = 0.25
    hard_negative_margin_seconds: float = 0.10
    hard_negative_min_separation: int = 6
    random_seed: int = 42
    copy_raw_videos: bool = False

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "ExportSettings":
        return cls(**(value or {}))


@dataclass(slots=True)
class Project:
    name: str = "Untitled project"
    version: int = PROJECT_VERSION
    classes: list[ClassDefinition] = field(
        default_factory=lambda: [
            ClassDefinition("Slip", "#f59e0b"),
            ClassDefinition("No slip", "#64748b", is_background=True),
        ]
    )
    background_class: str = "No slip"
    videos: list[VideoSource] = field(default_factory=list)
    export_defaults: ExportSettings = field(default_factory=ExportSettings)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Project":
        return cls(
            name=value.get("name", "Untitled project"),
            version=int(value.get("version", PROJECT_VERSION)),
            classes=[ClassDefinition.from_dict(item) for item in value.get("classes", [])],
            background_class=value.get("background_class", "No slip"),
            videos=[VideoSource.from_dict(item) for item in value.get("videos", [])],
            export_defaults=ExportSettings.from_dict(value.get("export_defaults")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def video(self, video_id: str) -> VideoSource:
        for video in self.videos:
            if video.id == video_id:
                return video
        raise KeyError(video_id)

    def class_names(self) -> list[str]:
        return [item.name for item in self.classes]

    def behavior_classes(self) -> list[str]:
        return [item.name for item in self.classes if item.name != self.background_class]

    def validate(self) -> list[str]:
        errors: list[str] = []
        names = self.class_names()
        if len(names) != len(set(names)):
            errors.append("Class names must be unique.")
        if self.background_class not in names:
            errors.append("The background class is not defined.")
        backgrounds = [item for item in self.classes if item.is_background]
        if len(backgrounds) != 1 or backgrounds[0].name != self.background_class:
            errors.append("Exactly one class must be the configured background class.")
        video_ids = [item.id for item in self.videos]
        if len(video_ids) != len(set(video_ids)):
            errors.append("Video IDs must be unique.")
        for video in self.videos:
            errors.extend(validate_video(video, names, self.background_class))
        settings = self.export_defaults
        if settings.target_fps <= 0:
            errors.append("Target FPS must be positive.")
        if settings.frames_per_clip < 2:
            errors.append("Frames per clip must be at least 2.")
        if any(not 0 < pos < settings.frames_per_clip for pos in settings.boundary_positions):
            errors.append("Boundary positions must fall inside the clip.")
        return errors


def intervals_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Return true for intersecting half-open intervals; adjacent intervals are valid."""
    return start_a < end_b and start_b < end_a


def validate_interval(start: int, end_exclusive: int, frame_count: int) -> str | None:
    if start < 0:
        return "Start frame cannot be negative."
    if end_exclusive <= start:
        return "End frame must be after the start frame."
    if end_exclusive > frame_count:
        return "End frame is past the end of the video."
    return None


def validate_video(
    video: VideoSource, class_names: Iterable[str], background_class: str
) -> list[str]:
    errors: list[str] = []
    allowed = set(class_names)
    if video.fps <= 0 or video.frame_count <= 0:
        errors.append(f"{video.filename}: invalid video metadata.")
    ordered = sorted(video.bouts, key=lambda item: (item.start_frame, item.end_frame_exclusive))
    for bout in ordered:
        issue = validate_interval(bout.start_frame, bout.end_frame_exclusive, video.frame_count)
        if issue:
            errors.append(f"{video.filename}: {issue}")
        if bout.class_name == background_class or bout.class_name not in allowed:
            errors.append(f"{video.filename}: invalid behavior class {bout.class_name!r}.")
    for left, right in zip(ordered, ordered[1:]):
        if intervals_overlap(
            left.start_frame,
            left.end_frame_exclusive,
            right.start_frame,
            right.end_frame_exclusive,
        ):
            errors.append(f"{video.filename}: behavior bouts overlap.")
    for item in video.hard_negatives:
        issue = validate_interval(item.start_frame, item.end_frame_exclusive, video.frame_count)
        if issue:
            errors.append(f"{video.filename}: hard negative: {issue}")
        if item.target_class not in allowed or item.target_class == background_class:
            errors.append(f"{video.filename}: invalid hard-negative target.")
    return errors

