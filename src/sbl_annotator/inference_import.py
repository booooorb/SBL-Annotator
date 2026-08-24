from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .models import HardNegative, Project, VideoSource, intervals_overlap
from .sampling import frame_interval


@dataclass(slots=True)
class HardNegativeCandidate:
    video_id: str
    target_class: str
    start_frame: int
    end_frame_exclusive: int
    mean_probability: float
    positive_fraction: float
    result_video: str

    def accept(self) -> HardNegative:
        return HardNegative.create(
            self.video_id,
            self.target_class,
            self.start_frame,
            self.end_frame_exclusive,
            source="inference_false_positive",
            score=self.mean_probability,
        )


def _canonical(value: str | Path) -> str:
    return str(Path(value).expanduser().resolve()).casefold()


def _match_video(project: Project, result: dict[str, Any]) -> VideoSource | None:
    raw = str(result.get("video_path") or result.get("video") or result.get("source_video") or "")
    if raw:
        canonical = _canonical(raw)
        for video in project.videos:
            if _canonical(video.path) == canonical:
                return video
        filename = Path(raw).name.casefold()
        matches = [video for video in project.videos if Path(video.path).name.casefold() == filename]
        if len(matches) == 1:
            return matches[0]
        stem = Path(raw).stem.casefold()
        matches = [video for video in project.videos if Path(video.path).stem.casefold() == stem]
        if len(matches) == 1:
            return matches[0]
    frame_count = int(result.get("total_frames") or 0)
    fps = float(result.get("orig_fps") or 0)
    metadata_matches = [
        video
        for video in project.videos
        if video.frame_count == frame_count and abs(video.fps - fps) < 0.05
    ]
    return metadata_matches[0] if len(metadata_matches) == 1 else None


def _array_from_result(
    result: dict[str, Any], field: str, arrays: dict[str, np.ndarray] | None
) -> np.ndarray | None:
    inline = result.get(field)
    if inline is not None:
        return np.asarray(inline)
    references = result.get("_external_arrays", {})
    key = references.get(field)
    if key and arrays is not None:
        key = str(key)
        if key in arrays:
            return np.asarray(arrays[key])
        if key.endswith(".npy") and key[:-4] in arrays:
            return np.asarray(arrays[key[:-4]])
    return None


def import_candidates(
    project: Project,
    result_path: str | Path,
    *,
    target_class: str = "Slip",
    npz_path: str | Path | None = None,
    mean_threshold: float = 0.40,
    positive_fraction_threshold: float = 1 / 8,
    safety_margin_seconds: float = 0.10,
    min_separation_target_frames: int = 6,
    max_per_video: int = 18,
) -> tuple[list[HardNegativeCandidate], list[str]]:
    with Path(result_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    classes = list(payload.get("classes", []))
    if target_class not in classes:
        raise ValueError(f"Class {target_class!r} is absent from inference results.")
    class_index = classes.index(target_class)
    arrays: dict[str, np.ndarray] | None = None
    sidecar = Path(npz_path) if npz_path else None
    if sidecar is None and payload.get("external_array_store"):
        store = payload["external_array_store"]
        store_name = store.get("file") if isinstance(store, dict) else store
        candidate = Path(result_path).parent / str(store_name)
        if candidate.exists():
            sidecar = candidate
    if sidecar:
        with np.load(sidecar, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    settings = project.export_defaults
    candidates: list[HardNegativeCandidate] = []
    warnings: list[str] = []
    raw_results = payload.get("results", [])
    if isinstance(raw_results, dict):
        result_entries = []
        for result_video_path, value in raw_results.items():
            entry = dict(value)
            entry.setdefault("video_path", result_video_path)
            result_entries.append(entry)
    else:
        result_entries = list(raw_results)
    for result in result_entries:
        video = _match_video(project, result)
        result_name = str(
            result.get("video_path") or result.get("video") or result.get("source_video") or "unknown"
        )
        if video is None:
            warnings.append(f"Could not match inference video: {result_name}")
            continue
        probabilities = _array_from_result(result, "aggregated_frame_probs", arrays)
        if probabilities is None:
            warnings.append(f"No aggregated probabilities for: {result_name}")
            continue
        if probabilities.ndim != 2 or probabilities.shape[1] <= class_index:
            warnings.append(f"Invalid probability array for: {result_name}")
            continue
        interval = int(result.get("frame_interval") or frame_interval(video.fps, settings.target_fps))
        clip_length = settings.frames_per_clip
        safety = int(round(safety_margin_seconds * video.fps))
        possible: list[HardNegativeCandidate] = []
        maximum_target = max(0, (min(video.frame_count, probabilities.shape[0]) - 1) // interval)
        for target_start in range(max(0, maximum_target - clip_length + 2)):
            source_frames = [(target_start + offset) * interval for offset in range(clip_length)]
            if source_frames[-1] >= probabilities.shape[0]:
                break
            start, end = source_frames[0], source_frames[-1] + 1
            if any(
                intervals_overlap(
                    start,
                    end,
                    max(0, bout.start_frame - safety),
                    min(video.frame_count, bout.end_frame_exclusive + safety),
                )
                for bout in video.bouts
            ):
                continue
            values = probabilities[source_frames, class_index]
            finite = values[np.isfinite(values)]
            if not finite.size:
                continue
            mean = float(finite.mean())
            fraction = float(np.mean(finite >= 0.5))
            if mean >= mean_threshold and fraction >= positive_fraction_threshold:
                possible.append(
                    HardNegativeCandidate(
                        video.id, target_class, start, end, mean, fraction, result_name
                    )
                )
        possible.sort(key=lambda item: item.mean_probability, reverse=True)
        accepted: list[HardNegativeCandidate] = []
        minimum_source = min_separation_target_frames * interval
        for item in possible:
            if all(abs(item.start_frame - other.start_frame) >= minimum_source for other in accepted):
                accepted.append(item)
            if len(accepted) >= max_per_video:
                break
        candidates.extend(accepted)
    return candidates, warnings
