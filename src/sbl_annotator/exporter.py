from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import cv2
import yaml

from .models import Project
from .sampling import ExportWindow, frame_interval, plan_export_windows


ProgressCallback = Callable[[int, int, str], None]


def _safe_video_names(project: Project) -> dict[str, str]:
    counts: Counter[str] = Counter()
    result: dict[str, str] = {}
    for video in project.videos:
        base = Path(video.path).stem.replace("/", "_").replace("\\", "_") or "video"
        counts[base] += 1
        suffix = "" if counts[base] == 1 else f"_{counts[base]:02d}"
        result[video.id] = base + suffix
    return result


def _write_clip(source_path: str, destination: Path, window: ExportWindow, fps: float) -> None:
    capture = cv2.VideoCapture(source_path)
    writer: cv2.VideoWriter | None = None
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open {source_path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, window.source_start)
        frames = []
        interval = window.source_frames[1] - window.source_frames[0] if len(window.source_frames) > 1 else 1
        source_index = window.source_start
        wanted = set(window.source_frames)
        final_source = window.source_frames[-1]
        while source_index <= final_source:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"Could not decode source frame {source_index} from {source_path}")
            if source_index in wanted:
                frames.append(frame)
            source_index += 1
        if len(frames) != len(window.source_frames):
            raise ValueError(f"Expected {len(window.source_frames)} frames, decoded {len(frames)}")
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(destination), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
        )
        if not writer.isOpened():
            raise ValueError(f"Could not create clip: {destination}")
        for frame in frames:
            writer.write(frame)
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def _config(project: Project) -> dict:
    settings = project.export_defaults
    return {
        "data_dir": "data",
        "raw_videos_dir": "data/raw_videos",
        "clips_dir": "data/clips",
        "annotations_dir": "data/annotations",
        "models_dir": "models",
        "annotation_file": "data/annotations/annotations.json",
        "experiment_name": project.name,
        "default_target_fps": settings.target_fps,
        "default_clip_length": settings.frames_per_clip,
        "default_step_frames": 1,
        "resolution": 288,
        "model_input_size": [288, 288],
        "sbl_annotator": {
            "independent_compatible_tool": True,
            "project_version": project.version,
            "export_profile": "v3_precise",
            "label_policy": "exact behavior bouts; all other source frames are background",
            "sampling": "round(source_fps / target_fps)",
            "random_seed": settings.random_seed,
        },
    }


def validate_export(root: Path, project: Project) -> dict[str, int]:
    annotation_path = root / "data" / "annotations" / "annotations.json"
    with annotation_path.open("r", encoding="utf-8") as handle:
        annotations = json.load(handle)
    clips = annotations.get("clips", [])
    errors: list[str] = []
    ids = [item.get("id") for item in clips]
    if len(ids) != len(set(ids)):
        errors.append("Clip IDs are not unique.")
    if annotations.get("classes") != project.class_names():
        errors.append("Exported classes do not match the project.")
    physical = list((root / "data" / "clips").glob("*/*.mp4"))
    if len(physical) != len(clips):
        errors.append(f"Found {len(physical)} clips but {len(clips)} annotations.")
    for item in clips:
        clip_path = root / "data" / "clips" / Path(item["id"])
        if not clip_path.is_file():
            errors.append(f"Missing clip {item['id']}.")
            continue
        if len(item.get("frame_labels", [])) != project.export_defaults.frames_per_clip:
            errors.append(f"Wrong frame-label count for {item['id']}.")
        capture = cv2.VideoCapture(str(clip_path))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        finally:
            capture.release()
        if count != project.export_defaults.frames_per_clip:
            errors.append(f"Wrong physical frame count for {item['id']}: {count}.")
        if abs(fps - project.export_defaults.target_fps) > 0.05:
            errors.append(f"Wrong FPS for {item['id']}: {fps}.")
        if "\\" in item["id"]:
            errors.append(f"Non-portable path in {item['id']}.")
    if errors:
        raise ValueError("Export validation failed:\n" + "\n".join(errors))
    return {"clips": len(clips), "videos": len(project.videos)}


def export_project(
    project: Project,
    destination: str | Path,
    *,
    overwrite: bool = False,
    copy_raw_videos: bool | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, int]:
    errors = project.validate()
    if errors:
        raise ValueError("Cannot export invalid project:\n" + "\n".join(errors))
    destination = Path(destination).expanduser().resolve()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        clips_root = staging / "data" / "clips"
        annotations_root = staging / "data" / "annotations"
        raw_root = staging / "data" / "raw_videos"
        models_root = staging / "models" / "behavior_heads"
        for folder in (clips_root, annotations_root, raw_root, models_root):
            folder.mkdir(parents=True, exist_ok=True)
        with (staging / "config.yaml").open("w", encoding="utf-8", newline="\n") as handle:
            yaml.safe_dump(_config(project), handle, sort_keys=False, allow_unicode=True)

        names = _safe_video_names(project)
        windows = plan_export_windows(project)
        by_video: dict[str, list[ExportWindow]] = defaultdict(list)
        for item in windows:
            by_video[item.video_id].append(item)
        annotations: list[dict] = []
        audit: list[dict] = []
        manifest_rows: list[dict] = []
        total = len(windows)
        done = 0
        for video in project.videos:
            output_name = names[video.id]
            video_clip_root = clips_root / output_name
            video_clip_root.mkdir(parents=True, exist_ok=True)
            interval = frame_interval(video.fps, project.export_defaults.target_fps)
            for ordinal, window in enumerate(by_video[video.id]):
                filename = f"clip_{window.target_start:06d}_{ordinal:05d}.mp4"
                relative_id = f"{output_name}/{filename}"
                output_path = video_clip_root / filename
                _write_clip(
                    video.path, output_path, window, project.export_defaults.target_fps
                )
                metadata = {
                    "source_video": output_name,
                    "source_video_path": Path(video.path).as_posix(),
                    "bulk_extracted": True,
                    "sub_start_frame": window.target_start,
                    "clip_name": filename,
                    "generated_by": "SBL Annotator 0.1.0",
                    "window_kind": window.window_kind,
                    "source_start_frame": window.source_start,
                    "sampled_source_frames": window.source_frames,
                    "source_fps": video.fps,
                    "target_fps": project.export_defaults.target_fps,
                    "frame_interval": interval,
                    "boundary_type": window.boundary_type,
                    "boundary_position": window.boundary_position,
                    "bout_ids": window.bout_ids,
                    "hard_negative_ids": window.hard_negative_ids,
                    "hard_negative_for_classes": sorted(
                        {
                            hard.target_class
                            for hard in video.hard_negatives
                            if hard.id in window.hard_negative_ids
                        }
                    ),
                }
                annotation = {
                    "id": relative_id,
                    "label": window.primary_label,
                    "labels": [window.primary_label],
                    "meta": metadata,
                    "frame_labels": window.frame_labels,
                }
                annotations.append(annotation)
                record = {
                    "id": relative_id,
                    "primary_label": window.primary_label,
                    "frame_labels": window.frame_labels,
                    **metadata,
                }
                audit.append(record)
                manifest_rows.append(
                    {
                        "id": relative_id,
                        "primary_label": window.primary_label,
                        "window_kind": window.window_kind,
                        "target_start": window.target_start,
                        "source_start": window.source_start,
                        "source_frames": ";".join(map(str, window.source_frames)),
                        "frame_labels": ";".join(window.frame_labels),
                        "boundary_type": window.boundary_type or "",
                        "boundary_position": window.boundary_position or "",
                        "bout_ids": ";".join(window.bout_ids),
                        "hard_negative_ids": ";".join(window.hard_negative_ids),
                    }
                )
                done += 1
                if progress:
                    progress(done, total, relative_id)

            should_copy = (
                project.export_defaults.copy_raw_videos
                if copy_raw_videos is None
                else copy_raw_videos
            )
            if should_copy:
                suffix = Path(video.path).suffix.lower() or ".mp4"
                shutil.copy2(video.path, raw_root / f"{output_name}{suffix}")

        annotation_payload = {"classes": project.class_names(), "clips": annotations}
        with (annotations_root / "annotations.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(annotation_payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        with (annotations_root / "export_audit.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(
                {
                    "tool": "SBL Annotator",
                    "independent_sbl_compatible_tool": True,
                    "export_profile": "v3_precise",
                    "label_policy": {
                        "behavior": "exact source-frame bout intervals",
                        "background": "every source frame outside a behavior bout",
                        "mixed_clips": "frame labels are never promoted from the primary clip label",
                        "primary_tie": "prefer a non-background class",
                    },
                    "settings": project.to_dict()["export_defaults"],
                    "records": audit,
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")
        fieldnames = list(manifest_rows[0]) if manifest_rows else ["id"]
        with (annotations_root / "manifest.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)

        stats = validate_export(staging, project)
        if destination.exists():
            backup = destination.with_name(f".{destination.name}.previous")
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(destination, backup)
            try:
                os.replace(staging, destination)
            except Exception:
                os.replace(backup, destination)
                raise
            shutil.rmtree(backup)
        else:
            os.replace(staging, destination)
        return stats
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
