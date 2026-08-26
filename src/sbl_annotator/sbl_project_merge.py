from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable

import cv2
import yaml


ProgressCallback = Callable[[int, int, str], None]

_CONFIG_IDENTITY_KEYS = {
    "data_dir",
    "raw_videos_dir",
    "clips_dir",
    "annotations_dir",
    "models_dir",
    "backbone_dir",
    "annotation_file",
    "experiments_dir",
    "experiment_name",
    "experiment_path",
    "config_path",
    # Export provenance describes the tool that produced a dataset, not the
    # data/model contract required to combine it with another SBL project.
    "sbl_annotator",
    "sbl_dataset_merge",
}

_DYNAMIC_CONFIG_PATHS = {
    ("last_training", "pretrained_path"),
    ("last_training", "output_path"),
}


@dataclass(slots=True)
class SBLProject:
    root: Path
    config: dict
    classes: list[str]
    clips: list[dict]
    clips_root: Path
    raw_root: Path
    clip_length: int
    target_fps: float


@dataclass(slots=True)
class SBLMergeResult:
    clips: int
    duplicate_clips_skipped: int
    raw_videos: int
    project_a: str
    project_b: str


def _normal_clip_id(value: str) -> str:
    normalized = str(value or "").replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    for prefix in ("data/clips/", "clips/"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe or empty clip ID: {value!r}")
    return path.as_posix()


def _flatten(value, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key in sorted(value):
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(value[key], name))
        return result
    if isinstance(value, list):
        return {prefix: tuple(value)}
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {prefix: value}


def _comparable_config(config: dict) -> dict:
    comparable = copy.deepcopy(
        {key: value for key, value in config.items() if key not in _CONFIG_IDENTITY_KEYS}
    )
    last_training = comparable.get("last_training")
    if isinstance(last_training, dict):
        # These are machine/run locations, not hyperparameters. All other stored
        # training choices must match before two datasets may be combined.
        last_training.pop("pretrained_path", None)
        last_training.pop("output_path", None)
    return comparable


def _config_mismatches(first: dict, second: dict) -> list[str]:
    mismatches: list[str] = []

    def compare_shared(left: dict, right: dict, prefix: str = "") -> None:
        # A missing setting is not a disagreement: older SBL exports often omit
        # defaults that newer exports write explicitly. Only settings present in
        # both projects can conflict.
        for key in sorted(set(left) & set(right)):
            name = f"{prefix}.{key}" if prefix else str(key)
            left_value, right_value = left[key], right[key]
            if isinstance(left_value, dict) and isinstance(right_value, dict):
                compare_shared(left_value, right_value, name)
            elif left_value != right_value:
                mismatches.append(f"{name}: {left_value!r} != {right_value!r}")

    compare_shared(_comparable_config(first), _comparable_config(second))
    return mismatches


def _merge_config_values(first: dict, second: dict, prefix: tuple[str, ...] = ()) -> dict:
    """Union compatible settings, preferring project A when both define a value."""
    merged = copy.deepcopy(first)
    for key, second_value in second.items():
        key_name = str(key)
        path = prefix + (key_name,)
        if not prefix and key_name in _CONFIG_IDENTITY_KEYS:
            continue
        if path in _DYNAMIC_CONFIG_PATHS:
            continue
        if key not in merged:
            merged[key] = copy.deepcopy(second_value)
            continue
        first_value = merged[key]
        if isinstance(first_value, dict) and isinstance(second_value, dict):
            merged[key] = _merge_config_values(first_value, second_value, path)
    return merged


def _settings_only_in(first: dict, second: dict) -> list[str]:
    left = _flatten(_comparable_config(first))
    right = _flatten(_comparable_config(second))
    return sorted(set(left) - set(right))


def _inspect_clip(path: Path) -> tuple[int, float]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open clip: {path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    finally:
        capture.release()
    if count <= 0 or fps <= 0:
        raise ValueError(f"Invalid clip metadata: {path}")
    return count, fps


def load_sbl_project(path: str | Path) -> SBLProject:
    root = Path(path).expanduser().resolve()
    config_path = root / "config.yaml"
    annotation_path = root / "data" / "annotations" / "annotations.json"
    clips_root = root / "data" / "clips"
    if not config_path.is_file() or not annotation_path.is_file() or not clips_root.is_dir():
        raise ValueError(
            f"{root} is not an SBL project. Expected config.yaml, "
            "data/annotations/annotations.json, and data/clips/."
        )
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    with annotation_path.open("r", encoding="utf-8") as handle:
        annotations = json.load(handle)
    classes = annotations.get("classes")
    clips = annotations.get("clips")
    if not isinstance(classes, list) or not classes or not isinstance(clips, list):
        raise ValueError(f"Invalid annotations schema in {annotation_path}")
    if not clips:
        raise ValueError(f"SBL project has no annotated clips: {root}")
    clip_length = int(config.get("default_clip_length") or 0)
    target_fps = float(config.get("default_target_fps") or 0)
    if clip_length <= 0 or target_fps <= 0:
        raise ValueError(
            f"{config_path} must define positive default_clip_length and default_target_fps."
        )
    seen: set[str] = set()
    for annotation in clips:
        clip_id = _normal_clip_id(annotation.get("id", ""))
        if clip_id in seen:
            raise ValueError(f"Duplicate clip ID in {annotation_path}: {clip_id}")
        seen.add(clip_id)
        physical = (clips_root / PurePosixPath(clip_id)).resolve()
        try:
            physical.relative_to(clips_root.resolve())
        except ValueError as error:
            raise ValueError(f"Clip escapes data/clips: {clip_id}") from error
        if not physical.is_file():
            raise ValueError(f"Annotation references missing clip: {physical}")
        count, fps = _inspect_clip(physical)
        if count != clip_length:
            raise ValueError(
                f"{clip_id} has {count} frames but config requires {clip_length}."
            )
        if abs(fps - target_fps) > 0.05:
            raise ValueError(
                f"{clip_id} is {fps:.3f} FPS but config requires {target_fps:.3f}."
            )
        frame_labels = annotation.get("frame_labels")
        if frame_labels is not None and len(frame_labels) != clip_length:
            raise ValueError(
                f"{clip_id} has {len(frame_labels)} frame labels but requires {clip_length}."
            )
    return SBLProject(
        root,
        config,
        [str(item) for item in classes],
        clips,
        clips_root,
        root / "data" / "raw_videos",
        clip_length,
        target_fps,
    )


def verify_merge_compatibility(first: SBLProject, second: SBLProject) -> None:
    errors: list[str] = []
    if first.classes != second.classes:
        errors.append(f"classes: {first.classes!r} != {second.classes!r}")
    if first.clip_length != second.clip_length:
        errors.append(
            f"physical clip length: {first.clip_length} != {second.clip_length}"
        )
    if abs(first.target_fps - second.target_fps) > 1e-6:
        errors.append(f"target FPS: {first.target_fps} != {second.target_fps}")
    errors.extend(_config_mismatches(first.config, second.config))
    if errors:
        preview = "\n".join(f"- {item}" for item in errors[:40])
        if len(errors) > 40:
            preview += f"\n- …and {len(errors) - 40} more mismatches"
        raise ValueError(
            "The SBL projects contain conflicting settings. Merge was refused:\n"
            + preview
        )


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned or "project"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _annotation_semantics(annotation: dict) -> tuple:
    labels = tuple(annotation.get("labels") or [annotation.get("label", "")])
    frame_labels = tuple(annotation.get("frame_labels") or [])
    return annotation.get("label", ""), labels, frame_labels


def _annotation_identity(annotation: dict) -> str:
    """Identity excluding the path ID, while retaining source/window provenance."""
    value = copy.deepcopy(annotation)
    value.pop("id", None)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def merge_sbl_projects(
    project_a: str | Path,
    project_b: str | Path,
    destination: str | Path,
    *,
    overwrite: bool = False,
    progress: ProgressCallback | None = None,
) -> SBLMergeResult:
    first, second = load_sbl_project(project_a), load_sbl_project(project_b)
    verify_merge_compatibility(first, second)
    merged_base_config = _merge_config_values(first.config, second.config)
    settings_from_a = _settings_only_in(first.config, second.config)
    settings_from_b = _settings_only_in(second.config, first.config)
    destination = Path(destination).expanduser().resolve()
    if destination in {first.root, second.root}:
        raise ValueError("The merged destination must differ from both source projects.")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent)
    )
    backup: Path | None = None
    try:
        clips_out = staging / "data" / "clips"
        annotations_out = staging / "data" / "annotations"
        raw_out = staging / "data" / "raw_videos"
        models_out = staging / "models" / "behavior_heads"
        for folder in (clips_out, annotations_out, raw_out, models_out):
            folder.mkdir(parents=True, exist_ok=True)
        projects = [first, second]
        slugs = [_slug(first.root.name), _slug(second.root.name)]
        if slugs[0].casefold() == slugs[1].casefold():
            slugs[1] += "_2"
        raw_files = [
            file
            for project in projects
            if project.raw_root.is_dir()
            for file in project.raw_root.rglob("*")
            if file.is_file()
        ]
        total = sum(len(project.clips) for project in projects) + len(raw_files)
        completed = 0
        merged_annotations: list[dict] = []
        hashes: dict[str, list[tuple[tuple, str, str]]] = {}
        duplicates = 0
        used_ids: set[str] = set()
        for project, slug in zip(projects, slugs):
            for annotation in project.clips:
                original_id = _normal_clip_id(annotation["id"])
                source = project.clips_root / PurePosixPath(original_id)
                digest = _sha256(source)
                semantics = _annotation_semantics(annotation)
                identity = _annotation_identity(annotation)
                previous = hashes.get(digest, [])
                if previous:
                    conflict = next(
                        (item for item in previous if item[0] != semantics), None
                    )
                    if conflict:
                        raise ValueError(
                            "Identical clip bytes have conflicting annotations: "
                            f"{conflict[2]} and {project.root.name}/{original_id}."
                        )
                if any(item[1] == identity for item in previous):
                    duplicates += 1
                    completed += 1
                    if progress:
                        progress(completed, total, f"Skipped duplicate {original_id}")
                    continue
                candidate = PurePosixPath(slug) / PurePosixPath(original_id)
                new_id = candidate.as_posix()
                if new_id in used_ids:
                    raise ValueError(f"Generated duplicate merged clip ID: {new_id}")
                used_ids.add(new_id)
                output = clips_out / candidate
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, output)
                merged = copy.deepcopy(annotation)
                merged["id"] = new_id
                merged.setdefault("meta", {})
                source_video = merged["meta"].get("source_video")
                merged["meta"].update(
                    {
                        "merged_from_project": project.root.name,
                        "original_clip_id": original_id,
                    }
                )
                if source_video:
                    normalized_source = str(source_video).replace("\\", "/").lstrip("/")
                    merged["meta"]["source_video"] = f"{slug}/{normalized_source}"
                merged_annotations.append(merged)
                hashes.setdefault(digest, []).append((semantics, identity, new_id))
                completed += 1
                if progress:
                    progress(completed, total, new_id)

        raw_count = 0
        for project, slug in zip(projects, slugs):
            if not project.raw_root.is_dir():
                continue
            for source in sorted(project.raw_root.rglob("*")):
                if not source.is_file():
                    continue
                relative = source.relative_to(project.raw_root)
                raw_destination = raw_out / slug / relative
                raw_destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, raw_destination)
                raw_count += 1
                completed += 1
                if progress:
                    progress(
                        completed,
                        total,
                        f"raw_videos/{slug}/{relative.as_posix()}",
                    )

        # Keep both source audit/manifest files available for provenance without
        # pretending that either source audit describes the combined dataset.
        source_records_root = annotations_out / "source_projects"
        for project, slug in zip(projects, slugs):
            source_annotations = project.root / "data" / "annotations"
            for source in sorted(source_annotations.rglob("*")):
                if not source.is_file() or source.name == "annotations.json":
                    continue
                relative = source.relative_to(source_annotations)
                audit_destination = source_records_root / slug / relative
                audit_destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, audit_destination)

        with (annotations_out / "annotations.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(
                {"classes": first.classes, "clips": merged_annotations},
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")
        audit = {
            "tool": "SBL Annotator",
            "operation": "merge_sbl_projects",
            "source_projects": [str(first.root), str(second.root)],
            "verified_compatible_settings": _comparable_config(merged_base_config),
            "settings_filled_from_project_a": settings_from_a,
            "settings_filled_from_project_b": settings_from_b,
            "clips": len(merged_annotations),
            "duplicate_clips_skipped": duplicates,
            "raw_videos": raw_count,
        }
        with (annotations_out / "dataset_merge_audit.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(audit, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        config = merged_base_config
        if isinstance(config.get("last_training"), dict):
            config["last_training"]["pretrained_path"] = None
            config["last_training"]["output_path"] = None
        config.update(
            {
                "data_dir": "data",
                "raw_videos_dir": "data/raw_videos",
                "clips_dir": "data/clips",
                "annotations_dir": "data/annotations",
                "models_dir": "models",
                "annotation_file": "data/annotations/annotations.json",
                "experiment_name": destination.name,
                "sbl_dataset_merge": {
                    "source_projects": [first.root.name, second.root.name],
                    "shared_settings_verified_nonconflicting": True,
                    "settings_filled_from_project_a": settings_from_a,
                    "settings_filled_from_project_b": settings_from_b,
                    "duplicate_clips_skipped": duplicates,
                },
            }
        )
        with (staging / "config.yaml").open("w", encoding="utf-8", newline="\n") as handle:
            yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

        verified = load_sbl_project(staging)
        if len(verified.clips) != len(merged_annotations):
            raise ValueError("Merged annotation count changed during validation.")
        if destination.exists():
            backup = destination.with_name(f".{destination.name}.previous")
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(destination, backup)
        try:
            os.replace(staging, destination)
        except Exception:
            if backup and backup.exists():
                os.replace(backup, destination)
            raise
        if backup and backup.exists():
            shutil.rmtree(backup)
        return SBLMergeResult(
            len(merged_annotations), duplicates, raw_count, first.root.name, second.root.name
        )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
