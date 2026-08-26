from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from sbl_annotator.sbl_project_merge import (
    load_sbl_project,
    merge_sbl_projects,
)


def _write_clip(path: Path, *, value: int, fps: float = 60, frames: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (48, 32)
    )
    assert writer.isOpened()
    for offset in range(frames):
        writer.write(np.full((32, 48, 3), value + offset, dtype=np.uint8))
    writer.release()


def _make_project(
    root: Path,
    *,
    clip_name: str,
    value: int,
    label: str = "Slip",
    config_updates: dict | None = None,
) -> Path:
    clip_id = f"mouse/{clip_name}.mp4"
    _write_clip(root / "data" / "clips" / clip_id, value=value)
    (root / "data" / "annotations").mkdir(parents=True)
    (root / "data" / "raw_videos").mkdir(parents=True)
    (root / "models" / "behavior_heads").mkdir(parents=True)
    frame_labels = [label] * 8
    annotations = {
        "classes": ["Slip", "No slip"],
        "clips": [
            {
                "id": clip_id,
                "label": label,
                "labels": [label],
                "meta": {"window_kind": "fixture", "source_video": "mouse"},
                "frame_labels": frame_labels,
            }
        ],
    }
    (root / "data" / "annotations" / "annotations.json").write_text(
        json.dumps(annotations), encoding="utf-8"
    )
    config = {
        "data_dir": "data",
        "raw_videos_dir": "data/raw_videos",
        "clips_dir": "data/clips",
        "annotations_dir": "data/annotations",
        "models_dir": "models",
        "annotation_file": "data/annotations/annotations.json",
        "experiment_name": root.name,
        "default_target_fps": 60,
        "default_clip_length": 8,
        "default_step_frames": 1,
        "resolution": 288,
        "model_input_size": [288, 288],
    }
    config.update(config_updates or {})
    (root / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return root


def test_complete_sbl_project_merge_combines_data_and_annotations(tmp_path) -> None:
    first = _make_project(tmp_path / "First", clip_name="clip_a", value=10)
    second = _make_project(
        tmp_path / "Second", clip_name="clip_b", value=80, label="No slip"
    )
    (first / "data" / "raw_videos" / "mouse_a.mp4").write_bytes(b"raw-a")
    (second / "data" / "raw_videos" / "mouse_b.mp4").write_bytes(b"raw-b")
    (first / "data" / "annotations" / "manifest.csv").write_text("first audit")
    (second / "data" / "annotations" / "manifest.csv").write_text("second audit")
    destination = tmp_path / "Combined"

    result = merge_sbl_projects(first, second, destination)

    assert result.clips == 2
    assert result.raw_videos == 2
    merged = load_sbl_project(destination)
    assert len(merged.clips) == 2
    ids = [item["id"] for item in merged.clips]
    assert ids == ["First/mouse/clip_a.mp4", "Second/mouse/clip_b.mp4"]
    assert all((destination / "data" / "clips" / item).is_file() for item in ids)
    assert all("merged_from_project" in item["meta"] for item in merged.clips)
    assert [item["meta"]["source_video"] for item in merged.clips] == [
        "First/mouse",
        "Second/mouse",
    ]
    assert (destination / "data" / "raw_videos" / "First" / "mouse_a.mp4").is_file()
    assert (destination / "data" / "raw_videos" / "Second" / "mouse_b.mp4").is_file()
    assert (
        destination
        / "data"
        / "annotations"
        / "source_projects"
        / "First"
        / "manifest.csv"
    ).read_text() == "first audit"
    assert not list((destination / "models" / "behavior_heads").iterdir())
    audit = json.loads(
        (destination / "data" / "annotations" / "dataset_merge_audit.json").read_text()
    )
    assert audit["clips"] == 2
    output_config = yaml.safe_load((destination / "config.yaml").read_text())
    assert (
        output_config["sbl_dataset_merge"][
            "shared_settings_verified_nonconflicting"
        ]
        is True
    )


def test_missing_settings_are_filled_instead_of_rejected(tmp_path) -> None:
    first = _make_project(
        tmp_path / "First",
        clip_name="a",
        value=10,
        config_updates={
            "sbl_annotator": {
                "export_profile": "v3_precise",
                "independent_compatible_tool": True,
                "random_seed": 42,
            }
        },
    )
    second = _make_project(
        tmp_path / "Second",
        clip_name="b",
        value=20,
        config_updates={
            "backbone_model": "videoprism_public_v1_base",
            "videoprism_model_name": "videoprism_public_v1_base",
            "default_batch_size": 8,
            "default_epochs": 40,
            "default_learning_rate": 0.0001,
            "default_use_ema": True,
            "default_use_scheduler": True,
            "default_weight_decay": 0.001,
        },
    )
    destination = tmp_path / "Combined"

    merge_sbl_projects(first, second, destination)

    config = yaml.safe_load((destination / "config.yaml").read_text())
    assert config["backbone_model"] == "videoprism_public_v1_base"
    assert config["default_batch_size"] == 8
    assert config["default_epochs"] == 40
    assert config["default_learning_rate"] == 0.0001
    assert config["sbl_annotator"]["export_profile"] == "v3_precise"
    merge_info = config["sbl_dataset_merge"]
    assert "backbone_model" in merge_info["settings_filled_from_project_b"]
    assert not any(
        key.startswith("sbl_annotator")
        for key in merge_info["settings_filled_from_project_a"]
    )

    audit = json.loads(
        (destination / "data" / "annotations" / "dataset_merge_audit.json").read_text()
    )
    assert "default_epochs" in audit["settings_filled_from_project_b"]


def test_merge_refuses_any_dataset_setting_mismatch(tmp_path) -> None:
    first = _make_project(tmp_path / "First", clip_name="a", value=10)
    second = _make_project(
        tmp_path / "Second",
        clip_name="b",
        value=20,
        config_updates={"resolution": 224},
    )
    destination = tmp_path / "Combined"

    with pytest.raises(ValueError, match="resolution"):
        merge_sbl_projects(first, second, destination)
    assert not destination.exists()


def test_merge_checks_last_training_hyperparameters_but_not_model_paths(
    tmp_path,
) -> None:
    first = _make_project(
        tmp_path / "First",
        clip_name="a",
        value=10,
        config_updates={
            "last_training": {
                "parameters": {"epochs": 100, "batch_size": 16},
                "pretrained_path": "/computer-a/model.pt",
                "output_path": "/computer-a/output",
            }
        },
    )
    second = _make_project(
        tmp_path / "Second",
        clip_name="b",
        value=20,
        config_updates={
            "last_training": {
                "parameters": {"epochs": 100, "batch_size": 16},
                "pretrained_path": "D:/computer-b/model.pt",
                "output_path": "D:/computer-b/output",
            }
        },
    )
    destination = tmp_path / "Combined"
    merge_sbl_projects(first, second, destination)
    merged_config = yaml.safe_load((destination / "config.yaml").read_text())
    assert merged_config["last_training"]["parameters"]["epochs"] == 100
    assert merged_config["last_training"]["pretrained_path"] is None
    assert merged_config["last_training"]["output_path"] is None

    third = _make_project(
        tmp_path / "Third",
        clip_name="c",
        value=30,
        config_updates={
            "last_training": {
                "parameters": {"epochs": 200, "batch_size": 16},
                "pretrained_path": "/third/model.pt",
                "output_path": "/third/output",
            }
        },
    )
    with pytest.raises(ValueError, match="last_training.parameters.epochs"):
        merge_sbl_projects(first, third, tmp_path / "Rejected")


def test_exact_duplicate_clip_and_annotation_are_collapsed(tmp_path) -> None:
    first = _make_project(tmp_path / "First", clip_name="a", value=10)
    second = _make_project(tmp_path / "Second", clip_name="b", value=99)
    shutil.copy2(
        first / "data" / "clips" / "mouse" / "a.mp4",
        second / "data" / "clips" / "mouse" / "b.mp4",
    )

    result = merge_sbl_projects(first, second, tmp_path / "Combined")

    assert result.clips == 1
    assert result.duplicate_clips_skipped == 1


def test_identical_clip_with_conflicting_annotation_is_rejected_atomically(
    tmp_path,
) -> None:
    first = _make_project(tmp_path / "First", clip_name="a", value=10)
    second = _make_project(
        tmp_path / "Second", clip_name="b", value=99, label="No slip"
    )
    shutil.copy2(
        first / "data" / "clips" / "mouse" / "a.mp4",
        second / "data" / "clips" / "mouse" / "b.mp4",
    )
    destination = tmp_path / "Combined"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("previous complete project", encoding="utf-8")

    with pytest.raises(ValueError, match="conflicting annotations"):
        merge_sbl_projects(first, second, destination, overwrite=True)
    assert marker.read_text(encoding="utf-8") == "previous complete project"


def test_physical_clip_metadata_must_match_config(tmp_path) -> None:
    project = _make_project(tmp_path / "Wrong", clip_name="a", value=10)
    config = yaml.safe_load((project / "config.yaml").read_text())
    config["default_clip_length"] = 16
    (project / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="has 8 frames"):
        load_sbl_project(project)
