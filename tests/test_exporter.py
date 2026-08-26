from __future__ import annotations

import json
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import yaml

from sbl_annotator.exporter import export_project
from sbl_annotator.models import Bout, Project, VideoSource


def make_numbered_video(path, fps=239.76, count=180) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    assert writer.isOpened()
    for index in range(count):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        image[:, :, 0] = index % 256
        image[:, :, 1] = (index * 3) % 256
        image[:, :, 2] = (index * 7) % 256
        writer.write(image)
    writer.release()


def test_physical_export_and_audit(tmp_path) -> None:
    source = tmp_path / "numbered.mp4"
    make_numbered_video(source)
    capture = cv2.VideoCapture(str(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    video = VideoSource("v1", str(source), fps, count, 64, 48)
    video.bouts = [Bout("bout1", "v1", "Slip", 48, 104)]
    project = Project(name="fixture", videos=[video])
    destination = tmp_path / "export"
    stats = export_project(project, destination)
    assert stats["clips"] > 0
    assert stats["raw_videos"] == 1
    annotations = json.loads((destination / "data/annotations/annotations.json").read_text())
    audit = json.loads((destination / "data/annotations/export_audit.json").read_text())
    config = yaml.safe_load((destination / "config.yaml").read_text())
    assert audit["export_profile"] == "v3_precise"
    assert audit["label_policy"]["background"].startswith("every source frame")
    assert len(annotations["clips"]) == len(audit["records"])
    assert (destination / "data/annotations/manifest.csv").is_file()
    assert (destination / "config.yaml").is_file()
    copied_source = destination / "data" / "raw_videos" / "numbered.mp4"
    assert copied_source.read_bytes() == source.read_bytes()
    assert audit["settings"]["copy_raw_videos"] is True
    assert audit["raw_videos"][0]["export_path"] == "data/raw_videos/numbered.mp4"
    assert config["sbl_annotator"]["raw_videos_included"] is True
    for item in annotations["clips"]:
        assert "\\" not in item["id"]
        assert len(item["frame_labels"]) == 8
        assert item["meta"]["sampled_source_frames"] == [
            item["meta"]["source_start_frame"] + 4 * offset for offset in range(8)
        ]
        assert item["meta"]["raw_video_path"] == "data/raw_videos/numbered.mp4"

    # Read-only smoke test against the existing SBL AnnotationManager when this
    # standalone project is developed beside SBL.
    reader_path = Path(__file__).resolve().parents[2] / "singlebehaviorlab/backend/data_store.py"
    if reader_path.is_file():
        spec = importlib.util.spec_from_file_location("sbl_readonly_data_store", reader_path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        manager = module.AnnotationManager(
            str(destination / "data/annotations/annotations.json")
        )
        assert manager.get_classes() == ["Slip", "No slip"]
        first = annotations["clips"][0]
        assert manager.get_clip_labels(first["id"]) == [first["label"]]


def test_failed_export_does_not_replace_existing(tmp_path) -> None:
    destination = tmp_path / "export"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("complete previous export")
    missing = VideoSource("v1", str(tmp_path / "missing.mp4"), 240, 100, 64, 48)
    missing.bouts = [Bout("b", "v1", "Slip", 20, 60)]
    project = Project(videos=[missing])
    try:
        export_project(project, destination, overwrite=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected export failure")
    assert marker.read_text() == "complete previous export"


def test_export_uses_portable_unique_raw_video_names(tmp_path) -> None:
    first_source = tmp_path / "Mouse video (trial).mp4"
    second_folder = tmp_path / "other"
    second_folder.mkdir()
    second_source = second_folder / "Mouse video (trial).mp4"
    make_numbered_video(first_source, count=100)
    make_numbered_video(second_source, count=100)
    videos = []
    for index, source in enumerate((first_source, second_source), start=1):
        video = VideoSource(f"v{index}", str(source), 239.76, 100, 64, 48)
        video.bouts = [Bout(f"bout{index}", video.id, "Slip", 20, 60)]
        videos.append(video)
    destination = tmp_path / "export"

    stats = export_project(Project(videos=videos), destination)

    assert stats["raw_videos"] == 2
    raw_names = sorted(path.name for path in (destination / "data/raw_videos").iterdir())
    assert raw_names == ["Mouse_video_trial.mp4", "Mouse_video_trial_02.mp4"]
