from __future__ import annotations

import json

import pytest

from sbl_annotator.models import Bout, Project, VideoSource, intervals_overlap
from sbl_annotator.project_store import load_project, save_project
from sbl_annotator.sampling import primary_label


def video() -> VideoSource:
    return VideoSource("v1", "/tmp/source.mp4", 240.0, 1_000, 64, 48)


def test_half_open_intervals_allow_adjacency() -> None:
    assert not intervals_overlap(0, 10, 10, 20)
    assert intervals_overlap(0, 11, 10, 20)


def test_overlap_is_rejected() -> None:
    project = Project(videos=[video()])
    project.videos[0].bouts = [
        Bout("a", "v1", "Slip", 10, 20),
        Bout("b", "v1", "Slip", 19, 30),
    ]
    assert any("overlap" in error for error in project.validate())


def test_tie_prefers_non_background() -> None:
    assert primary_label(["No slip"] * 4 + ["Slip"] * 4, "No slip") == "Slip"


def test_atomic_project_round_trip(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.touch()
    project = Project(name="Mouse ladder", videos=[video()])
    project.videos[0].path = str(source)
    project.videos[0].bouts.append(Bout("a", "v1", "Slip", 10, 20))
    path = save_project(project, tmp_path / "project.sbla.json")
    loaded = load_project(path)
    assert loaded.to_dict() == project.to_dict()
    assert json.loads(path.read_text())["videos"][0]["path"] == "source.mp4"

