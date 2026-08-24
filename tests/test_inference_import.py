from __future__ import annotations

import json

import numpy as np

from sbl_annotator.inference_import import import_candidates
from sbl_annotator.models import Bout, Project, VideoSource


def project(tmp_path) -> Project:
    path = tmp_path / "mouse.mp4"
    path.touch()
    video = VideoSource("v1", str(path), 240.0, 400, 64, 48)
    video.bouts = [Bout("real", "v1", "Slip", 160, 200)]
    return Project(videos=[video])


def test_inline_probabilities_and_true_slip_exclusion(tmp_path) -> None:
    current = project(tmp_path)
    probabilities = np.zeros((400, 2), dtype=float)
    probabilities[:, 1] = 1.0
    probabilities[40:72, 0] = 0.9
    probabilities[160:200, 0] = 0.99
    payload = {
        "classes": ["Slip", "No slip"],
        "results": [{
            "video_path": current.videos[0].path,
            "total_frames": 400,
            "orig_fps": 240.0,
            "frame_interval": 4,
            "aggregated_frame_probs": probabilities.tolist(),
        }],
    }
    path = tmp_path / "inference_results.json"
    path.write_text(json.dumps(payload))
    candidates, warnings = import_candidates(current, path)
    assert not warnings
    assert candidates
    assert all(not (item.start_frame < 224 and 136 < item.end_frame_exclusive) for item in candidates)


def test_external_npz_and_filename_matching(tmp_path) -> None:
    current = project(tmp_path)
    probabilities = np.zeros((400, 2), dtype=float)
    probabilities[280:340, 0] = 0.8
    np.savez(tmp_path / "results.arrays.npz", video_000__aggregated_frame_probs=probabilities)
    payload = {
        "classes": ["Slip", "No slip"],
        "external_array_store": {"format": "npz", "file": "results.arrays.npz"},
        "results": {str(tmp_path / "moved" / "mouse.mp4"): {
            "total_frames": 400,
            "orig_fps": 240.0,
            "frame_interval": 4,
            "_external_arrays": {"aggregated_frame_probs": "video_000__aggregated_frame_probs"},
        }},
    }
    path = tmp_path / "inference_results.json"
    path.write_text(json.dumps(payload))
    candidates, warnings = import_candidates(current, path)
    assert candidates
    assert not warnings
