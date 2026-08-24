from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .models import Project


PROJECT_SUFFIX = ".sbla.json"


def load_project(path: str | Path) -> Project:
    project_path = Path(path).expanduser().resolve()
    with project_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    project = Project.from_dict(value)
    if project.version > 1:
        raise ValueError(f"Unsupported project version {project.version}.")
    for video in project.videos:
        candidate = Path(video.path).expanduser()
        if not candidate.is_absolute():
            video.path = str((project_path.parent / candidate).resolve())
    errors = project.validate()
    if errors:
        raise ValueError("Invalid project:\n" + "\n".join(errors))
    return project


def save_project(project: Project, path: str | Path) -> Path:
    errors = project.validate()
    if errors:
        raise ValueError("Invalid project:\n" + "\n".join(errors))
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = project.to_dict()
    # Portable relative paths are used when source videos live beside the project.
    for item, video in zip(payload["videos"], project.videos):
        try:
            item["path"] = str(Path(video.path).resolve().relative_to(destination.parent))
        except ValueError:
            item["path"] = str(Path(video.path).resolve())
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return destination

