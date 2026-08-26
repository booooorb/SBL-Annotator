from __future__ import annotations

import argparse
from pathlib import Path

from .exporter import export_project
from .project_store import load_project


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Reproducibly export an SBL Annotator project.")
    result.add_argument("project", type=Path, help="Path to a .sbla.json project")
    result.add_argument("--output", "-o", required=True, type=Path, help="Export destination")
    result.add_argument("--overwrite", action="store_true", help="Atomically replace an existing export")
    result.add_argument(
        "--copy-raw",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy source videos into data/raw_videos (enabled by default)",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    project = load_project(arguments.project)

    def progress(done: int, total: int, name: str) -> None:
        print(f"[{done}/{total}] {name}")

    stats = export_project(
        project,
        arguments.output,
        overwrite=arguments.overwrite,
        copy_raw_videos=arguments.copy_raw,
        progress=progress,
    )
    print(f"Validated {stats['clips']} clips from {stats['videos']} videos at {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
