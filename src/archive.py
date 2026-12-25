"""Archive v1 outputs before v2 writes anything.

v1 outputs (code_version member1-1.x) are moved to <project>/archive_v1 and marked
"preliminary (superseded)". Nothing is deleted or overwritten.
"""
import json
import shutil
from pathlib import Path
from typing import List

from .paths import ProjectPaths

STATUS = "preliminary (superseded)"


class ArchiveRequiredError(RuntimeError):
    """v1 outputs are still in place; archive them first."""


def is_v1_output(adapted_dir: Path) -> bool:
    """True when adapted_dir holds a manifest written by a v1 code version."""
    m = Path(adapted_dir) / "manifest.json"
    if not m.exists():
        return False
    return str(json.loads(m.read_text()).get("code_version", "")).startswith("member1-1")


def _move(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    target, n = dst, 1
    while target.exists():
        target, n = dst.with_name("%s_%d" % (dst.name, n)), n + 1
    shutil.move(str(src), str(target))
    (target / "ARCHIVE_STATUS.json").write_text(json.dumps(
        {"status": STATUS, "superseded_by": "member1-2.0", "origin": str(src)}, indent=2))
    return target


def archive_v1_outputs(paths: ProjectPaths) -> List[Path]:
    """Move v1 adapted data and the Member 1 outputs folder into archive_v1. Returns the new locations."""
    moved: List[Path] = []
    archive = paths.root / "archive_v1"
    if is_v1_output(paths.adapted_nuscenes):
        moved.append(_move(paths.adapted_nuscenes, archive / "data_adapted_nuscenes_mini"))
        paths.adapted_nuscenes.mkdir(parents=True, exist_ok=True)
        if (paths.fixtures).exists() and any(paths.fixtures.iterdir()):
            moved.append(_move(paths.fixtures, archive / "fixtures"))
            paths.fixtures.mkdir(parents=True, exist_ok=True)
        if paths.member1_outputs.exists() and any(paths.member1_outputs.iterdir()):
            moved.append(_move(paths.member1_outputs, archive / "outputs_member1"))
        paths.make_dirs()
    return moved
