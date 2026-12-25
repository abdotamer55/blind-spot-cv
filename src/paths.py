"""Project folder layout.

On Google Colab the project lives in 'My Drive/CV2_Project'. Everywhere else the root
is taken from the CV2_PROJECT_ROOT environment variable (default: ./CV2_Project).

The extracted dataset is kept on the local disk of the runtime because reading thousands
of small image files from Drive is slow. Only the compressed archive and all derived
outputs are stored on Drive.
"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path


def in_colab() -> bool:
    return "google.colab" in sys.modules


def mount_drive(mount_point: str = "/content/drive") -> None:
    """Mount Google Drive (Colab only)."""
    from google.colab import drive  # type: ignore
    drive.mount(mount_point)


@dataclass
class ProjectPaths:
    root: Path
    code: Path
    data_raw: Path
    data_adapted: Path
    fixtures: Path
    outputs: Path
    member1_outputs: Path
    nuscenes_root: Path        # extracted dataset (local disk)

    @property
    def adapted_nuscenes(self) -> Path:
        return self.data_adapted / "nuscenes_mini"

    def make_dirs(self) -> None:
        for p in (self.data_raw, self.data_adapted, self.adapted_nuscenes, self.fixtures,
                  self.outputs, self.member1_outputs, self.member1_outputs / "figures",
                  self.member1_outputs / "tables", self.member1_outputs / "logs",
                  self.nuscenes_root):
            p.mkdir(parents=True, exist_ok=True)


def get_paths(make_dirs: bool = True) -> ProjectPaths:
    if "CV2_PROJECT_ROOT" in os.environ:
        root = Path(os.environ["CV2_PROJECT_ROOT"])
    elif in_colab():
        root = Path("/content/drive/MyDrive/CV2_Project")
    else:
        root = Path("CV2_Project")
    root = root.resolve()

    if "NUSCENES_DATAROOT" in os.environ:
        nusc_root = Path(os.environ["NUSCENES_DATAROOT"])
    elif in_colab():
        nusc_root = Path("/content/nuscenes")
    else:
        nusc_root = root / "data" / "nuscenes_local"

    paths = ProjectPaths(
        root=root,
        code=root / "code",
        data_raw=root / "data" / "raw",
        data_adapted=root / "data" / "adapted",
        fixtures=root / "fixtures",
        outputs=root / "outputs",
        member1_outputs=root / "outputs" / "member1",
        nuscenes_root=nusc_root,
    )
    if make_dirs:
        paths.make_dirs()
    return paths
