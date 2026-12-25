"""Helpers shared by the notebooks: project setup and the dataset root (real or synthetic fixture).

Set CV2_USE_FIXTURE=1 to run a notebook on the synthetic fixture. Everything is then written below
a folder named synthetic_runs and every artifact is stamped with the provenance 'synthetic'.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

from .paths import ProjectPaths, get_paths

REQUIRED = {"numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib", "cv2": "opencv-python",
            "yaml": "pyyaml", "shapely": "shapely", "tqdm": "tqdm", "mahotas": "mahotas"}


def using_fixture() -> bool:
    return os.environ.get("CV2_USE_FIXTURE") == "1"


def install_missing() -> None:
    """Install the packages that the runtime lacks (mahotas is needed for the SURF baseline)."""
    missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)


DEV_REQUIRED = {"pytest": "pytest", "pyquaternion": "pyquaternion"}


def ensure_dev_requirements() -> None:
    """Install what the tests and the synthetic fixture need (pytest, pyquaternion) if the runtime lacks it."""
    missing = [pkg for mod, pkg in DEV_REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)


def dataset_root(cfg: Dict[str, Any], paths: ProjectPaths, code_dir: Path) -> Path:
    """Real dataset (download if needed) or the synthetic fixture when CV2_USE_FIXTURE=1."""
    if using_fixture():
        sys.path.insert(0, str(Path(code_dir) / "tests"))
        import fake_nuscenes
        if not (paths.nuscenes_root / "v1.0-mini" / "scene.json").exists():
            fake_nuscenes.build(paths.nuscenes_root)
        return paths.nuscenes_root
    from .nuscenes_download import ensure_dataset
    return ensure_dataset(cfg, paths)


def setup(code_dir_hint: Path = None) -> Tuple[ProjectPaths, Path]:
    """Return (paths, code_dir) and put the code on sys.path."""
    paths = get_paths()
    code_dir = paths.code if (paths.code / "src").exists() else Path(code_dir_hint or Path.cwd().parent)
    if not (code_dir / "src").exists():
        raise FileNotFoundError("Code folder not found at %s. Upload the CV2_Project folder to My Drive first." % code_dir)
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    return paths, code_dir
