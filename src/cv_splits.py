"""Leave-one-scene-out utilities for tuning on dev scenes only."""
from typing import Dict, Iterator, List, Tuple

from .splits import split_map


def dev_scenes(split: Dict) -> List[str]:
    """Scenes of the dev side of a split manifest (never contains test scenes)."""
    return list(split["dev"])


def leave_one_scene_out(split: Dict) -> Iterator[Tuple[List[str], str]]:
    """Yield (training scenes, held-out scene) over the dev scenes only."""
    dev = dev_scenes(split)
    if len(dev) < 2:
        raise ValueError("Leave-one-scene-out needs at least two dev scenes")
    for held in dev:
        yield [s for s in dev if s != held], held


def assert_dev_only(scenes: List[str], split: Dict) -> None:
    """Raise if any scene used for tuning belongs to the test side."""
    leaked = sorted(set(scenes) & set(split["test"]))
    if leaked:
        raise ValueError("Test scenes must not be used for tuning: %s" % leaked)


def scene_split_map(split: Dict) -> Dict[str, str]:
    return split_map(split)
