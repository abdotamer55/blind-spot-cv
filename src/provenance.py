"""Provenance of data and the isolation rules for synthetic runs.

Every artifact records where its numbers come from: "real" (the actual dataset) or
"synthetic" (a generated test fixture). Synthetic runs may only write below a folder named
synthetic_runs, and frozen artifacts (split manifest, range reliability, measurement noise
model, tuned baseline thresholds) can only be written from real data.
"""
from pathlib import Path
from typing import Union

SYNTHETIC_MARKER = "SYNTHETIC_FIXTURE.json"
SYNTHETIC_DIR_NAME = "synthetic_runs"
REAL = "real"
SYNTHETIC = "synthetic"


class ProvenanceError(RuntimeError):
    """Raised when an operation is not allowed for the provenance of the data."""


def detect_provenance(dataroot: Union[str, Path]) -> str:
    """'synthetic' when the dataset root carries the fixture marker, otherwise 'real'."""
    return SYNTHETIC if (Path(dataroot) / SYNTHETIC_MARKER).exists() else REAL


def require_real(provenance: str, what: str) -> None:
    """Refuse to continue unless the data is real (used before writing frozen artifacts)."""
    if provenance != REAL:
        raise ProvenanceError("Refusing to write %s: provenance is '%s'. Frozen artifacts can only be "
                              "produced from the real dataset." % (what, provenance))


def assert_isolated_output(provenance: str, out_dir: Union[str, Path]) -> None:
    """Synthetic runs must write below a folder named synthetic_runs."""
    if provenance == SYNTHETIC and SYNTHETIC_DIR_NAME not in Path(out_dir).resolve().parts:
        raise ProvenanceError("Synthetic data may only be written below a '%s' folder, got %s"
                              % (SYNTHETIC_DIR_NAME, out_dir))


def stamp_table(df, provenance: str):
    """Add a provenance column to a pandas table (returns a copy)."""
    out = df.copy()
    out["provenance"] = provenance
    return out
