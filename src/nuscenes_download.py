"""Dataset download and extraction with resume support."""
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Optional


def download_file(url: str, dest: Path, retries: int = 4, chunk: int = 1 << 20,
                  report_every_pct: int = 10) -> Path:
    """Download url to dest, resuming a partial download when possible."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            start = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            if start:
                req.add_header("Range", "bytes=%d-" % start)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                length = int(resp.headers.get("Content-Length", 0))
                if start and status != 206:        # server ignored the range request
                    start = 0
                    part.unlink()
                total = start + length if length else 0
                mode = "ab" if start else "wb"
                done = start
                next_report = report_every_pct
                with open(part, mode) as f:
                    while True:
                        block = resp.read(chunk)
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        if total:
                            pct = 100.0 * done / total
                            if pct >= next_report:
                                print("  downloaded %.1f GB of %.1f GB (%d%%)"
                                      % (done / 1e9, total / 1e9, int(pct)))
                                sys.stdout.flush()
                                next_report += report_every_pct
            if total and part.stat().st_size != total:
                raise IOError("Incomplete download: %d of %d bytes" % (part.stat().st_size, total))
            part.rename(dest)
            return dest
        except Exception as exc:                    # network errors are retried
            last_error = exc
            print("  download attempt %d failed: %s" % (attempt, exc))
            time.sleep(min(10 * attempt, 30))
    raise RuntimeError("Could not download %s after %d attempts: %s" % (url, retries, last_error))


def extract_archive(archive: Path, target: Path) -> None:
    """Extract a .tgz archive, preferring the system tar for speed."""
    target.mkdir(parents=True, exist_ok=True)
    if shutil.which("tar"):
        res = subprocess.run(["tar", "-xzf", str(archive), "-C", str(target)])
        if res.returncode == 0:
            return
        print("  system tar failed, falling back to Python tarfile")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(target)


def find_dataroot(root: Path, version: str) -> Optional[Path]:
    """Return the folder that contains <version>/scene.json and samples/, searching one level down."""
    root = Path(root)
    candidates = [root] + sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []
    for c in candidates:
        if (c / version / "scene.json").exists() and (c / "samples").exists():
            return c
    return None


def dataset_present(dataroot: Path, version: str) -> bool:
    return find_dataroot(dataroot, version) is not None


MANUAL_STEPS = """
Automatic download failed. Manual alternative:
  1. Open https://www.nuscenes.org/nuscenes#download in a browser and sign in (a free account is required).
  2. Download the file 'Mini' (v1.0-mini.tgz, about 4 GB) from the Full dataset section.
  3. Upload it to My Drive/CV2_Project/data/raw/ and keep the name v1.0-mini.tgz.
  4. Run this cell again. The archive on Drive is used and no download is attempted.
"""


def ensure_dataset(cfg, paths) -> Path:
    """Make sure the dataset is extracted under paths.nuscenes_root and return that root.

    Order of preference: already extracted, archive stored on Drive, fresh download.
    A fresh download is also copied to Drive so that it is only fetched once.
    """
    ds = cfg["dataset"]
    root = Path(paths.nuscenes_root)
    found = find_dataroot(root, ds["version"])
    if found is not None:
        print("Dataset already extracted at %s" % found)
        return found

    drive_archive = Path(paths.data_raw) / ds["archive_name"]
    min_bytes = ds.get("min_archive_gb", 3.0) * 1e9
    if drive_archive.exists() and drive_archive.stat().st_size >= min_bytes:
        print("Using archive stored on Drive: %s" % drive_archive)
        archive = drive_archive
    else:
        scratch = root.parent / ds["archive_name"]
        print("Downloading %s" % ds["url"])
        try:
            download_file(ds["url"], scratch)
        except RuntimeError as exc:
            raise RuntimeError("%s\n%s" % (exc, MANUAL_STEPS))
        if scratch.stat().st_size < min_bytes:
            raise RuntimeError("Archive is smaller than expected (%.2f GB). Check the download."
                               % (scratch.stat().st_size / 1e9))
        try:
            print("Copying the archive to Drive for later sessions")
            shutil.copy(scratch, drive_archive)
        except Exception as exc:
            print("  could not copy the archive to Drive (%s); continuing without it" % exc)
        archive = scratch

    print("Extracting %s to %s (this takes a few minutes)" % (archive.name, root))
    extract_archive(archive, root)
    found = find_dataroot(root, ds["version"])
    if found is None:
        raise RuntimeError("Extraction finished but %s/%s was not found" % (root, ds["version"]))
    print("Dataset ready at %s" % found)
    return found
