import http.server
import threading
from functools import partial

import pytest

from src.nuscenes_download import download_file, ensure_dataset, extract_archive, find_dataroot


def test_find_dataroot_one_level_down(tmp_path):
    inner = tmp_path / "wrapper"
    (inner / "v1.0-mini").mkdir(parents=True)
    (inner / "samples").mkdir()
    (inner / "v1.0-mini" / "scene.json").write_text("[]")
    assert find_dataroot(tmp_path, "v1.0-mini") == inner
    assert find_dataroot(tmp_path / "missing", "v1.0-mini") is None


def test_download_resume_and_extract(tmp_path):
    import tarfile
    src = tmp_path / "srv"
    (src / "pkg" / "v1.0-mini").mkdir(parents=True)
    (src / "pkg" / "samples").mkdir()
    (src / "pkg" / "v1.0-mini" / "scene.json").write_text("[]")
    archive = src / "v1.0-mini.tgz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(src / "pkg" / "v1.0-mini", arcname="v1.0-mini")
        tf.add(src / "pkg" / "samples", arcname="samples")
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(src))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = "http://127.0.0.1:%d/v1.0-mini.tgz" % server.server_address[1]
        dest = tmp_path / "dl" / "v1.0-mini.tgz"
        download_file(url, dest)
        assert dest.read_bytes() == archive.read_bytes()
        # a partial file from an interrupted download must not break the next attempt
        dest.unlink()
        part = dest.with_suffix(dest.suffix + ".part")
        part.write_bytes(archive.read_bytes()[:20])
        download_file(url, dest)
        assert dest.read_bytes() == archive.read_bytes()
        out = tmp_path / "extracted"
        extract_archive(dest, out)
        assert find_dataroot(out, "v1.0-mini") == out
    finally:
        server.shutdown()


def test_ensure_dataset_uses_archive_on_drive(tmp_path, cfg):
    import tarfile
    from types import SimpleNamespace
    pkg = tmp_path / "pkg"
    (pkg / "v1.0-mini").mkdir(parents=True)
    (pkg / "samples").mkdir()
    (pkg / "v1.0-mini" / "scene.json").write_text("[]")
    raw = tmp_path / "raw"
    raw.mkdir()
    with tarfile.open(raw / cfg["dataset"]["archive_name"], "w:gz") as tf:
        tf.add(pkg / "v1.0-mini", arcname="v1.0-mini")
        tf.add(pkg / "samples", arcname="samples")
    c = {"dataset": dict(cfg["dataset"], min_archive_gb=0.0, url="http://127.0.0.1:9/never")}
    paths = SimpleNamespace(nuscenes_root=tmp_path / "local", data_raw=raw)
    root = ensure_dataset(c, paths)
    assert (root / "v1.0-mini" / "scene.json").exists()


def test_failed_download_gives_manual_steps(tmp_path, cfg):
    from types import SimpleNamespace
    c = {"dataset": dict(cfg["dataset"], url="http://127.0.0.1:9/never")}
    paths = SimpleNamespace(nuscenes_root=tmp_path / "local", data_raw=tmp_path / "raw")
    (tmp_path / "raw").mkdir()
    import src.nuscenes_download as d
    orig = d.download_file
    d.download_file = lambda url, dest, retries=1, **k: orig(url, dest, retries=1)
    try:
        with pytest.raises(RuntimeError) as err:
            ensure_dataset(c, paths)
    finally:
        d.download_file = orig
    assert "Manual alternative" in str(err.value)
