import os
import shutil

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest      # noqa: E402

from pathlib import Path                      # noqa: E402

PAGE = str(Path(__file__).resolve().parents[1] / "app" / "pages" / "1_Data_Explorer.py")


def test_data_explorer_page_runs(pipeline_out, fake_root, tmp_path, monkeypatch):
    copy = tmp_path / "synthetic_runs" / "adapted"
    shutil.copytree(pipeline_out, copy)
    from src.flip_augment import write_flipped_dataset
    write_flipped_dataset(copy)
    monkeypatch.setenv("CV2_ADAPTED_DIR", str(copy))
    monkeypatch.setenv("NUSCENES_DATAROOT", str(fake_root))
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    assert len(at.dataframe) >= 2
    labels = " ".join(sb.label for sb in at.selectbox)
    assert "Camera" in labels
    cameras = at.selectbox[1].options
    assert any("auxiliary" in c for c in cameras) and any("primary" in c for c in cameras)
    at.slider[0].set_value(8).run()
    assert not at.exception, at.exception
    at.selectbox[1].set_value("CAM_BACK").run()     # value, not label: newer streamlit needs it
    assert not at.exception, at.exception
    at.checkbox[1].check().run()                      # flipped records (dev scenes only)
    assert not at.exception, at.exception
    dev_scene = next(sc for sc in at.selectbox[0].options if sc in __import__("src.splits", fromlist=["x"]).load_split(copy)["dev"])
    at.selectbox[0].select(dev_scene).run()
    assert not at.exception, at.exception
    columns = " ".join(" ".join(map(str, df.value.columns)) for df in at.dataframe)
    assert "ttc_na_reason" in columns and "motion" in columns


def test_page_reports_missing_data(tmp_path, monkeypatch):
    monkeypatch.setenv("CV2_ADAPTED_DIR", str(tmp_path / "nothing"))
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    assert len(at.error) == 1
