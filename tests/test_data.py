import hashlib
import io
import zipfile

import pytest

from ml.data import cmapss
from ml.data.cmapss import CONSTANT_SENSORS, FAILURE_WINDOW, RUL_CAP, SENSORS, load_test, load_train


def test_training_labels(fixture_dir):
    df = load_train(fixture_dir)
    last = df.groupby("engine_id").tail(1)
    assert (last["rul"] == 0).all()  # training engines run until failure
    assert df["rul_capped"].max() == RUL_CAP
    assert ((df["rul"] <= FAILURE_WINDOW) == df["failure_imminent"].astype(bool)).all()


def test_test_rul_is_reconstructed_from_nasa_final_values(fixture_dir):
    df = load_test(fixture_dir)
    final = [int(x) for x in (fixture_dir / "RUL_FD001.txt").read_text().split()]
    last = df.groupby("engine_id").tail(1)
    assert list(last["rul"]) == final
    # Earlier cycles have more life left, one cycle per row.
    e1 = df[df.engine_id == 1]
    assert (e1["rul"].diff().dropna() == -1).all()


def test_constant_sensors_are_dropped(fixture_dir):
    df = load_train(fixture_dir)
    assert len(SENSORS) == 14
    assert not set(CONSTANT_SENSORS) & set(df.columns)


def _fake_archive() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("train_FD001.txt", "1 1 0 0 100\n")
    return buf.getvalue()


def test_download_checks_the_archive_and_extracts_it(tmp_path, monkeypatch):
    payload = _fake_archive()
    monkeypatch.setattr(cmapss, "DATA_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(cmapss.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(payload))
    out = cmapss.download(tmp_path / "cmapss")
    assert (out / "train_FD001.txt").read_text() == "1 1 0 0 100\n"


def test_download_rejects_a_changed_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(cmapss.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(_fake_archive()))
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        cmapss.download(tmp_path / "cmapss")
    assert not (tmp_path / "cmapss" / "train_FD001.txt").exists()
