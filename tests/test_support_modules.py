"""CNN class weights (numpy only, no torch), the SECOM loader and the results/paths helpers."""
import json

import numpy as np
import pytest

from waferdmaic import paths, secom
from waferdmaic.cnn import class_weights
from waferdmaic.wafermap import CLASSES


def test_class_weights_follow_square_root_of_inverse_frequency():
    counts = {0: 100, 3: 25, 8: 400}
    y = np.concatenate([np.full(n, c) for c, n in counts.items()])
    w = class_weights(y)
    assert w.shape == (len(CLASSES),)
    assert w.mean() == pytest.approx(1.0)
    # (n_max / n_c)^0.5 up to the common normalisation
    assert w[0] / w[8] == pytest.approx(2.0)
    assert w[3] / w[8] == pytest.approx(4.0)
    # absent classes are treated as count 1, so they get the largest weight, not a division by zero
    assert np.isfinite(w).all()
    assert w[1] == pytest.approx(w.max())
    assert w[1] / w[8] == pytest.approx(20.0)


def test_class_weights_power_zero_is_unweighted():
    y = np.array([0, 0, 0, 8])
    assert class_weights(y, power=0.0) == pytest.approx(np.ones(len(CLASSES)))


def test_secom_load_maps_labels_and_timestamps(tmp_path):
    (tmp_path / "secom.data").write_text("1.5 NaN 3\n2.5 4 NaN\n0.5 1 2\n")
    # same layout as the UCI file: quoted day-first timestamp, CRLF line ends
    (tmp_path / "secom_labels.data").write_bytes(
        b'-1 "19/07/2008 11:55:00"\r\n1 "19/07/2008 12:32:00"\r\n-1 "01/08/2008 00:00:01"\r\n'
    )
    X, y, ts = secom.load(tmp_path)
    assert list(X.columns) == ["S000", "S001", "S002"]
    assert X.shape == (3, 3)
    assert np.isnan(X.loc[0, "S001"])
    assert y.tolist() == [0, 1, 0]  # SECOM uses -1 = pass, 1 = fail
    assert ts.iloc[0].day == 19 and ts.iloc[0].month == 7  # day-first dates
    assert ts.iloc[2].month == 8


def test_column_screen_learns_on_the_training_fold_only():
    import pandas as pd

    train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [7.0, 7.0, 7.0]})
    test = pd.DataFrame({"a": [9.0, 9.0], "b": [1.0, 2.0]})  # b varies in test but was constant in training
    s = secom.ColumnScreen().fit(train)
    assert s.transform(test).tolist() == [[9.0], [9.0]]
    assert list(s.get_feature_names_out()) == ["a"]


def test_write_json_converts_numpy_types(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    p = paths.write_json("x.json", {"i": np.int64(3), "f": np.float32(0.5), "a": np.arange(3), "b": np.bool_(True)})
    assert json.loads(p.read_text()) == {"i": 3, "f": 0.5, "a": [0, 1, 2], "b": True}
    assert paths.read_json("x.json")["a"] == [0, 1, 2]
    with pytest.raises(TypeError):
        paths.write_json("bad.json", {"s": {1, 2}})


def test_wm811k_pickle_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("WAFER_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="MIR-WM811K.zip"):
        paths.wm811k_pickle()
    nested = tmp_path / "MIR-WM811K" / "Python"
    nested.mkdir(parents=True)
    (nested / "LSWMD.pkl").write_bytes(b"")
    assert paths.wm811k_pickle() == nested / "LSWMD.pkl"
    (tmp_path / "WM811K.pkl").write_bytes(b"")
    assert paths.wm811k_pickle() == tmp_path / "WM811K.pkl"  # the top-level WM811K.pkl is preferred
    assert paths.secom_dir() == tmp_path / "secom"


def test_work_dir_is_created(tmp_path, monkeypatch):
    target = tmp_path / "w" / "nested"
    monkeypatch.setenv("WAFER_WORK", str(target))
    assert paths.work_dir() == target
    assert target.is_dir()
