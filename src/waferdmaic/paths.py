"""Locations of raw data, intermediate work files and committed results.

Raw data and large intermediates never live in the repository. Point the
environment variables at any folder you like:

* ``WAFER_DATA``  folder that holds ``WM811K.pkl`` (or ``LSWMD.pkl``) and ``secom/``
* ``WAFER_WORK``  folder for large intermediates (parquet, npz, model checkpoints)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FIGURES = RESULTS / "figures"


def data_dir() -> Path:
    return Path(os.environ.get("WAFER_DATA", REPO / "data")).expanduser()


def work_dir() -> Path:
    p = Path(os.environ.get("WAFER_WORK", REPO / "work")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def wm811k_pickle() -> Path:
    d = data_dir()
    for name in ("WM811K.pkl", "LSWMD.pkl"):
        for cand in (d / name, d / "MIR-WM811K" / "Python" / name):
            if cand.exists():
                return cand
    raise FileNotFoundError(
        f"WM811K.pkl not found under {d}. Download http://mirlab.org/dataset/public/MIR-WM811K.zip "
        "and set WAFER_DATA to the folder that contains the extracted pickle."
    )


def secom_dir() -> Path:
    return data_dir() / "secom"


def figure(name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / name


def write_json(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=_default) + "\n")
    return p


def read_json(name: str):
    return json.loads((RESULTS / name).read_text())


def _default(o):
    import numpy as np

    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
