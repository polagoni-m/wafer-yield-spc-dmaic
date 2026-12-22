"""UCI SECOM: process-sensor features vs. in-house line test pass/fail.

All preprocessing is fitted inside cross-validation folds (no leakage):
1. drop features with more than ``max_missing`` missing values,
2. drop constant / near-constant features (fewer than 2 distinct values or zero variance),
3. median imputation, standardisation,
4. univariate selection (ANOVA F) of ``k`` features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def load(folder: Path) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    X = pd.read_csv(folder / "secom.data", sep=r"\s+", header=None)
    X.columns = [f"S{i:03d}" for i in range(X.shape[1])]
    # each label line is: -1|1 "DD/MM/YYYY HH:MM:SS" (the timestamp is quoted and contains a space)
    lines = [ln.split(None, 1) for ln in (folder / "secom_labels.data").read_text().splitlines() if ln.strip()]
    y = np.array([int(code) == 1 for code, _ in lines], dtype=int)  # 1 = fail
    ts = pd.to_datetime(pd.Series([stamp.strip().strip('"') for _, stamp in lines]), format="%d/%m/%Y %H:%M:%S")
    return X, y, ts


class ColumnScreen(BaseEstimator, TransformerMixin):
    """Drop columns with too many missing values or (near-)constant values; learned on the training fold."""

    def __init__(self, max_missing: float = 0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        miss = X.isna().mean()
        nun = X.nunique(dropna=True)
        std = X.std(skipna=True).fillna(0)
        self.keep_ = (miss <= self.max_missing) & (nun >= 2) & (std > 1e-12)
        self.n_dropped_missing_ = int((miss > self.max_missing).sum())
        self.n_dropped_constant_ = int(((miss <= self.max_missing) & ~((nun >= 2) & (std > 1e-12))).sum())
        self.columns_ = list(X.columns[self.keep_.to_numpy()])
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.columns_].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)
